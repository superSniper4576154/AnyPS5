#include "PackBuild.hpp"
#include "EntryAnalysis.hpp"
#include "ShaderCacheStore.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <utility>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef PSAPI_VERSION
#define PSAPI_VERSION 2
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

namespace ShaderCachePack {
namespace {

using Clock = std::chrono::steady_clock;
using Bytes = std::vector<std::byte>;

constexpr std::uint32_t None = 0xffffffffu;
constexpr std::uint64_t KiB = 1024;
constexpr std::uint64_t MiB = 1024 * KiB;
constexpr std::uint64_t SubUnitFileBytes = 32 * MiB;
constexpr std::size_t DictionaryCapacity = 112 * KiB;
constexpr std::uint64_t MetaDictionaryMaxBytes = 128 * KiB;
constexpr std::uint64_t ModuleDictionaryMaxBytes = 256 * KiB;
constexpr std::uint64_t TrainBytes = 16 * MiB;
constexpr std::uint64_t HoldoutBytes = 4 * MiB;
constexpr std::size_t TrainSamples = 2000;
constexpr std::size_t HoldoutSamples = 500;
constexpr std::size_t ListedSkipped = 32;
constexpr std::size_t ListedFailures = 32;
constexpr std::size_t VerifyChunk = 16;
constexpr std::size_t DecodeChunk = 64;
constexpr auto ProgressInterval = std::chrono::seconds(10);

double SecondsSince(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

unsigned ThreadCount(unsigned requested) {
    if (requested != 0) return requested;
    const auto hardware = std::thread::hardware_concurrency();
    return hardware == 0 ? 1u : hardware;
}

std::uint64_t Mix64(std::uint64_t value) {
    value ^= value >> 30u;
    value *= 0xbf58476d1ce4e5b9ull;
    value ^= value >> 27u;
    value *= 0x94d049bb133111ebull;
    value ^= value >> 31u;
    return value;
}

struct HashKey {
    std::size_t operator()(const Hash128& hash) const noexcept { return static_cast<std::size_t>(hash[0] ^ (hash[1] * 0x9e3779b97f4a7c15ull)); }
};

std::string EntryFileName(const Hash128& name) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string text(32, '0');
    for (std::size_t word = 0; word < 2; ++word) {
        for (std::size_t digit = 0; digit < 16; ++digit) text[word * 16 + digit] = digits[(name[word] >> (60u - 4u * digit)) & 0xfu];
    }
    return text + ".bin";
}

bool ReadWholeFile(const std::filesystem::path& path, Bytes& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    in.seekg(0, std::ios::end);
    const auto end = in.tellg();
    if (end < 0) return false;
    in.seekg(0, std::ios::beg);
    const auto size = static_cast<std::size_t>(end);
    out.resize(size);
    if (size == 0) return true;
    in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(size));
    return static_cast<std::size_t>(in.gcount()) == size;
}

void BuildMeta(std::span<const std::byte> file, std::uint64_t offset, std::uint64_t bytes, Bytes& meta) {
    const auto head = static_cast<std::ptrdiff_t>(offset);
    const auto tail = static_cast<std::ptrdiff_t>(offset + bytes);
    meta.assign(file.begin(), file.begin() + head);
    meta.insert(meta.end(), file.begin() + tail, file.end());
}

void PeakMemory(std::uint64_t& workingSet, std::uint64_t& commit) {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS counters{};
    counters.cb = sizeof(counters);
    if (GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters))) {
        workingSet = counters.PeakWorkingSetSize;
        commit = counters.PeakPagefileUsage;
    }
#else
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) workingSet = static_cast<std::uint64_t>(usage.ru_maxrss) * KiB;
    commit = 0;
#endif
}

struct Listing {
    bool ok = false;
    std::string error;
    std::vector<Hash128> entries;
    std::vector<SkippedFile> skipped;
    std::uint64_t skippedBytes = 0;
};

Listing ListFolder(const std::filesystem::path& folder) {
    Listing listing;
    std::error_code error;
    std::filesystem::directory_iterator iterator(folder, error);
    if (error) {
        listing.error = "cannot list " + folder.string() + ": " + error.message();
        return listing;
    }
    for (const std::filesystem::directory_iterator end; iterator != end; iterator.increment(error)) {
        if (error) break;
        const auto& item = *iterator;
        const auto encoded = item.path().filename().u8string();
        std::string name(encoded.begin(), encoded.end());
        std::error_code typeError;
        const bool regular = item.is_regular_file(typeError);
        const bool vanished = static_cast<bool>(typeError);
        const auto hash = EntryNameHash(name);
        if (hash && (regular || vanished)) {
            listing.entries.push_back(*hash);
            continue;
        }
        SkippedFile skipped;
        skipped.name = std::move(name);
        skipped.directory = item.is_directory(typeError);
        if (regular) {
            std::error_code sizeError;
            const auto bytes = item.file_size(sizeError);
            if (!sizeError) skipped.bytes = bytes;
        }
        listing.skippedBytes += skipped.bytes;
        listing.skipped.push_back(std::move(skipped));
    }
    if (error) {
        listing.error = "cannot list " + folder.string() + ": " + error.message();
        return listing;
    }
    std::sort(listing.entries.begin(), listing.entries.end());
    std::sort(listing.skipped.begin(), listing.skipped.end(), [](const SkippedFile& left, const SkippedFile& right) { return left.name < right.name; });
    listing.ok = true;
    return listing;
}

class ErrorSlot {
public:
    void Set(std::string message) {
        std::lock_guard lock(mutex);
        if (!failed.load()) text = std::move(message);
        failed.store(true);
    }
    [[nodiscard]] bool Failed() const { return failed.load(); }
    [[nodiscard]] std::string Text() const {
        std::lock_guard lock(mutex);
        return text;
    }

private:
    mutable std::mutex mutex;
    std::string text;
    std::atomic<bool> failed{false};
};

template <typename Work, typename Report>
void RunParallel(unsigned threads, ErrorSlot& errors, Work work, Report report) {
    std::mutex mutex;
    std::condition_variable finished;
    unsigned active = threads;
    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (unsigned i = 0; i < threads; ++i) {
        pool.emplace_back([&] {
            try {
                work();
            } catch (const std::exception& exception) {
                errors.Set(exception.what());
            } catch (...) {
                errors.Set("unknown error in a worker thread");
            }
            std::lock_guard lock(mutex);
            if (--active == 0) finished.notify_all();
        });
    }
    {
        std::unique_lock lock(mutex);
        while (!finished.wait_for(lock, ProgressInterval, [&] { return active == 0; })) {
            lock.unlock();
            report();
            lock.lock();
        }
    }
    for (auto& thread : pool) thread.join();
}

struct Entry {
    Hash128 name{};
    std::uint64_t fileBytes = 0;
    std::uint64_t moduleOffset = 0;
    std::uint64_t moduleBytes = 0;
    Hash128 moduleHash{};
    Hash128 metaHash{};
    std::uint32_t module = None;
    std::uint32_t meta = None;
    bool readable = false;
};

struct ModuleInfo {
    Hash128 hash{};
    std::uint64_t bytes = 0;
    std::uint32_t base = None;
};

struct MetaInfo {
    Hash128 hash{};
    std::uint64_t bytes = 0;
};

struct Csr {
    std::vector<std::uint32_t> offsets;
    std::vector<std::uint32_t> items;
    [[nodiscard]] std::span<const std::uint32_t> Of(std::uint32_t group) const { return std::span<const std::uint32_t>(items).subspan(offsets[group], offsets[group + 1] - offsets[group]); }
};

Csr BuildCsr(std::size_t groups, const std::vector<std::uint32_t>& keys) {
    Csr csr;
    csr.offsets.assign(groups + 1, 0);
    for (const auto key : keys) {
        if (key != None) ++csr.offsets[key + 1];
    }
    for (std::size_t i = 0; i < groups; ++i) csr.offsets[i + 1] += csr.offsets[i];
    csr.items.resize(csr.offsets.back());
    std::vector<std::uint32_t> cursor(csr.offsets.begin(), csr.offsets.end() - 1);
    for (std::size_t i = 0; i < keys.size(); ++i) {
        if (keys[i] != None) csr.items[cursor[keys[i]]++] = static_cast<std::uint32_t>(i);
    }
    return csr;
}

struct Unit {
    std::uint32_t entryBegin = 0;
    std::uint32_t entryEnd = 0;
    std::uint32_t keyframe = None;
    std::uint32_t firstBlob = 0;
    std::uint32_t moduleCount = 0;
    std::uint32_t blobCount = 0;
    std::uint64_t estimate = 0;
};

struct UnitResult {
    std::vector<CompressedBlob> blobs;
    std::vector<std::uint8_t> produced;
    std::uint64_t storedBytes = 0;
};

struct Buffers {
    Bytes file;
    Bytes meta;
    Bytes key;
    Bytes fetchFile;
    Bytes fetchMeta;
    Bytes fetched;
};

struct Sample {
    std::uint32_t id = None;
    bool holdout = false;
    Bytes bytes;
};

class Builder {
public:
    Builder(const std::filesystem::path& cacheFolder, const std::filesystem::path& pack, const BuildOptions& buildOptions, BuildReport& buildReport)
        : folder(cacheFolder), packPath(pack), options(buildOptions), report(buildReport), threads(ThreadCount(buildOptions.threads)) {}

    void Run() {
        const auto start = Clock::now();
        report.threads = threads;
        report.level = options.level;
        report.delta = options.delta;
        report.dictionary = options.dictionary;
        report.minimumSimilarity = options.minimumSimilarity;
        report.memoryMiB = options.memoryMiB;
        report.limit = options.limit;
        if (!List()) return;
        if (options.afterList) options.afterList();
        Scan();
        if (errors.Failed()) return Fail(errors.Text());
        Plan();
        Dictionaries();
        if (errors.Failed()) return Fail(errors.Text());
        if (options.afterPlan) options.afterPlan();
        PackWriter writer(packPath);
        if (!writer.Valid()) return Fail(writer.Error());
        if (!Write(writer)) return;
        Finish(writer);
        report.totalSeconds = SecondsSince(start);
        PeakMemory(report.peakWorkingSetBytes, report.peakCommitBytes);
    }

private:
    const std::filesystem::path folder;
    const std::filesystem::path packPath;
    const BuildOptions& options;
    BuildReport& report;
    const unsigned threads;
    ErrorSlot errors;
    std::vector<Entry> entries;
    std::unique_ptr<std::atomic<std::uint8_t>[]> changed;
    std::unordered_map<Hash128, ModuleSketch, HashKey> sketches;
    std::vector<ModuleInfo> modules;
    std::vector<MetaInfo> metas;
    Csr moduleEntries;
    Csr metaEntries;
    std::vector<Unit> units;
    std::vector<std::uint32_t> unitEntries;
    std::vector<std::uint32_t> moduleBlob;
    std::vector<std::uint32_t> metaBlob;
    std::vector<std::uint32_t> blobOwner;
    std::vector<std::uint8_t> blobFailed;
    std::vector<Bytes> dictionaries;
    std::uint32_t metaDictionary = None;
    std::uint32_t moduleDictionary = None;
    std::atomic<std::uint64_t> dictionaryRead{0};

    void Fail(std::string message) {
        report.ok = false;
        report.error = std::move(message);
    }

    void Progress(const char* format, auto... values) const {
        if (!options.progress) return;
        std::fprintf(options.progress, format, values...);
        std::fflush(options.progress);
    }

    [[nodiscard]] std::filesystem::path PathOf(std::uint32_t entry) const { return folder / EntryFileName(entries[entry].name); }

    bool List() {
        const auto start = Clock::now();
        Progress("listing %s\n", folder.string().c_str());
        auto listing = ListFolder(folder);
        if (!listing.ok) {
            Fail(listing.error);
            return false;
        }
        report.folderEntryFiles = listing.entries.size();
        report.skipped = std::move(listing.skipped);
        report.skippedBytes = listing.skippedBytes;
        auto names = std::move(listing.entries);
        if (options.limit != 0 && names.size() > options.limit) names.resize(static_cast<std::size_t>(options.limit));
        if (names.size() >= None) {
            Fail("too many entries");
            return false;
        }
        entries.resize(names.size());
        for (std::size_t i = 0; i < names.size(); ++i) entries[i].name = names[i];
        changed = std::make_unique<std::atomic<std::uint8_t>[]>(entries.size());
        for (std::size_t i = 0; i < entries.size(); ++i) changed[i].store(0);
        report.entryFiles = entries.size();
        report.listSeconds = SecondsSince(start);
        return true;
    }

    void Scan() {
        const auto start = Clock::now();
        Progress("scanning %zu entries on %u threads\n", entries.size(), threads);
        std::atomic<std::size_t> next{0};
        std::atomic<std::size_t> done{0};
        std::atomic<std::uint64_t> readBytes{0};
        std::mutex sketchMutex;
        const auto work = [&] {
            Bytes file;
            Bytes meta;
            for (;;) {
                if (errors.Failed()) return;
                const auto index = next.fetch_add(1);
                if (index >= entries.size()) return;
                auto& entry = entries[index];
                if (ReadWholeFile(PathOf(static_cast<std::uint32_t>(index)), file)) {
                    entry.readable = true;
                    entry.fileBytes = file.size();
                    readBytes.fetch_add(file.size());
                    const std::span<const std::byte> whole(file);
                    const auto split = SplitEntry(whole);
                    entry.moduleOffset = split.moduleOffset;
                    entry.moduleBytes = split.moduleBytes;
                    BuildMeta(whole, split.moduleOffset, split.moduleBytes, meta);
                    entry.metaHash = ContentHash(meta);
                    if (split.moduleBytes != 0) {
                        const auto module = whole.subspan(split.moduleOffset, split.moduleBytes);
                        entry.moduleHash = ContentHash(module);
                        ModuleSketch* slot = nullptr;
                        {
                            std::lock_guard lock(sketchMutex);
                            auto [it, inserted] = sketches.try_emplace(entry.moduleHash);
                            if (inserted) slot = &it->second;
                        }
                        if (slot) {
                            const auto sketch = SketchModule(module);
                            std::lock_guard lock(sketchMutex);
                            *slot = sketch;
                        }
                    }
                }
                done.fetch_add(1);
            }
        };
        const auto progress = [&] { Progress("scan: %zu/%zu entries, %.2f GiB read\n", done.load(), entries.size(), static_cast<double>(readBytes.load()) / static_cast<double>(1024 * MiB)); };
        RunParallel(std::max(1u, std::min<unsigned>(threads, static_cast<unsigned>(std::max<std::size_t>(entries.size(), 1)))), errors, work, progress);
        report.scanReadBytes = readBytes.load();
        report.scanSeconds = SecondsSince(start);
    }

    void Plan() {
        const auto start = Clock::now();
        std::unordered_map<Hash128, std::uint32_t, HashKey> moduleIds;
        std::unordered_map<Hash128, std::uint32_t, HashKey> metaIds;
        for (auto& entry : entries) {
            if (!entry.readable) {
                ++report.unreadableAtScan;
                continue;
            }
            report.entryBytes += entry.fileBytes;
            report.metaBytes += entry.fileBytes - entry.moduleBytes;
            const auto [metaIt, newMeta] = metaIds.try_emplace(entry.metaHash, static_cast<std::uint32_t>(metas.size()));
            if (newMeta) metas.push_back({entry.metaHash, entry.fileBytes - entry.moduleBytes});
            entry.meta = metaIt->second;
            if (entry.moduleBytes == 0) continue;
            ++report.entriesWithModule;
            report.moduleBytes += entry.moduleBytes;
            if (moduleIds.try_emplace(entry.moduleHash, 0u).second) modules.push_back({entry.moduleHash, entry.moduleBytes, None});
        }
        std::sort(modules.begin(), modules.end(), [](const ModuleInfo& left, const ModuleInfo& right) {
            if (left.bytes != right.bytes) return left.bytes > right.bytes;
            return left.hash < right.hash;
        });
        for (std::size_t m = 0; m < modules.size(); ++m) moduleIds[modules[m].hash] = static_cast<std::uint32_t>(m);
        std::vector<std::uint32_t> entryModule(entries.size(), None);
        std::vector<std::uint32_t> entryMeta(entries.size(), None);
        for (std::size_t i = 0; i < entries.size(); ++i) {
            auto& entry = entries[i];
            if (!entry.readable) continue;
            entryMeta[i] = entry.meta;
            if (entry.moduleBytes == 0) continue;
            entry.module = moduleIds.at(entry.moduleHash);
            entryModule[i] = entry.module;
        }
        moduleEntries = BuildCsr(modules.size(), entryModule);
        metaEntries = BuildCsr(metas.size(), entryMeta);
        report.distinctModules = modules.size();
        for (const auto& module : modules) report.distinctModuleBytes += module.bytes;
        report.distinctMetas = metas.size();
        for (const auto& meta : metas) report.distinctMetaBytes += meta.bytes;

        BaseSelector selector(options.minimumSimilarity);
        std::vector<std::uint32_t> deltaBase(modules.size(), None);
        for (std::size_t m = 0; m < modules.size(); ++m) {
            auto& module = modules[m];
            const auto& sketch = sketches.at(module.hash);
            if (options.delta) {
                if (const auto chosen = selector.Choose(sketch, module.bytes)) {
                    module.base = *chosen;
                    deltaBase[m] = *chosen;
                    ++report.deltas;
                    report.deltaBytes += module.bytes;
                    continue;
                }
            }
            selector.AddKeyframe(static_cast<std::uint32_t>(m), sketch, module.bytes);
            ++report.keyframes;
            report.keyframeBytes += module.bytes;
        }
        sketches.clear();
        sketches.rehash(0);
        const auto deltasOf = BuildCsr(modules.size(), deltaBase);
        PlanUnits(deltasOf);
        report.units = units.size();
        report.planSeconds = SecondsSince(start);
    }

    void PlanUnits(const Csr& deltasOf) {
        moduleBlob.assign(modules.size(), None);
        metaBlob.assign(metas.size(), None);
        std::uint32_t nextBlob = 0;
        std::vector<std::uint32_t> chunkModules;
        std::size_t chunkStart = 0;
        std::uint64_t chunkBytes = 0;
        const auto close = [&](std::uint32_t keyframe) {
            if (unitEntries.size() == chunkStart) return;
            Unit unit;
            unit.entryBegin = static_cast<std::uint32_t>(chunkStart);
            unit.entryEnd = static_cast<std::uint32_t>(unitEntries.size());
            unit.keyframe = keyframe;
            unit.firstBlob = nextBlob;
            std::uint64_t largestFile = 0;
            bool needsKey = false;
            for (const auto m : chunkModules) {
                moduleBlob[m] = nextBlob++;
                blobOwner.push_back(m);
                unit.estimate += modules[m].bytes;
                needsKey = needsKey || modules[m].base != None;
            }
            unit.moduleCount = nextBlob - unit.firstBlob;
            for (std::size_t i = chunkStart; i < unitEntries.size(); ++i) {
                const auto& entry = entries[unitEntries[i]];
                largestFile = std::max(largestFile, entry.fileBytes);
                if (metaBlob[entry.meta] != None) continue;
                metaBlob[entry.meta] = nextBlob++;
                blobOwner.push_back(entry.meta);
                unit.estimate += metas[entry.meta].bytes;
            }
            unit.blobCount = nextBlob - unit.firstBlob;
            unit.estimate += 2 * largestFile;
            if (needsKey) unit.estimate += modules[keyframe].bytes;
            units.push_back(unit);
            chunkModules.clear();
            chunkStart = unitEntries.size();
            chunkBytes = 0;
        };
        const auto add = [&](std::uint32_t entry, std::uint32_t keyframe) {
            if (chunkBytes >= SubUnitFileBytes) close(keyframe);
            unitEntries.push_back(entry);
            chunkBytes += entries[entry].fileBytes;
        };
        for (std::uint32_t k = 0; k < modules.size(); ++k) {
            if (modules[k].base != None) continue;
            const auto addModule = [&](std::uint32_t m) {
                bool first = true;
                for (const auto entry : moduleEntries.Of(m)) {
                    add(entry, k);
                    if (first) chunkModules.push_back(m);
                    first = false;
                }
            };
            addModule(k);
            for (const auto m : deltasOf.Of(k)) addModule(m);
            close(k);
        }
        for (std::uint32_t i = 0; i < entries.size(); ++i) {
            if (entries[i].readable && entries[i].module == None) add(i, None);
        }
        close(None);
        blobFailed.assign(nextBlob, 0);
    }

    bool ReadVerified(std::uint32_t index, Bytes& file, Bytes& meta, std::uint64_t& readBytes) {
        if (changed[index].load() != 0) return false;
        const auto& entry = entries[index];
        if (!ReadWholeFile(PathOf(index), file) || file.size() != entry.fileBytes) {
            changed[index].store(1);
            return false;
        }
        readBytes += file.size();
        const std::span<const std::byte> whole(file);
        bool same = true;
        if (entry.moduleBytes != 0) same = ContentHash(whole.subspan(entry.moduleOffset, entry.moduleBytes)) == entry.moduleHash;
        if (same) {
            BuildMeta(whole, entry.moduleOffset, entry.moduleBytes, meta);
            same = ContentHash(meta) == entry.metaHash;
        }
        if (!same) changed[index].store(1);
        return same;
    }

    bool FetchModule(std::uint32_t module, Bytes& out, Bytes& file, Bytes& meta, std::uint64_t& readBytes) {
        for (const auto index : moduleEntries.Of(module)) {
            if (!ReadVerified(index, file, meta, readBytes)) continue;
            const auto& entry = entries[index];
            const auto begin = file.begin() + static_cast<std::ptrdiff_t>(entry.moduleOffset);
            out.assign(begin, begin + static_cast<std::ptrdiff_t>(entry.moduleBytes));
            return true;
        }
        return false;
    }

    bool FetchMeta(std::uint32_t meta, Bytes& out, Bytes& file, std::uint64_t& readBytes) {
        for (const auto index : metaEntries.Of(meta)) {
            if (ReadVerified(index, file, out, readBytes)) return true;
        }
        return false;
    }

    std::vector<Sample> PickSamples(const std::vector<std::uint32_t>& eligible, const std::vector<Hash128>& hashes, const std::vector<std::uint64_t>& sizes) {
        std::vector<std::uint32_t> order = eligible;
        std::sort(order.begin(), order.end(), [&](std::uint32_t left, std::uint32_t right) {
            const auto leftKey = Mix64(hashes[left][0] ^ Mix64(hashes[left][1]));
            const auto rightKey = Mix64(hashes[right][0] ^ Mix64(hashes[right][1]));
            if (leftKey != rightKey) return leftKey < rightKey;
            return hashes[left] < hashes[right];
        });
        std::vector<Sample> samples;
        std::uint64_t trainBytes = 0;
        std::uint64_t holdoutBytes = 0;
        std::size_t trainCount = 0;
        std::size_t holdoutCount = 0;
        bool trainFull = false;
        bool holdoutFull = false;
        for (std::size_t position = 0; position < order.size() && !(trainFull && holdoutFull); ++position) {
            const auto id = order[position];
            if (position % 5 == 4) {
                if (holdoutFull) continue;
                if (holdoutCount >= HoldoutSamples || holdoutBytes + sizes[id] > HoldoutBytes) {
                    holdoutFull = true;
                    continue;
                }
                samples.push_back({id, true, {}});
                holdoutBytes += sizes[id];
                ++holdoutCount;
            } else {
                if (trainFull) continue;
                if (trainCount >= TrainSamples || trainBytes + sizes[id] > TrainBytes) {
                    trainFull = true;
                    continue;
                }
                samples.push_back({id, false, {}});
                trainBytes += sizes[id];
                ++trainCount;
            }
        }
        return samples;
    }

    void TrainAndMeasure(std::vector<Sample>& samples, BlobKind kind, DictionaryFigure& figure, Bytes& dictionary) {
        std::vector<std::span<const std::byte>> train;
        for (const auto& sample : samples) {
            if (sample.holdout || sample.bytes.empty()) continue;
            train.emplace_back(sample.bytes);
            ++figure.trainSamples;
            figure.trainBytes += sample.bytes.size();
        }
        dictionary = TrainDictionary(train, DictionaryCapacity);
        figure.trained = !dictionary.empty();
        figure.bytes = dictionary.size();
        if (!figure.trained) return;
        const std::vector<Bytes> candidate{dictionary};
        Compressor compressor(CompressOptions{options.level, true}, candidate);
        for (const auto& sample : samples) {
            if (!sample.holdout || sample.bytes.empty()) continue;
            BlobRequest request;
            request.kind = kind;
            request.bytes = sample.bytes;
            figure.holdoutPlain += compressor.Compress(request).data.size();
            request.dictionary = 0;
            figure.holdoutWithDictionary += compressor.Compress(request).data.size();
            figure.holdoutRaw += sample.bytes.size();
            ++figure.holdoutSamples;
        }
        if (figure.holdoutRaw == 0) return;
        const auto gain = static_cast<double>(figure.holdoutPlain) - static_cast<double>(figure.holdoutWithDictionary);
        figure.projectedSaving = static_cast<std::int64_t>(gain * static_cast<double>(figure.eligibleBytes) / static_cast<double>(figure.holdoutRaw)) - static_cast<std::int64_t>(dictionary.size());
        figure.kept = figure.projectedSaving > 0;
    }

    void ReadSamples(std::vector<Sample>& metaSamples, std::vector<Sample>& moduleSamples) {
        std::vector<std::pair<bool, Sample*>> work;
        for (auto& sample : metaSamples) work.emplace_back(true, &sample);
        for (auto& sample : moduleSamples) work.emplace_back(false, &sample);
        std::atomic<std::size_t> next{0};
        const auto task = [&] {
            Bytes file;
            Bytes meta;
            std::uint64_t readBytes = 0;
            for (;;) {
                const auto index = next.fetch_add(1);
                if (index >= work.size()) break;
                auto& [isMeta, sample] = work[index];
                const bool ok = isMeta ? FetchMeta(sample->id, sample->bytes, file, readBytes) : FetchModule(sample->id, sample->bytes, file, meta, readBytes);
                if (!ok) sample->bytes.clear();
            }
            dictionaryRead.fetch_add(readBytes);
        };
        RunParallel(std::max(1u, std::min<unsigned>(threads, static_cast<unsigned>(std::max<std::size_t>(work.size(), 1)))), errors, task, [] {});
    }

    void Dictionaries() {
        const auto start = Clock::now();
        if (!options.dictionary) return;
        Progress("%s\n", "training dictionaries");
        std::vector<std::uint32_t> eligibleMetas;
        std::vector<Hash128> metaHashes(metas.size());
        std::vector<std::uint64_t> metaSizes(metas.size());
        for (std::uint32_t t = 0; t < metas.size(); ++t) {
            metaHashes[t] = metas[t].hash;
            metaSizes[t] = metas[t].bytes;
            if (metas[t].bytes == 0 || metas[t].bytes > MetaDictionaryMaxBytes) continue;
            eligibleMetas.push_back(t);
            ++report.metaDictionary.eligibleBlobs;
            report.metaDictionary.eligibleBytes += metas[t].bytes;
        }
        std::vector<std::uint32_t> eligibleModules;
        std::vector<Hash128> moduleHashes(modules.size());
        std::vector<std::uint64_t> moduleSizes(modules.size());
        for (std::uint32_t m = 0; m < modules.size(); ++m) {
            moduleHashes[m] = modules[m].hash;
            moduleSizes[m] = modules[m].bytes;
            if (modules[m].base != None || modules[m].bytes > ModuleDictionaryMaxBytes) continue;
            eligibleModules.push_back(m);
            ++report.moduleDictionary.eligibleBlobs;
            report.moduleDictionary.eligibleBytes += modules[m].bytes;
        }
        auto metaSamples = PickSamples(eligibleMetas, metaHashes, metaSizes);
        auto moduleSamples = PickSamples(eligibleModules, moduleHashes, moduleSizes);
        ReadSamples(metaSamples, moduleSamples);
        if (errors.Failed()) return;
        Bytes metaCandidate;
        Bytes moduleCandidate;
        std::exception_ptr failure;
        std::thread moduleThread([&] {
            try {
                TrainAndMeasure(moduleSamples, BlobKind::Module, report.moduleDictionary, moduleCandidate);
            } catch (...) {
                failure = std::current_exception();
            }
        });
        try {
            TrainAndMeasure(metaSamples, BlobKind::Meta, report.metaDictionary, metaCandidate);
        } catch (const std::exception& exception) {
            errors.Set(exception.what());
        }
        moduleThread.join();
        if (failure) {
            try {
                std::rethrow_exception(failure);
            } catch (const std::exception& exception) {
                errors.Set(exception.what());
            }
        }
        if (report.metaDictionary.kept) {
            metaDictionary = static_cast<std::uint32_t>(dictionaries.size());
            dictionaries.push_back(std::move(metaCandidate));
        }
        if (report.moduleDictionary.kept) {
            moduleDictionary = static_cast<std::uint32_t>(dictionaries.size());
            dictionaries.push_back(std::move(moduleCandidate));
        }
        report.dictionaryReadBytes = dictionaryRead.load();
        report.dictionarySeconds = SecondsSince(start);
    }

    UnitResult Process(const Unit& unit, Compressor& compressor, Buffers& buffers, std::uint64_t& readBytes) {
        UnitResult result;
        result.blobs.resize(unit.blobCount);
        result.produced.assign(unit.blobCount, 0);
        bool haveKey = false;
        bool keyTried = false;
        const auto obtainKey = [&]() -> bool {
            if (haveKey) return true;
            if (keyTried || unit.keyframe == None) return false;
            keyTried = true;
            haveKey = FetchModule(unit.keyframe, buffers.key, buffers.fetchFile, buffers.fetchMeta, readBytes);
            return haveKey;
        };
        const auto moduleSlot = [&](std::uint32_t module) -> std::uint32_t {
            const auto id = moduleBlob[module];
            return id >= unit.firstBlob && id - unit.firstBlob < unit.moduleCount ? id - unit.firstBlob : None;
        };
        const auto metaSlot = [&](std::uint32_t meta) -> std::uint32_t {
            const auto id = metaBlob[meta];
            return id >= unit.firstBlob + unit.moduleCount && id - unit.firstBlob < unit.blobCount ? id - unit.firstBlob : None;
        };
        const auto compressModule = [&](std::uint32_t module, std::span<const std::byte> bytes, std::uint32_t slot) {
            BlobRequest request;
            request.kind = BlobKind::Module;
            request.bytes = bytes;
            if (modules[module].base != None) {
                if (obtainKey()) {
                    request.baseBlob = moduleBlob[modules[module].base];
                    request.baseBytes = buffers.key;
                }
            } else if (moduleDictionary != None && bytes.size() <= ModuleDictionaryMaxBytes) {
                request.dictionary = moduleDictionary;
            }
            result.blobs[slot] = compressor.Compress(request);
            result.produced[slot] = 1;
        };
        const auto compressMeta = [&](std::span<const std::byte> bytes, std::uint32_t slot) {
            BlobRequest request;
            request.kind = BlobKind::Meta;
            request.bytes = bytes;
            if (metaDictionary != None && !bytes.empty() && bytes.size() <= MetaDictionaryMaxBytes) request.dictionary = metaDictionary;
            result.blobs[slot] = compressor.Compress(request);
            result.produced[slot] = 1;
        };
        for (auto position = unit.entryBegin; position < unit.entryEnd; ++position) {
            if (errors.Failed()) return result;
            const auto index = unitEntries[position];
            if (!ReadVerified(index, buffers.file, buffers.meta, readBytes)) continue;
            const auto& entry = entries[index];
            if (entry.module != None) {
                const auto module = std::span<const std::byte>(buffers.file).subspan(entry.moduleOffset, entry.moduleBytes);
                if (entry.module == unit.keyframe && !haveKey) {
                    buffers.key.assign(module.begin(), module.end());
                    haveKey = true;
                }
                const auto slot = moduleSlot(entry.module);
                if (slot != None && !result.produced[slot]) compressModule(entry.module, module, slot);
            }
            const auto slot = metaSlot(entry.meta);
            if (slot != None && !result.produced[slot]) compressMeta(buffers.meta, slot);
        }
        for (std::uint32_t slot = 0; slot < unit.blobCount; ++slot) {
            if (result.produced[slot]) continue;
            const auto owner = blobOwner[unit.firstBlob + slot];
            if (slot < unit.moduleCount) {
                if (FetchModule(owner, buffers.fetched, buffers.fetchFile, buffers.fetchMeta, readBytes)) compressModule(owner, buffers.fetched, slot);
            } else if (FetchMeta(owner, buffers.fetched, buffers.fetchFile, readBytes)) {
                compressMeta(buffers.fetched, slot);
            }
        }
        for (const auto& blob : result.blobs) result.storedBytes += blob.data.size();
        return result;
    }

    void Count(const CompressedBlob& blob, std::uint32_t id, std::uint32_t slot, const Unit& unit) {
        const auto owner = blobOwner[id];
        ByteFigure* figure = nullptr;
        if (slot < unit.moduleCount) {
            const auto& module = modules[owner];
            if (module.base != None) {
                figure = &report.deltaModules;
                if (blob.baseBlob == NoBlob) ++report.deltasWithoutBase;
            } else {
                figure = moduleDictionary != None && module.bytes <= ModuleDictionaryMaxBytes ? &report.keyframeModulesDictionary : &report.keyframeModules;
            }
        } else {
            const auto bytes = metas[owner].bytes;
            figure = metaDictionary != None && bytes != 0 && bytes <= MetaDictionaryMaxBytes ? &report.metasDictionary : &report.metasPlain;
        }
        ++figure->blobs;
        figure->raw += blob.rawBytes;
        figure->stored += blob.data.size();
        if (blob.rawBytes != 0 && blob.data.size() == blob.rawBytes) ++report.storedUncompressed;
    }

    bool Write(PackWriter& writer) {
        const auto start = Clock::now();
        for (const auto& dictionary : dictionaries) {
            if (writer.AddDictionary(dictionary) == NoBlob) {
                Fail(writer.Error());
                return false;
            }
        }
        const auto budget = std::max<std::uint64_t>(options.memoryMiB, 1) * MiB;
        const unsigned workers = std::max(1u, std::min<unsigned>(threads, static_cast<unsigned>(std::max<std::size_t>(units.size(), 1))));
        Progress("compressing %zu units (%llu blobs) on %u threads\n", units.size(), static_cast<unsigned long long>(blobFailed.size()), workers);
        std::mutex mutex;
        std::condition_variable workReady;
        std::condition_variable resultReady;
        std::size_t nextUnit = 0;
        std::size_t appendCursor = 0;
        std::uint64_t inflight = 0;
        bool stop = false;
        std::vector<std::unique_ptr<UnitResult>> results(units.size());
        std::vector<std::uint64_t> charges(units.size(), 0);
        std::atomic<std::uint64_t> readBytes{0};
        const auto work = [&] {
            Compressor compressor(CompressOptions{options.level, true}, dictionaries);
            Buffers buffers;
            std::unique_lock lock(mutex);
            for (;;) {
                workReady.wait(lock, [&] { return stop || errors.Failed() || nextUnit >= units.size() || nextUnit == appendCursor || inflight + units[nextUnit].estimate <= budget; });
                if (stop || errors.Failed() || nextUnit >= units.size()) return;
                const auto index = nextUnit++;
                inflight += units[index].estimate;
                lock.unlock();
                std::uint64_t unitRead = 0;
                std::unique_ptr<UnitResult> result;
                try {
                    result = std::make_unique<UnitResult>(Process(units[index], compressor, buffers, unitRead));
                } catch (...) {
                    lock.lock();
                    stop = true;
                    resultReady.notify_all();
                    workReady.notify_all();
                    lock.unlock();
                    throw;
                }
                readBytes.fetch_add(unitRead);
                lock.lock();
                inflight -= units[index].estimate;
                charges[index] = result->storedBytes;
                inflight += charges[index];
                results[index] = std::move(result);
                resultReady.notify_all();
                workReady.notify_all();
            }
        };
        std::vector<std::thread> pool;
        for (unsigned i = 0; i < workers; ++i) {
            pool.emplace_back([&] {
                try {
                    work();
                } catch (const std::exception& exception) {
                    errors.Set(exception.what());
                } catch (...) {
                    errors.Set("unknown error in a compression thread");
                }
                std::lock_guard lock(mutex);
                resultReady.notify_all();
                workReady.notify_all();
            });
        }
        std::string writeError;
        {
            std::unique_lock lock(mutex);
            while (appendCursor < units.size()) {
                const bool ready = resultReady.wait_for(lock, ProgressInterval, [&] { return stop || errors.Failed() || results[appendCursor] != nullptr; });
                if (stop || errors.Failed()) break;
                if (!ready) {
                    const auto read = readBytes.load();
                    lock.unlock();
                    Progress("compress: %zu/%zu units appended, %.2f GiB read, %.1f MiB in flight\n", appendCursor, units.size(), static_cast<double>(read) / static_cast<double>(1024 * MiB), static_cast<double>(inflight) / static_cast<double>(MiB));
                    lock.lock();
                    continue;
                }
                auto result = std::move(results[appendCursor]);
                const auto& unit = units[appendCursor];
                lock.unlock();
                for (std::uint32_t slot = 0; slot < unit.blobCount && writeError.empty(); ++slot) {
                    const auto id = unit.firstBlob + slot;
                    auto& blob = result->blobs[slot];
                    bool ok = result->produced[slot] != 0;
                    if (ok && blob.baseBlob != NoBlob && blobFailed[blob.baseBlob]) ok = false;
                    if (!ok) {
                        blobFailed[id] = 1;
                        blob = CompressedBlob{};
                        blob.kind = BlobKind::Raw;
                        blob.rawHash = ContentHash({});
                    } else {
                        Count(blob, id, slot, unit);
                    }
                    const auto appended = writer.Append(blob);
                    if (appended != id) writeError = writer.Valid() ? "blob " + std::to_string(id) + " was appended as " + std::to_string(appended) : writer.Error();
                    blob = CompressedBlob{};
                }
                result.reset();
                lock.lock();
                if (!writeError.empty()) {
                    stop = true;
                    workReady.notify_all();
                    break;
                }
                inflight -= charges[appendCursor];
                ++appendCursor;
                workReady.notify_all();
            }
            stop = true;
            workReady.notify_all();
        }
        for (auto& thread : pool) thread.join();
        report.writeReadBytes = readBytes.load();
        report.writeSeconds = SecondsSince(start);
        if (!writeError.empty()) {
            Fail(writeError);
            return false;
        }
        if (errors.Failed()) {
            Fail(errors.Text());
            return false;
        }
        return true;
    }

    void Finish(PackWriter& writer) {
        const auto start = Clock::now();
        for (std::uint32_t index = 0; index < entries.size(); ++index) {
            const auto& entry = entries[index];
            if (!entry.readable) continue;
            if (changed[index].load() != 0) {
                ++report.droppedChanged;
                continue;
            }
            EntryRecord record;
            record.name = entry.name;
            record.metaBlob = metaBlob[entry.meta];
            if (entry.module != None) {
                record.moduleBlob = moduleBlob[entry.module];
                record.moduleOffset = entry.moduleOffset;
            }
            if (blobFailed[record.metaBlob] || (record.moduleBlob != NoBlob && blobFailed[record.moduleBlob])) {
                ++report.droppedMissingBlob;
                continue;
            }
            writer.AddEntry(record);
            ++report.entriesWritten;
            report.entriesWrittenBytes += entry.fileBytes;
        }
        const auto summary = writer.Finish();
        report.finishSeconds = SecondsSince(start);
        if (!summary) {
            Fail(writer.Error());
            return;
        }
        report.dictionaries = summary->dictionaries;
        report.dictionaryBytes = summary->dictionaryBytes;
        report.indexBytes = summary->indexBytes;
        report.packBytes = summary->fileBytes;
        report.ok = true;
    }
};

std::string Grouped(std::uint64_t value) {
    auto digits = std::to_string(value);
    std::string out;
    const auto lead = digits.size() % 3;
    for (std::size_t i = 0; i < digits.size(); ++i) {
        if (i != 0 && (i % 3) == lead) out += ',';
        out += digits[i];
    }
    return out;
}

std::string Format(const char* format, auto... values) {
    char buffer[256];
    const auto written = std::snprintf(buffer, sizeof(buffer), format, values...);
    if (written < 0) return {};
    return std::string(buffer, std::min<std::size_t>(static_cast<std::size_t>(written), sizeof(buffer) - 1));
}

std::string Human(std::uint64_t bytes) {
    const auto value = static_cast<double>(bytes);
    if (bytes >= 1024 * MiB) return Format("%.2f GiB", value / static_cast<double>(1024 * MiB));
    if (bytes >= MiB) return Format("%.2f MiB", value / static_cast<double>(MiB));
    if (bytes >= KiB) return Format("%.1f KiB", value / static_cast<double>(KiB));
    return Format("%llu B", static_cast<unsigned long long>(bytes));
}

std::string Ratio(std::uint64_t numerator, std::uint64_t denominator) {
    if (denominator == 0) return "n/a";
    return Format("%.3fx", static_cast<double>(numerator) / static_cast<double>(denominator));
}

std::string CountBytes(std::uint64_t count, std::uint64_t bytes) {
    return Grouped(count) + "  (" + Human(bytes) + ")";
}

std::string FigureText(const ByteFigure& figure) {
    return Grouped(figure.blobs) + " blobs, " + Human(figure.raw) + " -> " + Human(figure.stored) + ", " + Ratio(figure.raw, figure.stored);
}

std::string Rate(std::uint64_t bytes, double seconds) {
    if (seconds <= 0.0) return "n/a";
    return Format("%.0f MB/s", static_cast<double>(bytes) / 1e6 / seconds);
}

class Table {
public:
    void Heading(std::string_view title) {
        text += title;
        text += '\n';
    }
    void Row(std::string_view label, const std::string& value) {
        text += "  ";
        text += label;
        if (label.size() < LabelWidth) text.append(LabelWidth - label.size(), ' ');
        text += ' ';
        text += value;
        text += '\n';
    }
    std::string text;

private:
    static constexpr std::size_t LabelWidth = 34;
};

std::string DictionaryText(const DictionaryFigure& figure) {
    if (!figure.trained) return "not trained (" + Grouped(figure.trainSamples) + " samples, " + Human(figure.trainBytes) + ")";
    std::string text = Human(figure.bytes) + " from " + Grouped(figure.trainSamples) + " samples (" + Human(figure.trainBytes) + "); holdout " + Grouped(figure.holdoutSamples) + " samples, " + Human(figure.holdoutRaw) + ": " + Human(figure.holdoutPlain) + " plain, " + Human(figure.holdoutWithDictionary) + " with dictionary; projected saving ";
    text += (figure.projectedSaving < 0 ? "-" : "") + Human(static_cast<std::uint64_t>(figure.projectedSaving < 0 ? -figure.projectedSaving : figure.projectedSaving));
    text += " over " + Human(figure.eligibleBytes) + " eligible: " + (figure.kept ? "kept" : "dropped");
    return text;
}

}

BuildReport BuildPack(const std::filesystem::path& cacheFolder, const std::filesystem::path& packPath, const BuildOptions& options) {
    BuildReport report;
    try {
        Builder builder(cacheFolder, packPath, options, report);
        builder.Run();
    } catch (const std::exception& exception) {
        report.ok = false;
        report.error = exception.what();
    }
    if (report.peakWorkingSetBytes == 0) PeakMemory(report.peakWorkingSetBytes, report.peakCommitBytes);
    return report;
}

std::string FormatBuildReport(const BuildReport& report) {
    Table table;
    table.Heading("shader_cache_pack build");
    table.Row("result", report.ok ? "ok" : "FAILED: " + report.error);
    table.Row("options", Format("threads %u, level %d, delta %s, dictionary %s, min similarity %.2f, memory %llu MiB, limit ", report.threads, report.level, report.delta ? "on" : "off", report.dictionary ? "on" : "off", report.minimumSimilarity, static_cast<unsigned long long>(report.memoryMiB)) + (report.limit == 0 ? std::string("none") : Grouped(report.limit)));
    table.Heading("input");
    table.Row("entry files in folder", Grouped(report.folderEntryFiles));
    table.Row("entry files selected", CountBytes(report.entryFiles, report.entryBytes));
    table.Row("unreadable at scan", Grouped(report.unreadableAtScan));
    table.Row("skipped files", CountBytes(report.skipped.size(), report.skippedBytes));
    for (std::size_t i = 0; i < report.skipped.size() && i < ListedSkipped; ++i) {
        const auto& skipped = report.skipped[i];
        table.Row("  " + skipped.name, skipped.directory ? std::string("directory") : Human(skipped.bytes));
    }
    if (report.skipped.size() > ListedSkipped) table.Row("  ...", Grouped(report.skipped.size() - ListedSkipped) + " more");
    table.Heading("modules");
    table.Row("entries with a module", Grouped(report.entriesWithModule));
    table.Row("module bytes, all entries", Human(report.moduleBytes));
    table.Row("distinct modules", CountBytes(report.distinctModules, report.distinctModuleBytes));
    table.Row("module dedupe ratio", Ratio(report.moduleBytes, report.distinctModuleBytes));
    table.Row("keyframes", CountBytes(report.keyframes, report.keyframeBytes));
    table.Row("deltas", CountBytes(report.deltas, report.deltaBytes));
    table.Heading("metas");
    table.Row("meta bytes, all entries", Human(report.metaBytes));
    table.Row("distinct metas", CountBytes(report.distinctMetas, report.distinctMetaBytes));
    table.Row("meta dedupe ratio", Ratio(report.metaBytes, report.distinctMetaBytes));
    table.Heading("dictionaries");
    table.Row("meta dictionary", report.dictionary ? DictionaryText(report.metaDictionary) : std::string("off"));
    table.Row("module dictionary", report.dictionary ? DictionaryText(report.moduleDictionary) : std::string("off"));
    table.Heading("stored (raw -> stored)");
    table.Row("keyframe modules", FigureText(report.keyframeModules));
    table.Row("keyframe modules, dictionary", FigureText(report.keyframeModulesDictionary));
    table.Row("delta modules", FigureText(report.deltaModules));
    table.Row("metas, no dictionary", FigureText(report.metasPlain));
    table.Row("metas, dictionary", FigureText(report.metasDictionary));
    table.Row("dictionaries", CountBytes(report.dictionaries, report.dictionaryBytes));
    table.Row("index", Human(report.indexBytes));
    table.Row("blobs stored uncompressed", Grouped(report.storedUncompressed));
    table.Row("deltas stored without a base", Grouped(report.deltasWithoutBase));
    table.Row("work units", Grouped(report.units));
    table.Heading("result");
    table.Row("pack file", Grouped(report.packBytes) + " B (" + Human(report.packBytes) + ")");
    table.Row("entries written", CountBytes(report.entriesWritten, report.entriesWrittenBytes));
    table.Row("entries dropped as changed", Grouped(report.droppedChanged));
    table.Row("entries dropped, blob missing", Grouped(report.droppedMissingBlob));
    table.Row("overall ratio (entry/pack bytes)", Ratio(report.entriesWrittenBytes, report.packBytes));
    table.Heading("time");
    table.Row("list", Format("%.2f s", report.listSeconds));
    table.Row("scan", Format("%.2f s, %s read at ", report.scanSeconds, Human(report.scanReadBytes).c_str()) + Rate(report.scanReadBytes, report.scanSeconds));
    table.Row("plan (dedupe, bases, units)", Format("%.2f s", report.planSeconds));
    table.Row("dictionaries", Format("%.2f s, %s read", report.dictionarySeconds, Human(report.dictionaryReadBytes).c_str()));
    table.Row("compress and write", Format("%.2f s, %s read at ", report.writeSeconds, Human(report.writeReadBytes).c_str()) + Rate(report.writeReadBytes, report.writeSeconds) + ", " + Rate(report.distinctModuleBytes + report.distinctMetaBytes, report.writeSeconds) + " of distinct blobs");
    table.Row("finish", Format("%.2f s", report.finishSeconds));
    table.Row("total", Format("%.2f s", report.totalSeconds));
    table.Row("peak memory", "working set " + Human(report.peakWorkingSetBytes) + (report.peakCommitBytes != 0 ? ", commit " + Human(report.peakCommitBytes) : std::string()));
    return table.text;
}

VerifyReport VerifyPack(const std::filesystem::path& cacheFolder, const std::filesystem::path& packPath, const VerifyOptions& options) {
    VerifyReport report;
    report.threads = ThreadCount(options.threads);
    report.limit = options.limit;
    try {
        PackReader reader(packPath);
        if (!reader.Valid()) {
            report.error = "cannot open pack " + packPath.string() + ": " + reader.Error();
            return report;
        }
        report.packEntries = reader.Entries().size();
        const auto listStart = Clock::now();
        if (options.progress) std::fprintf(options.progress, "listing %s\n", cacheFolder.string().c_str());
        auto listing = ListFolder(cacheFolder);
        report.listSeconds = SecondsSince(listStart);
        if (!listing.ok) {
            report.error = listing.error;
            return report;
        }
        report.folderEntryFiles = listing.entries.size();
        if (options.afterList) options.afterList();
        for (const auto& entry : reader.Entries()) {
            if (!std::binary_search(listing.entries.begin(), listing.entries.end(), entry.name)) ++report.packEntriesNotInFolder;
        }
        auto names = listing.entries;
        if (options.limit != 0 && names.size() > options.limit) names.resize(static_cast<std::size_t>(options.limit));
        report.entryFiles = names.size();
        struct Item {
            std::uint64_t order = 0;
            Hash128 name{};
            const EntryRecord* record = nullptr;
        };
        std::vector<Item> items;
        items.reserve(names.size());
        for (const auto& name : names) {
            Item item;
            item.name = name;
            item.record = reader.Find(name);
            if (item.record) {
                const auto module = item.record->moduleBlob;
                if (module == NoBlob) {
                    item.order = item.record->metaBlob;
                } else {
                    const auto base = reader.Blob(module).baseBlob;
                    item.order = base == NoBlob ? module : base;
                }
                item.order += 1;
            }
            items.push_back(item);
        }
        std::stable_sort(items.begin(), items.end(), [](const Item& left, const Item& right) { return left.order < right.order; });
        std::atomic<std::size_t> next{0};
        std::atomic<std::uint64_t> matched{0};
        std::atomic<std::uint64_t> missing{0};
        std::atomic<std::uint64_t> mismatched{0};
        std::atomic<std::uint64_t> unreadable{0};
        std::atomic<std::uint64_t> checkedBytes{0};
        std::mutex failureMutex;
        const auto note = [&](const Hash128& name, const char* what) {
            std::lock_guard lock(failureMutex);
            if (report.failures.size() < ListedFailures) report.failures.push_back(EntryFileName(name) + ": " + what);
        };
        ErrorSlot errors;
        const auto verifyStart = Clock::now();
        const auto work = [&] {
            Decompressor decompressor;
            Bytes file;
            Bytes rebuilt;
            for (;;) {
                const auto begin = next.fetch_add(VerifyChunk);
                if (begin >= items.size()) return;
                const auto end = std::min(items.size(), begin + VerifyChunk);
                for (auto index = begin; index < end; ++index) {
                    const auto& item = items[index];
                    if (!ReadWholeFile(cacheFolder / EntryFileName(item.name), file)) {
                        unreadable.fetch_add(1);
                        note(item.name, "unreadable");
                        continue;
                    }
                    if (!item.record) {
                        missing.fetch_add(1);
                        note(item.name, "missing from the pack");
                        continue;
                    }
                    if (!reader.Reconstruct(*item.record, rebuilt, decompressor) || rebuilt.size() != file.size() || (!file.empty() && std::memcmp(rebuilt.data(), file.data(), file.size()) != 0)) {
                        mismatched.fetch_add(1);
                        note(item.name, "does not match");
                        continue;
                    }
                    matched.fetch_add(1);
                    checkedBytes.fetch_add(file.size());
                }
            }
        };
        const auto progress = [&] {
            if (options.progress) std::fprintf(options.progress, "verify: %llu/%zu entries matched\n", static_cast<unsigned long long>(matched.load()), items.size());
        };
        RunParallel(report.threads, errors, work, progress);
        report.verifySeconds = SecondsSince(verifyStart);
        if (errors.Failed()) {
            report.error = errors.Text();
            return report;
        }
        report.matched = matched.load();
        report.missing = missing.load();
        report.mismatched = mismatched.load();
        report.unreadable = unreadable.load();
        report.bytesChecked = checkedBytes.load();
        if (options.decodePass) {
            report.decoded = true;
            const auto blobCount = reader.BlobCount();
            std::atomic<std::size_t> nextBlob{0};
            std::atomic<std::uint64_t> decodedBytes{0};
            std::atomic<std::uint64_t> failures{0};
            const auto decodeStart = Clock::now();
            const auto decode = [&] {
                Decompressor decompressor;
                Bytes out;
                for (;;) {
                    const auto begin = nextBlob.fetch_add(DecodeChunk);
                    if (begin >= blobCount) return;
                    const auto end = std::min(blobCount, begin + DecodeChunk);
                    for (auto id = begin; id < end; ++id) {
                        if (reader.ReadBlob(static_cast<std::uint32_t>(id), out, decompressor)) {
                            decodedBytes.fetch_add(out.size());
                        } else {
                            failures.fetch_add(1);
                        }
                    }
                }
            };
            RunParallel(report.threads, errors, decode, [] {});
            report.decodeSeconds = SecondsSince(decodeStart);
            report.decodeBlobs = blobCount;
            report.decodeRawBytes = decodedBytes.load();
            report.decodeFailures = failures.load();
            if (errors.Failed()) {
                report.error = errors.Text();
                return report;
            }
        }
        report.ok = report.missing == 0 && report.mismatched == 0 && report.unreadable == 0 && report.decodeFailures == 0;
        if (!report.ok) report.error = "verification failed";
    } catch (const std::exception& exception) {
        report.ok = false;
        report.error = exception.what();
    }
    return report;
}

std::string FormatVerifyReport(const VerifyReport& report) {
    Table table;
    table.Heading("shader_cache_pack verify");
    table.Row("result", report.ok ? "ok" : "FAILED: " + report.error);
    table.Row("options", Format("threads %u, limit ", report.threads) + (report.limit == 0 ? std::string("none") : Grouped(report.limit)));
    table.Row("entry files in folder", Grouped(report.folderEntryFiles));
    table.Row("entry files checked", Grouped(report.entryFiles));
    table.Row("ok", Grouped(report.matched));
    table.Row("missing from the pack", Grouped(report.missing));
    table.Row("mismatched", Grouped(report.mismatched));
    table.Row("unreadable", Grouped(report.unreadable));
    table.Row("pack entries", Grouped(report.packEntries));
    table.Row("pack entries not in the folder", Grouped(report.packEntriesNotInFolder));
    table.Row("bytes checked", Grouped(report.bytesChecked) + " B (" + Human(report.bytesChecked) + ")");
    table.Row("list time", Format("%.2f s", report.listSeconds));
    table.Row("verify time", Format("%.2f s, %.2f GB/s", report.verifySeconds, report.verifySeconds > 0.0 ? static_cast<double>(report.bytesChecked) / 1e9 / report.verifySeconds : 0.0));
    if (report.decoded) {
        table.Row("decode pass", Grouped(report.decodeBlobs) + " blobs, " + Human(report.decodeRawBytes) + Format(" in %.2f s, %.2f GB/s, %llu failures", report.decodeSeconds, report.decodeSeconds > 0.0 ? static_cast<double>(report.decodeRawBytes) / 1e9 / report.decodeSeconds : 0.0, static_cast<unsigned long long>(report.decodeFailures)));
    }
    for (const auto& failure : report.failures) table.Row("failure", failure);
    return table.text;
}

PackStats ReadPackStats(const std::filesystem::path& packPath) {
    PackStats stats;
    try {
        PackReader reader(packPath);
        if (!reader.Valid()) {
            stats.error = "cannot open pack " + packPath.string() + ": " + reader.Error();
            return stats;
        }
        stats.fileBytes = reader.FileBytes();
        stats.dictionaries = reader.DictionaryCount();
        stats.dictionaryBytes = reader.DictionaryBytes();
        stats.blobs = reader.BlobCount();
        for (std::uint32_t id = 0; id < stats.blobs; ++id) {
            const auto blob = reader.Blob(id);
            ByteFigure* figure = &stats.rawBlobs;
            if (blob.kind == BlobKind::Meta) {
                figure = blob.dictionary != NoBlob ? &stats.metasDictionary : &stats.metas;
            } else if (blob.kind == BlobKind::Module) {
                if (blob.baseBlob != NoBlob) figure = &stats.deltaModules;
                else figure = blob.dictionary != NoBlob ? &stats.keyframeModulesDictionary : &stats.keyframeModules;
            }
            ++figure->blobs;
            figure->raw += blob.rawBytes;
            figure->stored += blob.storedBytes;
            if (blob.rawBytes != 0 && blob.rawBytes == blob.storedBytes) ++stats.storedUncompressed;
        }
        const auto entries = reader.Entries();
        stats.entries = entries.size();
        for (const auto& entry : entries) {
            stats.entryBytes += reader.Blob(entry.metaBlob).rawBytes;
            if (entry.moduleBlob == NoBlob) continue;
            ++stats.entriesWithModule;
            stats.entryBytes += reader.Blob(entry.moduleBlob).rawBytes;
        }
        stats.ok = true;
    } catch (const std::exception& exception) {
        stats.ok = false;
        stats.error = exception.what();
    }
    return stats;
}

std::string FormatPackStats(const PackStats& stats) {
    Table table;
    table.Heading("shader_cache_pack stats");
    table.Row("result", stats.ok ? "ok" : "FAILED: " + stats.error);
    table.Row("entries", Grouped(stats.entries));
    table.Row("entries with a module", Grouped(stats.entriesWithModule));
    table.Row("entry bytes", Grouped(stats.entryBytes) + " B (" + Human(stats.entryBytes) + ")");
    table.Row("blobs", Grouped(stats.blobs));
    table.Row("keyframe modules", FigureText(stats.keyframeModules));
    table.Row("keyframe modules, dictionary", FigureText(stats.keyframeModulesDictionary));
    table.Row("delta modules", FigureText(stats.deltaModules));
    table.Row("metas, no dictionary", FigureText(stats.metas));
    table.Row("metas, dictionary", FigureText(stats.metasDictionary));
    table.Row("raw blobs", FigureText(stats.rawBlobs));
    table.Row("blobs stored uncompressed", Grouped(stats.storedUncompressed));
    table.Row("dictionaries", CountBytes(stats.dictionaries, stats.dictionaryBytes));
    table.Row("pack file", Grouped(stats.fileBytes) + " B (" + Human(stats.fileBytes) + ")");
    table.Row("overall ratio (entry/pack bytes)", Ratio(stats.entryBytes, stats.fileBytes));
    return table.text;
}

}
