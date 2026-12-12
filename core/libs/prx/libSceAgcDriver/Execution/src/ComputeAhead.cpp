#include "prx/libSceAgcDriver/Execution/include/ComputeAhead.hpp"
#include "prx/libc/include/HostThread.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Shaders/ShaderRegistry.hpp"
#include "prx/libSceAgcDriver/Execution/include/PerformanceOverlay.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Pipeline.hpp"
#include "prx/libSceAgcDriver/Graphics/include/PipelinePreload.hpp"
#include "ControlFlow/RequestSerializer.hpp"
#include "Optimization/RequestMemoryView.hpp"
#include "Optimization/ResourceMaterializer.hpp"
#include "Optimization/ResourceProgram.hpp"
#include "ShaderCacheDirectory.hpp"
#include "ShaderDiskCache.hpp"
#include "RuntimeBufferDescriptors.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_set>
#include <zstd.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#ifdef __APPLE__
#include <pthread.h>
#include <sys/qos.h>
#endif

namespace AgcDriver::ComputeAhead {

namespace {

constexpr std::uint32_t RecipeMagic = 0x44484141u;
constexpr std::uint32_t RecipeFormat = 1u;
constexpr std::uint64_t MaximumTextBytes = 256ull << 20u;
constexpr std::size_t MaximumKeys = 1u << 16u;
constexpr const char* RecipeExtension = ".ahead";
constexpr const char* ProgramFolder = "programs";

static_assert(sizeof(RecipeHeader) == 88 && std::is_trivially_copyable_v<RecipeHeader>);

std::uint64_t Number(const char* name, std::uint64_t fallback, std::uint64_t maximum = std::numeric_limits<std::uint64_t>::max()) {
    const char* text = std::getenv(name);
    if (text == nullptr || *text == '\0') return fallback;
    char* end = nullptr;
    errno = 0;
    const auto value = std::strtoull(text, &end, 10);
    if (end == text || *end != '\0') throw std::runtime_error(std::string("compute ahead: ") + name + " must be a decimal integer");
    if (std::strchr(text, '-') != nullptr || errno == ERANGE || value > maximum) throw std::runtime_error(std::string("compute ahead: ") + name + " must be between 0 and " + std::to_string(maximum));
    return value;
}

bool Present(const char* name) {
    const char* text = std::getenv(name);
    return text != nullptr && *text != '\0' && std::strcmp(text, "0") != 0;
}

std::uint64_t ProcessRunId() {
    static const std::uint64_t id = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count());
    return id;
}

std::string HexName(std::uint64_t value) {
    char text[17];
    std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(value));
    return text;
}

bool ReadFile(const std::filesystem::path& path, std::vector<std::byte>& bytes) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return false;
    const auto size = file.tellg();
    if (size < 0 || static_cast<std::uint64_t>(size) > MaximumTextBytes) return false;
    bytes.resize(static_cast<std::size_t>(size));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return static_cast<bool>(file);
}

bool Valid(const RecipeHeader& header) {
    return header.magic == RecipeMagic && header.format == RecipeFormat && header.textBytes != 0 && header.textBytes <= MaximumTextBytes && header.payloadBytes != 0 && header.payloadBytes <= MaximumTextBytes;
}

bool RecordedByThisVersion(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return false;
    RecipeHeader header;
    file.read(reinterpret_cast<char*>(&header), sizeof(header));
    return file && Valid(header) && header.sourceVersion == ShaderRecompiler::ShaderDiskCache::SourceVersion();
}

std::uint64_t IdentityName(const ShaderRecompiler::PipelineIdentity& identity) {
    auto value = (identity.low ^ 0x9e3779b97f4a7c15ull) * 0xbf58476d1ce4e5b9ull;
    value = (value ^ (value >> 31u) ^ identity.high) * 0x94d049bb133111ebull;
    return value ^ (value >> 29u);
}

class Recorder {
public:
    static Recorder& Instance() {
        static auto* recorder = new Recorder();
        return *recorder;
    }

    void Submit(std::shared_ptr<const DriverDetail::OwnedRecompileRequest> request, std::uint64_t address, std::uint64_t words, ShaderRecompiler::PipelineIdentity identity, bool program) {
        const auto sequence = nextSequence.fetch_add(1, std::memory_order_relaxed);
        {
            std::lock_guard lock(mutex);
            queue.push_back({std::move(request), address, words, identity, sequence, program});
        }
        wake.notify_one();
    }

    bool Remember(std::uint64_t key) {
        std::lock_guard lock(mutex);
        if (seen.size() >= MaximumKeys) return false;
        return seen.insert(key).second;
    }

    void Flush() {
        std::unique_lock lock(mutex);
        idle.wait(lock, [&] { return queue.empty() && !writing; });
    }

private:
    struct Pending {
        std::shared_ptr<const DriverDetail::OwnedRecompileRequest> request;
        std::uint64_t address;
        std::uint64_t words;
        ShaderRecompiler::PipelineIdentity identity;
        std::uint64_t sequence;
        bool program;
    };

    Recorder() { Libc::StartHostThread([this] { run(); }).detach(); }

    void run() {
        for (;;) {
            Pending pending;
            {
                std::unique_lock lock(mutex);
                wake.wait(lock, [&] { return !queue.empty(); });
                pending = std::move(queue.front());
                queue.pop_front();
                writing = true;
            }
            try {
                write(pending);
            } catch (const std::exception& error) {
                static std::atomic<unsigned> reported{0};
                if (reported.fetch_add(1) < 4) std::fprintf(stderr, "[compute-ahead] cannot record a recipe: %s\n", error.what());
            }
            {
                std::lock_guard lock(mutex);
                writing = false;
                if (queue.empty()) idle.notify_all();
            }
        }
    }

    void write(const Pending& pending) {
        const auto recipes = Directory();
        if (recipes.empty() || ShaderRecompiler::RuntimeBufferDescriptors::SyncedRequested()) return;
        const auto directory = pending.program ? ProgramDirectory(recipes) : recipes;
        std::string programName;
        if (pending.program) {
            programName = ProgramStem(ProgramCodeKey(pending.request->request), pending.identity);
            if (RecordedByThisVersion(directory / (programName + RecipeExtension))) return;
        }
        const auto text = ShaderRecompiler::RequestSerializer{}.Serialize(pending.request->request);
        if (text.empty() || text.size() > MaximumTextBytes) return;
        RecipeHeader header;
        header.sourceVersion = ShaderRecompiler::ShaderDiskCache::SourceVersion();
        header.runId = ProcessRunId();
        header.sequence = pending.sequence;
        header.address = pending.address;
        header.words = pending.words;
        header.identityLow = pending.identity.low;
        header.identityHigh = pending.identity.high;
        const auto bytes = EncodeRecipe(header, text);
        std::error_code error;
        std::filesystem::create_directories(directory, error);
        const auto name = pending.program ? programName : HexName(ShaderRecompiler::HashBytes(std::as_bytes(std::span(text.data(), text.size()))));
        const auto path = directory / (name + RecipeExtension);
        auto temporary = directory / (name + ".tmp." + std::to_string(ProcessRunId()) + "." + std::to_string(pending.sequence));
        {
            std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
            file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
            file.close();
            if (!file) {
                std::filesystem::remove(temporary, error);
                throw std::runtime_error("cannot write " + temporary.string());
            }
        }
        std::filesystem::remove(path, error);
        error.clear();
        std::filesystem::rename(temporary, path, error);
        if (error) {
            std::error_code ignored;
            std::filesystem::remove(temporary, ignored);
            if (!std::filesystem::exists(path, ignored)) throw std::runtime_error("cannot move " + temporary.string() + ": " + error.message());
        }
        written.fetch_add(1, std::memory_order_relaxed);
    }

    std::mutex mutex;
    std::condition_variable wake;
    std::condition_variable idle;
    std::deque<Pending> queue;
    std::unordered_set<std::uint64_t> seen;
    bool writing = false;
    std::atomic<std::uint64_t> nextSequence{0};
    std::atomic<std::uint64_t> written{0};
};

class ReplayImpl final : public Replay {
public:
    ReplayImpl(VulkanDevice& device, Settings settings, std::filesystem::path directory, bool journalCovers) : device(device), settings(settings), directory(std::move(directory)), journalCovers(journalCovers), budget(settings.budgetBytes), workerCount(settings.carryover ? std::max(settings.threads, settings.carryoverThreads) : settings.threads), active(workerCount) {
        start();
    }

    ReplayImpl(VulkanDevice& device, Work given) : device(device), journalCovers(false), budget(settings.budgetBytes), workerCount(given.threads), active(given.threads), work(std::move(given)) {
        settings.threads = work->threads;
        start();
    }

    ~ReplayImpl() override {
        Cancel();
        Wait();
    }

    void Cancel() override { cancelled.store(true, std::memory_order_relaxed); }

    void Wait() override {
        for (auto& worker : workers) {
            if (worker.joinable()) worker.join();
        }
        workers.clear();
    }

    [[nodiscard]] bool Done() const override { return finished.load(std::memory_order_acquire); }

    [[nodiscard]] ReplayCounters Counters() const override {
        ReplayCounters counters;
        counters.recipes = recipes.load(std::memory_order_relaxed);
        counters.sameVersion = sameVersion.load(std::memory_order_relaxed);
        counters.undecodable = undecodable.load(std::memory_order_relaxed);
        counters.failed = failed.load(std::memory_order_relaxed);
        counters.present = present.load(std::memory_order_relaxed);
        counters.built = built.load(std::memory_order_relaxed);
        counters.identityMatched = identityMatched.load(std::memory_order_relaxed);
        counters.identityDiffered = identityDiffered.load(std::memory_order_relaxed);
        counters.pruned = pruned.load(std::memory_order_relaxed);
        counters.programs = programs.load(std::memory_order_relaxed);
        counters.programRecipes = programRecipes.load(std::memory_order_relaxed);
        counters.derived = derived.load(std::memory_order_relaxed);
        counters.duplicates = duplicates.load(std::memory_order_relaxed);
        counters.heldPeakBytes = heldPeak.load(std::memory_order_relaxed);
        counters.ms = ms.load(std::memory_order_relaxed);
        return counters;
    }

private:
    void start() {
        started = std::chrono::steady_clock::now();
        gate = work ? nullptr : Graphics::PreloadConcurrency();
        if (gate != nullptr) gate->AddWorkers(workerCount);
        workers.reserve(workerCount);
        for (unsigned index = 0; index < workerCount; ++index) workers.push_back(Libc::StartHostThread([this, index] { run(index); }));
    }

    void lowerPriority() {
#ifdef _WIN32
        if (!SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL)) std::fprintf(stderr, "[compute-ahead] thread priority not lowered (error %lu)\n", GetLastError());
#elif defined(__APPLE__)
        if (const int error = pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0); error != 0) std::fprintf(stderr, "[compute-ahead] thread priority not lowered (error %d)\n", error);
#endif
    }

    void prepare() {
        try {
            auto listed = ListRecipes(directory);
            const auto excess = ExcessRecipes(listed, settings.maxRecipes, settings.maxBytes);
            for (const auto index : excess) {
                std::error_code error;
                std::filesystem::remove(listed[index].path, error);
            }
            pruned.store(excess.size(), std::memory_order_relaxed);
            std::set<std::size_t> removed(excess.begin(), excess.end());
            std::vector<RecipeFile> kept;
            kept.reserve(listed.size());
            for (std::size_t index = 0; index < listed.size(); ++index) {
                if (!removed.contains(index)) kept.push_back(std::move(listed[index]));
            }
            if (GenericPrograms()) {
                planPrograms();
            } else {
                const auto plan = PlanReplay(kept, ShaderRecompiler::ShaderDiskCache::SourceVersion(), settings);
                for (const auto index : plan.order) order.push_back(kept[index]);
                carryover = plan.carryover;
                if (carryover != 0) std::fprintf(stderr, "[compute-ahead] this recompiler recorded no recipe yet: the %zu newest recipes of source version %016llx go first, on %u threads at normal priority (APS5_COMPUTE_AHEAD_CARRYOVER=0 turns this off)\n", carryover, static_cast<unsigned long long>(plan.fromVersion), workerCount);
            }
            if (Graphics::PreloadRequested()) arrangeForPreload();
            recipes.store(order.size(), std::memory_order_relaxed);
            std::uint64_t bytes = 0;
            std::uint64_t slow = 0;
            for (const auto& file : order) {
                bytes += file.bytes;
                if (file.header.words >= settings.slowWords) ++slow;
            }
            if (!order.empty()) std::fprintf(stderr, "[compute-ahead] %zu %s (%.1f MiB, %llu of at least %llu SPIR-V words, %llu pruned) from %s; building them ahead on %u threads, at most %.0f MiB of SPIR-V at once\n", order.size(), GenericPrograms() ? "generic programs" : "recipes", static_cast<double>(bytes) / (1024.0 * 1024.0), static_cast<unsigned long long>(slow), static_cast<unsigned long long>(settings.slowWords), static_cast<unsigned long long>(excess.size()), directory.string().c_str(), settings.threads, static_cast<double>(settings.budgetBytes) / (1024.0 * 1024.0));
        } catch (const std::exception& error) {
            std::fprintf(stderr, "[compute-ahead] cannot list %s: %s\n", directory.string().c_str(), error.what());
        }
    }

    static std::string preloadName(const RecipeFile& file) {
        return IsProgramRecipe(file.path) ? std::string(ProgramFolder) + "/" + file.path.stem().string() : file.path.stem().string();
    }

    bool coveredByJournal(const RecipeFile& file, std::uint64_t version) const {
        return !settings.sameVersion && journalCovers && file.header.sourceVersion == version && (!GenericPrograms() || IsProgramRecipe(file.path));
    }

    void planPrograms() {
        auto plan = PlanPrograms(directory, ShaderRecompiler::ShaderDiskCache::SourceVersion());
        for (const auto& path : plan.superseded) {
            std::error_code error;
            std::filesystem::remove(path, error);
        }
        for (auto& source : plan.sources) order.push_back(std::move(source.file));
        carryover = 0;
        programs.store(order.size(), std::memory_order_relaxed);
        programRecipes.store(plan.programRecipes, std::memory_order_relaxed);
        derived.store(plan.derived, std::memory_order_relaxed);
        pruned.fetch_add(plan.superseded.size(), std::memory_order_relaxed);
        if (const auto split = VulkanDevice::GenericComputeSplit(); split.active) {
            std::size_t selected = 0;
            std::size_t unreadable = 0;
            for (const auto& file : order) {
                std::vector<std::byte> bytes;
                Recipe recipe;
                try {
                    if (!ReadFile(file.path, bytes) || !DecodeRecipe(bytes, recipe)) throw std::runtime_error("unreadable");
                    const auto deserialized = ShaderRecompiler::RequestSerializer{}.Deserialize(recipe.text);
                    if (VulkanDevice::GenericComputeSelects(VulkanDevice::GenericProgramHash(deserialized.request.shader.code))) ++selected;
                } catch (const std::exception&) {
                    ++unreadable;
                }
            }
            std::fprintf(stderr, "[generic-split] bits %u residue %llu%s: generic for %zu of %zu planned programs (%zu unreadable)\n", split.bits, static_cast<unsigned long long>(split.residue), split.invert ? " inverted" : "", selected, order.size(), unreadable);
        }
        std::fprintf(stderr, "[compute-ahead] APS5_GENERIC_COMPUTE: %zu programs, one generic pipeline each: %llu from program recipes, %llu derived from one of the %llu snapshot recipes of programs without a program recipe (%llu snapshot recipes of recorded programs left out); %zu program recipes of older recompilers superseded; %zu program recipes left out as duplicates of another recipe's program address and generic pipeline (APS5_COMPUTE_AHEAD_STABLE_KEYS, kept on disk)\n", order.size(), static_cast<unsigned long long>(plan.programRecipes), static_cast<unsigned long long>(plan.derived), static_cast<unsigned long long>(plan.snapshotRecipes), static_cast<unsigned long long>(plan.coveredSnapshots), plan.superseded.size(), plan.duplicates.size());
    }

    bool claim(const ShaderRecompiler::RecompileResult& result) {
        const auto identity = Graphics::DescribedPipelineIdentity(result);
        std::lock_guard lock(claimMutex);
        if (claimed.emplace(identity.low, identity.high).second) return true;
        duplicates.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    bool comparesIdentity(const RecipeFile& file) const {
        return !GenericPrograms() || IsProgramRecipe(file.path);
    }

    void arrangeForPreload() {
        const auto version = ShaderRecompiler::ShaderDiskCache::SourceVersion();
        std::uint64_t remembered = 0;
        std::uint64_t ranked = 0;
        std::uint64_t giants = 0;
        std::uint64_t words = 0;
        std::uint64_t planned = 0;
        const auto arrange = [&](std::size_t from, std::size_t to) {
            std::vector<RecipeFile> kept;
            std::vector<Graphics::PreloadOrderItem> items;
            for (std::size_t at = from; at < to; ++at) {
                auto& file = order[at];
                if (Graphics::PreloadSkipped(preloadName(file))) {
                    ++remembered;
                    continue;
                }
                Graphics::PreloadOrderItem item;
                item.words = file.header.words;
                if (file.header.identityLow != 0 || file.header.identityHigh != 0) item.firstUse = Graphics::PreloadComputeFirstUse(file.header.identityLow, file.header.identityHigh);
                if (!coveredByJournal(file, version)) {
                    ++planned;
                    words += item.words;
                    if (item.words >= Graphics::PreloadGiantWords) ++giants;
                    if (item.firstUse) ++ranked;
                }
                items.push_back(item);
                kept.push_back(std::move(file));
            }
            std::vector<RecipeFile> arranged;
            arranged.reserve(kept.size());
            for (const auto index : Graphics::PreloadOrder(items)) arranged.push_back(std::move(kept[index]));
            return arranged;
        };
        auto first = arrange(0, carryover);
        auto rest = arrange(carryover, order.size());
        carryover = first.size();
        order = std::move(first);
        order.insert(order.end(), std::make_move_iterator(rest.begin()), std::make_move_iterator(rest.end()));
        recipes.store(order.size(), std::memory_order_relaxed);
        auto& progress = Graphics::PreloadProgressState();
        progress.Plan(planned, giants, words);
        progress.Remembered(remembered);
        std::fprintf(stderr, "[preload] compute %s: %llu to build (%llu giants of at least %llu SPIR-V words, %.1f million words), %llu in the order earlier runs first used them and the rest largest first; %llu skipped as failing in an earlier run\n", GenericPrograms() ? "programs (one generic pipeline each, APS5_GENERIC_COMPUTE)" : "recipes", static_cast<unsigned long long>(planned), static_cast<unsigned long long>(giants), static_cast<unsigned long long>(Graphics::PreloadGiantWords), static_cast<double>(words) / 1e6, static_cast<unsigned long long>(ranked), static_cast<unsigned long long>(remembered));
        std::fflush(stderr);
    }

    void replayForPreload(const RecipeFile& file, std::uint64_t version) {
        if (coveredByJournal(file, version)) {
            sameVersion.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        const Graphics::PreloadGate::Hold hold(gate, cancelled);
        const auto name = preloadName(file);
        Graphics::PreloadBegin(name);
        auto outcome = Graphics::PreloadOutcome::Refused;
        try {
            outcome = replay(file, version);
            if (outcome == Graphics::PreloadOutcome::Failed) Graphics::PreloadFailed(name, file.header.address, "the recompiler returned no shader for the recipe");
        } catch (const std::exception& error) {
            failed.fetch_add(1, std::memory_order_relaxed);
            outcome = Graphics::PreloadOutcome::Failed;
            Graphics::PreloadFailed(name, file.header.address, *error.what() != '\0' ? error.what() : "unknown error");
        }
        Graphics::PreloadEnd(name);
        Graphics::PreloadProgressState().Finish(file.header.words, outcome, std::chrono::steady_clock::now());
    }

    void run(unsigned index) {
        if (work) {
            while (!cancelled.load(std::memory_order_relaxed)) {
                const auto file = work->next();
                if (!file) break;
                recipes.fetch_add(1, std::memory_order_relaxed);
                carryOut(*file);
            }
            if (active.fetch_sub(1, std::memory_order_acq_rel) == 1) finish();
            return;
        }
        std::call_once(prepared, [&] { prepare(); });
        const bool extra = index >= settings.threads;
        bool lowered = false;
        if (carryover == 0) {
            if (extra) {
                if (gate != nullptr) gate->RemoveWorker();
                if (active.fetch_sub(1, std::memory_order_acq_rel) == 1) finish();
                return;
            }
            lowerPriority();
            lowered = true;
        }
        const auto version = ShaderRecompiler::ShaderDiskCache::SourceVersion();
        for (;;) {
            if (extra && cursor.load(std::memory_order_relaxed) >= carryover) break;
            while (!cancelled.load(std::memory_order_relaxed) && (overCommit() || yieldsToRegistration(index))) std::this_thread::sleep_for(std::chrono::milliseconds(100));
            if (cancelled.load(std::memory_order_relaxed)) break;
            const auto next = cursor.fetch_add(1, std::memory_order_relaxed);
            if (next >= order.size()) break;
            if (!lowered && next >= carryover) {
                lowerPriority();
                lowered = true;
            }
            if (Graphics::PreloadRequested()) {
                replayForPreload(order[next], version);
                continue;
            }
            try {
                static_cast<void>(replay(order[next], version));
            } catch (const std::exception& error) {
                failed.fetch_add(1, std::memory_order_relaxed);
                static std::atomic<unsigned> reported{0};
                if (reported.fetch_add(1) < 8) std::fprintf(stderr, "[compute-ahead] %s failed: %s\n", order[next].path.filename().string().c_str(), error.what());
            }
        }
        if (gate != nullptr) gate->RemoveWorker();
        if (active.fetch_sub(1, std::memory_order_acq_rel) == 1) finish();
    }

    bool yieldsToRegistration(unsigned index) const {
        if (index < std::max(1u, settings.threads / 4u)) return false;
        const auto pending = DriverDetail::RegistrationPreparationsPending();
        return pending && *pending != 0;
    }

    bool overCommit() const {
        if (settings.commitBytes == 0) return false;
        const auto bytes = ReadProcessPrivateBytes();
        return bytes && *bytes > settings.commitBytes;
    }

    void finish() {
        const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        ms.store(elapsed, std::memory_order_relaxed);
        finished.store(true, std::memory_order_release);
        if (recipes.load(std::memory_order_relaxed) == 0) return;
        const auto counters = Counters();
        std::fprintf(stderr, "[compute-ahead] %llu recipes: %llu pipelines built ahead, %llu already present, %llu recorded by this recompiler left to the journal, %llu undecodable, %llu failed, in %.0f ms on %u threads; recorded identity matched %llu and differed %llu; at most %.1f MiB of SPIR-V held\n",
                     static_cast<unsigned long long>(counters.recipes), static_cast<unsigned long long>(counters.built), static_cast<unsigned long long>(counters.present), static_cast<unsigned long long>(counters.sameVersion), static_cast<unsigned long long>(counters.undecodable), static_cast<unsigned long long>(counters.failed),
                     counters.ms, settings.threads, static_cast<unsigned long long>(counters.identityMatched), static_cast<unsigned long long>(counters.identityDiffered), static_cast<double>(counters.heldPeakBytes) / (1024.0 * 1024.0));
        if (GenericPrograms()) std::fprintf(stderr, "[compute-ahead] APS5_GENERIC_COMPUTE: %llu programs planned, %llu built, %llu already present, %llu with the generic pipeline of another program source\n", static_cast<unsigned long long>(counters.programs), static_cast<unsigned long long>(counters.built), static_cast<unsigned long long>(counters.present - std::min(counters.present, counters.duplicates)), static_cast<unsigned long long>(counters.duplicates));
    }

    struct Held {
        explicit Held(ReplayImpl& owner, std::uint64_t bytes) : owner(owner), bytes(bytes) {
            const auto now = owner.held.fetch_add(bytes, std::memory_order_relaxed) + bytes;
            auto peak = owner.heldPeak.load(std::memory_order_relaxed);
            while (peak < now && !owner.heldPeak.compare_exchange_weak(peak, now, std::memory_order_relaxed)) {}
        }
        ~Held() { owner.held.fetch_sub(bytes, std::memory_order_relaxed); }
        Held(const Held&) = delete;
        Held& operator=(const Held&) = delete;
        ReplayImpl& owner;
        std::uint64_t bytes;
    };

    Graphics::PreloadOutcome replay(const RecipeFile& file, std::uint64_t version) {
        if (coveredByJournal(file, version)) {
            sameVersion.fetch_add(1, std::memory_order_relaxed);
            return Graphics::PreloadOutcome::Refused;
        }
        std::vector<std::byte> bytes;
        Recipe recipe;
        if (!ReadFile(file.path, bytes) || !DecodeRecipe(bytes, recipe)) {
            undecodable.fetch_add(1, std::memory_order_relaxed);
            return Graphics::PreloadOutcome::Refused;
        }
        bytes = {};
        LearnSiblings(device, file);
        const auto rebuilt = Rebuild(device, recipe);
        if (rebuilt.result == nullptr) {
            failed.fetch_add(1, std::memory_order_relaxed);
            return Graphics::PreloadOutcome::Failed;
        }
        if (rebuilt.identityKnown && comparesIdentity(file)) (rebuilt.identityMatches ? identityMatched : identityDiffered).fetch_add(1, std::memory_order_relaxed);
        if (GenericPrograms()) {
            if (!IsProgramRecipe(file.path) && rebuilt.generic) static_cast<void>(WriteProgramRecipe(directory, recipe, *rebuilt.result));
            if (!claim(*rebuilt.result)) {
                present.fetch_add(1, std::memory_order_relaxed);
                return Graphics::PreloadOutcome::Stored;
            }
        }
        if (device.HasComputePipeline(*rebuilt.result)) {
            present.fetch_add(1, std::memory_order_relaxed);
            return Graphics::PreloadOutcome::Stored;
        }
        const Held held(*this, rebuilt.result->spirv.size() * sizeof(std::uint32_t));
        device.PrebuildComputePipeline(*rebuilt.result, recipe.header.address, &budget);
        built.fetch_add(1, std::memory_order_relaxed);
        return Graphics::PreloadOutcome::Compiled;
    }

    void carryOut(const RecipeFile& file) {
        WorkResult result;
        const auto begun = std::chrono::steady_clock::now();
        const auto since = [](std::chrono::steady_clock::time_point from) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count(); };
        try {
            std::vector<std::byte> bytes;
            Recipe recipe;
            if (!ReadFile(file.path, bytes) || !DecodeRecipe(bytes, recipe)) throw std::runtime_error("the recipe file cannot be read");
            bytes = {};
            LearnSiblings(device, file);
            const auto rebuilt = Rebuild(device, recipe);
            if (rebuilt.result == nullptr) throw std::runtime_error("the recompiler returned no result");
            if (rebuilt.identityKnown && comparesIdentity(file)) (rebuilt.identityMatches ? identityMatched : identityDiffered).fetch_add(1, std::memory_order_relaxed);
            if (GenericPrograms() && rebuilt.generic && work->compile && !IsProgramRecipe(file.path)) static_cast<void>(WriteProgramRecipe(file.path.parent_path(), recipe, *rebuilt.result));
            const auto& shader = *rebuilt.result;
            result.words = shader.spirv.size();
            result.identity = Graphics::DescribedPipelineIdentity(shader);
            result.pipelines = device.StoreComputePipelines(shader, false);
            result.rebuildMs = since(begun);
            const bool compile = work->compile && result.pipelines.present != result.pipelines.wanted;
            result.avoided = compile && work->mayCompile && !work->mayCompile(file, result.identity);
            if (compile && !result.avoided) {
                const Held noted(*this, shader.spirv.size() * sizeof(std::uint32_t));
                const auto compiling = std::chrono::steady_clock::now();
                result.pipelines = device.StoreComputePipelines(shader, true);
                result.compileMs = since(compiling);
            }
            (result.pipelines.present == result.pipelines.wanted ? present : built).fetch_add(1, std::memory_order_relaxed);
        } catch (const std::exception& error) {
            failed.fetch_add(1, std::memory_order_relaxed);
            result.error = error.what();
            if (result.error.empty()) result.error = "unknown error";
        }
        if (work->finished) work->finished(file, result);
    }

    VulkanDevice& device;
    Settings settings;
    std::filesystem::path directory;
    bool journalCovers;
    CompileBudget budget;
    unsigned workerCount;
    std::size_t carryover = 0;
    std::vector<std::thread> workers;
    std::once_flag prepared;
    std::vector<RecipeFile> order;
    std::atomic<std::size_t> cursor{0};
    std::atomic<unsigned> active;
    std::atomic<bool> finished{false};
    std::atomic<bool> cancelled{false};
    std::chrono::steady_clock::time_point started;
    std::atomic<std::uint64_t> recipes{0}, sameVersion{0}, undecodable{0}, failed{0}, present{0}, built{0}, identityMatched{0}, identityDiffered{0}, pruned{0}, programs{0}, programRecipes{0}, derived{0}, duplicates{0};
    std::mutex claimMutex;
    std::set<std::pair<std::uint64_t, std::uint64_t>> claimed;
    std::atomic<std::uint64_t> held{0}, heldPeak{0};
    std::atomic<double> ms{0};
    std::optional<Work> work;
    Graphics::PreloadGate* gate = nullptr;
};

}

Settings ReadSettings() {
    Settings settings;
    settings.enabled = !Present("APS5_NO_COMPUTE_AHEAD");
    settings.minimumWords = Number("APS5_COMPUTE_AHEAD_WORDS", settings.minimumWords);
    settings.threads = static_cast<unsigned>(Number("APS5_COMPUTE_AHEAD_THREADS", std::max(1u, std::thread::hardware_concurrency() / 2u), std::numeric_limits<unsigned>::max()));
    settings.budgetBytes = Number("APS5_COMPUTE_AHEAD_MIB", settings.budgetBytes >> 20u, std::numeric_limits<std::uint64_t>::max() >> 20u) << 20u;
    settings.slowWords = Number("APS5_COMPUTE_AHEAD_SLOW_WORDS", settings.slowWords);
    settings.maxRecipes = Number("APS5_COMPUTE_AHEAD_MAX_RECIPES", settings.maxRecipes);
    settings.maxBytes = Number("APS5_COMPUTE_AHEAD_MAX_MIB", settings.maxBytes >> 20u, std::numeric_limits<std::uint64_t>::max() >> 20u) << 20u;
    settings.sameVersion = Present("APS5_COMPUTE_AHEAD_SAME_VERSION");
    settings.carryover = Number("APS5_COMPUTE_AHEAD_CARRYOVER", 1, 1) != 0;
    settings.carryoverRecipes = Number("APS5_COMPUTE_AHEAD_CARRYOVER_MAX", settings.carryoverRecipes);
    settings.carryoverThreads = static_cast<unsigned>(Number("APS5_COMPUTE_AHEAD_CARRYOVER_THREADS", std::max(settings.threads, std::thread::hardware_concurrency() * 3u / 4u), std::numeric_limits<unsigned>::max()));
    const auto physical = ReadPhysicalMemoryBytes();
    settings.commitBytes = Number("APS5_COMPUTE_AHEAD_COMMIT_GB", physical ? *physical / 2 >> 30u : std::numeric_limits<std::uint64_t>::max() >> 30u, std::numeric_limits<std::uint64_t>::max() >> 30u) << 30u;
    return settings;
}

const Settings& CurrentSettings() {
    static const Settings settings = ReadSettings();
    return settings;
}

std::vector<std::byte> EncodeRecipe(const RecipeHeader& source, std::string_view text) {
    std::vector<std::byte> payload(ZSTD_compressBound(text.size()));
    const auto compressed = ZSTD_compress(payload.data(), payload.size(), text.data(), text.size(), 3);
    if (ZSTD_isError(compressed)) throw std::runtime_error(std::string("compute ahead: cannot compress a recipe: ") + ZSTD_getErrorName(compressed));
    payload.resize(compressed);
    auto header = source;
    header.magic = RecipeMagic;
    header.format = RecipeFormat;
    header.textBytes = text.size();
    header.payloadBytes = payload.size();
    header.payloadHash = ShaderRecompiler::HashBytes(payload);
    std::vector<std::byte> out(sizeof(header) + payload.size());
    std::memcpy(out.data(), &header, sizeof(header));
    std::memcpy(out.data() + sizeof(header), payload.data(), payload.size());
    return out;
}

bool DecodeRecipeHeader(std::span<const std::byte> bytes, RecipeHeader& header) {
    if (bytes.size() < sizeof(RecipeHeader)) return false;
    std::memcpy(&header, bytes.data(), sizeof(header));
    return Valid(header) && bytes.size() - sizeof(header) == header.payloadBytes;
}

bool DecodeRecipe(std::span<const std::byte> bytes, Recipe& recipe) {
    if (!DecodeRecipeHeader(bytes, recipe.header)) return false;
    const auto payload = bytes.subspan(sizeof(RecipeHeader));
    if (ShaderRecompiler::HashBytes(payload) != recipe.header.payloadHash) return false;
    recipe.text.resize(static_cast<std::size_t>(recipe.header.textBytes));
    const auto size = ZSTD_decompress(recipe.text.data(), recipe.text.size(), payload.data(), payload.size());
    return !ZSTD_isError(size) && size == recipe.text.size();
}

std::vector<RecipeFile> ListRecipes(const std::filesystem::path& directory) {
    std::vector<RecipeFile> files;
    std::error_code error;
    for (std::filesystem::directory_iterator it(directory, error), end; !error && it != end; it.increment(error)) {
        if (it->path().extension() != RecipeExtension) continue;
        RecipeFile file;
        file.path = it->path();
        std::ifstream stream(file.path, std::ios::binary);
        std::vector<std::byte> head(sizeof(RecipeHeader));
        stream.read(reinterpret_cast<char*>(head.data()), static_cast<std::streamsize>(head.size()));
        const auto size = std::filesystem::file_size(file.path, error);
        if (!stream || error) {
            error.clear();
            continue;
        }
        std::memcpy(&file.header, head.data(), sizeof(file.header));
        if (!Valid(file.header) || size != sizeof(RecipeHeader) + file.header.payloadBytes) continue;
        file.bytes = size;
        files.push_back(std::move(file));
    }
    return files;
}

std::vector<std::size_t> ReplayOrder(std::span<const RecipeFile> files, std::uint64_t slowWords) {
    std::vector<std::size_t> slow;
    std::vector<std::size_t> rest;
    for (std::size_t index = 0; index < files.size(); ++index) (files[index].header.words >= slowWords ? slow : rest).push_back(index);
    const auto newest = [&](std::size_t left, std::size_t right) {
        const auto& a = files[left].header;
        const auto& b = files[right].header;
        if (a.runId != b.runId) return a.runId > b.runId;
        if (a.sequence != b.sequence) return a.sequence < b.sequence;
        return files[left].path < files[right].path;
    };
    std::ranges::sort(slow, [&](std::size_t left, std::size_t right) {
        const auto& a = files[left].header;
        const auto& b = files[right].header;
        if (a.words != b.words) return a.words > b.words;
        return newest(left, right);
    });
    std::ranges::sort(rest, newest);
    slow.insert(slow.end(), rest.begin(), rest.end());
    return slow;
}

ReplayPlan PlanReplay(std::span<const RecipeFile> files, std::uint64_t version, const Settings& settings) {
    ReplayPlan plan;
    const auto newer = [&](std::size_t left, std::size_t right) {
        const auto& a = files[left].header;
        const auto& b = files[right].header;
        if (a.runId != b.runId) return a.runId > b.runId;
        if (a.sequence != b.sequence) return a.sequence < b.sequence;
        return files[left].path < files[right].path;
    };
    std::vector<bool> first(files.size(), false);
    const bool recorded = std::ranges::any_of(files, [&](const RecipeFile& file) { return file.header.sourceVersion == version; });
    if (settings.carryover && settings.carryoverRecipes != 0 && !recorded && !files.empty()) {
        std::size_t newest = 0;
        for (std::size_t index = 1; index < files.size(); ++index) {
            if (newer(index, newest)) newest = index;
        }
        plan.fromVersion = files[newest].header.sourceVersion;
        std::vector<std::size_t> previous;
        for (std::size_t index = 0; index < files.size(); ++index) {
            if (files[index].header.sourceVersion == plan.fromVersion) previous.push_back(index);
        }
        std::ranges::sort(previous, newer);
        if (previous.size() > settings.carryoverRecipes) previous.resize(static_cast<std::size_t>(settings.carryoverRecipes));
        for (const auto index : previous) first[index] = true;
        plan.order = std::move(previous);
        plan.carryover = plan.order.size();
    }
    for (const auto index : ReplayOrder(files, settings.slowWords)) {
        if (!first[index]) plan.order.push_back(index);
    }
    return plan;
}

std::vector<std::size_t> ExcessRecipes(std::span<const RecipeFile> files, std::uint64_t maxRecipes, std::uint64_t maxBytes) {
    std::vector<std::size_t> order(files.size());
    for (std::size_t index = 0; index < order.size(); ++index) order[index] = index;
    std::ranges::sort(order, [&](std::size_t left, std::size_t right) {
        const auto& a = files[left].header;
        const auto& b = files[right].header;
        if (a.runId != b.runId) return a.runId > b.runId;
        if (a.sequence != b.sequence) return a.sequence < b.sequence;
        return files[left].path < files[right].path;
    });
    std::vector<std::size_t> excess;
    std::set<std::tuple<std::uint64_t, std::uint64_t, std::uint64_t>> kept;
    std::uint64_t count = 0;
    std::uint64_t bytes = 0;
    for (const auto index : order) {
        const auto& header = files[index].header;
        const bool identified = header.identityLow != 0 || header.identityHigh != 0;
        if (identified && !kept.emplace(header.sourceVersion, header.identityLow, header.identityHigh).second) {
            excess.push_back(index);
            continue;
        }
        if (count >= maxRecipes || bytes + files[index].bytes > maxBytes) {
            excess.push_back(index);
            continue;
        }
        ++count;
        bytes += files[index].bytes;
    }
    std::ranges::sort(excess);
    return excess;
}

std::filesystem::path Directory() {
    const auto root = ShaderRecompiler::ShaderCacheDirectory();
    if (root.empty() || !ShaderRecompiler::ShaderDiskCache::Enabled()) return {};
    auto directory = root / "compute-ahead";
#ifdef _WIN32
    std::error_code error;
    const auto native = ShaderRecompiler::NativeCachePath_nid_no_patch(directory, error);
    if (error) return directory;
    return native;
#else
    return directory;
#endif
}

std::filesystem::path ProgramDirectory(const std::filesystem::path& recipes) {
    return recipes.empty() ? recipes : recipes / ProgramFolder;
}

bool GenericPrograms() {
    return ShaderRecompiler::GenericComputeRequested();
}

bool IsProgramRecipe(const std::filesystem::path& path) {
    return path.parent_path().filename() == ProgramFolder && ProgramStemCodeKey(path.stem().string()).has_value();
}

std::uint64_t ProgramCodeKey(const ShaderRecompiler::RecompileRequest& request) {
    std::vector<std::uint64_t> key;
    ShaderRecompiler::BuildPreparedShaderKey(request, key);
    key.push_back((request.context.convertedSamples ? 1u : 0u) | (request.context.layerRowSamples ? 2u : 0u) | (ShaderRecompiler::UnsignedPacked32ModesWanted(request.context) ? 4u : 0u));
    auto hash = ShaderRecompiler::HashBytes(std::as_bytes(std::span(key)));
    hash = ShaderRecompiler::HashBytes(std::as_bytes(request.shader.code), hash);
    if (!StableProgramKeys()) return ShaderRecompiler::HashBytes(request.shader.header, hash);
    std::vector<std::byte> header(request.shader.header.begin(), request.shader.header.end());
    const auto base = request.shader.headerAddress;
    const auto end = base + header.size();
    for (std::size_t offset = 0; base != 0 && offset + sizeof(std::uint64_t) <= header.size(); offset += sizeof(std::uint64_t)) {
        std::uint64_t word = 0;
        std::memcpy(&word, header.data() + offset, sizeof(word));
        if (word < base || word > end) continue;
        word = (word - base) | (std::uint64_t{1} << 63u);
        std::memcpy(header.data() + offset, &word, sizeof(word));
    }
    return ShaderRecompiler::HashBytes(header, hash);
}

bool StableProgramKeys() {
    static const bool enabled = Present("APS5_COMPUTE_AHEAD_STABLE_KEYS");
    return enabled;
}

std::string ProgramStem(std::uint64_t codeKey, const ShaderRecompiler::PipelineIdentity& identity) {
    return HexName(codeKey) + "-" + HexName(IdentityName(identity));
}

std::optional<std::uint64_t> ProgramStemCodeKey(std::string_view stem) {
    if (stem.size() != 33 || stem[16] != '-') return std::nullopt;
    const auto hex = [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); };
    if (!std::ranges::all_of(stem.substr(0, 16), hex) || !std::ranges::all_of(stem.substr(17), hex)) return std::nullopt;
    return std::strtoull(std::string(stem.substr(0, 16)).c_str(), nullptr, 16);
}

ProgramPlan PlanPrograms(const std::filesystem::path& recipes, std::uint64_t version) {
    ProgramPlan plan;
    const auto newer = [](const RecipeFile& a, const RecipeFile& b) {
        if (a.header.runId != b.header.runId) return a.header.runId > b.header.runId;
        if (a.header.sequence != b.header.sequence) return a.header.sequence < b.header.sequence;
        return a.path < b.path;
    };
    std::map<std::uint64_t, std::vector<RecipeFile>> byCode;
    for (auto& file : ListRecipes(ProgramDirectory(recipes))) {
        const auto code = ProgramStemCodeKey(file.path.stem().string());
        if (code) byCode[*code].push_back(std::move(file));
    }
    std::set<std::uint64_t> covered;
    for (auto& [code, files] : byCode) {
        std::ranges::sort(files, newer);
        const auto current = std::ranges::find_if(files, [&](const RecipeFile& file) { return file.header.sourceVersion == version; });
        const auto chosen = current != files.end() ? version : files.front().header.sourceVersion;
        for (auto& file : files) {
            if (file.header.sourceVersion != chosen) {
                plan.superseded.push_back(file.path);
                continue;
            }
            covered.insert(file.header.address);
            ProgramSource source;
            source.name = std::string(ProgramFolder) + "/" + file.path.stem().string();
            source.program = true;
            source.file = std::move(file);
            plan.sources.push_back(std::move(source));
            ++plan.programRecipes;
        }
    }
    if (StableProgramKeys()) {
        std::map<std::tuple<std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t>, std::size_t> kept;
        std::vector<ProgramSource> unique;
        unique.reserve(plan.sources.size());
        for (auto& source : plan.sources) {
            const auto& header = source.file.header;
            const auto key = std::tuple{header.address, header.identityLow, header.identityHigh, header.sourceVersion, header.words};
            const auto found = kept.find(key);
            if (found == kept.end()) {
                kept.emplace(key, unique.size());
                unique.push_back(std::move(source));
                continue;
            }
            auto& held = unique[found->second];
            if (newer(source.file, held.file)) std::swap(held, source);
            plan.duplicates.push_back(source.file.path);
        }
        plan.programRecipes -= plan.duplicates.size();
        plan.sources = std::move(unique);
    }
    std::map<std::uint64_t, RecipeFile> byAddress;
    for (auto& file : ListRecipes(recipes)) {
        if (covered.contains(file.header.address)) {
            ++plan.coveredSnapshots;
            continue;
        }
        ++plan.snapshotRecipes;
        auto [found, inserted] = byAddress.try_emplace(file.header.address, file);
        if (!inserted && newer(file, found->second)) found->second = std::move(file);
    }
    for (auto& [address, file] : byAddress) {
        ProgramSource source;
        source.name = file.path.stem().string();
        source.file = std::move(file);
        plan.sources.push_back(std::move(source));
        ++plan.derived;
    }
    OrderPrograms(plan.sources);
    return plan;
}

void OrderPrograms(std::vector<ProgramSource>& sources) {
    std::vector<Graphics::PreloadOrderItem> items;
    items.reserve(sources.size());
    for (const auto& source : sources) {
        Graphics::PreloadOrderItem item;
        item.words = source.file.header.words;
        if (source.file.header.identityLow != 0 || source.file.header.identityHigh != 0) item.firstUse = Graphics::PreloadComputeFirstUse(source.file.header.identityLow, source.file.header.identityHigh);
        items.push_back(item);
    }
    std::vector<ProgramSource> ordered;
    ordered.reserve(sources.size());
    for (const auto index : Graphics::PreloadOrder(items)) ordered.push_back(std::move(sources[index]));
    sources = std::move(ordered);
}

std::function<bool(const ShaderRecompiler::PipelineIdentity&)> ProgramJournalFilter(const std::filesystem::path& recipes, std::uint64_t version) {
    auto identities = std::make_shared<std::set<std::pair<std::uint64_t, std::uint64_t>>>();
    for (const auto& file : ListRecipes(ProgramDirectory(recipes))) {
        if (file.header.sourceVersion == version && ProgramStemCodeKey(file.path.stem().string())) identities->emplace(file.header.identityLow, file.header.identityHigh);
    }
    return [identities](const ShaderRecompiler::PipelineIdentity& identity) { return identities->contains({identity.low, identity.high}); };
}

bool WriteProgramRecipe(const std::filesystem::path& recipes, const Recipe& recipe, const ShaderRecompiler::RecompileResult& generic) {
    try {
        const auto directory = ProgramDirectory(recipes);
        if (directory.empty()) return false;
        const auto deserialized = ShaderRecompiler::RequestSerializer{}.Deserialize(recipe.text);
        const auto identity = Graphics::DescribedPipelineIdentity(generic);
        const auto name = ProgramStem(ProgramCodeKey(deserialized.request), identity);
        const auto path = directory / (name + RecipeExtension);
        if (RecordedByThisVersion(path)) return false;
        auto header = recipe.header;
        header.sourceVersion = ShaderRecompiler::ShaderDiskCache::SourceVersion();
        header.runId = ProcessRunId();
        header.words = generic.spirv.size();
        header.identityLow = identity.low;
        header.identityHigh = identity.high;
        const auto bytes = EncodeRecipe(header, recipe.text);
        std::error_code error;
        std::filesystem::create_directories(directory, error);
        if (!ShaderRecompiler::WriteFileAtomically(path, bytes)) throw std::runtime_error("cannot write " + path.string());
        return true;
    } catch (const std::exception& error) {
        static std::atomic<unsigned> reported{0};
        if (reported.fetch_add(1) < 4) std::fprintf(stderr, "[compute-ahead] cannot record a program recipe: %s\n", error.what());
        return false;
    }
}

bool ShouldRecord(std::uint64_t key, const ShaderRecompiler::RecompileResult& result, bool generic) {
    const auto& settings = CurrentSettings();
    const auto words = result.spirv.size();
    if (GenericPrograms() && generic) {
        if (!settings.enabled || words == 0) return false;
        const auto identity = Graphics::DescribedPipelineIdentity(result);
        return Recorder::Instance().Remember(IdentityName(identity) ^ 0x70726f6772616d00ull);
    }
    if (!settings.enabled || words < settings.minimumWords || words == 0) return false;
    const auto identity = Graphics::DescribedPipelineIdentity(result);
    auto variant = (key ^ identity.low) * 0x9e3779b97f4a7c15ull;
    variant = (variant ^ (variant >> 29u) ^ identity.high) * 0xc2b2ae3d27d4eb4full;
    return Recorder::Instance().Remember(variant ^ (variant >> 31u));
}

void Record(std::shared_ptr<const DriverDetail::OwnedRecompileRequest> request, std::uint64_t address, const ShaderRecompiler::RecompileResult& result, bool generic) {
    if (request == nullptr) return;
    Recorder::Instance().Submit(std::move(request), address, result.spirv.size(), Graphics::DescribedPipelineIdentity(result), GenericPrograms() && generic);
}

void Flush() {
    Recorder::Instance().Flush();
}

namespace {

template<typename TAttempt>
auto WithRequestRetries(ShaderRecompiler::RecompileRequest& request, TAttempt&& attempt) {
    for (unsigned tried = 0;; ++tried) {
        try {
            return attempt(request);
        } catch (const ShaderRecompiler::NanSpeculationRetry&) {
            if (tried != 0) throw;
        } catch (const ShaderRecompiler::ConvertedSampleRequired&) {
            if (request.context.convertedSamples) throw;
            request.context.convertedSamples = true;
        } catch (const ShaderRecompiler::UnsignedPacked32ModesRequired&) {
            if (ShaderRecompiler::UnsignedPacked32ModesWanted(request.context)) throw;
            ShaderRecompiler::NoteUnsignedPacked32ModeRetry();
            request.context.unsignedPacked32Modes = true;
        } catch (const ShaderRecompiler::LayerRowSamplesRequired&) {
            if (request.context.layerRowSamples) throw;
            request.context.layerRowSamples = true;
        }
    }
}

class SiblingLearning {
public:
    static SiblingLearning& Instance() {
        static auto* learning = new SiblingLearning();
        return *learning;
    }

    void Learn(const VulkanDevice& device, const RecipeFile& file) {
        const auto directory = file.path.parent_path();
        std::once_flag* flag = nullptr;
        std::vector<std::filesystem::path> siblings;
        {
            std::lock_guard lock(mutex);
            auto& index = indexes[directory];
            if (!index.listed) {
                for (auto& listed : ListRecipes(directory)) index.byAddress[listed.header.address].push_back(std::move(listed.path));
                index.listed = true;
            }
            auto& slot = index.learned[file.header.address];
            if (slot == nullptr) slot = std::make_unique<std::once_flag>();
            flag = slot.get();
            if (const auto found = index.byAddress.find(file.header.address); found != index.byAddress.end()) siblings = found->second;
        }
        std::call_once(*flag, [&] {
            for (const auto& path : siblings) {
                try {
                    std::vector<std::byte> bytes;
                    Recipe recipe;
                    if (!ReadFile(path, bytes) || !DecodeRecipe(bytes, recipe)) continue;
                    LearnRecipe(device, recipe);
                } catch (const std::exception&) {
                }
            }
        });
    }

private:
    struct Index {
        bool listed = false;
        std::map<std::uint64_t, std::vector<std::filesystem::path>> byAddress;
        std::map<std::uint64_t, std::unique_ptr<std::once_flag>> learned;
    };

    std::mutex mutex;
    std::map<std::filesystem::path, Index> indexes;
};

}

void LearnRequest(ShaderRecompiler::RecompileRequest request) {
    WithRequestRetries(request, [](const ShaderRecompiler::RecompileRequest& attempt) {
        ShaderRecompiler::RequestMemoryView memory(attempt.context.memory);
        const auto runtime = memory.MakeRuntime(attempt.context.userData, attempt.shader.codeAddress);
        const auto capture = ShaderRecompiler::CaptureResources(attempt, runtime);
        ShaderRecompiler::LearnRuntimeBuffers(attempt, *capture);
    });
}

void LearnRecipe(const VulkanDevice& device, const Recipe& recipe) {
    const auto deserialized = ShaderRecompiler::RequestSerializer{}.Deserialize(recipe.text);
    auto request = deserialized.request;
    static_cast<void>(VulkanDevice::GenericComputeFor(request.shader.code, request.shader.codeAddress != 0 ? request.shader.codeAddress : recipe.header.address));
    request.target = device.ComputeTarget(request.context.waveSize, 0, request.shader.code);
    if (!request.target.runtimeBufferFields) return;
    LearnRequest(request);
}

void LearnSiblings(const VulkanDevice& device, const RecipeFile& file) {
    if (!ShaderRecompiler::RuntimeBufferDescriptors::LearnedRequested()) return;
    SiblingLearning::Instance().Learn(device, file);
}

std::shared_ptr<const ShaderRecompiler::RecompileResult> MaterializeRequest(ShaderRecompiler::RecompileRequest request) {
    return WithRequestRetries(request, [](const ShaderRecompiler::RecompileRequest& attempt) {
        const auto handle = ShaderRecompiler::PrepareShader(attempt);
        const auto invocation = ShaderRecompiler::PreparedShaderInvocation::TryCreate(attempt, handle);
        if (!invocation.has_value()) throw std::runtime_error("the request does not match its prepared shader");
        ShaderRecompiler::RequestMemoryView memory(attempt.context.memory);
        const auto runtime = memory.MakeRuntime(attempt.context.userData, attempt.shader.codeAddress);
        const auto capture = invocation->Capture(runtime);
        return invocation->Materialize(*capture);
    });
}

Rebuilt Rebuild(const VulkanDevice& device, const Recipe& recipe) {
    const auto deserialized = ShaderRecompiler::RequestSerializer{}.Deserialize(recipe.text);
    auto request = deserialized.request;
    static_cast<void>(VulkanDevice::GenericComputeFor(request.shader.code, request.shader.codeAddress != 0 ? request.shader.codeAddress : recipe.header.address));
    request.target = device.ComputeTarget(request.context.waveSize, 0, request.shader.code);
    Rebuilt rebuilt;
    rebuilt.generic = request.target.genericCompute;
    rebuilt.result = MaterializeRequest(request);
    if (rebuilt.result != nullptr && recipe.header.sourceVersion == ShaderRecompiler::ShaderDiskCache::SourceVersion()) {
        const auto identity = Graphics::DescribedPipelineIdentity(*rebuilt.result);
        rebuilt.identityKnown = true;
        rebuilt.identityMatches = identity.low == recipe.header.identityLow && identity.high == recipe.header.identityHigh;
    }
    return rebuilt;
}

std::shared_ptr<Replay> StartReplay(VulkanDevice& device, const Settings& settings, const std::filesystem::path& directory, bool journalCovers) {
    if (!settings.enabled || settings.threads == 0 || directory.empty()) return nullptr;
    std::error_code error;
    if (!std::filesystem::is_directory(directory, error)) return nullptr;
    return std::make_shared<ReplayImpl>(device, settings, directory, journalCovers);
}

std::shared_ptr<Replay> StartWork(VulkanDevice& device, Work work) {
    if (work.threads == 0) throw std::runtime_error("compute ahead: work needs at least one thread");
    return std::make_shared<ReplayImpl>(device, std::move(work));
}

}
