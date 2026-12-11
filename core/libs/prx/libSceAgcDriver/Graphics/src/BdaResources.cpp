#include "prx/libSceAgcDriver/Graphics/include/BdaResources.hpp"
#include "prx/libSceAgcDriver/Graphics/include/BufferPool.hpp"
#include "prx/libSceAgcDriver/Graphics/include/LeanShaderVariant.hpp"
#include "prx/libSceAgcDriver/Graphics/include/SpirvStoreProof.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/RuntimeSwitches.hpp"
#include "prx/libSceAgcDriver/Graphics/include/TextureService.hpp"
#include "prx/libSceAgcDriver/Execution/include/Mutex.hpp"
#include "prx/libSceAgcDriver/Graphics/include/MultisampleTarget.hpp"
#include "ImageTableAbi.hpp"
#include "RuntimeImageDescriptors.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/ProfileOutput.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <list>
#include <map>
#include <mutex>
#include <optional>
#include <iomanip>
#include <span>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace AgcDriver::Graphics {

namespace {

constexpr VkMemoryPropertyFlags TableMemory = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
constexpr std::int64_t TableRetryMs = 1000;

struct TableMemoryTally {
    std::atomic<std::uint64_t> deviceTables{0};
    std::atomic<std::uint64_t> deviceBytes{0};
    std::atomic<std::uint64_t> hostTables{0};
    std::atomic<std::uint64_t> hostBytes{0};
    std::atomic<std::uint64_t> deviceMade{0};
    std::atomic<std::uint64_t> hostMade{0};
    std::atomic<std::uint64_t> madeBytes{0};
    std::atomic<std::uint64_t> unavailable{0};
    std::atomic<std::uint64_t> refused{0};
    std::atomic<std::uint64_t> failed{0};
    std::atomic<std::uint64_t> cpuCopyBytes{0};
    std::atomic<std::uint64_t> pageIndexed{0};
    std::atomic<std::uint64_t> pageUnindexed{0};
    std::atomic<std::int64_t> retryAt{0};
    std::atomic<std::uint64_t> type{0};
    std::atomic<BdaResources::TableMemoryFault> fault{BdaResources::TableMemoryFault::None};
};

TableMemoryTally& TableMemoryTallies() {
    static TableMemoryTally tally;
    return tally;
}

bool deviceTablesEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_BDA_TABLE_DEVICE_LOCAL");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    return enabled;
}

std::optional<std::uint32_t> deviceTableType(const Context& context) {
    for (std::uint32_t type = 0; type < context.memory.memoryTypeCount; ++type) {
        if ((context.memory.memoryTypes[type].propertyFlags & TableMemory) == TableMemory) return type;
    }
    return std::nullopt;
}

std::shared_ptr<Buffer> deviceTableBuffer(const Context& context, std::size_t bytes) {
    if (!deviceTablesEnabled()) return nullptr;
    auto& tally = TableMemoryTallies();
    const auto fault = tally.fault.load(std::memory_order_relaxed);
    const auto type = fault == BdaResources::TableMemoryFault::NoType ? std::nullopt : deviceTableType(context);
    if (!type.has_value()) {
        tally.unavailable.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    const auto heap = context.memory.memoryTypes[*type].heapIndex;
    tally.type.store((*type + 1u) | heap << 8u | (context.memory.memoryHeaps[heap].size >> 20u) << 16u, std::memory_order_relaxed);
    const auto nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    if (nowMs < tally.retryAt.load(std::memory_order_relaxed)) {
        tally.refused.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    try {
        Require(fault != BdaResources::TableMemoryFault::AllocationFails, "a test refuses the allocation");
        auto buffer = fault == BdaResources::TableMemoryFault::NoHeadroom ? nullptr : Buffer::WithinDeviceLocalHeadroom(context, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, TableMemory);
        if (buffer == nullptr) {
            tally.retryAt.store(nowMs + TableRetryMs, std::memory_order_relaxed);
            tally.refused.fetch_add(1, std::memory_order_relaxed);
        }
        return buffer;
    } catch (const std::exception& error) {
        tally.retryAt.store(nowMs + TableRetryMs, std::memory_order_relaxed);
        if (tally.failed.fetch_add(1, std::memory_order_relaxed) < 4) std::fprintf(stderr, "[bda-table] no device-local memory for an address table of %zu bytes: %s; it is made in host memory\n", bytes, error.what());
        return nullptr;
    }
}

bool arenaEnabled() {
    const char* text = std::getenv("APS5_BDA_ARENA");
    return text != nullptr && std::strtoul(text, nullptr, 0) != 0u;
}

bool profileDraw() {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    return profile;
}

struct ArenaSurvey {
    std::uint32_t entry = 0;
    std::uint64_t largest = 0;
    std::uint64_t begin = 0;
    std::uint64_t second = 0;
    std::uint64_t readable = 0;
    std::uint32_t readableRanges = 0;
    std::uint32_t half = 0;
    std::uint32_t most = 0;
};

ArenaSurvey surveyArena(std::span<const ShaderRecompiler::BdaAbi::Range> ranges, bool sizes) {
    namespace Abi = ShaderRecompiler::BdaAbi;
    ArenaSurvey survey;
    std::vector<std::uint64_t> spans;
    for (std::size_t index = 0; index < ranges.size(); ++index) {
        const auto& range = ranges[index];
        if ((range.permissions & Abi::Read) == 0u || range.end <= range.begin) continue;
        const auto span = range.end - range.begin;
        survey.readable += span;
        ++survey.readableRanges;
        if (sizes) spans.push_back(span);
        if ((range.permissions & Abi::Spill) != 0u || range.deviceAddress == 0u || range.end > (~std::uint64_t{0} << 32u) || span > (std::uint64_t{1} << 62u)) continue;
        if (span <= survey.largest) {
            survey.second = std::max(survey.second, span);
            continue;
        }
        survey.second = survey.largest;
        survey.largest = span;
        survey.begin = range.begin;
        survey.entry = static_cast<std::uint32_t>(index + 1u);
    }
    if (!spans.empty()) {
        std::ranges::sort(spans, std::greater<>());
        std::uint64_t covered = 0;
        for (std::size_t index = 0; index < spans.size(); ++index) {
            covered += spans[index];
            if (survey.half == 0u && covered * 2u >= survey.readable) survey.half = static_cast<std::uint32_t>(index + 1u);
            if (covered * 10u >= survey.readable * 9u) {
                survey.most = static_cast<std::uint32_t>(index + 1u);
                break;
            }
        }
    }
    return survey;
}

struct ArenaTally {
    std::mutex mutex;
    std::uint64_t builds = 0;
    double shareSum = 0.0;
    double shareMin = 1.0;
    ArenaSurvey last;
    std::uint32_t lastRanges = 0;
    std::map<std::uint64_t, std::array<std::uint64_t, 4>> programs;
};

ArenaTally& ArenaTallies() {
    static ArenaTally tally;
    return tally;
}

bool sampledArenaSizes() {
    static const bool sampled = [] {
        const char* text = std::getenv("APS5_SAMPLED_BDA_ARENA_SIZES");
        return text != nullptr && text[0] != '\0' && text[0] != '0';
    }();
    return sampled;
}

bool sizeArenaNow() {
    if (!profileDraw()) return false;
    if (!sampledArenaSizes()) return true;
    static std::atomic<std::int64_t> nextSizing{0};
    const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    auto due = nextSizing.load(std::memory_order_relaxed);
    return now >= due && nextSizing.compare_exchange_strong(due, now + 1000, std::memory_order_relaxed);
}

std::uint32_t arenaEntry(std::span<const ShaderRecompiler::BdaAbi::Range> ranges, bool arena) {
    if (!arena && !profileDraw()) return 0u;
    const bool sized = sizeArenaNow();
    if (!arena && !sized && sampledArenaSizes()) return 0u;
    const auto survey = surveyArena(ranges, sized);
    if (profileDraw()) {
        auto& tally = ArenaTallies();
        std::lock_guard lock(tally.mutex);
        const double share = survey.readable != 0u ? static_cast<double>(survey.largest) / static_cast<double>(survey.readable) : 0.0;
        ++tally.builds;
        tally.shareSum += share;
        tally.shareMin = std::min(tally.shareMin, share);
        tally.last = survey;
        tally.lastRanges = static_cast<std::uint32_t>(ranges.size());
    }
    return arena ? survey.entry : 0u;
}

enum TableBuildPart : std::size_t { BuildIndex, BuildBuffer, BuildCopy, BuildSurvey, TableBuildPartCount };

std::array<std::atomic<std::uint64_t>, TableBuildPartCount>& tableBuildNs() {
    static std::array<std::atomic<std::uint64_t>, TableBuildPartCount> parts{};
    return parts;
}

class TableBuildLap {
public:
    explicit TableBuildLap(TableBuildPart part) : part(part), start(profileDraw() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}) {}
    ~TableBuildLap() {
        if (start != std::chrono::steady_clock::time_point{}) tableBuildNs()[part].fetch_add(static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count()), std::memory_order_relaxed);
    }
    TableBuildLap(const TableBuildLap&) = delete;
    TableBuildLap& operator=(const TableBuildLap&) = delete;

private:
    TableBuildPart part;
    std::chrono::steady_clock::time_point start;
};

bool tableSizeClasses() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_BDA_TABLE_SIZE_CLASSES");
        return text != nullptr && text[0] != '\0' && text[0] != '0';
    }();
    return enabled;
}

bool directTableWrite() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_BDA_TABLE_DIRECT_WRITE");
        return text != nullptr && text[0] != '\0' && text[0] != '0';
    }();
    return enabled;
}

bool wideTableHash() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_BDA_TABLE_WIDE_HASH");
        return text != nullptr && text[0] != '\0' && text[0] != '0';
    }();
    return enabled;
}

bool sharedTableRanges() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_BDA_TABLE_SHARED_RANGES");
        return text != nullptr && text[0] != '\0' && text[0] != '0';
    }();
    return enabled;
}

std::size_t hostTableBufferBytes(std::size_t bytes) {
    return tableSizeClasses() ? std::max(bytes, BufferPool::Capacity(bytes)) : bytes;
}

std::shared_ptr<Buffer> timedDeviceTableBuffer(const Context& context, std::size_t bytes) {
    const TableBuildLap lap(BuildBuffer);
    return deviceTableBuffer(context, bytes);
}

std::uint32_t timedArenaEntry(std::span<const ShaderRecompiler::BdaAbi::Range> ranges, bool arena) {
    const TableBuildLap lap(BuildSurvey);
    return arenaEntry(ranges, arena);
}

std::vector<std::uint32_t> pageIndex(std::span<const ShaderRecompiler::BdaAbi::Range> ranges, std::size_t limit) {
    namespace Abi = ShaderRecompiler::BdaAbi;
    std::vector<std::uint32_t> words;
    if (!Abi::PageIndexEnabled() || ranges.empty()) return words;
    const TableBuildLap lap(BuildIndex);
    auto& tally = TableMemoryTallies();
    const auto rangeBytes = sizeof(Abi::Header) + ranges.size_bytes();
    if (!Abi::BuildPageIndex(ranges.data(), ranges.size(), words) || rangeBytes + words.size() * sizeof(std::uint32_t) > limit) {
        words.clear();
        tally.pageUnindexed.fetch_add(1, std::memory_order_relaxed);
        return words;
    }
    tally.pageIndexed.fetch_add(1, std::memory_order_relaxed);
    return words;
}

}

struct BdaTable {
    BdaTable(const Context& context, std::span<const ShaderRecompiler::BdaAbi::Range> ranges, std::shared_ptr<const std::vector<ShaderRecompiler::BdaAbi::Range>> kept = nullptr, bool deferredFill = false) : index(pageIndex(ranges, context.limits.maxStorageBufferRange)), bytes(sizeof(ShaderRecompiler::BdaAbi::Header) + ranges.size_bytes() + index.size() * sizeof(std::uint32_t)), buffer(timedDeviceTableBuffer(context, bytes)), deviceLocal(buffer != nullptr), arena(arenaEnabled()), paged(ShaderRecompiler::BdaAbi::PageIndexEnabled()), arenaWord(timedArenaEntry(ranges, arena)) {
        const ShaderRecompiler::BdaAbi::Header header{ShaderRecompiler::BdaAbi::Version, static_cast<std::uint32_t>(ranges.size()), sizeof(ShaderRecompiler::BdaAbi::Range), arenaWord};
        const bool direct = deviceLocal && kept != nullptr && kept->data() == ranges.data() && kept->size() == ranges.size();
        if (direct && deferredFill) {
            source = std::move(kept);
            deferred = true;
            auto& tally = TableMemoryTallies();
            tally.madeBytes.fetch_add(bytes, std::memory_order_relaxed);
            tally.deviceMade.fetch_add(1, std::memory_order_relaxed);
            tally.deviceTables.fetch_add(1, std::memory_order_relaxed);
            tally.deviceBytes.fetch_add(bytes, std::memory_order_relaxed);
            return;
        }
        if (deviceLocal && !direct) {
            copy.resize(bytes);
        } else if (!deviceLocal) {
            const TableBuildLap lap(BuildBuffer);
            buffer = std::make_shared<Buffer>(context, hostTableBufferBytes(bytes), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Buffer::RangedUse{});
        }
        const TableBuildLap copyLap(BuildCopy);
        auto* words = deviceLocal && !direct ? copy.data() : buffer->Bytes().data();
        std::memcpy(words, &header, sizeof(header));
        if (!ranges.empty()) std::memcpy(words + sizeof(header), ranges.data(), ranges.size_bytes());
        if (!index.empty()) std::memcpy(words + sizeof(header) + ranges.size_bytes(), index.data(), index.size() * sizeof(std::uint32_t));
        auto& tally = TableMemoryTallies();
        tally.madeBytes.fetch_add(bytes, std::memory_order_relaxed);
        if (direct) source = std::move(kept);
        else if (deviceLocal) tally.cpuCopyBytes.fetch_add(bytes, std::memory_order_relaxed);
        if (deviceLocal) {
            if (!direct) std::memcpy(buffer->Bytes().data(), copy.data(), bytes);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            tally.deviceMade.fetch_add(1, std::memory_order_relaxed);
            tally.deviceTables.fetch_add(1, std::memory_order_relaxed);
            tally.deviceBytes.fetch_add(bytes, std::memory_order_relaxed);
        } else {
            tally.hostMade.fetch_add(1, std::memory_order_relaxed);
            tally.hostTables.fetch_add(1, std::memory_order_relaxed);
            tally.hostBytes.fetch_add(bytes, std::memory_order_relaxed);
        }
    }

    ~BdaTable() {
        auto& tally = TableMemoryTallies();
        (deviceLocal ? tally.deviceTables : tally.hostTables).fetch_sub(1, std::memory_order_relaxed);
        (deviceLocal ? tally.deviceBytes : tally.hostBytes).fetch_sub(bytes, std::memory_order_relaxed);
    }

    BdaTable(const BdaTable&) = delete;
    BdaTable& operator=(const BdaTable&) = delete;

    void WriteContents() const {
        const ShaderRecompiler::BdaAbi::Header header{ShaderRecompiler::BdaAbi::Version, static_cast<std::uint32_t>(source->size()), sizeof(ShaderRecompiler::BdaAbi::Range), arenaWord};
        auto* words = buffer->Bytes().data();
        std::memcpy(words, &header, sizeof(header));
        if (!source->empty()) std::memcpy(words + sizeof(header), source->data(), source->size() * sizeof(ShaderRecompiler::BdaAbi::Range));
        if (!index.empty()) std::memcpy(words + sizeof(header) + source->size() * sizeof(ShaderRecompiler::BdaAbi::Range), index.data(), index.size() * sizeof(std::uint32_t));
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }

    std::span<const std::byte> Contents() const {
        if (!deviceLocal) return buffer->Bytes().first(bytes);
        if (source != nullptr) {
            std::call_once(copied, [this] {
                const ShaderRecompiler::BdaAbi::Header header{ShaderRecompiler::BdaAbi::Version, static_cast<std::uint32_t>(source->size()), sizeof(ShaderRecompiler::BdaAbi::Range), arenaWord};
                copy.resize(bytes);
                std::memcpy(copy.data(), &header, sizeof(header));
                if (!source->empty()) std::memcpy(copy.data() + sizeof(header), source->data(), source->size() * sizeof(ShaderRecompiler::BdaAbi::Range));
                if (!index.empty()) std::memcpy(copy.data() + sizeof(header) + source->size() * sizeof(ShaderRecompiler::BdaAbi::Range), index.data(), index.size() * sizeof(std::uint32_t));
                TableMemoryTallies().cpuCopyBytes.fetch_add(bytes, std::memory_order_relaxed);
            });
        }
        return copy;
    }

    std::vector<std::uint32_t> index;
    std::size_t bytes;
    std::shared_ptr<Buffer> buffer;
    bool deviceLocal;
    bool arena;
    bool paged;
    std::uint32_t arenaWord;
    std::shared_ptr<const std::vector<ShaderRecompiler::BdaAbi::Range>> source;
    mutable std::once_flag copied;
    mutable std::vector<std::byte> copy;
    bool deferred = false;
    std::weak_ptr<DeferredFill> pendingFill;
};

namespace {

struct TableEntry {
    std::uint64_t hash;
    std::shared_ptr<const std::vector<ShaderRecompiler::BdaAbi::Range>> ranges;
    std::weak_ptr<BdaTable> buffer;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> spaceKeys;
    std::shared_ptr<BdaTable> retained;
};

struct TableCache {
    AgcDriver::Mutex mutex;
    VkDevice device = VK_NULL_HANDLE;
    std::list<TableEntry> entries;
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    BdaResources::TableCacheStats classes;
};

bool sameRanges(const std::vector<ShaderRecompiler::BdaAbi::Range>& left, const std::vector<ShaderRecompiler::BdaAbi::Range>& right);

void classifyFirstEntry(TableCache& cache, std::uint64_t hash, const std::vector<ShaderRecompiler::BdaAbi::Range>& ranges) {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    if (!profile) return;
    auto& classes = cache.classes;
    if (cache.entries.empty()) {
        ++classes.firstEmpty;
        return;
    }
    const auto& first = cache.entries.front();
    if (first.hash == hash) {
        if (first.buffer.expired()) ++classes.firstExpired;
        else if (!sameRanges(*first.ranges, ranges)) ++classes.firstSameHash;
        return;
    }
    if (first.buffer.expired()) {
        ++classes.firstExpired;
        return;
    }
    const auto& held = *first.ranges;
    const auto common = std::min(held.size(), ranges.size());
    std::size_t at = 0;
    while (at < common && std::memcmp(&held[at], &ranges[at], sizeof(ranges[at])) == 0) ++at;
    const auto begin = at < ranges.size() ? ranges[at].begin : at < held.size() ? held[at].begin : 0;
    ++(begin < 0x10000000ull ? classes.firstDiffersLow : classes.firstDiffersHeap);
}

TableCache& Tables() {
    static TableCache cache;
    return cache;
}

void noteMissedTable(BdaResources::TableCacheStats& stats, std::uint64_t hash) {
    constexpr std::size_t remembered = 4096;
    static std::deque<std::uint64_t> order;
    static std::unordered_map<std::uint64_t, std::uint32_t> seen;
    if (hash == 0) return;
    if (seen.contains(hash)) ++stats.missesRepeated;
    ++seen[hash];
    order.push_back(hash);
    if (order.size() <= remembered) return;
    const auto oldest = order.front();
    order.pop_front();
    if (auto found = seen.find(oldest); found != seen.end() && --found->second == 0) seen.erase(found);
}

void releaseEntries(TableCache& cache, std::vector<std::shared_ptr<BdaTable>>& released) {
    for (auto& entry : cache.entries) {
        if (entry.retained != nullptr) released.push_back(std::move(entry.retained));
    }
    cache.entries.clear();
}

void retainEntry(TableCache& cache, TableEntry& entry, const std::shared_ptr<BdaTable>& table, bool retain, std::vector<std::shared_ptr<BdaTable>>& released) {
    if (!retain) {
        if (entry.retained != nullptr) released.push_back(std::move(entry.retained));
        return;
    }
    if (entry.retained != nullptr && table.use_count() <= 2) ++cache.classes.retainedHits;
    entry.retained = table;
}

bool tableCacheEnabled() {
    static const bool disabled = std::getenv("APS5_NO_BDA_TABLE_CACHE") != nullptr;
    return !disabled;
}

std::size_t tableCacheEntries() {
    static const std::size_t entries = [] {
        const char* value = std::getenv("APS5_BDA_TABLE_CACHE_ENTRIES");
        const auto parsed = value != nullptr ? std::strtoull(value, nullptr, 10) : 8ull;
        return static_cast<std::size_t>(std::clamp<unsigned long long>(parsed, 1, 64));
    }();
    return entries;
}

bool sameRanges(const std::vector<ShaderRecompiler::BdaAbi::Range>& left, const std::vector<ShaderRecompiler::BdaAbi::Range>& right) {
    return left.size() == right.size() && (left.empty() || std::memcmp(left.data(), right.data(), left.size() * sizeof(left.front())) == 0);
}

// A 64-bit mix of the table's words: a table is ~1200 ranges of four words, and comparing the bytes
// against every held table would cost as much as building it.
std::uint64_t hashRanges(const std::vector<ShaderRecompiler::BdaAbi::Range>& ranges) {
    static_assert(sizeof(ShaderRecompiler::BdaAbi::Range) % sizeof(std::uint64_t) == 0);
    std::uint64_t hash = 0x9e3779b97f4a7c15ull ^ ranges.size();
    for (const auto& range : ranges) {
        std::uint64_t words[sizeof(range) / sizeof(std::uint64_t)];
        std::memcpy(words, &range, sizeof(range));
        for (const auto word : words) {
            hash ^= word;
            hash *= 0xff51afd7ed558ccdull;
            hash ^= hash >> 33u;
        }
    }
    return hash;
}

std::uint64_t hashRangesWide(const std::vector<ShaderRecompiler::BdaAbi::Range>& ranges) {
    constexpr std::size_t lanes = sizeof(ShaderRecompiler::BdaAbi::Range) / sizeof(std::uint64_t);
    static_assert(lanes == 4);
    constexpr std::array<std::uint64_t, lanes> odd{0xff51afd7ed558ccdull, 0xc4ceb9fe1a85ec53ull, 0x87c37b91114253d5ull, 0x4cf5ad432745937full};
    std::array<std::uint64_t, lanes> sums{ranges.size(), 0, 0, 0};
    std::uint64_t position = 0x9e3779b97f4a7c15ull;
    for (const auto& range : ranges) {
        std::uint64_t words[lanes];
        std::memcpy(words, &range, sizeof(range));
        for (std::size_t lane = 0; lane < lanes; ++lane) sums[lane] += (words[lane] ^ position) * odd[lane];
        position += 0x9e3779b97f4a7c15ull;
    }
    std::uint64_t hash = 0;
    for (const auto lane : sums) {
        hash = (hash ^ lane) * 0xc4ceb9fe1a85ec53ull;
        hash ^= hash >> 29u;
    }
    return hash;
}

}

struct BdaFaultChunk {
    std::unique_ptr<Buffer> buffer;
    std::vector<VkDeviceSize> free;
    std::size_t slots = 0;
    VkDeviceSize slotBytes = 0;
};

namespace {

struct FaultArena {
    std::vector<std::shared_ptr<BdaFaultChunk>> chunks;
    std::unordered_set<BdaResources*> holders;
    std::uint64_t finished = 0;
    BdaResources::FaultSlotCounts counts;
};

struct FaultArenas {
    std::mutex mutex;
    std::unordered_map<VkDevice, FaultArena> devices;
};

FaultArenas& faultArenas() {
    static auto* arenas = new FaultArenas();
    return *arenas;
}

bool sharedFaultSlots() {
    static const bool shared = std::getenv("APS5_NO_SHARED_FAULT_SLOTS") == nullptr;
    return shared;
}

constexpr VkDeviceSize FaultChunkBytes = VkDeviceSize{512} * 1024;

VkDeviceSize faultSlotBytes(bool reportOnly) {
    return reportOnly ? sizeof(ShaderRecompiler::BdaAbi::Fault) : ShaderRecompiler::BdaAbi::FaultBufferBytes;
}

VkDeviceSize faultStride(const Context& context, VkDeviceSize bytes) {
    const auto alignment = std::max<VkDeviceSize>(context.limits.minStorageBufferOffsetAlignment, sizeof(std::uint32_t));
    return (bytes + alignment - 1) / alignment * alignment;
}

bool faultSlotClean(std::span<const std::byte> bytes) {
    namespace Abi = ShaderRecompiler::BdaAbi;
    if (bytes.size() < Abi::FaultBufferBytes) return std::all_of(bytes.begin(), bytes.end(), [](std::byte value) { return value == std::byte{0}; });
    std::array<std::uint32_t, Abi::WrittenSlotsWord> head{};
    std::memcpy(head.data(), bytes.data(), sizeof(head));
    std::uint32_t guard = 0;
    std::memcpy(&guard, bytes.data() + Abi::SrtGuardWord * sizeof(std::uint32_t), sizeof(guard));
    return guard == 0 && std::all_of(head.begin(), head.end(), [](std::uint32_t word) { return word == 0; });
}

void clearFaultSlot(std::span<std::byte> bytes) {
    namespace Abi = ShaderRecompiler::BdaAbi;
    if (bytes.size() < Abi::FaultBufferBytes) {
        std::memset(bytes.data(), 0, bytes.size());
        return;
    }
    std::memset(bytes.data(), 0, Abi::WrittenListWord * sizeof(std::uint32_t));
    std::memset(bytes.data() + Abi::SrtGuardWord * sizeof(std::uint32_t), 0, sizeof(std::uint32_t));
    std::memset(bytes.data() + Abi::ArenaInlineHitsWord * sizeof(std::uint32_t), 0, 4u * sizeof(std::uint32_t));
}

void dropChunk(FaultArena& arena, const std::shared_ptr<BdaFaultChunk>& chunk, std::vector<std::shared_ptr<BdaFaultChunk>>& dropped) {
    const auto found = std::find(arena.chunks.begin(), arena.chunks.end(), chunk);
    if (found == arena.chunks.end()) return;
    arena.counts.slots -= (*found)->slots;
    --arena.counts.chunks;
    dropped.push_back(std::move(*found));
    arena.chunks.erase(found);
}

}

BdaResources::BdaResources(const Context& context, bool reportOnly) : reportOnly(reportOnly), textureService(context.textureService) {
    static_assert(std::endian::native == std::endian::little);
    Require(ShaderRecompiler::BdaAbi::FaultBufferBytes <= context.limits.maxStorageBufferRange, "BDA fault buffer exceeds storage buffer range limit");
    TakeFaultSlot(context);
}

BdaResources::~BdaResources() {
    std::vector<std::shared_ptr<BdaFaultChunk>> dropped;
    auto& arenas = faultArenas();
    std::lock_guard lock(arenas.mutex);
    if (faultChunk == nullptr) return;
    const auto bytes = faultBytes();
    if (!faultSlotClean(bytes)) clearFaultSlot(bytes);
    const auto chunk = faultChunk;
    dropped.push_back(std::move(faultChunk));
    const auto found = arenas.devices.find(faultDevice);
    if (found == arenas.devices.end()) return;
    auto& arena = found->second;
    arena.holders.erase(this);
    --arena.counts.held;
    if (!sharedFaultSlots() || privateSlot) {
        arena.counts.slots -= chunk->slots;
        --arena.counts.chunks;
    } else {
        chunk->free.push_back(faultOffset);
        if (chunk->free.size() == chunk->slots) dropChunk(arena, chunk, dropped);
    }
    if (arena.holders.empty()) {
        while (!arena.chunks.empty()) dropChunk(arena, arena.chunks.back(), dropped);
        arenas.devices.erase(found);
    }
}

std::span<std::byte> BdaResources::faultBytes() const {
    return faultChunk->buffer->Bytes().subspan(static_cast<std::size_t>(faultOffset), static_cast<std::size_t>(faultChunk->slotBytes));
}

void BdaResources::NoteUse(std::uint64_t serial) {
    auto& arenas = faultArenas();
    std::lock_guard lock(arenas.mutex);
    lastUse = std::max(lastUse, serial);
}

void BdaResources::NoteFinished(VkDevice device, std::uint64_t serial) {
    auto& arenas = faultArenas();
    std::lock_guard lock(arenas.mutex);
    const auto found = arenas.devices.find(device);
    if (found != arenas.devices.end()) found->second.finished = serial;
}

BdaResources::FaultSlotCounts BdaResources::FaultSlots(VkDevice device) {
    auto& arenas = faultArenas();
    std::lock_guard lock(arenas.mutex);
    const auto found = arenas.devices.find(device);
    return found != arenas.devices.end() ? found->second.counts : FaultSlotCounts{};
}

bool BdaResources::TakeFaultSlot(const Context& context) {
    if (faultChunk != nullptr) return false;
    std::vector<std::shared_ptr<BdaFaultChunk>> dropped;
    auto& arenas = faultArenas();
    std::lock_guard lock(arenas.mutex);
    auto& arena = arenas.devices[context.device];
    const bool retake = faultDevice != VK_NULL_HANDLE;
    if (!retake) lastUse = arena.finished + 1;
    faultDevice = context.device;
    const bool shared = sharedFaultSlots() && !privateSlot;
    const auto slotBytes = shared ? faultSlotBytes(reportOnly) : VkDeviceSize{ShaderRecompiler::BdaAbi::FaultBufferBytes};
    const auto withFree = [&] { return std::find_if(arena.chunks.rbegin(), arena.chunks.rend(), [&](const std::shared_ptr<BdaFaultChunk>& chunk) { return chunk->slotBytes == slotBytes && !chunk->free.empty(); }); };
    auto source = shared ? withFree() : arena.chunks.rend();
    bool reclaimed = false;
    if (shared && source == arena.chunks.rend() && GuestMemory::GpuMutex().HeldByThisThread()) {
        std::vector<BdaResources*> idle;
        for (auto* holder : arena.holders) {
            if (!holder->privateSlot && holder->faultChunk->slotBytes == slotBytes && holder->lastUse <= arena.finished && faultSlotClean(holder->faultBytes())) idle.push_back(holder);
        }
        if (!idle.empty()) {
            const auto reclaim = (idle.size() + 1) / 2;
            std::nth_element(idle.begin(), idle.begin() + static_cast<std::ptrdiff_t>(reclaim - 1), idle.end(), [](const BdaResources* left, const BdaResources* right) { return left->lastUse < right->lastUse; });
            for (std::size_t index = 0; index < reclaim; ++index) {
                auto& holder = *idle[index];
                holder.faultChunk->free.push_back(holder.faultOffset);
                holder.faultChunk.reset();
                arena.holders.erase(&holder);
                --arena.counts.held;
                ++arena.counts.reclaimed;
            }
            reclaimed = true;
            source = withFree();
        }
    }
    std::shared_ptr<BdaFaultChunk> chunk;
    if (source != arena.chunks.rend()) {
        chunk = *source;
    } else {
        const auto stride = shared ? faultStride(context, slotBytes) : slotBytes;
        const auto slots = shared ? std::max<VkDeviceSize>(1, FaultChunkBytes / stride) : 1;
        chunk = std::make_shared<BdaFaultChunk>();
        VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        if (privateSlot) usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        chunk->buffer = std::make_unique<Buffer>(context, static_cast<std::size_t>(stride * slots), usage);
        std::memset(chunk->buffer->Bytes().data(), 0, chunk->buffer->Bytes().size());
        chunk->slots = static_cast<std::size_t>(slots);
        chunk->slotBytes = slotBytes;
        for (auto slot = slots; slot-- > 0;) chunk->free.push_back(slot * stride);
        if (shared) arena.chunks.push_back(chunk);
        arena.counts.slots += chunk->slots;
        ++arena.counts.chunks;
    }
    faultOffset = chunk->free.back();
    chunk->free.pop_back();
    faultChunk = chunk;
    arena.holders.insert(this);
    ++arena.counts.held;
    if (retake) ++arena.counts.retaken;
    bool spare = false;
    for (auto it = arena.chunks.begin(); reclaimed && it != arena.chunks.end();) {
        if ((*it)->free.size() != (*it)->slots || !std::exchange(spare, true)) {
            ++it;
            continue;
        }
        arena.counts.slots -= (*it)->slots;
        --arena.counts.chunks;
        dropped.push_back(std::move(*it));
        it = arena.chunks.erase(it);
    }
    return true;
}

std::uint32_t BdaResources::StorePageSlots() {
    static const std::uint32_t slots = [] {
        const char* value = std::getenv("APS5_BDA_STORE_PAGES");
        const auto parsed = value != nullptr ? std::strtoull(value, nullptr, 10) : 1024ull;
        return std::bit_ceil(static_cast<std::uint32_t>(std::clamp<unsigned long long>(parsed, 64, 65536)));
    }();
    return slots;
}

namespace {

void deferTableFill(const Context& context, const std::shared_ptr<DeferredFill>& fill) {
    if (fill == nullptr || fill->Done()) return;
    auto* recorder = Recorder::Active();
    if (recorder != nullptr && recorder->Device() == context.device && GuestMemory::GpuMutex().HeldByThisThread()) recorder->DeferFill(fill);
    else fill->Run();
}

struct PendingTableFill {
    explicit PendingTableFill(const Context& context) : context(context) {}
    PendingTableFill(const PendingTableFill&) = delete;
    PendingTableFill& operator=(const PendingTableFill&) = delete;
    ~PendingTableFill() {
        if (fill == nullptr) return;
        try {
            deferTableFill(context, fill);
        } catch (...) {
            try {
                fill->Run();
            } catch (...) {
            }
        }
    }

    const Context& context;
    std::shared_ptr<DeferredFill> fill;
};

}

BdaResources::BdaResources(const Context& context, const GuestBufferMemory& memory, bool reportOnly) : reportOnly(reportOnly), storeFence(memory.FencedStores()), shadowedRanges(memory.PersistentShadowRanges()), textureService(context.textureService) {
    namespace Abi = ShaderRecompiler::BdaAbi;
    PendingTableFill pending(context);
    static_assert(std::endian::native == std::endian::little);
    Require(Abi::FaultBufferBytes <= context.limits.maxStorageBufferRange, "BDA fault buffer exceeds storage buffer range limit");
    const auto spans = memory.AddressStoreSpans();
    privateSlot = !spans.empty();
    TakeFaultSlot(context);
    if (!spans.empty()) {
        pageSlots = StorePageSlots();
        pageBase = spans.front().begin / Abi::StorePageBytes * Abi::StorePageBytes;
        Require(spans.back().end - pageBase <= Abi::StorePageSpan, "heap mirrors stored through addresses that span more than 16 TiB are not implemented");
        poolDevice = context.device;
        if (auto* recorder = Recorder::Active(); recorder != nullptr && recorder->Device() == context.device) pages = recorder->TakeStorePagePool(Abi::StorePagePoolBytes(pageSlots));
        if (pages == nullptr) {
            pages = std::make_unique<Buffer>(context, Abi::StorePagePoolBytes(pageSlots), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
            std::memset(pages->Bytes().data(), 0, Abi::StorePagePoolBytes(pageSlots));
        }
        std::vector<std::uint64_t> words;
        for (const auto& span : spans) {
            if (!span.resident) continue;
            words.insert(words.end(), {span.begin, span.end, span.device, 0});
            ++targetCount;
        }
        if (targetCount != 0) {
            targets = std::make_unique<Buffer>(context, words.size() * sizeof(std::uint64_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
            std::memcpy(targets->Bytes().data(), words.data(), words.size() * sizeof(std::uint64_t));
        }
        attachStorePages();
    }
    const auto cached = memory.CachedAddressTable();
    std::vector<ShaderRecompiler::BdaAbi::Range> built;
    if (!cached.has_value()) built = memory.AddressRanges();
    const auto& addressRanges = cached.has_value() ? *cached->ranges : built;
    const auto serial = cached.has_value() ? cached->serial : 0;
    auto guardSerial = MultisampleTargetRangeGeneration();
    const bool retain = RuntimeSwitches::Set(RuntimeSwitch::RetainBdaTables);
    std::vector<std::shared_ptr<BdaTable>> released;
    bool expiredMatch = false;
    if (tableCacheEnabled() && serial != 0) {
        auto& cache = Tables();
        std::lock_guard lock(cache.mutex);
        if (cache.device != context.device) {
            releaseEntries(cache, released);
            cache.device = context.device;
        }
        for (auto it = cache.entries.begin(); it != cache.entries.end(); ++it) {
            const auto key = std::pair{serial, guardSerial};
            if (std::find(it->spaceKeys.begin(), it->spaceKeys.end(), key) == it->spaceKeys.end()) continue;
            if (auto shared = it->buffer.lock(); shared != nullptr && shared->arena == arenaEnabled() && shared->paged == ShaderRecompiler::BdaAbi::PageIndexEnabled()) {
                tableBytes = shared->bytes;
                tableGuardSerial = guardSerial;
                ++cache.hits;
                ++cache.classes.spaceTables;
                retainEntry(cache, *it, shared, retain, released);
                table = std::move(shared);
                pending.fill = table->pendingFill.lock();
                cache.entries.splice(cache.entries.begin(), cache.entries, it);
                return;
            }
            expiredMatch = true;
            cache.entries.erase(it);
            break;
        }
    }
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    const auto missStart = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    auto lapAt = missStart;
    std::array<std::uint64_t, 4> missParts{};
    const auto lap = [&](std::size_t part) {
        if (!profile) return;
        const auto now = std::chrono::steady_clock::now();
        missParts[part] += static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now - lapAt).count());
        lapAt = now;
    };
    auto filtered = ExcludeMultisampleTargetRanges(context.device, addressRanges, guardSerial);
    lap(0);
    tableGuardSerial = guardSerial;
    const auto& ranges = filtered.has_value() ? *filtered : addressRanges;
    Require(ranges.size() <= std::numeric_limits<std::uint32_t>::max(), "BDA table range count overflow");
    Require(ranges.size() <= (std::numeric_limits<std::size_t>::max() - sizeof(ShaderRecompiler::BdaAbi::Header)) / sizeof(ShaderRecompiler::BdaAbi::Range), "BDA table size overflow");
    tableBytes = sizeof(ShaderRecompiler::BdaAbi::Header) + ranges.size() * sizeof(ShaderRecompiler::BdaAbi::Range);
    Require(tableBytes <= context.limits.maxStorageBufferRange && ShaderRecompiler::BdaAbi::FaultBufferBytes <= context.limits.maxStorageBufferRange, "BDA descriptors exceed storage buffer range limit");
    auto& cache = Tables();
    const bool cheap = CheapComputePrepare();
    const bool wide = cheap || wideTableHash();
    std::uint64_t hash = wide && tableCacheEnabled() ? hashRangesWide(ranges) : 0;
    if (tableCacheEnabled()) {
        std::lock_guard lock(cache.mutex);
        if (cache.device != context.device) {
            releaseEntries(cache, released);
            cache.device = context.device;
        }
        if (!wide) hash = hashRanges(ranges);
        hash ^= arenaEnabled() ? 0xa5e4a0b1c2d3e4f5ull : 0ull;
        hash ^= ShaderRecompiler::BdaAbi::PageIndexEnabled() ? 0x9a6e1d3c5b7f2e41ull : 0ull;
        classifyFirstEntry(cache, hash, ranges);
        for (auto it = cache.entries.begin(); it != cache.entries.end();) {
            if (it->hash != hash) {
                if (it->buffer.expired()) {
                    it = cache.entries.erase(it);
                } else {
                    ++it;
                }
                continue;
            }
            auto shared = it->buffer.lock();
            if (shared == nullptr) {
                expiredMatch = expiredMatch || sameRanges(*it->ranges, ranges);
                it = cache.entries.erase(it);
                continue;
            }
            if (sameRanges(*it->ranges, ranges) && shared->paged == ShaderRecompiler::BdaAbi::PageIndexEnabled()) {
                ++cache.hits;
                tableBytes = shared->bytes;
                if (serial != 0) {
                    const auto key = std::pair{serial, guardSerial};
                    auto found = std::find(it->spaceKeys.begin(), it->spaceKeys.end(), key);
                    if (found != it->spaceKeys.end()) it->spaceKeys.erase(found);
                    it->spaceKeys.push_back(key);
                    if (it->spaceKeys.size() > tableCacheEntries()) it->spaceKeys.erase(it->spaceKeys.begin());
                }
                retainEntry(cache, *it, shared, retain, released);
                table = std::move(shared);
                pending.fill = table->pendingFill.lock();
                cache.entries.splice(cache.entries.begin(), cache.entries, it);
                return;
            }
            released.push_back(std::move(shared));
            ++it;
        }
    }
    lap(1);
    Require(ShaderRecompiler::BdaAbi::RangesOrdered(ranges.data(), ranges.size()), "BDA table ranges do not ascend by begin");
    for (const auto& range : ranges) Require((range.permissions & ShaderRecompiler::BdaAbi::Write) == 0 || range.end <= ShaderRecompiler::BdaAbi::WrittenAddressLimit, "a writable BDA range ends past the addresses the written-page record can hold");
    std::shared_ptr<const std::vector<ShaderRecompiler::BdaAbi::Range>> kept;
    lap(2);
    const bool deferredFill = Recorder::DeferredTableFills();
    if (cheap || directTableWrite() || deferredFill) {
        if (filtered.has_value()) kept = std::make_shared<const std::vector<ShaderRecompiler::BdaAbi::Range>>(std::move(*filtered));
        else if (cached.has_value()) {
            Require(cached->shared != nullptr && cached->shared.get() == cached->ranges, "a cached BDA table does not own its ranges");
            kept = cached->shared;
        } else kept = std::make_shared<const std::vector<ShaderRecompiler::BdaAbi::Range>>(std::move(built));
        table = std::make_shared<BdaTable>(context, std::span<const ShaderRecompiler::BdaAbi::Range>(*kept), kept, deferredFill);
    } else {
        table = std::make_shared<BdaTable>(context, ranges);
    }
    if (table->deferred) {
        auto fill = std::make_shared<DeferredFill>([built = table] { built->WriteContents(); });
        table->pendingFill = fill;
        pending.fill = std::move(fill);
    }
    tableBytes = table->bytes;
    lap(3);
    if (tableCacheEnabled()) {
        std::lock_guard lock(cache.mutex);
        ++cache.misses;
        for (std::size_t part = 0; part < missParts.size(); ++part) cache.classes.missPartNs[part] += missParts[part];
        if (profile) noteMissedTable(cache.classes, hash);
        ++(expiredMatch ? cache.classes.missesExpired : cache.classes.missesAbsent);
        if (cache.device != context.device) {
            releaseEntries(cache, released);
            cache.device = context.device;
        }
        auto cachedRanges = std::move(kept);
        if (cachedRanges == nullptr && sharedTableRanges() && !filtered.has_value() && cached.has_value() && cached->shared != nullptr && cached->shared.get() == cached->ranges) cachedRanges = cached->shared;
        if (cachedRanges == nullptr) {
            if (!filtered.has_value() && cached.has_value()) cache.classes.entryCopyBytes += cached->ranges->size() * sizeof(ShaderRecompiler::BdaAbi::Range);
            cachedRanges = std::make_shared<const std::vector<ShaderRecompiler::BdaAbi::Range>>(filtered.has_value() ? std::move(*filtered) : cached.has_value() ? *cached->ranges : std::move(built));
        }
        cache.entries.push_front({hash, std::move(cachedRanges), table, {}, retain ? table : nullptr});
        if (serial != 0) cache.entries.front().spaceKeys.emplace_back(serial, guardSerial);
        while (cache.entries.size() > tableCacheEntries()) {
            if (cache.entries.back().retained != nullptr) released.push_back(std::move(cache.entries.back().retained));
            cache.entries.pop_back();
        }
        if (profile) cache.classes.missNs += static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - missStart).count());
    }
}

BdaResources::TableCacheStats BdaResources::TableCacheCounters() {
    auto& cache = Tables();
    std::lock_guard lock(cache.mutex);
    auto stats = cache.classes;
    stats.hits = cache.hits;
    stats.misses = cache.misses;
    stats.held = cache.entries.size();
    return stats;
}

void BdaResources::ClearTables(VkDevice device) {
    std::vector<std::shared_ptr<BdaTable>> released;
    auto& cache = Tables();
    std::lock_guard lock(cache.mutex);
    if (cache.device != device) return;
    releaseEntries(cache, released);
    cache.device = VK_NULL_HANDLE;
}

BdaResources::TableMemoryStats BdaResources::TableMemoryCounters() {
    const auto& tally = TableMemoryTallies();
    const auto read = [](const std::atomic<std::uint64_t>& counter) { return counter.load(std::memory_order_relaxed); };
    return {read(tally.deviceTables), read(tally.deviceBytes), read(tally.hostTables), read(tally.hostBytes), read(tally.deviceMade), read(tally.hostMade), read(tally.madeBytes), read(tally.unavailable), read(tally.refused), read(tally.failed), read(tally.cpuCopyBytes)};
}

void BdaResources::ReportTableMemory() {
    static std::mutex mutex;
    static TableMemoryStats seen;
    std::lock_guard lock(mutex);
    const auto now = TableMemoryCounters();
    const auto delta = [&](std::uint64_t TableMemoryStats::*counter) { return static_cast<unsigned long long>(now.*counter - seen.*counter); };
    std::string type = "none";
    if (const auto found = TableMemoryTallies().type.load(std::memory_order_relaxed); found != 0) type = std::to_string((found & 0xffu) - 1) + " in heap " + std::to_string(found >> 8u & 0xffu) + " of " + std::to_string(found >> 16u) + " MiB";
    static std::uint64_t indexedSeen = 0;
    static std::uint64_t unindexedSeen = 0;
    const auto indexed = TableMemoryTallies().pageIndexed.load(std::memory_order_relaxed);
    const auto unindexed = TableMemoryTallies().pageUnindexed.load(std::memory_order_relaxed);
    AgcDriver::ProfilePrint_nid_no_patch("[bda-table] memory (10 s, APS5_BDA_TABLE_DEVICE_LOCAL=%d, device-local host-visible type used %s): made device-local %llu, in host memory %llu, %.1f MiB written; host fallbacks: no such type %llu, no headroom %llu, allocation failed %llu; live device-local %llu (%.1f MiB), host %llu (%.1f MiB); APS5_BDA_PAGE_INDEX=%d: %llu tables indexed, %llu past the index cap searched whole\n", deviceTablesEnabled() ? 1 : 0, type.c_str(), delta(&TableMemoryStats::deviceMade), delta(&TableMemoryStats::hostMade), static_cast<double>(now.madeBytes - seen.madeBytes) / 1048576.0, delta(&TableMemoryStats::unavailable), delta(&TableMemoryStats::refused), delta(&TableMemoryStats::failed), static_cast<unsigned long long>(now.deviceTables), static_cast<double>(now.deviceBytes) / 1048576.0, static_cast<unsigned long long>(now.hostTables), static_cast<double>(now.hostBytes) / 1048576.0, ShaderRecompiler::BdaAbi::PageIndexEnabled() ? 1 : 0, static_cast<unsigned long long>(indexed - indexedSeen), static_cast<unsigned long long>(unindexed - unindexedSeen));
    if (Recorder::DeferredTableFills()) {
        const auto fills = Recorder::DeferredFillCounts();
        AgcDriver::ProfilePrint_nid_no_patch("[bda-table] deferred fills (cumulative, APS5_BDA_TABLE_DEFERRED_FILL): %llu tables written after the build, %llu by their builder once it released the GPU mutex, %llu by a submit of their batch\n", static_cast<unsigned long long>(fills.deferred), static_cast<unsigned long long>(fills.ranByOwner), static_cast<unsigned long long>(fills.ranAtSubmit));
    }
    indexedSeen = indexed;
    unindexedSeen = unindexed;
    seen = now;
    static TableCacheStats tablesSeen;
    const auto tables = TableCacheCounters();
    const auto misses = tables.misses - tablesSeen.misses;
    if (misses != 0) {
        const auto part = [&](std::size_t index) { return static_cast<double>(tables.missPartNs[index] - tablesSeen.missPartNs[index]) / 1000.0 / static_cast<double>(misses); };
        static std::array<std::uint64_t, TableBuildPartCount> buildSeen{};
        std::array<double, TableBuildPartCount> build{};
        for (std::size_t index = 0; index < TableBuildPartCount; ++index) {
            const auto now = tableBuildNs()[index].load(std::memory_order_relaxed);
            build[index] = static_cast<double>(now - buildSeen[index]) / 1000.0 / static_cast<double>(misses);
            buildSeen[index] = now;
        }
        AgcDriver::ProfilePrint_nid_no_patch("[bda-table] miss parts (10 s, us each): multisample filter %.1f, hash and lookup %.1f, range checks %.1f, table %.1f (page index %.1f, buffer %.1f, copy %.1f, arena survey %.1f), cache insert and rest %.1f; %llu of %llu misses repeat the hash of a table built among the last 4096 misses (APS5_BDA_TABLE_SIZE_CLASSES %s)\n", part(0), part(1), part(2), part(3), build[BuildIndex], build[BuildBuffer], build[BuildCopy], build[BuildSurvey], std::max(0.0, static_cast<double>(tables.missNs - tablesSeen.missNs) / 1000.0 / static_cast<double>(misses) - part(0) - part(1) - part(2) - part(3)), static_cast<unsigned long long>(tables.missesRepeated - tablesSeen.missesRepeated), static_cast<unsigned long long>(misses), tableSizeClasses() ? "on" : "off");
    }
    AgcDriver::ProfilePrint_nid_no_patch("[bda-table] cache (10 s): %llu hits, %llu misses (%llu rebuilt a table whose owners were gone, %llu found none) at %.1f us each; APS5_RETAIN_BDA_TABLES %s: %llu hits on tables only the cache held\n", static_cast<unsigned long long>(tables.hits - tablesSeen.hits), static_cast<unsigned long long>(misses), static_cast<unsigned long long>(tables.missesExpired - tablesSeen.missesExpired), static_cast<unsigned long long>(tables.missesAbsent - tablesSeen.missesAbsent), misses != 0 ? static_cast<double>(tables.missNs - tablesSeen.missNs) / 1000.0 / static_cast<double>(misses) : 0.0, RuntimeSwitches::Set(RuntimeSwitch::RetainBdaTables) ? "on" : "off", static_cast<unsigned long long>(tables.retainedHits - tablesSeen.retainedHits));
    tablesSeen = tables;
}

void BdaResources::ReportArena() {
    auto& tally = ArenaTallies();
    std::lock_guard lock(tally.mutex);
    const auto& last = tally.last;
    const auto mib = [](std::uint64_t bytes) { return static_cast<double>(bytes) / 1048576.0; };
    const double lastShare = last.readable != 0u ? 100.0 * static_cast<double>(last.largest) / static_cast<double>(last.readable) : 0.0;
    std::string programs;
    std::vector<std::pair<std::uint64_t, std::array<std::uint64_t, 4>>> ranked(tally.programs.begin(), tally.programs.end());
    std::ranges::sort(ranked, std::greater<>(), [](const auto& entry) { return entry.second[0] + entry.second[1] + entry.second[2] + entry.second[3]; });
    const auto percent = [](std::uint64_t hits, std::uint64_t misses) { return hits + misses != 0u ? 100.0 * static_cast<double>(hits) / static_cast<double>(hits + misses) : 0.0; };
    for (std::size_t index = 0; index < ranked.size() && index < 8u; ++index) {
        const auto& [address, counts] = ranked[index];
        char text[192];
        std::snprintf(text, sizeof(text), "%s0x%llx inline %llu/%llu (%.1f%%) lookup %llu/%llu (%.1f%%)", programs.empty() ? "" : "; ", static_cast<unsigned long long>(address), static_cast<unsigned long long>(counts[0]), static_cast<unsigned long long>(counts[0] + counts[1]), percent(counts[0], counts[1]), static_cast<unsigned long long>(counts[2]), static_cast<unsigned long long>(counts[2] + counts[3]), percent(counts[2], counts[3]));
        programs += text;
    }
    AgcDriver::ProfilePrint_nid_no_patch("[bda-arena] (10 s, APS5_BDA_ARENA=%d) %llu table builds, largest direct range share of readable bytes: mean %.1f%%, min %.1f%%; last table: %u ranges, %u readable (%.1f MiB), largest direct range 0x%llx+%.1f MiB = %.1f%% of readable bytes and 1 of %u readable ranges, next largest %.1f MiB; largest ranges needed for 50%% of readable bytes %u, for 90%% %u; GPU arena hits/reads by program (APS5_BDA_ARENA_COUNT): %s\n", arenaEnabled() ? 1 : 0, static_cast<unsigned long long>(tally.builds), tally.builds != 0u ? 100.0 * tally.shareSum / static_cast<double>(tally.builds) : 0.0, tally.builds != 0u ? 100.0 * tally.shareMin : 0.0, tally.lastRanges, last.readableRanges, mib(last.readable), static_cast<unsigned long long>(last.begin), mib(last.largest), lastShare, last.readableRanges, mib(last.second), last.half, last.most, programs.empty() ? "none" : programs.c_str());
    tally.builds = 0;
    tally.shareSum = 0.0;
    tally.shareMin = 1.0;
    tally.programs.clear();
}

void BdaResources::SetTableMemoryFault(TableMemoryFault fault) {
    auto& tally = TableMemoryTallies();
    tally.fault.store(fault, std::memory_order_relaxed);
    tally.retryAt.store(0, std::memory_order_relaxed);
}

bool BdaResources::TableInDeviceMemory() const {
    return table != nullptr && table->deviceLocal;
}

VkDescriptorBufferInfo BdaResources::Table() const {
    Require(table != nullptr, "BDA page table was not requested");
    return {table->buffer->Handle(), 0, tableBytes};
}

void BdaResources::attachStorePages() const {
    namespace Abi = ShaderRecompiler::BdaAbi;
    if (pages == nullptr) return;
    auto* words = reinterpret_cast<std::uint32_t*>(faultBytes().data());
    const auto address = pages->DeviceAddress();
    words[Abi::StorePagesWord] = static_cast<std::uint32_t>(address);
    words[Abi::StorePagesWord + 1] = static_cast<std::uint32_t>(address >> 32u);
    words[Abi::StorePageBaseWord] = static_cast<std::uint32_t>(pageBase);
    words[Abi::StorePageBaseWord + 1] = static_cast<std::uint32_t>(pageBase >> 32u);
    words[Abi::StorePageSlotsWord] = pageSlots;
    words[Abi::StorePageOverflowWord] = 0;
}

void BdaResources::RecordStorePageGather(Recorder& recorder) const {
    if (pages == nullptr || targetCount == 0) return;
    recorder.RecordStorePageGather(recorder.Commands(), {faultChunk->buffer->DeviceAddress() + faultOffset, pages->DeviceAddress(), targets->DeviceAddress(), pageBase, targetCount, pageSlots});
}

std::vector<GuestBufferMemory::StorePage> BdaResources::TakeStorePages() const {
    return std::exchange(storePages, {});
}

void BdaResources::collectStorePages() const {
    namespace Abi = ShaderRecompiler::BdaAbi;
    storePages.clear();
    if (pages == nullptr) return;
    auto* faultWords = reinterpret_cast<std::uint32_t*>(faultBytes().data());
    pagesOverflowed = faultWords[Abi::StorePageOverflowWord] != 0;
    faultWords[Abi::StorePageOverflowWord] = 0;
    auto* bytes = pages->Bytes().data();
    auto* words = reinterpret_cast<std::uint32_t*>(bytes);
    for (std::uint32_t slot = 0; slot < pageSlots; ++slot) {
        if (words[slot] == 0) continue;
        GuestBufferMemory::StorePage page;
        page.address = pageBase + (static_cast<std::uint64_t>(words[slot] - 1u) << Abi::StorePageShift);
        auto* data = bytes + Abi::StorePageWord(pageSlots, slot) * sizeof(std::uint32_t);
        auto* mask = words + Abi::StoreMaskWord(pageSlots, slot);
        page.data.assign(data, data + Abi::StorePageBytes);
        std::copy(mask, mask + Abi::StoreMaskWords, page.mask.begin());
        std::memset(data, 0, Abi::StorePageBytes);
        std::memset(mask, 0, Abi::StoreMaskWords * sizeof(std::uint32_t));
        words[slot] = 0;
        storePages.push_back(std::move(page));
    }
    if (auto* recorder = Recorder::Active(); recorder != nullptr && recorder->Device() == poolDevice) recorder->KeepStorePagePool(std::move(pages));
}

std::span<const std::byte> BdaResources::TableBytes() const {
    if (table == nullptr) return {};
    return table->Contents().first(tableBytes);
}

bool BdaResources::TableGuardCurrent(VkDevice device, std::span<const ShaderRecompiler::BdaAbi::Range> ranges) {
    if (table == nullptr || tableGuardSerial == MultisampleTargetRangeGeneration()) return true;
    auto generation = tableGuardSerial;
    const auto filtered = ExcludeMultisampleTargetRanges(device, ranges, generation);
    const auto expected = filtered.has_value() ? std::span<const ShaderRecompiler::BdaAbi::Range>(*filtered) : ranges;
    const auto bytes = TableBytes();
    ShaderRecompiler::BdaAbi::Header header{};
    if (bytes.size() < sizeof(header)) return false;
    std::memcpy(&header, bytes.data(), sizeof(header));
    if (header.count != expected.size() || (bytes.size() - sizeof(header)) / sizeof(ShaderRecompiler::BdaAbi::Range) < expected.size()) return false;
    if (!expected.empty() && std::memcmp(bytes.data() + sizeof(header), expected.data(), expected.size() * sizeof(ShaderRecompiler::BdaAbi::Range)) != 0) return false;
    tableGuardSerial = generation;
    return true;
}

VkDescriptorBufferInfo BdaResources::Fault() const {
    return {faultChunk->buffer->Handle(), faultOffset, faultChunk->slotBytes};
}

namespace {
std::atomic<bool> loopGuardTripped{false};
}

bool LoopGuardTripped() {
    return loopGuardTripped.load(std::memory_order_relaxed);
}

void BdaResources::CheckFault() const {
    checkFault(*this);
}

void BdaResources::CheckUse(const BdaResources* record) const {
    const auto& checked = record != nullptr ? *record : *this;
    if (checked.faultChunk == nullptr) return;
    const struct Cleared {
        std::span<std::byte> bytes;
        ~Cleared() {
            if (!faultSlotClean(bytes)) clearFaultSlot(bytes);
        }
    } cleared{checked.faultBytes()};
    checkFault(checked);
}

void BdaResources::checkFault(const BdaResources& record) const {
    if (record.faultChunk == nullptr) return;
    if (const auto bytes = record.faultBytes(); bytes.size() >= ShaderRecompiler::BdaAbi::FaultBufferBytes) {
        auto* words = reinterpret_cast<std::uint32_t*>(bytes.data()) + ShaderRecompiler::BdaAbi::ArenaInlineHitsWord;
        if ((words[0] | words[1] | words[2] | words[3]) != 0u) {
            auto& tally = ArenaTallies();
            std::lock_guard lock(tally.mutex);
            auto& counts = tally.programs[program];
            for (std::size_t index = 0; index < counts.size(); ++index) counts[index] += words[index];
        }
        std::memset(words, 0, 4u * sizeof(std::uint32_t));
    }
    record.collectStorePages();
    if (!reportOnly) markWrittenPages(record);
    ShaderRecompiler::BdaAbi::Fault report{};
    std::memcpy(&report, record.faultBytes().data(), sizeof(report));
    checkStoreFault(report);
    checkFencedStore(report);
    if (report.state == ShaderRecompiler::BdaAbi::FaultState::Empty) {
        Require(static_cast<std::uint32_t>(report.reason) == 0 && report.address == 0 && report.bytes == 0 && report.stage == 0 && report.instruction == 0 && report.claim == 0, "BDA fault record has data without publication");
        if (record.pagesOverflowed) Require(false, "the GPU stored to more pages of resident heap mirrors in one use than the " + std::to_string(record.pageSlots) + " store pages hold (APS5_BDA_STORE_PAGES)");
        if (!reportOnly) checkSrtGuard(record);
        return;
    }
    Require(report.state == ShaderRecompiler::BdaAbi::FaultState::Ready && (report.claim & ~(ShaderRecompiler::BdaAbi::FaultClaimed | ShaderRecompiler::BdaAbi::FaultClaimOtherFaults)) == 0, "incomplete or invalid BDA fault record");
    Require(report.reason != ShaderRecompiler::BdaAbi::FaultReason::InvalidRectangle, "rect-list requires finite nondegenerate axis-aligned positions with equal positive W");
    if (report.reason == ShaderRecompiler::BdaAbi::FaultReason::LoopLimit) {
        // APS5_LOOP_GUARD: the shader left a loop that ran past the guard; the dispatch result is kept.
        loopGuardTripped.store(true, std::memory_order_relaxed);
        LeanShaderVariant::Global().NoteLoopGuardTrip(report.address);
        std::fprintf(stderr, "[gpu] loop guard: the loop exit at pc 0x%x of shader 0x%llx ran past %u evaluations\n", report.instruction, static_cast<unsigned long long>(report.address), report.bytes);
        std::memset(record.faultBytes().data(), 0, record.faultBytes().size());
        record.attachStorePages();
        return;
    }
    if (report.reason == ShaderRecompiler::BdaAbi::FaultReason::ImageTable) {
        const auto table = std::find_if(imageTables.begin(), imageTables.end(), [&](const ImageTableFaults& candidate) { return candidate.stage == report.stage; });
        const auto* tables = table != imageTables.end() ? &*table : imageTables.size() == 1 ? &imageTables.front() : nullptr;
        std::ostringstream message;
        message << "image table: shader 0x" << std::hex << (tables != nullptr ? tables->shader : 0u) << std::dec << " stage " << report.stage << " pc 0x" << std::hex << report.instruction << " selected the descriptor at 0x" << report.address << std::dec;
        if (tables != nullptr && report.bytes < tables->poison.size()) {
            const auto& poison = tables->poison[report.bytes];
            if (poison.dwordCount != 0) {
                message << " (words";
                for (std::uint32_t index = 0; index < poison.dwordCount && index < poison.words.size(); ++index) message << ' ' << std::hex << std::setw(8) << std::setfill('0') << poison.words[index];
                message << std::dec << ")";
            }
            message << ": " << ShaderRecompiler::ImageTableAbi::PoisonReasonName(static_cast<ShaderRecompiler::ImageTableAbi::PoisonReason>(poison.reason));
            if (report.bytes < tables->messages.size() && tables->messages[report.bytes] != nullptr && !tables->messages[report.bytes]->empty()) message << ": " << *tables->messages[report.bytes];
        } else {
            message << ": poison entry " << report.bytes;
        }
        throw std::runtime_error(message.str());
    }
    const auto stageTable = std::find_if(imageTables.begin(), imageTables.end(), [&](const ImageTableFaults& candidate) { return candidate.stage == report.stage; });
    const auto runtimeShader = std::find_if(runtimeImageShaders.begin(), runtimeImageShaders.end(), [&](const auto& entry) { return entry.first == report.stage; });
    const std::uint64_t shaderAddress = stageTable != imageTables.end() ? stageTable->shader : runtimeShader != runtimeImageShaders.end() ? runtimeShader->second : 0u;
    if (report.reason == ShaderRecompiler::BdaAbi::FaultReason::BindlessMiss && runtimeShader != runtimeImageShaders.end()) {
        if (ShaderRecompiler::RuntimeImageDescriptors::Deny(runtimeShader->second)) {
            std::fprintf(stderr, "[runtime-images] shader 0x%llx stage %u pc 0x%x missed while the miss ring was full; it read zeros this time and its later uses go back to bound descriptors\n", static_cast<unsigned long long>(runtimeShader->second), report.stage, report.instruction);
        }
        std::memset(record.faultBytes().data(), 0, record.faultBytes().size());
        record.attachStorePages();
        return;
    }
    if (report.reason == ShaderRecompiler::BdaAbi::FaultReason::BindlessRefused && textureService != nullptr) {
        if (const auto rejection = textureService->Rejection(report.bytes + 1u); rejection.has_value()) {
            std::ostringstream message;
            message << "image table: shader 0x" << std::hex << shaderAddress << std::dec << " stage " << report.stage << " pc 0x" << std::hex << report.instruction << " selected the descriptor at 0x" << report.address << std::dec << " through the bindless heap " << *rejection;
            throw std::runtime_error(message.str());
        }
    }
    if (report.reason == ShaderRecompiler::BdaAbi::FaultReason::BindlessMiss || report.reason == ShaderRecompiler::BdaAbi::FaultReason::BindlessRefused) {
        Require(report.reason == ShaderRecompiler::BdaAbi::FaultReason::BindlessRefused || report.address == 0u, "invalid bindless image fault payload");
        std::ostringstream message;
        message << "bindless images: shader ";
        if (shaderAddress != 0u) message << "0x" << std::hex << shaderAddress << std::dec;
        else message << "address unavailable";
        message << " stage " << report.stage << " pc 0x" << std::hex << report.instruction << std::dec;
        if (report.reason == ShaderRecompiler::BdaAbi::FaultReason::BindlessMiss) message << " missed in the device image table while its miss ring was full (" << report.bytes << " records), so the descriptor was not recorded";
        else message << " selected the refused device image table entry " << report.bytes;
        if (report.address != 0u) message << " (descriptor at 0x" << std::hex << report.address << std::dec << ")";
        throw std::runtime_error(message.str());
    }
    std::ostringstream message;
    if (report.reason == ShaderRecompiler::BdaAbi::FaultReason::UnlinkedCall) {
        message << "shader stage " << report.stage << " called address 0x" << std::hex << report.address << " at program counter 0x" << report.instruction << ", which no linked callee of that call matches";
        throw std::runtime_error(message.str());
    }
    if (report.reason == ShaderRecompiler::BdaAbi::FaultReason::SplitState) {
        message << "shader stage " << report.stage << ": a split table call part resumed a lane whose s" << report.bytes << " holds 0x" << std::hex << (report.address & 0xffffffffu) << ", but the part was compiled for the value 0x" << (report.address >> 32u) << " that the program sets before the loop, because only callees write that register";
        throw std::runtime_error(message.str());
    }
    if (report.reason == ShaderRecompiler::BdaAbi::FaultReason::StorePages) {
        message << "BDA store at 0x" << std::hex << report.address << std::dec << " (" << report.bytes << " bytes, instruction 0x" << std::hex << report.instruction << std::dec << ") into a heap mirror found none of the " << pageSlots << " store pages free (APS5_BDA_STORE_PAGES)";
        throw std::runtime_error(message.str());
    }
    if (report.reason == ShaderRecompiler::BdaAbi::FaultReason::WindowLaneSpill) {
        message << "shader stage " << report.stage << ": a relative write stored " << report.bytes << " in lane " << (report.address >> 32u) << " of vector window slot " << (report.address & 0xffffffffu) << ", which holds a scalar spilled with v_writelane_b32 that a later v_readlane_b32 was replaced with";
        throw std::runtime_error(message.str());
    }
    message << "BDA access failed: address=0x" << std::hex << report.address << " instruction=0x" << report.instruction << std::dec << " bytes=" << report.bytes << " stage=" << report.stage << " reason=" << static_cast<std::uint32_t>(report.reason) << " program=0x" << std::hex << program << std::dec;
    if (report.reason == ShaderRecompiler::BdaAbi::FaultReason::Permission && table != nullptr) {
        const auto bytes = table->Contents();
        ShaderRecompiler::BdaAbi::Header header{};
        std::memcpy(&header, bytes.data(), sizeof(header));
        for (std::uint32_t index = 0; index < header.count; ++index) {
            ShaderRecompiler::BdaAbi::Range range{};
            std::memcpy(&range, bytes.data() + sizeof(header) + index * sizeof(range), sizeof(range));
            if (report.address < range.begin || report.address >= range.end) continue;
            message << std::hex << "; the store hit 0x" << range.begin << "+0x" << range.end - range.begin << ", read-only in the BDA table: stores through GPU-selected descriptors and FLAT/GLOBAL addresses reach only writable ranges imported in place, not ones served by a mirror or a copy (past APS5_HOST_IMPORT_MIB, or refused by the driver)";
            break;
        }
    }
    if (report.reason == ShaderRecompiler::BdaAbi::FaultReason::Unaligned) {
        if (ShaderRecompiler::BdaAbi::OtherFaults(report) == 0) throw BdaUnalignedAccess(message.str(), report.instruction);
        message << "; a fault of another kind was recorded in the same dispatch";
    }
    throw std::runtime_error(message.str());
}

}

namespace AgcDriver::Graphics {

void BdaResources::SetRuntimeImageShaders(std::vector<std::pair<std::uint32_t, std::uint64_t>> shaders) {
    runtimeImageShaders = std::move(shaders);
}

void BdaResources::SetImageTables(std::vector<ImageTableFaults> tables, std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges) {
    imageTables = std::move(tables);
    imageTableRanges = std::move(ranges);
}

void BdaResources::SetSrtGuards(std::vector<SrtGuardFaults> guards) {
    srtGuards = std::move(guards);
}

void BdaResources::checkSrtGuard(const BdaResources& faults) const {
    namespace Abi = ShaderRecompiler::BdaAbi;
    std::uint32_t guard = 0;
    std::memcpy(&guard, faults.faultBytes().data() + Abi::SrtGuardWord * sizeof(std::uint32_t), sizeof(guard));
    if (guard == 0) return;
    const auto stage = guard >> Abi::SrtGuardStageShift;
    const auto record = guard & ((1u << Abi::SrtGuardStageShift) - 1u);
    const auto found = std::find_if(srtGuards.begin(), srtGuards.end(), [&](const SrtGuardFaults& candidate) { return candidate.stage == stage; });
    const auto* guards = found != srtGuards.end() ? &*found : srtGuards.size() == 1 ? &srtGuards.front() : nullptr;
    Require(guards != nullptr && record + 2u < guards->flattenedSrt.size(), "a guarded SRT read faulted without its poison record");
    const auto& words = guards->flattenedSrt;
    const auto address = static_cast<std::uint64_t>(words[record + 1u]) | (static_cast<std::uint64_t>(words[record + 2u]) << 32u);
    std::ostringstream message;
    message << "BDA access failed: address=0x" << std::hex << address << " instruction=0x" << words[record] << std::dec << " bytes=4 stage=" << stage << " reason=" << static_cast<std::uint32_t>(Abi::FaultReason::Unmapped);
    throw std::runtime_error(message.str());
}

std::vector<std::pair<std::uint64_t, std::uint64_t>> BdaResources::TakeWrittenPages() const {
    return std::exchange(writtenPages, {});
}

void BdaResources::failStoreProof(std::uint64_t address, std::uint64_t bytes, const StoreFreeShader* shader, const char* outcome) const {
    std::ostringstream message;
    message << "[store-proof] program 0x" << std::hex << program;
    for (const auto& candidate : storeFreeShaders) {
        if (shader == nullptr || shader == &candidate) message << " variant 0x" << candidate.variant << " (stage " << std::dec << candidate.stage << std::hex << ')';
    }
    message << " stored to 0x" << address << "+0x" << bytes << " and " << outcome << ", but its stores are proven to miss guest memory (APS5_PROVE_STORES); CPU reads may have skipped waiting for it, so the run stops\n";
    std::fputs(message.str().c_str(), stderr);
    std::fflush(stderr);
    std::abort();
}

void BdaResources::checkStoreFault(const ShaderRecompiler::BdaAbi::Fault& report) const {
    namespace Abi = ShaderRecompiler::BdaAbi;
    if (storeFreeShaders.empty() || report.state != Abi::FaultState::Ready || report.address >= Abi::WrittenAddressLimit || (report.reason != Abi::FaultReason::Unmapped && report.reason != Abi::FaultReason::Permission)) return;
    for (const auto& shader : storeFreeShaders) {
        if (shader.stage == report.stage && SpirvStoresAt(shader.spirv.Words(), report.instruction)) failStoreProof(report.address, report.bytes, &shader, "was refused by the address table");
    }
}

void BdaResources::checkFencedStore(const ShaderRecompiler::BdaAbi::Fault& report) const {
    namespace Abi = ShaderRecompiler::BdaAbi;
    if (storeFence.empty() || report.state != Abi::FaultState::Ready) return;
    if ((report.reason == Abi::FaultReason::LoopLimit || report.reason == Abi::FaultReason::BindlessMiss) && Abi::OtherFaults(report) != 0u) {
        std::ostringstream message;
        message << "[htile-fence] program 0x" << std::hex << program << " stage " << std::dec << report.stage << " instruction 0x" << std::hex << report.instruction << ": the use recorded a kept fault (reason " << std::dec << static_cast<std::uint32_t>(report.reason) << ") and dropped later faults, so a store into a fenced HTILE (APS5_HTILE_STORE_FENCE) cannot be ruled out and the run stops\n";
        std::fputs(message.str().c_str(), stderr);
        std::fflush(stderr);
        std::abort();
    }
    if (report.reason != Abi::FaultReason::Permission) return;
    const auto bytes = std::max<std::uint64_t>(report.bytes, 1u);
    const auto end = report.address > std::numeric_limits<std::uint64_t>::max() - bytes ? std::numeric_limits<std::uint64_t>::max() : report.address + bytes;
    const auto found = std::partition_point(storeFence.begin(), storeFence.end(), [&](const auto& span) { return span.second <= report.address; });
    if (found == storeFence.end() || found->first >= end) return;
    std::ostringstream message;
    message << "[htile-fence] program 0x" << std::hex << program << " stage " << std::dec << report.stage << " instruction 0x" << std::hex << report.instruction << ": store into fenced HTILE 0x" << report.address << "+0x" << report.bytes << " (APS5_HTILE_STORE_FENCE) of the live depth surface HTILE 0x" << found->first << "-0x" << found->second << " through an unbounded address; the fence refused it and CPU reads of the HTILE did not wait for this work, so the run stops\n";
    std::fputs(message.str().c_str(), stderr);
    std::fflush(stderr);
    std::abort();
}

namespace {

bool WrittenPredictionProfiled() {
    static const bool profiled = std::getenv("APS5_PROFILE_WRITTEN_PREDICTION") != nullptr;
    return profiled;
}

struct WrittenHistory {
    std::deque<std::vector<std::uint64_t>> recent;
    std::uint64_t uses = 0;
    std::uint64_t hits = 0;
    std::uint64_t repeats = 0;
    std::uint64_t pages = 0;
    std::uint64_t outside = 0;
    std::uint64_t empty = 0;
};

struct WrittenPrediction {
    AgcDriver::Mutex mutex;
    std::unordered_map<std::uint64_t, WrittenHistory> programs;
    std::chrono::steady_clock::time_point lastReport = std::chrono::steady_clock::now();
};

WrittenPrediction& Predictions() {
    static WrittenPrediction state;
    return state;
}

constexpr std::size_t PredictionUses = 4;

void notePredictedPages(std::uint64_t program, std::vector<std::uint64_t> pages) {
    std::sort(pages.begin(), pages.end());
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
    auto& state = Predictions();
    std::lock_guard lock(state.mutex);
    auto& history = state.programs[program];
    ++history.uses;
    history.pages += pages.size();
    if (pages.empty()) ++history.empty;
    if (history.recent.size() == PredictionUses) {
        std::vector<std::uint64_t> predicted;
        for (const auto& use : history.recent) predicted.insert(predicted.end(), use.begin(), use.end());
        std::sort(predicted.begin(), predicted.end());
        predicted.erase(std::unique(predicted.begin(), predicted.end()), predicted.end());
        std::uint64_t outside = 0;
        for (const auto page : pages) {
            if (!std::binary_search(predicted.begin(), predicted.end(), page)) ++outside;
        }
        if (outside == 0) ++history.hits;
        history.outside += outside;
        if (pages == history.recent.back()) ++history.repeats;
    }
    history.recent.push_back(std::move(pages));
    if (history.recent.size() > PredictionUses) history.recent.pop_front();
    const auto now = std::chrono::steady_clock::now();
    if (now - state.lastReport < std::chrono::seconds(10)) return;
    state.lastReport = now;
    std::vector<std::pair<std::uint64_t, const WrittenHistory*>> sorted;
    sorted.reserve(state.programs.size());
    std::uint64_t uses = 0, judged = 0, hits = 0;
    for (const auto& [address, entry] : state.programs) {
        sorted.emplace_back(address, &entry);
        uses += entry.uses;
        judged += entry.uses > PredictionUses ? entry.uses - PredictionUses : 0;
        hits += entry.hits;
    }
    std::sort(sorted.begin(), sorted.end(), [](const auto& left, const auto& right) {
        const bool leftWrote = left.second->empty != left.second->uses;
        const bool rightWrote = right.second->empty != right.second->uses;
        if (leftWrote != rightWrote) return leftWrote;
        return left.second->uses > right.second->uses;
    });
    std::uint64_t silent = 0, silentUses = 0;
    for (const auto& [address, entry] : sorted) {
        if (entry->empty != entry->uses) continue;
        ++silent;
        silentUses += entry->uses;
    }
    char head[160];
    std::snprintf(head, sizeof(head), " %llu programs (%llu uses) never wrote a page through the table;", static_cast<unsigned long long>(silent), static_cast<unsigned long long>(silentUses));
    std::string text = head;
    for (std::size_t index = 0; index < sorted.size() && index < 32; ++index) {
        const auto& [address, entry] = sorted[index];
        const auto checked = entry->uses > PredictionUses ? entry->uses - PredictionUses : 0;
        char item[200];
        std::snprintf(item, sizeof(item), " [0x%llx uses %llu: inside the last %zu uses' pages %.1f%%, same pages as the last use %.1f%%, %.1f pages per use, %.2f outside per checked use, %llu wrote nothing]", static_cast<unsigned long long>(address), static_cast<unsigned long long>(entry->uses), PredictionUses, checked != 0 ? 100.0 * static_cast<double>(entry->hits) / static_cast<double>(checked) : 0.0, checked != 0 ? 100.0 * static_cast<double>(entry->repeats) / static_cast<double>(checked) : 0.0, entry->uses != 0 ? static_cast<double>(entry->pages) / static_cast<double>(entry->uses) : 0.0, checked != 0 ? static_cast<double>(entry->outside) / static_cast<double>(checked) : 0.0, static_cast<unsigned long long>(entry->empty));
        text += item;
    }
    text += " never wrote, every program by uses:";
    for (const auto& [address, entry] : sorted) {
        if (entry->empty != entry->uses) continue;
        char item[48];
        std::snprintf(item, sizeof(item), " 0x%llx x%llu", static_cast<unsigned long long>(address), static_cast<unsigned long long>(entry->uses));
        text += item;
    }
    AgcDriver::ProfilePrint_nid_no_patch("[written-prediction] (cumulative) %zu address-storing programs, %llu uses, %llu checked against their previous %zu uses, %.1f%% wrote only pages those uses wrote; by program (those that wrote first, then most uses):%s\n", state.programs.size(), static_cast<unsigned long long>(uses), static_cast<unsigned long long>(judged), PredictionUses, judged != 0 ? 100.0 * static_cast<double>(hits) / static_cast<double>(judged) : 0.0, text.c_str());
}

}

void BdaResources::markWrittenPages(const BdaResources& record) const {
    namespace Abi = ShaderRecompiler::BdaAbi;
    auto* words = reinterpret_cast<std::uint32_t*>(record.faultBytes().data());
    Require(words[Abi::WrittenOverflowWord] == 0, "more than " + std::to_string(Abi::WrittenPageSlots) + " chunks of " + std::to_string(Abi::WrittenChunkPages) + " pages stored to through the BDA table in one use are not implemented");
    const auto count = words[Abi::WrittenCountWord];
    const bool predicted = WrittenPredictionProfiled() && program != 0 && storeFreeShaders.empty();
    std::vector<std::uint64_t> usedPages;
    if (predicted) {
        for (const auto& page : record.storePages) usedPages.push_back(page.address >> Abi::WrittenPageShift);
    }
    if (count == 0) {
        if (predicted) notePredictedPages(program, std::move(usedPages));
        return;
    }
    Require(Abi::ForEachWrittenRange(words, [&](std::uint64_t begin, std::size_t bytes) {
        const auto end = begin + bytes;
        if (predicted) {
            for (auto page = begin >> Abi::WrittenPageShift; page < (end + (1u << Abi::WrittenPageShift) - 1u) >> Abi::WrittenPageShift; ++page) usedPages.push_back(page);
        }
        if (!storeFreeShaders.empty()) failStoreProof(begin, bytes, nullptr, "changed guest memory");
        for (const auto& [base, size] : imageTableRanges) {
            if (size != 0 && begin < base + size && base < end) {
                std::ostringstream message;
                message << "image table at 0x" << std::hex << base << " is written by its own dispatch";
                Require(false, message.str());
            }
        }
        auto cursor = begin;
        auto shadowed = std::partition_point(shadowedRanges.begin(), shadowedRanges.end(), [&](const auto& range) { return range.second <= begin; });
        const auto mark = [&](std::uint64_t from, std::uint64_t to) {
            if (from >= to) return;
            GuestMemory::MarkPossiblyWritten(from, static_cast<std::size_t>(to - from));
            Recorder::NoteWrittenPagesForWaits(from, to);
            writtenPages.emplace_back(from, to);
        };
        for (; shadowed != shadowedRanges.end() && shadowed->first < end && cursor < end; ++shadowed) {
            mark(cursor, std::max(cursor, shadowed->first));
            cursor = std::max(cursor, shadowed->second);
        }
        mark(cursor, end);
    }), "invalid BDA written-page record");
    if (predicted) notePredictedPages(program, std::move(usedPages));
    for (std::uint32_t claim = 0; claim < count; ++claim) {
        const auto slot = words[Abi::WrittenListWord + claim];
        words[Abi::WrittenSlotsWord + 2 * slot] = 0;
        words[Abi::WrittenSlotsWord + 2 * slot + 1] = 0;
    }
    words[Abi::WrittenCountWord] = 0;
}

}
