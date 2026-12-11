#include "prx/libSceAgcDriver/Execution/include/ProfileOutput.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/PerformanceOverlay.hpp"
#include <cstdlib>
#include <array>
#include <chrono>
#include <deque>
#include <mutex>
#include <unordered_set>

namespace AgcDriver::DriverDetail {

namespace {

class RecentKeys {
public:
    explicit RecentKeys(std::size_t capacity) : capacity(capacity) {}
    bool Contains(std::uint64_t key) const { return keys.contains(key); }
    void Add(std::uint64_t key) {
        if (!keys.insert(key).second) return;
        order.push_back(key);
        if (order.size() <= capacity) return;
        keys.erase(order.front());
        order.pop_front();
    }
    void Remove(std::uint64_t key) { keys.erase(key); }

private:
    std::size_t capacity;
    std::unordered_set<std::uint64_t> keys;
    std::deque<std::uint64_t> order;
};

struct DrawMissProfile {
    std::mutex mutex;
    RecentKeys seen{std::size_t{1} << 20u};
    RecentKeys evicted{std::size_t{1} << 20u};
    RecentKeys shapes{std::size_t{1} << 18u};
    std::array<std::uint64_t, 5> lookups{};
    std::array<std::uint64_t, 5> reported{};
    std::uint64_t insertedVariants = 0, wordBytes = 0, metadataBytes = 0, totalBytes = 0;
    std::chrono::steady_clock::time_point lastReport = std::chrono::steady_clock::now();
};

DrawMissProfile& drawMissProfile() {
    static auto* profile = new DrawMissProfile();
    return *profile;
}

}

bool DrawMissesProfiled() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_PROFILE_DRAW_MISSES");
        return text != nullptr && text[0] != '\0' && text[0] != '0';
    }();
    return enabled;
}

void NoteDrawKeyEvicted(std::uint64_t key) {
    if (!DrawMissesProfiled()) return;
    auto& profile = drawMissProfile();
    std::lock_guard lock(profile.mutex);
    profile.evicted.Add(key);
}

void NoteDrawVariantInsert(std::uint64_t wordBytes, std::uint64_t metadataBytes, std::uint64_t totalBytes) {
    if (!DrawMissesProfiled()) return;
    auto& profile = drawMissProfile();
    std::lock_guard lock(profile.mutex);
    ++profile.insertedVariants;
    profile.wordBytes += wordBytes;
    profile.metadataBytes += metadataBytes;
    profile.totalBytes += totalBytes;
}

void NoteDrawKeyLookup(std::uint64_t key, std::uint64_t shape, bool found) {
    if (!DrawMissesProfiled()) return;
    auto& profile = drawMissProfile();
    std::lock_guard lock(profile.mutex);
    std::size_t kind = 0;
    if (found) kind = 0;
    else if (profile.evicted.Contains(key)) kind = 1;
    else if (profile.seen.Contains(key)) kind = 2;
    else if (shape != 0 && profile.shapes.Contains(shape)) kind = 3;
    else kind = 4;
    ++profile.lookups[kind];
    if (found) profile.evicted.Remove(key);
    profile.seen.Add(key);
    if (shape != 0) profile.shapes.Add(shape);
    const auto now = std::chrono::steady_clock::now();
    if (now - profile.lastReport < std::chrono::seconds(10)) return;
    profile.lastReport = now;
    std::array<unsigned long long, 5> delta{};
    for (std::size_t i = 0; i < delta.size(); ++i) delta[i] = profile.lookups[i] - profile.reported[i];
    profile.reported = profile.lookups;
    const auto per = [&](std::uint64_t bytes) { return profile.insertedVariants != 0 ? static_cast<double>(bytes) / static_cast<double>(profile.insertedVariants) : 0.0; };
    AgcDriver::ProfilePrint_nid_no_patch("[draw-misses] (10 s) lookups by outcome: entry found %llu; no entry: key evicted earlier %llu, key looked up earlier but never inserted or inserted and evicted more than 2^20 keys ago %llu, new key of a shape seen before %llu, new key of a new shape %llu; (keys and shapes remembered: the last 2^20 / 2^18); inserted variants so far %llu at %.0f bytes each (%.0f of captured words, %.0f of compiled metadata on first reference)\n", delta[0], delta[1], delta[2], delta[3], delta[4], static_cast<unsigned long long>(profile.insertedVariants), per(profile.totalBytes), per(profile.wordBytes), per(profile.metadataBytes));
}

bool Driver::traceDrawCache() {
    static const bool trace = std::getenv("APS5_TRACE_DRAW_CACHE") != nullptr;
    return trace;
}

void Driver::traceInsert(std::unordered_set<std::uint64_t>& set, std::uint64_t key) {
    if (set.size() >= (1u << 16u)) set.clear();
    set.insert(key);
}

void Driver::maybeReportDrawCache(bool profile) {
    auto& counters = drawEntryCounters;
    if (!profile && !traceDrawCache()) return;
    const auto now = std::chrono::steady_clock::now();
    if (now - counters.lastReport < std::chrono::seconds(10)) return;
    reportDrawCache(counters, profile);
    counters.lastReport = now;
}

void Driver::reportDrawCache(DrawEntryCounters& counters, bool profile) {
    const auto count = [](std::uint64_t value) { return static_cast<unsigned long long>(value); };
    const auto miss = [&](DrawMiss reason) { return count(counters.misses[static_cast<std::size_t>(reason)]); };
    std::string text;
    if (traceDrawCache()) {
        char line[1536];
        std::uint64_t misses = 0;
        for (const auto value : counters.misses) misses += value;
        std::snprintf(line, sizeof(line), "[draw-cache] 10 s: %llu lookups, %llu hits (%.1f%%), %llu stage misses, %llu without an entry, %llu data-only hits (stages: %llu reused, %llu compiled; %llu verified); no entry: new registers %llu, user words/pointers only %llu, evicted %llu, seen but never inserted %llu; stage misses: front differing %llu, fragment differing %llu, other differing %llu, recaptured over queued stores %llu, layout %llu, gate %llu, stage count %llu; differing captures: same runs %llu (%.1f words changed each), other runs %llu; %zu entries, %llu evicted (%llu over the byte budget)\n", count(counters.lookups), count(counters.hits), counters.lookups != 0 ? 100.0 * static_cast<double>(counters.hits) / static_cast<double>(counters.lookups) : 0.0, count(misses), count(counters.absent), count(counters.dataHits), count(counters.dataStagesReused), count(counters.dataStagesCompiled), count(counters.dataVerified), count(counters.absentNewRegisters), count(counters.absentUserWords), count(counters.absentEvicted), count(counters.absentNeverInserted), miss(DrawMiss::FrontDiffering), miss(DrawMiss::FragmentDiffering), miss(DrawMiss::OtherDiffering), miss(DrawMiss::QueuedStores), miss(DrawMiss::Layout), miss(DrawMiss::Gate), miss(DrawMiss::Stages), count(counters.differingSameRuns), counters.differingSameRuns != 0 ? static_cast<double>(counters.differingWords) / static_cast<double>(counters.differingSameRuns) : 0.0, count(counters.differingRunsChanged), drawCache.size(), count(counters.evictions), count(counters.byteEvictions));
        text += line;
        std::snprintf(line, sizeof(line), "[draw-cache] register-key miss component changes (10 s): stable registers %llu, user data %llu, auxiliary registers %llu, device %llu, first shader set %llu, unchanged components %llu\n", count(counters.registerKeyMissChanges[0]), count(counters.registerKeyMissChanges[1]), count(counters.registerKeyMissChanges[2]), count(counters.registerKeyMissChanges[3]), count(counters.registerKeyMissChanges[4]), count(counters.registerKeyMissChanges[5]));
        text += line;
    }
    if (profile) text += profileDrawCacheLines(counters);
    AgcDriver::ProfilePrint_nid_no_patch("%s", text.c_str());
    counters = DrawEntryCounters{};
}

DrawEntryCounters Driver::DrawCacheCounters() {
    std::lock_guard cacheLock(drawCacheMutex);
    return drawEntryCounters;
}

Driver::DispatchCacheFootprint Driver::DrawCacheSize() {
    std::lock_guard cacheLock(drawCacheMutex);
    return {drawCache.size(), drawCacheVariantBytes};
}

OverlayDriverCounters Driver::OverlayCounters() {
    OverlayDriverCounters counters{flipsCounted.load(std::memory_order_relaxed), std::nullopt};
    std::unique_lock cacheLock(drawCacheMutex, std::try_to_lock);
    if (cacheLock.owns_lock()) counters.drawCache = OverlayHits{drawEntryCounters.lookups, drawEntryCounters.hits};
    return counters;
}

std::string Driver::profileDrawCacheLines(const DrawEntryCounters& counters) {
    std::string text;
    const auto append = [&](const char* format, auto... values) {
        char line[2048];
        std::snprintf(line, sizeof(line), format, values...);
        text += line;
    };
    const auto count = [](std::uint64_t value) { return static_cast<unsigned long long>(value); };
    const auto validated = counters.lookups > counters.absent ? counters.lookups - counters.absent : 0;
    const auto miss = [&](DrawMiss reason) { return count(counters.misses[static_cast<std::size_t>(reason)]); };
    std::string ranks;
    for (std::size_t rank = 0; rank < dispatchVariants(); ++rank) {
        char item[32];
        std::snprintf(item, sizeof(item), "%s%llu", rank == 0 ? "" : " / ", count(counters.variantHitsByRank[rank]));
        ranks += item;
    }
    append("[draw-cache] %llu lookups (10 s): %llu no entry (%llu of them data-only hits through the shape: %llu stages reused, %llu compiled), %llu validated in %.1f us each (key, lookup and every stage): %llu hits (every stage equal; stage hits by variant rank 1..k %s), misses by reason: front stage differing %llu, fragment differing %llu, other stage differing %llu, recaptured over queued stores %llu, layout (push offset) %llu, gate %llu, stage count %llu; %llu stage validations (%llu equal, %.2f variants compared each); %llu inserts (%llu shape updates, %llu variants inserted, %llu evicted beyond k, %llu already present, %llu unstable), %zu entries (%llu variants, ~%.1f MiB of a %.1f MiB budget), %llu evictions in total (%llu over the byte budget), %llu LRU moves; verify: %llu hits captured again, %llu stages differed\n", count(counters.lookups), count(counters.absent), count(counters.dataHits), count(counters.dataStagesReused), count(counters.dataStagesCompiled), count(validated), validated != 0 ? counters.validateUs / static_cast<double>(validated) : 0.0, count(counters.hits), ranks.c_str(), miss(DrawMiss::FrontDiffering), miss(DrawMiss::FragmentDiffering), miss(DrawMiss::OtherDiffering), miss(DrawMiss::QueuedStores), miss(DrawMiss::Layout), miss(DrawMiss::Gate), miss(DrawMiss::Stages), count(counters.stageValidations), count(counters.stageEqual), counters.stageValidations != 0 ? static_cast<double>(counters.variantsCompared) / static_cast<double>(counters.stageValidations) : 0.0, count(counters.inserts), count(counters.shapeUpdates), count(counters.variantsInserted), count(counters.variantsEvicted), count(counters.present), count(counters.unstable), drawCache.size(), count(drawCacheVariants), static_cast<double>(drawCacheVariantBytes) / (1024.0 * 1024.0), static_cast<double>(DrawCacheBytes()) / (1024.0 * 1024.0), count(drawCacheEvictions), count(drawCacheByteEvictions), count(counters.touches), count(counters.verifyHits), count(counters.verifyMismatches));
    if (DrawShapeKeys()) append("[draw-cache] shape key (10 s): %llu lookups found an entry, %llu variants refused on pinned user words, %llu hit stages with %llu forwarded user words patched as push data, %llu inserts under a key moved by newly pinned registers\n", count(counters.shapeEntries), count(counters.shapeUserWordRefusals), count(counters.shapeForwardedStages), count(counters.shapeForwardedWords), count(counters.shapeKeysMoved));
    append("[draw-cache] register key (10 s): %llu lookups, %llu hits, key build %.1f us each; decode skipped %llu, partial (state/pixel/programs from the entry) %llu; facade log != table %llu; verify: %llu decodes compared, %llu differed\n", count(counters.registerKeyLookups), count(counters.registerKeyHits), counters.registerKeyLookups != 0 ? counters.keyUs / static_cast<double>(counters.registerKeyLookups) : 0.0, count(counters.decodeSkipped), count(counters.decodePartial), count(counters.facadeMismatches), count(counters.verifyDecodes), count(counters.verifyDecodeMismatches));
    append("[draw-cache] stage data hits (10 s): %llu stages (%llu words refreshed), verified %llu; stage inserts with data positions %llu (%.1f positions each)\n", count(counters.stageDataHits), count(counters.stageDataWords), count(counters.stageDataVerified), count(counters.stageDataInserts), counters.stageDataInserts != 0 ? static_cast<double>(counters.stageDataPositions) / static_cast<double>(counters.stageDataInserts) : 0.0);
    append("[draw-cache] indirect records (10 s): %llu patched words forwarded as push data, %llu stages re-materialized, %llu words refused (walked, not forwarded, or vertex info changed), verified %llu\n", count(counters.recordWordsForwarded), count(counters.recordStagesRecompiled), count(counters.recordWordsRefused), count(counters.recordWordsVerified));
    return text;
}

}
