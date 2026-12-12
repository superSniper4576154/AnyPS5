#include "prx/libSceAgcDriver/Execution/include/ProfileOutput.hpp"
#include "prx/libSceAgcDriver/Execution/include/ComputeAhead.hpp"
#include "SplitStateAbi.hpp"
#include "prx/libSceAgcDriver/Execution/include/PerformanceTimer.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Draw/DrawPipeline.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Memory/DrawWriteRanges.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Diagnostics.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Dispatch/ComputeLookahead.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Dispatch/DispatchInsertGuard.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Dispatch/PlanPins.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Dispatch/QueuedDispatches.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Memory/BufferCopy.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Memory/DwordPatternFill.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Shaders/ShaderRegistry.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Synchronization/DeferredLabels.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/Pm4.hpp"
#include "prx/libSceAgcDriver/Graphics/include/DepthSurface.hpp"
#include "prx/libSceAgcDriver/Graphics/include/MultisampleTarget.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/RuntimeSwitches.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ShaderResources.hpp"
#include "prx/libSceAgcDriver/Graphics/include/State.hpp"
#include "Optimization/ResourceProgram.hpp"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>

namespace AgcDriver::DriverDetail {

namespace {

void AwaitGenericPipeline(const std::shared_ptr<VulkanDevice>& device, const ShaderRecompiler::RecompileResult& shader, std::uint64_t address, const std::function<void()>& check) {
    using Ahead = VulkanDevice::PipelineAhead;
    auto state = device->ComputePipelineAhead(shader);
    if (state == Ahead::Built) {
        NotePipelineGateReady();
        return;
    }
    if (state == Ahead::Unavailable) return;
    const bool newProgram = state == Ahead::Start;
    const auto started = std::chrono::steady_clock::now();
    static CompileBudget demandBudget(std::numeric_limits<std::uint64_t>::max());
    const auto buildHere = [&] {
        try {
            device->PrebuildComputePipeline(shader, address, &demandBudget);
        } catch (const std::exception&) {
        }
    };
    bool boosted = false;
    std::optional<std::chrono::steady_clock::time_point> poolGrace;
    while (state == Ahead::Start || state == Ahead::Building) {
        if (state == Ahead::Start) {
            buildHere();
        } else if (device->HasComputePipeline(shader)) {
            if (!boosted) boosted = device->BoostComputePipelineBuilder(shader);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        } else if (!poolGrace) {
            poolGrace = std::chrono::steady_clock::now() + (PrioritizeComputePrebuild(ComputeLookahead::BuildKey(shader.spirv.ContentHash())) ? ComputeLookahead::PoolStartGrace() : std::chrono::milliseconds(0));
        } else if (std::chrono::steady_clock::now() >= *poolGrace) {
            buildHere();
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        check();
        state = device->ComputePipelineAhead(shader);
    }
    NotePipelineGateBlocked(address, shader.spirv.size(), newProgram, std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - started));
}

PlanPins& indirectPlanPins() {
    static PlanPins pins([] {
        const char* text = std::getenv("APS5_PIN_INDIRECT_PLANS");
        return text != nullptr ? static_cast<std::size_t>(std::strtoull(text, nullptr, 10)) : std::size_t{0};
    }());
    return pins;
}

double MillisecondsSince(std::chrono::steady_clock::time_point started) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
}

void NoteCaptureTrace(CaptureBreakdown& breakdown, const ShaderMemory::CaptureTrace& before, const ShaderMemory::CaptureTrace& after, double waitedMs, std::uint64_t hookWaits) {
    const auto ms = [](std::uint64_t nanoseconds) { return static_cast<double>(nanoseconds) / 1e6; };
    const auto walkNs = after.captureNs - before.captureNs;
    const auto leadNs = after.leadInNs - before.leadInNs;
    const auto tailNs = after.tailNs - before.tailNs;
    const auto readNs = after.readNs - before.readNs;
    breakdown.ms[CaptureStepMemoryCapture] += ms(walkNs);
    breakdown.ms[CaptureStepPlanLeadIn] += ms(leadNs);
    breakdown.ms[CaptureStepWalkReads] += ms(readNs);
    breakdown.ms[CaptureStepWalkCompute] += walkNs > leadNs + tailNs + readNs ? ms(walkNs - leadNs - tailNs - readNs) : 0.0;
    breakdown.ms[CaptureStepMaterializeTail] += ms(tailNs);
    breakdown.ms[CaptureStepPageFetch] += ms(after.pageFetchNs - before.pageFetchNs);
    breakdown.ms[CaptureStepWordSyncs] += ms(after.wordSyncNs - before.wordSyncNs);
    breakdown.ms[CaptureStepHookWaits] += waitedMs;
    breakdown.ms[CaptureStepPendingQueries] += ms(after.queryNs - before.queryNs);
    breakdown.ms[CaptureStepQueuedWrites] += ms(after.queuedWriteNs - before.queuedWriteNs);
    breakdown.counts[CaptureCountCaptures] += after.captures - before.captures;
    breakdown.counts[CaptureCountReadCalls] += after.readCalls - before.readCalls;
    breakdown.counts[CaptureCountReadWordsCalls] += after.readWordsCalls - before.readWordsCalls;
    breakdown.counts[CaptureCountWords] += after.words - before.words;
    breakdown.counts[CaptureCountPages] += after.pagesAdded - before.pagesAdded;
    breakdown.counts[CaptureCountPagesWordwise] += after.pagesWordwise - before.pagesWordwise;
    breakdown.counts[CaptureCountWordSyncs] += after.wordSyncs - before.wordSyncs;
    breakdown.counts[CaptureCountWordsKnown] += after.wordsKnown - before.wordsKnown;
    breakdown.counts[CaptureCountWordsRaw] += after.wordsRaw - before.wordsRaw;
    breakdown.counts[CaptureCountQueries] += after.queries - before.queries;
    breakdown.counts[CaptureCountHookWaits] += hookWaits;
}

struct PipelineSkips {
    std::mutex mutex;
    std::map<std::uint64_t, std::uint64_t> skipped;
};

PipelineSkips& pipelineSkips() {
    static PipelineSkips skips;
    return skips;
}

void NotePipelineSkip(std::uint64_t address, std::size_t words) {
    auto& skips = pipelineSkips();
    LabProfile::Add(LabProfile::SkippedWhileBuilding, 1);
    std::lock_guard lock(skips.mutex);
    if (skips.skipped[address]++ == 0) std::fprintf(stderr, "[dispatch] skipping the dispatches of compute shader 0x%llx while its pipeline builds (%zu SPIR-V words)\n", static_cast<unsigned long long>(address), words);
}

void NotePipelineReady(std::uint64_t address) {
    auto& skips = pipelineSkips();
    std::lock_guard lock(skips.mutex);
    const auto found = skips.skipped.find(address);
    if (found == skips.skipped.end()) return;
    std::fprintf(stderr, "[dispatch] compute shader 0x%llx: its pipeline is ready after %llu skipped dispatches\n", static_cast<unsigned long long>(address), static_cast<unsigned long long>(found->second));
    skips.skipped.erase(found);
}

struct PipelineWaits {
    std::mutex mutex;
    std::map<std::pair<std::uint64_t, std::uint64_t>, std::chrono::steady_clock::time_point> deadlines;
};

PipelineWaits& pipelineWaits() {
    static auto* waits = new PipelineWaits();
    return *waits;
}

std::chrono::steady_clock::time_point PipelineWaitDeadline(const ShaderRecompiler::SpirvContentHash& content) {
    auto& waits = pipelineWaits();
    std::lock_guard lock(waits.mutex);
    return waits.deadlines.try_emplace({content.low, content.high}, std::chrono::steady_clock::now() + AsyncDrawWaitLimit()).first->second;
}

void ForgetPipelineWait(const ShaderRecompiler::SpirvContentHash& content) {
    auto& waits = pipelineWaits();
    std::lock_guard lock(waits.mutex);
    waits.deadlines.erase({content.low, content.high});
}

constexpr std::uint32_t computeStartX = 0x204;
constexpr std::uint32_t computeStartY = 0x205;
constexpr std::uint32_t computeStartZ = 0x206;

bool RegionsQueued(std::span<const ShaderRecompiler::MemoryRegion> regions) {
    return std::any_of(regions.begin(), regions.end(), [](const ShaderRecompiler::MemoryRegion& region) { return DrawPipeline::Queue0().Overlaps(region.guestAddress, region.bytes.size()); });
}

void AppendRegionRanges(std::span<const ShaderRecompiler::MemoryRegion> regions, std::vector<DrawPipeline::Range>& ranges) {
    ranges.reserve(ranges.size() + regions.size());
    for (const auto& region : regions) ranges.emplace_back(region.guestAddress, region.guestAddress + region.bytes.size());
}

bool DispatchItemsEnabled() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_PIPELINE_DISPATCH");
        return text != nullptr && text[0] != '\0' && text[0] != '0';
    }();
    return enabled || QueuedDispatches();
}

enum class ItemFallback : std::size_t { Miss, Reads, NoRecipe, Writes, Verify, Count };
std::atomic<void (*)(std::span<const Graphics::GuestMemorySnapshot>)> dispatchItemHook{nullptr};

constexpr std::array<const char*, static_cast<std::size_t>(ItemFallback::Count)> ItemFallbackNames{"miss", "reads", "no recipe", "writes", "verify"};
std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(ItemFallback::Count)> itemFallbacks{};
std::atomic<std::uint64_t> itemCommits{0};
std::atomic<std::uint64_t> itemRebuilds{0};
std::atomic<std::uint64_t> itemMisses{0};
std::atomic<std::uint64_t> itemRecipeLess{0};
std::atomic<std::uint64_t> itemNotPlain{0};

bool DispatchMissItemsEnabled() {
    return QueuedDispatches() || Graphics::RuntimeSwitches::Set(Graphics::RuntimeSwitch::PipelineDispatchMisses);
}

bool ItemsEnabledFor(bool indirect) {
    return indirect ? QueuedIndirectDispatches() : DispatchItemsEnabled();
}

bool MissItemsEnabledFor(bool indirect) {
    return indirect ? QueuedIndirectDispatches() : DispatchMissItemsEnabled();
}

void NoteItemFallback(ItemFallback reason) {
    itemFallbacks[static_cast<std::size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
}

void ReportDispatchItems(bool profile) {
    static auto lastReport = std::chrono::steady_clock::now();
    if (!profile) return;
    const auto now = std::chrono::steady_clock::now();
    if (now - lastReport < std::chrono::seconds(10)) return;
    lastReport = now;
    std::string drained;
    for (std::size_t i = 0; i < ItemFallbackNames.size(); ++i) {
        char item[48];
        std::snprintf(item, sizeof(item), " %s %llu", ItemFallbackNames[i], static_cast<unsigned long long>(itemFallbacks[i].load(std::memory_order_relaxed)));
        drained += item;
    }
    AgcDriver::ProfilePrint_nid_no_patch("[dispatch-item] %llu commit items (%llu recipes rebuilt on the committer, %llu queued after a cache miss, %llu queued without a recipe, %llu cached ones kept off the queue as not plain); drained instead, cumulative:%s\n", static_cast<unsigned long long>(itemCommits.load(std::memory_order_relaxed)), static_cast<unsigned long long>(itemRebuilds.load(std::memory_order_relaxed)), static_cast<unsigned long long>(itemMisses.load(std::memory_order_relaxed)), static_cast<unsigned long long>(itemRecipeLess.load(std::memory_order_relaxed)), static_cast<unsigned long long>(itemNotPlain.load(std::memory_order_relaxed)), drained.c_str());
}

std::size_t CountFromText(const char* text) {
    return text != nullptr ? static_cast<std::size_t>(std::strtoull(text, nullptr, 10)) : std::size_t{0};
}

std::size_t PrepareAheadVerifyEvery() {
    static const std::size_t every = CountFromText(std::getenv("APS5_VERIFY_PREPARE_AHEAD"));
    return every;
}

enum class PrepareAheadEvent : std::size_t { Prepared, Failed, Adopted, Refused, Stale, Verified, Count };
std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(PrepareAheadEvent::Count)> prepareAheadEvents{};
std::atomic<std::int64_t> prepareAheadReported{0};

void CountPrepareAhead(PrepareAheadEvent event) {
    prepareAheadEvents[static_cast<std::size_t>(event)].fetch_add(1, std::memory_order_relaxed);
}

void NotePrepareAhead(PrepareAheadEvent event) {
    CountPrepareAhead(event);
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    if (!profile) return;
    const auto nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    auto last = prepareAheadReported.load(std::memory_order_relaxed);
    if (last == 0) {
        prepareAheadReported.compare_exchange_strong(last, nowMs);
        return;
    }
    if (nowMs - last < 10000 || !prepareAheadReported.compare_exchange_strong(last, nowMs)) return;
    std::array<unsigned long long, static_cast<std::size_t>(PrepareAheadEvent::Count)> counts{};
    for (std::size_t index = 0; index < counts.size(); ++index) counts[index] = static_cast<unsigned long long>(prepareAheadEvents[index].exchange(0, std::memory_order_relaxed));
    AgcDriver::ProfilePrint_nid_no_patch("[prepare-ahead] (10 s): %llu dispatch preparations made on group-ahead workers (%llu failed); %llu adopted by the queue, %llu refused at adoption (inputs, result or cached object changed), %llu stale (resolve not adopted, cleared, or served by a recipe), %llu verified (APS5_VERIFY_PREPARE_AHEAD)\n", counts[0], counts[1], counts[2], counts[3], counts[4], counts[5]);
}

struct DispatchShape {
    std::array<std::uint32_t, 3> groups{};
    std::uint64_t threads = 0;
    std::optional<std::uint64_t> borderColorTable;
    std::optional<ShaderRecompiler::ImageOverwriteDispatch> overwrite;
};

enum HeldStep : std::size_t { HeldCaptureCheck, HeldLabels, HeldNoteWriters, HeldDeviceCall, HeldAfterDevice, HeldStepCount };
constexpr std::array<const char*, HeldStepCount> HeldStepNames{"capture check", "labels", "note writers", "device call", "after device"};
enum HeldOutside : std::size_t { OutsidePrepare, OutsideMutexWait, OutsideCount };

struct HeldLifetime {
    std::atomic<std::uint64_t> holds{0};
    std::atomic<std::uint64_t> heldNs{0};
    std::atomic<std::uint64_t> partsNs{0};
};

HeldLifetime& heldLifetime() {
    static HeldLifetime lifetime;
    return lifetime;
}

struct HeldSplit {
    std::array<std::uint64_t, 2> holds{};
    std::array<double, 2> heldMs{};
    std::array<double, 2> maxMs{};
    std::array<double, HeldStepCount> stepMs{};
    std::array<double, VulkanDevice::HeldPhaseCount> deviceMs{};
    double deviceOtherMs = 0;
    std::array<double, OutsideCount> outsideMs{};
    std::array<double, 7> prepareMs{};
    std::chrono::steady_clock::time_point lastReport = std::chrono::steady_clock::now();
};

HeldSplit& threadHeldSplit() {
    thread_local HeldSplit split;
    return split;
}

class HeldTiming {
public:
    HeldTiming(bool on, bool indirect, std::uint32_t queue, bool committed = false) : on(on), indirect(indirect), committed(committed), queue(queue) {
        if (!on) return;
        static_cast<void>(VulkanDevice::TakeThreadHeldPhases());
        start = std::chrono::steady_clock::now();
        lap = start;
    }
    HeldTiming(const HeldTiming&) = delete;
    HeldTiming& operator=(const HeldTiming&) = delete;
    ~HeldTiming() { End(); }
    void Step(HeldStep step) {
        if (!on) return;
        const auto now = std::chrono::steady_clock::now();
        stepMs[step] += std::chrono::duration<double, std::milli>(now - lap).count();
        lap = now;
    }
    void Outside(HeldOutside step) {
        if (!on) return;
        const auto now = std::chrono::steady_clock::now();
        outsideMs[step] += std::chrono::duration<double, std::milli>(now - lap).count();
        lap = now;
        if (step == OutsideMutexWait) static_cast<void>(VulkanDevice::TakeThreadHeldPhases());
    }
    void Prepared(const std::shared_ptr<PreparedDispatch>& prepared) {
        if (!on || prepared == nullptr) return;
        const auto phases = VulkanDevice::PreparePhaseMs(*prepared);
        for (std::size_t phase = 0; phase < phases.size(); ++phase) prepareMs[phase] += phases[phase];
    }
    void End() {
        if (!on || ended) return;
        ended = true;
        const auto now = std::chrono::steady_clock::now();
        stepMs[HeldAfterDevice] += std::chrono::duration<double, std::milli>(now - lap).count();
        const auto heldMs = std::max(0.0, std::chrono::duration<double, std::milli>(now - start).count() - outsideMs[OutsidePrepare] - outsideMs[OutsideMutexWait]);
        const auto device = VulkanDevice::TakeThreadHeldPhases();
        double deviceParts = 0;
        for (std::size_t phase = 0; phase < device.size(); ++phase) {
            if (phase != VulkanDevice::HeldHookWaits) deviceParts += device[phase];
        }
        auto& split = threadHeldSplit();
        const std::size_t kind = indirect ? 1 : 0;
        ++split.holds[kind];
        split.heldMs[kind] += heldMs;
        split.maxMs[kind] = std::max(split.maxMs[kind], heldMs);
        double parts = 0;
        for (std::size_t step = 0; step < HeldStepCount; ++step) {
            if (step == HeldDeviceCall) continue;
            split.stepMs[step] += stepMs[step];
            parts += stepMs[step];
        }
        for (std::size_t phase = 0; phase < device.size(); ++phase) split.deviceMs[phase] += device[phase];
        for (std::size_t step = 0; step < OutsideCount; ++step) split.outsideMs[step] += outsideMs[step];
        for (std::size_t phase = 0; phase < prepareMs.size(); ++phase) split.prepareMs[phase] += prepareMs[phase];
        const auto deviceOther = std::max(0.0, stepMs[HeldDeviceCall] - deviceParts);
        split.deviceOtherMs += deviceOther;
        parts += deviceParts + deviceOther;
        auto& lifetime = heldLifetime();
        lifetime.holds.fetch_add(1, std::memory_order_relaxed);
        lifetime.heldNs.fetch_add(static_cast<std::uint64_t>(heldMs * 1e6), std::memory_order_relaxed);
        lifetime.partsNs.fetch_add(static_cast<std::uint64_t>(parts * 1e6), std::memory_order_relaxed);
        if (now - split.lastReport < std::chrono::seconds(10)) return;
        split.lastReport = now;
        std::string report;
        char text[96];
        for (std::size_t step = 0; step < HeldStepCount; ++step) {
            if (step == HeldDeviceCall) {
                for (std::size_t phase = 0; phase < VulkanDevice::HeldHookWaits; ++phase) {
                    std::snprintf(text, sizeof(text), " %s %.1f", VulkanDevice::HeldPhaseName(phase), split.deviceMs[phase]);
                    report += text;
                }
                std::snprintf(text, sizeof(text), " device other %.1f", split.deviceOtherMs);
                report += text;
                continue;
            }
            std::snprintf(text, sizeof(text), " %s %.1f", HeldStepNames[step], split.stepMs[step]);
            report += text;
        }
        if (committed) {
            std::snprintf(text, sizeof(text), "; outside the mutex (ms): prepare %.1f (key %.1f, find %.1f,", split.outsideMs[OutsidePrepare], split.prepareMs[0], split.prepareMs[1]);
            report += text;
            std::snprintf(text, sizeof(text), " precollect %.1f, presync %.1f, stage A %.1f,", split.prepareMs[2], split.prepareMs[3], split.prepareMs[4]);
            report += text;
            std::snprintf(text, sizeof(text), " pipeline %.1f, layouts %.1f), mutex wait %.1f", split.prepareMs[5], split.prepareMs[6], split.outsideMs[OutsideMutexWait]);
            report += text;
        }
        AgcDriver::ProfilePrint_nid_no_patch("[lock-held] %s 0x%x (10 s, %s): dispatch %llu holds %.1f ms (max %.1f), indirect %llu holds %.1f ms (max %.1f); held ms by sub-phase:%s; hook waits inside the device call %.1f\n", committed ? "committed queue" : "queue", queue, committed ? "APS5_PROFILE_DRAW" : "APS5_SHORT_GPU_LOCK", static_cast<unsigned long long>(split.holds[0]), split.heldMs[0], split.maxMs[0], static_cast<unsigned long long>(split.holds[1]), split.heldMs[1], split.maxMs[1], report.c_str(), split.deviceMs[VulkanDevice::HeldHookWaits]);
        const auto reported = split.lastReport;
        split = {};
        split.lastReport = reported;
    }

private:
    bool on;
    bool indirect;
    bool committed;
    std::uint32_t queue;
    bool ended = false;
    std::chrono::steady_clock::time_point start;
    std::chrono::steady_clock::time_point lap;
    std::array<double, HeldStepCount> stepMs{};
    std::array<double, OutsideCount> outsideMs{};
    std::array<double, 7> prepareMs{};
};

bool SameOverwrite(const std::optional<ShaderRecompiler::ImageOverwriteDispatch>& left, const std::optional<ShaderRecompiler::ImageOverwriteDispatch>& right) {
    if (left.has_value() != right.has_value()) return false;
    if (!left.has_value()) return true;
    return left->groups == right->groups && left->partialThreads == right->partialThreads && left->userData == right->userData && left->userCount == right->userCount;
}

}

ShortLockHeldTotals ShortLockHeldCounts() {
    const auto& lifetime = heldLifetime();
    return {lifetime.holds.load(std::memory_order_relaxed), static_cast<double>(lifetime.heldNs.load(std::memory_order_relaxed)) / 1e6, static_cast<double>(lifetime.partsNs.load(std::memory_order_relaxed)) / 1e6};
}

Driver::PreparedAheadHandle& Driver::PreparedAheadHandle::operator=(PreparedAheadHandle&& other) noexcept {
    if (this != &other) {
        if (prepared != nullptr) CountPrepareAhead(PrepareAheadEvent::Stale);
        prepared = std::move(other.prepared);
    }
    return *this;
}

Driver::PreparedAheadHandle::~PreparedAheadHandle() {
    if (prepared != nullptr) CountPrepareAhead(PrepareAheadEvent::Stale);
}

std::size_t Driver::prepareAheadLimit() {
    static const std::size_t limit = CountFromText(std::getenv("APS5_PREPARE_AHEAD"));
    return limit;
}

bool Driver::capturedCurrent(std::span<const ShaderRecompiler::MemoryRegion> captured, const ShaderSnapshot& code, const PreparedShaderState::UserDataLink* linking) {
    const auto registered = [&](const ShaderRecompiler::MemoryRegion& region) {
        const auto address = region.guestAddress;
        return ((address >= code.codeAddress && address < code.codeAddress + code.code.size() * sizeof(std::uint32_t)) || (!code.header.empty() && address >= code.headerAddress && address < code.headerAddress + code.header.size())) && (linking == nullptr || !linking->Overlaps(address, region.bytes.size()));
    };
    for (const auto& region : captured) {
        const auto address = region.guestAddress;
        const auto bytes = region.bytes.size();
        if (bytes == 0) continue;
        if (registered(region)) continue;
        if (Driver::QueryPendingSpan(address, bytes, {}) != ShaderMemory::PendingWrite::None || !GuestMemory::Accessible(reinterpret_cast<const void*>(address), bytes)) return false;
        GuestMemory::GuardRead(address, bytes);
        GuestMemory::FlushGpuWrites(address, bytes);
    }
    std::vector<VouchedRegions> vouched;
    if (linking != nullptr && vouchedValidation() && !validateLegacy()) linking->VouchRegions(captured, vouched);
    for (std::size_t index = 0, range = 0; index < captured.size(); ++index) {
        while (range < vouched.size() && index >= vouched[range].end) ++range;
        if ((range < vouched.size() && index >= vouched[range].begin) || registered(captured[index])) continue;
        if (GuestMemory::CompareMapped(captured[index].guestAddress, captured[index].bytes) != GuestMemory::Compare::Equal) return false;
    }
    return true;
}

void Driver::SetDispatchItemHook(void (*hook)(std::span<const Graphics::GuestMemorySnapshot>)) {
    dispatchItemHook.store(hook, std::memory_order_release);
}

bool Driver::pipelineDispatch() {
    return DispatchItemsEnabled() || QueuedIndirectDispatches();
}

void Driver::dispatchSplitTableCall(QueueState& queue, std::span<const std::uint32_t> packet, const Submission& submission, std::uint64_t indirectArguments, SplitTableCallParts& split, const ShaderRecompiler::RecompileRequest& request, std::span<const ShaderRecompiler::MemoryRegion> memory, std::uint64_t address, const ShaderRecompiler::ShaderComputeStageInfo& compute, const std::array<std::uint32_t, 3>& threadGroup, const std::shared_ptr<VulkanDevice>& localDevice) {
    const auto partCount = SplitTableCallPartCount(split);
    const bool continues = SplitTableCallContinues(split);
    std::vector<SplitTableCallPart> parts(partCount);
    std::vector<std::vector<Graphics::GuestMemorySnapshot>> partSnapshots(partCount);
    std::vector<std::shared_ptr<ShaderMemory>> partMemories(partCount);
    const auto fail = [&](const std::string& reason) {
        char where[96];
        std::snprintf(where, sizeof(where), "compute shader 0x%llx split into %zu table call parts: ", static_cast<unsigned long long>(address), partCount);
        return std::runtime_error(where + reason + describeIndirectSource());
    };
    const auto compile = [&](std::span<const std::size_t> which) {
        try {
            std::vector<ShaderMemory*> memoryViews;
            for (const auto part : which) {
                partMemories[part] = std::make_shared<ShaderMemory>(memory, &queryPendingWrite, &observePendingWrite, hookWaitCounter(), &QueryPendingSpan);
                memoryViews.push_back(partMemories[part].get());
            }
            const ShaderMemory::CaptureKindScope captureKind(ShaderMemory::CaptureKind::DispatchSplit);
            auto compiled = CompileSplitTableCallParts(memoryViews, split, which, request);
            static std::mutex reportedMutex;
            static std::set<std::uint64_t> reported;
            std::lock_guard reportedLock(reportedMutex);
            for (std::size_t index = 0; index < which.size(); ++index) {
                const auto part = which[index];
                const auto& result = *compiled[index].result;
                if (reported.insert(result.variantId).second) std::fprintf(stderr, "[gpu] compute shader 0x%llx: split part %zu of %zu (%s) is variant 0x%llx, %zu SPIR-V words\n", static_cast<unsigned long long>(address), part, partCount, part == 0 ? "entry" : part + 1 == partCount ? "resume" : "callee", static_cast<unsigned long long>(result.variantId), result.spirv.size());
                parts[part] = std::move(compiled[index]);
                for (const auto& region : partMemories[part]->Regions()) partSnapshots[part].push_back({region.guestAddress, region.bytes});
            }
        } catch (const std::exception& error) {
            throw fail(error.what());
        }
        ForEachSplitTableCallPart(which.size(), [&](std::size_t index) {
            try {
                localDevice->PrebuildComputePipeline(*parts[which[index]].result, address);
            } catch (const std::exception&) {
            }
        });
    };
    std::vector<std::size_t> first;
    for (std::size_t part = 0; part < partCount; ++part) {
        if (part == 0 || part + 1u == partCount) first.push_back(part);
    }
    compile(first);
    std::array<std::uint32_t, 3> groups{packet[1], packet[2], packet[3]};
    if (indirectArguments == 0 && (packet[4] & 0x20u) != 0) {
        for (std::uint32_t axis = 0; axis < 3; ++axis) groups[axis] = ThreadDimensionGroups(groups[axis], std::max(readRegister(queue.shader, 0x207 + axis) & 0xffffu, 1u));
    }
    const auto lanesPerGroup = parts.front().result->splitStateLanes;
    for (const auto& part : parts) {
        if (part.result != nullptr && part.result->splitStateLanes != lanesPerGroup) throw fail("its parts disagree on the lanes of a workgroup");
    }
    static const std::uint32_t stateLanes = [] {
        const char* text = std::getenv("APS5_SPLIT_STATE_LANES");
        return text != nullptr ? static_cast<std::uint32_t>(std::strtoul(text, nullptr, 0)) : 1u << 21u;
    }();
    static const std::uint64_t stateBytes = [&] {
        const char* text = std::getenv("APS5_SPLIT_STATE_BYTES");
        return text != nullptr ? std::max<std::uint64_t>(std::strtoull(text, nullptr, 0), 1u) : std::max<std::uint64_t>(localDevice->DeviceLocalBytes() / 6u, 1ull << 28u);
    }();
    static const std::uint64_t indirectSlices = [] {
        const char* text = std::getenv("APS5_SPLIT_SLICES");
        return text != nullptr ? std::max<std::uint64_t>(std::strtoull(text, nullptr, 0), 1u) : 1u;
    }();
    const auto stateSlots = SplitTableCallStateSlots(split);
    const auto groupsInRange = (localDevice->StorageBufferRangeLimit() / sizeof(std::uint32_t) - ShaderRecompiler::SplitStateAbi::HeaderDwords) / (static_cast<std::uint64_t>(stateSlots) * lanesPerGroup);
    const auto groupsInBudget = stateBytes / (static_cast<std::uint64_t>(stateSlots) * lanesPerGroup * sizeof(std::uint32_t));
    const auto groupsPerSlice = std::max<std::uint64_t>(std::min({groupsInRange, groupsInBudget, static_cast<std::uint64_t>(localDevice->WorkGroupCountLimit()[0])}), 1u);
    const std::uint64_t indirectGroups = indirectSlices * std::max(stateLanes / lanesPerGroup, 1u);
    const auto totalGroups = static_cast<std::uint64_t>(groups[0]) * groups[1] * groups[2];
    const auto sliceGroups = static_cast<std::uint32_t>(std::min<std::uint64_t>(std::max<std::uint64_t>(indirectArguments != 0 ? indirectGroups : totalGroups, 1u), groupsPerSlice));
    const auto slices = ((indirectArguments != 0 ? indirectGroups : totalGroups) + sliceGroups - 1u) / sliceGroups;
    if (slices * sliceGroups > std::numeric_limits<std::uint32_t>::max()) throw fail("its slices start past 2^32 workgroups");
    VulkanDevice::SplitSlice base{sliceGroups * lanesPerGroup, 0u, sliceGroups, stateSlots};
    static const bool cpuRounds = std::getenv("APS5_SPLIT_CPU_ROUNDS") != nullptr;
    const std::uint64_t listWords = static_cast<std::uint64_t>(stateSlots) * base.capacity + ShaderRecompiler::SplitStateAbi::HeaderDwords;
    const std::uint64_t rangeWords = localDevice->StorageBufferRangeLimit() / sizeof(std::uint32_t);
    if (!cpuRounds && rangeWords > listWords && (rangeWords - listWords) / sliceGroups > VulkanDevice::SplitSelectMaxTargets) base.listTargets = VulkanDevice::SplitSelectMaxTargets;
    base.lanesPerGroup = lanesPerGroup;
    const std::uint64_t dispatchThreads = indirectArguments != 0 ? 0 : totalGroups * compute.numThreads[0] * compute.numThreads[1] * compute.numThreads[2];
    const auto borderColorTable = Graphics::BorderColorTableBase(queue.userConfig, Graphics::ComputeBorderColorBase);
    using GroupRuns = std::vector<std::pair<std::uint32_t, std::uint32_t>>;
    std::map<std::uint64_t, GroupRuns> targetRuns;
    GroupRuns callingRuns;
    const auto addGroup = [](GroupRuns& runs, std::uint32_t group) {
        if (!runs.empty() && runs.back().first + runs.back().second == group) runs.back().second++;
        else if (runs.empty() || runs.back().first + runs.back().second < group) runs.emplace_back(group, 1u);
    };
    const auto run = [&](std::size_t part, std::uint64_t slice, bool readTargets, const GroupRuns* runs = nullptr, std::int32_t listed = -1, const std::vector<std::uint64_t>* select = nullptr, bool selectBegin = false) {
        const auto& compiled = *parts[part].result;
        const auto* views = &parts[part].capture->snapshot.registeredImages;
        try {
            auto prepared = localDevice->PrepareDispatch(compiled, partSnapshots[part], dispatchThreads, address, std::nullopt, views, borderColorTable);
            GuestMemory::TagGpuLockSite(indirectArguments != 0 ? GuestMemory::GpuLockSite::Indirect : GuestMemory::GpuLockSite::Dispatch);
            std::lock_guard gpuLock(GuestMemory::GpuMutex());
            const IdleSubmitAtRelease idleSubmit{localDevice.get()};
            recordLabelsForPacket(localDevice.get(), submission.queue);
            auto current = base;
            current.groupBase = static_cast<std::uint32_t>(slice * sliceGroups);
            current.readTargets = readTargets;
            current.targetSlot = SplitTableCallTargetSlot(split);
            if (runs != nullptr) current.runs = *runs;
            current.listed = listed;
            if (select != nullptr) current.selectTargets = *select;
            current.selectBegin = selectBegin;
            localDevice->SetSplitSlice(current);
            try {
                if (indirectArguments != 0) {
                    const auto outcome = localDevice->DispatchIndirect(compiled, indirectArguments, partSnapshots[part], address, std::move(prepared), nullptr, threadGroup, views, borderColorTable);
                    countIndirect(outcome.cpuReason, outcome.argumentReadMs);
                } else {
                    localDevice->Dispatch(compiled, groups[0], groups[1], groups[2], partSnapshots[part], address, std::move(prepared), nullptr, std::nullopt, views, borderColorTable);
                }
            } catch (...) {
                localDevice->SetSplitSlice(std::nullopt);
                throw;
            }
            localDevice->SetSplitSlice(std::nullopt);
            if (!readTargets) return std::vector<std::uint64_t>{};
            localDevice->WaitIdle();
            const auto words = localDevice->SplitTargets();
            constexpr auto header = ShaderRecompiler::SplitStateAbi::HeaderDwords;
            constexpr auto counts = ShaderRecompiler::SplitStateAbi::GroupCountDword;
            const auto capacity = base.capacity;
            const std::uint64_t dispatched = static_cast<std::uint64_t>(words[counts]) * words[counts + 1u] * words[counts + 2u];
            const auto groupBase = slice * sliceGroups;
            const auto lanes = dispatched <= groupBase ? 0u : static_cast<std::uint32_t>(std::min<std::uint64_t>((dispatched - groupBase) * lanesPerGroup, capacity));
            targetRuns.clear();
            callingRuns.clear();
            std::uint64_t last = 0;
            GroupRuns* lastRuns = nullptr;
            for (std::uint32_t lane = 0; lane < lanes; ++lane) {
                const auto low = words[header + lane];
                const auto high = words[header + capacity + lane];
                if ((low | high) == 0u) continue;
                const auto target = static_cast<std::uint64_t>(low) | static_cast<std::uint64_t>(high) << 32u;
                if (target != last || lastRuns == nullptr) {
                    last = target;
                    lastRuns = &targetRuns[target];
                }
                const auto group = lane / lanesPerGroup;
                addGroup(*lastRuns, group);
                addGroup(callingRuns, group);
            }
            std::vector<std::uint64_t> targets;
            targets.reserve(targetRuns.size());
            for (const auto& entry : targetRuns) targets.push_back(entry.first);
            return targets;
        } catch (const std::exception& error) {
            throw fail(error.what());
        }
    };
    static const std::uint32_t continuationRounds = [] {
        const char* text = std::getenv("APS5_SPLIT_MAX_ROUNDS");
        const auto rounds = text != nullptr ? std::strtoul(text, nullptr, 0) : 0ul;
        return rounds != 0ul ? static_cast<std::uint32_t>(rounds) : 1u << 12u;
    }();
    for (std::uint64_t slice = 0; slice < slices; ++slice) {
        auto targets = run(0, slice, true);
        std::uint32_t gpuBatch = 4u;
        for (std::uint32_t round = 0; !targets.empty(); ++round) {
            if (round >= continuationRounds) throw fail("its lanes still call after " + std::to_string(continuationRounds) + " rounds");
            std::vector<std::size_t> served;
            for (const auto target : targets) {
                const auto part = SplitTableCallPartOf(split, target);
                if (!part) {
                    char text[96];
                    std::snprintf(text, sizeof(text), "a lane calls 0x%llx, which its call table does not hold", static_cast<unsigned long long>(target));
                    throw fail(text);
                }
                served.push_back(*part);
            }
            std::vector<std::size_t> missing;
            for (const auto part : served) {
                if (parts[part].result == nullptr) missing.push_back(part);
            }
            if (!missing.empty()) compile(missing);
            const auto servedRuns = targetRuns;
            const auto resumeRuns = callingRuns;
            for (std::size_t index = 0; index < targets.size(); ++index) static_cast<void>(run(served[index], slice, false, &servedRuns.at(targets[index])));
            if (!continues) break;
            targets = run(partCount - 1u, slice, true, &resumeRuns);
            const bool selectable = base.listTargets != 0u && !targets.empty() && targets.size() <= base.listTargets && std::ranges::all_of(targets, [&](const auto target) {
                const auto part = SplitTableCallPartOf(split, target);
                return part && parts[*part].result != nullptr;
            });
            if (!selectable || round + 1u >= continuationRounds) continue;
            const auto rounds = std::min(gpuBatch, continuationRounds - round - 1u);
            const auto selected = targets;
            for (std::uint32_t gpuRound = 0; gpuRound < rounds; ++gpuRound) {
                for (std::size_t index = 0; index < selected.size(); ++index) static_cast<void>(run(*SplitTableCallPartOf(split, selected[index]), slice, false, nullptr, static_cast<std::int32_t>(index), index == 0u ? &selected : nullptr, index == 0u && gpuRound == 0u));
                const bool last = gpuRound + 1u == rounds;
                auto read = run(partCount - 1u, slice, last, nullptr, static_cast<std::int32_t>(selected.size()));
                if (last) targets = std::move(read);
            }
            const auto ran = std::min(localDevice->SplitTargets()[ShaderRecompiler::SplitStateAbi::RoundDword], rounds);
            static std::mutex gpuBatchMutex;
            static std::set<std::pair<std::uint32_t, std::uint32_t>> gpuBatchesReported;
            {
                std::lock_guard gpuBatchLock(gpuBatchMutex);
                if (gpuBatchesReported.emplace(rounds, ran).second) std::fprintf(stderr, "[gpu] split table call rounds selected on the GPU: a batch of %u rounds ran %u\n", rounds, ran);
            }
            round += ran;
            gpuBatch = ran == rounds ? std::min(gpuBatch * 2u, 256u) : 4u;
        }
        if (!continues) static_cast<void>(run(partCount - 1u, slice, false));
    }
    if (writeEvidenceEnabled() || traceCapSync()) {
        for (const auto& part : parts) {
            if (part.result != nullptr) noteWrittenBuffers(address, submission.queue, *part.result);
        }
    }
}

void Driver::dispatch(QueueState& queue, std::span<const std::uint32_t> packet, const Submission& submission, std::uint64_t indirectArguments) {
    PerformanceTimer timing("Driver.Dispatch");
    const auto* const commandBegin = submission.commands.data();
    const bool inCommands = std::greater_equal<>{}(packet.data(), commandBegin) && std::less<>{}(packet.data(), commandBegin + submission.commands.size());
    const std::int64_t packetOffset = inCommands ? packet.data() - commandBegin : -1;
    const auto address = (static_cast<std::uint64_t>(readRegister(queue.shader, 0x20c)) << 8u) | (static_cast<std::uint64_t>(readRegister(queue.shader, 0x20d) & 0xffu) << 40u);
    if (SkippedShader(address) || RefusedDispatch(address)) return;
    static thread_local bool comparing = false;
    if (VulkanDevice::GenericComparison() && !comparing && !resolvingAhead() && !speculatingAhead()) {
        comparing = true;
        try {
            VulkanDevice::BeginGenericComparisonPass(false);
            dispatch(queue, packet, submission, indirectArguments);
            VulkanDevice::RestoreGenericComparisonInputs();
            VulkanDevice::BeginGenericComparisonPass(true);
            dispatch(queue, packet, submission, indirectArguments);
            VulkanDevice::FinishGenericComparison(address);
        } catch (...) {
            comparing = false;
            VulkanDevice::FinishGenericComparison(0);
            throw;
        }
        comparing = false;
        return;
    }
    auto registeredShader = RegisteredProgram(*submission.shaders, address, {0});
    if (!registeredShader) registeredShader = ReadRawShader(address);
    const auto& snapshot = *registeredShader;
    require(snapshot.type == 0, "compute program refers to a non-compute shader");
    const auto userCount = (readRegister(queue.shader, 0x213) >> 1u) & 0x1fu;
    std::vector<std::uint32_t> userData;
    userData.reserve(userCount);
    for (std::uint32_t i = 0; i < userCount; ++i) {
        userData.push_back(readUserData(queue.shader, 0x240 + i));
    }
    auto compute = Graphics::DecodeComputeStageInfo(queue.shader, snapshot.header);
    const bool resolving = resolvingAhead();
    const std::array<ShaderRecompiler::MemoryRegion, 2> memoryRegions{{{snapshot.codeAddress, std::as_bytes(std::span(snapshot.code))}, {snapshot.headerAddress, snapshot.header}}};
    const auto memory = std::span(memoryRegions).first(snapshot.header.empty() ? 1u : 2u);

    static const bool unlockedDevice = std::getenv("APS5_NO_UNLOCKED_DEVICE") == nullptr;
    std::shared_ptr<VulkanDevice> localDevice = unlockedDevice ? device.Load() : nullptr;
    if (localDevice == nullptr) {
        GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Dispatch);
        std::lock_guard gpuLock(GuestMemory::GpuMutex());
        if (device == nullptr) device = std::make_shared<VulkanDevice>();
        localDevice = device;
    }
    const auto codeOffset = static_cast<std::size_t>((address - snapshot.codeAddress) / sizeof(std::uint32_t));
    std::array<std::uint32_t, 5> resolved{};
    ResolvedDispatch ahead;
    bool fromAhead = false;
    auto& groupStats = groupCaptureStats();
    if (!resolving) {
        auto& parked = resolvedAhead();
        if (const auto found = parked.find(currentPacketOffset()); found != parked.end()) {
            ahead = std::move(found->second);
            parked.erase(found);
            fromAhead = ahead.address == address;
            if (!fromAhead) ++groupStats.addressMismatches;
        }
    }
    notePrologue(PhasePrologueDecode);
    if (fromAhead) {
        resolved = ahead.packet;
        packet = resolved;
        indirectArguments = ahead.indirectArguments;
    } else if (indirectArguments != 0 && !resolving && matchesFillKernel(std::span(snapshot.code).subspan(codeOffset), userData, compute)) {
        indirectSource().path = IndirectFillKernel;
        if (DrawPipeline::Active()) DrawPipeline::Queue0().Drain(DrawPipeline::DrainReason::Packet, 0x16, "indirect_fill");
        const auto readStart = std::chrono::steady_clock::now();
        resolved = readDispatchArguments(submission.queue, indirectArguments, packet[4]);
        countIndirect(IndirectFillKernel, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - readStart).count());
        packet = resolved;
        indirectArguments = 0;
    }
    std::array<std::uint32_t, 3> partialGroups{};
    if (indirectArguments == 0 && (packet[4] & 0x2u) != 0) {
        partialGroups = Pm4::PartialGroupThreads({packet[1], packet[2], packet[3]}, {readRegister(queue.shader, 0x207), readRegister(queue.shader, 0x208), readRegister(queue.shader, 0x209)});
    }
    const bool pipelineCandidate = !resolving && !fromAhead && ItemsEnabledFor(indirectArguments != 0) && DrawPipeline::Active() && deferredLabels().labels.empty() && !matchesCopyKernel(std::span(snapshot.code).subspan(codeOffset), userData, compute) && !MatchesStreamCopyKernel(std::span(snapshot.code).subspan(codeOffset), userData, compute) && !MatchesTableCopyKernel(std::span(snapshot.code).subspan(codeOffset), userData, compute) && !MatchesWideTableCopyKernel(std::span(snapshot.code).subspan(codeOffset), userData, compute) &&!MatchesIndexedCopyKernel(std::span(snapshot.code).subspan(codeOffset), userData, compute);
    const bool partialLastGroup = partialGroups != std::array<std::uint32_t, 3>{};
    bool deferDrain = false;
    const bool queuedDispatch = pipelineCandidate && (indirectArguments != 0 || QueuedDispatches());
    const std::uint32_t dispatchOpcode = indirectArguments != 0 ? 0x16u : 0x15u;
    const auto drainQueuedBefore = [&](QueuedDispatchDrain reason, const char* site) {
        if (!DrawPipeline::Queue0().Busy()) return;
        if (queuedDispatch) NoteQueuedDispatchDrain(reason);
        DrawPipeline::Queue0().Drain(DrawPipeline::DrainReason::Packet, dispatchOpcode, site);
    };
    const auto settleHeadDrain = [&] {
        if (pipelineCandidate) {
            drainQueuedBefore(QueuedDispatchDrain::HeadMatch, "head_match");
            notePrologue(PhasePrologueDrain);
        }
        if (!deferDrain) return;
        deferDrain = false;
        const bool busy = DrawPipeline::Queue0().Busy();
        DrawPipeline::Queue0().Drain(DrawPipeline::DrainReason::Packet, 0x15, "deferred");
        NoteDeferredDrain({0, 0, 0, busy ? 1u : 0u, busy ? 0u : 1u});
        notePrologue(PhasePrologueDrain);
    };
    std::optional<std::pair<std::uint64_t, std::size_t>> htileClearCompletion;
    Graphics::HtileMaskClear htileMask;
    Graphics::HtileMaskClear htileReplace;
    if (resolving) {
        if (indirectArguments == 0 && Graphics::MatchMultisampledSingleClear(std::span(snapshot.code).subspan(codeOffset), userData, compute.numThreads)) return;
        if (!partialLastGroup && matchesFillKernel(std::span(snapshot.code).subspan(codeOffset), userData, compute)) return;
        if (!partialLastGroup && indirectArguments == 0 && (MatchDwordPatternFill(packet, std::span(snapshot.code).subspan(codeOffset), userData, compute) || MatchConstantDwordFill(packet, std::span(snapshot.code).subspan(codeOffset), userData, compute) || MatchClampedGlobalFill(packet, std::span(snapshot.code).subspan(codeOffset), userData, compute) || MatchMemoryValueBufferFill(packet, std::span(snapshot.code).subspan(codeOffset), userData, compute))) return;
        if (!partialLastGroup && indirectArguments == 0 && (matchesCopyKernel(std::span(snapshot.code).subspan(codeOffset), userData, compute) || MatchesStreamCopyKernel(std::span(snapshot.code).subspan(codeOffset), userData, compute) || MatchesIndexedCopyKernel(std::span(snapshot.code).subspan(codeOffset), userData, compute) || MatchesTableCopyKernel(std::span(snapshot.code).subspan(codeOffset), userData, compute) || MatchesWideTableCopyKernel(std::span(snapshot.code).subspan(codeOffset), userData, compute))) return;
    } else {
        if (indirectArguments == 0 && Graphics::MatchMultisampledSingleClear(std::span(snapshot.code).subspan(codeOffset), userData, compute.numThreads)) {
            if (DrawPipeline::Active()) DrawPipeline::Queue0().Drain(DrawPipeline::DrainReason::Packet, 0x15, "msaa_clear");
            if (Graphics::TakeMultisampledSingleClear(std::span(snapshot.code).subspan(codeOffset), userData, compute.numThreads)) {
                pendingDispatchPhases().outcome = DispatchOutcome::FillHle;
                if (resolvedAhead().empty()) gateOpened() = true;
                return;
            }
        }
        if (!partialLastGroup && fillBuffer(queue, submission.queue, packet, std::span(snapshot.code).subspan(codeOffset), userData, compute, localDevice)) {
            pendingDispatchPhases().outcome = DispatchOutcome::FillHle;
            if (resolvedAhead().empty()) gateOpened() = true;
            return;
        }
        if (!partialLastGroup) {
            if (const auto patch = Graphics::MatchHtileClearedHiZPatch(std::span(snapshot.code).subspan(codeOffset), userData, compute, packet, indirectArguments)) {
                if (DrawPipeline::Active()) DrawPipeline::Queue0().Drain(DrawPipeline::DrainReason::Packet, 0x15, "htile_patch");
                if (Graphics::SkipNoOpHtileHiZPatch(*patch)) {
                    pendingDispatchPhases().outcome = DispatchOutcome::FillHle;
                    if (resolvedAhead().empty()) gateOpened() = true;
                    return;
                }
            }
            if (Graphics::HtileClearedReplaceEnabled()) {
                if (const auto replace = Graphics::MatchHtileClearedReplace(std::span(snapshot.code).subspan(codeOffset), userData, compute, packet, indirectArguments)) htileReplace = *replace;
            }
        }
        notePrologue(PhasePrologueMatch);
        if (DrawPipeline::Active() && !pipelineCandidate) {
            const auto programCode = std::span(snapshot.code).subspan(codeOffset);
            deferDrain = FastDispatchPrologue() && submission.queue == 0 && indirectArguments == 0 && deferredLabels().labels.empty() && DrawPipeline::Queue0().Busy() && !matchesCopyKernel(programCode, userData, compute) && !MatchesStreamCopyKernel(programCode, userData, compute) && !MatchesTableCopyKernel(programCode, userData, compute) && !MatchesWideTableCopyKernel(programCode, userData, compute) && !MatchesIndexedCopyKernel(programCode, userData, compute);
            if ((QueuedDispatches() || QueuedIndirectDispatches()) && DrawPipeline::Queue0().Busy()) NoteQueuedDispatchDrain(QueuedDispatchDrain::NotCandidate);
            if (deferDrain) NoteDeferredDrain({1, 0, 0, 0, 0});
            else DrawPipeline::Queue0().Drain(DrawPipeline::DrainReason::Packet, dispatchOpcode, "not_candidate");
        }
        notePrologue(PhasePrologueDrain);
        if (indirectArguments == 0 && (packet[4] & 0x20u) == 0) {
            if (const auto fill = Graphics::MatchMemoryValueFill(std::span(snapshot.code).subspan(codeOffset), userData, compute.numThreads, {packet[1], packet[2], packet[3]})) {
                if (DrawPipeline::Active()) DrawPipeline::Queue0().Drain(DrawPipeline::DrainReason::Packet, 0x15, "memory_value_fill");
                deferDrain = false;
                Graphics::NoteMemoryValueFill(*fill);
            }
        }
        if (const auto htile = Graphics::HtileDepthClearAddress(std::span(snapshot.code).subspan(codeOffset), userData, compute.numThreads); htile != 0) {
            settleHeadDrain();
            const auto threads = (packet[4] & 0x20u) != 0 ? static_cast<std::uint64_t>(packet[1]) : static_cast<std::uint64_t>(packet[1]) * compute.numThreads[0];
            const auto nativeBytes = Graphics::HtileDepthClearBytes_nid_no_patch(std::span(snapshot.code).subspan(codeOffset), userData, compute, packet, indirectArguments);
            const auto bytes = static_cast<std::size_t>(threads * 16u);
            if (Graphics::NoteHtileDepthClear(htile, bytes, nativeBytes)) htileClearCompletion = std::pair{htile, bytes};
            if (nativeBytes != 0u) htileMask = {htile, nativeBytes, userData[5], userData[4]};
        } else if (const auto buffered = Graphics::MatchHtileBufferMaskClear(std::span(snapshot.code).subspan(codeOffset), userData, compute, packet, indirectArguments)) {
            settleHeadDrain();
            if (Graphics::NoteHtileDepthClear(buffered->address, buffered->bytes, buffered->bytes)) htileClearCompletion = std::pair{buffered->address, buffered->bytes};
            htileMask = *buffered;
        }
        if (!partialLastGroup && indirectArguments == 0 && copyBuffer(queue, submission.queue, packet, std::span(snapshot.code).subspan(codeOffset), userData, compute, localDevice, address)) {
            pendingDispatchPhases().outcome = DispatchOutcome::CopyHle;
            if (resolvedAhead().empty()) gateOpened() = true;
            return;
        }
    }
    if (indirectArguments == 0 && (packet[4] & 0x20u) != 0) {
        const std::array<std::uint32_t, 3> threads{packet[1], packet[2], packet[3]};
        for (std::uint32_t axis = 0; axis < 3; ++axis) {
            if (threads[axis] % compute.numThreads[axis] != 0) compute.partialThreads = threads;
        }
    }
    if (partialLastGroup) compute.partialThreads = partialGroups;
    std::array<std::uint32_t, 3> threadGroup{};
    if (indirectArguments != 0 && (packet[4] & 0x20u) != 0) {
        for (std::uint32_t axis = 0; axis < 3; ++axis) threadGroup[axis] = std::max(readRegister(queue.shader, 0x207 + axis) & 0xffffu, 1u);
        compute.partialThreads = {~0u, ~0u, ~0u};
    }
    const auto shapeOf = [&] {
        DispatchShape shape;
        shape.groups = {packet[1], packet[2], packet[3]};
        if (indirectArguments == 0 && (packet[4] & 0x20u) != 0) {
            for (std::uint32_t axis = 0; axis < 3; ++axis) shape.groups[axis] = ThreadDimensionGroups(shape.groups[axis], std::max(readRegister(queue.shader, 0x207 + axis) & 0xffffu, 1u));
        }
        shape.borderColorTable = Graphics::BorderColorTableBase(queue.userConfig, Graphics::ComputeBorderColorBase);
        shape.threads = indirectArguments != 0 ? 0 : std::uint64_t{shape.groups[0]} * shape.groups[1] * shape.groups[2] * compute.numThreads[0] * compute.numThreads[1] * compute.numThreads[2];
        if (indirectArguments == 0 && readUserData(queue.shader, computeStartX) == 0 && readUserData(queue.shader, computeStartY) == 0 && readUserData(queue.shader, computeStartZ) == 0) {
            auto& overwrite = shape.overwrite.emplace();
            overwrite.groups = shape.groups;
            overwrite.partialThreads = compute.partialThreads;
            for (std::size_t index = 0; index < userData.size() && index < overwrite.userData.size(); ++index) overwrite.userData[index] = userData[index];
            overwrite.userCount = static_cast<std::uint32_t>(std::min<std::size_t>(userData.size(), overwrite.userData.size()));
        }
        return shape;
    };
    ShaderRecompiler::RecompileRequest request{
        {ShaderRecompiler::ShaderStage::Compute, address, std::span(snapshot.code).subspan(codeOffset), snapshot.headerAddress, snapshot.header},
        {(packet[4] & 0x8000u) != 0 ? 32u : 64u, 0, userData, compute, std::nullopt, std::nullopt, memory, DispatchFloatMode(snapshot, queue.shader)},
        localDevice->ComputeTarget((packet[4] & 0x8000u) != 0 ? 32u : 64u, address, std::span(snapshot.code).subspan(codeOffset)),
        {0, 0, 0, threadGroup != std::array<std::uint32_t, 3>{} ? 0u : 128u}
    };
    if (const auto rsrc1 = queue.shader.find(0x212); !fromAhead && rsrc1 != queue.shader.end()) {
        const auto vectorGranule = request.context.waveSize == 32u ? 8u : 4u;
        if (const auto split = SplitTableCallPartsFor(request, ((rsrc1->second & 0x3fu) + 1u) * vectorGranule)) {
            if (resolving) return;
            settleHeadDrain();
            dispatchSplitTableCall(queue, packet, submission, indirectArguments, *split, request, memory, address, compute, threadGroup, localDevice);
            return;
        }
    }
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    static std::atomic<double> captureMs{0}, keyMs{0}, recompileMs{0}, deviceMs{0};
    static std::atomic<std::uint64_t> cacheHits{0};
    static std::atomic<std::uint64_t> dispatches{0};
    auto lap = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    std::array<double, DriverPhaseCount> phaseMs{};
    CaptureBreakdown captureBreakdown{};
    auto phaseLap = lap;
    DispatchPhaseTiming phaseTiming{profile, lap, phaseMs, phaseLap};
    if (profile) takePrologue(phaseMs, lap);
    const auto settleDeferredDrain = [&] {
        if (!deferDrain) return;
        deferDrain = false;
        const auto started = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const bool busy = DrawPipeline::Queue0().Busy();
        DrawPipeline::Queue0().Drain(DrawPipeline::DrainReason::Packet, 0x15, "deferred");
        NoteDeferredDrain({0, 0, 0, busy ? 1u : 0u, busy ? 0u : 1u});
        if (profile) {
            const auto spent = std::chrono::steady_clock::now() - started;
            phaseMs[PhaseDeferredDrain] += std::chrono::duration<double, std::milli>(spent).count();
            phaseLap += spent;
        }
    };
    const auto restartDrained = [&](bool viewRestart) {
        settleDeferredDrain();
        NoteDeferredDrain({0, viewRestart ? 0u : 1u, viewRestart ? 1u : 0u, 0, 0});
        notePrologue(PhasePrologueRetry);
        dispatch(queue, packet, submission, indirectArguments);
    };

    static const bool noDispatchCacheEnv = std::getenv("APS5_NO_DISPATCH_CACHE") != nullptr;

    static const std::pair<std::uint64_t, std::uint64_t> probeDispatch = [] {
        const char* text = std::getenv("APS5_PROBE_DISPATCH");
        if (text == nullptr) return std::pair<std::uint64_t, std::uint64_t>{0, 0};
        char* end = nullptr;
        const auto probeAddress = std::strtoull(text, &end, 16);
        const auto index = end != nullptr && *end == ':' ? std::strtoull(end + 1, nullptr, 10) : 0ull;
        return std::pair<std::uint64_t, std::uint64_t>{probeAddress, index};
    }();
    bool probeThis = false;

    if (probeDispatch.first != 0 && (address & 0xfffffffffull) == (probeDispatch.first & 0xfffffffffull)) {
        static std::atomic<std::uint64_t> dispatchesSeen{0};
        probeThis = dispatchesSeen.fetch_add(1) == probeDispatch.second;
        if (probeThis) std::fprintf(stderr, "[gpu] probing dispatch %llu of 0x%llx\n", static_cast<unsigned long long>(probeDispatch.second), static_cast<unsigned long long>(address));
    }

    struct ProbeScope {
        bool active;
        explicit ProbeScope(bool active) : active(active) { if (active) ShaderRecompiler::SetDebugProbeActive(true); }
        ~ProbeScope() { if (active) ShaderRecompiler::SetDebugProbeActive(false); }
    } probeScope{probeThis};
    const bool noDispatchCache = noDispatchCacheEnv || probeThis;
    std::uint64_t key = 0xcbf29ce484222325ull;
    const auto mix = [&](std::uint64_t value) {
        key ^= value;
        key *= 0x100000001b3ull;
    };
    mix(address);
    mix(packet[4] & 0x8000u);
    if (request.target.leanOverhead != 0u) mix(0x1ea0000000000000ull | request.target.leanOverhead);
    for (const auto threads : compute.partialThreads) mix(threads);
    static const bool shapeKey = DispatchShapeKey() && (!stampValidate() || ShapeKeys());
    if (shapeKey) {
        mix(userData.size());
    } else {
        for (const auto word : userData) mix(word);
    }

    static const bool keyHygiene = std::getenv("APS5_NO_DISPATCH_KEY_HYGIENE") == nullptr;
    if (keyHygiene) {
        for (const auto offset : {0x207u, 0x208u, 0x209u, 0x212u, 0x213u, 0x228u}) {
            const auto found = queue.shader.find(offset);

            mix(found == queue.shader.end() ? (1ull << 32u) : found->second);
        }
    } else {
        for (const auto& [offset, value] : queue.shader) {
            mix(offset);
            mix(value);
        }
    }
    std::shared_ptr<const ShaderRecompiler::RecompileResult> compiledResult;

    std::shared_ptr<DispatchVariant> keepVariant;

    std::shared_ptr<DispatchVariant> attachVariant;

    std::shared_ptr<ShaderMemory> shaderMemory;
    std::shared_ptr<const PreparedShaderState::UserDataLink> linking;
    std::vector<ShaderRecompiler::MemoryRegion> captured;

    std::vector<std::uint32_t> liveWords;
    bool dataHit = false;
    bool cached = false;
    bool validated = false;

    std::shared_ptr<DispatchEntry> missedEntry;
    bool missedDiffering = false;
    std::shared_ptr<const ShaderRecompiler::ResourceCapture> capture;

    static const bool traceCache = std::getenv("APS5_TRACE_DISPATCH_CACHE") != nullptr;
    if (traceCache) {
        std::lock_guard traceLock(dispatchCacheMutex);
        struct Last { std::vector<std::uint32_t> userData; std::map<std::uint32_t, std::uint32_t> shader; std::uint64_t key; };
        static std::map<std::uint64_t, Last> last;
        static int reports = 0;
        auto& previous = last[address];
        if (previous.key != 0 && previous.key != key && reports < 200) {
            std::string what;
            for (std::size_t i = 0; i < userData.size(); ++i) {
                if (i >= previous.userData.size() || previous.userData[i] != userData[i]) {
                    char text[48];
                    std::snprintf(text, sizeof(text), " user[%zu] %08x->%08x", i, i < previous.userData.size() ? previous.userData[i] : 0u, userData[i]);
                    what += text;
                }
            }
            for (const auto& [offset, value] : queue.shader) {
                const auto old = previous.shader.find(offset);
                if (old == previous.shader.end() || old->second != value) {
                    char text[48];
                    std::snprintf(text, sizeof(text), " sh[%x] %08x->%08x", offset, old == previous.shader.end() ? 0u : old->second, value);
                    what += text;
                }
            }
            ++reports;
            std::fprintf(stderr, "[dispatch-cache] 0x%llx key changed:%s\n", static_cast<unsigned long long>(address), what.c_str());
        }
        previous.userData = userData;
        previous.shader = std::map<std::uint32_t, std::uint32_t>(queue.shader.begin(), queue.shader.end());
        previous.key = key;
    }

    mix(reinterpret_cast<std::uintptr_t>(registeredShader.get()));
    if (fromAhead && key != ahead.key) {
        fromAhead = false;
        ++groupStats.keyMismatches;
    }
    if (fromAhead) {
        if (const auto hook = aheadAdoptHook.load(std::memory_order_acquire)) hook();
        const auto* aheadViews = ahead.capture != nullptr ? &ahead.capture->snapshot.registeredImages : ahead.keepVariant != nullptr && ahead.keepVariant->registeredViews != nullptr ? ahead.keepVariant->registeredViews.get() : nullptr;
        const auto* aheadLinking = ahead.linking != nullptr ? ahead.linking.get() : ahead.keepVariant != nullptr ? ahead.keepVariant->linking.get() : nullptr;
        if (!capturedCurrent(ahead.captured, snapshot, aheadLinking) || (aheadViews != nullptr && !CaptureRegisteredViewsCurrent(*aheadViews))) {
            fromAhead = false;
            ++dispatchesRejectedAhead;
            ++groupStats.memoryMismatches;
        }
    }
    if (fromAhead && shapeKey) {
        bool sameWords = false;
        if (ahead.cached && ahead.keepVariant != nullptr) sameWords = MatchUserWords(*ahead.keepVariant, userData) != UserWordsMatch::Fixed;
        else if (ahead.capture != nullptr) sameWords = ahead.capture->snapshot.userData == userData;
        if (!sameWords) {
            fromAhead = false;
            ++groupStats.keyMismatches;
            std::lock_guard cacheLock(dispatchCacheMutex);
            ++entryCounters.shapeAheadRejected;
        }
    }
    if (!fromAhead) ahead.preparedAhead = PreparedAhead{};
    phaseTiming.Phase(PhaseKey);
    timing.Mark("decode_key_device_setup");
    bool readsClear = false;
    const bool queueMisses = pipelineCandidate && MissItemsEnabledFor(indirectArguments != 0) && !noDispatchCache && (queuedDispatch || !stampValidate()) && !verifyDataHits();
    std::optional<DrawPipeline::Watch> stampWatch;
    bool lateItem = false;
    bool recipeLess = false;
    const char* drainSite = "cache_miss";
    if (pipelineCandidate) {
        std::vector<ShaderRecompiler::MemoryRegion> reads;
        bool entryFound = false;
        {
            std::lock_guard cacheLock(dispatchCacheMutex);
            if (const auto found = dispatchCache.find(key); found != dispatchCache.end()) {
                entryFound = true;
                for (const auto& variant : found->second->variants) appendEntryRegions(*variant, reads);
            }
        }
        if (!entryFound && queueMisses) {
            lateItem = true;
        } else if (queueMisses && stampValidate()) {
            stampWatch.emplace(DrawPipeline::Queue0().WatchWrites());
        } else if (!entryFound || noDispatchCache || stampValidate()) {
            NoteItemFallback(ItemFallback::Miss);
            if (entryFound) drainSite = "cache_unchecked";
        } else if (verifyDataHits()) {
            NoteItemFallback(ItemFallback::Verify);
            drainSite = "verify_data";
        } else {
            readsClear = std::none_of(reads.begin(), reads.end(), [](const auto& region) { return DrawPipeline::Queue0().Overlaps(region.guestAddress, region.bytes.size()); });
            if (!readsClear) NoteItemFallback(ItemFallback::Reads);
            drainSite = "reads_queued";
        }
        if (!readsClear && !lateItem && !stampWatch.has_value()) drainQueuedBefore(QueuedDispatchDrain::QueuedReads, drainSite);
    }
    if (fromAhead) {
        compiledResult = std::move(ahead.compiledResult);
        keepVariant = std::move(ahead.keepVariant);
        attachVariant = std::move(ahead.attachVariant);
        shaderMemory = std::move(ahead.shaderMemory);
        linking = std::move(ahead.linking);
        captured = std::move(ahead.captured);
        liveWords = std::move(ahead.liveWords);
        capture = std::move(ahead.capture);
        dataHit = ahead.dataHit;
        cached = ahead.cached;
        validated = ahead.validated;
        if (shapeKey && cached && keepVariant != nullptr && compiledResult != nullptr && keepVariant->userWordsData != 0 && (compiledResult != keepVariant->compiled || MatchUserWords(*keepVariant, userData) == UserWordsMatch::Patched)) {
            compiledResult = PatchUserWords(*keepVariant, *compiledResult, userData);
            dataHit = true;
        }
        ++groupStats.adopted;
        ++dispatchesAdoptedAhead;
        const auto age = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ahead.resolvedAt).count();
        groupStats.ageMs += age;
        groupStats.ageMaxMs = std::max(groupStats.ageMaxMs, age);
        phaseTiming.Phase(PhaseLookup);
    } else {
        const DispatchUserWordsScope userWordsScope(shapeKey ? &userData : nullptr);
        lookupDispatch(address, submission, key, noDispatchCache, traceCache, profile, memory, phaseTiming, phaseMs, compiledResult, keepVariant, captured, liveWords, dataHit, cached, validated, missedEntry, missedDiffering);
    }
    if (deferDrain && cached && (RegionsQueued(memory) || RegionsQueued(captured))) {
        restartDrained(false);
        return;
    }
    bool stampHit = false;
    if (stampWatch.has_value()) {
        if (cached) {
            std::vector<DrawPipeline::Range> reads;
            AppendRegionRanges(memory, reads);
            AppendRegionRanges(captured, reads);
            if (DrawPipeline::Queue0().WrittenSince(*stampWatch, reads)) {
                stampWatch.reset();
                drainQueuedBefore(QueuedDispatchDrain::QueuedReads, "stamp_reads_queued");
                notePrologue(PhasePrologueRetry);
                dispatch(queue, packet, submission, indirectArguments);
                return;
            }
            readsClear = true;
            stampHit = true;
        } else {
            lateItem = true;
        }
        stampWatch.reset();
    }
    timing.Mark("lookup_cache");
    const bool pushedUserWords = cached && keepVariant != nullptr && keepVariant->compiled != nullptr && compiledResult != nullptr && compiledResult->pushConstants != keepVariant->compiled->pushConstants;
    std::vector<DrawPipeline::Range> itemWrites;
    bool pipelined = false;
    if (readsClear) {
        if (cached && keepVariant != nullptr && !pushedUserWords && keepVariant->recipe.load(std::memory_order_acquire) != nullptr) {
            bool bounded = false;
            itemWrites = DispatchWriteRanges(*compiledResult, bounded);
            pipelined = bounded;
            if (!bounded) NoteItemFallback(ItemFallback::Writes);
            drainSite = "writes_unbounded";
        } else if (queueMisses && cached && keepVariant != nullptr) {
            recipeLess = true;
        } else if (queueMisses && !cached) {
            lateItem = true;
        } else {
            NoteItemFallback(ItemFallback::NoRecipe);
            drainSite = "no_recipe";
        }
        if (!pipelined && !recipeLess && !lateItem) drainQueuedBefore(QueuedDispatchDrain::UnboundedWrites, drainSite);
    }
    std::uint64_t forgetAtCapture = 0;
    if (cached) {
        require(keepVariant != nullptr && keepVariant->shader == registeredShader, "dispatch cache belongs to another registered shader");
        if (DispatchInsertGuardEnabled()) GlobalDispatchInsertGuard().NoteHit(address);
        if (profile) captureMs.fetch_add(phaseTiming.Elapsed(), std::memory_order_relaxed);
    } else if (!fromAhead) {
        const auto setupStarted = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        shaderMemory = std::make_shared<ShaderMemory>(memory, &queryPendingWrite, &observePendingWrite, hookWaitCounter(), &QueryPendingSpan);
        if (profile) captureBreakdown.ms[CaptureStepMemorySetup] += MillisecondsSince(setupStarted);

        static const bool dumpShaders = std::getenv("APS5_DUMP_SHADERS") != nullptr;
        try {
            std::optional<BackgroundWaitScope> backgroundWait;
            if (!speculatingAhead()) backgroundWait.emplace(request.target.genericCompute ? BackgroundWaitKind::Program : BackgroundWaitKind::Dispatch);
            const auto invocationStarted = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            auto invocation = InvocationFor(snapshot, codeOffset, request, AsyncDrawCompile(), &linking);
            if (profile) captureBreakdown.ms[CaptureStepInvocation] += MillisecondsSince(invocationStarted);
            timing.Mark("prepared_invocation");

            const auto waitedBefore = traceCapSync() ? Graphics::Recorder::ThreadWaitedMs() : 0.0;
            forgetAtCapture = GuestMemory::ForgetSerial();
            const auto traceBefore = profile ? ShaderMemory::ThreadTrace() : ShaderMemory::CaptureTrace{};
            const auto profiledWaitedBefore = profile ? Graphics::Recorder::ThreadWaitedMs() : 0.0;
            const auto profiledHooksBefore = profile ? Graphics::Recorder::ThreadHookWaits() : 0u;
            capture = [&] {
                const ShaderMemory::CaptureKindScope captureKind(speculatingAhead() ? ShaderMemory::CaptureKind::Lookahead : resolving ? ShaderMemory::CaptureKind::DispatchAhead : ShaderMemory::CaptureKind::Dispatch);
                const SampledReadScope sampling(evidenceReads);
                return CaptureInvocation(*shaderMemory, snapshot, codeOffset, request, invocation, &linking);
            }();
            if (indirectArguments != 0 && capture != nullptr && indirectPlanPins().Note(capture->plan)) LabProfile::Add(LabProfile::PlansPinned, 1);
            if (profile) NoteCaptureTrace(captureBreakdown, traceBefore, ShaderMemory::ThreadTrace(), Graphics::Recorder::ThreadWaitedMs() - profiledWaitedBefore, Graphics::Recorder::ThreadHookWaits() - profiledHooksBefore);
            const auto regionsStarted = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            captured = shaderMemory->Regions();
            request.context.memory = captured;
            if (profile) {
                captureBreakdown.ms[CaptureStepRegions] += MillisecondsSince(regionsStarted);
                ++captureBreakdown.counts[CaptureCountDispatches];
                captureBreakdown.counts[CaptureCountRegions] += captured.size();
                for (const auto& region : captured) captureBreakdown.counts[CaptureCountRegionBytes] += region.bytes.size();
            }
            if (traceCapSync()) traceCapture("dispatch-capture", address, submission.queue, captured, Graphics::Recorder::ThreadWaitedMs() - waitedBefore);
            if (profile) captureMs.fetch_add(phaseTiming.Elapsed(), std::memory_order_relaxed);
            phaseTiming.Phase(PhaseCapture);
            if (profile) {
                const auto accounted = captureBreakdown.ms[CaptureStepInvocation] + captureBreakdown.ms[CaptureStepMemorySetup] + captureBreakdown.ms[CaptureStepMemoryCapture] + captureBreakdown.ms[CaptureStepRegions];
                captureBreakdown.ms[CaptureStepOther] = phaseMs[PhaseCapture] > accounted ? phaseMs[PhaseCapture] - accounted : 0.0;
                static std::atomic<std::uint64_t> sampled{0};
                if (capture != nullptr && capture->plan != nullptr && sampled.fetch_add(1, std::memory_order_relaxed) % 16 == 0) NoteResourcePlanSize(*capture->plan);
            }
            if (dumpShaders) static_cast<void>(dumpRequest(address, request));
            const auto started = std::chrono::steady_clock::now();


            timing.Mark("capture_resources");
            compiledResult = MaterializeInBackground(invocation, capture, request.context.memory, address);
            timing.Mark("materialize");
            if (AsyncDrawCompile()) NoteDispatchRecorded(address);
            ComputeLookahead::NoteProgram(address, compiledResult->spirv.size());
            if (!speculatingAhead() && ComputeAhead::ShouldRecord(key, *compiledResult, request.target.genericCompute)) ComputeAhead::Record(OwnRecompileRequest(invocation.Request(), request.context.memory), address, *compiledResult, request.target.genericCompute);
            if (profile && compiledResult->cacheHit) cacheHits.fetch_add(1, std::memory_order_relaxed);
            const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
            static std::atomic<double> totalMs{0};
            if (profile) {
                const auto total = totalMs.fetch_add(elapsed, std::memory_order_relaxed) + elapsed;
                if (elapsed > 200) AgcDriver::ProfilePrint_nid_no_patch("[gpu] compute shader 0x%llx recompile took %.0f ms (%zu SPIR-V words, %zu captured regions, total %.1f s)\n", static_cast<unsigned long long>(address), elapsed, compiledResult->spirv.size(), captured.size(), total / 1000);
            }
            if (const auto limit = MaxComputeSpirvWords(); limit != 0 && compiledResult->spirv.size() > limit)
                throw std::runtime_error(std::to_string(compiledResult->spirv.size()) + " SPIR-V words, above APS5_MAX_COMPUTE_SPIRV_WORDS (" + std::to_string(limit) + ")");
        } catch (const DrawCompilePending& pending) {
            if (speculatingAhead()) ++ComputeLookahead::Counters().pending;
            else if (request.target.genericCompute) {
                char where[64];
                std::snprintf(where, sizeof(where), "compute shader 0x%llx: ", static_cast<unsigned long long>(address));
                throw std::runtime_error(std::string(where) + "APS5_GENERIC_COMPUTE never drops a dispatch, but its shader preparation did not wait: " + pending.what());
            }
            else NoteDispatchDropped(address);
            return;
        } catch (const std::exception& error) {
            std::string dump;
            if (dumpShaders) {
                const auto regions = shaderMemory->Regions();
                auto failed = request;
                failed.context.memory = regions;
                dump = dumpRequest(address, failed, "_failed");
            }

            std::string reason = error.what();
            if (const auto newline = reason.find('\n'); newline != std::string::npos) reason.resize(newline);
            if (SkipRefusedDispatches()) {
                ReportRefusedDispatch(address, reason);
                return;
            }
            char where[96];
            if (dump.empty()) std::snprintf(where, sizeof(where), "compute shader 0x%llx: ", static_cast<unsigned long long>(address));
            else std::snprintf(where, sizeof(where), "compute shader 0x%llx (%s): ", static_cast<unsigned long long>(address), dump.c_str());
            throw std::runtime_error(where + reason);
        }
        if (deferDrain && (RegionsQueued(memory) || RegionsQueued(captured))) {
            restartDrained(false);
            return;
        }
        if (profile) recompileMs.fetch_add(phaseTiming.Elapsed(), std::memory_order_relaxed);
        phaseTiming.Phase(PhaseRecompile);
        if (profile && shapeKey && ShapeKeys()) NoteShapeMissCost(ShapeKeyKind::Dispatch, phaseMs[PhaseCapture] + phaseMs[PhaseRecompile]);
        if (deferDrain) {
            settleDeferredDrain();
            if (capture != nullptr && !CaptureRegisteredViewsCurrent(capture->snapshot.registeredImages)) {
                restartDrained(true);
                return;
            }
        }
        if (!resolving) insertDispatch(address, key, noDispatchCache || !CacheableResult(*compiledResult), profile, registeredShader, forgetAtCapture, memory, shaderMemory, captured, capture, compiledResult, missedEntry, missedDiffering, attachVariant, phaseTiming, linking);
        if (!resolving && compiledResult->spirv.size() >= ComputeLookahead::MinimumWords() && currentPacketOffset() < submission.commands.size()) speculateComputeAhead(submission, queue, currentPacketOffset() + Pm4::PacketWords(submission.commands[currentPacketOffset()]), true);
        if (linking != nullptr) linking->AppendRegions(captured);
    }
    if (deferDrain) {
        settleDeferredDrain();
        const auto* views = keepVariant != nullptr && keepVariant->registeredViews != nullptr ? keepVariant->registeredViews.get() : nullptr;
        if (views != nullptr && !CaptureRegisteredViewsCurrent(*views)) {
            restartDrained(true);
            return;
        }
    }
    const auto* registeredViews = capture != nullptr ? &capture->snapshot.registeredImages : keepVariant != nullptr && keepVariant->registeredViews != nullptr ? keepVariant->registeredViews.get() : nullptr;
    const auto* captureLinking = linking != nullptr ? linking.get() : keepVariant != nullptr ? keepVariant->linking.get() : nullptr;
    if (resolving) {
        auto& parked = resolvedAhead()[currentPacketOffset()];
        parked = ResolvedDispatch{};
        parked.address = address;
        parked.key = key;
        parked.indirectArguments = indirectArguments;
        parked.forgetAtCapture = forgetAtCapture;
        std::copy_n(packet.begin(), std::min(packet.size(), parked.packet.size()), parked.packet.begin());
        parked.registeredShader = registeredShader;
        parked.compiledResult = compiledResult;
        parked.keepVariant = keepVariant;
        parked.attachVariant = attachVariant;
        parked.missedEntry = missedEntry;
        parked.shaderMemory = shaderMemory;
        parked.linking = linking;
        parked.captured = std::move(captured);
        parked.liveWords = std::move(liveWords);
        parked.capture = capture;
        parked.dataHit = dataHit;
        parked.cached = cached;
        parked.validated = validated;
        parked.missedDiffering = missedDiffering;
        parked.noDispatchCache = noDispatchCache || (compiledResult != nullptr && !CacheableResult(*compiledResult));
        parked.resolvedAt = std::chrono::steady_clock::now();
        ++groupStats.resolved;
        if (cached) ++groupStats.resolvedHits;
        const bool prebuildable = !cached && compiledResult != nullptr && (!speculatingAhead() || compiledResult->spirv.size() >= ComputeLookahead::MinimumWords());
        if (prebuildable && localDevice->ComputePipelineAhead(*compiledResult) == VulkanDevice::PipelineAhead::Start) {
            try {
                const bool speculative = speculatingAhead();
                SubmitComputePrebuild([localDevice, compiledResult, address, speculative] {
                    if (speculative) ComputeLookahead::HoldSpeculativeBuild();
                    try { localDevice->PrebuildComputePipeline(*compiledResult, address); } catch (const std::exception&) {}
                }, ComputeLookahead::BuildKey(compiledResult->spirv.ContentHash()));
            } catch (...) {
                localDevice->AbandonComputePipelineAhead(*compiledResult);
                throw;
            }
            if (speculatingAhead()) ComputeLookahead::NoteStarted(compiledResult->spirv.ContentHash(), address, compiledResult->spirv.size());
        }
        const bool recipeLikely = cached && keepVariant != nullptr && !stampValidate() && keepVariant->recipe.load(std::memory_order_acquire) != nullptr;
        if (preparesLeft() != 0 && !speculatingAhead() && compiledResult != nullptr && !recipeLikely && localDevice->HasComputePipeline(*compiledResult)) {
            --preparesLeft();
            PreparedAhead made;
            made.device = localDevice;
            made.snapshots.reserve(parked.captured.size());
            for (const auto& region : parked.captured) made.snapshots.push_back({region.guestAddress, region.bytes});
            made.result = compiledResult.get();
            made.views = registeredViews;
            if (capture == nullptr && keepVariant != nullptr) made.keepViews = keepVariant->registeredViews;
            auto shape = shapeOf();
            made.threads = shape.threads;
            made.borderColorTable = shape.borderColorTable;
            made.groups = shape.groups;
            made.overwrite = std::move(shape.overwrite);
            try {
                const Graphics::OverwriteDispatchScope aheadOverwrite(made.overwrite ? &*made.overwrite : nullptr);
                made.handle.prepared = localDevice->PrepareDispatch(*compiledResult, made.snapshots, made.threads, address, std::nullopt, made.views, made.borderColorTable);
            } catch (const std::exception&) {
                NotePrepareAhead(PrepareAheadEvent::Failed);
            }
            if (made.handle.prepared != nullptr) {
                NotePrepareAhead(PrepareAheadEvent::Prepared);
                parked.preparedAhead = std::move(made);
            }
        }
        return;
    }
    if (!cached && compiledResult != nullptr && compiledResult->spirv.size() >= ComputeLookahead::MinimumWords()) ComputeLookahead::NoteDispatched(compiledResult->spirv.ContentHash(), address, compiledResult->spirv.size(), localDevice->HasComputePipeline(*compiledResult));
    if (verifyDataHits() && dataHit) {
        verifyDataHit(snapshot, codeOffset, request, memory, address, *keepVariant, liveWords, *compiledResult);
    } else if (cached && keepVariant != nullptr && VerifyDispatchHitsEvery() != 0) {
        static std::atomic<std::uint64_t> hitsSeen{0};
        if (hitsSeen.fetch_add(1, std::memory_order_relaxed) % VerifyDispatchHitsEvery() == 0) verifyDataHit(snapshot, codeOffset, request, memory, address, *keepVariant, liveWords, *compiledResult);
    }
    const bool countDirect = submission.queue == 0 && indirectArguments == 0;
    if (profile && countDirect) LabProfile::AddElapsed(LabProfile::DispatchBeforeCheckNs, phaseLap, std::chrono::steady_clock::now());
    if (request.target.genericCompute && compiledResult != nullptr && localDevice != nullptr) {
        std::optional<LabProfile::ScopedElapsed> gateTimer;
        if (countDirect) {
            gateTimer.emplace(LabProfile::DispatchPipelineGateNs);
            LabProfile::Add(LabProfile::DispatchPipelineGateRuns, 1);
        }
        AwaitGenericPipeline(localDevice, *compiledResult, address, [&] { CheckFailure(); });
    } else if (AsyncDrawCompile() && compiledResult != nullptr && localDevice != nullptr && compiledResult->spirv.size() >= AsyncComputePipelineWords()) {
        std::optional<LabProfile::ScopedElapsed> gateTimer;
        if (countDirect) {
            gateTimer.emplace(LabProfile::DispatchPipelineGateNs);
            LabProfile::Add(LabProfile::DispatchPipelineGateRuns, 1);
        }
        const auto ahead = localDevice->ComputePipelineAhead(*compiledResult);
        if (ahead == VulkanDevice::PipelineAhead::Start) {
            if (countDirect) LabProfile::Add(LabProfile::DispatchPipelineGateStarts, 1);
            try {
                SubmitComputePrebuild([localDevice, compiledResult, address] {
                    try { localDevice->PrebuildComputePipeline(*compiledResult, address); } catch (...) {}
                }, ComputeLookahead::BuildKey(compiledResult->spirv.ContentHash()));
            } catch (...) {
                localDevice->AbandonComputePipelineAhead(*compiledResult);
                throw;
            }
        }
        static const bool waitInstead = std::getenv("APS5_ASYNC_COMPUTE_WAIT") != nullptr;
        auto state = ahead;
        const bool unfinished = state == VulkanDevice::PipelineAhead::Start || state == VulkanDevice::PipelineAhead::Building;
        if (unfinished && !waitInstead && DispatchPipelineWait() && !GuestMemory::GpuMutex().HeldByThisThread()) {
            const auto waitStart = std::chrono::steady_clock::now();
            const auto deadline = PipelineWaitDeadline(compiledResult->spirv.ContentHash());
            bool boosted = false;
            while (state != VulkanDevice::PipelineAhead::Built && state != VulkanDevice::PipelineAhead::Unavailable && std::chrono::steady_clock::now() < deadline) {
                if (!boosted) boosted = localDevice->BoostComputePipelineBuilder(*compiledResult);
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                CheckFailure();
                state = localDevice->ComputePipelineAhead(*compiledResult);
                if (state == VulkanDevice::PipelineAhead::Start) {
                    localDevice->AbandonComputePipelineAhead(*compiledResult);
                    state = VulkanDevice::PipelineAhead::Unavailable;
                }
            }
            NotePipelineWaited(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - waitStart));
            if (state == VulkanDevice::PipelineAhead::Built || state == VulkanDevice::PipelineAhead::Unavailable) ForgetPipelineWait(compiledResult->spirv.ContentHash());
        }
        if (waitInstead) {
            const auto waitStart = std::chrono::steady_clock::now();
            bool waited = false;
            bool builtHere = false;
            struct Waiting {
                Waiting() { ComputeLookahead::DemandWaiters().fetch_add(1, std::memory_order_relaxed); }
                ~Waiting() { ComputeLookahead::DemandWaiters().fetch_sub(1, std::memory_order_relaxed); }
            } waiting;
            bool boosted = false;
            const bool startedQueued = state == VulkanDevice::PipelineAhead::Building && !localDevice->HasComputePipeline(*compiledResult);
            bool handedToPool = false;
            std::optional<std::chrono::steady_clock::time_point> poolGrace;
            if (startedQueued && ComputeLookahead::PrebuildDuringDemand() && PrioritizeComputePrebuild(ComputeLookahead::BuildKey(compiledResult->spirv.ContentHash()))) poolGrace = std::chrono::steady_clock::now() + ComputeLookahead::PoolStartGrace();
            while (state == VulkanDevice::PipelineAhead::Start || state == VulkanDevice::PipelineAhead::Building) {
                waited = true;
                if (!boosted && state == VulkanDevice::PipelineAhead::Building && localDevice->HasComputePipeline(*compiledResult)) {
                    boosted = localDevice->BoostComputePipelineBuilder(*compiledResult);
                    if (poolGrace) handedToPool = true;
                }
                if (poolGrace && std::chrono::steady_clock::now() >= *poolGrace) poolGrace.reset();
                if (state == VulkanDevice::PipelineAhead::Building && !poolGrace && !localDevice->HasComputePipeline(*compiledResult)) {
                    static CompileBudget demandBudget(std::numeric_limits<std::uint64_t>::max());
                    builtHere = true;
                    try { localDevice->PrebuildComputePipeline(*compiledResult, address, &demandBudget); } catch (const std::exception&) {}
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                CheckFailure();
                state = localDevice->ComputePipelineAhead(*compiledResult);
                if (state == VulkanDevice::PipelineAhead::Start) {
                    localDevice->AbandonComputePipelineAhead(*compiledResult);
                    state = VulkanDevice::PipelineAhead::Unavailable;
                }
            }
            if (waited) {
                const auto waitedMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - waitStart).count();
                if (waitedMs >= 1000.0) {
                    auto& waits = ComputeLookahead::Waits();
                    const auto total = waits.waits.fetch_add(1, std::memory_order_relaxed) + 1;
                    const auto notRunning = waits.notRunning.fetch_add(startedQueued ? 1 : 0, std::memory_order_relaxed) + (startedQueued ? 1 : 0);
                    const auto pooled = waits.handedToPool.fetch_add(handedToPool ? 1 : 0, std::memory_order_relaxed) + (handedToPool ? 1 : 0);
                    std::fprintf(stderr, "[lookahead] queue 0x%x waited %.1f s for the pipeline of program 0x%llx (%zu SPIR-V words), which was %s when the dispatch reached it%s%s (waits of a second or more so far: %llu, %llu on builds not yet running, %llu of those started by the pool; APS5_PREBUILD_DURING_DEMAND=%d)\n", submission.queue, waitedMs / 1000.0, static_cast<unsigned long long>(address), compiledResult->spirv.size(), startedQueued ? "still queued or paused" : "already building", builtHere ? "; the queue built it itself" : "", handedToPool ? "; the prebuild pool started it first" : "", static_cast<unsigned long long>(total), static_cast<unsigned long long>(notRunning), static_cast<unsigned long long>(pooled), ComputeLookahead::PrebuildDuringDemand() ? 1 : 0);
                }
            }
        }
        if (state == VulkanDevice::PipelineAhead::Start || state == VulkanDevice::PipelineAhead::Building) {
            NotePipelineSkipped(GuestMemory::GpuMutex().HeldByThisThread());
            if (profile) NotePipelineSkip(address, compiledResult->spirv.size());
            return;
        }
        if (profile) NotePipelineReady(address);
    }

    std::optional<LabProfile::ScopedElapsed> checkTimer;
    if (countDirect) checkTimer.emplace(LabProfile::DispatchLabelCheckNs);
    const bool labelRetry = recordQueuedLabelsAfterCapture(submission.queue, captured, countDirect ? LabelCheckSite::Queue0Direct : LabelCheckSite::Other);
    checkTimer.reset();
    if (labelRetry) {
        notePrologue(PhasePrologueRetry);
        dispatch(queue, packet, submission, indirectArguments);
        return;
    }
    phaseTiming.Phase(PhaseQueuedLabels);
    const auto& compiled = *compiledResult;
    std::vector<Graphics::GuestMemorySnapshot> snapshots;
    snapshots.reserve(captured.size());
    for (const auto& region : captured) snapshots.push_back({region.guestAddress, region.bytes});
    auto shape = shapeOf();
    std::array<std::uint32_t, 3> groups = shape.groups;
    const auto borderColorTable = shape.borderColorTable;
    const std::uint64_t dispatchThreads = shape.threads;
    std::optional<ShaderRecompiler::ImageOverwriteDispatch> overwriteDispatch = std::move(shape.overwrite);
    const Graphics::OverwriteDispatchScope overwriteScope(overwriteDispatch ? &*overwriteDispatch : nullptr);
    if (Graphics::DispatchIoTraced(address)) {

        std::string words;
        if (std::getenv("APS5_TRACE_DISPATCH_IO")[0] == '2') {
            for (const auto word : userData) {
                char text[12];
                std::snprintf(text, sizeof(text), " %08x", word);
                words += text;
            }
        }
        std::fprintf(stderr, "[dispatch-io] queue=0x%x submission=%llu shader 0x%llx groups %ux%ux%u threads %llu indirect 0x%llx%s\n", submission.queue, static_cast<unsigned long long>(submission.serial), static_cast<unsigned long long>(address), groups[0], groups[1], groups[2], static_cast<unsigned long long>(dispatchThreads), static_cast<unsigned long long>(indirectArguments), words.c_str());
    }

    const auto rethrow = [&](const std::exception& error) {
        if (fromAhead) {
            ++groupStats.deviceRejects;
            dispatch(queue, packet, submission, indirectArguments);
            return true;
        }
        char where[64];
        std::snprintf(where, sizeof(where), "compute shader 0x%llx: ", static_cast<unsigned long long>(address));
        throw std::runtime_error(where + std::string(error.what()) + describeIndirectSource());
    };
    phaseTiming.Phase(PhaseSnapshots);

    bool plain = false;
    if ((pipelined && MissItemsEnabledFor(indirectArguments != 0)) || lateItem || recipeLess) {
        plain = compiledResult != nullptr && !htileClearCompletion.has_value() && htileMask.bytes == 0u;
        if (plain && indirectArguments == 0 && !partialLastGroup && MatchSgprPatternFill(packet, std::span(snapshot.code).subspan(codeOffset), userData, compute)) plain = false;
        if (plain && indirectArguments == 0 && !partialLastGroup) {
            if (const auto clear = Graphics::MatchStorageImageClear(std::span(snapshot.code).subspan(codeOffset), userData, compute, groups)) {
                const auto clearAddress = Graphics::StorageImageClearAddress(*clear);
                if (clearAddress != 0 && (DrawPipeline::Queue0().Overlaps(clearAddress, 1) || Graphics::DepthSurfaceAt(clearAddress))) plain = false;
            }
        }
    }
    if (pipelined && MissItemsEnabledFor(indirectArguments != 0) && !plain) {
        pipelined = false;
        itemWrites.clear();
        itemNotPlain.fetch_add(1, std::memory_order_relaxed);
        drainQueuedBefore(QueuedDispatchDrain::NotPlain, "not_plain");
    }
    if (lateItem || recipeLess) {
        bool queued = plain;
        drainSite = "item_not_plain";
        auto drainReason = QueuedDispatchDrain::NotPlain;
        if (queued && lateItem) {
            std::vector<DrawPipeline::Range> reads;
            AppendRegionRanges(captured, reads);
            queued = !DrawPipeline::Queue0().OverlapsAny(reads);
            if (!queued) NoteItemFallback(ItemFallback::Reads);
            if (!queued) drainSite = "item_reads_queued";
            if (!queued) drainReason = QueuedDispatchDrain::QueuedReads;
        } else if (!plain) {
            NoteItemFallback(lateItem ? ItemFallback::Miss : ItemFallback::NoRecipe);
        }
        if (queued) {
            bool bounded = false;
            itemWrites = DispatchWriteRanges(*compiledResult, bounded);
            pipelined = bounded;
            if (!bounded) NoteItemFallback(ItemFallback::Writes);
            drainSite = "item_writes_unbounded";
            drainReason = QueuedDispatchDrain::UnboundedWrites;
        }
        if (pipelined) (lateItem ? itemMisses : itemRecipeLess).fetch_add(1, std::memory_order_relaxed);
        else drainQueuedBefore(drainReason, drainSite);
    }
    if (pipelined) {
        runCaptureCheckHook();
        if (capturedMemoryChanged(captured, {}, captureLinking)) {
            const RecaptureScope recapture;
            dispatch(queue, packet, submission, indirectArguments);
            return;
        }
        bool verifyQueued = false;
        if (queuedDispatch && VerifyQueuedDispatchesEvery() != 0) {
            static std::atomic<std::uint64_t> queuedSeen{0};
            verifyQueued = queuedSeen.fetch_add(1, std::memory_order_relaxed) % VerifyQueuedDispatchesEvery() == 0;
            if (verifyQueued) VerifyQueuedCapture(address, captured);
        }
        const auto recipe = keepVariant != nullptr && !pushedUserWords && !stampValidate() ? keepVariant->recipe.load(std::memory_order_acquire) : nullptr;
        const auto attach = stampValidate() || pushedUserWords ? nullptr : keepVariant != nullptr ? keepVariant : attachVariant;
        const std::uint64_t prepareThreads = lateItem || recipeLess ? dispatchThreads : 0;
        const auto epoch = DrawPipeline::EpochToken().load(std::memory_order_relaxed);
        const auto queueId = submission.queue;
        itemCommits.fetch_add(1, std::memory_order_relaxed);
        if (queuedDispatch) NoteQueuedDispatch(indirectArguments != 0, stampHit);
        const QueuedDispatchItem item{address, queueId, dispatchOpcode, submission.serial, packetOffset, verifyQueued ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}};
        auto itemReads = DispatchStoreOrderRanges(compiled, indirectArguments);
        auto declared = verifyQueued ? itemWrites : std::vector<DrawPipeline::Range>{};
        auto itemOverwrite = recipe == nullptr ? overwriteDispatch : std::nullopt;
        DrawPipeline::Queue0().EnqueueDispatch(indirectArguments != 0, [this, localDevice = std::move(localDevice), result = compiledResult, capture, registeredViews, borderColorTable, snapshots = std::move(snapshots), liveWords = std::move(liveWords), groups, address, queueId, recipe, keepVariant, attach, prepareThreads, dataHit, epoch, htileClearCompletion, htileMask, htileReplace, shaderMemory, registeredShader, linking, indirectArguments, threadGroup, dispatchOpcode, source = indirectSource(), overwrite = std::move(itemOverwrite), verifyQueued, item, declared = std::move(declared)] {
            DrawPipeline::FollowEpoch(epoch);
            GuestMemory::SetCurrentPacket(dispatchOpcode, queueId);
            const Graphics::OverwriteDispatchScope itemOverwriteScope(overwrite ? &*overwrite : nullptr);
            Graphics::Recorder::WriteLog written;
            const Graphics::Recorder::WriteLogScope writeLog(verifyQueued ? &written : nullptr);
            if (const auto hook = dispatchItemHook.load(std::memory_order_acquire)) hook(snapshots);
            const auto& compiledCommit = *result;
            const bool noteWrites = writeEvidenceEnabled() || traceCapSync();
            try {
                static const bool profileCommits = std::getenv("APS5_PROFILE_DRAW") != nullptr;
                HeldTiming held(profileCommits, indirectArguments != 0, queueId, true);
                std::shared_ptr<RecipeHit> recipeHit = htileClearCompletion.has_value() ? nullptr : localDevice->PrepareRecipe(recipe, indirectArguments != 0);
                std::shared_ptr<const Recipe> builtRecipe;
                bool writersNoted = false;
                for (;;) {
                    std::shared_ptr<PreparedDispatch> prepared;
                    if (recipeHit == nullptr || VulkanDevice::VerifyRecipes() || htileClearCompletion.has_value()) prepared = localDevice->PrepareDispatch(compiledCommit, snapshots, prepareThreads, address, htileClearCompletion, registeredViews, borderColorTable);
                    held.Prepared(prepared);
                    held.Outside(OutsidePrepare);
                    GuestMemory::TagGpuLockSite(indirectArguments != 0 ? GuestMemory::GpuLockSite::Indirect : GuestMemory::GpuLockSite::Dispatch);
                    std::lock_guard gpuLock(GuestMemory::GpuMutex());
                    held.Outside(OutsideMutexWait);
                    const IdleSubmitAtRelease idleSubmit{localDevice.get()};
                    recordLabelsForPacket(localDevice.get(), queueId);
                    held.Step(HeldLabels);
                    if (noteWrites && writerKeyedEvidence() && !writersNoted) {
                        noteWrittenBuffers(address, queueId, compiledCommit);
                        writersNoted = true;
                    }
                    held.Step(HeldNoteWriters);
                    const auto replaceMark = htileReplace.bytes != 0u ? localDevice->HtileWriteMarkNow() : Graphics::HtileWriteMark{};
                    if (recipeHit != nullptr) {
                        VulkanDevice::IndirectOutcome outcome{0, 0};
                        const auto recipeResult = localDevice->DispatchRecipe(compiledCommit, groups[0], groups[1], groups[2], indirectArguments, address, recipeHit, outcome, VulkanDevice::VerifyRecipes() ? prepared : nullptr, dataHit, threadGroup);
                        held.Step(HeldDeviceCall);
                        if (recipeResult == RecipeOutcome::Rebuild) {
                            recipeHit = nullptr;
                            VulkanDevice::NoteRecipe(VulkanDevice::RecipeEvent::Restart, indirectArguments != 0);
                            itemRebuilds.fetch_add(1, std::memory_order_relaxed);
                            continue;
                        }
                        if (indirectArguments != 0) countIndirect(outcome.cpuReason, outcome.argumentReadMs);
                    } else if (indirectArguments != 0) {
                        const auto outcome = localDevice->DispatchIndirect(compiledCommit, indirectArguments, snapshots, address, std::move(prepared), attach == nullptr ? nullptr : &builtRecipe, threadGroup, registeredViews, borderColorTable);
                        countIndirect(outcome.cpuReason, outcome.argumentReadMs);
                    } else {
                        localDevice->Dispatch(compiledCommit, groups[0], groups[1], groups[2], snapshots, address, std::move(prepared), htileClearCompletion.has_value() || attach == nullptr ? nullptr : &builtRecipe, htileClearCompletion, registeredViews, borderColorTable);
                    }
                    held.Step(HeldDeviceCall);
                    if (htileMask.bytes != 0u) localDevice->NoteHtileMask(htileMask);
                    if (htileReplace.bytes != 0u) localDevice->NoteHtileMask(htileReplace, &replaceMark);
                    break;
                }
                held.End();
                if (noteWrites && !writerKeyedEvidence()) noteWrittenBuffers(address, queueId, compiledCommit);
                if (builtRecipe != nullptr) {
                    if (dataHit) {
                        auto own = std::make_shared<Recipe>(*builtRecipe);
                        own->dataWordsHash = Graphics::ShaderResources::DataWordsHash({ShaderRecompiler::ShaderStage::Compute, keepVariant->compiled.get(), 0});
                        builtRecipe = std::move(own);
                    }
                    attach->recipe.store(std::move(builtRecipe), std::memory_order_release);
                    VulkanDevice::NoteRecipe(VulkanDevice::RecipeEvent::Attach, indirectArguments != 0);
                }
                if (verifyQueued) VerifyQueuedWrites(item, compiledCommit, declared, written);
            } catch (const std::exception& error) {
                char where[64];
                std::snprintf(where, sizeof(where), "compute shader 0x%llx: ", static_cast<unsigned long long>(address));
                struct SourceScope {
                    IndirectSource previous;
                    explicit SourceScope(const IndirectSource& current) : previous(std::exchange(indirectSource(), current)) {}
                    ~SourceScope() { indirectSource() = previous; }
                } const sourceScope(source);
                throw std::runtime_error(where + std::string(error.what()) + describeIndirectSource());
            }
        }, std::move(itemWrites), std::move(itemReads));
        ReportDispatchItems(profile);
        if (queuedDispatch) ReportQueuedDispatches();
        phaseTiming.Phase(PhaseTail);
        if (profile && queuedDispatch) {
            auto& pending = pendingDispatchPhases();
            pending.outcome = DispatchOutcome::Real;
            pending.phases = true;
            pending.hit = cached;
            pending.validated = validated;
            pending.ms = phaseMs;
            pending.capture = captureBreakdown;
            pending.tailAt = phaseLap;
        }
        return;
    }

    std::shared_ptr<RecipeHit> recipeHit;
    if (cached && keepVariant != nullptr && !stampValidate() && !pushedUserWords) {
        recipeHit = htileClearCompletion.has_value() ? nullptr : localDevice->PrepareRecipe(keepVariant->recipe.load(std::memory_order_acquire), indirectArguments != 0);
        phaseTiming.Phase(PhaseRecipePrecheck);
    }

    std::shared_ptr<const Recipe> builtRecipe;
    auto* const attachTo = stampValidate() || pushedUserWords ? nullptr : keepVariant != nullptr ? keepVariant.get() : attachVariant.get();
    bool writersNoted = false;
    const bool noteWrites = writeEvidenceEnabled() || traceCapSync();
    const auto keysFill = indirectArguments == 0 && !partialLastGroup ? MatchSgprPatternFill(packet, std::span(snapshot.code).subspan(codeOffset), userData, compute) : std::nullopt;
    const auto filledKeys = keysFill ? KeysFillMemo(keysFill->pattern, false, true) : std::nullopt;
    if (keysFill) Graphics::RetireMultisampleColorTargetsOnFmaskWrite(keysFill->base, keysFill->bytes);

    std::optional<Graphics::DepthPlaneClear> depthPlaneClear;
    if (indirectArguments == 0 && !partialLastGroup) {
        if (const auto clear = Graphics::MatchStorageImageClear(std::span(snapshot.code).subspan(codeOffset), userData, compute, groups)) {
            const auto clearAddress = Graphics::StorageImageClearAddress(*clear);
            if (clearAddress != 0 && Graphics::DepthSurfaceAt(clearAddress)) {
                GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Dispatch);
                std::lock_guard clearLock(GuestMemory::GpuMutex());
                recordLabelsForPacket(localDevice.get(), submission.queue);
                depthPlaneClear.emplace(*clear);
            }
        }
    }
    bool captureChecked = fromAhead;

    std::shared_ptr<PreparedDispatch> adoptedPrepared;
    if (fromAhead && ahead.preparedAhead.handle.prepared != nullptr) {
        auto& made = ahead.preparedAhead;
        if (recipeHit != nullptr && !VulkanDevice::VerifyRecipes()) {
            made.handle = PreparedAheadHandle{};
        } else if (made.device != localDevice || made.result != compiledResult.get() || made.views != registeredViews || htileClearCompletion.has_value() || made.threads != dispatchThreads || made.borderColorTable != borderColorTable || made.groups != groups || !SameOverwrite(made.overwrite, overwriteDispatch) || !localDevice->PreparedCurrent(*made.handle.prepared)) {
            made.handle.prepared.reset();
            NotePrepareAhead(PrepareAheadEvent::Refused);
        } else {
            adoptedPrepared = std::move(made.handle.prepared);
            snapshots = std::move(made.snapshots);
        }
    }
    if (adoptedPrepared != nullptr && PrepareAheadVerifyEvery() != 0) {
        static std::atomic<std::uint64_t> adoptionsSeen{0};
        if (adoptionsSeen.fetch_add(1, std::memory_order_relaxed) % PrepareAheadVerifyEvery() == 0) {
            std::shared_ptr<PreparedDispatch> fresh;
            try {
                fresh = localDevice->PrepareDispatch(compiled, snapshots, dispatchThreads, address, htileClearCompletion, registeredViews, borderColorTable);
            } catch (const std::exception& error) {
                if (rethrow(error)) return;
            }
            const auto difference = fresh == nullptr ? std::string("the synchronous preparation made none") : VulkanDevice::PreparationDifference(*adoptedPrepared, *fresh);
            if (!difference.empty()) {
                char where[96];
                std::snprintf(where, sizeof(where), "compute shader 0x%llx: the preparation made ahead differs: ", static_cast<unsigned long long>(address));
                throw std::runtime_error(where + difference);
            }
            NotePrepareAhead(PrepareAheadEvent::Verified);
            adoptedPrepared = std::move(fresh);
        }
    }

    for (;;) {

        std::shared_ptr<PreparedDispatch> prepared;
        if (recipeHit == nullptr || VulkanDevice::VerifyRecipes()) {
            const bool adoptedNow = adoptedPrepared != nullptr;
            if (adoptedNow) {
                prepared = std::move(adoptedPrepared);
                NotePrepareAhead(PrepareAheadEvent::Adopted);
            } else {
                if (profile) {
                    const auto now = std::chrono::steady_clock::now();
                    phaseMs[PhasePrepareBefore] += std::chrono::duration<double, std::milli>(now - phaseLap).count();
                    phaseLap = now;
                }
                try {
                    prepared = localDevice->PrepareDispatch(compiled, snapshots, dispatchThreads, address, htileClearCompletion, registeredViews, borderColorTable);
                } catch (const std::exception& error) {
                    if (rethrow(error)) return;
                }
            }
            if (profile) {
                const auto now = std::chrono::steady_clock::now();
                const auto prepareMs = std::chrono::duration<double, std::milli>(now - phaseLap).count();
                phaseLap = now;
                double parts = 0;
                if (prepared != nullptr && !adoptedNow) {
                    const auto phases = VulkanDevice::PreparePhaseMs(*prepared);
                    phaseMs[PhasePrepareKey] += phases[0];
                    phaseMs[PhasePrepareFind] += phases[1];
                    phaseMs[PhasePreparePrecollect] += phases[2];
                    phaseMs[PhasePreparePresync] += phases[3];
                    phaseMs[PhasePrepareStageA] += phases[4];
                    phaseMs[PhasePreparePipeline] += phases[5];
                    phaseMs[PhasePrepareLayouts] += phases[6];
                    for (const auto part : phases) parts += part;
                }
                phaseMs[PhasePrepareOther] += std::max(0.0, prepareMs - parts);
            }
        }
        const auto lockSite = indirectArguments != 0 ? GuestMemory::GpuLockSite::Indirect : GuestMemory::GpuLockSite::Dispatch;
        GuestMemory::TagGpuLockSite(lockSite);
        std::unique_lock gpuLock(GuestMemory::GpuMutex());
        const IdleSubmitAtRelease idleSubmit{localDevice.get()};
        localDevice->SettleKeptBytesUnlocked(lockSite);
        phaseTiming.Phase(PhaseLockWait);
        HeldTiming held(profile && Graphics::RuntimeSwitches::Set(Graphics::RuntimeSwitch::ShortGpuLock), indirectArguments != 0, submission.queue);
        if (!captureChecked) {
            captureChecked = true;
            runCaptureCheckHook();
            if (capturedMemoryChanged(captured, snapshots, captureLinking)) {
                held.End();
                gpuLock.unlock();
                const RecaptureScope recapture;
                dispatch(queue, packet, submission, indirectArguments);
                return;
            }
        }
        held.Step(HeldCaptureCheck);

        recordLabelsForPacket(localDevice.get(), submission.queue);
        phaseTiming.Phase(PhaseLabels);
        held.Step(HeldLabels);
        if (noteWrites && writerKeyedEvidence() && !writersNoted) {
            noteWrittenBuffers(address, submission.queue, compiled);
            writersNoted = true;
        }
        phaseTiming.Phase(PhaseNoteWriters);
        held.Step(HeldNoteWriters);
        auto* const keysRecorder = filledKeys ? Graphics::Recorder::Active() : nullptr;
        const auto keysNoteBefore = keysRecorder != nullptr ? keysRecorder->LastWriteNote(keysFill->base, keysFill->bytes) : 0;
        const auto replaceMark = htileReplace.bytes != 0u ? localDevice->HtileWriteMarkNow() : Graphics::HtileWriteMark{};
        try {
            if (recipeHit != nullptr) {
                VulkanDevice::IndirectOutcome outcome{0, 0};
                const auto result = localDevice->DispatchRecipe(compiled, groups[0], groups[1], groups[2], indirectArguments, address, recipeHit, outcome, VulkanDevice::VerifyRecipes() ? prepared : nullptr, dataHit, threadGroup);
                if (result == RecipeOutcome::Rebuild) {

                    recipeHit = nullptr;
                    VulkanDevice::NoteRecipe(VulkanDevice::RecipeEvent::Restart, indirectArguments != 0);
                    continue;
                }
                if (indirectArguments != 0) countIndirect(outcome.cpuReason, outcome.argumentReadMs);
            } else if (indirectArguments != 0) {
                const auto outcome = localDevice->DispatchIndirect(compiled, indirectArguments, snapshots, address, std::move(prepared), attachTo != nullptr ? &builtRecipe : nullptr, threadGroup, registeredViews, borderColorTable);
                countIndirect(outcome.cpuReason, outcome.argumentReadMs);
            } else {
                localDevice->Dispatch(compiled, groups[0], groups[1], groups[2], snapshots, address, std::move(prepared), htileClearCompletion.has_value() ? nullptr : (attachTo != nullptr ? &builtRecipe : nullptr), htileClearCompletion, registeredViews, borderColorTable);
            }
        } catch (const std::exception& error) {
            held.Step(HeldDeviceCall);
            held.End();
            if (rethrow(error)) return;
        }
        held.Step(HeldDeviceCall);
        if (keysRecorder != nullptr && keysRecorder == Graphics::Recorder::Active()) {
            const auto note = keysRecorder->LastWriteNote(keysFill->base, keysFill->bytes);
            if (note != 0 && note != keysNoteBefore) Graphics::NoteKeysFillOnGpu(keysFill->base, keysFill->bytes, *filledKeys);
        }
        if (htileMask.bytes != 0u) localDevice->NoteHtileMask(htileMask);
        if (htileReplace.bytes != 0u) localDevice->NoteHtileMask(htileReplace, &replaceMark);
        if (builtRecipe != nullptr) {
            if (dataHit) {

                auto own = std::make_shared<Recipe>(*builtRecipe);
                own->dataWordsHash = Graphics::ShaderResources::DataWordsHash({ShaderRecompiler::ShaderStage::Compute, keepVariant->compiled.get(), 0});
                builtRecipe = std::move(own);
            }
            attachTo->recipe.store(std::move(builtRecipe), std::memory_order_release);
            VulkanDevice::NoteRecipe(VulkanDevice::RecipeEvent::Attach, indirectArguments != 0);
        }
        break;
    }
    phaseTiming.Phase(PhaseDevice);
    if (noteWrites && !writerKeyedEvidence()) noteWrittenBuffers(address, submission.queue, compiled);
    if (profile) deviceMs.fetch_add(phaseTiming.Elapsed(), std::memory_order_relaxed);
    phaseTiming.Phase(PhaseTail);
    if (profile) {
        auto& pending = pendingDispatchPhases();
        pending.outcome = DispatchOutcome::Real;
        pending.phases = true;
        pending.hit = cached;
        pending.validated = validated;
        pending.ms = phaseMs;
        pending.capture = captureBreakdown;
        pending.tailAt = phaseLap;
    }
    if (profile && dispatches.fetch_add(1, std::memory_order_relaxed) % 100 == 99) {
        std::uint64_t hits = 0;
        std::uint64_t evictions = 0;
        {
            std::lock_guard cacheLock(dispatchCacheMutex);
            hits = dispatchCacheHits;
            evictions = dispatchCacheEvictions;
        }
        AgcDriver::ProfilePrint_nid_no_patch( "[gpu] %llu dispatches (%llu dispatch cache hits, %llu evictions, %llu recompile cache hits): capture %.1f s, cache key %.1f s, recompile %.1f s, device %.1f s\n", static_cast<unsigned long long>(dispatches.load(std::memory_order_relaxed)), static_cast<unsigned long long>(hits), static_cast<unsigned long long>(evictions), static_cast<unsigned long long>(cacheHits.load(std::memory_order_relaxed)), captureMs.load(std::memory_order_relaxed) / 1000, keyMs.load(std::memory_order_relaxed) / 1000, recompileMs.load(std::memory_order_relaxed) / 1000, deviceMs.load(std::memory_order_relaxed) / 1000);
    }
}

}
