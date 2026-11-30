#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_LABPROFILE_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_LABPROFILE_HPP

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>

namespace AgcDriver::LabProfile {

using Emit = void (*)(void* context, const char* name, double value);

struct Sink {
    Emit emit;
    void* context;

    void operator()(const std::string& name, double value) const { emit(context, name.c_str(), value); }
};

enum Counter : std::size_t {
    AheadStepNs, AheadSteps, WorkerDispatchNs, WorkerDrawNs, WorkerWaitNs, SkippedWhileBuilding,
    DispatchBeforeCheckNs, DispatchPipelineGateNs, DispatchPipelineGateRuns, DispatchPipelineGateStarts,
    DispatchLabelCheckNs, DispatchLabelChecks, DispatchLabelChecksPending, DispatchLabelsPending, DispatchLabelRegionsScanned, DispatchLabelPairsCompared,
    DispatchLabelOverlaps, DispatchLabelTryFailed, DispatchLabelTryRecorded, DispatchLabelRecordNs, DispatchLabelsRecorded,
    DrawLabelChecks, DrawLabelChecksPending, DrawLabelOverlaps, DrawLabelTryFailed, DrawLabelTryRecorded, DrawLabelRecordNs,
    PlansPinned,
    CounterCount
};

inline constexpr const char* CounterNames[CounterCount] = {
    "ahead.step.ms", "ahead.steps", "workers.dispatch.ms", "workers.draw.ms", "workers.wait.ms", "dispatch.skipped_while_building",
    "dispatch.before_check.ms", "dispatch.pipeline_gate.ms", "dispatch.pipeline_gate.runs", "dispatch.pipeline_gate.starts",
    "dispatch.label_check.ms", "dispatch.label_check.calls", "dispatch.label_check.calls_with_labels", "dispatch.label_check.labels_pending", "dispatch.label_check.regions_scanned", "dispatch.label_check.pairs_compared",
    "dispatch.label_check.overlaps", "dispatch.label_check.try_failed", "dispatch.label_check.try_recorded", "dispatch.label_check.record.ms", "dispatch.label_check.labels_recorded",
    "draw.label_check.calls", "draw.label_check.calls_with_labels", "draw.label_check.overlaps", "draw.label_check.try_failed", "draw.label_check.try_recorded", "draw.label_check.record.ms",
    "dispatch.plans_pinned"
};

inline constexpr bool CounterIsTime[CounterCount] = {
    true, false, true, true, true, false,
    true, true, false, false,
    true, false, false, false, false, false,
    false, false, false, true, false,
    false, false, false, false, false, true,
    false
};

inline std::array<std::atomic<std::uint64_t>, CounterCount> counters{};

inline void Add(Counter which, std::uint64_t amount) {
    counters[which].fetch_add(amount, std::memory_order_relaxed);
}

inline void AddElapsed(Counter which, std::chrono::steady_clock::time_point begin, std::chrono::steady_clock::time_point end) {
    Add(which, static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count()));
}

class ScopedElapsed {
public:
    explicit ScopedElapsed(Counter which) : which(which), begin(std::chrono::steady_clock::now()) {}
    ScopedElapsed(const ScopedElapsed&) = delete;
    ScopedElapsed& operator=(const ScopedElapsed&) = delete;
    ~ScopedElapsed() { AddElapsed(which, begin, std::chrono::steady_clock::now()); }

private:
    Counter which;
    std::chrono::steady_clock::time_point begin;
};

inline void EmitCounters(const Sink& sink) {
    for (std::size_t which = 0; which < CounterCount; ++which) {
        const auto value = static_cast<double>(counters[which].load(std::memory_order_relaxed));
        sink(CounterNames[which], CounterIsTime[which] ? value / 1e6 : value);
    }
}

void EmitDeviceDispatchPhases(const Sink& sink);

}

namespace AgcDriver::Graphics {

void EmitAddressProfile(const LabProfile::Sink& sink);

}

extern "C" void AgcDriverLabProfileSnapshot_nid_no_patch(AgcDriver::LabProfile::Emit emit, void* context);
extern "C" const char* AgcDriverLabIdentity_nid_no_patch();
extern "C" std::uint64_t AgcDriverLabPipelinesPending_nid_no_patch();

#endif
