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

enum Counter : std::size_t { AheadStepNs, AheadSteps, WorkerDispatchNs, WorkerDrawNs, WorkerWaitNs, SkippedWhileBuilding, PlansPinned, CounterCount };

inline constexpr const char* CounterNames[CounterCount] = {"ahead.step.ms", "ahead.steps", "workers.dispatch.ms", "workers.draw.ms", "workers.wait.ms", "dispatch.skipped_while_building", "dispatch.plans_pinned"};

inline constexpr bool CounterIsTime[CounterCount] = {true, false, true, true, true, false, false};

inline std::array<std::atomic<std::uint64_t>, CounterCount> counters{};

inline void Add(Counter which, std::uint64_t amount) {
    counters[which].fetch_add(amount, std::memory_order_relaxed);
}

inline void AddElapsed(Counter which, std::chrono::steady_clock::time_point begin, std::chrono::steady_clock::time_point end) {
    Add(which, static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count()));
}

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
