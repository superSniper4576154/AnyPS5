#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_DISPATCHTIMING_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_DISPATCHTIMING_HPP

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>

namespace ShaderRecompiler {
struct IrResourcePlan;
}

namespace AgcDriver::DriverDetail {

void NoteResourcePlanSize(const ShaderRecompiler::IrResourcePlan& plan);

struct ShortLockHeldTotals {
    std::uint64_t holds = 0;
    double heldMs = 0;
    double subPhaseMs = 0;
};

ShortLockHeldTotals ShortLockHeldCounts();

enum DriverPhase { PhasePrologue, PhaseKey, PhaseLookup, PhaseValidate, PhaseValidateWait, PhaseRelock, PhaseCapture, PhaseRecompile, PhaseInsert, PhaseQueuedLabels, PhaseSnapshots, PhasePrepareKey, PhasePrepareFind, PhasePreparePrecollect, PhasePreparePresync, PhasePrepareStageA, PhasePrepareOther, PhaseRecipePrecheck, PhaseLockWait, PhaseLabels, PhaseNoteWriters, PhaseDevice, PhaseTail, PhaseEpilogue, DriverPhaseCount };

enum DispatchClass : std::size_t { Queue0Direct, Queue0Indirect, OtherQueues, DispatchClassCount };

enum class DispatchOutcome : std::size_t { Skipped = 0, Real, CopyHle, FillHle, SkippedMemo, Count };

inline constexpr const char* DriverPhaseNames[DriverPhaseCount] = {"prologue", "key", "lookup", "validate", "validate GPU wait", "relock", "capture", "recompile", "insert", "queued-label check", "snapshots", "prepare: key", "prepare: find", "prepare: precollect", "prepare: presync", "prepare: stage A (miss)", "prepare: other", "recipe pre-check", "lock wait", "labels", "note writers", "device call", "tail", "epilogue"};

inline constexpr const char* DispatchClassNames[DispatchClassCount] = {"queue 0 direct", "queue 0 indirect", "other queues"};

inline constexpr const char* DispatchOutcomeNames[static_cast<std::size_t>(DispatchOutcome::Count)] = {"skipped", "real", "copy HLE", "fill HLE", "skipped (memo)"};

enum CaptureStep { CaptureStepInvocation, CaptureStepMemorySetup, CaptureStepMemoryCapture, CaptureStepPlanLeadIn, CaptureStepWalkReads, CaptureStepWalkCompute, CaptureStepMaterializeTail, CaptureStepPageFetch, CaptureStepWordSyncs, CaptureStepHookWaits, CaptureStepPendingQueries, CaptureStepQueuedWrites, CaptureStepRegions, CaptureStepOther, CaptureStepCount };

inline constexpr const char* CaptureStepNames[CaptureStepCount] = {"invocation prepare", "memory setup", "memory capture (total)", "plan lead-in", "walk: guest reads", "walk: compute between reads", "materialize tail", "of reads: page fetch", "of reads: word syncs", "GPU waits inside capture", "pending-write queries", "queued-write record and submit", "regions copy", "other"};

enum CaptureCount { CaptureCountCaptures, CaptureCountReadCalls, CaptureCountReadWordsCalls, CaptureCountWords, CaptureCountPages, CaptureCountPagesWordwise, CaptureCountWordSyncs, CaptureCountWordsKnown, CaptureCountWordsRaw, CaptureCountQueries, CaptureCountHookWaits, CaptureCountRegions, CaptureCountRegionBytes, CaptureCountDispatches, CaptureCountCount };

inline constexpr const char* CaptureCountNames[CaptureCountCount] = {"memory captures", "word read calls", "range read calls", "words read", "pages added", "pages read word by word", "word reads through the hook", "words served from known values", "words read raw", "pending-write queries", "hook syncs that waited", "regions captured", "region bytes captured", "dispatches that captured"};

struct CaptureBreakdown {
    std::array<double, CaptureStepCount> ms{};
    std::array<std::uint64_t, CaptureCountCount> counts{};
};

struct DriverPhaseTotals {
    std::array<double, DriverPhaseCount> ms{};
    CaptureBreakdown capture{};
    std::uint64_t dispatches = 0, hits = 0, validations = 0;
};

struct PendingDispatchPhases {
    DispatchOutcome outcome = DispatchOutcome::Skipped;
    bool phases = false;
    bool hit = false;
    bool validated = false;
    CaptureBreakdown capture{};
    std::array<double, DriverPhaseCount> ms{};
    std::chrono::steady_clock::time_point tailAt{};
};

struct DispatchPhaseTiming {
    bool profile;
    std::chrono::steady_clock::time_point& lap;
    std::array<double, DriverPhaseCount>& phaseMs;
    std::chrono::steady_clock::time_point& phaseLap;
    double Elapsed();
    void Phase(DriverPhase which);
};

}

#endif
