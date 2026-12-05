#include "prx/libSceAgcDriver/Execution/include/ProfileOutput.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Diagnostics.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Dispatch/DispatchTiming.hpp"
#include "Optimization/ResourceProgram.hpp"
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <string>

namespace AgcDriver::DriverDetail {

namespace {

struct PlanSizeTotals {
    std::mutex mutex;
    std::uint64_t plans = 0, values = 0, valueBytes = 0, operandBytes = 0, blockBytes = 0, compactBytes = 0, tableBytes = 0, fixedBytes = 0;
};

PlanSizeTotals& planSizeTotals() {
    static PlanSizeTotals totals;
    return totals;
}

struct DeferredDrainAtomics {
    std::atomic<std::uint64_t> deferred{0}, overlapRestarts{0}, viewRestarts{0}, drained{0}, idle{0}, lookaheadSkips{0};
};

DeferredDrainAtomics& deferredDrainAtomics() {
    static DeferredDrainAtomics counts;
    return counts;
}

}

bool FastDispatchPrologue() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_FAST_DISPATCH_PROLOGUE");
        return text != nullptr && text[0] != '\0' && text[0] != '0';
    }();
    return enabled;
}

DeferredDrainCounts DeferredDrainTotals() {
    auto& counts = deferredDrainAtomics();
    return {counts.deferred.load(std::memory_order_relaxed), counts.overlapRestarts.load(std::memory_order_relaxed), counts.viewRestarts.load(std::memory_order_relaxed), counts.drained.load(std::memory_order_relaxed), counts.idle.load(std::memory_order_relaxed), counts.lookaheadSkips.load(std::memory_order_relaxed)};
}

void NoteDeferredDrain(const DeferredDrainCounts& add) {
    auto& counts = deferredDrainAtomics();
    counts.deferred.fetch_add(add.deferred, std::memory_order_relaxed);
    counts.overlapRestarts.fetch_add(add.overlapRestarts, std::memory_order_relaxed);
    counts.viewRestarts.fetch_add(add.viewRestarts, std::memory_order_relaxed);
    counts.drained.fetch_add(add.drained, std::memory_order_relaxed);
    counts.idle.fetch_add(add.idle, std::memory_order_relaxed);
    counts.lookaheadSkips.fetch_add(add.lookaheadSkips, std::memory_order_relaxed);
}

void NoteResourcePlanSize(const ShaderRecompiler::IrResourcePlan& plan) {
    const auto bytes = [](const auto& values) { return static_cast<std::uint64_t>(values.capacity()) * sizeof(values[0]); };
    std::uint64_t operands = 0;
    for (const auto& value : plan.valueStorage) {
        if (value.Arguments().capacity() > ShaderRecompiler::IrOperands::InlineCapacity) operands += static_cast<std::uint64_t>(value.Arguments().capacity()) * sizeof(ShaderRecompiler::IrValue*);
        operands += bytes(value.OperandUses());
    }
    const auto values = static_cast<std::uint64_t>(plan.valueStorage.Size()) * sizeof(ShaderRecompiler::IrValue);
    const auto blocks = static_cast<std::uint64_t>(plan.blockStorage.size()) * sizeof(ShaderRecompiler::IrBlock) + bytes(plan.blockStorage);
    const auto compact = bytes(plan.compact.values) + bytes(plan.compact.arguments) + bytes(plan.compact.sourceDwords) + bytes(plan.compact.srtReads) + bytes(plan.compact.conditions);
    const auto tables = bytes(plan.memoryInfo) + bytes(plan.descriptorSources) + bytes(plan.controlFlow) + bytes(plan.materializationSources) + bytes(plan.srtReads) + bytes(plan.guardedSrtSlots) + bytes(plan.cleanFlatSlots) + bytes(plan.pureFlatSlots);
    const auto fixed = static_cast<std::uint64_t>(sizeof(ShaderRecompiler::IrResourcePlan));
    auto& totals = planSizeTotals();
    std::lock_guard lock(totals.mutex);
    ++totals.plans;
    totals.values += plan.valueStorage.Size();
    totals.valueBytes += values;
    totals.operandBytes += operands;
    totals.blockBytes += blocks;
    totals.compactBytes += compact;
    totals.tableBytes += tables;
    totals.fixedBytes += fixed;
}

void Driver::addDriverPhases(DispatchClass which, const std::array<double, DriverPhaseCount>& ms, bool hit, bool validated, const CaptureBreakdown& capture) {
    std::lock_guard lock(driverPhasesMutex);
    auto& totals = driverPhaseTotals[which];
    for (std::size_t i = 0; i < DriverPhaseCount; ++i) totals.ms[i] += ms[i];
    ++totals.dispatches;
    if (hit) ++totals.hits;
    if (validated) ++totals.validations;
    auto& lifetime = driverPhaseLifetime[which];
    for (std::size_t i = 0; i < DriverPhaseCount; ++i) lifetime.ms[i] += ms[i];
    for (std::size_t i = 0; i < CaptureStepCount; ++i) lifetime.capture.ms[i] += capture.ms[i];
    for (std::size_t i = 0; i < CaptureCountCount; ++i) lifetime.capture.counts[i] += capture.counts[i];
    ++lifetime.dispatches;
    if (hit) ++lifetime.hits;
    if (validated) ++lifetime.validations;
    const auto now = std::chrono::steady_clock::now();
    if (now - driverPhasesReport < std::chrono::seconds(10)) return;
    driverPhasesReport = now;
    for (std::size_t cls = 0; cls < DispatchClassCount; ++cls) {
        auto& line = driverPhaseTotals[cls];
        if (line.dispatches == 0) continue;
        std::string report;
        double total = 0;
        for (std::size_t i = 0; i < DriverPhaseCount; ++i) {
            char text[64];
            std::snprintf(text, sizeof(text), " %s %.1f", DriverPhaseNames[i], line.ms[i] * 1000 / static_cast<double>(line.dispatches));
            report += text;
            total += line.ms[i];
        }
        const double perValidation = line.validations != 0 ? 1000 / static_cast<double>(line.validations) : 0.0;
        const auto deferred = DeferredDrainTotals();
        if (cls == Queue0Direct && FastDispatchPrologue()) AgcDriver::ProfilePrint_nid_no_patch("[dispatch] fast prologue (cumulative): %llu dispatches deferred the pipeline drain, %llu restarted because a capture read a queued write, %llu restarted because a queued item registered an image the capture missed, %llu drained after the capture, %llu found the pipeline idle by then; %llu lookahead scans resolved ahead without draining it\n", static_cast<unsigned long long>(deferred.deferred), static_cast<unsigned long long>(deferred.overlapRestarts), static_cast<unsigned long long>(deferred.viewRestarts), static_cast<unsigned long long>(deferred.drained), static_cast<unsigned long long>(deferred.idle), static_cast<unsigned long long>(deferred.lookaheadSkips));
        AgcDriver::ProfilePrint_nid_no_patch("[dispatch] driver phases %s (10 s, %llu dispatches, %llu cache hits), us per dispatch:%s, total %.1f (%.1f ms); validate %.1f us per validation (%llu validations; GPU waits inside it %.1f us per validation apart)\n", DispatchClassNames[cls], static_cast<unsigned long long>(line.dispatches), static_cast<unsigned long long>(line.hits), report.c_str(), total * 1000 / static_cast<double>(line.dispatches), total, line.ms[PhaseValidate] * perValidation, static_cast<unsigned long long>(line.validations), line.ms[PhaseValidateWait] * perValidation);
        line = {};
    }
}

void Driver::LabProfileSnapshot(const LabProfile::Sink& sink) {
    static constexpr const char* classKeys[DispatchClassCount] = {"dispatch.q0direct", "dispatch.q0indirect", "dispatch.other"};
    {
        std::lock_guard lock(driverPhasesMutex);
        for (std::size_t cls = 0; cls < DispatchClassCount; ++cls) {
            const auto& line = driverPhaseLifetime[cls];
            const std::string key = classKeys[cls];
            sink(key + ".dispatches", static_cast<double>(line.dispatches));
            sink(key + ".cache_hits", static_cast<double>(line.hits));
            sink(key + ".validations", static_cast<double>(line.validations));
            double total = 0;
            for (std::size_t i = 0; i < DriverPhaseCount; ++i) {
                sink(key + ".phase." + DriverPhaseNames[i] + ".ms", line.ms[i]);
                total += line.ms[i];
            }
            sink(key + ".phases_total.ms", total);
            for (std::size_t i = 0; i < CaptureStepCount; ++i) sink(key + ".capture." + CaptureStepNames[i] + ".ms", line.capture.ms[i]);
            for (std::size_t i = 0; i < CaptureCountCount; ++i) sink(key + ".capture." + CaptureCountNames[i], static_cast<double>(line.capture.counts[i]));
        }
    }
    {
        std::lock_guard lock(drawPhasesMutex);
        const auto& line = drawPhaseLifetime;
        sink("draw.packets", static_cast<double>(line.packets));
        sink("draw.drawn", static_cast<double>(line.drawn));
        sink("draw.captures", static_cast<double>(line.captures));
        double total = 0;
        double handedTotal = 0;
        for (std::size_t i = 0; i < DrawDriverPhaseCount; ++i) {
            sink(std::string("draw.phase.") + DrawDriverPhaseNames[i] + ".ms", line.ms[i]);
            sink(std::string("draw.finisher.phase.") + DrawDriverPhaseNames[i] + ".ms", line.finisherMs[i]);
            total += line.ms[i];
            handedTotal += line.finisherMs[i];
        }
        sink("draw.phases_total.ms", total);
        sink("draw.finisher.handed", static_cast<double>(line.handed));
        sink("draw.finisher.drawn", static_cast<double>(line.handedDrawn));
        sink("draw.finisher.captures", static_cast<double>(line.handedCaptures));
        sink("draw.finisher.queue_wait.ms", line.queueMs);
        sink("draw.finisher.phases_total.ms", handedTotal);
    }
    {
        auto& totals = planSizeTotals();
        std::lock_guard lock(totals.mutex);
        sink("plans.captured", static_cast<double>(totals.plans));
        sink("plans.values", static_cast<double>(totals.values));
        sink("plans.bytes.values", static_cast<double>(totals.valueBytes));
        sink("plans.bytes.operands", static_cast<double>(totals.operandBytes));
        sink("plans.bytes.blocks", static_cast<double>(totals.blockBytes));
        sink("plans.bytes.compact", static_cast<double>(totals.compactBytes));
        sink("plans.bytes.tables", static_cast<double>(totals.tableBytes));
        sink("plans.bytes.fixed", static_cast<double>(totals.fixedBytes));
        const auto held = ShaderRecompiler::ResourcePlanTotals();
        sink("plans.held.bytes", static_cast<double>(held.heldBytes));
        sink("plans.held.count", static_cast<double>(held.heldPlans));
        sink("plans.disk_reloads", static_cast<double>(held.reloads));
        sink("plans.compact_images.bytes", static_cast<double>(held.compactImageBytes));
        sink("plans.compact_images.count", static_cast<double>(held.compactImages));
        sink("plans.compact_reloads", static_cast<double>(held.compactReloads));
    }
    {
        const auto waits = BackgroundWaitTotals();
        sink("wait.draws_waited", static_cast<double>(waits.drawsWaited));
        sink("wait.draw_wait.ms", waits.drawWaitMs);
        sink("wait.draws_dropped", static_cast<double>(waits.drawsDropped));
        sink("wait.dispatches_waited", static_cast<double>(waits.dispatchesWaited));
        sink("wait.dispatch_wait.ms", waits.dispatchWaitMs);
        sink("wait.dispatches_dropped", static_cast<double>(waits.dispatchesDropped));
        sink("wait.dispatches_short_waited", static_cast<double>(waits.dispatchesShortWaited));
        sink("wait.dispatch_short_wait.ms", waits.dispatchShortWaitMs);
        sink("wait.dispatches_shared_waits", static_cast<double>(waits.dispatchesSharedWaits));
        sink("wait.pipelines_waited", static_cast<double>(waits.pipelinesWaited));
        sink("wait.pipeline_wait.ms", waits.pipelineWaitMs);
        sink("wait.pipeline_skips", static_cast<double>(waits.pipelineSkips));
        sink("wait.pipeline_skips_locked", static_cast<double>(waits.pipelineSkipsLocked));
    }
    sink("ahead.adopted", static_cast<double>(DispatchesAdoptedAhead()));
    sink("ahead.rejected", static_cast<double>(DispatchesRejectedAhead()));
    LabProfile::EmitCounters(sink);
    LabProfile::EmitDeviceDispatchPhases(sink);
    Graphics::EmitAddressProfile(sink);
}

PendingDispatchPhases& Driver::pendingDispatchPhases() {
    static thread_local PendingDispatchPhases pending;
    return pending;
}

std::chrono::steady_clock::time_point& Driver::packetStartedAt() {
    static thread_local std::chrono::steady_clock::time_point started{};
    return started;
}

void Driver::notePrologue(DriverPhase which) {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    if (!profile || packetStartedAt() == std::chrono::steady_clock::time_point{} || resolvingAhead() || speculatingAhead()) return;
    auto& pending = pendingDispatchPhases();
    const auto now = std::chrono::steady_clock::now();
    const auto from = pending.earlyAt != std::chrono::steady_clock::time_point{} ? pending.earlyAt : packetStartedAt();
    pending.early[which] += std::chrono::duration<double, std::milli>(now - from).count();
    pending.earlyAt = now;
}

void Driver::takePrologue(std::array<double, DriverPhaseCount>& phaseMs, std::chrono::steady_clock::time_point at) {
    if (packetStartedAt() == std::chrono::steady_clock::time_point{}) return;
    const auto& pending = pendingDispatchPhases();
    const auto from = pending.earlyAt != std::chrono::steady_clock::time_point{} ? pending.earlyAt : packetStartedAt();
    for (std::size_t i = 0; i < DriverPhaseCount; ++i) phaseMs[i] += pending.early[i];
    phaseMs[PhasePrologue] += std::max(0.0, std::chrono::duration<double, std::milli>(at - from).count());
}

double DispatchPhaseTiming::Elapsed() {
    const auto now = std::chrono::steady_clock::now();
    const auto ms = std::chrono::duration<double, std::milli>(now - lap).count();
    lap = now;
    return ms;
}

void DispatchPhaseTiming::Phase(DriverPhase which) {
    if (!profile) return;
    const auto now = std::chrono::steady_clock::now();
    phaseMs[which] += std::chrono::duration<double, std::milli>(now - phaseLap).count();
    phaseLap = now;
}

}
