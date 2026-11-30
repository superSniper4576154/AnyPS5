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
    DrawKeyBlockNs, DrawKeyBuildNs, DrawKeyFinisherNs, DrawKeyFinisherDrains, DrawKeyRelocationNs,
    DrawCacheLookups, DrawCacheAbsent, DrawCacheHits, DrawCacheInserts, DrawCacheEvictions,
    DrawLookupNs, DrawValidateNs, DrawValidateVariants, DrawValidateRegions, DrawValidateBytes, DrawValidateEqual, DrawValidateDiffering, DrawValidateOther,
    DrawInsertNs, DrawInsertTagNs, DrawInsertPositionsNs, DrawInsertCompareNs, DrawInsertEntryNs, DrawInsertVariants, DrawInsertWordBytes, DrawInsertRegions,
    DrawStageInvocationNs, DrawStageCaptureNs, DrawStageCaptureRegions, DrawStageCaptureBytes, DrawStageMaterializeNs, DrawStageMaterializes, DrawStageMaterializeCacheHits, DrawStageSpirvWords,
    PlansPinned,
    DrawRelocKnown, DrawRelocIdle, DrawRelocAliased, DrawRelocUnreadable, DrawRelocAliasAbsent, DrawRelocDonorGone, DrawRelocNoMoves, DrawRelocDonors, DrawRelocRefused, DrawRelocEntries, DrawRelocHits, DrawRelocLearned, DrawRelocUnlearned, DrawRelocUnlearnedNoEntry, DrawRelocUnlearnedNoDecode, DrawAdmitRefused, DrawAdmitShapeReplace, DrawAdmitNotCacheable, DrawAliasFirst, DrawAliasSame, DrawAliasLayout, DrawAliasRaw, DrawAliasContent, DrawAliasUnreadable, DrawAliasRawWords, DrawAliasContentWords, DrawAliasRawBank0, DrawAliasRawBank1, DrawAliasRawBank2, DrawAliasRawOther, DrawAliasRawWalked, DrawAliasRawForwarded, DrawAliasRawUnused, DrawAliasRawUseOther, DrawAliasRawUnknown, DrawAliasRawIneligible, DrawAliasRawAsValue, DrawAliasRawHidden, DrawAliasRawDropped, DrawAliasRawRelocatable, DrawAliasDrawsEasy, DrawAliasDrawsWalked, ValueWordTried, ValueWordZero, ValueWordTaken, ValueWordUnbound, ValueWordBoundMany, ValueWordElsewhere, ValueWordNotBuffer, ValueWordWritten, ValueWordFieldMismatch, ValueWordReadThrough, ValueWordTagged, ValueWordNoCompiled, ProvenanceTagged, ProvenanceUnused, ProvenanceForwarded, ProvenanceNoSource, ProvenanceMismatch, ProvenanceWritten, ProvenanceElsewhere, ProvenanceBase, NoSourceBufferBase, NoSourceBufferOther, NoSourceImages, NoSourceShaderData, NoSourceOtherRole, NoSourcePush, NoSourceMasked, NoSourceNowhere, NoSourceHighWord, NoSourceFlattened, NoSourceDrawsAllFlattened, ProvBindingsTotal, ProvBindingsRecorded, ProvWordsRecorded, ProvWordsCopied, DrawAliasRawHighOfBase, DrawAliasRawHighDelta,
    CounterCount
};

inline constexpr const char* CounterNames[CounterCount] = {
    "ahead.step.ms", "ahead.steps", "workers.dispatch.ms", "workers.draw.ms", "workers.wait.ms", "dispatch.skipped_while_building",
    "dispatch.before_check.ms", "dispatch.pipeline_gate.ms", "dispatch.pipeline_gate.runs", "dispatch.pipeline_gate.starts",
    "dispatch.label_check.ms", "dispatch.label_check.calls", "dispatch.label_check.calls_with_labels", "dispatch.label_check.labels_pending", "dispatch.label_check.regions_scanned", "dispatch.label_check.pairs_compared",
    "dispatch.label_check.overlaps", "dispatch.label_check.try_failed", "dispatch.label_check.try_recorded", "dispatch.label_check.record.ms", "dispatch.label_check.labels_recorded",
    "draw.label_check.calls", "draw.label_check.calls_with_labels", "draw.label_check.overlaps", "draw.label_check.try_failed", "draw.label_check.try_recorded", "draw.label_check.record.ms",
    "draw.key.block.ms", "draw.key.build.ms", "draw.key.finisher.ms", "draw.key.finisher_drains", "draw.key.relocation.ms",
    "draw.cache.lookups", "draw.cache.absent", "draw.cache.hits", "draw.cache.inserts", "draw.cache.evictions",
    "draw.lookup.ms", "draw.validate.ms", "draw.validate.variants", "draw.validate.regions", "draw.validate.bytes", "draw.validate.equal", "draw.validate.differing", "draw.validate.other",
    "draw.insert.ms", "draw.insert.tag.ms", "draw.insert.positions.ms", "draw.insert.compare.ms", "draw.insert.entry.ms", "draw.insert.variants", "draw.insert.word_bytes", "draw.insert.regions",
    "draw.stage.invocation.ms", "draw.stage.capture.ms", "draw.stage.capture.regions", "draw.stage.capture.bytes", "draw.stage.materialize.ms", "draw.stage.materializes", "draw.stage.materialize.cache_hits", "draw.stage.spirv_words",
    "dispatch.plans_pinned",
    "draw.reloc.known", "draw.reloc.idle", "draw.reloc.aliased", "draw.reloc.unreadable", "draw.reloc.alias_absent", "draw.reloc.donor_gone", "draw.reloc.no_moves", "draw.reloc.donors", "draw.reloc.refused", "draw.reloc.entries", "draw.reloc.hits", "draw.reloc.learned", "draw.reloc.unlearned", "draw.reloc.unlearned_no_entry", "draw.reloc.unlearned_no_decode", "draw.admit.refused", "draw.admit.shape_replace", "draw.admit.not_cacheable", "draw.alias.first", "draw.alias.same", "draw.alias.layout_changed", "draw.alias.raw_changed", "draw.alias.content_changed", "draw.alias.unreadable", "draw.alias.raw_words_changed", "draw.alias.content_words_changed", "draw.alias.raw_bank_00c", "draw.alias.raw_bank_08c", "draw.alias.raw_bank_10c", "draw.alias.raw_other", "draw.alias.raw_word_walked", "draw.alias.raw_word_forwarded", "draw.alias.raw_word_unused", "draw.alias.raw_word_other_use", "draw.alias.raw_word_unknown_use", "draw.alias.raw_word_walked_ineligible", "draw.alias.raw_word_walked_as_value", "draw.alias.raw_word_walked_hidden", "draw.alias.raw_word_walked_dropped", "draw.alias.raw_word_relocatable", "draw.alias.draws_only_unused_or_forwarded", "draw.alias.draws_with_walked", "value_word.tried", "value_word.zero", "value_word.taken", "value_word.unbound", "value_word.bound_many", "value_word.elsewhere", "value_word.not_guest_buffer", "value_word.written_or_atomic", "value_word.field_mismatch", "value_word.read_through", "value_word.tagged", "value_word.no_compiled", "provenance.tagged", "provenance.unused", "provenance.forwarded", "provenance.no_source", "provenance.mismatch", "provenance.written", "provenance.elsewhere", "provenance.walked_as_base", "no_source.buffer_base_word", "no_source.buffer_other_word", "no_source.image_words", "no_source.shader_data", "no_source.other_role", "no_source.push_constants", "no_source.masked_in_buffer", "no_source.nowhere", "no_source.next_word_is_high", "no_source.flattened_srt", "no_source.words_only_in_flattened_srt", "provenance.bindings", "provenance.bindings_recorded", "provenance.words_recorded", "provenance.words_copied", "draw.alias.raw_word_high_of_base", "draw.alias.raw_word_small_delta"
};

constexpr bool NameIsTime(const char* name) {
    std::size_t length = 0;
    while (name[length] != '\0') ++length;
    return length > 3 && name[length - 3] == '.' && name[length - 2] == 'm' && name[length - 1] == 's';
}

static_assert(CounterNames[CounterCount - 1] != nullptr, "every lab counter needs a name");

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
        sink(CounterNames[which], NameIsTime(CounterNames[which]) ? value / 1e6 : value);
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
extern "C" void AgcDriverLabSampleMark_nid_no_patch(const char* name);

#endif
