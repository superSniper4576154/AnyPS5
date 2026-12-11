#include "prx/libSceAgcDriver/Execution/include/CaptureTrace.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "Optimization/ResourceProgram.hpp"
#include "prx/libSceAgcDriver/Execution/include/CaptureTrace.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Diagnostics.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Draw/DrawPipeline.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Memory/DrawWriteRanges.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Draw/DrawProgramTrace.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Draw/DrawRegisterKey.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Memory/DrawWriteRanges.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Synchronization/DeferredLabels.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/PerformanceTimer.hpp"
#include "prx/libSceAgcDriver/Execution/include/Pm4.hpp"
#include "prx/libSceAgcDriver/Graphics/include/DepthSurface.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/State.hpp"
#include "prx/libSceAgcDriver/Execution/include/ProfileOutput.hpp"
#include "prx/libSceAgcDriver/Graphics/include/RuntimeSwitches.hpp"
#include "Optimization/ResourceProgram.hpp"
#include "prx/libc/include/HostThreadLocal.hpp"
#include <atomic>
#include <array>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <unordered_set>
#include <cstdlib>
#include <algorithm>
#include <map>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <atomic>
#include <exception>
#include <initializer_list>
#include <mutex>
#include <shared_mutex>
#include <set>
#include <string>
#include <string_view>
#include <typeinfo>
#include <utility>

namespace AgcDriver::DriverDetail {

namespace {

struct DrawStep {
    DrawPreparer::Job* job = nullptr;
    std::unique_ptr<Graphics::DrawAhead>* made = nullptr;
};

template<typename TCommit>
std::shared_ptr<DrawPreparer::Job> postDrawPreparation(const std::shared_ptr<TCommit>& held) {
    if (Graphics::DrawAheadThreads() == 0) return nullptr;
    return DrawPreparer::Get().Post([held] {
        std::unique_ptr<Graphics::DrawAhead> made;
        (*held)({nullptr, &made});
        return made;
    });
}

template<typename TCommit>
DrawPipeline::Commit drawCommit(const std::shared_ptr<TCommit>& held, const std::shared_ptr<DrawPreparer::Job>& job) {
    if (job == nullptr) return [held] { (*held)({}); };
    return [held, job] { (*held)({job.get()}); };
}

enum CommitStep : std::size_t { CommitPrebuild, CommitSettle, CommitClaim, CommitMutexWait, CommitKeptSettle, CommitLabels, CommitNoteWriters, CommitDeviceCall, CommitAttachRecipe, CommitSubmit, CommitHeldOther, CommitStepCount };

struct CommitSplit {
    std::uint64_t commits = 0;
    std::uint64_t recipeHits = 0;
    std::uint64_t recipeRestarts = 0;
    double heldMs = 0;
    double maxHeldMs = 0;
    double outsideMs = 0;
    double gpuWaitMs = 0;
    std::array<double, CommitStepCount> stepMs{};
    Graphics::DrawCommitSteps graphicsUs{};
    std::chrono::steady_clock::time_point lastReport = std::chrono::steady_clock::now();
};

CommitSplit& threadCommitSplit() {
    thread_local CommitSplit split;
    return split;
}

void reportCommitSplit(const CommitSplit& split) {
    using Step = Graphics::DrawCommitStep;
    const auto ms = [&](Step step) { return split.graphicsUs[static_cast<std::size_t>(step)] / 1000.0; };
    const auto sum = [&](std::initializer_list<Step> steps) {
        double total = 0;
        for (const auto step : steps) total += ms(step);
        return total;
    };
    const auto rest = [](double whole, double parts) { return std::max(0.0, whole - parts); };
    const auto topLevel = sum({Step::Validate, Step::Vertex, Step::Setup, Step::ReadTarget, Step::Prepare, Step::Lookup, Step::Resources, Step::Pipeline, Step::Record, Step::Keep, Step::Sync, Step::WriteBack, Step::Describe});
    const auto resourceParts = sum({Step::ResourcesAhead, Step::ResourcesStageA, Step::ResourcesImages, Step::ResourcesUpload, Step::ResourcesDescriptors, Step::ResourcesStageBOther});
    const auto pipelineParts = sum({Step::PipelineChecks, Step::PipelineLookup, Step::PipelineFramebuffer});
    const auto recordParts = sum({Step::RecordSetup, Step::RecordStoreFlushes, Step::RecordBindless, Step::RecordAccessLists, Step::RecordLinearStores, Step::RecordBindings, Step::RecordPassStart, Step::RecordPassOpen, Step::RecordCommands, Step::RecordPassLeave});
    std::string text;
    char item[768];
    std::snprintf(item, sizeof(item), "[draw-commit] (10 s): %llu commits (%llu drawn from a recipe, %llu recipe restarts), held %.1f ms under the GPU mutex (max %.2f), %.1f ms outside; outside (ms): prebuild %.1f, settle targets %.1f, claim prepared %.1f, mutex wait %.1f, kept-bytes settle %.1f", static_cast<unsigned long long>(split.commits), static_cast<unsigned long long>(split.recipeHits), static_cast<unsigned long long>(split.recipeRestarts), split.heldMs, split.maxHeldMs, split.outsideMs, split.stepMs[CommitPrebuild], split.stepMs[CommitSettle], split.stepMs[CommitClaim], split.stepMs[CommitMutexWait], split.stepMs[CommitKeptSettle]);
    text += item;
    std::snprintf(item, sizeof(item), "; held by sub-phase (ms): labels %.1f, note writers %.1f, validate %.1f, vertex upload %.1f, setup %.1f, resident targets %.1f, prepare %.1f (depth target %.1f, other %.1f), resource lookup %.1f", split.stepMs[CommitLabels], split.stepMs[CommitNoteWriters], ms(Step::Validate), ms(Step::Vertex), ms(Step::Setup), ms(Step::ReadTarget), ms(Step::Prepare), ms(Step::PrepareDepth), rest(ms(Step::Prepare), ms(Step::PrepareDepth)), ms(Step::Lookup));
    text += item;
    std::snprintf(item, sizeof(item), ", resources %.1f (draw-ahead commit %.1f, stage A %.1f, B images %.1f, B upload %.1f, B descriptors %.1f, B bda+other %.1f, other %.1f), pipeline %.1f (checks+indirect %.1f, lookup/create %.1f, framebuffer %.1f, other %.1f)", ms(Step::Resources), ms(Step::ResourcesAhead), ms(Step::ResourcesStageA), ms(Step::ResourcesImages), ms(Step::ResourcesUpload), ms(Step::ResourcesDescriptors), ms(Step::ResourcesStageBOther), rest(ms(Step::Resources), resourceParts), ms(Step::Pipeline), ms(Step::PipelineChecks), ms(Step::PipelineLookup), ms(Step::PipelineFramebuffer), rest(ms(Step::Pipeline), pipelineParts));
    text += item;
    std::snprintf(item, sizeof(item), ", record %.1f (setup %.1f, store flushes %.1f, bindless %.1f, access lists %.1f, linear store-back %.1f, bindings %.1f, pass start %.1f, pass open %.1f, commands %.1f, pass leave %.1f, other %.1f)", ms(Step::Record), ms(Step::RecordSetup), ms(Step::RecordStoreFlushes), ms(Step::RecordBindless), ms(Step::RecordAccessLists), ms(Step::RecordLinearStores), ms(Step::RecordBindings), ms(Step::RecordPassStart), ms(Step::RecordPassOpen), ms(Step::RecordCommands), ms(Step::RecordPassLeave), rest(ms(Step::Record), recordParts));
    text += item;
    std::snprintf(item, sizeof(item), ", keep+completion %.1f, sync %.1f, write-back %.1f, describe %.1f, device other %.1f, attach recipe %.1f, submit %.1f, other %.1f; nested in those: GPU waits %.1f, HTILE store-back %.1f\n", ms(Step::Keep), ms(Step::Sync), ms(Step::WriteBack), ms(Step::Describe), rest(split.stepMs[CommitDeviceCall], topLevel), split.stepMs[CommitAttachRecipe], split.stepMs[CommitSubmit], split.stepMs[CommitHeldOther], split.gpuWaitMs, ms(Step::HtileStoreBack));
    text += item;
    AgcDriver::ProfilePrint_nid_no_patch("%s", text.c_str());
}

class CommitProfile {
public:
    explicit CommitProfile(bool on) : on(on) {
        if (!on) return;
        start = std::chrono::steady_clock::now();
        lap = start;
    }
    CommitProfile(const CommitProfile&) = delete;
    CommitProfile& operator=(const CommitProfile&) = delete;
    ~CommitProfile() { end(); }
    void Lap(CommitStep step) {
        if (!on) return;
        const auto now = std::chrono::steady_clock::now();
        stepMs[step] += std::chrono::duration<double, std::milli>(now - lap).count();
        lap = now;
    }
    void Locked() {
        if (!on) return;
        Lap(CommitMutexWait);
        lockedAt = lap;
        locked = true;
        static_cast<void>(Graphics::TakeDrawCommitSteps());
        waitedBefore = Graphics::Recorder::ThreadWaitedMs();
    }
    void Recipe(bool hit) {
        if (!on) return;
        ++(hit ? recipeHits : recipeRestarts);
    }

private:
    void end() {
        if (!on || !locked) return;
        const auto now = std::chrono::steady_clock::now();
        stepMs[CommitHeldOther] += std::chrono::duration<double, std::milli>(now - lap).count();
        const auto heldMs = std::chrono::duration<double, std::milli>(now - lockedAt).count();
        Graphics::NoteDrawHold(heldMs * 1000.0);
        const auto waited = std::max(0.0, Graphics::Recorder::ThreadWaitedMs() - waitedBefore);
        const auto graphics = Graphics::TakeDrawCommitSteps();
        auto& split = threadCommitSplit();
        ++split.commits;
        split.recipeHits += recipeHits;
        split.recipeRestarts += recipeRestarts;
        split.heldMs += heldMs;
        split.maxHeldMs = std::max(split.maxHeldMs, heldMs);
        split.outsideMs += std::chrono::duration<double, std::milli>(lockedAt - start).count();
        split.gpuWaitMs += waited;
        for (std::size_t step = 0; step < CommitStepCount; ++step) split.stepMs[step] += stepMs[step];
        for (std::size_t step = 0; step < Graphics::DrawCommitStepCount; ++step) split.graphicsUs[step] += graphics[step];
        if (now - split.lastReport < std::chrono::seconds(10)) return;
        reportCommitSplit(split);
        split = {};
        split.lastReport = now;
    }

    bool on;
    bool locked = false;
    std::uint64_t recipeHits = 0;
    std::uint64_t recipeRestarts = 0;
    double waitedBefore = 0;
    std::chrono::steady_clock::time_point start;
    std::chrono::steady_clock::time_point lap;
    std::chrono::steady_clock::time_point lockedAt;
    std::array<double, CommitStepCount> stepMs{};
};

bool TraceShaderCorrelation() {
    static const bool enabled = std::getenv("APS5_TRACE_SHADER_CORRELATION") != nullptr;
    return enabled && AgcDriver::CaptureTrace::Enabled();
}

std::atomic<std::uint64_t>& NextDrawTraceToken() {
    static std::atomic<std::uint64_t> next{0};
    return next;
}

std::string ExceptionReason(const std::exception_ptr& failure) {
    try {
        if (failure != nullptr) std::rethrow_exception(failure);
    } catch (const std::exception& error) {
        return error.what();
    } catch (...) {
    }
    return "unknown exception";
}

const char* ExceptionType(const std::exception_ptr& failure) {
    try {
        if (failure != nullptr) std::rethrow_exception(failure);
    } catch (const std::exception& error) {
        return typeid(error).name();
    } catch (...) {
    }
    return "unknown";
}

void TraceMaterializationFailure(std::uint64_t token, const Submission& submission, std::size_t packetOffset, const char* phase, std::size_t completedSubdraws, const std::exception_ptr& failure) {
    if (token == 0) return;
    try {
        const auto reason = ExceptionReason(failure);
        AgcDriver::CaptureTrace::Log("draw-materialization-failed token=%llu submission=%llu queue=%x offset=%zu phase=%s exception=%s reason=%.256s completedSubdraws=%zu",
                static_cast<unsigned long long>(token), static_cast<unsigned long long>(submission.serial), submission.queue, packetOffset, phase, ExceptionType(failure), reason.c_str(), completedSubdraws);
    } catch (...) {

    }
}

void TraceSubmissionFailure(std::uint64_t token, const Submission& submission, std::size_t packetOffset, std::size_t completedSubdraws, const std::exception_ptr& failure) {
    if (token == 0) return;
    try {
        const auto reason = ExceptionReason(failure);
        AgcDriver::CaptureTrace::Log("draw-submission-failed token=%llu submission=%llu queue=%x offset=%zu exception=%s reason=%.256s completedSubdraws=%zu",
                static_cast<unsigned long long>(token), static_cast<unsigned long long>(submission.serial), submission.queue, packetOffset, ExceptionType(failure), reason.c_str(), completedSubdraws);
    } catch (...) {

    }
}

void TraceDrawAttemptFailure(std::uint64_t token, const char* phase, const char* outcome, std::uint64_t submission, std::uint32_t queue, std::size_t packetOffset, std::string_view reason, std::string_view exceptionType = "none") {
    if (token == 0) return;
        AgcDriver::CaptureTrace::LogBestEffort("draw-attempt-failed token=%llu phase=%s outcome=%s submission=%llu queue=%x offset=%zu exception=%s reason=%.256s",
            static_cast<unsigned long long>(token), phase, outcome, static_cast<unsigned long long>(submission), queue, packetOffset, exceptionType.data(), reason.data());
}

void TraceDrawAttemptException(std::uint64_t token, const char* phase, std::uint64_t submission, std::uint32_t queue, std::size_t packetOffset, const std::exception_ptr& failure) noexcept {
    try {
        TraceDrawAttemptFailure(token, phase, "exception", submission, queue, packetOffset, ExceptionReason(failure), ExceptionType(failure));
    } catch (...) {

    }
}

const char* DrawVerdictName(DrawVerdict verdict) {
    switch (verdict) {
        case DrawVerdict::Drawn: return "Drawn";
        case DrawVerdict::Nothing: return "Nothing";
        case DrawVerdict::Rejected: return "Rejected";
    }
    return "Unknown";
}

std::string_view TrimmedReason(std::string_view reason) {
    if (reason.size() > 200) reason = reason.substr(0, 200);
    return reason;
    }

}


struct DrawTail {
    using GpuLock = std::unique_lock<std::remove_reference_t<decltype(GuestMemory::GpuMutex())>>;
    bool profile = false;
    std::array<double, DrawDriverPhaseCount> phaseMs{};
    std::uint64_t captures = 0;
    std::chrono::steady_clock::time_point phaseLap{};
    std::chrono::steady_clock::time_point handedAt{};
    DrawPhaseTiming phaseTiming{false, phaseMs, phaseLap};
    Pm4::DrawParameters drawParameters{};
    Pm4::DrawParameters resolvedParameters{};
    std::vector<DrawUserPatch> userPatches;
    bool pipelined = false;
    bool traceIndirect = false;
    std::uint64_t dumpTarget = 0;
    std::uint64_t dumpSlot1 = 0;
    std::shared_ptr<VulkanDevice> localDevice;
    bool registerKey = false;
    std::uint64_t drawKey = 0;
    std::shared_ptr<DrawEntry> entry;
    std::shared_ptr<const DrawDecode> decode;
    std::shared_ptr<const DrawDecode> relocatedDecode;
    std::shared_ptr<DrawEntry> dataEntry;
    std::uint64_t shapeKey = 0;
    bool shapeKeys = false;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> shapeRegisters;
    std::vector<std::uint32_t> recordRegisters;
    std::vector<std::uint64_t> shapeExempt;
    ShaderRecompiler::ShaderPixelStageInfo pixel{};
    std::vector<DrawProgram> writablePrograms;
    const std::vector<DrawProgram>* programs = nullptr;
    std::vector<ShaderRecompiler::MemoryRegion> memory;
    std::vector<ShaderRecompiler::LinkedProgram> linked;
    std::vector<std::optional<ShaderRecompiler::ShaderVertexStageInfo>> vertexInfos;
    std::vector<std::vector<Graphics::DecodeRead>> decodeReads;
    std::unique_ptr<ShaderMemory> shaderMemory;
    std::vector<ShaderRecompiler::RecompileResult> results;
    std::vector<std::shared_ptr<const ShaderRecompiler::RecompileResult>> compiledStages;
    std::vector<Graphics::CompiledShader> stages;
    std::uint32_t pushCursorBytes = 0;
    std::vector<const ShaderRecompiler::RecompileResult*> programResults;
    std::vector<StageCapture> stageCaptures;
    std::vector<std::shared_ptr<DispatchVariant>> matched;
    std::vector<std::vector<ShaderRecompiler::MemoryRegion>> matchedRegions;
    std::vector<std::shared_ptr<DispatchVariant>> fresh;
    std::vector<bool> recompiled;
    DrawDataCandidates dataCandidates;
    std::vector<bool> reused;
    std::vector<StageDataHit> stageData;
    bool drawHit = false;
    bool verifyHit = false;
    bool stageEntries = false;
    bool patchedStages = false;
    const Submission* submission = nullptr;
    std::uint32_t submissionQueue = 0;
    std::uint64_t submissionSerial = 0;
    std::size_t packetOffset = 0;
    std::uint32_t packetOpcode = 0;
    std::uint32_t reg207 = 0;
    bool cullRectListNan = true;
    std::uint64_t epoch = 0;
    Graphics::Recorder::ReadOrder readOrder{};
    std::optional<std::uint64_t> borderColorTable;
    QueueState* queue = nullptr;
    std::span<const std::uint32_t> packet;
    std::string* rejected = nullptr;
    std::uint64_t traceToken = 0;
    VulkanDevice::DrawTraceContext trace{};
    std::string ownRejected;
    GpuLock* gpuLock = nullptr;
    GpuLock ownLock{GuestMemory::GpuMutex(), std::defer_lock};
};

namespace {

void noteFinisherHandOff(bool handed) {
    static std::atomic<std::uint64_t> handedOff{0}, kept{0};
    static std::atomic<std::int64_t> reportedAt{0};
    (handed ? handedOff : kept).fetch_add(1, std::memory_order_relaxed);
    static const bool stats = std::getenv("APS5_PIPELINE_STATS") != nullptr || std::getenv("APS5_PROFILE_DRAW") != nullptr;
    if (!stats) return;
    const auto tenSeconds = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now().time_since_epoch()).count() / 10;
    if (reportedAt.exchange(tenSeconds, std::memory_order_relaxed) == tenSeconds) return;
    AgcDriver::ProfilePrint_nid_no_patch("[finisher] draws (10 s): %llu handed to the draw finisher, %llu finished on the worker%s\n", static_cast<unsigned long long>(handedOff.exchange(0)), static_cast<unsigned long long>(kept.exchange(0)), DrawFinisher::DrainText().c_str());
}

}

namespace {

bool DrawKeptBytesSettle() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_DRAW_KEPT_BYTES_SETTLE");
        return text != nullptr && text[0] != '\0' && text[0] != '0';
    }();
    return enabled;
}

struct RelocationStageRecord {
    const void* snapshot = nullptr;
    std::vector<std::uint32_t> userData;
    std::uint64_t relocatable = 0;
    std::uint64_t values = 0;
    std::array<std::uint64_t, 64> contents{};
};

struct RelocationCheckState {
    std::mutex mutex;
    std::unordered_map<std::uint64_t, std::vector<RelocationStageRecord>> shapes;
    std::uint64_t compared = 0, wouldHit = 0, contentsDiffer = 0, unclassified = 0, unchanged = 0, layoutChanged = 0;
    std::uint64_t relocatedWords = 0, patchedValues = 0, differingWords = 0, unclassifiedWords = 0;
    std::chrono::steady_clock::time_point lastReport = std::chrono::steady_clock::now();
};

RelocationCheckState& relocationCheckState() {
    static auto* state = new RelocationCheckState();
    return *state;
}

RelocationStageRecord relocationRecord(const DrawProgram& program, const DispatchVariant& variant) {
    RelocationStageRecord record;
    record.snapshot = program.snapshot.get();
    record.userData = program.userData;
    record.relocatable = variant.relocatableWords;
    record.values = variant.valueWords;
    std::array<std::uint64_t, 64> hashes;
    hashes.fill(0x9e3779b97f4a7c15ull);
    const bool based = variant.runBases.size() == variant.runs.size();
    std::size_t position = 0;
    for (std::size_t run = 0; run < variant.runs.size(); ++run) {
        const auto [begin, end] = variant.runs[run];
        const auto count = static_cast<std::size_t>((end - begin) / sizeof(std::uint32_t));
        const auto origin = based ? variant.runBases[run] : std::int8_t{-1};
        if (origin >= 0 && origin < 64 && static_cast<std::size_t>(origin) < program.userData.size()) {
            auto& hash = hashes[static_cast<std::size_t>(origin)];
            const auto mix = [&hash](std::uint64_t value) { hash = (hash ^ value) * 0x100000001b3ull; };
            mix(static_cast<std::uint32_t>(begin) - (program.userData[static_cast<std::size_t>(origin)] & ~std::uint32_t{3}));
            mix(count);
            for (std::size_t word = 0; word < count && position + word < variant.words.size(); ++word) mix(variant.words[position + word]);
        }
        position += count;
    }
    record.contents = hashes;
    return record;
}

void noteRelocationCheck(std::uint64_t shape, std::vector<RelocationStageRecord> records) {
    auto& state = relocationCheckState();
    std::lock_guard lock(state.mutex);
    if (state.shapes.size() >= 65536 && !state.shapes.contains(shape)) state.shapes.clear();
    auto& previous = state.shapes[shape];
    if (!previous.empty()) {
        bool layout = previous.size() != records.size();
        for (std::size_t i = 0; !layout && i < records.size(); ++i) layout = previous[i].snapshot != records[i].snapshot || previous[i].userData.size() != records[i].userData.size();
        if (layout) {
            ++state.layoutChanged;
        } else {
            bool changed = false, differ = false, missing = false;
            for (std::size_t i = 0; i < records.size(); ++i) {
                const auto& was = previous[i];
                const auto& now = records[i];
                for (std::size_t word = 0; word < now.userData.size(); ++word) {
                    if (now.userData[word] == was.userData[word]) continue;
                    changed = true;
                    const auto bit = word < 64 ? std::uint64_t{1} << word : 0;
                    if (bit != 0 && (now.relocatable & was.relocatable & bit) != 0) {
                        if (now.contents[word] == was.contents[word]) ++state.relocatedWords;
                        else {
                            ++state.differingWords;
                            differ = true;
                        }
                    } else if (bit != 0 && (now.values & was.values & bit) != 0) {
                        ++state.patchedValues;
                    } else {
                        ++state.unclassifiedWords;
                        missing = true;
                    }
                }
            }
            if (!changed) ++state.unchanged;
            else {
                ++state.compared;
                if (missing) ++state.unclassified;
                else if (differ) ++state.contentsDiffer;
                else ++state.wouldHit;
            }
        }
    }
    previous = std::move(records);
    const auto now = std::chrono::steady_clock::now();
    if (now - state.lastReport < std::chrono::seconds(10)) return;
    state.lastReport = now;
    const auto count = [](std::uint64_t value) { return static_cast<unsigned long long>(value); };
    AgcDriver::ProfilePrint_nid_no_patch("[draw-relocation] (cumulative) captured draws of a shape seen before, against its previous capture: %llu with changed user words: %llu would hit under relocation (every changed word a relocatable base whose walked contents are equal, or a patchable read-only buffer value), %llu differ in walked contents, %llu change a word with no relocatable classification; %llu with no user word changed, %llu with other programs or user word counts; changed words: %llu relocated with equal contents, %llu patchable values, %llu relocated with differing contents, %llu unclassified\n", count(state.compared), count(state.wouldHit), count(state.contentsDiffer), count(state.unclassified), count(state.unchanged), count(state.layoutChanged), count(state.relocatedWords), count(state.patchedValues), count(state.differingWords), count(state.unclassifiedWords));
}

enum class PinReason : std::uint8_t { Base, Value, Fetch, Tail, NotForwarded, Untracked, All, Unknown, Count };
constexpr std::array<const char*, static_cast<std::size_t>(PinReason::Count)> PinReasonNames{"walked as base", "walked as value", "fetch register", "tail register", "not forwarded as push data", "hidden or untracked word", "whole program pinned", "unrecorded"};

bool shapePinsProfiled() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_PROFILE_SHAPE_PINS");
        return text != nullptr && text[0] != '\0' && text[0] != '0';
    }();
    return enabled;
}

struct ShapePinState {
    std::mutex mutex;
    std::unordered_map<std::uint64_t, std::uint8_t> reasons;
    std::unordered_map<std::uint64_t, std::vector<std::pair<std::uint32_t, std::uint32_t>>> last;
    std::array<std::uint64_t, static_cast<std::size_t>(PinReason::Count)> changed{};
    std::array<std::uint64_t, static_cast<std::size_t>(PinReason::Count)> soleReason{};
    std::uint64_t misses = 0, noPrevious = 0, noneChanged = 0, mixed = 0;
    std::chrono::steady_clock::time_point lastReport = std::chrono::steady_clock::now();
};

ShapePinState& shapePinState() {
    static auto* state = new ShapePinState();
    return *state;
}

std::uint64_t shapePinKey(std::uint64_t shape, std::uint32_t offset) {
    return shape * 0x9e3779b97f4a7c15ull ^ offset;
}

void noteShapePinReasons(std::uint64_t shape, const DrawProgram& program, std::uint64_t used, std::uint64_t asBase, std::uint64_t asValue, const ShaderRecompiler::RecompileResult& compiled, const ShaderRecompiler::ShaderVertexStageInfo* vertexInfo, std::uint64_t pinned) {
    std::array<std::uint8_t, 64> reasons{};
    reasons.fill(static_cast<std::uint8_t>(PinReason::Unknown));
    const auto all = pinned == ~std::uint64_t{0};
    const auto set = [&](std::uint32_t word, PinReason reason) {
        if (word < 64u && reasons[word] == static_cast<std::uint8_t>(PinReason::Unknown)) reasons[word] = static_cast<std::uint8_t>(reason);
    };
    for (std::uint32_t word = 0; word < 64u; ++word) {
        const auto bit = std::uint64_t{1} << word;
        if (all) set(word, PinReason::All);
        else if ((used & asBase & bit) != 0) set(word, PinReason::Base);
        else if ((used & asValue & bit) != 0) set(word, PinReason::Value);
    }
    if (vertexInfo != nullptr) {
        for (const auto reg : {static_cast<std::uint32_t>(vertexInfo->fetchAttribReg), static_cast<std::uint32_t>(vertexInfo->fetchBufferReg)}) {
            set(reg, PinReason::Fetch);
            set(reg + 1u, PinReason::Fetch);
        }
    }
    if (program.snapshot != nullptr && program.snapshot->userDataTailRegister && *program.snapshot->userDataTailRegister >= program.firstUserSgpr) {
        const auto reg = *program.snapshot->userDataTailRegister - program.firstUserSgpr;
        set(reg, PinReason::Tail);
        set(reg + 1u, PinReason::Tail);
    }
    const auto& forwarded = compiled.shaderDataUserWords;
    for (std::uint32_t word = 0; word < 64u; ++word) {
        if ((used >> word & 1u) == 0) continue;
        if (word >= ShaderRecompiler::SrtUserDataUse::TrackedWords || word < program.hiddenUserWords) set(word, PinReason::Untracked);
        else if (std::find(forwarded.begin(), forwarded.end(), word) == forwarded.end()) set(word, PinReason::NotForwarded);
    }
    std::vector<std::uint32_t> registers;
    auto& state = shapePinState();
    std::lock_guard lock(state.mutex);
    for (std::uint32_t word = 0; word < 64u && word < program.userData.size(); ++word) {
        if (!all && (pinned >> word & 1u) == 0) continue;
        registers.clear();
        AppendPinnedRegisters(program, all ? ~std::uint64_t{0} : std::uint64_t{1} << word, registers);
        if (all) {
            for (const auto reg : registers) state.reasons[shapePinKey(shape, reg)] = static_cast<std::uint8_t>(PinReason::All);
            break;
        }
        for (const auto reg : registers) state.reasons[shapePinKey(shape, reg)] = reasons[word];
    }
}

void noteShapePinMiss(std::uint64_t shape, const std::vector<std::pair<std::uint32_t, std::uint32_t>>& registers, bool otherKey) {
    auto& state = shapePinState();
    std::lock_guard lock(state.mutex);
    auto& last = state.last[shape];
    if (otherKey) {
        ++state.misses;
        if (last.empty()) {
            ++state.noPrevious;
        } else {
            std::array<bool, static_cast<std::size_t>(PinReason::Count)> seen{};
            std::size_t kinds = 0;
            std::size_t before = 0;
            for (const auto& [offset, value] : registers) {
                while (before < last.size() && last[before].first < offset) ++before;
                if (before < last.size() && last[before].first == offset && last[before].second == value) continue;
                const auto found = state.reasons.find(shapePinKey(shape, offset));
                if (found == state.reasons.end()) continue;
                const auto reason = static_cast<std::size_t>(found->second);
                ++state.changed[reason];
                if (!seen[reason]) {
                    seen[reason] = true;
                    ++kinds;
                }
            }
            if (kinds == 0) ++state.noneChanged;
            else if (kinds > 1) ++state.mixed;
            else {
                for (std::size_t reason = 0; reason < seen.size(); ++reason) {
                    if (seen[reason]) ++state.soleReason[reason];
                }
            }
        }
    }
    last = registers;
    std::sort(last.begin(), last.end());
    const auto now = std::chrono::steady_clock::now();
    if (now - state.lastReport < std::chrono::seconds(10)) return;
    state.lastReport = now;
    std::string text;
    for (std::size_t reason = 0; reason < state.changed.size(); ++reason) {
        char item[128];
        std::snprintf(item, sizeof(item), "%s %s %llu (sole reason of %llu misses)", reason == 0 ? "" : ";", PinReasonNames[reason], static_cast<unsigned long long>(state.changed[reason]), static_cast<unsigned long long>(state.soleReason[reason]));
        text += item;
    }
    AgcDriver::ProfilePrint_nid_no_patch("[shape-pins] draws (cumulative): %llu misses on a shape seen under another key, %llu with no earlier registers, %llu with no pinned register changed, %llu with several reasons; changed pinned registers by reason:%s\n", static_cast<unsigned long long>(state.misses), static_cast<unsigned long long>(state.noPrevious), static_cast<unsigned long long>(state.noneChanged), static_cast<unsigned long long>(state.mixed), text.c_str());
}

}

namespace {

enum class HeldReason : std::size_t { Known, NoDecode, Size, NullVertex, NullFragment, NullOther, Bda, Buffer, Storage, Count };
std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(HeldReason::Count)> heldReasons{};

void noteHeld(HeldReason reason) {
    heldReasons[static_cast<std::size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
    static const bool profile = std::getenv("APS5_PIPELINE_STATS") != nullptr || std::getenv("APS5_PROFILE_DRAW") != nullptr;
    if (!profile) return;
    static std::atomic<std::uint64_t> total{0};
    const auto count = ++total;
    if (count % 262144u != 0u && (count > 262144u || (count & (count - 1u)) != 0u)) return;
    constexpr std::array<const char*, static_cast<std::size_t>(HeldReason::Count)> names{"targets only", "no decode", "stage count", "no variant (vertex)", "no variant (fragment)", "no variant (other)", "BDA stores", "written buffer", "storage image"};
    std::string text;
    for (std::size_t i = 0; i < names.size(); ++i) {
        char item[64];
        std::snprintf(item, sizeof(item), "%s %s %llu", i == 0 ? "" : ",", names[i], static_cast<unsigned long long>(count >= 262144u ? heldReasons[i].exchange(0) : heldReasons[i].load()));
        text += item;
    }
    AgcDriver::ProfilePrint_nid_no_patch("[finisher-held] held draws' writes:%s\n", text.c_str());
}

std::optional<HeldReason> writesBeyondTargets(const ShaderRecompiler::RecompileResult& compiled) {
    using Role = ShaderRecompiler::DescriptorRole;
    for (const auto& binding : compiled.bindings) {
        if (binding.role == Role::BdaPagetable && Graphics::ShaderStoresThroughAddresses(compiled.spirv)) return HeldReason::Bda;
        if (binding.role == Role::GuestBuffers) {
            for (std::uint32_t element = 0; element < binding.count; ++element) {
                if (element >= binding.bufferWritten.size() || binding.bufferWritten[element]) return HeldReason::Buffer;
            }
        }
        if (StoresToImages(binding)) return HeldReason::Storage;
    }
    return std::nullopt;
}

bool DrawTableSnapshotEnabled() {
    return Graphics::RuntimeSwitches::Set(Graphics::RuntimeSwitch::TableSnapshot);
}

void KeepUserDataTables(ShaderMemory& memory, const std::vector<DrawProgram>& programs) {
    for (const auto& program : programs) {
        const std::span<const std::uint32_t> userData = program.userData;
        for (std::size_t index = 0; index + 1u < userData.size(); ++index) {
            if (userData[index + 1u] > 0xffffu) continue;
            const auto address = static_cast<std::uint64_t>(userData[index]) | (static_cast<std::uint64_t>(userData[index + 1u]) << 32u);
            if (address != 0) static_cast<void>(memory.KeepTable(address));
        }
    }
}

DrawFinisher::Pending heldWrites(const DrawTail& tail) {
    DrawFinisher::Pending held;
    held.key = tail.drawKey;
    held.shape = tail.shapeKey;
    if (tail.decode == nullptr) {
        noteHeld(HeldReason::NoDecode);
        return held;
    }
    if (tail.matched.size() != tail.programs->size()) {
        noteHeld(HeldReason::Size);
        return held;
    }
    const auto& roles = tail.decode->roles;
    for (std::size_t i = 0; i < tail.matched.size(); ++i) {
        if (i < roles.size() && roles[i] == ShaderRecompiler::ProgramRole::GeometryBack) continue;
        const auto& variant = tail.matched[i];
        if (variant == nullptr || variant->compiled == nullptr) {
            const bool candidates = !tail.drawHit && i < tail.dataCandidates.size() && !tail.dataCandidates[i].empty();
            const auto& program = (*tail.programs)[i];
            if (!candidates && program.snapshot != nullptr && !ProgramWritesMemory(*program.snapshot, program.codeOffset) && (program.tailContinuation == nullptr || !ProgramWritesMemory(*program.tailContinuation, 0))) continue;
            if (!candidates) {
                const auto stage = (*tail.programs)[i].binary.stage;
                noteHeld(stage == ShaderRecompiler::ShaderStage::Fragment ? HeldReason::NullFragment : stage == ShaderRecompiler::ShaderStage::Vertex ? HeldReason::NullVertex : HeldReason::NullOther);
                return held;
            }
            for (const auto& [candidate, regions] : tail.dataCandidates[i]) {
                if (candidate == nullptr || candidate->compiled == nullptr) {
                    noteHeld(HeldReason::NullOther);
                    return held;
                }
                if (const auto reason = writesBeyondTargets(*candidate->compiled)) {
                    noteHeld(*reason);
                    return held;
                }
            }
            continue;
        }
        if (const auto reason = writesBeyondTargets(*variant->compiled)) {
            noteHeld(*reason);
            return held;
        }
        if (i < tail.stageData.size() && tail.stageData[i].compiled != nullptr) {
            if (const auto reason = writesBeyondTargets(*tail.stageData[i].compiled)) {
                noteHeld(*reason);
                return held;
            }
        }
    }
    noteHeld(HeldReason::Known);
    held.writes = DrawWriteRanges(tail.decode->state, {}, ExactDrawWrites());
    held.unknown = false;
    return held;
}

bool EmptyIndirectSkip() {
    static const bool enabled = std::getenv("APS5_NO_EMPTY_INDIRECT_SKIP") == nullptr;
    return enabled;
}

void FinishLeaseWritesBeforeRead() {
    if (!Graphics::LeaseWritesMayBePending()) return;
    GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Indirect);
    std::lock_guard gpuLock(GuestMemory::GpuMutex());
    Graphics::FinishLeaseWrites();
}

bool LateIndirectDrain() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_LATE_INDIRECT_DRAIN");
        return text != nullptr && *text != '\0' && *text != '0';
    }();
    return enabled;
}

bool PipelinedIndirect() {
    static const bool enabled = std::getenv("APS5_NO_PIPELINED_INDIRECT") == nullptr;
    return enabled;
}

bool ArgumentsQueued(const Pm4::DrawParameters::IndirectDraw& indirect) {
    auto& pipeline = DrawPipeline::Queue0();
    if (!pipeline.Busy()) return false;
    const auto bytes = static_cast<std::size_t>(std::max<std::uint64_t>(indirect.RangeBytes(), indirect.recordBytes));
    return pipeline.Overlaps(indirect.arguments, bytes) || (indirect.countIndirect && pipeline.Overlaps(indirect.countAddress, 4));
}

void DrainQueuedArgumentsBeforeRead(bool pipelined, const Pm4::DrawParameters::IndirectDraw& indirect) {
    if (!pipelined || !LateIndirectDrain() || !ArgumentsQueued(indirect)) return;
    DrawPipeline::Queue0().Drain(DrawPipeline::DrainReason::Indirect, 0x100, "arguments_read");
}

struct CpuIndirectProgramsStorage {};

std::unordered_map<std::uint64_t, bool>& CpuIndirectPrograms() {
    return HostThreadLocal<std::unordered_map<std::uint64_t, bool>, CpuIndirectProgramsStorage>();
}

}

DrawVerdict Driver::draw(QueueState& queue, std::span<const std::uint32_t> packet, const Submission& submission, std::size_t packetOffset, std::string& rejected) {
    PerformanceTimer timing("Driver.Draw");
    Graphics::Recorder::DeferredWaitAt("draw-start");
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    auto tailHolder = std::make_shared<DrawTail>();
    auto& tail = *tailHolder;
    tail.borderColorTable = Graphics::BorderColorTableBase(queue.context, Graphics::GraphicsBorderColorBase);
    auto& phaseMs = tail.phaseMs;
    auto& captures = tail.captures;
    auto& phaseLap = tail.phaseLap;
    phaseLap = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    tail.profile = profile;
    tail.phaseTiming.profile = profile;
    auto& phaseTiming = tail.phaseTiming;
    if (profile && packetStartedAt() != std::chrono::steady_clock::time_point{}) phaseMs[DrawRowPrologue] = std::chrono::duration<double, std::milli>(phaseLap - packetStartedAt()).count();

    const auto drawn = [&] {
        phaseTiming.Phase(DrawRowVectors);
        if (!profile) return DrawVerdict::Drawn;
        auto& pending = pendingDrawPhases();
        pending.phases = true;
        pending.captures = captures;
        pending.ms = phaseMs;
        pending.tailAt = phaseLap;
        return DrawVerdict::Drawn;
    };
    const std::uint64_t traceToken = TraceShaderCorrelation() ? NextDrawTraceToken().fetch_add(1, std::memory_order_relaxed) + 1 : 0;
    if (traceToken != 0) {
        AgcDriver::CaptureTrace::LogBestEffort("draw-attempt token=%llu submission=%llu queue=%x offset=%zu",
                static_cast<unsigned long long>(traceToken), static_cast<unsigned long long>(submission.serial), submission.queue, packetOffset);
    }
    auto& drawParameters = tail.drawParameters;
    try {
        drawParameters = Pm4::ResolveDraw(packet, queue);
        tail.resolvedParameters = drawParameters;
    } catch (...) {
        TraceDrawAttemptException(traceToken, "resolve-draw", submission.serial, submission.queue, packetOffset, std::current_exception());
        throw;
    }
    tail.pipelined = DrawPipeline::Active();
    const bool pipelined = tail.pipelined;
    if (pipelined && drawParameters.indirect && !(PipelinedIndirect() && LateIndirectDrain())) {
        const bool overlaps = ArgumentsQueued(*drawParameters.indirect);
        if (!PipelinedIndirect() || overlaps) DrawPipeline::Queue0().Drain(DrawPipeline::DrainReason::Indirect, 0x100, overlaps ? "arguments_queued" : "unpipelined");
    }
    auto& traceIndirect = tail.traceIndirect;
    if (const auto verdict = precheckDraw(queue, submission, packetOffset, packet, drawParameters, rejected, traceIndirect)) {
        TraceDrawAttemptFailure(traceToken, "precheck", "rejected", submission.serial, submission.queue, packetOffset, rejected);
        return *verdict;
    }
    phaseTiming.Phase(DrawRowPrecheck);
    using Stage = ShaderRecompiler::ShaderStage;
    using Role = ShaderRecompiler::ProgramRole;

    static const bool dumpGraphics = std::getenv("APS5_DUMP_GRAPHICS_SHADERS") != nullptr;
    static const std::uint64_t dumpTarget = [] { const char* text = std::getenv("APS5_DUMP_DRAW_SHADERS"); return text ? std::strtoull(text, nullptr, 16) : 0ull; }();

    static const std::uint64_t dumpSlot1 = [] { const char* text = std::getenv("APS5_DUMP_DRAW_SLOT1"); return text ? std::strtoull(text, nullptr, 16) : 0ull; }();

    static const bool lockedPrepare = std::getenv("APS5_LOCKED_DRAW_PREPARE") != nullptr;
    std::unique_lock gpuLock(GuestMemory::GpuMutex(), std::defer_lock);
    auto& localDevice = tail.localDevice;
    if (lockedPrepare) {

        GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Draw);
        gpuLock.lock();
        timing.Mark("gpu_mutex_wait");
        phaseTiming.Phase(DrawRowLockWait);
        if (device == nullptr) device = std::make_shared<VulkanDevice>();
        localDevice = device;

        recordLabelsForPacket(localDevice.get(), submission.queue);
        phaseTiming.Phase(DrawRowLabels);
    } else if ((localDevice = device.Load()) == nullptr) {
        GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Draw);
        std::lock_guard createLock(GuestMemory::GpuMutex());
        if (device == nullptr) device = std::make_shared<VulkanDevice>();
        localDevice = device;
    }
    timing.Mark("device_setup");
    phaseTiming.Phase(DrawRowVectors);

    const bool useDrawEntries = drawEntries() && !ShaderRecompiler::DebugProbeActive() && !dumpGraphics && dumpTarget == 0 && dumpSlot1 == 0 && drawEntriesThisDraw();
    tail.registerKey = useDrawEntries && registerKeyEnabled();
    const bool registerKey = tail.registerKey;
    auto& drawKey = tail.drawKey;
    std::array<std::uint64_t, 5> drawKeyComponents{};
    auto& entry = tail.entry;
    auto& decode = tail.decode;
    auto& dataEntry = tail.dataEntry;
    auto& shapeKey = tail.shapeKey;
    std::uint64_t drawIdentity = 0, drawAlias = 0;
    auto& userPatches = tail.userPatches;
    tail.shapeKeys = registerKey && DrawShapeKeys();
    const bool shapeKeys = tail.shapeKeys;
    if (shapeKeys) {
        SnapshotDrawUserRegisters(queue, tail.shapeRegisters);
        tail.recordRegisters.clear();
        if (drawParameters.indirect) {
            const auto& indirect = *drawParameters.indirect;
            tail.recordRegisters.push_back(indirect.baseVertexLocation);
            tail.recordRegisters.push_back(indirect.startInstanceLocation);
            if (indirect.drawIndexEnabled) tail.recordRegisters.push_back(indirect.drawIndexLocation);
        }
    }
    if (registerKey) {
        const LabProfile::ScopedElapsed keyBlockTimer(LabProfile::DrawKeyBlockNs);
        const auto keyStart = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        std::shared_ptr<const DrawRelocation> relocation;
        bool aliasFirst = false;
        if (drawRelocationEnabled() && !shapeKeys) {
            const LabProfile::ScopedElapsed relocationTimer(LabProfile::DrawKeyRelocationNs);
            if (DrawFinisher::Busy() && drawRelocationPending.key != 0) DrawFinisher::Get().Drain();
            drawIdentity = drawIdentityKey(queue, *submission.shaders);
            std::lock_guard cacheLock(drawCacheMutex);
            learnPendingRelocation();
            const auto known = drawRelocations.find(drawIdentity);
            if (known != drawRelocations.end()) {
                auto& trial = drawRelocationTrials[drawIdentity];
                if (trial.idle != 0) --trial.idle;
                else relocation = known->second;
                aliasFirst = relocation != nullptr && trial.productive;
            }
        }
        {
            const LabProfile::ScopedElapsed buildTimer(LabProfile::DrawKeyBuildNs);
            drawKey = drawRegisterKey(queue, *submission.shaders, localDevice->Serial(), &shapeKey, traceDrawCache() ? &drawKeyComponents : nullptr, aliasFirst ? relocation.get() : nullptr, aliasFirst ? &drawAlias : nullptr);
            if (shapeKeys) drawKey = DrawShapeKey(shapeKey, drawParameters.indirect.has_value(), tail.shapeRegisters, tail.recordRegisters);
        }
        DrawPipeline::NoteDrawKey(drawKey, shapeKey);
        if (DrawFinisher::Busy()) {
            const LabProfile::ScopedElapsed finisherTimer(LabProfile::DrawKeyFinisherNs);
            LabProfile::Add(LabProfile::DrawKeyFinisherDrains, 1);
            bool shapeMatters = false;
            if (DrawFinisher::Overlap() && drawDataHits()) {
                std::lock_guard peekLock(drawCacheMutex);
                const auto shape = drawShapes.find(shapeKey);
                shapeMatters = !drawCache.contains(drawKey) && (shape == drawShapes.end() || !drawCache.contains(shape->second));
            }
            const bool drain = !DrawFinisher::Overlap() || DrawFinisher::Get().PendingKey(drawKey, shapeMatters ? shapeKey : 0);
            if (drain) DrawFinisher::Get().Drain();
            if (DrawFinisher::Overlap()) DrawFinisher::NoteDrain(DrawFinisher::DrainSite::Lookup, drain);
        }
        std::unique_lock cacheLock(drawCacheMutex);
        ++drawEntryCounters.lookups;
        LabProfile::Add(LabProfile::DrawCacheLookups, 1);
        if (DrawInsertGuardEnabled()) GlobalDrawInsertGuard().NoteLookup();
        ++drawEntryCounters.registerKeyLookups;
        if (profile) drawEntryCounters.keyUs += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - keyStart).count();
        const auto found = drawCache.find(drawKey);
        NoteDrawKeyLookup(drawKey, shapeKey, found != drawCache.end());
        const bool shapeCounted = shapeKeys && ShapeKeys();
        if (shapeCounted) ShapeKeyCounters(ShapeKeyKind::Draw).lookups.fetch_add(1, std::memory_order_relaxed);
        const bool shapeOtherKey = shapeCounted && ShapeSeenWithOtherKey(shapeKey, drawKey);
        if (found != drawCache.end()) {
            entry = found->second;
            decode = entry->decode;
            if (shapeKeys) ++drawEntryCounters.shapeEntries;
        } else {
            if (shapeCounted) NoteShapeMiss(ShapeKeyKind::Draw, shapeOtherKey ? ShapeKeyMiss::SpecializationWord : ShapeKeyMiss::NewShape);
            if (shapeKeys && shapePinsProfiled()) noteShapePinMiss(shapeKey, tail.shapeRegisters, shapeOtherKey);
            ++drawEntryCounters.absent;
            LabProfile::Add(LabProfile::DrawCacheAbsent, 1);
            if (relocation != nullptr && !aliasFirst) {
                cacheLock.unlock();
                drawRegisterKey(queue, *submission.shaders, localDevice->Serial(), nullptr, nullptr, relocation.get(), &drawAlias);
                cacheLock.lock();
            }
            if (drawIdentity != 0) drawRelocationPending = {drawKey, drawAlias, drawIdentity};
            if (drawAlias != 0) relocateDrawEntry(queue, drawAlias, entry, decode, userPatches);
            if (relocation != nullptr) {
                auto& trial = drawRelocationTrials[drawIdentity];
                ++trial.lookups;
                if (trial.lookups >= DrawRelocationTrial::Window) {
                    trial.productive = trial.hits * DrawRelocationTrial::MinimumHitShare >= trial.lookups;
                    if (!trial.productive) trial.idle = DrawRelocationTrial::IdleDraws;
                    trial.lookups = trial.hits = 0;
                }
            }
            if (traceDrawCache()) {
                auto& counters = drawEntryCounters;
                if (traceKeysEvicted.contains(drawKey)) ++counters.absentEvicted;
                else if (traceKeysSeen.contains(drawKey)) ++counters.absentNeverInserted;
                else if (traceShapes.contains(shapeKey)) ++counters.absentUserWords;
                else ++counters.absentNewRegisters;
            }
            if (decode == nullptr && drawDataHits() && !drawParameters.indirect && !shapeKeys) {
                if (const auto shape = drawShapes.find(shapeKey); shape != drawShapes.end()) {
                    const auto kept = drawCache.find(shape->second);
                    if (kept != drawCache.end() && kept->second->decode != nullptr && kept->second->shape == shapeKey) dataEntry = kept->second;
                }
                if (dataEntry != nullptr) {
                    ++drawEntryCounters.dataHits;
                    drawCacheUseful().fetch_add(1, std::memory_order_relaxed);                    drawRelocationPending.donor = dataEntry;
                }
            }
        }
        if (traceDrawCache()) traceDrawKeyLookup(drawKeyComponents, found == drawCache.end());
        if (traceDrawCache()) {
            traceInsert(traceKeysSeen, drawKey);
            traceInsert(traceShapes, shapeKey);
        }
        maybeReportDrawCache(profile);
    }
    if (decode != nullptr && !DecodeProgramsCurrent(*decode, *submission.shaders)) {
        userPatches.clear();
        std::lock_guard cacheLock(drawCacheMutex);
        eraseDrawEntry(drawKey, entry);
        ++drawEntryCounters.absent;
        if (tail.shapeKeys && ShapeKeys()) NoteShapeMiss(ShapeKeyKind::Draw, ShapeKeyMiss::NewShape);
        entry = nullptr;
        decode = nullptr;
    }
    if (dataEntry != nullptr && !DecodeProgramsCurrent(*dataEntry->decode, *submission.shaders)) dataEntry = nullptr;
    phaseTiming.Phase(DrawRowKeyLookupValidate);

    const bool shapeRefresh = shapeKeys && entry != nullptr && decode != nullptr;
    if (dataEntry != nullptr || shapeRefresh) {
        auto refreshed = std::make_shared<DrawDecode>(dataEntry != nullptr ? *dataEntry->decode : *decode);
        for (auto& program : refreshed->programs) {
            ReadUserWords(queue, program, false);
            if (program.merged) InitializeMerged(queue, program, program.mergedPointer, program.mergedPointerRequired, false);
        }
        static std::atomic<std::uint64_t> shapeDecodes{0};
        const bool verifyShape = shapeRefresh && DrawHitVerifyDue(shapeDecodes);
        if (verifyDrawDataHits() || verifyShape) {
            const auto full = decodeDraw(queue, submission, localDevice->graphicsContext());
            if (!sameDecode(*refreshed, *full)) {
                std::size_t differing = 0;
                while (differing < full->programs.size() && differing < refreshed->programs.size() && full->programs[differing].userData == refreshed->programs[differing].userData) ++differing;
                char message[384];
                std::snprintf(message, sizeof(message), "%s: a data-only hit's decode differs from the full decode (key 0x%llx, shape 0x%llx, %zu / %zu programs, first with differing user words %zu, path %u / %u, target 0x%llx / 0x%llx)", verifyShape && !verifyDrawDataHits() ? "APS5_VERIFY_DRAW_HITS" : "APS5_VERIFY_DRAW_DATA_HITS", static_cast<unsigned long long>(drawKey), static_cast<unsigned long long>(shapeKey), refreshed->programs.size(), full->programs.size(), differing, static_cast<unsigned>(refreshed->state.stages.path), static_cast<unsigned>(full->state.stages.path), static_cast<unsigned long long>(refreshed->state.color.address), static_cast<unsigned long long>(full->state.color.address));
                throw std::runtime_error(message);
            }
        }
        decode = std::move(refreshed);
    }
    if (decode != nullptr && !userPatches.empty() && verifyDrawRecipe()) {
        auto patched = std::make_shared<DrawDecode>(*decode);
        for (const auto& patch : userPatches) patched->programs.at(patch.program).userData.at(patch.index) = patch.value;
        decode = std::move(patched);
    }
    try {
        resolveDrawDecode(queue, submission, localDevice->graphicsContext(), decode, registerKey, drawKey, profile);
    } catch (...) {
        TraceDrawAttemptFailure(traceToken, "decode", "exception", submission.serial, submission.queue, packetOffset, ExceptionReason(std::current_exception()));
        throw;
    }
    const auto& graphics = decode->state;
    auto& pixel = tail.pixel;
    pixel = decode->pixel;
    const bool writesPrograms = graphics.stages.mesh || drawParameters.indirect || !userPatches.empty();
    auto& writablePrograms = tail.writablePrograms;
    if (writesPrograms) writablePrograms = decode->programs;
    for (const auto& patch : userPatches) writablePrograms[patch.program].userData[patch.index] = patch.value;
    tail.programs = writesPrograms ? &writablePrograms : &decode->programs;
    const auto& programs = *tail.programs;
    if (std::any_of(programs.begin(), programs.end(), [](const DrawProgram& program) { return SkippedShader(program.binary.codeAddress); })) return drawn();
    const bool emptyIndirectSkip = EmptyIndirectSkip();
    auto& cpuIndirectPrograms = CpuIndirectPrograms();
    const auto recordDraws = [&](const Pm4::DrawArguments& arguments) { return arguments.count != 0 && arguments.instances != 0 && (!drawParameters.indexed || !drawParameters.indirect->indexLimitKnown || arguments.firstVertexOrIndex < drawParameters.indexCount); };
    if (emptyIndirectSkip && drawParameters.indirect && !programs.empty()) {
        const auto known = cpuIndirectPrograms.find(programs.front().binary.codeAddress);
        if (known != cpuIndirectPrograms.end() && known->second) {
            const auto& indirect = *drawParameters.indirect;
            DrainQueuedArgumentsBeforeRead(pipelined, indirect);
            recordQueuedLabelsBeforeRead(submission.queue);
            const auto readStart = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            FinishLeaseWritesBeforeRead();
            const auto count = std::min(indirect.countIndirect ? Pm4::ReadDrawCount(indirect) : indirect.count, indirect.count);
            bool any = false;
            for (std::uint32_t record = 0; record < count && !any; ++record) any = recordDraws(Pm4::ReadDrawArguments(indirect, record));
            if (!any) {
                if (profile) Graphics::CountEmptyIndirectDraw(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - readStart).count());
                timing.Mark("empty_indirect_skipped");
                return drawn();
            }
        }
    }
    const auto setMeshIndexBuffer = [&](const Pm4::DrawParameters& parameters) {
        if (!graphics.stages.mesh) return;
        auto& words = writablePrograms.front().userData;
        require(programs.front().firstUserSgpr == 0 && words.size() >= ShaderRecompiler::MeshIndexBufferUserWord + 4, "mesh program lacks the hidden user words");
        const auto descriptor = Graphics::MeshIndexBufferDescriptor(parameters);
        std::copy(descriptor.begin(), descriptor.end(), words.begin() + ShaderRecompiler::MeshIndexBufferUserWord);
    };
    if (!drawParameters.indirect) setMeshIndexBuffer(drawParameters);
    else if (graphics.stages.mesh) setMeshIndexBuffer(Pm4::DrawParameters{drawParameters.indexAddress, std::max(drawParameters.indexCount, 1u), drawParameters.indexSize, 1, 0, drawParameters.indexed});
    const std::vector<Role>& roles = decode->roles;
    static const bool tracePrograms = std::getenv("APS5_TRACE_DRAW_PROGRAMS") != nullptr;
    if (tracePrograms) {
        std::vector<DrawProgramTraceEntry> identities;
        identities.reserve(programs.size());
        for (std::size_t i = 0; i < programs.size(); ++i) {
            identities.push_back({programs[i].binary.stage, roles[i], programs[i].snapshot->codeAddress, programs[i].binary.codeAddress});
        }
        const auto line = FormatDrawProgramTrace(submission.serial, submission.queue, identities);
        std::fprintf(stderr, "%s\n", line.c_str());
    }
    phaseTiming.Phase(DrawRowDecode);

    const auto locate = [&](std::uint32_t location) -> std::optional<std::pair<std::size_t, std::size_t>> {
        const auto words = UserDataWords(programs, roles, location);
        if (words.empty()) return std::nullopt;
        return words.front();
    };
    if (drawParameters.indirect) {
        auto& indirect = *drawParameters.indirect;
        const auto sgprOf = [&](std::uint32_t location) -> std::int32_t {
            const auto word = locate(location);
            if (!word || word->first != 0) return -1;
            return static_cast<std::int32_t>(programs.front().firstUserSgpr + word->second);
        };
        indirect.baseVertexSgpr = sgprOf(indirect.baseVertexLocation);
        indirect.startInstanceSgpr = sgprOf(indirect.startInstanceLocation);
        indirect.drawIndexSgpr = sgprOf(indirect.drawIndexLocation);
    }
    if (DrawFinisher::Busy()) {
        const bool drain = !DrawFinisher::Overlap();
        if (drain) DrawFinisher::Get().Drain();
        else DrawFinisher::NoteDrain(DrawFinisher::DrainSite::Reads, false);
    }
    auto& memory = tail.memory;
    auto& linked = tail.linked;
    memory.reserve(2 * programs.size() + 32);
    AppendProgramMemory(memory, programs);
    linked.reserve(programs.size());
    for (std::size_t i = 0; i < programs.size(); ++i) {
        const auto& program = programs[i];
        linked.push_back({roles[i], program.binary, program.userDataBase, program.firstUserSgpr, program.userData});
    }
    timing.Mark("prepare");
    phaseTiming.Phase(DrawRowProgramPrepare);

    auto& vertexInfos = tail.vertexInfos;
    vertexInfos.resize(programs.size());
    auto& decodeReads = tail.decodeReads;
    decodeReads.resize(programs.size());
    const auto decodeVertexInfo = [&](std::size_t i) {
        const auto& program = programs[i];
        if (program.binary.stage == Stage::Fragment || roles[i] == Role::GeometryBack) return;
        vertexInfos[i] = DecodeOrderedVertexStageInfo(program.binary.header, program.binary.headerAddress, program.userData, decodeReads[i], 8u - program.firstUserSgpr);
        if (vertexInfos[i]) {
            vertexInfos[i]->paClVsOutCntl = PositionExportLayout(program.snapshot.get(), program.codeOffset, program.binary.code, readRegister(queue.context, 0x207), program.tailContinuation.get()) | graphics.layerExports | graphics.viewportExports;
            vertexInfos[i]->depthRemapMode = graphics.depthRemap.mode;
            Graphics::ApplyPointSize(graphics, *vertexInfos[i]);
        }
    };
    if (!registerKey) {
        for (std::size_t i = 0; i < programs.size(); ++i) decodeVertexInfo(i);
        phaseTiming.Phase(DrawRowDecode);
    }
    auto& shaderMemory = tail.shaderMemory;
    shaderMemory = std::make_unique<ShaderMemory>(memory, &queryPendingWrite, &observePendingWrite, hookWaitCounter(), &QueryPendingSpan);
    auto& results = tail.results;
    auto& compiledStages = tail.compiledStages;
    compiledStages.reserve(programs.size());
    auto& stages = tail.stages;
    stages.reserve(programs.size());
    auto& pushCursorBytes = tail.pushCursorBytes;

    auto& programResults = tail.programResults;
    programResults.assign(programs.size(), nullptr);

    auto& stageCaptures = tail.stageCaptures;
    stageCaptures.resize(programs.size());
    auto& matched = tail.matched;
    matched.resize(programs.size());
    auto& matchedRegions = tail.matchedRegions;
    matchedRegions.resize(programs.size());

    auto& fresh = tail.fresh;
    fresh.resize(programs.size());

    auto& recompiled = tail.recompiled;
    recompiled.assign(programs.size(), false);
    auto& dataCandidates = tail.dataCandidates;
    dataCandidates.resize(programs.size());
    auto& reused = tail.reused;
    reused.assign(programs.size(), false);
    auto& stageData = tail.stageData;
    stageData.resize(programs.size());
    auto& drawHit = tail.drawHit;
    auto& verifyHit = tail.verifyHit;
    tail.stageEntries = useDrawEntries && !(graphics.stages.tessellation && !drawParameters.indirect && drawParameters.instanceCount > 1u);
    const bool stageEntries = tail.stageEntries;
    if (shapeKeys) {
        tail.shapeExempt.assign(programs.size(), 0);
        for (const auto location : tail.recordRegisters) {
            for (const auto& [programIndex, word] : UserDataWords(programs, roles, location)) {
                if (word < 64u) tail.shapeExempt[programIndex] |= std::uint64_t{1} << word;
            }
        }
    }
    try {
        lookupDraw(submission, localDevice, graphics, pixel, programs, roles, vertexInfos, stageEntries, registerKey, profile, drawKey, entry, matched, matchedRegions, drawHit, verifyHit, phaseTiming, phaseMs, dataEntry, dataCandidates, stageData, shapeKeys ? &tail.shapeExempt : nullptr);
    } catch (...) {
        TraceDrawAttemptException(traceToken, "lookup", submission.serial, submission.queue, packetOffset, std::current_exception());
        throw;
    }
    for (std::size_t i = 0; i < matched.size(); ++i) {
        if (matched[i] != nullptr) stageCaptures[i].registeredViews = matched[i]->registeredViews;
        if (matched[i] == nullptr || (matched[i]->shaderDataPatches.empty() && matched[i]->descriptorPatches.empty())) continue;
        applyShaderDataPatches(*matched[i]);
        if (stageData[i].compiled != nullptr) stageData[i].compiled = patchDataWords(*matched[i], stageData[i].words);
    }
    const auto relocatedDecode = decode;
    if (!userPatches.empty()) {
        std::lock_guard cacheLock(drawCacheMutex);
        if (drawHit || verifyHit) {
            ++drawRelocationCounters.hits;
            ++drawRelocationTrials[drawIdentity].hits;
            if (const auto alias = drawAliases.find(drawAlias); alias != drawAliases.end()) {
                const auto donor = drawCache.find(alias->second);
                if (donor != drawCache.end() && drawCacheHits - donor->second->touched > DrawCacheEntries() / 8) {
                    drawOrder.splice(drawOrder.begin(), drawOrder, donor->second->order);
                    donor->second->touched = drawCacheHits;
                    ++drawEntryCounters.touches;
                }
            }
        }
        if (profile && drawRelocationCounters.lookups >= 100000) reportDrawRelocation();
    }
    if (!userPatches.empty() && !drawHit) {
        auto current = std::make_shared<DrawDecode>(*decode);
        for (const auto& patch : userPatches) current->programs[patch.program].userData[patch.index] = patch.value;
        decode = std::move(current);
    }
    tail.patchedStages = std::any_of(stageData.begin(), stageData.end(), [](const StageDataHit& hit) { return hit.compiled != nullptr; });
    tail.relocatedDecode = relocatedDecode;
    std::uint64_t stageDataVerified = 0;
    const auto target = graphics.hasColorTarget ? graphics.color.address : 0;
    const VulkanDevice::DrawTraceContext trace{traceToken, submission.serial, submission.queue, packetOffset, target};
    const auto* tracePtr = trace.token != 0 ? &trace : nullptr;
    tail.traceToken = traceToken;
    tail.trace = trace;
    if (trace.token != 0) {
        for (std::size_t i = 0; i < programs.size(); ++i) {
            const auto& program = programs[i];
            AgcDriver::CaptureTrace::LogBestEffort("draw-selected token=%llu submission=%llu queue=%x offset=%zu snapshot=0x%llx code=%llx entryOffset=%zu entry=%llx stage=%u role=%u drawCacheHit=%u variantHit=%u target=%llx",
                    static_cast<unsigned long long>(trace.token), static_cast<unsigned long long>(submission.serial), submission.queue, packetOffset,
                    static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(program.snapshot.get())), static_cast<unsigned long long>(program.snapshot->codeAddress), program.codeOffset,
                    static_cast<unsigned long long>(program.snapshot->codeAddress + program.codeOffset), static_cast<unsigned>(program.binary.stage), static_cast<unsigned>(roles[i]),
                    drawHit ? 1u : 0u, matched[i] != nullptr ? 1u : 0u, static_cast<unsigned long long>(target));
        }
    }

    if (registerKey) {

        for (std::size_t i = 0; i < programs.size(); ++i) {
            if (matched[i] != nullptr && drawHit && !verifyDrawRecipe()) {
                if (matched[i]->vertexInfo != nullptr) vertexInfos[i] = *matched[i]->vertexInfo;
                continue;
            }
            if (!dataCandidates[i].empty() && !verifyDrawDataHits()) {
                const auto& info = dataCandidates[i].front().first->vertexInfo;
                if (info != nullptr) vertexInfos[i] = *info;
                continue;
            }
            decodeVertexInfo(i);
            if (matched[i] != nullptr && verifyDrawRecipe() && (vertexInfos[i].has_value() != (matched[i]->vertexInfo != nullptr) || (vertexInfos[i] && !sameVertexInfo(*vertexInfos[i], *matched[i]->vertexInfo)))) {
                static std::atomic<std::uint64_t> reports{0};
                if (reports.fetch_add(1) < 20) std::fprintf(stderr, "[draw-cache] verify: stage %zu (program 0x%llx) of a hit has a vertex stage info unlike its variant's\n", i, static_cast<unsigned long long>(programs[i].binary.codeAddress));
                std::lock_guard cacheLock(drawCacheMutex);
                ++drawEntryCounters.verifyDecodeMismatches;
            }
        }
        phaseTiming.Phase(DrawRowDecode);
    }

    tail.submission = &submission;
    tail.submissionQueue = submission.queue;
    tail.packetOpcode = (packet[0] >> 8u) & 0xffu;
    tail.reg207 = readRegister(queue.context, 0x207);
    if (graphics.rectList) {
        const auto nanInfControl = queue.context.find(0x208);
        constexpr std::uint32_t vteNanControls = 0xf8u;
        constexpr std::uint32_t vsNanToInf = (1u << 8u) | (1u << 10u) | (1u << 12u);
        tail.cullRectListNan = nanInfControl == queue.context.end() || (nanInfControl->second & (vteNanControls | vsNanToInf)) == 0u;
    }
    tail.dumpTarget = dumpTarget;
    tail.dumpSlot1 = dumpSlot1;
    tail.packetOffset = packetOffset;
    const bool handOff = pipelined && !drawParameters.indirect && !lockedPrepare && !dumpGraphics && dumpTarget == 0 && dumpSlot1 == 0 && !tracePrograms && !verifyDrawDataHits() && deferredLabels().labels.empty() && DrawFinisher::Enabled();
    if (handOff) {
        tail.epoch = DrawPipeline::EpochToken().load(std::memory_order_relaxed);
        tail.readOrder = Graphics::Recorder::ThreadReadOrder();
        tail.submissionSerial = submission.serial;
        tail.packetOffset = static_cast<std::size_t>(packet.data() - submission.commands.data());
        noteFinisherHandOff(true);
        if (DrawTableSnapshotEnabled()) KeepUserDataTables(*shaderMemory, programs);
        DrawFinisher::Pending held;
        if (DrawFinisher::Overlap()) held = heldWrites(tail);
        const auto handedVerdict = drawn();
        if (profile) tail.handedAt = std::chrono::steady_clock::now();
        DrawFinisher::Get().Enqueue([this, tailHolder] {
            auto& job = *tailHolder;
            const auto pickedAt = job.profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            PendingDrawPhases outer{};
            if (job.profile) {
                job.phaseMs = {};
                job.captures = 0;
                job.phaseLap = pickedAt;
                outer = std::exchange(pendingDrawPhases(), PendingDrawPhases{});
            }
            DrawPipeline::FollowEpoch(job.epoch);
            GuestMemory::SetCurrentPacket(job.packetOpcode, job.submissionQueue);
            PerformanceTimer finishTiming("Driver.DrawFinish");
            bool finished = false;
            try {
                const BackgroundWaitScope drawWait(BackgroundWaitKind::Draw);
                const auto verdict = finishDraw(job, finishTiming);
                if (verdict == DrawVerdict::Rejected) throw std::runtime_error(job.ownRejected);
                finished = verdict == DrawVerdict::Drawn;
            } catch (const DrawCompilePending&) {
                NoteDrawDropped();
                CaptureTrace::Log("draw-pending submission=%llu offset=%zu finisher=1", static_cast<unsigned long long>(job.submissionSerial), job.packetOffset);
            } catch (const RefusedDraw& refused) {
                CaptureTrace::Log("draw-refused submission=%llu offset=%zu finisher=1 reason=%.256s", static_cast<unsigned long long>(job.submissionSerial), job.packetOffset, refused.what());
                ReportRefusedDraw(refused);
            } catch (const std::exception& error) {
                CaptureTrace::Log("draw-error submission=%llu offset=%zu finisher=1 reason=%.256s", static_cast<unsigned long long>(job.submissionSerial), job.packetOffset, error.what());
                throw std::runtime_error("draw at submission " + std::to_string(job.submissionSerial) + " offset " + std::to_string(job.packetOffset) + " (finished on the draw finisher): " + error.what());
            }
            if (!job.profile) return;
            const auto now = std::chrono::steady_clock::now();
            const auto& pending = pendingDrawPhases();
            const bool phases = finished && pending.phases;
            std::array<double, DrawDriverPhaseCount> ms{};
            if (phases) {
                ms = pending.ms;
                ms[DrawRowEpilogue] = std::chrono::duration<double, std::milli>(now - pending.tailAt).count();
            } else {
                ms[DrawRowSkipped] = std::chrono::duration<double, std::milli>(now - pickedAt).count();
            }
            addFinisherDrawPhases(ms, phases, job.captures, std::chrono::duration<double, std::milli>(pickedAt - job.handedAt).count());
            pendingDrawPhases() = outer;
        }, std::move(held));
        timing.Mark("draw_handed_off");
        return handedVerdict;
    }
    noteFinisherHandOff(false);
    if (DrawFinisher::Busy()) {
        DrawFinisher::Get().Drain();
        if (DrawFinisher::Overlap()) DrawFinisher::NoteDrain(DrawFinisher::DrainSite::Kept, true);
    }
    tail.queue = &queue;
    tail.packet = packet;
    tail.rejected = &rejected;
    tail.gpuLock = &gpuLock;
    return finishDraw(tail, timing);
}

DrawVerdict Driver::finishDraw(DrawTail& tail, PerformanceTimer& timing) {
    const auto borderColorTable = tail.borderColorTable;
    using Stage = ShaderRecompiler::ShaderStage;
    using Role = ShaderRecompiler::ProgramRole;
    const bool profile = tail.profile;
    const auto traceToken = tail.traceToken;
    const auto& trace = tail.trace;
    const auto* tracePtr = trace.token != 0 ? &trace : nullptr;
    const auto packetOffset = tail.packetOffset;
    const auto packet = tail.packet;
    auto& phaseMs = tail.phaseMs;
    auto& phaseLap = tail.phaseLap;
    auto& captures = tail.captures;
    auto& phaseTiming = tail.phaseTiming;
    auto& drawParameters = tail.drawParameters;
    const bool pipelined = tail.pipelined;
    const bool pipelinedIndirect = PipelinedIndirect();
    const auto drainBeforeInline = [&] {
        if (pipelined && DrawPipeline::Queue0().Busy()) DrawPipeline::Queue0().Drain(DrawPipeline::DrainReason::Indirect, 0x100, "inline");
    };
    auto& traceIndirect = tail.traceIndirect;
    const auto dumpTarget = tail.dumpTarget;
    const auto dumpSlot1 = tail.dumpSlot1;
    auto& gpuLock = tail.gpuLock != nullptr ? *tail.gpuLock : tail.ownLock;
    auto& localDevice = tail.localDevice;
    const bool registerKey = tail.registerKey;
    auto& drawKey = tail.drawKey;
    auto& entry = tail.entry;
    auto& decode = tail.decode;
    auto& dataEntry = tail.dataEntry;
    auto& shapeKey = tail.shapeKey;
    const auto& graphics = decode->state;
    auto& pixel = tail.pixel;
    auto& writablePrograms = tail.writablePrograms;
    const auto& programs = *tail.programs;
    const std::vector<Role>& roles = decode->roles;
    auto& memory = tail.memory;
    auto& linked = tail.linked;
    auto& vertexInfos = tail.vertexInfos;
    auto& decodeReads = tail.decodeReads;
    auto& shaderMemory = tail.shaderMemory;
    auto& results = tail.results;
    auto& compiledStages = tail.compiledStages;
    auto& stages = tail.stages;
    auto& pushCursorBytes = tail.pushCursorBytes;
    auto& programResults = tail.programResults;
    auto& stageCaptures = tail.stageCaptures;
    auto& matched = tail.matched;
    auto& matchedRegions = tail.matchedRegions;
    auto& fresh = tail.fresh;
    auto& recompiled = tail.recompiled;
    auto& dataCandidates = tail.dataCandidates;
    auto& reused = tail.reused;
    auto& stageData = tail.stageData;
    std::uint64_t dataStagesReused = 0, dataStagesCompiled = 0, dataVerified = 0;
    auto& drawHit = tail.drawHit;
    auto& verifyHit = tail.verifyHit;
    const bool stageEntries = tail.stageEntries;
    const bool patchedStages = tail.patchedStages;
    std::uint64_t stageDataVerified = 0;
    const Submission& submission = *tail.submission;
    std::string& rejected = tail.rejected != nullptr ? *tail.rejected : tail.ownRejected;
    static const QueueState noQueue{};
    const QueueState& queue = tail.queue != nullptr ? *tail.queue : noQueue;
    const auto drawn = [&] {
        phaseTiming.Phase(DrawRowVectors);
        if (!profile) return DrawVerdict::Drawn;
        auto& pending = pendingDrawPhases();
        pending.phases = true;
        pending.captures = captures;
        pending.ms = phaseMs;
        pending.tailAt = phaseLap;
        return DrawVerdict::Drawn;
    };
    const auto setMeshIndexBuffer = [&](const Pm4::DrawParameters& parameters) {
        if (!graphics.stages.mesh) return;
        auto& words = writablePrograms.front().userData;
        require(programs.front().firstUserSgpr == 0 && words.size() >= ShaderRecompiler::MeshIndexBufferUserWord + 4, "mesh program lacks the hidden user words");
        const auto descriptor = Graphics::MeshIndexBufferDescriptor(parameters);
        std::copy(descriptor.begin(), descriptor.end(), words.begin() + ShaderRecompiler::MeshIndexBufferUserWord);
    };
    const auto locate = [&](std::uint32_t location) -> std::optional<std::pair<std::size_t, std::size_t>> {
        if (location == 0x280u) return std::nullopt;
        for (std::size_t i = 0; i < programs.size(); ++i) {
            if (roles[i] == Role::Fragment || roles[i] == Role::GeometryBack || location < programs[i].userDataBase) continue;
            const auto word = location - programs[i].userDataBase + (8u - programs[i].firstUserSgpr);
            if (word < programs[i].userData.size()) return std::make_pair(i, static_cast<std::size_t>(word));
        }
        return std::nullopt;
    };
    const auto decodeVertexInfo = [&](std::size_t i) {
        const auto& program = programs[i];
        if (program.binary.stage == Stage::Fragment || roles[i] == Role::GeometryBack) return;
        decodeReads[i].clear();
        vertexInfos[i] = Graphics::DecodeVertexStageInfo(program.binary.header, program.binary.headerAddress, program.userData, &decodeReads[i], false, 8u - program.firstUserSgpr);
        if (vertexInfos[i]) {
            vertexInfos[i]->paClVsOutCntl = PositionExportLayout(program.snapshot.get(), program.codeOffset, program.binary.code, tail.reg207, program.tailContinuation.get()) | graphics.layerExports | graphics.viewportExports;
            vertexInfos[i]->depthRemapMode = graphics.depthRemap.mode;
            Graphics::ApplyPointSize(graphics, *vertexInfos[i]);
        }
    };
    const auto fold = [&](const ShaderRecompiler::RecompileResult& main, Pm4::DrawParameters& parameters) { FoldDrawOffsets(main, programs.front(), parameters); };

    const auto freshRuns = [&](std::size_t i, std::vector<std::pair<std::uint64_t, std::uint64_t>>& runs, std::vector<std::uint32_t>& words) {
        std::vector<ShaderRecompiler::MemoryRegion> regions(stageCaptures[i].regions.begin(), stageCaptures[i].regions.end());
        for (const auto& read : decodeReads[i]) regions.push_back({read.address, read.Bytes()});
        std::stable_sort(regions.begin(), regions.end(), [](const ShaderRecompiler::MemoryRegion& a, const ShaderRecompiler::MemoryRegion& b) { return a.guestAddress < b.guestAddress; });
        for (const auto& region : regions) {
            runs.emplace_back(region.guestAddress, region.guestAddress + region.bytes.size());
            const auto count = region.bytes.size() / sizeof(std::uint32_t);
            const auto offset = words.size();
            words.resize(offset + count);
            std::memcpy(words.data() + offset, region.bytes.data(), count * sizeof(std::uint32_t));
        }
    };
    const auto joinedRuns = [](const std::vector<std::pair<std::uint64_t, std::uint64_t>>& runs) {
        std::vector<std::pair<std::uint64_t, std::uint64_t>> joined;
        for (const auto& run : runs) {
            if (!joined.empty() && joined.back().second == run.first) joined.back().second = run.second;
            else joined.push_back(run);
        }
        return joined;
    };
    const auto listRuns = [](const std::vector<std::pair<std::uint64_t, std::uint64_t>>& runs) {
        std::string text;
        for (std::size_t run = 0; run < runs.size() && run < 4; ++run) {
            char item[48];
            std::snprintf(item, sizeof(item), " [0x%llx,0x%llx)", static_cast<unsigned long long>(runs[run].first), static_cast<unsigned long long>(runs[run].second));
            text += item;
        }
        return text;
    };
    const auto verifyDataStage = [&](std::size_t i, const DispatchVariant& kept) {
        std::vector<std::pair<std::uint64_t, std::uint64_t>> runs;
        std::vector<std::uint32_t> words;
        freshRuns(i, runs, words);
        const auto& compiled = *stageCaptures[i].compiled;
        const char* what = joinedRuns(runs) != joinedRuns(kept.runs) ? "runs" : words != kept.words ? "words" : vertexInfos[i].has_value() != (kept.vertexInfo != nullptr) || (vertexInfos[i] && !sameVertexInfo(*vertexInfos[i], *kept.vertexInfo)) ? "vertex stage info" : compiled.variantId != kept.compiled->variantId ? "variant" : compiled.pushConstants != kept.compiled->pushConstants ? "push constants" : nullptr;
        ++dataVerified;
        if (what == nullptr) return;
        char message[640];
        std::snprintf(message, sizeof(message), "APS5_VERIFY_DRAW_DATA_HITS: stage %zu (program 0x%llx) of a data-only hit differs from its full build in its %s (%zu runs / %zu words kept, %zu / %zu fresh; variant 0x%llx / 0x%llx; key 0x%llx, shape 0x%llx; kept%s; fresh%s)", i, static_cast<unsigned long long>(programs[i].binary.codeAddress), what, kept.runs.size(), kept.words.size(), runs.size(), words.size(), static_cast<unsigned long long>(kept.compiled->variantId), static_cast<unsigned long long>(compiled.variantId), static_cast<unsigned long long>(drawKey), static_cast<unsigned long long>(shapeKey), listRuns(joinedRuns(kept.runs)).c_str(), listRuns(joinedRuns(runs)).c_str());
        throw std::runtime_error(message);
    };
    const auto verifyStageData = [&](std::size_t i) {
        const auto& hit = stageData[i];
        const auto& kept = *matched[i];
        std::vector<std::pair<std::uint64_t, std::uint64_t>> runs;
        std::vector<std::uint32_t> words;
        freshRuns(i, runs, words);
        const auto& fresh = *stageCaptures[i].compiled;
        const auto& patched = *hit.compiled;
        const bool sameBindings = fresh.bindings.size() == patched.bindings.size() && std::equal(fresh.bindings.begin(), fresh.bindings.end(), patched.bindings.begin(), [](const auto& a, const auto& b) { return a.kind == b.kind && a.role == b.role && a.binding == b.binding && a.count == b.count && a.guestDescriptor == b.guestDescriptor; });
        const char* what = joinedRuns(runs) != joinedRuns(kept.runs) ? "runs" : words != hit.words ? "words" : fresh.variantId != patched.variantId ? "variant" : fresh.pushConstants != patched.pushConstants ? "push constants" : !sameBindings ? "bindings" : nullptr;
        ++stageDataVerified;
        if (what == nullptr) return;
        char message[256];
        std::snprintf(message, sizeof(message), "APS5_VERIFY_DRAW_DATA_HITS: stage %zu (program 0x%llx) of a stage data hit differs from its full build in its %s (%zu data positions refreshed)", i, static_cast<unsigned long long>(programs[i].binary.codeAddress), what, kept.dataPositions.size());
        throw std::runtime_error(message);
    };
    std::optional<Graphics::IndirectDrawPath> indirectCpu;
    std::size_t completedSubdraws = 0;
    std::vector<std::uint32_t> pushOffsets(programs.size(), 0);
    std::optional<ShaderRecompiler::MeshBarycentricLayout> meshBarycentrics;
    bool forcedBarycentrics = false;
    std::vector<std::size_t> resultIndex(programs.size(), 0);
    const bool fixedSlots = localDevice->GraphicsPipelineLibraries();
    const bool hasFragment = std::ranges::any_of(programs, [](const DrawProgram& program) { return program.binary.stage == ShaderRecompiler::ShaderStage::Fragment; });
    for (std::size_t i = 0; i < programs.size(); ++i) {
        if (roles[i] == Role::GeometryBack) continue;
        const auto& program = programs[i];
        pushCursorBytes = Graphics::StagePushOffset(pushCursorBytes, program.binary.stage, fixedSlots);
        require(pushCursorBytes <= Graphics::PushBlockBytes(fixedSlots), "stage push constant offset exceeds the pipeline push constant block");
        const auto pushBudget = Graphics::StagePushBudget(Graphics::StagePushLimit(graphics.stages, pushCursorBytes, graphics.depthRemap.mode != 0u), pushCursorBytes, program.binary.stage, fixedSlots, hasFragment);
        pushOffsets[i] = pushCursorBytes;
        if (drawHit) {

            programResults[i] = stageData[i].compiled != nullptr ? stageData[i].compiled.get() : matched[i]->compiled.get();
            memory.insert(memory.end(), matchedRegions[i].begin(), matchedRegions[i].end());
        } else {
            const auto candidate = std::find_if(dataCandidates[i].begin(), dataCandidates[i].end(), [&](const auto& kept) { return kept.first->pushOffset == pushCursorBytes && kept.first->compiled->pushConstants.size() <= pushBudget; });
            if (candidate != dataCandidates[i].end() && !verifyDrawDataHits()) {
                matched[i] = candidate->first;
                stageCaptures[i].registeredViews = matched[i]->registeredViews;
                matchedRegions[i] = std::move(candidate->second);
                reused[i] = true;
                programResults[i] = stageData[i].compiled != nullptr ? stageData[i].compiled.get() : matched[i]->compiled.get();
                memory.insert(memory.end(), matchedRegions[i].begin(), matchedRegions[i].end());
            } else {
                if (!dataCandidates[i].empty() && !verifyDrawDataHits()) decodeVertexInfo(i);
                if (program.binary.stage == ShaderRecompiler::ShaderStage::Fragment) {
                    for (auto previous = i; previous-- > 0;) {
                        if (programResults[previous] == nullptr) continue;
                        pixel = Graphics::DefaultUnexportedInputs(decode->pixel, programResults[previous]->parameterExports);
                        break;
                    }
                }
                compiledStages.push_back(materializeDrawStage(i, pushCursorBytes, queue, submission, packetOffset, trace.token, programs, graphics, pixel, vertexInfos, memory, linked, drawParameters, localDevice, *shaderMemory, stageCaptures, recompiled, drawHit, matched, matchedRegions, profile, dumpTarget, dumpSlot1, captures, phaseTiming, phaseMs, rejected, meshBarycentrics));
                if (!rejected.empty()) return DrawVerdict::Rejected;
                programResults[i] = compiledStages.back().get();
                if (candidate != dataCandidates[i].end()) verifyDataStage(i, *candidate->first);
                if (stageData[i].compiled != nullptr && verifyDrawDataHits()) verifyStageData(i);
            }
            if (dataEntry != nullptr && reused[i]) ++dataStagesReused;
            else if (dataEntry != nullptr) ++dataStagesCompiled;
        }
        const auto& result = *programResults[i];
        if (i == 0 && drawParameters.indirect) {
            indirectCpu = ClassifyIndirectDraw(result, graphics, programs.front(), localDevice, drawParameters, traceIndirect);
            if (EmptyIndirectSkip()) CpuIndirectPrograms()[programs.front().binary.codeAddress] = indirectCpu.has_value();
        } else if (i == 0) {
            fold(result, drawParameters);
        }
        try {
            require(result.pushConstants.size() <= pushBudget, "stage push constants exceed the pipeline push constant block");
            stages.push_back({program.binary.stage, &result, result.pushConstants.empty() ? 0u : pushCursorBytes, stageCaptures[i].registeredViews.get()});
            pushCursorBytes += static_cast<std::uint32_t>(result.pushConstants.size());
        } catch (...) {
            TraceMaterializationFailure(trace.token, submission, packetOffset, "push-constant-validation", completedSubdraws, std::current_exception());
            throw;
        }
    }

    if (stageDataVerified != 0) {
        std::lock_guard cacheLock(drawCacheMutex);
        drawEntryCounters.stageDataVerified += stageDataVerified;
    }
    if (dataEntry != nullptr) {
        std::lock_guard cacheLock(drawCacheMutex);
        drawEntryCounters.dataStagesReused += dataStagesReused;
        drawEntryCounters.dataStagesCompiled += dataStagesCompiled;
        drawEntryCounters.dataVerified += dataVerified;
    }
    const bool shapeRefresh = Graphics::DrawPipelineEnabled();
    const auto refreshSeenTwice = [&] {
        std::uint64_t data = shapeKey;
        bool stored = false;
        const auto mix = [&data](std::uint64_t value) {
            data ^= value + 0x9e3779b97f4a7c15ull + (data << 6u) + (data >> 2u);
        };
        for (std::size_t i = 0; i < programs.size(); ++i) {
            const auto& capture = stageCaptures[i];
            if (reused[i] || capture.compiled == nullptr || !CacheableResult(*capture.compiled)) continue;
            stored = true;
            const auto& words = programs[i].userData;
            for (std::size_t w = 0; w < words.size(); ++w) {
                if (w >= 64u || (capture.userDataMask >> w & 1u) != 0) mix((static_cast<std::uint64_t>(i) << 40u) ^ (static_cast<std::uint64_t>(w) << 32u) ^ words[w]);
            }
        }
        if (!stored) return false;
        static std::array<std::atomic<std::uint64_t>, 4096> lastData{};
        return lastData[shapeKey % lastData.size()].exchange(data, std::memory_order_relaxed) == data;
    };
    const bool shapeNeedsEntry = shapeRefresh && registerKey && shapeKey != 0 && drawDataHits() && !drawParameters.indirect && dataEntry != nullptr && dataStagesCompiled != 0 && refreshSeenTwice();
    if (tail.shapeKeys && stageEntries && !drawHit) {
        std::vector<std::uint32_t> pinnedRegisters;
        for (std::size_t i = 0; i < programs.size(); ++i) {
            const auto& capture = stageCaptures[i];
            const auto exempt = i < tail.shapeExempt.size() ? tail.shapeExempt[i] : std::uint64_t{0};
            std::uint64_t pinned = ~std::uint64_t{0};
            if (capture.compiled != nullptr) {
                const auto walked = capture.userDataUse.asBase | capture.userDataUse.asValue;
                if (capture.capture != nullptr) pinned = UnpinRecordWords(PinnedUserWords(capture.userDataMask, walked, *capture.compiled, vertexInfos[i] ? &*vertexInfos[i] : nullptr, programs[i]), exempt, walked);
                if (capture.capture != nullptr && shapePinsProfiled()) noteShapePinReasons(shapeKey, programs[i], capture.userDataMask, capture.userDataUse.asBase, capture.userDataUse.asValue, *capture.compiled, vertexInfos[i] ? &*vertexInfos[i] : nullptr, pinned);
            } else if (matched[i] != nullptr && matched[i]->compiled != nullptr) {
                const auto& variant = *matched[i];
                pinned = UnpinRecordWords(PinnedUserWords(variant.userDataMask, variant.userWordsWalked, *variant.compiled, variant.vertexInfo.get(), programs[i]), exempt, variant.userWordsWalked);
            } else {
                continue;
            }
            AppendPinnedRegisters(programs[i], pinned, pinnedRegisters);
        }
        LearnDrawShapeRegisters(shapeKey, pinnedRegisters);
        const auto moved = DrawShapeKey(shapeKey, drawParameters.indirect.has_value(), tail.shapeRegisters, tail.recordRegisters);
        if (moved != drawKey) {
            drawKey = moved;
            std::lock_guard cacheLock(drawCacheMutex);
            ++drawEntryCounters.shapeKeysMoved;
        }
    }
    if (DrawMissesProfiled() && !drawHit && shapeKey != 0) {
        std::vector<RelocationStageRecord> records;
        bool complete = true;
        for (std::size_t i = 0; i < programs.size() && complete; ++i) {
            const auto& capture = stageCaptures[i];
            if (reused[i] || capture.compiled == nullptr) {
                complete = false;
                break;
            }
            DispatchVariant probe;
            probe.compiled = capture.compiled;
            std::vector<ShaderRecompiler::MemoryRegion> regions(capture.regions.begin(), capture.regions.end());
            for (const auto& read : decodeReads[i]) regions.push_back({read.address, read.Bytes()});
            std::stable_sort(regions.begin(), regions.end(), [](const ShaderRecompiler::MemoryRegion& a, const ShaderRecompiler::MemoryRegion& b) { return a.guestAddress < b.guestAddress; });
            const bool relocatable = decodeReads[i].empty() && (!vertexInfos[i] || vertexInfos[i]->resourcesNum == 0);
            tagVariantRuns(probe, regions, capture.userDataUse, relocatable, programs[i].hiddenUserWords, capture.supplied);
            if (relocatable) tagUserValueWords(probe, programs[i]);
            records.push_back(relocationRecord(programs[i], probe));
        }
        if (complete) noteRelocationCheck(shapeKey, std::move(records));
    }
    cacheDrawStages(stageEntries, drawHit, drawParameters, indirectCpu, programs, stageCaptures, vertexInfos, decodeReads, verifyHit, matched, stageData, fresh, drawKey, registerKey, decode, phaseTiming, reused, entry, shapeKey, shapeNeedsEntry);
    if (profile && tail.shapeKeys && ShapeKeys() && !drawHit && stageEntries) NoteShapeMissCost(ShapeKeyKind::Draw, phaseMs[DrawRowCapture] + phaseMs[DrawRowRecompile]);
    timing.Mark("shader_compile_and_link");

    for (const auto& reads : decodeReads) {
        for (const auto& read : reads) memory.push_back({read.address, read.Bytes()});
    }

    if (tail.queue != nullptr && pipelined && !deferredLabels().labels.empty()) DrawPipeline::Queue0().Drain(DrawPipeline::DrainReason::Labels, 0x100, "draw_capture");
    if (recordQueuedLabelsAfterCapture(submission.queue, memory)) return draw(*tail.queue, packet, submission, packetOffset, rejected);

    bool rectListBuilt = false;

    std::size_t rectIndex = 0;
    const auto buildRectList = [&] {
        try {
            phaseTiming.Phase(DrawRowVectors);
            require(programs.size() == 2 && programResults[0] != nullptr && programResults[1] != nullptr, "rect-list requires vertex and fragment programs");
            auto rectangle = DrawRectangle(*programs[0].snapshot, programs[1].snapshot, programResults[0]->variantId, programResults[1]->variantId, localDevice->Target());
            auto& control = graphics.provokingVertexMode == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT ? rectangle.lastVertexControl : rectangle.control;
            if (!tail.cullRectListNan) {
                const auto cullNan = std::ranges::find(control.specialization, ShaderRecompiler::PipelineSpecialization::RectListCullNan, &ShaderRecompiler::PipelineSpecializationConstant::id);
                require(cullNan != control.specialization.end(), "rect-list control shader is missing its NaN culling mode");
                cullNan->value = 0u;
            }
            if (rectListBuilt) {
                results[rectIndex] = std::move(control);
                results[rectIndex + 1] = std::move(rectangle.evaluation);
                phaseTiming.Phase(DrawRowRectList);
                return;
            }
            require(stages.size() == 2, "rect-list requires vertex and fragment programs");
            results.reserve(programs.size() + 2u);
            rectIndex = results.size();
            results.push_back(std::move(control));
            results.push_back(std::move(rectangle.evaluation));
            stages.insert(stages.begin() + 1, {{Stage::TessellationControl, &results[rectIndex], 0}, {Stage::TessellationEvaluation, &results[rectIndex + 1], 0}});
            rectListBuilt = true;
            phaseTiming.Phase(DrawRowRectList);
        } catch (...) {
            TraceMaterializationFailure(trace.token, submission, packetOffset, "rect-list", completedSubdraws, std::current_exception());
            throw;
        }
    };
    if (graphics.rectList) buildRectList();
    if (graphics.stages.tessellationGeometry) {
        static std::mutex captureMutex;
        static std::map<std::pair<std::uint32_t, std::uint32_t>, ShaderRecompiler::RecompileResult> captureShaders;
        const auto& geometry = *graphics.stages.tessellationGeometry;
        results.reserve(programs.size() + 2u);
        {
            std::lock_guard captureLock(captureMutex);
            auto found = captureShaders.find({geometry.esgsItemSize, geometry.primitivesPerGroup});
            if (found == captureShaders.end()) found = captureShaders.emplace(std::pair{geometry.esgsItemSize, geometry.primitivesPerGroup}, ShaderRecompiler::BuildTessellationCaptureGeometryShader(geometry, localDevice->Target(), localDevice->GeometryLimits())).first;
            results.push_back(found->second);
        }
        const auto evaluation = std::ranges::find_if(stages, [](const Graphics::CompiledShader& stage) { return stage.stage == Stage::TessellationEvaluation; });
        require(evaluation != stages.end(), "tessellation followed by a geometry stage has no domain program");
        stages.insert(std::next(evaluation), Graphics::CompiledShader{Stage::Geometry, &results.back(), 0});
    }
    const bool lastVertexPatches = programs.size() == 2u && programResults[0] != nullptr && programResults[1] != nullptr && Graphics::LastVertexPatches(graphics, stages, localDevice->ProvokingVertexLast(), localDevice->Target().tessellation.has_value(), localDevice->PrimitiveListRestart(), drawParameters.indexed);
    if (lastVertexPatches && !programResults[1]->barycentricEmulation.active) {
        forcedBarycentrics = true;
        const auto pushBytes = programResults[1]->pushConstants.size();
        pixel = Graphics::DefaultUnexportedInputs(decode->pixel, programResults[0]->parameterExports);
        compiledStages.push_back(materializeDrawStage(1, pushOffsets[1], queue, submission, packetOffset, traceToken, programs, graphics, pixel, vertexInfos, memory, linked, drawParameters, localDevice, *shaderMemory, stageCaptures, recompiled, drawHit, matched, matchedRegions, profile, dumpTarget, dumpSlot1, captures, phaseTiming, phaseMs, rejected, meshBarycentrics, true));
        if (!rejected.empty()) return DrawVerdict::Rejected;
        programResults[1] = compiledStages.back().get();
        stages[1].program = programResults[1];
        stages[1].registeredImageViews = stageCaptures[1].registeredViews.get();
        require(programResults[1]->barycentricEmulation.active && programResults[1]->pushConstants.size() == pushBytes, "emulating barycentrics for a last provoking vertex changed the pixel shader's push constants or left it without emulated barycentrics");
    }
    if (!programs.empty() && programResults.back() != nullptr && programResults.back()->barycentricEmulation.active && graphics.stages.path == Graphics::ShaderPath::Geometry) {
        require(localDevice->Target().mesh.has_value(), "a pixel shader on the mesh path reads barycentrics, and this device has neither VK_KHR_fragment_shader_barycentric nor mesh shaders (VK_EXT_mesh_shader), so they cannot be provided or emulated");
        require(!graphics.rectList && graphics.stages.mesh && programs.size() == 2 && programResults[0] != nullptr && programResults[1] != nullptr && stages.size() == 2, "a pixel shader that reads barycentrics needs exactly one mesh program before it to emulate them");
        meshBarycentrics = ShaderRecompiler::MeshBarycentricLayoutOf(*programResults[1]);
        if (programResults[0]->meshBarycentrics != meshBarycentrics) {
            const auto pushBytes = programResults[0]->pushConstants.size();
            const auto exports = programResults[0]->parameterExports;
            compiledStages.push_back(materializeDrawStage(0, pushOffsets[0], queue, submission, packetOffset, traceToken, programs, graphics, pixel, vertexInfos, memory, linked, drawParameters, localDevice, *shaderMemory, stageCaptures, recompiled, drawHit, matched, matchedRegions, profile, dumpTarget, dumpSlot1, captures, phaseTiming, phaseMs, rejected, meshBarycentrics));
            if (!rejected.empty()) return DrawVerdict::Rejected;
            programResults[0] = compiledStages.back().get();
            stages[0].program = programResults[0];
            stages[0].registeredImageViews = stageCaptures[0].registeredViews.get();
            require(programResults[0]->pushConstants.size() == pushBytes && programResults[0]->parameterExports == exports, "pairing the mesh program with its pixel shader changed the push constants or the parameter exports the pixel shader was built for");
        }
        require(programResults[0]->meshBarycentrics == meshBarycentrics, "the mesh program was compiled for a different barycentric layout than its pixel shader");
    } else if (!graphics.rectList && !programs.empty() && programResults.back() != nullptr && programResults.back()->barycentricEmulation.active) {
        require(graphics.stages.path == Graphics::ShaderPath::Vertex && programs.size() == 2 && programResults[0] != nullptr && stages.size() == 2, "a pixel shader that reads barycentrics without VK_KHR_fragment_shader_barycentric needs a vertex shader before it");
        const auto geometryLimits = localDevice->GeometryLimits();
        results.reserve(programs.size() + 2u);
        if (!lastVertexPatches && (geometryLimits || !localDevice->Target().tessellation)) {
            results.push_back(ShaderRecompiler::BuildBarycentricGeometryShader(*programResults[0], *programResults[1], localDevice->Target(), geometryLimits));
            stages.insert(stages.begin() + 1, Graphics::CompiledShader{Stage::Geometry, &results.back(), 0});
        } else {
            require((graphics.topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST && (!graphics.primitiveRestart || !localDevice->PrimitiveListRestart())) || (graphics.topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP && (!graphics.primitiveRestart || !drawParameters.indexed)), "a pixel shader that reads barycentrics without VK_KHR_fragment_shader_barycentric or geometry shaders needs a triangle list, with primitive restart only on a device without VK_EXT_primitive_topology_list_restart, or a triangle strip, with primitive restart only in a non-indexed draw");
            auto patches = ShaderRecompiler::BuildBarycentricTessellationShaders(*programResults[0], *programResults[1], localDevice->Target(), localDevice->MaxFragmentInputComponents(), graphics.provokingVertexMode == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT ? 2u : 0u);
            const auto first = results.size();
            results.push_back(std::move(patches.control));
            results.push_back(std::move(patches.evaluation));
            stages.insert(stages.begin() + 1, {{Stage::TessellationControl, &results[first], 0}, {Stage::TessellationEvaluation, &results[first + 1], 0}});
        }
    }
    std::vector<Graphics::GuestMemorySnapshot> snapshots;
    const auto snapshot = [&] {
        snapshots.clear();
        snapshots.reserve(memory.size());
        for (const auto& region : memory) snapshots.push_back({region.guestAddress, region.bytes});
    };
    snapshot();
    localDevice->PrimeBindlessDraw(compiledStages);
    timing.Mark("post_compile_prepare");
    const auto lockForDraw = [&] {
        require(tail.queue != nullptr, "the draw finisher reached a draw it cannot commit through the pipeline");
        if (gpuLock.owns_lock()) return;
        phaseTiming.Phase(DrawRowVectors);
        GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Draw);
        gpuLock.lock();
        timing.Mark("gpu_mutex_wait");
        phaseTiming.Phase(DrawRowLockWait);

        if (auto current = device.Load(); current != nullptr && current != localDevice) {
            static std::atomic<std::uint64_t> replaced{0};
            std::fprintf(stderr, "[draw] device replaced during unlocked preparation (%llu)\n", static_cast<unsigned long long>(++replaced));
            localDevice = std::move(current);
        }

        recordLabelsForPacket(localDevice.get(), submission.queue);
        phaseTiming.Phase(DrawRowLabels);
    };
    if (drawParameters.indirect && indirectCpu) {

        const auto indirect = *drawParameters.indirect;
        results.reserve(programs.size() + 2u);
        for (std::size_t i = 0; i < programs.size(); ++i) {
            if (programResults[i] == nullptr) continue;
            resultIndex[i] = results.size();
            results.push_back(ShaderRecompiler::RecompileResult(*programResults[i]));
            for (auto& stage : stages) {
                if (stage.program == programResults[i]) stage.program = &results[resultIndex[i]];
            }
            programResults[i] = &results[resultIndex[i]];
        }
        DrainQueuedArgumentsBeforeRead(pipelined, indirect);
        recordQueuedLabelsBeforeRead(submission.queue);
        const auto readStart = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        FinishLeaseWritesBeforeRead();
        const auto count = std::min(indirect.countIndirect ? Pm4::ReadDrawCount(indirect) : indirect.count, indirect.count);
        std::vector<Pm4::DrawArguments> records;
        for (std::uint32_t record = 0; record < count; ++record) records.push_back(Pm4::ReadDrawArguments(indirect, record));
        if (profile) Graphics::CountIndirectDraw(*indirectCpu, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - readStart).count());
        const auto baseVertexWords = UserDataWords(programs, roles, indirect.baseVertexLocation);
        const auto startInstanceWords = UserDataWords(programs, roles, indirect.startInstanceLocation);
        const auto drawIndexWords = indirect.drawIndexEnabled ? UserDataWords(programs, roles, indirect.drawIndexLocation) : std::vector<std::pair<std::size_t, std::size_t>>{};
        const auto drawable = [&](const Pm4::DrawArguments& arguments) { return arguments.count != 0 && arguments.instances != 0 && (!drawParameters.indexed || !indirect.indexLimitKnown || arguments.firstVertexOrIndex < drawParameters.indexCount); };
        std::size_t lastDrawable = records.size();
        for (std::size_t record = 0; record < records.size(); ++record) {
            if (drawable(records[record])) lastDrawable = record;
        }
        static const bool uniformRecords = std::getenv("APS5_UNIFORM_INDIRECT_RECORDS") != nullptr;
        const auto plainStages = [&] {
            return std::ranges::all_of(stages, [](const Graphics::CompiledShader& shader) {
                return shader.program != nullptr && (shader.stage == Stage::Vertex || shader.stage == Stage::Fragment) && shader.program->stencilReferences.empty() && !shader.program->functionLdsBuffer;
            }) && !Graphics::ShadersWriteMemory(stages);
        };
        if (uniformRecords && *indirectCpu == Graphics::IndirectDrawPath::NotFolded && !indirect.drawIndexEnabled &&
            !graphics.rectList && !graphics.quadList && !graphics.primitiveRestart && !graphics.stages.mesh && !graphics.stages.tessellation &&
            graphics.stages.path == Graphics::ShaderPath::Vertex && !graphics.depthBiasPerFace &&
            !Graphics::SplitsAlternateAlpha(graphics) && plainStages()) {
            const auto live = std::count_if(records.begin(), records.end(), drawable);
            const auto equalWords = [&](const auto& slots, std::uint32_t value) {
                return std::all_of(slots.begin(), slots.end(), [&](const auto& slot) { return programs[slot.first].userData.at(slot.second) == value; });
            };
            const auto unchanged = [&](const Pm4::DrawArguments& args) {
                return args.count == 0 || args.instances == 0 || (equalWords(baseVertexWords, indirect.recordBytes == 20 ? args.vertexOffset : args.firstVertexOrIndex) && equalWords(startInstanceWords, args.firstInstance));
            };
            if (live > 1 && std::all_of(records.begin(), records.end(), unchanged)) {
                auto grouped = drawParameters;
                auto& args = *grouped.indirect;
                args.baseVertexSgpr = -1;
                args.startInstanceSgpr = -1;
                args.countIndirect = false;
                args.count = static_cast<std::uint32_t>(records.size());
                if (!ClassifyIndirectDraw(*programResults[0], graphics, programs.front(), localDevice, grouped, false) && !localDevice->KnownDrawRejection(graphics, stages)) {
                    drainBeforeInline();
                    lockForDraw();
                    runCaptureCheckHook();
                    if (tail.queue != nullptr && capturedMemoryChanged(memory, snapshots)) {
                        gpuLock.unlock();
                        const RecaptureScope recapture;
                        return draw(*tail.queue, tail.packet, submission, tail.packetOffset, rejected);
                    }
                    auto captured = std::make_shared<std::vector<Pm4::DrawArguments>>(std::move(records));
                    args.capturedRecords = captured;
                    noteDrawWriters(stages, submission.queue);
                    phaseTiming.Phase(DrawRowVectors);
                    if (localDevice->Draw(graphics, grouped, stages, snapshots, nullptr, tracePtr) == Graphics::DrawResult::Handled) {
                        if (traceIndirect) std::fprintf(stderr, "[uniform-indirect] grouped %zu drawable records\n", static_cast<std::size_t>(live));
                        phaseTiming.Phase(DrawRowGraphics);
                        timing.Mark("draw_and_resource_release");
                        return drawn();
                    }
                    records = std::move(*captured);
                }
            }
        }
        const bool pushWord = drawCachePushWord();
        const bool verifyPushWord = pushWord && verifyDrawPushWord();
        std::uint64_t wordsForwarded = 0, stagesRecompiled = 0, wordsRefused = 0, wordsVerified = 0;
        struct RecordWord {
            std::size_t program;
            std::size_t index;
            std::uint32_t value;
        };
        std::vector<RecordWord> recordWords;
        const auto countRecordWords = [&] {
            if (wordsForwarded == 0 && stagesRecompiled == 0 && wordsRefused == 0 && wordsVerified == 0) return;
            std::lock_guard cacheLock(drawCacheMutex);
            drawEntryCounters.recordWordsForwarded += wordsForwarded;
            drawEntryCounters.recordStagesRecompiled += stagesRecompiled;
            drawEntryCounters.recordWordsRefused += wordsRefused;
            drawEntryCounters.recordWordsVerified += wordsVerified;
        };
        const auto sameInfo = [&](const std::optional<ShaderRecompiler::ShaderVertexStageInfo>& a, const std::optional<ShaderRecompiler::ShaderVertexStageInfo>& b) { return a.has_value() == b.has_value() && (!a || sameVertexInfo(*a, *b)); };
        const auto forwardRecordWords = [&](std::size_t programIndex, ShaderRecompiler::RecompileResult& result, const std::optional<ShaderRecompiler::ShaderVertexStageInfo>& previousInfo) {
            std::uint64_t walked = 0;
            if (stageCaptures[programIndex].capture != nullptr) walked = stageCaptures[programIndex].userDataUse.asBase | stageCaptures[programIndex].userDataUse.asValue;
            else if (matched[programIndex] != nullptr) walked = matched[programIndex]->userWordsWalked;
            else return false;
            if ((graphics.stages.mesh && programIndex == 0) || !sameInfo(previousInfo, vertexInfos[programIndex])) return false;
            std::vector<std::pair<std::uint32_t, std::uint32_t>> slots;
            bool any = false;
            for (const auto& word : recordWords) {
                if (word.program != programIndex) continue;
                any = true;
                if (word.index >= ShaderRecompiler::SrtUserDataUse::TrackedWords || (walked >> word.index & 1u) != 0) return false;
                const auto& forwarded = result.shaderDataUserWords;
                const auto slot = std::find(forwarded.begin(), forwarded.end(), static_cast<std::uint32_t>(word.index));
                if (slot != forwarded.end()) slots.emplace_back(static_cast<std::uint32_t>(slot - forwarded.begin()), word.value);
            }
            if (!any) return false;
            for (const auto& [slot, value] : slots) patchForwardedWord(result, slot, value);
            return true;
        };
        const auto verifyForwardedWords = [&](std::size_t programIndex, const ShaderRecompiler::RecompileResult& forwarded, const ShaderRecompiler::RecompileResult& fresh) {
            const bool sameBindings = forwarded.bindings.size() == fresh.bindings.size() && std::equal(forwarded.bindings.begin(), forwarded.bindings.end(), fresh.bindings.begin(), [](const auto& a, const auto& b) { return a.kind == b.kind && a.role == b.role && a.binding == b.binding && a.count == b.count && a.guestDescriptor == b.guestDescriptor; });
            std::uint64_t walked = 0;
            for (const auto& word : recordWords) {
                if (word.program == programIndex && word.index < ShaderRecompiler::SrtUserDataUse::TrackedWords) walked |= (stageCaptures[programIndex].userDataUse.asBase | stageCaptures[programIndex].userDataUse.asValue) >> word.index & 1u;
            }
            const char* what = forwarded.variantId != fresh.variantId ? "variant" : forwarded.pushConstants != fresh.pushConstants ? "push constants" : !sameBindings ? "bindings" : forwarded.shaderDataUserWords != fresh.shaderDataUserWords ? "forwarded words" : walked != 0 ? "walked user word" : nullptr;
            ++wordsVerified;
            if (what == nullptr) return;
            char message[256];
            std::snprintf(message, sizeof(message), "APS5_VERIFY_DRAW_PUSH_WORD: stage %zu (program 0x%llx) with its record's user word forwarded as push data differs from its full build in its %s", programIndex, static_cast<unsigned long long>(programs[programIndex].binary.codeAddress), what);
            throw std::runtime_error(message);
        };
        bool recordedOne = false;
        for (std::uint32_t record = 0; record < records.size(); ++record) {
            const auto& arguments = records[record];
            if (traceIndirect) std::fprintf(stderr, "[draw]   record %u: count %u instances %u first %u vertexOffset %u startInstance %u\n", record, arguments.count, arguments.instances, arguments.firstVertexOrIndex, arguments.vertexOffset, arguments.firstInstance);
            if (arguments.count == 0 || arguments.instances == 0) continue;
            std::set<std::size_t> patched;
            recordWords.clear();
            const auto patch = [&](const std::vector<std::pair<std::size_t, std::size_t>>& words, std::uint32_t value) {
                for (const auto& [program, word] : words) {
                    writablePrograms[program].userData[word] = value;
                    patched.insert(program);
                    recordWords.push_back({program, word, value});
                }
            };
            patch(baseVertexWords, indirect.recordBytes == 20 ? arguments.vertexOffset : arguments.firstVertexOrIndex);
            patch(startInstanceWords, arguments.firstInstance);
            patch(drawIndexWords, record);
            if (graphics.stages.tessellation) {
                for (std::size_t i = 0; i < programs.size(); ++i) {
                    if (programs[i].binary.stage == Stage::TessellationControl || programs[i].binary.stage == Stage::TessellationEvaluation) patched.insert(i);
                }
            }
            Pm4::DrawParameters direct{0, arguments.count, 0, arguments.instances, drawParameters.flags, drawParameters.indexed, 0, 0};
            if (drawParameters.indexed) {
                if (indirect.indexLimitKnown) {
                    if (arguments.firstVertexOrIndex >= drawParameters.indexCount) continue;
                    direct.indexCount = std::min(arguments.count, drawParameters.indexCount - arguments.firstVertexOrIndex);
                } else {
                    const auto end = static_cast<std::uint64_t>(arguments.firstVertexOrIndex) + arguments.count;
                    require(end <= std::numeric_limits<std::uint32_t>::max(), "indirect draw index range overflow");
                    require(end * drawParameters.indexSize <= std::numeric_limits<std::uint64_t>::max() - drawParameters.indexAddress, "indirect draw index range address overflow");
                    direct.indexCount = arguments.count;
                }
                direct.indexAddress = drawParameters.indexAddress + static_cast<std::uint64_t>(arguments.firstVertexOrIndex) * drawParameters.indexSize;
                direct.indexSize = drawParameters.indexSize;
            } else {
                direct.firstVertex = indirect.indxOffset;
            }
            if (graphics.stages.mesh) {
                setMeshIndexBuffer(direct);
                patched.insert(0);
            }
            for (const auto programIndex : patched) {
                auto& result = results[resultIndex[programIndex]];
                const auto pushBytes = result.pushConstants.size();
                const auto previousInfo = vertexInfos[programIndex];
                decodeVertexInfo(programIndex);
                if (pushWord && forwardRecordWords(programIndex, result, previousInfo)) {
                    wordsForwarded += static_cast<std::uint64_t>(std::count_if(recordWords.begin(), recordWords.end(), [&](const RecordWord& word) { return word.program == programIndex; }));
                    if (!verifyPushWord) continue;
                    const auto fresh = materializeDrawStage(programIndex, pushOffsets[programIndex], queue, submission, packetOffset, trace.token, programs, graphics, pixel, vertexInfos, memory, linked, drawParameters, localDevice, *shaderMemory, stageCaptures, recompiled, drawHit, matched, matchedRegions, profile, dumpTarget, dumpSlot1, captures, phaseTiming, phaseMs, rejected, meshBarycentrics, forcedBarycentrics);
                    for (auto& stage : stages) if (stage.program == &result) stage.registeredImageViews = stageCaptures[programIndex].registeredViews.get();
                    if (!rejected.empty()) return DrawVerdict::Rejected;
                    verifyForwardedWords(programIndex, result, *fresh);
                    continue;
                }
                if (pushWord) wordsRefused += static_cast<std::uint64_t>(std::count_if(recordWords.begin(), recordWords.end(), [&](const RecordWord& word) { return word.program == programIndex; }));
                result = *materializeDrawStage(programIndex, pushOffsets[programIndex], queue, submission, packetOffset, trace.token, programs, graphics, pixel, vertexInfos, memory, linked, programs[programIndex].binary.stage == Stage::TessellationControl || programs[programIndex].binary.stage == Stage::TessellationEvaluation ? direct : drawParameters, localDevice, *shaderMemory, stageCaptures, recompiled, drawHit, matched, matchedRegions, profile, dumpTarget, dumpSlot1, captures, phaseTiming, phaseMs, rejected, meshBarycentrics, forcedBarycentrics);
                for (auto& stage : stages) if (stage.program == &result) stage.registeredImageViews = stageCaptures[programIndex].registeredViews.get();
                if (!rejected.empty()) return DrawVerdict::Rejected;
                require(result.pushConstants.size() == pushBytes, "patched program changed its push constant layout");
                ++stagesRecompiled;
            }
            fold(*programResults[0], direct);
            if (graphics.rectList && patched.contains(0)) buildRectList();
            snapshot();
            if (auto known = localDevice->KnownDrawRejection(graphics, stages)) {
                rejected = std::move(*known);
                return DrawVerdict::Rejected;
            }
            if (pipelined && pipelinedIndirect && record == lastDrawable && !gpuLock.owns_lock() && deferredLabels().labels.empty()) {
                runCaptureCheckHook();
                if (tail.queue != nullptr && capturedMemoryChanged(memory)) {
                    const RecaptureScope recapture;
                    return draw(*tail.queue, tail.packet, submission, tail.packetOffset, rejected);
                }
                phaseTiming.Phase(DrawRowVectors);
                auto writes = drawWriteRanges(graphics, stages);
                const auto commitQueue = submission.queue;
                const auto commitPacket = tail.packetOpcode;
                const auto epoch = DrawPipeline::EpochToken().load(std::memory_order_relaxed);
                const auto readOrder = Graphics::Recorder::ThreadReadOrder();
                auto commit = [this, readOrder, localDevice = std::move(localDevice), decode = std::move(decode), direct, stages = std::move(stages), snapshots = std::move(snapshots), commitQueue, commitPacket, epoch, borderColorTable, writablePrograms = std::move(writablePrograms), results = std::move(results), memory = std::move(memory), linked = std::move(linked), stageCaptures = std::move(stageCaptures), matched = std::move(matched), matchedRegions = std::move(matchedRegions), fresh = std::move(fresh), decodeReads = std::move(decodeReads), shaderMemory = std::move(shaderMemory), entry = std::move(entry), dataEntry = std::move(dataEntry), compiledStages = std::move(compiledStages), stageData = std::move(stageData)](const DrawStep& step) {
                    DrawPipeline::FollowEpoch(epoch);
                    GuestMemory::SetCurrentPacket(commitPacket, commitQueue);
                    const Graphics::Recorder::ReadOrderScope order(readOrder);
                    if (step.made != nullptr) {
                        *step.made = prepareDraw(localDevice, decode->state, direct, stages, snapshots, borderColorTable);
                        return;
                    }
                    commitDraw(localDevice, commitQueue, decode->state, direct, stages, snapshots, nullptr, {}, 0, nullptr, {}, 0, nullptr, borderColorTable, step.job);
                };
                auto held = std::make_shared<decltype(commit)>(std::move(commit));
                const auto job = postDrawPreparation(held);
                DrawPipeline::Queue0().Enqueue(DrawPipeline::CommitKind::IndirectDraw, drawCommit(held, job), std::move(writes));
                phaseTiming.Phase(DrawRowLockWait);
                countRecordWords();
                timing.Mark("draw_enqueued");
                return drawn();
            }
            drainBeforeInline();
            lockForDraw();
            if (!recordedOne) {
                runCaptureCheckHook();
                if (tail.queue != nullptr && capturedMemoryChanged(memory, snapshots)) {
                    gpuLock.unlock();
                    const RecaptureScope recapture;
                    return draw(*tail.queue, tail.packet, submission, tail.packetOffset, rejected);
                }
            }
            recordedOne = true;
            noteDrawWriters(stages, submission.queue);
            phaseTiming.Phase(DrawRowVectors);
            localDevice->Draw(graphics, direct, stages, snapshots, nullptr, tracePtr, 0, nullptr, borderColorTable);
            phaseTiming.Phase(DrawRowGraphics);
        }
        countRecordWords();
        timing.Mark("draw_and_resource_release");
        return drawn();
    }

    std::vector<std::shared_ptr<DispatchVariant>> recipeStages;
    if (registerKey && !drawParameters.indirect && !patchedStages && !graphics.stages.tessellationGeometry && Graphics::DrawRecipes()) {
        recipeStages.reserve(programs.size());
        for (std::size_t i = 0; i < programs.size(); ++i) recipeStages.push_back(drawHit ? (matched[i] != nullptr && matched[i]->donor != nullptr ? matched[i]->donor : matched[i]) : fresh[i]);
        if (std::all_of(recipeStages.begin(), recipeStages.end(), [](const std::shared_ptr<DispatchVariant>& variant) { return variant == nullptr; })) recipeStages.clear();
    }
    const auto recipeDonor = drawHit && entry != nullptr ? entry->donor : nullptr;
    std::shared_ptr<const DrawRecipe> recipe;
    if (drawHit && !recipeStages.empty()) {
        recipe = findDrawRecipe(drawKey, recipeStages, recipeDonor);
        if (recipe == nullptr) VulkanDevice::NoteDrawRecipeMiss(VulkanDevice::DrawRecipePrecheck::NoRecipe);
    }
    if (recipe == nullptr) {
        if (auto known = localDevice->KnownDrawRejection(graphics, stages)) {
            rejected = std::move(*known);
            return DrawVerdict::Rejected;
        }
    }
    if (static const bool nameVariants = std::getenv("APS5_PROFILE_GPU_DRAWS") != nullptr; nameVariants && stages.size() == programs.size()) {
        static std::mutex namedMutex;
        static std::set<std::uint64_t> named;
        std::lock_guard namedLock(namedMutex);
        for (std::size_t i = 0; i < stages.size(); ++i) {
            if (stages[i].program == nullptr || !named.insert(stages[i].program->variantId).second) continue;
            std::fprintf(stderr, "[drawvariant] 0x%llx stage %d code 0x%llx\n", static_cast<unsigned long long>(stages[i].program->variantId), static_cast<int>(stages[i].stage), static_cast<unsigned long long>(programs[i].binary.codeAddress));
        }
    }
    if (pipelined && (!drawParameters.indirect || pipelinedIndirect) && (tail.queue == nullptr || deferredLabels().labels.empty())) {
        runCaptureCheckHook();
        if (capturedMemoryChanged(memory)) {
            const RecaptureScope recapture;
            if (tail.queue != nullptr) return draw(*tail.queue, tail.packet, submission, tail.packetOffset, rejected);
            restartFinishedDraw(tail);
            return finishDraw(tail, timing);
        }
        phaseTiming.Phase(DrawRowVectors);
        auto writes = drawWriteRanges(graphics, stages);
        const auto commitQueue = submission.queue;
        const auto commitPacket = tail.packetOpcode;
        const auto epoch = DrawFinisher::OnFinisherThread() ? tail.epoch : DrawPipeline::EpochToken().load(std::memory_order_relaxed);
        auto reads = QueuedDrawReadRanges(drawParameters, stages);
        const auto readOrder = DrawFinisher::OnFinisherThread() ? tail.readOrder : Graphics::Recorder::ThreadReadOrder();
        auto contentKey = recipe == nullptr && DrawFinisher::OnFinisherThread() ? localDevice->DrawContentKey(decode->state, drawParameters, stages) : std::vector<std::uint32_t>{};
        const bool recipePending = recipe != nullptr;
        auto commit = [this, readOrder, contentKey = std::move(contentKey), localDevice = std::move(localDevice), decode = std::move(decode), drawParameters, stages = std::move(stages), snapshots = std::move(snapshots), recipe = std::move(recipe), recipeStages = std::move(recipeStages), drawKey, recipeDonor, shape = tail.shapeKey, commitQueue, commitPacket, epoch, borderColorTable, trace = trace, writablePrograms = std::move(writablePrograms), results = std::move(results), memory = std::move(memory), linked = std::move(linked), stageCaptures = std::move(stageCaptures), matched = std::move(matched), matchedRegions = std::move(matchedRegions), fresh = std::move(fresh), decodeReads = std::move(decodeReads), shaderMemory = std::move(shaderMemory), entry = std::move(entry), dataEntry = std::move(dataEntry), compiledStages = std::move(compiledStages), stageData = std::move(stageData)](const DrawStep& step) {
            DrawPipeline::FollowEpoch(epoch);
            GuestMemory::SetCurrentPacket(commitPacket, commitQueue);
            const Graphics::Recorder::ReadOrderScope order(readOrder);
            if (step.made != nullptr) {
                *step.made = prepareDraw(localDevice, decode->state, drawParameters, stages, snapshots, borderColorTable);
                return;
            }
            commitDraw(localDevice, commitQueue, decode->state, drawParameters, stages, snapshots, recipe, recipeStages, drawKey, recipeDonor, trace, shape, contentKey.empty() ? nullptr : &contentKey, borderColorTable, step.job);
        };
        auto held = std::make_shared<decltype(commit)>(std::move(commit));
        const auto job = recipePending ? nullptr : postDrawPreparation(held);
        DrawPipeline::Queue0().Enqueue(DrawPipeline::CommitKind::Draw, drawCommit(held, job), std::move(writes), 0, {}, std::move(reads), true);
        phaseTiming.Phase(DrawRowLockWait);
        timing.Mark("draw_enqueued");
        return drawn();
    }
    if (drawParameters.indirect) drainBeforeInline();
    lockForDraw();
    runCaptureCheckHook();
    if (tail.queue != nullptr && capturedMemoryChanged(memory, snapshots)) {
        gpuLock.unlock();
        const RecaptureScope recapture;
        return draw(*tail.queue, tail.packet, submission, tail.packetOffset, rejected);
    }
    noteDrawWriters(stages, submission.queue);
    phaseTiming.Phase(DrawRowVectors);
    if (recipe != nullptr) {
        if (localDevice->DrawFromRecipe(graphics, drawParameters, stages, snapshots, recipe, tracePtr) == RecipeOutcome::Recorded) {
            phaseTiming.Phase(DrawRowGraphics);
            timing.Mark("draw_and_resource_release");
            return drawn();
        }

        VulkanDevice::NoteRecipe(VulkanDevice::RecipeEvent::Restart, VulkanDevice::RecipeKind::Draw);
    }
    std::shared_ptr<const DrawRecipe> built;
    localDevice->Draw(graphics, drawParameters, stages, snapshots, recipeStages.empty() ? nullptr : &built, tracePtr, tail.shapeKey, nullptr, borderColorTable);
    phaseTiming.Phase(DrawRowGraphics);
    if (built != nullptr) attachDrawRecipe(drawKey, recipeStages, std::move(built), recipeDonor);
    timing.Mark("draw_and_resource_release");
    return drawn();
}

void Driver::restartFinishedDraw(DrawTail& tail) {
    using Stage = ShaderRecompiler::ShaderStage;
    using Role = ShaderRecompiler::ProgramRole;
    const auto changed = [](const DrawProgram& program) {
        return std::any_of(program.memory.begin(), program.memory.end(), [](const ShaderRecompiler::MemoryRegion& region) { return !region.bytes.empty() && GuestMemory::CompareMapped(region.guestAddress, region.bytes) != GuestMemory::Compare::Equal; });
    };
    if (std::any_of(tail.programs->begin(), tail.programs->end(), changed)) {
        if (tail.programs != &tail.writablePrograms) {
            tail.writablePrograms = *tail.programs;
            tail.programs = &tail.writablePrograms;
        }
        for (auto& program : tail.writablePrograms) {
            if (program.nullPixel || !changed(program)) continue;
            auto snapshot = ProgramSnapshot(*tail.submission->shaders, program.binary.codeAddress, {program.snapshot->type});
            if (snapshot == program.snapshot) continue;
            const auto& fresh = *snapshot;
            program.codeOffset = static_cast<std::size_t>((program.binary.codeAddress - fresh.codeAddress) / sizeof(std::uint32_t));
            program.binary.code = std::span(fresh.code).subspan(program.codeOffset);
            program.binary.headerAddress = fresh.headerAddress;
            program.binary.header = fresh.header;
            program.memory = {{{fresh.codeAddress, std::as_bytes(std::span(fresh.code))}, {fresh.headerAddress, fresh.header}}};
            if (fresh.header.empty()) NoteRawGraphicsDraw(fresh);
            program.snapshot = std::move(snapshot);
        }
    }
    if (tail.drawHit && !tail.userPatches.empty()) {
        if (verifyDrawRecipe()) {
            std::lock_guard cacheLock(drawCacheMutex);
            ++drawEntryCounters.restartPatchSkipped;
        } else {
            auto patched = std::make_shared<DrawDecode>(*tail.decode);
            for (const auto& patch : tail.userPatches) patched->programs[patch.program].userData[patch.index] = patch.value;
            tail.decode = std::move(patched);
        }
    }
    const auto& programs = *tail.programs;
    const auto& graphics = tail.decode->state;
    const auto& roles = tail.decode->roles;
    const auto count = programs.size();
    tail.drawParameters = tail.resolvedParameters;
    tail.memory.clear();
    AppendProgramMemory(tail.memory, programs);
    tail.results.clear();
    tail.compiledStages.clear();
    tail.stages.clear();
    tail.pushCursorBytes = 0;
    tail.programResults.assign(count, nullptr);
    tail.stageCaptures.assign(count, {});
    tail.matched.assign(count, nullptr);
    tail.matchedRegions.assign(count, {});
    tail.fresh.assign(count, nullptr);
    tail.recompiled.assign(count, false);
    tail.dataCandidates.assign(count, {});
    tail.reused.assign(count, false);
    tail.stageData.assign(count, {});
    tail.dataEntry = nullptr;
    tail.drawHit = false;
    tail.verifyHit = false;
    tail.patchedStages = false;
    for (std::size_t i = 0; i < count; ++i) {
        tail.decodeReads[i].clear();
        tail.vertexInfos[i].reset();
        const auto& program = programs[i];
        if (program.binary.stage == Stage::Fragment || roles[i] == Role::GeometryBack) continue;
        tail.vertexInfos[i] = DecodeOrderedVertexStageInfo(program.binary.header, program.binary.headerAddress, program.userData, tail.decodeReads[i], 8u - program.firstUserSgpr);
        if (!tail.vertexInfos[i]) continue;
        tail.vertexInfos[i]->paClVsOutCntl = PositionExportLayout(program.snapshot.get(), program.codeOffset, program.binary.code, tail.reg207, program.tailContinuation.get()) | graphics.layerExports | graphics.viewportExports;
        tail.vertexInfos[i]->depthRemapMode = graphics.depthRemap.mode;
        Graphics::ApplyPointSize(graphics, *tail.vertexInfos[i]);
    }
    tail.shaderMemory = std::make_unique<ShaderMemory>(tail.memory, &queryPendingWrite, &observePendingWrite, hookWaitCounter(), &QueryPendingSpan);
}

std::unique_ptr<Graphics::DrawAhead> Driver::prepareDraw(const std::shared_ptr<VulkanDevice>& localDevice, const Graphics::State& graphics, const Pm4::DrawParameters& drawParameters, std::span<const Graphics::CompiledShader> stages, std::span<const Graphics::GuestMemorySnapshot> snapshots, std::optional<std::uint64_t> borderColorTable) {
    const std::shared_lock deviceUse(deviceReplacement);
    if (localDevice == nullptr || device.Load() != localDevice) {
        Graphics::NoteDrawAheadMiss(Graphics::DrawAheadMiss::Device);
        return nullptr;
    }
    return localDevice->PrepareDraw(graphics, drawParameters, stages, snapshots, borderColorTable);
}

void Driver::commitDraw(std::shared_ptr<VulkanDevice> localDevice, std::uint32_t queue, const Graphics::State& graphics, const Pm4::DrawParameters& drawParameters, std::span<const Graphics::CompiledShader> stages, std::span<const Graphics::GuestMemorySnapshot> snapshots, const std::shared_ptr<const DrawRecipe>& recipe, const std::vector<std::shared_ptr<DispatchVariant>>& recipeStages, std::uint64_t drawKey, const std::shared_ptr<DrawEntry>& recipeDonor, VulkanDevice::DrawTraceContext trace, std::uint64_t shape, const std::vector<std::uint32_t>* contentKey, std::optional<std::uint64_t> borderColorTable, DrawPreparer::Job* preparing) {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    CommitProfile timing(profile);
    const auto* tracePtr = trace.token != 0 ? &trace : nullptr;
    if (localDevice != nullptr) localDevice->PrebuildGraphicsLibrariesOnFirstVisit(graphics.stages, stages);
    timing.Lap(CommitPrebuild);
    const bool settleHeld = Graphics::SettleInCommitHold();
    if (localDevice != nullptr && recipe == nullptr && !settleHeld) localDevice->SettleDrawTargetsUnlocked(graphics);
    timing.Lap(CommitSettle);
    const auto ahead = preparing != nullptr ? DrawPreparer::Claim(*preparing) : nullptr;
    timing.Lap(CommitClaim);
    if (Graphics::Recorder::DrawsWaitForStoringLeases()) Graphics::Recorder::WaitStoringLeasesBeforeDraw();
    timing.Lap(CommitSettle);
    GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Draw);
    std::unique_lock gpuLock(GuestMemory::GpuMutex());
    while (Graphics::Recorder::StoringLeaseWaitPending() && GuestMemory::GpuMutex().DepthOnThisThread() == 1) {
        timing.Lap(CommitMutexWait);
        gpuLock.unlock();
        Graphics::Recorder::WaitStoringLeasesBeforeDraw();
        timing.Lap(CommitSettle);
        GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Draw);
        gpuLock.lock();
    }
    if (localDevice != nullptr && recipe == nullptr && settleHeld) {
        timing.Lap(CommitMutexWait);
        localDevice->SettleDrawTargetsHeld(graphics);
        timing.Lap(CommitSettle);
    }
    if (localDevice != nullptr && DrawKeptBytesSettle()) {
        timing.Lap(CommitMutexWait);
        localDevice->SettleKeptBytesUnlocked(GuestMemory::GpuLockSite::Draw);
        timing.Lap(CommitKeptSettle);
    }
    timing.Locked();
    if (auto current = device.Load(); current != nullptr && current != localDevice) {
        localDevice = std::move(current);
        if (ahead != nullptr && !ahead->settled) {
            ahead->settled = true;
            Graphics::NoteDrawAheadMiss(Graphics::DrawAheadMiss::Device, ahead->prepareUs);
        }
    }
    struct SubmitDue {
        Driver& driver;
        const std::shared_ptr<VulkanDevice>& device;
        CommitProfile& timing;
        ~SubmitDue() noexcept(false) {
            if (std::uncaught_exceptions() != 0) return;
            timing.Lap(CommitHeldOther);
            driver.submitDueAfterCommit(device.get());
            timing.Lap(CommitSubmit);
        }
    } submitDue{*this, localDevice, timing};
    recordLabelsForPacket(localDevice.get(), queue);
    timing.Lap(CommitLabels);
    noteDrawWriters(stages, queue);
    timing.Lap(CommitNoteWriters);
    if (recipe != nullptr) {
        const auto outcome = localDevice->DrawFromRecipe(graphics, drawParameters, stages, snapshots, recipe, tracePtr);
        timing.Lap(CommitDeviceCall);
        timing.Recipe(outcome == RecipeOutcome::Recorded);
        if (outcome == RecipeOutcome::Recorded) return;
        VulkanDevice::NoteRecipe(VulkanDevice::RecipeEvent::Restart, VulkanDevice::RecipeKind::Draw);
    }
    std::shared_ptr<const DrawRecipe> built;
    localDevice->Draw(graphics, drawParameters, stages, snapshots, recipeStages.empty() ? nullptr : &built, tracePtr, shape, contentKey, borderColorTable, ahead.get());
    timing.Lap(CommitDeviceCall);
    if (built != nullptr) attachDrawRecipe(drawKey, recipeStages, std::move(built), recipeDonor);
    timing.Lap(CommitAttachRecipe);
}

}
