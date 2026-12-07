#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_DRAWAHEAD_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_DRAWAHEAD_HPP

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

namespace AgcDriver::Graphics {

class ShaderResources;
struct State;

enum class DrawAheadMiss : std::uint8_t { Context, Keyed, Unsuited, BorderColor, NoSpace, Dissolved, Threw, Full, Late, Slow, Unused, Device, Inputs, Unrecorded, Recorder, Registry, Pages, SpaceMoved, WrittenSince, Unbounded, Count };
inline constexpr std::size_t DrawAheadMissCount = static_cast<std::size_t>(DrawAheadMiss::Count);
const char* DrawAheadMissName(DrawAheadMiss miss);

struct DrawAheadInputs {
    const State* state = nullptr;
    const void* shaders = nullptr;
    std::size_t shaderCount = 0;
    const void* snapshots = nullptr;
    std::size_t snapshotCount = 0;
    const void* device = nullptr;
    std::optional<std::uint64_t> borderColorTable;
    std::uint64_t indexAddress = 0;
    std::uint64_t indexBytes = 0;
    bool operator==(const DrawAheadInputs&) const = default;
};

struct DrawAhead {
    DrawAhead() = default;
    DrawAhead(const DrawAhead&) = delete;
    DrawAhead& operator=(const DrawAhead&) = delete;
    ~DrawAhead();
    DrawAheadInputs inputs;
    std::shared_ptr<ShaderResources> resources;
    double prepareUs = 0;
    bool settled = false;
};

struct DrawAheadTotals {
    std::uint64_t posted = 0;
    std::uint64_t prepared = 0;
    std::uint64_t used = 0;
    std::uint64_t verified = 0;
    std::uint64_t verifySkipped = 0;
    std::uint64_t waits = 0;
    std::array<std::uint64_t, DrawAheadMissCount> misses{};
};

unsigned DrawAheadThreads();
bool DrawAheadVerify();
void NoteDrawAheadPosted();
void NoteDrawAheadPrepared(double us);
void NoteDrawAheadUsed(double preparedUs, double commitUs);
void NoteDrawAheadVerified(bool compared);
void NoteDrawAheadWait(double us);
void NoteDrawAheadMiss(DrawAheadMiss miss, double wastedUs = 0);
void NoteDrawHold(double us);
DrawAheadTotals DrawAheadCounts();

enum class DrawCommitStep : std::size_t { Validate, Vertex, Setup, ReadTarget, Prepare, Lookup, Resources, Pipeline, Record, Keep, Sync, WriteBack, Describe, PrepareDepth, HtileStoreBack, ResourcesAhead, ResourcesStageA, ResourcesImages, ResourcesUpload, ResourcesDescriptors, ResourcesStageBOther, PipelineChecks, PipelineLookup, PipelineFramebuffer, RecordSetup, RecordStoreFlushes, RecordBindless, RecordAccessLists, RecordLinearStores, RecordBindings, RecordPassStart, RecordPassOpen, RecordCommands, RecordPassLeave, Count };
inline constexpr std::size_t DrawCommitStepCount = static_cast<std::size_t>(DrawCommitStep::Count);
using DrawCommitSteps = std::array<double, DrawCommitStepCount>;

bool DrawCommitProfiling();
void AddDrawCommitStep(DrawCommitStep step, double us);
DrawCommitSteps TakeDrawCommitSteps();

class DrawCommitStepLap {
public:
    explicit DrawCommitStepLap(bool on) : on(on), last(on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}) {}
    void Lap(DrawCommitStep step) {
        if (!on) return;
        const auto now = std::chrono::steady_clock::now();
        AddDrawCommitStep(step, std::chrono::duration<double, std::micro>(now - last).count());
        last = now;
    }

private:
    bool on;
    std::chrono::steady_clock::time_point last;
};

class DrawCommitStepScope {
public:
    explicit DrawCommitStepScope(DrawCommitStep step, bool on = DrawCommitProfiling()) : step(step), on(on), start(on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}) {}
    DrawCommitStepScope(const DrawCommitStepScope&) = delete;
    DrawCommitStepScope& operator=(const DrawCommitStepScope&) = delete;
    ~DrawCommitStepScope() {
        if (on) AddDrawCommitStep(step, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
    }

private:
    DrawCommitStep step;
    bool on;
    std::chrono::steady_clock::time_point start;
};

}

#endif
