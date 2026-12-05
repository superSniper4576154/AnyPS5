#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_DRAWAHEAD_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_DRAWAHEAD_HPP

#include <array>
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

}

#endif
