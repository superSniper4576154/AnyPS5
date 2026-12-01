#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_GPUPROFILE_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_GPUPROFILE_HPP

#include <cstdint>
#include <span>

namespace AgcDriver::Graphics::GpuProfile {

struct Range {
    std::uint64_t key = 0;
    std::uint64_t tag = 0;
    std::uint32_t queue = 0xffffffffu;
    std::uint64_t bytes = 0;
    std::uint64_t beginTicks = 0;
    std::uint64_t ticks = 0;
};

struct Batch {
    std::uint64_t serial = 0;
    std::uint32_t queue = 0xffffffffu;
    bool spanned = false;
    std::uint64_t beginTicks = 0;
    std::uint64_t spanTicks = 0;
    std::uint64_t coveredTicks = 0;
    double period = 1.0;
};

void AddBatch(const Batch& batch, std::span<const Range> ranges);
void NoteUnreadBatch();
void Report();

}

#endif
