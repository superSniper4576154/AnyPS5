#include "VulkanTestDevice.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/BufferPool.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Resources.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <mutex>
#include <utility>

namespace {

namespace Graphics = AgcDriver::Graphics;
using Graphics::Require;
using Range = std::pair<std::uint64_t, std::uint64_t>;

constexpr VkDeviceSize Bytes = 4096;
constexpr std::uint32_t Pattern = 0x5a5a5a5au;

bool Filled(Graphics::Buffer& buffer) {
    buffer.Invalidate();
    const auto bytes = buffer.Bytes();
    return std::all_of(bytes.begin(), bytes.end(), [](std::byte value) { return value == std::byte{0x5a}; });
}

void RecordFill(Graphics::Context& context, Graphics::Recorder& recorder, Graphics::Buffer& target) {
    std::fill(target.Bytes().begin(), target.Bytes().end(), std::byte{0});
    const auto commands = recorder.Commands();
    context.Function<PFN_vkCmdFillBuffer>("vkCmdFillBuffer")(commands, target.Handle(), 0, Bytes, Pattern);
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    context.Function<PFN_vkCmdPipelineBarrier>("vkCmdPipelineBarrier")(commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

void Run(Graphics::Context& context) {
    Require(Graphics::Recorder::NarrowStoringLeaseWaits(), "overlapping storing leases: APS5_DRAW_WAITS_FOR_STORING_LEASES=overlap did not take effect");
    context.bufferPool = std::make_shared<Graphics::BufferPool>(context);
    auto target = std::make_unique<Graphics::Buffer>(context, Bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    {
        Graphics::Recorder recorder(context, true);
        recorder.Activate();
        if (!recorder.HasTimeline()) {
            std::puts("skipped, the device has no timeline semaphores");
            return;
        }
        RecordFill(context, recorder, *target);
        const std::array<Range, 1> written{{{0x10000, 0x11000}}};
        const std::array<Range, 2> apart{{{0x8000, 0x10000}, {0x11000, 0x12000}}};
        const std::array<Range, 1> inside{{{0x10800, 0x10900}}};
        const auto submitted = recorder.Submissions();
        const auto waits = Graphics::Recorder::StoringLeaseWaits();
        Graphics::Recorder::NoteStoringLease(recorder.OpenSerial(), 1, written, false);
        Require(!Graphics::Recorder::StoringLeaseWaitPending(), "overlapping storing leases: the overlap mode armed the every-draw wait");
        Graphics::Recorder::WaitStoringLeasesOverlapping(apart, false);
        Require(recorder.Submissions() == submitted && Graphics::Recorder::StoringLeaseWaits() == waits && !Filled(*target), "overlapping storing leases: a draw reading only ranges next to the writer's waited for it");
        Graphics::Recorder::WaitStoringLeasesOverlapping(inside, false);
        Require(recorder.Submissions() == submitted + 1 && Graphics::Recorder::StoringLeaseWaits() == waits + 1, "overlapping storing leases: a draw reading inside the writer's range did not submit and wait for it");
        Require(Filled(*target), "overlapping storing leases: the writer's results were not in memory when the reading draw went on");
        Graphics::Recorder::WaitStoringLeasesOverlapping(inside, false);
        Require(Graphics::Recorder::StoringLeaseWaits() == waits + 1, "overlapping storing leases: a second draw waited again for a writer already finished");

        RecordFill(context, recorder, *target);
        Graphics::Recorder::NoteStoringLease(recorder.OpenSerial(), 2, {}, true);
        Graphics::Recorder::WaitStoringLeasesOverlapping(apart, false);
        Require(Graphics::Recorder::StoringLeaseWaits() == waits + 2 && Filled(*target), "overlapping storing leases: a draw did not wait for a writer whose ranges are unknown");

        RecordFill(context, recorder, *target);
        Graphics::Recorder::NoteStoringLease(recorder.OpenSerial(), 3, written, false);
        Graphics::Recorder::WaitStoringLeasesOverlapping({}, true);
        Require(Graphics::Recorder::StoringLeaseWaits() == waits + 3 && Filled(*target), "overlapping storing leases: an address-based draw did not wait for a pending writer");
        recorder.Sync();
    }
    target.reset();
    context.bufferPool.reset();
    std::puts("draw waits for overlapping storing leases tests passed");
}

}

int main() {
    try {
#ifdef _WIN32
        _putenv_s("APS5_DRAW_WAITS_FOR_STORING_LEASES", "overlap");
#else
        setenv("APS5_DRAW_WAITS_FOR_STORING_LEASES", "overlap", 1);
#endif
        auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        auto context = device->graphicsContext();
        Run(context);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
