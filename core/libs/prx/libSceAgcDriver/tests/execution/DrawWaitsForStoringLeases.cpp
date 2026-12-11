#include "VulkanTestDevice.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/BufferPool.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Resources.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <mutex>

namespace {

namespace Graphics = AgcDriver::Graphics;
using Graphics::Require;

constexpr VkDeviceSize Bytes = 4096;
constexpr std::uint32_t Pattern = 0x5a5a5a5au;

bool Filled(Graphics::Buffer& buffer) {
    buffer.Invalidate();
    const auto bytes = buffer.Bytes();
    return std::all_of(bytes.begin(), bytes.end(), [](std::byte value) { return value == std::byte{0x5a}; });
}

void Run(Graphics::Context& context) {
    Require(Graphics::Recorder::DrawsWaitForStoringLeases(), "draw waits for storing leases: APS5_DRAW_WAITS_FOR_STORING_LEASES did not take effect");
    context.bufferPool = std::make_shared<Graphics::BufferPool>(context);
    auto target = std::make_unique<Graphics::Buffer>(context, Bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    std::fill(target->Bytes().begin(), target->Bytes().end(), std::byte{0});
    {
        Graphics::Recorder recorder(context, true);
        recorder.Activate();
        if (!recorder.HasTimeline()) {
            std::puts("skipped, the device has no timeline semaphores");
            return;
        }
        const auto commands = recorder.Commands();
        context.Function<PFN_vkCmdFillBuffer>("vkCmdFillBuffer")(commands, target->Handle(), 0, Bytes, Pattern);
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        context.Function<PFN_vkCmdPipelineBarrier>("vkCmdPipelineBarrier")(commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
        const auto submitted = recorder.Submissions();
        const auto waits = Graphics::Recorder::StoringLeaseWaits();
        Graphics::Recorder::NoteStoringLease(recorder.OpenSerial());
        Require(recorder.Submissions() == submitted && !Filled(*target), "draw waits for storing leases: the writer's batch ran before any draw asked for it");
        Graphics::Recorder::WaitStoringLeasesBeforeDraw();
        Require(recorder.Submissions() == submitted + 1, "draw waits for storing leases: the draw did not submit the open batch holding the address-based writer");
        Require(Graphics::Recorder::StoringLeaseWaits() == waits + 1, "draw waits for storing leases: the draw did not wait for the writer");
        Require(Filled(*target), "draw waits for storing leases: the writer's results were not in memory when the draw's resources were resolved");
        Graphics::Recorder::WaitStoringLeasesBeforeDraw();
        Require(Graphics::Recorder::StoringLeaseWaits() == waits + 1 && recorder.Submissions() == submitted + 1, "draw waits for storing leases: a second draw waited again for a writer already finished");
        recorder.Sync();
    }
    target.reset();
    context.bufferPool.reset();
    std::puts("draw waits for storing leases tests passed");
}

}

int main() {
    try {
#ifdef _WIN32
        _putenv_s("APS5_DRAW_WAITS_FOR_STORING_LEASES", "1");
#else
        setenv("APS5_DRAW_WAITS_FOR_STORING_LEASES", "1", 1);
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
