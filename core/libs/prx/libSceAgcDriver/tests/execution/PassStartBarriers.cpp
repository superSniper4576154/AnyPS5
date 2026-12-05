#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Draw.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/RuntimeSwitches.hpp"
#include "DepthFastClearHarness.hpp"
#include "VulkanTestDevice.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>

namespace AgcDriver {

struct VulkanDeviceTestAccess {
    static Graphics::Context ContextOf(const VulkanDevice& device) { return device.graphicsContext(); }
};

}

namespace {

using namespace AgcDriver::Graphics;
using DepthFastClearHarness::Compile;
using DepthFastClearHarness::Height;
using DepthFastClearHarness::Shaders;
using DepthFastClearHarness::Triangles;
using DepthFastClearHarness::Width;
using ShaderRecompiler::ShaderStage;

constexpr std::size_t SurfaceBytes = 65536;
constexpr std::size_t ColorBytes = static_cast<std::size_t>(Width) * Height * 4u;

class Surface {
public:
    std::span<std::byte> Bytes() {
        void* pointer = storage.data();
        std::size_t space = storage.size();
        auto* aligned = static_cast<std::byte*>(std::align(SurfaceBytes, SurfaceBytes, pointer, space));
        Require(aligned != nullptr, "pass start barriers: cannot align the surface backing");
        return {aligned, SurfaceBytes};
    }

    std::uint64_t Address() { return reinterpret_cast<std::uintptr_t>(Bytes().data()); }

private:
    std::array<std::byte, SurfaceBytes * 2> storage{};
};

Surface Color{};
Surface Depth{};

void Expect(bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error("pass start barriers: " + what);
}

void Draw(const Context& context, AgcDriver::VulkanDevice& device, const Shaders& compiled) {
    const std::array<CompiledShader, 2> shaders{{
        {ShaderStage::Vertex, &compiled.vertex, 0},
        {ShaderStage::Fragment, &compiled.pixel, PixelPushOffset(compiled.vertexPush, device.Target())}
    }};
    State state{};
    state.stages = {ShaderPath::Vertex, 0u, 32u, 32u, std::nullopt, std::nullopt};
    state.color = {Color.Address(), {Width, Height}, VK_FORMAT_R8G8B8A8_UNORM, ColorBytes, 0xe4u};
    state.color.surfaceAddress = state.color.address;
    state.color.surfaceExtent = state.color.extent;
    state.color.tileMode = ColorTileMode::RenderTarget;
    state.colors = {state.color};
    state.hasColorTarget = true;
    state.depth = DepthTarget{Depth.Address(), 0, {Width, Height}, VK_FORMAT_D32_SFLOAT, 1.0f, 0, 0, false, 1};
    state.depthTest = true;
    state.depthWrite = true;
    state.depthCompare = VK_COMPARE_OP_LESS;
    state.renderExtent = {Width, Height};
    state.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    state.viewport = {0, static_cast<float>(Height), static_cast<float>(Width), -static_cast<float>(Height), 0, 1};
    state.negativeOneToOne = false;
    state.scissor = {{0, 0}, {Width, Height}};
    state.cullMode = VK_CULL_MODE_NONE;
    state.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    state.blend.colorWriteMask = 15;
    state.blends = {state.blend};
    state.blendConstants = {};
    const AgcDriver::Pm4::DrawParameters draw{0, static_cast<std::uint32_t>(Triangles().size()), 0, 1, 0, false};
    AgcDriver::Graphics::Draw(context, state, draw, shaders);
}

struct Round {
    std::uint64_t coveredBarriers = 0;
    std::uint64_t uncoveredBarriers = 0;
    bool passEndCovers = false;
};

std::uint64_t BarriersOfFreshPass(const Context& context, AgcDriver::VulkanDevice& device, const Shaders& shaders, const std::string& what) {
    const auto passes = DrawPassTotals()[0].passesBegun;
    const auto calls = Recorder::PipelineBarrierCalls();
    Draw(context, device, shaders);
    Expect(DrawPassTotals()[0].passesBegun == passes + 1, what + " did not begin a pass");
    return Recorder::PipelineBarrierCalls() - calls;
}

Round Measure(const Context& context, AgcDriver::VulkanDevice& device, const Shaders& shaders, Recorder& recorder, bool exact) {
    RuntimeSwitches::Assign(RuntimeSwitch::ExactBarriers, exact);
    const std::string mode = exact ? "switch on, " : "switch off, ";
    Round round;
    Draw(context, device, shaders);
    VkAccessFlags covered = 0;
    static_cast<void>(recorder.Commands(&covered));
    round.passEndCovers = (covered & Recorder::PassStartReads()) == Recorder::PassStartReads();
    recorder.MarkCovered(covered);
    round.coveredBarriers = BarriersOfFreshPass(context, device, shaders, mode + "a draw right after the pass-end barrier");
    static_cast<void>(recorder.Commands());
    round.uncoveredBarriers = BarriersOfFreshPass(context, device, shaders, mode + "a draw after a command that handed out the pass-end barrier's coverage");
    recorder.Submit();
    recorder.Sync();
    return round;
}

}

int main() {
    try {
#ifdef _WIN32
        _putenv_s("APS5_PROFILE_DRAW", "1");
#else
        setenv("APS5_PROFILE_DRAW", "1", 1);
#endif
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        const auto context = AgcDriver::VulkanDeviceTestAccess::ContextOf(*device);
        const auto shaders = Compile(*device);
        device->WaitIdle();
        std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
        Recorder recorder(context);
        recorder.Activate();
        for (int repeat = 0; repeat < 2; ++repeat) {
            const auto off = Measure(context, *device, shaders, recorder, false);
            const auto on = Measure(context, *device, shaders, recorder, true);
            const auto at = ", round " + std::to_string(repeat + 1);
            Expect(off.coveredBarriers != 0, "no vkCmdPipelineBarrier call was counted for a fresh pass" + at);
            Expect(!off.passEndCovers, "with the switch off the pass-end barrier claims to cover the pass-start accesses" + at);
            Expect(on.passEndCovers, "with the switch on the pass-end barrier does not cover the pass-start accesses" + at);
            Expect(off.coveredBarriers == off.uncoveredBarriers, "with the switch off a covered fresh pass recorded " + std::to_string(off.coveredBarriers) + " barriers, an uncovered one " + std::to_string(off.uncoveredBarriers) + at);
            Expect(on.uncoveredBarriers == off.uncoveredBarriers, "with the switch on a fresh pass after a command that took the coverage recorded " + std::to_string(on.uncoveredBarriers) + " barriers, expected " + std::to_string(off.uncoveredBarriers) + at);
            Expect(on.coveredBarriers + 1 == off.coveredBarriers, "with the switch on a fresh pass right after the pass-end barrier recorded " + std::to_string(on.coveredBarriers) + " barriers, expected one fewer than " + std::to_string(off.coveredBarriers) + at);
        }
        RuntimeSwitches::Assign(RuntimeSwitch::ExactBarriers, false);
        std::puts("pass start barriers: a fresh pass right after a covering barrier records no pass-start barrier under APS5_EXACT_BARRIERS");
        std::puts("pass start barriers tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        try { RuntimeSwitches::Assign(RuntimeSwitch::ExactBarriers, false); } catch (...) {}
        return 1;
    }
}
