#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/BindlessTable.hpp"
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
        Require(aligned != nullptr, "keep render pass: cannot align the surface backing");
        return {aligned, SurfaceBytes};
    }

    std::uint64_t Address() { return reinterpret_cast<std::uintptr_t>(Bytes().data()); }

private:
    std::array<std::byte, SurfaceBytes * 2> storage{};
};

Surface Color{};
Surface Depth{};

void Expect(bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error("keep render pass: " + what);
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
    bool openAfterFirst = true;
    bool openAfterUnchanged = false;
    bool continued = false;
    bool openAfterChanged = true;
};

Round Measure(const Context& context, AgcDriver::VulkanDevice& device, const Shaders& shaders, Recorder& recorder, BindlessTable& table, bool keep, std::uint32_t round) {
    RuntimeSwitches::Assign(RuntimeSwitch::KeepRenderPass, keep);
    Round result;
    Draw(context, device, shaders);
    Expect(recorder.RenderPassOpen(), "a draw left no render pass open");
    table.Publish(recorder);
    result.openAfterFirst = recorder.RenderPassOpen();
    Draw(context, device, shaders);
    table.Publish(recorder);
    result.openAfterUnchanged = recorder.RenderPassOpen();
    const auto before = DrawPassTotals()[0];
    Draw(context, device, shaders);
    const auto after = DrawPassTotals()[0];
    result.continued = after.passesContinued == before.passesContinued + 1 && after.passesBegun == before.passesBegun;
    BindlessTable::Key key{};
    key[0] = 0x4b505200u + round;
    key[1] = keep ? 1u : 2u;
    static_cast<void>(table.Insert(key, DeviceImageValue{0u, 1u, 0u, 0u}));
    table.Publish(recorder);
    result.openAfterChanged = recorder.RenderPassOpen();
    recorder.Submit();
    recorder.Sync();
    return result;
}

}

int main() {
    try {
#ifdef _WIN32
        _putenv_s("APS5_BINDLESS_IMAGES", "1");
        _putenv_s("APS5_PROFILE_DRAW", "1");
#else
        setenv("APS5_BINDLESS_IMAGES", "1", 1);
        setenv("APS5_PROFILE_DRAW", "1", 1);
#endif
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        const auto context = AgcDriver::VulkanDeviceTestAccess::ContextOf(*device);
        if (context.bindlessTable == nullptr) {
            std::puts("skipped, the device has no bindless table");
            return VulkanTestSkipped;
        }
        const auto shaders = Compile(*device);
        device->WaitIdle();
        std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
        Recorder recorder(context);
        recorder.Activate();
        std::uint32_t round = 0;
        for (int repeat = 0; repeat < 2; ++repeat) {
            const auto off = Measure(context, *device, shaders, recorder, *context.bindlessTable, false, round++);
            const auto on = Measure(context, *device, shaders, recorder, *context.bindlessTable, true, round++);
            const auto at = ", round " + std::to_string(repeat + 1);
            Expect(!off.openAfterFirst && !on.openAfterFirst, "the first publication of a batch, which records the ring header, left the render pass open" + at);
            Expect(!off.openAfterUnchanged && !off.continued, "with the switch off a publication with nothing to record left the render pass open" + at);
            Expect(on.openAfterUnchanged, "with the switch on a publication with nothing to record ended the render pass" + at);
            Expect(on.continued, "with the switch on the draw after a publication with nothing to record did not continue the open pass" + at);
            Expect(!off.openAfterChanged && !on.openAfterChanged, "a publication that updates the table left the render pass open" + at);
        }
        RuntimeSwitches::Assign(RuntimeSwitch::KeepRenderPass, false);
        std::puts("keep render pass: a bindless publication with nothing to record keeps the open pass under APS5_KEEP_RENDER_PASS, one that records ends it");
        std::puts("keep render pass tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        try { RuntimeSwitches::Assign(RuntimeSwitch::KeepRenderPass, false); } catch (...) {}
        return 1;
    }
}
