#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Draw.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestBufferMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/RuntimeSwitches.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "DepthFastClearHarness.hpp"
#include "VulkanTestDevice.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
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
using IndirectDraw = AgcDriver::Pm4::DrawParameters::IndirectDraw;

constexpr std::size_t SurfaceBytes = 65536;
constexpr std::size_t ColorBytes = static_cast<std::size_t>(Width) * Height * 4u;
constexpr std::size_t BlockBytes = 65536;
constexpr std::size_t CountOffset = 256;
constexpr std::uint32_t NoLocation = 0x280u;

class Surface {
public:
    std::span<std::byte> Bytes() {
        void* pointer = storage.data();
        std::size_t space = storage.size();
        auto* aligned = static_cast<std::byte*>(std::align(SurfaceBytes, SurfaceBytes, pointer, space));
        Require(aligned != nullptr, "keep render pass indirect: cannot align the surface backing");
        return {aligned, SurfaceBytes};
    }

    std::uint64_t Address() { return reinterpret_cast<std::uintptr_t>(Bytes().data()); }

private:
    std::array<std::byte, SurfaceBytes * 2> storage{};
};

Surface Color{};
Surface Depth{};

class Block {
public:
    explicit Block(const Context& context) : context(context) {
#ifdef _WIN32
        memory = VirtualAlloc(nullptr, BlockBytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
        memory = std::aligned_alloc(65536, BlockBytes);
#endif
        Require(memory != nullptr, "keep render pass indirect: cannot allocate the argument block");
        std::memset(memory, 0, BlockBytes);
        GuestAllocations::Mutation().Add(memory, BlockBytes, true, true, true);
    }
    ~Block() {
        GuestAllocations::Mutation().Remove(memory);
        HostImportFor(context, Address(), BlockBytes);
#ifdef _WIN32
        VirtualFree(memory, 0, MEM_RELEASE);
#else
        std::free(memory);
#endif
    }
    Block(const Block&) = delete;
    Block& operator=(const Block&) = delete;

    std::uint64_t Address() const { return reinterpret_cast<std::uintptr_t>(memory); }
    std::uint32_t* Words() const { return static_cast<std::uint32_t*>(memory); }

private:
    const Context& context;
    void* memory = nullptr;
};

void Expect(bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error("keep render pass indirect: " + what);
}

void Draw(const Context& context, AgcDriver::VulkanDevice& device, const Shaders& compiled, const std::optional<IndirectDraw>& indirect) {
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
    state.depthCompare = VK_COMPARE_OP_LESS_OR_EQUAL;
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
    AgcDriver::Pm4::DrawParameters draw{0, static_cast<std::uint32_t>(Triangles().size()), 0, 1, 0, false};
    draw.indirect = indirect;
    AgcDriver::Graphics::Draw(context, state, draw, shaders);
}

IndirectDraw Arguments(const Block& block, bool countIndirect, IndirectDraw::Rule vertexRule) {
    IndirectDraw indirect{block.Address(), countIndirect ? 0x2cu : 0x24u, 16u, 16u, 1u, countIndirect, countIndirect ? block.Address() + CountOffset : 0u, NoLocation, NoLocation, NoLocation, false, 0u};
    indirect.vertexRule = vertexRule;
    indirect.instanceRule = IndirectDraw::Rule::InPlace;
    indirect.vertexConstant = 0u;
    indirect.instanceConstant = 0u;
    return indirect;
}

struct Outcome {
    bool continued = false;
    bool forced = false;
    bool gpu = false;
};

Outcome Measure(const Context& context, AgcDriver::VulkanDevice& device, const Shaders& shaders, Recorder& recorder, const IndirectDraw& indirect) {
    Draw(context, device, shaders, std::nullopt);
    Expect(recorder.RenderPassOpen(), "a draw left no render pass open");
    const auto before = DrawPassTotals()[0];
    const auto breaksBefore = DrawPassBreaks();
    const auto pathsBefore = IndirectDrawCounts();
    Draw(context, device, shaders, indirect);
    const auto after = DrawPassTotals()[0];
    const auto breaksAfter = DrawPassBreaks();
    const auto pathsAfter = IndirectDrawCounts();
    Outcome outcome;
    outcome.continued = after.passesContinued == before.passesContinued + 1 && after.passesBegun == before.passesBegun;
    outcome.forced = breaksAfter[static_cast<std::size_t>(PassBreak::Forced)] != breaksBefore[static_cast<std::size_t>(PassBreak::Forced)];
    const auto gpu = static_cast<std::size_t>(IndirectDrawPath::Gpu);
    outcome.gpu = pathsAfter[gpu] != pathsBefore[gpu];
    return outcome;
}

}

int main() {
    try {
#ifdef _WIN32
        _putenv_s("APS5_PROFILE_DRAW", "1");
        _putenv_s("APS5_NO_SETTLED_INDIRECT_READ", "1");
#else
        setenv("APS5_PROFILE_DRAW", "1", 1);
        setenv("APS5_NO_SETTLED_INDIRECT_READ", "1", 1);
#endif
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        const auto context = AgcDriver::VulkanDeviceTestAccess::ContextOf(*device);
        if (context.hostImportAlignment == 0) {
            std::puts("skipped, host imports are unavailable, so no indirect draw reads its records on the GPU");
            return VulkanTestSkipped;
        }
        Block block(context);
        if (HostImportFor(context, block.Address(), BlockBytes) == nullptr) {
            std::puts("skipped, the argument block could not be imported");
            return VulkanTestSkipped;
        }
        const auto writeRecords = [&] {
            auto* words = block.Words();
            words[0] = static_cast<std::uint32_t>(Triangles().size());
            words[1] = 1u;
            words[2] = 0u;
            words[3] = 0u;
            words[CountOffset / 4u] = 1u;
        };
        const bool countDraws = context.drawIndirectCount;
        const auto shaders = Compile(*device);
        device->WaitIdle();
        std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
        Recorder recorder(context);
        recorder.Activate();
        const auto snapshot = Arguments(block, false, IndirectDraw::Rule::InPlace);
        const auto inPlace = Arguments(block, true, IndirectDraw::Rule::InPlace);
        const auto rewritten = Arguments(block, true, IndirectDraw::Rule::Constant);
        for (int repeat = 0; repeat < 2; ++repeat) {
            const auto at = ", round " + std::to_string(repeat + 1);
            for (const bool keep : {false, true}) {
                RuntimeSwitches::Assign(RuntimeSwitch::KeepRenderPass, keep);
                writeRecords();
                const auto copied = Measure(context, *device, shaders, recorder, snapshot);
                Expect(copied.gpu, "the indirect draw whose records the host can copy did not take the GPU path" + at);
                std::optional<Outcome> read;
                std::optional<Outcome> scratch;
                std::optional<Outcome> written;
                std::optional<Outcome> afterSplit;
                std::uint64_t hoisted = 0;
                std::uint64_t splits = 0;
                std::uint64_t slotted = 0;
                if (countDraws) {
                    read = Measure(context, *device, shaders, recorder, inPlace);
                    const auto prologuesBefore = Recorder::PrologueUses();
                    scratch = Measure(context, *device, shaders, recorder, rewritten);
                    hoisted = Recorder::PrologueUses() - prologuesBefore;
                    recorder.NotePendingWrite(block.Address(), 16u);
                    written = Measure(context, *device, shaders, recorder, rewritten);
                    static_cast<void>(recorder.Commands());
                    recorder.NotePendingWrite(block.Address(), 16u);
                    const auto splitsBefore = Recorder::WriterSplits();
                    recorder.SplitAfterWriter();
                    splits = Recorder::WriterSplits() - splitsBefore;
                    const auto slotsBefore = Recorder::PrologueUses();
                    afterSplit = Measure(context, *device, shaders, recorder, rewritten);
                    slotted = Recorder::PrologueUses() - slotsBefore;
                    Expect(read->gpu && scratch->gpu && written->gpu && afterSplit->gpu, "a count-indirect draw did not take the GPU path" + at);
                }
                recorder.Submit();
                recorder.Sync();
                if (!keep) {
                    Expect(!copied.continued && copied.forced, "with the switch off the indirect draw with copied records did not force a new pass" + at);
                    if (countDraws) Expect(!read->continued && read->forced && !scratch->continued && scratch->forced && !written->continued && written->forced && !afterSplit->continued && afterSplit->forced && hoisted == 0u && splits == 0u && slotted == 0u, "with the switch off a count-indirect draw did not force a new pass, or its rewrite was recorded ahead of the batch" + at);
                    continue;
                }
                Expect(copied.continued, "with the switch on the indirect draw whose records the host copied did not continue the open pass" + at);
                if (countDraws) {
                    Expect(read->continued, "with the switch on the count-indirect draw that reads its records in place did not continue the open pass" + at);
                    Expect(scratch->continued && hoisted == 1u, "with the switch on the count-indirect draw whose records no earlier work of the batch writes was not rewritten ahead of the batch and kept in the open pass" + at);
                    Expect(!written->continued && written->forced, "with the switch on the count-indirect draw whose records an earlier command of the batch writes did not force a new pass for its rewrite" + at);
                    Expect(splits == 1u, "with the switch on a write of the batch over records an indirect draw read did not split the batch's command buffer after it" + at);
                    Expect(afterSplit->continued && slotted == 1u, "with the switch on the count-indirect draw whose records were written before the split was not rewritten in the split's slot and kept in the open pass" + at);
                }
            }
        }
        RuntimeSwitches::Assign(RuntimeSwitch::KeepRenderPass, false);
        if (!countDraws) std::puts("keep render pass indirect: the count-indirect cases were skipped, the device lacks VK_KHR_draw_indirect_count");
        std::puts("keep render pass indirect: under APS5_KEEP_RENDER_PASS a GPU indirect draw continues the open pass unless its records are rewritten on the GPU after an earlier write of the same batch");
        std::puts("keep render pass indirect tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        try { RuntimeSwitches::Assign(RuntimeSwitch::KeepRenderPass, false); } catch (...) {}
        return 1;
    }
}
