#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Draw.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestBufferMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/RuntimeSwitches.hpp"
#include "prx/libSceAgcDriver/Graphics/include/State.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Texture.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "../MeshGeometryFixture.hpp"
#include "Recompiler.hpp"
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
#include <vector>

namespace AgcDriver {

struct VulkanDeviceTestAccess {
    static Graphics::Context ContextOf(const VulkanDevice& device) { return device.graphicsContext(); }
};

}

namespace {

using namespace AgcDriver::Graphics;
using ShaderRecompiler::ShaderStage;
using IndirectDraw = AgcDriver::Pm4::DrawParameters::IndirectDraw;

constexpr std::uint32_t Width = 64;
constexpr std::uint32_t Height = 32;
constexpr std::size_t ColorBytes = static_cast<std::size_t>(Width) * Height * 4u;
constexpr std::size_t BlockBytes = 65536;
constexpr std::uint32_t NoLocation = 0x280u;
constexpr std::uint32_t VertexCount = 3;
constexpr int Rounds = 2;

alignas(256) constexpr std::array<std::uint32_t, 4> PixelCode{0x7e0e02f2u, 0xf800180fu, 0x07070707u, 0xbf810000u};

struct Vertex {
    std::array<float, 4> position;
    std::array<float, 4> color;
};

alignas(256) constexpr std::array<Vertex, VertexCount> LeftTriangle{{
    {{-0.9f, -0.9f, 0.5f, 1.0f}, {1.0f, 1.0f, 1.0f, 1.0f}}, {{-0.1f, -0.9f, 0.5f, 1.0f}, {1.0f, 1.0f, 1.0f, 1.0f}}, {{-0.9f, 0.9f, 0.5f, 1.0f}, {1.0f, 1.0f, 1.0f, 1.0f}}
}};
alignas(256) constexpr std::array<Vertex, VertexCount> RightTriangle{{
    {{0.9f, -0.9f, 0.5f, 1.0f}, {1.0f, 1.0f, 1.0f, 1.0f}}, {{0.9f, 0.9f, 0.5f, 1.0f}, {1.0f, 1.0f, 1.0f, 1.0f}}, {{0.1f, 0.9f, 0.5f, 1.0f}, {1.0f, 1.0f, 1.0f, 1.0f}}
}};

void Expect(bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error("keep render pass mesh: " + what);
}

class Block {
public:
    explicit Block(const Context& context) : context(context) {
#ifdef _WIN32
        memory = VirtualAlloc(nullptr, BlockBytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
        memory = std::aligned_alloc(65536, BlockBytes);
#endif
        Expect(memory != nullptr, "cannot allocate a guest block");
        std::memset(memory, 0, BlockBytes);
        GuestAllocations::Mutation().Add(memory, BlockBytes, true, true, true);
    }
    ~Block() {
        StorageTexture::FlushPending(Address(), BlockBytes, nullptr, "keep render pass mesh release");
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
    std::span<std::byte> Color() const { return {static_cast<std::byte*>(memory), ColorBytes}; }

private:
    const Context& context;
    void* memory = nullptr;
};

const ShaderRecompiler::MeshConfiguration Mesh{4u, 4u, 12u, 12u, 4u, 64u, 1024u, 0u, 4u};

struct Program {
    ShaderRecompiler::RecompileResult geometry;
    ShaderRecompiler::RecompileResult pixel;
    std::uint32_t geometryPush = 0;
};

Program Compile(const ShaderRecompiler::SpirvTarget& target, const std::array<Vertex, VertexCount>& vertices) {
    const auto address = reinterpret_cast<std::uintptr_t>(vertices.data());
    std::vector<std::uint32_t> userData(12u, 0u);
    userData[8] = static_cast<std::uint32_t>(address);
    userData[9] = static_cast<std::uint32_t>((address >> 32u) & 0xffffu) | (static_cast<std::uint32_t>(sizeof(Vertex)) << 16u);
    userData[10] = VertexCount;
    userData[11] = 0x01016facu;
    const auto& code = AgcDriver::Test::MeshGeometryCode;
    const std::array<ShaderRecompiler::MemoryRegion, 1> geometryMemory{{{reinterpret_cast<std::uintptr_t>(code.data()), std::as_bytes(std::span(code))}}};
    ShaderRecompiler::RecompileRequest geometry{
        {ShaderStage::Mesh, reinterpret_cast<std::uintptr_t>(code.data()), code, 0, {}},
        {64, 0, userData, std::nullopt, std::nullopt, ShaderRecompiler::ShaderVertexStageInfo{}, geometryMemory},
        target,
        {0, 0, 0, ShaderRecompiler::MeshDrawPushOffsetBytes}
    };
    geometry.graphics = ShaderRecompiler::GraphicsCompileContext{0, {}, Mesh, std::nullopt, {0u, VertexCount, 0u, 1u}};
    geometry.useCache = false;
    Program program;
    program.geometry = ShaderRecompiler::Recompile(geometry);
    program.geometryPush = static_cast<std::uint32_t>(program.geometry.pushConstants.size());
    ShaderRecompiler::ShaderPixelStageInfo pixel{};
    pixel.targetOutputMode[0] = 9;
    pixel.targetExportMapping.fill(0xe4u);
    const std::vector<std::uint32_t> pixelUserData(8, 0u);
    const std::array<ShaderRecompiler::MemoryRegion, 1> pixelMemory{{{reinterpret_cast<std::uintptr_t>(PixelCode.data()), std::as_bytes(std::span(PixelCode))}}};
    ShaderRecompiler::RecompileRequest fragment{
        {ShaderStage::Fragment, reinterpret_cast<std::uintptr_t>(PixelCode.data()), PixelCode, 0, {}},
        {64, 0, pixelUserData, std::nullopt, pixel, std::nullopt, pixelMemory},
        target,
        PixelPushLayout(program.geometryPush, target)
    };
    fragment.useCache = false;
    program.pixel = ShaderRecompiler::Recompile(fragment);
    return program;
}

void Draw(const Context& context, const ShaderRecompiler::SpirvTarget& target, const Program& program, std::span<std::byte> color, const std::optional<IndirectDraw>& indirect) {
    const std::array<CompiledShader, 2> shaders{{
        {ShaderStage::Mesh, &program.geometry, 0},
        {ShaderStage::Fragment, &program.pixel, PixelPushOffset(program.geometryPush, target)}
    }};
    State state{};
    state.stages = {ShaderPath::Geometry, 0x20u, 64, 64, Mesh, std::nullopt};
    state.color = {reinterpret_cast<std::uintptr_t>(color.data()), {Width, Height}, VK_FORMAT_R8G8B8A8_UNORM, color.size(), 0xe4u};
    state.colors = {state.color};
    state.hasColorTarget = true;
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
    AgcDriver::Pm4::DrawParameters draw{0, VertexCount, 0, 1, 0, false};
    draw.indirect = indirect;
    AgcDriver::Graphics::Draw(context, state, draw, shaders);
}

struct Outcome {
    bool continued = false;
    bool forced = false;
    IndirectDrawPath path = IndirectDrawPath::Count;
};

struct Fixture {
    const Context& context;
    const ShaderRecompiler::SpirvTarget& target;
    const Program& left;
    const Program& right;
    Recorder& recorder;
    IndirectDraw indirect;
};

Outcome Measure(const Fixture& fixture, std::span<std::byte> color) {
    Draw(fixture.context, fixture.target, fixture.left, color, std::nullopt);
    Expect(fixture.recorder.RenderPassOpen(), std::string("a direct mesh draw left no render pass open (recorder ") + (fixture.recorder.Idle() ? "idle" : "busy") + ")");
    const auto before = DrawPassTotals()[0];
    const auto breaksBefore = DrawPassBreaks();
    const auto pathsBefore = IndirectDrawCounts();
    Draw(fixture.context, fixture.target, fixture.right, color, fixture.indirect);
    const auto after = DrawPassTotals()[0];
    const auto breaksAfter = DrawPassBreaks();
    const auto pathsAfter = IndirectDrawCounts();
    Outcome outcome;
    outcome.continued = after.passesContinued == before.passesContinued + 1 && after.passesBegun == before.passesBegun;
    outcome.forced = breaksAfter[static_cast<std::size_t>(PassBreak::Forced)] != breaksBefore[static_cast<std::size_t>(PassBreak::Forced)];
    for (std::size_t path = 0; path < pathsAfter.size(); ++path) {
        if (pathsAfter[path] != pathsBefore[path]) outcome.path = static_cast<IndirectDrawPath>(path);
    }
    return outcome;
}

std::vector<std::byte> ReadBack(Recorder& recorder, std::span<std::byte> color) {
    recorder.Submit();
    recorder.Sync();
    StorageTexture::FlushPending(reinterpret_cast<std::uintptr_t>(color.data()), color.size(), nullptr, "keep render pass mesh readback");
    recorder.Submit();
    recorder.Sync();
    return {color.begin(), color.end()};
}

void CheckDrawn(const std::vector<std::byte>& image, const std::string& at) {
    std::uint32_t left = 0;
    std::uint32_t right = 0;
    for (std::uint32_t y = 0; y < Height; ++y) {
        for (std::uint32_t x = 0; x < Width; ++x) {
            const auto red = std::to_integer<unsigned>(image[(static_cast<std::size_t>(y) * Width + x) * 4u]);
            Expect(red == 0u || red == 255u, "pixel (" + std::to_string(x) + ", " + std::to_string(y) + ") is " + std::to_string(red) + ", neither cleared nor drawn" + at);
            if (red == 255u) ++(x < Width / 2u ? left : right);
        }
    }
    Expect(left >= 200u, "the direct mesh draws covered " + std::to_string(left) + " pixels of the left half, expected at least 200" + at);
    Expect(right >= 200u, "the indirect mesh draws covered " + std::to_string(right) + " pixels of the right half, expected at least 200" + at);
}

void SetEnvironment(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value != nullptr ? value : "");
#else
    if (value != nullptr) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

}

int main(int argc, char** argv) {
    const bool gpu = argc > 1 && std::string(argv[1]) == "--gpu";
    try {
        SetEnvironment("APS5_PROFILE_DRAW", "1");
        SetEnvironment("APS5_NO_SETTLED_INDIRECT_READ", gpu ? "1" : nullptr);
        SetEnvironment("APS5_NO_GPU_INDIRECT_DRAW", nullptr);
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        const auto target = device->Target();
        if (!target.mesh.has_value()) {
            std::puts("skipped, the device has no VK_EXT_mesh_shader");
            return VulkanTestSkipped;
        }
        if (device->DeviceName().starts_with("llvmpipe")) {
            std::puts("skipped, the device has no mesh shader compiler that handles these programs (llvmpipe)");
            return VulkanTestSkipped;
        }
        const auto context = AgcDriver::VulkanDeviceTestAccess::ContextOf(*device);
        if (context.hostImportAlignment == 0) {
            std::puts("skipped, host imports are unavailable, so no indirect mesh draw reads its records from an import");
            return VulkanTestSkipped;
        }
        Block block(context);
        std::vector<std::unique_ptr<Block>> colors;
        for (int index = 0; index < Rounds * 2; ++index) colors.push_back(std::make_unique<Block>(context));
        if (HostImportFor(context, block.Address(), BlockBytes) == nullptr) {
            std::puts("skipped, the argument block could not be imported");
            return VulkanTestSkipped;
        }
        for (const auto& color : colors) {
            if (HostImportFor(context, color->Address(), BlockBytes) == nullptr) {
                std::puts("skipped, a linear color target could not be imported, so it would not stay resident across draws");
                return VulkanTestSkipped;
            }
        }
        auto* words = block.Words();
        words[0] = VertexCount;
        words[1] = 1u;
        words[2] = 0u;
        words[3] = 0u;
        const auto left = Compile(target, LeftTriangle);
        const auto right = Compile(target, RightTriangle);
        device->WaitIdle();
        std::lock_guard gpuLock(AgcDriver::GuestMemory::GpuMutex());
        Recorder recorder(context);
        recorder.Activate();
        IndirectDraw indirect{block.Address(), 0x24u, 16u, 16u, 1u, false, 0u, NoLocation, NoLocation, NoLocation, false, 0u};
        indirect.vertexRule = IndirectDraw::Rule::Constant;
        indirect.instanceRule = IndirectDraw::Rule::Constant;
        indirect.vertexConstant = 0u;
        indirect.instanceConstant = 0u;
        const Fixture fixture{context, target, left, right, recorder, indirect};
        const auto expectedPath = gpu ? IndirectDrawPath::Gpu : IndirectDrawPath::Settled;
        const std::string pathName = IndirectDrawPathName(expectedPath);
        for (int round = 0; round < Rounds; ++round) {
            std::array<std::vector<std::byte>, 2> images;
            for (const bool keep : {false, true}) {
                const auto at = std::string(", switch ") + (keep ? "on" : "off") + ", round " + std::to_string(round + 1);
                RuntimeSwitches::Assign(RuntimeSwitch::KeepRenderPass, keep);
                const auto color = colors[static_cast<std::size_t>(round * 2 + (keep ? 1 : 0))]->Color();
                const auto prologuesBefore = Recorder::PrologueUses();
                const auto first = Measure(fixture, color);
                const auto hoisted = Recorder::PrologueUses() - prologuesBefore;
                Expect(first.path == expectedPath, "the indirect mesh draw did not take the " + pathName + " path" + at);
                if (!gpu) {
                    images[keep ? 1u : 0u] = ReadBack(recorder, color);
                    CheckDrawn(images[keep ? 1u : 0u], at);
                    if (!keep) {
                        Expect(!first.continued && first.forced, "the indirect mesh draw whose records the host read did not force a new pass" + at);
                        continue;
                    }
                    Expect(first.continued && !first.forced && hoisted == 0u, "the indirect mesh draw whose records the host read did not continue the open pass, or recorded work ahead of the batch" + at);
                    continue;
                }
                recorder.NotePendingWrite(block.Address(), 16u);
                const auto written = Measure(fixture, color);
                static_cast<void>(recorder.Commands());
                recorder.NotePendingWrite(block.Address(), 16u);
                const auto splitsBefore = Recorder::WriterSplits();
                recorder.SplitAfterWriter();
                const auto splits = Recorder::WriterSplits() - splitsBefore;
                const auto slotsBefore = Recorder::PrologueUses();
                const auto afterSplit = Measure(fixture, color);
                const auto slotted = Recorder::PrologueUses() - slotsBefore;
                Expect(written.path == IndirectDrawPath::Gpu && afterSplit.path == IndirectDrawPath::Gpu, "an indirect mesh draw did not take the GPU path" + at);
                images[keep ? 1u : 0u] = ReadBack(recorder, color);
                CheckDrawn(images[keep ? 1u : 0u], at);
                if (!keep) {
                    Expect(!first.continued && first.forced && !written.continued && written.forced && !afterSplit.continued && afterSplit.forced && hoisted == 0u && splits == 0u && slotted == 0u, "an indirect mesh draw whose mesh arguments the GPU computes did not force a new pass, or its argument dispatch was recorded ahead of the batch" + at);
                    continue;
                }
                Expect(first.continued && !first.forced && hoisted == 1u, "the indirect mesh draw whose records no earlier work of the batch writes did not have its argument dispatch recorded ahead of the batch and continue the open pass" + at);
                Expect(!written.continued && written.forced, "the indirect mesh draw whose records an earlier command of the batch writes did not force a new pass for its argument dispatch" + at);
                Expect(splits == 1u, "a write of the batch over records an indirect mesh draw read did not split the batch's command buffer after it" + at);
                Expect(afterSplit.continued && !afterSplit.forced && slotted == 1u, "the indirect mesh draw whose records were written before the split did not have its argument dispatch recorded in the split's slot and continue the open pass" + at);
            }
            Expect(images[0] == images[1], "the target drawn with the switch on differs from the target drawn with it off, round " + std::to_string(round + 1));
        }
        RuntimeSwitches::Assign(RuntimeSwitch::KeepRenderPass, false);
        std::puts(gpu ? "keep render pass mesh: under APS5_KEEP_RENDER_PASS an indirect mesh draw whose mesh arguments the GPU computes has the argument dispatch recorded ahead of the batch or in a writer split's slot and continues the open pass, unless its records are written earlier in the same command buffer, and draws the same pixels" : "keep render pass mesh: under APS5_KEEP_RENDER_PASS an indirect mesh draw whose records the host read continues the open pass and draws the same pixels");
        std::puts("keep render pass mesh tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        try { RuntimeSwitches::Assign(RuntimeSwitch::KeepRenderPass, false); } catch (...) {}
        return 1;
    }
}
