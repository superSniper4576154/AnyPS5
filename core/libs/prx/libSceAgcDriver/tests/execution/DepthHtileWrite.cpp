#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/DepthSurface.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "DepthFastClearHarness.hpp"
#include "VulkanTestDevice.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <string>
#include <vector>

namespace {

using DepthFastClearHarness::Compile;
using DepthFastClearHarness::Covered;
using DepthFastClearHarness::Draw;
using DepthFastClearHarness::DrawOptions;
using DepthFastClearHarness::Height;
using DepthFastClearHarness::HtileBytes;
using DepthFastClearHarness::Require;
using DepthFastClearHarness::Surface;
using DepthFastClearHarness::Width;

constexpr std::size_t Tiles = HtileBytes / 4u;
constexpr VkExtent2D InitialExtent{1024, 1024};
constexpr std::size_t InitialPixels = static_cast<std::size_t>(InitialExtent.width) * InitialExtent.height;
constexpr std::size_t InitialHtileBytes = 2u * 32768u;
constexpr std::size_t PlaneBytes = 64u * 1024u;

alignas(4096) std::array<float, InitialPixels> InitialDepth{};
alignas(4096) std::array<std::uint8_t, InitialPixels> InitialStencil{};
alignas(4096) std::array<std::byte, InitialPixels * 4u> InitialColor{};
alignas(256) std::array<std::uint32_t, InitialHtileBytes / 4u> InitialHtile{};


alignas(4096) std::array<float, PlaneBytes / sizeof(float)> Depth{};
alignas(4096) std::array<float, PlaneBytes / sizeof(float)> StencilDepth{};
alignas(4096) std::array<std::uint8_t, PlaneBytes> Stencil{};
alignas(256) std::array<std::uint32_t, HtileBytes / 4u> Htile{};

void Fill(std::uint32_t word, std::size_t count = Tiles) {
    std::fill_n(Htile.begin(), count, word);
}

bool Holds(std::uint32_t word) {
    return std::all_of(Htile.begin(), Htile.begin() + Tiles, [&](std::uint32_t value) { return value == word; });
}

DrawOptions StencilDraw(VkCompareOp compare, std::uint32_t reference, VkStencilOp op) {
    DrawOptions options;
    options.depthTest = false;
    options.stencilTest = true;
    options.stencil = {op, op, op, compare, 0xffu, op == VK_STENCIL_OP_KEEP ? 0u : 0xffu, reference};
    return options;
}

class RegisteredBlock {
public:
    static constexpr std::size_t Bytes = 65536;

    RegisteredBlock() {
#ifdef _WIN32
        block = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, Bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
        block = static_cast<std::uint8_t*>(std::aligned_alloc(Bytes, Bytes));
#endif
        Require(block != nullptr, "depth HTILE write: cannot allocate a guest block");
        std::memset(block, 0, Bytes);
        GuestAllocations::Mutation().Add(block, Bytes, true, true, true);
    }

    RegisteredBlock(const RegisteredBlock&) = delete;
    RegisteredBlock& operator=(const RegisteredBlock&) = delete;

    std::uint32_t* Words() const { return reinterpret_cast<std::uint32_t*>(block); }
    std::uint64_t Address() const { return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(block)); }

private:
    std::uint8_t* block = nullptr;
};

constexpr std::uint32_t Described = 0x44444444u;
constexpr std::uint32_t DescribedLanes = 64;
constexpr std::uint32_t AddressStoreOffset = 0x100u;
constexpr std::uint32_t AddressStoreTarget = 0x40u;
constexpr std::uint32_t RawBufferWord3 = 0x31016facu;
alignas(256) constexpr std::array<std::uint32_t, 10> DeclaredHtileStoreCode{0x34020082u, 0x7e0402ffu, Described, 0xe0701000u, 0x80010201u, 0x7e000208u, 0x7e020209u, 0xdc708100u, 0x007d0200u, 0xbf810000u};

ShaderRecompiler::RecompileResult CompileDeclaredHtileStore(AgcDriver::VulkanDevice& device, std::uint64_t htile, std::size_t htileBytes) {
    std::vector<std::uint32_t> userData(10, 0u);
    userData[4] = static_cast<std::uint32_t>(htile);
    userData[5] = static_cast<std::uint32_t>((htile >> 32u) & 0xffffu);
    userData[6] = static_cast<std::uint32_t>(htileBytes);
    userData[7] = RawBufferWord3;
    const auto base = htile + AddressStoreTarget - AddressStoreOffset;
    userData[8] = static_cast<std::uint32_t>(base);
    userData[9] = static_cast<std::uint32_t>(base >> 32u);
    const std::array<ShaderRecompiler::MemoryRegion, 1> memory{{{reinterpret_cast<std::uintptr_t>(DeclaredHtileStoreCode.data()), std::as_bytes(std::span(DeclaredHtileStoreCode))}}};
    const ShaderRecompiler::ShaderComputeStageInfo compute{{DescribedLanes, 1u, 1u}, 0u, {false, false, false}, false, 1u};
    ShaderRecompiler::RecompileRequest request{
        {ShaderRecompiler::ShaderStage::Compute, reinterpret_cast<std::uintptr_t>(DeclaredHtileStoreCode.data()), DeclaredHtileStoreCode, 0, {}},
        {64u, 0, userData, compute, std::nullopt, std::nullopt, memory},
        device.Target(),
        {0, 0, 0, 128}
    };
    request.useCache = false;
    return ShaderRecompiler::Recompile(request);
}

int FenceKeepsDeclaredHtileWrite() {
    using namespace AgcDriver::Graphics;
    Require(HtileStoreFenceEnabled(), "the fenced HTILE write case requires APS5_HTILE_STORE_FENCE");
    const auto device = OpenVulkanTestDevice();
    if (!device) return VulkanTestSkipped;
    const auto context = device->graphicsContext();
    RegisteredBlock depth;
    RegisteredBlock htile;
    const DepthTarget target{depth.Address(), 0, {Width, Height}, VK_FORMAT_D32_SFLOAT, 1.0f, 0, htile.Address(), false};
    const auto htileBytes = static_cast<std::size_t>(HtileMetadataBytes(target.extent));
    Require(htileBytes >= DescribedLanes * 4u && htileBytes <= RegisteredBlock::Bytes, "the declared HTILE write fixture does not fit its block");
    std::fill_n(htile.Words(), htileBytes / 4u, 0x5u);
    AgcDriver::GuestMemory::MarkWritten(htile.Address(), htileBytes);
    {
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        Require(DepthSurfaceView(context, target) != VK_NULL_HANDLE, "the depth surface did not bind before the declared HTILE write");
        Recorder::Active()->Sync();
    }
    const auto kernel = CompileDeclaredHtileStore(*device, htile.Address(), htileBytes);
    device->Dispatch(kernel, 1u, 1u, 1u, {}, reinterpret_cast<std::uintptr_t>(DeclaredHtileStoreCode.data()));
    bool pending = false;
    {
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        pending = Recorder::Active()->PendingWriteOverlaps(htile.Address(), htileBytes);
    }
    Require(pending, "a use declaring an HTILE write left no pending write over the HTILE");
    Require(SettleClearedHtileUnlocked(context, target), "a draw reading an HTILE that a use declares as written did not wait for it");
    {
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        Recorder::Active()->Sync();
    }
    device->WaitIdle();
    const auto* words = htile.Words();
    Require(std::all_of(words, words + DescribedLanes, [](std::uint32_t word) { return word == Described; }), "the declared HTILE write and the address-based store into it did not land");
    Require(std::all_of(words + DescribedLanes, words + htileBytes / 4u, [](std::uint32_t word) { return word == 0x5u; }), "the HTILE changed outside the declared write");
    std::puts("depth HTILE write fence tests passed");
    return 0;
}

}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--fence") return FenceKeepsDeclaredHtileWrite();
        Require(AgcDriver::Graphics::DepthSliceBytes({Width, Height}, sizeof(float)) <= sizeof(Depth) &&
            AgcDriver::Graphics::DepthSliceBytes({Width, Height}, sizeof(float)) <= sizeof(StencilDepth) &&
            AgcDriver::Graphics::DepthSliceBytes({Width, Height}, sizeof(std::uint8_t)) <= sizeof(Stencil),
            "depth fixtures do not cover their tiled footprints");
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        const auto shaders = Compile(*device);

        Fill(0xfffc000fu);
        const Surface depth{reinterpret_cast<std::uintptr_t>(Depth.data()), 0, reinterpret_cast<std::uintptr_t>(Htile.data()), false, VK_FORMAT_D32_SFLOAT};
        Require(Draw(*device, shaders, depth, {.depthWrite = true}) == Covered, "a new depth surface was not cleared to DB_DEPTH_CLEAR (1.0)");
        Require(Draw(*device, shaders, depth, {}) == 0u, "a draw at depth 0.5 passed LESS against the 0.5 written before it");
        Fill(0u, Tiles - 1);
        Require(Draw(*device, shaders, depth, {}) == 0u, "an HTILE with one tile left expanded cleared the depth");
        Fill(0u);
        Require(Draw(*device, shaders, depth, {.depthWrite = true}) == Covered, "an HTILE written with ZMask 0 on every tile did not clear the depth to DB_DEPTH_CLEAR (1.0)");
        Require(Holds(0xfffc000fu), "the HTILE of the cleared depth was not stored back as expanded");
        Require(Draw(*device, shaders, depth, {}) == 0u, "the depth written after the clear was cleared again");

        Fill(0xfffff3ffu);
        const Surface stencil{reinterpret_cast<std::uintptr_t>(StencilDepth.data()), reinterpret_cast<std::uintptr_t>(Stencil.data()), reinterpret_cast<std::uintptr_t>(Htile.data()), true, VK_FORMAT_D32_SFLOAT_S8_UINT};
        Require(Draw(*device, shaders, stencil, StencilDraw(VK_COMPARE_OP_ALWAYS, 5u, VK_STENCIL_OP_REPLACE)) == Covered, "a stencil write of 5 did not pass ALWAYS");
        Require(Draw(*device, shaders, stencil, StencilDraw(VK_COMPARE_OP_EQUAL, 5u, VK_STENCIL_OP_KEEP)) == Covered, "the stencil plane does not hold the 5 written before");
        Fill(0xfffff00fu);
        Require(Draw(*device, shaders, stencil, StencilDraw(VK_COMPARE_OP_EQUAL, 0u, VK_STENCIL_OP_KEEP)) == Covered, "an HTILE written with SMem 0 on every tile did not clear the stencil to DB_STENCIL_CLEAR (0)");
        Require(Holds(0xfffff3ffu), "the HTILE of the cleared stencil was not stored back as expanded");
        Require(Draw(*device, shaders, stencil, StencilDraw(VK_COMPARE_OP_ALWAYS, 9u, VK_STENCIL_OP_REPLACE)) == Covered, "a stencil write of 9 did not pass ALWAYS");
        Require(Draw(*device, shaders, stencil, StencilDraw(VK_COMPARE_OP_EQUAL, 9u, VK_STENCIL_OP_KEEP)) == Covered, "the stencil written after the clear was cleared again");
        const Surface depthOnlyStencil{stencil.depth, stencil.stencil, stencil.htile, false, stencil.format};
        Fill(0xfffffff0u);
        Require(Draw(*device, shaders, depthOnlyStencil, StencilDraw(VK_COMPARE_OP_EQUAL, 9u, VK_STENCIL_OP_KEEP)) == Covered, "a depth-only HTILE clear changed the stencil plane");

        Fill(0xfffffff0u);
        const Surface inheritedStencil{reinterpret_cast<std::uintptr_t>(InitialDepth.data()), stencil.stencil, stencil.htile, false, stencil.format, 0, 1};
        auto inheritedStencilDraw = StencilDraw(VK_COMPARE_OP_EQUAL, 9u, VK_STENCIL_OP_KEEP);
        inheritedStencilDraw.depthTest = true;
        Require(Draw(*device, shaders, inheritedStencil, inheritedStencilDraw) == Covered, "a fresh depth-only HTILE clear lost its initial depth or inherited stencil data");

        Fill(0xfffff3ffu);
        Require(Draw(*device, shaders, stencil, {.depthWrite = true}) == Covered, "the inherited-depth fixture did not write depth 0.5");
        Fill(0u);
        const Surface inherited{stencil.depth, reinterpret_cast<std::uintptr_t>(InitialStencil.data()), stencil.htile, true, stencil.format};
        Require(Draw(*device, shaders, inherited, {}) == Covered, "a new attachment inheriting depth did not take its HTILE clear");

        Require(AgcDriver::Graphics::HtileMetadataBytes(InitialExtent) == InitialHtileBytes, "the initial-clear fixture has the wrong metadata size");
        std::fill(InitialHtile.begin(), InitialHtile.end(), 0xfffffff0u);
        const Surface initial{reinterpret_cast<std::uintptr_t>(InitialDepth.data()), reinterpret_cast<std::uintptr_t>(InitialStencil.data()), reinterpret_cast<std::uintptr_t>(InitialHtile.data()), false, VK_FORMAT_D32_SFLOAT_S8_UINT, 0, 1};
        Require(Draw(*device, shaders, initial, StencilDraw(VK_COMPARE_OP_EQUAL, 1u, VK_STENCIL_OP_KEEP), InitialExtent, InitialColor) == InitialPixels, "a depth-only HTILE clear discarded the initial stencil clear");
        Require(std::all_of(InitialHtile.begin(), InitialHtile.end(), [](std::uint32_t word) { return word == 0xfffc000fu; }), "the initial HTILE was not stored back as expanded");
        Require(Draw(*device, shaders, initial, {.depthWrite = true}, InitialExtent, InitialColor) == InitialPixels, "the reused initial-clear fixture did not write depth 0.5");
        Require(Draw(*device, shaders, initial, StencilDraw(VK_COMPARE_OP_ALWAYS, 9u, VK_STENCIL_OP_REPLACE), InitialExtent, InitialColor) == InitialPixels, "the reused initial-clear fixture did not write stencil 9");
        std::fill(InitialHtile.begin(), InitialHtile.end(), 0xfffffff0u);
        auto reused = StencilDraw(VK_COMPARE_OP_EQUAL, 9u, VK_STENCIL_OP_KEEP);
        reused.depthTest = true;
        Require(Draw(*device, shaders, initial, reused, InitialExtent, InitialColor) == InitialPixels, "a reused attachment lost its depth-only clear or stencil plane");
        std::puts("depth HTILE write tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
