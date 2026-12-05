#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestTextureResource.hpp"
#include "prx/libSceAgcDriver/Graphics/include/RuntimeSwitches.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Texture.hpp"
#include "prx/libSceAgcDriver/Graphics/include/TextureTiling.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "prx/libc/include/GuestArena.hpp"
#include "prx/libc/include/GuestWriteWatch.hpp"
#include "Recompiler.hpp"
#include "VulkanTestDevice.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#endif
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using AgcDriver::Graphics::Require;
using AgcDriver::Graphics::RuntimeSwitch;
using AgcDriver::Graphics::StorageTexture;
using ShaderRecompiler::ShaderStage;
namespace RuntimeSwitches = AgcDriver::Graphics::RuntimeSwitches;

constexpr std::uint32_t RowThreads = 32;
constexpr std::uint32_t StoreSide = 128;
constexpr std::uint32_t ReadWidth = 128;
constexpr std::uint32_t ReadHeight = 64;
constexpr std::uint32_t Format32UInt = 20;
constexpr std::uint32_t TileR64KBX = 0x1b;
constexpr std::uint32_t Type2D = 9;
constexpr std::size_t SurfaceBytes = 65536;
constexpr std::size_t BlockBytes = 2 * SurfaceBytes;
constexpr std::size_t KeyBytes = SurfaceBytes / 256;
constexpr std::uint32_t Initial = 0x5a5a5a5au;
constexpr std::uint32_t Stored = 0x12345678u;

alignas(256) constexpr std::array<std::uint32_t, 5> StoreRowsCode{
    0x7e020210, 0x7e04020c, 0xf0201108, 0x00010200, 0xbf810000,
};

alignas(256) constexpr std::array<std::uint32_t, 8> LoadRowCode{
    0x7e020280, 0xf0001108, 0x00010300, 0x34080082, 0xbf8c3f70, 0xe0701000, 0x80000304, 0xbf810000,
};

alignas(256) std::array<std::uint32_t, RowThreads> Output{};

std::uint64_t AddressOf(const void* data) {
    return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(data));
}

class GuestBlock {
public:
    GuestBlock() {
#ifdef _WIN32
        block = static_cast<std::uint8_t*>(GuestArena::GuestArenaAllocate_nid_postfix(BlockBytes, 65536));
        if (block != nullptr) GuestArena::GuestArenaCommit_nid_postfix(block, BlockBytes, PAGE_READWRITE, BlockBytes);
#else
        constexpr std::uintptr_t alignment = 65536;
        void* mapped = mmap(nullptr, BlockBytes + alignment, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mapped != MAP_FAILED) {
            const auto begin = reinterpret_cast<std::uintptr_t>(mapped);
            const auto aligned = (begin + alignment - 1) & ~(alignment - 1);
            if (aligned != begin) munmap(mapped, aligned - begin);
            if (aligned + BlockBytes != begin + BlockBytes + alignment) munmap(reinterpret_cast<void*>(aligned + BlockBytes), begin + alignment - aligned);
            block = reinterpret_cast<std::uint8_t*>(aligned);
            GuestWriteWatch::GuestWriteWatchRegister_nid_postfix(block, BlockBytes);
        }
#endif
        Require(block != nullptr, "dcc ordered refresh: cannot allocate the guest block");
        GuestAllocations::Mutation().Add(block, BlockBytes, true, true, true);
    }

    ~GuestBlock() {
        GuestAllocations::Mutation().Remove(block);
#ifdef _WIN32
        GuestArena::GuestArenaReset_nid_postfix(block, BlockBytes);
        GuestArena::GuestArenaRelease_nid_postfix(block, BlockBytes);
#else
        munmap(block, BlockBytes);
        GuestWriteWatch::GuestWriteWatchUnregister_nid_postfix(block, BlockBytes);
#endif
    }

    GuestBlock(const GuestBlock&) = delete;
    GuestBlock& operator=(const GuestBlock&) = delete;

    std::uint8_t* Data() { return block; }

private:
    std::uint8_t* block = nullptr;
};

std::array<std::uint32_t, 8> TextureDescriptor(const std::uint8_t* texels, std::uint32_t width, std::uint32_t height, const std::uint8_t* keys) {
    const auto address = AddressOf(texels);
    std::array<std::uint32_t, 8> words{
        static_cast<std::uint32_t>(address >> 8u),
        static_cast<std::uint32_t>((address >> 40u) & 0xffu) | (Format32UInt << 20u) | (((width - 1u) & 3u) << 30u),
        ((width - 1u) >> 2u) | ((height - 1u) << 14u),
        0xfacu | (TileR64KBX << 20u) | (Type2D << 28u),
        0u,
        0u,
        0u,
        0u,
    };
    if (keys != nullptr) {
        const auto meta = AddressOf(keys) >> 8u;
        words[6] = (1u << 21u) | (static_cast<std::uint32_t>(meta & 0xffu) << 24u);
        words[7] = static_cast<std::uint32_t>(meta >> 8u);
    }
    return words;
}

std::array<std::uint32_t, 4> BufferDescriptor(const void* data, std::uint32_t bytes) {
    const auto address = AddressOf(data);
    return {static_cast<std::uint32_t>(address), static_cast<std::uint32_t>((address >> 32u) & 0xffffu), bytes, 0x31016facu};
}

void Dispatch(AgcDriver::VulkanDevice& device, std::span<const std::uint32_t> code, const std::vector<std::uint32_t>& userData, std::uint32_t threads, std::uint32_t rows) {
    const std::array<ShaderRecompiler::MemoryRegion, 1> memory{{{reinterpret_cast<std::uintptr_t>(code.data()), std::as_bytes(code)}}};
    const ShaderRecompiler::ShaderComputeStageInfo compute{{threads, 1, 1}, 0u, {false, rows > 1, false}, false, 1};
    ShaderRecompiler::RecompileRequest request{
        {ShaderStage::Compute, reinterpret_cast<std::uintptr_t>(code.data()), code, 0, {}},
        {32, 0, userData, compute, std::nullopt, std::nullopt, memory},
        device.Target(),
        {0, 0, 0, 128}
    };
    request.useCache = false;
    const auto result = ShaderRecompiler::Recompile(request);
    device.Dispatch(result, 1, rows, 1, {}, reinterpret_cast<std::uintptr_t>(code.data()));
}

void StoreAll(AgcDriver::VulkanDevice& device, const std::uint8_t* texels, std::uint32_t value) {
    std::vector<std::uint32_t> userData(16, 0u);
    const auto texture = TextureDescriptor(texels, StoreSide, StoreSide, nullptr);
    std::copy(texture.begin(), texture.end(), userData.begin() + 4);
    userData[12] = value;
    Dispatch(device, StoreRowsCode, userData, StoreSide, StoreSide);
}

void LoadRow(AgcDriver::VulkanDevice& device, const std::uint8_t* texels, const std::uint8_t* keys) {
    Output.fill(0xdeadbeefu);
    std::vector<std::uint32_t> userData(16, 0u);
    const auto buffer = BufferDescriptor(Output.data(), static_cast<std::uint32_t>(Output.size() * 4u));
    const auto texture = TextureDescriptor(texels, ReadWidth, ReadHeight, keys);
    std::copy(buffer.begin(), buffer.end(), userData.begin());
    std::copy(texture.begin(), texture.end(), userData.begin() + 4);
    Dispatch(device, LoadRowCode, userData, RowThreads, 1);
}

}

int main() {
    try {
        GuestBlock block;
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        const bool ordered = RuntimeSwitches::Set(RuntimeSwitch::DccOrderedRefresh);
        GuestAllocations::Mutation().Add(Output.data(), sizeof(Output), true, true, true);
        auto* texels = block.Data();
        auto* keys = texels + SurfaceBytes;
        const auto surface = AddressOf(texels);
        std::fill_n(reinterpret_cast<std::uint32_t*>(texels), SurfaceBytes / 4u, Initial);
        std::memset(keys, 0xff, KeyBytes);
        const auto described = AgcDriver::Graphics::DecodeTextureResource(TextureDescriptor(texels, ReadWidth, ReadHeight, keys));
        Require(described.dccAddress == AddressOf(keys), "dcc ordered refresh: the read view does not name the DCC keys");
        const auto readBytes = AgcDriver::Graphics::DescribeSurface(described).guestBytes;
        Require(readBytes != 0u && readBytes <= SurfaceBytes, "dcc ordered refresh: the read view of " + std::to_string(readBytes) + " bytes does not fit in one 64 KiB block");
        AgcDriver::GuestMemory::CollectWrites(surface, BlockBytes);
        AgcDriver::GuestMemory::BumpCollectEpoch();
        StorageTexture::OrderedSkipCounts counts{};
        {
            std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
            StoreAll(*device, texels, Initial);
            Require(StorageTexture::FindPending(surface, SurfaceBytes) != nullptr, "dcc ordered refresh: the first tiled store left no pending image");
            LoadRow(*device, texels, keys);
            StorageTexture::FlushPending(surface, SurfaceBytes, nullptr, "test");
            device->WaitIdle();
            Require(std::all_of(Output.begin(), Output.end(), [](std::uint32_t value) { return value == Initial; }), "dcc ordered refresh: the DCC view did not read the first store");
            StoreAll(*device, texels, Stored);
            Require(StorageTexture::FindPending(surface, SurfaceBytes) != nullptr, "dcc ordered refresh: the tiled store left no pending image");
            static_cast<void>(StorageTexture::TakeOrderedSkipCounts());
            LoadRow(*device, texels, keys);
            counts = StorageTexture::TakeOrderedSkipCounts();
            device->WaitIdle();
        }
        for (std::uint32_t index = 0; index < RowThreads; ++index) Require(Output[index] == Stored, "dcc ordered refresh: the refreshed DCC view reads " + std::to_string(Output[index]) + " at texel " + std::to_string(index) + " instead of the pending tiled store");
        if (ordered) {
            Require(counts.dccRefreshAttempts != 0u, "dcc ordered refresh: the DCC view over the pending store was not refreshed but created again, its creation flushing the store " + std::to_string(counts.dccCreationFlushes) + " times");
            Require(counts.dccRefreshes == 1u, "dcc ordered refresh: with APS5_DCC_REFRESH_GPU_ORDERED the refresh of the DCC view over the pending store waited for it instead of ordering its upload on the GPU");
            Require(counts.dccFallbacks == 0u, "dcc ordered refresh: the refresh of uncompressed DCC keys fell back to a wait");
        } else {
            Require(counts.dccRefreshes == 0u && counts.dccFallbacks == 0u, "dcc ordered refresh: without the switch a DCC refresh skipped its writer wait");
        }
        GuestAllocations::Mutation().Remove(Output.data());
        AgcDriver::Graphics::ClearCachedTextures(device->Device());
        std::puts(ordered ? "dcc ordered refresh: the DCC view over a pending store took the GPU-ordered refresh and read the store" : "dcc ordered refresh: without the switch the DCC view waited for the pending store and read it");
        std::puts("dcc ordered refresh tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
