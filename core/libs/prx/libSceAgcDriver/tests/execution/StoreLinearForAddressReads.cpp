#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestTextureResource.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Texture.hpp"
#include "prx/libSceAgcDriver/Graphics/include/TextureDetiler.hpp"
#include "prx/libSceAgcDriver/Graphics/include/TextureTiling.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "prx/libc/include/GuestArena.hpp"
#include "prx/libc/include/GuestWriteWatch.hpp"
#include "VulkanTestDevice.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>

namespace {

using AgcDriver::Graphics::DescribeSurface;
using AgcDriver::Graphics::GuestTextureResource;
using AgcDriver::Graphics::Require;
using AgcDriver::Graphics::StorageTexture;
using AgcDriver::Graphics::TextureDetiler;
using AgcDriver::Graphics::TextureDimension;
using AgcDriver::Graphics::TextureTileMode;

constexpr std::uint32_t Width = 64;
constexpr std::uint32_t Height = 320;
constexpr std::uint32_t Format32UInt = 20;
constexpr std::size_t UnitBytes = 65536;
constexpr std::size_t BlockBytes = 8 * UnitBytes;

std::uint64_t AddressOf(const void* data) {
    return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(data));
}

class GuestBlock {
public:
    explicit GuestBlock(std::size_t bytes) : bytes(bytes) {
#ifdef _WIN32
        block = static_cast<std::uint8_t*>(GuestArena::GuestArenaAllocate_nid_postfix(bytes, UnitBytes));
        if (block != nullptr) GuestArena::GuestArenaCommit_nid_postfix(block, bytes, PAGE_READWRITE, bytes);
#else
        void* mapped = mmap(nullptr, bytes + UnitBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mapped != MAP_FAILED) {
            const auto begin = reinterpret_cast<std::uintptr_t>(mapped);
            const auto aligned = (begin + UnitBytes - 1) & ~(static_cast<std::uintptr_t>(UnitBytes) - 1);
            if (aligned != begin) munmap(mapped, aligned - begin);
            if (aligned + bytes != begin + bytes + UnitBytes) munmap(reinterpret_cast<void*>(aligned + bytes), begin + UnitBytes - aligned);
            block = reinterpret_cast<std::uint8_t*>(aligned);
            if (AgcDriver::GuestMemory::WriteWatched()) GuestWriteWatch::GuestWriteWatchRegister_nid_postfix(block, bytes);
        }
#endif
        Require(block != nullptr, "store linear for address reads: cannot allocate the guest block");
        GuestAllocations::Mutation().Add(block, bytes, true, true, true);
    }

    ~GuestBlock() {
        GuestAllocations::Mutation().Remove(block);
#ifdef _WIN32
        GuestArena::GuestArenaReset_nid_postfix(block, bytes);
        GuestArena::GuestArenaRelease_nid_postfix(block, bytes);
#else
        munmap(block, bytes);
        if (AgcDriver::GuestMemory::WriteWatched()) GuestWriteWatch::GuestWriteWatchUnregister_nid_postfix(block, bytes);
#endif
    }

    GuestBlock(const GuestBlock&) = delete;
    GuestBlock& operator=(const GuestBlock&) = delete;

    std::uint8_t* Data() { return block; }

private:
    std::uint8_t* block = nullptr;
    std::size_t bytes = 0;
};

GuestTextureResource Resource(std::uint64_t address, TextureTileMode tileMode) {
    GuestTextureResource resource{};
    resource.baseAddress = address;
    resource.width = Width;
    resource.height = Height;
    resource.mipCount = 1;
    resource.tileMode = tileMode;
    resource.dimension = TextureDimension::k2D;
    resource.format = Format32UInt;
    resource.dstSelX = 4;
    resource.dstSelY = 5;
    resource.dstSelZ = 6;
    resource.dstSelW = 7;
    return resource;
}

bool Pending(const GuestTextureResource& resource) {
    return StorageTexture::FindPending(resource.baseAddress, DescribeSurface(resource).guestBytes) != nullptr;
}

void Run(AgcDriver::VulkanDevice& device) {
    Require(StorageTexture::StoresLinearForAddressReads(), "store linear for address reads: APS5_STORE_LINEAR_FOR_ADDRESS_READS did not take effect");
    GuestBlock block(BlockBytes);
    std::memset(block.Data(), 0, BlockBytes);
    const auto base = AddressOf(block.Data());
    const auto linear = Resource(base, TextureTileMode::kLinear);
    const auto tiled = Resource(base + 4 * UnitBytes, TextureTileMode::kR64KBX);
    Require(DescribeSurface(linear).guestBytes <= 4 * UnitBytes && DescribeSurface(tiled).guestBytes <= 4 * UnitBytes, "store linear for address reads: the fixture's images overlap");
    AgcDriver::GuestMemory::CollectWrites(base, BlockBytes);
    AgcDriver::GuestMemory::BumpCollectEpoch();

    auto context = device.graphicsContext();
    TextureDetiler detiler(context);
    context.detiler = &detiler;
    const auto linearTexture = StorageTexture::Create(context, detiler, linear, 0);
    const auto tiledTexture = StorageTexture::Create(context, detiler, tiled, 0);
    linearTexture->MarkDirty();
    tiledTexture->MarkDirty();
    Require(Pending(linear) && Pending(tiled), "store linear for address reads: the marked images are not pending");

    const auto touchesNothing = [](std::uint64_t, std::uint64_t) { return false; };
    Require(StorageTexture::StoreDrawnLinearTouching("test", touchesNothing, false) == 0, "store linear for address reads: a build that reads no pointers stored an image it does not touch");
    Require(Pending(linear) && Pending(tiled), "store linear for address reads: a build that reads no pointers left an image stored");

    Require(StorageTexture::StoreDrawnLinearTouching("test", touchesNothing, true) == 1, "store linear for address reads: an address-based build did not store exactly the pending linear image");
    device.WaitIdle();
    Require(!Pending(linear) && !linearTexture->Dirty(), "store linear for address reads: the linear image written by compute stayed pending past an address-based build");
    Require(Pending(tiled), "store linear for address reads: an address-based build stored a tiled image");

    Require(StorageTexture::FlushPending(tiled.baseAddress, static_cast<std::size_t>(DescribeSurface(tiled).guestBytes), nullptr, "test"), "store linear for address reads: the tiled image did not flush");
    device.WaitIdle();
    std::printf("store linear for address reads tests passed\n");
}

}

int main() {
    try {
#ifdef _WIN32
        _putenv_s("APS5_STORE_LINEAR_FOR_ADDRESS_READS", "1");
#else
        setenv("APS5_STORE_LINEAR_FOR_ADDRESS_READS", "1", 1);
#endif
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        Run(*device);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
