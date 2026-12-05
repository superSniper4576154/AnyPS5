#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Draw.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "Recompiler.hpp"
#include "VulkanTestDevice.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using AgcDriver::Graphics::Require;
using ShaderRecompiler::ShaderStage;

constexpr std::uint32_t Threads = 64;
constexpr std::size_t ArenaBytes = 4u << 20u;
constexpr std::size_t OtherBytes = 65536;
constexpr std::uint32_t Output = 0x8000;
constexpr std::uint32_t Fill = 0xcdcdcdcdu;

alignas(256) constexpr std::array<std::uint32_t, 16> Code{
    0x34040082u, 0x34060082u, 0x4a0606ffu, Output,
    0xdc308100u, 0x04000002u,
    0xdc308200u, 0x05000002u,
    0xdc308100u, 0x06020002u,
    0xbf8c0070u, 0x4a020b04u, 0x4a020306u,
    0xdc708000u, 0x00000103u,
    0xbf810000u,
};

class GuestBlock {
public:
    explicit GuestBlock(std::size_t bytes) : bytes(bytes) {
#ifdef _WIN32
        block = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
        block = static_cast<std::uint8_t*>(std::aligned_alloc(65536, bytes));
#endif
        Require(block != nullptr, "BDA arena reads: cannot allocate a guest block");
        GuestAllocations::Mutation().Add(block, bytes, true, true, true);
    }

    ~GuestBlock() {
        GuestAllocations::Mutation().Remove(block);
#ifdef _WIN32
        VirtualFree(block, 0, MEM_RELEASE);
#else
        std::free(block);
#endif
    }

    GuestBlock(const GuestBlock&) = delete;
    GuestBlock& operator=(const GuestBlock&) = delete;

    std::uint8_t* Data() { return block; }
    std::size_t Bytes() const { return bytes; }
    std::uint64_t Address() const { return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(block)); }

private:
    std::size_t bytes = 0;
    std::uint8_t* block = nullptr;
};

std::string Hex(std::uint32_t value) {
    char text[16];
    std::snprintf(text, sizeof(text), "0x%08x", value);
    return text;
}

std::vector<std::uint32_t> Initial(std::size_t bytes, std::uint32_t seed) {
    std::vector<std::uint32_t> memory(bytes / 4u, Fill);
    for (std::uint32_t dword = 0; dword < 0x400u; ++dword) memory[dword] = seed + dword * 0x00010307u;
    return memory;
}

void SetArena(bool arena) {
    const char* text = arena ? "1" : "0";
#ifdef _WIN32
    Require(_putenv_s("APS5_BDA_ARENA", text) == 0, "BDA arena reads: cannot set APS5_BDA_ARENA");
#else
    Require(setenv("APS5_BDA_ARENA", text, 1) == 0, "BDA arena reads: cannot set APS5_BDA_ARENA");
#endif
}

ShaderRecompiler::RecompileResult Recompile(std::uint32_t waveSize, std::span<const std::uint32_t> userData, const ShaderRecompiler::SpirvTarget& target) {
    const std::array<ShaderRecompiler::MemoryRegion, 1> regions{{{reinterpret_cast<std::uintptr_t>(Code.data()), std::as_bytes(std::span(Code))}}};
    const ShaderRecompiler::ShaderComputeStageInfo compute{{Threads, 1, 1}, 0, {false, false, false}, false, 1};
    ShaderRecompiler::RecompileRequest request{
        {ShaderStage::Compute, reinterpret_cast<std::uintptr_t>(Code.data()), Code, 0, {}},
        {waveSize, 0, userData, compute, std::nullopt, std::nullopt, regions},
        target,
        {0, 0, 0, 128}
    };
    request.useCache = false;
    return ShaderRecompiler::Recompile(request);
}

bool KeepsArena(const ShaderRecompiler::SharedSpirv& spirv) {
    const std::string_view text(reinterpret_cast<const char*>(spirv.data()), spirv.size() * sizeof(std::uint32_t));
    return text.find("bda_arena") != std::string_view::npos;
}

void Run(AgcDriver::VulkanDevice& device, GuestBlock& arenaBlock, GuestBlock& other, std::uint32_t waveSize, const ShaderRecompiler::SpirvTarget& target, bool arena, const std::string& name) {
    const auto big = Initial(arenaBlock.Bytes(), 0x61000000u);
    const auto small = Initial(other.Bytes(), 0x17000000u);
    std::memcpy(arenaBlock.Data(), big.data(), arenaBlock.Bytes());
    std::memcpy(other.Data(), small.data(), other.Bytes());
    const std::vector<std::uint32_t> userData{static_cast<std::uint32_t>(arenaBlock.Address()), static_cast<std::uint32_t>(arenaBlock.Address() >> 32u), static_cast<std::uint32_t>(other.Address()), static_cast<std::uint32_t>(other.Address() >> 32u)};
    SetArena(arena);
    try {
        const auto result = Recompile(waveSize, userData, target);
        Require(KeepsArena(result.spirv) == arena, "BDA arena reads: " + name + (arena ? " keeps no arena range" : " keeps an arena range without APS5_BDA_ARENA"));
        device.Dispatch(result, 1, 1, 1, {}, reinterpret_cast<std::uintptr_t>(Code.data()));
        device.WaitIdle();
    } catch (...) {
        SetArena(false);
        throw;
    }
    SetArena(false);
    std::vector<std::uint32_t> memory(arenaBlock.Bytes() / 4u);
    std::memcpy(memory.data(), arenaBlock.Data(), arenaBlock.Bytes());
    auto expected = big;
    for (std::uint32_t tid = 0; tid < Threads; ++tid) expected[Output / 4u + tid] = big[0x40u + tid] + big[0x80u + tid] + small[0x40u + tid];
    for (std::size_t dword = 0; dword < memory.size(); ++dword) {
        Require(memory[dword] == expected[dword], "BDA arena reads: " + name + " byte " + std::to_string(dword * 4u) + " is " + Hex(memory[dword]) + ", expected " + Hex(expected[dword]));
    }
    std::vector<std::uint32_t> after(other.Bytes() / 4u);
    std::memcpy(after.data(), other.Data(), other.Bytes());
    Require(after == small, "BDA arena reads: " + name + " changed the block outside the arena");
}

}

int main() {
    try {
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        GuestBlock arenaBlock(ArenaBytes);
        GuestBlock other(OtherBytes);
        const auto native = device->Target();
        const auto halved = device->ComputeTarget(32);
        for (const bool arena : {false, true}) {
            const std::string mode = std::string(" reads inside and outside the largest range") + (arena ? " with" : " without") + " APS5_BDA_ARENA";
            Run(*device, arenaBlock, other, 32, native, arena, "wave32" + mode);
            Run(*device, arenaBlock, other, 64, native, arena, "wave64" + mode);
            if (halved.subgroupSize != native.subgroupSize) Run(*device, arenaBlock, other, 64, halved, arena, "wave64 on a 32-lane subgroup" + mode);
        }
        std::puts("BDA arena read tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
