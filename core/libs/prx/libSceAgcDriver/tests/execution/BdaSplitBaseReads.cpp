#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Draw.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "Recompiler.hpp"
#include "VulkanTestDevice.hpp"
#include "../BdaShader.hpp"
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
constexpr std::size_t BlockBytes = 65536;
constexpr std::uint32_t InputDwords = 1024;
constexpr std::uint32_t Fill = 0xcdcdcdcdu;

alignas(256) constexpr auto Code = BdaSplitBaseCode;
alignas(256) constexpr auto FlatCode = BdaFlatSplitBaseCode;
alignas(256) constexpr auto PairCode = BdaPairBaseCode;

enum class Program { Carried, Flat, Pair };

class GuestBlock {
public:
    GuestBlock() {
#ifdef _WIN32
        block = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, BlockBytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
        block = static_cast<std::uint8_t*>(std::aligned_alloc(BlockBytes, BlockBytes));
#endif
        Require(block != nullptr, "BDA split base reads: cannot allocate the guest block");
        GuestAllocations::Mutation().Add(block, BlockBytes, true, true, true);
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

private:
    std::uint8_t* block = nullptr;
};

std::string Hex(std::uint32_t value) {
    char text[16];
    std::snprintf(text, sizeof(text), "0x%08x", value);
    return text;
}

std::vector<std::uint32_t> Initial(std::uint64_t address) {
    std::vector<std::uint32_t> memory(BlockBytes / 4u, Fill);
    for (std::uint32_t dword = 0; dword < InputDwords; ++dword) memory[dword] = 0x61000000u + dword * 0x00010307u;
    const auto base = address + BdaSplitBasePointer;
    memory[0] = static_cast<std::uint32_t>(base);
    memory[1] = static_cast<std::uint32_t>(base >> 32u);
    return memory;
}

std::vector<std::uint32_t> Expected(const std::vector<std::uint32_t>& initial, Program program) {
    auto memory = initial;
    const auto at = [&](std::uint32_t byte) { return initial[byte / 4u]; };
    const bool flat = program == Program::Flat;
    for (std::uint32_t tid = 0; tid < Threads; ++tid) {
        if (program == Program::Pair) {
            memory[BdaSplitBaseOutput / 4u + tid] = at(BdaSplitBasePointer + tid * 4u) + at(BdaSplitBasePointer + 0x40u + tid * 4u) + at(BdaSplitBasePointer + 0x80u + tid * 4u);
            continue;
        }
        std::uint32_t sum = 0;
        for (std::uint32_t offset = 0; offset < 0x100u; offset += 0x40u) {
            const auto base = BdaSplitBasePointer + offset;
            sum += at(base + tid * 4u) + at(base + 0x100u + tid * 4u) + (flat ? 0u : at(base + 8u));
        }
        memory[BdaSplitBaseOutput / 4u + tid] = sum;
    }
    return memory;
}

void SetSplit(std::uint32_t mode) {
    const auto text = std::to_string(mode);
#ifdef _WIN32
    Require(_putenv_s("APS5_BDA_SPLIT_BASE", text.c_str()) == 0, "BDA split base reads: cannot set APS5_BDA_SPLIT_BASE");
#else
    Require(setenv("APS5_BDA_SPLIT_BASE", text.c_str(), 1) == 0, "BDA split base reads: cannot set APS5_BDA_SPLIT_BASE");
#endif
}

ShaderRecompiler::RecompileResult Recompile(std::span<const std::uint32_t> code, std::uint32_t waveSize, std::span<const std::uint32_t> userData, std::span<const std::uint32_t> pointer, const ShaderRecompiler::SpirvTarget& target, std::uint32_t split) {
    const std::array<ShaderRecompiler::MemoryRegion, 2> regions{{{reinterpret_cast<std::uintptr_t>(code.data()), std::as_bytes(code)}, {reinterpret_cast<std::uintptr_t>(pointer.data()), std::as_bytes(pointer)}}};
    const ShaderRecompiler::ShaderComputeStageInfo compute{{Threads, 1, 1}, 0, {false, false, false}, false, 1};
    ShaderRecompiler::RecompileRequest request{
        {ShaderStage::Compute, reinterpret_cast<std::uintptr_t>(code.data()), code, 0, {}},
        {waveSize, 0, userData, compute, std::nullopt, std::nullopt, regions},
        target,
        {0, 0, 0, 128}
    };
    request.useCache = false;
    SetSplit(split);
    try {
        auto result = ShaderRecompiler::Recompile(request);
        SetSplit(0u);
        return result;
    } catch (...) {
        SetSplit(0u);
        throw;
    }
}

bool SearchesBaseRange(const ShaderRecompiler::SharedSpirv& spirv) {
    const std::string_view text(reinterpret_cast<const char*>(spirv.data()), spirv.size() * sizeof(std::uint32_t));
    return text.find("bda_anchor_range") != std::string_view::npos;
}

void Run(AgcDriver::VulkanDevice& device, GuestBlock& guest, Program program, std::uint32_t waveSize, const ShaderRecompiler::SpirvTarget& target, std::uint32_t mode, bool knownLanes, const std::string& name) {
    const std::span<const std::uint32_t> code = program == Program::Flat ? std::span<const std::uint32_t>(FlatCode) : program == Program::Pair ? std::span<const std::uint32_t>(PairCode) : std::span<const std::uint32_t>(Code);
    const bool split = program == Program::Pair ? mode >= 2u : mode != 0u;
    const auto address = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(guest.Data()));
    const auto initial = Initial(address);
    auto memory = initial;
    std::memcpy(guest.Data(), memory.data(), BlockBytes);
    const std::vector<std::uint32_t> userData{static_cast<std::uint32_t>(address), static_cast<std::uint32_t>(address >> 32u)};
    const auto result = Recompile(code, waveSize, userData, std::span<const std::uint32_t>(reinterpret_cast<const std::uint32_t*>(guest.Data()), 2u), target, mode);
    Require(!knownLanes || SearchesBaseRange(result.spirv) == split, "BDA split base reads: " + name + (split ? " does not search the shared base range" : " searches a base range without APS5_BDA_SPLIT_BASE"));
    device.Dispatch(result, 1, 1, 1, {}, reinterpret_cast<std::uintptr_t>(code.data()));
    device.WaitIdle();
    std::memcpy(memory.data(), guest.Data(), BlockBytes);
    const auto expected = Expected(initial, program);
    for (std::size_t dword = 0; dword < memory.size(); ++dword) {
        Require(memory[dword] == expected[dword], "BDA split base reads: " + name + " byte " + std::to_string(dword * 4u) + " is " + Hex(memory[dword]) + ", expected " + Hex(expected[dword]));
    }
}

}

int main() {
    try {
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        GuestBlock guest;
        const auto native = device->Target();
        const auto halved = device->ComputeTarget(32);
        for (const Program program : {Program::Carried, Program::Flat, Program::Pair}) {
            for (const std::uint32_t split : {0u, 1u, 2u}) {
                const std::string mode = std::string(program == Program::Flat ? " flat reads" : program == Program::Pair ? " reads through one loaded pair" : " global and scalar reads") + " with APS5_BDA_SPLIT_BASE=" + std::to_string(split);
                Run(*device, guest, program, 32, native, split, native.subgroupSize >= 32u, "wave32" + mode);
                Run(*device, guest, program, 64, native, split, native.subgroupSize == 64u, "wave64" + mode);
                if (halved.subgroupSize != native.subgroupSize) Run(*device, guest, program, 64, halved, split, false, "wave64 on a 32-lane subgroup" + mode);
            }
        }
        std::puts("BDA split base read tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
