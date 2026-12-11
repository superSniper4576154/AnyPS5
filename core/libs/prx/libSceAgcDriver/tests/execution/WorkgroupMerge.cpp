#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Draw.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "prx/libc/include/GuestArena.hpp"
#include "prx/libc/include/GuestWriteWatch.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include "BdaAbi.hpp"
#include "PipelineSpecialization.hpp"
#include "Recompiler.hpp"
#include "VulkanTestDevice.hpp"
#include <spirv/unified1/spirv.hpp>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <new>
#include <span>
#include <string>
#include <vector>

namespace {

using AgcDriver::Graphics::Require;
using ShaderRecompiler::ShaderStage;

constexpr std::uint32_t GuestThreads = 32;
constexpr std::uint32_t RecordDwords = 4;
constexpr std::uint32_t OutputDwords = 8192;
constexpr std::uint32_t Untouched = 0xdeadbeefu;
constexpr std::size_t BlockBytes = 65536;
std::span<std::uint32_t> Output;
std::vector<std::uint32_t*> Blocks;

std::uint32_t* RegisterBlock();

void ClearOutput() {
    Blocks.push_back(RegisterBlock());
    Output = std::span<std::uint32_t>(Blocks.back(), OutputDwords);
    std::fill(Output.begin(), Output.end(), Untouched);
}

std::uint32_t* RegisterBlock() {
#ifdef _WIN32
    auto* block = static_cast<std::uint32_t*>(VirtualAlloc(nullptr, BlockBytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
    auto* block = static_cast<std::uint32_t*>(::operator new(BlockBytes, std::align_val_t{65536}));
    GuestWriteWatch::GuestWriteWatchRegister_nid_postfix(block, BlockBytes);
#endif
    Require(block != nullptr, "workgroup merge: cannot allocate the guest block");
    std::memset(block, 0, BlockBytes);
    GuestAllocations::Mutation().Add(block, BlockBytes, true, true, true);
    return block;
}

void ReleaseBlock(std::uint32_t* block) {
    GuestAllocations::Mutation().Remove(block);
#ifdef _WIN32
    VirtualFree(block, 0, MEM_RELEASE);
#else
    GuestWriteWatch::GuestWriteWatchUnregister_nid_postfix(block, BlockBytes);
    ::operator delete(block, std::align_val_t{65536});
#endif
}

constexpr std::uint32_t Vop3Sources(std::uint32_t src0, std::uint32_t src1, std::uint32_t src2) {
    return (src2 << 18u) | (src1 << 9u) | src0;
}

constexpr std::uint32_t Vgpr(std::uint32_t index) {
    return 256u + index;
}

constexpr std::uint32_t Inline(std::uint32_t value) {
    return 128u + value;
}

struct GuestCode {
    std::vector<std::uint32_t> words;
};

GuestCode IdCode(std::array<std::uint32_t, 3> local, bool barrier, bool lds = false) {
    GuestCode code;
    auto& w = code.words;
    w.insert(w.end(), {0x93090508u, 0x80090709u, 0x93090409u, 0x80090609u, 0x8f098909u});
    w.insert(w.end(), {0xd5430003u, Vop3Sources(Vgpr(2), Inline(local[1]), Vgpr(1))});
    w.insert(w.end(), {0xd5430003u, Vop3Sources(Vgpr(3), Inline(local[0]), Vgpr(0))});
    w.insert(w.end(), {0x34060684u, 0x4a060609u, 0x7e080206u, 0x7e0a0207u, 0x7e0c0208u});
    w.insert(w.end(), {0xd76f0007u, Vop3Sources(Vgpr(1), Inline(8), Vgpr(0))});
    w.insert(w.end(), {0xd76f0007u, Vop3Sources(Vgpr(2), Inline(16), Vgpr(7))});
    w.insert(w.end(), {0xd7650008u, Vop3Sources(193u, Inline(0), 0u)});
    w.insert(w.end(), {0xd76f0007u, Vop3Sources(Vgpr(8), Inline(24), Vgpr(7))});
    if (barrier) w.push_back(0xbf8a0000u);
    if (lds) w.insert(w.end(), {0x34121082u, 0xd8340000u, 0x00000709u, 0xbf8cc07fu, 0xd8d80000u, 0x07000009u, 0xbf8cc07fu});
    w.insert(w.end(), {0xdc788000u, 0x00000403u, 0xbf810000u});
    return code;
}

std::vector<std::uint32_t> UserData(std::array<std::uint32_t, 3> groups) {
    std::vector<std::uint32_t> data(6, 0u);
    const auto address = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(Output.data()));
    data[0] = static_cast<std::uint32_t>(address);
    data[1] = static_cast<std::uint32_t>(address >> 32u);
    data[4] = groups[0];
    data[5] = groups[1];
    return data;
}

struct Spirv {
    bool merged = false;
    std::uint32_t localSize = 0;
};

Spirv Inspect(const ShaderRecompiler::RecompileResult& result) {
    Spirv found;
    const auto words = result.spirv.Words();
    for (std::size_t cursor = 5; cursor < words.size() && (words[cursor] >> 16u) != 0u; cursor += words[cursor] >> 16u) {
        const auto count = words[cursor] >> 16u;
        const auto op = words[cursor] & 0xffffu;
        if (op == spv::OpDecorate && count == 4u && words[cursor + 2u] == spv::DecorationSpecId && words[cursor + 3u] == ShaderRecompiler::PipelineSpecialization::WorkgroupMergeSingle) found.merged = true;
        if (op == spv::OpExecutionMode && count == 6u && words[cursor + 2u] == spv::ExecutionModeLocalSize) found.localSize = words[cursor + 3u] * words[cursor + 4u] * words[cursor + 5u];
    }
    return found;
}

ShaderRecompiler::RecompileResult Compile(AgcDriver::VulkanDevice& device, const GuestCode& code, std::array<std::uint32_t, 3> local, std::uint32_t factor, std::uint32_t ldsDwords, std::array<std::uint32_t, 3> groups) {
    const std::span<const std::uint32_t> words(code.words);
    const std::array<ShaderRecompiler::MemoryRegion, 1> memory{{{reinterpret_cast<std::uintptr_t>(words.data()), std::as_bytes(words)}}};
    const ShaderRecompiler::ShaderComputeStageInfo compute{local, ldsDwords, {true, true, true}, false, 3, {}};
    auto target = device.ComputeTarget(32);
    target.leanOverhead = ShaderRecompiler::BdaAbi::WorkgroupMergeParts(factor);
    ShaderRecompiler::RecompileRequest request{
        {ShaderStage::Compute, reinterpret_cast<std::uintptr_t>(words.data()), words, 0, {}},
        {32, 0, UserData(groups), compute, std::nullopt, std::nullopt, memory},
        target,
        {0, 0, 0, 128}
    };
    request.useCache = false;
    return ShaderRecompiler::Recompile(request);
}

std::uint32_t Packed(std::uint32_t x, std::uint32_t y, std::uint32_t z, std::uint32_t lane) {
    return x | (y << 8u) | (z << 16u) | (lane << 24u);
}

void CheckOutput(std::array<std::uint32_t, 3> local, std::array<std::uint32_t, 3> groups, const std::string& run) {
    const auto total = groups[0] * groups[1] * groups[2];
    for (std::uint32_t gz = 0; gz < groups[2]; ++gz) {
        for (std::uint32_t gy = 0; gy < groups[1]; ++gy) {
            for (std::uint32_t gx = 0; gx < groups[0]; ++gx) {
                const auto group = (gz * groups[1] + gy) * groups[0] + gx;
                for (std::uint32_t lz = 0; lz < local[2]; ++lz) {
                    for (std::uint32_t ly = 0; ly < local[1]; ++ly) {
                        for (std::uint32_t lx = 0; lx < local[0]; ++lx) {
                            const auto linear = (lz * local[1] + ly) * local[0] + lx;
                            const auto* record = &Output[(group * GuestThreads + linear) * RecordDwords];
                            const std::array<std::uint32_t, 4> expected{gx, gy, gz, Packed(lx, ly, lz, linear)};
                            for (std::uint32_t word = 0; word < RecordDwords; ++word) {
                                Require(record[word] == expected[word], run + ": group " + std::to_string(gx) + "," + std::to_string(gy) + "," + std::to_string(gz) + " thread " + std::to_string(lx) + "," + std::to_string(ly) + "," + std::to_string(lz) + " word " + std::to_string(word) + " is " + std::to_string(record[word]) + ", expected " + std::to_string(expected[word]));
                            }
                        }
                    }
                }
            }
        }
    }
    for (auto index = total * GuestThreads * RecordDwords; index + 4u < OutputDwords; ++index) {
        Require(Output[index] == Untouched, run + ": dword " + std::to_string(index) + " past the last guest workgroup was written");
    }
}

std::string Shape(std::array<std::uint32_t, 3> value) {
    return std::to_string(value[0]) + "x" + std::to_string(value[1]) + "x" + std::to_string(value[2]);
}

std::uint32_t Retries = 0;

template <typename TRun>
void RunChecked(std::array<std::uint32_t, 3> local, std::array<std::uint32_t, 3> groups, const std::string& run, TRun&& once) {
    for (std::uint32_t attempt = 0;; ++attempt) {
        ClearOutput();
        const auto suffix = once();
        AgcDriver::GuestMemory::FlushGpuWrites(reinterpret_cast<std::uintptr_t>(Output.data()), Output.size() * sizeof(std::uint32_t));
        if (Output[RecordDwords - 1u] == Untouched && attempt < 2u) {
            ++Retries;
            std::fprintf(stderr, "%s: no result reached the guest block, dispatching again\n", run.c_str());
            continue;
        }
        CheckOutput(local, groups, run + suffix);
        return;
    }
}

void CheckMapping(AgcDriver::VulkanDevice& device) {
    constexpr std::array<std::array<std::uint32_t, 3>, 3> locals{{{32, 1, 1}, {8, 4, 1}, {4, 2, 4}}};
    constexpr std::array<std::array<std::uint32_t, 3>, 8> grids{{{8, 1, 1}, {7, 1, 1}, {5, 3, 1}, {5, 3, 2}, {3, 1, 1}, {1, 1, 1}, {2, 5, 3}, {9, 1, 2}}};
    for (const auto& local : locals) {
        const auto code = IdCode(local, false);
        for (const std::uint32_t factor : {1u, 2u, 4u, 8u}) {
            const auto label = "local " + Shape(local) + " K=" + std::to_string(factor);
            for (const auto& groups : grids) {
                RunChecked(local, groups, label + " groups " + Shape(groups), [&] {
                    const auto result = Compile(device, code, local, factor, 0, groups);
                    const auto spirv = Inspect(result);
                    Require(spirv.merged == (factor > 1u), label + ": the compiled module's merge state is " + (spirv.merged ? "merged" : "unmerged"));
                    Require(spirv.localSize == GuestThreads * factor, label + ": the host workgroup holds " + std::to_string(spirv.localSize) + " invocations");
                    device.Dispatch(result, groups[0], groups[1], groups[2], {}, reinterpret_cast<std::uintptr_t>(code.words.data()));
                    device.WaitIdle();
                    return std::string();
                });
            }
        }
    }
}

void CheckRefusals(AgcDriver::VulkanDevice& device) {
    constexpr std::array<std::uint32_t, 3> local{32, 1, 1};
    constexpr std::array<std::uint32_t, 3> groups{5, 2, 1};
    struct Case {
        const char* name;
        bool barrier;
        std::uint32_t ldsDwords;
    };
    for (const auto& item : {Case{"a workgroup barrier", true, 0u}, Case{"LDS", false, 64u}}) {
        const auto code = IdCode(local, item.barrier, item.ldsDwords != 0u);
        RunChecked(local, groups, std::string("refused merge with ") + item.name, [&] {
            const auto result = Compile(device, code, local, 4, item.ldsDwords, groups);
            const auto spirv = Inspect(result);
            Require(!spirv.merged && spirv.localSize == GuestThreads, std::string("a program with ") + item.name + " was merged");
            device.Dispatch(result, groups[0], groups[1], groups[2], {}, reinterpret_cast<std::uintptr_t>(code.words.data()));
            device.WaitIdle();
            return std::string();
        });
    }
}

void CheckIndirect(AgcDriver::VulkanDevice& device) {
    constexpr std::array<std::uint32_t, 3> local{8, 4, 1};
    const auto code = IdCode(local, false);
    for (const auto& groups : {std::array<std::uint32_t, 3>{7, 2, 1}, std::array<std::uint32_t, 3>{6, 1, 3}}) {
        RunChecked(local, groups, "indirect " + Shape(groups), [&] {
            auto* arguments = Output.data() + OutputDwords - 4u;
            const auto result = Compile(device, code, local, 4, 0, groups);
            Require(Inspect(result).merged, "the indirect dispatch's program was not merged");
            std::memcpy(arguments, groups.data(), sizeof(groups));
            const auto outcome = device.DispatchIndirect(result, reinterpret_cast<std::uintptr_t>(arguments), {}, reinterpret_cast<std::uintptr_t>(code.words.data()));
            device.WaitIdle();
            std::printf("indirect %s: %s\n", Shape(groups).c_str(), outcome.cpuReason == 0 ? "group counts read on the GPU, one guest workgroup per host workgroup" : "group counts read on the CPU, merged");
            return std::string(outcome.cpuReason == 0 ? " (GPU arguments)" : " (CPU arguments)");
        });
    }
}

}

int main() {
    try {
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        if (device->ComputeTarget(32).subgroupSize != 32u) {
            std::puts("skipped, the device has no 32-lane compute subgroups");
            return VulkanTestSkipped;
        }
        std::string failure;
        try {
            CheckMapping(*device);
            CheckRefusals(*device);
            CheckIndirect(*device);
        } catch (const std::exception& error) {
            failure = error.what();
        }
        device->WaitIdle();
        for (auto* block : Blocks) ReleaseBlock(block);
        Require(failure.empty(), failure);
        std::printf("workgroup merge tests passed (%u dispatches repeated after no result reached the guest block)\n", Retries);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
