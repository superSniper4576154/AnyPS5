#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Draw.hpp"
#include "Recompiler.hpp"
#include "VulkanTestDevice.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <span>
#include <string>
#include <vector>

namespace {

using AgcDriver::Graphics::Require;
using ShaderRecompiler::ShaderStage;

constexpr std::uint32_t Lanes = 64;
constexpr std::uint32_t Stride = 4;
constexpr std::uint32_t Untouched = 0xdeadbeefu;
alignas(256) std::array<std::uint32_t, Lanes * Stride> Output{};
alignas(256) std::array<std::uint32_t, 16> Source{};

alignas(256) constexpr std::array<std::uint32_t, 14> BranchCode{
    0xf4200200, 0xfa000004, 0xbf8cc07f, 0xbf008008, 0xbf850008, 0x36020081, 0x7d8a0280,
    0x7e14026a, 0x7e16026b, 0xe0702000, 0x80010a00, 0xe0702004, 0x80010b00, 0xbf810000,
};

alignas(256) constexpr std::array<std::uint32_t, 16> InvalidatingCode{
    0xf4800000, 0xfa000000, 0xf4200200, 0xfa000004, 0xbf8cc07f, 0xbf008008, 0xbf850008, 0x36020081,
    0x7d8a0280, 0x7e14026a, 0x7e16026b, 0xe0702000, 0x80010a00, 0xe0702004, 0x80010b00, 0xbf810000,
};

std::array<std::uint32_t, 4> BufferDescriptor(const void* data, std::uint32_t records, std::uint32_t stride) {
    const auto address = reinterpret_cast<std::uintptr_t>(data);
    return {static_cast<std::uint32_t>(address), static_cast<std::uint32_t>((address >> 32u) & 0xffffu) | (stride << 16u), records, 0x11016facu};
}

bool Run(AgcDriver::VulkanDevice& device, std::span<const std::uint32_t> code, bool spanned, std::uint32_t flag) {
    Output.fill(Untouched);
    Source.fill(0x5ca1ab1eu);
    Source[1] = flag;
    std::vector<std::uint32_t> userData(8, 0u);
    const auto source = BufferDescriptor(Source.data(), static_cast<std::uint32_t>(Source.size()), 4u);
    const auto output = BufferDescriptor(Output.data(), Lanes, Stride * 4u);
    std::copy(source.begin(), source.end(), userData.begin());
    std::copy(output.begin(), output.end(), userData.begin() + 4);
    const auto address = reinterpret_cast<std::uintptr_t>(code.data());
    const std::array<ShaderRecompiler::MemoryRegion, 1> memory{{{address, std::as_bytes(code)}}};
    const ShaderRecompiler::ShaderComputeStageInfo compute{{Lanes, 1, 1}, Lanes * 2u, {false, false, false}, false, 1};
    ShaderRecompiler::RecompileRequest request{
        {ShaderStage::Compute, address, code, 0, {}},
        {Lanes, 0, userData, compute, std::nullopt, std::nullopt, memory},
        device.Target(),
        {0, 0, 0, 128}
    };
    request.target.spannedWaves = spanned;
    request.useCache = false;
    const auto result = ShaderRecompiler::Recompile(request);
    device.Dispatch(result, 1, 1, 1, {}, address);
    device.WaitIdle();
    return result.fullSubgroups;
}

void Check(bool spanned, std::uint32_t flag) {
    const auto name = std::string(spanned ? "spanned" : "two-lane") + ", flag " + std::to_string(flag);
    for (std::uint32_t lane = 0; lane < Lanes; ++lane) {
        const std::array<std::uint32_t, 2> expected{flag != 0u ? 0xaaaaaaaau : Untouched, flag != 0u ? 0xaaaaaaaau : Untouched};
        for (std::uint32_t word = 0; word < expected.size(); ++word) {
            const auto actual = Output[lane * Stride + word];
            Require(actual == expected[word], name + ": lane " + std::to_string(lane) + " word " + std::to_string(word) + " is " + std::to_string(actual) + ", expected " + std::to_string(expected[word]));
        }
    }
}

}

int main() {
    try {
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        if (device->Target().subgroupSize < 32) {
            std::printf("skipped, subgroup size %u cannot hold a wave32\n", device->Target().subgroupSize);
            return VulkanTestSkipped;
        }
        const bool spannable = device->Target().subgroupSize == 32u && device->ComputeFullSubgroups();
        if (!spannable) std::puts("spanned mode skipped: the device has no full 32-lane compute subgroups");
        const bool proof = std::getenv("APS5_NO_SPANNED_SCALAR_LOADS") == nullptr;
        for (const bool spanned : {false, true}) {
            if (spanned && !spannable) continue;
            for (const std::uint32_t flag : {0x5ca1ab1eu, 0u, 1u}) {
                const bool spans = Run(*device, BranchCode, spanned, flag);
                Require(spans == (spanned && proof), spans ? "the program spans host subgroups although APS5_NO_SPANNED_SCALAR_LOADS or two-lane mode was asked" : "a ballot under a branch on a scalar buffer load did not span two host subgroups");
                Check(spanned, flag);
                Require(!Run(*device, InvalidatingCode, spanned, flag), "a program that invalidates the scalar cache spans host subgroups on a branch decided by a scalar buffer load");
                Check(spanned, flag);
            }
        }
        std::printf("spanned scalar branch tests passed (two-lane%s)\n", spannable ? " and spanned" : "");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
