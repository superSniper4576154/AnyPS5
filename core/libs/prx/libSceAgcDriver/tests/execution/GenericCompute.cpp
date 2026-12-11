#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Draw.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Texture.hpp"
#include "Recompiler.hpp"
#include "CompiledVariant.hpp"
#include "Optimization/ResourceProgram.hpp"
#include "VulkanTestDevice.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include <spirv/unified1/spirv.hpp>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using AgcDriver::Graphics::Require;
using ShaderRecompiler::ShaderStage;

constexpr std::uint32_t Lanes = 32;
constexpr std::uint32_t InputBytes = 256;
constexpr std::uint32_t Fill = 0xdeadbeefu;
constexpr std::uint32_t ImageWidth = Lanes;
constexpr std::uint32_t ConvertedUintFormat = 34u;
constexpr std::uint32_t Image2D = 9u;
constexpr std::uint32_t SwizzleXYZ1 = 0x3acu;
constexpr std::uint32_t SwizzleZYX1 = 0x32eu;

constexpr std::uint32_t Rgba8Unorm = 56u;
constexpr std::uint32_t SwizzleXYZW = 0xfacu;
constexpr std::uint32_t SampleOpcode = 0x20u;
constexpr std::uint32_t SampleLodOpcode = 0x24u;
constexpr std::uint32_t ClampAddressing = 0x92u;
constexpr std::uint32_t MirrorXAddressing = 0x91u;
constexpr std::uint32_t Unnormalized = 1u << 15u;
constexpr std::uint32_t LodBiasBeyondLimit = 20u * 256u;
alignas(256) constexpr std::array<std::uint32_t, 7> BufferCopyCode{0x34020082u, 0xe0301000u, 0x80000201u, 0xbf8c3f70u, 0xe0701000u, 0x80010201u, 0xbf810000u};
alignas(256) constexpr std::array<std::uint32_t, 8> ImageLoadCode{0x7e020280u, 0xf0001f08u, 0x00000200u, 0xbf8c3f70u, 0x340c0084u, 0xe0781000u, 0x80020206u, 0xbf810000u};
alignas(256) std::array<std::uint8_t, InputBytes> Input{};
alignas(256) std::array<std::uint32_t, Lanes> BufferOutput{};
alignas(256) std::array<std::uint32_t, ImageWidth> Texels{};
alignas(256) std::array<std::uint32_t, Lanes * 4u> ImageOutput{};
alignas(256) std::array<std::uint32_t, ImageWidth> SampledTexels{};
alignas(256) std::array<std::uint32_t, Lanes * 4u> SampleOutput{};

struct SampleCase {
    const char* name;
    std::uint32_t opcode;
    std::uint32_t step;
    std::uint32_t start;
    std::array<std::uint32_t, 4> sampler;
};

constexpr std::array<SampleCase, 5> SampleCases{{
    {"image_sample_l, normalized, LOD bias beyond the device limit", SampleLodOpcode, 0x3d000000u, 0x3c800000u, {ClampAddressing, 0x00fff000u, LodBiasBeyondLimit, 0u}},
    {"image_sample_l, normalized, no bias", SampleLodOpcode, 0x3d000000u, 0x3c800000u, {ClampAddressing, 0x00fff000u, 0u, 0u}},
    {"image_sample_l, unnormalized, mirrored X", SampleLodOpcode, 0x3f800000u, 0xc1780000u, {MirrorXAddressing | Unnormalized, 0x00fff000u, 0u, 0u}},
    {"image_sample_l, unnormalized, clamped", SampleLodOpcode, 0x3f800000u, 0xc1780000u, {ClampAddressing | Unnormalized, 0x00fff000u, 0u, 0u}},
    {"image_sample, unnormalized, clamped", SampleOpcode, 0x3f800000u, 0x3f000000u, {ClampAddressing | Unnormalized, 0x00fff000u, 0u, 0u}},
}};

constexpr std::array<std::uint32_t, 14> SampleCode(std::uint32_t opcode, std::uint32_t step, std::uint32_t start) {
    return {0x34060084u, 0x7e280d00u, 0x102828ffu, step, 0x062828ffu, start, 0x7e2a0280u, 0x7e2c0280u, 0xf0000f08u | (opcode << 18u), 0x00610a14u, 0xbf8c3f70u, 0xe0781000u, 0x80000a03u, 0xbf810000u};
}

struct BufferCase {
    const char* name;
    std::uint32_t baseOffset;
    std::uint32_t records;
    bool present;
};

constexpr std::array<BufferCase, 6> BufferCases{{
    {"aligned", 0, 128, true},
    {"base +1", 1, 128, true},
    {"base +2", 2, 128, true},
    {"records 37", 0, 37, true},
    {"records 64 base +3", 3, 64, true},
    {"absent", 0, 128, false},
}};

constexpr std::array<std::optional<std::uint32_t>, 3> ImageCases{std::optional<std::uint32_t>{SwizzleXYZ1}, std::optional<std::uint32_t>{SwizzleZYX1}, std::optional<std::uint32_t>{}};

std::array<std::uint32_t, 4> BufferDescriptor(const void* data, std::uint32_t bytes) {
    const auto address = reinterpret_cast<std::uintptr_t>(data);
    return {static_cast<std::uint32_t>(address), static_cast<std::uint32_t>((address >> 32u) & 0xffffu), bytes, 0x31016facu};
}

std::array<std::uint32_t, 8> ImageDescriptor(std::uint32_t swizzle) {
    const auto address = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(Texels.data()));
    return {static_cast<std::uint32_t>(address >> 8u), static_cast<std::uint32_t>((address >> 40u) & 0xffu) | (ConvertedUintFormat << 20u) | (((ImageWidth - 1u) & 3u) << 30u), (ImageWidth - 1u) >> 2u, swizzle | (Image2D << 28u), 0u, 0u, 0u, 0u};
}

std::uint32_t TexelField(std::uint32_t texel, std::uint32_t selector) {
    if (selector == 0u) return 0u;
    if (selector == 1u) return 1u;
    return selector == 6u ? texel >> 22u : (texel >> ((selector - 4u) * 11u)) & 2047u;
}

std::string Hex(std::uint32_t value) {
    char text[16];
    std::snprintf(text, sizeof(text), "0x%08x", value);
    return text;
}

std::string ModeName(bool generic) {
    return generic ? "generic" : "specialized";
}

struct Built {
    std::shared_ptr<const ShaderRecompiler::RecompileResult> result;
    ShaderRecompiler::SpirvContentHash spirv;
    ShaderRecompiler::PipelineIdentity identity;
};

template <std::size_t TWords, std::size_t TUserWords>
Built Materialize(const AgcDriver::VulkanDevice& device, bool generic, std::array<std::uint32_t, TWords>& code, const std::array<std::uint32_t, TUserWords>& userData) {
    const std::array<ShaderRecompiler::MemoryRegion, 1> memory{{{reinterpret_cast<std::uintptr_t>(code.data()), std::as_bytes(std::span(code))}}};
    auto target = device.ComputeTarget(Lanes);
    target.genericCompute = generic;
    const ShaderRecompiler::ShaderComputeStageInfo compute{{Lanes, 1, 1}, 0u, {false, false, false}, false, 1};
    const ShaderRecompiler::RecompileRequest request{
        {ShaderStage::Compute, reinterpret_cast<std::uintptr_t>(code.data()), code, 0, {}},
        {Lanes, 0, userData, compute, std::nullopt, std::nullopt, memory},
        target,
        {0, 0, 0, 128}
    };
    const auto handle = ShaderRecompiler::PrepareShader(request);
    ShaderRecompiler::SrtRuntime runtime{};
    runtime.userData = userData;
    const auto capture = ShaderRecompiler::CaptureResources(request, runtime, *handle);
    auto result = ShaderRecompiler::MaterializeShader(request, *capture, *handle);
    Require(result != nullptr, "generic compute: the recompiler returned no result");
    if (generic) {
        const auto words = result->spirv.Words();
        for (std::size_t cursor = 5; cursor < words.size() && (words[cursor] >> 16u) != 0u; cursor += words[cursor] >> 16u) {
            Require((words[cursor] & 0xffffu) != spv::OpUnreachable, "generic compute: the generic module holds an OpUnreachable, which a descriptor read at run time can reach and which NVIDIA drivers turn into an invalid instruction pointer in an outlined function");
        }
    }
    return {result, result->spirv.ContentHash(), result->Identity()};
}

std::array<std::uint32_t, 8> BufferUserData(const BufferCase& test) {
    std::array<std::uint32_t, 8> userData{};
    const auto input = test.present ? BufferDescriptor(Input.data() + test.baseOffset, test.records) : std::array<std::uint32_t, 4>{0u, 0u, 0u, 0x31016facu};
    const auto output = BufferDescriptor(BufferOutput.data(), sizeof(BufferOutput));
    std::copy(input.begin(), input.end(), userData.begin());
    std::copy(output.begin(), output.end(), userData.begin() + 4);
    return userData;
}

std::array<std::uint32_t, 12> ImageUserData(std::optional<std::uint32_t> swizzle) {
    std::array<std::uint32_t, 12> userData{};
    const auto image = swizzle.has_value() ? ImageDescriptor(*swizzle) : std::array<std::uint32_t, 8>{};
    const auto output = BufferDescriptor(ImageOutput.data(), sizeof(ImageOutput));
    std::copy(image.begin(), image.end(), userData.begin());
    std::copy(output.begin(), output.end(), userData.begin() + 8);
    return userData;
}

std::string ImageCaseName(std::optional<std::uint32_t> swizzle) {
    return swizzle.has_value() ? "swizzle " + Hex(*swizzle) : "null T#";
}

void IdenticalSpirv(const AgcDriver::VulkanDevice& device) {
    alignas(256) auto bufferCode = BufferCopyCode;
    std::optional<Built> first;
    for (const auto& test : BufferCases) {
        const auto userData = BufferUserData(test);
        const auto built = Materialize(device, true, bufferCode, userData);
        if (!first) first = built;
        Require(built.spirv == first->spirv, std::string("generic compute, buffer copy, ") + test.name + ": the descriptor snapshot built another SPIR-V module than the " + BufferCases.front().name + " case");
        Require(built.identity == first->identity, std::string("generic compute, buffer copy, ") + test.name + ": the descriptor snapshot built another pipeline identity than the " + BufferCases.front().name + " case");
    }
    alignas(256) auto imageCode = ImageLoadCode;
    std::set<std::pair<std::uint64_t, std::uint64_t>> specialized;
    for (const auto swizzle : ImageCases) {
        const auto userData = ImageUserData(swizzle);
        const auto built = Materialize(device, false, imageCode, userData);
        specialized.insert({built.spirv.low, built.spirv.high});
    }
    Require(specialized.size() > 1u, "generic compute, image load: every descriptor snapshot built one specialized module, so the image snapshots do not reach a specialization constant and the generic test proves nothing");
    first.reset();
    for (const auto swizzle : ImageCases) {
        const auto userData = ImageUserData(swizzle);
        const auto built = Materialize(device, true, imageCode, userData);
        if (!first) first = built;
        Require(built.spirv == first->spirv, "generic compute, image load, " + ImageCaseName(swizzle) + ": the descriptor snapshot built another SPIR-V module than the first case");
        Require(built.identity == first->identity, "generic compute, image load, " + ImageCaseName(swizzle) + ": the descriptor snapshot built another pipeline identity than the first case");
    }
}

void MatchesSpecialized(AgcDriver::VulkanDevice& device) {
    alignas(256) auto bufferCode = BufferCopyCode;
    for (const auto& test : BufferCases) {
        std::array<std::array<std::uint32_t, Lanes>, 2> outputs{};
        for (const bool generic : {false, true}) {
            BufferOutput.fill(Fill);
            const auto userData = BufferUserData(test);
            const auto built = Materialize(device, generic, bufferCode, userData);
            device.Dispatch(*built.result, 1, 1, 1, {}, reinterpret_cast<std::uintptr_t>(bufferCode.data()));
            device.WaitIdle();
            for (std::uint32_t lane = 0; lane < Lanes; ++lane) {
                std::uint32_t expected = 0;
                if (test.present && lane * 4u + 4u <= test.records) std::memcpy(&expected, Input.data() + test.baseOffset + lane * 4u, sizeof(expected));
                Require(BufferOutput[lane] == expected, "generic compute, buffer copy, " + ModeName(generic) + ", " + test.name + ": lane " + std::to_string(lane) + " is " + Hex(BufferOutput[lane]) + ", expected " + Hex(expected));
            }
            outputs[generic ? 1u : 0u] = BufferOutput;
        }
        Require(outputs[0] == outputs[1], std::string("generic compute, buffer copy, ") + test.name + ": the generic pipeline wrote other words than the specialized one");
    }
    for (std::uint32_t x = 0; x < ImageWidth; ++x) Texels[x] = (x * 37u + 5u) | ((2047u - x * 13u) << 11u) | ((x * 29u + 700u) << 22u);
    alignas(256) auto imageCode = ImageLoadCode;
    for (const auto swizzle : ImageCases) {
        std::array<std::array<std::uint32_t, Lanes * 4u>, 2> outputs{};
        for (const bool generic : {false, true}) {
            ImageOutput.fill(Fill);
            const auto userData = ImageUserData(swizzle);
            const auto built = Materialize(device, generic, imageCode, userData);
            device.Dispatch(*built.result, 1, 1, 1, {}, reinterpret_cast<std::uintptr_t>(imageCode.data()));
            device.WaitIdle();
            for (std::uint32_t lane = 0; lane < Lanes; ++lane) {
                for (std::uint32_t component = 0; component < 4u; ++component) {
                    const auto expected = swizzle.has_value() ? TexelField(Texels[lane], (*swizzle >> (component * 3u)) & 7u) : 0u;
                    const auto actual = ImageOutput[lane * 4u + component];
                    Require(actual == expected || (!swizzle.has_value() && component == 3u && actual == 1u), "generic compute, image load, " + ModeName(generic) + ", " + ImageCaseName(swizzle) + ": lane " + std::to_string(lane) + " component " + std::to_string(component) + " read " + Hex(actual) + ", expected " + Hex(expected));
                }
            }
            outputs[generic ? 1u : 0u] = ImageOutput;
        }
        Require(outputs[0] == outputs[1], "generic compute, image load, " + ImageCaseName(swizzle) + ": the generic pipeline wrote other words than the specialized one");
    }
}

std::array<std::uint32_t, 16> SampleUserData(const std::array<std::uint32_t, 4>& sampler) {
    std::array<std::uint32_t, 16> userData{};
    const auto output = BufferDescriptor(SampleOutput.data(), sizeof(SampleOutput));
    const auto address = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(SampledTexels.data()));
    const std::array<std::uint32_t, 8> texture{static_cast<std::uint32_t>(address >> 8u), static_cast<std::uint32_t>((address >> 40u) & 0xffu) | (Rgba8Unorm << 20u) | (((ImageWidth - 1u) & 3u) << 30u), (ImageWidth - 1u) >> 2u, SwizzleXYZW | (Image2D << 28u), 0u, 0u, 0u, 0u};
    std::copy(output.begin(), output.end(), userData.begin());
    std::copy(texture.begin(), texture.end(), userData.begin() + 4);
    std::copy(sampler.begin(), sampler.end(), userData.begin() + 12);
    return userData;
}

void SamplingMatchesSpecialized(AgcDriver::VulkanDevice& device) {
    for (std::uint32_t x = 0; x < ImageWidth; ++x) SampledTexels[x] = (x * 8u + 3u) | ((255u - x * 7u) << 8u) | ((x * 5u + 40u) << 16u) | ((x * 3u + 100u) << 24u);
    std::map<std::array<std::uint32_t, 3>, std::pair<std::uint64_t, std::uint64_t>> genericSpirv;
    std::map<std::array<std::uint32_t, 3>, std::set<std::pair<std::uint64_t, std::uint64_t>>> specializedSpirv;
    std::map<std::array<std::uint32_t, 3>, std::size_t> casesOfCode;
    for (const auto& test : SampleCases) {
        alignas(256) auto code = SampleCode(test.opcode, test.step, test.start);
        ++casesOfCode[{test.opcode, test.step, test.start}];
        std::array<std::array<std::uint32_t, Lanes * 4u>, 2> outputs{};
        for (const bool generic : {false, true}) {
            SampleOutput.fill(Fill);
            const auto userData = SampleUserData(test.sampler);
            const auto built = Materialize(device, generic, code, userData);
            device.Dispatch(*built.result, 1, 1, 1, {}, reinterpret_cast<std::uintptr_t>(code.data()));
            device.WaitIdle();
            for (std::uint32_t word = 0; word < SampleOutput.size(); ++word) Require(SampleOutput[word] != Fill, std::string("generic compute, ") + test.name + ", " + ModeName(generic) + ": lane " + std::to_string(word / 4u) + " component " + std::to_string(word % 4u) + " was not written");
            outputs[generic ? 1u : 0u] = SampleOutput;
            if (!generic) specializedSpirv[{test.opcode, test.step, test.start}].insert({built.spirv.low, built.spirv.high});
            if (generic) {
                const auto [found, inserted] = genericSpirv.emplace(std::array<std::uint32_t, 3>{test.opcode, test.step, test.start}, std::pair{built.spirv.low, built.spirv.high});
                Require(inserted || found->second == std::pair{built.spirv.low, built.spirv.high}, std::string("generic compute, ") + test.name + ": the sampler state built another generic SPIR-V module than an earlier case with the same code");
            }
        }
        for (std::uint32_t word = 0; word < SampleOutput.size(); ++word) {
            Require(outputs[0][word] == outputs[1][word], std::string("generic compute, ") + test.name + ": lane " + std::to_string(word / 4u) + " component " + std::to_string(word % 4u) + " is " + Hex(outputs[1][word]) + " generic and " + Hex(outputs[0][word]) + " specialized");
        }
    }
    for (const auto& [code, count] : casesOfCode) {
        if (count > 1u) Require(specializedSpirv[code].size() == count, "generic compute, sampling: the sampler states of one code built one specialized module, so they do not reach a specialization constant and the comparison proves nothing");
    }
}

struct StoreCase {
    const char* name;
    std::uint32_t format;
    std::uint32_t bytesPerTexel;
};

constexpr std::array<StoreCase, 3> StoreCases{{
    {"8_UINT", 5u, 1u},
    {"16_UINT", 11u, 2u},
    {"32_UINT", 20u, 4u},
}};

alignas(256) std::array<std::uint32_t, Lanes * 4u> StoreInput{};
constexpr std::size_t GuestBlockBytes = 65536;

class GuestBlock {
public:
    GuestBlock() {
#ifdef _WIN32
        block = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, GuestBlockBytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
        block = static_cast<std::uint8_t*>(std::aligned_alloc(GuestBlockBytes, GuestBlockBytes));
#endif
        Require(block != nullptr, "generic compute: cannot allocate the guest block");
        GuestAllocations::Mutation().Add(block, GuestBlockBytes, true, true, true);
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

constexpr std::uint32_t Image3D = 10u;
constexpr std::uint32_t Half4Float = 71u;
constexpr std::uint32_t VolumeSide = 8u;
constexpr std::uint32_t VolumeLastLevel = 3u;

std::uint16_t HalfBits(float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto exponent = static_cast<std::int32_t>((bits >> 23u) & 0xffu) - 112;
    if ((bits & 0x7fffffffu) == 0u) return static_cast<std::uint16_t>((bits >> 16u) & 0x8000u);
    return static_cast<std::uint16_t>(((bits >> 16u) & 0x8000u) | (static_cast<std::uint32_t>(exponent) << 10u) | ((bits >> 13u) & 0x3ffu));
}

void StoreVolumeHalfMatchesSpecialized(AgcDriver::VulkanDevice& device, GuestBlock& block) {
    alignas(256) std::array<std::uint32_t, 10> code{0x34060084u, 0xe0381000u, 0x80030a03u, 0x7e3c0300u, 0x7e3e0280u, 0x7e400280u, 0xbf8c3f70u, 0xf0200f10u, 0x00010a1eu, 0xbf810000u};
    const std::span<std::uint8_t> stored(block.Data(), GuestBlockBytes);
    for (std::uint32_t lane = 0; lane < Lanes; ++lane) {
        for (std::uint32_t component = 0; component < 4u; ++component) StoreInput[lane * 4u + component] = std::bit_cast<std::uint32_t>(static_cast<float>(lane * 4u + component + 1u) * 0.125f);
    }
    std::array<std::vector<std::uint8_t>, 2> outputs{};
    for (const bool generic : {false, true}) {
        std::ranges::fill(stored, std::uint8_t{0xeeu});
        std::array<std::uint32_t, 16> userData{};
        const auto address = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(stored.data()));
        const std::array<std::uint32_t, 8> texture{static_cast<std::uint32_t>(address >> 8u), static_cast<std::uint32_t>((address >> 40u) & 0xffu) | (Half4Float << 20u) | (((VolumeSide - 1u) & 3u) << 30u), ((VolumeSide - 1u) >> 2u) | ((VolumeSide - 1u) << 14u), SwizzleXYZW | (VolumeLastLevel << 16u) | (Image3D << 28u), VolumeSide - 1u, 0u, 0u, 0u};
        const auto input = BufferDescriptor(StoreInput.data(), sizeof(StoreInput));
        std::copy(texture.begin(), texture.end(), userData.begin() + 4);
        std::copy(input.begin(), input.end(), userData.begin() + 12);
        const auto built = Materialize(device, generic, code, userData);
        device.Dispatch(*built.result, 1, 1, 1, {}, reinterpret_cast<std::uintptr_t>(code.data()));
        device.WaitIdle();
        AgcDriver::Graphics::StorageTexture::FlushPending(reinterpret_cast<std::uintptr_t>(stored.data()), stored.size(), nullptr, "test");
        device.WaitIdle();
        for (std::uint32_t lane = 0; lane < VolumeSide; ++lane) {
            for (std::uint32_t component = 0; component < 4u; ++component) {
                std::uint16_t half = 0;
                std::memcpy(&half, stored.data() + lane * 8u + component * 2u, sizeof(half));
                const auto expected = HalfBits(std::bit_cast<float>(StoreInput[lane * 4u + component]));
                Require(half == expected, std::string("generic compute, image_store 16_16_16_16_FLOAT volume with mips, ") + ModeName(generic) + ": texel " + std::to_string(lane) + " component " + std::to_string(component) + " is " + Hex(half) + ", expected " + Hex(expected));
            }
        }
        outputs[generic ? 1u : 0u].assign(stored.begin(), stored.end());
    }
    Require(outputs[0] == outputs[1], "generic compute, image_store 16_16_16_16_FLOAT volume with mips: the generic pipeline stored other bytes than the specialized one");
}

struct FormattedStoreCase {
    const char* name;
    std::uint32_t format;
    std::uint32_t bytes;
};

constexpr std::array<FormattedStoreCase, 3> FormattedStoreCases{{
    {"8_UINT", 5u, 1u},
    {"16_UINT", 11u, 2u},
    {"32_UINT", 20u, 4u},
}};

alignas(256) std::array<std::uint32_t, Lanes> FormattedInput{};
alignas(256) std::array<std::uint8_t, Lanes * 4u> FormattedOutput{};

void FormattedStoresMatchSpecialized(AgcDriver::VulkanDevice& device) {
    alignas(256) std::array<std::uint32_t, 7> code{0x34020082u, 0xe0301000u, 0x80000201u, 0xbf8c3f70u, 0xe0101000u, 0x80010201u, 0xbf810000u};
    for (std::uint32_t lane = 0; lane < Lanes; ++lane) FormattedInput[lane] = lane * 3u + 7u;
    for (const auto& test : FormattedStoreCases) {
        std::array<std::array<std::uint8_t, Lanes * 4u>, 2> outputs{};
        for (const bool generic : {false, true}) {
            FormattedOutput.fill(0xeeu);
            std::array<std::uint32_t, 8> userData{};
            const auto input = BufferDescriptor(FormattedInput.data(), sizeof(FormattedInput));
            auto output = BufferDescriptor(FormattedOutput.data(), sizeof(FormattedOutput));
            output[3] = 0x30000204u | (test.format << 12u);
            std::copy(input.begin(), input.end(), userData.begin());
            std::copy(output.begin(), output.end(), userData.begin() + 4);
            const auto built = Materialize(device, generic, code, userData);
            device.Dispatch(*built.result, 1, 1, 1, {}, reinterpret_cast<std::uintptr_t>(code.data()));
            device.WaitIdle();
            for (std::uint32_t lane = 0; lane < Lanes; ++lane) {
                std::uint32_t stored = 0;
                std::memcpy(&stored, FormattedOutput.data() + lane * 4u, test.bytes);
                const auto mask = test.bytes == 4u ? 0xffffffffu : (1u << (test.bytes * 8u)) - 1u;
                const auto expected = FormattedInput[lane] & mask;
                Require(stored == expected, std::string("generic compute, buffer_store_format_x ") + test.name + ", " + ModeName(generic) + ": lane " + std::to_string(lane) + " stored " + Hex(stored) + ", expected " + Hex(expected));
            }
            outputs[generic ? 1u : 0u] = FormattedOutput;
        }
        Require(outputs[0] == outputs[1], std::string("generic compute, buffer_store_format_x ") + test.name + ": the generic pipeline stored other bytes than the specialized one");
    }
}

void SplitSelectsByCode(AgcDriver::VulkanDevice& device) {
    const auto split = AgcDriver::VulkanDevice::GenericComputeSplit();
    Require(split.active && split.bits == 1u && split.residue == 0u && !split.invert, "generic compute split: APS5_GENERIC_COMPUTE_SPLIT=1:0 was not parsed");
    alignas(256) auto bufferCode = BufferCopyCode;
    alignas(256) auto imageCode = ImageLoadCode;
    alignas(256) auto sampleCode = SampleCode(SampleLodOpcode, 0x3d000000u, 0x3c800000u);
    std::array<bool, 2> seen{};
    for (const auto code : {std::span<const std::uint32_t>(bufferCode), std::span<const std::uint32_t>(imageCode), std::span<const std::uint32_t>(sampleCode)}) {
        const auto hash = AgcDriver::VulkanDevice::GenericProgramHash(code);
        const bool expected = (hash & 1u) == 0u;
        seen[expected ? 1u : 0u] = true;
        Require(AgcDriver::VulkanDevice::GenericComputeFor(code) == expected, "generic compute split: a program's choice disagrees with its code hash");
        const auto target = device.ComputeTarget(Lanes, 0x1000u, code);
        Require(target.genericCompute == expected, "generic compute split: ComputeTarget does not follow the program's code hash");
        Require(device.ComputeTarget(Lanes, 0x2000u, code).genericCompute == expected, "generic compute split: the choice depends on the program address");
    }
    Require(!device.ComputeTarget(Lanes, 0x1000u).genericCompute, "generic compute split: a target without program code is generic");
    Require(seen[0] || seen[1], "generic compute split: no program was classified");
}

void StoresMatchSpecialized(AgcDriver::VulkanDevice& device) {
    alignas(256) std::array<std::uint32_t, 9> code{0x34060084u, 0xe0381000u, 0x80030a03u, 0x7e3c0300u, 0x7e3e0280u, 0xbf8c3f70u, 0xf0201108u, 0x00010a1eu, 0xbf810000u};
    GuestBlock block;
    const std::span<std::uint8_t> stored(block.Data(), ImageWidth * 4u);
    for (std::uint32_t lane = 0; lane < Lanes; ++lane) StoreInput[lane * 4u] = lane * 7u + 11u;
    for (const auto& test : StoreCases) {
        std::array<std::vector<std::uint8_t>, 2> outputs{};
        for (const bool generic : {false, true}) {
            std::ranges::fill(stored, std::uint8_t{0xeeu});
            std::array<std::uint32_t, 16> userData{};
            const auto address = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(stored.data()));
            const std::array<std::uint32_t, 8> texture{static_cast<std::uint32_t>(address >> 8u), static_cast<std::uint32_t>((address >> 40u) & 0xffu) | (test.format << 20u) | (((ImageWidth - 1u) & 3u) << 30u), (ImageWidth - 1u) >> 2u, 0xfacu | (Image2D << 28u), 0u, 0u, 0u, 0u};
            const auto input = BufferDescriptor(StoreInput.data(), sizeof(StoreInput));
            std::copy(texture.begin(), texture.end(), userData.begin() + 4);
            std::copy(input.begin(), input.end(), userData.begin() + 12);
            const auto built = Materialize(device, generic, code, userData);
            device.Dispatch(*built.result, 1, 1, 1, {}, reinterpret_cast<std::uintptr_t>(code.data()));
            device.WaitIdle();
            AgcDriver::Graphics::StorageTexture::FlushPending(reinterpret_cast<std::uintptr_t>(stored.data()), stored.size(), nullptr, "test");
            device.WaitIdle();
            for (std::uint32_t lane = 0; lane < Lanes; ++lane) {
                std::uint32_t texel = 0;
                std::memcpy(&texel, stored.data() + lane * test.bytesPerTexel, test.bytesPerTexel);
                const auto mask = test.bytesPerTexel == 4u ? 0xffffffffu : (1u << (test.bytesPerTexel * 8u)) - 1u;
                Require(texel == ((lane * 7u + 11u) & mask), std::string("generic compute, image_store ") + test.name + ", " + ModeName(generic) + ": texel " + std::to_string(lane) + " is " + Hex(texel) + ", expected " + Hex((lane * 7u + 11u) & mask));
            }
            outputs[generic ? 1u : 0u].assign(stored.begin(), stored.end());
        }
        Require(outputs[0] == outputs[1], std::string("generic compute, image_store ") + test.name + ": the generic pipeline stored other bytes than the specialized one");
    }
    StoreVolumeHalfMatchesSpecialized(device, block);
}

}

int main(int argc, char** argv) {
    try {
        const std::string mode = argc == 2 ? std::string(argv[1]) : std::string();
        if (argc > 2 || (!mode.empty() && mode != "--identical-spirv" && mode != "--matches-specialized" && mode != "--sampling" && mode != "--image-store" && mode != "--split" && mode != "--formatted-store")) {
            std::cerr << "usage: agc_driver_generic_compute_tests [--identical-spirv|--matches-specialized|--sampling|--image-store|--split|--formatted-store]\n";
            return 1;
        }
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        for (std::uint32_t index = 0; index < InputBytes; ++index) Input[index] = static_cast<std::uint8_t>(index * 41u + 3u + (index >> 3u));
        if (mode.empty() || mode == "--identical-spirv") IdenticalSpirv(*device);
        if (mode.empty() || mode == "--matches-specialized") MatchesSpecialized(*device);
        if (mode.empty() || mode == "--sampling") SamplingMatchesSpecialized(*device);
        if (mode.empty() || mode == "--image-store") StoresMatchSpecialized(*device);
        if (mode == "--split") SplitSelectsByCode(*device);
        if (mode.empty() || mode == "--formatted-store") FormattedStoresMatchSpecialized(*device);
        std::puts("generic compute tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
