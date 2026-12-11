#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Draw.hpp"
#include "Recompiler.hpp"
#include "CompiledVariant.hpp"
#include "RuntimeBufferDescriptors.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "Optimization/DescriptorBindingBuilder.hpp"
#include "Optimization/ResourceProgram.hpp"
#include "VulkanTestDevice.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using AgcDriver::Graphics::Require;
using ShaderRecompiler::ShaderStage;

constexpr std::uint32_t Lanes = 32;
constexpr std::uint32_t InputBytes = 256;
constexpr std::uint32_t Fill = 0xdeadbeefu;
alignas(256) std::array<std::uint8_t, InputBytes> Input{};
alignas(256) std::array<std::uint32_t, Lanes> Output{};

alignas(256) constexpr std::array<std::uint32_t, 7> Code{
    0x34020082, 0xe0301000, 0x80000201, 0xbf8c3f70, 0xe0701000, 0x80010201, 0xbf810000,
};

struct Case {
    const char* name;
    std::uint32_t baseOffset;
    std::uint32_t records;
    bool present;
};

std::array<std::uint32_t, 4> BufferDescriptor(const void* data, std::uint32_t bytes) {
    const auto address = reinterpret_cast<std::uintptr_t>(data);
    return {static_cast<std::uint32_t>(address), static_cast<std::uint32_t>((address >> 32u) & 0xffffu), bytes, 0x31016facu};
}

std::string Hex(std::uint32_t value) {
    char text[16];
    std::snprintf(text, sizeof(text), "0x%08x", value);
    return text;
}

ShaderRecompiler::RecompileRequest Request(std::span<const std::uint32_t> userData, const ShaderRecompiler::SpirvTarget& target, std::span<const ShaderRecompiler::MemoryRegion> memory) {
    const ShaderRecompiler::ShaderComputeStageInfo compute{{Lanes, 1, 1}, 0u, {false, false, false}, false, 1};
    return {
        {ShaderStage::Compute, reinterpret_cast<std::uintptr_t>(Code.data()), Code, 0, {}},
        {Lanes, 0, userData, compute, std::nullopt, std::nullopt, memory},
        target,
        {0, 0, 0, 128}
    };
}

void Run(AgcDriver::VulkanDevice& device, bool registrationModules, bool coherent = false, ShaderRecompiler::RuntimeSpecializationMode specialization = ShaderRecompiler::RuntimeSpecializationMode::Off) {
    alignas(256) auto code = Code;
    if (coherent) code[1] |= 0x4000u;
    const bool runtimeTable = specialization != ShaderRecompiler::RuntimeSpecializationMode::Off;
    const std::string mode = runtimeTable ? "runtime specialization table" : registrationModules ? "registration modules" : "specialized modules";
    const std::array<ShaderRecompiler::MemoryRegion, 1> memory{{{reinterpret_cast<std::uintptr_t>(code.data()), std::as_bytes(std::span(code))}}};
    std::array<std::uint32_t, 8> userData{};
    auto target = device.ComputeTarget(Lanes);
    target.registrationModules = registrationModules;
    target.runtimeSpecialization = specialization;
    if (runtimeTable) target.runtimeSpecializationMinWords = 0u;
    auto request = Request(userData, target, memory);
    request.shader.code = code;
    request.shader.codeAddress = reinterpret_cast<std::uintptr_t>(code.data());
    const auto handle = ShaderRecompiler::PrepareShader(request);
    const std::array<Case, 7> cases{{
        {"aligned", 0, 128, true},
        {"base +1", 1, 128, true},
        {"base +2", 2, 128, true},
        {"base +3", 3, 128, true},
        {"records 37", 0, 37, true},
        {"records 64 base +2", 2, 64, true},
        {"absent", 0, 128, false},
    }};
    std::optional<ShaderRecompiler::SpirvContentHash> module;
    for (std::uint32_t pass = 0; pass < (runtimeTable ? 2u : 1u); ++pass) {
        for (const auto& test : cases) {
            Output.fill(Fill);
            const auto input = test.present ? BufferDescriptor(Input.data() + test.baseOffset, test.records) : std::array<std::uint32_t, 4>{0u, 0u, 0u, 0x31016facu};
            const auto output = BufferDescriptor(Output.data(), sizeof(Output));
            std::copy(input.begin(), input.end(), userData.begin());
            std::copy(output.begin(), output.end(), userData.begin() + 4);
            ShaderRecompiler::SrtRuntime runtime{};
            runtime.userData = userData;
            const auto capture = ShaderRecompiler::CaptureResources(request, runtime, *handle);
            const auto result = ShaderRecompiler::MaterializeShader(request, *capture, *handle);
            Require(!result->registrationModule, "buffer descriptor runtime, " + mode + ", " + test.name + ": a compute shader was emitted in registration form");
            if (runtimeTable && pass == 1u) {
                if (!module) module = result->spirv.ContentHash();
                Require(result->spirv.ContentHash() == *module, "buffer descriptor runtime, " + mode + ", " + test.name + ": once every V# was seen, the V# built another module than the first case");
            }
            device.Dispatch(*result, 1, 1, 1, {}, reinterpret_cast<std::uintptr_t>(Code.data()));
            device.WaitIdle();
            for (std::uint32_t lane = 0; lane < Lanes; ++lane) {
                std::uint32_t expected = 0;
                if (test.present && lane * 4u + 4u <= test.records) std::memcpy(&expected, Input.data() + test.baseOffset + lane * 4u, sizeof(expected));
                Require(Output[lane] == expected, "buffer descriptor runtime, " + mode + ", pass " + std::to_string(pass) + ", " + test.name + ": lane " + std::to_string(lane) + " is " + Hex(Output[lane]) + ", expected " + Hex(expected));
            }
        }
    }
}

constexpr std::array<std::uint32_t, 7> IndexedCode{0x34020082u, 0xe0302000u, 0x80000200u, 0xbf8c3f70u, 0xe0701000u, 0x80010201u, 0xbf810000u};

void LearnedRuntimeBuffers(AgcDriver::VulkanDevice& device) {
    alignas(256) auto code = IndexedCode;
    const std::array<ShaderRecompiler::MemoryRegion, 1> memory{{{reinterpret_cast<std::uintptr_t>(code.data()), std::as_bytes(std::span(code))}}};
    std::array<std::uint32_t, 8> userData{};
    const auto materialize = [&](bool learned, std::uint32_t stride) {
        const auto records = stride == 0u ? InputBytes : InputBytes / stride;
        auto target = device.ComputeTarget(Lanes);
        target.runtimeBufferFields = learned;
        auto request = Request(userData, target, memory);
        request.shader.code = code;
        request.shader.codeAddress = reinterpret_cast<std::uintptr_t>(code.data());
        const auto handle = ShaderRecompiler::PrepareShader(request);
        auto input = BufferDescriptor(Input.data(), records);
        input[1] |= stride << 16u;
        const auto output = BufferDescriptor(Output.data(), sizeof(Output));
        std::copy(input.begin(), input.end(), userData.begin());
        std::copy(output.begin(), output.end(), userData.begin() + 4);
        Output.fill(Fill);
        ShaderRecompiler::SrtRuntime runtime{};
        runtime.userData = userData;
        const auto capture = ShaderRecompiler::CaptureResources(request, runtime, *handle);
        const auto result = ShaderRecompiler::MaterializeShader(request, *capture, *handle);
        device.Dispatch(*result, 1, 1, 1, {}, reinterpret_cast<std::uintptr_t>(code.data()));
        device.WaitIdle();
        const std::string name = std::string(learned ? "learned run-time buffer fields" : "specialized buffer fields") + ", stride " + std::to_string(stride);
        for (std::uint32_t lane = 0; lane < Lanes; ++lane) {
            std::uint32_t expected = 0;
            if (lane < records) std::memcpy(&expected, Input.data() + lane * stride, sizeof(expected));
            Require(Output[lane] == expected, "buffer descriptor runtime, " + name + ": lane " + std::to_string(lane) + " read " + Hex(Output[lane]) + ", expected " + Hex(expected));
        }
        return std::pair{result->spirv.ContentHash(), result->Identity()};
    };
    const auto folded = materialize(false, 4u);
    Require(materialize(false, 8u) != folded, "buffer descriptor runtime, specialized buffer fields: a V# whose stride differs built the same module and pipeline, so the stride is not a specialization constant and the learned test proves nothing");
    Require(materialize(true, 4u) == folded, "buffer descriptor runtime, learned run-time buffer fields: a program seen with one V# built another module or pipeline than with the switch off");
    const auto shared = materialize(true, 8u);
    Require(shared.first != folded.first && shared.second != folded.second, "buffer descriptor runtime, learned run-time buffer fields: a V# whose stride differs did not move the program to the run-time path");
    for (const auto stride : {0u, 4u, 8u}) Require(materialize(true, stride) == shared, "buffer descriptor runtime, learned run-time buffer fields, stride " + std::to_string(stride) + ": once the stride was seen to differ, the V# built another module or pipeline than the shared one");
}

void LearnedRuntimeBufferTable() {
    using ShaderRecompiler::RuntimeBufferFieldTable;
    using Table = RuntimeBufferFieldTable;
    Table table(3u);
    std::vector<std::vector<std::uint32_t>> stored;
    Require(!table.Seed({}, [&](const std::vector<std::uint32_t>& words) { stored.push_back(words); }), "an empty seed of learned buffer fields was decoded");
    std::vector<Table::Sample> first(3u);
    first[0] = {true, false, false, 0x00040000u, 0x31016facu, 1u, 2u};
    first[1] = {true, true, true, 0x00000000u, 0x31016facu, 1u, 2u};
    Require(table.Observe(first) == 0u && stored.size() == 1u && table.Generation() == 0u && table.Mask() == std::vector<std::uint8_t>(3u, 0u), "the first V# of each buffer was not recorded as known with no field read at run time");
    auto second = first;
    second[0].tail = 3u;
    second[0].misalignment = 1u;
    second[1].tail = 3u;
    second[2] = {true, false, false, 0x00080000u, 0x00000001u, 0u, 0u};
    Require(table.Observe(second) == 1u && table.Mask() == std::vector<std::uint8_t>{0u, Table::Tail, 0u} && table.Generation() == 1u, "a differing tail was learned only where scalar loads read it, a misalignment only where the buffer is written, and a first V# nowhere");
    auto third = second;
    third[0].word1 = 0x00080000u;
    third[1].misalignment = 3u;
    third[2].present = false;
    third[2].word3 = 0u;
    Require(table.Observe(third) == 1u && table.Mask() == std::vector<std::uint8_t>{Table::Word1, Table::Tail | Table::Misalignment, 0u} && table.Generation() == 2u, "a differing stride or written misalignment was not learned, or a null V# was compared");
    Require(table.Observe(third) == 0u && table.Generation() == 2u, "a V# already seen changed the learned fields");
    const auto words = Table::Encode(table.Slots());
    std::vector<Table::Slot> decoded;
    Require(Table::Decode(words, 3u, decoded) && decoded == table.Slots(), "learned buffer fields do not survive Encode and Decode");
    Require(!Table::Decode(words, 4u, decoded), "learned buffer fields of another buffer count were accepted");
    auto corrupt = words;
    corrupt[1] = 0x20u << 1u;
    Require(!Table::Decode(corrupt, 3u, decoded), "learned buffer fields with an unknown field bit were accepted");
    Require(!stored.empty() && stored.back() == words, "the table was not stored when it learned a field");
    Table reseeded(3u);
    Require(reseeded.Seed(stored.back(), {}) && reseeded.Mask() == table.Mask() && reseeded.Generation() != 0u, "reseeding lost the learned fields");
    ShaderRecompiler::CompiledVariant variant;
    variant.info.info.buffers.resize(2u);
    variant.info.info.buffers[0].runtimeFields = Table::Word1;
    variant.runtimeFieldUses = {static_cast<std::uint8_t>(Table::Word1 | Table::Word3), Table::Word1};
    Require(ShaderRecompiler::RuntimeBufferFieldsCurrent(variant, std::vector<std::uint8_t>{static_cast<std::uint8_t>(Table::Word1 | Table::Tail), Table::Tail}), "a learned field the module does not read made the module stale");
    Require(!ShaderRecompiler::RuntimeBufferFieldsCurrent(variant, std::vector<std::uint8_t>{static_cast<std::uint8_t>(Table::Word1 | Table::Word3), 0u}), "a learned field the module folds left the module current");
    namespace Descriptors = ShaderRecompiler::RuntimeBufferDescriptors;
    Require(Descriptors::ParseMode(nullptr) == Descriptors::Mode::Off && Descriptors::ParseMode("") == Descriptors::Mode::Off && Descriptors::ParseMode("0") == Descriptors::Mode::Off, "an unset, empty or 0 APS5_RUNTIME_BUFFER_DESCRIPTORS is not off");
    Require(Descriptors::ParseMode("learned") == Descriptors::Mode::Learned && Descriptors::ParseMode("1") == Descriptors::Mode::Full, "APS5_RUNTIME_BUFFER_DESCRIPTORS=learned is not the learned mode, or 1 is not the full mode");
}

void EagerRuntimeBufferTable() {
    using Table = ShaderRecompiler::RuntimeBufferFieldTable;
    std::vector<Table::Sample> first(3u);
    first[0] = {true, false, false, 0x00040000u, 0x31016facu, 1u, 2u};
    first[1] = {true, true, true, 0x00000000u, 0x31016facu, 1u, 2u};
    auto differing = first;
    differing[0].word1 = 0x00080000u;
    differing[1].tail = 3u;
    differing[1].misalignment = 3u;
    Table learned(3u);
    std::vector<std::vector<std::uint32_t>> stored;
    Require(!learned.Seed({}, [&](const std::vector<std::uint32_t>& words) { stored.push_back(words); }) && !learned.Eager(), "a table built without eager reads every field at run time");
    Require(learned.Observe(first) == 0u && learned.Mask() == std::vector<std::uint8_t>(3u, 0u) && learned.Generation() == 0u && stored.size() == 1u, "a table built without eager read a field at run time from the first V# of a buffer");
    const auto knownOnly = stored.back();
    ShaderRecompiler::BufferResource readOnly;
    readOnly.read = true;
    auto scalarWritten = readOnly;
    scalarWritten.scalar = true;
    scalarWritten.written = true;
    auto atomic = readOnly;
    atomic.atomic = true;
    const auto plain = static_cast<std::uint8_t>(Table::Word1 | Table::Word3);
    const auto misaligned = static_cast<std::uint8_t>(plain | Table::Misalignment);
    const std::vector<ShaderRecompiler::BufferResource> buffers{readOnly, scalarWritten, atomic};
    Require(ShaderRecompiler::LearnableBufferFields(buffers) == std::vector<std::uint8_t>{plain, Table::AllFields, misaligned}, "the fields learning can mark were not word 1 and word 3 for every buffer, the tail only where scalar loads read it, and the misalignment only where the buffer is written");
    const auto eligible = ShaderRecompiler::LearnableBufferFields(buffers);
    Table eager(eligible);
    std::vector<std::vector<std::uint32_t>> eagerStored;
    Require(eager.Mask() == eligible && eager.Generation() == 0u, "an eager table did not read every field learning could mark for every buffer at run time before any V#");
    Require(!eager.Seed({}, [&](const std::vector<std::uint32_t>& words) { eagerStored.push_back(words); }) && eager.Eager() && eager.Mask() == eligible, "a table did not keep that it reads every buffer field at run time from its first build");
    Require(eager.Observe(first) == 0u && eager.Mask() == eligible && eager.Generation() == 0u, "a first V# changed the fields an eager table reads at run time");
    Require(!eagerStored.empty() && eagerStored.back() == Table::Encode(eager.Slots()) && eager.Slots()[0].known && !eager.Slots()[2].known, "an eager table did not store the buffers it has seen");
    Require(eager.Observe(differing) == 0u && eager.Observe(first) == 0u && eager.Generation() == 0u && eager.Slots()[0].word1 == first[0].word1, "a differing V# changed an eager table that already reads every field at run time");
    Table eagerNullOnly(std::vector<std::uint8_t>{misaligned});
    std::vector<Table::Sample> null(1u);
    Require(eagerNullOnly.Observe(null) == 0u && eagerNullOnly.Observe(std::span(first).first(1u)) == 0u && eagerNullOnly.Mask() == std::vector<std::uint8_t>{misaligned} && eagerNullOnly.Generation() == 0u, "a null or a present V# changed the fields an eager table reads at run time");
    Table eagerSeeded(eligible);
    Require(eagerSeeded.Seed(knownOnly, {}) && eagerSeeded.Mask() == eligible && eagerSeeded.Generation() == 0u, "an eager table seeded with fields learned without it did not read every field learning could mark for every buffer");
    auto everyField = eager.Slots();
    for (auto& slot : everyField) slot.runtime = Table::AllFields;
    Table eagerFromEvery(eligible);
    Require(eagerFromEvery.Seed(Table::Encode(everyField), {}) && eagerFromEvery.Mask() == eligible, "an eager table seeded with every field of a buffer kept a field learning never marks");
    Table learnedSeeded(3u);
    Require(learnedSeeded.Seed(knownOnly, {}) && learnedSeeded.Mask() == std::vector<std::uint8_t>(3u, 0u) && learnedSeeded.Generation() == 0u, "a table built without eager widened a seeded buffer");
    Table reseeded(3u);
    Require(reseeded.Seed(eagerStored.back(), {}) && reseeded.Mask() == eager.Mask(), "fields an eager table read at run time were lost when stored and seeded without eager");
    namespace Descriptors = ShaderRecompiler::RuntimeBufferDescriptors;
    Require(Descriptors::ParseEagerDwords(nullptr) == 0u && Descriptors::ParseEagerDwords("") == 0u && Descriptors::ParseEagerDwords("0") == 0u && Descriptors::ParseEagerDwords("370000") == 370000u, "APS5_RUNTIME_BUFFER_DESCRIPTORS_WORDS was not read as a number of guest code dwords");
    for (const char* bad : {"x", "12x", "-1", " ", "1.5"}) {
        bool threw = false;
        try {
            static_cast<void>(Descriptors::ParseEagerDwords(bad));
        } catch (const std::runtime_error&) {
            threw = true;
        }
        Require(threw, std::string("APS5_RUNTIME_BUFFER_DESCRIPTORS_WORDS=") + bad + " was accepted");
    }
}

void LearnedRuntimeImageTable() {
    using Table = ShaderRecompiler::RuntimeImageFieldTable;
    Table table(2u);
    std::vector<std::vector<std::uint32_t>> stored;
    Require(!table.Seed({}, [&](const std::vector<std::uint32_t>& words) { stored.push_back(words); }), "an empty seed of learned image fields was decoded");
    std::vector<Table::Sample> first(2u);
    first[0] = {true, true, true, 3u, 0x3acu, {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u}};
    first[1] = {true, true, false, 1u, 0x3acu, {9u, 10u, 11u, 12u, 13u, 14u, 15u, 16u}};
    Require(table.Observe(first) == 0u && stored.size() == 1u && table.Generation() == 0u && table.Mask() == std::vector<std::uint8_t>(2u, 0u), "the first T# of each image was not recorded as known with no field read at run time");
    std::vector<Table::Sample> nulls(2u);
    nulls[0].observed = true;
    nulls[1].observed = true;
    Require(table.Observe(nulls) == 1u && table.Mask() == std::vector<std::uint8_t>{Table::Presence, 0u} && table.Generation() == 1u, "a null T# after a present one was not learned as presence where the image is eligible, or was learned where it is not");
    auto swizzled = first;
    swizzled[0].swizzle = 0x32eu;
    swizzled[1].swizzle = 0x32eu;
    Require(table.Observe(swizzled) == 0u && table.Mask() == std::vector<std::uint8_t>{Table::Presence | Table::Swizzle, 0u} && table.Generation() == 2u, "a differing swizzle was not learned where the image is eligible, or was learned where it is not");
    Require(table.Observe(swizzled) == 0u && table.Generation() == 2u, "a T# already seen changed the learned fields");
    Require(table.Slots()[0].words == first[0].words && table.Slots()[0].swizzle == 0x3acu, "the first present T# of an image was not kept");
    const auto words = Table::Encode(table.Slots());
    std::vector<Table::Slot> decoded;
    Require(Table::Decode(words, 2u, decoded) && decoded == table.Slots(), "learned image fields do not survive Encode and Decode");
    Require(!Table::Decode(words, 3u, decoded), "learned image fields of another image count were accepted");
    auto unknown = words;
    unknown[1] = 1u | 4u | (4u << 3u);
    Require(!Table::Decode(unknown, 2u, decoded), "learned image fields with an unknown field bit were accepted");
    auto ineligible = words;
    ineligible[1 + Table::SlotWords] = 1u | (static_cast<std::uint32_t>(Table::Presence) << 3u);
    Require(!Table::Decode(ineligible, 2u, decoded), "a learned image field of an ineligible image was accepted");
    Require(!stored.empty() && stored.back() == words, "the table was not stored when it learned a field");
    Table reseeded(2u);
    Require(reseeded.Seed(stored.back(), {}) && reseeded.Mask() == table.Mask() && reseeded.Generation() != 0u, "reseeding lost the learned image fields");
    Table nullFirst(1u);
    Require(nullFirst.Observe(std::span(nulls).first(1u)) == 0u && nullFirst.Observe(std::span(first).first(1u)) == 1u && nullFirst.Mask() == std::vector<std::uint8_t>{Table::Presence}, "a present T# after a null one was not learned as presence");
    Table eager(2u, true);
    Require(eager.Eager() && !table.Eager(), "a table did not keep whether it reads image fields at run time from the first present T#");
    Require(eager.Observe(first) == 1u && eager.Mask() == std::vector<std::uint8_t>{Table::AllFields, 0u} && eager.Generation() == 1u, "an eager table did not read every field of an eligible image at run time from its first present T#, or did for an ineligible one");
    Require(eager.Observe(nulls) == 0u && eager.Observe(swizzled) == 0u && eager.Generation() == 1u, "a null T# or a differing swizzle changed an eager table that already reads them at run time");
    Table eagerNullFirst(1u, true);
    Require(eagerNullFirst.Observe(std::span(nulls).first(1u)) == 0u && eagerNullFirst.Mask() == std::vector<std::uint8_t>{0u}, "an eager table learned a field from a null T# before any present one");
    Table eagerSeeded(2u, true);
    Require(eagerSeeded.Seed(stored.front(), {}) && eagerSeeded.Mask() == std::vector<std::uint8_t>{Table::AllFields, 0u} && eagerSeeded.Generation() != 0u, "an eager table seeded with fields learned without it did not widen the eligible image");
    ShaderRecompiler::CompiledVariant variant;
    variant.info.info.images.resize(2u);
    variant.info.info.imageRuntimeFields = {Table::Presence};
    Require(ShaderRecompiler::RuntimeImageFieldsCurrent(variant, std::vector<std::uint8_t>{Table::Presence, 0u}), "a module that reads the learned image fields was stale");
    Require(!ShaderRecompiler::RuntimeImageFieldsCurrent(variant, std::vector<std::uint8_t>{static_cast<std::uint8_t>(Table::Presence | Table::Swizzle)}) && !ShaderRecompiler::RuntimeImageFieldsCurrent(variant, std::vector<std::uint8_t>{}), "a module that folds a learned image field, or reads an unlearned one, was current");
}

constexpr std::uint32_t ImageWidth = Lanes;
constexpr std::uint32_t ConvertedUintFormat = 34u;
constexpr std::uint32_t Image2D = 9u;
constexpr std::uint32_t SwizzleXYZ1 = 0x3acu;
constexpr std::uint32_t SwizzleZYX1 = 0x32eu;
constexpr std::array<std::uint32_t, 8> ImageLoadCode{0x7e020280u, 0xf0001f08u, 0x00000200u, 0xbf8c3f70u, 0x340c0084u, 0xe0781000u, 0x80020206u, 0xbf810000u};
alignas(256) std::array<std::uint32_t, ImageWidth> Texels{};
alignas(256) std::array<std::uint32_t, Lanes * 4u> ImageOutput{};

std::array<std::uint32_t, 8> ImageDescriptor(std::uint32_t swizzle) {
    const auto address = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(Texels.data()));
    return {static_cast<std::uint32_t>(address >> 8u), static_cast<std::uint32_t>((address >> 40u) & 0xffu) | (ConvertedUintFormat << 20u) | (((ImageWidth - 1u) & 3u) << 30u), (ImageWidth - 1u) >> 2u, swizzle | (Image2D << 28u), 0u, 0u, 0u, 0u};
}

std::uint32_t TexelField(std::uint32_t texel, std::uint32_t selector) {
    if (selector == 0u) return 0u;
    if (selector == 1u) return 1u;
    return selector == 6u ? texel >> 22u : (texel >> ((selector - 4u) * 11u)) & 2047u;
}

void LearnedRuntimeImages(AgcDriver::VulkanDevice& device) {
    for (std::uint32_t x = 0; x < ImageWidth; ++x) Texels[x] = (x * 37u + 5u) | ((2047u - x * 13u) << 11u) | ((x * 29u + 700u) << 22u);
    alignas(256) auto code = ImageLoadCode;
    const std::array<ShaderRecompiler::MemoryRegion, 1> memory{{{reinterpret_cast<std::uintptr_t>(code.data()), std::as_bytes(std::span(code))}}};
    std::array<std::uint32_t, 12> userData{};
    const auto materialize = [&](bool learned, std::optional<std::uint32_t> swizzle) {
        auto target = device.ComputeTarget(Lanes);
        target.runtimeBufferFields = learned;
        auto request = Request(userData, target, memory);
        request.shader.code = code;
        request.shader.codeAddress = reinterpret_cast<std::uintptr_t>(code.data());
        const auto handle = ShaderRecompiler::PrepareShader(request);
        const auto image = swizzle.has_value() ? ImageDescriptor(*swizzle) : std::array<std::uint32_t, 8>{};
        const auto output = BufferDescriptor(ImageOutput.data(), sizeof(ImageOutput));
        std::copy(image.begin(), image.end(), userData.begin());
        std::copy(output.begin(), output.end(), userData.begin() + 8);
        ImageOutput.fill(Fill);
        ShaderRecompiler::SrtRuntime runtime{};
        runtime.userData = userData;
        const auto capture = ShaderRecompiler::CaptureResources(request, runtime, *handle);
        const auto result = ShaderRecompiler::MaterializeShader(request, *capture, *handle);
        device.Dispatch(*result, 1, 1, 1, {}, reinterpret_cast<std::uintptr_t>(code.data()));
        device.WaitIdle();
        const std::string name = std::string(learned ? "learned run-time image fields" : "specialized image fields") + (swizzle.has_value() ? ", swizzle " + Hex(*swizzle) : ", null T#");
        for (std::uint32_t lane = 0; lane < Lanes; ++lane) {
            for (std::uint32_t component = 0; component < 4u; ++component) {
                const auto expected = swizzle.has_value() ? TexelField(Texels[lane], (*swizzle >> (component * 3u)) & 7u) : 0u;
                const auto actual = ImageOutput[lane * 4u + component];
                Require(actual == expected || (!swizzle.has_value() && component == 3u && actual == 1u), "buffer descriptor runtime, " + name + ": lane " + std::to_string(lane) + " component " + std::to_string(component) + " read " + Hex(actual) + ", expected " + Hex(expected));
            }
        }
        return std::pair{result->spirv.ContentHash(), result->Identity()};
    };
    const auto folded = materialize(false, SwizzleXYZ1);
    Require(materialize(false, std::nullopt).first != folded.first, "buffer descriptor runtime, specialized image fields: a null T# built the same module as a present one, so the image mode is not specialized and the learned test proves nothing");
    Require(materialize(false, SwizzleZYX1).first != folded.first, "buffer descriptor runtime, specialized image fields: a T# whose swizzle differs built the same module, so the swizzle is not specialized and the learned test proves nothing");
    Require(materialize(true, SwizzleXYZ1) == folded, "buffer descriptor runtime, learned run-time image fields: a program seen with one T# built another module or pipeline than with the switch off");
    const auto present = materialize(true, std::nullopt);
    Require(present.first != folded.first && present.second != folded.second, "buffer descriptor runtime, learned run-time image fields: a null T# did not move the program to the run-time presence test");
    Require(materialize(true, SwizzleXYZ1) == present, "buffer descriptor runtime, learned run-time image fields: once a null T# was seen, a present T# built another module or pipeline than the shared one");
    const auto shared = materialize(true, SwizzleZYX1);
    Require(shared.first != present.first && shared.second != present.second, "buffer descriptor runtime, learned run-time image fields: a T# whose swizzle differs did not move the program to the run-time swizzle");
    for (const auto swizzle : {std::optional<std::uint32_t>{SwizzleXYZ1}, std::optional<std::uint32_t>{}, std::optional<std::uint32_t>{SwizzleZYX1}}) {
        Require(materialize(true, swizzle) == shared, "buffer descriptor runtime, learned run-time image fields: once presence and swizzle were learned, a T# built another module or pipeline than the shared one");
    }
}

void ScalarReads(AgcDriver::VulkanDevice& device) {
    constexpr std::array<std::uint32_t, 8> scalarCode{0x34020082u, 0xf4200200u, 0xfa000004u, 0xbf8cc07fu, 0x7e040208u, 0xe0701000u, 0x80010201u, 0xbf810000u};
    std::array<std::uint32_t, 8> userData{};
    const auto output = BufferDescriptor(Output.data(), sizeof(Output));
    std::copy(output.begin(), output.end(), userData.begin() + 4);
    auto request = Request(userData, device.ComputeTarget(Lanes), {});
    request.shader.code = scalarCode;
    request.shader.codeAddress = reinterpret_cast<std::uintptr_t>(scalarCode.data());
    request.useCache = false;
    std::uint32_t expected = 0;
    std::memcpy(&expected, Input.data() + 4u, sizeof(expected));
    for (const auto ignoredWord1 : {0u, 0x40000000u}) {
        for (const auto word : {0u, 0x31016facu, 0x91b00f2eu, 0xffffffffu}) {
            auto input = BufferDescriptor(Input.data(), InputBytes);
            input[1] |= ignoredWord1;
            input[3] = word;
            std::copy(input.begin(), input.end(), userData.begin());
            Output.fill(Fill);
            const auto result = ShaderRecompiler::Recompile(request);
            device.Dispatch(result, 1, 1, 1);
            device.WaitIdle();
            Require(std::all_of(Output.begin(), Output.end(), [expected](std::uint32_t value) { return value == expected; }), "scalar buffer read changed with ignored descriptor word " + Hex(word));
        }
    }
    constexpr std::array<std::uint32_t, 13> mixedCode{0xf4200200u, 0xfa000004u, 0xbf8cc07fu, 0x34020082u, 0xe0301000u, 0x80000201u, 0xbf8c3f70u, 0xe0701000u, 0x80010201u, 0x7e060208u, 0xe0701000u, 0x80010301u, 0xbf810000u};
    for (const auto code : {std::span<const std::uint32_t>(Code), std::span<const std::uint32_t>(mixedCode)}) {
        request.shader.code = code;
        request.shader.codeAddress = reinterpret_cast<std::uintptr_t>(code.data());
        try {
            static_cast<void>(ShaderRecompiler::Recompile(request));
        } catch (const std::runtime_error& error) {
            Require(std::string(error.what()).find("buffer descriptor uses an unsupported type") != std::string::npos, "vector buffer descriptor failed for another reason");
            char words[64];
            std::snprintf(words, sizeof(words), "(buffer 0 V# %08x %08x %08x %08x)", userData[0], userData[1], userData[2], userData[3]);
            Require(std::string(error.what()).find(words) != std::string::npos, std::string("unsupported buffer descriptor error does not name ") + words + ": " + error.what());
            continue;
        }
        throw std::runtime_error("a vector or mixed buffer access accepted a non-buffer descriptor type");
    }
    for (const auto code : {std::span<const std::uint32_t>(Code), std::span<const std::uint32_t>(mixedCode)}) {
        request.shader.code = code;
        request.shader.codeAddress = reinterpret_cast<std::uintptr_t>(code.data());
        auto input = BufferDescriptor(Input.data(), InputBytes);
        std::copy(input.begin(), input.end(), userData.begin());
        Output.fill(Fill);
        const auto baselineResult = ShaderRecompiler::Recompile(request);
        device.Dispatch(baselineResult, 1, 1, 1);
        device.WaitIdle();
        const auto baseline = Output;
        input[1] |= 0x40000000u;
        std::copy(input.begin(), input.end(), userData.begin());
        Output.fill(Fill);
        const auto result = ShaderRecompiler::Recompile(request);
        device.Dispatch(result, 1, 1, 1);
        device.WaitIdle();
        Require(Output == baseline, "vector or mixed buffer read changed with reserved bit 30 set");
    }
    request.shader.code = scalarCode;
    request.shader.codeAddress = reinterpret_cast<std::uintptr_t>(scalarCode.data());
    struct BoundsCase {
        std::uint32_t stride;
        std::uint32_t records;
        bool inBounds;
    };
    constexpr std::array<BoundsCase, 8> bounds{{
        {0u, 0u, false}, {0u, 7u, false}, {0u, 8u, true}, {1u, 7u, false},
        {2u, 3u, false}, {2u, 4u, true}, {4u, 0x40000000u, true}, {0x3fffu, 0xffffffffu, true},
    }};
    GuestAllocations::Mutation().Add(Input.data(), Input.size(), true, false, true);
    for (const auto& test : bounds) {
        auto input = BufferDescriptor(Input.data(), test.records);
        input[1] |= test.stride << 16u;
        std::copy(input.begin(), input.end(), userData.begin());
        Output.fill(Fill);
        const auto result = ShaderRecompiler::Recompile(request);
        ShaderRecompiler::DescriptorValue descriptor{};
        std::copy(input.begin(), input.end(), descriptor.dwords.begin());
        descriptor.dwordCount = 4u;
        const auto expectedTail = test.records == 0u ? 0u : (test.stride == 0u ? test.records : test.stride * test.records) & 3u;
        Require(ShaderRecompiler::BufferSpecializationFields(descriptor, {}, 0u).tail == expectedTail, "scalar buffer size tail differs for stride " + std::to_string(test.stride) + " records " + std::to_string(test.records));
        device.Dispatch(result, 1, 1, 1);
        device.WaitIdle();
        const auto value = test.inBounds ? expected : 0u;
        Require(std::all_of(Output.begin(), Output.end(), [value](std::uint32_t word) { return word == value; }), "scalar buffer bounds differ for stride " + std::to_string(test.stride) + " records " + std::to_string(test.records));
    }
    std::uint32_t unalignedExpected = 0;
    std::memcpy(&unalignedExpected, Input.data() + 4u, sizeof(unalignedExpected));
    for (const auto& [base, records, value] : {std::tuple{Input.data() + 2u, 6u, 0u}, std::tuple{Input.data() + 2u, 8u, unalignedExpected}, std::tuple{static_cast<std::uint8_t*>(nullptr), 8u, 0u}}) {
        const auto input = BufferDescriptor(base, records);
        std::copy(input.begin(), input.end(), userData.begin());
        Output.fill(Fill);
        const auto result = ShaderRecompiler::Recompile(request);
        device.Dispatch(result, 1, 1, 1);
        device.WaitIdle();
        Require(std::all_of(Output.begin(), Output.end(), [value](std::uint32_t word) { return word == value; }), "scalar buffer read differs for base " + Hex(static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(base))) + " records " + std::to_string(records) + ": " + Hex(Output[0]));
    }
    constexpr std::array<std::uint32_t, 6> storeCode{0x34020082u, 0x7e0402ffu, 0x12345678u, 0xe0701000u, 0x80000201u, 0xbf810000u};
    auto oversized = BufferDescriptor(reinterpret_cast<const void*>(std::uintptr_t{0x10000000000u}), 0xffffffffu);
    oversized[1] |= 2u << 16u;
    std::copy(oversized.begin(), oversized.end(), userData.begin());
    for (const auto code : {std::span<const std::uint32_t>(scalarCode), std::span<const std::uint32_t>(Code)}) {
        request.shader.code = code;
        request.shader.codeAddress = reinterpret_cast<std::uintptr_t>(code.data());
        Output.fill(Fill);
        const auto readResult = ShaderRecompiler::Recompile(request);
        device.Dispatch(readResult, 1, 1, 1);
        device.WaitIdle();
        Require(std::all_of(Output.begin(), Output.end(), [](std::uint32_t word) { return word == 0u; }), "read through an oversized V# before any store returned " + Hex(Output[0]));
    }
    request.shader.code = storeCode;
    request.shader.codeAddress = reinterpret_cast<std::uintptr_t>(storeCode.data());
    const auto storeResult = ShaderRecompiler::Recompile(request);
    device.Dispatch(storeResult, 1, 1, 1);
    device.WaitIdle();
    const auto null = BufferDescriptor(nullptr, 8u);
    std::copy(null.begin(), null.end(), userData.begin());
    request.shader.code = scalarCode;
    request.shader.codeAddress = reinterpret_cast<std::uintptr_t>(scalarCode.data());
    Output.fill(Fill);
    const auto nullResult = ShaderRecompiler::Recompile(request);
    device.Dispatch(nullResult, 1, 1, 1);
    device.WaitIdle();
    Require(std::all_of(Output.begin(), Output.end(), [](std::uint32_t word) { return word == 0u; }), "scalar read through a null V# after a store through an oversized V# returned " + Hex(Output[0]));
    GuestAllocations::Mutation().Remove(Input.data());
}

void DisabledDescriptors(AgcDriver::VulkanDevice& device) {
    constexpr std::uint32_t Value = 0x12345678u;
    alignas(256) static constexpr std::array<std::uint32_t, 5> formattedStore{0x7e0202ffu, Value, 0xe0102000u, 0x80000100u, 0xbf810000u};
    alignas(256) static constexpr std::array<std::uint32_t, 6> rawStore{0x34020082u, 0x7e0402ffu, Value, 0xe0701000u, 0x80000201u, 0xbf810000u};
    alignas(256) static constexpr std::array<std::uint32_t, 7> formattedLoad{0x34020082u, 0xe0002000u, 0x80000200u, 0xbf8c3f70u, 0xe0701000u, 0x80010201u, 0xbf810000u};
    alignas(256) static constexpr std::array<std::uint32_t, 4> atomicAdd{0x34020082u, 0xe0c81000u, 0x80000201u, 0xbf810000u};
    alignas(256) static constexpr std::array<std::uint32_t, 9> rawStoreX2{0x34020083u, 0x7e0402ffu, Value, 0x7e060302u, 0x7e080302u, 0x7e0a0302u, 0xe0741000u, 0x80000201u, 0xbf810000u};
    alignas(256) static constexpr std::array<std::uint32_t, 9> rawStoreX4{0x34020084u, 0x7e0402ffu, Value, 0x7e060302u, 0x7e080302u, 0x7e0a0302u, 0xe0781000u, 0x80000201u, 0xbf810000u};
    alignas(256) static constexpr std::array<std::uint32_t, 9> formattedStoreXyzw{0x34020084u, 0x7e0402ffu, Value, 0x7e060302u, 0x7e080302u, 0x7e0a0302u, 0xe01c1000u, 0x80000201u, 0xbf810000u};
    alignas(256) static constexpr std::array<std::uint32_t, 9> formattedStoreD16Xyzw{0x34020083u, 0x7e0402ffu, Value, 0x7e060302u, 0x7e080302u, 0x7e0a0302u, 0xe21c1000u, 0x80000201u, 0xbf810000u};
    std::array<std::uint32_t, 8> userData{};
    auto request = Request(userData, device.ComputeTarget(Lanes), {});
    request.useCache = false;
    const auto output = BufferDescriptor(Output.data(), sizeof(Output));
    std::copy(output.begin(), output.end(), userData.begin() + 4);
    const auto dispatch = [&](std::span<const std::uint32_t> code, const std::array<std::uint32_t, 4>& descriptor) {
        request.shader.code = code;
        request.shader.codeAddress = reinterpret_cast<std::uintptr_t>(code.data());
        std::copy(descriptor.begin(), descriptor.end(), userData.begin());
        Output.fill(Fill);
        const auto result = ShaderRecompiler::Recompile(request);
        device.Dispatch(result, 1, 1, 1);
        device.WaitIdle();
    };
    const auto all = [](std::uint32_t expected) { return std::all_of(Output.begin(), Output.end(), [expected](std::uint32_t value) { return value == expected; }); };
    const auto raw = [](const void* data, std::uint32_t bytes, std::uint32_t word3) {
        auto descriptor = BufferDescriptor(data, bytes);
        descriptor[3] = word3;
        return descriptor;
    };
    const auto strided = [](const void* data, std::uint32_t word3) {
        auto descriptor = BufferDescriptor(data, Lanes);
        descriptor[1] |= 4u << 16u;
        descriptor[3] = word3;
        return descriptor;
    };
    std::array<std::uint32_t, Lanes> input{};
    std::memcpy(input.data(), Input.data(), sizeof(input));
    dispatch(Code, raw(Input.data(), InputBytes, 0x31016facu));
    Require(Output == input, "raw load through a TYPE 0 32_FLOAT V# did not read the buffer");
    dispatch(formattedLoad, strided(Input.data(), 0x31014facu));
    Require(Output == input, "formatted load through a TYPE 0 32_UINT V# did not read the buffer");
    dispatch(rawStore, raw(Output.data(), sizeof(Output), 0x31016facu));
    Require(all(Value), "raw store through a TYPE 0 32_FLOAT V# did not write every lane");
    dispatch(formattedStore, strided(Output.data(), 0x31016facu));
    Require(all(Value), "formatted store through a TYPE 0 32_FLOAT V# did not write every lane");
    dispatch(Code, raw(Input.data(), InputBytes, 0x31000facu));
    Require(all(0u), "raw load through a TYPE 0 FORMAT 0 V# did not return 0");
    dispatch(formattedLoad, strided(Input.data(), 0x31000facu));
    Require(all(0u), "formatted load through a TYPE 0 FORMAT 0 V# did not return 0");
    dispatch(rawStoreX2, raw(Output.data(), sizeof(Output), 0x31016facu));
    Require(all(Value), "two-dword store through a TYPE 0 32_FLOAT V# did not write every word");
    dispatch(rawStoreX4, raw(Output.data(), sizeof(Output), 0x31016facu));
    Require(all(Value), "four-dword store through a TYPE 0 32_FLOAT V# did not write every word");
    dispatch(formattedStoreXyzw, raw(Output.data(), sizeof(Output), 0x3104dfacu));
    Require(all(Value), "formatted xyzw store through a TYPE 0 32_32_32_32_FLOAT V# did not write every word");
    for (const auto word3 : {0x31000facu, 0x91000facu, 0x91016facu, 0x91b00facu, 0xd1000facu, 0xd1016facu, 0x9104dfacu, 0xd104dfacu}) {
        dispatch(rawStore, raw(Output.data(), sizeof(Output), word3));
        Require(all(Fill), "raw store through V# word 3 " + Hex(word3) + " wrote memory");
        dispatch(formattedStore, strided(Output.data(), word3));
        Require(all(Fill), "formatted store through V# word 3 " + Hex(word3) + " wrote memory");
        for (const auto& [code, access] : {std::pair{std::span<const std::uint32_t>(rawStoreX2), "two-dword store"}, std::pair{std::span<const std::uint32_t>(rawStoreX4), "four-dword store"},
                 std::pair{std::span<const std::uint32_t>(formattedStoreXyzw), "formatted xyzw store"}, std::pair{std::span<const std::uint32_t>(formattedStoreD16Xyzw), "formatted d16 xyzw store"}}) {
            dispatch(code, raw(Output.data(), sizeof(Output), word3));
            Require(all(Fill), std::string(access) + " through V# word 3 " + Hex(word3) + " wrote memory");
        }
    }
    dispatch(formattedStore, {0x02100b00u, 0xc3c00000u, 0x010dc1dfu, 0x91b00facu});
    Require(all(Fill), "store through an image T# read as a V# wrote memory");
    const auto rejects = [&](std::span<const std::uint32_t> code, std::uint32_t word3, const char* access) {
        bool rejected = false;
        try {
            dispatch(code, raw(Output.data(), sizeof(Output), word3));
        } catch (const std::runtime_error& error) {
            const auto message = std::string(error.what());
            Require(message.find("buffer descriptor uses an unsupported type") != std::string::npos && message.find("first used at pc 0x") != std::string::npos, std::string(access) + " through V# word 3 " + Hex(word3) + " failed for another reason: " + message);
            rejected = true;
        }
        Require(rejected, std::string(access) + " accepted V# word 3 " + Hex(word3));
    };
    for (const auto word3 : {0x71000facu, 0x71016facu, 0xb107ffacu, 0xf107ffacu}) {
        rejects(Code, word3, "a raw load");
        rejects(rawStore, word3, "a raw store");
        rejects(formattedStore, word3, "a formatted store");
    }
}

}

// A table's learned slots survive a run: Encode/Decode round-trips them, a table of another slot
// count is refused, and Learn hands the whole table to the store only when a slot becomes known.
void PersistedSubstitutes() {
    using ShaderRecompiler::BufferSubstitute;
    using ShaderRecompiler::BufferSubstituteTable;
    std::vector<BufferSubstitute> slots(3);
    slots[1] = {0x00040000u, 0x5204u, 1u, 2u, true};
    const auto words = BufferSubstituteTable::Encode(slots);
    std::vector<BufferSubstitute> decoded;
    Require(BufferSubstituteTable::Decode(words, 3u, decoded) && decoded == slots, "learned buffer substitutes do not survive Encode and Decode");
    Require(!BufferSubstituteTable::Decode(words, 4u, decoded), "a stored table of another slot count was accepted");
    auto corrupt = words;
    corrupt.back() = 2u;
    Require(!BufferSubstituteTable::Decode(corrupt, 3u, decoded), "a stored table with a bad flag was accepted");
    BufferSubstituteTable table(std::vector<BufferSubstitute>(3));
    std::vector<std::vector<BufferSubstitute>> stored;
    table.Seed(slots, [&](const std::vector<BufferSubstitute>& learned) { stored.push_back(learned); });
    Require(table.Slots() == slots && stored.empty(), "seeding a table stored it or lost its slots");
    table.Learn(1, {7u, 7u, 7u, 7u, true});
    Require(stored.empty() && table.Slots()[1] == slots[1], "a slot a seed already knew was learned again");
    table.Learn(2, {0x00080000u, 0x14204u, 0u, 0u, true});
    Require(stored.size() == 1 && stored[0][2].known && stored[0][2].word1 == 0x00080000u && stored[0][1] == slots[1], "a newly learned slot was not stored with the table");
}

void PersistedVaryingSpecialization() {
    using ShaderRecompiler::VaryingSpecializationTable;
    const auto mip = ShaderRecompiler::PipelineSpecialization::MipCountBase + 1u;
    VaryingSpecializationTable table(4u);
    std::vector<std::vector<std::uint32_t>> stored;
    Require(table.Seed({}, [&](const std::vector<std::uint32_t>& words) { stored.push_back(words); }), "an empty seed of observed configurations was refused");
    static_cast<void>(table.Observe(std::vector<ShaderRecompiler::PipelineSpecializationConstant>{{mip, 1u}}, 0u));
    static_cast<void>(table.Observe(std::vector<ShaderRecompiler::PipelineSpecializationConstant>{{mip, 2u}}, 0u));
    Require(stored.size() == 2u, "each new observed configuration was not stored");
    std::vector<VaryingSpecializationTable::Configuration> decoded;
    Require(VaryingSpecializationTable::Decode(stored.back(), 4u, decoded) && decoded == table.Snapshot()->configurations, "observed configurations do not survive Encode and Decode");
    Require(!VaryingSpecializationTable::Decode(stored.back(), 5u, decoded), "stored configurations of another constant count were accepted");
    VaryingSpecializationTable reseeded(4u);
    std::vector<std::vector<std::uint32_t>> restored;
    Require(reseeded.Seed(stored.back(), [&](const std::vector<std::uint32_t>& words) { restored.push_back(words); }) && reseeded.Snapshot()->varying == std::vector<std::uint32_t>{mip}, "reseeding lost the varying constant");
    static_cast<void>(reseeded.Observe(std::vector<ShaderRecompiler::PipelineSpecializationConstant>{{mip, 1u}}, 0u));
    Require(restored.empty(), "a reseeded configuration was stored again");
}

int main(int argc, char** argv) {
    try {
        PersistedSubstitutes();
        PersistedVaryingSpecialization();
        LearnedRuntimeBufferTable();
        LearnedRuntimeImageTable();
        EagerRuntimeBufferTable();
        if (argc == 2 && std::string(argv[1]) == "--eager-runtime-buffers") {
            std::puts("buffer descriptor eager run-time buffer field tests passed");
            return 0;
        }
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        for (std::uint32_t index = 0; index < InputBytes; ++index) Input[index] = static_cast<std::uint8_t>(index * 41u + 3u + (index >> 3u));
        if (argc == 2 && std::string(argv[1]) == "--learned-runtime-buffers") {
            LearnedRuntimeBuffers(*device);
            std::puts("buffer descriptor learned run-time buffer field tests passed");
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--learned-runtime-images") {
            LearnedRuntimeImages(*device);
            std::puts("buffer descriptor learned run-time image field tests passed");
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--runtime-specialization") {
            Run(*device, false, false, ShaderRecompiler::RuntimeSpecializationMode::Learned);
            std::puts("buffer descriptor runtime specialization tests passed");
            return 0;
        }
        Run(*device, false);
        Run(*device, true);
        Run(*device, false, true);
        Run(*device, true, true);
        ScalarReads(*device);
        DisabledDescriptors(*device);
        std::puts("buffer descriptor runtime tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
