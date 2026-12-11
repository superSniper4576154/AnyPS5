#include "SpirvBackend/SpirvSpecialization.hpp"
#include <spirv/unified1/spirv.hpp>
#if ANYPS5_ENABLE_SPIRV_TOOLS
#include "spirv-tools/libspirv.hpp"
#endif
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

enum Id : std::uint32_t {
    Void = 1u,
    Bool,
    Uint,
    Float,
    FunctionType,
    Zero,
    One,
    RuntimeArray,
    BufferStruct,
    BufferPointer,
    BufferUintPointer,
    Output,
    Mode,
    MinLod,
    Enabled,
    Length,
    LengthArray,
    LengthPointer,
    Main,
    Helper,
    First = 100u,
};

constexpr std::uint32_t ModeSpec = 1024u;
constexpr std::uint32_t MinLodSpec = 57600u;
constexpr std::uint32_t EnabledSpec = 49152u;
constexpr std::uint32_t LengthSpec = 3u;
constexpr std::uint32_t TableSet = 0u;
constexpr std::uint32_t TableBinding = 262u;

bool failed = false;

void require(bool condition, const std::string& message) {
    if (condition) return;
    std::fprintf(stderr, "spirv specialization table: %s\n", message.c_str());
    failed = true;
}

class Module {
public:
    explicit Module(std::uint32_t version) {
        words = {spv::MagicNumber, version, 0u, 0u, 0u};
        emit(spv::OpCapability, {spv::CapabilityShader});
        emit(spv::OpMemoryModel, {spv::AddressingModelLogical, spv::MemoryModelGLSL450});
        if (version >= 0x00010400u) emit(spv::OpEntryPoint, {spv::ExecutionModelGLCompute, Main, 0x6e69616du, 0u, Output});
        else emit(spv::OpEntryPoint, {spv::ExecutionModelGLCompute, Main, 0x6e69616du, 0u});
        emit(spv::OpExecutionMode, {Main, spv::ExecutionModeLocalSize, 1u, 1u, 1u});
        emit(spv::OpName, {Mode, 0x65646f6du, 0u});
        emit(spv::OpDecorate, {RuntimeArray, spv::DecorationArrayStride, 4u});
        emit(spv::OpDecorate, {BufferStruct, spv::DecorationBlock});
        emit(spv::OpMemberDecorate, {BufferStruct, 0u, spv::DecorationOffset, 0u});
        emit(spv::OpDecorate, {Output, spv::DecorationDescriptorSet, 0u});
        emit(spv::OpDecorate, {Output, spv::DecorationBinding, 0u});
        emit(spv::OpDecorate, {Mode, spv::DecorationSpecId, ModeSpec});
        emit(spv::OpDecorate, {MinLod, spv::DecorationSpecId, MinLodSpec});
        emit(spv::OpDecorate, {Enabled, spv::DecorationSpecId, EnabledSpec});
        emit(spv::OpDecorate, {Length, spv::DecorationSpecId, LengthSpec});
        emit(spv::OpTypeVoid, {Void});
        emit(spv::OpTypeBool, {Bool});
        emit(spv::OpTypeInt, {Uint, 32u, 0u});
        emit(spv::OpTypeFloat, {Float, 32u});
        emit(spv::OpTypeFunction, {FunctionType, Void});
        emit(spv::OpConstant, {Uint, Zero, 0u});
        emit(spv::OpConstant, {Uint, One, 1u});
        emit(spv::OpSpecConstant, {Uint, Mode, 7u});
        emit(spv::OpSpecConstant, {Float, MinLod, 0x3f000000u});
        emit(spv::OpSpecConstantTrue, {Bool, Enabled});
        emit(spv::OpSpecConstant, {Uint, Length, 4u});
        emit(spv::OpTypeArray, {LengthArray, Uint, Length});
        emit(spv::OpTypePointer, {LengthPointer, spv::StorageClassFunction, LengthArray});
        emit(spv::OpTypeRuntimeArray, {RuntimeArray, Uint});
        emit(spv::OpTypeStruct, {BufferStruct, RuntimeArray});
        emit(spv::OpTypePointer, {BufferPointer, spv::StorageClassStorageBuffer, BufferStruct});
        emit(spv::OpTypePointer, {BufferUintPointer, spv::StorageClassStorageBuffer, Uint});
        emit(spv::OpVariable, {BufferPointer, Output, spv::StorageClassStorageBuffer});
        emit(spv::OpFunction, {Void, Helper, spv::FunctionControlMaskNone, FunctionType});
        emit(spv::OpLabel, {id()});
        const auto selected = id();
        emit(spv::OpSelect, {Uint, selected, Enabled, Mode, Zero});
        store(One, selected);
        emit(spv::OpReturn, {});
        emit(spv::OpFunctionEnd, {});
        emit(spv::OpFunction, {Void, Main, spv::FunctionControlMaskNone, FunctionType});
        emit(spv::OpLabel, {id()});
        const auto local = id();
        emit(spv::OpVariable, {LengthPointer, local, spv::StorageClassFunction});
        const auto call = id();
        emit(spv::OpFunctionCall, {Void, call, Helper});
        const auto bits = id();
        emit(spv::OpBitcast, {Uint, bits, MinLod});
        const auto sum = id();
        emit(spv::OpIAdd, {Uint, sum, bits, Mode});
        const auto counted = id();
        emit(spv::OpIAdd, {Uint, counted, sum, Length});
        store(Zero, counted);
        emit(spv::OpReturn, {});
        emit(spv::OpFunctionEnd, {});
        words[3] = next;
    }

    void emit(spv::Op op, std::initializer_list<std::uint32_t> operands) {
        words.push_back((static_cast<std::uint32_t>(operands.size() + 1u) << 16u) | op);
        words.insert(words.end(), operands);
    }

    std::uint32_t id() {
        return next++;
    }

    void store(std::uint32_t index, std::uint32_t value) {
        const auto pointer = id();
        emit(spv::OpAccessChain, {BufferUintPointer, pointer, Output, Zero, index});
        emit(spv::OpStore, {pointer, value});
    }

    std::uint32_t next = First;
    std::vector<std::uint32_t> words;
};

std::size_t count(std::span<const std::uint32_t> words, spv::Op op) {
    std::size_t result = 0;
    for (std::size_t cursor = 5; cursor < words.size() && (words[cursor] >> 16u) != 0u; cursor += words[cursor] >> 16u) result += (words[cursor] & 0xffffu) == op ? 1u : 0u;
    return result;
}

std::size_t tableLoads(std::span<const std::uint32_t> words, std::uint32_t function) {
    std::uint32_t table = 0;
    for (std::size_t cursor = 5; cursor < words.size(); cursor += words[cursor] >> 16u) {
        if ((words[cursor] & 0xffffu) == spv::OpDecorate && (words[cursor] >> 16u) == 4u && words[cursor + 2u] == spv::DecorationBinding && words[cursor + 3u] == TableBinding) table = words[cursor + 1u];
    }
    std::size_t loads = 0;
    bool inside = false;
    for (std::size_t cursor = 5; cursor < words.size(); cursor += words[cursor] >> 16u) {
        const auto op = words[cursor] & 0xffffu;
        if (op == spv::OpFunction) inside = words[cursor + 2u] == function;
        if (inside && op == spv::OpAccessChain && words[cursor + 3u] == table) ++loads;
    }
    return loads;
}

void validate(const char* name, std::span<const std::uint32_t> words, bool vulkan12) {
#if ANYPS5_ENABLE_SPIRV_TOOLS
    spvtools::SpirvTools tools(vulkan12 ? SPV_ENV_VULKAN_1_2 : SPV_ENV_VULKAN_1_1);
    std::string diagnostics;
    tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t&, const char* message) { diagnostics += message; });
    require(tools.Validate(words.data(), words.size()), std::string(name) + ": invalid SPIR-V: " + diagnostics);
#else
    static_cast<void>(name);
    static_cast<void>(words);
    static_cast<void>(vulkan12);
#endif
}

std::vector<std::uint32_t> switchModule() {
    Module module(0x00010300u);
    auto& words = module.words;
    const auto functionStart = [&] {
        for (std::size_t cursor = 5; cursor < words.size(); cursor += words[cursor] >> 16u) {
            if ((words[cursor] & 0xffffu) == spv::OpFunction) return cursor;
        }
        return words.size();
    }();
    words.resize(functionStart);
    module.emit(spv::OpFunction, {Void, Main, spv::FunctionControlMaskNone, FunctionType});
    module.emit(spv::OpLabel, {module.id()});
    const auto isTwo = module.id();
    const auto two = module.id();
    words.insert(words.begin() + static_cast<std::ptrdiff_t>(functionStart), {(4u << 16u) | spv::OpConstant, Uint, two, 2u});
    module.emit(spv::OpIEqual, {Bool, isTwo, Mode, two});
    const auto chosen = module.id();
    module.emit(spv::OpSelect, {Uint, chosen, isTwo, One, Zero});
    module.store(One, chosen);
    const auto merge = module.id();
    std::array<std::uint32_t, 4> cases{};
    for (auto& label : cases) label = module.id();
    module.emit(spv::OpSelectionMerge, {merge, spv::SelectionControlMaskNone});
    module.emit(spv::OpSwitch, {Mode, merge, 0u, cases[0], 1u, cases[1], 2u, cases[2], 3u, cases[3]});
    for (std::uint32_t index = 0; index < cases.size(); ++index) {
        module.emit(spv::OpLabel, {cases[index]});
        const auto value = module.id();
        module.emit(spv::OpIAdd, {Uint, value, Mode, index == 0u ? Zero : One});
        module.store(Zero, value);
        module.emit(spv::OpBranch, {merge});
    }
    module.emit(spv::OpLabel, {merge});
    module.emit(spv::OpReturn, {});
    module.emit(spv::OpFunctionEnd, {});
    words[3] = module.next;
    return words;
}

std::vector<std::uint32_t> switchInstruction(std::span<const std::uint32_t> words) {
    for (std::size_t cursor = 5; cursor < words.size() && (words[cursor] >> 16u) != 0u; cursor += words[cursor] >> 16u) {
        if ((words[cursor] & 0xffffu) == spv::OpSwitch) return {words.begin() + static_cast<std::ptrdiff_t>(cursor), words.begin() + static_cast<std::ptrdiff_t>(cursor + (words[cursor] >> 16u))};
    }
    return {};
}

void analyzesCandidates() {
    const Module module(0x00010300u);
    const std::vector<std::uint32_t> ids{ModeSpec, MinLodSpec, EnabledSpec, LengthSpec, 9999u};
    const auto analysis = ShaderRecompiler::AnalyzeSpecializationTable(module.words, ids);
    require(analysis.lowered == std::vector<std::uint32_t>{ModeSpec, EnabledSpec, MinLodSpec}, "the mode, bool and float constants can be read at run time, in sorted order");
    require(analysis.refused.size() == 1u && analysis.refused.front().first == LengthSpec && analysis.refused.front().second == ShaderRecompiler::SpecializationTableRefusal::OutsideFunction, "an array length is refused as a use outside a function body");
    require(analysis.words.empty(), "the analysis returns no module");
}

void selectsObservedValues(std::uint32_t version, bool vulkan12) {
    const Module module(version);
    validate("source", module.words, vulkan12);
    const std::vector<std::uint32_t> ids{ModeSpec, EnabledSpec, MinLodSpec};
    const std::vector<std::uint32_t> configurations{7u, 1u, 0x3f000000u, 9u, 0u, 0x3f000000u};
    const auto lowered = ShaderRecompiler::LowerSpecializationToSelection(module.words, ids, configurations, TableSet, TableBinding);
    require(lowered.lowered == ids && lowered.refused.empty(), "the selection lowers exactly the requested constants");
    require(count(lowered.words, spv::OpSpecConstant) == 1u && count(lowered.words, spv::OpSpecConstantTrue) == 0u, "only the refused constant stays a specialization constant");
    require(tableLoads(lowered.words, Helper) == 1u && tableLoads(lowered.words, Main) == 1u, "each function reads the configuration index once");
    require(count(lowered.words, spv::OpBitcast) == 0u, "a float that is the same in every configuration folds to a constant");
    validate("selected", lowered.words, vulkan12);
    const auto specialized = ShaderRecompiler::SpecializeSpirv(lowered.words);
    validate("selected and specialized", specialized, vulkan12);

    bool threw = false;
    try {
        static_cast<void>(ShaderRecompiler::LowerSpecializationToSelection(module.words, ids, std::vector<std::uint32_t>{7u, 1u, 0x3f000000u}, TableSet, TableBinding));
    } catch (const std::runtime_error&) {
        threw = true;
    }
    require(threw, "a single configuration is refused instead of lowered");
    threw = false;
    try {
        static_cast<void>(ShaderRecompiler::LowerSpecializationToSelection(module.words, std::vector<std::uint32_t>{ModeSpec, LengthSpec}, std::vector<std::uint32_t>{1u, 2u, 3u, 4u}, TableSet, TableBinding));
    } catch (const std::runtime_error&) {
        threw = true;
    }
    require(threw, "a constant that cannot be read at run time is refused instead of lowered");
}

void readsRow(std::uint32_t version, bool vulkan12) {
    const Module module(version);
    const std::vector<std::uint32_t> ids{ModeSpec, EnabledSpec, MinLodSpec};
    const auto lowered = ShaderRecompiler::LowerSpecializationToRow(module.words, ids, TableSet, TableBinding);
    require(lowered.lowered == ids && lowered.refused.empty(), "the row lowers exactly the requested constants");
    require(count(lowered.words, spv::OpSpecConstant) == 1u && count(lowered.words, spv::OpSpecConstantTrue) == 0u && count(lowered.words, spv::OpSpecConstantFalse) == 0u, "only the refused constant stays a specialization constant in a row");
    require(tableLoads(lowered.words, Helper) >= 1u && tableLoads(lowered.words, Main) >= 1u, "each function that uses a row constant reads it from the row");
    require(count(lowered.words, spv::OpSelect) == count(module.words, spv::OpSelect), "a row adds no selection among configurations");
    validate("row", lowered.words, vulkan12);
    validate("row and specialized", ShaderRecompiler::SpecializeSpirv(lowered.words), vulkan12);
    bool threw = false;
    try {
        static_cast<void>(ShaderRecompiler::LowerSpecializationToRow(module.words, std::vector<std::uint32_t>{ModeSpec, LengthSpec}, TableSet, TableBinding));
    } catch (const std::runtime_error&) {
        threw = true;
    }
    require(threw, "a row refuses a constant that cannot be read at run time instead of folding it");
}

void prunesUnobservedCases() {
    const auto source = switchModule();
    validate("switch source", source, false);
    const std::vector<std::uint32_t> ids{ModeSpec};
    const std::vector<std::uint32_t> configurations{3u, 1u};
    const auto lowered = ShaderRecompiler::LowerSpecializationToSelection(source, ids, configurations, TableSet, TableBinding);
    validate("switch selected", lowered.words, false);
    const auto selector = switchInstruction(lowered.words);
    require(selector.size() == 7u && selector[3] == 1u && selector[5] == 3u && selector[2] == selector[4], "the switch keeps only the observed cases and sends its default to one of them");
    require(count(lowered.words, spv::OpIEqual) == 1u, "a comparison that is false in every configuration folds, leaving only the configuration test");
    const auto specialized = ShaderRecompiler::SpecializeSpirv(lowered.words);
    validate("switch selected and specialized", specialized, false);
    require(count(specialized, spv::OpStore) == 3u, "the stores of the unobserved cases are gone after specialization");

    const std::vector<std::uint32_t> uncovered{3u, 5u};
    const auto partial = ShaderRecompiler::LowerSpecializationToSelection(source, ids, uncovered, TableSet, TableBinding);
    validate("switch with an uncovered value", partial.words, false);
    const auto kept = switchInstruction(partial.words);
    require(kept.size() == 5u && kept[3] == 3u, "a value no case names keeps the default and only the observed case");
}

}

int main() {
    analyzesCandidates();
    selectsObservedValues(0x00010300u, false);
    selectsObservedValues(0x00010500u, true);
    prunesUnobservedCases();
    readsRow(0x00010300u, false);
    readsRow(0x00010500u, true);
    if (failed) return EXIT_FAILURE;
    std::puts("spirv specialization table tests passed");
    return EXIT_SUCCESS;
}
