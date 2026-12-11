#include "SpirvBackend/SpirvOutliner.hpp"
#include "SpirvBackend/SpirvRedundancy.hpp"
#include <spirv/unified1/spirv.hpp>
#if ANYPS5_ENABLE_SPIRV_TOOLS
#include "spirv-tools/libspirv.hpp"
#endif
#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <span>
#include <string>
#include <vector>

namespace {

enum Id : std::uint32_t {
    Void = 1u,
    Bool,
    Uint,
    Float,
    FunctionType,
    InputPointer,
    Index,
    Zero,
    One,
    Mask,
    Seven,
    PushStruct,
    PushStructPointer,
    PushUintPointer,
    Push,
    RuntimeArray,
    BufferStruct,
    BufferPointer,
    BufferUintPointer,
    Output,
    Table,
    Main,
    True,
    First = 100u,
};

class Module {
public:
    Module() {
        words = {spv::MagicNumber, 0x00010300u, 0u, 4000u, 0u};
        emit(spv::OpCapability, {spv::CapabilityShader});
        emit(spv::OpMemoryModel, {spv::AddressingModelLogical, spv::MemoryModelGLSL450});
        emit(spv::OpEntryPoint, {spv::ExecutionModelGLCompute, Main, 0x6e69616du, 0u, Index});
        emit(spv::OpExecutionMode, {Main, spv::ExecutionModeLocalSize, 64u, 1u, 1u});
        emit(spv::OpDecorate, {Index, spv::DecorationBuiltIn, spv::BuiltInLocalInvocationIndex});
        emit(spv::OpDecorate, {PushStruct, spv::DecorationBlock});
        emit(spv::OpMemberDecorate, {PushStruct, 0u, spv::DecorationOffset, 0u});
        emit(spv::OpDecorate, {RuntimeArray, spv::DecorationArrayStride, 4u});
        emit(spv::OpDecorate, {BufferStruct, spv::DecorationBlock});
        emit(spv::OpMemberDecorate, {BufferStruct, 0u, spv::DecorationOffset, 0u});
        emit(spv::OpDecorate, {Output, spv::DecorationDescriptorSet, 0u});
        emit(spv::OpDecorate, {Output, spv::DecorationBinding, 0u});
        emit(spv::OpDecorate, {Table, spv::DecorationDescriptorSet, 0u});
        emit(spv::OpDecorate, {Table, spv::DecorationBinding, 1u});
        emit(spv::OpDecorate, {Table, spv::DecorationNonWritable});
        emit(spv::OpTypeVoid, {Void});
        emit(spv::OpTypeBool, {Bool});
        emit(spv::OpTypeInt, {Uint, 32u, 0u});
        emit(spv::OpTypeFloat, {Float, 32u});
        emit(spv::OpTypeFunction, {FunctionType, Void});
        emit(spv::OpTypePointer, {InputPointer, spv::StorageClassInput, Uint});
        emit(spv::OpVariable, {InputPointer, Index, spv::StorageClassInput});
        emit(spv::OpConstant, {Uint, Zero, 0u});
        emit(spv::OpConstant, {Uint, One, 1u});
        emit(spv::OpConstant, {Uint, Mask, 0xffffffffu});
        emit(spv::OpConstant, {Uint, Seven, 7u});
        emit(spv::OpConstantTrue, {Bool, True});
        emit(spv::OpTypeStruct, {PushStruct, Uint});
        emit(spv::OpTypePointer, {PushStructPointer, spv::StorageClassPushConstant, PushStruct});
        emit(spv::OpTypePointer, {PushUintPointer, spv::StorageClassPushConstant, Uint});
        emit(spv::OpVariable, {PushStructPointer, Push, spv::StorageClassPushConstant});
        emit(spv::OpTypeRuntimeArray, {RuntimeArray, Uint});
        emit(spv::OpTypeStruct, {BufferStruct, RuntimeArray});
        emit(spv::OpTypePointer, {BufferPointer, spv::StorageClassStorageBuffer, BufferStruct});
        emit(spv::OpTypePointer, {BufferUintPointer, spv::StorageClassStorageBuffer, Uint});
        emit(spv::OpVariable, {BufferPointer, Output, spv::StorageClassStorageBuffer});
        emit(spv::OpVariable, {BufferPointer, Table, spv::StorageClassStorageBuffer});
    }

    void emit(spv::Op op, std::initializer_list<std::uint32_t> operands) {
        words.push_back((static_cast<std::uint32_t>(operands.size() + 1u) << 16u) | op);
        words.insert(words.end(), operands);
    }

    void begin() {
        emit(spv::OpFunction, {Void, Main, spv::FunctionControlMaskNone, FunctionType});
        emit(spv::OpLabel, {next++});
    }

    std::uint32_t id() {
        return next++;
    }

    std::uint32_t load(std::uint32_t variable, std::uint32_t index) {
        const auto pointer = id();
        const auto value = id();
        emit(spv::OpAccessChain, {BufferUintPointer, pointer, variable, Zero, index});
        emit(spv::OpLoad, {Uint, value, pointer});
        return value;
    }

    void store(std::uint32_t index, std::uint32_t value) {
        const auto pointer = id();
        emit(spv::OpAccessChain, {BufferUintPointer, pointer, Output, Zero, index});
        emit(spv::OpStore, {pointer, value});
    }

    std::uint32_t binary(spv::Op op, std::uint32_t type, std::uint32_t left, std::uint32_t right) {
        const auto result = id();
        emit(op, {type, result, left, right});
        return result;
    }

    std::uint32_t lane() {
        const auto result = id();
        emit(spv::OpLoad, {Uint, result, Index});
        return result;
    }

    std::uint32_t chain(std::uint32_t value, std::uint32_t length) {
        for (std::uint32_t step = 0; step < length; ++step) value = binary(step % 2u == 0u ? spv::OpIMul : spv::OpBitwiseXor, Uint, value, step % 2u == 0u ? Seven : One);
        return value;
    }

    std::uint32_t guarded(std::uint32_t condition, std::uint32_t value, std::uint32_t length) {
        const auto then = id();
        const auto merge = id();
        const auto entry = current;
        emit(spv::OpSelectionMerge, {merge, spv::SelectionControlMaskNone});
        emit(spv::OpBranchConditional, {condition, then, merge});
        emit(spv::OpLabel, {then});
        const auto computed = chain(value, length);
        emit(spv::OpBranch, {merge});
        emit(spv::OpLabel, {merge});
        current = merge;
        const auto result = id();
        emit(spv::OpPhi, {Uint, result, computed, then, Zero, entry});
        return result;
    }

    void end() {
        emit(spv::OpReturn, {});
        emit(spv::OpFunctionEnd, {});
        words[3] = next;
    }

    std::uint32_t current = First;
    std::uint32_t next = First;
    std::vector<std::uint32_t> words;
};

bool failed = false;

void require(bool condition, const std::string& message) {
    if (condition) return;
    std::fprintf(stderr, "spirv shrink: %s\n", message.c_str());
    failed = true;
}

std::size_t count(std::span<const std::uint32_t> words, spv::Op op) {
    std::size_t result = 0;
    for (std::size_t cursor = 5; cursor < words.size() && (words[cursor] >> 16u) != 0u; cursor += words[cursor] >> 16u) result += (words[cursor] & 0xffffu) == op ? 1u : 0u;
    return result;
}

void validate(const char* name, std::span<const std::uint32_t> words) {
#if ANYPS5_ENABLE_SPIRV_TOOLS
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_1);
    std::string diagnostics;
    tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t&, const char* message) { diagnostics += message; });
    require(tools.Validate(words.data(), words.size()), std::string(name) + ": invalid SPIR-V: " + diagnostics);
#else
    static_cast<void>(name);
    static_cast<void>(words);
#endif
}

void redundancy() {
    Module module;
    module.begin();
    const auto lane = module.lane();
    const auto again = module.lane();
    const auto first = module.binary(spv::OpIAdd, Uint, lane, One);
    const auto second = module.binary(spv::OpIAdd, Uint, One, again);
    const auto zero = module.binary(spv::OpIAdd, Uint, first, Zero);
    const auto all = module.binary(spv::OpBitwiseAnd, Uint, second, Mask);
    const auto pushPointer = module.id();
    const auto pushValue = module.id();
    const auto pushPointerAgain = module.id();
    const auto pushValueAgain = module.id();
    module.emit(spv::OpAccessChain, {PushUintPointer, pushPointer, Push, Zero});
    module.emit(spv::OpLoad, {Uint, pushValue, pushPointer});
    module.emit(spv::OpAccessChain, {PushUintPointer, pushPointerAgain, Push, Zero});
    module.emit(spv::OpLoad, {Uint, pushValueAgain, pushPointerAgain});
    const auto tableFirst = module.load(Table, lane);
    const auto tableSecond = module.load(Table, lane);
    const auto outputFirst = module.load(Output, lane);
    module.store(lane, zero);
    const auto outputSecond = module.load(Output, lane);
    const auto sum = module.binary(spv::OpIAdd, Uint, module.binary(spv::OpIAdd, Uint, zero, all), module.binary(spv::OpIAdd, Uint, pushValue, pushValueAgain));
    const auto tables = module.binary(spv::OpIAdd, Uint, tableFirst, tableSecond);
    const auto outputs = module.binary(spv::OpIAdd, Uint, outputFirst, outputSecond);
    const auto selected = module.id();
    module.emit(spv::OpSelect, {Uint, selected, True, tables, outputs});
    const auto unused = module.binary(spv::OpIMul, Uint, lane, Seven);
    static_cast<void>(unused);
    module.store(Zero, module.binary(spv::OpIAdd, Uint, sum, module.binary(spv::OpIAdd, Uint, selected, outputs)));
    module.end();
    validate("redundancy input", module.words);
    ShaderRecompiler::SpirvRedundancyStats stats;
    const auto reduced = ShaderRecompiler::EliminateRedundantSpirv(module.words, &stats);
    validate("redundancy output", reduced);
    require(reduced.size() < module.words.size(), "the redundant module did not shrink");
    require(stats.merged >= 4u, "expected the repeated lane load, add, push constant load and read-only table load to merge, merged " + std::to_string(stats.merged));
    require(stats.folded >= 3u, "expected the add of zero, the and with all ones and the select on true to fold, folded " + std::to_string(stats.folded));
    require(stats.removed >= 1u, "the unused multiply was not removed");
    require(count(reduced, spv::OpLoad) == 5u, "expected one lane load, one push constant load, one table load and both writable buffer loads, got " + std::to_string(count(reduced, spv::OpLoad)));
    require(count(reduced, spv::OpIMul) == 0u, "the unused multiply survived");
    require(count(reduced, spv::OpSelect) == 0u, "the select on a constant condition survived");
}

void siblings() {
    Module module;
    module.begin();
    const auto lane = module.lane();
    const auto condition = module.binary(spv::OpULessThan, Bool, lane, Seven);
    const auto then = module.id();
    const auto otherwise = module.id();
    const auto merge = module.id();
    module.emit(spv::OpSelectionMerge, {merge, spv::SelectionControlMaskNone});
    module.emit(spv::OpBranchConditional, {condition, then, otherwise});
    module.emit(spv::OpLabel, {then});
    const auto left = module.binary(spv::OpIMul, Uint, lane, Seven);
    module.emit(spv::OpBranch, {merge});
    module.emit(spv::OpLabel, {otherwise});
    const auto right = module.binary(spv::OpIMul, Uint, lane, Seven);
    module.emit(spv::OpBranch, {merge});
    module.emit(spv::OpLabel, {merge});
    const auto joined = module.id();
    module.emit(spv::OpPhi, {Uint, joined, left, then, right, otherwise});
    module.store(Zero, joined);
    module.end();
    const auto reduced = ShaderRecompiler::EliminateRedundantSpirv(module.words);
    validate("siblings output", reduced);
    require(count(reduced, spv::OpIMul) == 2u, "a computation in one branch replaced its twin in the other, which it does not dominate");
}

Module repeated(std::uint32_t copies, bool liveOut) {
    Module module;
    module.begin();
    const auto lane = module.lane();
    const auto condition = module.binary(spv::OpULessThan, Bool, lane, Seven);
    std::uint32_t total = Zero;
    for (std::uint32_t copy = 0; copy < copies; ++copy) {
        const auto value = module.binary(spv::OpIAdd, Uint, lane, copy == 0u ? One : Seven);
        if (liveOut) {
            const auto left = module.id();
            const auto right = module.id();
            const auto inner = module.id();
            const auto merge = module.id();
            module.emit(spv::OpSelectionMerge, {merge, spv::SelectionControlMaskNone});
            module.emit(spv::OpBranchConditional, {condition, left, right});
            module.emit(spv::OpLabel, {left});
            module.emit(spv::OpBranch, {inner});
            module.emit(spv::OpLabel, {right});
            module.emit(spv::OpBranch, {inner});
            module.emit(spv::OpLabel, {inner});
            const auto escaped = module.chain(value, 40u);
            module.emit(spv::OpBranch, {merge});
            module.emit(spv::OpLabel, {merge});
            module.current = merge;
            total = module.binary(spv::OpIAdd, Uint, total, escaped);
            continue;
        }
        total = module.binary(spv::OpIAdd, Uint, total, module.guarded(condition, value, 40u));
    }
    module.store(Zero, total);
    module.end();
    return module;
}

void outline() {
    const auto module = repeated(3u, false);
    validate("outline input", module.words);
    ShaderRecompiler::SpirvOutlineStats stats;
    const auto outlined = ShaderRecompiler::OutlineRepeatedSpirvRegions(module.words, &stats);
    validate("outline output", outlined);
    require(stats.functions == 1u && stats.calls == 3u, "expected one function called three times, got " + std::to_string(stats.functions) + " functions and " + std::to_string(stats.calls) + " calls");
    require(count(outlined, spv::OpFunctionCall) == 3u && count(outlined, spv::OpFunction) == 2u, "the three guarded chains were not replaced by calls to one function");
    require(outlined.size() < module.words.size() * 2u / 3u, "outlining did not shrink the module");
    bool dontInline = false;
    for (std::size_t cursor = 5; cursor < outlined.size(); cursor += outlined[cursor] >> 16u) {
        if ((outlined[cursor] & 0xffffu) == spv::OpFunction && outlined[cursor + 2u] != Main) dontInline = (outlined[cursor + 3u] & spv::FunctionControlDontInlineMask) != 0u;
    }
    require(dontInline, "the outlined function is not marked DontInline");
    const auto single = repeated(1u, false);
    require(ShaderRecompiler::OutlineRepeatedSpirvRegions(single.words) == single.words, "a region that appears once was outlined");
    const auto escaping = repeated(2u, true);
    validate("escaping input", escaping.words);
    const auto kept = ShaderRecompiler::OutlineRepeatedSpirvRegions(escaping.words);
    validate("escaping output", kept);
    require(count(kept, spv::OpFunctionCall) == 0u, "a region whose value is read after its merge was outlined");
}

std::uint32_t guardedCall(Module& module, std::uint32_t condition, std::uint32_t helper, std::uint32_t lane) {
    const auto then = module.id();
    const auto merge = module.id();
    const auto entry = module.current;
    module.emit(spv::OpSelectionMerge, {merge, spv::SelectionControlMaskNone});
    module.emit(spv::OpBranchConditional, {condition, then, merge});
    module.emit(spv::OpLabel, {then});
    const auto called = module.id();
    module.emit(spv::OpFunctionCall, {Uint, called, helper});
    const auto computed = module.chain(module.binary(spv::OpIAdd, Uint, lane, called), 40u);
    module.emit(spv::OpBranch, {merge});
    module.emit(spv::OpLabel, {merge});
    module.current = merge;
    const auto result = module.id();
    module.emit(spv::OpPhi, {Uint, result, computed, then, Zero, entry});
    return result;
}

Module callingHelper(std::uint32_t control) {
    Module module;
    const auto type = module.id();
    module.emit(spv::OpTypeFunction, {type, Uint});
    const auto helper = module.id();
    module.emit(spv::OpFunction, {Uint, helper, control, type});
    module.emit(spv::OpLabel, {module.id()});
    module.emit(spv::OpReturnValue, {module.lane()});
    module.emit(spv::OpFunctionEnd, {});
    module.current = module.next;
    module.begin();
    const auto lane = module.lane();
    const auto condition = module.binary(spv::OpULessThan, Bool, lane, Seven);
    std::uint32_t total = Zero;
    for (std::uint32_t copy = 0; copy < 3u; ++copy) total = module.binary(spv::OpIAdd, Uint, total, guardedCall(module, condition, helper, lane));
    module.store(Zero, total);
    module.end();
    return module;
}

Module insideHelper(std::uint32_t control) {
    Module module;
    const auto type = module.id();
    module.emit(spv::OpTypeFunction, {type, Uint});
    const auto helper = module.id();
    module.emit(spv::OpFunction, {Uint, helper, control, type});
    module.current = module.id();
    module.emit(spv::OpLabel, {module.current});
    const auto lane = module.lane();
    const auto condition = module.binary(spv::OpULessThan, Bool, lane, Seven);
    std::uint32_t total = Zero;
    for (std::uint32_t copy = 0; copy < 3u; ++copy) total = module.binary(spv::OpIAdd, Uint, total, module.guarded(condition, module.binary(spv::OpIAdd, Uint, lane, copy == 0u ? One : Seven), 40u));
    module.emit(spv::OpReturnValue, {total});
    module.emit(spv::OpFunctionEnd, {});
    module.current = module.next;
    module.begin();
    const auto called = module.id();
    module.emit(spv::OpFunctionCall, {Uint, called, helper});
    module.store(Zero, called);
    module.end();
    return module;
}

void inlineRequests() {
    for (const auto inlined : {false, true}) {
        const auto control = static_cast<std::uint32_t>(inlined ? spv::FunctionControlInlineMask : spv::FunctionControlMaskNone);
        const auto expected = inlined ? 0u : 3u;
        const auto calling = callingHelper(control);
        validate("calling input", calling.words);
        ShaderRecompiler::SpirvOutlineStats callingStats;
        const auto callingOutput = ShaderRecompiler::OutlineRepeatedSpirvRegions(calling.words, &callingStats);
        validate("calling output", callingOutput);
        require(callingStats.calls == expected, std::string(inlined ? "a region calling an Inline function was outlined" : "a region calling a plain function was not outlined") + ", got " + std::to_string(callingStats.calls) + " calls");
        const auto inside = insideHelper(control);
        validate("inside input", inside.words);
        ShaderRecompiler::SpirvOutlineStats insideStats;
        const auto insideOutput = ShaderRecompiler::OutlineRepeatedSpirvRegions(inside.words, &insideStats);
        validate("inside output", insideOutput);
        require(insideStats.calls == expected, std::string(inlined ? "a region inside an Inline function was outlined" : "a region inside a plain function was not outlined") + ", got " + std::to_string(insideStats.calls) + " calls");
    }
}

std::vector<std::uint32_t> deadConstantModule(std::uint32_t value) {
    Module module;
    const auto vector = module.id();
    const auto array = module.id();
    const auto length = module.id();
    const auto lone = module.id();
    const auto part = module.id();
    const auto composite = module.id();
    const auto kept = module.id();
    module.emit(spv::OpTypeVector, {vector, Uint, 2u});
    module.emit(spv::OpConstant, {Uint, length, 3u});
    module.emit(spv::OpTypeArray, {array, Uint, length});
    module.emit(spv::OpConstant, {Uint, lone, value});
    module.emit(spv::OpConstant, {Uint, part, value + 1u});
    module.emit(spv::OpConstantComposite, {vector, composite, part, part});
    module.emit(spv::OpConstant, {Uint, kept, 9u});
    module.begin();
    module.store(Zero, module.binary(spv::OpIAdd, Uint, module.lane(), kept));
    module.end();
    std::size_t cursor = 5;
    while ((module.words[cursor] & 0xffffu) != spv::OpDecorate) cursor += module.words[cursor] >> 16u;
    module.words.insert(module.words.begin() + static_cast<std::ptrdiff_t>(cursor), {(3u << 16u) | spv::OpName, lone, 0x00656e6fu});
    return module.words;
}

bool defines(std::span<const std::uint32_t> words, std::uint32_t id) {
    for (std::size_t cursor = 5; cursor < words.size() && (words[cursor] >> 16u) != 0u; cursor += words[cursor] >> 16u) {
        const auto op = static_cast<spv::Op>(words[cursor] & 0xffffu);
        if ((op == spv::OpConstant || op == spv::OpConstantComposite || op == spv::OpConstantTrue) && words[cursor + 2u] == id) return true;
        if (op == spv::OpName && words[cursor + 1u] == id) return true;
    }
    return false;
}

Module repeatedImageReads() {
    Module module;
    const auto vector = module.id();
    const auto image = module.id();
    const auto pointer = module.id();
    const auto variable = module.id();
    std::size_t types = 5;
    while ((module.words[types] & 0xffffu) != spv::OpTypeVoid) types += module.words[types] >> 16u;
    const std::array<std::uint32_t, 8> decorations{(4u << 16u) | spv::OpDecorate, variable, spv::DecorationDescriptorSet, 0u, (4u << 16u) | spv::OpDecorate, variable, spv::DecorationBinding, 2u};
    module.words.insert(module.words.begin() + static_cast<std::ptrdiff_t>(types), decorations.begin(), decorations.end());
    module.emit(spv::OpTypeVector, {vector, Uint, 4u});
    module.emit(spv::OpTypeImage, {image, Uint, spv::Dim1D, 0u, 0u, 0u, 1u, spv::ImageFormatUnknown});
    module.emit(spv::OpTypePointer, {pointer, spv::StorageClassUniformConstant, image});
    module.emit(spv::OpVariable, {pointer, variable, spv::StorageClassUniformConstant});
    module.begin();
    const auto lane = module.lane();
    const auto condition = module.binary(spv::OpULessThan, Bool, lane, Seven);
    std::uint32_t total = Zero;
    for (std::uint32_t copy = 0; copy < 3u; ++copy) {
        const auto coordinate = module.binary(spv::OpIAdd, Uint, lane, copy == 0u ? One : Seven);
        const auto then = module.id();
        const auto merge = module.id();
        const auto entry = module.current;
        module.emit(spv::OpSelectionMerge, {merge, spv::SelectionControlMaskNone});
        module.emit(spv::OpBranchConditional, {condition, then, merge});
        module.emit(spv::OpLabel, {then});
        const auto loaded = module.id();
        const auto texel = module.id();
        const auto component = module.id();
        module.emit(spv::OpLoad, {image, loaded, variable});
        module.emit(spv::OpImageFetch, {vector, texel, loaded, coordinate, spv::ImageOperandsLodMask, Zero});
        module.emit(spv::OpCompositeExtract, {Uint, component, texel, 0u});
        const auto computed = module.chain(component, 40u);
        module.emit(spv::OpBranch, {merge});
        module.emit(spv::OpLabel, {merge});
        module.current = merge;
        const auto result = module.id();
        module.emit(spv::OpPhi, {Uint, result, computed, then, Zero, entry});
        total = module.binary(spv::OpIAdd, Uint, total, result);
    }
    module.store(Zero, total);
    module.end();
    return module;
}

void imageReadsStayInline() {
    const auto module = repeatedImageReads();
    validate("image read input", module.words);
    const auto outlined = ShaderRecompiler::OutlineRepeatedSpirvRegions(module.words);
    validate("image read output", outlined);
    require(count(outlined, spv::OpFunctionCall) >= 2u, "the repeated guarded image reads were not outlined without keepsImageReads");
    const auto kept = ShaderRecompiler::OutlineRepeatedSpirvRegions(module.words, nullptr, false, true);
    validate("image read kept output", kept);
    require(count(kept, spv::OpFunctionCall) == 0u && count(kept, spv::OpImageFetch) == 3u, "a region holding an image read was outlined into a function with keepsImageReads, as generic compute modules ask");
    const auto arms = ShaderRecompiler::OutlineRepeatedSpirvRegions(module.words, nullptr, true, true);
    require(count(arms, spv::OpFunctionCall) == 0u, "a region holding an image read was outlined as a shared callee with keepsImageReads");
}

void deadConstants() {
    const auto first = deadConstantModule(5u);
    const auto second = deadConstantModule(212u);
    validate("dead constant input", first);
    require(first != second, "the dead constant inputs should differ");
    std::size_t removed = 0;
    const auto reducedFirst = ShaderRecompiler::EliminateDeadConstants(first, &removed);
    const auto reducedSecond = ShaderRecompiler::EliminateDeadConstants(second);
    validate("dead constant output", reducedFirst);
    require(reducedFirst == reducedSecond, "modules that differ only in unreferenced constants should become identical");
    require(count(reducedFirst, spv::OpConstantComposite) == 0u, "the unreferenced composite survived");
    require(!defines(reducedFirst, First + 3u), "the unreferenced constant or its name survived");
    require(!defines(reducedFirst, First + 4u), "the constant used only by a dead composite survived");
    require(defines(reducedFirst, First + 2u), "the array length constant was removed");
    require(defines(reducedFirst, First + 6u), "the used constant was removed");
    require(defines(reducedFirst, Zero), "the used index constant was removed");
    require(!defines(reducedFirst, Mask) && !defines(reducedFirst, True), "unused base constants survived");
    require(removed == 6u, "expected 6 constants removed, got " + std::to_string(removed));
    require(ShaderRecompiler::EliminateDeadConstants(reducedFirst) == reducedFirst, "a second pass changed the module");
}

void arms() {
    Module module;
    module.begin();
    const auto lane = module.lane();
    std::uint32_t total = Zero;
    for (std::uint32_t copy = 0; copy < 3u; ++copy) {
        const auto value = module.binary(spv::OpIAdd, Uint, lane, copy == 0u ? One : Seven);
        const auto condition = module.binary(spv::OpULessThan, Bool, value, Seven);
        const auto then = module.id();
        const auto otherwise = module.id();
        const auto merge = module.id();
        module.emit(spv::OpSelectionMerge, {merge, spv::SelectionControlMaskNone});
        module.emit(spv::OpBranchConditional, {condition, then, otherwise});
        module.emit(spv::OpLabel, {then});
        const auto first = module.chain(value, 40u);
        const auto second = module.binary(spv::OpIMul, Uint, first, Seven);
        module.emit(spv::OpBranch, {merge});
        module.emit(spv::OpLabel, {otherwise});
        const auto other = module.chain(value, copy + 1u);
        module.emit(spv::OpBranch, {merge});
        module.emit(spv::OpLabel, {merge});
        module.current = merge;
        const auto left = module.id();
        const auto right = module.id();
        module.emit(spv::OpPhi, {Uint, left, first, then, other, otherwise});
        module.emit(spv::OpPhi, {Uint, right, second, then, Zero, otherwise});
        total = module.binary(spv::OpIAdd, Uint, total, module.binary(spv::OpIAdd, Uint, left, right));
    }
    module.store(Zero, total);
    module.end();
    validate("arms input", module.words);
    require(count(ShaderRecompiler::OutlineRepeatedSpirvRegions(module.words), spv::OpFunctionCall) == 0u, "branch arms were outlined without shared callees");
    ShaderRecompiler::SpirvOutlineStats stats;
    const auto outlined = ShaderRecompiler::OutlineRepeatedSpirvRegions(module.words, &stats, true);
    validate("arms output", outlined);
    require(stats.armFunctions == 1u && stats.armCalls == 3u, "expected one arm function called three times, got " + std::to_string(stats.armFunctions) + " functions and " + std::to_string(stats.armCalls) + " calls");
    require(count(outlined, spv::OpFunctionCall) == 3u && count(outlined, spv::OpFunction) == 2u, "the three repeated arms were not replaced by calls to one function");
    require(count(outlined, spv::OpTypeStruct) == count(module.words, spv::OpTypeStruct) + 1u && count(outlined, spv::OpCompositeExtract) == 6u, "the two values each arm passes to its merge are not returned in one struct");
    require(outlined.size() < module.words.size(), "outlining the arms did not shrink the module");
}

void hoisting() {
    Module module;
    module.begin();
    const auto lane = module.lane();
    const auto selector = module.binary(spv::OpBitwiseAnd, Uint, lane, Seven);
    std::uint32_t cases[3] = {module.id(), module.id(), module.id()};
    const auto merge = module.id();
    module.emit(spv::OpSelectionMerge, {merge, spv::SelectionControlMaskNone});
    module.emit(spv::OpSwitch, {selector, merge, 0u, cases[0], 1u, cases[1], 2u, cases[2]});
    std::uint32_t values[3] = {};
    std::uint32_t ends[3] = {};
    for (std::uint32_t index = 0; index < 3u; ++index) {
        module.emit(spv::OpLabel, {cases[index]});
        module.current = cases[index];
        const auto shared = module.binary(spv::OpBitwiseXor, Uint, module.binary(spv::OpIMul, Uint, lane, Seven), One);
        const auto divided = module.binary(spv::OpUDiv, Uint, lane, Seven);
        auto value = module.binary(spv::OpIAdd, Uint, module.binary(spv::OpIAdd, Uint, shared, divided), module.load(Output, lane));
        if (index == 2u) value = module.guarded(module.binary(spv::OpULessThan, Bool, value, Seven), value, 0u);
        if (index == 1u) value = module.binary(spv::OpIAdd, Uint, value, module.binary(spv::OpShiftLeftLogical, Uint, lane, One));
        values[index] = value;
        ends[index] = module.current;
        module.emit(spv::OpBranch, {merge});
    }
    module.emit(spv::OpLabel, {merge});
    const auto joined = module.id();
    module.emit(spv::OpPhi, {Uint, joined, values[0], ends[0], values[1], ends[1], values[2], ends[2], Zero, First});
    module.store(Zero, joined);
    module.end();
    validate("hoisting input", module.words);
    ShaderRecompiler::SpirvHoistStats stats;
    const auto hoisted = ShaderRecompiler::HoistSelectionDuplicates(module.words, &stats);
    validate("hoisting output", hoisted);
    require(stats.hoisted == 2u && stats.merged == 4u, "expected the multiply and the xor to move to the switch header and their four other copies to go, got " + std::to_string(stats.hoisted) + " moved and " + std::to_string(stats.merged) + " merged");
    require(count(hoisted, spv::OpIMul) == 1u && count(hoisted, spv::OpBitwiseXor) == 1u, "the computation repeated in every case was not kept once");
    require(count(hoisted, spv::OpUDiv) == 3u, "a division, which may not run speculatively, left its case");
    require(count(hoisted, spv::OpShiftLeftLogical) == 1u && count(hoisted, spv::OpLoad) == count(module.words, spv::OpLoad), "a computation of one case or a load changed");
    std::size_t multiply = 0;
    std::size_t header = 0;
    for (std::size_t cursor = 5; cursor < hoisted.size(); cursor += hoisted[cursor] >> 16u) {
        if ((hoisted[cursor] & 0xffffu) == spv::OpIMul) multiply = cursor;
        if ((hoisted[cursor] & 0xffffu) == spv::OpSelectionMerge && header == 0u) header = cursor;
    }
    require(multiply != 0u && multiply < header, "the shared multiply is not in the switch header");
    require(ShaderRecompiler::HoistSelectionDuplicates(hoisted) == hoisted, "hoisting again changed a module with nothing left to hoist");
}

void combined() {
    const auto module = repeated(4u, false);
    const auto reduced = ShaderRecompiler::OutlineRepeatedSpirvRegions(ShaderRecompiler::EliminateRedundantSpirv(module.words));
    validate("combined output", reduced);
    require(count(reduced, spv::OpFunctionCall) == 4u, "redundancy elimination stopped the repeated regions from being outlined");
}

}

int main() {
    redundancy();
    siblings();
    outline();
    imageReadsStayInline();
    arms();
    inlineRequests();
    combined();
    hoisting();
    deadConstants();
    if (failed) return EXIT_FAILURE;
    std::puts("spirv shrink tests passed");
    return EXIT_SUCCESS;
}
