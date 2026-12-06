#include "prx/libSceAgcDriver/Graphics/include/MergePass.hpp"
#include <spirv/unified1/spirv.hpp>
#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <iterator>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace AgcDriver::Graphics {
namespace {

struct Instruction {
    spv::Op op;
    std::span<const std::uint32_t> words;
};

std::vector<Instruction> Instructions(std::span<const std::uint32_t> words) {
    Require(words.size() >= 5 && words[0] == spv::MagicNumber && words[3] != 0, "invalid fragment SPIR-V header");
    std::vector<Instruction> result;
    for (std::size_t cursor = 5; cursor < words.size();) {
        const auto count = words[cursor] >> 16u;
        Require(count != 0 && count <= words.size() - cursor, "truncated fragment SPIR-V instruction");
        result.push_back({static_cast<spv::Op>(words[cursor] & 0xffffu), words.subspan(cursor, count)});
        cursor += count;
    }
    return result;
}

bool PrecedesTypes(spv::Op op) {
    switch (op) {
    case spv::OpCapability:
    case spv::OpExtension:
    case spv::OpExtInstImport:
    case spv::OpMemoryModel:
    case spv::OpEntryPoint:
    case spv::OpExecutionMode:
    case spv::OpExecutionModeId:
    case spv::OpString:
    case spv::OpSourceExtension:
    case spv::OpSource:
    case spv::OpSourceContinued:
    case spv::OpName:
    case spv::OpMemberName:
    case spv::OpModuleProcessed:
    case spv::OpDecorate:
    case spv::OpMemberDecorate:
    case spv::OpDecorationGroup:
    case spv::OpGroupDecorate:
    case spv::OpGroupMemberDecorate:
    case spv::OpDecorateId:
    case spv::OpDecorateString:
    case spv::OpMemberDecorateString:
        return true;
    default:
        return false;
    }
}

bool InterlockInstruction(const Instruction& instruction) {
    const auto& words = instruction.words;
    switch (instruction.op) {
    case spv::OpBeginInvocationInterlockEXT:
    case spv::OpEndInvocationInterlockEXT:
        return true;
    case spv::OpExecutionMode:
        return words[2] >= spv::ExecutionModePixelInterlockOrderedEXT && words[2] <= spv::ExecutionModeShadingRateInterlockUnorderedEXT;
    case spv::OpCapability:
        return words[1] == spv::CapabilityFragmentShaderPixelInterlockEXT;
    case spv::OpExtension:
        return std::string_view(reinterpret_cast<const char*>(words.data() + 1), (words.size() - 1) * sizeof(std::uint32_t)).starts_with("SPV_EXT_fragment_shader_interlock");
    default:
        return false;
    }
}

bool MemoryClass(std::uint32_t storage) {
    return storage == spv::StorageClassStorageBuffer || storage == spv::StorageClassPhysicalStorageBuffer || storage == spv::StorageClassUniform || storage == spv::StorageClassImage;
}

bool ReturningAtomic(spv::Op op) {
    switch (op) {
    case spv::OpAtomicExchange:
    case spv::OpAtomicCompareExchange:
    case spv::OpAtomicCompareExchangeWeak:
    case spv::OpAtomicIIncrement:
    case spv::OpAtomicIDecrement:
    case spv::OpAtomicIAdd:
    case spv::OpAtomicISub:
    case spv::OpAtomicSMin:
    case spv::OpAtomicUMin:
    case spv::OpAtomicSMax:
    case spv::OpAtomicUMax:
    case spv::OpAtomicAnd:
    case spv::OpAtomicOr:
    case spv::OpAtomicXor:
    case spv::OpAtomicFAddEXT:
    case spv::OpAtomicFMinEXT:
    case spv::OpAtomicFMaxEXT:
        return true;
    default:
        return false;
    }
}

std::unordered_map<std::uint32_t, std::uint32_t> PointerClasses(const std::vector<Instruction>& instructions) {
    std::unordered_map<std::uint32_t, std::uint32_t> types;
    for (const auto& [op, at] : instructions) {
        if (op == spv::OpTypePointer && at.size() >= 3) types[at[1]] = at[2];
        else if (op == spv::OpTypeForwardPointer && at.size() >= 3) types[at[1]] = at[2];
    }
    std::unordered_map<std::uint32_t, std::uint32_t> pointers;
    for (const auto& [op, at] : instructions) {
        if (PrecedesTypes(op) || op == spv::OpTypePointer || op == spv::OpTypeForwardPointer || at.size() < 3) continue;
        if (const auto found = types.find(at[1]); found != types.end()) pointers[at[2]] = found->second;
    }
    return pointers;
}

}

std::vector<std::uint32_t> MergePassFragment(std::span<const std::uint32_t> words, MergePass pass, std::uint32_t location) {
    Require(pass != MergePass::Shader, "a merge inside the pixel shader keeps its shader");
    const auto instructions = Instructions(words);
    const bool late = pass == MergePass::Late;
    const bool stage = pass == MergePass::Stage;
    std::uint32_t u32 = 0;
    std::uint32_t f32 = 0;
    std::uint32_t vector = 0;
    std::unordered_set<std::uint32_t> outputs;
    std::unordered_set<std::uint32_t> located;
    for (const auto& [op, at] : instructions) {
        if (op == spv::OpTypeInt && at[2] == 32u && at[3] == 0u) u32 = at[1];
        else if (op == spv::OpTypeFloat && at.size() == 3 && at[2] == 32u) f32 = at[1];
        else if (op == spv::OpTypeVector && f32 != 0 && at[2] == f32 && at[3] == 4u) vector = at[1];
        else if (op == spv::OpVariable && at[3] == spv::StorageClassOutput) outputs.insert(at[2]);
        else if (op == spv::OpDecorate && at.size() == 4 && at[2] == spv::DecorationLocation && at[3] == location) located.insert(at[1]);
    }
    if (stage) {
        Require(u32 != 0 && f32 != 0 && vector != 0, "a merging pixel shader does not declare the types of its pixel position");
    }
    const auto unbound = [&](std::uint32_t id) { return stage && located.contains(id) && outputs.contains(id); };
    bool function = false;
    std::uint32_t next = words[3];
    const auto pointer = next;
    const auto null = next + 1u;
    const auto variable = next + 2u;
    const auto low = next + 3u;
    const auto shift = next + 4u;
    const auto zero = next + 5u;
    const auto one = next + 6u;
    if (stage) next += 7u;
    const auto relaxed = next;
    std::vector<std::uint32_t> out(words.begin(), words.begin() + 5);
    out.reserve(words.size() + 64);
    const auto emit = [&](spv::Op op, std::initializer_list<std::uint32_t> operands) {
        out.push_back((static_cast<std::uint32_t>(operands.size() + 1u) << 16u) | static_cast<std::uint32_t>(op));
        out.insert(out.end(), operands);
    };
    bool decorated = !stage;
    bool declared = !stage;
    const bool count = pass == MergePass::Count;
    const auto pointerClasses = count ? PointerClasses(instructions) : std::unordered_map<std::uint32_t, std::uint32_t>{};
    bool relaxedDeclared = !count || std::ranges::none_of(instructions, [](const Instruction& instruction) { return ReturningAtomic(instruction.op); });
    if (!relaxedDeclared) {
        Require(u32 != 0, "a pixel shader counted apart from its draw uses atomics but declares no 32-bit unsigned type");
        ++next;
    }
    const auto writesMemory = [&](std::uint32_t pointer) {
        const auto found = pointerClasses.find(pointer);
        return found != pointerClasses.end() && MemoryClass(found->second);
    };
    for (const auto& instruction : instructions) {
        const auto& [op, at] = instruction;
        if (op == spv::OpExecutionMode && at[2] == spv::ExecutionModeEarlyFragmentTests) continue;
        if (!late && InterlockInstruction(instruction)) continue;
        if (!decorated && !PrecedesTypes(op)) {
            emit(spv::OpDecorate, {variable, static_cast<std::uint32_t>(spv::DecorationLocation), location});
            decorated = true;
        }
        if (!declared && op == spv::OpFunction) {
            emit(spv::OpTypePointer, {pointer, static_cast<std::uint32_t>(spv::StorageClassOutput), vector});
            emit(spv::OpConstantNull, {vector, null});
            emit(spv::OpVariable, {pointer, variable, static_cast<std::uint32_t>(spv::StorageClassOutput), null});
            emit(spv::OpConstant, {u32, low, 0xffffu});
            emit(spv::OpConstant, {u32, shift, 16u});
            emit(spv::OpConstant, {f32, zero, 0u});
            emit(spv::OpConstant, {f32, one, 0x3f800000u});
            declared = true;
        }
        if (!relaxedDeclared && op == spv::OpFunction) {
            emit(spv::OpConstant, {u32, relaxed, 0u});
            relaxedDeclared = true;
        }
        function = function || op == spv::OpFunction;
        if (function && (op == spv::OpLoad || op == spv::OpAccessChain)) Require(!unbound(at[3]), "a merging pixel shader reads or addresses its color output to the merged target");
        if ((op == spv::OpDecorate || op == spv::OpName || op == spv::OpStore) && unbound(at[1])) continue;
        if (op == spv::OpVariable && unbound(at[2])) continue;
        if (count) {
            Require(op != spv::OpAtomicFlagTestAndSet && op != spv::OpAtomicFlagClear, "a pixel shader counted apart from its draw uses an atomic flag, which the counting draw cannot leave unwritten");
            if ((op == spv::OpStore || op == spv::OpCopyMemory || op == spv::OpCopyMemorySized || op == spv::OpAtomicStore) && writesMemory(at[1])) continue;
            if (ReturningAtomic(op) && writesMemory(at[3])) {
                emit(spv::OpAtomicLoad, {at[1], at[2], at[3], at[4], relaxed});
                continue;
            }
        }
        if (!late && op == spv::OpImageWrite) {
            if (!stage) continue;
            const auto word = next;
            const auto lowBits = next + 1u;
            const auto highBits = next + 2u;
            const auto red = next + 3u;
            const auto green = next + 4u;
            const auto value = next + 5u;
            next += 6u;
            emit(spv::OpCompositeExtract, {u32, word, at[3], 0u});
            emit(spv::OpBitwiseAnd, {u32, lowBits, word, low});
            emit(spv::OpShiftRightLogical, {u32, highBits, word, shift});
            emit(spv::OpConvertUToF, {f32, red, lowBits});
            emit(spv::OpConvertUToF, {f32, green, highBits});
            emit(spv::OpCompositeConstruct, {vector, value, red, green, zero, one});
            emit(spv::OpStore, {variable, value});
            continue;
        }
        const auto begin = out.size();
        if (!stage || op != spv::OpEntryPoint) {
            out.insert(out.end(), at.begin(), at.end());
            continue;
        }
        const std::string_view name(reinterpret_cast<const char*>(at.data() + 3), (at.size() - 3) * sizeof(std::uint32_t));
        const auto variables = at.begin() + static_cast<std::ptrdiff_t>(4u + name.find(char{}) / sizeof(std::uint32_t));
        out.insert(out.end(), at.begin(), variables);
        std::copy_if(variables, at.end(), std::back_inserter(out), [&](std::uint32_t id) { return !unbound(id); });
        out.push_back(variable);
        out[begin] = (static_cast<std::uint32_t>(out.size() - begin) << 16u) | static_cast<std::uint32_t>(op);
    }
    out[3] = next;
    return out;
}

}
