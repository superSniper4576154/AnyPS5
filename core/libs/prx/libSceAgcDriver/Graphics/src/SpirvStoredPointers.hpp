#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_SRC_SPIRVSTOREDPOINTERS_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_SRC_SPIRVSTOREDPOINTERS_HPP

#include "BindlessImageAbi.hpp"
#include <spirv/unified1/spirv.hpp>
#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <unordered_set>

namespace AgcDriver::Graphics {

inline std::uint32_t PointerOperandStored(std::uint32_t opcode, std::span<const std::uint32_t> instruction) {
    switch (static_cast<spv::Op>(opcode)) {
    case spv::OpStore:
    case spv::OpCopyMemory:
    case spv::OpCopyMemorySized:
    case spv::OpAtomicStore:
    case spv::OpAtomicFlagClear:
    case spv::OpCooperativeMatrixStoreKHR:
    case spv::OpCooperativeMatrixStoreNV:
    case spv::OpCooperativeMatrixStoreTensorNV:
        return instruction.size() > 1 ? instruction[1] : 0u;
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
    case spv::OpAtomicFlagTestAndSet:
    case spv::OpAtomicFMinEXT:
    case spv::OpAtomicFMaxEXT:
    case spv::OpAtomicFAddEXT:
        return instruction.size() > 3 ? instruction[3] : 0u;
    default:
        return 0u;
    }
}

template<typename TVisit>
bool ForEachInstruction(std::span<const std::uint32_t> words, const TVisit& visit) {
    for (std::size_t at = 5; at < words.size();) {
        const auto count = words[at] >> 16u;
        if (count == 0 || at + count > words.size()) return false;
        visit(words[at] & 0xffffu, words.subspan(at, count));
        at += count;
    }
    return true;
}

inline std::unordered_set<std::uint32_t> HeapHeaderPointers(std::span<const std::uint32_t> words) {
    std::unordered_map<std::uint32_t, std::uint32_t> sets;
    std::unordered_map<std::uint32_t, std::uint32_t> bindings;
    std::unordered_map<std::uint32_t, std::span<const std::uint32_t>> definitions;
    ForEachInstruction(words, [&](std::uint32_t opcode, std::span<const std::uint32_t> instruction) {
        if (opcode == spv::OpDecorate && instruction.size() == 4 && instruction[2] == spv::DecorationDescriptorSet) sets[instruction[1]] = instruction[3];
        if (opcode == spv::OpDecorate && instruction.size() == 4 && instruction[2] == spv::DecorationBinding) bindings[instruction[1]] = instruction[3];
        const bool defined = opcode == spv::OpAccessChain || opcode == spv::OpInBoundsAccessChain || opcode == spv::OpLoad || opcode == spv::OpUConvert || opcode == spv::OpShiftLeftLogical || opcode == spv::OpBitwiseOr || opcode == spv::OpIAdd || opcode == spv::OpConvertUToPtr;
        if (defined && instruction.size() > 3) definitions[instruction[2]] = instruction;
    });
    const auto definition = [&](std::uint32_t id, spv::Op opcode, std::size_t operands) -> std::span<const std::uint32_t> {
        const auto found = definitions.find(id);
        if (found == definitions.end() || (found->second[0] & 0xffffu) != static_cast<std::uint32_t>(opcode) || found->second.size() != 3u + operands) return {};
        return found->second;
    };
    const auto headerVariable = [&](std::uint32_t id) {
        const auto set = sets.find(id);
        const auto binding = bindings.find(id);
        return set != sets.end() && binding != bindings.end() && set->second == ShaderRecompiler::BindlessImageAbi::HeapDescriptorSet && binding->second == ShaderRecompiler::BindlessImageAbi::HeaderBinding;
    };
    const auto headerWide = [&](std::uint32_t id) {
        const auto widened = definition(id, spv::OpUConvert, 1u);
        if (widened.empty()) return false;
        const auto load = definitions.find(widened[3]);
        if (load == definitions.end() || (load->second[0] & 0xffffu) != spv::OpLoad || load->second.size() < 4u) return false;
        const auto chain = definitions.find(load->second[3]);
        if (chain == definitions.end() || ((chain->second[0] & 0xffffu) != spv::OpAccessChain && (chain->second[0] & 0xffffu) != spv::OpInBoundsAccessChain)) return false;
        return headerVariable(chain->second[3]);
    };
    const auto headerAddress = [&](std::uint32_t id) {
        const auto joined = definition(id, spv::OpBitwiseOr, 2u);
        if (joined.empty()) return false;
        for (std::size_t low = 3; low < 5; ++low) {
            const auto high = definition(joined[low == 3 ? 4 : 3], spv::OpShiftLeftLogical, 2u);
            if (headerWide(joined[low]) && !high.empty() && headerWide(high[3])) return true;
        }
        return false;
    };
    std::unordered_set<std::uint32_t> result;
    for (const auto& [id, instruction] : definitions) {
        if ((instruction[0] & 0xffffu) != spv::OpConvertUToPtr || instruction.size() != 4u) continue;
        const auto sum = definition(instruction[3], spv::OpIAdd, 2u);
        if (!sum.empty() && (headerAddress(sum[3]) || headerAddress(sum[4]))) result.insert(id);
    }
    return result;
}

}

#endif
