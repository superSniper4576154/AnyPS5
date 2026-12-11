#define SPV_ENABLE_UTILITY_CODE
#include <spirv/unified1/spirv.hpp>
#undef SPV_ENABLE_UTILITY_CODE
#include <spirv/unified1/GLSL.std.450.h>
#include "SpirvBackend/SpirvRedundancy.hpp"
#include "SpirvInstructionOperands.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace ShaderRecompiler {
namespace {

using SpirvInstructions::VisitIdOperands;

constexpr std::uint32_t Absent = 0xffffffffu;

bool PureOpcode(spv::Op op) {
    switch (op) {
    case spv::OpIAdd:
    case spv::OpISub:
    case spv::OpIMul:
    case spv::OpUDiv:
    case spv::OpSDiv:
    case spv::OpUMod:
    case spv::OpSRem:
    case spv::OpSMod:
    case spv::OpFAdd:
    case spv::OpFSub:
    case spv::OpFMul:
    case spv::OpFDiv:
    case spv::OpFRem:
    case spv::OpFMod:
    case spv::OpFNegate:
    case spv::OpSNegate:
    case spv::OpShiftRightLogical:
    case spv::OpShiftRightArithmetic:
    case spv::OpShiftLeftLogical:
    case spv::OpBitwiseOr:
    case spv::OpBitwiseXor:
    case spv::OpBitwiseAnd:
    case spv::OpNot:
    case spv::OpLogicalEqual:
    case spv::OpLogicalNotEqual:
    case spv::OpLogicalOr:
    case spv::OpLogicalAnd:
    case spv::OpLogicalNot:
    case spv::OpSelect:
    case spv::OpIEqual:
    case spv::OpINotEqual:
    case spv::OpUGreaterThan:
    case spv::OpSGreaterThan:
    case spv::OpUGreaterThanEqual:
    case spv::OpSGreaterThanEqual:
    case spv::OpULessThan:
    case spv::OpSLessThan:
    case spv::OpULessThanEqual:
    case spv::OpSLessThanEqual:
    case spv::OpFOrdEqual:
    case spv::OpFUnordEqual:
    case spv::OpFOrdNotEqual:
    case spv::OpFUnordNotEqual:
    case spv::OpFOrdLessThan:
    case spv::OpFUnordLessThan:
    case spv::OpFOrdGreaterThan:
    case spv::OpFUnordGreaterThan:
    case spv::OpFOrdLessThanEqual:
    case spv::OpFUnordLessThanEqual:
    case spv::OpFOrdGreaterThanEqual:
    case spv::OpFUnordGreaterThanEqual:
    case spv::OpIsNan:
    case spv::OpIsInf:
    case spv::OpAny:
    case spv::OpAll:
    case spv::OpBitFieldInsert:
    case spv::OpBitFieldSExtract:
    case spv::OpBitFieldUExtract:
    case spv::OpBitReverse:
    case spv::OpBitCount:
    case spv::OpBitcast:
    case spv::OpConvertFToU:
    case spv::OpConvertFToS:
    case spv::OpConvertSToF:
    case spv::OpConvertUToF:
    case spv::OpUConvert:
    case spv::OpSConvert:
    case spv::OpFConvert:
    case spv::OpQuantizeToF16:
    case spv::OpCompositeConstruct:
    case spv::OpCompositeExtract:
    case spv::OpCompositeInsert:
    case spv::OpVectorShuffle:
    case spv::OpVectorExtractDynamic:
    case spv::OpVectorInsertDynamic:
    case spv::OpVectorTimesScalar:
    case spv::OpDot:
    case spv::OpIAddCarry:
    case spv::OpISubBorrow:
    case spv::OpUMulExtended:
    case spv::OpSMulExtended:
    case spv::OpAccessChain:
    case spv::OpInBoundsAccessChain:
    case spv::OpCopyObject:
        return true;
    default:
        return false;
    }
}

bool CommutativeOpcode(spv::Op op) {
    switch (op) {
    case spv::OpIAdd:
    case spv::OpIMul:
    case spv::OpBitwiseOr:
    case spv::OpBitwiseXor:
    case spv::OpBitwiseAnd:
    case spv::OpLogicalEqual:
    case spv::OpLogicalNotEqual:
    case spv::OpLogicalOr:
    case spv::OpLogicalAnd:
    case spv::OpIEqual:
    case spv::OpINotEqual:
    case spv::OpFOrdEqual:
    case spv::OpFUnordEqual:
    case spv::OpFOrdNotEqual:
    case spv::OpFUnordNotEqual:
    case spv::OpIAddCarry:
    case spv::OpUMulExtended:
    case spv::OpSMulExtended:
        return true;
    default:
        return false;
    }
}

bool PureExtendedInstruction(std::uint32_t instruction) {
    switch (instruction) {
    case GLSLstd450Modf:
    case GLSLstd450Frexp:
    case GLSLstd450InterpolateAtCentroid:
    case GLSLstd450InterpolateAtSample:
    case GLSLstd450InterpolateAtOffset:
        return false;
    default:
        return instruction >= GLSLstd450Round && instruction < GLSLstd450Count;
    }
}

class Pass {
public:
    explicit Pass(std::span<const std::uint32_t> words) : words(words) {}

    std::vector<std::uint32_t> Run(SpirvRedundancyStats* stats) {
        if (!Scan()) return {words.begin(), words.end()};
        replacement.assign(bound, 0u);
        root.assign(bound, 0u);
        definition.assign(bound, Absent);
        uses.assign(bound, 0u);
        removedId.assign(bound, false);
        blockOf.assign(bound, Absent);
        dropped.assign(offsets.size(), false);
        for (std::size_t index = firstFunction; index < offsets.size();) {
            std::size_t end = index;
            while (end < offsets.size() && OpAt(end) != spv::OpFunctionEnd) ++end;
            if (end == offsets.size()) return {words.begin(), words.end()};
            Function(index, end);
            index = end + 1u;
        }
        if (stats != nullptr) *stats = counts;
        if (counts.merged == 0u && counts.folded == 0u && counts.removed == 0u) return {words.begin(), words.end()};
        return Emit();
    }

private:
    struct Block {
        std::uint32_t label = 0;
        std::size_t first = 0;
        std::size_t last = 0;
    };

    spv::Op OpAt(std::size_t index) const {
        return static_cast<spv::Op>(words[offsets[index]] & 0xffffu);
    }

    std::uint32_t CountAt(std::size_t index) const {
        return words[offsets[index]] >> 16u;
    }

    const std::uint32_t* At(std::size_t index) const {
        return words.data() + offsets[index];
    }

    bool Scan() {
        if (words.size() < 5u || words[0] != spv::MagicNumber || words[3] == 0u || words[3] > 0x00400000u) return false;
        bound = words[3];
        typeOf.assign(bound, 0u);
        intWidth.assign(bound, 0u);
        vectorCount.assign(bound, 0u);
        structType.assign(bound, false);
        constKind.assign(bound, 0u);
        constValue.assign(bound, 0u);
        storage.assign(bound, Absent);
        decorated.assign(bound, false);
        nonWritable.assign(bound, false);
        shared.assign(bound, false);
        firstFunction = Absent;
        for (std::size_t cursor = 5u; cursor < words.size();) {
            const auto count = words[cursor] >> 16u;
            if (count == 0u || count > words.size() - cursor) return false;
            const auto op = static_cast<spv::Op>(words[cursor] & 0xffffu);
            const auto* instruction = words.data() + cursor;
            if (op == spv::OpFunction && firstFunction == Absent) firstFunction = offsets.size();
            offsets.push_back(cursor);
            cursor += count;
            if (op == spv::OpDecorationGroup || op == spv::OpGroupDecorate || op == spv::OpGroupMemberDecorate) return false;
            bool hasResult = false;
            bool hasType = false;
            SpirvInstructions::ResultAndType(op, &hasResult, &hasType);
            if (hasResult && hasType && count >= 3u) {
                if (instruction[2] >= bound || instruction[1] >= bound) return false;
                typeOf[instruction[2]] = instruction[1];
            } else if (hasResult && count >= 2u && instruction[1] >= bound) {
                return false;
            }
            if (firstFunction != Absent) continue;
            switch (op) {
            case spv::OpTypeInt:
                if (count >= 3u) intWidth[instruction[1]] = static_cast<std::uint8_t>(std::min(instruction[2], 64u));
                break;
            case spv::OpTypeVector:
                if (count >= 4u) vectorCount[instruction[1]] = instruction[3];
                break;
            case spv::OpTypeStruct:
                structType[instruction[1]] = true;
                break;
            case spv::OpConstant:
                if (count >= 4u && intWidth[instruction[1]] != 0u) {
                    constKind[instruction[2]] = 1u;
                    constValue[instruction[2]] = instruction[3] | (count >= 5u ? static_cast<std::uint64_t>(instruction[4]) << 32u : 0u);
                }
                break;
            case spv::OpConstantTrue:
            case spv::OpConstantFalse:
                if (count >= 3u) {
                    constKind[instruction[2]] = 2u;
                    constValue[instruction[2]] = op == spv::OpConstantTrue ? 1u : 0u;
                }
                break;
            case spv::OpVariable:
                if (count >= 4u) storage[instruction[2]] = instruction[3];
                break;
            case spv::OpExtInstImport:
                if (count >= 3u && std::string_view(reinterpret_cast<const char*>(instruction + 2), strnlen(reinterpret_cast<const char*>(instruction + 2), (count - 2u) * 4u)) == "GLSL.std.450") glsl = instruction[1];
                break;
            case spv::OpDecorate:
            case spv::OpDecorateId:
            case spv::OpDecorateString:
                if (count >= 3u && instruction[1] < bound) {
                    decorated[instruction[1]] = true;
                    if (op == spv::OpDecorate && instruction[2] == spv::DecorationNonWritable) nonWritable[instruction[1]] = true;
                    if (op == spv::OpDecorate && (instruction[2] == spv::DecorationVolatile || instruction[2] == spv::DecorationCoherent || instruction[2] == spv::DecorationAliased || instruction[2] == spv::DecorationAliasedPointer)) shared[instruction[1]] = true;
                }
                break;
            default:
                break;
            }
        }
        return firstFunction != Absent;
    }

    bool Invariant(std::uint32_t variable) const {
        if (variable == 0u || variable >= bound || storage[variable] == Absent) return false;
        switch (storage[variable]) {
        case spv::StorageClassPushConstant:
        case spv::StorageClassInput:
        case spv::StorageClassUniformConstant:
            return true;
        case spv::StorageClassStorageBuffer:
        case spv::StorageClassUniform:
            return nonWritable[variable] && !shared[variable];
        default:
            return false;
        }
    }

    std::uint32_t Resolve(std::uint32_t id) const {
        return id < bound && replacement[id] != 0u ? replacement[id] : id;
    }

    std::uint32_t RootOf(std::uint32_t pointer) const {
        if (pointer >= bound) return 0u;
        return storage[pointer] != Absent ? pointer : root[pointer];
    }

    std::uint32_t SwitchLiteralWords(const std::uint32_t* instruction, std::uint32_t count) const {
        if (count < 2u || instruction[1] >= bound) return 1u;
        return intWidth[typeOf[instruction[1]]] == 64u ? 2u : 1u;
    }

    bool IntConstant(std::uint32_t id, std::uint64_t value) const {
        return id < bound && constKind[id] == 1u && constValue[id] == value;
    }

    bool AllOnes(std::uint32_t id) const {
        if (id >= bound || constKind[id] != 1u) return false;
        const auto width = intWidth[typeOf[id]];
        const std::uint64_t mask = width >= 64u ? ~std::uint64_t{0} : (std::uint64_t{1} << width) - 1u;
        return width != 0u && constValue[id] == mask;
    }

    bool BoolConstant(std::uint32_t id, bool value) const {
        return id < bound && constKind[id] == 2u && constValue[id] == (value ? 1u : 0u);
    }

    std::uint32_t Same(std::uint32_t candidate, std::uint32_t type) const {
        return candidate < bound && typeOf[candidate] == type ? candidate : 0u;
    }

    std::uint32_t Fold(spv::Op op, std::uint32_t type, std::uint32_t count) const {
        const auto operand = [&](std::size_t index) { return static_cast<std::uint32_t>(key[index]); };
        switch (op) {
        case spv::OpIAdd:
        case spv::OpBitwiseOr:
        case spv::OpBitwiseXor:
            if (count != 5u || intWidth[type] == 0u) return 0u;
            if (IntConstant(operand(4), 0u)) return Same(operand(3), type);
            if (IntConstant(operand(3), 0u)) return Same(operand(4), type);
            return 0u;
        case spv::OpISub:
        case spv::OpShiftRightLogical:
        case spv::OpShiftRightArithmetic:
        case spv::OpShiftLeftLogical:
            if (count != 5u || intWidth[type] == 0u) return 0u;
            return IntConstant(operand(4), 0u) ? Same(operand(3), type) : 0u;
        case spv::OpIMul:
            if (count != 5u || intWidth[type] == 0u) return 0u;
            if (IntConstant(operand(4), 1u)) return Same(operand(3), type);
            if (IntConstant(operand(3), 1u)) return Same(operand(4), type);
            return 0u;
        case spv::OpUDiv:
        case spv::OpSDiv:
            if (count != 5u || intWidth[type] == 0u) return 0u;
            return IntConstant(operand(4), 1u) ? Same(operand(3), type) : 0u;
        case spv::OpBitwiseAnd:
            if (count != 5u || intWidth[type] == 0u) return 0u;
            if (AllOnes(operand(4))) return Same(operand(3), type);
            if (AllOnes(operand(3))) return Same(operand(4), type);
            return 0u;
        case spv::OpLogicalAnd:
            if (count != 5u) return 0u;
            if (BoolConstant(operand(4), true)) return Same(operand(3), type);
            if (BoolConstant(operand(3), true)) return Same(operand(4), type);
            return 0u;
        case spv::OpLogicalOr:
            if (count != 5u) return 0u;
            if (BoolConstant(operand(4), false)) return Same(operand(3), type);
            if (BoolConstant(operand(3), false)) return Same(operand(4), type);
            return 0u;
        case spv::OpSelect:
            if (count != 6u) return 0u;
            if (operand(4) == operand(5)) return Same(operand(4), type);
            if (BoolConstant(operand(3), true)) return Same(operand(4), type);
            if (BoolConstant(operand(3), false)) return Same(operand(5), type);
            return 0u;
        case spv::OpBitcast:
        case spv::OpCopyObject:
            return count == 4u ? Same(operand(3), type) : 0u;
        case spv::OpCompositeExtract: {
            if (count != 5u) return 0u;
            const auto composite = operand(3);
            if (composite >= bound || definition[composite] == Absent || dropped[definition[composite]]) return 0u;
            const auto source = definition[composite];
            if (OpAt(source) != spv::OpCompositeConstruct) return 0u;
            const auto constituents = CountAt(source) - 3u;
            const auto compositeType = typeOf[composite];
            if (operand(4) >= constituents || (!structType[compositeType] && vectorCount[compositeType] != constituents)) return 0u;
            return Same(Resolve(At(source)[3u + operand(4)]), type);
        }
        default:
            return 0u;
        }
    }

    void Successors(std::size_t terminator, std::vector<std::uint32_t>& result) const {
        result.clear();
        const auto* instruction = At(terminator);
        const auto count = CountAt(terminator);
        switch (OpAt(terminator)) {
        case spv::OpBranch:
            if (count >= 2u) result.push_back(instruction[1]);
            break;
        case spv::OpBranchConditional:
            if (count >= 4u) result.insert(result.end(), {instruction[2], instruction[3]});
            break;
        case spv::OpSwitch: {
            if (count < 3u) break;
            result.push_back(instruction[2]);
            const auto literal = SwitchLiteralWords(instruction, count);
            for (std::size_t index = 3u + literal; index < count; index += literal + 1u) result.push_back(instruction[index]);
            break;
        }
        default:
            break;
        }
    }

    bool Removable(std::size_t index) const {
        const auto op = OpAt(index);
        const auto* instruction = At(index);
        const auto count = CountAt(index);
        bool hasResult = false;
        bool hasType = false;
        SpirvInstructions::ResultAndType(op, &hasResult, &hasType);
        if (!hasResult || !hasType || count < 3u || decorated[instruction[2]]) return false;
        if (PureOpcode(op) || op == spv::OpPhi || op == spv::OpUndef) return true;
        if (op == spv::OpLoad) return count == 4u;
        return op == spv::OpExtInst && count >= 5u && glsl != 0u && instruction[3] == glsl && PureExtendedInstruction(instruction[4]);
    }

    void Visit(std::size_t index) {
        const auto op = OpAt(index);
        const auto* instruction = At(index);
        const auto count = CountAt(index);
        bool hasResult = false;
        bool hasType = false;
        SpirvInstructions::ResultAndType(op, &hasResult, &hasType);
        if (!hasResult || !hasType || count < 3u) return;
        const auto result = instruction[2];
        const auto type = instruction[1];
        if ((op == spv::OpAccessChain || op == spv::OpInBoundsAccessChain) && count >= 4u) root[result] = RootOf(Resolve(instruction[3]));
        if (decorated[result]) return;
        key.assign(instruction, instruction + count);
        key[2] = 0u;
        VisitIdOperands(std::span<const std::uint32_t>(instruction, count), 1u, [&](std::size_t operand) {
            if (operand != 2u) key[operand] = Resolve(instruction[operand]);
        });
        if (const auto same = Fold(op, type, count); same != 0u && same != result) {
            replacement[result] = same;
            dropped[index] = true;
            removedId[result] = true;
            ++counts.folded;
            return;
        }
        bool pure = PureOpcode(op);
        if (!pure && op == spv::OpExtInst) pure = count >= 5u && glsl != 0u && instruction[3] == glsl && PureExtendedInstruction(instruction[4]);
        if (!pure && op == spv::OpLoad) pure = count == 4u && Invariant(RootOf(Resolve(instruction[3])));
        if (!pure) return;
        if (CommutativeOpcode(op) && count == 5u && key[3] > key[4]) std::swap(key[3], key[4]);
        std::uint64_t mixed = 0x9e3779b97f4a7c15ull ^ key.size();
        for (const char32_t word : key) mixed = (mixed ^ word) * 0x100000001b3ull + (mixed >> 29u);
        const auto hash = static_cast<std::uint32_t>(mixed ^ (mixed >> 32u));
        if (numbered.size() >= numberedHeads.size()) {
            numberedHeads.assign(std::max<std::size_t>(numberedHeads.size() * 2u, 1024u), Absent);
            for (std::size_t entry = 0; entry < numbered.size(); ++entry) {
                auto& head = numberedHeads[numbered[entry].hash & (numberedHeads.size() - 1u)];
                numbered[entry].next = head;
                head = static_cast<std::uint32_t>(entry);
            }
        }
        auto& head = numberedHeads[hash & (numberedHeads.size() - 1u)];
        for (auto entry = head; entry != Absent; entry = numbered[entry].next) {
            const Numbered& candidate = numbered[entry];
            if (candidate.hash != hash || candidate.length != key.size() || std::memcmp(numberedKeys.data() + candidate.offset, key.data(), key.size() * sizeof(char32_t)) != 0) continue;
            replacement[result] = candidate.result;
            dropped[index] = true;
            removedId[result] = true;
            ++counts.merged;
            return;
        }
        numbered.push_back({hash, static_cast<std::uint32_t>(numberedKeys.size()), static_cast<std::uint32_t>(key.size()), result, head});
        head = static_cast<std::uint32_t>(numbered.size() - 1u);
        numberedKeys.insert(numberedKeys.end(), key.begin(), key.end());
    }

    void Leave(std::size_t mark) {
        while (numbered.size() > mark) {
            const Numbered& entry = numbered.back();
            numberedHeads[entry.hash & (numberedHeads.size() - 1u)] = entry.next;
            numberedKeys.resize(entry.offset);
            numbered.pop_back();
        }
    }

    void Function(std::size_t begin, std::size_t end) {
        blocks.clear();
        for (std::size_t index = begin + 1u; index < end; ++index) {
            const auto op = OpAt(index);
            const auto* instruction = At(index);
            bool hasResult = false;
            bool hasType = false;
            SpirvInstructions::ResultAndType(op, &hasResult, &hasType);
            const std::size_t resultIndex = hasResult ? (hasType ? 2u : 1u) : 0u;
            if (resultIndex != 0u && resultIndex < CountAt(index) && instruction[resultIndex] < bound) definition[instruction[resultIndex]] = static_cast<std::uint32_t>(index);
            if (op == spv::OpLabel) blocks.push_back({instruction[1], index, index});
            else if (!blocks.empty()) blocks.back().last = index;
        }
        if (blocks.empty()) return;
        const auto blockCount = blocks.size();
        for (std::size_t block = 0; block < blockCount; ++block) blockOf[blocks[block].label] = static_cast<std::uint32_t>(block);
        successorStart.assign(blockCount + 1u, 0u);
        predecessorStart.assign(blockCount + 1u, 0u);
        successorList.clear();
        bool malformed = false;
        for (std::size_t block = 0; block < blockCount; ++block) {
            Successors(blocks[block].last, targets);
            for (const auto target : targets) {
                if (target >= bound || blockOf[target] == Absent) {
                    malformed = true;
                    continue;
                }
                successorList.push_back(blockOf[target]);
                ++predecessorStart[blockOf[target] + 1u];
            }
            successorStart[block + 1u] = static_cast<std::uint32_t>(successorList.size());
        }
        if (!malformed) {
            for (std::size_t block = 0; block < blockCount; ++block) predecessorStart[block + 1u] += predecessorStart[block];
            predecessorList.resize(successorList.size());
            fill.assign(predecessorStart.begin(), predecessorStart.end() - 1);
            for (std::size_t block = 0; block < blockCount; ++block) {
                for (auto edge = successorStart[block]; edge < successorStart[block + 1u]; ++edge) predecessorList[fill[successorList[edge]]++] = static_cast<std::uint32_t>(block);
            }
            Number();
        }
        for (const auto& block : blocks) blockOf[block.label] = Absent;
        Sweep(begin, end);
    }

    void Number() {
        const auto blockCount = blocks.size();
        std::vector<std::uint32_t> order;
        order.reserve(blockCount);
        std::vector<std::uint32_t> position(blockCount, Absent);
        std::vector<bool> seen(blockCount, false);
        std::vector<std::pair<std::uint32_t, std::uint32_t>> stack{{0u, 0u}};
        seen[0] = true;
        while (!stack.empty()) {
            auto& [block, next] = stack.back();
            if (next < successorStart[block + 1u] - successorStart[block]) {
                const auto successor = successorList[successorStart[block] + next++];
                if (!seen[successor]) {
                    seen[successor] = true;
                    stack.emplace_back(successor, 0u);
                }
            } else {
                order.push_back(block);
                stack.pop_back();
            }
        }
        std::reverse(order.begin(), order.end());
        for (std::size_t index = 0; index < order.size(); ++index) position[order[index]] = static_cast<std::uint32_t>(index);
        std::vector<std::uint32_t> dominator(blockCount, Absent);
        dominator[0] = 0u;
        for (bool changed = true; changed;) {
            changed = false;
            for (std::size_t index = 1; index < order.size(); ++index) {
                const auto block = order[index];
                std::uint32_t candidate = Absent;
                for (auto edge = predecessorStart[block]; edge < predecessorStart[block + 1u]; ++edge) {
                    const auto predecessor = predecessorList[edge];
                    if (dominator[predecessor] == Absent) continue;
                    if (candidate == Absent) {
                        candidate = predecessor;
                        continue;
                    }
                    auto left = predecessor;
                    auto right = candidate;
                    while (left != right) {
                        while (position[left] > position[right]) left = dominator[left];
                        while (position[right] > position[left]) right = dominator[right];
                    }
                    candidate = left;
                }
                if (candidate != Absent && dominator[block] != candidate) {
                    dominator[block] = candidate;
                    changed = true;
                }
            }
        }
        childStart.assign(blockCount + 1u, 0u);
        for (std::size_t index = 1; index < order.size(); ++index) {
            const auto block = order[index];
            if (dominator[block] != Absent) ++childStart[dominator[block] + 1u];
        }
        for (std::size_t block = 0; block < blockCount; ++block) childStart[block + 1u] += childStart[block];
        childList.resize(childStart[blockCount]);
        fill.assign(childStart.begin(), childStart.end() - 1);
        for (std::size_t index = 1; index < order.size(); ++index) {
            const auto block = order[index];
            if (dominator[block] != Absent) childList[fill[dominator[block]]++] = block;
        }
        struct Frame {
            std::uint32_t block;
            bool leaving;
        };
        std::vector<Frame> work{{0u, false}};
        std::vector<std::size_t> scopes;
        while (!work.empty()) {
            const auto frame = work.back();
            work.pop_back();
            if (frame.leaving) {
                Leave(scopes.back());
                scopes.pop_back();
                continue;
            }
            scopes.push_back(numbered.size());
            const auto& block = blocks[frame.block];
            for (std::size_t index = block.first + 1u; index <= block.last; ++index) Visit(index);
            work.push_back({frame.block, true});
            for (auto child = childStart[frame.block + 1u]; child != childStart[frame.block]; --child) work.push_back({childList[child - 1u], false});
        }
    }

    template<typename TVisitor>
    void VisitUses(std::size_t index, const TVisitor& visit) const {
        const auto* instruction = At(index);
        const auto count = CountAt(index);
        bool hasResult = false;
        bool hasType = false;
        SpirvInstructions::ResultAndType(OpAt(index), &hasResult, &hasType);
        const std::size_t resultIndex = hasResult ? (hasType ? 2u : 1u) : 0u;
        const auto literal = OpAt(index) == spv::OpSwitch ? SwitchLiteralWords(instruction, count) : 1u;
        VisitIdOperands(std::span<const std::uint32_t>(instruction, count), literal, [&](std::size_t operand) {
            if (operand != resultIndex) visit(operand, instruction[operand]);
        });
    }

    void Sweep(std::size_t begin, std::size_t end) {
        for (std::size_t index = begin; index <= end; ++index) {
            if (dropped[index]) continue;
            VisitUses(index, [&](std::size_t, std::uint32_t id) {
                const auto resolved = Resolve(id);
                if (resolved < bound) ++uses[resolved];
            });
        }
        std::vector<std::size_t> work;
        for (std::size_t index = begin + 1u; index < end; ++index) {
            if (dropped[index] || !Removable(index)) continue;
            if (uses[At(index)[2]] == 0u) work.push_back(index);
        }
        while (!work.empty()) {
            const auto index = work.back();
            work.pop_back();
            if (dropped[index]) continue;
            const auto result = At(index)[2];
            if (uses[result] != 0u) continue;
            dropped[index] = true;
            removedId[result] = true;
            ++counts.removed;
            VisitUses(index, [&](std::size_t, std::uint32_t id) {
                const auto resolved = Resolve(id);
                if (resolved >= bound || uses[resolved] == 0u) return;
                if (--uses[resolved] != 0u) return;
                const auto source = definition[resolved];
                if (source != Absent && source > begin && source < end && !dropped[source] && Removable(source)) work.push_back(source);
            });
        }
    }

    std::vector<std::uint32_t> Emit() const {
        std::vector<std::uint32_t> output(words.begin(), words.begin() + 5);
        output.reserve(words.size());
        for (std::size_t index = 0; index < offsets.size(); ++index) {
            if (dropped[index]) continue;
            const auto op = OpAt(index);
            const auto* instruction = At(index);
            const auto count = CountAt(index);
            if (index < firstFunction) {
                if ((op == spv::OpName || op == spv::OpDecorate || op == spv::OpDecorateId || op == spv::OpDecorateString) && count >= 2u && instruction[1] < bound && removedId[instruction[1]]) continue;
                output.insert(output.end(), instruction, instruction + count);
                continue;
            }
            const auto start = output.size();
            output.insert(output.end(), instruction, instruction + count);
            VisitUses(index, [&](std::size_t operand, std::uint32_t id) { output[start + operand] = Resolve(id); });
        }
        return output;
    }

    std::span<const std::uint32_t> words;
    std::uint32_t bound = 0;
    std::size_t firstFunction = 0;
    std::uint32_t glsl = 0;
    std::vector<std::size_t> offsets;
    std::vector<std::uint32_t> typeOf;
    std::vector<std::uint8_t> intWidth;
    std::vector<std::uint32_t> vectorCount;
    std::vector<bool> structType;
    std::vector<std::uint8_t> constKind;
    std::vector<std::uint64_t> constValue;
    std::vector<std::uint32_t> storage;
    std::vector<bool> decorated;
    std::vector<bool> nonWritable;
    std::vector<bool> shared;
    std::vector<std::uint32_t> replacement;
    std::vector<std::uint32_t> root;
    std::vector<std::uint32_t> definition;
    std::vector<std::uint32_t> uses;
    std::vector<bool> removedId;
    std::vector<std::uint32_t> blockOf;
    std::vector<bool> dropped;
    std::vector<Block> blocks;
    struct Numbered {
        std::uint32_t hash;
        std::uint32_t offset;
        std::uint32_t length;
        std::uint32_t result;
        std::uint32_t next;
    };

    std::u32string key;
    std::vector<Numbered> numbered;
    std::vector<std::uint32_t> numberedHeads;
    std::vector<char32_t> numberedKeys;
    std::vector<std::uint32_t> targets;
    std::vector<std::uint32_t> successorStart;
    std::vector<std::uint32_t> successorList;
    std::vector<std::uint32_t> predecessorStart;
    std::vector<std::uint32_t> predecessorList;
    std::vector<std::uint32_t> childStart;
    std::vector<std::uint32_t> childList;
    std::vector<std::uint32_t> fill;
    SpirvRedundancyStats counts;
};

class HoistPass {
public:
    explicit HoistPass(std::span<const std::uint32_t> words) : words(words) {}

    std::vector<std::uint32_t> Run(SpirvHoistStats* stats) {
        if (!Scan()) return {words.begin(), words.end()};
        replacement.assign(bound, 0u);
        canonical.assign(bound, 0u);
        entryOf.assign(bound, Absent);
        definedIn.assign(bound, Absent);
        dropped.assign(offsets.size(), false);
        removedId.assign(bound, false);
        hoistedItem.assign(offsets.size(), false);
        for (std::size_t index = firstFunction; index < offsets.size();) {
            std::size_t end = index;
            while (end < offsets.size() && OpAt(end) != spv::OpFunctionEnd) ++end;
            if (end == offsets.size()) return {words.begin(), words.end()};
            if (!Function(index, end)) return {words.begin(), words.end()};
            index = end + 1u;
        }
        if (stats != nullptr) *stats = counts;
        if (counts.merged == 0u) return {words.begin(), words.end()};
        return Emit();
    }

private:
    struct Block {
        std::uint32_t label = 0;
        std::vector<std::uint32_t> items;
    };

    struct Entry {
        std::uint32_t rep = 0;
        std::uint32_t index = 0;
        std::uint32_t arm = 0;
        bool multiple = false;
        bool hoisted = false;
        std::uint32_t firstDependency = 0;
        std::uint32_t dependencyCount = 0;
    };

    spv::Op OpAt(std::size_t index) const {
        return static_cast<spv::Op>(words[offsets[index]] & 0xffffu);
    }

    std::uint32_t CountAt(std::size_t index) const {
        return words[offsets[index]] >> 16u;
    }

    const std::uint32_t* At(std::size_t index) const {
        return words.data() + offsets[index];
    }

    std::uint32_t SwitchLiteralWords(const std::uint32_t* instruction, std::uint32_t count) const {
        if (count < 2u || instruction[1] >= bound) return 1u;
        return intWidth[typeOf[instruction[1]]] == 64u ? 2u : 1u;
    }

    bool Scan() {
        if (words.size() < 5u || words[0] != spv::MagicNumber || words[3] == 0u || words[3] > 0x00400000u) return false;
        bound = words[3];
        typeOf.assign(bound, 0u);
        intWidth.assign(bound, 0u);
        pointerType.assign(bound, false);
        narrowType.assign(bound, false);
        decorated.assign(bound, false);
        firstFunction = Absent;
        for (std::size_t cursor = 5u; cursor < words.size();) {
            const auto count = words[cursor] >> 16u;
            if (count == 0u || count > words.size() - cursor) return false;
            const auto op = static_cast<spv::Op>(words[cursor] & 0xffffu);
            const auto* instruction = words.data() + cursor;
            if (op == spv::OpFunction && firstFunction == Absent) firstFunction = offsets.size();
            offsets.push_back(cursor);
            cursor += count;
            if (op == spv::OpDecorationGroup || op == spv::OpGroupDecorate || op == spv::OpGroupMemberDecorate) return false;
            bool hasResult = false;
            bool hasType = false;
            SpirvInstructions::ResultAndType(op, &hasResult, &hasType);
            if (hasResult && hasType && count >= 3u) {
                if (instruction[2] >= bound || instruction[1] >= bound) return false;
                typeOf[instruction[2]] = instruction[1];
            } else if (hasResult && count >= 2u && instruction[1] >= bound) {
                return false;
            }
            if (firstFunction != Absent) continue;
            switch (op) {
            case spv::OpTypeInt:
                if (count >= 3u) intWidth[instruction[1]] = static_cast<std::uint8_t>(std::min(instruction[2], 64u));
                if (count >= 3u && instruction[2] < 32u) narrowType[instruction[1]] = true;
                break;
            case spv::OpTypeFloat:
                if (count >= 3u && instruction[2] < 32u) narrowType[instruction[1]] = true;
                break;
            case spv::OpTypeVector:
                if (count >= 3u && instruction[2] < bound && narrowType[instruction[2]]) narrowType[instruction[1]] = true;
                break;
            case spv::OpTypePointer:
            case spv::OpTypeForwardPointer:
                if (count >= 2u) pointerType[instruction[1]] = true;
                break;
            case spv::OpExtInstImport:
                if (count >= 3u && std::string_view(reinterpret_cast<const char*>(instruction + 2), strnlen(reinterpret_cast<const char*>(instruction + 2), (count - 2u) * 4u)) == "GLSL.std.450") glsl = instruction[1];
                break;
            case spv::OpDecorate:
            case spv::OpDecorateId:
            case spv::OpDecorateString:
            case spv::OpMemberDecorate:
                if (count >= 3u && instruction[1] < bound) decorated[instruction[1]] = true;
                break;
            default:
                break;
            }
        }
        return firstFunction != Absent;
    }

    std::uint32_t Resolve(std::uint32_t id) const {
        while (id < bound && replacement[id] != 0u) id = replacement[id];
        return id;
    }

    bool Speculable(std::size_t index) const {
        const auto op = OpAt(index);
        const auto* instruction = At(index);
        const auto count = CountAt(index);
        if (count < 3u || decorated[instruction[2]] || pointerType[instruction[1]] || narrowType[instruction[1]]) return false;
        switch (op) {
        case spv::OpUDiv:
        case spv::OpSDiv:
        case spv::OpUMod:
        case spv::OpSRem:
        case spv::OpSMod:
        case spv::OpVectorExtractDynamic:
        case spv::OpVectorInsertDynamic:
        case spv::OpAccessChain:
        case spv::OpInBoundsAccessChain:
            return false;
        case spv::OpExtInst:
            return count >= 5u && glsl != 0u && instruction[3] == glsl && PureExtendedInstruction(instruction[4]);
        default:
            return PureOpcode(op);
        }
    }

    void Successors(std::uint32_t terminator, std::vector<std::uint32_t>& result) const {
        result.clear();
        const auto* instruction = At(terminator);
        const auto count = CountAt(terminator);
        switch (OpAt(terminator)) {
        case spv::OpBranch:
            if (count >= 2u) result.push_back(instruction[1]);
            break;
        case spv::OpBranchConditional:
            if (count >= 4u) result.insert(result.end(), {instruction[2], instruction[3]});
            break;
        case spv::OpSwitch: {
            if (count < 3u) break;
            result.push_back(instruction[2]);
            const auto literal = SwitchLiteralWords(instruction, count);
            for (std::size_t index = 3u + literal; index < count; index += literal + 1u) result.push_back(instruction[index]);
            break;
        }
        default:
            break;
        }
    }

    bool Dominates(std::uint32_t dominator, std::uint32_t block) const {
        return preorder[dominator] != Absent && preorder[block] != Absent && preorder[dominator] <= preorder[block] && preorder[block] < preorder[dominator] + subtree[dominator];
    }

    bool Function(std::size_t begin, std::size_t end) {
        blocks.clear();
        prologue.clear();
        for (std::size_t index = begin + 1u; index < end; ++index) {
            const auto op = OpAt(index);
            if (op == spv::OpLabel) {
                blocks.push_back({At(index)[1], {}});
                continue;
            }
            if (blocks.empty()) {
                prologue.push_back(static_cast<std::uint32_t>(index));
                continue;
            }
            blocks.back().items.push_back(static_cast<std::uint32_t>(index));
            bool hasResult = false;
            bool hasType = false;
            SpirvInstructions::ResultAndType(op, &hasResult, &hasType);
            if (hasResult && hasType && CountAt(index) >= 3u) definedIn[At(index)[2]] = static_cast<std::uint32_t>(blocks.size() - 1u);
        }
        functions.push_back({static_cast<std::uint32_t>(begin), static_cast<std::uint32_t>(end), prologue, {}});
        if (blocks.empty()) {
            return true;
        }
        const auto blockCount = static_cast<std::uint32_t>(blocks.size());
        std::unordered_map<std::uint32_t, std::uint32_t> blockOf;
        blockOf.reserve(blockCount * 2u);
        for (std::uint32_t block = 0; block < blockCount; ++block) blockOf.emplace(blocks[block].label, block);
        std::vector<std::vector<std::uint32_t>> successors(blockCount);
        std::vector<std::vector<std::uint32_t>> predecessors(blockCount);
        for (std::uint32_t block = 0; block < blockCount; ++block) {
            if (blocks[block].items.empty()) return false;
            Successors(blocks[block].items.back(), targets);
            for (const auto target : targets) {
                const auto found = blockOf.find(target);
                if (found == blockOf.end()) return false;
                successors[block].push_back(found->second);
                predecessors[found->second].push_back(block);
            }
        }
        std::vector<std::uint32_t> order;
        order.reserve(blockCount);
        std::vector<std::uint32_t> position(blockCount, Absent);
        {
            std::vector<bool> seen(blockCount, false);
            std::vector<std::pair<std::uint32_t, std::uint32_t>> stack{{0u, 0u}};
            seen[0] = true;
            while (!stack.empty()) {
                auto& [block, next] = stack.back();
                if (next < successors[block].size()) {
                    const auto successor = successors[block][next++];
                    if (!seen[successor]) {
                        seen[successor] = true;
                        stack.emplace_back(successor, 0u);
                    }
                } else {
                    order.push_back(block);
                    stack.pop_back();
                }
            }
        }
        std::reverse(order.begin(), order.end());
        for (std::size_t index = 0; index < order.size(); ++index) position[order[index]] = static_cast<std::uint32_t>(index);
        idom.assign(blockCount, Absent);
        idom[0] = 0u;
        for (bool changed = true; changed;) {
            changed = false;
            for (std::size_t index = 1; index < order.size(); ++index) {
                const auto block = order[index];
                std::uint32_t candidate = Absent;
                for (const auto predecessor : predecessors[block]) {
                    if (idom[predecessor] == Absent) continue;
                    if (candidate == Absent) {
                        candidate = predecessor;
                        continue;
                    }
                    auto left = predecessor;
                    auto right = candidate;
                    while (left != right) {
                        while (position[left] > position[right]) left = idom[left];
                        while (position[right] > position[left]) right = idom[right];
                    }
                    candidate = left;
                }
                if (candidate != Absent && idom[block] != candidate) {
                    idom[block] = candidate;
                    changed = true;
                }
            }
        }
        std::vector<std::vector<std::uint32_t>> children(blockCount);
        for (std::size_t index = 1; index < order.size(); ++index) {
            const auto block = order[index];
            if (idom[block] != Absent) children[idom[block]].push_back(block);
        }
        preorder.assign(blockCount, Absent);
        subtree.assign(blockCount, 0u);
        treeOrder.clear();
        {
            std::vector<std::pair<std::uint32_t, std::uint32_t>> stack{{0u, 0u}};
            preorder[0] = 0u;
            treeOrder.push_back(0u);
            while (!stack.empty()) {
                auto& [block, next] = stack.back();
                if (next < children[block].size()) {
                    const auto child = children[block][next++];
                    preorder[child] = static_cast<std::uint32_t>(treeOrder.size());
                    treeOrder.push_back(child);
                    stack.emplace_back(child, 0u);
                } else {
                    subtree[block] = static_cast<std::uint32_t>(treeOrder.size()) - preorder[block];
                    stack.pop_back();
                }
            }
        }
        for (auto position = treeOrder.size(); position-- > 0u;) {
            const auto header = treeOrder[position];
            const auto& items = blocks[header].items;
            if (items.size() < 2u || OpAt(items[items.size() - 2u]) != spv::OpSelectionMerge) continue;
            const auto found = blockOf.find(At(items[items.size() - 2u])[1]);
            if (found == blockOf.end()) return false;
            Hoist(header, found->second, successors[header]);
        }
        auto& function = functions.back();
        function.blocks = std::move(blocks);
        for (const auto& block : function.blocks) {
            for (const auto item : block.items) {
                bool hasResult = false;
                bool hasType = false;
                SpirvInstructions::ResultAndType(OpAt(item), &hasResult, &hasType);
                if (hasResult && hasType && CountAt(item) >= 3u) definedIn[At(item)[2]] = Absent;
            }
        }
        blocks.clear();
        return true;
    }

    void Hoist(std::uint32_t header, std::uint32_t merge, const std::vector<std::uint32_t>& arms) {
        const auto first = preorder[header] + 1u;
        const auto last = preorder[header] + subtree[header];
        if (first >= last) return;
        const bool mergeReachable = preorder[merge] != Absent;
        const auto inside = [&](std::uint32_t block) {
            return block != Absent && block != header && Dominates(header, block) && !(mergeReachable && Dominates(merge, block));
        };
        if (armOf.size() < blocks.size()) armOf.resize(blocks.size(), Absent);
        for (auto index = first; index < last; ++index) armOf[treeOrder[index]] = Absent;
        for (std::uint32_t arm = 0; arm < arms.size(); ++arm) {
            const auto start = arms[arm];
            if (start == merge || idom[start] != header) continue;
            for (auto index = preorder[start]; index < preorder[start] + subtree[start]; ++index) armOf[treeOrder[index]] = arm;
        }
        entries.clear();
        dependencies.clear();
        occurrences.clear();
        touched.clear();
        table.clear();
        for (auto index = first; index < last; ++index) {
            const auto block = treeOrder[index];
            if (!inside(block)) continue;
            const auto arm = armOf[block] == Absent ? 0x80000000u | block : armOf[block];
            for (const auto item : blocks[block].items) {
                if (dropped[item] || !Speculable(item)) continue;
                const auto* instruction = At(item);
                const auto count = CountAt(item);
                const auto result = instruction[2];
                key.assign(instruction, instruction + count);
                key[2] = 0u;
                bool available = true;
                const auto mark = dependencies.size();
                VisitIdOperands(std::span<const std::uint32_t>(instruction, count), 1u, [&](std::size_t operand) {
                    if (operand == 2u || !available) return;
                    auto id = Resolve(instruction[operand]);
                    if (id < bound && inside(definedIn[id])) {
                        if (canonical[id] == 0u) {
                            available = false;
                            return;
                        }
                        id = canonical[id];
                        dependencies.push_back(entryOf[id]);
                    }
                    key[operand] = id;
                });
                if (!available) {
                    dependencies.resize(mark);
                    continue;
                }
                if (CommutativeOpcode(OpAt(item)) && count == 5u && key[3] > key[4]) std::swap(key[3], key[4]);
                const auto [slot, inserted] = table.emplace(key, static_cast<std::uint32_t>(entries.size()));
                touched.push_back(result);
                if (inserted) {
                    entries.push_back({result, item, arm, false, false, static_cast<std::uint32_t>(mark), static_cast<std::uint32_t>(dependencies.size() - mark)});
                    canonical[result] = result;
                    entryOf[result] = slot->second;
                } else {
                    dependencies.resize(mark);
                    auto& entry = entries[slot->second];
                    if (entry.arm != arm) entry.multiple = true;
                    canonical[result] = entry.rep;
                }
                occurrences.emplace_back(item, slot->second);
            }
        }
        std::vector<std::uint32_t> work;
        for (std::uint32_t entry = 0; entry < entries.size(); ++entry) {
            if (entries[entry].multiple && !entries[entry].hoisted) {
                entries[entry].hoisted = true;
                work.push_back(entry);
            }
            while (!work.empty()) {
                const auto current = work.back();
                work.pop_back();
                for (auto dependency = entries[current].firstDependency; dependency < entries[current].firstDependency + entries[current].dependencyCount; ++dependency) {
                    auto& needed = entries[dependencies[dependency]];
                    if (!needed.hoisted) {
                        needed.hoisted = true;
                        work.push_back(dependencies[dependency]);
                    }
                }
            }
        }
        std::vector<std::uint32_t> moved;
        bool any = false;
        for (const auto& [item, entry] : occurrences) {
            const auto& value = entries[entry];
            if (!value.hoisted) continue;
            any = true;
            if (item == value.index) continue;
            const auto result = At(item)[2];
            dropped[item] = true;
            removedId[result] = true;
            replacement[result] = value.rep;
            ++counts.merged;
        }
        for (const auto id : touched) {
            canonical[id] = 0u;
            entryOf[id] = Absent;
        }
        if (!any) return;
        for (const auto& value : entries) {
            if (!value.hoisted) continue;
            moved.push_back(value.index);
            hoistedItem[value.index] = true;
            definedIn[value.rep] = header;
            ++counts.hoisted;
        }
        for (auto index = first; index < last; ++index) {
            const auto block = treeOrder[index];
            if (!inside(block)) continue;
            auto& items = blocks[block].items;
            std::erase_if(items, [&](std::uint32_t item) { return dropped[item] || hoistedItem[item]; });
        }
        for (const auto item : moved) hoistedItem[item] = false;
        auto& items = blocks[header].items;
        items.insert(items.end() - 2, moved.begin(), moved.end());
    }

    template<typename TVisitor>
    void VisitUses(std::size_t index, const TVisitor& visit) const {
        const auto* instruction = At(index);
        const auto count = CountAt(index);
        bool hasResult = false;
        bool hasType = false;
        SpirvInstructions::ResultAndType(OpAt(index), &hasResult, &hasType);
        const std::size_t resultIndex = hasResult ? (hasType ? 2u : 1u) : 0u;
        const auto literal = OpAt(index) == spv::OpSwitch ? SwitchLiteralWords(instruction, count) : 1u;
        VisitIdOperands(std::span<const std::uint32_t>(instruction, count), literal, [&](std::size_t operand) {
            if (operand != resultIndex) visit(operand, instruction[operand]);
        });
    }

    void EmitInstruction(std::vector<std::uint32_t>& output, std::size_t index) const {
        const auto* instruction = At(index);
        const auto start = output.size();
        output.insert(output.end(), instruction, instruction + CountAt(index));
        VisitUses(index, [&](std::size_t operand, std::uint32_t id) { output[start + operand] = Resolve(id); });
    }

    std::vector<std::uint32_t> Emit() const {
        std::vector<std::uint32_t> output(words.begin(), words.begin() + 5);
        output.reserve(words.size());
        for (std::size_t index = 0; index < firstFunction; ++index) {
            const auto op = OpAt(index);
            const auto* instruction = At(index);
            const auto count = CountAt(index);
            if ((op == spv::OpName || op == spv::OpDecorate || op == spv::OpDecorateId || op == spv::OpDecorateString) && count >= 2u && instruction[1] < bound && removedId[instruction[1]]) continue;
            output.insert(output.end(), instruction, instruction + count);
        }
        for (const auto& function : functions) {
            EmitInstruction(output, function.begin);
            for (const auto item : function.prologue) EmitInstruction(output, item);
            for (const auto& block : function.blocks) {
                output.insert(output.end(), {(2u << 16u) | spv::OpLabel, block.label});
                for (const auto item : block.items) EmitInstruction(output, item);
            }
            EmitInstruction(output, function.end);
        }
        return output;
    }

    struct FunctionLayout {
        std::uint32_t begin = 0;
        std::uint32_t end = 0;
        std::vector<std::uint32_t> prologue;
        std::vector<Block> blocks;
    };

    struct KeyHash {
        std::size_t operator()(const std::u32string& value) const {
            std::uint64_t mixed = 0x9e3779b97f4a7c15ull ^ value.size();
            for (const char32_t word : value) mixed = (mixed ^ word) * 0x100000001b3ull + (mixed >> 29u);
            return static_cast<std::size_t>(mixed ^ (mixed >> 32u));
        }
    };

    std::span<const std::uint32_t> words;
    std::uint32_t bound = 0;
    std::size_t firstFunction = 0;
    std::uint32_t glsl = 0;
    std::vector<std::size_t> offsets;
    std::vector<std::uint32_t> typeOf;
    std::vector<std::uint8_t> intWidth;
    std::vector<bool> pointerType;
    std::vector<bool> narrowType;
    std::vector<bool> decorated;
    std::vector<std::uint32_t> replacement;
    std::vector<std::uint32_t> canonical;
    std::vector<std::uint32_t> entryOf;
    std::vector<std::uint32_t> definedIn;
    std::vector<bool> dropped;
    std::vector<bool> removedId;
    std::vector<bool> hoistedItem;
    std::vector<Block> blocks;
    std::vector<std::uint32_t> prologue;
    std::vector<FunctionLayout> functions;
    std::vector<std::uint32_t> idom;
    std::vector<std::uint32_t> preorder;
    std::vector<std::uint32_t> subtree;
    std::vector<std::uint32_t> treeOrder;
    std::vector<std::uint32_t> armOf;
    std::vector<std::uint32_t> targets;
    std::vector<Entry> entries;
    std::vector<std::uint32_t> dependencies;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> occurrences;
    std::vector<std::uint32_t> touched;
    std::unordered_map<std::u32string, std::uint32_t, KeyHash> table;
    std::u32string key;
    SpirvHoistStats counts;
};

}

bool SpirvRedundancyEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_SPIRV_CSE");
        return value == nullptr || std::string_view(value) != "0";
    }();
    return enabled;
}

std::size_t SpirvShrinkMinimumWords() {
    static const std::size_t minimum = [] {
        constexpr std::size_t fallback = 100000u;
        const char* value = std::getenv("APS5_SPIRV_SHRINK_WORDS");
        if (value == nullptr || *value == '\0') return fallback;
        char* end = nullptr;
        const auto parsed = std::strtoull(value, &end, 10);
        return *end == '\0' ? static_cast<std::size_t>(parsed) : fallback;
    }();
    return minimum;
}

std::vector<std::uint32_t> EliminateRedundantSpirv(std::span<const std::uint32_t> words, SpirvRedundancyStats* stats) {
    return Pass(words).Run(stats);
}

std::vector<std::uint32_t> HoistSelectionDuplicates(std::span<const std::uint32_t> words, SpirvHoistStats* stats) {
    return HoistPass(words).Run(stats);
}

bool SpirvDeadConstantsEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_SPIRV_DEAD_CONSTANTS");
        return value == nullptr || std::string_view(value) != "0";
    }();
    return enabled;
}

std::vector<std::uint32_t> EliminateDeadConstants(std::span<const std::uint32_t> words, std::size_t* removed) {
    if (removed != nullptr) *removed = 0;
    if (words.size() < 5u || words[0] != spv::MagicNumber) return {words.begin(), words.end()};
    const auto bound = words[3];
    const auto isConstant = [](spv::Op op) {
        return op == spv::OpConstantTrue || op == spv::OpConstantFalse || op == spv::OpConstant || op == spv::OpConstantComposite || op == spv::OpConstantNull;
    };
    const auto annotates = [](spv::Op op) {
        return op == spv::OpName || op == spv::OpMemberName || op == spv::OpDecorate || op == spv::OpMemberDecorate || op == spv::OpDecorateString || op == spv::OpMemberDecorateString || op == spv::OpDecorateId;
    };
    std::vector<std::size_t> starts;
    for (std::size_t cursor = 5; cursor < words.size();) {
        const auto count = words[cursor] >> 16u;
        if (count == 0u || cursor + count > words.size()) return {words.begin(), words.end()};
        starts.push_back(cursor);
        cursor += count;
    }
    std::vector<std::uint32_t> uses(bound, 0u);
    std::vector<bool> constant(bound, false);
    std::vector<bool> dead(bound, false);
    const auto reference = [&](std::uint32_t id, int delta) {
        if (id < bound) uses[id] = static_cast<std::uint32_t>(static_cast<int>(uses[id]) + delta);
    };
    const auto visit = [&](std::size_t start, int delta) {
        const auto count = words[start] >> 16u;
        const auto op = static_cast<spv::Op>(words[start] & 0xffffu);
        if (annotates(op)) {
            if (op == spv::OpDecorateId) for (std::size_t index = 3; index < count; ++index) reference(words[start + index], delta);
            return;
        }
        for (std::size_t index = 1; index < count; ++index) {
            if (isConstant(op) && index == 2u) continue;
            reference(words[start + index], delta);
        }
    };
    for (const auto start : starts) {
        const auto op = static_cast<spv::Op>(words[start] & 0xffffu);
        if (isConstant(op) && (words[start] >> 16u) >= 3u && words[start + 2u] < bound) constant[words[start + 2u]] = true;
        visit(start, 1);
    }
    std::vector<std::size_t> definition(bound, 0u);
    std::vector<std::uint32_t> pending;
    for (const auto start : starts) {
        const auto op = static_cast<spv::Op>(words[start] & 0xffffu);
        if (!isConstant(op) || (words[start] >> 16u) < 3u) continue;
        const auto id = words[start + 2u];
        if (id >= bound) continue;
        definition[id] = start;
        if (uses[id] == 0u) pending.push_back(id);
    }
    std::size_t count = 0;
    while (!pending.empty()) {
        const auto id = pending.back();
        pending.pop_back();
        if (dead[id] || uses[id] != 0u) continue;
        dead[id] = true;
        ++count;
        const auto start = definition[id];
        const auto length = words[start] >> 16u;
        for (std::size_t index = 1; index < length; ++index) {
            if (index == 2u) continue;
            const auto operand = words[start + index];
            if (operand >= bound) continue;
            reference(operand, -1);
            if (uses[operand] == 0u && constant[operand] && !dead[operand]) pending.push_back(operand);
        }
    }
    if (removed != nullptr) *removed = count;
    if (count == 0u) return {words.begin(), words.end()};
    std::vector<std::uint32_t> result(words.begin(), words.begin() + 5);
    result.reserve(words.size());
    for (const auto start : starts) {
        const auto length = words[start] >> 16u;
        const auto op = static_cast<spv::Op>(words[start] & 0xffffu);
        const bool drop = (isConstant(op) && length >= 3u && words[start + 2u] < bound && dead[words[start + 2u]]) || (annotates(op) && length >= 2u && words[start + 1u] < bound && dead[words[start + 1u]]);
        if (!drop) result.insert(result.end(), words.begin() + start, words.begin() + start + length);
    }
    return result;
}

}
