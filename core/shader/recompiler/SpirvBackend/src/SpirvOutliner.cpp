#define SPV_ENABLE_UTILITY_CODE
#include <spirv/unified1/spirv.hpp>
#undef SPV_ENABLE_UTILITY_CODE
#include "SpirvBackend/SpirvOutliner.hpp"
#include "SpirvInstructionOperands.hpp"
#include <algorithm>
#include <cstdlib>
#include <map>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace ShaderRecompiler {
namespace {

using SpirvInstructions::VisitIdOperands;

constexpr std::uint32_t Absent = 0xffffffffu;
constexpr std::size_t MinimumRegionWords = 150u;
constexpr std::size_t MaximumParameters = 32u;
constexpr std::uint32_t InternalCode = 0x40000000u;
constexpr std::uint32_t ParameterCode = 0x80000000u;
constexpr std::uint32_t HeaderCode = 0xc0000000u;
constexpr std::uint32_t MergeCode = 0xc0000001u;
constexpr std::uint32_t ResultCode = 0xc0000002u;
constexpr std::uint32_t DecorationCode = 0xc0000003u;

bool Outlinable(spv::Op op) {
    switch (op) {
    case spv::OpNop:
    case spv::OpUndef:
    case spv::OpLine:
    case spv::OpNoLine:
    case spv::OpExtInst:
    case spv::OpFunctionCall:
    case spv::OpLoad:
    case spv::OpStore:
    case spv::OpAccessChain:
    case spv::OpInBoundsAccessChain:
    case spv::OpArrayLength:
    case spv::OpSampledImage:
    case spv::OpImage:
    case spv::OpImageSampleExplicitLod:
    case spv::OpImageSampleDrefExplicitLod:
    case spv::OpImageSampleProjExplicitLod:
    case spv::OpImageSampleProjDrefExplicitLod:
    case spv::OpImageFetch:
    case spv::OpImageGather:
    case spv::OpImageDrefGather:
    case spv::OpImageRead:
    case spv::OpImageWrite:
    case spv::OpImageTexelPointer:
    case spv::OpImageQuerySizeLod:
    case spv::OpImageQuerySize:
    case spv::OpImageQueryLevels:
    case spv::OpImageQuerySamples:
    case spv::OpImageSparseSampleExplicitLod:
    case spv::OpImageSparseSampleDrefExplicitLod:
    case spv::OpImageSparseFetch:
    case spv::OpImageSparseGather:
    case spv::OpImageSparseDrefGather:
    case spv::OpImageSparseTexelsResident:
    case spv::OpImageSparseRead:
    case spv::OpConvertFToU:
    case spv::OpConvertFToS:
    case spv::OpConvertSToF:
    case spv::OpConvertUToF:
    case spv::OpUConvert:
    case spv::OpSConvert:
    case spv::OpFConvert:
    case spv::OpQuantizeToF16:
    case spv::OpBitcast:
    case spv::OpSNegate:
    case spv::OpFNegate:
    case spv::OpIAdd:
    case spv::OpFAdd:
    case spv::OpISub:
    case spv::OpFSub:
    case spv::OpIMul:
    case spv::OpFMul:
    case spv::OpUDiv:
    case spv::OpSDiv:
    case spv::OpFDiv:
    case spv::OpUMod:
    case spv::OpSRem:
    case spv::OpSMod:
    case spv::OpFRem:
    case spv::OpFMod:
    case spv::OpVectorTimesScalar:
    case spv::OpDot:
    case spv::OpIAddCarry:
    case spv::OpISubBorrow:
    case spv::OpUMulExtended:
    case spv::OpSMulExtended:
    case spv::OpAny:
    case spv::OpAll:
    case spv::OpIsNan:
    case spv::OpIsInf:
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
    case spv::OpShiftRightLogical:
    case spv::OpShiftRightArithmetic:
    case spv::OpShiftLeftLogical:
    case spv::OpBitwiseOr:
    case spv::OpBitwiseXor:
    case spv::OpBitwiseAnd:
    case spv::OpNot:
    case spv::OpBitFieldInsert:
    case spv::OpBitFieldSExtract:
    case spv::OpBitFieldUExtract:
    case spv::OpBitReverse:
    case spv::OpBitCount:
    case spv::OpCompositeConstruct:
    case spv::OpCompositeExtract:
    case spv::OpCompositeInsert:
    case spv::OpCopyObject:
    case spv::OpVectorShuffle:
    case spv::OpVectorExtractDynamic:
    case spv::OpVectorInsertDynamic:
    case spv::OpAtomicLoad:
    case spv::OpAtomicStore:
    case spv::OpAtomicExchange:
    case spv::OpAtomicCompareExchange:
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
    case spv::OpMemoryBarrier:
    case spv::OpPhi:
    case spv::OpLoopMerge:
    case spv::OpSelectionMerge:
    case spv::OpLabel:
    case spv::OpBranch:
    case spv::OpBranchConditional:
    case spv::OpSwitch:
    case spv::OpUnreachable:
        return true;
    default:
        return false;
    }
}

bool ValueType(spv::Op op) {
    return op == spv::OpTypeBool || op == spv::OpTypeInt || op == spv::OpTypeFloat || op == spv::OpTypeVector || op == spv::OpTypeMatrix;
}

class Outliner {
public:
    explicit Outliner(std::span<const std::uint32_t> words) : words(words) {}

    std::vector<std::uint32_t> Run(SpirvOutlineStats* stats) {
        if (!Scan()) return {words.begin(), words.end()};
        blockOf.assign(bound, Absent);
        defBlock.assign(bound, Absent);
        minUse.assign(bound, Absent);
        maxUse.assign(bound, 0u);
        for (std::size_t index = firstFunction; index < offsets.size();) {
            std::size_t end = index;
            while (end < offsets.size() && OpAt(end) != spv::OpFunctionEnd) ++end;
            if (end == offsets.size()) return {words.begin(), words.end()};
            if (!inlineFunction[At(index)[2]]) Collect(index, end);
            index = end + 1u;
        }
        Select();
        if (selected.empty()) return {words.begin(), words.end()};
        auto output = Emit();
        if (stats != nullptr) {
            stats->functions = groupFunction.size();
            stats->calls = selected.size();
        }
        return output;
    }

private:
    struct Block {
        std::uint32_t label = 0;
        std::size_t first = 0;
        std::size_t last = 0;
    };

    struct Candidate {
        std::size_t function = 0;
        std::size_t header = 0;
        std::size_t terminator = 0;
        std::size_t regionBegin = 0;
        std::size_t regionEnd = 0;
        std::size_t phi = Absent;
        std::uint32_t headerLabel = 0;
        std::uint32_t mergeLabel = 0;
        std::size_t group = 0;
        std::vector<std::uint32_t> parameters;
        std::vector<std::uint32_t> internal;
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

    std::span<const std::uint32_t> Instruction(std::size_t index) const {
        return {At(index), CountAt(index)};
    }

    std::size_t ResultIndex(std::size_t index) const {
        bool hasResult = false;
        bool hasType = false;
        spv::HasResultAndType(OpAt(index), &hasResult, &hasType);
        return hasResult ? (hasType ? 2u : 1u) : 0u;
    }

    std::uint32_t SwitchLiteralWords(std::size_t index) const {
        if (OpAt(index) != spv::OpSwitch || CountAt(index) < 2u) return 1u;
        const auto selector = At(index)[1];
        return selector < bound && typeOf[selector] < bound && intWidth[typeOf[selector]] == 64u ? 2u : 1u;
    }

    template<typename TVisitor>
    void VisitIds(std::size_t index, const TVisitor& visit) const {
        const auto resultIndex = ResultIndex(index);
        VisitIdOperands(Instruction(index), SwitchLiteralWords(index), [&](std::size_t operand) {
            if (operand != resultIndex) visit(operand);
        });
    }

    bool Scan() {
        if (words.size() < 5u || words[0] != spv::MagicNumber || words[3] == 0u || words[3] > 0x00400000u) return false;
        bound = words[3];
        typeOf.assign(bound, 0u);
        typeOpcode.assign(bound, 0u);
        intWidth.assign(bound, 0u);
        moduleId.assign(bound, false);
        inlineFunction.assign(bound, false);
        firstFunction = Absent;
        for (std::size_t cursor = 5u; cursor < words.size();) {
            const auto count = words[cursor] >> 16u;
            if (count == 0u || count > words.size() - cursor) return false;
            const auto op = static_cast<spv::Op>(words[cursor] & 0xffffu);
            const auto* instruction = words.data() + cursor;
            if (op == spv::OpFunction && firstFunction == Absent) firstFunction = offsets.size();
            const auto index = offsets.size();
            offsets.push_back(cursor);
            cursor += count;
            if (op == spv::OpDecorationGroup || op == spv::OpGroupDecorate || op == spv::OpGroupMemberDecorate) return false;
            bool hasResult = false;
            bool hasType = false;
            spv::HasResultAndType(op, &hasResult, &hasType);
            const std::size_t resultIndex = hasResult ? (hasType ? 2u : 1u) : 0u;
            if (resultIndex != 0u) {
                if (count <= resultIndex || instruction[resultIndex] >= bound) return false;
                if (hasType) {
                    if (instruction[1] >= bound) return false;
                    typeOf[instruction[2]] = instruction[1];
                }
            }
            if (op == spv::OpFunction) {
                if (count < 5u) return false;
                moduleId[instruction[2]] = true;
                inlineFunction[instruction[2]] = (instruction[3] & spv::FunctionControlInlineMask) != 0u;
            }
            if (firstFunction != Absent) continue;
            if (resultIndex != 0u) moduleId[instruction[resultIndex]] = true;
            if (op >= spv::OpTypeVoid && op <= spv::OpTypeForwardPointer && count >= 2u) typeOpcode[instruction[1]] = static_cast<std::uint16_t>(op);
            if (op == spv::OpTypeInt && count >= 3u) intWidth[instruction[1]] = static_cast<std::uint8_t>(std::min(instruction[2], 64u));
            if (op == spv::OpTypeVoid) voidType = instruction[1];
            if (op == spv::OpTypeFunction && count >= 3u) signatures.try_emplace(std::vector<std::uint32_t>(instruction + 2, instruction + count), instruction[1]);
            if ((op == spv::OpDecorate || op == spv::OpDecorateId || op == spv::OpDecorateString || op == spv::OpName) && count >= 2u) annotations[instruction[1]].push_back(index);
        }
        return firstFunction != Absent && voidType != 0u;
    }

    void Collect(std::size_t begin, std::size_t end) {
        std::vector<Block> blocks;
        for (std::size_t index = begin + 1u; index < end; ++index) {
            const auto op = OpAt(index);
            if (op == spv::OpLabel) blocks.push_back({At(index)[1], index, index});
            else if (!blocks.empty()) blocks.back().last = index;
        }
        if (blocks.size() < 3u) return;
        const auto blockCount = blocks.size();
        for (std::size_t block = 0; block < blockCount; ++block) blockOf[blocks[block].label] = static_cast<std::uint32_t>(block);
        std::vector<std::vector<std::uint32_t>> successors(blockCount);
        std::vector<std::vector<std::uint32_t>> predecessors(blockCount);
        std::vector<std::pair<std::uint32_t, std::uint32_t>> phiUses;
        bool malformed = false;
        for (std::size_t block = 0; block < blockCount; ++block) {
            for (std::size_t index = blocks[block].first; index <= blocks[block].last; ++index) {
                const auto resultIndex = ResultIndex(index);
                if (resultIndex != 0u) defBlock[At(index)[resultIndex]] = static_cast<std::uint32_t>(block);
            }
        }
        for (std::size_t index = begin + 1u; index < end && OpAt(index) == spv::OpFunctionParameter; ++index) defBlock[At(index)[2]] = Absent - 1u;
        for (std::size_t block = 0; block < blockCount; ++block) {
            for (std::size_t index = blocks[block].first + 1u; index <= blocks[block].last; ++index) {
                const auto op = OpAt(index);
                const auto* instruction = At(index);
                const auto count = CountAt(index);
                const auto record = [&](std::uint32_t id) {
                    if (id >= bound) return;
                    minUse[id] = std::min<std::uint32_t>(minUse[id], static_cast<std::uint32_t>(block));
                    maxUse[id] = std::max<std::uint32_t>(maxUse[id], static_cast<std::uint32_t>(block));
                };
                const auto target = [&](std::uint32_t label) {
                    if (label >= bound || blockOf[label] == Absent) {
                        malformed = true;
                        return;
                    }
                    successors[block].push_back(blockOf[label]);
                    predecessors[blockOf[label]].push_back(static_cast<std::uint32_t>(block));
                };
                switch (op) {
                case spv::OpPhi:
                    for (std::size_t operand = 3u; operand + 1u < count; operand += 2u) phiUses.emplace_back(instruction[operand], static_cast<std::uint32_t>(block));
                    break;
                case spv::OpBranch:
                    if (count >= 2u) target(instruction[1]);
                    break;
                case spv::OpBranchConditional:
                    if (count >= 4u) {
                        record(instruction[1]);
                        target(instruction[2]);
                        target(instruction[3]);
                    }
                    break;
                case spv::OpSwitch: {
                    if (count < 3u) break;
                    record(instruction[1]);
                    target(instruction[2]);
                    const auto literal = SwitchLiteralWords(index);
                    for (std::size_t operand = 3u + literal; operand < count; operand += literal + 1u) target(instruction[operand]);
                    break;
                }
                case spv::OpSelectionMerge:
                case spv::OpLoopMerge:
                    break;
                default:
                    VisitIds(index, [&](std::size_t operand) { record(instruction[operand]); });
                    break;
                }
            }
        }
        std::sort(phiUses.begin(), phiUses.end());
        if (!malformed) {
            for (std::size_t header = 0; header + 2u < blockCount; ++header) Consider(begin, blocks, successors, predecessors, phiUses, header);
        }
        for (std::size_t block = 0; block < blockCount; ++block) {
            for (std::size_t index = blocks[block].first; index <= blocks[block].last; ++index) {
                const auto resultIndex = ResultIndex(index);
                if (resultIndex != 0u) defBlock[At(index)[resultIndex]] = Absent;
                VisitIds(index, [&](std::size_t operand) {
                    const auto id = At(index)[operand];
                    if (id < bound) {
                        minUse[id] = Absent;
                        maxUse[id] = 0u;
                    }
                });
            }
            blockOf[blocks[block].label] = Absent;
        }
        for (std::size_t index = begin + 1u; index < end && OpAt(index) == spv::OpFunctionParameter; ++index) defBlock[At(index)[2]] = Absent;
    }

    void Consider(std::size_t function, const std::vector<Block>& blocks, const std::vector<std::vector<std::uint32_t>>& successors, const std::vector<std::vector<std::uint32_t>>& predecessors, const std::vector<std::pair<std::uint32_t, std::uint32_t>>& phiUses, std::size_t header) {
        const auto& head = blocks[header];
        if (head.last < head.first + 2u) return;
        const auto terminatorOp = OpAt(head.last);
        if (OpAt(head.last - 1u) != spv::OpSelectionMerge || (terminatorOp != spv::OpSwitch && terminatorOp != spv::OpBranchConditional)) return;
        const auto mergeLabel = At(head.last - 1u)[1];
        if (mergeLabel >= bound || blockOf[mergeLabel] == Absent) return;
        const std::size_t merge = blockOf[mergeLabel];
        if (merge <= header + 1u) return;
        const auto inside = [&](std::uint32_t block) { return block > header && block < merge; };
        for (const auto successor : successors[header]) {
            if (!inside(successor) && successor != merge) return;
        }
        for (std::size_t block = header + 1u; block < merge; ++block) {
            for (const auto successor : successors[block]) {
                if (!inside(successor) && successor != merge) return;
            }
            for (const auto predecessor : predecessors[block]) {
                if (!inside(predecessor) && predecessor != header) return;
            }
        }
        for (const auto predecessor : predecessors[merge]) {
            if (!inside(predecessor) && predecessor != header) return;
        }
        const auto regionBegin = blocks[header + 1u].first;
        const auto regionEnd = blocks[merge].first;
        std::size_t phi = Absent;
        for (std::size_t index = blocks[merge].first + 1u; index <= blocks[merge].last && OpAt(index) == spv::OpPhi; ++index) {
            if (phi != Absent) return;
            phi = index;
        }
        std::size_t size = CountAt(head.last - 1u) + CountAt(head.last) + (phi != Absent ? CountAt(phi) : 0u);
        for (std::size_t index = regionBegin; index < regionEnd; ++index) {
            if (!Outlinable(OpAt(index))) return;
            if (OpAt(index) == spv::OpFunctionCall && (CountAt(index) < 4u || At(index)[3] >= bound || inlineFunction[At(index)[3]])) return;
            size += CountAt(index);
        }
        if (size < MinimumRegionWords) return;
        const auto phiResult = phi != Absent ? At(phi)[2] : 0u;
        if (phi != Absent && annotations.contains(phiResult)) return;
        const auto firstBlock = static_cast<std::uint32_t>(header + 1u);
        const auto lastBlock = static_cast<std::uint32_t>(merge);
        for (std::size_t index = regionBegin; index < regionEnd; ++index) {
            const auto resultIndex = ResultIndex(index);
            if (resultIndex == 0u) continue;
            const auto id = At(index)[resultIndex];
            if (minUse[id] != Absent && (minUse[id] < firstBlock || maxUse[id] >= lastBlock)) return;
            for (auto use = std::lower_bound(phiUses.begin(), phiUses.end(), std::pair<std::uint32_t, std::uint32_t>{id, 0u}); use != phiUses.end() && use->first == id; ++use) {
                if (use->second < firstBlock || use->second > lastBlock) return;
            }
        }
        Candidate candidate;
        candidate.function = function;
        candidate.header = head.last - 1u;
        candidate.terminator = head.last;
        candidate.regionBegin = regionBegin;
        candidate.regionEnd = regionEnd;
        candidate.phi = phi;
        candidate.headerLabel = head.label;
        candidate.mergeLabel = mergeLabel;
        std::unordered_map<std::uint32_t, std::uint32_t> internal;
        std::unordered_map<std::uint32_t, std::uint32_t> parameters;
        std::u32string key;
        bool rejected = false;
        const auto encodeInstruction = [&](std::size_t index) {
            const auto* instruction = At(index);
            const auto count = CountAt(index);
            const auto resultIndex = ResultIndex(index);
            const auto start = key.size();
            key.append(instruction, instruction + count);
            const auto encode = [&](std::size_t operand) {
                const auto id = instruction[operand];
                std::uint32_t code = id;
                if (id == phiResult && phiResult != 0u) {
                    code = ResultCode;
                } else if (id == candidate.headerLabel) {
                    code = HeaderCode;
                } else if (id == mergeLabel) {
                    code = MergeCode;
                } else if (id < bound && defBlock[id] != Absent && defBlock[id] != Absent - 1u && defBlock[id] > header && defBlock[id] < merge) {
                    const auto [found, inserted] = internal.try_emplace(id, static_cast<std::uint32_t>(internal.size()));
                    if (inserted) candidate.internal.push_back(id);
                    code = InternalCode | found->second;
                } else if (id < bound && moduleId[id]) {
                    code = id;
                } else {
                    const auto type = id < bound ? typeOf[id] : 0u;
                    if (type == 0u || !ValueType(static_cast<spv::Op>(typeOpcode[type]))) {
                        rejected = true;
                        return;
                    }
                    const auto [found, inserted] = parameters.try_emplace(id, static_cast<std::uint32_t>(parameters.size()));
                    if (inserted) candidate.parameters.push_back(id);
                    code = ParameterCode | found->second;
                }
                key[start + operand] = code;
            };
            if (resultIndex != 0u) encode(resultIndex);
            VisitIds(index, encode);
        };
        encodeInstruction(head.last - 1u);
        encodeInstruction(head.last);
        for (std::size_t index = regionBegin; index < regionEnd && !rejected; ++index) encodeInstruction(index);
        if (phi != Absent) encodeInstruction(phi);
        if (rejected || candidate.parameters.size() > MaximumParameters) return;
        key.push_back(ParameterCode);
        for (const auto parameter : candidate.parameters) key.push_back(static_cast<char32_t>(typeOf[parameter]));
        for (std::size_t ordinal = 0; ordinal < candidate.internal.size(); ++ordinal) {
            const auto found = annotations.find(candidate.internal[ordinal]);
            if (found == annotations.end()) continue;
            for (const auto annotation : found->second) {
                if (OpAt(annotation) == spv::OpName) continue;
                key.push_back(DecorationCode);
                key.push_back(static_cast<char32_t>(ordinal));
                key.push_back(static_cast<char32_t>(words[offsets[annotation]]));
                key.append(At(annotation) + 2, At(annotation) + CountAt(annotation));
            }
        }
        const auto [group, inserted] = groups.try_emplace(std::move(key), groupSizes.size());
        if (inserted) groupSizes.push_back(0u);
        ++groupSizes[group->second];
        candidate.group = group->second;
        candidates.push_back(std::move(candidate));
    }

    void Select() {
        std::vector<bool> banned(groupSizes.size(), false);
        for (std::size_t attempt = 0; attempt < 4u; ++attempt) {
            selected.clear();
            std::vector<std::size_t> chosen(groupSizes.size(), 0u);
            std::size_t function = Absent;
            std::size_t coveredEnd = 0;
            for (std::size_t index = 0; index < candidates.size(); ++index) {
                const auto& candidate = candidates[index];
                if (candidate.function != function) {
                    function = candidate.function;
                    coveredEnd = 0;
                }
                if (candidate.header < coveredEnd || banned[candidate.group] || groupSizes[candidate.group] < 2u) continue;
                selected.push_back(index);
                ++chosen[candidate.group];
                coveredEnd = candidate.regionEnd;
            }
            bool changed = false;
            for (const auto index : selected) {
                const auto group = candidates[index].group;
                if (chosen[group] < 2u && !banned[group]) {
                    banned[group] = true;
                    changed = true;
                }
            }
            if (!changed) break;
            if (attempt == 3u) {
                std::erase_if(selected, [&](std::size_t index) { return banned[candidates[index].group]; });
            }
        }
        for (const auto index : selected) groupFunction.try_emplace(candidates[index].group, 0u);
    }

    std::vector<std::uint32_t> Emit() {
        std::vector<std::uint32_t> skip(offsets.size(), 0u);
        std::unordered_map<std::size_t, std::size_t> calls;
        std::vector<bool> removedId(bound, false);
        std::map<std::size_t, std::size_t> templates;
        for (const auto index : selected) {
            const auto& candidate = candidates[index];
            templates.try_emplace(candidate.group, index);
            skip[candidate.header] = 1u;
            for (std::size_t instruction = candidate.regionBegin; instruction < candidate.regionEnd; ++instruction) skip[instruction] = 1u;
            if (candidate.phi != Absent) skip[candidate.phi] = 1u;
            calls.emplace(candidate.terminator, index);
            if (templates.at(candidate.group) != index) {
                for (const auto id : candidate.internal) removedId[id] = true;
            }
        }
        auto next = bound;
        std::vector<std::uint32_t> newTypes;
        struct Built {
            std::uint32_t function = 0;
            std::uint32_t result = 0;
            std::vector<std::uint32_t> words;
        };
        std::map<std::size_t, Built> built;
        for (const auto& [group, index] : templates) {
            const auto& candidate = candidates[index];
            Built function;
            function.result = candidate.phi != Absent ? At(candidate.phi)[1] : voidType;
            std::vector<std::uint32_t> signature{function.result};
            for (const auto parameter : candidate.parameters) signature.push_back(typeOf[parameter]);
            auto type = signatures.find(signature);
            if (type == signatures.end()) {
                type = signatures.emplace(signature, next++).first;
                newTypes.push_back((static_cast<std::uint32_t>(signature.size() + 2u) << 16u) | spv::OpTypeFunction);
                newTypes.push_back(type->second);
                newTypes.insert(newTypes.end(), signature.begin(), signature.end());
            }
            function.function = next++;
            std::unordered_map<std::uint32_t, std::uint32_t> rename;
            auto& out = function.words;
            out.insert(out.end(), {(5u << 16u) | spv::OpFunction, function.result, function.function, static_cast<std::uint32_t>(spv::FunctionControlDontInlineMask), type->second});
            for (const auto parameter : candidate.parameters) {
                const auto id = next++;
                rename.emplace(parameter, id);
                out.insert(out.end(), {(3u << 16u) | spv::OpFunctionParameter, typeOf[parameter], id});
            }
            const auto entry = next++;
            const auto exit = next++;
            rename.emplace(candidate.headerLabel, entry);
            rename.emplace(candidate.mergeLabel, exit);
            std::uint32_t phiResult = 0u;
            if (candidate.phi != Absent) {
                phiResult = next++;
                rename.emplace(At(candidate.phi)[2], phiResult);
            }
            const auto copy = [&](std::size_t index) {
                const auto start = out.size();
                out.insert(out.end(), At(index), At(index) + CountAt(index));
                const auto resultIndex = ResultIndex(index);
                const auto apply = [&](std::size_t operand) {
                    const auto found = rename.find(out[start + operand]);
                    if (found != rename.end()) out[start + operand] = found->second;
                };
                if (resultIndex != 0u) apply(resultIndex);
                VisitIds(index, apply);
            };
            out.insert(out.end(), {(2u << 16u) | spv::OpLabel, entry});
            copy(candidate.header);
            copy(candidate.terminator);
            for (std::size_t index = candidate.regionBegin; index < candidate.regionEnd; ++index) copy(index);
            out.insert(out.end(), {(2u << 16u) | spv::OpLabel, exit});
            if (candidate.phi != Absent) {
                copy(candidate.phi);
                out.insert(out.end(), {(2u << 16u) | spv::OpReturnValue, phiResult});
            } else {
                out.push_back((1u << 16u) | spv::OpReturn);
            }
            out.push_back((1u << 16u) | spv::OpFunctionEnd);
            built.emplace(group, std::move(function));
        }
        std::vector<std::uint32_t> output(words.begin(), words.begin() + 5);
        output.reserve(words.size());
        for (std::size_t index = 0; index < offsets.size(); ++index) {
            if (index == firstFunction) output.insert(output.end(), newTypes.begin(), newTypes.end());
            if (skip[index] != 0u) continue;
            const auto op = OpAt(index);
            const auto* instruction = At(index);
            const auto count = CountAt(index);
            if (index < firstFunction && (op == spv::OpDecorate || op == spv::OpDecorateId || op == spv::OpDecorateString || op == spv::OpName) && count >= 2u && instruction[1] < bound && removedId[instruction[1]]) continue;
            if (const auto call = calls.find(index); call != calls.end()) {
                const auto& candidate = candidates[call->second];
                const auto& function = built.at(candidate.group);
                const auto result = candidate.phi != Absent ? At(candidate.phi)[2] : next++;
                output.push_back((static_cast<std::uint32_t>(candidate.parameters.size() + 4u) << 16u) | spv::OpFunctionCall);
                output.insert(output.end(), {function.result, result, function.function});
                output.insert(output.end(), candidate.parameters.begin(), candidate.parameters.end());
                output.insert(output.end(), {(2u << 16u) | spv::OpBranch, candidate.mergeLabel});
                continue;
            }
            output.insert(output.end(), instruction, instruction + count);
        }
        for (const auto& [group, function] : built) output.insert(output.end(), function.words.begin(), function.words.end());
        output[3] = next;
        return output;
    }

    std::span<const std::uint32_t> words;
    std::uint32_t bound = 0;
    std::size_t firstFunction = 0;
    std::uint32_t voidType = 0;
    std::vector<std::size_t> offsets;
    std::vector<std::uint32_t> typeOf;
    std::vector<std::uint16_t> typeOpcode;
    std::vector<std::uint8_t> intWidth;
    std::vector<bool> moduleId;
    std::vector<bool> inlineFunction;
    std::map<std::vector<std::uint32_t>, std::uint32_t> signatures;
    std::unordered_map<std::uint32_t, std::vector<std::size_t>> annotations;
    std::vector<std::uint32_t> blockOf;
    std::vector<std::uint32_t> defBlock;
    std::vector<std::uint32_t> minUse;
    std::vector<std::uint32_t> maxUse;
    std::vector<Candidate> candidates;
    std::unordered_map<std::u32string, std::size_t> groups;
    std::vector<std::size_t> groupSizes;
    std::vector<std::size_t> selected;
    std::unordered_map<std::size_t, std::size_t> groupFunction;
};

}

bool SpirvOutliningEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_SPIRV_OUTLINE");
        return value == nullptr || std::string_view(value) != "0";
    }();
    return enabled;
}

std::vector<std::uint32_t> OutlineRepeatedSpirvRegions(std::span<const std::uint32_t> words, SpirvOutlineStats* stats) {
    return Outliner(words).Run(stats);
}

}
