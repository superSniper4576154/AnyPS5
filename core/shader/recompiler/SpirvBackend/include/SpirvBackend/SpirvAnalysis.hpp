#ifndef CORE_SHADER_RECOMPILIER_SPIRVBACKEND_INCLUDE_SPIRVBACKEND_SPIRVANALYSIS_HPP
#define CORE_SHADER_RECOMPILIER_SPIRVBACKEND_INCLUDE_SPIRVBACKEND_SPIRVANALYSIS_HPP

#include "IntermediateRepresentation/IrProgram.hpp"
#include "SplitStateAbi.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ShaderRecompiler {

struct SpirvRequirements {
    bool subgroupBallot = false;
    bool subgroupShuffle = false;
    bool subgroupLocalInvocationId = false;
    bool computeDerivatives = false;
    bool neighbourLaneReads = false;
    bool offsetBarycentricReads = false;
    bool imageGatherExtended = false;
    bool functionLds = false;
    bool ldsLock = false;
    bool ldsBufferInt64Atomics = false;
    std::uint32_t functionLdsDwords = 0;
    std::unordered_map<const IrValue*, std::uint32_t> functionLdsAddresses;
    bool functionScratch = false;
    bool pixelValidMask = false;
    bool bufferInt64Atomics = false;
    bool bufferInt64AtomicsExact = false;
    bool bufferInt64AtomicsSplit = false;
    bool addressInt64Atomics = false;
    bool bufferAtomicLocks = false;
    bool coherentBufferPairs = false;
    bool bufferU64View = false;
    bool imageInt64Atomics = false;
    bool gdsInt64Atomics = false;
    bool imageAtomicLocks = false;
    bool narrowImageAtomicLocks = false;
    bool sharedInt64Atomics = false;
    bool float64 = false;
    bool float64NeedsDevice = false;
    bool float64Interpolation = false;
    bool coherentBuffers = false;
    bool coherentBufferAlias = false;
    bool readOnlyStorage = false;
    std::vector<std::uint32_t> capabilities;
    std::vector<std::string> extensions;
};

struct SpirvInstructionIndex {
    SpirvInstructionIndex() = default;
    explicit SpirvInstructionIndex(const IrProgram& program);
    SpirvInstructionIndex(const IrProgram& program, IrInstructionSequence&& sequence);

    [[nodiscard]] bool Uses(IrOpcode opcode) const {
        return counts[static_cast<std::size_t>(opcode)] != 0u;
    }

    [[nodiscard]] bool UsesAny(std::initializer_list<IrOpcode> wanted) const {
        for (const IrOpcode opcode : wanted) {
            if (Uses(opcode)) return true;
        }
        return false;
    }

    template<typename TVisit>
    void ForEach(std::initializer_list<IrOpcode> wanted, TVisit&& visit) const {
        if (!UsesAny(wanted)) return;
        for (std::size_t index = 0; index < opcodes.size(); ++index) {
            for (const IrOpcode opcode : wanted) {
                if (opcodes[index] != opcode) continue;
                visit(values[index]);
                break;
            }
        }
    }

    template<typename TVisit>
    void ForEachInStorage(const IrProgram& program, std::initializer_list<IrOpcode> wanted, TVisit&& visit) const {
        if (storageOrder) {
            ForEach(wanted, visit);
            return;
        }
        for (const auto& block : program.Blocks()) {
            for (const IrValue* inst : block->Instructions()) {
                for (const IrOpcode opcode : wanted) {
                    if (inst->Opcode() != opcode) continue;
                    visit(inst);
                    break;
                }
            }
        }
    }

    [[nodiscard]] std::span<const IrValue* const> InBlock(std::size_t position, const IrBlock& block, std::vector<const IrValue*>& fallback) const {
        if (position < blockEnds.size()) {
            const std::size_t begin = position == 0u ? 0u : blockEnds[position - 1u];
            const std::size_t end = blockEnds[position];
            if (begin <= end && end <= values.size() && end - begin == block.Instructions().size()) return {values.data() + begin, end - begin};
        }
        fallback.assign(block.Instructions().begin(), block.Instructions().end());
        return fallback;
    }

    std::vector<const IrValue*> values;
    std::vector<IrOpcode> opcodes;
    std::vector<std::size_t> blockEnds;
    std::array<std::uint32_t, static_cast<std::size_t>(IrOpcode::Count)> counts {};
    std::size_t valueIds = 0;
    bool storageOrder = false;
};

[[nodiscard]] bool IsSplittableBufferAtomic64(const IrValue* inst);
[[nodiscard]] SpirvRequirements AnalyzeProgramRequirements(const IrProgram& program);
[[nodiscard]] SpirvRequirements AnalyzeProgramRequirements(const IrProgram& program, const SpirvInstructionIndex& instructions);
[[nodiscard]] bool IsIntegerFloat64Opcode(IrOpcode opcode);
inline constexpr std::uint32_t FunctionLdsDwordLimit = 8192u;
inline constexpr std::uint32_t PixelFunctionStorageDwords = 4096u;
inline constexpr std::uint32_t PixelFunctionLdsDescriptorSet = 2u;
inline constexpr std::uint32_t MeshWindowDescriptorSet = 3u;
inline constexpr std::uint32_t MeshWindowSlots = 256u;
inline constexpr std::uint32_t MeshWindowHeaderDwords = 4u + MeshWindowSlots;
inline constexpr std::uint32_t MeshWindowSlotDwords = 65536u;
inline constexpr std::uint32_t SplitStateDescriptorSet = SplitStateAbi::DescriptorSet;
inline constexpr std::uint32_t SplitStateCapacityDword = SplitStateAbi::CapacityDword;
inline constexpr std::uint32_t SplitStateGroupBaseDword = SplitStateAbi::GroupBaseDword;
inline constexpr std::uint32_t SplitStateGroupCountDword = SplitStateAbi::GroupCountDword;
inline constexpr std::uint32_t SplitStateGroupListDword = SplitStateAbi::GroupListDword;
inline constexpr std::uint32_t SplitStateGroupListOffsetDword = SplitStateAbi::GroupListOffsetDword;
inline constexpr std::uint32_t SplitStateHeaderDwords = SplitStateAbi::HeaderDwords;
[[nodiscard]] std::uint32_t FunctionLdsDwords(const IrProgram& program);
[[nodiscard]] std::unordered_map<const IrValue*, std::uint32_t> FunctionLdsLaneAddresses(const IrProgram& program, std::uint32_t dwords);
[[nodiscard]] std::unordered_set<const IrValue*> WaveUniformValues(const IrProgram& program);
[[nodiscard]] bool IsWaveMaskBranch(BranchCondition condition);

}

#endif
