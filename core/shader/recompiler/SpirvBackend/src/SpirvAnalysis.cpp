#include "SpirvBackend/SpirvAnalysis.hpp"
#include "RdnaDecoder/RdnaInstruction.hpp"
#include <algorithm>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ShaderRecompiler {

namespace {

struct OpcodeAccess {
    AddressAccess address = AddressAccess::None;
    BufferAccess buffer = BufferAccess::None;
    ImageAccess image = ImageAccess::None;
    SharedAccess shared = SharedAccess::None;
    bool imageAtomic64 = false;
    bool float64 = false;
};

const OpcodeAccess& OpcodeAccessOf(IrOpcode opcode) {
    static const auto table = [] {
        std::array<OpcodeAccess, static_cast<std::size_t>(IrOpcode::Count)> built {};
        for (std::size_t index = 0; index < built.size(); ++index) {
            const auto candidate = static_cast<IrOpcode>(index);
            built[index] = {AddressOpcodeInfoOf(candidate).access, BufferAccessOf(candidate), ImageOpcodeInfoOf(candidate).access, SharedAccessOf(candidate), IsImageAtomic64Opcode(candidate), IsFloat64Opcode(candidate)};
        }
        return built;
    }();
    return table[static_cast<std::size_t>(opcode)];
}

bool ReadsNeighbourLanes(const IrProgram& program, IrOpcode opcode, const IrValue& inst) {
    switch (opcode) {
    case IrOpcode::ImageQueryLod:
    case IrOpcode::DppMoveU32:
    case IrOpcode::DppUpdateU32:
    case IrOpcode::SwizzleU32:
    case IrOpcode::BpermuteU32:
    case IrOpcode::PermuteU32:
    case IrOpcode::HalfSwapU32:
    case IrOpcode::Permlane16U32:
    case IrOpcode::ReadLane:
    case IrOpcode::ReadFirstLane:
    case IrOpcode::Ballot:
    case IrOpcode::WqmU64:
        return true;
    case IrOpcode::ImageSampleImplicitLod:
    case IrOpcode::ImageSampleRaw: {
        const auto flags = program.Resources().memoryInfo.at(inst.Flags<MemoryFlags>().index).imageSampleFlags;
        return (flags & (RdnaImageSampleFlagDerivative | RdnaImageSampleFlagLod | RdnaImageSampleFlagLevelZero)) == 0u;
    }
    default:
        return false;
    }
}

bool ReadsOffsetBarycentric(const IrValue& inst) {
    if (inst.Opcode() != IrOpcode::GetBuiltin) return false;
    const auto* kind = inst.Argument(0)->Resolve();
    if (kind == nullptr || !kind->HasImmediate()) return false;
    const auto input = static_cast<StageInputKind>(kind->ImmediateU32());
    return BarycentricInputOf(input) != input;
}

bool UniformSource(const IrValue& value) {
    switch (value.Opcode()) {
    case IrOpcode::Ballot:
    case IrOpcode::ReadFirstLane:
    case IrOpcode::ReadLane:
    case IrOpcode::GetUserData:
    case IrOpcode::GetShaderBase:
    case IrOpcode::ReadConst:
    case IrOpcode::ReadConstBuffer:
    case IrOpcode::MeshDrawParameter:
    case IrOpcode::MeshArgument:
    case IrOpcode::GetSrtResource:
    case IrOpcode::GetBufferResource:
    case IrOpcode::GetAddressResource:
    case IrOpcode::GetScratchResource:
    case IrOpcode::GetImageResource:
    case IrOpcode::GetSamplerResource:
        return true;
    default:
        return false;
    }
}

bool LaneSource(const IrProgram& program, const IrValue& value) {
    switch (value.Opcode()) {
    case IrOpcode::LaneId:
    case IrOpcode::GetAttribute:
    case IrOpcode::GetInterpolationParameter:
    case IrOpcode::GetInterpolationParameterF16:
    case IrOpcode::GetTessellationAttribute:
    case IrOpcode::DppMoveU32:
    case IrOpcode::DppUpdateU32:
    case IrOpcode::Permlane16U32:
    case IrOpcode::PermuteU32:
    case IrOpcode::BpermuteU32:
    case IrOpcode::HalfSwapU32:
    case IrOpcode::SwizzleU32:
    case IrOpcode::WriteLane:
    case IrOpcode::DataAppend:
    case IrOpcode::DataConsume:
    case IrOpcode::LoadVectorWindow:
    case IrOpcode::LoadSplitState:
    case IrOpcode::DataOrderedCount:
    case IrOpcode::DataOrderedSwap:
        return true;
    case IrOpcode::GetBuiltin: {
        const auto* kind = value.Argument(0)->Resolve();
        return kind == nullptr || !kind->HasImmediate() || static_cast<StageInputKind>(kind->ImmediateU32()) != StageInputKind::WorkgroupId;
    }
    default:
        break;
    }
    const auto address = AddressOpcodeInfoOf(value.Opcode()).access;
    if (address == AddressAccess::Read) {
        const auto index = value.Flags<MemoryFlags>().index;
        const auto& memory = program.Resources().memoryInfo;
        if (index < memory.size() && memory[index].kind == ResourceKind::ScalarAddress) return false;
    }
    return address != AddressAccess::None || BufferAccessOf(value.Opcode()) != BufferAccess::None || SharedAccessOf(value.Opcode()) != SharedAccess::None || ImageOpcodeInfoOf(value.Opcode()).access != ImageAccess::None;
}

}

namespace {

class AddressBound {
public:
    std::optional<std::uint64_t> Of(const IrValue* value) {
        if (value == nullptr) return std::nullopt;
        value = value->Resolve();
        if (value == nullptr) return std::nullopt;
        if (value->HasImmediate()) return static_cast<std::uint64_t>(value->ImmediateU32());
        if (const auto known = bounds.find(value); known != bounds.end()) return known->second;
        if (!visiting.insert(value).second || visiting.size() > MaxDepth) return std::nullopt;
        const auto result = compute(*value);
        visiting.erase(value);
        bounds.emplace(value, result);
        return result;
    }

    std::optional<std::uint64_t> OfWhere(const IrValue* value, const IrValue* condition) {
        if (condition != nullptr) condition = condition->Resolve();
        if (condition != assumed) {
            bounds.clear();
            assumed = condition;
        }
        return Of(value);
    }

private:
    static constexpr std::size_t MaxDepth = 256;
    static constexpr std::uint64_t Max32 = 0xffffffffull;

    static std::optional<std::uint64_t> fits(std::uint64_t value) {
        return value <= Max32 ? std::optional<std::uint64_t>(value) : std::nullopt;
    }
    static std::uint64_t ones(std::uint64_t value) {
        std::uint64_t mask = 0;
        while (mask < value) mask = (mask << 1u) | 1u;
        return mask;
    }

    std::optional<std::uint64_t> compute(const IrValue& value) {
        const auto argument = [&](std::size_t index) { return index < value.ArgumentCount() ? Of(value.Argument(index)) : std::nullopt; };
        switch (value.Opcode()) {
        case IrOpcode::LaneId:
            return 63u;
        case IrOpcode::BitCount32:
            return 32u;
        case IrOpcode::IAdd32: {
            const auto a = argument(0), b = argument(1);
            if (!a || !b) return std::nullopt;
            return fits(*a + *b);
        }
        case IrOpcode::IMul32: {
            const auto a = argument(0), b = argument(1);
            if (!a || !b || (*b != 0 && *a > Max32 / *b)) return std::nullopt;
            return *a * *b;
        }
        case IrOpcode::ShiftLeftLogical32:
        case IrOpcode::IShiftLeft32: {
            const auto a = argument(0), b = argument(1);
            if (!a || !b || *b >= 32u) return std::nullopt;
            return fits(*a << *b);
        }
        case IrOpcode::ShiftRightLogical32:
        case IrOpcode::IShiftRightLogical32:
            return argument(0);
        case IrOpcode::BitwiseAnd32:
        case IrOpcode::IAnd32: {
            const auto a = argument(0), b = argument(1);
            if (a && b) return std::min(*a, *b);
            return a ? a : b;
        }
        case IrOpcode::BitwiseOr32:
        case IrOpcode::IOr32:
        case IrOpcode::BitwiseXor32:
        case IrOpcode::IXor32: {
            const auto a = argument(0), b = argument(1);
            if (!a || !b) return std::nullopt;
            return ones(std::max(*a, *b));
        }
        case IrOpcode::UMin32: {
            const auto a = argument(0), b = argument(1);
            if (a && b) return std::min(*a, *b);
            return a ? a : b;
        }
        case IrOpcode::UMax32: {
            const auto a = argument(0), b = argument(1);
            if (!a || !b) return std::nullopt;
            return std::max(*a, *b);
        }
        case IrOpcode::SelectU32:
            return merged(value);
        case IrOpcode::BitFieldUExtract: {
            const auto width = argument(2);
            if (width && *width < 32u) return (1ull << *width) - 1u;
            return argument(0);
        }
        case IrOpcode::Phi:
            return merged(value);
        default:
            return std::nullopt;
        }
    }

    static bool same(const IrValue* a, const IrValue* b, std::uint32_t depth = 0) {
        if (a != nullptr) a = a->Resolve();
        if (b != nullptr) b = b->Resolve();
        if (a == nullptr || b == nullptr) return false;
        if (depth == 0u && (a->HasImmediate() || b->HasImmediate())) return false;
        if (a == b) return true;
        if (a->HasImmediate() || b->HasImmediate()) return a->HasImmediate() && b->HasImmediate() && a->Type() == b->Type() && a->ImmediateU32() == b->ImmediateU32();
        if (depth > 8u || a->Opcode() != b->Opcode() || a->ArgumentCount() != b->ArgumentCount()) return false;
        switch (a->Opcode()) {
        case IrOpcode::LogicalAnd:
        case IrOpcode::LogicalOr:
        case IrOpcode::LogicalNot:
        case IrOpcode::IEqual32:
        case IrOpcode::INotEqual32:
        case IrOpcode::BitwiseAnd32:
        case IrOpcode::ShiftRightLogical32:
            break;
        default:
            return false;
        }
        for (std::size_t index = 0; index < a->ArgumentCount(); ++index) {
            if (!same(a->Argument(index), b->Argument(index), depth + 1u)) return false;
        }
        return true;
    }

    std::optional<std::uint64_t> merged(const IrValue& root) {
        std::vector<const IrValue*> members{&root};
        std::vector<const IrValue*> leaves;
        bool bounded = true;
        for (std::size_t next = 0; next < members.size() && bounded; ++next) {
            const auto& member = *members[next];
            const bool select = member.Opcode() == IrOpcode::SelectU32;
            const std::size_t end = select && assumed != nullptr && member.ArgumentCount() == 3u && same(member.Argument(0), assumed) ? 2u : member.ArgumentCount();
            for (std::size_t index = select ? 1u : 0u; index < end; ++index) {
                const IrValue* incoming = member.Argument(index);
                if (incoming != nullptr) incoming = incoming->Resolve();
                if (incoming == nullptr) {
                    bounded = false;
                    break;
                }
                if (incoming->HasImmediate() || (incoming->Opcode() != IrOpcode::Phi && incoming->Opcode() != IrOpcode::SelectU32)) {
                    leaves.push_back(incoming);
                    continue;
                }
                if (std::find(members.begin(), members.end(), incoming) != members.end()) continue;
                if (!visiting.insert(incoming).second || members.size() >= MaxDepth) {
                    bounded = false;
                    break;
                }
                members.push_back(incoming);
            }
        }
        std::uint64_t result = 0;
        for (std::size_t index = 0; index < leaves.size() && bounded; ++index) {
            const auto leaf = Of(leaves[index]);
            if (!leaf) bounded = false;
            else result = std::max(result, *leaf);
        }
        for (std::size_t index = 1; index < members.size(); ++index) visiting.erase(members[index]);
        return bounded ? std::optional<std::uint64_t>(result) : std::nullopt;
    }

    std::unordered_map<const IrValue*, std::optional<std::uint64_t>> bounds;
    std::unordered_set<const IrValue*> visiting;
    const IrValue* assumed = nullptr;
};

std::uint32_t SharedAccessDwords(IrOpcode opcode) {
    switch (opcode) {
    case IrOpcode::LoadSharedU8:
    case IrOpcode::LoadSharedU16:
    case IrOpcode::LoadSharedU32:
    case IrOpcode::WriteSharedU8:
    case IrOpcode::WriteSharedU16:
    case IrOpcode::WriteSharedU32:
    case IrOpcode::SharedAtomicFMin32:
    case IrOpcode::SharedAtomicFMax32:
    case IrOpcode::SharedAtomicSwap32:
    case IrOpcode::SharedAtomicIAdd32:
    case IrOpcode::SharedAtomicISub32:
    case IrOpcode::SharedAtomicInc32:
    case IrOpcode::SharedAtomicDec32:
    case IrOpcode::SharedAtomicSMin32:
    case IrOpcode::SharedAtomicUMin32:
    case IrOpcode::SharedAtomicSMax32:
    case IrOpcode::SharedAtomicUMax32:
    case IrOpcode::SharedAtomicAnd32:
    case IrOpcode::SharedAtomicOr32:
    case IrOpcode::SharedAtomicXor32:
    case IrOpcode::SharedAtomicRsub32:
    case IrOpcode::SharedAtomicFAdd32:
    case IrOpcode::SharedAtomicCmpst32:
    case IrOpcode::SharedAtomicCmpstF32:
    case IrOpcode::SharedAtomicMskor32:
    case IrOpcode::SharedAtomicWrap32:
        return 1u;
    case IrOpcode::LoadSharedU32x2:
    case IrOpcode::WriteSharedU32x2:
        return 2u;
    case IrOpcode::LoadSharedU32x3:
    case IrOpcode::WriteSharedU32x3:
        return 3u;
    case IrOpcode::LoadSharedU32x4:
    case IrOpcode::WriteSharedU32x4:
        return 4u;
    default:
        return 0u;
    }
}

class FunctionLdsExtent {
public:
    explicit FunctionLdsExtent(const IrProgram& program) : program(program) {}

    [[nodiscard]] bool Add(const IrValue* inst, IrOpcode opcode) {
        const auto access = SharedAccessOf(opcode);
        if (access == SharedAccess::None) return true;
        const auto index = inst->Flags<MemoryFlags>().index;
        if (index >= program.Resources().memoryInfo.size()) return false;
        const auto& memory = program.Resources().memoryInfo[index];
        if (memory.kind != ResourceKind::Lds) return true;
        if (access == SharedAccess::Append || access == SharedAccess::Consume) {
            needed = std::max<std::uint64_t>(needed, (std::uint64_t{memory.offset} >> 2u) + 1u);
            return needed < FunctionLdsDwordLimit;
        }
        const auto dwords = SharedAccessDwords(opcode);
        if (dwords == 0u || inst->ArgumentCount() == 0) return false;
        const auto address = bound.OfWhere(inst->Argument(0), inst->Argument(inst->ArgumentCount() - 1u));
        if (!address || *address + memory.offset > 0xffffffffull) return false;
        needed = std::max(needed, ((*address + memory.offset) >> 2u) + dwords);
        return needed < FunctionLdsDwordLimit;
    }

    [[nodiscard]] std::uint32_t Dwords() const {
        return static_cast<std::uint32_t>(std::min<std::uint64_t>(std::max<std::uint64_t>((needed + 63u) & ~63ull, 64u), FunctionLdsDwordLimit));
    }

private:
    const IrProgram& program;
    AddressBound bound;
    std::uint64_t needed = 0;
};

std::uint32_t FunctionLdsDwords(const IrProgram& program, const SpirvInstructionIndex& instructions) {
    FunctionLdsExtent extent(program);
    for (std::size_t position = 0; position < instructions.values.size(); ++position) {
        if (!extent.Add(instructions.values[position], instructions.opcodes[position])) return FunctionLdsDwordLimit;
    }
    return extent.Dwords();
}

}

std::uint32_t FunctionLdsDwords(const IrProgram& program) {
    FunctionLdsExtent extent(program);
    for (const IrBlock* block : program.BlockOrder()) {
        for (const IrValue* inst : block->Instructions()) {
            if (!extent.Add(inst, inst->Opcode())) return FunctionLdsDwordLimit;
        }
    }
    return extent.Dwords();
}

namespace {

struct LaneAffine {
    std::uint64_t stride = 0;
    std::uint64_t constant = 0;
};

std::optional<LaneAffine> LaneAffineOf(const IrValue* value, std::uint32_t depth = 0) {
    if (value == nullptr || depth > 64u) return std::nullopt;
    value = value->Resolve();
    if (value == nullptr) return std::nullopt;
    if (value->HasImmediate()) return LaneAffine{0u, value->ImmediateU32()};
    const auto argument = [&](std::size_t index) { return index < value->ArgumentCount() ? LaneAffineOf(value->Argument(index), depth + 1u) : std::nullopt; };
    switch (value->Opcode()) {
    case IrOpcode::LaneId:
        return LaneAffine{1u, 0u};
    case IrOpcode::IAdd32: {
        const auto a = argument(0), b = argument(1);
        if (!a || !b) return std::nullopt;
        return LaneAffine{a->stride + b->stride, a->constant + b->constant};
    }
    case IrOpcode::IMul32: {
        const auto a = argument(0), b = argument(1);
        if (!a || !b) return std::nullopt;
        if (a->stride == 0u) return LaneAffine{b->stride * a->constant, b->constant * a->constant};
        if (b->stride == 0u) return LaneAffine{a->stride * b->constant, a->constant * b->constant};
        return std::nullopt;
    }
    case IrOpcode::ShiftLeftLogical32:
    case IrOpcode::IShiftLeft32: {
        const auto a = argument(0), b = argument(1);
        if (!a || !b || b->stride != 0u || b->constant >= 32u) return std::nullopt;
        return LaneAffine{a->stride << b->constant, a->constant << b->constant};
    }
    default:
        return std::nullopt;
    }
}

class FunctionLdsLanes {
public:
    explicit FunctionLdsLanes(const IrProgram& program) : program(program) {}

    [[nodiscard]] bool Add(const IrValue* inst, IrOpcode opcode) {
        if (SharedAccessOf(opcode) == SharedAccess::None) return true;
        const auto& memory = program.Resources().memoryInfo[inst->Flags<MemoryFlags>().index];
        if (memory.kind != ResourceKind::Lds) return true;
        const auto affine = LaneAffineOf(inst->Argument(0));
        if (!affine || affine->stride % 4u != 0u || (stride && *stride != affine->stride)) return false;
        stride = affine->stride;
        if (affine->constant + memory.offset > 0xffffffffull) return false;
        addresses.emplace(inst, static_cast<std::uint32_t>(affine->constant));
        return true;
    }

    [[nodiscard]] std::unordered_map<const IrValue*, std::uint32_t> Addresses() {
        if (!stride || *stride == 0u) return {};
        return std::move(addresses);
    }

private:
    const IrProgram& program;
    std::unordered_map<const IrValue*, std::uint32_t> addresses;
    std::optional<std::uint64_t> stride;
};

std::unordered_map<const IrValue*, std::uint32_t> FunctionLdsLaneAddresses(const IrProgram& program, const SpirvInstructionIndex& instructions, std::uint32_t dwords) {
    if (dwords >= FunctionLdsDwordLimit) return {};
    FunctionLdsLanes lanes(program);
    for (std::size_t position = 0; position < instructions.values.size(); ++position) {
        if (!lanes.Add(instructions.values[position], instructions.opcodes[position])) return {};
    }
    return lanes.Addresses();
}

}

std::unordered_map<const IrValue*, std::uint32_t> FunctionLdsLaneAddresses(const IrProgram& program, std::uint32_t dwords) {
    if (dwords >= FunctionLdsDwordLimit) return {};
    FunctionLdsLanes lanes(program);
    for (const IrBlock* block : program.BlockOrder()) {
        for (const IrValue* inst : block->Instructions()) {
            if (!lanes.Add(inst, inst->Opcode())) return {};
        }
    }
    return lanes.Addresses();
}

bool IsSplittableBufferAtomic64(const IrValue* inst) {
    switch (inst->Opcode()) {
    case IrOpcode::BufferAtomicOr64:
    case IrOpcode::BufferAtomicAnd64:
    case IrOpcode::BufferAtomicXor64:
        return !inst->HasUses();
    default:
        return false;
    }
}

SpirvInstructionIndex::SpirvInstructionIndex(const IrProgram& program) {
    const auto& order = program.BlockOrder();
    const auto& storage = program.Blocks();
    storageOrder = order.size() == storage.size();
    blockEnds.reserve(order.size());
    std::size_t instructions = 0;
    for (const IrBlock* block : order) instructions += block->Instructions().size();
    values.reserve(instructions);
    opcodes.reserve(instructions);
    for (std::size_t block = 0; block < order.size(); ++block) {
        storageOrder = storageOrder && storage[block].get() == order[block];
        for (const IrValue* inst : order[block]->Instructions()) {
            const IrOpcode opcode = inst->Opcode();
            if (static_cast<std::size_t>(opcode) >= counts.size()) throw std::runtime_error("SPIR-V instruction index met an opcode outside the IR opcode range");
            values.push_back(inst);
            opcodes.push_back(opcode);
            valueIds = std::max(valueIds, std::size_t{inst->Id()} + 1u);
            ++counts[static_cast<std::size_t>(opcode)];
        }
        blockEnds.push_back(values.size());
    }
}

SpirvInstructionIndex::SpirvInstructionIndex(const IrProgram& program, IrInstructionSequence&& sequence) : values(std::move(sequence.values)), opcodes(std::move(sequence.opcodes)), blockEnds(std::move(sequence.blockEnds)), valueIds(sequence.valueIds) {
    const auto& order = program.BlockOrder();
    const auto& storage = program.Blocks();
    storageOrder = order.size() == storage.size();
    for (std::size_t block = 0; storageOrder && block < order.size(); ++block) {
        storageOrder = storage[block].get() == order[block];
    }
    for (const IrOpcode opcode : opcodes) {
        if (static_cast<std::size_t>(opcode) >= counts.size()) throw std::runtime_error("SPIR-V instruction index met an opcode outside the IR opcode range");
        ++counts[static_cast<std::size_t>(opcode)];
    }
}

SpirvRequirements AnalyzeProgramRequirements(const IrProgram& program) {
    return AnalyzeProgramRequirements(program, SpirvInstructionIndex(program));
}

SpirvRequirements AnalyzeProgramRequirements(const IrProgram& program, const SpirvInstructionIndex& instructions) {
    bool storageWrites = false;
    SpirvRequirements requirements {};
    std::optional<IrOpcode> splitOpcode;
    for (std::size_t position = 0; position < instructions.values.size(); ++position) {
        const IrValue* inst = instructions.values[position];
        const IrOpcode opcode = instructions.opcodes[position];
        const OpcodeAccess& opcodeAccess = OpcodeAccessOf(opcode);
        const auto addressAccess = opcodeAccess.address;
        if ((opcodeAccess.buffer == BufferAccess::Atomic || addressAccess == AddressAccess::Atomic) && inst->Type() == IrType::U64) {
            requirements.bufferInt64Atomics = true;
            requirements.addressInt64Atomics = requirements.addressInt64Atomics || addressAccess == AddressAccess::Atomic;
            if (!IsSplittableBufferAtomic64(inst)) {
                requirements.bufferInt64AtomicsExact = true;
            } else if (!splitOpcode) {
                splitOpcode = opcode;
            } else if (*splitOpcode != opcode) {
                requirements.bufferInt64AtomicsExact = true;
            }
        }
        if (opcodeAccess.imageAtomic64) {
            requirements.imageInt64Atomics = true;
        }
        if (opcode == IrOpcode::FPInterpolateF32 || opcode == IrOpcode::FPInterpolateF16) {
            requirements.float64Interpolation = true;
        } else if (opcodeAccess.float64) {
            requirements.float64 = true;
            requirements.float64NeedsDevice = requirements.float64NeedsDevice || !IsIntegerFloat64Opcode(opcode);
        }
        if (addressAccess != AddressAccess::None) {
            const auto memoryIndex = inst->Flags<MemoryFlags>().index;
            if (memoryIndex >= program.Resources().memoryInfo.size()) {
                throw std::runtime_error("address operation has invalid memory metadata");
            }
            if (program.Resources().memoryInfo.at(memoryIndex).kind == ResourceKind::Scratch) {
                if (program.Info().scratchDwords == 0u) {
                    throw std::runtime_error("scratch operation has no per-thread storage");
                }
                requirements.functionScratch = true;
            }
            if (program.Resources().memoryInfo.at(memoryIndex).kind == ResourceKind::Flat && program.Resources().stage == IrShaderStage::Compute && program.Info().scratchDwords != 0u) {
                requirements.functionScratch = true;
            }
            if (program.Resources().memoryInfo.at(memoryIndex).kind == ResourceKind::Flat && program.Resources().stage == IrShaderStage::Compute && addressAccess == AddressAccess::Atomic && inst->Type() == IrType::U64) {
                requirements.ldsLock = true;
                requirements.subgroupBallot = true;
            }
        }
        if (opcodeAccess.buffer != BufferAccess::None) {
            const auto memoryIndex = inst->Flags<MemoryFlags>().index;
            if (memoryIndex >= program.Resources().memoryInfo.size()) {
                throw std::runtime_error("buffer operation has invalid memory metadata");
            }
            const auto& memory = program.Resources().memoryInfo.at(memoryIndex);
            requirements.coherentBuffers = requirements.coherentBuffers || (memory.coherent && !memory.gpuDescriptor);
            const bool pair = opcode == IrOpcode::LoadBufferU32x2 || opcode == IrOpcode::StoreBufferU32x2;
            requirements.coherentBufferPairs = requirements.coherentBufferPairs || (pair && memory.coherent && !memory.gpuDescriptor);
            if (!memory.planningOnly) {
                requirements.subgroupLocalInvocationId = requirements.subgroupLocalInvocationId || program.Resources().stage == IrShaderStage::Compute;
            }
        }
        const auto bufferAccess = opcodeAccess.buffer;
        const auto imageAccess = opcodeAccess.image;
        const auto sharedAccess = opcodeAccess.shared;
        storageWrites = storageWrites ||
            (bufferAccess != BufferAccess::None && bufferAccess != BufferAccess::Read) ||
            (addressAccess != AddressAccess::None && addressAccess != AddressAccess::Read) ||
            (imageAccess != ImageAccess::None && imageAccess != ImageAccess::Read) || sharedAccess != SharedAccess::None;
        if (sharedAccess == SharedAccess::Atomic && inst->Type() == IrType::U64) {
            requirements.sharedInt64Atomics = true;
        }
        if (sharedAccess != SharedAccess::None) {
            const auto index = inst->Flags<MemoryFlags>().index;
            if (index >= program.Resources().memoryInfo.size()) {
                throw std::runtime_error("shared operation has invalid memory metadata");
            }
            const auto kind = program.Resources().memoryInfo.at(index).kind;
            if (kind != ResourceKind::Lds && kind != ResourceKind::Gds) {
                throw std::runtime_error("shared operation has invalid resource kind");
            }
            if (sharedAccess == SharedAccess::Atomic && inst->Type() == IrType::U64 && kind == ResourceKind::Gds) {
                requirements.gdsInt64Atomics = true;
            }
            if (program.Resources().stage != IrShaderStage::Compute && program.Resources().stage != IrShaderStage::Mesh && kind == ResourceKind::Lds) {
                requirements.functionLds = true;
            } else if (sharedAccess == SharedAccess::Atomic && inst->Type() == IrType::U64 && kind == ResourceKind::Lds) {
                requirements.ldsLock = true;
                requirements.subgroupBallot = true;
            }
            if (sharedAccess == SharedAccess::Append || sharedAccess == SharedAccess::Consume) {
                requirements.subgroupBallot = true;
                requirements.subgroupShuffle = true;
                requirements.subgroupLocalInvocationId = true;
            }
        }
        requirements.neighbourLaneReads = requirements.neighbourLaneReads || ReadsNeighbourLanes(program, opcode, *inst);
        requirements.offsetBarycentricReads = requirements.offsetBarycentricReads || (opcode == IrOpcode::GetBuiltin && ReadsOffsetBarycentric(*inst));
        switch (opcode) {
        case IrOpcode::Ballot:
            requirements.subgroupBallot = true;
            break;
        case IrOpcode::DppMoveU32:
        case IrOpcode::ReadFirstLane:
        case IrOpcode::ReadLane: {
            requirements.subgroupBallot = true;
            requirements.subgroupShuffle = true;
            if (opcode == IrOpcode::DppMoveU32) {
                requirements.subgroupLocalInvocationId = true;
            }
            break;
        }
        case IrOpcode::DppUpdateU32:
        case IrOpcode::WriteLane: {
            requirements.subgroupBallot = true;
            requirements.subgroupLocalInvocationId = true;
            break;
        }
        case IrOpcode::Permlane16U32: {
            requirements.subgroupBallot = true;
            requirements.subgroupShuffle = true;
            requirements.subgroupLocalInvocationId = true;
            break;
        }
        case IrOpcode::SwizzleU32:
        case IrOpcode::PermuteU32:
        case IrOpcode::BpermuteU32:
        case IrOpcode::HalfSwapU32: {
            requirements.subgroupBallot = true;
            requirements.subgroupShuffle = true;
            requirements.subgroupLocalInvocationId = true;
            break;
        }
        case IrOpcode::LaneId:
            requirements.subgroupLocalInvocationId = requirements.subgroupLocalInvocationId || program.Resources().stage != IrShaderStage::TessellationControl;
            break;
        case IrOpcode::ImageQueryLod:
            requirements.computeDerivatives = true;
            break;
        case IrOpcode::ImageGatherRaw:
            requirements.imageGatherExtended = true;
            break;
        case IrOpcode::SetAttribute: {
            const auto index = inst->Flags<ExportFlags>().index;
            if (index >= program.Metadata().exportInfo.size()) {
                throw std::runtime_error("attribute export has invalid metadata");
            }
            if (program.Resources().stage == IrShaderStage::Pixel && program.Metadata().exportInfo.at(index).vm) {
                requirements.pixelValidMask = true;
            }
            break;
        }
        default:
            break;
        }
    }
    for (const auto& info : program.Metadata().blockInfo) {
        if (info.terminator.kind == TerminatorKind::ConditionalBranch && IsWaveMaskBranch(info.terminator.condition)) {
            requirements.subgroupBallot = true;
        }
    }
    if (requirements.functionLds) {
        requirements.functionLdsDwords = FunctionLdsDwords(program, instructions);
        requirements.functionLdsAddresses = FunctionLdsLaneAddresses(program, instructions, requirements.functionLdsDwords);
        if (!requirements.functionLdsAddresses.empty()) {
            std::uint64_t needed = 0;
            for (const auto& [inst, address] : requirements.functionLdsAddresses) {
                const auto offset = program.Resources().memoryInfo[inst->Flags<MemoryFlags>().index].offset;
                needed = std::max<std::uint64_t>(needed, ((std::uint64_t{address} + offset) >> 2u) + SharedAccessDwords(inst->Opcode()));
            }
            requirements.functionLdsDwords = static_cast<std::uint32_t>(std::max<std::uint64_t>((needed + 63u) & ~63ull, 64u));
        }
    }
    const auto& info = program.Info();
    const auto writtenImage = [](const ImageResource& image) { return image.written || image.atomic || image.atomic64 || image.targetMerge; };
    requirements.readOnlyStorage = !storageWrites && program.Resources().stage == IrShaderStage::Pixel && !info.bdaWrites && !info.usesFaultBuffer && !info.usesDma &&
        std::ranges::none_of(info.buffers, [](const BufferResource& buffer) { return buffer.written || buffer.atomic; }) &&
        std::ranges::none_of(info.images, writtenImage) && std::ranges::none_of(info.runtimeImageModes, [&](const auto& modes) { return std::ranges::any_of(modes, writtenImage); });
    requirements.coherentBufferAlias = requirements.coherentBuffers && !program.Metadata().invalidatesCaches;
    return requirements;
}

bool IsWaveMaskBranch(BranchCondition condition) {
    return condition == BranchCondition::ExecZero || condition == BranchCondition::ExecNonZero || condition == BranchCondition::VccZero || condition == BranchCondition::VccNonZero;
}

std::unordered_set<const IrValue*> WaveUniformValues(const IrProgram& program) {
    std::unordered_map<const IrValue*, bool> varying;
    const auto isVarying = [&](const IrValue* value) {
        const auto* resolved = value->Resolve();
        if (resolved == nullptr || resolved->HasImmediate()) return false;
        const auto found = varying.find(resolved);
        return found != varying.end() && found->second;
    };
    bool changed = true;
    while (changed) {
        changed = false;
        for (const IrBlock* block : program.BlockOrder()) {
            for (const IrValue* inst : block->Instructions()) {
                auto& entry = varying[inst];
                if (entry) continue;
                bool lanes = !UniformSource(*inst) && LaneSource(program, *inst);
                for (std::size_t index = 0; !lanes && !UniformSource(*inst) && index < inst->ArgumentCount(); index++) {
                    if (inst->Argument(index) != nullptr) lanes = isVarying(inst->Argument(index));
                }
                if (lanes) {
                    entry = true;
                    changed = true;
                }
            }
        }
    }
    std::unordered_set<const IrValue*> uniform;
    for (const auto& [value, lanes] : varying) {
        if (!lanes) uniform.insert(value);
    }
    return uniform;
}

bool IsIntegerFloat64Opcode(IrOpcode opcode) {
    return opcode == IrOpcode::FPAdd64 || opcode == IrOpcode::FPMul64 || opcode == IrOpcode::ConvertF32F64 || opcode == IrOpcode::ConvertF64F32;
}

}
