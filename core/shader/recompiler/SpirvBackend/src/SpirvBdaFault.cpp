#include "SpirvBackend/SpirvBda.hpp"
#include "SpirvBackend/SpirvMemory/SpirvTypes.hpp"
#include "SpirvBackend/SpirvMemory/SpirvConstants.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <initializer_list>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace ShaderRecompiler {

std::uint32_t BdaConstant(SpirvEmitterState& state, std::uint64_t value) {
    return state.module.Constant(spv::OpConstant, TypeScalarU64(state), static_cast<std::uint32_t>(value), static_cast<std::uint32_t>(value >> 32u));
}

std::uint32_t BdaWord(SpirvEmitterState& state, std::uint32_t variable, std::uint32_t index) {
    const auto pointer = state.module.AllocateId();
    state.module.AddFunction(spv::OpAccessChain, TypeStorageBufferElementPointer(state), pointer, variable, ConstantU32(state, 0u), index);
    return pointer;
}

std::uint32_t BdaLoadWord(SpirvEmitterState& state, std::uint32_t index) {
    const auto value = state.module.AllocateId();
    state.module.AddFunction(spv::OpLoad, TypeU32(state), value, BdaWord(state, state.bdaPagetableVariable, index));
    return value;
}

std::uint32_t BdaLoadAddress(SpirvEmitterState& state, std::uint32_t index) {
    const auto low = Unary(state, spv::OpUConvert, TypeScalarU64(state), BdaLoadWord(state, index));
    const auto high = Unary(state, spv::OpUConvert, TypeScalarU64(state), BdaLoadWord(state, Binary(state, spv::OpIAdd, TypeU32(state), index, ConstantU32(state, 1u))));
    return Binary(state, spv::OpBitwiseOr, TypeScalarU64(state), low, Binary(state, spv::OpShiftLeftLogical, TypeScalarU64(state), high, BdaConstant(state, 32u)));
}

void DefineBdaFaultFunction(SpirvEmitterState& state) {
    const auto u32 = TypeU32(state);
    const bool words = !state.program.Info().usesDma;
    const auto addressType = words ? u32 : TypeScalarU64(state);
    state.bdaFaultFunction = state.module.AllocateId();
    state.module.AddName(state.bdaFaultFunction, "record_bda_fault");
    const auto type = words ? state.module.Type(spv::OpTypeFunction, TypeVoid(state), u32, addressType, u32, u32, u32) : state.module.Type(spv::OpTypeFunction, TypeVoid(state), u32, addressType, u32, u32);
    state.module.AddFunction(spv::OpFunction, TypeVoid(state), state.bdaFaultFunction, spv::FunctionControlDontInlineMask, type);
    const auto reason = state.module.AllocateId();
    const auto address = state.module.AllocateId();
    const auto addressHigh = words ? state.module.AllocateId() : 0u;
    const auto bytes = state.module.AllocateId();
    const auto instruction = state.module.AllocateId();
    state.module.AddFunction(spv::OpFunctionParameter, u32, reason);
    state.module.AddFunction(spv::OpFunctionParameter, addressType, address);
    if (words) state.module.AddFunction(spv::OpFunctionParameter, u32, addressHigh);
    state.module.AddFunction(spv::OpFunctionParameter, u32, bytes);
    state.module.AddFunction(spv::OpFunctionParameter, u32, instruction);
    EmitLabel(state, state.module.AllocateId());
    const auto word = [&](std::size_t offset) { return static_cast<std::uint32_t>(offset / sizeof(std::uint32_t)); };
    const auto scope = ConstantU32(state, spv::ScopeDevice);
    const auto relaxed = ConstantU32(state, spv::MemorySemanticsMaskNone);
    const auto notUnaligned = Binary(state, spv::OpINotEqual, TypeBool(state), reason, ConstantU32(state, static_cast<std::uint32_t>(BdaAbi::FaultReason::Unaligned)));
    const auto claimBits = state.module.AllocateId();
    state.module.AddFunction(spv::OpSelect, u32, claimBits, notUnaligned, ConstantU32(state, BdaAbi::FaultClaimed | BdaAbi::FaultClaimOtherFaults), ConstantU32(state, BdaAbi::FaultClaimed));
    const auto previous = state.module.AllocateId();
    state.module.AddFunction(spv::OpAtomicOr, u32, previous, BdaWord(state, state.faultBufferVariable, ConstantU32(state, word(offsetof(BdaAbi::Fault, claim)))), scope, relaxed, claimBits);
    const auto won = Binary(state, spv::OpIEqual, TypeBool(state), Binary(state, spv::OpBitwiseAnd, u32, previous, ConstantU32(state, BdaAbi::FaultClaimed)), ConstantU32(state, 0u));
    const auto discard = ConstantU32(state, word(offsetof(BdaAbi::Fault, discard)));
    const auto store = [&](std::uint32_t index, std::uint32_t value) {
        const auto target = state.module.AllocateId();
        state.module.AddFunction(spv::OpSelect, u32, target, won, ConstantU32(state, index), discard);
        state.module.AddFunction(spv::OpStore, BdaWord(state, state.faultBufferVariable, target), value);
    };
    store(1, reason);
    store(2, words ? address : Unary(state, spv::OpUConvert, TypeU32(state), address));
    store(3, words ? addressHigh : Unary(state, spv::OpUConvert, TypeU32(state), Binary(state, spv::OpShiftRightLogical, TypeScalarU64(state), address, BdaConstant(state, 32u))));
    store(4, bytes);
    store(5, ConstantU32(state, static_cast<std::uint32_t>(state.program.Resources().stage)));
    store(6, instruction);
    store(0, ConstantU32(state, static_cast<std::uint32_t>(BdaAbi::FaultState::Ready)));
    state.module.AddFunction(spv::OpReturn);
    state.module.AddFunction(spv::OpFunctionEnd);
}

bool LeanDropsFault(const SpirvEmitterState& state, BdaAbi::FaultReason reason) {
    if ((state.leanOverhead & BdaAbi::LeanFaultRecords) == 0u) return false;
    switch (reason) {
    case BdaAbi::FaultReason::Unmapped:
    case BdaAbi::FaultReason::Permission:
    case BdaAbi::FaultReason::Overflow:
    case BdaAbi::FaultReason::InvalidTable:
    case BdaAbi::FaultReason::InvalidDescriptor:
    case BdaAbi::FaultReason::UnlinkedCall:
    case BdaAbi::FaultReason::WindowLaneSpill:
    case BdaAbi::FaultReason::SplitState: return true;
    default: return false;
    }
}

void RecordBdaFault(SpirvEmitterState& state, std::uint32_t address, std::uint32_t bytes, std::uint32_t instruction, BdaAbi::FaultReason reason) {
    if (LeanDropsFault(state, reason)) return;
    if (state.bdaFaultFunction == 0 || !state.program.Info().usesDma) throw std::runtime_error("BDA fault function is missing");
    state.module.AddFunction(spv::OpFunctionCall, TypeVoid(state), state.module.AllocateId(), state.bdaFaultFunction, ConstantU32(state, static_cast<std::uint32_t>(reason)), address, bytes, instruction);
}

void RecordBdaFaultReason(SpirvEmitterState& state, std::uint32_t address, std::uint32_t bytes, std::uint32_t instruction, std::uint32_t reason) {
    if (state.bdaFaultFunction == 0 || !state.program.Info().usesDma) throw std::runtime_error("BDA fault function is missing");
    state.module.AddFunction(spv::OpFunctionCall, TypeVoid(state), state.module.AllocateId(), state.bdaFaultFunction, reason, address, bytes, instruction);
}

void RecordBdaFaultWords(SpirvEmitterState& state, std::uint32_t addressLow, std::uint32_t addressHigh, std::uint32_t bytes, std::uint32_t instruction, BdaAbi::FaultReason reason) {
    if (LeanDropsFault(state, reason)) return;
    if (state.program.Info().usesDma) {
        const auto u64 = TypeScalarU64(state);
        const auto high = Binary(state, spv::OpShiftLeftLogical, u64, Unary(state, spv::OpUConvert, u64, addressHigh), BdaConstant(state, 32u));
        RecordBdaFault(state, Binary(state, spv::OpBitwiseOr, u64, Unary(state, spv::OpUConvert, u64, addressLow), high), bytes, instruction, reason);
        return;
    }
    if (state.bdaFaultFunction == 0) throw std::runtime_error("BDA fault function is missing");
    state.module.AddFunction(spv::OpFunctionCall, TypeVoid(state), state.module.AllocateId(), state.bdaFaultFunction, ConstantU32(state, static_cast<std::uint32_t>(reason)), addressLow, addressHigh, bytes, instruction);
}

void ReturnBdaFailureIf(SpirvEmitterState& state, std::uint32_t condition, std::uint32_t address, std::uint32_t bytes, std::uint32_t instruction, BdaAbi::FaultReason reason) {
    const auto failed = state.module.AllocateId();
    const auto next = state.module.AllocateId();
    state.module.AddFunction(spv::OpSelectionMerge, next, spv::SelectionControlMaskNone);
    state.module.AddFunction(spv::OpBranchConditional, condition, failed, next);
    EmitLabel(state, failed);
    RecordBdaFault(state, address, bytes, instruction, reason);
    state.module.AddFunction(spv::OpReturnValue, BdaConstant(state, 0u));
    EmitLabel(state, next);
}

namespace {

std::uint32_t BdaFaultedVariable(SpirvEmitterState& state, std::uint32_t half) {
    auto& variable = state.bdaFaultedVariables.at(half);
    if (variable == 0) variable = state.module.DefineInitializedGlobalVariable(TypePointer(state, spv::StorageClassPrivate, TypeBool(state)), spv::StorageClassPrivate, ConstantBool(state, false));
    return variable;
}

std::uint32_t LoadBdaFaulted(SpirvEmitterState& state, std::uint32_t half) {
    const auto faulted = state.module.AllocateId();
    state.module.AddFunction(spv::OpLoad, TypeBool(state), faulted, BdaFaultedVariable(state, half));
    return faulted;
}

}

std::uint32_t BdaInvocationFaulted(SpirvEmitterState& state) {
    return LoadBdaFaulted(state, state.laneHalf);
}

bool DefersSrtGuardRecords(const SpirvEmitterState& state) {
    static const bool immediate = [] {
        const char* value = std::getenv("APS5_SRT_GUARD_IMMEDIATE");
        return value != nullptr && std::string_view(value) == "1";
    }();
    return !immediate && state.program.Resources().stage == IrShaderStage::Compute && !(state.bdaStopsInvocations && !state.bdaFaultMasksWrites);
}

void DeferSrtGuardRecord(SpirvEmitterState& state, std::uint32_t poisoned, std::uint32_t value) {
    auto& flush = state.srtGuardFlush;
    if (flush.variable == 0u) {
        flush.u32 = TypeU32(state);
        flush.boolean = TypeBool(state);
        flush.zero = ConstantU32(state, 0u);
        flush.variable = state.module.DefineInitializedGlobalVariable(TypePointer(state, spv::StorageClassPrivate, flush.u32), spv::StorageClassPrivate, flush.zero);
        flush.pointerType = TypeStorageBufferElementPointer(state);
        flush.faultBuffer = state.faultBufferVariable;
        flush.word = ConstantU32(state, BdaAbi::SrtGuardWord);
        flush.scope = ConstantU32(state, spv::ScopeDevice);
        flush.relaxed = ConstantU32(state, spv::MemorySemanticsMaskNone);
    }
    const auto previous = state.module.AllocateId();
    state.module.AddFunction(spv::OpLoad, flush.u32, previous, flush.variable);
    const auto first = Binary(state, spv::OpLogicalAnd, flush.boolean, poisoned, Binary(state, spv::OpIEqual, flush.boolean, previous, flush.zero));
    state.module.AddFunction(spv::OpStore, flush.variable, Select(state, flush.u32, first, value, previous));
}

void FlushSrtGuardRecordAtReturns(const SpirvEmitterState& state, std::vector<std::uint32_t>& words) {
    const auto& flush = state.srtGuardFlush;
    if (flush.variable == 0u || words.size() < 5u) return;
    std::vector<std::uint32_t> out(words.begin(), words.begin() + 5);
    out.reserve(words.size());
    auto bound = words[3];
    bool inMain = false;
    for (std::size_t cursor = 5u; cursor < words.size();) {
        const auto count = words[cursor] >> 16u;
        const auto op = words[cursor] & 0xffffu;
        if (count == 0u || count > words.size() - cursor) FailEmit("malformed SPIR-V while flushing the guarded SRT record");
        if (op == spv::OpFunction) inMain = words[cursor + 2u] == state.mainFunc;
        else if (op == spv::OpFunctionEnd) inMain = false;
        if (inMain && op == spv::OpReturn) {
            const auto value = bound++;
            const auto recorded = bound++;
            const auto record = bound++;
            const auto merge = bound++;
            const auto pointer = bound++;
            const auto exchanged = bound++;
            const auto emit = [&](std::initializer_list<std::uint32_t> instruction) {
                out.push_back(static_cast<std::uint32_t>(instruction.size()) << 16u | *instruction.begin());
                out.insert(out.end(), instruction.begin() + 1, instruction.end());
            };
            emit({spv::OpLoad, flush.u32, value, flush.variable});
            emit({spv::OpINotEqual, flush.boolean, recorded, value, flush.zero});
            emit({spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone});
            emit({spv::OpBranchConditional, recorded, record, merge});
            emit({spv::OpLabel, record});
            emit({spv::OpAccessChain, flush.pointerType, pointer, flush.faultBuffer, flush.zero, flush.word});
            emit({spv::OpAtomicCompareExchange, flush.u32, exchanged, pointer, flush.scope, flush.relaxed, flush.relaxed, value, flush.zero});
            emit({spv::OpBranch, merge});
            emit({spv::OpLabel, merge});
        }
        out.insert(out.end(), words.begin() + static_cast<std::ptrdiff_t>(cursor), words.begin() + static_cast<std::ptrdiff_t>(cursor + count));
        cursor += count;
    }
    out[3] = bound;
    words = std::move(out);
}

void StopBdaInvocationIf(SpirvEmitterState& state, std::uint32_t condition) {
    if (!state.bdaStopsInvocations) return;
    if (state.bdaFaultMasksWrites && state.bdaStopValue == 0) {
        for (std::uint32_t half = 0; half < state.laneCount; half++) {
            if (half != state.laneHalf && !state.laneValueShared) continue;
            state.module.AddFunction(spv::OpStore, BdaFaultedVariable(state, half), Binary(state, spv::OpLogicalOr, TypeBool(state), LoadBdaFaulted(state, half), condition));
        }
        return;
    }
    const auto failed = state.module.AllocateId();
    const auto next = state.module.AllocateId();
    state.module.AddFunction(spv::OpSelectionMerge, next, spv::SelectionControlMaskNone);
    state.module.AddFunction(spv::OpBranchConditional, condition, failed, next);
    EmitLabel(state, failed);
    if (state.bdaStopValue != 0) {
        state.module.AddFunction(spv::OpReturnValue, state.bdaStopValue);
    } else {
        if (OrderedPixelShader(state)) {
            state.module.AddFunction(spv::OpEndInvocationInterlockEXT);
        }
        if (state.program.Resources().stage != IrShaderStage::Pixel) {
            EmitReturnReleasingScratch(state);
        } else if (state.pixelStopFlag != 0u) {
            state.module.AddFunction(spv::OpStore, state.pixelStopFlag, ConstantBool(state, true));
            state.module.AddFunction(spv::OpReturn);
            state.pixelStopStored = true;
        } else if (std::ranges::find(state.supportedExtensions, "SPV_KHR_terminate_invocation") != state.supportedExtensions.end()) {
            state.module.EmitExtension("SPV_KHR_terminate_invocation");
            state.module.AddFunction(spv::OpTerminateInvocation);
        } else {
            state.module.AddFunction(spv::OpKill);
        }
    }
    EmitLabel(state, next);
}

}
