#include "SpirvBackend/SpirvBda.hpp"
#include "SpirvBackend/SpirvMemory/SpirvTypes.hpp"
#include "SpirvBackend/SpirvMemory/SpirvConstants.hpp"
#include "SpirvBackend/SpirvEmitterInstructions.hpp"
#include "SpirvBackend/SpirvRuntimeBuffer.hpp"
#include "RuntimeBufferDescriptors.hpp"
#include <spirv/unified1/GLSL.std.450.h>
#include <algorithm>
#include <bit>
#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ShaderRecompiler {

namespace {

void EmitBdaOverflowCheck(SpirvEmitterState& state, std::uint32_t address, std::uint32_t bytes, std::uint32_t instruction) {
    const auto overflow = Binary(state, spv::OpUGreaterThan, TypeBool(state), address, BdaConstant(state, std::numeric_limits<std::uint64_t>::max() - bytes));
    EmitIfCondition(state, overflow, [&] { RecordBdaFault(state, address, ConstantU32(state, bytes), instruction, BdaAbi::FaultReason::Overflow); });
    StopBdaInvocationIf(state, overflow);
}

bool BdaCoherent(const SpirvEmitterState& state, const IrValue& inst) {
    const auto index = inst.Flags<MemoryFlags>().index;
    const auto& memory = state.program.Resources().memoryInfo;
    return index < memory.size() && memory[index].coherent;
}

std::uint32_t BdaAccessMask(bool coherent) {
    return spv::MemoryAccessAlignedMask | (coherent ? spv::MemoryAccessVolatileMask : 0u);
}

std::uint32_t BdaAccessMask(const SpirvEmitterState& state, const IrValue& inst) {
    return BdaAccessMask(BdaCoherent(state, inst));
}

std::uint32_t EmitBdaByte(SpirvEmitterState& state, std::uint32_t guest, std::uint32_t instruction, std::uint32_t accessMask) {
    const auto byteType = state.module.Type(spv::OpTypeInt, 8u, 0u);
    const auto bytePointer = TypePointer(state, spv::StorageClassPhysicalStorageBuffer, byteType);
    const auto physical = state.module.AllocateId();
    state.module.AddFunction(spv::OpFunctionCall, TypeScalarU64(state), physical, state.bdaPointerFunction, guest, ConstantU32(state, 1u), instruction);
    if (state.bdaStopsInvocations) StopBdaInvocationIf(state, Binary(state, spv::OpIEqual, TypeBool(state), physical, BdaConstant(state, 0u)));
    if (state.bdaStopsInvocations && (!state.bdaFaultMasksWrites || state.bdaStopValue != 0)) {
        const auto pointer = state.module.AllocateId();
        state.module.AddFunction(spv::OpConvertUToPtr, bytePointer, pointer, physical);
        const auto loaded = state.module.AllocateId();
        state.module.AddFunction(spv::OpLoad, byteType, loaded, pointer, accessMask, 1u);
        return Unary(state, spv::OpUConvert, TypeU32(state), loaded);
    }
    // Unmapped bytes read as zero; the fault is recorded and every invocation reaches the
    // program's barriers.
    const auto mapped = Binary(state, spv::OpINotEqual, TypeBool(state), physical, BdaConstant(state, 0u));
    const auto before = state.currentLabel;
    const auto loadLabel = state.module.AllocateId();
    const auto merge = state.module.AllocateId();
    state.module.AddFunction(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
    state.module.AddFunction(spv::OpBranchConditional, mapped, loadLabel, merge);
    EmitLabel(state, loadLabel);
    const auto pointer = state.module.AllocateId();
    state.module.AddFunction(spv::OpConvertUToPtr, bytePointer, pointer, physical);
    const auto loaded = state.module.AllocateId();
    state.module.AddFunction(spv::OpLoad, byteType, loaded, pointer, accessMask, 1u);
    const auto widened = Unary(state, spv::OpUConvert, TypeU32(state), loaded);
    state.module.AddFunction(spv::OpBranch, merge);
    EmitLabel(state, merge);
    const auto value = state.module.AllocateId();
    state.module.AddFunction(spv::OpPhi, TypeU32(state), value, widened, loadLabel, ConstantU32(state, 0u), before);
    return value;
}

std::uint32_t EmitBdaByteLoop(SpirvEmitterState& state, std::uint32_t address, std::uint32_t count, std::uint32_t instruction, std::uint32_t accessMask) {
    const auto u32 = TypeU32(state);
    const auto entry = state.currentLabel;
    const auto header = state.module.AllocateId();
    const auto body = state.module.AllocateId();
    const auto continuation = state.module.AllocateId();
    const auto merge = state.module.AllocateId();
    const auto byte = state.module.AllocateId();
    const auto result = state.module.AllocateId();
    const auto nextByte = state.module.AllocateId();
    const auto nextResult = state.module.AllocateId();
    state.module.AddFunction(spv::OpBranch, header);
    EmitLabel(state, header);
    state.module.AddFunction(spv::OpPhi, u32, byte, ConstantU32(state, 0u), entry, nextByte, continuation);
    state.module.AddFunction(spv::OpPhi, u32, result, ConstantU32(state, 0u), entry, nextResult, continuation);
    const auto more = Binary(state, spv::OpULessThan, TypeBool(state), byte, count);
    state.module.AddFunction(spv::OpLoopMerge, merge, continuation, spv::LoopControlDontUnrollMask);
    state.module.AddFunction(spv::OpBranchConditional, more, body, merge);
    EmitLabel(state, body);
    const auto guest = Binary(state, spv::OpIAdd, TypeScalarU64(state), address, Unary(state, spv::OpUConvert, TypeScalarU64(state), byte));
    const auto value = EmitBdaByte(state, guest, instruction, accessMask);
    state.module.AddFunction(spv::OpBitwiseOr, u32, nextResult, result, Binary(state, spv::OpShiftLeftLogical, u32, value, Binary(state, spv::OpShiftLeftLogical, u32, byte, ConstantU32(state, 3u))));
    state.module.AddFunction(spv::OpBranch, continuation);
    EmitLabel(state, continuation);
    state.module.AddFunction(spv::OpIAdd, u32, nextByte, byte, ConstantU32(state, 1u));
    state.module.AddFunction(spv::OpBranch, header);
    EmitLabel(state, merge);
    return result;
}

std::uint32_t EmitBdaBytes(SpirvEmitterState& state, std::uint32_t address, std::uint32_t bytes, std::uint32_t instruction, std::uint32_t accessMask) {
    if (bytes == 1u) return EmitBdaByte(state, address, instruction, accessMask);
    return EmitBdaByteLoop(state, address, ConstantU32(state, bytes), instruction, accessMask);
}

void EmitBdaStoreAt(SpirvEmitterState& state, std::uint32_t address, std::uint32_t bytes, std::uint32_t pointerType, std::uint32_t value, std::uint32_t instruction, std::uint32_t accessMask) {
    const auto physical = state.module.AllocateId();
    state.module.AddFunction(spv::OpFunctionCall, TypeScalarU64(state), physical, state.bdaWritePointerFunction, address, ConstantU32(state, bytes), instruction);
    EmitIfCondition(state, Binary(state, spv::OpINotEqual, TypeBool(state), physical, BdaConstant(state, 0u)), [&] {
        const auto pointer = state.module.AllocateId();
        state.module.AddFunction(spv::OpConvertUToPtr, pointerType, pointer, physical);
        state.module.AddFunction(spv::OpStore, pointer, value, accessMask, bytes);
        state.module.AddFunction(spv::OpFunctionCall, state.module.Type(spv::OpTypeVoid), state.module.AllocateId(), state.bdaNoteWriteFunction, address);
    });
}

std::uint32_t BdaAddressUnaligned(SpirvEmitterState& state, std::uint32_t address) {
    return Binary(state, spv::OpINotEqual, TypeBool(state), Binary(state, spv::OpBitwiseAnd, TypeScalarU64(state), address, BdaConstant(state, 3u)), BdaConstant(state, 0u));
}

std::uint32_t AddBdaSignedOffset(SpirvEmitterState& state, std::uint32_t address, std::uint32_t offset, std::uint32_t instruction) {
    const auto u32 = TypeU32(state);
    const auto u64 = TypeScalarU64(state);
    const auto boolean = TypeBool(state);
    const auto negative = Binary(state, spv::OpSLessThan, boolean, offset, ConstantU32(state, 0u));
    const auto magnitude = Unary(state, spv::OpUConvert, u64, Select(state, u32, negative, Binary(state, spv::OpISub, u32, ConstantU32(state, 0u), offset), offset));
    const auto sum = Binary(state, spv::OpIAdd, u64, address, magnitude);
    const auto result = Select(state, u64, negative, Binary(state, spv::OpISub, u64, address, magnitude), sum);
    const auto overflow = Select(state, boolean, negative, Binary(state, spv::OpUGreaterThan, boolean, magnitude, address), Binary(state, spv::OpULessThan, boolean, sum, address));
    EmitIfCondition(state, overflow, [&] { RecordBdaFault(state, address, ConstantU32(state, 0u), instruction, BdaAbi::FaultReason::Overflow); });
    StopBdaInvocationIf(state, overflow);
    return result;
}

std::uint32_t BdaSpanReadResultType(SpirvEmitterState& state) {
    const auto values = TypeU32Vector(state, 4);
    return state.bdaStopsInvocations ? state.module.Type(spv::OpTypeStruct, values, TypeU32(state)) : values;
}

std::uint32_t DefineBdaSpanLoadFunction(SpirvEmitterState& state, bool coherent) {
    const auto u32 = TypeU32(state);
    const auto u64 = TypeScalarU64(state);
    const auto values = TypeU32Vector(state, 4);
    const auto function = state.module.AllocateId();
    state.module.AddName(function, std::string("load_bda_span") + (coherent ? "_coherent" : ""));
    state.module.AddFunction(spv::OpFunction, values, function, spv::FunctionControlDontInlineMask, state.module.Type(spv::OpTypeFunction, values, u64, u32, u32));
    const auto physical = state.module.AllocateId();
    const auto firstBytes = state.module.AllocateId();
    const auto used = state.module.AllocateId();
    state.module.AddFunction(spv::OpFunctionParameter, u64, physical);
    state.module.AddFunction(spv::OpFunctionParameter, u32, firstBytes);
    state.module.AddFunction(spv::OpFunctionParameter, u32, used);
    EmitLabel(state, state.module.AllocateId());
    std::array<std::uint32_t, 4> loaded{};
    for (std::uint32_t dword = 0; dword < 4u; ++dword) {
        const auto isUsed = Binary(state, spv::OpINotEqual, TypeBool(state), Binary(state, spv::OpBitwiseAnd, u32, used, ConstantU32(state, 1u << dword)), ConstantU32(state, 0u));
        loaded[dword] = EmitValueOrZeroIfCondition(state, isUsed, [&] {
            const auto delta = Unary(state, spv::OpUConvert, u64, Binary(state, spv::OpISub, u32, ConstantU32(state, dword * 4u), firstBytes));
            const auto pointer = state.module.AllocateId();
            state.module.AddFunction(spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), pointer, Binary(state, spv::OpIAdd, u64, physical, delta));
            const auto value = state.module.AllocateId();
            if (coherent) state.module.AddFunction(spv::OpAtomicLoad, u32, value, pointer, ConstantU32(state, spv::ScopeDevice), ConstantU32(state, 0u));
            else state.module.AddFunction(spv::OpLoad, u32, value, pointer, BdaAccessMask(coherent), 4u);
            return value;
        });
    }
    const auto result = state.module.AllocateId();
    state.module.AddFunction(spv::OpCompositeConstruct, values, result, loaded[0], loaded[1], loaded[2], loaded[3]);
    state.module.AddFunction(spv::OpReturnValue, result);
    state.module.AddFunction(spv::OpFunctionEnd);
    return function;
}

std::uint32_t DefineBdaSpanReadFunction(SpirvEmitterState& state, bool coherent, std::uint32_t loader) {
    const auto u32 = TypeU32(state);
    const auto u64 = TypeScalarU64(state);
    const auto boolean = TypeBool(state);
    const auto values = TypeU32Vector(state, 4);
    const auto zero = ConstantU32(state, 0u);
    const bool stops = state.bdaStopsInvocations;
    const auto result = BdaSpanReadResultType(state);
    const auto reader = state.bdaDwordReadFunctions[stops][coherent];
    const auto function = state.module.AllocateId();
    state.module.AddName(function, std::string("read_bda_span") + (stops ? "_stop" : "") + (coherent ? "_coherent" : ""));
    state.module.AddFunction(spv::OpFunction, result, function, state.bdaSpanReadInline ? spv::FunctionControlInlineMask : spv::FunctionControlDontInlineMask, state.module.Type(spv::OpTypeFunction, result, u64, u32, u32, u32));
    const auto address = state.module.AllocateId();
    const auto offset = state.module.AllocateId();
    const auto used = state.module.AllocateId();
    const auto instruction = state.module.AllocateId();
    state.module.AddFunction(spv::OpFunctionParameter, u64, address);
    state.module.AddFunction(spv::OpFunctionParameter, u32, offset);
    state.module.AddFunction(spv::OpFunctionParameter, u32, used);
    state.module.AddFunction(spv::OpFunctionParameter, u32, instruction);
    EmitLabel(state, state.module.AllocateId());
    const auto first = EmitGlsl<GLSLstd450FindILsb, IrType::U32>(state, used);
    const auto last = EmitGlsl<GLSLstd450FindUMsb, IrType::U32>(state, used);
    const auto firstBytes = Binary(state, spv::OpShiftLeftLogical, u32, first, ConstantU32(state, 2u));
    const auto firstAddress = AddBdaSignedOffset(state, address, Binary(state, spv::OpIAdd, u32, offset, firstBytes), instruction);
    const auto span = Binary(state, spv::OpISub, u32, Binary(state, spv::OpShiftLeftLogical, u32, Binary(state, spv::OpIAdd, u32, last, ConstantU32(state, 1u)), ConstantU32(state, 2u)), firstBytes);
    const auto physical = state.module.AllocateId();
    state.module.AddFunction(spv::OpFunctionCall, u64, physical, state.bdaProbeFunction, firstAddress, span, instruction);
    const auto mapped = Binary(state, spv::OpINotEqual, boolean, physical, BdaConstant(state, 0u));
    const auto wide = Binary(state, spv::OpLogicalAnd, boolean, mapped, Unary(state, spv::OpLogicalNot, boolean, BdaAddressUnaligned(state, physical)));
    const auto isUsed = [&](std::uint32_t dword) {
        return Binary(state, spv::OpINotEqual, boolean, Binary(state, spv::OpBitwiseAnd, u32, used, ConstantU32(state, 1u << dword)), zero);
    };
    const auto composite = [&](const std::array<std::uint32_t, 4>& parts) {
        const auto value = state.module.AllocateId();
        state.module.AddFunction(spv::OpCompositeConstruct, values, value, parts[0], parts[1], parts[2], parts[3]);
        return value;
    };
    const auto loaded = state.module.AllocateId();
    state.module.AddFunction(spv::OpFunctionCall, values, loaded, loader, physical, firstBytes, Select(state, u32, wide, used, zero));
    const auto read = EmitValueIfElse(state, wide, values, [&] { return loaded; }, [&] {
        const auto entry = state.currentLabel;
        const auto header = state.module.AllocateId();
        const auto body = state.module.AllocateId();
        const auto continuation = state.module.AllocateId();
        const auto merge = state.module.AllocateId();
        const auto dword = state.module.AllocateId();
        const auto gathered = state.module.AllocateId();
        const auto nextDword = state.module.AllocateId();
        const auto nextGathered = state.module.AllocateId();
        const auto zeros = state.module.Constant(spv::OpConstantComposite, values, zero, zero, zero, zero);
        state.module.AddFunction(spv::OpBranch, header);
        EmitLabel(state, header);
        state.module.AddFunction(spv::OpPhi, u32, dword, zero, entry, nextDword, continuation);
        state.module.AddFunction(spv::OpPhi, values, gathered, zeros, entry, nextGathered, continuation);
        const auto more = Binary(state, spv::OpULessThan, boolean, dword, ConstantU32(state, 4u));
        state.module.AddFunction(spv::OpLoopMerge, merge, continuation, spv::LoopControlMaskNone);
        state.module.AddFunction(spv::OpBranchConditional, more, body, merge);
        EmitLabel(state, body);
        const auto used32 = Binary(state, spv::OpINotEqual, boolean, Binary(state, spv::OpBitwiseAnd, u32, used, Binary(state, spv::OpShiftLeftLogical, u32, ConstantU32(state, 1u), dword)), zero);
        const auto value = EmitValueOrZeroIfCondition(state, used32, [&] {
            const auto isFirst = Binary(state, spv::OpIEqual, boolean, first, dword);
            const auto dwordAddress = EmitValueIfElse(state, isFirst, u64, [&] { return firstAddress; }, [&] {
                return AddBdaSignedOffset(state, address, Binary(state, spv::OpIAdd, u32, offset, Binary(state, spv::OpShiftLeftLogical, u32, dword, ConstantU32(state, 2u))), instruction);
            });
            const auto pair = state.module.AllocateId();
            state.module.AddFunction(spv::OpFunctionCall, TypeU32Vector(state, 2), pair, reader, dwordAddress, instruction);
            if (stops) {
                const auto stopped = state.module.AllocateId();
                state.module.AddFunction(spv::OpCompositeExtract, u32, stopped, pair, 1u);
                StopBdaInvocationIf(state, Binary(state, spv::OpINotEqual, boolean, stopped, zero));
            }
            const auto loaded = state.module.AllocateId();
            state.module.AddFunction(spv::OpCompositeExtract, u32, loaded, pair, 0u);
            return loaded;
        });
        state.module.AddFunction(spv::OpVectorInsertDynamic, values, nextGathered, gathered, value, dword);
        state.module.AddFunction(spv::OpBranch, continuation);
        EmitLabel(state, continuation);
        state.module.AddFunction(spv::OpIAdd, u32, nextDword, dword, ConstantU32(state, 1u));
        state.module.AddFunction(spv::OpBranch, header);
        EmitLabel(state, merge);
        return gathered;
    });
    auto returned = read;
    if (stops) {
        returned = state.module.AllocateId();
        state.module.AddFunction(spv::OpCompositeConstruct, result, returned, read, zero);
    }
    state.module.AddFunction(spv::OpReturnValue, returned);
    state.module.AddFunction(spv::OpFunctionEnd);
    return function;
}

}

void DefineBdaDwordReadFunctions(SpirvEmitterState& state) {
    const auto u32 = TypeU32(state);
    const auto u64 = TypeScalarU64(state);
    const auto pair = TypeU32Vector(state, 2);
    const auto type = state.module.Type(spv::OpTypeFunction, pair, u64, u32);
    const auto& memory = state.program.Resources().memoryInfo;
    const bool coherentAccesses = std::any_of(memory.begin(), memory.end(), [](const MemoryInfo& info) { return info.coherent; });
    const bool stops = state.bdaStopsInvocations;
    if (stops) state.bdaStopValue = state.module.Constant(spv::OpConstantComposite, pair, ConstantU32(state, 0u), ConstantU32(state, 1u));
    for (const bool stop : {false, true}) {
        for (const bool coherent : {false, true}) {
            if ((stop && !stops) || (coherent && !coherentAccesses)) continue;
            const auto function = state.module.AllocateId();
            state.module.AddName(function, std::string("read_bda_dword_bytes") + (stop ? "_stop" : "") + (coherent ? "_coherent" : ""));
            state.module.AddFunction(spv::OpFunction, pair, function, spv::FunctionControlDontInlineMask, type);
            const auto address = state.module.AllocateId();
            const auto instruction = state.module.AllocateId();
            state.module.AddFunction(spv::OpFunctionParameter, u64, address);
            state.module.AddFunction(spv::OpFunctionParameter, u32, instruction);
            EmitLabel(state, state.module.AllocateId());
            state.bdaStopsInvocations = stop;
            EmitBdaOverflowCheck(state, address, 4u, instruction);
            std::uint32_t value = 0;
            if (coherent && state.bdaProbeFunction != 0) {
                const auto u64t = TypeScalarU64(state);
                const auto physical = state.module.AllocateId();
                state.module.AddFunction(spv::OpFunctionCall, u64t, physical, state.bdaProbeFunction, address, ConstantU32(state, 4u), instruction);
                const auto usable = Binary(state, spv::OpLogicalAnd, TypeBool(state), Binary(state, spv::OpINotEqual, TypeBool(state), physical, BdaConstant(state, 0u)), Binary(state, spv::OpIEqual, TypeBool(state), Binary(state, spv::OpBitwiseAnd, u64t, physical, BdaConstant(state, 3u)), BdaConstant(state, 0u)));
                const auto atomicLabel = state.module.AllocateId();
                const auto byteLabel = state.module.AllocateId();
                const auto byteExit = state.module.AllocateId();
                const auto merge = state.module.AllocateId();
                state.module.AddFunction(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
                state.module.AddFunction(spv::OpBranchConditional, usable, atomicLabel, byteLabel);
                EmitLabel(state, atomicLabel);
                const auto pointer = state.module.AllocateId();
                state.module.AddFunction(spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), pointer, physical);
                const auto atomicValue = state.module.AllocateId();
                state.module.AddFunction(spv::OpAtomicLoad, u32, atomicValue, pointer, ConstantU32(state, spv::ScopeDevice), ConstantU32(state, 0u));
                state.module.AddFunction(spv::OpBranch, merge);
                EmitLabel(state, byteLabel);
                const auto byteValue = EmitBdaBytes(state, address, 4u, instruction, BdaAccessMask(coherent));
                state.module.AddFunction(spv::OpBranch, byteExit);
                EmitLabel(state, byteExit);
                state.module.AddFunction(spv::OpBranch, merge);
                EmitLabel(state, merge);
                value = state.module.AllocateId();
                state.module.AddFunction(spv::OpPhi, u32, value, atomicValue, atomicLabel, byteValue, byteExit);
            } else {
                value = EmitBdaBytes(state, address, 4u, instruction, BdaAccessMask(coherent));
            }
            const auto result = state.module.AllocateId();
            state.module.AddFunction(spv::OpCompositeConstruct, pair, result, value, ConstantU32(state, 0u));
            state.module.AddFunction(spv::OpReturnValue, result);
            state.module.AddFunction(spv::OpFunctionEnd);
            state.bdaDwordReadFunctions[stop][coherent] = function;
        }
    }
    state.bdaStopsInvocations = stops;
    state.bdaStopValue = 0;
}

void DefineBdaSpanReadFunctions(SpirvEmitterState& state) {
    if (state.bdaProbeFunction == 0) return;
    const auto& memory = state.program.Resources().memoryInfo;
    const bool coherentAccesses = std::any_of(memory.begin(), memory.end(), [](const MemoryInfo& info) { return info.coherent; });
    const bool stops = state.bdaStopsInvocations;
    const auto zero = ConstantU32(state, 0u);
    std::array<std::uint32_t, 2> loaders{};
    for (const bool coherent : {false, true}) {
        if (!coherent || coherentAccesses) loaders[coherent] = DefineBdaSpanLoadFunction(state, coherent);
    }
    for (const bool stop : {false, true}) {
        if (stop && !stops) continue;
        state.bdaStopsInvocations = stop;
        state.bdaStopValue = stop ? state.module.Constant(spv::OpConstantComposite, BdaSpanReadResultType(state), state.module.Constant(spv::OpConstantComposite, TypeU32Vector(state, 4), zero, zero, zero, zero), ConstantU32(state, 1u)) : 0u;
        for (const bool coherent : {false, true}) {
            if (coherent && !coherentAccesses) continue;
            state.bdaSpanReadFunctions[stop][coherent] = DefineBdaSpanReadFunction(state, coherent, loaders[coherent]);
        }
    }
    state.bdaStopsInvocations = stops;
    state.bdaStopValue = 0;
}

// APS5_BDA_BYTE_READS=1 restores one lookup and one byte load per byte for every read.
bool BdaByteReadsForced() {
    static const bool forced = std::getenv("APS5_BDA_BYTE_READS") != nullptr;
    return forced;
}

std::uint32_t UsedBdaDwords(const IrValue& inst, std::uint32_t dwords) {
    const auto all = (1u << dwords) - 1u;
    if (dwords == 1u) return all;
    std::uint32_t used = 0;
    for (const IrValue* user : inst.Uses()) {
        const auto opcode = user->Opcode();
        if (opcode != IrOpcode::CompositeExtractU32x2 && opcode != IrOpcode::CompositeExtractU32x3 && opcode != IrOpcode::CompositeExtractU32x4) return all;
        const IrValue* index = user->ArgumentCount() > 1u ? user->Argument(1) : nullptr;
        if (index == nullptr || !index->HasImmediate() || index->ImmediateU32() >= dwords) return all;
        used |= 1u << index->ImmediateU32();
    }
    return used;
}

bool RoutesApertures(const SpirvEmitterState& state, const MemoryInfo& mem) {
    return mem.kind == ResourceKind::Flat && state.program.Resources().stage == IrShaderStage::Compute;
}

std::uint32_t BdaInstructionPc(SpirvEmitterState& state, const IrValue& inst) {
    return state.bdaPcOverride != 0u ? state.bdaPcOverride : ConstantU32(state, inst.Flags<MemoryFlags>().pc);
}

std::uint32_t AddBdaAddress(SpirvValueEmitContext& ctx, const IrValue& inst, std::uint32_t address, std::uint32_t offset, bool subtract) {
    auto& state = ctx.state;
    const auto result = Binary(state, subtract ? spv::OpISub : spv::OpIAdd, TypeScalarU64(state), address, offset);
    const auto overflow = subtract ? Binary(state, spv::OpUGreaterThan, TypeBool(state), offset, address) : Binary(state, spv::OpULessThan, TypeBool(state), result, address);
    EmitIfCondition(state, overflow, [&] { RecordBdaFault(state, address, ConstantU32(state, 0u), BdaInstructionPc(state, inst), BdaAbi::FaultReason::Overflow); });
    StopBdaInvocationIf(state, overflow);
    return result;
}

std::uint32_t AddBdaImmediate(SpirvValueEmitContext& ctx, const IrValue& inst, std::uint32_t address, std::int32_t immediate) {
    if (immediate == 0) {
        return address;
    }
    const auto magnitude = immediate < 0 ? -static_cast<std::int64_t>(immediate) : static_cast<std::int64_t>(immediate);
    return AddBdaAddress(ctx, inst, address, BdaConstant(ctx.state, static_cast<std::uint64_t>(magnitude)), immediate < 0);
}

void ValidateBdaTarget(const IrProgram& program, const SpirvTargetOptions& target) {
    if (program.Info().usesFaultBuffer && target.bdaAbiVersion != BdaAbi::Version) throw std::runtime_error("the fault buffer needs the BDA fault ABI, which the target lacks");
    if (!program.Info().usesDma) return;
    if (target.bdaAbiVersion != BdaAbi::Version) throw std::runtime_error("unsupported BDA ABI version");
    for (const auto capability : {spv::CapabilityInt64, spv::CapabilityPhysicalStorageBufferAddresses, spv::CapabilityStorageBuffer8BitAccess}) {
        if (std::find(target.supportedCapabilities.begin(), target.supportedCapabilities.end(), static_cast<std::uint32_t>(capability)) == target.supportedCapabilities.end()) throw std::runtime_error("BDA requires unsupported SPIR-V capability " + std::to_string(capability));
    }
    for (const auto extension : {"SPV_KHR_physical_storage_buffer", "SPV_KHR_8bit_storage"}) {
        if (std::find(target.supportedExtensions.begin(), target.supportedExtensions.end(), extension) == target.supportedExtensions.end()) throw std::runtime_error(std::string("BDA requires unsupported extension ") + extension);
    }
}

bool BdaInvocationsMayStop(const IrProgram& program) {
    const bool pixel = program.Resources().stage == IrShaderStage::Pixel;
    for (const auto* block : program.BlockOrder()) {
        for (const auto* instruction : block->Instructions()) {
            const auto opcode = instruction->Opcode();
            if (opcode == IrOpcode::Barrier) return false;
            if (pixel && (opcode == IrOpcode::ReadLane || opcode == IrOpcode::WriteLane)) return false;
        }
    }
    return true;
}

bool BdaInvocationsMayStop(const IrProgram& program, const SpirvInstructionIndex& instructions) {
    if (instructions.Uses(IrOpcode::Barrier)) return false;
    return program.Resources().stage != IrShaderStage::Pixel || !instructions.UsesAny({IrOpcode::ReadLane, IrOpcode::WriteLane});
}

namespace {

constexpr std::size_t MaxBdaAnchors = 4;
constexpr std::uint64_t BdaAnchorAddressLimit = ~std::uint64_t{0} << 32u;
constexpr std::uint64_t BdaAnchorSpanLimit = std::uint64_t{1} << 62u;

constexpr std::size_t MaxBdaSplitBases = 16;
constexpr std::size_t MaxLoopRankedBdaSplitBases = 32;

std::uint32_t BdaSplitBaseMode() {
    const char* text = std::getenv("APS5_BDA_SPLIT_BASE");
    return text != nullptr ? static_cast<std::uint32_t>(std::strtoul(text, nullptr, 0)) : 0u;
}

bool BdaSplitBaseLoops() {
    const char* text = std::getenv("APS5_BDA_SPLIT_BASE_LOOPS");
    return text != nullptr && std::strtoul(text, nullptr, 0) != 0u;
}

std::unordered_map<const IrBlock*, std::uint32_t> BdaLoopDepths(const SpirvEmitterState& state) {
    std::unordered_map<const IrBlock*, std::uint32_t> depths;
    const auto& blocks = state.program.BlockOrder();
    const auto& info = state.program.Metadata().blockInfo;
    if (blocks.size() != info.size()) return depths;
    std::unordered_map<std::uint32_t, const IrBlock*> byId;
    for (std::size_t index = 0; index < blocks.size(); ++index) byId.emplace(info[index].id, blocks[index]);
    for (std::size_t index = 0; index < blocks.size(); ++index) {
        const auto& terminator = info[index].terminator;
        if (!terminator.loopHeader || blocks[index] == nullptr) continue;
        const auto continueTarget = byId.find(terminator.continueBlock);
        if (continueTarget == byId.end() || continueTarget->second == nullptr) continue;
        const auto merge = byId.find(terminator.mergeBlock);
        const IrBlock* mergeBlock = merge != byId.end() ? merge->second : nullptr;
        const IrBlock* header = blocks[index];
        std::unordered_set<const IrBlock*> reached{header};
        std::vector<const IrBlock*> pending{header};
        while (!pending.empty()) {
            const IrBlock* block = pending.back();
            pending.pop_back();
            for (const IrBlock* next : block->Successors()) {
                if (next != nullptr && next != mergeBlock && reached.insert(next).second) pending.push_back(next);
            }
        }
        if (!reached.contains(continueTarget->second)) continue;
        std::unordered_set<const IrBlock*> body{header, continueTarget->second};
        pending.assign(1u, continueTarget->second);
        while (!pending.empty()) {
            const IrBlock* block = pending.back();
            pending.pop_back();
            if (block == header) continue;
            for (const IrBlock* previous : block->Predecessors()) {
                if (previous != nullptr && reached.contains(previous) && body.insert(previous).second) pending.push_back(previous);
            }
        }
        for (const IrBlock* block : body) ++depths[block];
    }
    return depths;
}

std::uint64_t BdaLoopWeight(std::uint32_t depth) {
    return std::uint64_t{1} << (4u * std::min(depth, 15u));
}

const IrValue* BdaReadHandle(const SpirvEmitterState& state, const IrValue& inst, bool routed = false) {
    if (AddressOpcodeInfoOf(inst.Opcode()).access != AddressAccess::Read || inst.ArgumentCount() < 2u) return nullptr;
    const auto index = inst.Flags<MemoryFlags>().index;
    const auto& memory = state.program.Resources().memoryInfo;
    if (index >= memory.size()) return nullptr;
    const auto& info = memory[index];
    if (info.kind != ResourceKind::ScalarAddress && info.kind != ResourceKind::Flat && info.kind != ResourceKind::Global) return nullptr;
    if (info.planningOnly || info.addressIsFull || (!routed && RoutesApertures(state, info))) return nullptr;
    const IrValue* handle = inst.Argument(0) != nullptr ? inst.Argument(0)->Resolve() : nullptr;
    if (handle == nullptr || handle->Opcode() != IrOpcode::GetAddressResource || handle->ArgumentCount() != 2u || handle->Argument(0) == nullptr || handle->Argument(1) == nullptr) return nullptr;
    return handle;
}

std::optional<std::array<const IrValue*, 2>> BdaSplitHalves(const SpirvEmitterState& state, const IrValue& inst) {
    if (AddressOpcodeInfoOf(inst.Opcode()).access != AddressAccess::Read) return std::nullopt;
    const auto index = inst.Flags<MemoryFlags>().index;
    const auto& memory = state.program.Resources().memoryInfo;
    if (index >= memory.size()) return std::nullopt;
    const auto& info = memory[index];
    if (!info.addressIsFull) {
        const IrValue* handle = BdaReadHandle(state, inst, true);
        if (handle == nullptr) return std::nullopt;
        return std::array<const IrValue*, 2>{handle->Argument(0), handle->Argument(1)};
    }
    if (info.planningOnly || (info.kind != ResourceKind::Flat && info.kind != ResourceKind::Global) || inst.ArgumentCount() < 3u || inst.Argument(1) == nullptr || inst.Argument(2) == nullptr) return std::nullopt;
    return std::array<const IrValue*, 2>{inst.Argument(1), inst.Argument(2)};
}

std::optional<std::pair<std::uint32_t, std::uint32_t>> UserDataBase(const SpirvEmitterState& state, const IrValue& inst) {
    const IrValue* handle = BdaReadHandle(state, inst);
    if (handle == nullptr) return std::nullopt;
    const auto userData = [](const IrValue* value) -> std::optional<std::uint32_t> {
        value = value != nullptr ? value->Resolve() : nullptr;
        if (value == nullptr || value->Opcode() != IrOpcode::GetUserData || value->ArgumentCount() == 0u || value->Argument(0) == nullptr) return std::nullopt;
        return value->Argument(0)->Register().index;
    };
    const auto low = userData(handle->Argument(0));
    const auto high = userData(handle->Argument(1));
    if (!low || !high) return std::nullopt;
    return std::pair{*low, *high};
}

bool ImmediateIs(const IrValue* value, std::uint32_t expected) {
    value = value != nullptr ? value->Resolve() : nullptr;
    return value != nullptr && value->HasImmediate() && value->Type() == IrType::U32 && value->ImmediateU32() == expected;
}

const IrValue* AddCarryOf(const IrValue* value, std::uint32_t component) {
    value = value != nullptr ? value->Resolve() : nullptr;
    if (value == nullptr || value->Opcode() != IrOpcode::CompositeExtractU32x2 || value->ArgumentCount() != 2u || value->Argument(0) == nullptr || !ImmediateIs(value->Argument(1), component)) return nullptr;
    const IrValue* pair = value->Argument(0)->Resolve();
    if (pair == nullptr || pair->Opcode() != IrOpcode::IAddCarry32 || pair->ArgumentCount() != 2u || pair->Argument(0) == nullptr || pair->Argument(1) == nullptr) return nullptr;
    return pair;
}

bool IsCarryOf(const IrValue* term, const IrValue* add) {
    term = term->Resolve();
    if (AddCarryOf(term, 1u) == add) return true;
    if (term->Opcode() != IrOpcode::SelectU32 || term->ArgumentCount() != 3u || term->Argument(0) == nullptr || !ImmediateIs(term->Argument(1), 1u) || !ImmediateIs(term->Argument(2), 0u)) return false;
    const IrValue* condition = term->Argument(0)->Resolve();
    if (condition == nullptr || condition->Opcode() != IrOpcode::INotEqual32 || condition->ArgumentCount() != 2u) return false;
    return (AddCarryOf(condition->Argument(0), 1u) == add && ImmediateIs(condition->Argument(1), 0u)) || (AddCarryOf(condition->Argument(1), 1u) == add && ImmediateIs(condition->Argument(0), 0u));
}

std::optional<std::array<const IrValue*, 2>> AddendsOf(const IrValue* value) {
    if (const IrValue* pair = AddCarryOf(value, 0u)) return std::array<const IrValue*, 2>{pair->Argument(0)->Resolve(), pair->Argument(1)->Resolve()};
    value = value->Resolve();
    if (value->Opcode() == IrOpcode::IAdd32 && value->ArgumentCount() == 2u && value->Argument(0) != nullptr && value->Argument(1) != nullptr) return std::array<const IrValue*, 2>{value->Argument(0)->Resolve(), value->Argument(1)->Resolve()};
    return std::nullopt;
}

bool AddressHalves(const IrValue* low, const IrValue* high) {
    if (low->Opcode() != high->Opcode() || low->ArgumentCount() == 0u || high->ArgumentCount() == 0u || low->Argument(0) == nullptr || high->Argument(0) == nullptr) return false;
    const auto opcode = low->Opcode();
    if (opcode == IrOpcode::GetUserData) return low->Argument(0)->Register().index + 1u == high->Argument(0)->Register().index;
    if (low->ArgumentCount() != 2u || high->ArgumentCount() != 2u) return false;
    if (opcode != IrOpcode::CompositeExtractU32x2 && opcode != IrOpcode::CompositeExtractU32x3 && opcode != IrOpcode::CompositeExtractU32x4) return false;
    if (low->Argument(0)->Resolve() != high->Argument(0)->Resolve()) return false;
    const IrValue* first = low->Argument(1) != nullptr ? low->Argument(1)->Resolve() : nullptr;
    const IrValue* second = high->Argument(1) != nullptr ? high->Argument(1)->Resolve() : nullptr;
    return first != nullptr && second != nullptr && first->HasImmediate() && second->HasImmediate() && first->ImmediateU32() + 1u == second->ImmediateU32();
}

struct BdaSplitAddress {
    const IrValue* baseLow = nullptr;
    const IrValue* baseHigh = nullptr;
    const IrValue* offsetLow = nullptr;
    const IrValue* offsetHigh = nullptr;
};

std::optional<BdaSplitAddress> MatchBdaSplitAddress(const IrValue* low, const IrValue* high) {
    const IrValue* add = AddCarryOf(low, 0u);
    if (add == nullptr) return std::nullopt;
    const auto outer = AddendsOf(high);
    if (!outer) return std::nullopt;
    const IrValue* rest = IsCarryOf((*outer)[1], add) ? (*outer)[0] : IsCarryOf((*outer)[0], add) ? (*outer)[1] : nullptr;
    if (rest == nullptr || ImmediateIs(rest, 0u)) return std::nullopt;
    const std::array<const IrValue*, 2> lows{add->Argument(0)->Resolve(), add->Argument(1)->Resolve()};
    std::vector<const IrValue*> highs;
    if (const auto inner = AddendsOf(rest)) {
        for (const auto* addend : *inner) {
            if (!ImmediateIs(addend, 0u)) highs.push_back(addend);
        }
    }
    if (highs.empty()) highs.push_back(rest);
    for (std::size_t lowIndex = 0; lowIndex < lows.size(); ++lowIndex) {
        for (std::size_t highIndex = 0; highIndex < highs.size(); ++highIndex) {
            if (!AddressHalves(lows[lowIndex], highs[highIndex])) continue;
            return BdaSplitAddress{lows[lowIndex], highs[highIndex], lows[1u - lowIndex], highs.size() == 2u ? highs[1u - highIndex] : nullptr};
        }
    }
    const std::size_t base = lows[0]->Opcode() == IrOpcode::Phi && lows[1]->Opcode() != IrOpcode::Phi ? 1u : 0u;
    return BdaSplitAddress{lows[base], highs.size() == 1u ? highs[0] : rest, lows[1u - base], nullptr};
}

void CollectBdaSplitBases(SpirvEmitterState& state) {
    state.bdaSplitBases.clear();
    state.bdaSplitReads.clear();
    state.bdaSplitPending = 0;
    if (!BdaSplitBasesEnabled() || state.laneCount != 1u) return;
    struct Candidate {
        const IrValue* low = nullptr;
        const IrValue* high = nullptr;
        bool descriptor = false;
        bool pair = false;
        std::vector<std::pair<const IrValue*, BdaSplitAddress>> reads;
    };
    std::vector<Candidate> candidates;
    const bool pairs = BdaSplitBaseMode() >= 2u;
    const auto add = [&](const IrValue* low, const IrValue* high, bool descriptor, bool pair, const IrValue* inst, const BdaSplitAddress& split) {
        auto found = std::find_if(candidates.begin(), candidates.end(), [&](const Candidate& candidate) { return candidate.low == low && candidate.high == high && candidate.descriptor == descriptor; });
        if (found == candidates.end()) found = candidates.insert(candidates.end(), Candidate{low, high, descriptor, pair, {}});
        found->pair = found->pair && pair;
        found->reads.emplace_back(inst, split);
    };
    for (const IrValue* inst : BdaReadSites(state, true)) {
        const auto halves = BdaSplitHalves(state, *inst);
        if (!halves) continue;
        const auto split = MatchBdaSplitAddress((*halves)[0], (*halves)[1]);
        if (split) {
            add(split->baseLow, split->baseHigh, false, false, inst, *split);
            continue;
        }
        const IrValue* low = (*halves)[0] != nullptr ? (*halves)[0]->Resolve() : nullptr;
        const IrValue* high = (*halves)[1] != nullptr ? (*halves)[1]->Resolve() : nullptr;
        if (pairs && low != nullptr && high != nullptr) add(low, high, false, true, inst, BdaSplitAddress{low, high, nullptr, nullptr});
    }
    if (state.instructions.counts[static_cast<std::size_t>(IrOpcode::ImageBvhIntersectRay)] != 0u) {
        for (std::size_t position = 0; position < state.instructions.values.size(); ++position) {
            if (state.instructions.opcodes[position] != IrOpcode::ImageBvhIntersectRay) continue;
            const IrValue* inst = state.instructions.values[position];
            const IrValue* descriptor = inst->ArgumentCount() != 0u && inst->Argument(0) != nullptr ? inst->Argument(0)->Resolve() : nullptr;
            if (descriptor == nullptr || descriptor->Opcode() != IrOpcode::CompositeConstructU32x4 || descriptor->ArgumentCount() < 2u || descriptor->Argument(0) == nullptr || descriptor->Argument(1) == nullptr) continue;
            add(descriptor->Argument(0)->Resolve(), descriptor->Argument(1)->Resolve(), true, false, inst, {});
        }
    }
    std::stable_sort(candidates.begin(), candidates.end(), [](const Candidate& left, const Candidate& right) { return left.reads.size() > right.reads.size(); });
    const bool loops = BdaSplitBaseLoops();
    if (loops) {
        const auto depths = BdaLoopDepths(state);
        const auto weight = [&](const Candidate& candidate) {
            std::uint64_t total = 0;
            for (const auto& read : candidate.reads) {
                const auto found = depths.find(read.first->Parent());
                const auto add = BdaLoopWeight(found != depths.end() ? found->second : 0u);
                total = add > std::numeric_limits<std::uint64_t>::max() - total ? std::numeric_limits<std::uint64_t>::max() : total + add;
            }
            return total;
        };
        std::vector<std::pair<std::uint64_t, Candidate>> weighted;
        weighted.reserve(candidates.size());
        for (auto& candidate : candidates) {
            const auto total = weight(candidate);
            weighted.emplace_back(total, std::move(candidate));
        }
        std::stable_sort(weighted.begin(), weighted.end(), [](const auto& left, const auto& right) { return left.first > right.first; });
        candidates.clear();
        for (auto& entry : weighted) candidates.push_back(std::move(entry.second));
    }
    for (const auto& candidate : candidates) {
        if (state.bdaSplitBases.size() == (loops ? MaxLoopRankedBdaSplitBases : MaxBdaSplitBases)) break;
        const bool elsewhere = std::ranges::any_of(candidate.reads, [&](const auto& read) { return read.first->Parent() != candidate.low->Parent() && read.first->Parent() != candidate.high->Parent(); });
        if (candidate.reads.size() < 2u && (!elsewhere || candidate.pair)) continue;
        const auto index = state.bdaSplitBases.size();
        state.bdaSplitBases.push_back({candidate.low, candidate.high, {}, false, candidate.descriptor});
        for (const auto& [read, split] : candidate.reads) state.bdaSplitReads[read] = {index, split.offsetLow, split.offsetHigh};
    }
    state.bdaSplitPending = state.bdaSplitBases.size();
}

std::uint32_t EmitElectedBdaRange(SpirvEmitterState& state, std::uint32_t type, std::uint32_t zero, const std::function<std::uint32_t()>& search) {
    const auto elected = state.module.AllocateId();
    state.module.AddFunction(spv::OpGroupNonUniformElect, TypeBool(state), elected, ConstantU32(state, spv::ScopeSubgroup));
    const auto before = state.currentLabel;
    const auto electedLabel = state.module.AllocateId();
    const auto merge = state.module.AllocateId();
    state.module.AddFunction(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
    state.module.AddFunction(spv::OpBranchConditional, elected, electedLabel, merge);
    EmitLabel(state, electedLabel);
    const auto found = search();
    const auto electedExit = state.currentLabel;
    state.module.AddFunction(spv::OpBranch, merge);
    EmitLabel(state, merge);
    const auto value = state.module.AllocateId();
    state.module.AddFunction(spv::OpPhi, type, value, found, electedExit, zero, before);
    const auto u64 = TypeScalarU64(state);
    const auto pair = TypeU32Vector(state, 2);
    std::array<std::uint32_t, 3> parts{};
    for (std::uint32_t component = 0; component < parts.size(); ++component) {
        const auto part = state.module.AllocateId();
        state.module.AddFunction(spv::OpCompositeExtract, u64, part, value, component);
        const auto shared = state.module.AllocateId();
        state.module.AddFunction(spv::OpGroupNonUniformBroadcastFirst, pair, shared, ConstantU32(state, spv::ScopeSubgroup), Unary(state, spv::OpBitcast, pair, part));
        parts[component] = Unary(state, spv::OpBitcast, u64, shared);
    }
    const auto result = state.module.AllocateId();
    state.module.AddFunction(spv::OpCompositeConstruct, type, result, parts[0], parts[1], parts[2]);
    return result;
}

std::uint32_t BdaAnchorHolds(SpirvEmitterState& state, const SpirvEmitterState::BdaAnchor& anchor, std::uint32_t low, std::int32_t immediate, std::uint32_t bytes, std::uint32_t& translated) {
    const auto u64 = TypeScalarU64(state);
    const auto boolean = TypeBool(state);
    auto offset = Binary(state, spv::OpIAdd, u64, anchor.offset, Unary(state, spv::OpUConvert, u64, low));
    if (immediate != 0) offset = Binary(state, spv::OpIAdd, u64, offset, BdaConstant(state, static_cast<std::uint64_t>(static_cast<std::int64_t>(immediate))));
    const auto width = BdaConstant(state, bytes);
    const auto fits = Binary(state, spv::OpUGreaterThanEqual, boolean, anchor.size, width);
    const auto inside = Binary(state, spv::OpULessThanEqual, boolean, offset, Binary(state, spv::OpISub, u64, anchor.size, width));
    translated = Binary(state, spv::OpIAdd, u64, anchor.device, offset);
    return Binary(state, spv::OpLogicalAnd, boolean, fits, inside);
}

}

void CollectBdaAnchors(SpirvEmitterState& state) {
    state.bdaAnchors.clear();
    if (!state.program.Info().usesDma || state.bdaProbeFunction == 0) return;
    if (!RuntimeBufferDescriptors::KeepAnchors() && SyncedRuntimeBufferEmission()) return;
    std::vector<std::pair<std::pair<std::uint32_t, std::uint32_t>, std::size_t>> bases;
    for (const IrValue* inst : BdaReadSites(state)) {
        const auto base = UserDataBase(state, *inst);
        if (!base) continue;
        const auto found = std::find_if(bases.begin(), bases.end(), [&](const auto& entry) { return entry.first == *base; });
        if (found != bases.end()) ++found->second;
        else bases.push_back({*base, 1u});
    }
    std::stable_sort(bases.begin(), bases.end(), [](const auto& left, const auto& right) { return left.second > right.second; });
    for (const auto& [base, reads] : bases) {
        if (reads < 2u || state.bdaAnchors.size() == MaxBdaAnchors) break;
        state.bdaAnchors.push_back({base.first, base.second});
    }
    CollectBdaSplitBases(state);
}

bool BdaArenaEnabled() {
    const char* text = std::getenv("APS5_BDA_ARENA");
    return text != nullptr && std::strtoul(text, nullptr, 0) != 0u;
}

bool BdaArenaCounting() {
    const char* text = std::getenv("APS5_BDA_ARENA_COUNT");
    return text != nullptr && std::strtoul(text, nullptr, 0) != 0u;
}

void CountBdaArena(SpirvEmitterState& state, std::uint32_t inside, std::uint32_t hitsWord) {
    if (state.faultBufferVariable == 0u || !BdaArenaCounting()) return;
    const auto u32 = TypeU32(state);
    const auto scope = ConstantU32(state, spv::ScopeDevice);
    const auto relaxed = ConstantU32(state, spv::MemorySemanticsMaskNone);
    const auto one = ConstantU32(state, 1u);
    const auto zero = ConstantU32(state, 0u);
    state.module.AddFunction(spv::OpAtomicIAdd, u32, state.module.AllocateId(), BdaWord(state, state.faultBufferVariable, ConstantU32(state, hitsWord)), scope, relaxed, Select(state, u32, inside, one, zero));
    state.module.AddFunction(spv::OpAtomicIAdd, u32, state.module.AllocateId(), BdaWord(state, state.faultBufferVariable, ConstantU32(state, hitsWord + 1u)), scope, relaxed, Select(state, u32, inside, zero, one));
}

void DefineBdaArena(SpirvEmitterState& state) {
    const auto u64 = TypeScalarU64(state);
    const auto rangeType = state.module.Type(spv::OpTypeVector, u64, 3u);
    const auto zero = BdaConstant(state, 0u);
    const auto empty = state.module.Constant(spv::OpConstantComposite, rangeType, zero, zero, zero);
    state.bdaArenaVariable = state.module.DefineInitializedGlobalVariable(TypePointer(state, spv::StorageClassPrivate, rangeType), spv::StorageClassPrivate, empty);
    state.module.AddName(state.bdaArenaVariable, "bda_arena");
}

void EmitBdaArena(SpirvEmitterState& state) {
    const auto u32 = TypeU32(state);
    const auto u64 = TypeScalarU64(state);
    const auto boolean = TypeBool(state);
    const auto rangeType = state.module.Type(spv::OpTypeVector, u64, 3u);
    const auto zero = BdaConstant(state, 0u);
    const auto empty = state.module.Constant(spv::OpConstantComposite, rangeType, zero, zero, zero);
    const auto length = state.module.AllocateId();
    state.module.AddFunction(spv::OpArrayLength, u32, length, state.bdaPagetableVariable, 0u);
    const auto arena = EmitValueOrDefaultIfCondition(state, Binary(state, spv::OpUGreaterThanEqual, boolean, length, ConstantU32(state, 4u)), rangeType, empty, [&] {
        const auto reserved = BdaLoadWord(state, ConstantU32(state, 3u));
        const auto count = BdaLoadWord(state, ConstantU32(state, 1u));
        auto valid = Binary(state, spv::OpLogicalAnd, boolean, Binary(state, spv::OpINotEqual, boolean, reserved, ConstantU32(state, 0u)), Binary(state, spv::OpULessThanEqual, boolean, reserved, count));
        valid = Binary(state, spv::OpLogicalAnd, boolean, valid, Binary(state, spv::OpIEqual, boolean, BdaLoadWord(state, ConstantU32(state, 0u)), ConstantU32(state, BdaAbi::Version)));
        valid = Binary(state, spv::OpLogicalAnd, boolean, valid, Binary(state, spv::OpIEqual, boolean, BdaLoadWord(state, ConstantU32(state, 2u)), ConstantU32(state, sizeof(BdaAbi::Range))));
        valid = Binary(state, spv::OpLogicalAnd, boolean, valid, Binary(state, spv::OpULessThanEqual, boolean, count, Binary(state, spv::OpShiftRightLogical, u32, Binary(state, spv::OpISub, u32, length, ConstantU32(state, 4u)), ConstantU32(state, 3u))));
        return EmitValueOrDefaultIfCondition(state, valid, rangeType, empty, [&] {
            const auto entry = Binary(state, spv::OpIAdd, u32, ConstantU32(state, 4u), Binary(state, spv::OpIMul, u32, Binary(state, spv::OpISub, u32, reserved, ConstantU32(state, 1u)), ConstantU32(state, 8u)));
            const auto at = [&](std::uint32_t offset) { return Binary(state, spv::OpIAdd, u32, entry, ConstantU32(state, offset)); };
            const auto begin = BdaLoadAddress(state, entry);
            const auto end = BdaLoadAddress(state, at(2u));
            const auto device = BdaLoadAddress(state, at(4u));
            const auto permissions = BdaLoadWord(state, at(6u));
            const auto span = Binary(state, spv::OpISub, u64, end, begin);
            auto usable = Binary(state, spv::OpLogicalAnd, boolean, Binary(state, spv::OpUGreaterThan, boolean, end, begin), Binary(state, spv::OpINotEqual, boolean, device, zero));
            usable = Binary(state, spv::OpLogicalAnd, boolean, usable, Binary(state, spv::OpUGreaterThan, boolean, Binary(state, spv::OpIAdd, u64, device, span), device));
            usable = Binary(state, spv::OpLogicalAnd, boolean, usable, Binary(state, spv::OpULessThanEqual, boolean, end, BdaConstant(state, BdaAnchorAddressLimit)));
            usable = Binary(state, spv::OpLogicalAnd, boolean, usable, Binary(state, spv::OpULessThanEqual, boolean, span, BdaConstant(state, BdaAnchorSpanLimit)));
            usable = Binary(state, spv::OpLogicalAnd, boolean, usable, Binary(state, spv::OpIEqual, boolean, Binary(state, spv::OpBitwiseAnd, u32, permissions, ConstantU32(state, BdaAbi::Read | BdaAbi::Spill)), ConstantU32(state, BdaAbi::Read)));
            const auto range = state.module.AllocateId();
            state.module.AddFunction(spv::OpCompositeConstruct, rangeType, range, Select(state, u64, usable, begin, zero), Select(state, u64, usable, span, zero), Select(state, u64, usable, device, zero));
            return range;
        });
    });
    state.module.AddFunction(spv::OpStore, state.bdaArenaVariable, arena);
}

std::optional<SpirvEmitterState::BdaAnchor> BdaArenaAnchor(SpirvEmitterState& state, std::uint32_t address) {
    if (state.bdaArenaVariable == 0u) return std::nullopt;
    const auto u64 = TypeScalarU64(state);
    const auto arena = state.module.AllocateId();
    state.module.AddFunction(spv::OpLoad, state.module.Type(spv::OpTypeVector, u64, 3u), arena, state.bdaArenaVariable);
    const auto part = [&](std::uint32_t component) {
        const auto value = state.module.AllocateId();
        state.module.AddFunction(spv::OpCompositeExtract, u64, value, arena, component);
        return value;
    };
    SpirvEmitterState::BdaAnchor anchor;
    anchor.offset = Binary(state, spv::OpISub, u64, address, part(0u));
    anchor.size = part(1u);
    anchor.device = part(2u);
    return anchor;
}

bool BdaSplitBasesEnabled() {
    return BdaSplitBaseMode() != 0u;
}

void EmitBdaSplitBases(SpirvValueEmitContext& ctx) {
    auto& state = ctx.state;
    if (state.bdaSplitPending == 0u) return;
    const auto available = [&](const IrValue* value) { return value->HasImmediate() || ctx.definitions.Contains(value); };
    const auto u64 = TypeScalarU64(state);
    for (auto& split : state.bdaSplitBases) {
        if (split.emitted || !available(split.low) || !available(split.high)) continue;
        split.emitted = true;
        --state.bdaSplitPending;
        const auto low = Unary(state, spv::OpUConvert, u64, ctx.Def(split.low));
        const auto highWord = split.descriptor ? Binary(state, spv::OpBitwiseAnd, TypeU32(state), ctx.Def(split.high), ConstantU32(state, 0xffu)) : ctx.Def(split.high);
        const auto high = Unary(state, spv::OpUConvert, u64, highWord);
        auto base = Binary(state, spv::OpBitwiseOr, u64, low, Binary(state, spv::OpShiftLeftLogical, u64, high, BdaConstant(state, 32u)));
        if (split.descriptor) base = Binary(state, spv::OpShiftLeftLogical, u64, base, BdaConstant(state, 8u));
        EmitBdaAnchorRange(state, split.anchor, base, false);
    }
}

std::uint32_t EmitSplitBdaProbe(SpirvValueEmitContext& ctx, const IrValue& inst, std::uint32_t offset, std::uint32_t bytes, const std::function<std::uint32_t()>& probe) {
    auto& state = ctx.state;
    if (state.bdaSplitBases.empty()) return probe();
    const auto found = state.bdaSplitReads.find(&inst);
    if (found == state.bdaSplitReads.end()) return probe();
    const auto& split = state.bdaSplitBases[found->second.base];
    if (!split.emitted || !split.descriptor) return probe();
    const auto u64 = TypeScalarU64(state);
    const auto boolean = TypeBool(state);
    const auto at = Binary(state, spv::OpIAdd, u64, split.anchor.offset, offset);
    const auto width = BdaConstant(state, bytes);
    const auto fits = Binary(state, spv::OpUGreaterThanEqual, boolean, split.anchor.size, width);
    const auto inside = Binary(state, spv::OpULessThanEqual, boolean, at, Binary(state, spv::OpISub, u64, split.anchor.size, width));
    const auto translated = Binary(state, spv::OpIAdd, u64, split.anchor.device, at);
    return EmitValueIfElse(state, Binary(state, spv::OpLogicalAnd, boolean, fits, inside), u64, [&] { return translated; }, probe);
}

std::optional<SpirvEmitterState::BdaAnchor> FindBdaSplitAnchor(SpirvValueEmitContext& ctx, const IrValue& inst) {
    auto& state = ctx.state;
    if (state.bdaSplitBases.empty()) return std::nullopt;
    const auto found = state.bdaSplitReads.find(&inst);
    if (found == state.bdaSplitReads.end()) return std::nullopt;
    const auto& split = state.bdaSplitBases[found->second.base];
    if (!split.emitted || split.descriptor) return std::nullopt;
    if (found->second.offsetLow == nullptr) return split.anchor;
    const auto u64 = TypeScalarU64(state);
    auto offset = Unary(state, spv::OpUConvert, u64, ctx.Def(found->second.offsetLow));
    if (found->second.offsetHigh != nullptr) offset = Binary(state, spv::OpBitwiseOr, u64, offset, Binary(state, spv::OpShiftLeftLogical, u64, Unary(state, spv::OpUConvert, u64, ctx.Def(found->second.offsetHigh)), BdaConstant(state, 32u)));
    auto anchor = split.anchor;
    anchor.offset = Binary(state, spv::OpIAdd, u64, split.anchor.offset, offset);
    return anchor;
}

void EmitBdaAnchorRange(SpirvEmitterState& state, SpirvEmitterState::BdaAnchor& anchor, std::uint32_t base, bool elect) {
    if (state.bdaAnchorFunction == 0) throw std::runtime_error("the BDA anchor search function is missing");
    const auto u64 = TypeScalarU64(state);
    const auto boolean = TypeBool(state);
    const auto rangeType = state.module.Type(spv::OpTypeVector, u64, 3u);
    const auto search = [&] {
        const auto range = state.module.AllocateId();
        state.module.AddFunction(spv::OpFunctionCall, rangeType, range, state.bdaAnchorFunction, base, ConstantU32(state, 1u), ConstantU32(state, 0u));
        return range;
    };
    const auto zero = state.module.Constant(spv::OpConstantComposite, rangeType, BdaConstant(state, 0u), BdaConstant(state, 0u), BdaConstant(state, 0u));
    const auto range = elect && state.requirements.subgroupBallot ? EmitElectedBdaRange(state, rangeType, zero, search) : search();
    const auto extract = [&](std::uint32_t component) {
        const auto value = state.module.AllocateId();
        state.module.AddFunction(spv::OpCompositeExtract, u64, value, range, component);
        return value;
    };
    const auto begin = extract(0u);
    const auto end = extract(1u);
    anchor.device = extract(2u);
    anchor.offset = Binary(state, spv::OpISub, u64, base, begin);
    const auto span = Binary(state, spv::OpISub, u64, end, begin);
    const auto deviceEnd = Binary(state, spv::OpIAdd, u64, anchor.device, span);
    auto usable = Binary(state, spv::OpLogicalAnd, boolean, Binary(state, spv::OpINotEqual, boolean, anchor.device, BdaConstant(state, 0u)), Binary(state, spv::OpUGreaterThan, boolean, deviceEnd, anchor.device));
    usable = Binary(state, spv::OpLogicalAnd, boolean, usable, Binary(state, spv::OpULessThanEqual, boolean, end, BdaConstant(state, BdaAnchorAddressLimit)));
    usable = Binary(state, spv::OpLogicalAnd, boolean, usable, Binary(state, spv::OpULessThanEqual, boolean, span, BdaConstant(state, BdaAnchorSpanLimit)));
    anchor.size = Select(state, u64, usable, span, BdaConstant(state, 0u));
}

void EmitBdaAnchors(SpirvEmitterState& state) {
    if (state.bdaArenaVariable != 0u) EmitBdaArena(state);
    if (state.bdaAnchors.empty()) return;
    const auto u64 = TypeScalarU64(state);
    for (auto& anchor : state.bdaAnchors) {
        const auto low = Unary(state, spv::OpUConvert, u64, EmitGetUserData(state, static_cast<ScalarReg>(anchor.lowRegister)));
        const auto high = Unary(state, spv::OpUConvert, u64, EmitGetUserData(state, static_cast<ScalarReg>(anchor.highRegister)));
        EmitBdaAnchorRange(state, anchor, Binary(state, spv::OpBitwiseOr, u64, low, Binary(state, spv::OpShiftLeftLogical, u64, high, BdaConstant(state, 32u))));
    }
}

const SpirvEmitterState::BdaAnchor* FindBdaAnchor(const SpirvEmitterState& state, const IrValue& inst) {
    if (state.bdaAnchors.empty()) return nullptr;
    const auto base = UserDataBase(state, inst);
    if (!base) return nullptr;
    for (const auto& anchor : state.bdaAnchors) {
        const bool emitted = anchor.size != 0u;
        if (emitted && anchor.lowRegister == base->first && anchor.highRegister == base->second) return &anchor;
    }
    return nullptr;
}

namespace {

std::array<std::uint32_t, 4> EmitDirectOrLookupBdaRead(SpirvEmitterState& state, const IrValue& inst, std::uint32_t direct, std::uint32_t translated, std::uint32_t bits, std::uint32_t dwords, std::uint32_t used, const std::function<std::array<std::uint32_t, 4>()>& lookup) {
    const auto u32 = TypeU32(state);
    const auto u64 = TypeScalarU64(state);
    std::uint32_t first = 0;
    std::uint32_t last = 0;
    std::uint32_t bytes = bits / 8u;
    if (bits == 32u) {
        first = static_cast<std::uint32_t>(std::countr_zero(used));
        last = 31u - static_cast<std::uint32_t>(std::countl_zero(used));
        bytes = (last - first + 1u) * 4u;
    }
    const auto directLabel = state.module.AllocateId();
    const auto lookupLabel = state.module.AllocateId();
    const auto merge = state.module.AllocateId();
    state.module.AddFunction(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
    state.module.AddFunction(spv::OpBranchConditional, direct, directLabel, lookupLabel);
    EmitLabel(state, directLabel);
    std::array<std::uint32_t, 4> directValues{};
    const bool coherent = BdaCoherent(state, inst);
    if (bits == 32u) {
        for (std::uint32_t dword = first; dword <= last; ++dword) {
            if ((used & (1u << dword)) == 0u) continue;
            const auto element = dword == first ? translated : Binary(state, spv::OpIAdd, u64, translated, BdaConstant(state, (dword - first) * 4u));
            const auto pointer = state.module.AllocateId();
            state.module.AddFunction(spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), pointer, element);
            directValues[dword] = state.module.AllocateId();
            if (coherent) state.module.AddFunction(spv::OpAtomicLoad, u32, directValues[dword], pointer, ConstantU32(state, spv::ScopeDevice), ConstantU32(state, 0u));
            else state.module.AddFunction(spv::OpLoad, u32, directValues[dword], pointer, BdaAccessMask(false), 4u);
        }
    } else {
        const auto byteType = state.module.Type(spv::OpTypeInt, 8u, 0u);
        const auto bytePointer = TypePointer(state, spv::StorageClassPhysicalStorageBuffer, byteType);
        auto value = ConstantU32(state, 0u);
        for (std::uint32_t byte = 0; byte < bytes; ++byte) {
            const auto element = byte == 0u ? translated : Binary(state, spv::OpIAdd, u64, translated, BdaConstant(state, byte));
            const auto pointer = state.module.AllocateId();
            state.module.AddFunction(spv::OpConvertUToPtr, bytePointer, pointer, element);
            const auto loaded = state.module.AllocateId();
            state.module.AddFunction(spv::OpLoad, byteType, loaded, pointer, BdaAccessMask(coherent || bits == 16u), 1u);
            value = Binary(state, spv::OpBitwiseOr, u32, value, Binary(state, spv::OpShiftLeftLogical, u32, Unary(state, spv::OpUConvert, u32, loaded), ConstantU32(state, byte * 8u)));
        }
        directValues[0] = value;
    }
    const auto directExit = state.currentLabel;
    state.module.AddFunction(spv::OpBranch, merge);
    EmitLabel(state, lookupLabel);
    const auto lookupValues = lookup();
    const auto lookupExit = state.currentLabel;
    state.module.AddFunction(spv::OpBranch, merge);
    EmitLabel(state, merge);
    std::array<std::uint32_t, 4> values{};
    for (std::uint32_t dword = 0; dword < (bits == 32u ? dwords : 1u); ++dword) {
        if ((used & (1u << dword)) == 0u) {
            values[dword] = ConstantU32(state, 0u);
            continue;
        }
        values[dword] = state.module.AllocateId();
        state.module.AddFunction(spv::OpPhi, u32, values[dword], directValues[dword], directExit, lookupValues[dword], lookupExit);
    }
    return values;
}

}

std::array<std::uint32_t, 4> EmitAnchoredBdaRead(SpirvEmitterState& state, const IrValue& inst, const SpirvEmitterState::BdaAnchor& anchor, std::uint32_t low, std::int32_t immediate, std::uint32_t bits, std::uint32_t dwords, std::uint32_t usedDwords, const std::function<std::array<std::uint32_t, 4>()>& lookup, bool arena) {
    if (bits != 8u && bits != 16u && bits != 32u) throw std::runtime_error("unsupported anchored BDA read width");
    if (bits == 32u && (dwords == 0u || dwords > 4u)) throw std::runtime_error("unsupported anchored BDA read dword count");
    const auto used = bits != 32u ? 1u : usedDwords != 0u ? usedDwords : UsedBdaDwords(inst, dwords);
    if (used == 0u) return lookup();
    const auto boolean = TypeBool(state);
    std::uint32_t first = 0;
    std::uint32_t bytes = bits / 8u;
    if (bits == 32u) {
        first = static_cast<std::uint32_t>(std::countr_zero(used));
        const auto last = 31u - static_cast<std::uint32_t>(std::countl_zero(used));
        bytes = (last - first + 1u) * 4u;
    }
    std::uint32_t translated = 0;
    auto direct = BdaAnchorHolds(state, anchor, low, static_cast<std::int32_t>(static_cast<std::uint32_t>(immediate) + first * 4u), bytes, translated);
    if (bits == 32u) direct = Binary(state, spv::OpLogicalAnd, boolean, direct, Unary(state, spv::OpLogicalNot, boolean, BdaAddressUnaligned(state, translated)));
    if (arena) CountBdaArena(state, direct, BdaAbi::ArenaInlineHitsWord);
    return EmitDirectOrLookupBdaRead(state, inst, direct, translated, bits, dwords, used, lookup);
}

namespace {

constexpr std::uint32_t MaxBdaRangeCacheEntries = 4;

std::uint32_t BdaRangeType(SpirvEmitterState& state) {
    return state.module.Type(spv::OpTypeVector, TypeScalarU64(state), 3u);
}

std::uint32_t BdaRangePart(SpirvEmitterState& state, std::uint32_t range, std::uint32_t component) {
    const auto value = state.module.AllocateId();
    state.module.AddFunction(spv::OpCompositeExtract, TypeScalarU64(state), value, range, component);
    return value;
}

std::uint32_t BdaRangeHolds(SpirvEmitterState& state, std::uint32_t range, std::uint32_t address, std::uint32_t bytes, std::uint32_t& translated) {
    const auto u64 = TypeScalarU64(state);
    const auto boolean = TypeBool(state);
    const auto begin = BdaRangePart(state, range, 0u);
    const auto size = Binary(state, spv::OpISub, u64, BdaRangePart(state, range, 1u), begin);
    const auto offset = Binary(state, spv::OpISub, u64, address, begin);
    const auto width = BdaConstant(state, bytes);
    const auto fits = Binary(state, spv::OpUGreaterThanEqual, boolean, size, width);
    const auto inside = Binary(state, spv::OpULessThanEqual, boolean, offset, Binary(state, spv::OpISub, u64, size, width));
    translated = Binary(state, spv::OpIAdd, u64, BdaRangePart(state, range, 2u), offset);
    return Binary(state, spv::OpLogicalAnd, boolean, fits, inside);
}

}

std::uint32_t DirectBdaEntries() {
    static const std::uint32_t entries = [] {
        const char* text = std::getenv("APS5_DIRECT_BDA");
        if (text == nullptr) return 0u;
        const auto value = std::strtoul(text, nullptr, 0);
        return static_cast<std::uint32_t>(std::min<unsigned long>(value, MaxBdaRangeCacheEntries));
    }();
    return entries;
}

void DefineBdaRangeCache(SpirvEmitterState& state) {
    if (state.bdaRangeCacheEntries == 0u || state.bdaRangeCacheFunction != 0u) return;
    if (state.bdaRangeCacheEntries > MaxBdaRangeCacheEntries) throw std::runtime_error("the BDA range cache holds at most " + std::to_string(MaxBdaRangeCacheEntries) + " entries");
    DefineBdaAnchorFunction(state);
    const auto u32 = TypeU32(state);
    const auto u64 = TypeScalarU64(state);
    const auto boolean = TypeBool(state);
    const auto rangeType = BdaRangeType(state);
    const auto zero = BdaConstant(state, 0u);
    const auto function = state.module.AllocateId();
    state.module.AddName(function, "bda_cache_range");
    state.module.AddFunction(spv::OpFunction, rangeType, function, spv::FunctionControlDontInlineMask, state.module.Type(spv::OpTypeFunction, rangeType, u64, u32));
    const auto address = state.module.AllocateId();
    const auto bytes = state.module.AllocateId();
    state.module.AddFunction(spv::OpFunctionParameter, u64, address);
    state.module.AddFunction(spv::OpFunctionParameter, u32, bytes);
    EmitLabel(state, state.module.AllocateId());
    const auto range = state.module.AllocateId();
    state.module.AddFunction(spv::OpFunctionCall, rangeType, range, state.bdaAnchorFunction, address, bytes, ConstantU32(state, 0u));
    const auto begin = BdaRangePart(state, range, 0u);
    const auto bound = BdaRangePart(state, range, 1u);
    const auto device = BdaRangePart(state, range, 2u);
    const auto deviceEnd = Binary(state, spv::OpIAdd, u64, device, Binary(state, spv::OpISub, u64, bound, begin));
    const auto usable = Binary(state, spv::OpLogicalAnd, boolean, Binary(state, spv::OpINotEqual, boolean, device, zero), Binary(state, spv::OpUGreaterThan, boolean, deviceEnd, device));
    const auto result = state.module.AllocateId();
    state.module.AddFunction(spv::OpCompositeConstruct, rangeType, result, Select(state, u64, usable, begin, zero), Select(state, u64, usable, bound, zero), Select(state, u64, usable, device, zero));
    state.module.AddFunction(spv::OpReturnValue, result);
    state.module.AddFunction(spv::OpFunctionEnd);
    const auto empty = state.module.Constant(spv::OpConstantComposite, rangeType, zero, zero, zero);
    state.bdaRangeCacheVariables.clear();
    for (std::uint32_t entry = 0; entry < state.bdaRangeCacheEntries; ++entry) {
        const auto variable = state.module.DefineInitializedGlobalVariable(TypePointer(state, spv::StorageClassPrivate, rangeType), spv::StorageClassPrivate, empty);
        state.module.AddName(variable, "bda_range_cache");
        state.bdaRangeCacheVariables.push_back(variable);
    }
    state.bdaRangeCacheFunction = function;
}

std::uint32_t EmitCachedBdaPointer(SpirvEmitterState& state, std::uint32_t address, std::uint32_t bytes, std::uint32_t& translated) {
    if (state.bdaRangeCacheFunction == 0u || state.bdaRangeCacheVariables.empty()) throw std::runtime_error("the BDA range cache is missing");
    if (bytes == 0u) throw std::runtime_error("a cached BDA access needs at least one byte");
    const auto u64 = TypeScalarU64(state);
    const auto boolean = TypeBool(state);
    const auto rangeType = BdaRangeType(state);
    std::vector<std::uint32_t> ranges;
    for (const auto variable : state.bdaRangeCacheVariables) {
        const auto range = state.module.AllocateId();
        state.module.AddFunction(spv::OpLoad, rangeType, range, variable);
        ranges.push_back(range);
    }
    std::uint32_t found = 0;
    std::uint32_t cached = 0;
    for (auto range = ranges.rbegin(); range != ranges.rend(); ++range) {
        std::uint32_t device = 0;
        const auto hit = BdaRangeHolds(state, *range, address, bytes, device);
        found = found == 0u ? hit : Binary(state, spv::OpLogicalOr, boolean, hit, found);
        cached = cached == 0u ? device : Select(state, u64, hit, device, cached);
    }
    const auto before = state.currentLabel;
    const auto missLabel = state.module.AllocateId();
    const auto missExit = state.module.AllocateId();
    const auto merge = state.module.AllocateId();
    state.module.AddFunction(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
    state.module.AddFunction(spv::OpBranchConditional, found, merge, missLabel);
    EmitLabel(state, missLabel);
    const auto filled = state.module.AllocateId();
    state.module.AddFunction(spv::OpFunctionCall, rangeType, filled, state.bdaRangeCacheFunction, address, ConstantU32(state, bytes));
    const auto usable = Binary(state, spv::OpINotEqual, boolean, BdaRangePart(state, filled, 1u), BdaRangePart(state, filled, 0u));
    EmitIfCondition(state, usable, [&] {
        for (std::size_t entry = ranges.size() - 1u; entry > 0u; --entry) state.module.AddFunction(spv::OpStore, state.bdaRangeCacheVariables[entry], ranges[entry - 1u]);
        state.module.AddFunction(spv::OpStore, state.bdaRangeCacheVariables[0], filled);
    });
    std::uint32_t filledDevice = 0;
    const auto filledHit = BdaRangeHolds(state, filled, address, bytes, filledDevice);
    state.module.AddFunction(spv::OpBranch, missExit);
    EmitLabel(state, missExit);
    state.module.AddFunction(spv::OpBranch, merge);
    EmitLabel(state, merge);
    const auto direct = state.module.AllocateId();
    state.module.AddFunction(spv::OpPhi, boolean, direct, ConstantBool(state, true), before, filledHit, missExit);
    translated = state.module.AllocateId();
    state.module.AddFunction(spv::OpPhi, u64, translated, cached, before, filledDevice, missExit);
    return direct;
}

std::uint32_t EmitCachedBdaProbe(SpirvEmitterState& state, std::uint32_t address, std::uint32_t bytes, const std::function<std::uint32_t()>& probe) {
    std::uint32_t translated = 0;
    const auto direct = EmitCachedBdaPointer(state, address, bytes, translated);
    return EmitValueIfElse(state, direct, TypeScalarU64(state), [&] { return translated; }, probe);
}

std::array<std::uint32_t, 4> EmitCachedBdaRead(SpirvEmitterState& state, const IrValue& inst, std::uint32_t base, std::int32_t immediate, std::uint32_t bits, std::uint32_t dwords, std::uint32_t usedDwords, const std::function<std::array<std::uint32_t, 4>()>& lookup) {
    if (bits != 8u && bits != 16u && bits != 32u) throw std::runtime_error("unsupported cached BDA read width");
    if (bits == 32u && (dwords == 0u || dwords > 4u)) throw std::runtime_error("unsupported cached BDA read dword count");
    const auto used = bits != 32u ? 1u : usedDwords != 0u ? usedDwords : UsedBdaDwords(inst, dwords);
    if (used == 0u) return lookup();
    const auto u64 = TypeScalarU64(state);
    const auto boolean = TypeBool(state);
    std::uint32_t first = 0;
    std::uint32_t bytes = bits / 8u;
    if (bits == 32u) {
        first = static_cast<std::uint32_t>(std::countr_zero(used));
        const auto last = 31u - static_cast<std::uint32_t>(std::countl_zero(used));
        bytes = (last - first + 1u) * 4u;
    }
    const auto start = static_cast<std::int64_t>(static_cast<std::int32_t>(static_cast<std::uint32_t>(immediate) + first * 4u));
    auto address = base;
    std::uint32_t wraps = 0;
    if (start != 0) {
        const auto magnitude = BdaConstant(state, static_cast<std::uint64_t>(start < 0 ? -start : start));
        address = Binary(state, start < 0 ? spv::OpISub : spv::OpIAdd, u64, base, magnitude);
        wraps = start < 0 ? Binary(state, spv::OpULessThan, boolean, base, magnitude) : Binary(state, spv::OpULessThan, boolean, address, base);
    }
    std::uint32_t translated = 0;
    auto direct = EmitCachedBdaPointer(state, address, bytes, translated);
    if (wraps != 0u) direct = Binary(state, spv::OpLogicalAnd, boolean, direct, Unary(state, spv::OpLogicalNot, boolean, wraps));
    if (bits == 32u) direct = Binary(state, spv::OpLogicalAnd, boolean, direct, Unary(state, spv::OpLogicalNot, boolean, BdaAddressUnaligned(state, translated)));
    return EmitDirectOrLookupBdaRead(state, inst, direct, translated, bits, dwords, used, lookup);
}

std::uint32_t EmitBdaRead(SpirvValueEmitContext& ctx, const IrValue& inst, std::uint32_t address, std::uint32_t bits) {
    auto& state = ctx.state;
    if (bits != 8u && bits != 16u && bits != 32u) ctx.Fail(inst, "unsupported BDA read width");
    if (state.bdaPointerFunction == 0) ctx.Fail(inst, "BDA lookup function is missing");
    if (bits == 32u) return EmitBdaDwordReads(ctx, inst, address, 0u, 1u)[0];
    const auto instruction = BdaInstructionPc(state, inst);
    EmitBdaOverflowCheck(state, address, bits / 8u, instruction);
    return EmitBdaBytes(state, address, bits / 8u, instruction, BdaAccessMask(state, inst));
}

std::uint32_t EmitBdaReadBytes(SpirvValueEmitContext& ctx, const IrValue& inst, std::uint32_t address, std::uint32_t bytes) {
    auto& state = ctx.state;
    if (state.bdaPointerFunction == 0) ctx.Fail(inst, "BDA lookup function is missing");
    const auto instruction = BdaInstructionPc(state, inst);
    const auto u64 = TypeScalarU64(state);
    const auto overflow = Binary(state, spv::OpUGreaterThan, TypeBool(state), address, Binary(state, spv::OpISub, u64, BdaConstant(state, std::numeric_limits<std::uint64_t>::max()), Unary(state, spv::OpUConvert, u64, bytes)));
    EmitIfCondition(state, overflow, [&] { RecordBdaFault(state, address, bytes, instruction, BdaAbi::FaultReason::Overflow); });
    StopBdaInvocationIf(state, overflow);
    return EmitBdaByteLoop(state, address, bytes, instruction, BdaAccessMask(state, inst));
}

void EmitBdaWrite(SpirvValueEmitContext& ctx, const IrValue& inst, std::uint32_t address, std::uint32_t value, std::uint32_t bits) {
    auto& state = ctx.state;
    if (state.bdaWritePointerFunction == 0 || state.bdaNoteWriteFunction == 0) ctx.Fail(inst, "BDA write functions are missing");
    const auto instruction = BdaInstructionPc(state, inst);
    if (bits != 8u && bits != 16u && bits != 32u) ctx.Fail(inst, "unsupported BDA write width");
    const auto storeBytes = [&] {
        EmitBdaOverflowCheck(state, address, bits / 8u, instruction);
        const auto function = state.bdaByteWriteFunctions[BdaCoherent(state, inst)];
        if (function == 0) ctx.Fail(inst, "BDA byte write function is missing");
        state.module.AddFunction(spv::OpFunctionCall, state.module.Type(spv::OpTypeVoid), state.module.AllocateId(), function, address, value, ConstantU32(state, bits / 8u), instruction);
    };
    if (bits != 32u) {
        storeBytes();
        return;
    }
    const auto unaligned = BdaAddressUnaligned(state, address);
    EmitIfCondition(state, unaligned, storeBytes);
    EmitIfCondition(state, Unary(state, spv::OpLogicalNot, TypeBool(state), unaligned), [&] {
        EmitBdaStoreAt(state, address, 4u, TypePhysicalU32Pointer(state), value, instruction, BdaAccessMask(state, inst));
    });
}

void DefineBdaByteWriteFunctions(SpirvEmitterState& state) {
    const auto u32 = TypeU32(state);
    const auto u64 = TypeScalarU64(state);
    const auto voidType = state.module.Type(spv::OpTypeVoid);
    const auto byteType = state.module.Type(spv::OpTypeInt, 8u, 0u);
    const auto bytePointer = TypePointer(state, spv::StorageClassPhysicalStorageBuffer, byteType);
    const auto type = state.module.Type(spv::OpTypeFunction, voidType, u64, u32, u32, u32);
    const auto& memory = state.program.Resources().memoryInfo;
    const bool coherentAccesses = std::any_of(memory.begin(), memory.end(), [](const MemoryInfo& info) { return info.coherent; });
    for (const bool coherent : {false, true}) {
        if (coherent && !coherentAccesses) continue;
        const auto function = state.module.AllocateId();
        state.module.AddName(function, std::string("write_bda_bytes") + (coherent ? "_coherent" : ""));
        state.module.AddFunction(spv::OpFunction, voidType, function, spv::FunctionControlDontInlineMask, type);
        const auto address = state.module.AllocateId();
        const auto value = state.module.AllocateId();
        const auto bytes = state.module.AllocateId();
        const auto instruction = state.module.AllocateId();
        state.module.AddFunction(spv::OpFunctionParameter, u64, address);
        state.module.AddFunction(spv::OpFunctionParameter, u32, value);
        state.module.AddFunction(spv::OpFunctionParameter, u32, bytes);
        state.module.AddFunction(spv::OpFunctionParameter, u32, instruction);
        EmitLabel(state, state.module.AllocateId());
        const auto counter = state.module.AllocateId();
        state.module.AddFunction(spv::OpVariable, TypePointer(state, spv::StorageClassFunction, u32), counter, spv::StorageClassFunction);
        state.module.AddFunction(spv::OpStore, counter, ConstantU32(state, 0u));
        const auto header = state.module.AllocateId();
        const auto body = state.module.AllocateId();
        const auto continuation = state.module.AllocateId();
        const auto merge = state.module.AllocateId();
        state.module.AddFunction(spv::OpBranch, header);
        EmitLabel(state, header);
        const auto byte = state.module.AllocateId();
        state.module.AddFunction(spv::OpLoad, u32, byte, counter);
        const auto pending = Binary(state, spv::OpULessThan, TypeBool(state), byte, bytes);
        state.module.AddFunction(spv::OpLoopMerge, merge, continuation, spv::LoopControlDontUnrollMask);
        state.module.AddFunction(spv::OpBranchConditional, pending, body, merge);
        EmitLabel(state, body);
        const auto guest = Binary(state, spv::OpIAdd, u64, address, Unary(state, spv::OpUConvert, u64, byte));
        const auto shifted = Binary(state, spv::OpShiftRightLogical, u32, value, Binary(state, spv::OpShiftLeftLogical, u32, byte, ConstantU32(state, 3u)));
        EmitBdaStoreAt(state, guest, 1u, bytePointer, Unary(state, spv::OpUConvert, byteType, shifted), instruction, BdaAccessMask(coherent));
        state.module.AddFunction(spv::OpBranch, continuation);
        EmitLabel(state, continuation);
        state.module.AddFunction(spv::OpStore, counter, Binary(state, spv::OpIAdd, u32, byte, ConstantU32(state, 1u)));
        state.module.AddFunction(spv::OpBranch, header);
        EmitLabel(state, merge);
        state.module.AddFunction(spv::OpReturn);
        state.module.AddFunction(spv::OpFunctionEnd);
        state.bdaByteWriteFunctions[coherent] = function;
    }
}

void EmitBdaStore(SpirvValueEmitContext& ctx, const IrValue& inst, std::uint32_t address, std::uint32_t value, std::uint32_t bits) {
    auto& state = ctx.state;
    if (bits != 8u && bits != 16u && bits != 32u) ctx.Fail(inst, "unsupported BDA store width");
    if (state.bdaWritePointerFunction == 0 || state.bdaNoteWriteFunction == 0) ctx.Fail(inst, "BDA write functions are missing");
    const auto instruction = BdaInstructionPc(state, inst);
    const auto storeBytes = [&] {
        const auto function = state.bdaByteWriteFunctions[BdaCoherent(state, inst)];
        if (function == 0) ctx.Fail(inst, "BDA byte write function is missing");
        state.module.AddFunction(spv::OpFunctionCall, state.module.Type(spv::OpTypeVoid), state.module.AllocateId(), function, address, value, ConstantU32(state, bits / 8u), instruction);
    };
    if (bits != 32u) {
        storeBytes();
        return;
    }
    const auto unaligned = BdaAddressUnaligned(state, address);
    EmitIfCondition(state, unaligned, storeBytes);
    EmitIfCondition(state, Unary(state, spv::OpLogicalNot, TypeBool(state), unaligned), [&] {
        EmitBdaStoreAt(state, address, 4u, TypePhysicalU32Pointer(state), value, instruction, BdaAccessMask(state, inst));
    });
}

void EmitBdaDwordWrites(SpirvValueEmitContext& ctx, const IrValue& inst, std::uint32_t address, std::uint32_t offset, std::uint32_t dwords, std::uint32_t value) {
    auto& state = ctx.state;
    if (dwords < 2u || dwords > 4u) ctx.Fail(inst, "unsupported BDA dword store count");
    if (state.bdaWritePointerFunction == 0 || state.bdaNoteWriteFunction == 0) ctx.Fail(inst, "BDA write functions are missing");
    const auto u32 = TypeU32(state);
    const auto u64 = TypeScalarU64(state);
    const auto boolean = TypeBool(state);
    std::array<std::uint32_t, 4> values{};
    std::array<std::uint32_t, 4> addresses{};
    for (std::uint32_t dword = 0; dword < dwords; ++dword) {
        values[dword] = state.module.AllocateId();
        state.module.AddFunction(spv::OpCompositeExtract, u32, values[dword], value, dword);
        addresses[dword] = AddBdaImmediate(ctx, inst, address, static_cast<std::int32_t>(offset + dword * 4u));
    }
    const auto storeDwords = [&] {
        for (std::uint32_t dword = 0; dword < dwords; ++dword) EmitBdaStore(ctx, inst, addresses[dword], values[dword], 32u);
    };
    if (state.bdaWriteProbeFunction == 0) {
        storeDwords();
        return;
    }
    const auto instruction = BdaInstructionPc(state, inst);
    const auto accessMask = BdaAccessMask(state, inst);
    const auto physical = state.module.AllocateId();
    state.module.AddFunction(spv::OpFunctionCall, u64, physical, state.bdaWriteProbeFunction, addresses[0], ConstantU32(state, dwords * 4u), instruction);
    const auto mapped = Binary(state, spv::OpINotEqual, boolean, physical, BdaConstant(state, 0u));
    const auto aligned = Binary(state, spv::OpLogicalAnd, boolean, Unary(state, spv::OpLogicalNot, boolean, BdaAddressUnaligned(state, addresses[0])), Unary(state, spv::OpLogicalNot, boolean, BdaAddressUnaligned(state, physical)));
    const auto wide = Binary(state, spv::OpLogicalAnd, boolean, mapped, aligned);
    const auto wideLabel = state.module.AllocateId();
    const auto dwordLabel = state.module.AllocateId();
    const auto merge = state.module.AllocateId();
    state.module.AddFunction(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
    state.module.AddFunction(spv::OpBranchConditional, wide, wideLabel, dwordLabel);
    EmitLabel(state, wideLabel);
    const auto vectorBytes = dwords == 3u ? 4u : dwords * 4u;
    const auto separate = [&] {
        for (std::uint32_t dword = 0; dword < dwords; ++dword) {
            const auto element = dword == 0u ? physical : Binary(state, spv::OpIAdd, u64, physical, BdaConstant(state, dword * 4u));
            const auto pointer = state.module.AllocateId();
            state.module.AddFunction(spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), pointer, element);
            state.module.AddFunction(spv::OpStore, pointer, values[dword], accessMask, 4u);
        }
    };
    if (dwords == 3u) {
        separate();
    } else {
        const auto vectorAligned = Binary(state, spv::OpIEqual, boolean, Binary(state, spv::OpBitwiseAnd, u64, physical, BdaConstant(state, vectorBytes - 1u)), BdaConstant(state, 0u));
        const auto vectorType = TypeU32Vector(state, dwords);
        const auto vector = state.module.AllocateId();
        if (dwords == 2u) state.module.AddFunction(spv::OpCompositeConstruct, vectorType, vector, values[0], values[1]);
        else state.module.AddFunction(spv::OpCompositeConstruct, vectorType, vector, values[0], values[1], values[2], values[3]);
        EmitIfCondition(state, vectorAligned, [&] {
            const auto pointer = state.module.AllocateId();
            state.module.AddFunction(spv::OpConvertUToPtr, TypePointer(state, spv::StorageClassPhysicalStorageBuffer, vectorType), pointer, physical);
            state.module.AddFunction(spv::OpStore, pointer, vector, accessMask, vectorBytes);
        });
        EmitIfCondition(state, Unary(state, spv::OpLogicalNot, boolean, vectorAligned), separate);
    }
    const auto last = addresses[dwords - 1u];
    state.module.AddFunction(spv::OpFunctionCall, state.module.Type(spv::OpTypeVoid), state.module.AllocateId(), state.bdaNoteWriteFunction, addresses[0]);
    const auto pageShift = BdaConstant(state, BdaAbi::WrittenPageShift);
    const auto crosses = Binary(state, spv::OpINotEqual, boolean, Binary(state, spv::OpShiftRightLogical, u64, addresses[0], pageShift), Binary(state, spv::OpShiftRightLogical, u64, last, pageShift));
    EmitIfCondition(state, crosses, [&] {
        state.module.AddFunction(spv::OpFunctionCall, state.module.Type(spv::OpTypeVoid), state.module.AllocateId(), state.bdaNoteWriteFunction, last);
    });
    state.module.AddFunction(spv::OpBranch, merge);
    EmitLabel(state, dwordLabel);
    const auto entry = state.currentLabel;
    const auto header = state.module.AllocateId();
    const auto body = state.module.AllocateId();
    const auto continuation = state.module.AllocateId();
    const auto loopMerge = state.module.AllocateId();
    const auto index = state.module.AllocateId();
    const auto next = state.module.AllocateId();
    state.module.AddFunction(spv::OpBranch, header);
    EmitLabel(state, header);
    state.module.AddFunction(spv::OpPhi, u32, index, ConstantU32(state, 0u), entry, next, continuation);
    const auto pending = Binary(state, spv::OpULessThan, boolean, index, ConstantU32(state, dwords));
    state.module.AddFunction(spv::OpLoopMerge, loopMerge, continuation, spv::LoopControlDontUnrollMask);
    state.module.AddFunction(spv::OpBranchConditional, pending, body, loopMerge);
    EmitLabel(state, body);
    auto dwordAddress = addresses[0];
    auto dwordValue = values[0];
    for (std::uint32_t dword = 1; dword < dwords; ++dword) {
        const auto chosen = Binary(state, spv::OpIEqual, boolean, index, ConstantU32(state, dword));
        dwordAddress = Select(state, u64, chosen, addresses[dword], dwordAddress);
        dwordValue = Select(state, u32, chosen, values[dword], dwordValue);
    }
    EmitBdaStore(ctx, inst, dwordAddress, dwordValue, 32u);
    state.module.AddFunction(spv::OpBranch, continuation);
    EmitLabel(state, continuation);
    state.module.AddFunction(spv::OpIAdd, u32, next, index, ConstantU32(state, 1u));
    state.module.AddFunction(spv::OpBranch, header);
    EmitLabel(state, loopMerge);
    state.module.AddFunction(spv::OpBranch, merge);
    EmitLabel(state, merge);
}

std::uint32_t EmitBdaAtomic(SpirvValueEmitContext& ctx, const IrValue& inst, std::uint32_t address, std::uint32_t bytes, const std::function<std::uint32_t(std::uint32_t)>& operation) {
    auto& state = ctx.state;
    if (bytes != 4u && bytes != 8u) ctx.Fail(inst, "unsupported BDA atomic width");
    if (state.bdaWritePointerFunction == 0 || state.bdaNoteWriteFunction == 0) ctx.Fail(inst, "BDA write functions are missing");
    const auto instruction = BdaInstructionPc(state, inst);
    const auto type = bytes == 8u ? TypeScalarU64(state) : TypeU32(state);
    const auto zero = bytes == 8u ? BdaConstant(state, 0u) : ConstantU32(state, 0u);
    const auto unaligned = Binary(state, spv::OpINotEqual, TypeBool(state), Binary(state, spv::OpBitwiseAnd, TypeScalarU64(state), address, BdaConstant(state, bytes - 1u)), BdaConstant(state, 0u));
    EmitIfCondition(state, unaligned, [&] { RecordBdaFault(state, address, ConstantU32(state, bytes), instruction, BdaAbi::FaultReason::Unaligned); });
    return EmitValueOrDefaultIfCondition(state, Unary(state, spv::OpLogicalNot, TypeBool(state), unaligned), type, zero, [&] {
        const auto physical = state.module.AllocateId();
        state.module.AddFunction(spv::OpFunctionCall, TypeScalarU64(state), physical, state.bdaWritePointerFunction, address, ConstantU32(state, bytes), instruction);
        return EmitValueOrDefaultIfCondition(state, Binary(state, spv::OpINotEqual, TypeBool(state), physical, BdaConstant(state, 0u)), type, zero, [&] {
            const auto pointer = state.module.AllocateId();
            state.module.AddFunction(spv::OpConvertUToPtr, TypePointer(state, spv::StorageClassPhysicalStorageBuffer, type), pointer, physical);
            const auto old = operation(pointer);
            state.module.AddFunction(spv::OpFunctionCall, state.module.Type(spv::OpTypeVoid), state.module.AllocateId(), state.bdaNoteWriteFunction, address);
            return old;
        });
    });
}

// One probe of the span from the first to the last extracted dword replaces 4 lookups per dword (a
// Bink DC pass spent ~450 dependent table levels per iteration on them). The span is loaded
// dword-wise from the returned device address when it lies in one range and that address is
// 4-aligned; a span crossing ranges (the table is byte-granular, see tests/BdaExecution.cpp), an
// unaligned mirror or a wrapping span falls back to the byte path. That path repeats, per extracted
// dword in order, the address, overflow check and byte lookups of a separate dword load, so every
// fault is recorded exactly as one; the probe records none, and a span it accepts cannot fault.
std::array<std::uint32_t, 4> EmitBdaDwordReads(SpirvValueEmitContext& ctx, const IrValue& inst, std::uint32_t address, std::uint32_t offset, std::uint32_t dwords, bool everyDword, std::uint32_t usedDwords) {
    auto& state = ctx.state;
    if (dwords == 0u || dwords > 4u) ctx.Fail(inst, "unsupported BDA read width");
    if (state.bdaPointerFunction == 0) ctx.Fail(inst, "BDA lookup function is missing");
    const auto instruction = BdaInstructionPc(state, inst);
    const auto used = usedDwords != 0u ? usedDwords : everyDword ? (1u << dwords) - 1u : UsedBdaDwords(inst, dwords);
    const auto isUsed = [&](std::uint32_t dword) { return (used & (1u << dword)) != 0u; };
    std::array<std::uint32_t, 4> values{};
    std::uint32_t first = dwords;
    std::uint32_t last = 0;
    for (std::uint32_t dword = 0; dword < dwords; ++dword) {
        if (!isUsed(dword)) {
            values[dword] = ConstantU32(state, 0u);
            continue;
        }
        first = std::min(first, dword);
        last = dword;
    }
    if (used == 0u) return values;
    std::array<std::uint32_t, 4> addresses{};
    const auto memoryIndex = inst.Flags<MemoryFlags>().index;
    const auto& memoryInfo = state.program.Resources().memoryInfo;
    const bool scalar = memoryIndex < memoryInfo.size() && (memoryInfo[memoryIndex].kind == ResourceKind::ScalarBuffer || memoryInfo[memoryIndex].kind == ResourceKind::ScalarAddress) && !state.program.Metadata().invalidatesCaches;
    const auto dwordAddress = [&](std::uint32_t dword) { return AddBdaImmediate(ctx, inst, address, static_cast<std::int32_t>(offset + dword * 4u)); };
    const auto readBytes = [&](std::array<std::uint32_t, 4>& into) {
        const auto function = state.bdaDwordReadFunctions[state.bdaStopsInvocations][BdaCoherent(state, inst)];
        if (function == 0) ctx.Fail(inst, "BDA dword read function is missing");
        for (std::uint32_t dword = first; dword <= last; ++dword) {
            if (!isUsed(dword)) continue;
            if (dword != first) addresses[dword] = dwordAddress(dword);
            const auto read = state.module.AllocateId();
            state.module.AddFunction(spv::OpFunctionCall, TypeU32Vector(state, 2), read, function, addresses[dword], instruction);
            if (scalar) state.spannedScalarLoads.push_back(read);
            into[dword] = state.module.AllocateId();
            state.module.AddFunction(spv::OpCompositeExtract, TypeU32(state), into[dword], read, 0u);
            if (!state.bdaStopsInvocations) continue;
            const auto stopped = state.module.AllocateId();
            state.module.AddFunction(spv::OpCompositeExtract, TypeU32(state), stopped, read, 1u);
            StopBdaInvocationIf(state, Binary(state, spv::OpINotEqual, TypeBool(state), stopped, ConstantU32(state, 0u)));
        }
    };
    if (state.bdaProbeFunction == 0) {
        addresses[first] = dwordAddress(first);
        readBytes(values);
        return values;
    }
    const auto function = state.bdaSpanReadFunctions[state.bdaStopsInvocations][BdaCoherent(state, inst)];
    if (function == 0) ctx.Fail(inst, "BDA span read function is missing");
    const auto read = state.module.AllocateId();
    state.module.AddFunction(spv::OpFunctionCall, BdaSpanReadResultType(state), read, function, address, ConstantU32(state, offset), ConstantU32(state, used), instruction);
    if (scalar) state.spannedScalarLoads.push_back(read);
    if (state.bdaStopsInvocations) {
        const auto stopped = state.module.AllocateId();
        state.module.AddFunction(spv::OpCompositeExtract, TypeU32(state), stopped, read, 1u);
        StopBdaInvocationIf(state, Binary(state, spv::OpINotEqual, TypeBool(state), stopped, ConstantU32(state, 0u)));
    }
    for (std::uint32_t dword = first; dword <= last; ++dword) {
        if (!isUsed(dword)) continue;
        values[dword] = state.module.AllocateId();
        if (state.bdaStopsInvocations) state.module.AddFunction(spv::OpCompositeExtract, TypeU32(state), values[dword], read, 0u, dword);
        else state.module.AddFunction(spv::OpCompositeExtract, TypeU32(state), values[dword], read, dword);
    }
    return values;
}

}
