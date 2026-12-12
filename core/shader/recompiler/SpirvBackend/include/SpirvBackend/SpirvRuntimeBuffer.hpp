#ifndef CORE_SHADER_RECOMPILER_SPIRVBACKEND_SPIRVRUNTIMEBUFFER_HPP
#define CORE_SHADER_RECOMPILER_SPIRVBACKEND_SPIRVRUNTIMEBUFFER_HPP

#include "SpirvBackend/SpirvEmitterHelpers.hpp"
#include <functional>

namespace ShaderRecompiler {

void PlanFaultCheckDominators(SpirvEmitterState& state, const IrProgram& program);
std::uint64_t LeanBufferSwitches();
bool LeanBufferProgramActive();
std::uint64_t LeanBufferKeyBits(std::uint64_t codeAddress);
class SyncedRuntimeBufferEmissionScope {
public:
    explicit SyncedRuntimeBufferEmissionScope(bool active);
    ~SyncedRuntimeBufferEmissionScope();
    SyncedRuntimeBufferEmissionScope(const SyncedRuntimeBufferEmissionScope&) = delete;
    SyncedRuntimeBufferEmissionScope& operator=(const SyncedRuntimeBufferEmissionScope&) = delete;

private:
    bool previous;
};
bool SyncedRuntimeBufferEmission();
class LeanBufferProgramScope {
public:
    explicit LeanBufferProgramScope(std::uint64_t codeAddress);
    ~LeanBufferProgramScope();
    LeanBufferProgramScope(const LeanBufferProgramScope&) = delete;
    LeanBufferProgramScope& operator=(const LeanBufferProgramScope&) = delete;

private:
    std::uint64_t previous;
};
std::uint32_t EmitRuntimeBufferLoad(SpirvValueEmitContext& context, const IrValue& instruction, std::uint32_t components);
void EmitRuntimeBufferStore(SpirvValueEmitContext& context, const IrValue& instruction, std::uint32_t components);
std::uint32_t EmitRuntimeScalarBufferLoad(SpirvValueEmitContext& context, const IrValue& instruction);
std::uint32_t EmitRuntimeBufferAtomic(SpirvValueEmitContext& context, const IrValue& instruction, std::uint32_t bits, std::uint32_t active, const std::function<std::uint32_t(std::uint32_t)>& operation);
void EmitRuntimeBufferAtomicHalves(SpirvValueEmitContext& context, const IrValue& instruction, std::uint32_t active, const std::function<void(std::uint32_t)>& operation);
std::uint32_t EmitRuntimeBufferAtomicPair(SpirvValueEmitContext& context, const IrValue& instruction, std::uint32_t active, const std::function<std::uint32_t(std::uint32_t, std::uint32_t)>& operation);

}

#endif
