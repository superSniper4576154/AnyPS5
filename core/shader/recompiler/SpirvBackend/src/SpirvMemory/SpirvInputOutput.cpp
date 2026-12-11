#include "PipelineSpecialization.hpp"
#include "RdnaDecoder/RdnaDescriptorFormat.hpp"
#include "SpirvBackend/SpirvMemory/SpirvInputOutput.hpp"
#include "SpirvBackend/SpirvEmitterHelpers.hpp"
#include "SpirvBackend/SpirvMemory/SpirvTypes.hpp"
#include "SpirvBackend/SpirvMemory/SpirvSubgroup.hpp"
#include "SpirvBackend/SpirvMemory/SpirvBufferAccess.hpp"
#include "SpirvBackend/SpirvMemory/SpirvConstants.hpp"
#include <SpirvBackend/SpirvEmitterInstructions.hpp>
#include <spirv/unified1/spirv.hpp>
#include <stdexcept>
#include <string>
#include <array>
#include <span>
#include <algorithm>

namespace ShaderRecompiler
{
    namespace {

        constexpr std::uint32_t PsInputFlatShade = 0x00000400u;
        constexpr std::uint32_t PixelParameterLimit = 32u;

        bool IsVertexLikeStage(const SpirvEmitterState& state) {
            return StageOf(state) == IrShaderStage::Vertex || StageOf(state) == IrShaderStage::Local;
        }

        std::uint32_t PixelInputLocation(const ShaderPixelInputInfo& info, std::uint32_t input) {
            if (input >= PixelParameterLimit || input >= info.inputNum) {
                FailEmit("pixel interpolator index is out of range");
            }
            if (info.InputIsDefault(input) && (!info.InputIsFp16(input) || info.InputHalfIsDefault(input, true))) {
                FailEmit("pixel input " + std::to_string(input) + " reads a default value, not a parameter");
            }
            return info.InputSlot(input);
        }

        bool PixelInputIsCustom(const ShaderPixelInputInfo& info, std::uint32_t input) {
            return info.InputIsCustom(input);
        }

        bool PixelInputIsFlat(const ShaderPixelInputInfo& info, std::uint32_t input) {
            return input < info.inputNum && input < PixelParameterLimit && (info.interpolatorSettings[input] & PsInputFlatShade) != 0u && !PixelInputIsCustom(info, input);
        }

    }

    namespace {

        template<typename TScan>
        std::vector<FragmentParameter> FragmentParametersFrom(const IrProgram& program, const ShaderStageInputInfo& inputInfo, TScan&& scan) {
            if (inputInfo.pixel == nullptr) FailEmit("pixel input info is missing");
            const auto& pixel = *inputInfo.pixel;
            std::vector<FragmentParameter> result;
            std::array<bool, 32> readsP10{};
            std::array<bool, 32> readsP20{};
            scan([&](const IrValue* instruction) {
                const auto mode = instruction->Argument(2)->Resolve()->ImmediateU32();
                const auto attribute = instruction->Argument(0)->Resolve()->ImmediateU32();
                if (attribute >= readsP10.size()) return;
                readsP10[attribute] = readsP10[attribute] || mode == 0u;
                readsP20[attribute] = readsP20[attribute] || mode == 1u;
            });
            for (const auto& input : program.Info().inputs) {
                if (input.kind != StageInputKind::Parameter) continue;
                const auto location = PixelInputLocation(pixel, input.location);
                const bool flat = PixelInputIsFlat(pixel, input.location) || (input.location < 32u && (program.Metadata().pixelFirstVertexInputs >> input.location & 1u) != 0u);
                const bool flatP10 = flat && !input.perVertex && input.location < readsP10.size() && readsP10[input.location];
                const bool flatP20 = flat && !input.perVertex && input.location < readsP20.size() && readsP20[input.location];
                const bool vertexOrder = input.perVertex && (input.location >= 32u || (program.Metadata().pixelVertexOrderInputs >> input.location & 1u) != 0u);
                const auto existing = std::find_if(result.begin(), result.end(), [&](const auto& parameter) { return parameter.location == location; });
                if (existing != result.end()) {
                    existing->flatP10 = existing->flatP10 || flatP10;
                    existing->flatP20 = existing->flatP20 || flatP20;
                    existing->vertexOrder = existing->vertexOrder || vertexOrder;
                    continue;
                }
                result.push_back({location, location, flat, input.perVertex, PixelInputIsCustom(pixel, input.location), flatP10, vertexOrder, flatP20});
            }
            return result;
        }

    }

    std::vector<FragmentParameter> DescribeFragmentParameters(const IrProgram& program, const ShaderStageInputInfo& inputInfo) {
        return FragmentParametersFrom(program, inputInfo, [&](const auto& visit) {
            for (const auto& block : program.Blocks()) {
                for (const auto* instruction : block->Instructions()) {
                    if (instruction->Opcode() == IrOpcode::GetInterpolationParameter) visit(instruction);
                }
            }
        });
    }

    std::vector<FragmentParameter> DescribeFragmentParameters(const IrProgram& program, const SpirvInstructionIndex& instructions, const ShaderStageInputInfo& inputInfo) {
        return FragmentParametersFrom(program, inputInfo, [&](const auto& visit) {
            instructions.ForEachInStorage(program, {IrOpcode::GetInterpolationParameter}, visit);
        });
    }

    std::uint32_t PixelParameterLocation(const SpirvEmitterState& state, std::uint32_t attr) {
        if (StageOf(state) != IrShaderStage::Pixel) {
            return attr;
        }
        return PixelInputLocation(PixelInfo(state), attr);
    }

    bool PixelParameterIsFlat(const SpirvEmitterState& state, std::uint32_t attr) {
        return StageOf(state) == IrShaderStage::Pixel && (PixelInputIsFlat(PixelInfo(state), attr) || (attr < 32u && (state.program.Metadata().pixelFirstVertexInputs >> attr & 1u) != 0u));
    }

    bool PixelParameterIsCustom(const SpirvEmitterState& state, std::uint32_t attr) {
        return StageOf(state) == IrShaderStage::Pixel && PixelInputIsCustom(PixelInfo(state), attr);
    }

    bool PixelParameterIsDefault(const SpirvEmitterState& state, std::uint32_t attr) {
        return StageOf(state) == IrShaderStage::Pixel && PixelInfo(state).InputIsDefault(attr);
    }

    bool PixelParameterIsLinear(const SpirvEmitterState& state, std::uint32_t attr) {
        const auto& metadata = state.program.Metadata();
        return StageOf(state) == IrShaderStage::Pixel && PixelInfo(state).InputIsLinear(attr, metadata.pixelLinearInputs, metadata.pixelPerspectiveInputs);
    }

    VertexInputScalarKind VertexParameterScalarKind(const SpirvEmitterState& state, std::uint32_t location) {
        if (!IsVertexLikeStage(state)) {
            return VertexInputScalarKind::Float;
        }
        const auto& vertex = VertexInfo(state);
        if (location >= static_cast<std::uint32_t>(ShaderVertexInputInfo::MaxResources) || location >= static_cast<std::uint32_t>(vertex.resourcesNum)) {
            return VertexInputScalarKind::Float;
        }
        const auto numeric = VertexInputNumericClass(vertex.resources[location].Format());
        if (numeric == IrTextureNumericClass::Uint) return VertexInputScalarKind::Uint;
        if (numeric == IrTextureNumericClass::Sint) return VertexInputScalarKind::Sint;
        return VertexInputScalarKind::Float;
    }

    std::uint32_t VertexParameterComponentCount(const SpirvInputBinding& input) {
        return std::clamp(input.componentCount, 1u, 4u);
    }

    std::uint32_t VertexParameterScalarType(SpirvEmitterState& state, VertexInputScalarKind kind) {
        switch (kind) {
        case VertexInputScalarKind::Sint: return TypeI32(state);
        case VertexInputScalarKind::Uint: return TypeU32(state);
        case VertexInputScalarKind::Float: return TypeF32(state);
        }
        FailEmit("vertex input scalar kind is invalid");
    }

    std::uint32_t OutputVariableForExport(const SpirvEmitterState& state, const ExportInfo& exp) {
        if (exp.kind == ExportTargetKind::Position && exp.index == 0) {
            return state.perVertexVariable;
        }
        if (exp.kind == ExportTargetKind::MrtZ) {
            return state.depthVariable;
        }
        const auto expectedKind = exp.kind == ExportTargetKind::Mrt ? StageOutputKind::Mrt : StageOutputKind::Parameter;
        for (const auto& binding : state.outputs) {
            if (binding.kind == expectedKind && binding.index == exp.index) {
                return binding.variableId;
            }
        }
        return 0;
    }

    std::uint32_t InputVariableForKind(const SpirvEmitterState& state, StageInputKind kind) {
        for (const auto& input : state.inputs) {
            if (input.kind == kind) {
                return input.variableId;
            }
        }
        return 0;
    }

    bool OrderedPixelShader(const SpirvEmitterState& state) {
        return state.program.Resources().stage == IrShaderStage::Pixel && state.inputInfo.pixel != nullptr && (state.inputInfo.pixel->psOrderedPixelShader || !state.inputInfo.pixel->merges.empty());
    }

    const SpirvInputBinding* SpirvInputBindingForParameter(const SpirvEmitterState& state, std::uint32_t location) {
        for (const auto& input : state.inputs) {
            if (input.kind == StageInputKind::Parameter && input.location == location) {
                return &input;
            }
        }
        return nullptr;
    }

    std::uint32_t EmitVertexParameterComponentU32(SpirvEmitterState& state, const SpirvInputBinding& input, std::uint32_t component) {
        const auto count = VertexParameterComponentCount(input);
        const auto kind = VertexParameterScalarKind(state, input.location);
        const auto scalarType = VertexParameterScalarType(state, kind);
        const auto raw = state.module.AllocateId();
        if (count == 1u) {
            state.module.AddFunction(spv::OpLoad, scalarType, raw, input.variableId);
        } else {
            const auto pointerType = TypePointer(state, spv::StorageClassInput, scalarType);
            const auto pointer = state.module.AllocateId();
            state.module.AddFunction(spv::OpAccessChain, pointerType, pointer, input.variableId, ConstantU32(state, component));
            state.module.AddFunction(spv::OpLoad, scalarType, raw, pointer);
        }
        if (kind == VertexInputScalarKind::Uint) {
            return raw;
        }
        const auto bits = state.module.AllocateId();
        state.module.AddFunction(spv::OpBitcast, TypeU32(state), bits, raw);
        return bits;
    }

    namespace {

        std::uint32_t RawInputComponentU32(SpirvEmitterState& state, StageInputKind kind, std::uint32_t component) {
            const auto variable = InputVariableForKind(state, kind);
            if (variable == 0) {
                FailEmit("stage input " + std::to_string(static_cast<std::uint32_t>(kind)) + " was not declared");
            }
            const auto pointer = state.module.AllocateId();
            const auto value = state.module.AllocateId();
            state.module.AddFunction(spv::OpAccessChain, TypePointer(state, spv::StorageClassInput, TypeU32(state)), pointer, variable, ConstantU32(state, component));
            state.module.AddFunction(spv::OpLoad, TypeU32(state), value, pointer);
            return value;
        }

        std::uint32_t RawLocalInvocationIndex(SpirvEmitterState& state) {
            const auto variable = InputVariableForKind(state, StageInputKind::LocalInvocationIndex);
            if (variable == 0) {
                FailEmit("LocalInvocationIndex was not declared");
            }
            const auto value = state.module.AllocateId();
            state.module.AddFunction(spv::OpLoad, TypeU32(state), value, variable);
            return value;
        }

        std::array<std::uint32_t, 3> MergedGuestSize(const SpirvEmitterState& state) {
            const auto* workgroup = ShaderWorkgroupInput(state);
            if (workgroup == nullptr) FailEmit("a merged workgroup has no compute workgroup size");
            return {std::max(workgroup->threadsNum[0], 1u), std::max(workgroup->threadsNum[1], 1u), std::max(workgroup->threadsNum[2], 1u)};
        }

        std::uint32_t MergedGuestThreads(const SpirvEmitterState& state) {
            const auto size = MergedGuestSize(state);
            return size[0] * size[1] * size[2];
        }

        std::uint32_t MergedGuestLocalIndex(SpirvEmitterState& state) {
            return EmitBinaryU32(state, spv::OpUMod, RawLocalInvocationIndex(state), ConstantU32(state, MergedGuestThreads(state)));
        }

        std::uint32_t MergedGuestSlot(SpirvEmitterState& state) {
            return EmitBinaryU32(state, spv::OpUDiv, RawLocalInvocationIndex(state), ConstantU32(state, MergedGuestThreads(state)));
        }

        std::uint32_t MergedGroupsPerHost(SpirvEmitterState& state) {
            const auto single = state.module.SpecializationConstant(TypeU32(state), PipelineSpecialization::WorkgroupMergeSingle, 0u);
            const auto merged = state.module.AllocateId();
            state.module.AddFunction(spv::OpIEqual, TypeBool(state), merged, single, ConstantU32(state, 0u));
            return Select(state, TypeU32(state), merged, ConstantU32(state, state.workgroupMerge), ConstantU32(state, 1u));
        }

        std::uint32_t MergedInputComponentU32(SpirvEmitterState& state, StageInputKind kind, std::uint32_t component) {
            const auto size = MergedGuestSize(state);
            const auto local = [&] {
                std::uint32_t divisor = 1u;
                for (std::uint32_t axis = 0; axis < component; ++axis) divisor *= size[axis];
                return EmitBinaryU32(state, spv::OpUMod, EmitBinaryU32(state, spv::OpUDiv, MergedGuestLocalIndex(state), ConstantU32(state, divisor)), ConstantU32(state, size[component]));
            };
            const auto group = [&] {
                const auto raw = RawInputComponentU32(state, StageInputKind::WorkgroupId, component);
                if (component != 0u) return raw;
                return EmitAddU32(state, EmitBinaryU32(state, spv::OpIMul, raw, MergedGroupsPerHost(state)), MergedGuestSlot(state));
            };
            if (kind == StageInputKind::LocalInvocationId) return local();
            if (kind == StageInputKind::WorkgroupId) return group();
            return EmitAddU32(state, EmitBinaryU32(state, spv::OpIMul, group(), ConstantU32(state, size[component])), local());
        }

    }

    std::uint32_t EmitWorkgroupMergeRunning(SpirvEmitterState& state) {
        if (state.workgroupMerge == 0u) FailEmit("a workgroup merge guard was requested without a merge");
        const auto running = state.module.AllocateId();
        state.module.AddFunction(spv::OpULessThan, TypeBool(state), running, MergedGuestSlot(state), MergedGroupsPerHost(state));
        return running;
    }

    std::uint32_t EmitInputComponentU32(SpirvEmitterState& state, StageInputKind kind, std::uint32_t component) {
        if (state.workgroupMerge != 0u && (kind == StageInputKind::WorkgroupId || kind == StageInputKind::LocalInvocationId || kind == StageInputKind::GlobalInvocationId)) {
            if (component >= 3u) FailEmit("a merged workgroup builtin has no component " + std::to_string(component));
            return MergedInputComponentU32(state, kind, component);
        }
        if (state.workgroupMerge != 0u && kind == StageInputKind::LocalInvocationIndex) return MergedGuestLocalIndex(state);
        return RawInputComponentU32(state, kind, component);
    }

    std::uint32_t EmitLocalInvocationIndex(SpirvEmitterState& state) {
        if (state.workgroupMerge != 0u) return MergedGuestLocalIndex(state);
        if (state.spannedWave && !state.spannedAnySubgroup) {
            const auto subgroup = state.module.AllocateId();
            const auto invocation = state.module.AllocateId();
            state.module.AddFunction(spv::OpLoad, TypeU32(state), subgroup, state.subgroupIdVariable);
            state.module.AddFunction(spv::OpLoad, TypeU32(state), invocation, state.subgroupLocalInvocationIdVariable);
            return EmitAddU32(state, EmitBinaryU32(state, spv::OpShiftLeftLogical, subgroup, ConstantU32(state, 5u)), invocation);
        }
        const auto variable = InputVariableForKind(state, StageInputKind::LocalInvocationIndex);
        if (variable == 0) {
            FailEmit("LocalInvocationIndex was not declared");
        }
        const auto value = state.module.AllocateId();
        state.module.AddFunction(spv::OpLoad, TypeU32(state), value, variable);
        if (state.laneCount == 2) {
            const auto waveBase = EmitBinaryU32(state, spv::OpBitwiseAnd, value, ConstantU32(state, ~31u));
            return EmitAddU32(state, EmitAddU32(state, value, waveBase), ConstantU32(state, state.laneHalf * 32));
        }
        return value;
    }
}
