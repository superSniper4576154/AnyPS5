#include "Optimization/SrtWalker/SrtPlanBuilder.hpp"
#include "Optimization/SrtWalker/SrtDiagnostics.hpp"
#include "Optimization/SrtWalker/SrtInstructionPredicates.hpp"
#include "Optimization/SrtWalker/SrtRuntimeValidator.hpp"

#include "IntermediateRepresentation/IrBuilder.hpp"
#include "RuntimeBufferDescriptors.hpp"

#include <algorithm>
#include <functional>
#include <stdexcept>

namespace ShaderRecompiler::Detail {

namespace {

constexpr std::uint32_t ShapeDepth = 6;

std::uint64_t mixShape(std::uint64_t hash, std::uint64_t value) {
    hash ^= value + 0x9e3779b97f4a7c15ull + (hash << 6u) + (hash >> 2u);
    return hash;
}

std::uint64_t shapeOf(const IrValue* value, std::uint32_t depth) {
    if (value == nullptr) {
        return 0u;
    }
    value = value->Resolve();
    const auto type = static_cast<std::uint64_t>(value->Type());
    if (value->HasImmediate()) {
        return mixShape(mixShape(1u, type), value->ImmediateU64());
    }
    if (value->Type() == IrType::ScalarReg || value->Type() == IrType::VectorReg) {
        return mixShape(2u, type);
    }
    std::uint64_t hash = mixShape(mixShape(mixShape(3u, type), static_cast<std::uint64_t>(value->Opcode())), value->ArgumentCount());
    if (depth == 0u || value->Opcode() == IrOpcode::Phi) {
        return hash;
    }
    for (std::size_t index = 0; index < value->ArgumentCount(); index++) {
        hash = mixShape(hash, shapeOf(value->Argument(index), depth - 1u));
    }
    return hash;
}

bool onlyBufferDescriptorWords(const IrValue& value, std::uint32_t depth) {
    if (!value.HasUses()) return false;
    for (const IrValue* user : value.Uses()) {
        if (user->Opcode() == IrOpcode::GetBufferResource) continue;
        if (user->Opcode() == IrOpcode::Identity && depth < ShapeDepth && onlyBufferDescriptorWords(*user, depth + 1u)) continue;
        return false;
    }
    return true;
}

}

void PlanBuilder::Run() {
    _program.Resources().srtReads.clear();
    _program.Metadata().dynamicReads.clear();
    const bool runtimeBuffers = RuntimeBufferDescriptors::Active();
    std::vector<IrValue*> loads;
    std::vector<IrValue*> deferred;
    for (auto& block : _program.Blocks()) {
        auto& instructions = block->Instructions();
        IrInstructionScanLookahead lookahead(instructions);
        for (auto position = instructions.begin(); position != instructions.end(); ++position) {
            lookahead.Advance();
            IrValue* inst = *position;
            const auto op = inst->Opcode();
            if (op == IrOpcode::LoadAddressU32 || op == IrOpcode::ReadConstBuffer) {
                _sites.push_back({inst, block.get(), position});
                if (op == IrOpcode::LoadAddressU32) loads.push_back(inst);
                const auto flags = inst->Flags<MemoryFlags>();
                if (flags.index < _program.Resources().memoryInfo.size()) {
                    const auto kind = _program.Resources().memoryInfo[flags.index].kind;
                    const bool crosswired = (op == IrOpcode::LoadAddressU32 && kind == ResourceKind::ScalarBuffer) || (op == IrOpcode::ReadConstBuffer && kind == ResourceKind::ScalarAddress);
                    if (crosswired) {
                        Fail(_program.Resources(), flags.pc, std::string(IrOpcodeName(op)) + " has incompatible scalar memory metadata");
                    }
                }
            }
            if (IsDescriptorHandle(inst->Opcode()) && !(runtimeBuffers && inst->Opcode() == IrOpcode::GetBufferResource) && !(runtimeBuffers && RuntimeBufferDescriptors::DeferringAll() && inst->Opcode() == IrOpcode::GetAddressResource)) {
                for (std::size_t index = 0; index < inst->ArgumentCount(); index++) {
                    Collect(inst->Argument(index), 0);
                }
            }
        }
    }
    for (IrValue* inst : loads) {
        if (IsRawRead(_program.Resources(), *inst) && inst->Argument(1)->Resolve()->HasImmediate() && RuntimeValidator(_program.Resources(), RuntimeValueType::Any).Run(inst)) {
            if (runtimeBuffers && (RuntimeBufferDescriptors::DeferringAll() || onlyBufferDescriptorWords(*inst, 0u))) {
                deferred.push_back(inst);
                continue;
            }
            Collect(inst, inst->Flags<MemoryFlags>().pc);
        }
    }
    if (runtimeBuffers) {
        const auto unplanned = std::ranges::count_if(deferred, [&](const IrValue* inst) {
            const Visit* visit = _visits.Find(inst);
            return visit == nullptr || !visit->visited;
        });
        RuntimeBufferDescriptors::Live().deferredLoads.fetch_add(static_cast<std::uint64_t>(unplanned), std::memory_order_relaxed);
    }
    PatchReads();
}

void PlanBuilder::Collect(IrValue* raw, std::uint32_t usePc) {
    struct Frame {
        IrValue* inst = nullptr;
        std::size_t next = 0;
    };
    std::vector<Frame> stack;
    const auto enter = [&](IrValue* candidate) {
        IrValue* inst = candidate->Resolve();
        if (inst->Opcode() == IrOpcode::Void) {
            return;
        }
        Visit& visit = _visits[inst];
        if (visit.visiting) {
            const auto containsPhi = std::any_of(_visiting.begin() + static_cast<std::ptrdiff_t>(visit.index), _visiting.end(), [](IrValue* candidate) { return candidate->Opcode() == IrOpcode::Phi; });
            if (containsPhi) {
                return;
            }
            Fail(_program.Resources(), usePc, "cyclic typed planning value " + std::string(IrOpcodeName(inst->Opcode())) + " without a phi");
        }
        if (visit.visited) {
            return;
        }
        visit.visiting = true;
        visit.index = static_cast<std::uint32_t>(_visiting.size());
        _visiting.push_back(inst);
        stack.push_back({inst, 0});
        for (const IrValue* argument : inst->Arguments()) {
            if (argument != nullptr) PrefetchValue(argument);
        }
    };
    enter(raw);
    while (!stack.empty()) {
        auto& frame = stack.back();
        if (frame.next < frame.inst->ArgumentCount()) {
            IrValue* argument = frame.inst->Argument(frame.next);
            frame.next++;
            enter(argument);
            continue;
        }
        IrValue* inst = frame.inst;
        stack.pop_back();
        _visiting.pop_back();
        Visit& visit = *_visits.Find(inst);
        visit.visiting = false;
        visit.visited = true;
        Record(inst);
    }
}

void PlanBuilder::Record(IrValue* inst) {
    if (!IsRawRead(_program.Resources(), *inst)) {
        return;
    }
    IrValue* offset = inst->Argument(1)->Resolve();
    const auto foldable = offset->HasImmediate() && offset->Type() == IrType::U32 && RuntimeValidator(_program.Resources(), RuntimeValueType::Any).Run(inst);
    if (!foldable) {
        if (std::find(_program.Metadata().dynamicReads.begin(), _program.Metadata().dynamicReads.end(), inst) == _program.Metadata().dynamicReads.end()) {
            _program.Metadata().dynamicReads.push_back(inst);
        }
        return;
    }
    std::vector<std::uint32_t>& sameShape = _slotsByShape[shapeOf(inst, ShapeDepth)];
    for (const std::uint32_t slot : sameShape) {
        if (EquivalentValue(_program.Resources(), inst, _program.Resources().srtReads[slot].value)) {
            _patches.push_back({inst, slot, false});
            return;
        }
    }
    const auto slot = static_cast<std::uint32_t>(_program.Resources().srtReads.size());
    _program.Resources().srtReads.push_back({inst, slot});
    sameShape.push_back(slot);
    _patches.push_back({inst, slot, true});
}

void PlanBuilder::PatchReads() {
    IrBuilder builder(_program);
    if (_patches.empty()) {
        return;
    }
    struct ControlUse {
        const IrValue* value = nullptr;
        IrValue** use = nullptr;
    };
    std::vector<ControlUse> direct;
    std::vector<IrValue**> forwarded;
    for (auto& info : _program.Metadata().blockInfo) {
        for (IrValue** use : {&info.condition, &info.indirectTarget}) {
            if (*use == nullptr) {
                continue;
            }
            if ((*use)->Opcode() == IrOpcode::Identity) {
                forwarded.push_back(use);
            } else {
                direct.push_back({*use, use});
            }
        }
    }
    const std::less<const IrValue*> before;
    std::sort(direct.begin(), direct.end(), [&](const ControlUse& left, const ControlUse& right) { return before(left.value, right.value); });
    std::sort(_sites.begin(), _sites.end(), [&](const Site& left, const Site& right) { return before(left.inst, right.inst); });
    const auto insertBefore = [&](IrBlock* block, const Patch& patch, IrValue& created) {
        const auto site = std::lower_bound(_sites.begin(), _sites.end(), patch.inst, [&](const Site& entry, const IrValue* inst) { return before(entry.inst, inst); });
        if (site == _sites.end() || site->inst != patch.inst || site->block != block || created.Parent() != nullptr) {
            block->InsertInstructionBefore(patch.inst, &created);
            return;
        }
        block->Instructions().insert(site->position, &created);
        created.SetParent(block);
    };
    for (const auto& patch : _patches) {
        IrBlock* block = patch.inst->Parent();
        if (block == nullptr) {
            throw std::runtime_error("SrtWalker::BuildPlan patched value has no parent block");
        }
        builder.SetInsertionPoint(*block);
        IrValue& resource = _program.CreateValue(IrOpcode::GetSrtResource, IrType::SrtResource);
        insertBefore(block, patch, resource);
        IrValue& slotConstant = builder.Constant(patch.slot);
        IrValue& flat = _program.CreateValue(IrOpcode::ReadConst, IrType::U32);
        flat.AddArgument(&resource);
        flat.AddArgument(&slotConstant);
        insertBefore(block, patch, flat);
        patch.inst->ReplaceAllUsesWith(&flat);
        for (auto use = std::lower_bound(direct.begin(), direct.end(), patch.inst, [&](const ControlUse& entry, const IrValue* inst) { return before(entry.value, inst); }); use != direct.end() && use->value == patch.inst; ++use) {
            *use->use = &flat;
        }
        for (IrValue** use : forwarded) {
            if ((*use)->Resolve() == patch.inst) {
                *use = &flat;
            }
        }
        if (patch.keep) {
            const auto memory = patch.inst->Flags<MemoryFlags>().index;
            if (memory < _program.Resources().memoryInfo.size()) {
                _program.Resources().memoryInfo[memory].planningOnly = true;
            }
            const auto& irVal = builder.Emit(IrOpcode::ReferenceU32, IrType::Void, {patch.inst});
        }
    }
}

}
