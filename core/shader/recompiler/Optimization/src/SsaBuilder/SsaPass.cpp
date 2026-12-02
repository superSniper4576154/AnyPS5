#include "Optimization/SsaBuilder/SsaPass.hpp"
#include <algorithm>
#include <cstddef>
#include <vector>

namespace ShaderRecompiler::Detail {

void Pass::Write(Variable variable, IrBlock* block, IrValue* value) {
    std::visit([&](auto tag) { _definitions.Set(*block, tag, value); }, variable);
}

IrValue* Pass::Read(Variable variable, IrBlock* root) {
    if (IrValue* cached = std::visit([&](auto tag) { return _definitions.Get(*root, tag); }, variable)) {
        return cached;
    }
    auto& stack = _reads;
    stack.clear();
    stack.push_back(ReadState{});
    stack.push_back(ReadState{.block = root});
    const auto preparePhi = [&]() {
        auto& state = stack.back();
        const auto& predecessors = state.block->Predecessors();
        if (state.pred == predecessors.size()) {
            IrValue* result = TryRemoveTrivialPhi(*state.phi, variable);
            IrBlock* block = state.block;
            stack.pop_back();
            stack.back().result = result;
            Write(variable, block, result);
            return;
        }
        state.step = ReadStep::PushPhiArgument;
        stack.push_back(ReadState{.block = predecessors[state.pred]});
    };
    do {
        auto& state = stack.back();
        IrBlock* block = state.block;
        switch (state.step) {
            case ReadStep::Start: {
                IrValue* def = std::visit([&](auto tag) { return _definitions.Get(*block, tag); }, variable);
                if (def != nullptr) {
                    stack.pop_back();
                    stack.back().result = def;
                    break;
                } else if (!block->IsSsaSealed()) {
                    IrValue& phi = _program.CreateValue(IrOpcode::Phi, VariableType(variable));
                    block->InsertInstructionBefore(nullptr, &phi);
                    _incompletePhis[block].emplace_back(variable, &phi);
                    state.result = &phi;
                } else if (const auto& predecessors = block->Predecessors(); predecessors.size() == 1) {
                    state.step = ReadStep::SetValue;
                    stack.push_back(ReadState{.block = predecessors.front()});
                    break;
                } else {
                    IrValue& phi = _program.CreateValue(IrOpcode::Phi, VariableType(variable));
                    phi.ReservePhiOperands(predecessors.size());
                    block->InsertInstructionBefore(nullptr, &phi);
                    Write(variable, block, &phi);
                    state.phi = &phi;
                    preparePhi();
                    break;
                }
                [[fallthrough]];
            }
            case ReadStep::SetValue: {
                IrValue* result = state.result;
                Write(variable, block, result);
                stack.pop_back();
                stack.back().result = result;
                break;
            }
            case ReadStep::PushPhiArgument: {
                const auto& predecessors = block->Predecessors();
                state.phi->AddPhiOperand(predecessors[state.pred], state.result);
                state.pred++;
                preparePhi();
                break;
            }
        }
    } while (stack.size() > 1);
    return stack.back().result;
}

void Pass::Seal(IrBlock* block) {
    if (const auto found = _incompletePhis.find(block); found != _incompletePhis.end()) {
        auto phis = std::move(found->second);
        found->second.clear();
        std::stable_sort(phis.begin(), phis.end(), [](const auto& left, const auto& right) { return left.first < right.first; });
        for (std::size_t index = 0; index < phis.size(); ++index) {
            if (index + 1u < phis.size() && phis[index + 1u].first == phis[index].first) continue;
            const auto& irVal = AddPhiOperands(phis[index].first, *phis[index].second, block);
        }
    }
    block->SsaSeal();
}

IrValue* Pass::AddPhiOperands(Variable variable, IrValue& phi, IrBlock* block) {
    phi.ReservePhiOperands(block->Predecessors().size());
    for (IrBlock* predecessor : block->Predecessors()) {
        phi.AddPhiOperand(predecessor, Read(variable, predecessor));
    }
    return TryRemoveTrivialPhi(phi, variable);
}

IrValue* Pass::TryRemoveTrivialPhi(IrValue& phi, Variable variable) {
    IrValue* same = nullptr;
    for (std::size_t index = 0; index < phi.ArgumentCount(); index++) {
        IrValue* operand = phi.Argument(index)->Resolve();
        if (operand == same || operand == &phi) {
            continue;
        }
        if (same != nullptr) {
            return &phi;
        }
        same = operand;
    }
    if (same == nullptr) {
        same = MakeInitialValue(variable);
    }
    std::vector<IrValue*> users;
    for (IrValue* user : phi.Uses()) if (user->IsPhi()) users.push_back(user);
    phi.ReplaceUsesWith(same, true);
    for (IrValue* user : users) {
        if (user->IsPhi()) {
            const auto& irVal = TryRemoveTrivialPhi(*user, variable);
        }
    }
    return same;
}

IrValue* Pass::MakeInitialValue(Variable variable) {
    const IrType type = VariableType(variable);
    IrValue& value = _program.CreateValue(IrOpcode::Void, type);
    if (type == IrType::Bool) {
        value.SetImmediateBool(false);
    } else {
        value.SetImmediateU32(0u);
    }
    return &value;
}

}
