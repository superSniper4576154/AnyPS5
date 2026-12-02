#include "Optimization/DeadCodeEliminator.hpp"
#include <algorithm>
#include <vector>

namespace ShaderRecompiler {

namespace {

struct PhiMark {
    bool phi = false;
    bool observed = false;
};

}

void DeadCodeEliminator::EliminateUnobservedPhis(IrProgram& program, std::vector<IrValue*>* released) const {
    std::vector<IrValue*> phis;
    IrValueTable<PhiMark> marks;
    for (IrBlock* block : program.BlockOrder()) {
        IrInstructionScanLookahead lookahead(block->Instructions());
        for (IrValue* value : block->Instructions()) {
            lookahead.Advance();
            if (!value->IsPhi()) continue;
            PhiMark& mark = marks[value];
            if (!mark.phi) phis.push_back(value);
            mark.phi = true;
        }
    }
    const auto isPhi = [&](const IrValue* value) {
        const PhiMark* mark = value != nullptr ? marks.Find(value) : nullptr;
        return mark != nullptr && mark->phi;
    };
    std::vector<IrValue*> pending;
    for (IrValue* phi : phis) {
        if (std::ranges::any_of(phi->Uses(), [&](IrValue* user) { return !isPhi(user); })) {
            marks.Find(phi)->observed = true;
            pending.push_back(phi);
        }
    }
    while (!pending.empty()) {
        IrValue* value = pending.back();
        pending.pop_back();
        for (IrValue* argument : value->Arguments()) {
            PhiMark* mark = argument != nullptr ? marks.Find(argument) : nullptr;
            if (mark == nullptr || !mark->phi || mark->observed) continue;
            mark->observed = true;
            pending.push_back(argument);
        }
    }
    std::vector<IrValue*> unobserved;
    for (IrValue* phi : phis) {
        if (marks.Find(phi)->observed) continue;
        unobserved.push_back(phi);
        for (std::size_t index = 0; index < phi->ArgumentCount(); ++index) {
            if (released != nullptr && phi->Argument(index) != nullptr) released->push_back(phi->Argument(index));
            phi->ReplaceArgument(index, nullptr);
        }
    }
    for (IrValue* phi : unobserved) {
        phi->Parent()->RemoveInstruction(phi);
        phi->Invalidate();
    }
}

}
