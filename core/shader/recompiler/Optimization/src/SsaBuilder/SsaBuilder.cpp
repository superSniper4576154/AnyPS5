#include "Optimization/SsaBuilder.hpp"
#include "Optimization/SsaBuilder/SsaInstructionVisitor.hpp"
#include "Optimization/SsaBuilder/SsaPass.hpp"
#include "Optimization/SsaBuilder/SsaRegisterStateCleanup.hpp"

namespace ShaderRecompiler {

void SsaBuilder::Rewrite(IrProgram& program, std::span<IrBlock* const> blocks) const {
    Detail::Pass pass(program);
    for (IrBlock* block : blocks) {
        auto& instructions = block->Instructions();
        IrInstructionLookahead lookahead(instructions);
        for (auto position = instructions.begin(); position != instructions.end();) {
            lookahead.Advance();
            IrValue* inst = *position;
            Detail::VisitInstruction(pass, *block, *inst);
            if (!Detail::IsRegisterStateWrite(inst->Opcode())) {
                ++position;
                continue;
            }
            inst->Invalidate();
            position = instructions.erase(position);
            inst->SetParent(nullptr);
        }
    }
    for (IrBlock* block : blocks) {
        pass.Seal(block);
    }
}

void SsaBuilder::Rewrite(IrProgram& program) const {
    Rewrite(program, program.BlockOrder());
}

}
