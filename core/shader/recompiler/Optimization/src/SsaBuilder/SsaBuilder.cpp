#include "Optimization/SsaBuilder.hpp"
#include "Optimization/SsaBuilder/SsaInstructionVisitor.hpp"
#include "Optimization/SsaBuilder/SsaPass.hpp"
#include "Optimization/SsaBuilder/SsaRegisterStateCleanup.hpp"

#include <vector>

namespace ShaderRecompiler {

void SsaBuilder::Rewrite(IrProgram& program, std::span<IrBlock* const> blocks) const {
    Detail::Pass pass(program);
    std::vector<Detail::RegisterStatePseudo> pseudos;
    for (IrBlock* block : blocks) {
        auto& instructions = block->Instructions();
        IrInstructionLookahead lookahead(instructions);
        for (auto position = instructions.begin(); position != instructions.end(); ++position) {
            lookahead.Advance();
            IrValue* inst = *position;
            Detail::VisitInstruction(pass, *block, *inst);
            if (Detail::IsRegisterStateWrite(inst->Opcode())) pseudos.push_back({block, position});
        }
    }
    for (IrBlock* block : blocks) {
        pass.Seal(block);
    }
    Detail::RemoveRegisterStatePseudos(pseudos);
}

void SsaBuilder::Rewrite(IrProgram& program) const {
    Rewrite(program, program.BlockOrder());
}

}
