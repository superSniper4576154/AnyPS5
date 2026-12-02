#include "Optimization/SsaBuilder/SsaRegisterStateCleanup.hpp"

namespace ShaderRecompiler::Detail {

bool IsRegisterStateWrite(IrOpcode opcode) {
    switch (opcode) {
        case IrOpcode::SetScalarRegister:
        case IrOpcode::SetThreadBitScalarRegister:
        case IrOpcode::SetScalarMaskTag:
        case IrOpcode::SetVectorRegister:
        case IrOpcode::SetGotoVariable:
        case IrOpcode::SetScc:
        case IrOpcode::SetExec:
        case IrOpcode::SetExecLo:
        case IrOpcode::SetExecHi:
        case IrOpcode::SetVcc:
        case IrOpcode::SetVccLo:
        case IrOpcode::SetVccHi:
        case IrOpcode::SetM0:
            return true;
        default:
            return false;
    }
}

void RemoveRegisterStatePseudos(std::span<const RegisterStatePseudo> pseudos) {
    for (const RegisterStatePseudo& pseudo : pseudos) {
        IrValue* inst = *pseudo.position;
        if (!IsRegisterStateWrite(inst->Opcode())) continue;
        inst->Invalidate();
        pseudo.block->Instructions().erase(pseudo.position);
        inst->SetParent(nullptr);
    }
}

}
