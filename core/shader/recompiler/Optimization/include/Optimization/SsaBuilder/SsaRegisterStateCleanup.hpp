#ifndef CORE_SHADER_RECOMPILIER_OPTIMIZATION_SSABUILDER_SSAREGISTERSTATECLEANUP_HPP
#define CORE_SHADER_RECOMPILIER_OPTIMIZATION_SSABUILDER_SSAREGISTERSTATECLEANUP_HPP

#include "IntermediateRepresentation/IrOpcode.hpp"

namespace ShaderRecompiler::Detail {

[[nodiscard]] bool IsRegisterStateWrite(IrOpcode opcode);

}

#endif
