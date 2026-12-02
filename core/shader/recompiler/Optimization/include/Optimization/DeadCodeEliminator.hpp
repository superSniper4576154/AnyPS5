#ifndef CORE_SHADER_RECOMPILIER_OPTIMIZATION_INCLUDE_OPTIMIZATION_DEADCODEELIMINATOR_HPP
#define CORE_SHADER_RECOMPILIER_OPTIMIZATION_INCLUDE_OPTIMIZATION_DEADCODEELIMINATOR_HPP

#include "IntermediateRepresentation/IrProgram.hpp"

#include <span>
#include <vector>

namespace ShaderRecompiler {

class DeadCodeEliminator {
public:
    void Eliminate(IrProgram& program) const;
    void EliminateUnobservedPhis(IrProgram& program, std::vector<IrValue*>* released = nullptr) const;
    void Eliminate(std::span<IrBlock* const> blocks) const;
    void EliminateReleased(IrProgram& program, std::vector<IrValue*>& released) const;
    void RemoveIdentities(IrProgram& program) const;
    void RemoveIdentities(std::span<IrBlock* const> blocks) const;

};

}

#endif
