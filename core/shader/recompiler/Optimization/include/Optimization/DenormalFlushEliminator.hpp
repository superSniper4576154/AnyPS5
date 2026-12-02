#ifndef CORE_SHADER_RECOMPILIER_OPTIMIZATION_INCLUDE_OPTIMIZATION_DENORMALFLUSHELIMINATOR_HPP
#define CORE_SHADER_RECOMPILIER_OPTIMIZATION_INCLUDE_OPTIMIZATION_DENORMALFLUSHELIMINATOR_HPP

#include "IntermediateRepresentation/IrProgram.hpp"
#include <cstdint>
#include <vector>

namespace ShaderRecompiler {

struct DenormalFlushEliminationStats {
    std::uint32_t removedFlushes = 0;
};

class DenormalFlushEliminator {
public:
    [[nodiscard]] DenormalFlushEliminationStats Eliminate(IrProgram& program, std::vector<IrValue*>* released = nullptr) const;
};

}

#endif
