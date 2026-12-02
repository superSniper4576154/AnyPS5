#ifndef CORE_SHADER_RECOMPILIER_OPTIMIZATION_SRTWALKER_SRTPLANBUILDER_HPP
#define CORE_SHADER_RECOMPILIER_OPTIMIZATION_SRTWALKER_SRTPLANBUILDER_HPP

#include "IntermediateRepresentation/IrProgram.hpp"

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace ShaderRecompiler::Detail {

class PlanBuilder {
public:
    explicit PlanBuilder(IrProgram& program) : _program(program) {}

    void Run();

private:
    struct Patch {
        IrValue* inst = nullptr;
        std::uint32_t slot = 0;
        bool keep = false;
    };

    struct Visit {
        std::uint32_t index = 0;
        bool visiting = false;
        bool visited = false;
    };

    struct Site {
        const IrValue* inst = nullptr;
        IrBlock* block = nullptr;
        IrInstructionList::iterator position;
    };

    void Collect(IrValue* raw, std::uint32_t usePc);
    void Record(IrValue* inst);
    void PatchReads();

    IrProgram& _program;
    std::vector<IrValue*> _visiting;
    IrValueTable<Visit> _visits;
    std::vector<Patch> _patches;
    std::vector<Site> _sites;
    std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> _slotsByOffset;
};

}

#endif
