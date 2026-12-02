#ifndef CORE_SHADER_RECOMPILIER_OPTIMIZATION_SSABUILDER_SSAPASS_HPP
#define CORE_SHADER_RECOMPILIER_OPTIMIZATION_SSABUILDER_SSAPASS_HPP

#include "IntermediateRepresentation/IrProgram.hpp"
#include "Optimization/SsaBuilder/SsaDefTable.hpp"
#include "Optimization/SsaBuilder/SsaVariable.hpp"
#include <cstddef>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ShaderRecompiler::Detail {

class Pass {
public:
    explicit Pass(IrProgram& program) : _program(program) {}

    [[nodiscard]] IrValue* Read(Variable variable, IrBlock* root);
    void Write(Variable variable, IrBlock* block, IrValue* value);
    void Seal(IrBlock* block);

private:
    [[nodiscard]] IrValue* AddPhiOperands(Variable variable, IrValue& phi, IrBlock* block);
    [[nodiscard]] IrValue* TryRemoveTrivialPhi(IrValue& phi, Variable variable);
    [[nodiscard]] IrValue* MakeInitialValue(Variable variable);

    enum class ReadStep { Start, SetValue, PushPhiArgument };

    struct ReadState {
        IrBlock* block = nullptr;
        IrValue* result = nullptr;
        IrValue* phi = nullptr;
        std::size_t pred = 0;
        ReadStep step = ReadStep::Start;
    };

    IrProgram& _program;
    DefTable _definitions;
    std::unordered_map<IrBlock*, std::vector<std::pair<Variable, IrValue*>>> _incompletePhis;
    std::vector<ReadState> _reads;
};

}

#endif
