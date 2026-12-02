#include "Optimization/SsaBuilder/SsaDefTable.hpp"
#include <stdexcept>

namespace ShaderRecompiler::Detail {

IrValue* DefTable::Get(IrBlock& block, ScalarReg reg) const {
    const auto index = RegIndex(reg);
    if (index >= NumScalarRegs) {
        throw std::out_of_range("DefTable::Get scalar register index is out of range");
    }
    return block.ssaScalarValues[index];
}

void DefTable::Set(IrBlock& block, ScalarReg reg, IrValue* value) {
    const auto index = RegIndex(reg);
    if (index >= NumScalarRegs) {
        throw std::out_of_range("DefTable::Set scalar register index is out of range");
    }
    block.ssaScalarValues[index] = value;
}

IrValue* DefTable::Get(IrBlock& block, ThreadBitScalarReg variable) const {
    const auto index = RegIndex(variable.reg);
    if (index >= NumScalarRegs) {
        throw std::out_of_range("DefTable::Get thread bit scalar register index is out of range");
    }
    return block.ssaThreadBitScalarValues[index];
}

void DefTable::Set(IrBlock& block, ThreadBitScalarReg variable, IrValue* value) {
    const auto index = RegIndex(variable.reg);
    if (index >= NumScalarRegs) {
        throw std::out_of_range("DefTable::Set thread bit scalar register index is out of range");
    }
    block.ssaThreadBitScalarValues[index] = value;
}

IrValue* DefTable::Get(IrBlock& block, ScalarMaskTag variable) const {
    const auto index = RegIndex(variable.reg);
    if (index >= NumScalarRegs) {
        throw std::out_of_range("DefTable::Get scalar mask tag index is out of range");
    }
    return block.ssaScalarMaskTags[index];
}

void DefTable::Set(IrBlock& block, ScalarMaskTag variable, IrValue* value) {
    const auto index = RegIndex(variable.reg);
    if (index >= NumScalarRegs) {
        throw std::out_of_range("DefTable::Set scalar mask tag index is out of range");
    }
    block.ssaScalarMaskTags[index] = value;
}

IrValue* DefTable::Get(IrBlock& block, VectorReg reg) const {
    return block.ssaVectorValues[RegIndex(reg)];
}

void DefTable::Set(IrBlock& block, VectorReg reg, IrValue* value) {
    block.ssaVectorValues[RegIndex(reg)] = value;
}

IrValue* DefTable::Get(IrBlock& block, GotoVariable variable) const {
    const auto found = _gotoVariables.find(variable.index);
    return found == _gotoVariables.end() ? nullptr : found->second.Get(block);
}

void DefTable::Set(IrBlock& block, GotoVariable variable, IrValue* value) {
    _gotoVariables[variable.index].Set(block, value);
}

IrValue* DefTable::Get(IrBlock& block, SccTag) const {
    return _scc.Get(block);
}

void DefTable::Set(IrBlock& block, SccTag, IrValue* value) {
    _scc.Set(block, value);
}

IrValue* DefTable::Get(IrBlock& block, ExecTag) const {
    return _exec.Get(block);
}

void DefTable::Set(IrBlock& block, ExecTag, IrValue* value) {
    _exec.Set(block, value);
}

IrValue* DefTable::Get(IrBlock& block, ExecLoTag) const {
    return _execLo.Get(block);
}

void DefTable::Set(IrBlock& block, ExecLoTag, IrValue* value) {
    _execLo.Set(block, value);
}

IrValue* DefTable::Get(IrBlock& block, ExecHiTag) const {
    return _execHi.Get(block);
}

void DefTable::Set(IrBlock& block, ExecHiTag, IrValue* value) {
    _execHi.Set(block, value);
}

IrValue* DefTable::Get(IrBlock& block, VccTag) const {
    return _vcc.Get(block);
}

void DefTable::Set(IrBlock& block, VccTag, IrValue* value) {
    _vcc.Set(block, value);
}

IrValue* DefTable::Get(IrBlock& block, VccLoTag) const {
    return _vccLo.Get(block);
}

void DefTable::Set(IrBlock& block, VccLoTag, IrValue* value) {
    _vccLo.Set(block, value);
}

IrValue* DefTable::Get(IrBlock& block, VccHiTag) const {
    return _vccHi.Get(block);
}

void DefTable::Set(IrBlock& block, VccHiTag, IrValue* value) {
    _vccHi.Set(block, value);
}

IrValue* DefTable::Get(IrBlock& block, M0Tag) const {
    return _m0.Get(block);
}

void DefTable::Set(IrBlock& block, M0Tag, IrValue* value) {
    _m0.Set(block, value);
}

}
