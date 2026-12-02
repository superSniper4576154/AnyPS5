#include "IntermediateRepresentation/IrValue.hpp"
#include <algorithm>
#include <bit>
#include <stdexcept>

namespace ShaderRecompiler {

IrValue::IrValue(IrOpcode opcode, IrType type, std::uint32_t id, std::pmr::memory_resource* useArena) : opcode(opcode), hasImmediate(false), used(false), type(type), id(id), parent(nullptr), operandUses(IrUseAllocator<IrUse>(useArena)) {
    if (const auto count = IrOpcodeOperandCount(opcode); count > IrOperands::InlineCapacity) arguments.reserve(count, useArena);
}

void IrValue::ReplaceArgument(std::size_t index, IrValue* argument) {
    if (index >= arguments.size()) {
        throw std::out_of_range("IrValue::ReplaceArgument index is out of range");
    }
    IrValue* previous = arguments[index];
    if (previous != nullptr) {
        previous->removeUse(this, index);
    }
    arguments[index] = argument;
    if (argument != nullptr) {
        argument->addUse(IrUse{this, index});
    }
}

void IrValue::removeUse(const IrValue* user, std::size_t operand) {
    const IrUse* uses = operandUses.data();
    for (std::uint32_t position = operandUses.count; position > 0; --position) {
        const IrUse& use = uses[position - 1u];
        if (use.user != user || use.operand != operand) continue;
        operandUses.EraseAt(position - 1u);
        if (operandUses.count == 0) used = false;
        return;
    }
}

void IrValue::ReplaceAllUsesWith(IrValue* replacement) {
    if (replacement == this || !used) {
        return;
    }
    const std::uint32_t count = operandUses.count;
    const IrUse* uses = operandUses.data();
    if (replacement != nullptr) {
        replacement->operandUses.ReserveAdditional(count);
        IrUse* moved = replacement->operandUses.slots() + replacement->operandUses.count;
        for (std::uint32_t index = count; index > 0; --index) {
            const IrUse& use = uses[index - 1u];
            use.user->arguments[use.operand] = replacement;
            *moved++ = use;
        }
        if (replacement->operandUses.count == 0) replacement->used = true;
        replacement->operandUses.count += count;
    } else {
        for (std::uint32_t index = count; index > 0; --index) {
            const IrUse& use = uses[index - 1u];
            use.user->arguments[use.operand] = nullptr;
        }
    }
    operandUses.count = 0;
    used = false;
}

void IrValue::SetImmediateU32(std::uint32_t value) {
    immediateBits = value;
    hasImmediate = true;
}

bool IrValue::MayHaveSideEffects() const {
    return IrOpcodeHasSideEffects(opcode);
}

void IrValue::MoveUsesToHeap() {
    if (operandUses.arena == nullptr) return;
    auto operands = arguments.HeapCopy();
    auto blocks = phiBlocks.HeapCopy();
    IrUse* uses = operandUses.count > IrUseList::InlineCapacity ? static_cast<IrUse*>(::operator new(operandUses.count * sizeof(IrUse))) : nullptr;
    arguments.Adopt(std::move(operands));
    phiBlocks.Adopt(std::move(blocks));
    operandUses.MoveToHeap(uses);
}

void IrValue::SetImmediateU64(std::uint64_t value) {
    immediateBits = value;
    hasImmediate = true;
}

void IrValue::SetImmediateF16Bits(std::uint16_t bits) {
    immediateBits = bits;
    hasImmediate = true;
}

void IrValue::SetImmediateF32(float value) {
    immediateBits = std::bit_cast<std::uint32_t>(value);
    hasImmediate = true;
}

void IrValue::SetImmediateBool(bool value) {
    immediateBits = value ? 1u : 0u;
    hasImmediate = true;
}

void IrValue::SetImmediateU8(std::uint8_t value) {
    immediateBits = value;
    hasImmediate = true;
}

void IrValue::SetImmediateU16(std::uint16_t value) {
    immediateBits = value;
    hasImmediate = true;
}

void IrValue::SetRegister(const GuestRegister& reg) {
    const auto bank = static_cast<std::uint32_t>(reg.bank);
    if (bank > 0xffu) {
        throw std::out_of_range("IrValue::SetRegister bank is out of range");
    }
    registerBank = static_cast<std::uint8_t>(bank);
    registerIndex = reg.index;
}

void IrValue::AddPhiOperand(IrBlock* predecessor, IrValue* value) {
    if (!IsPhi()) {
        throw std::runtime_error("IrValue::AddPhiOperand called on a non-Phi value");
    }
    if (predecessor == nullptr) {
        throw std::invalid_argument("IrValue::AddPhiOperand predecessor cannot be null");
    }
    phiBlocks.push_back(predecessor, operandUses.arena);
    AddArgument(value);
}

void IrValue::ReservePhiOperands(std::size_t count) {
    phiBlocks.reserve(count, operandUses.arena);
    arguments.reserve(count, operandUses.arena);
}

void IrValue::SetDetachedOperands(std::vector<IrValue*> arguments, std::vector<IrBlock*> phiBlocks) {
    if (!this->arguments.empty() || !this->phiBlocks.empty()) {
        throw std::runtime_error("IrValue::SetDetachedOperands called on a value with operands");
    }
    if (IsPhi() ? phiBlocks.size() != arguments.size() : !phiBlocks.empty()) {
        throw std::runtime_error("IrValue::SetDetachedOperands phi blocks do not match the arguments");
    }
    this->arguments.assign(arguments, operandUses.arena);
    this->phiBlocks.assign(phiBlocks, operandUses.arena);
}

void IrValue::SetDetachedOperands(std::span<IrValue* const> arguments) {
    if (!this->arguments.empty() || !this->phiBlocks.empty()) {
        throw std::runtime_error("IrValue::SetDetachedOperands called on a value with operands");
    }
    if (IsPhi() && !arguments.empty()) {
        throw std::runtime_error("IrValue::SetDetachedOperands phi blocks do not match the arguments");
    }
    this->arguments.reserve(arguments.size(), operandUses.arena);
    for (IrValue* argument : arguments) this->arguments.push_back(argument, operandUses.arena);
}

void IrValue::AssignDetachedOperands(std::span<IrValue* const> arguments, std::span<IrBlock* const> phiBlocks) {
    if (!this->arguments.empty() || !this->phiBlocks.empty()) {
        throw std::runtime_error("IrValue::AssignDetachedOperands called on a value with operands");
    }
    if (IsPhi() ? phiBlocks.size() != arguments.size() : !phiBlocks.empty()) {
        throw std::runtime_error("IrValue::AssignDetachedOperands phi blocks do not match the arguments");
    }
    this->arguments.assign(arguments, operandUses.arena);
    this->phiBlocks.assign(phiBlocks, operandUses.arena);
}

void IrValue::Invalidate() {
    if (used) {
        throw std::runtime_error("IrValue::Invalidate called on a value that still has uses");
    }
    for (std::size_t index = 0; index < arguments.size(); index++) {
        ReplaceArgument(index, nullptr);
    }
    phiBlocks.clear();
    opcode = IrOpcode::Unreachable;
}

void IrValue::ReplaceUsesWith(IrValue* replacement, bool preserve) {
    if (replacement == this) {
        return;
    }
    if (preserve) {
        for (std::size_t index = 0; index < arguments.size(); index++) {
            ReplaceArgument(index, nullptr);
        }
        arguments.clear();
        phiBlocks.clear();
        opcode = IrOpcode::Identity;
        AddArgument(replacement);
        return;
    }
    ReplaceAllUsesWith(replacement);
    Invalidate();
}

bool IrValue::operator==(const IrValue& other) const {
    if (this == &other) {
        return true;
    }
    if (opcode != other.opcode || type != other.type || flags != other.flags || hasImmediate != other.hasImmediate) {
        return false;
    }
    if (hasImmediate && immediateBits != other.immediateBits) {
        return false;
    }
    if (registerBank != other.registerBank || registerIndex != other.registerIndex) {
        return false;
    }
    if (arguments.size() != other.arguments.size()) {
        return false;
    }
    for (std::size_t index = 0; index < arguments.size(); index++) {
        if (arguments[index] != other.arguments[index]) {
            return false;
        }
    }
    return true;
}

}
