#include "IntermediateRepresentation/IrValue.hpp"
#include <algorithm>
#include <bit>
#include <array>
#include <mutex>
#include <stdexcept>

namespace ShaderRecompiler {

namespace {

struct MemoryBlockCache {
    static constexpr std::size_t Limit = 128;
    std::mutex mutex;
    std::array<void*, Limit> blocks{};
    std::size_t count = 0;
};

MemoryBlockCache& memoryBlockCache() {
    static MemoryBlockCache& cache = *new MemoryBlockCache();
    return cache;
}

}

void* AcquireIrMemoryBlock() {
    auto& cache = memoryBlockCache();
    {
        const std::lock_guard lock(cache.mutex);
        if (cache.count != 0) return cache.blocks[--cache.count];
    }
    return ::operator new(IrMemoryBlockBytes, std::align_val_t{IrMemoryBlockAlignment});
}

void ReleaseIrMemoryBlock(void* block) noexcept {
    auto& cache = memoryBlockCache();
    {
        const std::lock_guard lock(cache.mutex);
        if (cache.count != MemoryBlockCache::Limit) {
            cache.blocks[cache.count++] = block;
            return;
        }
    }
    ::operator delete(block, std::align_val_t{IrMemoryBlockAlignment});
}

IrBumpResource::~IrBumpResource() {
    for (const Block& block : blocks) {
        if (block.shared) ReleaseIrMemoryBlock(block.memory);
        else ::operator delete(block.memory, std::align_val_t{block.alignment});
    }
}

void* IrBumpResource::refill(std::size_t bytes, std::size_t alignment) {
    blocks.reserve(blocks.size() + 1u);
    if (bytes > IrMemoryBlockBytes / 8u || alignment > IrMemoryBlockAlignment) {
        void* memory = ::operator new(bytes, std::align_val_t{alignment});
        blocks.push_back({memory, alignment, false});
        return memory;
    }
    std::size_t size = blockBytes == 0 ? 2048u : std::min(blockBytes * 2u, IrMemoryBlockBytes);
    while (size < bytes) size *= 2u;
    const bool shared = size == IrMemoryBlockBytes;
    void* memory = shared ? AcquireIrMemoryBlock() : ::operator new(size, std::align_val_t{IrMemoryBlockAlignment});
    blocks.push_back({memory, IrMemoryBlockAlignment, shared});
    blockBytes = size;
    next = static_cast<std::byte*>(memory) + bytes;
    end = static_cast<std::byte*>(memory) + size;
    return memory;
}

IrNodeResource::~IrNodeResource() {
    for (const Block& block : blocks) {
        if (block.shared) ReleaseIrMemoryBlock(block.memory);
        else ::operator delete(block.memory, std::align_val_t{IrMemoryBlockAlignment});
    }
}

void IrNodeResource::refill() {
    blocks.reserve(blocks.size() + 1u);
    const std::size_t size = blockBytes == 0 ? 2048u : std::min(blockBytes * 2u, IrMemoryBlockBytes);
    const bool shared = size == IrMemoryBlockBytes;
    void* memory = shared ? AcquireIrMemoryBlock() : ::operator new(size, std::align_val_t{IrMemoryBlockAlignment});
    blocks.push_back({memory, shared});
    blockBytes = size;
    next = static_cast<std::byte*>(memory);
    end = next + size / NodeBytes * NodeBytes;
}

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
    const auto matches = [&](std::uint32_t position) { return uses[position].user == user && uses[position].operand == operand; };
    std::uint32_t front = 0;
    std::uint32_t back = operandUses.count;
    while (front != back) {
        std::uint32_t position = --back;
        if (!matches(position)) {
            if (front == back) return;
            position = front++;
            if (!matches(position)) continue;
        }
        operandUses.EraseAt(position);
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
