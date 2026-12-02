#ifndef CORE_SHADER_RECOMPILIER_INTERMEDIATEREPRESENTATION_INCLUDE_INTERMEDIATEREPRESENTATION_IRVALUE_HPP
#define CORE_SHADER_RECOMPILIER_INTERMEDIATEREPRESENTATION_INCLUDE_INTERMEDIATEREPRESENTATION_IRVALUE_HPP

#include "IntermediateRepresentation/IrOpcode.hpp"
#include "IntermediateRepresentation/IrType.hpp"
#include "IntermediateRepresentation/GuestRegister.hpp"
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <memory_resource>
#include <new>
#include <ranges>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ShaderRecompiler {

class IrBlock;
class IrValue;
struct IrUse;

template<typename T>
class IrUseAllocator {
public:
    using value_type = T;
    using propagate_on_container_move_assignment = std::true_type;
    using propagate_on_container_swap = std::true_type;
    IrUseAllocator() noexcept = default;
    explicit IrUseAllocator(std::pmr::memory_resource* arena) noexcept : arena(arena) {}
    template<typename U>
    IrUseAllocator(const IrUseAllocator<U>& other) noexcept : arena(other.Arena()) {}
    T* allocate(std::size_t count) {
        if (arena == nullptr) return std::allocator<T>{}.allocate(count);
        return static_cast<T*>(arena->allocate(count * sizeof(T), alignof(T)));
    }
    void deallocate(T* pointer, std::size_t count) noexcept {
        if (arena == nullptr) std::allocator<T>{}.deallocate(pointer, count);
    }
    [[nodiscard]] std::pmr::memory_resource* Arena() const noexcept { return arena; }
    IrUseAllocator select_on_container_copy_construction() const noexcept { return {}; }
    friend bool operator==(const IrUseAllocator& left, const IrUseAllocator& right) noexcept { return left.arena == right.arena; }

private:
    std::pmr::memory_resource* arena = nullptr;
};

inline constexpr std::size_t IrMemoryBlockBytes = std::size_t{1} << 19u;
inline constexpr std::size_t IrMemoryBlockAlignment = 64;

[[nodiscard]] void* AcquireIrMemoryBlock();
void ReleaseIrMemoryBlock(void* block) noexcept;

class IrBumpResource final : public std::pmr::memory_resource {
public:
    IrBumpResource() = default;
    IrBumpResource(const IrBumpResource&) = delete;
    IrBumpResource& operator=(const IrBumpResource&) = delete;
    ~IrBumpResource() override;

private:
    struct Block {
        void* memory = nullptr;
        std::size_t alignment = 0;
        bool shared = false;
    };

    void* do_allocate(std::size_t bytes, std::size_t alignment) override {
        const auto address = reinterpret_cast<std::uintptr_t>(next);
        const auto aligned = (address + alignment - 1u) & ~(static_cast<std::uintptr_t>(alignment) - 1u);
        if (aligned + bytes > reinterpret_cast<std::uintptr_t>(end) || aligned + bytes < aligned) return refill(bytes, alignment);
        next = reinterpret_cast<std::byte*>(aligned + bytes);
        return reinterpret_cast<void*>(aligned);
    }
    void do_deallocate(void*, std::size_t, std::size_t) override {}
    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override { return this == &other; }
    void* refill(std::size_t bytes, std::size_t alignment);

    std::vector<Block> blocks;
    std::byte* next = nullptr;
    std::byte* end = nullptr;
    std::size_t blockBytes = 0;
};

class IrNodeResource final : public std::pmr::memory_resource {
public:
    IrNodeResource() = default;
    IrNodeResource(const IrNodeResource&) = delete;
    IrNodeResource& operator=(const IrNodeResource&) = delete;
    ~IrNodeResource() override;

    static constexpr std::size_t NodeBytes = 3u * sizeof(void*);

private:
    struct Block {
        void* memory = nullptr;
        bool shared = false;
    };

    void* do_allocate(std::size_t bytes, std::size_t alignment) override {
        if (bytes != NodeBytes || alignment > alignof(void*)) return ::operator new(bytes, std::align_val_t{alignment});
        if (freeNodes != nullptr) {
            void* node = freeNodes;
            freeNodes = *static_cast<void**>(node);
            return node;
        }
        if (next == end) refill();
        void* node = next;
        next += NodeBytes;
        return node;
    }
    void do_deallocate(void* pointer, std::size_t bytes, std::size_t alignment) override {
        if (bytes != NodeBytes || alignment > alignof(void*)) {
            ::operator delete(pointer, std::align_val_t{alignment});
            return;
        }
        *static_cast<void**>(pointer) = freeNodes;
        freeNodes = pointer;
    }
    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override { return this == &other; }
    void refill();

    std::vector<Block> blocks;
    void* freeNodes = nullptr;
    std::byte* next = nullptr;
    std::byte* end = nullptr;
    std::size_t blockBytes = 0;
};

class IrUseArena {
public:
    IrUseArena() = default;
    IrUseArena(IrUseArena&& other) noexcept = default;
    IrUseArena& operator=(IrUseArena&& other) noexcept {
        resource.swap(other.resource);
        return *this;
    }
    std::pmr::memory_resource* Resource() {
        if (resource == nullptr) resource = std::make_unique<IrBumpResource>();
        return resource.get();
    }
    [[nodiscard]] bool Empty() const noexcept { return resource == nullptr; }

private:
    std::unique_ptr<IrBumpResource> resource;
};

struct IrUse {
    IrValue* user = nullptr;
    std::size_t operand = 0;

    bool operator==(const IrUse& other) const { return user == other.user && operand == other.operand; }
};

class IrUseList {
public:
    using value_type = IrUse;
    using size_type = std::size_t;
    using const_iterator = const IrUse*;
    using iterator = const IrUse*;

    static constexpr std::uint32_t InlineCapacity = 1;

    IrUseList() noexcept = default;
    explicit IrUseList(const IrUseAllocator<IrUse>& allocator) noexcept : arena(allocator.Arena()) {}
    IrUseList(std::initializer_list<IrUse> uses) {
        Reserve(uses.size());
        for (const IrUse& use : uses) slots()[count++] = use;
    }
    IrUseList(const IrUseList& other) {
        Reserve(other.count);
        for (const IrUse& use : other) slots()[count++] = use;
    }
    IrUseList(IrUseList&& other) noexcept : storage(other.storage), count(other.count), allocated(other.allocated), arena(other.arena) {
        other.count = 0;
        other.allocated = InlineCapacity;
    }
    IrUseList& operator=(const IrUseList& other) {
        if (this != &other) {
            IrUseList copy(other);
            swap(copy);
        }
        return *this;
    }
    IrUseList& operator=(IrUseList&& other) noexcept {
        swap(other);
        return *this;
    }
    ~IrUseList() {
        if (allocated > InlineCapacity && arena == nullptr) ::operator delete(storage.heap);
    }

    void swap(IrUseList& other) noexcept {
        std::swap(storage, other.storage);
        std::swap(count, other.count);
        std::swap(allocated, other.allocated);
        std::swap(arena, other.arena);
    }

    [[nodiscard]] const IrUse* begin() const { return data(); }
    [[nodiscard]] const IrUse* end() const { return data() + count; }
    [[nodiscard]] const IrUse* data() const { return allocated > InlineCapacity ? storage.heap : &storage.local; }
    [[nodiscard]] std::size_t size() const { return count; }
    [[nodiscard]] bool empty() const { return count == 0; }
    [[nodiscard]] std::size_t capacity() const { return allocated > InlineCapacity ? allocated : 0; }
    [[nodiscard]] const IrUse& operator[](std::size_t index) const { return data()[index]; }
    [[nodiscard]] const IrUse& front() const { return data()[0]; }
    [[nodiscard]] const IrUse& back() const { return data()[count - 1]; }
    [[nodiscard]] IrUseAllocator<IrUse> get_allocator() const noexcept { return IrUseAllocator<IrUse>(arena); }

    friend bool operator==(const IrUseList& left, const IrUseList& right) {
        return left.count == right.count && std::equal(left.begin(), left.end(), right.begin());
    }

private:
    friend class IrValue;

    union Storage {
        constexpr Storage() noexcept : local() {}
        IrUse local;
        IrUse* heap;
    };

    [[nodiscard]] IrUse* slots() { return allocated > InlineCapacity ? storage.heap : &storage.local; }

    void Reserve(std::size_t size) {
        if (size > allocated) grow(std::max<std::size_t>(size, allocated == InlineCapacity ? 4u : std::size_t{allocated} * 2u));
    }
    void ReserveAdditional(std::size_t additional) {
        if (additional > std::size_t{UINT32_MAX} - count) throw std::length_error("IrValue use list is too large");
        Reserve(count + additional);
    }
    void Push(const IrUse& use) {
        if (count == allocated) ReserveAdditional(1);
        slots()[count++] = use;
    }
    void EraseAt(std::uint32_t position) {
        --count;
        if (position == count) return;
        IrUse* uses = slots();
        std::memmove(uses + position, uses + position + 1, (count - position) * sizeof(IrUse));
    }
    void MoveToHeap(IrUse* owned) noexcept {
        if (allocated > InlineCapacity) {
            if (owned != nullptr) {
                std::memcpy(owned, storage.heap, count * sizeof(IrUse));
                storage.heap = owned;
                allocated = count;
            } else {
                const IrUse only = count != 0 ? storage.heap[0] : IrUse{};
                std::construct_at(&storage.local, only);
                allocated = InlineCapacity;
            }
        }
        arena = nullptr;
    }
    void grow(std::size_t size) {
        if (size > UINT32_MAX) throw std::length_error("IrValue use list is too large");
        auto* grown = static_cast<IrUse*>(arena != nullptr ? arena->allocate(size * sizeof(IrUse), alignof(IrUse)) : ::operator new(size * sizeof(IrUse)));
        std::memcpy(grown, slots(), count * sizeof(IrUse));
        if (allocated > InlineCapacity && arena == nullptr) ::operator delete(storage.heap);
        storage.heap = grown;
        allocated = static_cast<std::uint32_t>(size);
    }

    Storage storage;
    std::uint32_t count = 0;
    std::uint32_t allocated = InlineCapacity;
    std::pmr::memory_resource* arena = nullptr;
};

template<typename TPointer, std::size_t TInline>
class IrPointerArray {
public:
    IrPointerArray() = default;
    IrPointerArray(const IrPointerArray&) = delete;
    IrPointerArray& operator=(const IrPointerArray&) = delete;
    ~IrPointerArray() {
        if (allocated > InlineCapacity) delete[] heap;
    }

    void assign(std::span<TPointer const> values, std::pmr::memory_resource* arena) {
        if (allocated > InlineCapacity && allocated != values.size()) {
            if (arena == nullptr) delete[] heap;
            allocated = InlineCapacity;
        }
        count = 0;
        reserve(values.size(), arena);
        for (TPointer value : values) data()[count++] = value;
    }

    void reserve(std::size_t size, std::pmr::memory_resource* arena) {
        if (size > allocated) grow(size, arena);
    }
    void push_back(TPointer value, std::pmr::memory_resource* arena) {
        if (count == allocated) grow(static_cast<std::size_t>(allocated) * 2u, arena);
        data()[count++] = value;
    }
    void clear() {
        count = 0;
    }
    [[nodiscard]] std::unique_ptr<TPointer[]> HeapCopy() const {
        if (allocated <= InlineCapacity) return nullptr;
        std::unique_ptr<TPointer[]> copy(new TPointer[allocated]);
        for (std::uint32_t index = 0; index < count; ++index) copy[index] = heap[index];
        return copy;
    }
    void Adopt(std::unique_ptr<TPointer[]> copy) noexcept {
        if (copy != nullptr) heap = copy.release();
    }
    void Abandon() noexcept {
        allocated = InlineCapacity;
        count = 0;
    }

    static constexpr std::size_t InlineCapacity = TInline;

    [[nodiscard]] std::size_t size() const { return count; }
    [[nodiscard]] std::size_t capacity() const { return allocated; }
    [[nodiscard]] bool empty() const { return count == 0; }
    [[nodiscard]] TPointer const* begin() const { return data(); }
    [[nodiscard]] TPointer const* end() const { return data() + count; }
    [[nodiscard]] TPointer const& operator[](std::size_t index) const { return data()[index]; }
    [[nodiscard]] TPointer& operator[](std::size_t index) { return data()[index]; }
    [[nodiscard]] TPointer at(std::size_t index) const {
        if (index >= count) throw std::out_of_range("IrOperands::at index is out of range");
        return data()[index];
    }
    [[nodiscard]] TPointer front() const { return data()[0]; }
    [[nodiscard]] TPointer back() const { return data()[count - 1]; }

private:
    [[nodiscard]] TPointer const* data() const { return allocated > InlineCapacity ? heap : local; }
    [[nodiscard]] TPointer* data() { return allocated > InlineCapacity ? heap : local; }
    void grow(std::size_t size, std::pmr::memory_resource* arena) {
        auto* grown = arena != nullptr ? static_cast<TPointer*>(arena->allocate(size * sizeof(TPointer), alignof(TPointer))) : new TPointer[size];
        for (std::uint32_t index = 0; index < count; ++index) grown[index] = data()[index];
        if (allocated > InlineCapacity && arena == nullptr) delete[] heap;
        heap = grown;
        allocated = static_cast<std::uint32_t>(size);
    }

    std::uint32_t count = 0;
    std::uint32_t allocated = InlineCapacity;
    union {
        TPointer local[InlineCapacity];
        TPointer* heap;
    };
};

using IrOperands = IrPointerArray<IrValue*, 3>;
using IrPhiBlocks = IrPointerArray<IrBlock*, 2>;

class alignas(64) IrValue {
public:
    IrValue(IrOpcode opcode, IrType type, std::uint32_t id, std::pmr::memory_resource* useArena = nullptr);
    IrValue(const IrValue& other) = delete;
    IrValue& operator=(const IrValue& other) = delete;
    IrValue(IrValue&& other) = delete;
    IrValue& operator=(IrValue&& other) = delete;
    ~IrValue();

    [[nodiscard]] IrOpcode Opcode() const;
    [[nodiscard]] IrType Type() const;
    [[nodiscard]] std::uint32_t Id() const;
    [[nodiscard]] const IrOperands& Arguments() const;
    [[nodiscard]] auto Uses() const;
    [[nodiscard]] IrBlock* Parent() const;
    [[nodiscard]] bool HasImmediate() const;
    [[nodiscard]] std::uint32_t ImmediateU32() const;

    void AddArgument(IrValue* argument);
    void ReplaceArgument(std::size_t index, IrValue* argument);
    void ReplaceAllUsesWith(IrValue* replacement);
    void SetImmediateU32(std::uint32_t value);
    void SetParent(IrBlock* parent);

    template<typename TValue> requires(sizeof(TValue) <= sizeof(std::uint64_t) && std::is_trivially_copyable_v<TValue>)
    [[nodiscard]] TValue Flags() const {
        TValue result{};
        std::memcpy(&result, &flags, sizeof(result));
        return result;
    }

    template<typename TValue> requires(sizeof(TValue) <= sizeof(std::uint64_t) && std::is_trivially_copyable_v<TValue>)
    void SetFlags(TValue value) {
        flags = 0;
        std::memcpy(&flags, &value, sizeof(value));
    }

    [[nodiscard]] bool IsEmpty() const;
    [[nodiscard]] bool IsIdentity() const;
    [[nodiscard]] bool IsPhi() const;
    [[nodiscard]] IrValue* Resolve() const;
    [[nodiscard]] bool MayHaveSideEffects() const;
    [[nodiscard]] bool HasUses() const;
    [[nodiscard]] std::size_t UseCount() const;
    [[nodiscard]] std::size_t ArgumentCount() const;
    [[nodiscard]] std::size_t PhiBlockCount() const;
    [[nodiscard]] IrValue* Argument(std::size_t index) const;
    [[nodiscard]] IrBlock* PhiBlock(std::size_t index) const;
    [[nodiscard]] const IrPhiBlocks& PhiBlocks() const;
    [[nodiscard]] const IrUseList& OperandUses() const;
    void MoveUsesToHeap();
    [[nodiscard]] std::uint64_t ImmediateU64() const;
    [[nodiscard]] std::uint16_t ImmediateF16Bits() const;
    [[nodiscard]] float ImmediateF32() const;
    [[nodiscard]] bool ImmediateBool() const;
    [[nodiscard]] std::uint8_t ImmediateU8() const;
    [[nodiscard]] std::uint16_t ImmediateU16() const;
    [[nodiscard]] GuestRegister Register() const;
    void SetImmediateU64(std::uint64_t value);
    void SetImmediateF16Bits(std::uint16_t bits);
    void SetImmediateF32(float value);
    void SetImmediateBool(bool value);
    void SetImmediateU8(std::uint8_t value);
    void SetImmediateU16(std::uint16_t value);
    void SetRegister(const GuestRegister& reg);
    void AddPhiOperand(IrBlock* predecessor, IrValue* value);
    void ReservePhiOperands(std::size_t count);
    void SetDetachedOperands(std::vector<IrValue*> arguments, std::vector<IrBlock*> phiBlocks);
    void SetDetachedOperands(std::span<IrValue* const> arguments);
    void AssignDetachedOperands(std::span<IrValue* const> arguments, std::span<IrBlock* const> phiBlocks);
    void ReplaceOpcode(IrOpcode opcode);
    void Invalidate();
    void ReplaceUsesWith(IrValue* replacement, bool preserve);
    [[nodiscard]] bool operator==(const IrValue& other) const;

private:
    void addUse(const IrUse& use);
    void removeUse(const IrValue* user, std::size_t operand);

    IrOpcode opcode;
    bool hasImmediate : 1;
    bool used : 1;
    std::uint8_t registerBank = 0;
    IrType type;
    std::uint32_t id;
    std::uint32_t registerIndex = 0;
    std::uint64_t immediateBits = 0;
    std::uint64_t flags = 0;
    IrOperands arguments;
    IrBlock* parent;
    IrUseList operandUses;
    IrPhiBlocks phiBlocks;
};

inline auto IrValue::Uses() const {
    return std::views::transform(operandUses, [](const IrUse& use) { return use.user; });
}

inline IrValue::~IrValue() {
    if (operandUses.arena == nullptr) return;
    arguments.Abandon();
    phiBlocks.Abandon();
}

inline void IrValue::AddArgument(IrValue* argument) {
    arguments.push_back(argument, operandUses.arena);
    if (argument == nullptr) {
        return;
    }
    argument->addUse(IrUse{this, arguments.size() - 1});
}

inline void IrValue::addUse(const IrUse& use) {
    if (operandUses.count == 0) used = true;
    operandUses.Push(use);
}

inline void IrValue::SetParent(IrBlock* parent) {
    this->parent = parent;
}

inline void IrValue::ReplaceOpcode(IrOpcode opcode) {
    this->opcode = opcode;
}

inline std::uint32_t IrValue::Id() const {
    return id;
}

inline const IrOperands& IrValue::Arguments() const {
    return arguments;
}

inline const IrPhiBlocks& IrValue::PhiBlocks() const {
    return phiBlocks;
}

inline const IrUseList& IrValue::OperandUses() const {
    return operandUses;
}

inline IrBlock* IrValue::Parent() const {
    return parent;
}

inline std::uint32_t IrValue::ImmediateU32() const {
    return static_cast<std::uint32_t>(immediateBits);
}

inline bool IrValue::IsPhi() const {
    return opcode == IrOpcode::Phi;
}

inline bool IrValue::HasUses() const {
    return used;
}

inline std::size_t IrValue::UseCount() const {
    return operandUses.size();
}

inline IrOpcode IrValue::Opcode() const {
    return opcode;
}

inline IrType IrValue::Type() const {
    return type;
}

inline bool IrValue::HasImmediate() const {
    return hasImmediate;
}

inline bool IrValue::IsIdentity() const {
    return opcode == IrOpcode::Identity;
}

inline std::size_t IrValue::ArgumentCount() const {
    return arguments.size();
}

inline IrValue* IrValue::Argument(std::size_t index) const {
    if (index >= arguments.size()) {
        throw std::out_of_range("IrValue::Argument index is out of range");
    }
    return arguments[index];
}

inline IrValue* IrValue::Resolve() const {
    const IrValue* current = this;
    while (current->IsIdentity()) {
        if (current->arguments.empty() || current->arguments.front() == nullptr) {
            throw std::runtime_error("IrValue::Resolve encountered a malformed Identity value");
        }
        current = current->arguments.front();
    }
    return const_cast<IrValue*>(current);
}

inline bool IrValue::IsEmpty() const {
    return opcode == IrOpcode::Void;
}

inline std::size_t IrValue::PhiBlockCount() const {
    return phiBlocks.size();
}

inline IrBlock* IrValue::PhiBlock(std::size_t index) const {
    if (index >= phiBlocks.size()) {
        throw std::out_of_range("IrValue::PhiBlock index is out of range");
    }
    return phiBlocks[index];
}

inline std::uint64_t IrValue::ImmediateU64() const {
    return immediateBits;
}

inline std::uint16_t IrValue::ImmediateF16Bits() const {
    return static_cast<std::uint16_t>(immediateBits);
}

inline float IrValue::ImmediateF32() const {
    return std::bit_cast<float>(static_cast<std::uint32_t>(immediateBits));
}

inline bool IrValue::ImmediateBool() const {
    return immediateBits != 0u;
}

inline std::uint8_t IrValue::ImmediateU8() const {
    return static_cast<std::uint8_t>(immediateBits);
}

inline std::uint16_t IrValue::ImmediateU16() const {
    return static_cast<std::uint16_t>(immediateBits);
}

inline GuestRegister IrValue::Register() const {
    return {static_cast<RegisterBank>(registerBank), registerIndex};
}

inline void PrefetchValue(const IrValue* value) {
    const char* bytes = reinterpret_cast<const char*>(value);
    __builtin_prefetch(bytes);
    __builtin_prefetch(bytes + 64);
    if (sizeof(IrValue) > 128) __builtin_prefetch(bytes + sizeof(IrValue) - 1);
}

template<typename TEntry>
class IrValueTable {
public:
    [[nodiscard]] TEntry& operator[](const IrValue* value) {
        if ((used + 1u) * 2u > slots.size()) grow();
        for (std::size_t index = slotOf(value);; index = (index + 1u) & (slots.size() - 1u)) {
            Slot& slot = slots[index];
            if (slot.key == value) return slot.entry;
            if (slot.key == nullptr) {
                slot.key = value;
                ++used;
                return slot.entry;
            }
        }
    }

    [[nodiscard]] TEntry* Find(const IrValue* value) {
        if (used == 0u) return nullptr;
        for (std::size_t index = slotOf(value);; index = (index + 1u) & (slots.size() - 1u)) {
            Slot& slot = slots[index];
            if (slot.key == value) return &slot.entry;
            if (slot.key == nullptr) return nullptr;
        }
    }

private:
    struct Slot {
        const IrValue* key = nullptr;
        TEntry entry{};
    };

    [[nodiscard]] std::size_t slotOf(const IrValue* value) const {
        return static_cast<std::size_t>(((reinterpret_cast<std::uintptr_t>(value) >> 3u) * 0x9e3779b97f4a7c15ull) >> shift);
    }

    void grow() {
        std::vector<Slot> previous(std::max<std::size_t>(slots.size() * 2u, 64u));
        previous.swap(slots);
        shift = 64u - static_cast<std::uint32_t>(std::countr_zero(slots.size()));
        for (Slot& slot : previous) {
            if (slot.key == nullptr) continue;
            for (std::size_t index = slotOf(slot.key);; index = (index + 1u) & (slots.size() - 1u)) {
                if (slots[index].key != nullptr) continue;
                slots[index] = std::move(slot);
                break;
            }
        }
    }

    std::vector<Slot> slots;
    std::size_t used = 0;
    std::uint32_t shift = 0;
};

template<IrType TValueType>
class IrTypedValue {
public:
    IrTypedValue() = default;

    explicit IrTypedValue(IrValue& value) : value(&value) {
        if (!AreTypesCompatible(value.Type(), TValueType)) {
            throw std::invalid_argument("IrTypedValue constructed from an incompatible IrValue type");
        }
    }

    template<IrType TOtherType> requires((static_cast<std::uint32_t>(TValueType) & static_cast<std::uint32_t>(TOtherType)) != 0u)
    IrTypedValue(const IrTypedValue<TOtherType>& other) : value(other.value) {
    }

    [[nodiscard]] IrValue& Value() const {
        if (value == nullptr) {
            throw std::runtime_error("IrTypedValue::Value called on an empty typed value");
        }
        return *value;
    }

private:
    template<IrType> friend class IrTypedValue;

    IrValue* value = nullptr;
};

using IrU1 = IrTypedValue<IrType::Bool>;
using IrU8 = IrTypedValue<IrType::U8>;
using IrU16 = IrTypedValue<IrType::U16>;
using IrU32 = IrTypedValue<IrType::U32>;
using IrU64 = IrTypedValue<IrType::U64>;
using IrF16 = IrTypedValue<IrType::F16>;
using IrF32 = IrTypedValue<IrType::F32>;
using IrU32F32 = IrTypedValue<static_cast<IrType>(static_cast<std::uint32_t>(IrType::U32) | static_cast<std::uint32_t>(IrType::F32))>;

}

#endif
