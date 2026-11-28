#ifndef CORE_SHADER_RECOMPILER_COMPILEDVARIANT_HPP
#define CORE_SHADER_RECOMPILER_COMPILEDVARIANT_HPP

#include "Recompiler.hpp"
#include "IntermediateRepresentation/IrMetadata/CompiledShaderInfo.hpp"
#include "Optimization/include/Optimization/BindingAllocator.hpp"
#include "Optimization/include/Optimization/DescriptorBindingBuilder.hpp"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

namespace ShaderRecompiler {

class BufferSubstituteTable {
public:
    explicit BufferSubstituteTable(std::vector<BufferSubstitute> slots) : slots(std::move(slots)) {}

    [[nodiscard]] std::vector<BufferSubstitute> Slots() const {
        std::lock_guard lock(mutex);
        return slots;
    }

    void Learn(std::size_t slot, const BufferSubstitute& value) {
        std::vector<BufferSubstitute> learned;
        std::function<void(const std::vector<BufferSubstitute>&)> store;
        {
            std::lock_guard lock(mutex);
            if (slot >= slots.size() || slots[slot].known) return;
            slots[slot] = value;
            slots[slot].known = true;
            if (persist) {
                learned = slots;
                store = persist;
            }
        }
        if (store) store(learned);
    }

    // Seeds slots learned by an earlier run (see Encode/Decode) and names the function that stores
    // the table whenever a slot is learned. Called once, before the table is shared.
    void Seed(std::span<const BufferSubstitute> known, std::function<void(const std::vector<BufferSubstitute>&)> store) {
        std::lock_guard lock(mutex);
        for (std::size_t slot = 0; slot < slots.size() && slot < known.size(); ++slot) {
            if (known[slot].known && !slots[slot].known) slots[slot] = known[slot];
        }
        persist = std::move(store);
    }

    // One count word, then five words per slot. A stored table is dropped, not trusted, when its
    // count differs from the slot count it is attached to.
    [[nodiscard]] static std::vector<std::uint32_t> Encode(std::span<const BufferSubstitute> slots) {
        std::vector<std::uint32_t> words{static_cast<std::uint32_t>(slots.size())};
        for (const auto& slot : slots) words.insert(words.end(), {slot.word1, slot.word3, slot.misalignment, slot.tail, slot.known ? 1u : 0u});
        return words;
    }

    [[nodiscard]] static bool Decode(std::span<const std::uint32_t> words, std::size_t count, std::vector<BufferSubstitute>& slots) {
        if (words.size() != 1u + count * 5u || words[0] != count) return false;
        slots.assign(count, {});
        for (std::size_t slot = 0; slot < count; ++slot) {
            const auto* at = words.data() + 1u + slot * 5u;
            if (at[4] > 1u) return false;
            slots[slot] = {at[0], at[1], at[2], at[3], at[4] == 1u};
        }
        return true;
    }

private:
    mutable std::mutex mutex;
    std::vector<BufferSubstitute> slots;
    std::function<void(const std::vector<BufferSubstitute>&)> persist;
};

struct CompiledVariant {
    BindingLayout layout;
    CompiledShaderInfo info;
    CompiledBindingLayout bindings;
    CompiledShaderArtifact artifact;
    std::shared_ptr<BufferSubstituteTable> substitutes;
};

}

#endif
