#ifndef CORE_SHADER_RECOMPILER_COMPILEDVARIANT_HPP
#define CORE_SHADER_RECOMPILER_COMPILEDVARIANT_HPP

#include "Recompiler.hpp"
#include "IntermediateRepresentation/IrMetadata/CompiledShaderInfo.hpp"
#include "Optimization/include/Optimization/BindingAllocator.hpp"
#include "Optimization/include/Optimization/DescriptorBindingBuilder.hpp"
#include "PipelineSpecialization.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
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

class VaryingSpecializationTable {
public:
    explicit VaryingSpecializationTable(std::size_t eligibleIds) : eligibleIds(eligibleIds) {}

    [[nodiscard]] std::vector<std::uint32_t> Varying() const {
        std::lock_guard lock(mutex);
        return varying;
    }

    [[nodiscard]] std::uint64_t Generation() const {
        std::lock_guard lock(mutex);
        return generation;
    }

    std::vector<std::uint32_t> Observe(std::span<const PipelineSpecializationConstant> constants) {
        std::vector<std::uint32_t> learned;
        std::function<void(const std::vector<std::uint32_t>&)> store;
        std::vector<std::uint32_t> snapshot;
        {
            std::lock_guard lock(mutex);
            bool grown = false;
            for (const auto& constant : constants) {
                if (!PipelineSpecialization::IsDescriptorDerived(constant.id)) continue;
                const auto [found, inserted] = first.emplace(constant.id, constant.value);
                if (inserted || found->second == constant.value) continue;
                const auto at = std::ranges::lower_bound(varying, constant.id);
                if (at != varying.end() && *at == constant.id) continue;
                varying.insert(at, constant.id);
                grown = true;
            }
            if (grown) {
                ++generation;
                if (persist) {
                    learned = varying;
                    store = persist;
                }
            }
            snapshot = varying;
        }
        if (store) store(learned);
        return snapshot;
    }

    void Seed(std::span<const std::uint32_t> known, std::function<void(const std::vector<std::uint32_t>&)> store) {
        std::lock_guard lock(mutex);
        for (const auto id : known) {
            const auto at = std::ranges::lower_bound(varying, id);
            if (at == varying.end() || *at != id) varying.insert(at, id);
        }
        if (!known.empty()) ++generation;
        persist = std::move(store);
    }

    [[nodiscard]] std::size_t EligibleIds() const {
        return eligibleIds;
    }

    [[nodiscard]] static std::vector<std::uint32_t> Encode(std::span<const std::uint32_t> varying, std::size_t eligibleIds) {
        std::vector<std::uint32_t> words{static_cast<std::uint32_t>(eligibleIds), static_cast<std::uint32_t>(varying.size())};
        words.insert(words.end(), varying.begin(), varying.end());
        return words;
    }

    [[nodiscard]] static bool Decode(std::span<const std::uint32_t> words, std::size_t eligibleIds, std::vector<std::uint32_t>& varying) {
        if (words.size() < 2u || words[0] != eligibleIds || words[1] > eligibleIds || words.size() != 2u + words[1]) return false;
        const auto ids = words.subspan(2u);
        for (std::size_t index = 0; index < ids.size(); ++index) {
            if (!PipelineSpecialization::IsDescriptorDerived(ids[index]) || (index != 0u && ids[index] <= ids[index - 1u])) return false;
        }
        varying.assign(ids.begin(), ids.end());
        return true;
    }

private:
    mutable std::mutex mutex;
    std::size_t eligibleIds = 0;
    std::map<std::uint32_t, std::uint32_t> first;
    std::vector<std::uint32_t> varying;
    std::uint64_t generation = 0;
    std::function<void(const std::vector<std::uint32_t>&)> persist;
};

struct CompiledVariant {
    BindingLayout layout;
    CompiledShaderInfo info;
    CompiledBindingLayout bindings;
    CompiledShaderArtifact artifact;
    std::shared_ptr<BufferSubstituteTable> substitutes;
    std::shared_ptr<VaryingSpecializationTable> varying;
};

}

#endif
