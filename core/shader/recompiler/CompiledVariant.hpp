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
    static constexpr std::size_t MaxConfigurations = 16u;

    struct Configuration {
        std::vector<PipelineSpecializationConstant> values;
        std::uint64_t heap = 0;

        bool operator==(const Configuration&) const = default;
    };

    struct Observed {
        std::vector<std::uint32_t> varying;
        std::vector<Configuration> configurations;
    };

    explicit VaryingSpecializationTable(std::size_t eligibleIds) : eligibleIds(eligibleIds), observed(std::make_shared<const Observed>()) {}

    [[nodiscard]] std::uint64_t Generation() const {
        std::lock_guard lock(mutex);
        return generation;
    }

    [[nodiscard]] std::shared_ptr<const Observed> Snapshot() const {
        std::lock_guard lock(mutex);
        return observed;
    }

    [[nodiscard]] static Configuration Describe(std::span<const PipelineSpecializationConstant> constants, std::uint64_t heap) {
        Configuration configuration;
        for (const auto& constant : constants) {
            if (PipelineSpecialization::IsDescriptorDerived(constant.id)) configuration.values.push_back(constant);
        }
        std::ranges::sort(configuration.values, [](const PipelineSpecializationConstant& left, const PipelineSpecializationConstant& right) { return left.id < right.id || (left.id == right.id && left.value < right.value); });
        configuration.heap = heap;
        return configuration;
    }

    std::shared_ptr<const Observed> Observe(std::span<const PipelineSpecializationConstant> constants, std::uint64_t heap) {
        auto configuration = Describe(constants, heap);
        std::function<void(const std::vector<std::uint32_t>&)> store;
        std::vector<std::uint32_t> encoded;
        std::shared_ptr<const Observed> snapshot;
        {
            std::lock_guard lock(mutex);
            if (configurations.size() >= MaxConfigurations || std::ranges::find(configurations, configuration) != configurations.end()) return observed;
            configurations.push_back(std::move(configuration));
            observed = Summarize(configurations);
            ++generation;
            if (persist) {
                store = persist;
                encoded = Encode(configurations, eligibleIds);
            }
            snapshot = observed;
        }
        if (store) store(encoded);
        return snapshot;
    }

    bool Seed(std::span<const std::uint32_t> words, std::function<void(const std::vector<std::uint32_t>&)> store) {
        std::vector<Configuration> known;
        const bool decoded = words.empty() || Decode(words, eligibleIds, known);
        std::lock_guard lock(mutex);
        for (auto& configuration : known) {
            if (configurations.size() < MaxConfigurations && std::ranges::find(configurations, configuration) == configurations.end()) configurations.push_back(std::move(configuration));
        }
        if (!known.empty()) {
            observed = Summarize(configurations);
            ++generation;
        }
        persist = std::move(store);
        return decoded;
    }

    [[nodiscard]] std::size_t EligibleIds() const {
        return eligibleIds;
    }

    [[nodiscard]] static std::vector<std::uint32_t> Encode(std::span<const Configuration> configurations, std::size_t eligibleIds) {
        std::vector<std::uint32_t> words{static_cast<std::uint32_t>(eligibleIds), static_cast<std::uint32_t>(configurations.size())};
        for (const auto& configuration : configurations) {
            words.insert(words.end(), {static_cast<std::uint32_t>(configuration.heap), static_cast<std::uint32_t>(configuration.heap >> 32u), static_cast<std::uint32_t>(configuration.values.size())});
            for (const auto& constant : configuration.values) words.insert(words.end(), {constant.id, constant.value});
        }
        return words;
    }

    [[nodiscard]] static bool Decode(std::span<const std::uint32_t> words, std::size_t eligibleIds, std::vector<Configuration>& configurations) {
        if (words.size() < 2u || words[0] != eligibleIds || words[1] > MaxConfigurations) return false;
        std::vector<Configuration> decoded;
        std::size_t cursor = 2u;
        for (std::uint32_t index = 0; index < words[1]; ++index) {
            if (words.size() - cursor < 3u) return false;
            Configuration configuration;
            configuration.heap = words[cursor] | (static_cast<std::uint64_t>(words[cursor + 1u]) << 32u);
            const auto count = words[cursor + 2u];
            cursor += 3u;
            if (count > eligibleIds || (words.size() - cursor) / 2u < count) return false;
            for (std::uint32_t value = 0; value < count; ++value) {
                const PipelineSpecializationConstant constant{words[cursor], words[cursor + 1u]};
                cursor += 2u;
                if (!PipelineSpecialization::IsDescriptorDerived(constant.id) || (!configuration.values.empty() && constant.id <= configuration.values.back().id)) return false;
                configuration.values.push_back(constant);
            }
            if (std::ranges::find(decoded, configuration) != decoded.end()) return false;
            decoded.push_back(std::move(configuration));
        }
        if (cursor != words.size()) return false;
        configurations = std::move(decoded);
        return true;
    }

private:
    static std::shared_ptr<const Observed> Summarize(const std::vector<Configuration>& configurations) {
        auto summary = std::make_shared<Observed>();
        summary->configurations = configurations;
        std::map<std::uint32_t, std::pair<std::uint32_t, std::size_t>> seen;
        for (const auto& configuration : configurations) {
            for (const auto& constant : configuration.values) {
                const auto [found, inserted] = seen.try_emplace(constant.id, constant.value, 0u);
                ++found->second.second;
                if (!inserted && found->second.first != constant.value) found->second.second = configurations.size() + 1u;
            }
        }
        for (const auto& [id, entry] : seen) {
            if (entry.second != configurations.size()) summary->varying.push_back(id);
        }
        return summary;
    }

    mutable std::mutex mutex;
    std::size_t eligibleIds = 0;
    std::vector<Configuration> configurations;
    std::shared_ptr<const Observed> observed;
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
