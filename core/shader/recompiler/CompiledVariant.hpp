#ifndef CORE_SHADER_RECOMPILER_COMPILEDVARIANT_HPP
#define CORE_SHADER_RECOMPILER_COMPILEDVARIANT_HPP

#include "Recompiler.hpp"
#include "IntermediateRepresentation/IrMetadata/CompiledShaderInfo.hpp"
#include "Optimization/include/Optimization/BindingAllocator.hpp"
#include "Optimization/include/Optimization/DescriptorBindingBuilder.hpp"
#include "PipelineSpecialization.hpp"
#include <algorithm>
#include <array>
#include <atomic>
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

class RuntimeBufferFieldTable {
public:
    static constexpr std::uint8_t Word1 = BufferRuntimeField::Word1;
    static constexpr std::uint8_t Word3 = BufferRuntimeField::Word3;
    static constexpr std::uint8_t Tail = BufferRuntimeField::Tail;
    static constexpr std::uint8_t Misalignment = BufferRuntimeField::Misalignment;
    static constexpr std::uint8_t AllFields = BufferRuntimeField::All;
    static constexpr std::size_t SlotWords = 5u;

    struct Slot {
        bool known = false;
        std::uint8_t runtime = 0;
        std::uint32_t word1 = 0;
        std::uint32_t word3 = 0;
        std::uint32_t tail = 0;
        std::uint32_t misalignment = 0;

        bool operator==(const Slot&) const = default;
    };

    struct Sample {
        bool present = false;
        bool tailSpecialized = false;
        bool misalignmentSpecialized = false;
        std::uint32_t word1 = 0;
        std::uint32_t word3 = 0;
        std::uint32_t tail = 0;
        std::uint32_t misalignment = 0;
    };

    explicit RuntimeBufferFieldTable(std::size_t count) : slots(count), mask(count, 0u) {}

    explicit RuntimeBufferFieldTable(std::vector<std::uint8_t> eagerFields) : slots(eagerFields.size()), mask(eagerFields), eagerFields(std::move(eagerFields)), eager(true) {
        for (std::size_t index = 0; index < slots.size(); ++index) slots[index].runtime = this->eagerFields[index];
    }

    [[nodiscard]] std::vector<std::uint8_t> EagerFields() const {
        return eagerFields;
    }

    [[nodiscard]] bool Eager() const {
        return eager;
    }

    [[nodiscard]] std::size_t Count() const {
        return slots.size();
    }

    [[nodiscard]] std::vector<std::uint8_t> Mask() const {
        std::lock_guard lock(mutex);
        return mask;
    }

    [[nodiscard]] std::vector<Slot> Slots() const {
        std::lock_guard lock(mutex);
        return slots;
    }

    [[nodiscard]] std::uint64_t Generation() const {
        return generation.load(std::memory_order_acquire);
    }

    std::size_t Observe(std::span<const Sample> samples) {
        std::size_t learned = 0;
        std::vector<std::uint32_t> encoded;
        std::function<void(const std::vector<std::uint32_t>&)> store;
        {
            std::lock_guard lock(mutex);
            bool changed = false;
            bool widened = false;
            for (std::size_t index = 0; index < samples.size() && index < slots.size(); ++index) {
                const auto& sample = samples[index];
                if (!sample.present) continue;
                auto& slot = slots[index];
                if (!slot.known) {
                    slot = {true, slot.runtime, sample.word1, sample.word3, sample.tail, sample.misalignment};
                    changed = true;
                    if (!eager) continue;
                }
                std::uint8_t differs = eager ? eagerFields[index] : std::uint8_t{0};
                if (slot.word1 != sample.word1) differs |= Word1;
                if (slot.word3 != sample.word3) differs |= Word3;
                if (sample.tailSpecialized && slot.tail != sample.tail) differs |= Tail;
                if (sample.misalignmentSpecialized && slot.misalignment != sample.misalignment) differs |= Misalignment;
                differs &= static_cast<std::uint8_t>(~slot.runtime);
                if (differs == 0u) continue;
                if (slot.runtime == 0u) ++learned;
                slot.runtime |= differs;
                mask[index] = slot.runtime;
                changed = true;
                widened = true;
            }
            if (widened) generation.fetch_add(1, std::memory_order_acq_rel);
            if (changed && persist) {
                store = persist;
                encoded = Encode(slots);
            }
        }
        if (store) store(encoded);
        return learned;
    }

    bool Seed(std::span<const std::uint32_t> words, std::function<void(const std::vector<std::uint32_t>&)> store) {
        std::vector<Slot> known;
        const bool decoded = !words.empty() && Decode(words, slots.size(), known);
        std::lock_guard lock(mutex);
        if (decoded) {
            bool widened = false;
            for (std::size_t index = 0; index < slots.size(); ++index) {
                auto& slot = slots[index];
                const auto& stored = known[index];
                const auto runtime = static_cast<std::uint8_t>(slot.runtime | stored.runtime);
                if (!slot.known) slot = stored;
                slot.runtime = eager ? eagerFields[index] : runtime;
                if (mask[index] != slot.runtime) widened = true;
                mask[index] = slot.runtime;
            }
            if (widened) generation.fetch_add(1, std::memory_order_acq_rel);
        }
        persist = std::move(store);
        return decoded;
    }

    [[nodiscard]] static std::vector<std::uint32_t> Encode(std::span<const Slot> slots) {
        std::vector<std::uint32_t> words{static_cast<std::uint32_t>(slots.size())};
        for (const auto& slot : slots) words.insert(words.end(), {(slot.known ? 1u : 0u) | (static_cast<std::uint32_t>(slot.runtime) << 1u), slot.word1, slot.word3, slot.tail, slot.misalignment});
        return words;
    }

    [[nodiscard]] static bool Decode(std::span<const std::uint32_t> words, std::size_t count, std::vector<Slot>& slots) {
        if (words.size() != 1u + count * SlotWords || words[0] != count) return false;
        std::vector<Slot> decoded(count);
        for (std::size_t index = 0; index < count; ++index) {
            const auto* at = words.data() + 1u + index * SlotWords;
            if ((at[0] >> 1u) > AllFields) return false;
            decoded[index] = {(at[0] & 1u) != 0u, static_cast<std::uint8_t>(at[0] >> 1u), at[1], at[2], at[3], at[4]};
        }
        slots = std::move(decoded);
        return true;
    }

private:
    mutable std::mutex mutex;
    std::vector<Slot> slots;
    std::vector<std::uint8_t> mask;
    std::atomic<std::uint64_t> generation{0};
    std::function<void(const std::vector<std::uint32_t>&)> persist;
    std::vector<std::uint8_t> eagerFields;
    bool eager = false;
};

[[nodiscard]] inline std::uint8_t LearnableBufferFields(const BufferResource& buffer) {
    auto fields = static_cast<std::uint8_t>(BufferRuntimeField::Word1 | BufferRuntimeField::Word3);
    if (buffer.scalar) fields |= BufferRuntimeField::Tail;
    if (!ReadsBaseMisalignmentAtRunTime(buffer)) fields |= BufferRuntimeField::Misalignment;
    return fields;
}

[[nodiscard]] inline std::vector<std::uint8_t> LearnableBufferFields(std::span<const BufferResource> buffers) {
    std::vector<std::uint8_t> fields(buffers.size());
    for (std::size_t index = 0; index < buffers.size(); ++index) fields[index] = LearnableBufferFields(buffers[index]);
    return fields;
}

class RuntimeImageFieldTable {
public:
    static constexpr std::uint8_t Presence = ImageRuntimeField::Presence;
    static constexpr std::uint8_t Swizzle = ImageRuntimeField::Swizzle;
    static constexpr std::uint8_t AllFields = ImageRuntimeField::All;
    static constexpr std::size_t SlotWords = 11u;

    struct Slot {
        bool known = false;
        bool sawNull = false;
        bool eligible = false;
        std::uint8_t runtime = 0;
        std::uint32_t mode = 0;
        std::uint32_t swizzle = 0;
        std::array<std::uint32_t, 8> words{};

        bool operator==(const Slot&) const = default;
    };

    struct Sample {
        bool observed = false;
        bool present = false;
        bool eligible = false;
        std::uint32_t mode = 0;
        std::uint32_t swizzle = 0;
        std::array<std::uint32_t, 8> words{};
    };

    explicit RuntimeImageFieldTable(std::size_t count, bool eager = false) : slots(count), mask(count, 0u), eager(eager) {}

    [[nodiscard]] bool Eager() const {
        return eager;
    }

    [[nodiscard]] std::size_t Count() const {
        return slots.size();
    }

    [[nodiscard]] std::vector<std::uint8_t> Mask() const {
        std::lock_guard lock(mutex);
        return mask;
    }

    [[nodiscard]] std::vector<Slot> Slots() const {
        std::lock_guard lock(mutex);
        return slots;
    }

    [[nodiscard]] std::uint64_t Generation() const {
        return generation.load(std::memory_order_acquire);
    }

    std::size_t Observe(std::span<const Sample> samples) {
        std::size_t learned = 0;
        std::vector<std::uint32_t> encoded;
        std::function<void(const std::vector<std::uint32_t>&)> store;
        {
            std::lock_guard lock(mutex);
            bool changed = false;
            bool widened = false;
            for (std::size_t index = 0; index < samples.size() && index < slots.size(); ++index) {
                const auto& sample = samples[index];
                if (!sample.observed) continue;
                auto& slot = slots[index];
                std::uint8_t differs = 0;
                if (!sample.present) {
                    changed = changed || !slot.sawNull;
                    slot.sawNull = true;
                } else if (!slot.known) {
                    slot.known = true;
                    slot.eligible = sample.eligible;
                    slot.mode = sample.mode;
                    slot.swizzle = sample.swizzle;
                    slot.words = sample.words;
                    changed = true;
                } else if (slot.swizzle != sample.swizzle) {
                    differs |= Swizzle;
                }
                if (slot.known && slot.sawNull) differs |= Presence;
                if (slot.known && eager) differs |= AllFields;
                if (!slot.eligible) differs = 0u;
                differs &= static_cast<std::uint8_t>(~slot.runtime);
                if (differs == 0u) continue;
                if (slot.runtime == 0u) ++learned;
                slot.runtime |= differs;
                mask[index] = slot.runtime;
                changed = true;
                widened = true;
            }
            if (widened) generation.fetch_add(1, std::memory_order_acq_rel);
            if (changed && persist) {
                store = persist;
                encoded = Encode(slots);
            }
        }
        if (store) store(encoded);
        return learned;
    }

    bool Seed(std::span<const std::uint32_t> words, std::function<void(const std::vector<std::uint32_t>&)> store) {
        std::vector<Slot> known;
        const bool decoded = !words.empty() && Decode(words, slots.size(), known);
        std::lock_guard lock(mutex);
        if (decoded) {
            bool widened = false;
            for (std::size_t index = 0; index < slots.size(); ++index) {
                auto& slot = slots[index];
                const auto& stored = known[index];
                const auto runtime = static_cast<std::uint8_t>(slot.runtime | stored.runtime);
                const bool sawNull = slot.sawNull || stored.sawNull;
                if (!slot.known) slot = stored;
                slot.runtime = eager && slot.known && slot.eligible ? AllFields : runtime;
                slot.sawNull = sawNull;
                if (mask[index] != slot.runtime) widened = true;
                mask[index] = slot.runtime;
            }
            if (widened) generation.fetch_add(1, std::memory_order_acq_rel);
        }
        persist = std::move(store);
        return decoded;
    }

    [[nodiscard]] static std::vector<std::uint32_t> Encode(std::span<const Slot> slots) {
        std::vector<std::uint32_t> words{static_cast<std::uint32_t>(slots.size())};
        for (const auto& slot : slots) {
            words.insert(words.end(), {(slot.known ? 1u : 0u) | (slot.sawNull ? 2u : 0u) | (slot.eligible ? 4u : 0u) | (static_cast<std::uint32_t>(slot.runtime) << 3u), slot.mode, slot.swizzle});
            words.insert(words.end(), slot.words.begin(), slot.words.end());
        }
        return words;
    }

    [[nodiscard]] static bool Decode(std::span<const std::uint32_t> words, std::size_t count, std::vector<Slot>& slots) {
        if (words.size() != 1u + count * SlotWords || words[0] != count) return false;
        std::vector<Slot> decoded(count);
        for (std::size_t index = 0; index < count; ++index) {
            const auto* at = words.data() + 1u + index * SlotWords;
            if ((at[0] >> 3u) > AllFields) return false;
            auto& slot = decoded[index];
            slot.known = (at[0] & 1u) != 0u;
            slot.sawNull = (at[0] & 2u) != 0u;
            slot.eligible = (at[0] & 4u) != 0u;
            slot.runtime = static_cast<std::uint8_t>(at[0] >> 3u);
            slot.mode = at[1];
            slot.swizzle = at[2];
            std::copy(at + 3, at + SlotWords, slot.words.begin());
            if (slot.runtime != 0u && (!slot.known || !slot.eligible)) return false;
        }
        slots = std::move(decoded);
        return true;
    }

private:
    mutable std::mutex mutex;
    std::vector<Slot> slots;
    std::vector<std::uint8_t> mask;
    std::atomic<std::uint64_t> generation{0};
    std::function<void(const std::vector<std::uint32_t>&)> persist;
    bool eager = false;
};

struct CompiledVariant {
    BindingLayout layout;
    CompiledShaderInfo info;
    CompiledBindingLayout bindings;
    CompiledShaderArtifact artifact;
    std::shared_ptr<BufferSubstituteTable> substitutes;
    std::shared_ptr<VaryingSpecializationTable> varying;
    std::shared_ptr<RuntimeBufferFieldTable> runtimeBufferFields;
    std::vector<std::uint8_t> runtimeFieldUses;
    std::shared_ptr<RuntimeImageFieldTable> runtimeImageFields;
};

[[nodiscard]] inline std::vector<std::uint8_t> RuntimeBufferFieldsOf(const ShaderInfo& info) {
    std::vector<std::uint8_t> fields(info.buffers.size());
    for (std::size_t index = 0; index < fields.size(); ++index) fields[index] = info.buffers[index].runtimeFields;
    return fields;
}

[[nodiscard]] inline std::vector<std::uint8_t> RuntimeImageFieldsOf(const ShaderInfo& info) {
    auto fields = info.imageRuntimeFields;
    fields.resize(info.images.size(), 0u);
    return fields;
}

[[nodiscard]] inline bool RuntimeImageFieldsCurrent(const CompiledVariant& variant, std::span<const std::uint8_t> wanted) {
    const auto current = RuntimeImageFieldsOf(variant.info.info);
    for (std::size_t index = 0; index < current.size(); ++index) {
        if (current[index] != (index < wanted.size() ? wanted[index] : std::uint8_t{0})) return false;
    }
    return true;
}

[[nodiscard]] inline bool RuntimeBufferFieldsCurrent(const CompiledVariant& variant, std::span<const std::uint8_t> wanted) {
    const auto& buffers = variant.info.info.buffers;
    for (std::size_t index = 0; index < buffers.size(); ++index) {
        auto want = index < wanted.size() ? wanted[index] : std::uint8_t{0};
        if (index < variant.runtimeFieldUses.size()) want &= variant.runtimeFieldUses[index];
        if (buffers[index].runtimeFields != want) return false;
    }
    return true;
}

}

#endif
