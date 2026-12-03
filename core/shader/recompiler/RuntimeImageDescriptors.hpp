#ifndef CORE_SHADER_RECOMPILER_RUNTIMEIMAGEDESCRIPTORS_HPP
#define CORE_SHADER_RECOMPILER_RUNTIMEIMAGEDESCRIPTORS_HPP

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>

namespace ShaderRecompiler::RuntimeImageDescriptors {

enum class Kept : std::uint32_t { Storage, Packed, Multisample, Inline, Column, Sampler, Stage, Program, Count };

constexpr std::string_view KeptName(Kept reason) {
    switch (reason) {
        case Kept::Storage: return "storage";
        case Kept::Packed: return "packed or by-element";
        case Kept::Multisample: return "multisampled";
        case Kept::Inline: return "descriptor in user data or flattened SRT slots";
        case Kept::Column: return "table address not expressible";
        case Kept::Sampler: return "S# beside a bound image";
        case Kept::Stage: return "stage";
        case Kept::Program: return "program retried";
        case Kept::Count: break;
    }
    return "unknown";
}

class Fallback : public std::runtime_error {
public:
    Fallback(Kept reason, const std::string& message) : std::runtime_error(message), reason(reason) {}
    Kept reason;
};

struct Counters {
    std::atomic<std::uint64_t> programs{0};
    std::atomic<std::uint64_t> images{0};
    std::atomic<std::uint64_t> samplers{0};
    std::atomic<std::uint64_t> tables{0};
    std::atomic<std::uint64_t> captureSkips{0};
    std::atomic<std::uint64_t> denied{0};
    std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(Kept::Count)> kept{};
};

inline Counters& Totals() {
    static Counters counters;
    return counters;
}

struct DeniedPrograms {
    std::mutex mutex;
    std::unordered_set<std::uint64_t> addresses;
    std::atomic<bool> any{false};
};

inline DeniedPrograms& Denials() {
    static DeniedPrograms denials;
    return denials;
}

inline bool Denied(std::uint64_t codeAddress) {
    auto& denials = Denials();
    if (!denials.any.load(std::memory_order_acquire)) return false;
    std::lock_guard lock(denials.mutex);
    return denials.addresses.contains(codeAddress);
}

inline bool Deny(std::uint64_t codeAddress) {
    auto& denials = Denials();
    std::lock_guard lock(denials.mutex);
    if (!denials.addresses.insert(codeAddress).second) return false;
    denials.any.store(true, std::memory_order_release);
    Totals().denied.fetch_add(1, std::memory_order_relaxed);
    return true;
}

inline std::string Summary() {
    auto& totals = Totals();
    std::string text = "programs " + std::to_string(totals.programs.load(std::memory_order_relaxed)) + ", direct T# " + std::to_string(totals.images.load(std::memory_order_relaxed)) + ", direct S# " + std::to_string(totals.samplers.load(std::memory_order_relaxed)) + ", table columns " + std::to_string(totals.tables.load(std::memory_order_relaxed)) + ", programs returned to bound descriptors after a miss on a full miss ring " + std::to_string(totals.denied.load(std::memory_order_relaxed)) + "; kept on the bound path:";
    for (std::uint32_t reason = 0; reason < static_cast<std::uint32_t>(Kept::Count); ++reason) text += std::string(reason == 0u ? " " : ", ") + std::string(KeptName(static_cast<Kept>(reason))) + " " + std::to_string(totals.kept[reason].load(std::memory_order_relaxed));
    return text;
}

inline void Note(Kept reason) {
    Totals().kept[static_cast<std::size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
}

}

#endif
