#ifndef CORE_SHADER_RECOMPILER_RUNTIMEBUFFERDESCRIPTORS_HPP
#define CORE_SHADER_RECOMPILER_RUNTIMEBUFFERDESCRIPTORS_HPP

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>

namespace ShaderRecompiler::RuntimeBufferDescriptors {

enum class Fallback : std::uint32_t {
    Target,
    HostMemory,
    Count
};

inline constexpr std::array<std::string_view, static_cast<std::size_t>(Fallback::Count)> FallbackNames{
    "target without buffer device addresses",
    "host program over memory outside the guest address space",
};

inline bool Requested() {
    static const bool requested = [] {
        const char* value = std::getenv("APS5_RUNTIME_BUFFER_DESCRIPTORS");
        return value != nullptr && *value != '\0' && std::string_view(value) != "0";
    }();
    return requested;
}

struct Counts {
    std::uint64_t programs = 0;
    std::uint64_t accesses = 0;
    std::uint64_t descriptors = 0;
    std::uint64_t specializationsAvoided = 0;
    std::uint64_t deferredLoads = 0;
    std::uint64_t unresolved = 0;
    std::array<std::uint64_t, static_cast<std::size_t>(Fallback::Count)> fallbacks{};
};

struct Counters {
    std::atomic<std::uint64_t> programs{0};
    std::atomic<std::uint64_t> accesses{0};
    std::atomic<std::uint64_t> descriptors{0};
    std::atomic<std::uint64_t> specializationsAvoided{0};
    std::atomic<std::uint64_t> deferredLoads{0};
    std::atomic<std::uint64_t> unresolved{0};
    std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(Fallback::Count)> fallbacks{};
};

inline Counters& Live() {
    static Counters counters;
    return counters;
}

inline Counts Totals() {
    auto& live = Live();
    Counts counts;
    counts.programs = live.programs.load(std::memory_order_relaxed);
    counts.accesses = live.accesses.load(std::memory_order_relaxed);
    counts.descriptors = live.descriptors.load(std::memory_order_relaxed);
    counts.specializationsAvoided = live.specializationsAvoided.load(std::memory_order_relaxed);
    counts.deferredLoads = live.deferredLoads.load(std::memory_order_relaxed);
    counts.unresolved = live.unresolved.load(std::memory_order_relaxed);
    for (std::size_t reason = 0; reason < counts.fallbacks.size(); ++reason) counts.fallbacks[reason] = live.fallbacks[reason].load(std::memory_order_relaxed);
    return counts;
}

inline void NoteFallback(Fallback reason) {
    Live().fallbacks[static_cast<std::size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
}

inline bool& ActiveSlot() {
    thread_local bool active = false;
    return active;
}

inline bool Active() {
    return ActiveSlot();
}

class Scope {
public:
    explicit Scope(bool active) : previous(ActiveSlot()) { ActiveSlot() = active; }
    ~Scope() { ActiveSlot() = previous; }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    bool previous;
};

inline bool& HostProgramsSlot() {
    thread_local bool host = false;
    return host;
}

class HostPrograms {
public:
    HostPrograms() : previous(HostProgramsSlot()) { HostProgramsSlot() = true; }
    ~HostPrograms() { HostProgramsSlot() = previous; }
    HostPrograms(const HostPrograms&) = delete;
    HostPrograms& operator=(const HostPrograms&) = delete;

private:
    bool previous;
};

inline std::string Report(const Counts& now, const Counts& before) {
    std::string fallbacks;
    for (std::size_t reason = 0; reason < now.fallbacks.size(); ++reason) {
        char item[160];
        std::snprintf(item, sizeof(item), "%s%.*s %llu", fallbacks.empty() ? "" : ", ", static_cast<int>(FallbackNames[reason].size()), FallbackNames[reason].data(), static_cast<unsigned long long>(now.fallbacks[reason] - before.fallbacks[reason]));
        fallbacks += item;
    }
    char line[768];
    std::snprintf(line, sizeof(line), "[runtime-buffers] (10 s) programs on the run-time path %llu (%llu buffer accesses, %llu V#s read at run time, %llu of them specializations avoided, %llu already unresolvable at compile time, %llu V# words loaded from guest memory instead of the flattened SRT); programs on the specialized path by reason: %s\n",
            static_cast<unsigned long long>(now.programs - before.programs), static_cast<unsigned long long>(now.accesses - before.accesses), static_cast<unsigned long long>(now.descriptors - before.descriptors),
            static_cast<unsigned long long>(now.specializationsAvoided - before.specializationsAvoided), static_cast<unsigned long long>(now.unresolved - before.unresolved), static_cast<unsigned long long>(now.deferredLoads - before.deferredLoads), fallbacks.c_str());
    return line;
}

}

#endif
