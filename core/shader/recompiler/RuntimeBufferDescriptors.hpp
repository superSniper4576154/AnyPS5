#ifndef CORE_SHADER_RECOMPILER_RUNTIMEBUFFERDESCRIPTORS_HPP
#define CORE_SHADER_RECOMPILER_RUNTIMEBUFFERDESCRIPTORS_HPP

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ShaderRecompiler::RuntimeBufferDescriptors {

enum class Fallback : std::uint32_t {
    Target,
    HostMemory,
    VertexInput,
    Count
};

inline constexpr std::array<std::string_view, static_cast<std::size_t>(Fallback::Count)> FallbackNames{
    "target without buffer device addresses",
    "host program over memory outside the guest address space",
    "vertex attribute fetched through the host vertex input state",
};

enum class Mode : std::uint8_t { Off, Full, Learned, Synced };

inline Mode ParseMode(const char* value) {
    if (value == nullptr || *value == '\0' || std::string_view(value) == "0") return Mode::Off;
    if (std::string_view(value) == "learned") return Mode::Learned;
    if (std::string_view(value) == "synced") return Mode::Synced;
    return Mode::Full;
}

inline Mode RequestedMode() {
    static const Mode mode = ParseMode(std::getenv("APS5_RUNTIME_BUFFER_DESCRIPTORS"));
    return mode;
}

inline std::uint64_t ParseEagerDwords(const char* value) {
    if (value == nullptr || *value == '\0') return 0u;
    char* end = nullptr;
    const auto dwords = std::strtoull(value, &end, 10);
    if (end == value || *end != '\0' || std::strchr(value, '-') != nullptr) throw std::runtime_error("ShaderRecompiler: APS5_RUNTIME_BUFFER_DESCRIPTORS_WORDS must be a whole number of guest code dwords");
    return static_cast<std::uint64_t>(dwords);
}

inline std::uint64_t EagerDwords() {
    static const std::uint64_t dwords = ParseEagerDwords(std::getenv("APS5_RUNTIME_BUFFER_DESCRIPTORS_WORDS"));
    return dwords;
}

inline bool Eager(std::size_t codeDwords) {
    const auto threshold = EagerDwords();
    return threshold != 0u && codeDwords >= threshold;
}

inline bool Requested() {
    return RequestedMode() == Mode::Full;
}

inline bool LearnedRequested() {
    return RequestedMode() == Mode::Learned;
}

inline bool SyncedRequested() {
    return RequestedMode() == Mode::Synced;
}

bool SyncedSelected(std::uint64_t codeAddress);
inline std::uint64_t SyncedMaxDwords() {
    static const std::uint64_t dwords = [] {
        const char* text = std::getenv("APS5_RUNTIME_BUFFER_SYNCED_MAX_DWORDS");
        if (text == nullptr || *text == '\0') return std::uint64_t{4096};
        char* end = nullptr;
        const auto value = std::strtoull(text, &end, 10);
        if (end == text || *end != '\0' || std::strchr(text, '-') != nullptr) throw std::runtime_error("ShaderRecompiler: APS5_RUNTIME_BUFFER_SYNCED_MAX_DWORDS must be a whole number of guest code dwords");
        return static_cast<std::uint64_t>(value);
    }();
    return dwords;
}
inline bool SyncedDefer() {
    static const bool defer = [] {
        const char* text = std::getenv("APS5_RUNTIME_BUFFER_SYNCED_DEFER");
        return text == nullptr || std::string_view(text) != "0";
    }();
    return defer;
}
inline bool KeepAnchors() {
    static const bool keep = [] {
        const char* text = std::getenv("APS5_RUNTIME_BUFFER_KEEP_ANCHORS");
        return text != nullptr && *text != '\0' && std::string_view(text) != "0";
    }();
    return keep;
}
inline bool SyncedTaken(std::uint64_t codeAddress, std::size_t codeDwords) {
    return codeDwords <= SyncedMaxDwords() && SyncedSelected(codeAddress);
}
bool SelectSynced(std::uint64_t codeAddress);
std::uint64_t SyncedPrograms();
void ForgetSyncedForTest();

struct Counts {
    std::uint64_t programs = 0;
    std::uint64_t accesses = 0;
    std::uint64_t descriptors = 0;
    std::uint64_t specializationsAvoided = 0;
    std::uint64_t deferredLoads = 0;
    std::uint64_t unresolved = 0;
    std::array<std::uint64_t, static_cast<std::size_t>(Fallback::Count)> fallbacks{};
    std::uint64_t learnedObservations = 0;
    std::uint64_t learnedBuffers = 0;
    std::uint64_t learnedImages = 0;
    std::uint64_t learnedVariants = 0;
    std::uint64_t learnedRedirects = 0;
};

struct Counters {
    std::atomic<std::uint64_t> programs{0};
    std::atomic<std::uint64_t> accesses{0};
    std::atomic<std::uint64_t> descriptors{0};
    std::atomic<std::uint64_t> specializationsAvoided{0};
    std::atomic<std::uint64_t> deferredLoads{0};
    std::atomic<std::uint64_t> unresolved{0};
    std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(Fallback::Count)> fallbacks{};
    std::atomic<std::uint64_t> learnedObservations{0};
    std::atomic<std::uint64_t> learnedBuffers{0};
    std::atomic<std::uint64_t> learnedImages{0};
    std::atomic<std::uint64_t> learnedVariants{0};
    std::atomic<std::uint64_t> learnedRedirects{0};
};

Counters& Live();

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
    counts.learnedObservations = live.learnedObservations.load(std::memory_order_relaxed);
    counts.learnedBuffers = live.learnedBuffers.load(std::memory_order_relaxed);
    counts.learnedImages = live.learnedImages.load(std::memory_order_relaxed);
    counts.learnedVariants = live.learnedVariants.load(std::memory_order_relaxed);
    counts.learnedRedirects = live.learnedRedirects.load(std::memory_order_relaxed);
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

inline bool& DeferAllSlot() {
    thread_local bool deferAll = false;
    return deferAll;
}

inline bool DeferringAll() {
    return DeferAllSlot();
}

class DeferAllScope {
public:
    explicit DeferAllScope(bool deferAll) : previous(DeferAllSlot()) { DeferAllSlot() = deferAll; }
    ~DeferAllScope() { DeferAllSlot() = previous; }
    DeferAllScope(const DeferAllScope&) = delete;
    DeferAllScope& operator=(const DeferAllScope&) = delete;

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

inline std::string LearnedReport(const Counts& now, const Counts& before) {
    char line[640];
    std::snprintf(line, sizeof(line), "[runtime-buffers] (10 s) learned: %llu V# sets observed, %llu buffers newly seen with differing fields, %llu images newly seen with a null and a present T# or differing swizzles, %llu variants built with fields read at run time, %llu materializations moved to such a variant\n",
        static_cast<unsigned long long>(now.learnedObservations - before.learnedObservations), static_cast<unsigned long long>(now.learnedBuffers - before.learnedBuffers), static_cast<unsigned long long>(now.learnedImages - before.learnedImages),
        static_cast<unsigned long long>(now.learnedVariants - before.learnedVariants), static_cast<unsigned long long>(now.learnedRedirects - before.learnedRedirects));
    return line;
}

}

#endif
