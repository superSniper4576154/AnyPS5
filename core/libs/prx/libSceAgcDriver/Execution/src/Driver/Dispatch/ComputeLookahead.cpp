#include "prx/libSceAgcDriver/Execution/include/Driver/Dispatch/ComputeLookahead.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace AgcDriver::DriverDetail::ComputeLookahead {

namespace {

std::uint64_t Number(const char* name, std::uint64_t fallback) {
    const char* text = std::getenv(name);
    if (text == nullptr || text[0] == '\0') return fallback;
    char* end = nullptr;
    const auto value = std::strtoull(text, &end, 10);
    return end == text ? fallback : value;
}

struct Started {
    std::uint64_t address;
    std::size_t words;
    std::chrono::steady_clock::time_point at;
};

struct Registry {
    std::mutex mutex;
    std::unordered_map<std::uint64_t, std::size_t> programs;
    std::unordered_map<std::uint64_t, Started> started;
    std::unordered_map<std::uint64_t, std::uint64_t> fruitless;
};

Registry& registry() {
    static auto* instance = new Registry();
    return *instance;
}

std::uint64_t Fold(const ShaderRecompiler::SpirvContentHash& hash) {
    return hash.low ^ (hash.high * 0x9e3779b97f4a7c15ull);
}

constexpr std::size_t StartedLimit = 4096;
constexpr std::chrono::milliseconds ScanSlice{10};
constexpr std::chrono::milliseconds PendingRetry{200};

}

std::atomic<unsigned>& DemandWaiters() {
    static std::atomic<unsigned> waiters{0};
    return waiters;
}

Totals& Counters() {
    static Totals totals;
    return totals;
}

WaitTotals& Waits() {
    static WaitTotals totals;
    return totals;
}

bool PrebuildDuringDemand() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_PREBUILD_DURING_DEMAND");
        return text != nullptr && text[0] != '\0' && std::strcmp(text, "0") != 0;
    }();
    return enabled;
}

std::chrono::milliseconds PoolStartGrace() {
    return std::chrono::milliseconds(50);
}

std::uint64_t BuildKey(const ShaderRecompiler::SpirvContentHash& hash) {
    return Fold(hash) | 1u;
}

void HoldSpeculativeBuild() {
    if (PrebuildDuringDemand()) return;
    for (unsigned polls = 0; polls < 2400 && DemandWaiters().load(std::memory_order_relaxed) != 0; ++polls) std::this_thread::sleep_for(std::chrono::milliseconds(50));
}

bool Enabled() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_NO_COMPUTE_LOOKAHEAD");
        return text == nullptr || std::strcmp(text, "0") == 0;
    }();
    return enabled;
}

bool Blocking() {
    static const bool blocking = [] {
        const char* text = std::getenv("APS5_COMPUTE_LOOKAHEAD_SLICE");
        return text == nullptr || std::strcmp(text, "0") == 0;
    }();
    return blocking;
}

unsigned AsyncThreads() {
    static const unsigned threads = static_cast<unsigned>(std::min<std::uint64_t>(Number("APS5_ASYNC_LOOKAHEAD", 0), 64));
    return threads;
}

unsigned AsyncGroupThreads() {
    static const unsigned threads = static_cast<unsigned>(std::min<std::uint64_t>(Number("APS5_ASYNC_GROUP_AHEAD", 0), 64));
    return threads;
}

std::uint64_t MinimumWords() {
    static const std::uint64_t words = Number("APS5_COMPUTE_LOOKAHEAD_WORDS", 100000);
    return words;
}

std::size_t MaximumResolved() {
    static const std::size_t limit = static_cast<std::size_t>(Number("APS5_COMPUTE_LOOKAHEAD_MAX", 512));
    return limit;
}

std::size_t RescanLimit() {
    static const std::size_t limit = static_cast<std::size_t>(Number("APS5_COMPUTE_LOOKAHEAD_RESCAN", 16));
    return limit;
}

std::chrono::milliseconds MaximumWait() {
    static const std::chrono::milliseconds wait{static_cast<std::int64_t>(Number("APS5_COMPUTE_LOOKAHEAD_WAIT_MS", 60000))};
    return wait;
}

std::uint64_t FruitlessLimit() {
    static const std::uint64_t limit = Number("APS5_COMPUTE_LOOKAHEAD_FRUITLESS", 2);
    return limit;
}

std::chrono::steady_clock::time_point ScanDeadline(std::chrono::steady_clock::time_point now) {
    if (Blocking()) return std::chrono::steady_clock::time_point::max();
    return now + ScanSlice;
}

bool ReadyToScan(const SubmissionState& state, std::chrono::steady_clock::time_point now) {
    return Blocking() || now >= state.retryAt;
}

void SettleScan(SubmissionState& state, ScanOutcome outcome, std::chrono::steady_clock::time_point now) {
    if (outcome == ScanOutcome::Done) {
        state.scans = ScansPerSubmission;
        return;
    }
    if (state.scans != 0) --state.scans;
    if (outcome == ScanOutcome::Pending) state.retryAt = now + PendingRetry;
}

bool WorthResolving(std::uint64_t address) {
    auto& state = registry();
    std::lock_guard lock(state.mutex);
    const auto found = state.programs.find(address);
    if (found != state.programs.end() && found->second < MinimumWords()) return false;
    if (FruitlessLimit() == 0) return true;
    const auto fruitless = state.fruitless.find(address);
    return fruitless == state.fruitless.end() || fruitless->second < FruitlessLimit();
}

void NoteResolvedAhead(std::uint64_t address, bool startedPipeline) {
    auto& state = registry();
    std::lock_guard lock(state.mutex);
    if (startedPipeline) state.fruitless.erase(address);
    else ++state.fruitless[address];
}

void LogReason(unsigned reason, std::uint32_t queue, std::uint64_t serial, std::size_t from) {
    constexpr const char* names[] = {"called", "off", "no shader registry", "no packets left", "no device", "scans used up", "nothing worth resolving ahead", "waiting for shaders to prepare"};
    static std::mutex mutex;
    static std::chrono::steady_clock::time_point last[8]{};
    static std::uint64_t counts[8]{};
    std::lock_guard lock(mutex);
    ++counts[reason];
    const auto now = std::chrono::steady_clock::now();
    if (now - last[reason] < std::chrono::seconds(10)) return;
    last[reason] = now;
    std::fprintf(stderr, "[lookahead] queue 0x%x submission %llu offset %zu: %s (%llu times)\n", queue, static_cast<unsigned long long>(serial), from, names[reason], static_cast<unsigned long long>(counts[reason]));
}

void NoteProgram(std::uint64_t address, std::size_t words) {
    auto& state = registry();
    std::lock_guard lock(state.mutex);
    auto& known = state.programs[address];
    if (words > known) known = words;
}

void NoteStarted(const ShaderRecompiler::SpirvContentHash& hash, std::uint64_t address, std::size_t words) {
    auto& state = registry();
    std::lock_guard lock(state.mutex);
    if (state.started.size() >= StartedLimit) state.started.clear();
    state.started.emplace(Fold(hash), Started{address, words, std::chrono::steady_clock::now()});
    Counters().started.fetch_add(1, std::memory_order_relaxed);
}

void NoteDispatched(const ShaderRecompiler::SpirvContentHash& hash, std::uint64_t address, std::size_t words, bool pipelinePresent) {
    Started found{};
    bool hit = false;
    {
        auto& state = registry();
        std::lock_guard lock(state.mutex);
        if (const auto it = state.started.find(Fold(hash)); it != state.started.end()) {
            found = it->second;
            hit = true;
            state.started.erase(it);
        }
    }
    if (hit) {
        Counters().hits.fetch_add(1, std::memory_order_relaxed);
        std::fprintf(stderr, "[lookahead] program 0x%llx (%zu SPIR-V words): its pipeline was started %.1f s before its dispatch reached it\n", static_cast<unsigned long long>(address), words, std::chrono::duration<double>(std::chrono::steady_clock::now() - found.at).count());
    } else if (!pipelinePresent) {
        {
            auto& state = registry();
            std::lock_guard lock(state.mutex);
            state.fruitless.erase(address);
        }
        Counters().misses.fetch_add(1, std::memory_order_relaxed);
        std::fprintf(stderr, "[lookahead] program 0x%llx (%zu SPIR-V words): its dispatch was reached with no pipeline started ahead\n", static_cast<unsigned long long>(address), words);
    }
}

}
