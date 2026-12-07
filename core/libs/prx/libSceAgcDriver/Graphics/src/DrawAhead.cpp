#include "prx/libSceAgcDriver/Graphics/include/DrawAhead.hpp"
#include "prx/libSceAgcDriver/Execution/include/ProfileOutput.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ShaderResources.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>

namespace AgcDriver::Graphics {

namespace {

constexpr std::array<const char*, DrawAheadMissCount> MissNames{"no device context", "cacheable", "unsuited draw", "border color table", "no address space", "address space dissolved", "threw", "queue full", "not started", "not finished", "draw returned early", "device changed", "inputs changed", "not recorded", "recorder changed", "registry moved", "pages changed", "address space moved", "written since", "reads unbounded"};

struct Window {
    std::atomic<std::uint64_t> posted{0};
    std::atomic<std::uint64_t> prepared{0};
    std::atomic<std::uint64_t> used{0};
    std::atomic<std::uint64_t> verified{0};
    std::atomic<std::uint64_t> verifySkipped{0};
    std::atomic<std::uint64_t> waits{0};
    std::array<std::atomic<std::uint64_t>, DrawAheadMissCount> misses{};
    std::atomic<std::uint64_t> preparedNs{0};
    std::atomic<std::uint64_t> usedNs{0};
    std::atomic<std::uint64_t> commitNs{0};
    std::atomic<std::uint64_t> waitNs{0};
    std::atomic<std::uint64_t> wastedNs{0};
    std::atomic<std::uint64_t> holds{0};
    std::atomic<std::uint64_t> holdNs{0};
    std::atomic<std::int64_t> reported{0};
};

Window& Counters() {
    static Window counters;
    return counters;
}

struct Seen {
    DrawAheadTotals totals;
    std::uint64_t preparedNs = 0;
    std::uint64_t usedNs = 0;
    std::uint64_t commitNs = 0;
    std::uint64_t waitNs = 0;
    std::uint64_t wastedNs = 0;
    std::uint64_t holds = 0;
    std::uint64_t holdNs = 0;
};

std::uint64_t Nanoseconds(double us) {
    return us > 0 ? static_cast<std::uint64_t>(us * 1000.0) : 0u;
}

Seen Current() {
    const auto& counters = Counters();
    return {DrawAheadCounts(), counters.preparedNs.load(std::memory_order_relaxed), counters.usedNs.load(std::memory_order_relaxed), counters.commitNs.load(std::memory_order_relaxed), counters.waitNs.load(std::memory_order_relaxed), counters.wastedNs.load(std::memory_order_relaxed), counters.holds.load(std::memory_order_relaxed), counters.holdNs.load(std::memory_order_relaxed)};
}

void Report() {
    auto& counters = Counters();
    const auto nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    auto last = counters.reported.load(std::memory_order_acquire);
    if (last == 0) {
        counters.reported.compare_exchange_strong(last, nowMs, std::memory_order_acq_rel);
        return;
    }
    if (nowMs - last < 10000 || !counters.reported.compare_exchange_strong(last, nowMs, std::memory_order_acq_rel)) return;
    static Seen seen;
    const auto now = Current();
    std::string misses;
    for (std::size_t index = 0; index < DrawAheadMissCount; ++index) {
        const auto count = now.totals.misses[index] - seen.totals.misses[index];
        if (count == 0) continue;
        misses += std::string(misses.empty() ? "" : ", ") + MissNames[index] + " " + std::to_string(count);
    }
    const auto ms = [](std::uint64_t to, std::uint64_t from) { return static_cast<double>(to - from) / 1e6; };
    const auto since = [](std::uint64_t to, std::uint64_t from) { return static_cast<unsigned long long>(to - from); };
    AgcDriver::ProfilePrint_nid_no_patch("[draw-prepare] (10 s, %u threads): %llu draw commits held the GPU mutex %.1f ms; %llu draws posted, %llu prepared off the mutex in %.1f ms, %llu used (%.1f ms of their preparation left the mutex, %.1f ms of locked completion), %llu waited for before the mutex (%.1f ms); built under the mutex: %s (%.1f ms of preparation discarded); verified %llu, not comparable %llu\n", DrawAheadThreads(), since(now.holds, seen.holds), ms(now.holdNs, seen.holdNs), since(now.totals.posted, seen.totals.posted), since(now.totals.prepared, seen.totals.prepared), ms(now.preparedNs, seen.preparedNs), since(now.totals.used, seen.totals.used), ms(now.usedNs, seen.usedNs), ms(now.commitNs, seen.commitNs), since(now.totals.waits, seen.totals.waits), ms(now.waitNs, seen.waitNs), misses.empty() ? "none" : misses.c_str(), ms(now.wastedNs, seen.wastedNs), since(now.totals.verified, seen.totals.verified), since(now.totals.verifySkipped, seen.totals.verifySkipped));
    seen = now;
}

}

const char* DrawAheadMissName(DrawAheadMiss miss) {
    return miss < DrawAheadMiss::Count ? MissNames[static_cast<std::size_t>(miss)] : "unknown";
}

DrawAhead::~DrawAhead() {
    if (!settled && resources != nullptr) NoteDrawAheadMiss(DrawAheadMiss::Unused, prepareUs);
}

bool DrawAheadVerify() {
    static const bool verify = [] {
        const char* value = std::getenv("APS5_DRAW_PREPARE");
        return value != nullptr && std::strcmp(value, "verify") == 0;
    }();
    return verify;
}

unsigned DrawAheadThreads() {
    static const unsigned threads = [] {
        const char* value = std::getenv("APS5_DRAW_PREPARE");
        if (value == nullptr) return 0u;
        if (DrawAheadVerify()) return 2u;
        return static_cast<unsigned>(std::min(std::strtoul(value, nullptr, 10), 8ul));
    }();
    return threads;
}

void NoteDrawAheadPosted() {
    Counters().posted.fetch_add(1, std::memory_order_relaxed);
}

void NoteDrawAheadPrepared(double us) {
    Counters().preparedNs.fetch_add(Nanoseconds(us), std::memory_order_relaxed);
    Counters().prepared.fetch_add(1, std::memory_order_release);
}

void NoteDrawAheadUsed(double preparedUs, double commitUs) {
    auto& counters = Counters();
    counters.used.fetch_add(1, std::memory_order_relaxed);
    counters.usedNs.fetch_add(Nanoseconds(preparedUs), std::memory_order_relaxed);
    counters.commitNs.fetch_add(Nanoseconds(commitUs), std::memory_order_relaxed);
}

void NoteDrawAheadVerified(bool compared) {
    (compared ? Counters().verified : Counters().verifySkipped).fetch_add(1, std::memory_order_relaxed);
}

void NoteDrawAheadWait(double us) {
    Counters().waits.fetch_add(1, std::memory_order_relaxed);
    Counters().waitNs.fetch_add(Nanoseconds(us), std::memory_order_relaxed);
}

void NoteDrawAheadMiss(DrawAheadMiss miss, double wastedUs) {
    Counters().misses[static_cast<std::size_t>(miss)].fetch_add(1, std::memory_order_relaxed);
    Counters().wastedNs.fetch_add(Nanoseconds(wastedUs), std::memory_order_relaxed);
}

void NoteDrawHold(double us) {
    Counters().holds.fetch_add(1, std::memory_order_relaxed);
    Counters().holdNs.fetch_add(Nanoseconds(us), std::memory_order_relaxed);
    Report();
}

namespace {

DrawCommitSteps& threadDrawCommitSteps() {
    thread_local DrawCommitSteps steps{};
    return steps;
}

}

bool DrawCommitProfiling() {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    return profile;
}

void AddDrawCommitStep(DrawCommitStep step, double us) {
    threadDrawCommitSteps()[static_cast<std::size_t>(step)] += us;
}

DrawCommitSteps TakeDrawCommitSteps() {
    return std::exchange(threadDrawCommitSteps(), DrawCommitSteps{});
}

DrawAheadTotals DrawAheadCounts() {
    const auto& counters = Counters();
    DrawAheadTotals totals;
    totals.posted = counters.posted.load(std::memory_order_relaxed);
    totals.prepared = counters.prepared.load(std::memory_order_acquire);
    totals.used = counters.used.load(std::memory_order_relaxed);
    totals.verified = counters.verified.load(std::memory_order_relaxed);
    totals.verifySkipped = counters.verifySkipped.load(std::memory_order_relaxed);
    totals.waits = counters.waits.load(std::memory_order_relaxed);
    for (std::size_t index = 0; index < DrawAheadMissCount; ++index) totals.misses[index] = counters.misses[index].load(std::memory_order_relaxed);
    return totals;
}

}
