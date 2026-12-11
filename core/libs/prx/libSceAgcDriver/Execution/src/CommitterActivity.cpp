#include "prx/libSceAgcDriver/Execution/include/CommitterActivity.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include <atomic>
#include <chrono>
#include <cstdlib>

namespace AgcDriver::CommitterActivity {
namespace {

using Clock = std::chrono::steady_clock;

struct State {
    std::atomic<std::uint8_t> current{static_cast<std::uint8_t>(Activity::Idle)};
    std::atomic<std::uint8_t> kind{0};
    std::array<std::array<std::atomic<std::uint64_t>, KindCount>, ActivityCount> committerNs{};
    std::array<std::array<std::atomic<std::uint64_t>, KindCount>, ActivityCount> roomWaitNs{};
    std::atomic<std::uint64_t> roomWaits{0};
};

State& state() {
    static auto* shared = new State();
    return *shared;
}

std::atomic<int> profiledForTest{-1};
thread_local bool onCommitter = false;
thread_local Clock::time_point lastChange{};

void account(State& shared) {
    const auto now = Clock::now();
    const auto spent = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now - lastChange).count());
    lastChange = now;
    const auto activity = shared.current.load(std::memory_order_relaxed);
    const auto kind = shared.kind.load(std::memory_order_relaxed);
    shared.committerNs[activity][kind].fetch_add(spent, std::memory_order_relaxed);
}

std::uint64_t take(std::atomic<std::uint64_t>& counter) {
    return counter.exchange(0, std::memory_order_relaxed);
}

}

bool Profiled() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_PROFILE_COMMITTER_STALLS");
        return text != nullptr && text[0] != '\0' && text[0] != '0';
    }();
    const auto forced = profiledForTest.load(std::memory_order_relaxed);
    return forced < 0 ? enabled : forced != 0;
}

void SetProfiledForTest(bool profiled) {
    profiledForTest.store(profiled ? 1 : 0, std::memory_order_relaxed);
}

void MarkCommitterThread() {
    onCommitter = true;
    lastChange = Clock::now();
    state().current.store(static_cast<std::uint8_t>(Activity::Idle), std::memory_order_relaxed);
}

void UnmarkCommitterThread() {
    if (onCommitter && Profiled()) account(state());
    onCommitter = false;
}

bool OnCommitterThread() {
    return onCommitter;
}

void SetKind(std::uint8_t kind) {
    if (!onCommitter || !Profiled()) return;
    auto& shared = state();
    account(shared);
    shared.kind.store(kind < KindCount ? kind : 0, std::memory_order_relaxed);
}

void Enter(Activity activity) {
    if (!onCommitter || !Profiled()) return;
    auto& shared = state();
    account(shared);
    shared.current.store(static_cast<std::uint8_t>(activity), std::memory_order_relaxed);
}

Activity Current() {
    return static_cast<Activity>(state().current.load(std::memory_order_relaxed));
}

std::uint8_t CurrentKind() {
    return state().kind.load(std::memory_order_relaxed);
}

void NoteRoomWait(Activity activity, std::uint8_t kind, std::uint64_t ns) {
    const auto index = static_cast<std::size_t>(activity);
    if (index >= ActivityCount) return;
    state().roomWaitNs[index][kind < KindCount ? kind : 0].fetch_add(ns, std::memory_order_relaxed);
}

void NoteRoomWaitDone() {
    state().roomWaits.fetch_add(1, std::memory_order_relaxed);
}

Totals Take() {
    auto& shared = state();
    Totals totals;
    for (std::size_t activity = 0; activity < ActivityCount; ++activity) {
        for (std::size_t kind = 0; kind < KindCount; ++kind) {
            totals.committerNs[activity][kind] = take(shared.committerNs[activity][kind]);
            totals.roomWaitNs[activity][kind] = take(shared.roomWaitNs[activity][kind]);
        }
    }
    totals.roomWaits = take(shared.roomWaits);
    return totals;
}

const char* ActivityName(Activity activity) {
    switch (activity) {
        case Activity::Idle: return "idle";
        case Activity::Cpu: return "cpu";
        case Activity::MutexWait: return "gpu-mutex wait";
        case Activity::GpuWait: return "gpu wait";
        case Activity::GpuWaitHeld: return "gpu wait under the mutex";
        case Activity::Count: break;
    }
    return "?";
}

Scope::Scope(Activity activity) {
    if (!onCommitter || !Profiled()) return;
    previous = Current();
    active = true;
    Enter(activity);
}

Scope::~Scope() {
    if (active) Enter(previous);
}

GpuWaitScope::GpuWaitScope() {
    if (!onCommitter || !Profiled()) return;
    previous = Current();
    active = true;
    Enter(GuestMemory::GpuMutex().HeldByThisThread() ? Activity::GpuWaitHeld : Activity::GpuWait);
}

GpuWaitScope::~GpuWaitScope() {
    if (active) Enter(previous);
}

}
