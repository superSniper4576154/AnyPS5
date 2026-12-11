#include "prx/libSceAgcDriver/Execution/include/CommitterActivity.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace AgcDriver;
using namespace std::chrono_literals;

namespace {

int failures = 0;

void Expect(bool condition, const std::string& what) {
    if (condition) return;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
}

bool WaitFor(const std::function<bool()>& ready, std::chrono::milliseconds limit = 10000ms) {
    const auto until = std::chrono::steady_clock::now() + limit;
    while (!ready()) {
        if (std::chrono::steady_clock::now() > until) return false;
        std::this_thread::sleep_for(100us);
    }
    return true;
}

void LevelGates() {
    GuestMemory::SetGpuLockPriorityLevelForTest(0);
    GuestMemory::MarkGpuLockPriorityThread(1);
    Expect(!GuestMemory::GpuLockPriorityThread(), "level 0 must not make a priority thread");
    GuestMemory::SetGpuLockPriorityLevelForTest(1);
    GuestMemory::MarkGpuLockPriorityThread(2);
    Expect(!GuestMemory::GpuLockPriorityThread(), "level 1 must not make the queue-0 worker a priority thread");
    GuestMemory::MarkGpuLockPriorityThread(1);
    Expect(GuestMemory::GpuLockPriorityThread(), "level 1 must make the committer a priority thread");
    GuestMemory::SetGpuLockPriorityLevelForTest(2);
    GuestMemory::MarkGpuLockPriorityThread(2);
    Expect(GuestMemory::GpuLockPriorityThread(), "level 2 must make the queue-0 worker a priority thread");
    GuestMemory::MarkGpuLockPriorityThread(0);
    Expect(!GuestMemory::GpuLockPriorityThread(), "level 0 marks must clear the priority");
}

int AcquisitionOrder(int level) {
    GuestMemory::SetGpuLockPriorityLevelForTest(level);
    auto& gpu = GuestMemory::GpuMutex();
    std::atomic<int> sequence{0};
    std::atomic<int> priorityAt{-1};
    std::atomic<int> otherAt{-1};
    gpu.lock();
    std::thread other([&] {
        GuestMemory::MarkGpuLockPriorityThread(0);
        gpu.lock();
        otherAt.store(sequence.fetch_add(1));
        gpu.unlock();
    });
    Expect(WaitFor([&] { return gpu.Waiters() == 1; }), "the other thread did not wait for the mutex");
    std::thread priority([&] {
        GuestMemory::MarkGpuLockPriorityThread(1);
        gpu.lock();
        priorityAt.store(sequence.fetch_add(1));
        gpu.unlock();
    });
    const bool prioritized = level > 0;
    Expect(WaitFor([&] { return gpu.Waiters() == 2 && (!prioritized || gpu.PriorityWaiters() == 1); }), "the priority thread did not wait for the mutex");
    gpu.unlock();
    other.join();
    priority.join();
    Expect(priorityAt.load() >= 0 && otherAt.load() >= 0, "both threads must acquire the mutex");
    Expect(gpu.PriorityWaiters() == 0, "no priority waiter may be left");
    return priorityAt.load();
}

void PriorityFirst() {
    for (int round = 0; round < 50; ++round) {
        const auto at = AcquisitionOrder(1);
        if (at != 0) {
            Expect(false, "the committer did not take the mutex before a thread that waited longer (round " + std::to_string(round) + ")");
            break;
        }
    }
    static_cast<void>(GuestMemory::TakeGpuLockPriorityCounts());
}

void TryRefusedWhilePriorityWaits() {
    GuestMemory::SetGpuLockPriorityLevelForTest(1);
    auto& gpu = GuestMemory::GpuMutex();
    static_cast<void>(GuestMemory::TakeGpuLockPriorityCounts());
    std::atomic<bool> holderRelease{false};
    std::atomic<bool> holding{false};
    std::thread holder([&] {
        GuestMemory::MarkGpuLockPriorityThread(0);
        gpu.lock();
        holding = true;
        while (!holderRelease.load()) std::this_thread::sleep_for(100us);
        gpu.unlock();
    });
    Expect(WaitFor([&] { return holding.load(); }), "the holder did not take the mutex");
    std::thread priority([&] {
        GuestMemory::MarkGpuLockPriorityThread(1);
        gpu.lock();
        gpu.unlock();
    });
    Expect(WaitFor([&] { return gpu.PriorityWaiters() == 1; }), "the priority thread did not wait");
    GuestMemory::MarkGpuLockPriorityThread(0);
    Expect(!gpu.try_lock(), "a try must fail while the mutex is held");
    holderRelease = true;
    holder.join();
    priority.join();
    Expect(GuestMemory::TakeGpuLockPriorityCounts().triesRefused >= 1, "a try made while the committer waited must be refused before it reaches the mutex");
}

void RecursiveHolderNotHeldBack() {
    GuestMemory::SetGpuLockPriorityLevelForTest(1);
    auto& gpu = GuestMemory::GpuMutex();
    std::atomic<bool> nested{false};
    std::atomic<bool> holding{false};
    std::atomic<bool> proceed{false};
    std::thread holder([&] {
        GuestMemory::MarkGpuLockPriorityThread(0);
        gpu.lock();
        holding = true;
        while (!proceed.load()) std::this_thread::sleep_for(100us);
        gpu.lock();
        Expect(gpu.try_lock(), "a holder's nested try must succeed while the committer waits");
        nested = true;
        gpu.unlock();
        gpu.unlock();
        gpu.unlock();
    });
    Expect(WaitFor([&] { return holding.load(); }), "the holder did not take the mutex");
    std::thread priority([&] {
        GuestMemory::MarkGpuLockPriorityThread(1);
        gpu.lock();
        gpu.unlock();
    });
    Expect(WaitFor([&] { return gpu.PriorityWaiters() == 1; }), "the priority thread did not wait");
    proceed = true;
    holder.join();
    priority.join();
    Expect(nested.load(), "the holder's nested acquisitions must not wait for the committer");
}

void MutualExclusion(int level) {
    GuestMemory::SetGpuLockPriorityLevelForTest(level);
    auto& gpu = GuestMemory::GpuMutex();
    constexpr int threads = 8;
    constexpr int rounds = 4000;
    std::uint64_t counter = 0;
    std::atomic<int> inside{0};
    std::atomic<bool> overlap{false};
    std::vector<std::thread> workers;
    for (int index = 0; index < threads; ++index) {
        workers.emplace_back([&, index] {
            GuestMemory::MarkGpuLockPriorityThread(index == 0 ? 1 : index == 1 ? 2 : 0);
            for (int round = 0; round < rounds; ++round) {
                const bool tried = (round % 3) == 2 && gpu.try_lock();
                if (!tried) gpu.lock();
                if (inside.fetch_add(1) != 0) overlap = true;
                ++counter;
                inside.fetch_sub(1);
                gpu.unlock();
            }
        });
    }
    for (auto& worker : workers) worker.join();
    Expect(!overlap.load(), "two threads held the GPU mutex at once (level " + std::to_string(level) + ")");
    Expect(counter == static_cast<std::uint64_t>(threads) * rounds, "lost increments under the GPU mutex (level " + std::to_string(level) + ")");
    Expect(gpu.PriorityWaiters() == 0 && gpu.Waiters() == 0, "waiters left after the stress (level " + std::to_string(level) + ")");
}

void ActivityAttribution() {
    CommitterActivity::SetProfiledForTest(true);
    GuestMemory::SetGpuLockPriorityLevelForTest(0);
    static_cast<void>(CommitterActivity::Take());
    auto& gpu = GuestMemory::GpuMutex();
    std::atomic<int> step{0};
    std::atomic<CommitterActivity::Activity> seenWhileBlocked{CommitterActivity::Activity::Idle};
    gpu.lock();
    std::thread committer([&] {
        CommitterActivity::MarkCommitterThread();
        CommitterActivity::SetKind(4);
        CommitterActivity::Enter(CommitterActivity::Activity::Cpu);
        std::this_thread::sleep_for(3ms);
        {
            const CommitterActivity::GpuWaitScope wait;
            std::this_thread::sleep_for(3ms);
        }
        step = 1;
        gpu.lock();
        {
            const CommitterActivity::GpuWaitScope wait;
            std::this_thread::sleep_for(3ms);
        }
        gpu.unlock();
        CommitterActivity::Enter(CommitterActivity::Activity::Idle);
        std::this_thread::sleep_for(3ms);
        CommitterActivity::UnmarkCommitterThread();
    });
    Expect(WaitFor([&] { return step.load() == 1 && gpu.Waiters() == 1; }), "the committer did not block on the GPU mutex");
    std::this_thread::sleep_for(3ms);
    seenWhileBlocked = CommitterActivity::Current();
    Expect(CommitterActivity::CurrentKind() == 4, "the committer's kind must be visible to other threads");
    CommitterActivity::NoteRoomWait(CommitterActivity::Current(), CommitterActivity::CurrentKind(), 5'000'000);
    CommitterActivity::NoteRoomWaitDone();
    gpu.unlock();
    committer.join();
    Expect(seenWhileBlocked.load() == CommitterActivity::Activity::MutexWait, "a committer blocked on the GPU mutex must show as a mutex wait");
    const auto totals = CommitterActivity::Take();
    const auto ms = [&](CommitterActivity::Activity activity, std::size_t kind) { return static_cast<double>(totals.committerNs[static_cast<std::size_t>(activity)][kind]) / 1e6; };
    Expect(ms(CommitterActivity::Activity::Cpu, 4) >= 2.5, "CPU time of kind 4 was not counted");
    Expect(ms(CommitterActivity::Activity::GpuWait, 4) >= 2.5, "an unlocked GPU wait was not counted");
    Expect(ms(CommitterActivity::Activity::GpuWaitHeld, 4) >= 2.5, "a GPU wait under the mutex was not counted as held");
    Expect(ms(CommitterActivity::Activity::MutexWait, 4) >= 2.5, "the GPU mutex wait was not counted");
    Expect(ms(CommitterActivity::Activity::Idle, 4) >= 2.5, "idle time was not counted");
    Expect(totals.roomWaits == 1 && totals.roomWaitNs[static_cast<std::size_t>(CommitterActivity::Activity::MutexWait)][4] == 5'000'000, "a room wait must be attributed to the committer's activity at the time");
    const auto again = CommitterActivity::Take();
    Expect(again.roomWaits == 0 && again.committerNs[static_cast<std::size_t>(CommitterActivity::Activity::Cpu)][4] == 0, "Take must reset the totals");
    std::thread stranger([] {
        CommitterActivity::Enter(CommitterActivity::Activity::GpuWait);
        const CommitterActivity::GpuWaitScope wait;
    });
    stranger.join();
    Expect(CommitterActivity::Current() == CommitterActivity::Activity::Idle, "a thread other than the committer must not change the committer's activity");
    CommitterActivity::SetProfiledForTest(false);
}

}

int main() {
    try {
        LevelGates();
        PriorityFirst();
        TryRefusedWhilePriorityWaits();
        RecursiveHolderNotHeldBack();
        for (const int level : {0, 1, 2}) MutualExclusion(level);
        ActivityAttribution();
        GuestMemory::SetGpuLockPriorityLevelForTest(-1);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    if (failures != 0) {
        std::fprintf(stderr, "%d committer scheduling checks failed\n", failures);
        return 1;
    }
    std::printf("committer scheduling checks passed\n");
    return 0;
}
