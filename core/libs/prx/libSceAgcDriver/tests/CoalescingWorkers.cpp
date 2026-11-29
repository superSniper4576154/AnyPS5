#include "prx/libSceAgcDriver/Execution/include/CoalescingWorkers.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace std::chrono_literals;
using AgcDriver::CoalescingWorkers;

void Require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

struct Gate {
    std::mutex mutex;
    std::condition_variable changed;
    bool open = false;

    void Wait() {
        std::unique_lock lock(mutex);
        changed.wait(lock, [&] { return open; });
    }

    void Open() {
        {
            std::lock_guard lock(mutex);
            open = true;
        }
        changed.notify_all();
    }
};

bool Eventually(const std::function<bool()>& condition) {
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    while (std::chrono::steady_clock::now() < deadline) {
        if (condition()) return true;
        std::this_thread::sleep_for(1ms);
    }
    return condition();
}

void CheckOneRunAtATimePerLane() {
    CoalescingWorkers workers(4);
    const auto lane = workers.MakeLane();
    std::atomic<int> inside{0};
    std::atomic<int> overlapped{0};
    std::atomic<int> ran{0};
    for (int index = 0; index < 200; ++index) {
        workers.Post(lane, 0, [&]() -> CoalescingWorkers::Step {
            if (inside.fetch_add(1) != 0) overlapped.fetch_add(1);
            std::this_thread::sleep_for(100us);
            inside.fetch_sub(1);
            ran.fetch_add(1);
            return {};
        });
        if (index % 7 == 0) std::this_thread::sleep_for(200us);
    }
    workers.WaitIdle();
    Require(overlapped.load() == 0, "two works of one lane ran at once");
    Require(ran.load() >= 1, "no work of the lane ran");
    Require(static_cast<std::uint64_t>(ran.load()) == workers.Completed(lane), "the completed count differs from the runs");
    Require(static_cast<std::uint64_t>(ran.load()) + workers.Replaced(lane) == 200u, "a post was neither run nor replaced");
}

void CheckQueuedWorkIsReplaced() {
    CoalescingWorkers workers(2);
    const auto lane = workers.MakeLane();
    Gate gate;
    std::atomic<bool> first{false};
    std::vector<int> order;
    std::mutex orderMutex;
    workers.Post(lane, 0, [&]() -> CoalescingWorkers::Step {
        first = true;
        gate.Wait();
        return {};
    });
    Require(Eventually([&] { return first.load(); }), "the first work did not start");
    for (int value = 1; value <= 5; ++value) {
        workers.Post(lane, 0, [&, value]() -> CoalescingWorkers::Step {
            std::lock_guard lock(orderMutex);
            order.push_back(value);
            return {};
        });
    }
    gate.Open();
    workers.WaitIdle();
    Require(order == std::vector<int>{5}, "only the newest queued work was to run, ran " + std::to_string(order.size()));
    Require(workers.Replaced(lane) == 4u, "four queued works were to be replaced");
}

void CheckKindsRunInOrder() {
    CoalescingWorkers workers(1);
    const auto lane = workers.MakeLane();
    Gate gate;
    std::atomic<bool> started{false};
    std::vector<int> order;
    std::mutex orderMutex;
    workers.Post(lane, 0, [&]() -> CoalescingWorkers::Step {
        started = true;
        gate.Wait();
        return {};
    });
    Require(Eventually([&] { return started.load(); }), "the blocking work did not start");
    workers.Post(lane, 1, [&]() -> CoalescingWorkers::Step {
        std::lock_guard lock(orderMutex);
        order.push_back(1);
        return {};
    });
    workers.Post(lane, 0, [&]() -> CoalescingWorkers::Step {
        std::lock_guard lock(orderMutex);
        order.push_back(0);
        return {};
    });
    gate.Open();
    workers.WaitIdle();
    Require(order == std::vector<int>({0, 1}), "the first kind did not run before the second");
}

void CheckLanesRunInParallel() {
    constexpr unsigned lanes = 6;
    CoalescingWorkers workers(lanes);
    std::atomic<unsigned> arrived{0};
    Gate gate;
    std::vector<std::shared_ptr<CoalescingWorkers::Lane>> all;
    for (unsigned index = 0; index < lanes; ++index) all.push_back(workers.MakeLane());
    for (const auto& lane : all) {
        workers.Post(lane, 0, [&]() -> CoalescingWorkers::Step {
            if (arrived.fetch_add(1) + 1 == lanes) gate.Open();
            gate.Wait();
            return {};
        });
    }
    Require(Eventually([&] { return arrived.load() == lanes; }), "the lanes did not run in parallel");
    workers.WaitIdle();
}

void CheckAgainRepostsAfterDelay() {
    CoalescingWorkers workers(2);
    const auto lane = workers.MakeLane();
    std::atomic<int> runs{0};
    std::vector<std::chrono::steady_clock::time_point> times;
    std::mutex timesMutex;
    workers.Post(lane, 0, [&]() -> CoalescingWorkers::Step {
        {
            std::lock_guard lock(timesMutex);
            times.push_back(std::chrono::steady_clock::now());
        }
        const auto count = runs.fetch_add(1) + 1;
        if (count >= 4) return {};
        return {true, 30ms};
    });
    workers.WaitIdle();
    Require(runs.load() == 4, "a work that asked to run again ran " + std::to_string(runs.load()) + " times");
    for (std::size_t index = 1; index < times.size(); ++index) {
        Require(times[index] - times[index - 1] >= 25ms, "a delayed rerun came early");
    }
}

void CheckNewPostBeatsRepost() {
    CoalescingWorkers workers(2);
    const auto lane = workers.MakeLane();
    std::atomic<int> oldRuns{0};
    std::atomic<int> newRuns{0};
    Gate firstDone;
    workers.Post(lane, 0, [&]() -> CoalescingWorkers::Step {
        oldRuns.fetch_add(1);
        firstDone.Wait();
        return {true, 0ms};
    });
    Require(Eventually([&] { return oldRuns.load() == 1; }), "the old work did not start");
    workers.Post(lane, 0, [&]() -> CoalescingWorkers::Step {
        newRuns.fetch_add(1);
        return {};
    });
    firstDone.Open();
    workers.WaitIdle();
    Require(oldRuns.load() == 1, "the old work reran over a newer post");
    Require(newRuns.load() == 1, "the newer post did not run once");
}

void CheckDelayedWorkDoesNotBlockOthers() {
    CoalescingWorkers workers(1);
    const auto slow = workers.MakeLane();
    const auto quick = workers.MakeLane();
    std::atomic<bool> quickRan{false};
    std::atomic<bool> slowRan{false};
    workers.Post(slow, 0, [&]() -> CoalescingWorkers::Step {
        slowRan = true;
        return {};
    }, 400ms);
    workers.Post(quick, 0, [&]() -> CoalescingWorkers::Step {
        quickRan = true;
        return {};
    });
    Require(Eventually([&] { return quickRan.load(); }), "a ready work waited behind a delayed one");
    Require(!slowRan.load(), "a delayed work ran before its time");
    workers.WaitIdle();
    Require(slowRan.load(), "a delayed work never ran");
}

void CheckThrowingWorkKeepsWorker() {
    CoalescingWorkers workers(1);
    const auto lane = workers.MakeLane();
    workers.Post(lane, 0, []() -> CoalescingWorkers::Step { throw std::runtime_error("expected"); });
    workers.WaitIdle();
    std::atomic<bool> ran{false};
    workers.Post(lane, 0, [&]() -> CoalescingWorkers::Step {
        ran = true;
        return {};
    });
    workers.WaitIdle();
    Require(ran.load(), "the worker did not survive a throwing work");
}

void CheckStopDropsPendingWork() {
    std::atomic<int> ran{0};
    {
        CoalescingWorkers workers(1);
        const auto lane = workers.MakeLane();
        Gate gate;
        std::atomic<bool> started{false};
        workers.Post(lane, 0, [&]() -> CoalescingWorkers::Step {
            started = true;
            gate.Wait();
            ran.fetch_add(1);
            return {true, 0ms};
        });
        Require(Eventually([&] { return started.load(); }), "the blocking work did not start");
        workers.Post(lane, 1, [&]() -> CoalescingWorkers::Step {
            ran.fetch_add(100);
            return {};
        });
        std::thread release([&] {
            std::this_thread::sleep_for(20ms);
            gate.Open();
        });
        workers.Stop();
        release.join();
        workers.Post(lane, 0, [&]() -> CoalescingWorkers::Step {
            ran.fetch_add(1000);
            return {};
        });
    }
    Require(ran.load() == 1, "work ran that was queued at or after the stop");
}

void CheckDroppedLaneRuns() {
    CoalescingWorkers workers(1);
    const auto lane = workers.MakeLane();
    const auto other = workers.MakeLane();
    Gate gate;
    std::atomic<bool> started{false};
    std::atomic<bool> droppedRan{false};
    workers.Post(other, 0, [&]() -> CoalescingWorkers::Step {
        started = true;
        gate.Wait();
        return {};
    });
    Require(Eventually([&] { return started.load(); }), "the blocking work did not start");
    workers.Post(lane, 0, [&]() -> CoalescingWorkers::Step {
        droppedRan = true;
        return {};
    });
    workers.Drop(lane);
    gate.Open();
    workers.WaitIdle();
    Require(!droppedRan.load(), "a dropped work ran");
}

void CheckLaneIsReleasedWhenUnused() {
    CoalescingWorkers workers(1);
    for (int index = 0; index < 64; ++index) {
        const auto lane = workers.MakeLane();
        workers.Post(lane, 0, []() -> CoalescingWorkers::Step { return {}; });
        workers.WaitIdle();
    }
    Require(true, "unreachable");
}

}

int main() {
    try {
        CheckOneRunAtATimePerLane();
        CheckQueuedWorkIsReplaced();
        CheckKindsRunInOrder();
        CheckLanesRunInParallel();
        CheckAgainRepostsAfterDelay();
        CheckNewPostBeatsRepost();
        CheckDelayedWorkDoesNotBlockOthers();
        CheckThrowingWorkKeepsWorker();
        CheckStopDropsPendingWork();
        CheckDroppedLaneRuns();
        CheckLaneIsReleasedWhenUnused();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << "\n";
        return 1;
    }
    std::cout << "coalescing workers tests passed\n";
    return 0;
}
