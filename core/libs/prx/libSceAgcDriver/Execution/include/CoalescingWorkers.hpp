#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_COALESCINGWORKERS_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_COALESCINGWORKERS_HPP

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace AgcDriver {

class CoalescingWorkers {
public:
    using Clock = std::chrono::steady_clock;

    struct Step {
        bool again = false;
        std::chrono::milliseconds delay{0};
    };

    using Work = std::function<Step()>;

    class Lane {
    public:
        Lane(const Lane&) = delete;
        Lane& operator=(const Lane&) = delete;

    private:
        friend class CoalescingWorkers;
        Lane() = default;

        struct Pending {
            Work work;
            Clock::time_point ready{};
            bool held = false;
        };

        static constexpr std::size_t Kinds = 2;
        Pending pending[Kinds];
        bool running = false;
        std::uint64_t completed = 0;
        std::uint64_t replaced = 0;
    };

    explicit CoalescingWorkers(unsigned threadCount, std::function<void()> threadInit = {}) : threadInit(std::move(threadInit)) {
        threadCount = std::max(threadCount, 1u);
        threads.reserve(threadCount);
        for (unsigned index = 0; index < threadCount; ++index) threads.emplace_back([this] {
            if (this->threadInit) this->threadInit();
            run();
        });
    }

    CoalescingWorkers(const CoalescingWorkers&) = delete;
    CoalescingWorkers& operator=(const CoalescingWorkers&) = delete;

    ~CoalescingWorkers() {
        Stop();
    }

    std::shared_ptr<Lane> MakeLane() {
        std::shared_ptr<Lane> lane(new Lane());
        std::lock_guard lock(mutex);
        std::erase_if(lanes, [](const std::shared_ptr<Lane>& other) {
            return other.use_count() == 1 && !other->running && !other->pending[0].held && !other->pending[1].held;
        });
        lanes.push_back(lane);
        return lane;
    }

    void Post(const std::shared_ptr<Lane>& lane, std::size_t kind, Work work, std::chrono::milliseconds delay = std::chrono::milliseconds(0)) {
        {
            std::lock_guard lock(mutex);
            if (stopping) return;
            auto& slot = lane->pending[std::min(kind, Lane::Kinds - 1u)];
            if (slot.held) ++lane->replaced;
            slot.work = std::move(work);
            slot.ready = Clock::now() + delay;
            slot.held = true;
        }
        wake.notify_one();
    }

    void Drop(const std::shared_ptr<Lane>& lane) {
        std::lock_guard lock(mutex);
        for (auto& slot : lane->pending) {
            slot.held = false;
            slot.work = nullptr;
        }
    }

    void WaitIdle() {
        std::unique_lock lock(mutex);
        idle.wait(lock, [&] { return stopping || quiet(); });
    }

    std::uint64_t Completed(const std::shared_ptr<Lane>& lane) {
        std::lock_guard lock(mutex);
        return lane->completed;
    }

    std::uint64_t Replaced(const std::shared_ptr<Lane>& lane) {
        std::lock_guard lock(mutex);
        return lane->replaced;
    }

    unsigned Threads() const {
        return static_cast<unsigned>(threads.size());
    }

    void Stop() {
        {
            std::lock_guard lock(mutex);
            if (stopping) return;
            stopping = true;
            for (auto& lane : lanes) {
                for (auto& slot : lane->pending) {
                    slot.held = false;
                    slot.work = nullptr;
                }
            }
        }
        wake.notify_all();
        idle.notify_all();
        for (auto& thread : threads) {
            if (thread.joinable() && thread.get_id() != std::this_thread::get_id()) thread.join();
        }
    }

private:
    bool quiet() const {
        for (const auto& lane : lanes) {
            if (lane->running) return false;
            for (const auto& slot : lane->pending) {
                if (slot.held) return false;
            }
        }
        return true;
    }

    void run() {
        std::unique_lock lock(mutex);
        for (;;) {
            Lane* chosen = nullptr;
            std::size_t kind = 0;
            Clock::time_point earliest = Clock::time_point::max();
            const auto now = Clock::now();
            for (auto& lane : lanes) {
                if (lane->running) continue;
                for (std::size_t index = 0; index < Lane::Kinds; ++index) {
                    const auto& slot = lane->pending[index];
                    if (!slot.held) continue;
                    if (slot.ready <= now) {
                        if (chosen == nullptr) {
                            chosen = lane.get();
                            kind = index;
                        }
                    } else {
                        earliest = std::min(earliest, slot.ready);
                    }
                    break;
                }
                if (chosen != nullptr) break;
            }
            if (chosen == nullptr) {
                if (stopping) return;
                if (earliest == Clock::time_point::max()) wake.wait(lock);
                else wake.wait_until(lock, earliest);
                continue;
            }
            auto& slot = chosen->pending[kind];
            Work work = std::move(slot.work);
            slot.work = nullptr;
            slot.held = false;
            chosen->running = true;
            lock.unlock();
            Step step;
            try {
                step = work();
            } catch (...) {
                step = Step{};
            }
            lock.lock();
            chosen->running = false;
            ++chosen->completed;
            if (step.again && !stopping && !slot.held) {
                slot.work = std::move(work);
                slot.ready = Clock::now() + step.delay;
                slot.held = true;
            }
            idle.notify_all();
            wake.notify_one();
        }
    }

    std::mutex mutex;
    std::condition_variable wake;
    std::condition_variable idle;
    std::function<void()> threadInit;
    std::vector<std::shared_ptr<Lane>> lanes;
    std::vector<std::thread> threads;
    bool stopping = false;
};

}

#endif
