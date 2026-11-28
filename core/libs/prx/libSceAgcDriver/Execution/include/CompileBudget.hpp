#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_COMPILEBUDGET_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_COMPILEBUDGET_HPP

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <mutex>

namespace AgcDriver {

class CompileBudget {
public:
    class Hold {
    public:
        Hold(CompileBudget& budget, std::uint64_t bytes) : budget(budget), bytes(bytes) {
            std::unique_lock lock(budget.mutex);
            if (bytes > budget.limit) {
                ++budget.waitingAlone;
                budget.released.wait(lock, [&] { return budget.held == 0; });
                --budget.waitingAlone;
            } else {
                budget.released.wait(lock, [&] { return budget.waitingAlone == 0 && budget.held + bytes <= budget.limit; });
            }
            if (budget.memoryGate && budget.held != 0 && budget.memoryGate()) {
                ++budget.memoryWaits;
                while (budget.held != 0 && budget.memoryGate()) budget.released.wait_for(lock, std::chrono::milliseconds(100));
            }
            budget.held += bytes;
            ++budget.holds;
            if (budget.held > budget.peak) budget.peak = budget.held;
        }

        ~Hold() {
            {
                std::lock_guard lock(budget.mutex);
                budget.held -= bytes;
                --budget.holds;
            }
            budget.released.notify_all();
        }

        Hold(const Hold&) = delete;
        Hold& operator=(const Hold&) = delete;

    private:
        CompileBudget& budget;
        std::uint64_t bytes;
    };

    explicit CompileBudget(std::uint64_t limit) : limit(limit) {}

    void SetMemoryGate(std::function<bool()> gate) {
        std::lock_guard lock(mutex);
        memoryGate = std::move(gate);
    }

    bool OverMemory() const {
        std::function<bool()> gate;
        {
            std::lock_guard lock(mutex);
            gate = memoryGate;
        }
        return gate && gate();
    }

    std::uint64_t MemoryWaits() const {
        std::lock_guard lock(mutex);
        return memoryWaits;
    }

    std::uint64_t Peak() const {
        std::lock_guard lock(mutex);
        return peak;
    }

    std::uint64_t Held() const {
        std::lock_guard lock(mutex);
        return held;
    }

    std::uint64_t Holds() const {
        std::lock_guard lock(mutex);
        return holds;
    }

    std::uint64_t WaitingAlone() const {
        std::lock_guard lock(mutex);
        return waitingAlone;
    }

private:
    mutable std::mutex mutex;
    std::condition_variable released;
    std::uint64_t limit;
    std::uint64_t held = 0;
    std::uint64_t holds = 0;
    std::uint64_t peak = 0;
    std::uint64_t waitingAlone = 0;
    std::uint64_t memoryWaits = 0;
    std::function<bool()> memoryGate;
};

inline std::uint64_t BackgroundCompileLimitFor(const char* configured) {
    constexpr std::uint64_t automaticKiB = 8192;
    return (configured != nullptr ? std::strtoull(configured, nullptr, 10) : automaticKiB) * 1024u;
}

inline CompileBudget& BackgroundCompileBudget() {
    static CompileBudget budget(BackgroundCompileLimitFor(std::getenv("APS5_BACKGROUND_COMPILE_KIB")));
    return budget;
}

}

#endif
