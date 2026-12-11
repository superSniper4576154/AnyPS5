#include "prx/libSceAgcDriver/Execution/include/Driver/Dispatch/ComputeLookahead.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Shaders/ShaderRegistry.hpp"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace Lookahead = AgcDriver::DriverDetail::ComputeLookahead;

void Require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error("compute prebuild demand: " + message);
}

unsigned PrebuildThreads() {
    const char* text = std::getenv("APS5_PREBUILD_THREADS");
    return text != nullptr ? std::max(1u, static_cast<unsigned>(std::strtoul(text, nullptr, 10))) : std::max(2u, std::thread::hardware_concurrency() / 2u);
}

struct Demand {
    Demand() { Lookahead::DemandWaiters().fetch_add(1, std::memory_order_relaxed); }
    ~Demand() { End(); }
    Demand(const Demand&) = delete;
    Demand& operator=(const Demand&) = delete;
    void End() {
        if (active) Lookahead::DemandWaiters().fetch_sub(1, std::memory_order_relaxed);
        active = false;
    }
    bool active = true;
};

struct Board {
    std::mutex mutex;
    std::condition_variable changed;
    bool open = false;
    bool speculativeStarted = false;
    unsigned blocking = 0;
    std::vector<char> order;
};

struct OpenOnExit {
    std::shared_ptr<Board> board;
    ~OpenOnExit() {
        {
            std::lock_guard lock(board->mutex);
            board->open = true;
        }
        board->changed.notify_all();
        AgcDriver::DriverDetail::AwaitLibraryPrebuilds();
    }
};

void CheckSpeculativeBuildRunsWhileTheQueueWaits() {
    const auto board = std::make_shared<Board>();
    const OpenOnExit release{board};
    Demand waitingOnA;
    AgcDriver::DriverDetail::SubmitComputePrebuild([board] {
        Lookahead::HoldSpeculativeBuild();
        std::lock_guard lock(board->mutex);
        board->speculativeStarted = true;
        board->changed.notify_all();
    }, 0x1001u);
    std::unique_lock lock(board->mutex);
    const bool started = board->changed.wait_for(lock, std::chrono::seconds(5), [&] { return board->speculativeStarted; });
    const bool stillWaiting = Lookahead::DemandWaiters().load(std::memory_order_relaxed) != 0;
    lock.unlock();
    waitingOnA.End();
    Require(started && stillWaiting, "the build started ahead for program B did not start while queue 0 waited on the pipeline of program A (APS5_PREBUILD_DURING_DEMAND=" + std::string(Lookahead::PrebuildDuringDemand() ? "1" : "0") + ")");
}

void CheckDemandedBuildMovesToTheFront() {
    const unsigned limit = std::max(1u, PrebuildThreads() / 2u);
    const auto board = std::make_shared<Board>();
    const OpenOnExit release{board};
    for (unsigned index = 0; index < limit; ++index) {
        AgcDriver::DriverDetail::SubmitComputePrebuild([board] {
            std::unique_lock lock(board->mutex);
            ++board->blocking;
            board->changed.notify_all();
            board->changed.wait(lock, [&] { return board->open; });
        });
    }
    {
        std::unique_lock lock(board->mutex);
        Require(board->changed.wait_for(lock, std::chrono::seconds(10), [&] { return board->blocking == limit; }), std::to_string(board->blocking) + " of " + std::to_string(limit) + " blocking compute prebuilds started");
    }
    const auto record = [board](char name) {
        return [board, name] {
            std::lock_guard lock(board->mutex);
            board->order.push_back(name);
            board->changed.notify_all();
        };
    };
    constexpr std::uint64_t BuildC = 0x2001u;
    constexpr std::uint64_t BuildD = 0x3001u;
    AgcDriver::DriverDetail::SubmitComputePrebuild(record('C'), BuildC);
    AgcDriver::DriverDetail::SubmitComputePrebuild(record('D'), BuildD);
    Require(!AgcDriver::DriverDetail::PrioritizeComputePrebuild(BuildD), "a demanded build was reported as starting now while every compute slot of the prebuild pool was busy");
    Require(!AgcDriver::DriverDetail::PrioritizeComputePrebuild(0x4001u), "a build that was never submitted was reported as prioritised");
    Require(!AgcDriver::DriverDetail::PrioritizeComputePrebuild(0u), "a build without a key was reported as prioritised");
    std::unique_lock lock(board->mutex);
    board->open = true;
    board->changed.notify_all();
    Require(board->changed.wait_for(lock, std::chrono::seconds(10), [&] { return board->order.size() == 2u; }), "the queued builds did not run after the pool was released");
    Require(board->order.front() == 'D', "the demanded build of program D did not run before the build of program C queued ahead of it");
}

}

int main() {
    try {
        AgcDriver::DriverDetail::Driver::Get();
        CheckSpeculativeBuildRunsWhileTheQueueWaits();
        CheckDemandedBuildMovesToTheFront();
        AgcDriver::DriverDetail::CloseRegistrationPreparation();
        std::puts("compute prebuild demand tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
