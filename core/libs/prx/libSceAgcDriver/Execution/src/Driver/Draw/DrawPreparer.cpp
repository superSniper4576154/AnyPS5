#include "prx/libSceAgcDriver/Execution/include/Driver/Draw/DrawPreparer.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Queues/WorkerAffinity.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/HandoffSpin.hpp"
#include "prx/libc/include/HostThread.hpp"
#include <chrono>
#include <exception>
#include <utility>

namespace AgcDriver::DriverDetail {

namespace {

constexpr std::chrono::microseconds ClaimWait{300};

}

DrawPreparer& DrawPreparer::Get() {
    static auto* preparer = new DrawPreparer(Graphics::DrawAheadThreads());
    return *preparer;
}

DrawPreparer::DrawPreparer(unsigned threadCount) : threadCount(threadCount) {}

DrawPreparer::~DrawPreparer() {
    Stop();
}

std::shared_ptr<DrawPreparer::Job> DrawPreparer::Post(Work work) {
    auto job = std::make_shared<Job>();
    {
        std::lock_guard lock(mutex);
        if (stopping || threadCount == 0) return nullptr;
        if (entries.size() >= MaxQueued) {
            Graphics::NoteDrawAheadMiss(Graphics::DrawAheadMiss::Full);
            return nullptr;
        }
        while (threads.size() < threadCount) threads.push_back(Libc::StartHostThread([this] { run(); }));
        entries.push_back({job, std::move(work)});
        if (sleeping != 0) wake.notify_one();
    }
    Graphics::NoteDrawAheadPosted();
    return job;
}

std::unique_ptr<Graphics::DrawAhead> DrawPreparer::Claim(Job& job) {
    int state = Job::Queued;
    if (job.state.compare_exchange_strong(state, Job::Taken, std::memory_order_acq_rel)) {
        Graphics::NoteDrawAheadMiss(Graphics::DrawAheadMiss::Late);
        return nullptr;
    }
    if (state == Job::Running) {
        const auto started = std::chrono::steady_clock::now();
        if (!GuestMemory::GpuMutex().HeldByThisThread()) SpinUntil(ClaimWait, [&] { return job.state.load(std::memory_order_acquire) != Job::Running; });
        Graphics::NoteDrawAheadWait(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - started).count());
        state = Job::Running;
        if (job.state.compare_exchange_strong(state, Job::Taken, std::memory_order_acq_rel)) {
            Graphics::NoteDrawAheadMiss(Graphics::DrawAheadMiss::Slow);
            return nullptr;
        }
    }
    if (state != Job::Done || !job.state.compare_exchange_strong(state, Job::Taken, std::memory_order_acq_rel)) return nullptr;
    return std::move(job.made);
}

void DrawPreparer::Stop() {
    std::deque<Entry> dropped;
    std::vector<std::thread> joining;
    {
        std::lock_guard lock(mutex);
        stopping = true;
        dropped.swap(entries);
        joining.swap(threads);
    }
    wake.notify_all();
    for (auto& thread : joining) thread.join();
}

void DrawPreparer::run() {
    NameDriverThread("draw-prepare");
    GuestMemory::NameGpuLockThread("draw-prepare");
    std::unique_lock lock(mutex);
    for (;;) {
        ++sleeping;
        wake.wait(lock, [&] { return stopping || !entries.empty(); });
        --sleeping;
        if (stopping) return;
        auto entry = std::move(entries.front());
        entries.pop_front();
        lock.unlock();
        int state = Job::Queued;
        if (entry.job->state.compare_exchange_strong(state, Job::Running, std::memory_order_acq_rel)) {
            std::unique_ptr<Graphics::DrawAhead> made;
            try {
                made = entry.work();
            } catch (...) {
                Graphics::NoteDrawAheadMiss(Graphics::DrawAheadMiss::Threw);
            }
            entry.work = nullptr;
            entry.job->made = std::move(made);
            state = Job::Running;
            if (!entry.job->state.compare_exchange_strong(state, Job::Done, std::memory_order_acq_rel)) {
                const auto abandoned = std::move(entry.job->made);
                if (abandoned != nullptr) abandoned->settled = true;
            }
        }
        entry = {};
        lock.lock();
    }
}

}
