#include "prx/libSceAgcDriver/Graphics/include/ParallelCompare.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Queues/WorkerAffinity.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libc/include/HostThread.hpp"
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace AgcDriver::Graphics {
namespace {

std::atomic<unsigned> runningHelpers{0};
thread_local bool servingGpuHolder = false;

class ComparePool {
public:
    explicit ComparePool(unsigned count) {
        stopping = count == 0;
        for (unsigned i = 0; i < count; ++i) {
            workers.push_back(Libc::StartHostThread([this] { work(); }));
            runningHelpers.fetch_add(1, std::memory_order_acq_rel);
        }
    }

    bool Run(std::span<const CompareSpan> spans, std::span<std::uint8_t> equal) {
        std::unique_lock caller(callers, std::try_to_lock);
        if (!caller.owns_lock()) return false;
        const bool gpuHolder = GuestMemory::GpuMutex().HeldByThisThread();
        {
            std::unique_lock lock(mutex);
            if (stopping) return false;
            finished.wait(lock, [&] { return working == 0; });
            jobSpans = spans;
            jobEqual = equal;
            jobGpuHolder = gpuHolder;
            next.store(0, std::memory_order_relaxed);
            done.store(0, std::memory_order_relaxed);
            ++generation;
        }
        wake.notify_all();
        drain(spans, equal);
        std::unique_lock lock(mutex);
        finished.wait(lock, [&] { return working == 0 && done.load(std::memory_order_acquire) == spans.size(); });
        jobSpans = {};
        jobEqual = {};
        jobGpuHolder = false;
        return true;
    }

    void Stop() {
        std::vector<std::thread> joined;
        {
            std::lock_guard caller(callers);
            std::lock_guard lock(mutex);
            stopping = true;
            joined.swap(workers);
        }
        wake.notify_all();
        for (auto& worker : joined) {
            if (worker.get_id() == std::this_thread::get_id()) worker.detach();
            else worker.join();
        }
    }

private:
    void drain(std::span<const CompareSpan> spans, std::span<std::uint8_t> equal) {
        std::size_t compared = 0;
        for (auto index = next.fetch_add(1, std::memory_order_relaxed); index < spans.size(); index = next.fetch_add(1, std::memory_order_relaxed)) {
            const auto& span = spans[index];
            equal[index] = std::memcmp(span.first, span.second, span.bytes) == 0 ? 1 : 0;
            ++compared;
        }
        if (compared != 0) done.fetch_add(compared, std::memory_order_acq_rel);
    }

    void work() {
        AgcDriver::DriverDetail::NameDriverThread("tex-compare");
        std::uint64_t seen = 0;
        std::unique_lock lock(mutex);
        for (;;) {
            wake.wait(lock, [&] { return generation != seen || stopping; });
            if (stopping) break;
            seen = generation;
            const auto spans = jobSpans;
            const auto equal = jobEqual;
            const bool gpuHolder = jobGpuHolder;
            ++working;
            lock.unlock();
            servingGpuHolder = gpuHolder;
            drain(spans, equal);
            servingGpuHolder = false;
            lock.lock();
            --working;
            if (working == 0) finished.notify_all();
        }
        runningHelpers.fetch_sub(1, std::memory_order_acq_rel);
    }

    std::mutex callers;
    std::mutex mutex;
    std::condition_variable wake;
    std::condition_variable finished;
    std::uint64_t generation = 0;
    unsigned working = 0;
    std::span<const CompareSpan> jobSpans;
    std::span<std::uint8_t> jobEqual;
    bool jobGpuHolder = false;
    std::atomic<std::size_t> next{0};
    std::atomic<std::size_t> done{0};
    std::vector<std::thread> workers;
    bool stopping = false;
};

void relax(unsigned& spins) {
    if (++spins % 4096u == 0u) {
        std::this_thread::yield();
        return;
    }
#if defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}

class DigestPool {
public:
    bool Open(unsigned threads) {
        std::lock_guard lock(mutex);
        if (stopping || open) return false;
        while (workers.size() + 1u < threads) {
            workers.push_back(Libc::StartHostThread([this, index = static_cast<unsigned>(workers.size())] { work(index); }));
            runningHelpers.fetch_add(1, std::memory_order_acq_rel);
        }
        open = true;
        helpers.store(threads - 1u, std::memory_order_relaxed);
        wake.notify_all();
        return true;
    }

    void Close() {
        std::lock_guard lock(mutex);
        open = false;
        helpers.store(0, std::memory_order_relaxed);
    }

    void Stop() {
        std::vector<std::thread> joined;
        {
            std::lock_guard lock(mutex);
            stopping = true;
            helpers.store(0, std::memory_order_relaxed);
            joined.swap(workers);
        }
        wake.notify_all();
        for (auto& worker : joined) worker.join();
    }

    bool Run(std::size_t chunks, void (*run)(void*, std::size_t), void* context) {
        if (chunks > IndexMask) return false;
        jobRun = run;
        jobContext = context;
        jobGpuHolder = GuestMemory::GpuMutex().HeldByThisThread();
        done.store(0, std::memory_order_relaxed);
        generation = (generation + 1u) & 0xffffffffu;
        claim.store(generation << 32u | chunks << 16u, std::memory_order_release);
        static_cast<void>(drain());
        for (unsigned spins = 0; done.load(std::memory_order_acquire) != chunks;) relax(spins);
        compares.fetch_add(1, std::memory_order_relaxed);
        ran.fetch_add(chunks, std::memory_order_relaxed);
        return true;
    }

    DigestHelperCounts Counts() const {
        return {compares.load(std::memory_order_relaxed), ran.load(std::memory_order_relaxed), helped.load(std::memory_order_relaxed)};
    }

private:
    static constexpr std::uint64_t IndexMask = 0xffffu;

    std::size_t drain() {
        std::size_t taken = 0;
        auto current = claim.load(std::memory_order_acquire);
        while ((current & IndexMask) < ((current >> 16u) & IndexMask)) {
            if (!claim.compare_exchange_weak(current, current + 1u, std::memory_order_acq_rel, std::memory_order_acquire)) continue;
            servingGpuHolder = jobGpuHolder;
            jobRun(jobContext, static_cast<std::size_t>(current & IndexMask));
            servingGpuHolder = false;
            ++taken;
            done.fetch_add(1, std::memory_order_acq_rel);
            current = claim.load(std::memory_order_acquire);
        }
        return taken;
    }

    void work(unsigned index) {
        AgcDriver::DriverDetail::NameDriverThread("compare-pool");
        std::unique_lock lock(mutex);
        while (!stopping) {
            wake.wait(lock, [&] { return stopping || index < helpers.load(std::memory_order_relaxed); });
            lock.unlock();
            for (unsigned spins = 0; index < helpers.load(std::memory_order_relaxed);) {
                if (const auto taken = drain(); taken != 0) {
                    helped.fetch_add(taken, std::memory_order_relaxed);
                    spins = 0;
                } else {
                    relax(spins);
                }
            }
            lock.lock();
        }
        runningHelpers.fetch_sub(1, std::memory_order_acq_rel);
    }

    std::mutex mutex;
    std::condition_variable wake;
    std::vector<std::thread> workers;
    bool open = false;
    bool stopping = false;
    std::atomic<unsigned> helpers{0};
    std::uint64_t generation = 0;
    void (*jobRun)(void*, std::size_t) = nullptr;
    void* jobContext = nullptr;
    bool jobGpuHolder = false;
    alignas(64) std::atomic<std::uint64_t> claim{0};
    alignas(64) std::atomic<std::size_t> done{0};
    alignas(64) std::atomic<std::uint64_t> compares{0};
    std::atomic<std::uint64_t> ran{0};
    std::atomic<std::uint64_t> helped{0};
};

DigestPool& digestPool() {
    static auto* const pool = new DigestPool;
    return *pool;
}

std::mutex& poolLifecycle() {
    static std::mutex lifecycle;
    return lifecycle;
}

bool& poolStopped() {
    static bool stopped = false;
    return stopped;
}

std::atomic<ComparePool*>& createdPool() {
    static std::atomic<ComparePool*> created{nullptr};
    return created;
}

ComparePool* sharedPool() {
    static ComparePool* const pool = [] {
        std::lock_guard lifecycle(poolLifecycle());
        auto* created = new ComparePool(poolStopped() ? 0u : CompareHelpers());
        createdPool().store(created, std::memory_order_release);
        return created;
    }();
    return pool;
}

}

DigestHelperScope::DigestHelperScope(unsigned threads) {
    if (threads < 2u || !digestPool().Open(std::min(threads, MaxDigestThreads))) return;
    runner.emplace(&RunOnDigestHelpers);
}

DigestHelperScope::~DigestHelperScope() {
    if (!runner.has_value()) return;
    runner.reset();
    digestPool().Close();
}

bool RunOnDigestHelpers(std::size_t chunks, void (*run)(void* context, std::size_t chunk), void* context) {
    return digestPool().Run(chunks, run, context);
}

DigestHelperCounts DigestHelperTotals() {
    return digestPool().Counts();
}

unsigned CompareHelpers() {
    static const unsigned helpers = std::clamp(std::thread::hardware_concurrency() / 8u, 1u, 4u);
    return helpers;
}

void CompareSpansFrom(std::span<const CompareSpan> spans, std::span<std::uint8_t> equal, std::size_t parallelBytes) {
    std::size_t total = 0;
    for (const auto& span : spans) total += span.bytes;
    if (spans.size() > 1 && total >= parallelBytes) {
        if (sharedPool()->Run(spans, equal)) return;
    }
    for (std::size_t index = 0; index < spans.size(); ++index) equal[index] = std::memcmp(spans[index].first, spans[index].second, spans[index].bytes) == 0 ? 1 : 0;
}

void StopCompareHelpers() {
    ComparePool* pool = nullptr;
    {
        std::lock_guard lifecycle(poolLifecycle());
        poolStopped() = true;
        pool = createdPool().load(std::memory_order_acquire);
    }
    if (pool != nullptr) pool->Stop();
    digestPool().Stop();
}

bool CompareHelperServesGpuHolder() {
    return servingGpuHolder;
}

unsigned CompareHelpersRunning() {
    return runningHelpers.load(std::memory_order_acquire);
}

void CompareSpans(std::span<const CompareSpan> spans, std::span<std::uint8_t> equal) {
    CompareSpansFrom(spans, equal, std::size_t{1} << 20u);
}

}
