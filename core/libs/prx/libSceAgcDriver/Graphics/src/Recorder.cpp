#include <stdexcept>
#include "prx/libSceAgcDriver/Execution/include/AsyncLog.hpp"
#include "prx/libSceAgcDriver/Execution/include/CommitterActivity.hpp"
#include "prx/libSceAgcDriver/Graphics/include/LeanShaderVariant.hpp"
#include "prx/libc/include/HostThread.hpp"
#include "prx/libSceAgcDriver/Execution/include/ProfileOutput.hpp"
#include "prx/libSceAgcDriver/Execution/include/CaptureTrace.hpp"
#include "prx/libSceAgcDriver/Execution/include/Mutex.hpp"
#include "prx/libSceAgcDriver/Execution/include/ProfileCounter.hpp"
#include "prx/libc/include/HostThreadLocal.hpp"
#include "prx/libc/include/HostThreadSlot.hpp"
#include "prx/libSceAgcDriver/Execution/include/ThreadScratch.hpp"
#include "prx/libSceAgcDriver/Graphics/include/PublishRanges.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/DrawStageTimingKeys.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GpuProfile.hpp"
#include "prx/libSceAgcDriver/Graphics/include/BdaResources.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ReferenceStorage.hpp"
#include "prx/libSceAgcDriver/Graphics/include/DepthSurface.hpp"
#include "prx/libkernel/Time/include/SleepWake.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Resources.hpp"
#include "prx/libSceAgcDriver/Graphics/include/RuntimeSwitches.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ParallelCompare.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Texture.hpp"
#include "prx/libSceAgcDriver/Graphics/include/DeferredDestruction.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestBufferMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/SubmissionSnapshots.hpp"
#include "prx/libSceAgcDriver/Graphics/shaders/MeshArguments_spv.h"
#include "prx/libSceAgcDriver/Graphics/shaders/StagingCopyBack_spv.h"
#include "prx/libSceAgcDriver/Graphics/shaders/StagingCopyBackBound_spv.h"
#include "prx/libSceAgcDriver/Graphics/shaders/SampleCounter_spv.h"
#include "prx/libSceAgcDriver/Graphics/shaders/SampleDumps_spv.h"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/PerformanceOverlay.hpp"
#include "prx/libSceAgcDriver/Execution/include/PerformanceTimer.hpp"
#include "prx/libSceAgcDriver/Execution/include/CriticalPath.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Queues/WorkerAffinity.hpp"
#include "prx/libSceAgcDriver/Execution/include/Pm4Opcodes.hpp"
#include "prx/libc/include/CpuTopology.hpp"
#include "prx/libc/include/RunReport.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "prx/libc/include/GuestArena.hpp"
#include "prx/libSceAgcDriver/Graphics/shaders/DispatchArguments_spv.h"
#include "prx/libSceAgcDriver/Graphics/shaders/StorePageGather_spv.h"
#include "BdaAbi.hpp"
#include "Optimization/ShaderStageInputInfo.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <compare>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <numeric>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>
#include "prx/libc/include/general/AtomicSharedPtr.hpp"

namespace AgcDriver::Graphics {

namespace {

Recorder* activeRecorder = nullptr;
std::uint64_t activations = 0;
std::atomic<unsigned> writeOnlyHazardRecorders{0};

bool DrawProfiled() {
    static const bool profiled = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    return profiled;
}

std::uint64_t syncCounts[5] = {};
// Fence wait time by sync source (APS5_PROFILE_DRAW), and the source CountSync announced for the
// Sync/SyncThrough that follows it on this thread.
double syncWaitedMs[5] = {};
thread_local int announcedSource = 4;
// The call site CountSync named for that sync (nullptr: none; the sync's own return address is
// taken then), and the fence-wait table per (source, site) it feeds (APS5_PROFILE_DRAW, under the
// GpuMutex like finish()): which caller's syncs wait, when the source alone does not say (source
// 0 is every WaitIdle and drain). `activeSyncSite` is the entry of the sync in progress on this
// thread (an index: a nested sync from a completion replaces and restores it), so finish() charges
// each batch's wait to it.
thread_local const void* announcedSite = nullptr;
struct SyncSiteWaits {
    int source;
    const void* site;
    std::uint64_t syncs;
    std::uint64_t batches;
    double waitedMs;
};
std::vector<SyncSiteWaits> syncSites;
constexpr std::size_t NoSyncSite = static_cast<std::size_t>(-1);
constexpr std::size_t SyncSiteLimit = 48;
thread_local std::size_t activeSyncSite = NoSyncSite;

bool SyncSitesProfiled() {
    // APS5_NO_SYNC_SITES=1 leaves only the per-source and per-thread counts.
    static const bool profiled = std::getenv("APS5_PROFILE_DRAW") != nullptr && std::getenv("APS5_NO_SYNC_SITES") == nullptr;
    return profiled;
}

// Begins a sync's attribution: returns the previous active entry for the caller to restore, after
// counting the sync under (source, site). Beyond the table's limit every further site shares the
// last entry (a nullptr site), so the table stays small.
std::size_t BeginSyncSite(int source, const void* site) {
    const auto previous = activeSyncSite;
    if (!SyncSitesProfiled()) return previous;
    auto it = std::find_if(syncSites.begin(), syncSites.end(), [&](const SyncSiteWaits& entry) { return entry.source == source && entry.site == site; });
    if (it == syncSites.end()) {
        if (syncSites.size() >= SyncSiteLimit) {
            it = std::find_if(syncSites.begin(), syncSites.end(), [&](const SyncSiteWaits& entry) { return entry.source == source && entry.site == nullptr; });
            if (it == syncSites.end()) it = syncSites.insert(syncSites.end(), SyncSiteWaits{source, nullptr, 0, 0, 0});
        } else {
            it = syncSites.insert(syncSites.end(), SyncSiteWaits{source, site, 0, 0, 0});
        }
    }
    ++it->syncs;
    activeSyncSite = static_cast<std::size_t>(it - syncSites.begin());
    return previous;
}

void CountSiteWait(double ms) {
    if (activeSyncSite == NoSyncSite || activeSyncSite >= syncSites.size()) return;
    auto& entry = syncSites[activeSyncSite];
    ++entry.batches;
    entry.waitedMs += ms;
}

// The sites by wait, longest first, as "source@+offset syncs/batches/wait" (offsets symbolize with
// nm against the driver's image like the [guestmem] callers; +0x0 is the overflow entry).
std::string SyncSiteReport() {
    static const char* const names[5] = {"idle", "pending-write", "recorded-store", "address-based", "other"};
    std::vector<const SyncSiteWaits*> order;
    for (const auto& entry : syncSites) order.push_back(&entry);
    std::sort(order.begin(), order.end(), [](const SyncSiteWaits* a, const SyncSiteWaits* b) { return a->waitedMs > b->waitedMs; });
    std::string report;
    for (std::size_t i = 0; i < order.size() && i < 8; ++i) {
        char text[96];
        std::snprintf(text, sizeof(text), " %s@+0x%llx %llu/%llu/%.1fs", names[order[i]->source], order[i]->site != nullptr ? GuestMemory::CodeOffset(order[i]->site) : 0ull, static_cast<unsigned long long>(order[i]->syncs), static_cast<unsigned long long>(order[i]->batches), order[i]->waitedMs / 1000);
        report += text;
    }
    return report;
}
// Fence waits by thread and source (APS5_PROFILE_DRAW), keyed by the thread's GpuMutex queue tag:
// a sync waits for the GPU under the mutex, so which worker's syncs (and which kind) hold it against
// queue 0 has to be visible. Its own mutex: the table is read while the report line is printed.
struct ThreadSyncs {
    std::uint32_t tag;
    std::array<std::uint64_t, 5> counts;
    std::array<double, 5> waitedMs;
};
std::vector<ThreadSyncs> threadSyncs;
AgcDriver::Mutex threadSyncsMutex;

// This thread's fence and timeline waits in total (Recorder::ThreadWaitedMs): a caller times a span
// of its own work and reads the difference to learn how much of it was waiting for the GPU.
struct ThreadWaitedSlot {};

void CountThreadSync(int source, double ms) {
    HostThreadSlot<double, ThreadWaitedSlot>::Set(HostThreadSlot<double, ThreadWaitedSlot>::Get() + ms);
    const auto tag = GuestMemory::GpuLockThreadTag();
    std::lock_guard lock(threadSyncsMutex);
    auto it = std::find_if(threadSyncs.begin(), threadSyncs.end(), [&](const ThreadSyncs& thread) { return thread.tag == tag; });
    if (it == threadSyncs.end()) it = threadSyncs.insert(threadSyncs.end(), ThreadSyncs{tag, {}, {}});
    ++it->counts[source];
    it->waitedMs[source] += ms;
}

std::string ThreadSyncReport() {
    static const char* const names[5] = {"idle", "pending-write", "recorded-store", "address-based", "other"};
    std::string report;
    std::lock_guard lock(threadSyncsMutex);
    for (const auto& thread : threadSyncs) {
        char text[64];
        if (thread.tag == 0xffffffffu) std::snprintf(text, sizeof(text), " untagged:");
        else std::snprintf(text, sizeof(text), " queue 0x%x:", thread.tag);
        report += text;
        for (int source = 0; source < 5; ++source) {
            if (thread.counts[source] == 0) continue;
            std::snprintf(text, sizeof(text), " %s %llu/%.1fs", names[source], static_cast<unsigned long long>(thread.counts[source]), thread.waitedMs[source] / 1000);
            report += text;
        }
    }
    return report;
}
// Unlocked timeline waits (WaitSerial): count and time, for the [recorder] line.
std::atomic<std::uint64_t> unlockedWaits{0}, unlockedWaitedUs{0};
// vkQueueSubmit calls and their time (APS5_PROFILE_DRAW; Submit runs under the GpuMutex).
std::uint64_t submitCount = 0;
double submitUs = 0, submitMaxUs = 0;

std::atomic<std::uint64_t> idleSubmits{0}, idleSubmitCommands{0}, idleBusyChecks{0}, overdueSubmits{0}, overdueSubmitCommands{0};

struct UnlockedSubmit {
    VkQueue queue = VK_NULL_HANDLE;
    PFN_vkQueueSubmit submit = nullptr;
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkDeviceWaitIdle waitIdle = nullptr;
    VkCommandBuffer commands = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkSemaphore timeline = VK_NULL_HANDLE;
    std::uint64_t serial = 0;
    VkSemaphore hold = VK_NULL_HANDLE;
    std::uint64_t holdValue = 0;
};

struct UnlockedSubmitFailure {
    VkSemaphore timeline = VK_NULL_HANDLE;
    std::uint64_t serial = 0;
    VkResult result = VK_SUCCESS;
};

enum class DrainReason { Release, Wait, QueueUse };

std::recursive_mutex& QueueMutex() {
    static std::recursive_mutex mutex;
    return mutex;
}

AgcDriver::Mutex unlockedSubmitsMutex;
std::deque<UnlockedSubmit> unlockedSubmits;
std::vector<UnlockedSubmitFailure> unlockedFailures;
std::atomic<std::size_t> unlockedSubmitsPending{0}, unlockedFailureCount{0};
std::atomic<std::uint64_t> unlockedDeferred{0}, unlockedOutside{0}, unlockedUnderWait{0}, unlockedUnderQueue{0}, unlockedOutsideNs{0}, unlockedMaxNs{0}, unlockedFailed{0}, unlockedDropped{0};

void PushUnlockedSubmit(const UnlockedSubmit& entry) {
    std::lock_guard lock(unlockedSubmitsMutex);
    unlockedSubmits.push_back(entry);
    unlockedSubmitsPending.fetch_add(1, std::memory_order_release);
    unlockedDeferred.fetch_add(1, std::memory_order_relaxed);
}

const UnlockedSubmitFailure* FailureOf(VkSemaphore timeline) {
    for (const auto& failure : unlockedFailures) {
        if (failure.timeline == timeline) return &failure;
    }
    return nullptr;
}

std::optional<UnlockedSubmitFailure> UnlockedFailureAtOrBefore(VkSemaphore timeline, std::uint64_t serial) {
    if (unlockedFailureCount.load(std::memory_order_acquire) == 0) return std::nullopt;
    std::lock_guard lock(unlockedSubmitsMutex);
    const auto* failure = FailureOf(timeline);
    if (failure == nullptr || failure->serial > serial) return std::nullopt;
    return *failure;
}

VkResult SubmitUnlockedEntry(const UnlockedSubmit& entry) {
    VkSubmitInfo submission{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submission.commandBufferCount = 1;
    submission.pCommandBuffers = &entry.commands;
    VkTimelineSemaphoreSubmitInfoKHR timelineInfo{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO_KHR};
    const VkPipelineStageFlags holdStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    if (entry.hold != VK_NULL_HANDLE) {
        submission.waitSemaphoreCount = 1;
        submission.pWaitSemaphores = &entry.hold;
        submission.pWaitDstStageMask = &holdStage;
        timelineInfo.waitSemaphoreValueCount = 1;
        timelineInfo.pWaitSemaphoreValues = &entry.holdValue;
    }
    timelineInfo.signalSemaphoreValueCount = 1;
    timelineInfo.pSignalSemaphoreValues = &entry.serial;
    submission.signalSemaphoreCount = 1;
    submission.pSignalSemaphores = &entry.timeline;
    submission.pNext = &timelineInfo;
    return entry.submit(entry.queue, 1, &submission, entry.fence);
}

void NoteUnlockedFailure(const UnlockedSubmit& entry, VkResult result) noexcept {
    if (result == VK_ERROR_DEVICE_LOST && entry.waitIdle != nullptr) static_cast<void>(entry.waitIdle(entry.device));
    unlockedFailed.fetch_add(1, std::memory_order_relaxed);
    std::fprintf(stderr, "[gpu] vkQueueSubmit of recorded batch %llu deferred past the GPU mutex failed (Vulkan result %d); the recorder reports it at its next submit or wait\n", static_cast<unsigned long long>(entry.serial), static_cast<int>(result));
    try {
        std::lock_guard lock(unlockedSubmitsMutex);
        if (FailureOf(entry.timeline) == nullptr) {
            unlockedFailures.push_back({entry.timeline, entry.serial, result});
            unlockedFailureCount.fetch_add(1, std::memory_order_release);
        }
    } catch (...) {
        std::fprintf(stderr, "[gpu] the deferred submit failure of batch %llu could not be recorded\n", static_cast<unsigned long long>(entry.serial));
        std::terminate();
    }
    if (result == VK_ERROR_DEVICE_LOST) {
        try {
            ReportDeviceLost();
        } catch (const std::exception& error) {
            std::fprintf(stderr, "[gpu] device-lost report after a deferred submit failed: %s\n", error.what());
        } catch (...) {
            std::fprintf(stderr, "[gpu] device-lost report after a deferred submit failed with a non-standard exception\n");
        }
    }
}

bool NeedsDrain(VkSemaphore timeline, std::uint64_t through) {
    if (timeline == VK_NULL_HANDLE) return !unlockedSubmits.empty();
    for (const auto& entry : unlockedSubmits) {
        if (entry.timeline == timeline && entry.serial <= through) return true;
    }
    return false;
}

void DrainUnlockedSubmits(DrainReason reason, VkSemaphore timeline = VK_NULL_HANDLE, std::uint64_t through = ~std::uint64_t{0}) noexcept {
    if (unlockedSubmitsPending.load(std::memory_order_acquire) == 0) return;
    const bool underMutex = GuestMemory::GpuMutex().HeldByThisThread();
    for (;;) {
        UnlockedSubmit entry;
        bool dropped = false;
        {
            std::lock_guard lock(unlockedSubmitsMutex);
            if (!NeedsDrain(timeline, through)) return;
            entry = unlockedSubmits.front();
            unlockedSubmits.pop_front();
            dropped = FailureOf(entry.timeline) != nullptr;
        }
        if (dropped) {
            unlockedDropped.fetch_add(1, std::memory_order_relaxed);
            unlockedSubmitsPending.fetch_sub(1, std::memory_order_release);
            continue;
        }
        const auto start = std::chrono::steady_clock::now();
        VkResult result = VK_SUCCESS;
        {
            PerformanceTimer timing(underMutex ? "Recorder.DeferredSubmitLocked" : "Recorder.DeferredSubmit");
            result = SubmitUnlockedEntry(entry);
        }
        if (result != VK_SUCCESS) NoteUnlockedFailure(entry, result);
        unlockedSubmitsPending.fetch_sub(1, std::memory_order_release);
        const auto ns = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
        if (!underMutex) {
            unlockedOutside.fetch_add(1, std::memory_order_relaxed);
            unlockedOutsideNs.fetch_add(ns, std::memory_order_relaxed);
        } else if (reason == DrainReason::Wait) {
            unlockedUnderWait.fetch_add(1, std::memory_order_relaxed);
        } else {
            unlockedUnderQueue.fetch_add(1, std::memory_order_relaxed);
        }
        auto seen = unlockedMaxNs.load(std::memory_order_relaxed);
        while (ns > seen && !unlockedMaxNs.compare_exchange_weak(seen, ns, std::memory_order_relaxed)) {
        }
    }
}

void DrainUnlockedSubmitsThrough(VkSemaphore timeline, std::uint64_t serial) {
    if (unlockedSubmitsPending.load(std::memory_order_acquire) == 0) return;
    const std::lock_guard queueLock(QueueMutex());
    DrainUnlockedSubmits(DrainReason::Wait, timeline, serial);
}

void FlushUnlockedSubmitsThrough(VkSemaphore timeline, std::uint64_t serial) {
    DrainUnlockedSubmitsThrough(timeline, serial);
    if (const auto failure = UnlockedFailureAtOrBefore(timeline, serial)) Check(failure->result, "vkQueueSubmit recorder");
}
// Threads inside a timeline wait with the GpuMutex released (WaitSerial, syncThroughUnlocked): a
// recorder's teardown, after its Sync() made every wait satisfiable, waits until they left the
// semaphore before destroying it. Counted per recorder id (a small fixed array; the waiter cannot
// touch a recorder that may be dying, so it is keyed by the id it copied out), so a replaced
// device's old recorder does not spin on the new device's in-flight waits.
constexpr std::size_t WaiterSlots = 16;
std::atomic<int> unlockedWaiters[WaiterSlots]{};
std::atomic<int>& WaitersOf(std::uint64_t id) { return unlockedWaiters[id % WaiterSlots]; }
// Recorders alive, by id (own mutex, taken under the GpuMutex or with nothing held): a thread that
// released the GpuMutex around a wait learns whether its recorder still exists before touching it.
AgcDriver::Mutex liveRecordersMutex;
std::vector<std::uint64_t> liveRecorders;
std::atomic<std::uint64_t> nextRecorderId{1};
std::atomic<std::uint64_t> samplesPassed{0};
constexpr std::uint32_t SampleFoldCapacity = 64;
constexpr std::uint32_t SampleCounterPushBytes = 28;
constexpr std::uint32_t SegmentSlots = 128;
constexpr std::uint32_t SegmentFoldCapacity = 1024;
constexpr std::uint32_t DumpFoldCapacity = 1024;
constexpr std::uint32_t SampleDumpBytes = 15 * 16 + 8;
constexpr VkDeviceSize DumpListOffset = 16 + 8 * SegmentFoldCapacity;
constexpr std::uint32_t SampleDumpPushBytes = 40;
std::atomic<std::uint64_t> dumpsQueued{0}, dumpsQueuedInPass{0}, dumpsAtOnce{0}, segmentsClosed{0}, dumpFolds{0}, capacityFolds{0};

struct SamplePoolCache {
    VkDevice device;
    PFN_vkDestroyQueryPool destroy;
    AgcDriver::Mutex mutex;
    std::vector<VkQueryPool> free;
    bool closed = false;
    void put(VkQueryPool pool) {
        {
            std::lock_guard lock(mutex);
            if (!closed && free.size() < 256) {
                free.push_back(pool);
                return;
            }
        }
        destroy(device, pool, nullptr);
    }
    VkQueryPool take() {
        std::lock_guard lock(mutex);
        if (free.empty()) return VK_NULL_HANDLE;
        const auto pool = free.back();
        free.pop_back();
        return pool;
    }
    void close() {
        std::lock_guard lock(mutex);
        closed = true;
        for (const auto pool : free) destroy(device, pool, nullptr);
        free.clear();
    }
};

struct SamplePool {
    SamplePool(std::shared_ptr<SamplePoolCache> cache, VkQueryPool pool) : cache(std::move(cache)), pool(pool) {}
    SamplePool(const SamplePool&) = delete;
    SamplePool& operator=(const SamplePool&) = delete;
    ~SamplePool() { cache->put(pool); }
    std::shared_ptr<SamplePoolCache> cache;
    VkQueryPool pool;
};

bool RecorderAlive(std::uint64_t id) {
    std::lock_guard lock(liveRecordersMutex);
    return std::find(liveRecorders.begin(), liveRecorders.end(), id) != liveRecorders.end();
}

// Completion actions in progress on this thread (finish()): a pending-write sync the flush hook
// makes from inside one (a copied buffer's write-back store) is skipped, see SyncThrough.
struct CompletionDepthSlot {};

int completionDepth() {
    return HostThreadSlot<int, CompletionDepthSlot>::Get();
}
// This thread's hook syncs that waited for an unsignaled target (Recorder::ThreadHookWaits).
thread_local std::uint64_t hookRealWaits = 0;

}

bool Recorder::Alive(std::uint64_t id) {
    return RecorderAlive(id);
}

bool Recorder::InCompletion() {
    return completionDepth() != 0;
}

namespace {

// APS5_NO_HOOK_COMPLETION_GUARD=1: the flush hook records the accessing worker's queued labels
// even from inside a completion action, as before (see FlushForAccess).
bool HookCompletionGuard() {
    static const bool guard = std::getenv("APS5_NO_HOOK_COMPLETION_GUARD") == nullptr;
    return guard;
}

// APS5_COMPLETION_STORE_SYNC=1: a store made by a completion action waits for later batches that
// note its range, as before (the wait runs under whichever hold reaped the batch).
bool CompletionStoreSyncs() {
    static const bool enabled = std::getenv("APS5_COMPLETION_STORE_SYNC") != nullptr;
    return enabled;
}

// APS5_HOOK_LOCKED_WAIT=1: the flush hook's pending-write wait stays under the GpuMutex as before.
bool HookLockedWait() {
    static const bool locked = std::getenv("APS5_HOOK_LOCKED_WAIT") != nullptr;
    return locked;
}

// APS5_HOOK_FULL_SYNC=1: the flush hook's recorded-store wait is a full Sync() under the GpuMutex
// (every batch in flight) as before, instead of SyncThrough's targeted, unlocked wait (H1).
bool HookFullSync() {
    static const bool hookFullSync = std::getenv("APS5_HOOK_FULL_SYNC") != nullptr;
    return hookFullSync;
}

// APS5_HOOK_FLUSH_CPU_BLOCKS=0: an access whose every 64 KiB block the CPU wrote since the
// overlapping pending images' generations flushes them as before, instead of the C4 skip (H2:
// StorageTexture::AccessKeptByCpu).
bool HookFlushCpuBlocks() {
    static const bool hookFlushCpuBlocks = [] {
        const char* text = std::getenv("APS5_HOOK_FLUSH_CPU_BLOCKS");
        return text != nullptr && text[0] == '0';
    }();
    return hookFlushCpuBlocks;
}

// What the holds spend on the recorder (APS5_PROFILE_DRAW, all under the GpuMutex, printed at the
// end of the [recorder] line): completions and their time (of which releasing the kept objects),
// pending-write syncs from inside completions (skipped, or waited with the kill switch), reaps and
// the batches they retired, and the flush hook's unlocked waits (with those that found the
// recorder torn down when they retook the mutex, and those that had to wait locked).
struct HoldCounters {
    std::uint64_t completions = 0;
    double completionMs = 0;
    double keptReleaseMs = 0;
    std::uint64_t completionSyncsSkipped = 0;
    std::uint64_t completionSyncsWaited = 0;
    double completionSyncWaitMs = 0;
    std::uint64_t reaps = 0;
    std::uint64_t reapsWithWork = 0;
    std::uint64_t reapBatches = 0;
    double reapMs = 0;
    std::uint64_t hookUnlockedWaits = 0;
    // The GPU wait alone (timeline wait with the mutex released) and, separately, the relock's
    // own wait for the GpuMutex (also counted by the [lock] line under 'hook'), so the two
    // remaining costs, GPU latency and hold contention, stay apart.
    double hookUnlockedWaitMs = 0;
    double hookRelockMs = 0;
    // The same by sync source (1 pending write, 2 recorded store).
    std::array<std::uint64_t, 5> hookUnlockedWaitsBySource{};
    std::array<double, 5> hookUnlockedWaitMsBySource{};
    std::uint64_t hookUnlockedTornDown = 0;
    // Genuine nested hooks (depth >= 2 outside a completion action) that had to wait locked.
    std::uint64_t hookLockedWaits = 0;
};
HoldCounters holdCounters;

// Deferred release of a finished batch's kept objects (and its completion actions, whose captures
// hold some of the same objects): finish() moves them to this list of the finishing thread instead
// of destroying them under the mutex, and the GpuMutex unlock hook (ReleaseDeferredKeeps, set by
// the constructor) hands the list to the release thread once the thread gave up its outermost
// hold. Destroying a ShaderResources with its buffers, descriptor set, textures and pipelines cost
// ~1.5 ms per reap with work, inside whichever hold reaped ('kept objects released', 15.9 s per
// 200 s run), and most reaps are queue 0's own (ReapRecorded before its dispatches), so a release
// on the unlocking thread would still be the frame's time. The destructors touch only their own
// caches' mutexes and the device, never the recorder or GpuMutex, so they need no hold and no
// particular thread (every Vulkan object is externally synchronized per object, and its cache's
// mutex covers its pool); they need the device alive, which ~Recorder guarantees by draining its
// own thread's list, stopping and joining the release thread (it drains the queue before it
// leaves) and waiting for every release still in progress on another thread (`deferredPending`:
// counted up under the mutex, down after each batch's objects are gone) before the device goes.
// The queue is bounded (APS5_RELEASE_QUEUE_MAX batches, default 256): a thread whose hand-off
// would exceed it destroys its batches itself, as it did before the release thread, so memory
// cannot grow behind a release thread that falls behind.
// APS5_RELEASE_UNDER_LOCK=1 destroys them in finish() as before; APS5_RELEASE_ON_UNLOCK=1 destroys
// them on the unlocking thread (no release thread).
struct DeferredBatch {
    std::vector<std::shared_ptr<void>> kept;
    std::vector<std::function<void()>> completions;
};
struct DeferredBatchesTag {};
auto& DeferredBatches() { return HostThreadLocal<std::vector<DeferredBatch>, DeferredBatchesTag>(); }
struct DeferredBytesTag {};
auto& DeferredBytes() { return HostThreadLocal<std::size_t, DeferredBytesTag>(); }
std::vector<DeferredBatch> TakeDeferred() {
    auto taken = std::move(DeferredBatches());
    DeferredBatches().clear();
    DeferredBytes() = 0;
    return taken;
}
std::atomic<std::uint64_t> deferredPending{0};
std::atomic<std::uint64_t> threadReleases{0}, threadObjects{0}, threadReleaseUs{0};
std::atomic<std::uint64_t> inlineReleases{0}, inlineObjects{0}, inlineReleaseUs{0}, inlineOverBound{0};
std::atomic<std::uint64_t> releaseQueueMax{0};

bool ReleaseUnderLock() {
    static const bool locked = std::getenv("APS5_RELEASE_UNDER_LOCK") != nullptr;
    return locked;
}

bool ReleaseOnUnlock() {
    static const bool onUnlock = std::getenv("APS5_RELEASE_ON_UNLOCK") != nullptr;
    return onUnlock;
}

std::size_t ReleaseQueueBound() {
    static const std::size_t bound = [] {
        const char* value = std::getenv("APS5_RELEASE_QUEUE_MAX");
        const auto parsed = value != nullptr ? std::strtoull(value, nullptr, 10) : 0ull;
        return parsed != 0 ? static_cast<std::size_t>(parsed) : std::size_t{256};
    }();
    return bound;
}

// Destroys deferred batches, on the release thread (`onThread`) or on the thread that deferred
// them, and counts each batch off `deferredPending` only once its objects are gone: ~Recorder
// waits for that count.
void DestroyDeferred(std::vector<DeferredBatch> releasing, bool onThread) {
    if (releasing.empty()) return;
    const bool profile = DrawProfiled();
    const auto start = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const auto count = releasing.size();
    std::uint64_t objects = 0;
    for (auto& batch : releasing) {
        objects += batch.kept.size();
        // The completions first (their captures hold some of the objects), then the objects.
        batch.completions.clear();
        batch.kept.clear();
        deferredPending.fetch_sub(1, std::memory_order_acq_rel);
    }
    releasing.clear();
    if (profile) {
        const auto us = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count());
        (onThread ? threadReleases : inlineReleases).fetch_add(count, std::memory_order_relaxed);
        (onThread ? threadObjects : inlineObjects).fetch_add(objects, std::memory_order_relaxed);
        (onThread ? threadReleaseUs : inlineReleaseUs).fetch_add(us, std::memory_order_relaxed);
    }
}

// The release thread's queue: one for the process. The thread is started at the first hand-off and
// stopped and joined by ~Recorder (JoinReleaseThread), after which the next hand-off starts it
// again (a device replacement makes a new recorder). The queue object is leaked so that a static
// destructor never races the thread: at process exit the thread is idle on its condition variable
// (every ~Recorder joined it) or, when no ~Recorder ran, mid-release like any worker thread. Nothing
// is done under `mutex` but the hand-off and the take; `joinMutex` serializes joiners and orders
// before `mutex`; neither is ever taken by a kept object's destructor.
struct ReleaseQueue {
    std::mutex mutex;
    std::condition_variable wake;
    std::vector<DeferredBatch> items;
    std::thread thread;
    bool started = false;
    // Set by a joiner under `mutex` until the thread was joined: the thread leaves once the queue
    // is empty, and hand-offs meanwhile destroy inline (nothing may be queued without a taker).
    bool stop = false;
    AgcDriver::Mutex joinMutex;
};

ReleaseQueue& ReleaseThreadQueue() {
    static ReleaseQueue* const queue = new ReleaseQueue;
    return *queue;
}

void ReleaseThreadMain() {
    CpuTopology::PinHelperThread("release thread");
    AgcDriver::DriverDetail::NameDriverThread("gpu-release");
    auto& queue = ReleaseThreadQueue();
    std::unique_lock lock(queue.mutex);
    for (;;) {
        queue.wake.wait(lock, [&] { return !queue.items.empty() || queue.stop; });
        if (queue.items.empty()) return;
        auto items = std::move(queue.items);
        queue.items.clear();
        lock.unlock();
        DestroyDeferred(std::move(items), true);
        lock.lock();
    }
}

// Stops the release thread once it emptied the queue and joins it (~Recorder, before its device
// goes). Hand-offs made while the thread stops destroy inline, so nothing can sit in the queue
// without a taker; a later hand-off starts the thread again.
void JoinReleaseThread() {
    auto& queue = ReleaseThreadQueue();
    std::lock_guard joining(queue.joinMutex);
    std::thread worker;
    {
        std::lock_guard lock(queue.mutex);
        if (!queue.started) return;
        queue.stop = true;
        worker = std::move(queue.thread);
    }
    queue.wake.notify_all();
    worker.join();
    std::lock_guard lock(queue.mutex);
    queue.started = false;
    queue.stop = false;
}

// The unlock hook: hands what this thread deferred to the release thread, or destroys it here
// (APS5_RELEASE_ON_UNLOCK=1, the queue is full or stopping, or the hand-off cannot be made).
void ReleaseDeferredKeeps();

void AfterGpuUnlock() {
    if (AgcDriver::CriticalPath::Recording() && GuestMemory::GpuMutex().Waiters() != 0) AgcDriver::CriticalPath::Record(AgcDriver::CriticalPath::Kind::MutexRelease, GuestMemory::GpuMutex().Waiters());
    if (Recorder::DeferredTableFills()) Recorder::RunThreadFills();
    Recorder::FlushUnlockedSubmits();
    ReleaseDeferredKeeps();
}

void ReleaseDeferredKeeps() {
    if (DeferredBatches().empty()) return;
    // Taken off the thread's list first: a destructor that took and released the mutex (none is
    // known to) would re-enter here and must find nothing.
    auto releasing = TakeDeferred();
    if (ReleaseOnUnlock()) {
        DestroyDeferred(std::move(releasing), false);
        return;
    }
    auto& queue = ReleaseThreadQueue();
    const bool profile = DrawProfiled();
    bool handedOff = false;
    bool overBound = false;
    try {
        std::lock_guard lock(queue.mutex);
        if (queue.items.size() + releasing.size() > ReleaseQueueBound()) {
            overBound = true;
        } else if (!queue.stop) {
            // The thread before the items: items queued with no thread to take them would keep
            // `deferredPending` up and ~Recorder waiting forever.
            if (!queue.started) {
                queue.thread = Libc::StartHostThread(&ReleaseThreadMain);
                queue.started = true;
            }
            // The allocation before any move: a failure here leaves `releasing` intact for the
            // fallback below, and the moves cannot throw.
            queue.items.reserve(queue.items.size() + releasing.size());
            for (auto& batch : releasing) queue.items.push_back(std::move(batch));
            handedOff = true;
            if (profile) {
                const auto queued = static_cast<std::uint64_t>(queue.items.size());
                auto seen = releaseQueueMax.load(std::memory_order_relaxed);
                while (queued > seen && !releaseQueueMax.compare_exchange_weak(seen, queued, std::memory_order_relaxed)) {
                }
            }
        }
    } catch (...) {
    }
    if (!handedOff) {
        if (profile && overBound) inlineOverBound.fetch_add(releasing.size(), std::memory_order_relaxed);
        DestroyDeferred(std::move(releasing), false);
        return;
    }
    queue.wake.notify_one();
}
// Lock-free state of the active recorder's open batch, read by the queue workers between packets
// and inside WAIT_REG_MEM polls (see the static readers in Recorder.hpp). Written under the mutex.
constexpr std::int64_t NoPendingLabel = std::numeric_limits<std::int64_t>::min();
constexpr BarrierMask PassEndBarrier{VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
constexpr BarrierMask LabelLeadingBarrier{VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
std::atomic<std::int64_t> pendingLabelSince{NoPendingLabel};
std::atomic<std::uint64_t> writeGeneration{0};
std::atomic<std::uint64_t> notedWrites{0};
thread_local std::uint32_t writerQueue = Recorder::UnknownWriter;
thread_local Recorder::WriterSource writerSource{};
thread_local Recorder::ReadOrder readOrder{};
std::atomic<std::uint64_t> publishGeneration{0};

struct OrderedWriteKey {
    std::uint64_t begin = 0;
    std::uint64_t end = 0;
    std::uint32_t writer = Recorder::UnknownWriter;
    auto operator<=>(const OrderedWriteKey&) const = default;
};

using OrderedWriteBatches = std::vector<std::pair<const void*, std::uint64_t>>;
using OrderedWriteMap = std::map<OrderedWriteKey, OrderedWriteBatches>;

constexpr std::uint64_t NarrowOrderedWriteBytes = std::uint64_t{1} << 20u;

struct OrderedWrites {
    std::mutex mutex;
    OrderedWriteMap narrow;
    OrderedWriteMap wide;
    std::unordered_map<const void*, std::vector<OrderedWriteKey>> byBatch;

    OrderedWriteMap& For(const OrderedWriteKey& key) { return key.end - key.begin <= NarrowOrderedWriteBytes ? narrow : wide; }

    template<class Visit>
    bool AnyOverlapping(std::uint64_t address, std::uint64_t end, Visit&& visit) const {
        const OrderedWriteKey from{address >= NarrowOrderedWriteBytes ? address - NarrowOrderedWriteBytes : 0u, 0u, 0u};
        for (auto entry = narrow.lower_bound(from); entry != narrow.end() && entry->first.begin < end; ++entry) {
            if (entry->first.end > address && visit(entry->first, entry->second)) return true;
        }
        for (const auto& [key, batches] : wide) {
            if (key.begin >= end) break;
            if (key.end > address && visit(key, batches)) return true;
        }
        return false;
    }
};

OrderedWrites& OrderedWriteIndex() {
    static OrderedWrites index;
    return index;
}

void IndexOrderedWrite(const void* batch, std::uint64_t begin, std::uint64_t end, std::uint32_t writer, std::uint64_t note) {
    auto& index = OrderedWriteIndex();
    std::lock_guard lock(index.mutex);
    const OrderedWriteKey key{begin, end, writer};
    auto& batches = index.For(key)[key];
    if (std::any_of(batches.begin(), batches.end(), [&](const auto& oldest) { return oldest.first == batch; })) return;
    batches.emplace_back(batch, note);
    index.byBatch[batch].push_back(key);
}

void DropOrderedWrites(const void* batch) noexcept {
    if (Recorder::OrderedReadMode() == Recorder::OrderedReads::Off) return;
    auto& index = OrderedWriteIndex();
    std::lock_guard lock(index.mutex);
    const auto found = index.byBatch.find(batch);
    if (found == index.byBatch.end()) return;
    for (const auto& key : found->second) {
        auto& map = index.For(key);
        const auto entry = map.find(key);
        if (entry == map.end()) continue;
        std::erase_if(entry->second, [&](const auto& oldest) { return oldest.first == batch; });
        if (entry->second.empty()) map.erase(entry);
    }
    index.byBatch.erase(found);
}

void ClearOrderedWrites() {
    auto& index = OrderedWriteIndex();
    std::lock_guard lock(index.mutex);
    index.narrow.clear();
    index.wide.clear();
    index.byBatch.clear();
}

std::atomic<std::uint64_t> completionLabels{0};
std::atomic<std::uint64_t> completionStores{0};
std::atomic<std::uint64_t> writeBackCompletions{0};
std::atomic<std::uint64_t> completionStoresSkipped{0};
std::atomic<std::uint64_t> completionStoresRun{0};
std::atomic<std::uint64_t> commandBuffersFreed{0};
std::atomic<std::uint64_t> fencesKept{0};
// Write-backs noted over a tracked label dword (NoteWrittenBack): a CPU store over a GPU label.
std::atomic<std::uint64_t> writeBacksOverLabels{0};
// Completion labels that entered the pending count at a write-back (see NoteWrittenBack).
std::atomic<std::uint64_t> completionLabelsCountedLate{0};
std::atomic<std::uint64_t> workSinceSubmit{0};

// APS5_COUNT_ALL_COMPLETION_LABELS=1: a completion label also stored on the GPU counts as pending
// from its registration, as before (see Recorder::AfterCompletions).
bool CountAllCompletionLabels() {
    static const bool all = std::getenv("APS5_COUNT_ALL_COMPLETION_LABELS") != nullptr;
    return all;
}

// APS5_NO_PROC_TABLE=1: the recorder resolves its Vulkan entry points per call, as before.
bool ProcTable() {
    static const bool table = std::getenv("APS5_NO_PROC_TABLE") == nullptr;
    return table;
}
// The pending-label table's own mutex: every mutation of a recorder's `labels` holds it (under the
// GPU mutex), so a WAIT_REG_MEM looks a label up with this small lock alone (Recorder::LookupLabel)
// instead of queueing behind a dispatch. `labelTableOwner` is the active recorder while it lives,
// set and cleared under this mutex, so a lookup never touches a table being destroyed. Nothing
// under this mutex takes the GPU mutex (no lock-order cycle).
AgcDriver::Mutex labelTableMutex;
std::atomic<unsigned> injectedSubmitFailures{0};
std::atomic<unsigned> injectedDiscardRegistrationFailures{0};
Recorder* labelTableOwner = nullptr;
// The ranges of the calling worker's queued labels (NoteQueuedLabel, cleared by
// ForgetQueuedLabels): the flush hook, on the same thread, has them recorded before an access that
// overlaps one, through the function the driver installed.
struct QueuedLabelRangesTag {};
auto& QueuedLabelRanges() { return ThreadScratch<std::vector<std::pair<std::uint64_t, std::uint64_t>>, QueuedLabelRangesTag>(); }
struct QueuedLabelsOnThreadTag {};
using QueuedLabelsOnThread = HostThreadSlot<bool, QueuedLabelsOnThreadTag>;
std::atomic<void (*)()> queuedLabelRecorder{nullptr};
// The dwords (with their stamps) this thread noted since its last CloseLabelGroup (see Recorder::CloseLabelGroup).
struct LabelGroupDwordsTag {};
auto& LabelGroupDwords() { return HostThreadLocal<std::vector<std::pair<std::uint64_t, std::uint64_t>>, LabelGroupDwordsTag>(); }
// Late-rule counters (Recorder::LateCounts), per thread: lookups run on the waiting worker.
thread_local Recorder::LateStatistics lateCounts{};

// APS5_LABEL_TRUST_LATE=1 trusts entries with stamp <= afterStamp under the late rule; off by
// default until the frame-rate collapse it produced at the video stage (lt_on: 119 -> 25 presents
// per 10 s with 0 late-trusted waits) is understood.
bool LateTrustEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_LABEL_TRUST_LATE");
        return value != nullptr && std::strcmp(value, "0") != 0;
    }();
    return enabled;
}
// Store-run and queued-label counters (Recorder::StoreCounts), relaxed: they are only reported.
std::atomic<std::uint64_t> storeCount{0}, storeRuns{0}, storesJoined{0}, storesReplaced{0}, storeWawBarriers{0}, storeJoinsRefused{0};
std::atomic<std::uint64_t> keyStoreCount{0}, keyStoreRuns{0}, keyStoreRunsForWriter{0}, keyStoresJoined{0};

// Debug aid: APS5_DCC_KEYS_EACH=1 records every DCC key store at once (see Recorder::QueueKeyStore).
bool KeyStoresEach() {
    static const bool each = std::getenv("APS5_DCC_KEYS_EACH") != nullptr;
    return each;
}
std::atomic<std::uint64_t> queuedLabelsNoted{0}, queuedLabelsOverRecorded{0}, queuedLabelHits{0}, queuedLabelHookRecords{0}, queuedLabelHookInCompletion{0};
// Read-tracking counters (Recorder::ReadCounts), relaxed: they are only reported.
constexpr std::size_t ReadKinds = static_cast<std::size_t>(Recorder::ReadKind::Count);
ProfileCounter readsNoted, readQueries, readStaleIgnored, ownedReadLists;
std::atomic<std::uint64_t> reachNotesDeduplicated{0};
ProfileCounter readHits[ReadKinds];

bool ReadTrackingEnabled() {
    // APS5_COPY_READ_TRACKING=0: no in-place reads are noted; the copy HLE's CPU path then requires
    // an idle recorder (VulkanDevice::CopyBuffer), never less.
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_COPY_READ_TRACKING");
        return value == nullptr || std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

bool LabelRunsEnabled() {
    // Debug aid: APS5_NO_LABEL_RUNS=1 records every store between a barrier pair of its own
    // (APS5_NO_LABEL_BATCHING=1 turns off every label-batching change of Driver.cpp too).
    static const bool enabled = std::getenv("APS5_NO_LABEL_RUNS") == nullptr && std::getenv("APS5_NO_LABEL_BATCHING") == nullptr;
    return enabled;
}

// One store run per batch, recorded at Submit (see Recorder::RecordStore). Debug aid:
// APS5_LABEL_RUNS_INLINE=1 records the stores at once and closes the run at the next command.
bool LabelRunsPerBatch() {
    static const bool perBatch = LabelRunsEnabled() && std::getenv("APS5_LABEL_RUNS_INLINE") == nullptr;
    return perBatch;
}
std::atomic<std::uint64_t> storeRunsAtSubmit{0}, storeRunsForced{0};

// APS5_NO_JOIN_WAW_CHECK=1: a contiguous store joins the pending one without the check against
// the run's recorded stores, as before (see RecordStore).
bool JoinWawCheck() {
    static const bool check = std::getenv("APS5_NO_JOIN_WAW_CHECK") == nullptr;
    return check;
}

// APS5_NO_SEPARATE_QUEUED_LABELS=1: a queued label enters the recorded table and replaces a
// recorded entry of its dword, as before (see NoteQueuedLabel).
bool SeparateQueuedLabels() {
    static const bool separate = std::getenv("APS5_NO_SEPARATE_QUEUED_LABELS") == nullptr;
    return separate;
}

bool QueuedLabelOverlaps(std::uint64_t address, std::size_t bytes) {
    const auto end = address + bytes;
    for (const auto& [begin, finish] : QueuedLabelRanges()) {
        if (address < finish && begin < end) return true;
    }
    return false;
}
// Flush hook statistics: calls, calls whose snapshot check overlapped (the GpuMutex was taken),
// targeted syncs and the batches they left in flight.
std::atomic<std::uint64_t> hookCalls{0}, hookLocks{0}, targetedSyncs{0}, batchesLeftInFlight{0};
// Snapshot maintenance (under the GpuMutex): notes whose range the snapshot already covered (no
// rebuild), rebuilds, and the time the rebuilds took (APS5_PROFILE_DRAW), so their cost is visible.
std::uint64_t snapshotCovered = 0, snapshotRebuilds = 0;
double snapshotRebuildMs = 0;

using WriteRanges = Recorder::WriteRanges;
// The sorted, merged union of the guest ranges every unfinished batch will write. Rebuilt under
// GuestMemory::GpuMutex (the only writer) and read by the flush hook without it: the lock is the
// graphics worker's main stall, so a no-overlap access must not wait for another queue's device
// work. A range leaves the snapshot only after its batch's completions (CPU write-backs) ran, so a
// reader that sees no overlap either precedes the note (the queues are unordered then, as on the
// GPU) or follows the write-back.
AtomicSharedPtr<const WriteRanges> pendingWrites;

bool HookSnapshotEnabled() {
    // Debug aid: APS5_NO_HOOK_SNAPSHOT=1 takes the GpuMutex on every access as before.
    static const bool enabled = std::getenv("APS5_NO_HOOK_SNAPSHOT") == nullptr;
    return enabled;
}

bool SnapshotOverlaps(const WriteRanges* snapshot, std::uint64_t address, std::size_t bytes) {
    if (bytes == 0 || snapshot == nullptr || snapshot->empty()) return false;
    // Merged ranges are ordered by both bounds: the first one ending past the access decides.
    const auto it = std::partition_point(snapshot->begin(), snapshot->end(), [&](const auto& range) { return range.second <= address; });
    return it != snapshot->end() && it->first < address + bytes;
}

bool SnapshotOverlaps(std::uint64_t address, std::size_t bytes) {
    if (bytes == 0) return false;
    const auto snapshot = pendingWrites.load(std::memory_order_acquire);
    return SnapshotOverlaps(snapshot.get(), address, bytes);
}

bool HookClearAccess() {
    static const bool enabled = std::getenv("APS5_NO_HOOK_CLEAR_ACCESS") == nullptr;
    return enabled;
}

struct ThreadWriteRanges {
    std::uint64_t generation = ~std::uint64_t{0};
    std::shared_ptr<const WriteRanges> ranges;
};
struct ThreadWriteRangesTag {};

bool ThreadSnapshotOverlaps(std::uint64_t address, std::size_t bytes) {
    auto& copy = ThreadScratch<ThreadWriteRanges, ThreadWriteRangesTag>();
    const auto generation = publishGeneration.load(std::memory_order_acquire);
    if (copy.generation != generation) {
        copy.ranges = pendingWrites.load(std::memory_order_acquire);
        copy.generation = generation;
    }
    return SnapshotOverlaps(copy.ranges.get(), address, bytes);
}

struct ClearAccessesTag {};
using ClearAccesses = HostThreadSlot<std::uint64_t, ClearAccessesTag>;

struct AccessStoresTag {};
using AccessStores = HostThreadSlot<std::uint64_t, AccessStoresTag>;
struct AccessStoreSerialTag {};
using AccessStoreSerial = HostThreadSlot<std::uint64_t, AccessStoreSerialTag>;

struct HeldPollState {
    std::atomic<std::uint64_t> polls{0};
    std::atomic<std::uint64_t> held{0};
    std::atomic<std::uint64_t> clear{0};
    std::atomic<std::uint64_t> avoided{0};
    std::atomic<std::uint64_t> submits{0};
    std::atomic<std::uint64_t> reaps{0};
    std::atomic<std::uint64_t> reapsWithWork{0};
    std::atomic<std::uint64_t> triesFailed{0};
    std::atomic<std::uint64_t> blockingLocks{0};
    std::atomic<std::uint64_t> verified{0};
    std::atomic<std::uint64_t> mismatched{0};
    std::atomic<std::int64_t> lastReport{0};
};

HeldPollState& HeldPollTotals() {
    static HeldPollState state;
    return state;
}

enum class HeldPollMode : std::uint8_t { Always, HeldOnly, Verify };

HeldPollMode heldPollMode() {
    static const HeldPollMode mode = [] {
        const auto* requested = std::getenv("APS5_LABEL_POLL_HELD_ONLY");
        if (requested == nullptr || std::string_view(requested) == "0") return HeldPollMode::Always;
        return std::string_view(requested) == "verify" ? HeldPollMode::Verify : HeldPollMode::HeldOnly;
    }();
    return mode;
}

bool ClearAccess(std::uint64_t address, std::size_t bytes) {
    return StorageTexture::PendingClearOnThread(address, bytes) && LiveUnitsClear(address, bytes) && !ThreadSnapshotOverlaps(address, bytes);
}

// Whether one merged range of the snapshot contains [address, end) entirely.
bool SnapshotCovers(const WriteRanges* snapshot, std::uint64_t address, std::uint64_t end) {
    if (snapshot == nullptr || snapshot->empty()) return false;
    const auto it = std::partition_point(snapshot->begin(), snapshot->end(), [&](const auto& range) { return range.second <= address; });
    return it != snapshot->end() && it->first <= address && end <= it->second;
}

bool SnapshotCoversAll(const WriteRanges* snapshot, std::span<const std::pair<std::uint64_t, std::uint64_t>> ranges) {
    if (snapshot == nullptr) return false;
    auto covering = snapshot->begin();
    for (const auto& [begin, end] : ranges) {
        while (covering != snapshot->end() && covering->second <= begin) ++covering;
        if (covering == snapshot->end() || covering->first > begin || covering->second < end) return false;
    }
    return true;
}

std::span<const std::pair<std::uint64_t, std::uint64_t>> ReachedPart(const Recorder::ReadList& ranges, std::uint64_t address, std::uint64_t end) {
    if (ranges.empty() || end <= ranges.front().first || ranges.back().second <= address) return {};
    const auto first = std::partition_point(ranges.begin(), ranges.end(), [&](const auto& range) { return range.second <= address; });
    auto last = first;
    while (last != ranges.end() && last->first < end) ++last;
    if (Recorder::VerifiesReachNotes()) {
        const auto part = std::count_if(ranges.begin(), ranges.end(), [&](const auto& range) { return address < range.second && range.first < end; });
        Require(part == last - first, "APS5_SHARED_REACH_NOTES=verify: a shared list reports other ranges than its entries one by one");
    }
    return {first, last};
}

bool ReachesInto(const Recorder::ReadList& ranges, std::uint64_t address, std::uint64_t end) {
    if (ranges.empty() || end <= ranges.front().first || ranges.back().second <= address) return false;
    const auto first = std::partition_point(ranges.begin(), ranges.end(), [&](const auto& range) { return range.second <= address; });
    const bool reached = first != ranges.end() && first->first < end;
    if (Recorder::VerifiesReachNotes()) Require(reached == std::any_of(ranges.begin(), ranges.end(), [&](const auto& range) { return address < range.second && range.first < end; }), "APS5_SHARED_REACH_NOTES=verify: a shared list answers an overlap differently from its entries one by one");
    return reached;
}

enum WaitedOutcome : std::size_t { WaitedReal, WaitedFalse, WaitedUnknown, WaitedOutcomeCount };

struct WaitedWriteRecord {
    std::uint64_t ticket = 0;
    std::uint64_t recorder = 0;
    std::uint64_t serial = 0;
    std::size_t site = 0;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    std::vector<std::pair<std::uint64_t, std::uint32_t>> writers;
    bool exact = false;
    bool reach = false;
    bool unlogged = false;
    bool hit = false;
    bool completed = false;
    bool timed = false;
    double ms = 0;
};

struct WaitedWriteTally {
    std::array<std::array<std::uint64_t, WaitedOutcomeCount>, static_cast<std::size_t>(Recorder::WaitedWriteSite::Count)> counts{};
    std::array<std::array<double, WaitedOutcomeCount>, static_cast<std::size_t>(Recorder::WaitedWriteSite::Count)> ms{};
};

struct WaitedWrites {
    std::mutex mutex;
    std::array<WaitedWriteRecord, 512> ring;
    std::uint64_t nextTicket = 1;
    std::uint64_t evicted = 0;
    WaitedWriteTally window;
    WaitedWriteTally total;
    std::map<std::pair<std::uint64_t, std::uint32_t>, std::pair<std::uint64_t, double>> falseWriters;
    std::chrono::steady_clock::time_point lastReport = std::chrono::steady_clock::now();
};

WaitedWrites& WaitedWriteState() {
    static WaitedWrites state;
    return state;
}

thread_local int waitedWriteSite = -1;
thread_local std::uint64_t completingRecorder = 0;
thread_local std::uint64_t completingSerial = 0;

void TallyWaitedWrite(WaitedWrites& state, WaitedWriteRecord& record, bool evicted) {
    const auto outcome = evicted ? WaitedUnknown : record.exact || record.hit ? WaitedReal : record.unlogged || !record.reach ? WaitedUnknown : WaitedFalse;
    for (auto* tally : {&state.window, &state.total}) {
        ++tally->counts[record.site][outcome];
        tally->ms[record.site][outcome] += record.ms;
    }
    if (outcome == WaitedFalse) {
        for (const auto& writer : record.writers) {
            auto& entry = state.falseWriters[writer];
            ++entry.first;
            entry.second += record.ms;
        }
    }
    if (evicted) ++state.evicted;
    record = WaitedWriteRecord{};
}

std::string WaitedWriteTallyText(const WaitedWriteTally& tally) {
    static constexpr std::array<const char*, static_cast<std::size_t>(Recorder::WaitedWriteSite::Count)> names{"presync texel", "presync keys", "htile", "dcc keys"};
    std::string text;
    for (std::size_t site = 0; site < names.size(); ++site) {
        std::uint64_t waits = 0;
        double ms = 0;
        for (std::size_t outcome = 0; outcome < WaitedOutcomeCount; ++outcome) {
            waits += tally.counts[site][outcome];
            ms += tally.ms[site][outcome];
        }
        char entry[256];
        std::snprintf(entry, sizeof(entry), "%s%s waits %llu (%.1f ms): real %llu (%.1f ms), false %llu (%.1f ms), unknown %llu (%.1f ms)", site == 0 ? "" : "; ", names[site], static_cast<unsigned long long>(waits), ms, static_cast<unsigned long long>(tally.counts[site][WaitedReal]), tally.ms[site][WaitedReal], static_cast<unsigned long long>(tally.counts[site][WaitedFalse]), tally.ms[site][WaitedFalse], static_cast<unsigned long long>(tally.counts[site][WaitedUnknown]), tally.ms[site][WaitedUnknown]);
        text += entry;
    }
    return text;
}

void ReportWaitedWrites() {
    auto& state = WaitedWriteState();
    std::string window;
    std::string total;
    std::string writers;
    std::uint64_t evicted = 0;
    {
        std::lock_guard lock(state.mutex);
        const auto now = std::chrono::steady_clock::now();
        if (now - state.lastReport < std::chrono::seconds(10)) return;
        state.lastReport = now;
        window = WaitedWriteTallyText(state.window);
        total = WaitedWriteTallyText(state.total);
        state.window = WaitedWriteTally{};
        evicted = state.evicted;
        std::vector<std::pair<std::pair<std::uint64_t, std::uint32_t>, std::pair<std::uint64_t, double>>> sorted(state.falseWriters.begin(), state.falseWriters.end());
        std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.second.second > b.second.second; });
        for (std::size_t index = 0; index < sorted.size() && index < 5u; ++index) {
            char entry[128];
            const auto& [writer, count] = sorted[index];
            if (writer.second == Recorder::UnknownWriter) std::snprintf(entry, sizeof(entry), " program 0x%llx queue untagged %llu waits %.1f ms", static_cast<unsigned long long>(writer.first), static_cast<unsigned long long>(count.first), count.second);
            else std::snprintf(entry, sizeof(entry), " program 0x%llx queue 0x%x %llu waits %.1f ms", static_cast<unsigned long long>(writer.first), writer.second, static_cast<unsigned long long>(count.first), count.second);
            writers += entry;
        }
    }
    AgcDriver::ProfilePrint_nid_no_patch("[waited-writes] (10 s, APS5_VERIFY_WAITED_WRITES): by site: %s\n", window.c_str());
    AgcDriver::ProfilePrint_nid_no_patch("[waited-writes] (cumulative): by site: %s; %llu records evicted before their batches completed (counted unknown); top false-wait writers (program 0: unnamed reach note):%s\n", total.c_str(), static_cast<unsigned long long>(evicted), writers.empty() ? " none" : writers.c_str());
}

void WaitedWriteBatchDone(std::uint64_t recorder, std::uint64_t serial) {
    auto& state = WaitedWriteState();
    {
        std::lock_guard lock(state.mutex);
        for (auto& record : state.ring) {
            if (record.ticket == 0 || record.completed || record.recorder != recorder || record.serial > serial) continue;
            record.completed = true;
            if (record.timed) TallyWaitedWrite(state, record, false);
        }
    }
    ReportWaitedWrites();
}

bool SnapshotCovers(std::uint64_t address, std::uint64_t end) {
    const auto snapshot = pendingWrites.load(std::memory_order_acquire);
    return SnapshotCovers(snapshot.get(), address, end);
}

// Attribution of the pending-write syncs the hook makes (the [hooksync] line every 10 s, under
// APS5_PROFILE_DRAW; APS5_NO_HOOKSYNC_PROFILE=1 leaves only the plain counts). Every sync is charged
// to the packet the accessing thread executes and the read site it named (or, when it named none,
// its return addresses), together with the noted range it hit, the batch that noted it and the
// time waited. A small read (up to 64 KiB) has its bytes compared before and after the wait: a
// sync whose bytes come out unchanged although its target batch had not run yet was not needed
// for that read (the noted range was larger than what the GPU wrote, or the GPU wrote the same
// values), which separates false overlaps from real producer/consumer dependencies; see
// HookSyncOutcomes for the cases that prove nothing. All state lives under the GpuMutex, which
// the hook holds.
// Debug aid: APS5_NO_SYNC_THROUGH=1 makes every pending-write sync a full Sync (SyncThrough and
// the attribution's DescribePendingWrite read the same switch).
bool SyncThroughEnabled() {
    static const bool enabled = std::getenv("APS5_NO_SYNC_THROUGH") == nullptr;
    return enabled;
}

bool UnsafeSkipReachWaits() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_UNSAFE_SKIP_REACH_WAITS");
        const bool on = value != nullptr && value[0] != '\0' && value[0] != '0';
        if (on) std::fprintf(stderr, "[unsafe-skip-reach] APS5_UNSAFE_SKIP_REACH_WAITS is set: CPU waits whose only overlap is a reach note are skipped; results are wrong by design (diagnostic only)\n");
        return on;
    }();
    return enabled;
}

void CountSkippedReachWait(bool reach) {
    static std::atomic<std::uint64_t> reachOnly{0};
    static std::atomic<std::uint64_t> nothing{0};
    static std::atomic<std::int64_t> reportedMs{0};
    (reach ? reachOnly : nothing).fetch_add(1, std::memory_order_relaxed);
    const auto nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    auto last = reportedMs.load(std::memory_order_relaxed);
    if (last == 0) {
        reportedMs.compare_exchange_strong(last, nowMs);
        return;
    }
    if (nowMs - last < 10000 || !reportedMs.compare_exchange_strong(last, nowMs)) return;
    AgcDriver::ProfilePrint_nid_no_patch("[unsafe-skip-reach] (10 s) pending-write syncs skipped: %llu over reach notes only, %llu over no pending write\n", static_cast<unsigned long long>(reachOnly.exchange(0, std::memory_order_relaxed)), static_cast<unsigned long long>(nothing.exchange(0, std::memory_order_relaxed)));
}

// Six frames: whether the hook's constructor and FlushGpuWrites are inlined into the GuestMemory
// entry decides at which frame the driver caller sits, so enough are kept to see its own caller.
constexpr std::size_t HookSyncFrames = 6;

struct HookSyncKey {
    std::uint32_t queue;
    std::uint32_t opcode;
    GuestMemory::ReadSite site;
    std::array<unsigned long long, HookSyncFrames> frames;
    bool operator<(const HookSyncKey& other) const {
        return std::tie(queue, opcode, site, frames) < std::tie(other.queue, other.opcode, other.site, other.frames);
    }
};

// Whether the bytes of a small access changed over the wait, split by the state of the target
// batch: only an unchanged access whose target had not run yet (open, or in flight with its fence
// unsignaled) shows the sync was not needed; against a signaled fence the copy made before the
// wait already held the GPU's values, so unchanged proves nothing. A store (ReadSite::Store) is
// counted apart: its sync orders a CPU write after the GPU's, whatever the bytes do.
struct HookSyncOutcomes {
    std::uint64_t unchangedOpen = 0;
    std::uint64_t unchangedPending = 0;
    std::uint64_t unchangedSignaled = 0;
    std::uint64_t changed = 0;
    std::uint64_t stores = 0;
    std::uint64_t unchecked = 0;
};

struct HookSyncTotals {
    std::uint64_t count = 0;
    HookSyncOutcomes outcomes;
    std::uint64_t rangeBytes = 0;
    std::uint64_t accessBytes = 0;
    std::uint64_t copySourceSettled = 0;
    double waitedMs = 0;
};

// Size buckets for the noted ranges and the accesses: <=4K, <=64K, <=1M, <=16M, <=256M, larger.
constexpr std::size_t SizeBuckets = 6;
constexpr const char* SizeBucketNames[SizeBuckets] = {"<=4K", "<=64K", "<=1M", "<=16M", "<=256M", ">256M"};

std::size_t SizeBucket(std::uint64_t bytes) {
    if (bytes <= 4096) return 0;
    if (bytes <= 65536) return 1;
    if (bytes <= (1u << 20u)) return 2;
    if (bytes <= (16u << 20u)) return 3;
    if (bytes <= (256u << 20u)) return 4;
    return 5;
}

struct HookSyncStats {
    std::map<std::array<std::uint32_t, 3>, std::pair<std::uint64_t, double>> byWriters;
    std::map<HookSyncKey, HookSyncTotals> byKey;
    std::map<std::pair<std::uint32_t, std::uint32_t>, HookSyncTotals> byNotes;
    std::map<std::tuple<std::uint32_t, std::uint32_t, Recorder::WriterSource>, HookSyncTotals> bySource;
    std::uint64_t count = 0, openTargets = 0, signaledTargets = 0, batchesFinished = 0;
    HookSyncOutcomes outcomes;
    double waitedMs = 0;
    std::array<std::uint64_t, SizeBuckets> rangeBuckets{};
    std::array<std::uint64_t, SizeBuckets> accessBuckets{};
    std::chrono::steady_clock::time_point lastReport = std::chrono::steady_clock::now();
};

HookSyncStats& HookSyncs() {
    static HookSyncStats stats;
    return stats;
}

bool HookSyncProfiled() {
    static const bool profiled = std::getenv("APS5_PROFILE_DRAW") != nullptr && std::getenv("APS5_NO_HOOKSYNC_PROFILE") == nullptr;
    return profiled;
}

std::string PacketName(std::uint32_t opcode) {
    if (opcode == GuestMemory::NoPacket) return "no-packet";
    if (opcode == 0xffffu) return "flip";
    // 0xfffd is reserved for the deferred-label stores (recordDeferredLabels), once its owner
    // brackets them with SetCurrentPacket; until then they are charged to the following packet.
    if (opcode == 0xfffdu) return "deferred-labels";
    for (const auto& entry : Pm4::Opcodes) {
        if (entry.value == opcode) return std::string(entry.name);
    }
    char text[24];
    std::snprintf(text, sizeof(text), "op 0x%x", opcode);
    return text;
}

std::string NoteKinds(std::uint32_t kinds) {
    std::string text;
    for (const auto& [kind, name] : {std::pair{Recorder::ElementNote, 'e'}, {Recorder::ReachNote, 'r'}, {Recorder::FillNote, 'f'}, {Recorder::OtherNote, 'o'}}) {
        if ((kinds & kind) != 0) text += name;
    }
    return text.empty() ? "-" : text;
}

std::string NoteWriter(const Recorder::WriterSource& source) {
    constexpr std::array names{"no shader", "label", "copy", "sample dump", "image publication", "unit shadow", "CMASK clear", "HTILE clear"};
    if (!source.shader) return names[static_cast<std::size_t>(source.origin)];
    char text[64];
    std::snprintf(text, sizeof(text), "%s 0x%llx v%llu", source.program != 0 ? "dispatch" : "draw", static_cast<unsigned long long>(source.program), static_cast<unsigned long long>(source.variant));
    return text;
}

struct TableStoreTotals {
    std::uint64_t count = 0;
    double waitedMs = 0;
};

struct TableStoreProgram {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> tables;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> named;
    bool read = false;
    std::size_t descriptors = 0;
    std::array<TableStoreTotals, 4> totals{};
    std::uint64_t uses = 0;
    std::uint64_t usesBehindReach = 0;
    std::uint64_t usesBehindWrite = 0;
};

struct TableStoreStats {
    AgcDriver::Mutex mutex;
    std::map<std::uint64_t, TableStoreProgram> programs;
};

TableStoreStats& TableStores() {
    static TableStoreStats stats;
    return stats;
}

void ReadStoreTables(TableStoreProgram& program) {
    program.read = true;
    program.descriptors = 0;
    program.named.clear();
    for (const auto& [begin, end] : program.tables) {
        for (auto page = begin; page < end;) {
            const auto next = std::min(end, (page / 4096u + 1u) * 4096u);
            std::vector<std::array<std::uint32_t, 4>> entries((next - page) / sizeof(std::array<std::uint32_t, 4>));
            if (!entries.empty() && GuestMemory::Accessible(reinterpret_cast<const void*>(page), entries.size() * sizeof(entries[0]))) {
                std::memcpy(entries.data(), reinterpret_cast<const void*>(page), entries.size() * sizeof(entries[0]));
                for (const auto& words : entries) {
                    const ShaderRecompiler::ShaderBufferResource descriptor{{words[0], words[1], words[2], words[3]}};
                    if (descriptor.Type() != 0u || descriptor.Base48() == 0u || descriptor.GetSize() == 0u) continue;
                    program.named.emplace_back(descriptor.Base48(), descriptor.Base48() + descriptor.GetSize());
                    ++program.descriptors;
                }
            }
            page += std::max<std::uint64_t>(entries.size() * sizeof(std::array<std::uint32_t, 4>), sizeof(std::array<std::uint32_t, 4>));
        }
    }
    std::sort(program.named.begin(), program.named.end());
    std::vector<std::pair<std::uint64_t, std::uint64_t>> merged;
    for (const auto& range : program.named) {
        if (!merged.empty() && range.first <= merged.back().second) merged.back().second = std::max(merged.back().second, range.second);
        else merged.push_back(range);
    }
    program.named = std::move(merged);
}

void CountTableStoreWait(const Recorder::PendingNotes& notes, std::uint64_t address, std::size_t bytes, double ms) {
    if ((notes.waitedFor & Recorder::ReachNote) == 0u || !notes.source.shader || notes.source.program == 0u) return;
    auto& stats = TableStores();
    std::lock_guard lock(stats.mutex);
    const auto found = stats.programs.find(notes.source.program);
    if (found == stats.programs.end()) return;
    auto& program = found->second;
    if (!program.read) ReadStoreTables(program);
    const auto after = std::partition_point(program.named.begin(), program.named.end(), [&](const auto& range) { return range.second <= address; });
    const bool inside = after != program.named.end() && after->first < address + bytes;
    const bool alone = notes.waitedFor == Recorder::ReachNote && notes.older == 0u;
    auto& totals = program.totals[program.tables.empty() ? 3u : inside ? 2u : alone ? 0u : 1u];
    ++totals.count;
    totals.waitedMs += ms;
}

std::string TableStoreReport() {
    auto& stats = TableStores();
    std::lock_guard lock(stats.mutex);
    std::string report = "[hooktables] pending-write syncs that met the address-store reach of a program with computed descriptors (10 s), by program: the accesses outside every buffer its tables of 16-byte entries name (only that note unfinished / other notes too), inside one, and without a table; uses are the recorded ones, with a write to a table unfinished at recording (only an address-store reach / a named write):";
    char text[448];
    const auto count = [](std::uint64_t value) { return static_cast<unsigned long long>(value); };
    for (auto& [address, program] : stats.programs) {
        auto& totals = program.totals;
        if (program.uses != 0 || std::any_of(totals.begin(), totals.end(), [](const auto& entry) { return entry.count != 0; })) {
            const auto bytes = std::accumulate(program.named.begin(), program.named.end(), std::uint64_t{0}, [](std::uint64_t sum, const auto& range) { return sum + (range.second - range.first); });
            std::snprintf(text, sizeof(text), " [0x%llx %zu tables, %zu descriptors, %zu ranges, %llu MiB: outside %llu/%.0fms and %llu/%.0fms, inside %llu/%.0fms, no table %llu/%.0fms, uses %llu (%llu/%llu)]", count(address), program.tables.size(), program.descriptors, program.named.size(), count(bytes >> 20u), count(totals[0].count), totals[0].waitedMs, count(totals[1].count), totals[1].waitedMs, count(totals[2].count), totals[2].waitedMs, count(totals[3].count), totals[3].waitedMs, count(program.uses), count(program.usesBehindReach), count(program.usesBehindWrite));
            report += text;
        }
        totals = {};
        program.uses = program.usesBehindReach = program.usesBehindWrite = 0;
        program.read = false;
    }
    return report;
}

std::string HookNoteReport(const HookSyncStats& stats) {
    const auto count = [](std::uint64_t value) { return static_cast<unsigned long long>(value); };
    std::string report = "[hooknotes] pending-write syncs by the notes they met in the batch waited for and in older unfinished ones (10 s; e: shader buffer elements, r: address-store reach, f: fills, o: other; count/ms, unchanged open/unsignaled/signaled, changed, stores, unchecked):";
    char text[320];
    const auto outcomes = [&](const HookSyncTotals& totals) {
        const auto& k = totals.outcomes;
        std::snprintf(text, sizeof(text), "%llu/%.0fms u%llu/%llu/%llu c%llu s%llu n%llu", count(totals.count), totals.waitedMs, count(k.unchangedOpen), count(k.unchangedPending), count(k.unchangedSignaled), count(k.changed), count(k.stores), count(k.unchecked));
        return std::string(text);
    };
    for (const auto& [kinds, totals] : stats.byNotes) report += " [" + NoteKinds(kinds.first) + " after " + NoteKinds(kinds.second) + ": " + outcomes(totals) + "]";
    std::vector<std::pair<const std::tuple<std::uint32_t, std::uint32_t, Recorder::WriterSource>*, const HookSyncTotals*>> hot;
    hot.reserve(stats.bySource.size());
    for (const auto& [key, totals] : stats.bySource) hot.emplace_back(&key, &totals);
    std::sort(hot.begin(), hot.end(), [](const auto& a, const auto& b) { return a.second->waitedMs > b.second->waitedMs; });
    std::snprintf(text, sizeof(text), "; top of %zu by reading queue, notes waited for and writing program (avg noted range):", hot.size());
    report += text;
    for (std::size_t i = 0; i < hot.size() && i < 16; ++i) {
        const auto& [queue, kinds, source] = *hot[i].first;
        const auto& totals = *hot[i].second;
        std::snprintf(text, sizeof(text), " [0x%x %s %s %.0fK: ", queue, NoteKinds(kinds).c_str(), NoteWriter(source).c_str(), totals.rangeBytes / 1024.0 / totals.count);
        report += text;
        report += outcomes(totals);
        if (source.origin == Recorder::NoteOrigin::Copy) report += " copied bytes already final at their source " + std::to_string(totals.copySourceSettled);
        report += "]";
    }
    return report;
}

void ReportHookSyncs(HookSyncStats& stats) {
    std::vector<std::pair<const HookSyncKey*, const HookSyncTotals*>> hot;
    hot.reserve(stats.byKey.size());
    for (const auto& [key, totals] : stats.byKey) hot.emplace_back(&key, &totals);
    std::sort(hot.begin(), hot.end(), [](const auto& a, const auto& b) { return a.second->waitedMs > b.second->waitedMs; });
    std::string report;
    char text[512];
    const auto count = [](std::uint64_t value) { return static_cast<unsigned long long>(value); };
    const auto& o = stats.outcomes;
    std::snprintf(text, sizeof(text), "[hooksync] %llu pending-write syncs waited %.0f ms (10 s); read bytes after the wait: unchanged %llu (target open %llu, in flight unsignaled %llu, signaled %llu), changed %llu; stores %llu, unchecked %llu; targets: %llu open, %llu already signaled, %llu batches finished; noted range:", count(stats.count), stats.waitedMs, count(o.unchangedOpen + o.unchangedPending + o.unchangedSignaled), count(o.unchangedOpen), count(o.unchangedPending), count(o.unchangedSignaled), count(o.changed), count(o.stores), count(o.unchecked), count(stats.openTargets), count(stats.signaledTargets), count(stats.batchesFinished));
    report += text;
    for (std::size_t i = 0; i < SizeBuckets; ++i) {
        if (stats.rangeBuckets[i] == 0) continue;
        std::snprintf(text, sizeof(text), " %s %llu", SizeBucketNames[i], static_cast<unsigned long long>(stats.rangeBuckets[i]));
        report += text;
    }
    report += "; access:";
    for (std::size_t i = 0; i < SizeBuckets; ++i) {
        if (stats.accessBuckets[i] == 0) continue;
        std::snprintf(text, sizeof(text), " %s %llu", SizeBucketNames[i], static_cast<unsigned long long>(stats.accessBuckets[i]));
        report += text;
    }
    report += "; top by wait (queue packet site frames: count/ms, unchanged open/unsignaled/signaled, changed, stores, avg range/access):";
    for (std::size_t i = 0; i < hot.size() && i < 10; ++i) {
        const auto& key = *hot[i].first;
        const auto& totals = *hot[i].second;
        const auto& k = totals.outcomes;
        std::snprintf(text, sizeof(text), " [0x%x %s %s +0x%llx/+0x%llx/+0x%llx/+0x%llx/+0x%llx/+0x%llx: %llu/%.0fms u%llu/%llu/%llu c%llu s%llu %.0fK/%.0fK]", key.queue, PacketName(key.opcode).c_str(), GuestMemory::ReadSiteName(key.site), key.frames[0], key.frames[1], key.frames[2], key.frames[3], key.frames[4], key.frames[5], count(totals.count), totals.waitedMs, count(k.unchangedOpen), count(k.unchangedPending), count(k.unchangedSignaled), count(k.changed), count(k.stores), totals.rangeBytes / 1024.0 / totals.count, totals.accessBytes / 1024.0 / totals.count);
        report += text;
    }
    AgcDriver::ProfilePrint_nid_no_patch("%s\n", report.c_str());
    report = "[hookorder] pending-write syncs by queue, read site and unfinished writers over the access (10 s; u: without a known queue, r: the queue's own computed-address stores, o: its other own writes, f: other queues' before the last unlanded label it passed, l: other queues' later or unordered):";
    for (const auto& [key, totals] : stats.byWriters) {
        std::snprintf(text, sizeof(text), " [0x%x %s %s%s%s%s%s: %llu/%.0fms]", key[0], GuestMemory::ReadSiteName(static_cast<GuestMemory::ReadSite>(key[1])), (key[2] & 1u) != 0u ? "u" : "", (key[2] & 2u) != 0u ? "r" : "", (key[2] & 4u) != 0u ? "o" : "", (key[2] & 8u) != 0u ? "f" : "", (key[2] & 16u) != 0u ? "l" : "", static_cast<unsigned long long>(totals.first), totals.second);
        report += text;
    }
    AgcDriver::ProfilePrint_nid_no_patch("%s\n", report.c_str());
    AgcDriver::ProfilePrint_nid_no_patch("%s\n", HookNoteReport(stats).c_str());
    AgcDriver::ProfilePrint_nid_no_patch("%s\n", TableStoreReport().c_str());
    stats = HookSyncStats{};
}

// Wraps one pending-write sync (constructed before it, under the GpuMutex): gathers what the sync
// waits for and, in the destructor, the time it took and whether the bytes changed.
class HookSyncScope {
public:
    HookSyncScope(const Recorder& recorder, std::uint64_t address, std::size_t bytes) : enabled(HookSyncProfiled()), address(address), bytes(bytes) {
        if (!enabled) return;
        info = recorder.DescribePendingWrite(address, bytes);
        notes = recorder.DescribePendingNotes(address, bytes);
        copySourceSettled = notes.copySource != 0 && (!recorder.PendingWriteOverlaps(notes.copySource, notes.sourceBytes) || recorder.PendingWriteSettled(notes.copySource, notes.sourceBytes));
        auto order = Recorder::ThreadReadOrder();
        if (order.queue == Recorder::UnknownWriter) order.queue = GuestMemory::CurrentPacket().queue;
        const auto kinds = recorder.PendingWriterKinds(address, bytes, order);
        for (std::size_t kind = 0; kind < kinds.size(); ++kind) writers |= kinds[kind] ? 1u << kind : 0u;
        const auto packet = GuestMemory::CurrentPacket();
        key = HookSyncKey{packet.queue, packet.opcode, GuestMemory::CurrentReadSite(), {}};
        // Frame 0 is the hook's caller (the GuestMemory entry, or the driver code when the entry
        // was inlined); the driver code that made the access is one of the next frames.
        GuestMemory::CaptureCallerOffsets(key.frames, 1);
        // The access's bytes are copied raw: a Read here would re-enter the hook. The same access
        // check the accessing code makes guards the copy; a range that fails it is left unchecked.
        // A store's bytes are not compared (counted as a store instead).
        if (!GuestMemory::WritesGuestMemory(key.site) && bytes <= CompareLimit && GuestMemory::Accessible(reinterpret_cast<const void*>(address), bytes)) {
            before.resize(bytes);
            std::memcpy(before.data(), reinterpret_cast<const void*>(address), bytes);
        }
        start = std::chrono::steady_clock::now();
    }
    ~HookSyncScope() {
        if (!enabled) return;
        const auto now = std::chrono::steady_clock::now();
        const auto ms = std::chrono::duration<double, std::milli>(now - start).count();
        auto& stats = HookSyncs();
        auto& totals = stats.byKey[key];
        ++totals.count;
        totals.waitedMs += ms;
        auto& byWriters = stats.byWriters[{key.queue, static_cast<std::uint32_t>(key.site), writers}];
        ++byWriters.first;
        byWriters.second += ms;
        totals.accessBytes += bytes;
        ++stats.count;
        stats.waitedMs += ms;
        stats.accessBuckets[SizeBucket(bytes)] += 1;
        if (info.has_value()) {
            const auto rangeBytes = info->rangeEnd - info->rangeBegin;
            totals.rangeBytes += rangeBytes;
            stats.rangeBuckets[SizeBucket(rangeBytes)] += 1;
            if (info->open) ++stats.openTargets;
            if (info->signaled) ++stats.signaledTargets;
            stats.batchesFinished += info->batchesToFinish;
        }
        // One outcome per sync, on both the key's and the interval's counters.
        const auto outcome = [&]() -> std::uint64_t HookSyncOutcomes::* {
            if (GuestMemory::WritesGuestMemory(key.site)) return &HookSyncOutcomes::stores;
            if (before.empty() || !GuestMemory::Accessible(reinterpret_cast<const void*>(address), bytes)) return &HookSyncOutcomes::unchecked;
            if (std::memcmp(before.data(), reinterpret_cast<const void*>(address), bytes) != 0) return &HookSyncOutcomes::changed;
            // A target already signaled (or no target found: the batch is finishing) had run
            // before the copy, so its unchanged bytes are not evidence of a false overlap.
            if (!info.has_value() || info->signaled) return &HookSyncOutcomes::unchangedSignaled;
            return info->open ? &HookSyncOutcomes::unchangedOpen : &HookSyncOutcomes::unchangedPending;
        }();
        ++(totals.outcomes.*outcome);
        ++(stats.outcomes.*outcome);
        for (auto* noted : {&stats.byNotes[{notes.waitedFor, notes.older}], &stats.bySource[{key.queue, notes.waitedFor, notes.source}]}) {
            ++noted->count;
            noted->waitedMs += ms;
            noted->rangeBytes += notes.sourceBytes;
            noted->accessBytes += bytes;
            if (copySourceSettled) ++noted->copySourceSettled;
            ++(noted->outcomes.*outcome);
        }
        CountTableStoreWait(notes, address, bytes, ms);
        if (now - stats.lastReport > std::chrono::seconds(10)) ReportHookSyncs(stats);
    }
    HookSyncScope(const HookSyncScope&) = delete;
    HookSyncScope& operator=(const HookSyncScope&) = delete;

private:
    static constexpr std::size_t CompareLimit = 65536;
    bool enabled;
    std::uint32_t writers = 0;
    std::uint64_t address;
    std::size_t bytes;
    std::optional<Recorder::PendingWriteInfo> info;
    Recorder::PendingNotes notes;
    bool copySourceSettled = false;
    HookSyncKey key{};
    std::vector<std::byte> before;
    std::chrono::steady_clock::time_point start;
};

// Attribution of the hook's recorded-store syncs (source 2: a pending image's write-back or a unit
// publish was recorded for the access and SyncThrough waits for it), the [hooksync] recorded-store
// line every 10 s under the same switch as HookSyncScope: per (queue, packet, read site), the syncs,
// their wait, the batches in flight at the sync, the C4 classification of the access (every 64 KiB
// block CPU-written since the overlapping images' generations: the store would not change a byte
// the CPU reads), whether the bytes changed over the wait, whether the images overlapped had a
// consumer proof within StorageTexture::DeadImagePresents presents, and the accesses the C4 skip
// took instead of a flush (with the images that left the registry there as an empty write-back
// would have left them). The skips are counted without the GpuMutex (their own mutex); the syncs
// under it.
struct RecordedStoreTotals {
    std::uint64_t count = 0;
    double waitedMs = 0;
    std::uint64_t batchesFinished = 0;
    std::uint64_t cpuWrittenYes = 0, cpuWrittenNo = 0, unclassified = 0, publishOnly = 0;
    std::uint64_t changed = 0, unchanged = 0, unchecked = 0;
    std::uint64_t imagesDead = 0, imagesLive = 0;
    std::uint64_t skipped = 0, flushed = 0, evicted = 0;
};

struct RecordedStoreStats {
    AgcDriver::Mutex mutex;
    std::map<HookSyncKey, RecordedStoreTotals> byKey;
    RecordedStoreTotals totals;
    std::chrono::steady_clock::time_point lastReport = std::chrono::steady_clock::now();
};

RecordedStoreStats& RecordedStoreSyncs() {
    static RecordedStoreStats stats;
    return stats;
}

void ReportRecordedStoreSyncs(RecordedStoreStats& stats) {
    std::vector<std::pair<const HookSyncKey*, const RecordedStoreTotals*>> hot;
    for (const auto& [key, totals] : stats.byKey) hot.emplace_back(&key, &totals);
    std::sort(hot.begin(), hot.end(), [](const auto& a, const auto& b) { return std::tie(a.second->waitedMs, a.second->skipped) > std::tie(b.second->waitedMs, b.second->skipped); });
    const auto count = [](std::uint64_t value) { return static_cast<unsigned long long>(value); };
    const auto& t = stats.totals;
    const auto skips = StorageTexture::TakeHookSkipCounts();
    char text[640];
    std::snprintf(text, sizeof(text), "[hooksync] recorded-store syncs (10 s): %llu waited %.0f ms, %llu batches in flight at them; skipped (cpu-written blocks) %llu / flushed %llu / evicted stale %llu; flushed later after a skip %llu (by the same site %llu); C4 every block CPU-written: yes %llu / no %llu / unclassified %llu (publish only %llu); bytes after the wait: changed %llu, unchanged %llu, unchecked %llu; images overlapped: dead %llu / live %llu (no consumer proof for %llu presents); by queue packet site (count/ms, skipped, cpu-written yes/no, changed/unchanged, dead/live):", count(t.count), t.waitedMs, count(t.batchesFinished), count(t.skipped), count(t.flushed), count(t.evicted), count(skips.flushedAfterSkip), count(skips.flushedAfterSkipSameSite), count(t.cpuWrittenYes), count(t.cpuWrittenNo), count(t.unclassified), count(t.publishOnly), count(t.changed), count(t.unchanged), count(t.unchecked), count(t.imagesDead), count(t.imagesLive), count(StorageTexture::DeadImagePresents));
    std::string report = text;
    for (std::size_t i = 0; i < hot.size() && i < 10; ++i) {
        const auto& key = *hot[i].first;
        const auto& k = *hot[i].second;
        std::snprintf(text, sizeof(text), " [0x%x %s %s +0x%llx/+0x%llx/+0x%llx: %llu/%.0fms k%llu y%llu/n%llu c%llu/u%llu d%llu/l%llu]", key.queue, PacketName(key.opcode).c_str(), GuestMemory::ReadSiteName(key.site), key.frames[0], key.frames[1], key.frames[2], count(k.count), k.waitedMs, count(k.skipped), count(k.cpuWrittenYes), count(k.cpuWrittenNo), count(k.changed), count(k.unchanged), count(k.imagesDead), count(k.imagesLive));
        report += text;
    }
    AgcDriver::ProfilePrint_nid_no_patch("%s\n", report.c_str());
    stats.byKey.clear();
    stats.totals = {};
}

// The key of the access the hook handles now: always inlined into FlushForAccess so that frame 0
// is the hook's caller for the skip counters and the sync scope alike, whatever the inliner does
// with the scope's constructor.
[[gnu::always_inline]] inline HookSyncKey RecordedStoreKey() {
    const auto packet = GuestMemory::CurrentPacket();
    HookSyncKey key{packet.queue, packet.opcode, GuestMemory::CurrentReadSite(), {}};
    GuestMemory::CaptureCallerOffsets(key.frames, 1);
    return key;
}

void CountRecordedStoreSkip(const HookSyncKey& key, std::size_t evicted) {
    auto& stats = RecordedStoreSyncs();
    std::lock_guard lock(stats.mutex);
    for (auto* totals : {&stats.byKey[key], &stats.totals}) {
        ++totals->skipped;
        totals->evicted += evicted;
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - stats.lastReport > std::chrono::seconds(10)) {
        stats.lastReport = now;
        ReportRecordedStoreSyncs(stats);
    }
}

class RecordedStoreSyncScope {
public:
    RecordedStoreSyncScope(const Recorder& recorder, std::uint64_t address, std::size_t bytes, const StorageTexture::AccessClassification& classification, bool stored, const HookSyncKey& key) : enabled(HookSyncProfiled()), address(address), bytes(bytes), classification(classification), stored(stored), key(key) {
        if (!enabled) return;
        batchesInFlight = recorder.InFlightBatches();
        if (!GuestMemory::WritesGuestMemory(key.site) && bytes <= CompareLimit && GuestMemory::Accessible(reinterpret_cast<const void*>(address), bytes)) {
            before.resize(bytes);
            std::memcpy(before.data(), reinterpret_cast<const void*>(address), bytes);
        }
        start = std::chrono::steady_clock::now();
    }
    ~RecordedStoreSyncScope() {
        if (!enabled) return;
        const auto now = std::chrono::steady_clock::now();
        const auto ms = std::chrono::duration<double, std::milli>(now - start).count();
        auto& stats = RecordedStoreSyncs();
        std::lock_guard lock(stats.mutex);
        const auto add = [&](RecordedStoreTotals& totals) {
            ++totals.count;
            totals.waitedMs += ms;
            totals.batchesFinished += batchesInFlight;
            if (stored) ++totals.flushed;
            if (classification.images == 0) ++totals.publishOnly;
            else if (!classification.checked) ++totals.unclassified;
            else ++(classification.allCpuWritten ? totals.cpuWrittenYes : totals.cpuWrittenNo);
            totals.imagesDead += classification.dead;
            totals.imagesLive += classification.live;
            if (before.empty() || !GuestMemory::Accessible(reinterpret_cast<const void*>(address), bytes)) ++totals.unchecked;
            else if (std::memcmp(before.data(), reinterpret_cast<const void*>(address), bytes) != 0) ++totals.changed;
            else ++totals.unchanged;
        };
        add(stats.byKey[key]);
        add(stats.totals);
        if (now - stats.lastReport > std::chrono::seconds(10)) {
            stats.lastReport = now;
            ReportRecordedStoreSyncs(stats);
        }
    }
    RecordedStoreSyncScope(const RecordedStoreSyncScope&) = delete;
    RecordedStoreSyncScope& operator=(const RecordedStoreSyncScope&) = delete;

private:
    static constexpr std::size_t CompareLimit = 65536;
    bool enabled;
    std::uint64_t address;
    std::size_t bytes;
    StorageTexture::AccessClassification classification;
    bool stored;
    HookSyncKey key;
    std::size_t batchesInFlight = 0;
    std::vector<std::byte> before;
    std::chrono::steady_clock::time_point start;
};

struct SpeculativeRead {
    std::atomic<int> phase{0};
    std::uint64_t address = 0;
    std::size_t bytes = 0;
    std::vector<std::byte> consumed;
    bool abandoned = false;
    std::uint64_t program = 0;
    std::uint32_t opcode = 0;
    std::uint32_t queue = 0;
    std::uint64_t serial = 0;
    bool open = false;
    std::uint64_t rangeBegin = 0;
    std::uint64_t rangeEnd = 0;
};

struct SpeculationState {
    bool active = false;
    std::shared_ptr<SpeculativeRead> pending;
};

struct SpeculationTag {};

SpeculationState& Speculation() {
    return HostThreadLocal<SpeculationState, SpeculationTag>();
}

std::atomic<std::uint64_t> speculatedReads{0};
std::atomic<std::uint64_t> verifiedReads{0};
std::atomic<std::uint64_t> abandonedReads{0};
std::atomic<std::int64_t> speculationReportMs{0};

std::string SpeculativeBytes(std::span<const std::byte> bytes) {
    std::string text = "0x";
    char digits[3];
    for (std::size_t index = bytes.size(); index-- > 0;) {
        std::snprintf(digits, sizeof(digits), "%02x", static_cast<unsigned>(bytes[index]));
        text += digits;
    }
    return text;
}

void ReportSpeculativeReads() {
    const auto nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    auto last = speculationReportMs.load(std::memory_order_relaxed);
    if (last == 0) {
        speculationReportMs.compare_exchange_strong(last, nowMs);
        return;
    }
    if (nowMs - last < 10000 || !speculationReportMs.compare_exchange_strong(last, nowMs)) return;
    AgcDriver::ProfilePrint_nid_no_patch("[speculative-reads] (cumulative) %llu capture reads skipped their pending-write wait (APS5_SPECULATE_CAPTURE_READS), %llu verified unchanged at their writer's completion, %llu abandoned unused, 0 mismatches\n", static_cast<unsigned long long>(speculatedReads.load(std::memory_order_relaxed)), static_cast<unsigned long long>(verifiedReads.load(std::memory_order_relaxed)), static_cast<unsigned long long>(abandonedReads.load(std::memory_order_relaxed)));
}

void VerifySpeculativeRead(const SpeculativeRead& read) {
    if (read.abandoned) {
        abandonedReads.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    std::vector<std::byte> now(read.consumed.size());
    GuestMemory::ReadCommittedUnsynced(read.address, now);
    if (now == read.consumed) {
        verifiedReads.fetch_add(1, std::memory_order_relaxed);
        ReportSpeculativeReads();
        return;
    }
    char head[512];
    std::snprintf(head, sizeof(head), "[speculative-read] the capture of program 0x%llx for %s on queue 0x%x read %zu bytes at 0x%llx as %s without waiting for the pending GPU write of batch %llu%s noted over [0x%llx, 0x%llx), and they were %s when that batch completed; the capture used the old bytes (APS5_SPECULATE_CAPTURE_READS), so the run stops\n", static_cast<unsigned long long>(read.program), PacketName(read.opcode).c_str(), read.queue, read.consumed.size(), static_cast<unsigned long long>(read.address), SpeculativeBytes(read.consumed).c_str(), static_cast<unsigned long long>(read.serial), read.open ? " (open at the read)" : "", static_cast<unsigned long long>(read.rangeBegin), static_cast<unsigned long long>(read.rangeEnd), SpeculativeBytes(now).c_str());
    std::fputs(head, stderr);
    std::fflush(stderr);
    std::abort();
}

void CompleteSpeculativeRead(const std::shared_ptr<SpeculativeRead>& read, int phase) {
    if (read->phase.exchange(phase, std::memory_order_acq_rel) != 0) VerifySpeculativeRead(*read);
}

bool SpeculativeCaptureReadsEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_SPECULATE_CAPTURE_READS");
        return value != nullptr && std::string_view(value) != "0";
    }();
    return enabled;
}

bool NoteSpeculativeRead(Recorder& recorder, std::uint64_t address, std::size_t bytes) {
    if (!SpeculativeCaptureReadsEnabled()) return false;
    auto& speculation = Speculation();
    if (!speculation.active || speculation.pending != nullptr || completionDepth() != 0) return false;
    auto read = std::make_shared<SpeculativeRead>();
    read->address = address;
    read->bytes = bytes;
    const auto packet = GuestMemory::CurrentPacket();
    read->opcode = packet.opcode;
    read->queue = packet.queue;
    if (const auto info = recorder.DescribePendingWrite(address, bytes); info.has_value()) {
        read->serial = info->serial;
        read->open = info->open;
        read->rangeBegin = info->rangeBegin;
        read->rangeEnd = info->rangeEnd;
    }
    speculation.pending = read;
    recorder.OnWriterComplete(address, bytes, [read] { CompleteSpeculativeRead(read, 2); });
    speculatedReads.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// GuestMemory flush hook: a CPU access to memory that recorded GPU work will write waits for that
// work first; then storage image results pending for the range are stored. The recorder is only
// dereferenced under the GpuMutex (it is destroyed with its device under that lock).
void FlushForAccess(std::uint64_t address, std::size_t bytes) {
    if (DrawProfiled()) hookCalls.fetch_add(1, std::memory_order_relaxed);
    static const std::uint32_t fullSyncSites = [] {
        const char* text = std::getenv("APS5_HOOK_FULL_SYNC_SITES");
        if (text == nullptr) return 0u;
        if (std::string_view(text) == "all") return ~0u;
        char* end = nullptr;
        const auto mask = std::strtoul(text, &end, 16);
        Require(end != text && *end == '\0', "APS5_HOOK_FULL_SYNC_SITES must be all or a hex mask of read sites");
        return static_cast<std::uint32_t>(mask);
    }();
    if (fullSyncSites != 0u && completionDepth() == 0 && ((fullSyncSites >> static_cast<unsigned>(GuestMemory::CurrentReadSite())) & 1u) != 0u) {
        GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Hook);
        std::lock_guard gpu(GuestMemory::GpuMutex());
        if (auto* recorder = Recorder::Active(); recorder != nullptr) {
            static const bool trace = std::getenv("APS5_TRACE_HOOK_FULL_SYNC") != nullptr;
            static std::atomic<std::uint64_t> events{0};
            const bool busy = !recorder->Idle();
            const bool noted = busy && recorder->PendingWriteOverlaps(address, bytes);
            const bool queued = busy && recorder->QueuedStoreOverlaps(address, bytes);
            std::vector<std::byte> before;
            if (trace && busy && bytes <= 4096 && GuestMemory::Accessible(reinterpret_cast<const void*>(address), bytes)) {
                before.resize(bytes);
                GuestMemory::ReadCommittedUnsynced(address, before);
            }
            recorder->Sync();
            if (trace && busy) {
                int changed = -1;
                if (!before.empty()) {
                    std::vector<std::byte> after(bytes);
                    GuestMemory::ReadCommittedUnsynced(address, after);
                    changed = after != before ? 1 : 0;
                }
                std::fprintf(stderr, "[hook-full-sync] #%llu site %s 0x%zx bytes at 0x%llx: recorder busy, pending write noted %d, queued store %d, bytes changed by the sync %d%s\n", static_cast<unsigned long long>(events.fetch_add(1, std::memory_order_relaxed)), GuestMemory::ReadSiteName(GuestMemory::CurrentReadSite()), bytes, static_cast<unsigned long long>(address), noted ? 1 : 0, queued ? 1 : 0, changed, changed == 1 && !noted && !queued ? " (MISSED: no note covered the write)" : "");
            }
        }
    }
    GuestBufferMemory::ObserveCpuAccess(address, bytes);
    GuestBufferMemory::FlushLazyCopyBacks(address, bytes, true);
    // A label this worker queued but has not recorded writes the range: in queue order the label
    // precedes this access, so the group is recorded first (it then notes the range as a pending
    // write of the open batch, and the check below syncs on it like any recorded store). Not from
    // inside a completion action (a write-back store made while a batch is reaped): the record
    // would reap nested in the reap in progress, landing later batches' write-backs before the
    // rest of this one's, and this queue's queued label follows every batch of its own in flight
    // anyway, so the write-back landing first is the order the hardware gives.
    static_cast<void>(Recorder::RecordQueuedLabelsOver(address, bytes));
    if (HookClearAccess() && HookSnapshotEnabled() && !HookFlushCpuBlocks() && ClearAccess(address, bytes) && !(GuestMemory::CurrentReadSite() == GuestMemory::ReadSite::HostWrite && HostWriteWaitsForPublish(address, bytes, HostWritePublishOverlapOnly()))) {
        ClearAccesses::Set(ClearAccesses::Get() + 1);
        return;
    }
    bool speculated = false;
    if (!HookSnapshotEnabled() || SnapshotOverlaps(address, bytes)) {
        hookLocks.fetch_add(1, std::memory_order_relaxed);
        GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Hook);
        std::lock_guard gpu(GuestMemory::GpuMutex());
        if (auto* recorder = Recorder::Active(); recorder != nullptr && recorder->PendingWriteOverlaps(address, bytes) && !(speculated = NoteSpeculativeRead(*recorder, address, bytes))) {
            const HookSyncScope attribution(*recorder, address, bytes);
            Recorder::CountSync(1);
            // The wait runs without the mutex when this acquisition is the outermost one (a stage-A
            // read, a game thread); the recorder is not dereferenced after the call.
            recorder->SyncThrough(address, bytes, true);
        }
    }
    const auto site = GuestMemory::CurrentReadSite();
    const auto scope = site != GuestMemory::ReadSite::Store ? PublishScope::Whole : PublishScope::PartialUnits;
    const bool waited = completionDepth() != 0;
    bool published = false;
    // The classification is made before the store (the store changes what it measures); profile only.
    StorageTexture::AccessClassification classification{};
    if (HookSyncProfiled()) StorageTexture::ClassifyAccess(address, bytes, classification);
    // C4: an access whose every 64 KiB block the CPU wrote since the overlapping images' generations
    // reads the same bytes with or without their store (the store keeps those blocks), so the
    // images stay pending (short of the layers the store would have left empty-handed anyway) and
    // only the unit shadows over the range are published; with no image over the range that
    // publish is all FlushPending would do (one registry scan, not two).
    bool stored = false;
    std::size_t images = 0, evicted = 0;
    const auto heldSerial = StorageTexture::PendingSerial();
    const bool deferred = StorageTexture::DeferToMirror(address, bytes);
    const bool kept = !deferred && !HookFlushCpuBlocks() && StorageTexture::AccessKeptByCpu(address, bytes, &images, &evicted);
    if (deferred || kept || (images == 0 && !HookFlushCpuBlocks())) {
        stored = StorageTexture::WaitForFlushing(address, bytes);
        published = StorageTexture::PublishShadowsOnly(address, bytes, scope, "memory access", waited);
        if (kept && HookSyncProfiled()) CountRecordedStoreSkip(RecordedStoreKey(), evicted);
    } else {
        stored = StorageTexture::FlushPending(address, bytes, nullptr, "memory access", scope, &published, waited);
    }
    if (stored || published) {
        AccessStores::Set(AccessStores::Get() + 1);
        AccessStoreSerial::Set(heldSerial);
    }
    const bool publishInProgress = site == GuestMemory::ReadSite::HostWrite && HostWriteWaitsForPublish(address, bytes, HostWritePublishOverlapOnly());
    if (stored || published || publishInProgress || (completionDepth() == 0 && !speculated && SnapshotOverlaps(address, bytes))) {
        // Stores into imported memory were only recorded; the CPU is about to read them. The wait
        // targets the batch holding them (the open one: SyncThrough submits it) and runs with the
        // mutex released when this acquisition is the outermost; a nested hook waits locked through
        // that batch ([lock] 'locked GPU waits'). Inside a completion action the store must land
        // before the completing batch's CPU write-back (an older result under a newer one), which
        // only the full Sync() gives there.
        GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Hook);
        std::lock_guard gpu(GuestMemory::GpuMutex());
        if (auto* recorder = Recorder::Active(); recorder != nullptr) {
            const RecordedStoreSyncScope attribution(*recorder, address, bytes, classification, stored, HookSyncProfiled() ? RecordedStoreKey() : HookSyncKey{});
            Recorder::CountSync(2);
            if (HookFullSync() || completionDepth() != 0) recorder->Sync();
            else recorder->SyncThrough(address, bytes, true);
        }
    }
}

}

static bool CheckpointMarkersEnabled() {
    static const bool enabled = std::getenv("APS5_GPU_CHECKPOINTS") != nullptr;
    return enabled;
}

struct CheckpointMarkerDevice {
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkCmdWriteBufferMarkerAMD write = nullptr;
    PFN_vkDestroyBuffer destroyBuffer = nullptr;
    PFN_vkFreeMemory freeMemory = nullptr;
    PFN_vkUnmapMemory unmapMemory = nullptr;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    const void* mapping = nullptr;
};

static CheckpointMarkerDevice& CheckpointMarkerState() {
    static CheckpointMarkerDevice state;
    return state;
}

static bool PrepareCheckpointMarker(const Context& context) {
    if (!CheckpointMarkersEnabled()) return false;
    auto& state = CheckpointMarkerState();
    if (state.device == context.device && state.buffer != VK_NULL_HANDLE) return state.write != nullptr;
    if (state.device != VK_NULL_HANDLE && state.device != context.device) return false;
    if (context.device == VK_NULL_HANDLE || context.deviceProc == nullptr) return false;
    auto write = reinterpret_cast<PFN_vkCmdWriteBufferMarkerAMD>(context.deviceProc(context.device, "vkCmdWriteBufferMarkerAMD"));
    if (write == nullptr) return false;
    auto destroyBuffer = reinterpret_cast<PFN_vkDestroyBuffer>(context.deviceProc(context.device, "vkDestroyBuffer"));
    auto freeMemory = reinterpret_cast<PFN_vkFreeMemory>(context.deviceProc(context.device, "vkFreeMemory"));
    auto unmapMemory = reinterpret_cast<PFN_vkUnmapMemory>(context.deviceProc(context.device, "vkUnmapMemory"));
    if (destroyBuffer == nullptr || freeMemory == nullptr || unmapMemory == nullptr) return false;
    if (state.buffer == VK_NULL_HANDLE) {
        auto createBuffer = reinterpret_cast<PFN_vkCreateBuffer>(context.deviceProc(context.device, "vkCreateBuffer"));
        auto getRequirements = reinterpret_cast<PFN_vkGetBufferMemoryRequirements>(context.deviceProc(context.device, "vkGetBufferMemoryRequirements"));
        auto allocateMemory = reinterpret_cast<PFN_vkAllocateMemory>(context.deviceProc(context.device, "vkAllocateMemory"));
        auto bindMemory = reinterpret_cast<PFN_vkBindBufferMemory>(context.deviceProc(context.device, "vkBindBufferMemory"));
        auto mapMemory = reinterpret_cast<PFN_vkMapMemory>(context.deviceProc(context.device, "vkMapMemory"));
        if (createBuffer == nullptr || getRequirements == nullptr || allocateMemory == nullptr || bindMemory == nullptr || mapMemory == nullptr) return false;
        VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bufferInfo.size = 2 * sizeof(std::uint32_t);
        bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkBuffer buffer = VK_NULL_HANDLE;
        if (createBuffer(context.device, &bufferInfo, nullptr, &buffer) != VK_SUCCESS || buffer == VK_NULL_HANDLE) return false;
        VkMemoryRequirements requirements{};
        getRequirements(context.device, buffer, &requirements);
        std::uint32_t memoryType = context.memory.memoryTypeCount;
        const VkMemoryPropertyFlags flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (std::uint32_t i = 0; i < context.memory.memoryTypeCount; ++i) {
            if ((requirements.memoryTypeBits & (1u << i)) != 0 && (context.memory.memoryTypes[i].propertyFlags & flags) == flags) {
                memoryType = i;
                break;
            }
        }
        if (memoryType >= context.memory.memoryTypeCount) {
            auto destroyBuffer = reinterpret_cast<PFN_vkDestroyBuffer>(context.deviceProc(context.device, "vkDestroyBuffer"));
            if (destroyBuffer != nullptr) destroyBuffer(context.device, buffer, nullptr);
            return false;
        }
        VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocation.allocationSize = requirements.size;
        allocation.memoryTypeIndex = memoryType;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        if (allocateMemory(context.device, &allocation, nullptr, &memory) != VK_SUCCESS || memory == VK_NULL_HANDLE) {
            auto destroyBuffer = reinterpret_cast<PFN_vkDestroyBuffer>(context.deviceProc(context.device, "vkDestroyBuffer"));
            if (destroyBuffer != nullptr) destroyBuffer(context.device, buffer, nullptr);
            return false;
        }
        if (bindMemory(context.device, buffer, memory, 0) != VK_SUCCESS) {
            auto destroyBuffer = reinterpret_cast<PFN_vkDestroyBuffer>(context.deviceProc(context.device, "vkDestroyBuffer"));
            auto freeMemory = reinterpret_cast<PFN_vkFreeMemory>(context.deviceProc(context.device, "vkFreeMemory"));
            if (destroyBuffer != nullptr) destroyBuffer(context.device, buffer, nullptr);
            if (freeMemory != nullptr) freeMemory(context.device, memory, nullptr);
            return false;
        }
        void* mapping = nullptr;
        if (mapMemory(context.device, memory, 0, bufferInfo.size, 0, &mapping) != VK_SUCCESS || mapping == nullptr) {
            auto destroyBuffer = reinterpret_cast<PFN_vkDestroyBuffer>(context.deviceProc(context.device, "vkDestroyBuffer"));
            auto freeMemory = reinterpret_cast<PFN_vkFreeMemory>(context.deviceProc(context.device, "vkFreeMemory"));
            if (destroyBuffer != nullptr) destroyBuffer(context.device, buffer, nullptr);
            if (freeMemory != nullptr) freeMemory(context.device, memory, nullptr);
            return false;
        }
        std::memset(mapping, 0, bufferInfo.size);
        state.buffer = buffer;
        state.memory = memory;
        state.mapping = mapping;
    }
    state.device = context.device;
    state.write = write;
    state.destroyBuffer = destroyBuffer;
    state.freeMemory = freeMemory;
    state.unmapMemory = unmapMemory;
    return state.write != nullptr && state.buffer != VK_NULL_HANDLE;
}

bool BatchBeginTokensEnabled() {
    static const bool enabled = std::getenv("APS5_GPU_CHECKPOINT_BATCHES") != nullptr && std::getenv("APS5_GPU_CHECKPOINTS") != nullptr;
    return enabled;
}

constexpr VkDeviceSize CheckpointMarkerSerialOffset = 0;
constexpr VkDeviceSize CheckpointMarkerTokenOffset = sizeof(std::uint32_t);

void WriteCheckpointMarker(const Context& context, VkCommandBuffer commands, std::uint64_t token, std::uint32_t queue) {
    if (!CheckpointMarkersEnabled()) return;
    if (queue != 0) return;
    if (commands == VK_NULL_HANDLE || token == 0) return;
    try {
        if (!PrepareCheckpointMarker(context)) return;
        auto& state = CheckpointMarkerState();
        state.write(commands, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, state.buffer, CheckpointMarkerTokenOffset, static_cast<std::uint32_t>(token));
    } catch (...) {
    }
}

void WriteNvCheckpointToken(const Context& context, VkCommandBuffer commands, std::uint64_t token, std::uint32_t queue) {
    if (!CheckpointMarkersEnabled()) return;
    if (queue != 0) return;
    if (commands == VK_NULL_HANDLE || token == 0) return;
    try {
        if (context.device == VK_NULL_HANDLE || context.deviceProc == nullptr) return;
        auto setCheckpoint = reinterpret_cast<PFN_vkCmdSetCheckpointNV>(context.deviceProc(context.device, "vkCmdSetCheckpointNV"));
        if (setCheckpoint == nullptr) return;
        EmitNvCheckpointToken(commands, static_cast<AgcDriver::FaultToken>(token), setCheckpoint);
    } catch (...) {
    }
}

void WriteCheckpointSerial(const Context& context, VkCommandBuffer commands, std::uint64_t serial, std::uint32_t queue) {
    if (!CheckpointMarkersEnabled()) return;
    if (queue != 0) return;
    if (commands == VK_NULL_HANDLE || serial == 0) return;
    try {
        if (!PrepareCheckpointMarker(context)) return;
        auto& state = CheckpointMarkerState();
        state.write(commands, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, state.buffer, CheckpointMarkerSerialOffset, static_cast<std::uint32_t>(serial));
    } catch (...) {
    }
}

std::uint32_t LastCheckpointMarkerSerial() noexcept {
    const void* mapping = CheckpointMarkerState().mapping;
    if (mapping == nullptr) return 0;
    std::uint32_t serial = 0;
    std::memcpy(&serial, static_cast<const char*>(mapping) + CheckpointMarkerSerialOffset, sizeof(serial));
    return serial;
}

std::uint32_t LastCheckpointMarkerToken() noexcept {
    const void* mapping = CheckpointMarkerState().mapping;
    if (mapping == nullptr) return 0;
    std::uint32_t token = 0;
    std::memcpy(&token, static_cast<const char*>(mapping) + CheckpointMarkerTokenOffset, sizeof(token));
    return token;
}

void WriteCheckpointSentinel(const Context& context, VkCommandBuffer commands) {
    if (!CheckpointMarkersEnabled()) return;
    if (commands == VK_NULL_HANDLE) return;
    try {
        if (!PrepareCheckpointMarker(context)) return;
        auto& state = CheckpointMarkerState();
        state.write(commands, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, state.buffer, CheckpointMarkerSerialOffset, 0);
        state.write(commands, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, state.buffer, CheckpointMarkerTokenOffset, 0);
    } catch (...) {
    }
}

void ResetCheckpointSnapshots() noexcept {
    AgcDriver::SubmissionSnapshots::DeviceSnapshots().Reset();
}

void TeardownCheckpointMarkers() noexcept {
    ResetCheckpointSnapshots();
    auto& state = CheckpointMarkerState();
    if (state.device == VK_NULL_HANDLE) return;
    try {
        if (state.mapping != nullptr && state.unmapMemory != nullptr) state.unmapMemory(state.device, state.memory);
        if (state.buffer != VK_NULL_HANDLE && state.destroyBuffer != nullptr) state.destroyBuffer(state.device, state.buffer, nullptr);
        if (state.memory != VK_NULL_HANDLE && state.freeMemory != nullptr) state.freeMemory(state.device, state.memory, nullptr);
    } catch (...) {
    }
    state = CheckpointMarkerDevice{};
}

struct Recorder::ProgressWatcher {
    std::atomic<std::uint64_t> submitted{0};
    std::atomic<bool> stop{false};
    std::atomic<std::uint32_t> wakes{0};
    std::thread thread;

    ProgressWatcher(VkDevice device, VkSemaphore timeline, PFN_vkWaitSemaphoresKHR waitSemaphores, PFN_vkGetSemaphoreCounterValueKHR counterValue) {
        thread = std::thread([this, device, timeline, waitSemaphores, counterValue] {
            CpuTopology::PinHelperThread("GPU progress watcher");
            AgcDriver::DriverDetail::NameDriverThread("gpu-progress");
            std::uint64_t seen = 0;
            for (;;) {
                const auto token = wakes.load(std::memory_order_acquire);
                if (stop.load(std::memory_order_acquire)) return;
                if (submitted.load(std::memory_order_acquire) <= seen) {
                    wakes.wait(token, std::memory_order_acquire);
                    continue;
                }
                const std::uint64_t target = seen + 1;
                VkSemaphoreWaitInfoKHR info{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO_KHR};
                info.semaphoreCount = 1;
                info.pSemaphores = &timeline;
                info.pValues = &target;
                const auto result = waitSemaphores(device, &info, 50'000'000ull);
                if (result == VK_TIMEOUT) continue;
                if (result != VK_SUCCESS) {
                    std::fprintf(stderr, "[gpu] progress watcher: vkWaitSemaphoresKHR failed (%d), watcher stops\n", static_cast<int>(result));
                    return;
                }
                std::uint64_t value = target;
                if (counterValue(device, timeline, &value) != VK_SUCCESS) value = target;
                seen = std::max(target, value);
                KernelWakeSleepers_nid_no_patch();
            }
        });
    }

    void Submitted(std::uint64_t serial) {
        submitted.store(serial, std::memory_order_release);
        wakes.fetch_add(1, std::memory_order_release);
        wakes.notify_one();
    }

    ~ProgressWatcher() {
        stop.store(true, std::memory_order_release);
        wakes.fetch_add(1, std::memory_order_release);
        wakes.notify_one();
        thread.join();
    }
};

namespace {

bool RemapPendingTraced() {
    static const bool traced = std::getenv("APS5_TRACE_REMAP_PENDING") != nullptr;
    return traced;
}

void TraceRemapOverPending(std::uint64_t address, std::size_t bytes) {
    if (bytes == 0) return;
    const bool notes = Recorder::SnapshotWriteOverlaps(address, bytes);
    const auto labels = Recorder::PendingCompletionLabels();
    const auto writeBacks = Recorder::PendingWriteBackCompletions();
    if (!notes) return;
    static std::atomic<std::uint32_t> printed{0};
    if (printed.fetch_add(1, std::memory_order_relaxed) >= 400) return;
    const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    std::fprintf(stderr, "[remap-pending] %.1f ms: guest mapping change over 0x%llx+0x%zx while recorded GPU writes over it are unfinished; completion labels pending %llu, write-back completions pending %llu\n", ms, static_cast<unsigned long long>(address), bytes, static_cast<unsigned long long>(labels), static_cast<unsigned long long>(writeBacks));
}

}

Recorder::Recorder(const Context& context, bool timelineSemaphores) : context(context), id(nextRecorderId.fetch_add(1)) {
    {
        std::lock_guard lock(liveRecordersMutex);
        liveRecorders.push_back(id);
    }
    // Idempotent: the same hook for every recorder (the deferred lists are per thread, not per recorder).
    GuestMemory::SetGpuUnlockHook(&AfterGpuUnlock);
    if (RemapPendingTraced()) GuestMemory::SetRemapObserver(&TraceRemapOverPending);
    if (ProcTable() && context.deviceProc != nullptr) {
        getFenceStatus = context.Function<PFN_vkGetFenceStatus>("vkGetFenceStatus");
        resetFences = context.Function<PFN_vkResetFences>("vkResetFences");
        waitForFences = context.Function<PFN_vkWaitForFences>("vkWaitForFences");
        cmdUpdateBuffer = context.Function<PFN_vkCmdUpdateBuffer>("vkCmdUpdateBuffer");
        beginCommandBuffer = context.Function<PFN_vkBeginCommandBuffer>("vkBeginCommandBuffer");
        endCommandBuffer = context.Function<PFN_vkEndCommandBuffer>("vkEndCommandBuffer");
        queueSubmit = context.Function<PFN_vkQueueSubmit>("vkQueueSubmit");
        cmdPipelineBarrier = context.Function<PFN_vkCmdPipelineBarrier>("vkCmdPipelineBarrier");
        cmdBeginQuery = context.Function<PFN_vkCmdBeginQuery>("vkCmdBeginQuery");
        cmdEndQuery = context.Function<PFN_vkCmdEndQuery>("vkCmdEndQuery");
        cmdResetQueryPool = context.Function<PFN_vkCmdResetQueryPool>("vkCmdResetQueryPool");
        cmdCopyQueryPoolResults = context.Function<PFN_vkCmdCopyQueryPoolResults>("vkCmdCopyQueryPoolResults");
        cmdPushConstants = context.Function<PFN_vkCmdPushConstants>("vkCmdPushConstants");
        cmdDispatch = context.Function<PFN_vkCmdDispatch>("vkCmdDispatch");
    }
    if (!timelineSemaphores) return;
    // The timeline starts at 0 and every Submit signals its serial (1, 2, ...): a value that only
    // grows, so a thread waiting for it outside the mutex can never observe a reset or a reused
    // handle (the batch fences are pooled and reset in release()). A failure here only disables the
    // unlocked waits; the locked Sync path still works.
    VkSemaphoreTypeCreateInfoKHR type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO_KHR};
    type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE_KHR;
    type.initialValue = 0;
    VkSemaphoreCreateInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &type};
    const auto result = context.Function<PFN_vkCreateSemaphore>("vkCreateSemaphore")(context.device, &info, nullptr, &timeline);
    if (result != VK_SUCCESS) {
        std::fprintf(stderr, "[gpu] timeline semaphore creation failed (Vulkan result %d); drains wait under the GPU mutex\n", static_cast<int>(result));
        timeline = VK_NULL_HANDLE;
        return;
    }
    fenceless = std::getenv("APS5_BATCH_FENCES") == nullptr;
    if (ProcTable() && context.deviceProc != nullptr) {
        getSemaphoreCounterValue = context.Function<PFN_vkGetSemaphoreCounterValueKHR>("vkGetSemaphoreCounterValueKHR");
    }
}

Recorder::~Recorder() {
    try {
        Sync();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "[gpu] recorder teardown: %s\n", error.what());
    }
    setWriteOnlyHazards(false);
    ForgetHtileMasks_nid_no_patch(id);
    progressWatcher.reset();
    holdKept.clear();
    if (activeRecorder == this) {
        activeRecorder = nullptr;
        ClearOrderedWrites();
        pendingWrites.store(nullptr, std::memory_order_release);
        publishGeneration.fetch_add(1, std::memory_order_release);
        pendingLabelSince.store(NoPendingLabel, std::memory_order_release);
        completionLabels.store(0, std::memory_order_release);
        completionStores.store(0, std::memory_order_release);
        writeBackCompletions.store(0, std::memory_order_release);
        workSinceSubmit.store(0, std::memory_order_release);
    }
    {
        // A thread that released the mutex around a wait on this recorder re-checks the id when it
        // retakes the mutex and touches nothing then. That check is only sound while the device
        // (and so this destructor) is torn down under the GpuMutex, as the driver's drain and
        // failure paths do; a worker dropping the last device reference after releasing its lock
        // would run this without the mutex, concurrently with a relocked waiter.
        std::lock_guard lock(liveRecordersMutex);
        liveRecorders.erase(std::remove(liveRecorders.begin(), liveRecorders.end(), id), liveRecorders.end());
    }
    // Sync() above completed every batch, so every timeline wait in progress on this recorder
    // returns now; the semaphore is destroyed only once they all left it.
    while (WaitersOf(id).load(std::memory_order_acquire) != 0) std::this_thread::yield();
    // The kept objects of every batch this thread finished (Sync() above included) belong to the
    // device that is going away: destroyed now, here (no hand-off: nothing should stay in flight
    // behind this thread); the release thread is then stopped and joined (it drains its queue
    // first, holding no mutex this thread holds: the destructors take only their caches' own
    // mutexes, which order after the GpuMutex), and the releases still in progress inline on
    // other threads (an unlock hook that found the queue stopping or full) are waited for before
    // the caller destroys the device. The count is global: a newer recorder's batches (device
    // replacement) are waited for too, which only prolongs the spin.
    if (!DeferredBatches().empty()) DestroyDeferred(TakeDeferred(), false);
    JoinReleaseThread();
    while (deferredPending.load(std::memory_order_acquire) != 0) std::this_thread::yield();
    {
        // Unlocked lookups stop before `labels` is destroyed (after this body).
        std::lock_guard tableLock(labelTableMutex);
        if (labelTableOwner == this) labelTableOwner = nullptr;
    }
    if (meshArgumentPipeline != VK_NULL_HANDLE) context.Function<PFN_vkDestroyPipeline>("vkDestroyPipeline")(context.device, meshArgumentPipeline, nullptr);
    if (meshArgumentLayout != VK_NULL_HANDLE) context.Function<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout")(context.device, meshArgumentLayout, nullptr);
    if (changedCopyPipeline != VK_NULL_HANDLE) context.Function<PFN_vkDestroyPipeline>("vkDestroyPipeline")(context.device, changedCopyPipeline, nullptr);
    if (changedCopyLayout != VK_NULL_HANDLE) context.Function<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout")(context.device, changedCopyLayout, nullptr);
    if (boundChangedCopyPipeline != VK_NULL_HANDLE) context.Function<PFN_vkDestroyPipeline>("vkDestroyPipeline")(context.device, boundChangedCopyPipeline, nullptr);
    if (boundChangedCopyLayout != VK_NULL_HANDLE) context.Function<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout")(context.device, boundChangedCopyLayout, nullptr);
    if (boundChangedCopySetLayout != VK_NULL_HANDLE) context.Function<PFN_vkDestroyDescriptorSetLayout>("vkDestroyDescriptorSetLayout")(context.device, boundChangedCopySetLayout, nullptr);
    if (sampleCounterState > 0) {
        samplesPassed.store(SamplesTotal(), std::memory_order_release);
        if (samplePools != nullptr) std::static_pointer_cast<SamplePoolCache>(samplePools)->close();
        if (segmentPools != nullptr) std::static_pointer_cast<SamplePoolCache>(segmentPools)->close();
        context.Function<PFN_vkDestroyPipeline>("vkDestroyPipeline")(context.device, samplePipeline, nullptr);
        context.Function<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout")(context.device, sampleLayout, nullptr);
        context.Function<PFN_vkDestroyPipeline>("vkDestroyPipeline")(context.device, dumpPipeline, nullptr);
        context.Function<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout")(context.device, dumpLayout, nullptr);
        sampleCounter.reset();
    }
    if (dispatchArgumentPipeline != VK_NULL_HANDLE) context.Function<PFN_vkDestroyPipeline>("vkDestroyPipeline")(context.device, dispatchArgumentPipeline, nullptr);
    if (dispatchArgumentLayout != VK_NULL_HANDLE) context.Function<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout")(context.device, dispatchArgumentLayout, nullptr);
    if (storePageGatherPipeline != VK_NULL_HANDLE) context.Function<PFN_vkDestroyPipeline>("vkDestroyPipeline")(context.device, storePageGatherPipeline, nullptr);
    if (storePageGatherLayout != VK_NULL_HANDLE) context.Function<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout")(context.device, storePageGatherLayout, nullptr);
    for (const auto fence : spare) context.Function<PFN_vkDestroyFence>("vkDestroyFence")(context.device, fence, nullptr);
    spare.clear();
    for (const auto& [pool, capacity] : sparePools) context.Function<PFN_vkDestroyQueryPool>("vkDestroyQueryPool")(context.device, pool, nullptr);
    sparePools.clear();
    // Sync() above waited for every batch, so no submission still signals the timeline.
    if (timeline != VK_NULL_HANDLE) context.Function<PFN_vkDestroySemaphore>("vkDestroySemaphore")(context.device, timeline, nullptr);
    timeline = VK_NULL_HANDLE;
}

std::optional<std::chrono::steady_clock::time_point> Recorder::PendingLabelSince() {
    const auto since = pendingLabelSince.load(std::memory_order_acquire);
    if (since == NoPendingLabel) return std::nullopt;
    return std::chrono::steady_clock::time_point(std::chrono::steady_clock::duration(since));
}

std::uint64_t Recorder::WriteGeneration() {
    return writeGeneration.load(std::memory_order_acquire);
}

std::uint64_t Recorder::PublishGeneration() {
    return publishGeneration.load(std::memory_order_acquire);
}

std::uint64_t Recorder::PendingCompletionLabels() {
    return completionLabels.load(std::memory_order_acquire);
}

std::uint64_t Recorder::PendingCompletionStores() {
    return completionStores.load(std::memory_order_acquire);
}

std::uint64_t Recorder::PendingWriteBackCompletions() {
    return writeBackCompletions.load(std::memory_order_acquire);
}

std::uint64_t Recorder::RecordedWorkSinceSubmit() {
    return workSinceSubmit.load(std::memory_order_relaxed);
}

bool Recorder::NoteGuestWork(VkCommandBuffer commands) {
    if (open == nullptr || open->commands != commands) return false;
    open->guestWork = true;
    if (open->commandCount++ == 0 && OpenWorkDeadline().count() != 0) open->firstCommandAt = std::chrono::steady_clock::now();
    return true;
}

void Recorder::CountRecordedWork() {
    workSinceSubmit.fetch_add(1, std::memory_order_relaxed);
}

namespace {

bool sameBits(float left, float right) {
    return std::bit_cast<std::uint32_t>(left) == std::bit_cast<std::uint32_t>(right);
}

template<std::size_t Count>
bool sameBits(const std::array<float, Count>& left, const std::array<float, Count>& right) {
    for (std::size_t index = 0; index < Count; ++index) {
        if (!sameBits(left[index], right[index])) return false;
    }
    return true;
}

bool sameBits(const VkViewport& left, const VkViewport& right) {
    return sameBits(left.x, right.x) && sameBits(left.y, right.y) && sameBits(left.width, right.width) && sameBits(left.height, right.height) && sameBits(left.minDepth, right.minDepth) && sameBits(left.maxDepth, right.maxDepth);
}

bool sameBits(const VkRect2D& left, const VkRect2D& right) {
    return left.offset.x == right.offset.x && left.offset.y == right.offset.y && left.extent.width == right.extent.width && left.extent.height == right.extent.height;
}

}

std::uint32_t CommandState::DynamicSlots(std::span<const VkDynamicState> states) {
    std::uint32_t slots = 0;
    for (const auto state : states) {
        switch (state) {
        case VK_DYNAMIC_STATE_VIEWPORT: slots |= Mask(Viewport); break;
        case VK_DYNAMIC_STATE_SCISSOR: slots |= Mask(Scissor); break;
        case VK_DYNAMIC_STATE_DEPTH_BIAS: slots |= Mask(DepthBias); break;
        case VK_DYNAMIC_STATE_DEPTH_BOUNDS: slots |= Mask(DepthBounds); break;
        case VK_DYNAMIC_STATE_CULL_MODE: slots |= Mask(CullMode); break;
        case VK_DYNAMIC_STATE_FRONT_FACE: slots |= Mask(FrontFace); break;
        case VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE: slots |= Mask(DepthTest); break;
        case VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE: slots |= Mask(DepthWrite); break;
        case VK_DYNAMIC_STATE_DEPTH_COMPARE_OP: slots |= Mask(DepthCompare); break;
        case VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE: slots |= Mask(DepthBoundsTest); break;
        case VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE: slots |= Mask(StencilTest); break;
        case VK_DYNAMIC_STATE_STENCIL_OP: slots |= Mask(StencilOpFront) | Mask(StencilOpBack); break;
        case VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK: slots |= Mask(CompareMaskFront) | Mask(CompareMaskBack); break;
        case VK_DYNAMIC_STATE_STENCIL_WRITE_MASK: slots |= Mask(WriteMaskFront) | Mask(WriteMaskBack); break;
        case VK_DYNAMIC_STATE_STENCIL_REFERENCE: slots |= Mask(ReferenceFront) | Mask(ReferenceBack); break;
        case VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT: slots |= Mask(ColorWriteMask); break;
        case VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE: slots |= Mask(DepthBiasEnable); break;
        default: throw std::runtime_error("AGC graphics: a pipeline declares a dynamic state the command tracker does not follow");
        }
    }
    return slots;
}

void CommandState::Begin(VkCommandBuffer recording, bool suppress) {
    commands = recording;
    trackable = suppress ? ~0u : 0u;
    Invalidate();
}

void CommandState::Invalidate() noexcept {
    valid = 0;
    overwritten = 0;
    dynamicSlots = 0;
    pipeline = VK_NULL_HANDLE;
    pipelineKnown = false;
}

template<typename TValue, typename TEqual, typename TEmit>
void CommandState::apply(Slot slot, TValue CommandState::*field, const TValue& value, TEqual equal, TEmit emit) {
    if (Known(slot) && equal(this->*field, value)) return;
    emit();
    this->*field = value;
    wrote(Mask(slot));
}

template<typename TValue, typename TEmit>
void CommandState::applyFaces(Slot first, VkStencilFaceFlags faces, std::array<TValue, 2> CommandState::*field, const TValue& value, TEmit emit) {
    VkStencilFaceFlags needed = 0;
    for (std::uint32_t face = 0; face < 2; ++face) {
        const VkStencilFaceFlags bit = 1u << face;
        if ((faces & bit) == 0) continue;
        if (!Known(static_cast<Slot>(first + face)) || !((this->*field)[face] == value)) needed |= bit;
    }
    if (needed == 0) return;
    emit(needed);
    for (std::uint32_t face = 0; face < 2; ++face) {
        if ((needed & (1u << face)) == 0) continue;
        (this->*field)[face] = value;
        wrote(Mask(static_cast<Slot>(first + face)));
    }
}

void CommandState::BindPipeline(const Context& context, VkPipeline bound, std::uint32_t slots) {
    if (pipelineKnown && pipeline == bound && dynamicSlots == slots && (overwritten & ~slots) == 0) return;
    context.tracked(&DeviceFunctions::cmdBindPipeline, "vkCmdBindPipeline")(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, bound);
    pipeline = bound;
    pipelineKnown = trackable != 0 && bound != VK_NULL_HANDLE;
    dynamicSlots = slots;
    valid &= slots;
    overwritten = 0;
}

void CommandState::SetViewport(const Context& context, const VkViewport& value) {
    apply(Viewport, &CommandState::viewport, value, [](const auto& left, const auto& right) { return sameBits(left, right); }, [&] { context.tracked(&DeviceFunctions::cmdSetViewport, "vkCmdSetViewport")(commands, 0, 1, &value); });
}

void CommandState::SetScissor(const Context& context, const VkRect2D& value) {
    apply(Scissor, &CommandState::scissor, value, [](const auto& left, const auto& right) { return sameBits(left, right); }, [&] { context.tracked(&DeviceFunctions::cmdSetScissor, "vkCmdSetScissor")(commands, 0, 1, &value); });
}

void CommandState::SetViewports(const Context& context, std::span<const VkViewport> viewports, std::span<const VkRect2D> scissors) {
    Require(!viewports.empty() && viewports.size() == scissors.size(), "every viewport needs a scissor");
    const auto count = static_cast<std::uint32_t>(viewports.size());
    context.tracked(&DeviceFunctions::cmdSetViewport, "vkCmdSetViewport")(commands, 0, count, viewports.data());
    context.tracked(&DeviceFunctions::cmdSetScissor, "vkCmdSetScissor")(commands, 0, count, scissors.data());
    viewport = viewports.front();
    scissor = scissors.front();
    wrote(Mask(Viewport) | Mask(Scissor));
}

void CommandState::ExecuteCommands(const Context& context, std::uint32_t count, const VkCommandBuffer* buffers) {
    context.tracked(&DeviceFunctions::cmdExecuteCommands, "vkCmdExecuteCommands")(commands, count, buffers);
}

void CommandState::SetDepthBias(const Context& context, float constant, float clamp, float slope) {
    const std::array<float, 3> bias{constant, clamp, slope};
    apply(DepthBias, &CommandState::depthBias, bias, [](const auto& left, const auto& right) { return sameBits(left, right); }, [&] { context.tracked(&DeviceFunctions::cmdSetDepthBias, "vkCmdSetDepthBias")(commands, constant, clamp, slope); });
}

void CommandState::SetDepthBounds(const Context& context, float minimum, float maximum) {
    const std::array<float, 2> bounds{minimum, maximum};
    apply(DepthBounds, &CommandState::depthBounds, bounds, [](const auto& left, const auto& right) { return sameBits(left, right); }, [&] { context.tracked(&DeviceFunctions::cmdSetDepthBounds, "vkCmdSetDepthBounds")(commands, minimum, maximum); });
}

void CommandState::SetCullMode(const Context& context, VkCullModeFlags mode) {
    apply(CullMode, &CommandState::cullMode, mode, std::equal_to<>{}, [&] { context.tracked(&DeviceFunctions::cmdSetCullMode, "vkCmdSetCullModeEXT")(commands, mode); });
}

void CommandState::SetFrontFace(const Context& context, VkFrontFace face) {
    apply(FrontFace, &CommandState::frontFace, face, std::equal_to<>{}, [&] { context.tracked(&DeviceFunctions::cmdSetFrontFace, "vkCmdSetFrontFaceEXT")(commands, face); });
}

void CommandState::SetDepthTestEnable(const Context& context, VkBool32 enable) {
    apply(DepthTest, &CommandState::depthTest, enable, std::equal_to<>{}, [&] { context.tracked(&DeviceFunctions::cmdSetDepthTestEnable, "vkCmdSetDepthTestEnableEXT")(commands, enable); });
}

void CommandState::SetDepthBiasEnable(const Context& context, VkBool32 enable) {
    apply(DepthBiasEnable, &CommandState::depthBiasEnable, enable, std::equal_to<>{}, [&] { context.tracked(&DeviceFunctions::cmdSetDepthBiasEnable, "vkCmdSetDepthBiasEnableEXT")(commands, enable); });
}

void CommandState::SetDepthWriteEnable(const Context& context, VkBool32 enable) {
    apply(DepthWrite, &CommandState::depthWrite, enable, std::equal_to<>{}, [&] { context.tracked(&DeviceFunctions::cmdSetDepthWriteEnable, "vkCmdSetDepthWriteEnableEXT")(commands, enable); });
}

void CommandState::SetDepthCompareOp(const Context& context, VkCompareOp compare) {
    apply(DepthCompare, &CommandState::depthCompare, compare, std::equal_to<>{}, [&] { context.tracked(&DeviceFunctions::cmdSetDepthCompareOp, "vkCmdSetDepthCompareOpEXT")(commands, compare); });
}

void CommandState::SetDepthBoundsTestEnable(const Context& context, VkBool32 enable) {
    apply(DepthBoundsTest, &CommandState::depthBoundsTest, enable, std::equal_to<>{}, [&] { context.tracked(&DeviceFunctions::cmdSetDepthBoundsTestEnable, "vkCmdSetDepthBoundsTestEnableEXT")(commands, enable); });
}

void CommandState::SetStencilTestEnable(const Context& context, VkBool32 enable) {
    apply(StencilTest, &CommandState::stencilTest, enable, std::equal_to<>{}, [&] { context.tracked(&DeviceFunctions::cmdSetStencilTestEnable, "vkCmdSetStencilTestEnableEXT")(commands, enable); });
}

void CommandState::SetStencilOp(const Context& context, VkStencilFaceFlags faces, VkStencilOp failOp, VkStencilOp passOp, VkStencilOp depthFailOp, VkCompareOp compareOp) {
    applyFaces(StencilOpFront, faces, &CommandState::stencilOps, StencilOps{failOp, passOp, depthFailOp, compareOp}, [&](VkStencilFaceFlags needed) { context.tracked(&DeviceFunctions::cmdSetStencilOp, "vkCmdSetStencilOpEXT")(commands, needed, failOp, passOp, depthFailOp, compareOp); });
}

void CommandState::SetStencilCompareMask(const Context& context, VkStencilFaceFlags faces, std::uint32_t mask) {
    applyFaces(CompareMaskFront, faces, &CommandState::compareMasks, mask, [&](VkStencilFaceFlags needed) { context.tracked(&DeviceFunctions::cmdSetStencilCompareMask, "vkCmdSetStencilCompareMask")(commands, needed, mask); });
}

void CommandState::SetStencilWriteMask(const Context& context, VkStencilFaceFlags faces, std::uint32_t mask) {
    applyFaces(WriteMaskFront, faces, &CommandState::writeMasks, mask, [&](VkStencilFaceFlags needed) { context.tracked(&DeviceFunctions::cmdSetStencilWriteMask, "vkCmdSetStencilWriteMask")(commands, needed, mask); });
}

void CommandState::SetStencilReference(const Context& context, VkStencilFaceFlags faces, std::uint32_t reference) {
    applyFaces(ReferenceFront, faces, &CommandState::references, reference, [&](VkStencilFaceFlags needed) { context.tracked(&DeviceFunctions::cmdSetStencilReference, "vkCmdSetStencilReference")(commands, needed, reference); });
}

void CommandState::SetColorWriteMasks(const Context& context, std::span<const VkColorComponentFlags> masks) {
    ColorWriteMasks value{};
    Require(!masks.empty() && masks.size() <= value.masks.size(), "color write masks exceed the color attachments");
    value.count = static_cast<std::uint32_t>(masks.size());
    std::ranges::copy(masks, value.masks.begin());
    const auto covered = [](const ColorWriteMasks& known, const ColorWriteMasks& wanted) { return wanted.count <= known.count && std::equal(wanted.masks.begin(), wanted.masks.begin() + wanted.count, known.masks.begin()); };
    apply(ColorWriteMask, &CommandState::colorWriteMasks, value, covered, [&] { context.tracked(&DeviceFunctions::cmdSetColorWriteMask, "vkCmdSetColorWriteMaskEXT")(commands, 0, value.count, masks.data()); });
}

CommandState& Recorder::GraphicsState() {
    Require(open != nullptr, "no batch is open for graphics state");
    return open->graphicsState;
}

Recorder* Recorder::Active() {
    return activeRecorder;
}

namespace {

std::atomic<std::uint64_t> deferredWaitSerial{0};

}

namespace {

std::atomic<std::uint64_t> storingLeaseSerial{0};
std::atomic<std::uint64_t> storingLeaseProgram{0};
std::atomic<std::uint64_t> storingLeaseWaits{0};
std::atomic<std::uint64_t> storingLeaseSubmits{0};
AgcDriver::Mutex storingLeaseTallyMutex;
std::unordered_map<std::uint64_t, std::pair<std::uint64_t, std::uint64_t>> storingLeaseTally;

struct PendingStoringLease {
    std::uint64_t serial;
    std::uint64_t program;
    bool whole;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> writes;
};
AgcDriver::Mutex pendingStoringLeasesMutex;
std::vector<PendingStoringLease> pendingStoringLeases;
std::atomic<std::size_t> pendingStoringLeaseCount{0};
std::atomic<std::uint64_t> narrowChecks{0};
std::atomic<std::uint64_t> narrowSkipped{0};
std::atomic<std::uint64_t> narrowWholeWaits{0};
std::atomic<std::uint64_t> narrowAnyWaits{0};
std::atomic<std::uint64_t> narrowOverlapWaits{0};

void reportStoringLeaseWait(std::uint64_t waits, std::uint64_t program, std::chrono::steady_clock::time_point started);

}

int Recorder::StoringLeaseWaitMode() {
    static const int mode = [] {
        const char* text = std::getenv("APS5_DRAW_WAITS_FOR_STORING_LEASES");
        if (text == nullptr || text[0] == '\0' || std::strcmp(text, "0") == 0) return 0;
        if (std::strcmp(text, "1") == 0) return 1;
        if (std::strcmp(text, "2") == 0) return 2;
        if (std::strcmp(text, "overlap") == 0) return 3;
        throw std::runtime_error(std::string("APS5_DRAW_WAITS_FOR_STORING_LEASES=") + text + ": expected 0, 1, 2 or overlap");
    }();
    return mode;
}

bool Recorder::DrawsWaitForStoringLeases() {
    return StoringLeaseWaitMode() != 0;
}

bool Recorder::NarrowStoringLeaseWaits() {
    return StoringLeaseWaitMode() == 3;
}

bool Recorder::StoringLeaseWaitPending() {
    return storingLeaseSerial.load(std::memory_order_acquire) != 0;
}

void Recorder::NoteStoringLease(std::uint64_t serial, std::uint64_t program, std::span<const std::pair<std::uint64_t, std::uint64_t>> writes, bool whole) {
    if (NarrowStoringLeaseWaits()) {
        std::lock_guard lock(pendingStoringLeasesMutex);
        if (!whole && !pendingStoringLeases.empty() && pendingStoringLeases.back().serial == serial && !pendingStoringLeases.back().whole) {
            auto& last = pendingStoringLeases.back();
            last.writes.insert(last.writes.end(), writes.begin(), writes.end());
            last.program = program;
        } else {
            pendingStoringLeases.push_back({serial, program, whole, whole ? std::vector<std::pair<std::uint64_t, std::uint64_t>>{} : std::vector<std::pair<std::uint64_t, std::uint64_t>>(writes.begin(), writes.end())});
        }
        pendingStoringLeaseCount.store(pendingStoringLeases.size(), std::memory_order_release);
        return;
    }
    auto current = storingLeaseSerial.load(std::memory_order_relaxed);
    while (serial > current && !storingLeaseSerial.compare_exchange_weak(current, serial, std::memory_order_acq_rel)) {
    }
    storingLeaseProgram.store(program, std::memory_order_relaxed);
}

void Recorder::WaitStoringLeasesBeforeDraw() {
    if (storingLeaseSerial.load(std::memory_order_acquire) == 0) return;
    std::uint64_t target = 0;
    Recorder* recorder = nullptr;
    std::uint64_t program = 0;
    {
        GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Draw);
        std::lock_guard gpu(GuestMemory::GpuMutex());
        const auto serial = storingLeaseSerial.exchange(0, std::memory_order_acq_rel);
        program = storingLeaseProgram.load(std::memory_order_relaxed);
        recorder = Active();
        if (serial == 0 || recorder == nullptr || !recorder->HasTimeline()) return;
        if (serial >= recorder->OpenSerial()) {
            static_cast<void>(recorder->SubmitAndEpoch());
            storingLeaseSubmits.fetch_add(1, std::memory_order_relaxed);
        }
        target = std::min(serial, recorder->Submissions());
        if (target == 0) return;
    }
    const auto waits = storingLeaseWaits.fetch_add(1, std::memory_order_relaxed) + 1;
    const auto started = std::chrono::steady_clock::now();
    recorder->WaitSerial(target);
    reportStoringLeaseWait(waits, program, started);
}

void Recorder::WaitStoringLeasesOverlapping(std::span<const std::pair<std::uint64_t, std::uint64_t>> reads, bool any) {
    if (pendingStoringLeaseCount.load(std::memory_order_acquire) == 0) return;
    narrowChecks.fetch_add(1, std::memory_order_relaxed);
    if (!GuestMemory::GpuMutex().HeldByThisThread()) GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Draw);
    std::lock_guard gpu(GuestMemory::GpuMutex());
    auto* recorder = Active();
    if (recorder == nullptr || !recorder->HasTimeline()) return;
    std::uint64_t target = 0;
    std::uint64_t program = 0;
    bool wholeCause = false;
    {
        std::lock_guard lock(pendingStoringLeasesMutex);
        const auto completed = recorder->CompletedThrough();
        std::erase_if(pendingStoringLeases, [&](const PendingStoringLease& lease) { return lease.serial <= completed; });
        for (const auto& lease : pendingStoringLeases) {
            if (lease.serial <= target) continue;
            const bool overlaps = any || lease.whole || std::ranges::any_of(lease.writes, [&](const auto& write) {
                return std::ranges::any_of(reads, [&](const auto& read) { return write.first < read.second && read.first < write.second; });
            });
            if (!overlaps) continue;
            target = lease.serial;
            program = lease.program;
            wholeCause = lease.whole;
        }
        pendingStoringLeaseCount.store(pendingStoringLeases.size(), std::memory_order_release);
    }
    if (target == 0) {
        narrowSkipped.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    (any ? narrowAnyWaits : wholeCause ? narrowWholeWaits : narrowOverlapWaits).fetch_add(1, std::memory_order_relaxed);
    if (target >= recorder->OpenSerial()) {
        static_cast<void>(recorder->SubmitAndEpoch());
        storingLeaseSubmits.fetch_add(1, std::memory_order_relaxed);
    }
    const auto waitFor = std::min(target, recorder->Submissions());
    if (waitFor == 0) return;
    const auto waits = storingLeaseWaits.fetch_add(1, std::memory_order_relaxed) + 1;
    const auto started = std::chrono::steady_clock::now();
    recorder->WaitSerial(waitFor);
    {
        std::lock_guard lock(pendingStoringLeasesMutex);
        std::erase_if(pendingStoringLeases, [&](const PendingStoringLease& lease) { return lease.serial <= waitFor; });
        pendingStoringLeaseCount.store(pendingStoringLeases.size(), std::memory_order_release);
    }
    reportStoringLeaseWait(waits, program, started);
}

namespace {

void reportStoringLeaseWait(std::uint64_t waits, std::uint64_t program, std::chrono::steady_clock::time_point started) {
    if (DrawProfiled()) {
        const auto waited = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - started).count());
        std::lock_guard lock(storingLeaseTallyMutex);
        auto& entry = storingLeaseTally[program];
        ++entry.first;
        entry.second += waited;
    }
    static std::atomic<std::uint64_t> waitedNanoseconds{0};
    waitedNanoseconds.fetch_add(static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count()), std::memory_order_relaxed);
    static std::atomic<std::int64_t> lastReport{0};
    static std::atomic<std::uint64_t> presentsAtReport{0};
    static std::atomic<std::uint64_t> waitsAtReport{0};
    const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    auto last = lastReport.load(std::memory_order_relaxed);
    if (now - last >= 10000 && lastReport.compare_exchange_strong(last, now, std::memory_order_relaxed)) {
        const auto presents = Recorder::Presents();
        const auto framePresents = presents - presentsAtReport.exchange(presents, std::memory_order_relaxed);
        const auto frameWaits = waits - waitsAtReport.exchange(waits, std::memory_order_relaxed);
        std::string writers;
        {
            std::lock_guard lock(storingLeaseTallyMutex);
            std::vector<std::pair<std::uint64_t, std::pair<std::uint64_t, std::uint64_t>>> sorted(storingLeaseTally.begin(), storingLeaseTally.end());
            std::sort(sorted.begin(), sorted.end(), [](const auto& left, const auto& right) { return left.second.second > right.second.second; });
            for (std::size_t index = 0; index < sorted.size() && index < 8; ++index) {
                char text[96];
                std::snprintf(text, sizeof(text), " 0x%llx x%llu %.1f ms", static_cast<unsigned long long>(sorted[index].first), static_cast<unsigned long long>(sorted[index].second.first), static_cast<double>(sorted[index].second.second) / 1000.0);
                writers += text;
            }
        }
        AgcDriver::ProfilePrint_nid_no_patch("[storing-lease-waits] draws waited for address-based writers: %llu in the last 10 s over %llu presents (%.1f per present), %llu in total (%llu submitted the open batch), %.1f ms waited in total; by last writer (cumulative, under APS5_PROFILE_DRAW):%s\n", static_cast<unsigned long long>(frameWaits), static_cast<unsigned long long>(framePresents), framePresents != 0 ? static_cast<double>(frameWaits) / static_cast<double>(framePresents) : 0.0, static_cast<unsigned long long>(waits), static_cast<unsigned long long>(storingLeaseSubmits.load(std::memory_order_relaxed)), static_cast<double>(waitedNanoseconds.load(std::memory_order_relaxed)) / 1e6, writers.empty() ? " none" : writers.c_str());
        if (Recorder::NarrowStoringLeaseWaits()) {
            AgcDriver::ProfilePrint_nid_no_patch("[storing-lease-waits] overlap mode (cumulative): %llu draw builds checked with writers pending, %llu went on without waiting; waits for a writer of unknown ranges %llu, for an address-based draw %llu, for an overlapping range %llu\n", static_cast<unsigned long long>(narrowChecks.load(std::memory_order_relaxed)), static_cast<unsigned long long>(narrowSkipped.load(std::memory_order_relaxed)), static_cast<unsigned long long>(narrowWholeWaits.load(std::memory_order_relaxed)), static_cast<unsigned long long>(narrowAnyWaits.load(std::memory_order_relaxed)), static_cast<unsigned long long>(narrowOverlapWaits.load(std::memory_order_relaxed)));
        }
    }
}

}

std::uint64_t Recorder::StoringLeaseWaits() {
    return storingLeaseWaits.load(std::memory_order_relaxed);
}

void Recorder::NoteDeferredWait(std::uint64_t serial) {
    auto current = deferredWaitSerial.load(std::memory_order_relaxed);
    while (serial > current && !deferredWaitSerial.compare_exchange_weak(current, serial, std::memory_order_acq_rel)) {
    }
}

std::int64_t Recorder::DeferredWaitAt(const char* site) {
    static const std::string chosen = [] {
        const char* text = std::getenv("APS5_DEFER_GPU_WAIT_SITE");
        return text != nullptr ? std::string(text) : std::string();
    }();
    if (chosen.empty() || chosen != site) return -1;
    static const std::uint64_t skipped = [] {
        const char* text = std::getenv("APS5_DEFER_GPU_WAIT_SKIP");
        return text != nullptr ? std::strtoull(text, nullptr, 10) : 0ull;
    }();
    static std::atomic<std::uint64_t> armedSerial{0};
    static std::atomic<std::uint64_t> passed{0};
    const auto pending = deferredWaitSerial.load(std::memory_order_acquire);
    if (pending == 0) return -1;
    if (armedSerial.exchange(pending, std::memory_order_acq_rel) != pending) passed.store(0, std::memory_order_relaxed);
    const auto index = passed.fetch_add(1, std::memory_order_relaxed);
    static const bool trace = std::getenv("APS5_TRACE_DEFER_GPU_WAIT") != nullptr;
    if (trace) std::fprintf(stderr, "[defer-wait] %s #%llu after the noted batch %llu%s\n", site, static_cast<unsigned long long>(index), static_cast<unsigned long long>(pending), index == skipped ? ": waits" : "");
    if (index < skipped) return static_cast<std::int64_t>(index);
    const auto serial = deferredWaitSerial.exchange(0, std::memory_order_acq_rel);
    if (serial == 0) return static_cast<std::int64_t>(index);
    GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Hook);
    std::lock_guard gpu(GuestMemory::GpuMutex());
    auto* recorder = Active();
    if (recorder == nullptr || !recorder->HasTimeline()) return static_cast<std::int64_t>(index);
    if (serial >= recorder->OpenSerial()) static_cast<void>(recorder->SubmitAndEpoch());
    recorder->WaitSerial(std::min(serial, recorder->Submissions()));
    return static_cast<std::int64_t>(index);
}

bool Recorder::SpeculatesCaptureRead() {
    if (!SpeculativeCaptureReadsEnabled() || GuestMemory::CurrentReadSite() != GuestMemory::ReadSite::Capture) return false;
    const auto packet = GuestMemory::CurrentPacket();
    return packet.queue == 0 && (packet.opcode == 0x16u || packet.opcode == 0x24u || packet.opcode == 0x2du);
}

Recorder::SpeculativeReadScope::SpeculativeReadScope() : previous(std::exchange(Speculation().active, true)) {}

Recorder::SpeculativeReadScope::~SpeculativeReadScope() {
    auto& speculation = Speculation();
    speculation.active = previous;
    if (auto read = std::move(speculation.pending); read != nullptr) {
        read->abandoned = true;
        CompleteSpeculativeRead(read, 1);
    }
}

void Recorder::SpeculativeReadScope::Consumed(std::uint64_t address, std::span<const std::byte> bytes, std::uint64_t program) {
    auto read = std::move(Speculation().pending);
    if (read == nullptr) return;
    Require(read->address == address && read->bytes == bytes.size(), "a speculative capture read was noted over a different range than the bytes it consumed");
    read->consumed.assign(bytes.begin(), bytes.end());
    read->program = program;
    CompleteSpeculativeRead(read, 1);
}

Recorder::SpeculativeReadCounts Recorder::SpeculativeReads() {
    return {speculatedReads.load(std::memory_order_relaxed), verifiedReads.load(std::memory_order_relaxed)};
}

void Recorder::OnWriterComplete(std::uint64_t address, std::size_t bytes, std::function<void()> action) {
    const auto end = address + bytes;
    Batch* holder = open != nullptr && overlaps(*open, address, end) ? open.get() : nullptr;
    for (auto batch = inFlight.rbegin(); holder == nullptr && batch != inFlight.rend(); ++batch) {
        if (overlaps(**batch, address, end)) holder = batch->get();
    }
    if (holder == nullptr) {
        action();
        return;
    }
    holder->completions.push_back(std::move(action));
}

void Recorder::Activate() {
    activeRecorder = this;
    ++activations;
    {
        std::lock_guard tableLock(labelTableMutex);
        labelTableOwner = this;
    }
    GuestMemory::SetFlushHook(&FlushForAccess);
    GuestMemory::SetQueuedWriteRecorder(&Recorder::RecordQueuedLabelsOver);
    GuestMemory::SetQueuedWriteSubmitter(&Recorder::SubmitActiveBatch);
}

std::optional<Recorder::LabelHit> Recorder::LookupLabel(std::uint64_t address, std::size_t bytes, std::uint64_t afterStamp, LabelRefusal* refusal) {
    std::lock_guard tableLock(labelTableMutex);
    if (labelTableOwner == nullptr) return std::nullopt;
    return labelTableOwner->lookupLabel(address, bytes, afterStamp, refusal);
}

bool Recorder::WideLabelIn(std::uint64_t address, std::size_t bytes) {
    std::lock_guard tableLock(labelTableMutex);
    return labelTableOwner != nullptr && labelTableOwner->wideLabelInLocked(address, bytes);
}

bool Recorder::wideLabelInLocked(std::uint64_t address, std::size_t bytes) const {
    if (wideLabels.empty() || bytes == 0) return false;
    const auto end = address + bytes;
    for (auto it = wideLabels.lower_bound(address >= wideLabelBytes ? address - wideLabelBytes + 1 : 0); it != wideLabels.end() && it->first < end; ++it) {
        if (it->second.end > address) return true;
    }
    return false;
}

bool Recorder::RecordQueuedLabelsOver(std::uint64_t address, std::size_t bytes) {
    if (!QueuedLabelsOnThread::Get() || !QueuedLabelOverlaps(address, bytes)) return false;
    if (completionDepth() != 0 && HookCompletionGuard()) {
        queuedLabelHookInCompletion.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    auto* record = queuedLabelRecorder.load(std::memory_order_acquire);
    if (record == nullptr) return false;
    queuedLabelHookRecords.fetch_add(1, std::memory_order_relaxed);
    record();
    return true;
}

void Recorder::SubmitActiveBatch() {
    GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Label);
    std::lock_guard gpu(GuestMemory::GpuMutex());
    if (auto* recorder = Active(); recorder != nullptr) recorder->Submit();
}

Recorder::OwnLabelLookup Recorder::LookupOwnLabelBytes(std::uint64_t address, std::span<std::byte> bytes, std::uint32_t queue) {
    if (bytes.empty() || bytes.size() % 4 != 0 || address % 4 != 0 || address > std::numeric_limits<std::uint64_t>::max() - bytes.size()) return OwnLabelLookup::NotLabels;
    const auto end = address + bytes.size();
    std::vector<std::byte> composed(bytes.size());
    std::uint64_t generation = std::numeric_limits<std::uint64_t>::max();
    {
        std::lock_guard tableLock(labelTableMutex);
        if (labelTableOwner == nullptr) return OwnLabelLookup::NotLabels;
        const auto& owner = *labelTableOwner;
        if (const auto queued = owner.queuedLabels.lower_bound(address); queued != owner.queuedLabels.end() && queued->first < end) return OwnLabelLookup::Refused;
        for (auto it = owner.wideLabels.lower_bound(address >= owner.wideLabelBytes ? address - owner.wideLabelBytes + 1 : 0); it != owner.wideLabels.end() && it->first < end; ++it) {
            if (it->second.end > address) return OwnLabelLookup::NotLabels;
        }
        bool refused = false;
        for (std::uint64_t at = address; at < end; at += 4) {
            const auto found = owner.labels.find(at);
            if (found == owner.labels.end()) return OwnLabelLookup::NotLabels;
            const auto& entry = found->second;
            if (entry.batch == nullptr || entry.queue != queue) return OwnLabelLookup::NotLabels;
            if (entry.batch->submitStarted.load(std::memory_order_acquire) || entry.overwritten || entry.behindCompletion || entry.overPending || entry.generation == 0) refused = true;
            std::memcpy(composed.data() + (at - address), &entry.value, 4);
            generation = std::min(generation, entry.generation);
        }
        if (refused) return OwnLabelLookup::Refused;
    }
    GuestMemory::CollectWrites(address, bytes.size());
    if (!GuestMemory::UnchangedSince(address, bytes.size(), generation)) return OwnLabelLookup::Refused;
    std::copy(composed.begin(), composed.end(), bytes.begin());
    return OwnLabelLookup::Served;
}

std::uint64_t Recorder::HookSyncCount() {
    std::lock_guard gpuLock(GuestMemory::GpuMutex());
    return syncCounts[1] + syncCounts[2];
}

bool Recorder::LookupStoredBytes(std::uint64_t address, std::span<std::byte> bytes) {
    std::lock_guard tableLock(labelTableMutex);
    return labelTableOwner != nullptr && labelTableOwner->storedBytesLocked(address, bytes);
}

bool Recorder::storedBytesLocked(std::uint64_t address, std::span<std::byte> bytes) const {
    if (bytes.empty() || bytes.size() % 4 != 0 || address % 4 != 0 || address > std::numeric_limits<std::uint64_t>::max() - bytes.size()) return false;
    const auto end = address + bytes.size();
    if (const auto queued = queuedLabels.lower_bound(address); queued != queuedLabels.end() && queued->first < end) return false;
    const auto dwords = bytes.size() / 4;
    std::vector<const std::pair<const std::uint64_t, WideLabel>*> newest(dwords, nullptr);
    for (auto it = wideLabels.lower_bound(address >= wideLabelBytes ? address - wideLabelBytes + 1 : 0); it != wideLabels.end() && it->first < end; ++it) {
        if (it->second.end <= address) continue;
        const auto from = std::max(it->first, address);
        const auto to = std::min(it->second.end, end);
        for (auto dword = (from - address) / 4; dword < (to - address + 3) / 4; ++dword) {
            if (newest[dword] == nullptr || newest[dword]->second.sequence < it->second.sequence) newest[dword] = &*it;
        }
    }
    std::vector<std::byte> composed(bytes.size());
    for (std::size_t dword = 0; dword < dwords; ++dword) {
        const auto at = address + dword * 4;
        if (const auto found = labels.find(at); found != labels.end()) {
            const auto& entry = found->second;
            if (entry.batch == nullptr || entry.batch->submitStarted.load(std::memory_order_acquire) || entry.overwritten || entry.behindCompletion) return false;
            std::memcpy(composed.data() + dword * 4, &entry.value, 4);
            continue;
        }
        const auto* wide = newest[dword];
        if (wide == nullptr || at < wide->first || wide->second.end - at < 4 || wide->second.overwritten || wide->second.batch == nullptr || wide->second.batch->submitStarted.load(std::memory_order_acquire)) return false;
        std::memcpy(composed.data() + dword * 4, wide->second.bytes.data() + (at - wide->first), 4);
    }
    std::copy(composed.begin(), composed.end(), bytes.begin());
    return true;
}

Recorder::OwnLabel Recorder::UnlandedOwnLabel(std::uint64_t address, std::size_t bytes, std::uint32_t queue) {
    std::lock_guard tableLock(labelTableMutex);
    if (labelTableOwner == nullptr) return {};
    return labelTableOwner->unlandedOwnLabel(address, bytes, queue);
}

Recorder::OwnLabel Recorder::unlandedOwnLabel(std::uint64_t address, std::size_t bytes, std::uint32_t queue) const {
    OwnLabel own;
    if ((labels.empty() && queuedLabels.empty()) || (bytes != 4 && bytes != 8) || address % 4 != 0) return own;
    for (std::size_t offset = 0; offset < bytes; offset += 4) {
        const auto dword = address + offset;
        const LabelEntry* entry = nullptr;
        if (const auto found = labels.find(dword); found != labels.end()) entry = &found->second;
        if (const auto queued = queuedLabels.find(dword); queued != queuedLabels.end() && (entry == nullptr || queued->second.stamp > entry->stamp)) entry = &queued->second;
        if (entry == nullptr || entry->queue != queue || entry->overwritten) continue;
        own.value |= static_cast<std::uint64_t>(entry->value) << (offset * 8u);
        own.mask |= 0xffffffffull << (offset * 8u);
    }
    return own;
}

std::optional<std::uint64_t> Recorder::LookupLabelValue(std::uint64_t address, std::size_t bytes, std::uint64_t afterStamp) {
    const auto hit = LookupLabel(address, bytes, afterStamp);
    if (!hit.has_value()) return std::nullopt;
    return hit->value;
}

bool Recorder::LateTrust() {
    return LateTrustEnabled();
}

Recorder::LateStatistics Recorder::LateCounts() {
    return lateCounts;
}

void Recorder::CloseLabelGroup(std::uint64_t trackerGeneration) {
    if (LabelGroupDwords().empty()) return;
    auto group = std::move(LabelGroupDwords());
    LabelGroupDwords().clear();
    if (trackerGeneration == 0) return;
    std::lock_guard tableLock(labelTableMutex);
    if (labelTableOwner == nullptr) return;
    auto& recorded = labelTableOwner->labels;
    for (const auto& [dword, stamp] : group) {
        // Only an entry still ours (stamps are unique): a later note of the dword has its own group.
        // And only while its batch is unsubmitted: a submitted one (a drain or APS5_LABEL_SUBMIT_NOW
        // inside the group) may have landed the value already, and a CPU store between that and
        // this close is not newer than the generation.
        const auto found = recorded.find(dword);
        if (found != recorded.end() && found->second.stamp == stamp && found->second.batch != nullptr && !found->second.batch->submitted) found->second.generation = trackerGeneration;
    }
    // A poller that refused the group as unclosed re-consults the table on the next generation.
    writeGeneration.fetch_add(1, std::memory_order_release);
}

void Recorder::NoteQueuedLabel(std::uint64_t address, std::span<const std::byte> bytes, std::uint64_t stamp, std::uint32_t queue) {
    if (bytes.size() < 4 || address % 4 != 0) return;
    // The range before the table: the hook covers the group whether or not a table exists to
    // enter it in (no owner: the callback records it outright, by a CPU store when need be).
    QueuedLabelRanges().emplace_back(address, address + bytes.size());
    QueuedLabelsOnThread::Set(true);
    queuedLabelsNoted.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard tableLock(labelTableMutex);
    if (labelTableOwner == nullptr) return;
    auto& recorded = labelTableOwner->labels;
    auto& table = SeparateQueuedLabels() ? labelTableOwner->queuedLabels : recorded;
    for (std::size_t offset = 0; offset + 4 <= bytes.size(); offset += 4) {
        std::uint32_t value = 0;
        std::memcpy(&value, bytes.data() + offset, 4);
        if (const auto found = recorded.find(address + offset); found != recorded.end() && found->second.batch != nullptr) queuedLabelsOverRecorded.fetch_add(1, std::memory_order_relaxed);
        table.insert_or_assign(address + offset, LabelEntry{value, queue, stamp, nullptr});
        labelTableOwner->labelInsertions.store(labelTableOwner->labelInsertions.load(std::memory_order_relaxed) + 1, std::memory_order_release);
    }
    labelTableOwner->recordedLabels.store(recorded.size(), std::memory_order_relaxed);
}

void Recorder::ForgetQueuedLabels() {
    if (!QueuedLabelsOnThread::Get()) return;
    auto ranges = std::move(QueuedLabelRanges());
    QueuedLabelRanges().clear();
    QueuedLabelsOnThread::Set(false);
    std::lock_guard tableLock(labelTableMutex);
    if (labelTableOwner == nullptr) return;
    auto& recorded = labelTableOwner->labels;
    auto& queued = labelTableOwner->queuedLabels;
    const auto tag = GuestMemory::GpuLockThreadTag();
    for (const auto& [begin, end] : ranges) {
        for (auto dword = begin; dword + 4 <= end; dword += 4) {
            if (const auto own = queued.find(dword); own != queued.end() && own->second.queue == tag) queued.erase(own);
            const auto found = recorded.find(dword);
            if (found != recorded.end() && found->second.batch == nullptr) recorded.erase(found);
        }
    }
    labelTableOwner->recordedLabels.store(recorded.size(), std::memory_order_relaxed);
}

std::uint64_t Recorder::ThreadClearAccesses() {
    return ClearAccesses::Get();
}

bool Recorder::QueuedLabelsPending() {
    std::lock_guard tableLock(labelTableMutex);
    if (labelTableOwner == nullptr) return false;
    const auto& recorded = labelTableOwner->labels;
    return !labelTableOwner->queuedLabels.empty() || std::any_of(recorded.begin(), recorded.end(), [](const auto& entry) { return entry.second.batch == nullptr; });
}

void Recorder::SetQueuedLabelRecorder(void (*recorder)()) {
    queuedLabelRecorder.store(recorder, std::memory_order_release);
}

Recorder::StoreStatistics Recorder::StoreCounts() {
    return StoreStatistics{storeCount.load(std::memory_order_relaxed), storeRuns.load(std::memory_order_relaxed), storesJoined.load(std::memory_order_relaxed), storesReplaced.load(std::memory_order_relaxed), storeWawBarriers.load(std::memory_order_relaxed), storeJoinsRefused.load(std::memory_order_relaxed), queuedLabelsNoted.load(std::memory_order_relaxed), queuedLabelsOverRecorded.load(std::memory_order_relaxed), queuedLabelHits.load(std::memory_order_relaxed), queuedLabelHookRecords.load(std::memory_order_relaxed), queuedLabelHookInCompletion.load(std::memory_order_relaxed), keyStoreCount.load(std::memory_order_relaxed), keyStoreRuns.load(std::memory_order_relaxed), keyStoreRunsForWriter.load(std::memory_order_relaxed), keyStoresJoined.load(std::memory_order_relaxed), storeRunsAtSubmit.load(std::memory_order_relaxed), storeRunsForced.load(std::memory_order_relaxed)};
}

std::uint64_t Recorder::ThreadHookWaits() {
    return hookRealWaits;
}

namespace {

struct DispatchOrder {
    std::uint32_t queueKey = 0;
    bool unordered = false;
};

thread_local DispatchOrder nextDispatchOrder;
std::atomic<std::uint64_t> overlapDeferred{0}, overlapJoined{0}, overlapFlushed{0}, overlapHazards{0}, overlapRingTrusted{0};

}

bool Recorder::DispatchOverlapEnabled() {
    static const bool enabled = std::getenv("APS5_NO_DISPATCH_OVERLAP") == nullptr;
    return enabled;
}

void Recorder::SetDispatchOrder(std::uint32_t queueKey, bool unordered) {
    nextDispatchOrder = {queueKey, unordered};
}

bool Recorder::ExactBarriers() {
    return RuntimeSwitches::Set(RuntimeSwitch::ExactBarriers);
}

bool Recorder::KeepRenderPass() {
    return RuntimeSwitches::Set(RuntimeSwitch::KeepRenderPass);
}

std::uint32_t Recorder::PeekUnorderedDispatch() {
    return nextDispatchOrder.unordered || ExactBarriers() ? nextDispatchOrder.queueKey : 0u;
}

std::uint32_t Recorder::TakeDispatchOrder(bool& unordered) {
    bool declaredUnordered = false;
    return TakeDispatchOrder(unordered, declaredUnordered);
}

bool Recorder::TrustRingOrder() {
    static const bool trusted = std::getenv("APS5_TRUST_RING_ORDER") != nullptr && DispatchOverlapEnabled();
    return trusted;
}

std::uint32_t Recorder::TakeDispatchOrder(bool& unordered, bool& declaredUnordered) {
    const auto order = std::exchange(nextDispatchOrder, DispatchOrder{});
    declaredUnordered = order.queueKey != 0 && order.unordered;
    if (ExactBarriers()) {
        unordered = true;
        return order.queueKey != 0 ? order.queueKey : ExactQueueKey;
    }
    unordered = order.unordered;
    return order.queueKey;
}

Recorder::OverlapStatistics Recorder::OverlapCounts() {
    return OverlapStatistics{overlapDeferred.load(std::memory_order_relaxed), overlapJoined.load(std::memory_order_relaxed), overlapFlushed.load(std::memory_order_relaxed), overlapHazards.load(std::memory_order_relaxed), overlapRingTrusted.load(std::memory_order_relaxed)};
}

void Recorder::flushDeferredDispatch() {
    if (open == nullptr || open->deferredDispatchQueue == 0) return;
    open->deferredDispatchQueue = 0;
    open->deferredRun.clear();
    open->runAccess.clear();
    open->runTrustFrom = 0;
    auto after = std::move(open->afterRun);
    open->afterRun.clear();
    constexpr VkAccessFlags runAccess = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
    const VkAccessFlags dispatchedAccess = after.empty() ? ExactCovering(runAccess) : runAccess;
    recordBarrier(open->commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_SHADER_WRITE_BIT, dispatchedAccess);
    CountBarriers(CommandClass::DispatchTrailing);
    open->coveredAccess = dispatchedAccess;
    overlapFlushed.fetch_add(1, std::memory_order_relaxed);
    std::exception_ptr failure;
    for (auto& work : after) {
        try {
            work(*this);
        } catch (...) {
            if (failure == nullptr) failure = std::current_exception();
        }
    }
    if (failure != nullptr) std::rethrow_exception(failure);
}

bool Recorder::runConflict(std::span<const RunAccess> accesses, std::size_t trustFrom, bool& trusted) const {
    trusted = false;
    for (const auto& access : accesses) {
        for (std::size_t index = 0; index < open->runAccess.size(); ++index) {
            const auto& member = open->runAccess[index];
            if (((access[2] ^ member[2]) & (RunAccessImage | RunAccessBuffer)) != 0) continue;
            if (!(access[0] < member[1] && member[0] < access[1])) continue;
            if (((access[2] | member[2]) & RunAccessWritten) == 0) continue;
            if (index >= trustFrom && (access[2] & (RunAccessImage | RunAccessBuffer)) == 0) {
                trusted = true;
                continue;
            }
            return true;
        }
    }
    return false;
}

Recorder::RunJoin Recorder::joinsRun(std::uint32_t queueKey, std::span<const void* const> owners, std::span<const RunAccess> accesses, bool hazardBarrier, bool ringUnordered, bool& trusted) const {
    trusted = false;
    if (queueKey == 0 || open == nullptr || open->deferredDispatchQueue == 0 || open->renderPass.open || open->run.open) return RunJoin::Refused;
    const bool exact = ExactBarriers();
    if (!exact && open->deferredDispatchQueue != queueKey) return RunJoin::Refused;
    const auto taken = [&](const void* owner) { return std::find(open->deferredRun.begin(), open->deferredRun.end(), owner) != open->deferredRun.end(); };
    if (std::any_of(owners.begin(), owners.end(), taken)) return RunJoin::Refused;
    const bool trustRun = ringUnordered && TrustRingOrder() && open->deferredDispatchQueue == queueKey;
    if (!runConflict(accesses, trustRun ? open->runTrustFrom : open->runAccess.size(), trusted)) return RunJoin::Joins;
    trusted = false;
    return exact && hazardBarrier && open->afterRun.empty() ? RunJoin::AfterHazardBarrier : RunJoin::Refused;
}

VkCommandBuffer Recorder::RunCommands(std::uint32_t queueKey, const void* owner, std::span<const RunAccess> accesses, bool& inRun, VkAccessFlags* coveredAccess) {
    GuestMemory::AssertGpuLockHeld("Recorder::RunCommands");
    bool trusted = false;
    inRun = joinsRun(queueKey, std::span(&owner, 1), accesses, false, false, trusted) == RunJoin::Joins;
    if (!inRun) return Commands(coveredAccess);
    if (coveredAccess != nullptr) *coveredAccess = 0;
    return open->commands;
}

void Recorder::AfterRun(std::function<void(Recorder&)> work) {
    Require(RunOpen(), "work after a dispatch run without an open run");
    open->afterRun.push_back(std::move(work));
}

bool Recorder::CloseRunOwing(const void* owner) {
    GuestMemory::AssertGpuLockHeld("Recorder::CloseRunOwing");
    if (!RunOpen() || std::find(open->deferredRun.begin(), open->deferredRun.end(), owner) == open->deferredRun.end()) return false;
    flushDeferredDispatch();
    return true;
}

VkCommandBuffer Recorder::OverlapCommands(std::uint32_t queueKey, std::span<const void* const> owners, std::span<const RunAccess> accesses, VkAccessFlags* coveredAccess, bool& overlapped, bool ringUnordered) {
    GuestMemory::AssertGpuLockHeld("Recorder::OverlapCommands");
    bool trusted = false;
    const auto join = joinsRun(queueKey, owners, accesses, true, ringUnordered, trusted);
    overlapped = join != RunJoin::Refused;
    if (!overlapped) return Commands(coveredAccess);
    if (trusted) overlapRingTrusted.fetch_add(1, std::memory_order_relaxed);
    if (join == RunJoin::AfterHazardBarrier) {
        recordBarrier(open->commands, ExactHazardBarrier.srcStage, ExactHazardBarrier.dstStage, ExactHazardBarrier.srcAccess, ExactHazardBarrier.dstAccess);
        CountBarriers(CommandClass::DispatchHazard);
        overlapHazards.fetch_add(1, std::memory_order_relaxed);
        open->runAccess.clear();
        open->runTrustFrom = 0;
    }
    if (coveredAccess != nullptr) *coveredAccess = 0;
    return open->commands;
}

void Recorder::DeferDispatchBarrier(std::uint32_t queueKey, std::span<const void* const> owners, std::span<const RunAccess> accesses, bool ringUnordered) {
    Require(open != nullptr && queueKey != 0, "a deferred dispatch barrier has no batch");
    if (open->deferredDispatchQueue == 0) {
        open->deferredRun.clear();
        open->runAccess.clear();
        open->runTrustFrom = 0;
    } else {
        overlapJoined.fetch_add(1, std::memory_order_relaxed);
        if (!ringUnordered || open->deferredDispatchQueue != queueKey) open->runTrustFrom = open->runAccess.size();
    }
    open->deferredRun.insert(open->deferredRun.end(), owners.begin(), owners.end());
    open->runAccess.insert(open->runAccess.end(), accesses.begin(), accesses.end());
    open->deferredDispatchQueue = queueKey;
    open->coveredAccess = 0;
    overlapDeferred.fetch_add(1, std::memory_order_relaxed);
}

bool Recorder::SnapshotWriteOverlaps(std::uint64_t address, std::size_t bytes) {
    return AgcDriver::Graphics::SnapshotOverlaps(address, bytes);
}

bool Recorder::PollsHeldOnly() {
    return heldPollMode() != HeldPollMode::Always;
}

Recorder::HeldPollCounts Recorder::HeldPolls() {
    const auto& totals = HeldPollTotals();
    const auto load = [](const std::atomic<std::uint64_t>& counter) { return counter.load(std::memory_order_relaxed); };
    return {load(totals.polls), load(totals.held), load(totals.clear), load(totals.avoided), load(totals.submits), load(totals.reaps), load(totals.reapsWithWork), load(totals.triesFailed), load(totals.blockingLocks), load(totals.verified), load(totals.mismatched)};
}

void Recorder::PollHeldResults(std::uint64_t address, std::size_t bytes, unsigned& failedTries) {
    constexpr unsigned MaxFailedTries = 8;
    auto& totals = HeldPollTotals();
    const auto count = [](std::atomic<std::uint64_t>& counter) { counter.fetch_add(1, std::memory_order_relaxed); };
    count(totals.polls);
    struct Report {
        ~Report() {
            if (!DrawProfiled()) return;
            auto& totals = HeldPollTotals();
            const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
            auto last = totals.lastReport.load(std::memory_order_relaxed);
            if (last != 0 && now - last < 10000) return;
            if (!totals.lastReport.compare_exchange_strong(last, now, std::memory_order_relaxed) || last == 0) return;
            const auto counts = Recorder::HeldPolls();
            AgcDriver::ProfilePrint_nid_no_patch("[label-poll] held results for polled labels (cumulative): %llu polls; %llu over a held image or shadow (full flush), %llu with nothing pending, %llu over recorded writes only (GPU wait avoided); %llu submits of the open batch, %llu reaps (%llu with work), %llu tries failed, %llu blocking locks; verify %llu checks, %llu mismatches\n", static_cast<unsigned long long>(counts.polls), static_cast<unsigned long long>(counts.held), static_cast<unsigned long long>(counts.clear), static_cast<unsigned long long>(counts.avoided), static_cast<unsigned long long>(counts.submits), static_cast<unsigned long long>(counts.reaps), static_cast<unsigned long long>(counts.reapsWithWork), static_cast<unsigned long long>(counts.triesFailed), static_cast<unsigned long long>(counts.blockingLocks), static_cast<unsigned long long>(counts.verified), static_cast<unsigned long long>(counts.mismatched));
        }
    } const report;
    static_cast<void>(RecordQueuedLabelsOver(address, bytes));
    const auto serial = StorageTexture::PendingSerial();
    if (StorageTexture::HeldOver(address, bytes) || AnyShadowedOverlaps(address, bytes)) {
        count(totals.held);
        GuestMemory::FlushGpuWrites(address, bytes);
        return;
    }
    if (HookSnapshotEnabled() && !AgcDriver::Graphics::SnapshotOverlaps(address, bytes)) {
        count(totals.clear);
    } else {
        count(totals.avoided);
        GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Wait);
        std::unique_lock gpu(GuestMemory::GpuMutex(), std::defer_lock);
        if (failedTries >= MaxFailedTries) {
            count(totals.blockingLocks);
            gpu.lock();
        } else if (!gpu.try_lock()) {
            ++failedTries;
            count(totals.triesFailed);
        }
        if (gpu.owns_lock()) {
            failedTries = 0;
            if (auto* recorder = Active(); recorder != nullptr) {
                if (recorder->OpenWriteOverlaps(address, bytes)) {
                    recorder->Submit();
                    count(totals.submits);
                }
                const auto before = recorder->inFlight.size();
                recorder->Reap();
                count(totals.reaps);
                if (recorder->inFlight.size() != before) count(totals.reapsWithWork);
            }
        }
    }
    if (heldPollMode() != HeldPollMode::Verify) return;
    const auto stores = AccessStores::Get();
    GuestMemory::FlushGpuWrites(address, bytes);
    count(totals.verified);
    if (AccessStores::Get() == stores || AccessStoreSerial::Get() != serial) return;
    count(totals.mismatched);
    std::fprintf(stderr, "[label-poll] verify: the flush of label 0x%llx+0x%zx stored or published results that were not seen as held\n", static_cast<unsigned long long>(address), bytes);
}

std::shared_ptr<const Recorder::WriteRanges> Recorder::PendingWriteSnapshot() {
    return pendingWrites.load(std::memory_order_acquire);
}

bool Recorder::SnapshotOverlaps(const WriteRanges* snapshot, std::uint64_t address, std::size_t bytes) {
    return AgcDriver::Graphics::SnapshotOverlaps(snapshot, address, bytes);
}

void Recorder::CountSync(int source, const void* site) {
    if (source < 0 || source >= 5) return;
    ++syncCounts[source];
    announcedSource = source;
    announcedSite = site;
}

void Recorder::AnnounceSyncSite(const void* site) {
    announcedSite = site;
}

double Recorder::ThreadWaitedMs() {
    return HostThreadSlot<double, ThreadWaitedSlot>::Get();
}

std::uint64_t Recorder::ReapsWithWork() {
    return holdCounters.reapsWithWork;
}

namespace {
void notePassClose(const void* site);
void notePassCommand();
void settlePassClose(std::size_t kind);
}

[[gnu::noinline]] VkCommandBuffer Recorder::Commands(VkAccessFlags* coveredAccess) {
    ensureOpen();
    const bool closing = open->renderPass.open;
    if (closing) notePassClose(__builtin_return_address(0));
    else settlePassClose(PassCloseUnclassified);
    flushDeferredDispatch();
    // Work recorded after a draw's render pass or an inline store run must see their writes: the
    // pass's end and the run's trailing barrier go in first (a per-batch run waits for Submit, or
    // for a caller whose ranges overlap a queued store: FlushStores).
    if (open->renderPass.open) endOpenRenderPass(PassBreak::Command);
    if (open->run.open && !LabelRunsPerBatch()) closeStoreRun();
    if (closing && !startingPass) notePassCommand();
    if (coveredAccess != nullptr) *coveredAccess = open->coveredAccess;
    open->coveredAccess = 0;
    return open->commands;
}

void Recorder::MarkCovered(VkAccessFlags access) {
    if (open != nullptr) open->coveredAccess = access;
}

Recorder::DrawPassStart Recorder::StartDrawPass(std::uint64_t key, bool forced, bool fenced, const PassAccess& access, bool secondaryContents, bool slotBefore) {
    ensureOpen();
    settlePassClose(PassCloseUnclassified);
    flushDeferredDispatch();
    auto& pass = open->renderPass;
    const bool contentsDiffer = pass.open && pass.secondaryContents != secondaryContents;
    const auto coversPassStart = [&](VkAccessFlags covered, bool storeRunOpen) { return ExactBarriers() && !(storeRunOpen && !LabelRunsPerBatch()) && (covered & PassStartReads()) == PassStartReads(); };
    if (!pass.open || forced || contentsDiffer || (countingSamples && segmentMode() && !segmentSlotReady(*open))) {
        const auto reason = !pass.open ? pass.closedBy : forced || contentsDiffer ? PassBreak::Forced : PassBreak::Segment;
        const bool storeRunOpen = open->run.open;
        VkAccessFlags covered = 0;
        startingPass = true;
        try {
            static_cast<void>(Commands(&covered));
        } catch (...) {
            startingPass = false;
            throw;
        }
        startingPass = false;
        open->passHazards.Clear();
        setWriteOnlyHazards(false);
        open->passHazards.BeginPass();
        if (slotBefore && KeepRenderPass()) splitBeforePass();
        return {open->commands, false, true, reason, coversPassStart(covered, storeRunOpen)};
    }
    const auto hazard = open->passHazards.Check(access, pass.key == key);
    if (hazard == PassHazard::None && pass.key == key) {
        PerformanceTrace::Amount("Graphics.RenderPass.Continued", 1);
        return {open->commands, true, false, PassBreak::Continued};
    }
    const auto reason = PassBreakFor(hazard);
    const bool merge = MergeBarriers() && !fenced && !pass.fenced && !pass.afterPass && pass.afterEnd.empty();
    const bool elide = merge && hazard == PassHazard::None;
    endOpenRenderPass(reason, !merge);
    const bool storeRunOpen = open->run.open;
    VkAccessFlags covered = 0;
    static_cast<void>(Commands(&covered));
    if (!elide) {
        open->passHazards.Clear();
        setWriteOnlyHazards(false);
    }
    open->passHazards.BeginPass();
    if (slotBefore && KeepRenderPass()) splitBeforePass();
    return {open->commands, false, !elide, reason, coversPassStart(covered, storeRunOpen)};
}

void Recorder::LeaveRenderPassOpen(std::uint64_t key, std::uint32_t timing, bool fenced, const PassAccess& access, std::function<void(CommandState&)> afterPass, bool secondaryContents) {
    Require(open != nullptr, "no batch is open for the render pass");
    auto& pass = open->renderPass;
    if (!pass.open) {
        pass.timing = timing;
        pass.afterPass = std::move(afterPass);
        pass.secondaryContents = secondaryContents;
    }
    pass.open = true;
    pass.key = key;
    pass.fenced = pass.fenced || fenced;
    open->passHazards.Add(access);
    if (open->passHazards.HasWriteOnly()) setWriteOnlyHazards(true);
}

void Recorder::AfterRenderPass(std::function<void(Recorder&)> work) {
    Require(RenderPassOpen(), "work after a render pass without an open render pass");
    open->renderPass.afterEnd.push_back(std::move(work));
}

void Recorder::SealPassWriteOnly() {
    if (open != nullptr) open->passHazards.SealWriteOnly();
    setWriteOnlyHazards(false);
}

bool Recorder::HasWriteOnlyHazards() {
    return writeOnlyHazardRecorders.load(std::memory_order_relaxed) != 0;
}

void Recorder::setWriteOnlyHazards(bool present) {
    if (hasWriteOnlyHazards == present) return;
    hasWriteOnlyHazards = present;
    if (present) writeOnlyHazardRecorders.fetch_add(1, std::memory_order_relaxed);
    else writeOnlyHazardRecorders.fetch_sub(1, std::memory_order_relaxed);
}

bool Recorder::RenderPassOpen() const {
    return open != nullptr && open->renderPass.open;
}

void Recorder::endOpenRenderPass(PassBreak by, bool barrier) {
    ++passGeneration;
    open->passSlot = ~std::size_t{0};
    auto& pass = open->renderPass;
    if (open->segmentActive) endSegment(*open);
    EndRenderPass(context, open->commands);
    // The pass's attachment and shader writes are visible to everything recorded after it (the
    // host sees them at the batch's fence).
    const VkAccessFlags passEndAccess = pass.afterPass ? PassEndBarrier.dstAccess : ExactCovering(PassEndBarrier.dstAccess);
    if (barrier) {
        recordBarrier(open->commands, PassEndBarrier.srcStage, PassEndBarrier.dstStage, PassEndBarrier.srcAccess, passEndAccess);
        CountBarriers(CommandClass::Draw);
    }
    if (pass.afterPass) pass.afterPass(open->graphicsState);
    EndGpuTiming(pass.timing);
    open->coveredAccess = barrier ? VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | (passEndAccess & PassStartReads()) : 0;
    open->hostReadOwed = true;
    auto after = std::move(pass.afterEnd);
    pass = {};
    pass.closedBy = by;
    PerformanceTrace::Amount(PassBreakScopeNames[static_cast<std::size_t>(by)], 1);
    std::exception_ptr failure;
    for (auto& work : after) {
        try {
            work(*this);
        } catch (...) {
            if (failure == nullptr) failure = std::current_exception();
        }
    }
    if (failure != nullptr) std::rethrow_exception(failure);
}

void Recorder::QueueKeyStore(VkBuffer buffer, VkDeviceSize first, VkDeviceSize last, std::shared_ptr<void> seed, std::uint64_t begin, std::uint64_t end) {
    ensureOpen();
    // A queued label store over the keys lands first (program order: the key store is later).
    FlushStoresOverlapping(begin, static_cast<std::size_t>(end - begin));
    keyStoreCount.fetch_add(1, std::memory_order_relaxed);
    if (seed != nullptr) open->kept.push_back(seed);
    // The same range queued twice lands once: nothing wrote over it in between, or the writer
    // would have recorded the first store first.
    for (const auto& store : open->keyStores) {
        if (store.buffer == buffer && store.first == first && store.last == last) {
            keyStoresJoined.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
    open->keyStores.push_back({buffer, first, last, std::move(seed), begin, end});
    if (KeyStoresEach()) recordKeyStores(false);
}

bool Recorder::QueuedKeyStoreOverlaps(std::uint64_t address, std::size_t bytes) const {
    if (open == nullptr || bytes == 0) return false;
    const auto end = address + bytes;
    return std::any_of(open->keyStores.begin(), open->keyStores.end(), [&](const Batch::KeyStore& store) { return address < store.end && store.begin < end; });
}

bool Recorder::AnyQueuedKeyStore(const std::function<bool(std::uint64_t, std::uint64_t)>& overlaps) const {
    if (open == nullptr) return false;
    return std::any_of(open->keyStores.begin(), open->keyStores.end(), [&](const Batch::KeyStore& store) { return overlaps(store.begin, store.end); });
}

void Recorder::FlushKeyStores() {
    if (open == nullptr || open->keyStores.empty()) return;
    recordKeyStores(true);
}

void Recorder::recordKeyStores(bool forWriter) {
    auto stores = std::move(open->keyStores);
    open->keyStores.clear();
    if (stores.empty()) return;
    const auto commands = Commands();
    const auto timing = beginTiming(ClassKey(CommandClass::DccKeyStore));
    // Ordered behind every earlier recorded read or write of the ranges (the title's DCC clear or
    // decompress kernel storing keys through a V#), and visible to the work after and to the host.
    recordBarrier(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT);
    const auto fill = context.Resolved(&DeviceFunctions::cmdFillBuffer, "vkCmdFillBuffer");
    const auto copy = context.Resolved(&DeviceFunctions::cmdCopyBuffer, "vkCmdCopyBuffer");
    std::uint64_t bytes = 0;
    for (const auto& store : stores) {
        const VkDeviceSize fillBegin = std::min((store.first + 3) & ~VkDeviceSize{3}, store.last);
        const VkDeviceSize fillEnd = std::max(store.last & ~VkDeviceSize{3}, fillBegin);
        if (fillEnd > fillBegin) fill(commands, store.buffer, fillBegin, fillEnd - fillBegin, 0xffffffffu);
        if (store.seed != nullptr) {
            VkBufferCopy copies[2];
            std::uint32_t copyCount = 0;
            if (fillBegin > store.first) copies[copyCount++] = {0, store.first, fillBegin - store.first};
            if (store.last > fillEnd) copies[copyCount++] = {0, fillEnd, store.last - fillEnd};
            if (copyCount != 0) copy(commands, static_cast<Buffer*>(store.seed.get())->Handle(), store.buffer, copyCount, copies);
        }
        bytes += store.last - store.first;
    }
    recordBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
    CountBarriers(CommandClass::DccKeyStore, 2);
    EndGpuTiming(timing, bytes);
    open->coveredAccess = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
    keyStoreRuns.fetch_add(1, std::memory_order_relaxed);
    if (forWriter) keyStoreRunsForWriter.fetch_add(1, std::memory_order_relaxed);
}

void Recorder::ensureOpen() {
    GuestMemory::AssertGpuLockHeld("Recorder::Commands");
    if (open == nullptr) {
        ++passGeneration;
        auto batch = std::make_unique<Batch>();
        batch->sampleBatch = ++sampleBatches;
        try {
            VkCommandBufferAllocateInfo allocation{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            allocation.commandPool = context.pool;
            allocation.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            allocation.commandBufferCount = 1;
            Check(context.Function<PFN_vkAllocateCommandBuffers>("vkAllocateCommandBuffers")(context.device, &allocation, &batch->commands), "vkAllocateCommandBuffers recorder");
            if (!fenceless) {
                if (!spare.empty()) {
                    batch->fence = spare.back();
                    spare.pop_back();
                } else {
                    VkFenceCreateInfo info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
                    Check(context.Function<PFN_vkCreateFence>("vkCreateFence")(context.device, &info, nullptr, &batch->fence), "vkCreateFence recorder");
                }
            }
            VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            Check(function(beginCommandBuffer, "vkBeginCommandBuffer")(batch->commands, &begin), "vkBeginCommandBuffer recorder");
            static const bool suppress = std::getenv("APS5_NO_STATE_SUPPRESSION") == nullptr;
            batch->graphicsState.Begin(batch->commands, suppress);
        } catch (...) {
            release(*batch);
            throw;
        }
        batch->queue = GuestMemory::GpuLockThreadTag();
        if (countingSamples && !segmentMode()) beginSamples(*batch);
        dropStaleHoldKept();
        batch->kept.insert(batch->kept.end(), holdKept.begin(), holdKept.end());
        open = std::move(batch);
        retentionCount = 0;
        if (++retentionEpoch == 0) {
            for (auto& slot : retention) slot = {};
            ++retentionEpoch;
        }
        open->predictedSerial = submissions + 1;
        try {
            if (open->queue == 0) {
                WriteCheckpointSerial(context, open->commands, open->predictedSerial, open->queue);
                if (BatchBeginTokensEnabled()) {
                    const AgcDriver::FaultToken beginToken = AgcDriver::ClaimBatchBeginToken(AgcDriver::FaultTokenRing::Instance(), open->predictedSerial);
                    NoteFaultToken(beginToken);
                    WriteCheckpointMarker(context, open->commands, beginToken, open->queue);
                    WriteNvCheckpointToken(context, open->commands, beginToken, open->queue);
                }
            } else WriteCheckpointSentinel(context, open->commands);
        } catch (...) {
        }
        if (PerformanceTrace::Recording()) {
            static std::atomic<std::uint64_t> traceIds{0};
            open->traceId = traceIds.fetch_add(1, std::memory_order_relaxed) + 1;
        }
        TraceBatchTag = open->traceId;
        // The whole-batch range: its start stamp waits for the previous batches like any
        // bottom-of-pipe stamp, so it marks when this batch's execution began.
        if (BatchStampsEnabled()) open->batchTiming = beginTiming(BatchTimingKey);
    }
}

void Recorder::RecordStore(VkBuffer buffer, VkDeviceSize offset, std::span<const std::byte> bytes, std::uint64_t address) {
    if (bytes.empty()) return;
    ensureOpen();
    flushDeferredDispatch();
    auto& run = open->run;
    const VkDeviceSize end = offset + bytes.size();
    storeCount.fetch_add(1, std::memory_order_relaxed);
    if (LabelRunsPerBatch()) {
        // Queued for the batch's run: a store inside the last queued one replaces its bytes, a
        // contiguous one joins it (a joined range overlapping an earlier queued store takes the
        // WAW barrier when the run is recorded, so no join is refused).
        if (run.queued.empty()) storeRuns.fetch_add(1, std::memory_order_relaxed);
        else if (auto& last = run.queued.back(); last.buffer == buffer) {
            const VkDeviceSize lastEnd = last.offset + last.bytes.size();
            if (offset >= last.offset && end <= lastEnd) {
                std::memcpy(last.bytes.data() + (offset - last.offset), bytes.data(), bytes.size());
                storesReplaced.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            if (offset == lastEnd && last.bytes.size() + bytes.size() <= 65536) {
                last.bytes.insert(last.bytes.end(), bytes.begin(), bytes.end());
                storesJoined.fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }
        run.queued.push_back({buffer, offset, std::vector<std::byte>(bytes.begin(), bytes.end()), address});
        return;
    }
    // A label says the work before it is done: the queued key stores (results of that work) land
    // ahead of every store of the run.
    if (!open->keyStores.empty()) recordKeyStores(true);
    if (open->renderPass.open) endOpenRenderPass(PassBreak::Label);
    open->coveredAccess = 0;
    // Two transfers to the same bytes have no order of their own within the run.
    const auto overlapsRecorded = [&] { return std::any_of(run.recorded.begin(), run.recorded.end(), [&](const auto& store) { return std::get<0>(store) == buffer && offset < std::get<2>(store) && std::get<1>(store) < end; }); };
    if (!run.open) {
        run.timing = beginTiming(ClassKey(CommandClass::LabelRun));
        run.storedBytes = 0;
        // The run's leading barrier: every earlier write of the range (a shader's, a transfer's, a
        // color attachment's) lands before the stores of the run.
        recordBarrier(open->commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        CountBarriers(CommandClass::LabelRun);
        run.open = true;
        storeRuns.fetch_add(1, std::memory_order_relaxed);
    } else if (run.buffer == buffer && !run.bytes.empty()) {
        const VkDeviceSize pendingEnd = run.offset + run.bytes.size();
        if (offset >= run.offset && end <= pendingEnd) {
            std::memcpy(run.bytes.data() + (offset - run.offset), bytes.data(), bytes.size());
            storesReplaced.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (offset == pendingEnd && run.bytes.size() + bytes.size() <= 65536) {
            // A joined store shares the pending vkCmdUpdateBuffer, which no barrier precedes: one
            // that overlaps a store the run already recorded takes the WAW barrier below instead.
            if (!JoinWawCheck() || !overlapsRecorded()) {
                run.bytes.insert(run.bytes.end(), bytes.begin(), bytes.end());
                storesJoined.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            storeJoinsRefused.fetch_add(1, std::memory_order_relaxed);
        }
    }
    flushPendingStore();
    const bool waw = overlapsRecorded();
    if (waw) {
        recordBarrier(open->commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        CountBarriers(CommandClass::LabelRun);
        storeWawBarriers.fetch_add(1, std::memory_order_relaxed);
    }
    run.buffer = buffer;
    run.offset = offset;
    run.bytes.assign(bytes.begin(), bytes.end());
    if (!LabelRunsEnabled()) closeStoreRun();
}

void Recorder::recordBarrier(VkCommandBuffer commands, VkPipelineStageFlags sourceStage, VkPipelineStageFlags destinationStage, VkAccessFlags sourceAccess, VkAccessFlags destinationAccess) const {
    if (cmdPipelineBarrier == nullptr) {
        RecordMemoryBarrier(context, commands, sourceStage, destinationStage, sourceAccess, destinationAccess);
        return;
    }
    const VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, sourceAccess, destinationAccess};
    cmdPipelineBarrier(commands, sourceStage, destinationStage, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

void Recorder::flushPendingStore() {
    auto& run = open->run;
    if (run.bytes.empty()) return;
    function(cmdUpdateBuffer, "vkCmdUpdateBuffer")(open->commands, run.buffer, run.offset, run.bytes.size(), run.bytes.data());
    run.recorded.emplace_back(run.buffer, run.offset, run.offset + run.bytes.size());
    run.storedBytes += run.bytes.size();
    run.bytes.clear();
}

bool Recorder::closeStoreRun(bool atSubmit) {
    flushDeferredDispatch();
    auto& run = open->run;
    if (LabelRunsPerBatch()) {
        auto stores = std::move(run.queued);
        run.queued.clear();
        open->queuedDumps = 0;
        if (stores.empty()) return false;
        // A label says the work before it is done: the queued key stores (results of that work)
        // land ahead of every store of the run, and the pass a draw left open ends.
        if (!open->keyStores.empty()) recordKeyStores(true);
        const bool passEndLast = open->renderPass.open && !open->renderPass.afterPass && open->renderPass.afterEnd.empty();
        if (open->renderPass.open) endOpenRenderPass(PassBreak::Label);
        const auto commands = open->commands;
        run.timing = beginTiming(ClassKey(CommandClass::LabelRun));
        if (BarrierValidate()) {
            std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
            for (const auto& store : stores) ranges.emplace_back(store.address, store.End());
            NoteAccess(CommandClass::LabelRun, Access{{}, ranges, {}, VK_PIPELINE_STAGE_TRANSFER_BIT});
        }
        // At Submit every result of the batch reaches the host before the stores (the title's
        // pollers read results after the label); in place, later work sees the stores as well.
        std::uint32_t barriers = 2;
        if (atSubmit) {
            recordBarrier(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
        } else if (passEndLast && BarrierBatch() && Covers(PassEndBarrier, LabelLeadingBarrier)) {
            CountMerged(CommandClass::LabelRun);
            barriers = 1;
        } else {
            recordBarrier(commands, LabelLeadingBarrier.srcStage, LabelLeadingBarrier.dstStage, LabelLeadingBarrier.srcAccess, LabelLeadingBarrier.dstAccess);
        }
        std::uint64_t storedBytes = 0;
        const auto update = function(cmdUpdateBuffer, "vkCmdUpdateBuffer");
        std::vector<QueuedWrite> writes;
        writes.reserve(stores.size());
        for (const auto& store : stores) writes.push_back({store.address, store.End(), store.dumpTarget != 0});
        if (const auto order = QueuedWriteOrder(writes); !std::is_sorted(order.begin(), order.end())) {
            std::vector<Batch::StoreRun::Queued> ordered;
            std::vector<QueuedWrite> orderedWrites;
            ordered.reserve(stores.size());
            orderedWrites.reserve(writes.size());
            for (const auto index : order) {
                ordered.push_back(std::move(stores[index]));
                orderedWrites.push_back(writes[index]);
            }
            stores = std::move(ordered);
            writes = std::move(orderedWrites);
        }
        const bool dumps = std::any_of(writes.begin(), writes.end(), [](const QueuedWrite& write) { return write.computed; });
        if (dumps) recordQueuedDumps(commands, stores);
        std::size_t first = 0;
        std::uint32_t dumpIndex = 0, consumed = 0;
        for (const auto end : QueuedWriteGroups(writes)) {
            if (first != 0) {
                recordBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
                ++barriers;
                run.recorded.clear();
            }
            for (std::size_t i = first; i < end; ++i) {
                const auto& store = stores[i];
                if (store.dumpTarget != 0) continue;
                const VkDeviceSize storeEnd = store.offset + store.bytes.size();
                if (std::any_of(run.recorded.begin(), run.recorded.end(), [&](const auto& earlier) { return std::get<0>(earlier) == store.buffer && store.offset < std::get<2>(earlier) && std::get<1>(earlier) < storeEnd; })) {
                    recordBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
                    ++barriers;
                    storeWawBarriers.fetch_add(1, std::memory_order_relaxed);
                } else if (i != first) {
                    recordBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
                    ++barriers;
                }
                update(commands, store.buffer, store.offset, store.bytes.size(), store.bytes.data());
                run.recorded.emplace_back(store.buffer, store.offset, storeEnd);
                storedBytes += store.bytes.size();
            }
            const auto before = dumpIndex;
            foldQueuedDumps(commands, stores, first, end, dumpIndex, consumed);
            if (dumpIndex != before) barriers += 3;
            first = end;
        }
        if (dumps) {
            retireSegments(consumed);
            dumpFolds.fetch_add(1, std::memory_order_relaxed);
        }
        const VkPipelineStageFlags written = VK_PIPELINE_STAGE_TRANSFER_BIT | (dumps ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : 0u);
        const VkAccessFlags writtenAccess = VK_ACCESS_TRANSFER_WRITE_BIT | (dumps ? VK_ACCESS_SHADER_WRITE_BIT : 0u);
        if (atSubmit) {
            recordBarrier(commands, written, VK_PIPELINE_STAGE_HOST_BIT, writtenAccess, VK_ACCESS_HOST_READ_BIT);
            open->coveredAccess = 0;
            storeRunsAtSubmit.fetch_add(1, std::memory_order_relaxed);
        } else {
            recordBarrier(commands, written, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, writtenAccess, VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            open->coveredAccess = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            storeRunsForced.fetch_add(1, std::memory_order_relaxed);
        }
        CountBarriers(CommandClass::LabelRun, barriers);
        EndGpuTiming(run.timing, storedBytes);
        run.timing = NoTiming;
        run.recorded.clear();
        return atSubmit;
    }
    flushPendingStore();
    // The run's stores are visible to the host and to everything recorded after them.
    recordBarrier(open->commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    CountBarriers(CommandClass::LabelRun);
    EndGpuTiming(run.timing, run.storedBytes);
    run.timing = NoTiming;
    open->coveredAccess = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    run.open = false;
    run.buffer = VK_NULL_HANDLE;
    run.recorded.clear();
    return false;
}

bool Recorder::QueuedStoreOverlaps(std::uint64_t address, std::size_t bytes) const {
    if (open == nullptr || bytes == 0) return false;
    const auto end = address + bytes;
    return std::any_of(open->run.queued.begin(), open->run.queued.end(), [&](const Batch::StoreRun::Queued& store) { return address < store.End() && store.address < end; });
}

bool Recorder::AnyQueuedStore(const std::function<bool(std::uint64_t, std::uint64_t)>& overlaps) const {
    if (open == nullptr) return false;
    return std::any_of(open->run.queued.begin(), open->run.queued.end(), [&](const Batch::StoreRun::Queued& store) { return overlaps(store.address, store.End()); });
}

void Recorder::FlushStores() {
    if (open == nullptr || open->run.queued.empty()) return;
    closeStoreRun(false);
}

namespace {

constexpr std::uint32_t MaxTimedRanges = 512;
constexpr std::uint32_t MaxTimedRangesCap = 16384;
constexpr std::uint32_t TimingIndexBits = 24;
constexpr std::uint32_t TimingIndexMask = (1u << TimingIndexBits) - 1u;
constexpr std::size_t SparePoolLimit = 64;
std::atomic<std::uint32_t> timingCapacity{MaxTimedRanges};

std::uint32_t TimingTag(std::uint64_t sampleBatch) {
    return static_cast<std::uint32_t>(sampleBatch % 255u) + 1u;
}

std::uint64_t TimestampMask(std::uint32_t validBits) {
    return validBits >= 64u ? ~std::uint64_t{0} : (std::uint64_t{1} << validBits) - 1u;
}
constexpr std::size_t CommandClasses = static_cast<std::size_t>(Recorder::CommandClass::Count);
constexpr const char* CommandClassNames[CommandClasses] = {"dispatch-lead", "dispatch-trail", "indirect-args", "label-run", "fill", "fill-clear", "copy", "staging-in", "staging-out", "draw", "storage-upload", "storage-writeback", "dcc-clear", "dcc-keys", "present-blit", "shadow-publish", "template-refresh", "input-mirror", "mirror-publish", "page-gather", "page-coherence", "dispatch-hazard"};
constexpr const char* BarrierScopes[CommandClasses] = {"Graphics.Barrier.dispatch-lead", "Graphics.Barrier.dispatch-trail", "Graphics.Barrier.indirect-args", "Graphics.Barrier.label-run", "Graphics.Barrier.fill", "Graphics.Barrier.fill-clear", "Graphics.Barrier.copy", "Graphics.Barrier.staging-in", "Graphics.Barrier.staging-out", "Graphics.Barrier.draw", "Graphics.Barrier.storage-upload", "Graphics.Barrier.storage-writeback", "Graphics.Barrier.dcc-clear", "Graphics.Barrier.dcc-keys", "Graphics.Barrier.present-blit", "Graphics.Barrier.shadow-publish", "Graphics.Barrier.template-refresh", "Graphics.Barrier.input-mirror", "Graphics.Barrier.mirror-publish", "Graphics.Barrier.page-gather", "Graphics.Barrier.page-coherence", "Graphics.Barrier.dispatch-hazard"};
constexpr const char* BarrierMergedScopes[CommandClasses] = {"Graphics.BarrierMerged.dispatch-lead", "Graphics.BarrierMerged.dispatch-trail", "Graphics.BarrierMerged.indirect-args", "Graphics.BarrierMerged.label-run", "Graphics.BarrierMerged.fill", "Graphics.BarrierMerged.fill-clear", "Graphics.BarrierMerged.copy", "Graphics.BarrierMerged.staging-in", "Graphics.BarrierMerged.staging-out", "Graphics.BarrierMerged.draw", "Graphics.BarrierMerged.storage-upload", "Graphics.BarrierMerged.storage-writeback", "Graphics.BarrierMerged.dcc-clear", "Graphics.BarrierMerged.dcc-keys", "Graphics.BarrierMerged.present-blit", "Graphics.BarrierMerged.shadow-publish", "Graphics.BarrierMerged.template-refresh", "Graphics.BarrierMerged.input-mirror", "Graphics.BarrierMerged.mirror-publish", "Graphics.BarrierMerged.page-gather", "Graphics.BarrierMerged.page-coherence", "Graphics.BarrierMerged.dispatch-hazard"};
// [barriers] counters by class (relaxed: only reported) and the [gputime] totals, which the
// presenter's thread adds to without the GPU mutex (AddGpuTiming).
std::atomic<std::uint64_t> classBarriers[CommandClasses]{};
std::atomic<std::uint64_t> classMerged[CommandClasses]{};
struct BarrierSite {
    std::atomic<std::uint64_t> key{0};
    std::atomic<std::uint64_t> count{0};
};
constexpr std::size_t BarrierSiteSlots = 256;
constexpr std::size_t BarrierSiteProbes = 16;
BarrierSite barrierSites[BarrierSiteSlots];
std::atomic<std::uint64_t> barrierSitesDropped{0};
std::atomic<std::uint64_t> barrierSitePresents{0};
std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(Recorder::OverlapRefusal::Count)> overlapRefusals{};
constexpr std::array<const char*, static_cast<std::size_t>(Recorder::OverlapRefusal::Count)> OverlapRefusalNames{"capable", "split-lanes", "no-order", "disabled", "indirect", "thread-group", "workgroup-memory", "markers", "group-limit", "host-copies"};

constexpr std::uint64_t BarrierSiteAddressMask = (std::uint64_t{1} << 56u) - 1u;

void countBarrierSite(const void* site, std::size_t which, std::uint32_t count) {
    const auto key = (static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(site)) & BarrierSiteAddressMask) | (static_cast<std::uint64_t>(which + 1u) << 56u);
    const auto hash = (key >> 2u) * 0x9e3779b97f4a7c15ull;
    for (std::size_t probe = 0; probe < BarrierSiteProbes; ++probe) {
        auto& slot = barrierSites[(hash + probe) % BarrierSiteSlots];
        auto current = slot.key.load(std::memory_order_acquire);
        if (current == 0 && slot.key.compare_exchange_strong(current, key, std::memory_order_acq_rel)) current = key;
        if (current != key) continue;
        slot.count.fetch_add(count, std::memory_order_relaxed);
        return;
    }
    barrierSitesDropped.fetch_add(count, std::memory_order_relaxed);
}

constexpr std::size_t BarrierCallSite = CommandClasses;
constexpr std::size_t PassCloseSite = CommandClasses + 1u;
std::atomic<std::uint64_t> barrierCalls{0}, barrierCallsTotal{0};
std::atomic<PFN_vkGetDeviceProcAddr> realDeviceProc{nullptr};
std::atomic<PFN_vkCmdPipelineBarrier> realPipelineBarrier{nullptr};

[[gnu::noinline]] void VKAPI_CALL countedPipelineBarrier(VkCommandBuffer commands, VkPipelineStageFlags sourceStage, VkPipelineStageFlags destinationStage, VkDependencyFlags dependency, std::uint32_t memoryCount, const VkMemoryBarrier* memory, std::uint32_t bufferCount, const VkBufferMemoryBarrier* buffers, std::uint32_t imageCount, const VkImageMemoryBarrier* images) {
    barrierCalls.fetch_add(1, std::memory_order_relaxed);
    barrierCallsTotal.fetch_add(1, std::memory_order_relaxed);
    countBarrierSite(__builtin_return_address(0), BarrierCallSite, 1);
    realPipelineBarrier.load(std::memory_order_acquire)(commands, sourceStage, destinationStage, dependency, memoryCount, memory, bufferCount, buffers, imageCount, images);
}

PFN_vkVoidFunction VKAPI_CALL countingDeviceProc(VkDevice device, const char* name) {
    const auto function = realDeviceProc.load(std::memory_order_acquire)(device, name);
    if (function == nullptr || std::strcmp(name, "vkCmdPipelineBarrier") != 0) return function;
    const auto barrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(function);
    PFN_vkCmdPipelineBarrier expected = nullptr;
    if (realPipelineBarrier.compare_exchange_strong(expected, barrier, std::memory_order_acq_rel) || expected == barrier) return reinterpret_cast<PFN_vkVoidFunction>(&countedPipelineBarrier);
    return function;
}

std::string barrierSiteReport(std::uint64_t presents, std::uint64_t& total) {
    struct Entry {
        std::uint64_t key;
        std::uint64_t count;
    };
    std::vector<Entry> entries;
    total = 0;
    for (auto& slot : barrierSites) {
        const auto count = slot.count.exchange(0, std::memory_order_relaxed);
        if (count == 0) continue;
        const auto key = slot.key.load(std::memory_order_relaxed);
        if (static_cast<std::size_t>(key >> 56u) - 1u < CommandClasses) total += count;
        entries.push_back({key, count});
    }
    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) { return a.count > b.count; });
    std::string report;
    const double frames = presents != 0 ? static_cast<double>(presents) : 1.0;
    for (std::size_t i = 0; i < entries.size() && i < 40; ++i) {
        char text[128];
        const auto which = static_cast<std::size_t>(entries[i].key >> 56u) - 1u;
        const auto* site = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(entries[i].key & BarrierSiteAddressMask));
        std::snprintf(text, sizeof(text), " %s@+0x%llx %.0f", which < CommandClasses ? CommandClassNames[which] : which == BarrierCallSite ? "call" : which == PassCloseSite ? "pass-close" : "?",GuestMemory::CodeOffset(site), static_cast<double>(entries[i].count) / frames);
        report += text;
    }
    return report;
}
// The hazard tracker's counts (APS5_BARRIER_VALIDATE=1): simulated barriers by class and by
// hazard kind, leading barriers it would have skipped by class, batch-end barriers, and the
// APS5_TRACE_BARRIERS budget left.
constexpr std::size_t HazardKinds = 5;
constexpr const char* HazardNames[HazardKinds] = {"raw", "waw", "war", "image", "conservative"};
std::atomic<std::uint64_t> validateEmitted[CommandClasses]{}, validateSkipped[CommandClasses]{}, validateKinds[HazardKinds]{};
std::atomic<std::uint64_t> validateBatchEnds{0};
std::atomic<std::int64_t> traceBarriersLeft{[] {
    const char* text = std::getenv("APS5_TRACE_BARRIERS");
    return text != nullptr ? static_cast<std::int64_t>(std::strtoll(text, nullptr, 10)) : std::int64_t{0};
}()};
std::atomic<std::uint64_t> timingPresents{0};
std::atomic<std::uint64_t> presentSerial{0};
std::atomic<std::uint64_t> settledFrames{0};
std::atomic<std::uint64_t> settledFrameBusyNs{0};
std::atomic<bool> batchStampsRequested{false};
std::atomic<std::uint64_t> timingDropped{0};
struct TimingTotals { std::uint64_t count = 0; double ms = 0; std::uint64_t bytes = 0; };
AgcDriver::Mutex timingMutex;
std::map<std::uint64_t, TimingTotals> timingByKey;
double timingProgramMs = 0, timingClassMs = 0, timingUnionMs = 0, timingBatchMs = 0;
std::uint64_t timingBatches = 0;

bool DrawOrGpuProfiled() {
    static const bool profiled = std::getenv("APS5_PROFILE_DRAW") != nullptr || Recorder::GpuTimingEnabled();
    return profiled;
}

void notePassClose(const void* site) {
    if (DrawOrGpuProfiled()) countBarrierSite(site, PassCloseSite, 1);
}

std::array<std::atomic<std::uint64_t>, Recorder::PassCloseKinds> passCloseKinds{};
thread_local bool passClosePending = false;

void settlePassClose(std::size_t kind) {
    if (!DrawOrGpuProfiled() || !passClosePending) return;
    passClosePending = false;
    passCloseKinds[kind].fetch_add(1, std::memory_order_relaxed);
}

void notePassCommand() {
    if (!DrawOrGpuProfiled()) return;
    settlePassClose(Recorder::PassCloseUnclassified);
    passClosePending = true;
}

}

PFN_vkGetDeviceProcAddr Recorder::CountingDeviceProc(PFN_vkGetDeviceProcAddr real) {
    if (real == nullptr || !DrawOrGpuProfiled()) return real;
    PFN_vkGetDeviceProcAddr expected = nullptr;
    if (!realDeviceProc.compare_exchange_strong(expected, real, std::memory_order_acq_rel) && expected != real) return real;
    return &countingDeviceProc;
}

void Recorder::CountOverlapRefusal(OverlapRefusal reason) {
    if (DrawOrGpuProfiled()) overlapRefusals[static_cast<std::size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
}

std::uint64_t Recorder::PipelineBarrierCalls() {
    return barrierCallsTotal.load(std::memory_order_relaxed);
}

namespace {

void reportBarriers() {
    if (!DrawOrGpuProfiled()) return;
    static auto lastReport = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    if (now - lastReport < std::chrono::seconds(10)) return;
    lastReport = now;
    std::uint64_t total = 0, merged = 0;
    std::string line, mergedLine;
    for (std::size_t i = 0; i < CommandClasses; ++i) {
        const auto count = classBarriers[i].exchange(0, std::memory_order_relaxed);
        total += count;
        char text[64];
        std::snprintf(text, sizeof(text), " %s %llu", CommandClassNames[i], static_cast<unsigned long long>(count));
        line += text;
        const auto mergedCount = classMerged[i].exchange(0, std::memory_order_relaxed);
        if (mergedCount == 0) continue;
        merged += mergedCount;
        std::snprintf(text, sizeof(text), " %s %llu", CommandClassNames[i], static_cast<unsigned long long>(mergedCount));
        mergedLine += text;
    }
    AgcDriver::ProfilePrint_nid_no_patch("[barriers] %llu recorded (10 s) by class:%s; merged %llu:%s", static_cast<unsigned long long>(total), line.c_str(), static_cast<unsigned long long>(merged), mergedLine.c_str());
    if (Recorder::BarrierValidate()) {
        std::uint64_t emitted = 0, skipped = 0;
        std::string classes, kinds;
        for (std::size_t i = 0; i < CommandClasses; ++i) {
            const auto emittedCount = validateEmitted[i].exchange(0, std::memory_order_relaxed);
            const auto skippedCount = validateSkipped[i].exchange(0, std::memory_order_relaxed);
            emitted += emittedCount;
            skipped += skippedCount;
            if (emittedCount == 0 && skippedCount == 0) continue;
            char text[96];
            std::snprintf(text, sizeof(text), " %s %llu/%llu", CommandClassNames[i], static_cast<unsigned long long>(emittedCount), static_cast<unsigned long long>(skippedCount));
            classes += text;
        }
        for (std::size_t i = 0; i < HazardKinds; ++i) {
            char text[64];
            std::snprintf(text, sizeof(text), " %s %llu", HazardNames[i], static_cast<unsigned long long>(validateKinds[i].exchange(0, std::memory_order_relaxed)));
            kinds += text;
        }
        AgcDriver::ProfilePrint_nid_no_patch("; validate: would emit %llu (%s) + %llu batch ends, would skip %llu; emitted/skipped by class:%s", static_cast<unsigned long long>(emitted), kinds.c_str() + 1, static_cast<unsigned long long>(validateBatchEnds.exchange(0, std::memory_order_relaxed)), static_cast<unsigned long long>(skipped), classes.c_str());
    }
    AgcDriver::ProfilePrint_nid_no_patch("\n");
    {
        const auto presentsNow = presentSerial.load(std::memory_order_relaxed);
        const auto presents = presentsNow - barrierSitePresents.exchange(presentsNow, std::memory_order_relaxed);
        std::uint64_t sited = 0;
        const auto sites = barrierSiteReport(presents, sited);
        const auto dropped = barrierSitesDropped.exchange(0, std::memory_order_relaxed);
        const double frames = presents != 0 ? static_cast<double>(presents) : 1.0;
        std::string refusals;
        for (std::size_t i = 0; i < overlapRefusals.size(); ++i) {
            char text[64];
            std::snprintf(text, sizeof(text), " %s %.0f", OverlapRefusalNames[i], static_cast<double>(overlapRefusals[i].exchange(0, std::memory_order_relaxed)) / frames);
            refusals += text;
        }
        AgcDriver::ProfilePrint_nid_no_patch("[overlap] dispatches per present by run capability:%s\n", refusals.c_str());
        AgcDriver::ProfilePrint_nid_no_patch("[barrier-sites] %llu presents (10 s): %.0f vkCmdPipelineBarrier calls per present, %.0f class-counted barriers per present, %.0f in sites beyond the table; dispatch runs (cumulative): %llu joined, %llu flushed, %llu hazard barriers, %llu joined over guest overlaps the ring left unordered; by class@site, per present:%s\n", static_cast<unsigned long long>(presents), static_cast<double>(barrierCalls.exchange(0, std::memory_order_relaxed)) / frames, static_cast<double>(sited + dropped) / frames, static_cast<double>(dropped) / frames, static_cast<unsigned long long>(overlapJoined.load(std::memory_order_relaxed)), static_cast<unsigned long long>(overlapFlushed.load(std::memory_order_relaxed)), static_cast<unsigned long long>(overlapHazards.load(std::memory_order_relaxed)), static_cast<unsigned long long>(overlapRingTrusted.load(std::memory_order_relaxed)), sites.c_str());
    }
    AgcDriver::ProfilePrint_nid_no_patch("[samples] occlusion dumps (cumulative): %llu queued (%llu inside an open pass), %llu recorded at once; %llu segments closed; %llu folds of queued dumps, %llu at capacity\n", static_cast<unsigned long long>(dumpsQueued.load(std::memory_order_relaxed)), static_cast<unsigned long long>(dumpsQueuedInPass.load(std::memory_order_relaxed)), static_cast<unsigned long long>(dumpsAtOnce.load(std::memory_order_relaxed)), static_cast<unsigned long long>(segmentsClosed.load(std::memory_order_relaxed)), static_cast<unsigned long long>(dumpFolds.load(std::memory_order_relaxed)), static_cast<unsigned long long>(capacityFolds.load(std::memory_order_relaxed)));
}

}

bool Recorder::GpuTimingEnabled() {
    static const bool enabled = std::getenv("APS5_PROFILE_GPU") != nullptr;
    return enabled;
}

int Recorder::GpuTimingLevel() {
    static const int level = [] {
        const char* text = std::getenv("APS5_PROFILE_GPU");
        if (text == nullptr) return 0;
        return std::strcmp(text, "2") == 0 ? 2 : 1;
    }();
    return level;
}

bool Recorder::ExclusiveGpuTiming() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_PROFILE_GPU_EXCLUSIVE");
        return GpuTimingEnabled() && text != nullptr && text[0] != '\0' && text[0] != '0';
    }();
    return enabled;
}

void Recorder::fenceTimedRange() {
    if (!ExclusiveGpuTiming() || open == nullptr || open->renderPass.open) return;
    RecordMemoryBarrier(context, open->commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
}

const char* Recorder::TimingClassName(std::uint64_t key) {
    if (key < ClassKey(CommandClass::DispatchLeading) || key >= ClassKey(CommandClass::Count)) return nullptr;
    return CommandClassNames[key - ClassKey(CommandClass::DispatchLeading)];
}

std::optional<std::uint32_t> Recorder::timingIndex(const Batch& batch, std::uint32_t handle) {
    if (handle == NoTiming || (handle >> TimingIndexBits) != TimingTag(batch.sampleBatch)) return std::nullopt;
    const auto index = handle & TimingIndexMask;
    if (index >= batch.timedKeys.size()) return std::nullopt;
    return index;
}

bool Recorder::BatchStampsEnabled() {
    return GpuTimingEnabled() || DrawProfiled() || PerformanceTrace::Configured() || batchStampsRequested.load(std::memory_order_relaxed);
}

[[gnu::noinline]] void Recorder::CountBarriers(CommandClass which, std::uint32_t count) {
    const auto index = static_cast<std::size_t>(which);
    PerformanceTrace::Amount(BarrierScopes[index], count);
    if (!DrawOrGpuProfiled()) return;
    settlePassClose(index);
    classBarriers[index].fetch_add(count, std::memory_order_relaxed);
    countBarrierSite(__builtin_return_address(0), index, count);
}

bool Recorder::MergeBarriers() {
    static const bool merge = std::getenv("APS5_FULL_BARRIERS") == nullptr && std::getenv("APS5_NO_BARRIER_ELISION") == nullptr;
    return merge;
}

bool Recorder::BarrierBatch() {
    return MergeBarriers() && !RuntimeSwitches::Set(RuntimeSwitch::NoBarrierBatch);
}

bool Recorder::ElideCovered(CommandClass which, const BarrierMask& wanted, VkAccessFlags covered) {
    if (!BarrierBatch() || !OrderedByTrailing(covered, wanted)) return false;
    CountMerged(which);
    return true;
}

void Recorder::CountMerged(CommandClass which) {
    PerformanceTrace::Amount(BarrierMergedScopes[static_cast<std::size_t>(which)], 1);
    if (!DrawOrGpuProfiled()) return;
    settlePassClose(static_cast<std::size_t>(which));
    classMerged[static_cast<std::size_t>(which)].fetch_add(1, std::memory_order_relaxed);
}

void Recorder::ClaimPassClose(std::size_t kind) {
    Require(kind < PassCloseKinds, "unknown kind of command that ended a render pass");
    if (DrawOrGpuProfiled()) settlePassClose(kind);
}

std::array<std::uint64_t, Recorder::PassCloseKinds> Recorder::PassClosesByKind() {
    std::array<std::uint64_t, PassCloseKinds> counts{};
    for (std::size_t kind = 0; kind < PassCloseKinds; ++kind) counts[kind] = passCloseKinds[kind].load(std::memory_order_relaxed);
    return counts;
}

const char* Recorder::PassCloseKindName(std::size_t kind) {
    if (kind < CommandClasses) return CommandClassNames[kind];
    if (kind == PassCloseBindless) return "bindless-publish";
    if (kind == PassCloseUnclassified) return "unclassified";
    return "?";
}

bool Recorder::BarrierValidate() {
    static const bool validate = std::getenv("APS5_BARRIER_VALIDATE") != nullptr;
    return validate;
}

void Recorder::NoteAccess(CommandClass which, const Access& access) {
    if (!BarrierValidate()) return;
    ensureOpen();
    auto& tracker = open->tracker;
    const auto overlapsAny = [](const auto& ranges, const std::pair<std::uint64_t, std::uint64_t>& range) {
        return std::any_of(ranges.begin(), ranges.end(), [&](const auto& other) { return range.first < other.end && other.begin < range.second; });
    };
    std::size_t kind = HazardKinds;
    if (access.conservative) kind = 4;
    for (const auto& range : access.reads) {
        if (kind != HazardKinds) break;
        if (overlapsAny(tracker.writes, range)) kind = 0;
    }
    for (const auto& range : access.writes) {
        if (kind != HazardKinds) break;
        if (overlapsAny(tracker.writes, range)) kind = 1;
        else if (overlapsAny(tracker.reads, range)) kind = 2;
    }
    for (const auto& [image, written] : access.images) {
        if (kind != HazardKinds) break;
        if (std::any_of(tracker.images.begin(), tracker.images.end(), [&](const auto& seen) { return seen.image == image && (seen.written || written); })) kind = 3;
    }
    const auto index = static_cast<std::size_t>(which);
    if (kind != HazardKinds) {
        validateEmitted[index].fetch_add(1, std::memory_order_relaxed);
        validateKinds[kind].fetch_add(1, std::memory_order_relaxed);
        tracker.reads.clear();
        tracker.writes.clear();
        tracker.images.clear();
    } else {
        validateSkipped[index].fetch_add(1, std::memory_order_relaxed);
        if (traceBarriersLeft.load(std::memory_order_relaxed) > 0 && traceBarriersLeft.fetch_sub(1, std::memory_order_relaxed) > 0) {
            const auto first = [](const auto& ranges) { return ranges.empty() ? std::pair<std::uint64_t, std::uint64_t>{0, 0} : std::pair<std::uint64_t, std::uint64_t>{ranges.front().first, ranges.front().second}; };
            const auto reads = first(access.reads);
            const auto writes = first(access.writes);
            std::fprintf(stderr, "[barriers] would skip %s: reads %zu (first 0x%llx+0x%llx), writes %zu (first 0x%llx+0x%llx), images %zu; since the last barrier: %zu reads, %zu writes, %zu images\n", CommandClassNames[index], access.reads.size(), static_cast<unsigned long long>(reads.first), static_cast<unsigned long long>(reads.second - reads.first), access.writes.size(), static_cast<unsigned long long>(writes.first), static_cast<unsigned long long>(writes.second - writes.first), access.images.size(), tracker.reads.size(), tracker.writes.size(), tracker.images.size());
        }
    }
    for (const auto& [begin, end] : access.reads) tracker.reads.push_back({begin, end, access.stages});
    for (const auto& [begin, end] : access.writes) tracker.writes.push_back({begin, end, access.stages});
    for (const auto& [image, written] : access.images) tracker.images.push_back({image, written, access.stages});
}

void Recorder::CountPresent() {
    timingPresents.fetch_add(1, std::memory_order_relaxed);
    presentSerial.fetch_add(1, std::memory_order_relaxed);
    ReferenceStorage::Shared().ReleaseIdle();
}

std::uint64_t Recorder::Presents() {
    return presentSerial.load(std::memory_order_relaxed);
}

void Recorder::NoteFrameGpuBusy(double milliseconds) {
    settledFrameBusyNs.fetch_add(static_cast<std::uint64_t>(milliseconds * 1e6), std::memory_order_relaxed);
    settledFrames.fetch_add(1, std::memory_order_release);
}

namespace {
std::atomic<std::uint64_t> stagingFrames{0};
std::atomic<std::uint64_t> stagingFrameBusyNs{0};
}

bool Recorder::StagingAllFrames() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_STAGING_ALL_FRAMES");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    return enabled;
}

void Recorder::NoteStagingFrame(double milliseconds) {
    stagingFrameBusyNs.fetch_add(static_cast<std::uint64_t>(milliseconds * 1e6), std::memory_order_relaxed);
    stagingFrames.fetch_add(1, std::memory_order_release);
}

std::pair<std::uint64_t, double> Recorder::StagingFrameBusy() {
    if (StagingAllFrames()) return FrameGpuBusy();
    const auto frames = stagingFrames.load(std::memory_order_acquire);
    return {frames, static_cast<double>(stagingFrameBusyNs.load(std::memory_order_relaxed)) / 1e6};
}

std::pair<std::uint64_t, double> Recorder::FrameGpuBusy() {
    const auto frames = settledFrames.load(std::memory_order_acquire);
    return {frames, static_cast<double>(settledFrameBusyNs.load(std::memory_order_relaxed)) / 1e6};
}

void Recorder::RequestBatchStamps() {
    batchStampsRequested.store(true, std::memory_order_relaxed);
}

void Recorder::AddGpuTiming(CommandClass which, double nanoseconds, std::uint64_t bytes) {
    std::lock_guard lock(timingMutex);
    auto& totals = timingByKey[ClassKey(which)];
    ++totals.count;
    totals.ms += nanoseconds / 1e6;
    totals.bytes += bytes;
    timingClassMs += nanoseconds / 1e6;
}

std::uint32_t Recorder::BeginGpuTiming(std::uint64_t key) {
    if (!GpuTimingEnabled()) return NoTiming;
    ensureOpen();
    if (open->queries == VK_NULL_HANDLE && open->renderPass.open) return NoTiming;
    return beginTiming(key);
}

std::string Recorder::TimingKeyLabel(std::uint64_t key) {
    char text[32];
    if (DrawStageTimingEnabled() && (key & (DrawTimingFlag | DrawStageTimingFlag)) == (DrawTimingFlag | DrawStageTimingFlag)) {
        std::snprintf(text, sizeof(text), "drawset 0x%llx", static_cast<unsigned long long>(key & ~(DrawTimingFlag | DrawStageTimingFlag)));
        return text;
    }
    if ((key & DrawTimingFlag) == 0 && (key & LeanTimingFlag) != 0) {
        std::snprintf(text, sizeof(text), "0x%llx-lean", static_cast<unsigned long long>(key & ~LeanTimingFlag));
        return text;
    }
    std::snprintf(text, sizeof(text), (key & DrawTimingFlag) != 0 ? "draw 0x%llx" : "0x%llx", static_cast<unsigned long long>(key & ~DrawTimingFlag));
    return text;
}

bool Recorder::DrawStageTimingEnabled() {
    static const bool enabled = std::getenv("APS5_PROFILE_GPU_DRAW_STAGES") != nullptr;
    return enabled;
}

std::uint64_t Recorder::DrawStageTimingKey(std::span<const std::pair<std::uint32_t, std::uint64_t>> stages) {
    static auto* keys = new DrawStageTimingKeys;
    const auto [key, inserted] = keys->Intern(stages);
    if (inserted) {
        char text[96];
        std::snprintf(text, sizeof(text), "[drawstages] drawset 0x%llx", static_cast<unsigned long long>(key));
        std::string line = text;
        for (const auto& [stage, variant] : stages) {
            std::snprintf(text, sizeof(text), " %u:0x%llx", stage, static_cast<unsigned long long>(variant));
            line += text;
        }
        line += '\n';
        AgcDriver::ProfilePrint_nid_no_patch("%s", line.c_str());
    }
    return key | DrawTimingFlag | DrawStageTimingFlag;
}

std::uint32_t Recorder::BeginInPassGpuTiming(std::uint64_t key) {
    if (!GpuTimingEnabled() || open == nullptr || open->queries == VK_NULL_HANDLE) return NoTiming;
    return beginTiming(key);
}

std::uint32_t Recorder::beginTiming(std::uint64_t key) {
    const bool full = GpuTimingEnabled();
    if (!full && !(key == BatchTimingKey && BatchStampsEnabled())) return NoTiming;
    if (context.timestampValidBits == 0) return NoTiming;
    const auto commands = open->commands;
    if (full && open->timingRequests != std::numeric_limits<std::uint32_t>::max()) ++open->timingRequests;
    if (open->queries == VK_NULL_HANDLE) {
        const std::uint32_t wanted = full ? std::clamp(std::bit_ceil(std::max(MaxTimedRanges, std::min(timingHighWater, MaxTimedRangesCap) * 2u)), MaxTimedRanges, MaxTimedRangesCap) : 1u;
        const auto found = std::find_if(sparePools.rbegin(), sparePools.rend(), [&](const std::pair<VkQueryPool, std::uint32_t>& pool) { return full ? pool.second >= wanted : pool.second == wanted; });
        if (found != sparePools.rend()) {
            open->queries = found->first;
            open->queryCapacity = found->second;
            sparePools.erase(std::next(found).base());
        } else {
            VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            info.queryType = VK_QUERY_TYPE_TIMESTAMP;
            info.queryCount = wanted * 2u;
            if (context.Function<PFN_vkCreateQueryPool>("vkCreateQueryPool")(context.device, &info, nullptr, &open->queries) != VK_SUCCESS) {
                open->queries = VK_NULL_HANDLE;
                return NoTiming;
            }
            open->queryCapacity = wanted;
        }
        if (full) timingCapacity.store(open->queryCapacity, std::memory_order_relaxed);
        function(cmdResetQueryPool, "vkCmdResetQueryPool")(commands, open->queries, 0, open->queryCapacity * 2u);
    }
    if (open->timedKeys.size() >= open->queryCapacity) {
        timingDropped.fetch_add(1, std::memory_order_relaxed);
        return NoTiming;
    }
    const auto index = static_cast<std::uint32_t>(open->timedKeys.size());
    open->timedKeys.push_back(key);
    open->timedBytes.push_back(0);
    open->timedQueues.push_back(GuestMemory::GpuLockThreadTag());
    open->timedTags.push_back(0);
    if (full && key != BatchTimingKey) fenceTimedRange();
    // Both stamps wait for everything before them to complete, so the range is the timed work alone
    // (a top-of-pipe stamp is not held back by the barrier that precedes the work).
    context.Function<PFN_vkCmdWriteTimestamp>("vkCmdWriteTimestamp")(commands, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, open->queries, index * 2);
    return (TimingTag(open->sampleBatch) << TimingIndexBits) | index;
}

void Recorder::EndGpuTiming(std::uint32_t index, std::uint64_t bytes) {
    if (index == NoTiming || open == nullptr || open->queries == VK_NULL_HANDLE) return;
    const auto range = timingIndex(*open, index);
    if (!range) return;
    open->timedBytes[*range] += bytes;
    context.Function<PFN_vkCmdWriteTimestamp>("vkCmdWriteTimestamp")(open->commands, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, open->queries, *range * 2 + 1);
    if (open->timedKeys[*range] != BatchTimingKey) fenceTimedRange();
}

void Recorder::TagGpuTiming(std::uint32_t index, std::uint64_t tag) {
    if (open == nullptr) return;
    if (const auto range = timingIndex(*open, index)) open->timedTags[*range] = tag;
}

bool Recorder::RecordDispatchArguments(VkCommandBuffer commands, VkDeviceAddress source, VkDeviceAddress arguments, const std::array<std::uint32_t, 3>* threadGroup) {
    constexpr std::uint32_t PushBytes = 48;
    if (dispatchArgumentState == 0) {
        dispatchArgumentState = -1;
        VkShaderModule module = VK_NULL_HANDLE;
        try {
            const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, PushBytes};
            VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            layoutInfo.pushConstantRangeCount = 1;
            layoutInfo.pPushConstantRanges = &push;
            Check(context.Function<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout")(context.device, &layoutInfo, nullptr, &dispatchArgumentLayout), "vkCreatePipelineLayout dispatch arguments");
            module = CreateShaderModule(context, DISPATCH_ARGUMENTS_SPV, sizeof(DISPATCH_ARGUMENTS_SPV), "vkCreateShaderModule dispatch arguments");
            VkComputePipelineCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            pipelineInfo.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            pipelineInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            pipelineInfo.stage.module = module;
            pipelineInfo.stage.pName = "main";
            pipelineInfo.layout = dispatchArgumentLayout;
            Check(context.Function<PFN_vkCreateComputePipelines>("vkCreateComputePipelines")(context.device, context.pipelineCache, 1, &pipelineInfo, nullptr, &dispatchArgumentPipeline), "vkCreateComputePipelines dispatch arguments");
            context.Function<PFN_vkDestroyShaderModule>("vkDestroyShaderModule")(context.device, module, nullptr);
            dispatchArgumentState = 1;
        } catch (const std::exception& error) {
            if (module != VK_NULL_HANDLE) context.Function<PFN_vkDestroyShaderModule>("vkDestroyShaderModule")(context.device, module, nullptr);
            std::fprintf(stderr, "[gpu] indirect dispatches read their group counts unchecked: %s\n", error.what());
        }
    }
    if (dispatchArgumentState < 0) return false;
    recordBarrier(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    context.BindComputePipeline(commands, dispatchArgumentPipeline);
    const auto* limit = context.limits.maxComputeWorkGroupCount;
    struct {
        VkDeviceAddress source;
        VkDeviceAddress arguments;
        std::array<std::uint32_t, 4> limits;
        std::array<std::uint32_t, 4> group;
    } parameters{source, arguments, {limit[0], limit[1], limit[2], threadGroup != nullptr ? 1u : 0u}, {1u, 1u, 1u, 0u}};
    if (threadGroup != nullptr) std::copy(threadGroup->begin(), threadGroup->end(), parameters.group.begin());
    static_assert(sizeof(parameters) == PushBytes);
    function(cmdPushConstants, "vkCmdPushConstants")(commands, dispatchArgumentLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, PushBytes, &parameters);
    function(cmdDispatch, "vkCmdDispatch")(commands, 1, 1, 1);
    const VkPipelineStageFlags readers = VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | (threadGroup != nullptr ? VK_PIPELINE_STAGE_TRANSFER_BIT : 0u);
    const VkAccessFlags reads = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | (threadGroup != nullptr ? VK_ACCESS_TRANSFER_READ_BIT : 0u);
    recordBarrier(commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, readers, VK_ACCESS_SHADER_WRITE_BIT, reads);
    CountBarriers(CommandClass::DispatchLeading, 2);
    return true;
}

void Recorder::RecordStorePageGather(VkCommandBuffer commands, const StorePageGather& gather) {
    namespace Abi = ShaderRecompiler::BdaAbi;
    struct Parameters {
        VkDeviceAddress fault;
        VkDeviceAddress pages;
        VkDeviceAddress targets;
        std::uint64_t base;
        std::uint32_t count;
        std::uint32_t slots;
        std::uint32_t writtenCountWord;
        std::uint32_t writtenSlotsWord;
        std::uint32_t writtenListWord;
        std::uint32_t overflowWord;
    };
    static_assert(sizeof(Parameters) == 56);
    if (storePageGatherPipeline == VK_NULL_HANDLE) {
        VkShaderModule module = VK_NULL_HANDLE;
        try {
            const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Parameters)};
            VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            layoutInfo.pushConstantRangeCount = 1;
            layoutInfo.pPushConstantRanges = &push;
            if (storePageGatherLayout == VK_NULL_HANDLE) Check(context.Function<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout")(context.device, &layoutInfo, nullptr, &storePageGatherLayout), "vkCreatePipelineLayout store page gather");
            module = CreateShaderModule(context, STORE_PAGE_GATHER_SPV, sizeof(STORE_PAGE_GATHER_SPV), "vkCreateShaderModule store page gather");
            VkComputePipelineCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            pipelineInfo.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            pipelineInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            pipelineInfo.stage.module = module;
            pipelineInfo.stage.pName = "main";
            pipelineInfo.layout = storePageGatherLayout;
            Check(context.Function<PFN_vkCreateComputePipelines>("vkCreateComputePipelines")(context.device, context.pipelineCache, 1, &pipelineInfo, nullptr, &storePageGatherPipeline), "vkCreateComputePipelines store page gather");
            context.Function<PFN_vkDestroyShaderModule>("vkDestroyShaderModule")(context.device, module, nullptr);
        } catch (...) {
            if (module != VK_NULL_HANDLE) context.Function<PFN_vkDestroyShaderModule>("vkDestroyShaderModule")(context.device, module, nullptr);
            throw;
        }
    }
    const auto timing = commands == (open != nullptr ? open->commands : VK_NULL_HANDLE) ? BeginGpuTiming(CommandClass::StorePageGather) : NoTiming;
    recordBarrier(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    context.BindComputePipeline(commands, storePageGatherPipeline);
    const Parameters parameters{gather.fault, gather.pages, gather.targets, gather.base, gather.count, gather.slots, Abi::WrittenCountWord, Abi::WrittenSlotsWord, Abi::WrittenListWord, Abi::StorePageOverflowWord};
    function(cmdPushConstants, "vkCmdPushConstants")(commands, storePageGatherLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(parameters), &parameters);
    function(cmdDispatch, "vkCmdDispatch")(commands, 64, 1, 1);
    recordBarrier(commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    CountBarriers(CommandClass::StagingOut, 2);
    EndGpuTiming(timing);
}

std::unique_ptr<Buffer> Recorder::TakeStorePagePool(std::size_t bytes) {
    std::lock_guard lock(storePagePoolsMutex);
    const auto found = std::find_if(storePagePools.begin(), storePagePools.end(), [&](const auto& pool) { return pool->Bytes().size() == bytes; });
    if (found == storePagePools.end()) return nullptr;
    auto pool = std::move(*found);
    storePagePools.erase(found);
    return pool;
}

void Recorder::KeepStorePagePool(std::unique_ptr<Buffer> pool) {
    std::lock_guard lock(storePagePoolsMutex);
    if (storePagePools.size() < 4) storePagePools.push_back(std::move(pool));
}

void Recorder::CountSamples() {
    GuestMemory::AssertGpuLockHeld("Recorder::CountSamples");
    gpuSampleCounter();
    countingSamples = true;
    if (segmentMode() || open == nullptr || open->samples != VK_NULL_HANDLE) return;
    if (open->renderPass.open) endOpenRenderPass(PassBreak::Samples);
    beginSamples(*open);
}

std::uint64_t Recorder::SamplesTotal() {
    if (sampleCounterState <= 0) return samplesPassed.load(std::memory_order_acquire);
    if (segmentMode() && !Idle()) Sync();
    std::uint64_t total = 0;
    std::memcpy(&total, sampleCounter->Bytes().data(), sizeof(total));
    for (const auto& segment : pendingSamples) {
        std::uint64_t samples = 0;
        Check(context.Function<PFN_vkGetQueryPoolResults>("vkGetQueryPoolResults")(context.device, segment.handle, segment.slot, 1, sizeof(samples), &samples, sizeof(samples), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "vkGetQueryPoolResults occlusion");
        total += samples;
    }
    pendingSamples.clear();
    std::memcpy(sampleCounter->Bytes().data(), &total, sizeof(total));
    return total;
}

void Recorder::NoteSampledDraw(VkCommandBuffer commands) {
    if (open == nullptr || skipDrawSamples) return;
    if (segmentMode()) {
        if (countingSamples && commands == open->commands && !open->segmentActive) beginSegment(*open);
        return;
    }
    if (open->sampleActive) open->samplesDrawn = true;
}

void Recorder::NoteDrawTraceToken(std::uint64_t token) noexcept {
    if (token == 0 || open == nullptr) return;
    try {
        auto inserted = open->drawTraceTokenSet.insert(token);
        if (!inserted.second) return;
        try {
            open->drawTraceTokens.push_back(token);
        } catch (...) {
            open->drawTraceTokenSet.erase(inserted.first);
            throw;
        }
    } catch (...) {
        AgcDriver::CaptureTrace::Log("draw-token-note-failed token=%llu", static_cast<unsigned long long>(token));
    }
}

void Recorder::NoteFaultToken(AgcDriver::FaultToken token) noexcept {
    if (token == 0 || open == nullptr) return;
    if (open->firstToken == 0) open->firstToken = token;
    open->lastToken = token;
}

bool Recorder::gpuSampleCounter() {
    if (sampleCounterState != 0) return sampleCounterState > 0;
    sampleCounterState = -1;
    if (!context.bufferDeviceAddress) return false;
    VkShaderModule module = VK_NULL_HANDLE;
    try {
        sampleCounter = std::make_unique<Buffer>(context, DumpListOffset + 16 * DumpFoldCapacity, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
        std::memset(sampleCounter->Bytes().data(), 0, sampleCounter->Bytes().size());
        const auto initial = samplesPassed.load(std::memory_order_acquire);
        std::memcpy(sampleCounter->Bytes().data(), &initial, sizeof(initial));
        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, SampleCounterPushBytes};
        VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layoutInfo.pushConstantRangeCount = 1;
        layoutInfo.pPushConstantRanges = &push;
        Check(context.Function<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout")(context.device, &layoutInfo, nullptr, &sampleLayout), "vkCreatePipelineLayout sample counter");
        module = CreateShaderModule(context, SAMPLE_COUNTER_SPV, sizeof(SAMPLE_COUNTER_SPV), "vkCreateShaderModule sample counter");
        VkComputePipelineCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pipelineInfo.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        pipelineInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipelineInfo.stage.module = module;
        pipelineInfo.stage.pName = "main";
        pipelineInfo.layout = sampleLayout;
        {
            auto pipelineCacheLock = context.LockPipelineCacheForUse();
            Check(context.Function<PFN_vkCreateComputePipelines>("vkCreateComputePipelines")(context.device, context.pipelineCache, 1, &pipelineInfo, nullptr, &samplePipeline), "vkCreateComputePipelines sample counter");
        }
        context.Function<PFN_vkDestroyShaderModule>("vkDestroyShaderModule")(context.device, module, nullptr);
        module = VK_NULL_HANDLE;
        const VkPushConstantRange dumpPush{VK_SHADER_STAGE_COMPUTE_BIT, 0, SampleDumpPushBytes};
        layoutInfo.pPushConstantRanges = &dumpPush;
        Check(context.Function<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout")(context.device, &layoutInfo, nullptr, &dumpLayout), "vkCreatePipelineLayout sample dumps");
        module = CreateShaderModule(context, SAMPLE_DUMPS_SPV, sizeof(SAMPLE_DUMPS_SPV), "vkCreateShaderModule sample dumps");
        pipelineInfo.stage.module = module;
        pipelineInfo.layout = dumpLayout;
        {
            auto pipelineCacheLock = context.LockPipelineCacheForUse();
            Check(context.Function<PFN_vkCreateComputePipelines>("vkCreateComputePipelines")(context.device, context.pipelineCache, 1, &pipelineInfo, nullptr, &dumpPipeline), "vkCreateComputePipelines sample dumps");
        }
        context.Function<PFN_vkDestroyShaderModule>("vkDestroyShaderModule")(context.device, module, nullptr);
        module = VK_NULL_HANDLE;
    } catch (const std::exception& error) {
        if (module != VK_NULL_HANDLE) context.Function<PFN_vkDestroyShaderModule>("vkDestroyShaderModule")(context.device, module, nullptr);
        if (samplePipeline != VK_NULL_HANDLE) context.Function<PFN_vkDestroyPipeline>("vkDestroyPipeline")(context.device, samplePipeline, nullptr);
        if (dumpLayout != VK_NULL_HANDLE) context.Function<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout")(context.device, dumpLayout, nullptr);
        if (sampleLayout != VK_NULL_HANDLE) context.Function<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout")(context.device, sampleLayout, nullptr);
        samplePipeline = VK_NULL_HANDLE;
        dumpLayout = VK_NULL_HANDLE;
        sampleLayout = VK_NULL_HANDLE;
        sampleCounter.reset();
        std::fprintf(stderr, "[gpu] occlusion counter dumps drain the device: %s\n", error.what());
        return false;
    }
    sampleCounterState = 1;
    return true;
}

std::uint64_t Recorder::Batch::StoreRun::Queued::End() const {
    return address + (dumpTarget != 0 ? SampleDumpBytes : bytes.size());
}

std::vector<std::size_t> Recorder::QueuedWriteOrder(std::span<const QueuedWrite> writes) {
    std::vector<std::size_t> order(writes.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::vector<bool> coveredLater(writes.size()), overLater(writes.size());
    std::map<std::uint64_t, std::uint64_t> later;
    for (auto i = writes.size(); i-- > 0;) {
        const auto& write = writes[i];
        if (!write.computed) {
            const auto after = later.upper_bound(write.begin);
            coveredLater[i] = after != later.begin() && std::prev(after)->second >= write.end;
            const auto last = later.lower_bound(write.end);
            overLater[i] = last != later.begin() && std::prev(last)->second > write.begin;
            continue;
        }
        auto begin = write.begin, end = write.end;
        auto at = later.lower_bound(begin);
        if (at != later.begin() && std::prev(at)->second >= begin) --at;
        while (at != later.end() && at->first <= end) {
            begin = std::min(begin, at->first);
            end = std::max(end, at->second);
            at = later.erase(at);
        }
        later.emplace(begin, end);
    }
    std::vector<std::size_t> before, dumps, after;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> earlier, delayed;
    for (std::size_t i = 0; i < writes.size(); ++i) {
        const auto& write = writes[i];
        const auto over = [&](const std::vector<std::pair<std::uint64_t, std::uint64_t>>& ranges) {
            return std::any_of(ranges.begin(), ranges.end(), [&](const auto& range) { return write.begin < range.second && range.first < write.end; });
        };
        if (write.computed) {
            dumps.push_back(i);
            earlier.emplace_back(write.begin, write.end);
        } else if (dumps.empty()) {
            before.push_back(i);
        } else if (overLater[i]) {
            if (over(delayed) || (!coveredLater[i] && over(earlier))) return order;
            before.push_back(i);
        } else {
            after.push_back(i);
            delayed.emplace_back(write.begin, write.end);
        }
    }
    order = std::move(before);
    order.insert(order.end(), dumps.begin(), dumps.end());
    order.insert(order.end(), after.begin(), after.end());
    return order;
}

std::vector<std::size_t> Recorder::QueuedWriteGroups(std::span<const QueuedWrite> writes) {
    std::vector<std::size_t> ends;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> computed;
    for (std::size_t i = 0; i < writes.size(); ++i) {
        const auto& write = writes[i];
        if (!write.computed && !computed.empty()) {
            ends.push_back(i);
            computed.clear();
        }
        if (write.computed) computed.emplace_back(write.begin, write.end);
    }
    if (!writes.empty()) ends.push_back(writes.size());
    return ends;
}

bool Recorder::segmentMode() const {
    return sampleCounterState > 0;
}

bool Recorder::QueuesSampleDumps() const {
    return segmentMode() && LabelRunsPerBatch();
}

Recorder::SampleDumpStatistics Recorder::SampleDumpCounts() {
    return SampleDumpStatistics{dumpsQueued.load(std::memory_order_relaxed), dumpsQueuedInPass.load(std::memory_order_relaxed), dumpsAtOnce.load(std::memory_order_relaxed), segmentsClosed.load(std::memory_order_relaxed), dumpFolds.load(std::memory_order_relaxed), capacityFolds.load(std::memory_order_relaxed)};
}

bool Recorder::segmentSlotReady(const Batch& batch) const {
    return batch.segmentActive || (batch.segments != VK_NULL_HANDLE && batch.segmentNext < SegmentSlots);
}

void Recorder::PrepareSampleSlot() {
    GuestMemory::AssertGpuLockHeld("Recorder::PrepareSampleSlot");
    if (!countingSamples || !segmentMode()) return;
    ensureOpen();
    flushDeferredDispatch();
    Require(!open->renderPass.open, "a sample slot is prepared inside a render pass");
    if (!segmentSlotReady(*open)) takeSegmentPool(*open);
}

void Recorder::EndPassSamples() {
    if (open != nullptr && open->segmentActive) endSegment(*open);
}

void Recorder::RecordUncounted(const std::function<void(CommandState&)>& record) {
    Commands();
    if (open->segmentActive) endSegment(*open);
    const bool counted = open->sampleActive;
    if (counted) {
        open->endedSamples.reserve(open->endedSamples.size() + 1);
        endSamples(*open);
        open->endedSamples.push_back(open->samples);
        open->samples = VK_NULL_HANDLE;
    }
    record(open->graphicsState);
    if (counted) beginSamples(*open);
}

void Recorder::takeSegmentPool(Batch& batch) {
    auto cache = std::static_pointer_cast<SamplePoolCache>(segmentPools);
    if (cache == nullptr) {
        cache = std::make_shared<SamplePoolCache>();
        cache->device = context.device;
        cache->destroy = context.Function<PFN_vkDestroyQueryPool>("vkDestroyQueryPool");
        segmentPools = cache;
    }
    if (batch.segmentPool != nullptr) batch.kept.push_back(std::move(batch.segmentPool));
    batch.segmentPool.reset();
    batch.segments = cache->take();
    if (batch.segments == VK_NULL_HANDLE) {
        VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        info.queryType = VK_QUERY_TYPE_OCCLUSION;
        info.queryCount = SegmentSlots;
        Check(context.Function<PFN_vkCreateQueryPool>("vkCreateQueryPool")(context.device, &info, nullptr, &batch.segments), "vkCreateQueryPool occlusion segments");
    }
    try {
        batch.segmentPool = std::make_shared<SamplePool>(cache, batch.segments);
    } catch (...) {
        cache->put(batch.segments);
        batch.segments = VK_NULL_HANDLE;
        throw;
    }
    batch.segmentNext = 0;
    function(cmdResetQueryPool, "vkCmdResetQueryPool")(batch.commands, batch.segments, 0, SegmentSlots);
}

void Recorder::beginSegment(Batch& batch) {
    Require(batch.segments != VK_NULL_HANDLE && batch.segmentNext < SegmentSlots, "an occlusion segment begins without a reset query slot");
    batch.segmentSlot = batch.segmentNext++;
    function(cmdBeginQuery, "vkCmdBeginQuery")(batch.commands, batch.segments, batch.segmentSlot, context.occlusionQueryPrecise ? VK_QUERY_CONTROL_PRECISE_BIT : 0u);
    batch.segmentActive = true;
}

void Recorder::endSegment(Batch& batch) {
    function(cmdEndQuery, "vkCmdEndQuery")(batch.commands, batch.segments, batch.segmentSlot);
    batch.segmentActive = false;
    reserveSampleRestore(batch);
    pendingSamples.push_back({batch.segmentPool, batch.segments, batch.segmentSlot, batch.sampleBatch});
    segmentsClosed.fetch_add(1, std::memory_order_relaxed);
}

void Recorder::copySegments(VkCommandBuffer commands, std::uint32_t count) {
    Require(count <= pendingSamples.size() && count <= SegmentFoldCapacity, "occlusion segments exceed the fold capacity");
    const auto copy = function(cmdCopyQueryPoolResults, "vkCmdCopyQueryPoolResults");
    for (std::uint32_t i = 0; i < count;) {
        const auto& first = pendingSamples[i];
        std::uint32_t run = 1;
        while (i + run < count && pendingSamples[i + run].handle == first.handle && pendingSamples[i + run].slot == first.slot + run) ++run;
        copy(commands, first.handle, first.slot, run, sampleCounter->Handle(), 16 + 8 * static_cast<VkDeviceSize>(i), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        i += run;
    }
}

void Recorder::reserveSampleRestore(const Batch& batch) {
    const auto needed = pendingSamples.size() + batch.foldedSamples.size() + 1;
    if (needed > pendingSamples.capacity()) pendingSamples.reserve(std::max(needed, 2 * pendingSamples.capacity()));
}

void Recorder::retireSegments(std::uint32_t count) {
    open->foldedSamples.insert(open->foldedSamples.end(), std::make_move_iterator(pendingSamples.begin()), std::make_move_iterator(pendingSamples.begin() + count));
    pendingSamples.erase(pendingSamples.begin(), pendingSamples.begin() + count);
}

void Recorder::recordQueuedDumps(VkCommandBuffer commands, std::span<const Batch::StoreRun::Queued> writes) {
    std::uint32_t segments = 0;
    std::vector<std::uint32_t> list;
    for (const auto& write : writes) {
        if (write.dumpTarget == 0) continue;
        segments = write.dumpSegments;
        list.insert(list.end(), {static_cast<std::uint32_t>(write.dumpTarget), static_cast<std::uint32_t>(write.dumpTarget >> 32u), write.dumpSegments, write.dumpBlocks});
    }
    Require(list.size() <= 4u * DumpFoldCapacity, "queued occlusion dumps exceed the fold capacity");
    copySegments(commands, segments);
    function(cmdUpdateBuffer, "vkCmdUpdateBuffer")(commands, sampleCounter->Handle(), DumpListOffset, list.size() * sizeof(std::uint32_t), list.data());
}

void Recorder::dispatchDumps(VkCommandBuffer commands, std::uint32_t firstDump, std::uint32_t dumps, std::uint32_t firstSegment, std::uint32_t lastSegment) {
    recordBarrier(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    context.BindComputePipeline(commands, dumpPipeline);
    struct {
        VkDeviceAddress counter;
        VkDeviceAddress list;
        std::uint32_t firstDump;
        std::uint32_t dumps;
        std::uint32_t firstSegment;
        std::uint32_t lastSegment;
        std::uint32_t phase;
    } parameters{sampleCounter->DeviceAddress(), sampleCounter->DeviceAddress() + DumpListOffset, firstDump, dumps, firstSegment, lastSegment, 0u};
    static_assert(sizeof(parameters) == SampleDumpPushBytes);
    const auto push = function(cmdPushConstants, "vkCmdPushConstants");
    const auto dispatch = function(cmdDispatch, "vkCmdDispatch");
    push(commands, dumpLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, SampleDumpPushBytes, &parameters);
    dispatch(commands, 1, 1, 1);
    if (dumps == 0) return;
    const auto publish = [&](std::uint32_t phase) {
        recordBarrier(commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
        parameters.phase = phase;
        push(commands, dumpLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, SampleDumpPushBytes, &parameters);
        dispatch(commands, 1, 1, 1);
    };
    publish(1u);
    publish(2u);
}

void Recorder::foldQueuedDumps(VkCommandBuffer commands, std::span<const Batch::StoreRun::Queued> writes, std::size_t first, std::size_t end, std::uint32_t& dumpIndex, std::uint32_t& consumed) {
    std::uint32_t count = 0, segments = consumed;
    for (std::size_t i = first; i < end; ++i) {
        if (writes[i].dumpTarget == 0) continue;
        ++count;
        segments = writes[i].dumpSegments;
    }
    if (count == 0) return;
    dispatchDumps(commands, dumpIndex, count, consumed, segments);
    dumpIndex += count;
    consumed = segments;
}

void Recorder::foldSegments() {
    const auto commands = open->commands;
    const auto count = static_cast<std::uint32_t>(std::min<std::size_t>(pendingSamples.size(), SegmentFoldCapacity));
    recordBarrier(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    copySegments(commands, count);
    dispatchDumps(commands, 0, 0, 0, count);
    recordBarrier(commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
    CountBarriers(CommandClass::Copy, 3);
    retireSegments(count);
    capacityFolds.fetch_add(1, std::memory_order_relaxed);
}

void Recorder::endSamples(Batch& batch) {
    if (!batch.sampleActive) return;
    function(cmdEndQuery, "vkCmdEndQuery")(batch.commands, batch.samples, 0);
    batch.sampleActive = false;
    if (sampleCounterState > 0 && batch.samplesDrawn) {
        reserveSampleRestore(batch);
        pendingSamples.push_back({batch.samplePool, batch.samples, 0, batch.sampleBatch});
    }
    batch.samplesDrawn = false;
}

void Recorder::foldSamples(Batch& batch, VkDeviceAddress target, std::uint32_t blocks) {
    const auto commands = batch.commands;
    const auto copy = function(cmdCopyQueryPoolResults, "vkCmdCopyQueryPoolResults");
    const auto push = function(cmdPushConstants, "vkCmdPushConstants");
    const auto dispatch = function(cmdDispatch, "vkCmdDispatch");
    const auto bindCompute = context.ComputeBinding();
    std::size_t done = 0;
    do {
        const auto count = static_cast<std::uint32_t>(std::min<std::size_t>(SampleFoldCapacity, pendingSamples.size() - done));
        if (done != 0) recordBarrier(commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        for (std::uint32_t i = 0; i < count; ++i) {
            const auto& segment = pendingSamples[done + i];
            copy(commands, segment.handle, segment.slot, 1, sampleCounter->Handle(), 16 + 8 * i, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            if (segment.pool != nullptr) batch.kept.push_back(segment.pool);
        }
        done += count;
        const bool last = done == pendingSamples.size();
        recordBarrier(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        bindCompute(commands, samplePipeline);
        struct {
            VkDeviceAddress counter;
            VkDeviceAddress target;
            std::uint32_t count;
            std::uint32_t store;
            std::uint32_t blocks;
        } parameters{sampleCounter->DeviceAddress(), target, count, last && target != 0 ? 1u : 0u, blocks};
        static_assert(offsetof(decltype(parameters), blocks) + sizeof(parameters.blocks) == SampleCounterPushBytes);
        push(commands, sampleLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, SampleCounterPushBytes, &parameters);
        dispatch(commands, 1, 1, 1);
        if (parameters.store == 1u) {
            const auto publish = [&](std::uint32_t store) {
                recordBarrier(commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
                parameters.store = store;
                push(commands, sampleLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, SampleCounterPushBytes, &parameters);
                dispatch(commands, 1, 1, 1);
            };
            publish(3u);
            publish(2u);
        }
    } while (done < pendingSamples.size());
    recordBarrier(commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_HOST_READ_BIT);
    CountBarriers(CommandClass::Copy, target != 0 ? 4u : 2u);
    batch.foldedSamples.insert(batch.foldedSamples.end(), std::make_move_iterator(pendingSamples.begin()), std::make_move_iterator(pendingSamples.end()));
    pendingSamples.clear();
}

bool Recorder::DumpSamples(VkDeviceAddress target, std::uint64_t address, std::uint32_t blocks) {
    GuestMemory::AssertGpuLockHeld("Recorder::DumpSamples");
    if (target == 0 || !gpuSampleCounter()) return false;
    countingSamples = true;
    flushDeferredDispatch();
    if (segmentMode()) {
        ensureOpen();
        if (address != 0 && LabelRunsPerBatch() && pendingSamples.size() < SegmentFoldCapacity && open->queuedDumps < DumpFoldCapacity) {
            if (open->segmentActive) endSegment(*open);
            if (open->renderPass.open) dumpsQueuedInPass.fetch_add(1, std::memory_order_relaxed);
            if (open->run.queued.empty()) storeRuns.fetch_add(1, std::memory_order_relaxed);
            auto& queued = open->run.queued.emplace_back();
            queued.address = address;
            queued.dumpTarget = target;
            queued.dumpSegments = static_cast<std::uint32_t>(pendingSamples.size());
            queued.dumpBlocks = blocks;
            ++open->queuedDumps;
            dumpsQueued.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        FlushStores();
        Commands();
        foldSamples(*open, target, blocks);
        dumpsAtOnce.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    Commands();
    endSamples(*open);
    foldSamples(*open, target, blocks);
    if (open->samplePool != nullptr) open->kept.push_back(std::move(open->samplePool));
    open->samplePool.reset();
    open->samples = VK_NULL_HANDLE;
    beginSamples(*open);
    return true;
}

namespace {
std::atomic<std::uint64_t> prologueUses{0};
std::atomic<std::uint64_t> prologueRefusals{0};
std::atomic<std::uint64_t> writerSplits{0};
std::atomic<std::uint64_t> passSlotSplits{0};
std::atomic<std::uint64_t> passSlotUses{0};
constexpr std::size_t ArgumentRangeLimit = 64;

bool rangesOverlap(std::span<const std::pair<std::uint64_t, std::uint64_t>> ranges, std::uint64_t begin, std::uint64_t end) {
    return std::any_of(ranges.begin(), ranges.end(), [&](const auto& range) { return range.first < end && begin < range.second; });
}
}

std::uint64_t Recorder::PrologueUses() {
    return prologueUses.load(std::memory_order_relaxed);
}

std::uint64_t Recorder::PrologueRefusals() {
    return prologueRefusals.load(std::memory_order_relaxed);
}

std::uint64_t Recorder::WriterSplits() {
    return writerSplits.load(std::memory_order_relaxed);
}

std::uint64_t Recorder::PassSlotSplits() {
    return passSlotSplits.load(std::memory_order_relaxed);
}

std::uint64_t Recorder::PassSlotUses() {
    return passSlotUses.load(std::memory_order_relaxed);
}

void Recorder::splitBeforePass() {
    if (countingSamples || open->segmentActive || open->run.open || HasQueuedStores() || HasQueuedKeyStores()) return;
    const auto next = beginExtraCommands("vkAllocateCommandBuffers recorder pass slot split");
    const auto ended = function(endCommandBuffer, "vkEndCommandBuffer")(open->commands);
    if (ended != VK_SUCCESS) {
        context.Function<PFN_vkFreeCommandBuffers>("vkFreeCommandBuffers")(context.device, context.pool, 1, &next);
        Check(ended, "vkEndCommandBuffer recorder pass slot split");
    }
    open->writerSplits.push_back({open->commands, VK_NULL_HANDLE, open->writes.size(), open->reachLists.size()});
    open->commands = next;
    static const bool suppress = std::getenv("APS5_NO_STATE_SUPPRESSION") == nullptr;
    open->graphicsState.Begin(next, suppress);
    open->passSlot = open->writerSplits.size() - 1u;
    passSlotSplits.fetch_add(1, std::memory_order_relaxed);
}

VkCommandBuffer Recorder::PassSlotCommands() {
    if (open == nullptr || !open->renderPass.open || open->passSlot >= open->writerSplits.size()) return VK_NULL_HANDLE;
    auto& slot = open->writerSplits[open->passSlot].slot;
    if (slot == VK_NULL_HANDLE) slot = beginExtraCommands("vkAllocateCommandBuffers recorder pass slot");
    passSlotUses.fetch_add(1, std::memory_order_relaxed);
    return slot;
}

bool Recorder::PassAllows(const PassAccess& access) {
    if (open == nullptr || !open->renderPass.open || open->passHazards.Check(access, true) != PassHazard::None) return false;
    open->passHazards.Add(access);
    return true;
}

VkCommandBuffer Recorder::beginExtraCommands(const char* what) {
    VkCommandBuffer commands = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo allocation{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    allocation.commandPool = context.pool;
    allocation.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocation.commandBufferCount = 1;
    Check(context.Function<PFN_vkAllocateCommandBuffers>("vkAllocateCommandBuffers")(context.device, &allocation, &commands), what);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    const auto result = function(beginCommandBuffer, "vkBeginCommandBuffer")(commands, &begin);
    if (result != VK_SUCCESS) {
        context.Function<PFN_vkFreeCommandBuffers>("vkFreeCommandBuffers")(context.device, context.pool, 1, &commands);
        Check(result, what);
    }
    return commands;
}

VkCommandBuffer Recorder::PrologueCommands(std::span<const std::pair<std::uint64_t, std::uint64_t>> reads) {
    ensureOpen();
    for (const auto& range : reads) {
        if (range.first >= range.second || rangesOverlap(argumentRanges, range.first, range.second)) continue;
        if (argumentRanges.size() == ArgumentRangeLimit) argumentRanges.erase(argumentRanges.begin());
        argumentRanges.push_back(range);
    }
    const std::size_t writesFrom = open->writerSplits.empty() ? 0u : open->writerSplits.back().writes;
    const std::size_t reachesFrom = open->writerSplits.empty() ? 0u : open->writerSplits.back().reaches;
    const auto writtenSince = [&](std::uint64_t begin, std::uint64_t end) {
        for (std::size_t index = writesFrom; index < open->writes.size(); ++index) {
            if (open->writes[index].first < end && begin < open->writes[index].second) return true;
        }
        for (std::size_t index = reachesFrom; index < open->reachLists.size(); ++index) {
            if (ReachesInto(*open->reachLists[index].ranges, begin, end)) return true;
        }
        return false;
    };
    if (std::any_of(reads.begin(), reads.end(), [&](const auto& range) { return range.first < range.second && writtenSince(range.first, range.second); })) {
        prologueRefusals.fetch_add(1, std::memory_order_relaxed);
        return VK_NULL_HANDLE;
    }
    auto& slot = open->writerSplits.empty() ? open->prologue : open->writerSplits.back().slot;
    if (slot == VK_NULL_HANDLE) slot = beginExtraCommands("vkAllocateCommandBuffers recorder prologue");
    prologueUses.fetch_add(1, std::memory_order_relaxed);
    return slot;
}

void Recorder::SplitAfterWriter() {
    if (!KeepRenderPass() || open == nullptr || argumentRanges.empty() || open->renderPass.open || countingSamples || open->segmentActive || open->run.open || HasQueuedStores() || HasQueuedKeyStores()) return;
    const std::size_t writesFrom = open->writerSplits.empty() ? 0u : open->writerSplits.back().writes;
    bool wanted = false;
    for (std::size_t index = writesFrom; index < open->writes.size() && !wanted; ++index) wanted = rangesOverlap(argumentRanges, open->writes[index].first, open->writes[index].second);
    if (!wanted) return;
    const auto next = beginExtraCommands("vkAllocateCommandBuffers recorder writer split");
    const auto ended = function(endCommandBuffer, "vkEndCommandBuffer")(open->commands);
    if (ended != VK_SUCCESS) {
        context.Function<PFN_vkFreeCommandBuffers>("vkFreeCommandBuffers")(context.device, context.pool, 1, &next);
        Check(ended, "vkEndCommandBuffer recorder writer split");
    }
    open->writerSplits.push_back({open->commands, VK_NULL_HANDLE, open->writes.size(), open->reachLists.size()});
    open->commands = next;
    static const bool suppress = std::getenv("APS5_NO_STATE_SUPPRESSION") == nullptr;
    open->graphicsState.Begin(next, suppress);
    writerSplits.fetch_add(1, std::memory_order_relaxed);
}

bool Recorder::RecordMeshArguments(VkCommandBuffer commands, VkDeviceAddress record, VkDeviceAddress arguments, std::span<const std::uint32_t, 8> rules) {
    constexpr std::uint32_t PushBytes = 48;
    if (meshArgumentState == 0) {
        meshArgumentState = -1;
        VkShaderModule module = VK_NULL_HANDLE;
        try {
            const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, PushBytes};
            VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            layoutInfo.pushConstantRangeCount = 1;
            layoutInfo.pPushConstantRanges = &push;
            Check(context.Function<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout")(context.device, &layoutInfo, nullptr, &meshArgumentLayout), "vkCreatePipelineLayout mesh arguments");
            module = CreateShaderModule(context, MESH_ARGUMENTS_SPV, sizeof(MESH_ARGUMENTS_SPV), "vkCreateShaderModule mesh arguments");
            VkComputePipelineCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            pipelineInfo.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            pipelineInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            pipelineInfo.stage.module = module;
            pipelineInfo.stage.pName = "main";
            pipelineInfo.layout = meshArgumentLayout;
            {
                auto pipelineCacheLock = context.LockPipelineCacheForUse();
                Check(context.Function<PFN_vkCreateComputePipelines>("vkCreateComputePipelines")(context.device, context.pipelineCache, 1, &pipelineInfo, nullptr, &meshArgumentPipeline), "vkCreateComputePipelines mesh arguments");
            }
            context.Function<PFN_vkDestroyShaderModule>("vkDestroyShaderModule")(context.device, module, nullptr);
            meshArgumentState = 1;
        } catch (const std::exception& error) {
            if (module != VK_NULL_HANDLE) context.Function<PFN_vkDestroyShaderModule>("vkDestroyShaderModule")(context.device, module, nullptr);
            std::fprintf(stderr, "[gpu] mesh indirect draws read their records on the CPU: %s\n", error.what());
        }
    }
    if (meshArgumentState < 0) return false;
    recordBarrier(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    context.BindComputePipeline(commands, meshArgumentPipeline);
    struct {
        VkDeviceAddress record;
        VkDeviceAddress arguments;
        std::array<std::uint32_t, 8> rules;
    } parameters{record, arguments, {rules[0], rules[1], rules[2], rules[3], rules[4], rules[5], rules[6], rules[7]}};
    static_assert(sizeof(parameters) == PushBytes);
    function(cmdPushConstants, "vkCmdPushConstants")(commands, meshArgumentLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, PushBytes, &parameters);
    function(cmdDispatch, "vkCmdDispatch")(commands, 1, 1, 1);
    recordBarrier(commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT);
    CountBarriers(CommandClass::Draw, 2);
    return true;
}

bool Recorder::RecordChangedCopy(VkCommandBuffer commands, VkDeviceAddress result, VkDeviceAddress snapshot, VkDeviceAddress target, std::uint32_t dwords, VkDeviceAddress counter, bool updateSnapshot, bool blind) {
    constexpr std::uint32_t PushBytes = 40;
    constexpr std::uint32_t GroupSize = 64;
    if (changedCopyState == 0) {
        changedCopyState = -1;
        VkShaderModule module = VK_NULL_HANDLE;
        try {
            const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, PushBytes};
            VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            layoutInfo.pushConstantRangeCount = 1;
            layoutInfo.pPushConstantRanges = &push;
            Check(context.Function<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout")(context.device, &layoutInfo, nullptr, &changedCopyLayout), "vkCreatePipelineLayout changed copy");
            module = CreateShaderModule(context, STAGING_COPY_BACK_SPV, sizeof(STAGING_COPY_BACK_SPV), "vkCreateShaderModule changed copy");
            VkComputePipelineCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            pipelineInfo.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            pipelineInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            pipelineInfo.stage.module = module;
            pipelineInfo.stage.pName = "main";
            pipelineInfo.layout = changedCopyLayout;
            Check(context.Function<PFN_vkCreateComputePipelines>("vkCreateComputePipelines")(context.device, context.pipelineCache, 1, &pipelineInfo, nullptr, &changedCopyPipeline), "vkCreateComputePipelines changed copy");
            context.Function<PFN_vkDestroyShaderModule>("vkDestroyShaderModule")(context.device, module, nullptr);
            changedCopyState = 1;
        } catch (const std::exception& error) {
            if (module != VK_NULL_HANDLE) context.Function<PFN_vkDestroyShaderModule>("vkDestroyShaderModule")(context.device, module, nullptr);
            std::fprintf(stderr, "[gpu] staged write-backs copy their whole ranges: %s\n", error.what());
        }
    }
    if (changedCopyState < 0) return false;
    static const bool alwaysCopy = std::getenv("APS5_CHANGED_COPY_ALWAYS") != nullptr;
    context.BindComputePipeline(commands, changedCopyPipeline);
    const auto dispatchLimit = static_cast<std::uint32_t>(std::min<std::uint64_t>(std::uint64_t{context.limits.maxComputeWorkGroupCount[0]} * GroupSize, std::numeric_limits<std::uint32_t>::max() - GroupSize));
    const auto perDispatch = dispatchLimit >= GroupSize ? dispatchLimit - dispatchLimit % GroupSize : dispatchLimit;
    for (std::uint32_t done = 0; done < dwords;) {
        const auto count = std::min(dwords - done, perDispatch);
        struct {
            VkDeviceAddress result;
            VkDeviceAddress snapshot;
            VkDeviceAddress target;
            VkDeviceAddress counter;
            std::uint32_t count;
            std::uint32_t always;
        } parameters{result + VkDeviceAddress{done} * 4u, snapshot + VkDeviceAddress{done} * 4u, target + VkDeviceAddress{done} * 4u, counter, count, (alwaysCopy ? 1u : 0u) | (updateSnapshot ? 2u : 0u) | (blind && !alwaysCopy ? 4u : 0u)};
        static_assert(sizeof(parameters) == PushBytes);
        function(cmdPushConstants, "vkCmdPushConstants")(commands, changedCopyLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, PushBytes, &parameters);
        function(cmdDispatch, "vkCmdDispatch")(commands, (count + GroupSize - 1) / GroupSize, 1, 1);
        done += count;
    }
    return true;
}

bool Recorder::RecordBoundChangedCopy(VkCommandBuffer commands, BoundWords result, BoundWords snapshot, BoundWords target, std::uint32_t dwords, VkBuffer counter, bool updateSnapshot, bool blind) {
    constexpr std::uint32_t GroupSize = 64;
    struct Parameters {
        std::uint32_t resultBase;
        std::uint32_t snapshotBase;
        std::uint32_t targetBase;
        std::uint32_t count;
        std::uint32_t always;
        std::uint32_t counting;
    };
    if (!context.pushDescriptors) return false;
    if (boundChangedCopyState == 0) {
        boundChangedCopyState = -1;
        VkShaderModule module = VK_NULL_HANDLE;
        try {
            cmdPushChangedCopySet = context.Function<PFN_vkCmdPushDescriptorSetKHR>("vkCmdPushDescriptorSetKHR");
            std::array<VkDescriptorSetLayoutBinding, 4> bindings{};
            for (std::uint32_t binding = 0; binding < bindings.size(); ++binding) bindings[binding] = {binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            VkDescriptorSetLayoutCreateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            setInfo.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
            setInfo.bindingCount = static_cast<std::uint32_t>(bindings.size());
            setInfo.pBindings = bindings.data();
            Check(context.Function<PFN_vkCreateDescriptorSetLayout>("vkCreateDescriptorSetLayout")(context.device, &setInfo, nullptr, &boundChangedCopySetLayout), "vkCreateDescriptorSetLayout bound changed copy");
            const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Parameters)};
            VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            layoutInfo.setLayoutCount = 1;
            layoutInfo.pSetLayouts = &boundChangedCopySetLayout;
            layoutInfo.pushConstantRangeCount = 1;
            layoutInfo.pPushConstantRanges = &push;
            Check(context.Function<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout")(context.device, &layoutInfo, nullptr, &boundChangedCopyLayout), "vkCreatePipelineLayout bound changed copy");
            VkShaderModuleCreateInfo moduleInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            moduleInfo.codeSize = sizeof(STAGING_COPY_BACK_BOUND_SPV);
            moduleInfo.pCode = STAGING_COPY_BACK_BOUND_SPV;
            Check(context.Function<PFN_vkCreateShaderModule>("vkCreateShaderModule")(context.device, &moduleInfo, nullptr, &module), "vkCreateShaderModule bound changed copy");
            VkComputePipelineCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            pipelineInfo.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            pipelineInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            pipelineInfo.stage.module = module;
            pipelineInfo.stage.pName = "main";
            pipelineInfo.layout = boundChangedCopyLayout;
            Check(context.Function<PFN_vkCreateComputePipelines>("vkCreateComputePipelines")(context.device, context.pipelineCache, 1, &pipelineInfo, nullptr, &boundChangedCopyPipeline), "vkCreateComputePipelines bound changed copy");
            context.Function<PFN_vkDestroyShaderModule>("vkDestroyShaderModule")(context.device, module, nullptr);
            boundChangedCopyState = 1;
        } catch (const std::exception& error) {
            if (module != VK_NULL_HANDLE) context.Function<PFN_vkDestroyShaderModule>("vkDestroyShaderModule")(context.device, module, nullptr);
            std::fprintf(stderr, "[gpu] staged write-backs do not bind their buffers: %s\n", error.what());
        }
    }
    if (boundChangedCopyState < 0) return false;
    const auto alignment = std::max<VkDeviceSize>(context.limits.minStorageBufferOffsetAlignment, sizeof(std::uint32_t));
    if (context.limits.maxStorageBufferRange <= alignment) return false;
    static const bool alwaysCopy = std::getenv("APS5_CHANGED_COPY_ALWAYS") != nullptr;
    const auto dispatchLimit = static_cast<std::uint32_t>(std::min<std::uint64_t>({std::uint64_t{context.limits.maxComputeWorkGroupCount[0]} * GroupSize, (context.limits.maxStorageBufferRange - alignment) / sizeof(std::uint32_t), std::numeric_limits<std::uint32_t>::max() - GroupSize}));
    const auto perDispatch = dispatchLimit >= GroupSize ? dispatchLimit - dispatchLimit % GroupSize : dispatchLimit;
    context.BindComputePipeline(commands, boundChangedCopyPipeline);
    for (std::uint32_t done = 0; done < dwords;) {
        const auto count = std::min(dwords - done, perDispatch);
        const auto span = VkDeviceSize{count} * sizeof(std::uint32_t);
        std::array<VkDescriptorBufferInfo, 4> infos{};
        std::array<std::uint32_t, 3> bases{};
        const std::array<BoundWords, 3> words{result, snapshot, target};
        for (std::size_t index = 0; index < words.size(); ++index) {
            const auto offset = words[index].offset + VkDeviceSize{done} * sizeof(std::uint32_t);
            const auto bound = offset / alignment * alignment;
            infos[index] = {words[index].buffer, bound, offset - bound + span};
            bases[index] = static_cast<std::uint32_t>((offset - bound) / sizeof(std::uint32_t));
        }
        infos[3] = counter != VK_NULL_HANDLE ? VkDescriptorBufferInfo{counter, 0, sizeof(std::uint32_t)} : infos[0];
        std::array<VkWriteDescriptorSet, 4> writes{};
        for (std::uint32_t binding = 0; binding < writes.size(); ++binding) {
            writes[binding] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            writes[binding].dstBinding = binding;
            writes[binding].descriptorCount = 1;
            writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[binding].pBufferInfo = &infos[binding];
        }
        cmdPushChangedCopySet(commands, VK_PIPELINE_BIND_POINT_COMPUTE, boundChangedCopyLayout, 0, static_cast<std::uint32_t>(writes.size()), writes.data());
        const Parameters parameters{bases[0], bases[1], bases[2], count, (alwaysCopy ? 1u : 0u) | (updateSnapshot ? 2u : 0u) | (blind && !alwaysCopy ? 4u : 0u), counter != VK_NULL_HANDLE ? 1u : 0u};
        function(cmdPushConstants, "vkCmdPushConstants")(commands, boundChangedCopyLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(parameters), &parameters);
        function(cmdDispatch, "vkCmdDispatch")(commands, (count + GroupSize - 1) / GroupSize, 1, 1);
        done += count;
    }
    return true;
}

void Recorder::beginSamples(Batch& batch) {
    auto cache = std::static_pointer_cast<SamplePoolCache>(samplePools);
    if (sampleCounterState > 0 && cache == nullptr) {
        cache = std::make_shared<SamplePoolCache>();
        cache->device = context.device;
        cache->destroy = context.Function<PFN_vkDestroyQueryPool>("vkDestroyQueryPool");
        samplePools = cache;
    }
    batch.samples = sampleCounterState > 0 ? cache->take() : VK_NULL_HANDLE;
    if (batch.samples == VK_NULL_HANDLE) {
        VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        info.queryType = VK_QUERY_TYPE_OCCLUSION;
        info.queryCount = 1;
        Check(context.Function<PFN_vkCreateQueryPool>("vkCreateQueryPool")(context.device, &info, nullptr, &batch.samples), "vkCreateQueryPool occlusion");
    }
    if (sampleCounterState > 0) {
        try {
            batch.samplePool = std::make_shared<SamplePool>(cache, batch.samples);
        } catch (...) {
            cache->put(batch.samples);
            batch.samples = VK_NULL_HANDLE;
            throw;
        }
    }
    function(cmdResetQueryPool, "vkCmdResetQueryPool")(batch.commands, batch.samples, 0, 1);
    function(cmdBeginQuery, "vkCmdBeginQuery")(batch.commands, batch.samples, 0, context.occlusionQueryPrecise ? VK_QUERY_CONTROL_PRECISE_BIT : 0u);
    batch.sampleActive = true;
    batch.samplesDrawn = false;
}

void Recorder::readSamples(Batch& batch) {
    if (sampleCounterState > 0) return;
    if (batch.samples == VK_NULL_HANDLE || !batch.submitted) return;
    std::uint64_t total = 0;
    for (const auto pool : batch.endedSamples) {
        std::uint64_t samples = 0;
        Check(context.Function<PFN_vkGetQueryPoolResults>("vkGetQueryPoolResults")(context.device, pool, 0, 1, sizeof(samples), &samples, sizeof(samples), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "vkGetQueryPoolResults occlusion");
        total += samples;
    }
    std::uint64_t samples = 0;
    Check(context.Function<PFN_vkGetQueryPoolResults>("vkGetQueryPoolResults")(context.device, batch.samples, 0, 1, sizeof(samples), &samples, sizeof(samples), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "vkGetQueryPoolResults occlusion");
    samplesPassed.fetch_add(total + samples, std::memory_order_acq_rel);
}

void Recorder::readGpuTiming(Batch& batch) {
    if (batch.queries == VK_NULL_HANDLE || batch.timedKeys.empty()) return;
    std::vector<std::uint64_t> stamps(batch.timedKeys.size() * 2);
    const auto result = context.Function<PFN_vkGetQueryPoolResults>("vkGetQueryPoolResults")(context.device, batch.queries, 0, static_cast<std::uint32_t>(stamps.size()), stamps.size() * sizeof(std::uint64_t), stamps.data(), sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT);
    if (result != VK_SUCCESS) {
        if (GpuTimingEnabled()) GpuProfile::NoteUnreadBatch();
        return;
    }
    const auto period = context.limits.timestampPeriod;
    const auto mask = TimestampMask(context.timestampValidBits);
    for (auto& stamp : stamps) stamp &= mask;
    const auto batchIndex = timingIndex(batch, batch.batchTiming);
    if (!GpuTimingEnabled()) {
        if (batchIndex == 0u && stamps[1] >= stamps[0]) {
            batch.gpuStartNs = static_cast<double>(stamps[0]) * period;
            batch.gpuEndNs = static_cast<double>(stamps[1]) * period;
            PerformanceTrace::GpuRange("batch", batch.gpuStartNs, batch.gpuEndNs, batch.traceId);
        }
        return;
    }
    static auto lastReport = std::chrono::steady_clock::now();
    // The union of the timed ranges (class ranges nest program ranges: a copy's transfer inside
    // its class range) against the batch span gives what no range covers.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> intervals;
    intervals.reserve(batch.timedKeys.size());
    std::vector<GpuProfile::Range> ranges;
    ranges.reserve(batch.timedKeys.size());
    GpuProfile::Batch profiled;
    profiled.serial = batch.serial;
    profiled.queue = batch.queue;
    profiled.period = period;
    std::unique_lock lock(timingMutex);
    for (std::size_t i = 0; i < batch.timedKeys.size(); ++i) {
        const auto ticks = (stamps[i * 2 + 1] - stamps[i * 2]) & mask;
        const auto ns = static_cast<double>(ticks) * period;
        if (batchIndex && i == *batchIndex) {
            profiled.spanned = true;
            profiled.beginTicks = stamps[i * 2];
            profiled.spanTicks = ticks;
            // The whole batch: apart from the per-program totals it contains.
            batch.gpuStartNs = static_cast<double>(stamps[i * 2]) * period;
            batch.gpuEndNs = static_cast<double>(stamps[i * 2 + 1]) * period;
            PerformanceTrace::GpuRange("batch", batch.gpuStartNs, batch.gpuEndNs, batch.traceId);
            timingBatchMs += ns / 1e6;
            AgcDriver::PerformanceCounters::AddGpuNanoseconds(static_cast<std::uint64_t>(ns));
            continue;
        }
        const auto key = batch.timedKeys[i];
        if (key >= ClassKey(CommandClass::DispatchLeading) && key < ClassKey(CommandClass::Count)) PerformanceTrace::GpuRange(CommandClassNames[key - ClassKey(CommandClass::DispatchLeading)], static_cast<double>(stamps[i * 2]) * period, static_cast<double>(stamps[i * 2 + 1]) * period, batch.traceId);
        auto& totals = timingByKey[key];
        ++totals.count;
        totals.ms += ns / 1e6;
        totals.bytes += batch.timedBytes[i];
        (key >= ClassKey(CommandClass::DispatchLeading) && key < ClassKey(CommandClass::Count) ? timingClassMs : timingProgramMs) += ns / 1e6;
        if (auto& lean = LeanShaderVariant::Global(); lean.Enabled() && (key & DrawTimingFlag) == 0 && !(key >= ClassKey(CommandClass::DispatchLeading) && key < ClassKey(CommandClass::Count)) && lean.Selected(key & ~LeanTimingFlag)) lean.AddTiming(key & ~LeanTimingFlag, (key & LeanTimingFlag) != 0, ns / 1e6);
        intervals.emplace_back(stamps[i * 2], stamps[i * 2] + ticks);
        ranges.push_back(GpuProfile::Range{key, batch.timedTags[i], batch.timedQueues[i], batch.timedBytes[i], stamps[i * 2], ticks});
    }
    std::sort(intervals.begin(), intervals.end());
    std::uint64_t coveredTicks = 0, unionEnd = 0;
    for (const auto& [begin, end] : intervals) {
        const auto from = std::max(begin, unionEnd);
        if (end > from) coveredTicks += end - from;
        unionEnd = std::max(unionEnd, end);
    }
    timingUnionMs += static_cast<double>(coveredTicks) * period / 1e6;
    ++timingBatches;
    profiled.coveredTicks = coveredTicks;
    GpuProfile::AddBatch(profiled, ranges);
    const auto now = std::chrono::steady_clock::now();
    if (now - lastReport < std::chrono::seconds(10)) return;
    lastReport = now;
    const auto presents = timingPresents.exchange(0, std::memory_order_relaxed);
    const double perPresent = presents != 0 ? 1.0 / static_cast<double>(presents) : 0.0;
    std::vector<std::pair<std::uint64_t, TimingTotals>> hot;
    std::string classes;
    for (const auto& [key, totals] : timingByKey) {
        if (key >= ClassKey(CommandClass::DispatchLeading) && key < ClassKey(CommandClass::Count)) {
            char text[160];
            std::snprintf(text, sizeof(text), " %s x%llu %.1fms %.1fMiB (per present x%.1f %.2fms %.2fMiB)", CommandClassNames[key - ClassKey(CommandClass::DispatchLeading)], static_cast<unsigned long long>(totals.count), totals.ms, totals.bytes / 1048576.0, static_cast<double>(totals.count) * perPresent, totals.ms * perPresent, totals.bytes / 1048576.0 * perPresent);
            classes += text;
        } else {
            hot.emplace_back(key, totals);
        }
    }
    std::sort(hot.begin(), hot.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
    // The first field stays the program sum: the measure scripts match on it.
    AgcDriver::ProfilePrint_nid_no_patch("[gputime] %.0f ms of GPU time in %llu batches over 10 s (batch %.0f ms first to last command; classes %.0f ms, all ranges %.0f ms, untimed %.0f ms outside every range; %llu presents; %llu ranges dropped at the %u cap); by program:", timingProgramMs, static_cast<unsigned long long>(timingBatches), timingBatchMs, timingClassMs, timingUnionMs, timingBatchMs - timingUnionMs, static_cast<unsigned long long>(presents), static_cast<unsigned long long>(timingDropped.exchange(0, std::memory_order_relaxed)), timingCapacity.load(std::memory_order_relaxed));
    for (std::size_t i = 0; i < hot.size() && i < 12; ++i) AgcDriver::ProfilePrint_nid_no_patch(" %s x%llu %.0fms", Recorder::TimingKeyLabel(hot[i].first).c_str(), static_cast<unsigned long long>(hot[i].second.count), hot[i].second.ms);
    AgcDriver::ProfilePrint_nid_no_patch("; by class:%s\n", classes.c_str());
    if (const auto& lean = LeanShaderVariant::Global(); lean.Enabled()) AgcDriver::ProfilePrint_nid_no_patch("%s", lean.Report().c_str());
    timingByKey.clear();
    timingProgramMs = timingClassMs = timingUnionMs = timingBatchMs = 0;
    timingBatches = 0;
    lock.unlock();
    GpuProfile::Report();
    reportBarriers();
}

bool Recorder::FlipReadCheck() {
    static const bool enabled = std::getenv("APS5_FLIP_READ_CHECK") != nullptr;
    return enabled;
}

std::vector<Recorder::Completed> Recorder::CompletedBatches(std::uint64_t afterSerial, std::uint64_t throughSerial, std::size_t& missing, std::size_t window) const {
    std::vector<Completed> found;
    missing = 0;
    if (throughSerial <= afterSerial) return found;
    std::lock_guard lock(completedMutex);
    for (auto serial = afterSerial + 1; serial <= throughSerial; ++serial) {
        const auto& entry = completed[serial % completed.size()];
        bool dropped = entry.serial != serial;
        for (auto later = serial + window; !dropped && later < serial + completed.size(); later += window) dropped = completed[later % completed.size()].serial == later;
        if (dropped) ++missing;
        else found.push_back(entry);
    }
    return found;
}

std::uint64_t Recorder::NewestSubmitted(std::chrono::steady_clock::time_point* submittedAt) const {
    std::lock_guard lock(completedMutex);
    if (submittedAt != nullptr) *submittedAt = newestSubmittedAt;
    return newestSubmitted;
}

std::size_t Recorder::UnsignaledBatches() const {
    return static_cast<std::size_t>(std::count_if(inFlight.begin(), inFlight.end(), [&](const auto& batch) { return !signaled(*batch); }));
}

std::shared_ptr<DeviceBuffer> Recorder::UploadScratchBuffer(UploadScratch kind, std::size_t bytes) {
    Require(kind < UploadScratch::Count && bytes != 0, "invalid texture upload scratch request");
    ensureOpen();
    auto& scratch = open->uploadScratch[static_cast<std::size_t>(kind)];
    if (scratch == nullptr || scratch->Size() < bytes) {
        const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | (kind == UploadScratch::Tiled ? VK_BUFFER_USAGE_TRANSFER_DST_BIT : VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        scratch = std::make_shared<DeviceBuffer>(context, bytes, usage);
        Keep(scratch, bytes);
    }
    return scratch;
}

void Recorder::ReserveRetention(std::size_t additional) {
    ensureOpen();
    if (additional > open->kept.max_size() - open->kept.size()) throw std::length_error("recorded owner count exceeds the batch capacity");
    prepareRetention(additional);
    const auto needed = open->kept.size() + additional;
    if (needed <= open->kept.capacity()) return;
    const auto grown = open->kept.capacity() <= open->kept.max_size() / 2 ? open->kept.capacity() * 2 : open->kept.max_size();
    open->kept.reserve(std::max(needed, grown));
}

void Recorder::prepareRetention(std::size_t additional) {
    if (additional > retention.max_size() / 2 - retentionCount) throw std::length_error("recorded owner lookup exceeds the batch capacity");
    const auto needed = (retentionCount + additional) * 2;
    if (needed <= retention.size()) return;
    auto capacity = std::max<std::size_t>(64, retention.size());
    while (capacity < needed) {
        if (capacity > retention.max_size() / 2) throw std::length_error("recorded owner lookup exceeds the batch capacity");
        capacity *= 2;
    }
    std::vector<RetentionSlot> grown(capacity);
    const auto mask = grown.size() - 1;
    for (const auto& slot : retention) {
        if (slot.epoch != retentionEpoch) continue;
        auto index = retentionHash(slot.object) & mask;
        while (grown[index].epoch == retentionEpoch) index = (index + 1) & mask;
        grown[index] = slot;
    }
    retention.swap(grown);
}

void Recorder::Keep(std::shared_ptr<void> object, std::size_t bytes) {
    ensureOpen();
    open->kept.push_back(std::move(object));
    open->keptBytes += bytes;
}

bool Recorder::KeepWithOutstanding(const std::shared_ptr<void>& object) noexcept {
    try {
        if (open != nullptr) open->kept.push_back(object);
        if (!inFlight.empty()) inFlight.back()->kept.push_back(object);
        return true;
    } catch (...) {
        return false;
    }
}

void Recorder::KeepThroughHold(std::shared_ptr<void> object) {
    GuestMemory::AssertGpuLockHeld("Recorder::KeepThroughHold");
    if (const auto hold = GuestMemory::GpuHoldSerial(); hold != holdKeptSerial) {
        holdKept.clear();
        holdKeptSerial = hold;
    }
    Keep(object);
    holdKept.push_back(std::move(object));
}

void Recorder::dropStaleHoldKept() {
    if (!holdKept.empty() && holdKeptSerial != GuestMemory::GpuHoldSerial() && GuestMemory::GpuMutex().HeldByThisThread()) holdKept.clear();
}

void Recorder::KeepBytes(const void* owner, std::size_t bytes) {
    if (owner == nullptr || bytes == 0) return;
    ensureOpen();
    if (open->keptOwners.emplace(owner, bytes).second) open->keptBytes += bytes;
}

namespace {

bool KeptBytesPerBatch() {
    static const bool perBatch = std::getenv("APS5_KEPT_BYTES_PER_BATCH") != nullptr;
    return perBatch;
}

bool UnlockedKeptBytesSettle() {
    static const bool unlocked = std::getenv("APS5_LOCKED_KEPT_BYTES_WAIT") == nullptr;
    return unlocked;
}

bool EarlyKeptBytesSettle() {
    static const bool early = [] {
        const char* value = std::getenv("APS5_EARLY_KEPT_BYTES_SETTLE");
        return value != nullptr && *value != '\0' && std::string_view(value) != "0";
    }();
    return early;
}

struct KeptBytesCounters {
    std::uint64_t checks = 0;
    std::uint64_t boundWaits = 0;
    std::uint64_t boundBatches = 0;
    double boundWaitMs = 0;
    std::uint64_t settles = 0;
    std::uint64_t settleTries = 0;
    double settleWaitMs = 0;
    std::uint64_t submitWaits = 0;
    double submitWaitMs = 0;
    std::uint64_t earlySettles = 0;
    double earlySettleWaitMs = 0;
    std::uint64_t overPerBatchOnly = 0;
    std::size_t maxShared = 0;
    std::size_t maxPerBatch = 0;
    std::chrono::steady_clock::time_point lastReport = std::chrono::steady_clock::now();
};

KeptBytesCounters& keptBytesCounters() {
    static KeptBytesCounters counters;
    return counters;
}

void ReportKeptBytes(KeptBytesCounters& counters) {
    const auto now = std::chrono::steady_clock::now();
    if (now - counters.lastReport < std::chrono::seconds(10)) return;
    constexpr double MiB = 1024.0 * 1024.0;
    AgcDriver::ProfilePrint_nid_no_patch("[kept-bytes] (10 s): bound waits under the GPU mutex %llu / %.0f ms (%llu batches finished); settled without the mutex %llu / %.0f ms (%llu tries, APS5_LOCKED_KEPT_BYTES_WAIT); in flight max %.0f MiB counted once per owner, %.0f MiB counted per batch; %llu bound checks over twice the budget only by the per-batch count (APS5_KEPT_BYTES_PER_BATCH); %llu bound waits / %.0f ms came right after the bound submitted the open batch; %llu settles / %.0f ms counted the open batch (APS5_EARLY_KEPT_BYTES_SETTLE)\n", static_cast<unsigned long long>(counters.boundWaits), counters.boundWaitMs, static_cast<unsigned long long>(counters.boundBatches), static_cast<unsigned long long>(counters.settles), counters.settleWaitMs, static_cast<unsigned long long>(counters.settleTries), static_cast<double>(counters.maxShared) / MiB, static_cast<double>(counters.maxPerBatch) / MiB, static_cast<unsigned long long>(counters.overPerBatchOnly), static_cast<unsigned long long>(counters.submitWaits), counters.submitWaitMs, static_cast<unsigned long long>(counters.earlySettles), counters.earlySettleWaitMs);
    counters = KeptBytesCounters{};
    counters.lastReport = now;
}

}

void Recorder::countInFlight(Batch& batch) {
    perBatchKeptBytes += batch.keptBytes;
    batch.ownersShared = false;
    if (!KeptBytesPerBatch()) {
        try {
            for (const auto& entry : batch.keptOwners) inFlightOwners.try_emplace(entry.first);
            batch.ownersShared = true;
        } catch (...) {
        }
    }
    if (!batch.ownersShared) {
        inFlightKeptBytes += batch.keptBytes;
        return;
    }
    std::size_t owned = 0;
    for (const auto& [owner, bytes] : batch.keptOwners) {
        owned += bytes;
        auto& entry = inFlightOwners.find(owner)->second;
        if (entry.batches++ == 0) {
            entry.bytes = bytes;
            inFlightKeptBytes += bytes;
        } else if (bytes > entry.bytes) {
            inFlightKeptBytes += bytes - entry.bytes;
            entry.bytes = bytes;
        }
    }
    inFlightKeptBytes += batch.keptBytes - owned;
}

void Recorder::uncountInFlight(const Batch& batch) {
    perBatchKeptBytes -= batch.keptBytes;
    if (!batch.ownersShared) {
        inFlightKeptBytes -= batch.keptBytes;
        return;
    }
    std::size_t owned = 0;
    for (const auto& [owner, bytes] : batch.keptOwners) {
        owned += bytes;
        const auto found = inFlightOwners.find(owner);
        if (found == inFlightOwners.end() || --found->second.batches != 0) continue;
        inFlightKeptBytes -= found->second.bytes;
        inFlightOwners.erase(found);
    }
    inFlightKeptBytes -= batch.keptBytes - owned;
}

std::size_t Recorder::InFlightKeptBytesBound() {
    static const std::size_t bound = [] {
        const char* value = std::getenv("APS5_KEPT_BYTES_IN_FLIGHT_MIB");
        const auto mib = value != nullptr ? std::strtoull(value, nullptr, 10) : 0ull;
        if (mib == 0) return 2 * KeptBytesBudget;
        return std::max(KeptBytesBudget, static_cast<std::size_t>(mib) << 20u);
    }();
    return bound;
}

std::uint64_t Recorder::keptBytesTarget(bool withOpen) const {
    const Batch* adding = withOpen && open != nullptr && open->keptBytes >= KeptBytesBudget / 2 && inFlightKeptBytes + open->keptBytes > InFlightKeptBytesBound() ? open.get() : nullptr;
    std::size_t growth = 0;
    if (adding != nullptr) {
        std::size_t owned = 0;
        for (const auto& [owner, bytes] : adding->keptOwners) {
            owned += bytes;
            const auto found = KeptBytesPerBatch() ? inFlightOwners.end() : inFlightOwners.find(owner);
            if (found == inFlightOwners.end()) growth += bytes;
            else if (bytes > found->second.bytes) growth += bytes - found->second.bytes;
        }
        growth += adding->keptBytes - owned;
    }
    if (inFlight.empty() || inFlightKeptBytes + growth <= InFlightKeptBytesBound()) return 0;
    std::unordered_map<const void*, std::size_t> finished;
    auto remaining = inFlightKeptBytes + growth;
    for (const auto& batch : inFlight) {
        if (!batch->ownersShared) {
            remaining -= batch->keptBytes;
        } else {
            std::size_t owned = 0;
            for (const auto& [owner, bytes] : batch->keptOwners) {
                owned += bytes;
                const auto found = inFlightOwners.find(owner);
                if (found == inFlightOwners.end() || ++finished[owner] != found->second.batches) continue;
                std::size_t stays = 0;
                if (adding != nullptr) {
                    const auto kept = adding->keptOwners.find(owner);
                    if (kept != adding->keptOwners.end()) stays = std::min(kept->second, found->second.bytes);
                }
                remaining -= found->second.bytes - stays;
            }
            remaining -= batch->keptBytes - owned;
        }
        if (remaining <= InFlightKeptBytesBound()) return batch->serial;
    }
    return inFlight.back()->serial;
}

void Recorder::BoundKeptBytes() {
    if (!GuestMemory::GpuMutex().HeldByThisThread()) return;
    const bool submitted = open != nullptr && open->keptBytes >= KeptBytesBudget;
    if (submitted) Submit();
    if (DeferredBytes() != 0 && inFlightKeptBytes + DeferredBytes() > InFlightKeptBytesBound()) DestroyDeferred(TakeDeferred(), false);
    auto* counters = DrawProfiled() ? &keptBytesCounters() : nullptr;
    if (counters != nullptr) {
        ++counters->checks;
        counters->maxShared = std::max(counters->maxShared, inFlightKeptBytes);
        counters->maxPerBatch = std::max(counters->maxPerBatch, perBatchKeptBytes);
        if (perBatchKeptBytes > InFlightKeptBytesBound() && inFlightKeptBytes <= InFlightKeptBytesBound()) ++counters->overPerBatchOnly;
    }
    const bool waits = counters != nullptr && !inFlight.empty() && inFlightKeptBytes > InFlightKeptBytesBound() && unsignaled(inFlight.front()->serial);
    const auto waitStart = waits ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    std::uint64_t finished = 0;
    while (!inFlight.empty() && inFlightKeptBytes > InFlightKeptBytesBound()) {
        auto batch = std::move(inFlight.front());
        inFlight.pop_front();
        finish(std::move(batch), true, 4, true);
        ++finished;
    }
    if (counters == nullptr) return;
    if (waits) {
        const auto waited = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - waitStart).count();
        ++counters->boundWaits;
        counters->boundBatches += finished;
        counters->boundWaitMs += waited;
        if (submitted) {
            ++counters->submitWaits;
            counters->submitWaitMs += waited;
        }
    }
    if ((counters->checks & 1023u) == 0 || finished != 0) ReportKeptBytes(*counters);
}

bool Recorder::SettleKeptBytesUnlocked(GuestMemory::GpuLockSite site) {
    if (!UnlockedKeptBytesSettle() || timeline == VK_NULL_HANDLE || GuestMemory::GpuMutex().DepthOnThisThread() != 1 || completionDepth() != 0) return false;
    const auto plain = keptBytesTarget();
    const auto target = EarlyKeptBytesSettle() ? keptBytesTarget(true) : plain;
    if (target == 0 || !unsignaled(target)) return false;
    const bool early = plain == 0 || !unsignaled(plain);
    const bool profile = DrawProfiled();
    if (profile) ++keptBytesCounters().settleTries;
    const auto start = std::chrono::steady_clock::now();
    const auto outcome = waitUnlocked(target, site);
    if (profile) {
        auto& counters = keptBytesCounters();
        const auto waited = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        ++counters.settles;
        counters.settleWaitMs += waited;
        if (early) {
            ++counters.earlySettles;
            counters.earlySettleWaitMs += waited;
        }
    }
    return outcome.alive;
}

namespace {
std::size_t SnapshotPool(Recorder::SnapshotUse use) {
    return use == Recorder::SnapshotUse::Storage ? 0 : 1;
}
}

void Recorder::dropDrawInputMirror(std::map<DrawSnapshotKey, DrawSnapshot>::iterator entry) {
    if (entry->second.mirror == nullptr) return;
    drawSnapshotPools[SnapshotPool(std::get<1>(entry->first))].bytes -= std::get<2>(entry->first);
    drawInputMirrorBytes -= std::get<2>(entry->first);
    entry->second.mirror.reset();
}

void Recorder::eraseDrawSnapshot(std::map<DrawSnapshotKey, DrawSnapshot>::iterator entry) {
    dropDrawInputMirror(entry);
    auto& pool = drawSnapshotPools[SnapshotPool(std::get<1>(entry->first))];
    pool.bytes -= std::get<2>(entry->first);
    pool.recency.erase(entry->second.recent);
    if (!entry->second.owned.words.empty()) --ownedDrawInputs;
    drawSnapshots.erase(entry);
}

bool Recorder::DrawInputMirrors() {
    static const bool enabled = std::getenv("APS5_NO_INPUT_MIRRORS") == nullptr;
    return enabled;
}

std::pair<std::size_t, std::size_t> Recorder::DrawInputBytes() const {
    return {drawSnapshotPools[SnapshotPool(SnapshotUse::Vertex)].bytes, drawInputMirrorBytes};
}

std::shared_ptr<Buffer> Recorder::mirrorDrawInput(std::map<DrawSnapshotKey, DrawSnapshot>::iterator entry) {
    const auto bytes = std::get<2>(entry->first);
    auto& pool = drawSnapshotPools[SnapshotPool(std::get<1>(entry->first))];
    if (bytes > DrawInputMirrorBudget || 2 * bytes > DrawInputBudget || !context.HostMemoryType(~0u)) return {};
    const auto host = entry->second.buffer;
    const auto copied = host->Bytes().size();
    auto mirror = Buffer::WithinDeviceLocalHeadroom(context, copied, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    if (mirror == nullptr) return {};
    for (auto oldest = pool.recency.begin(); drawInputMirrorBytes + bytes > DrawInputMirrorBudget && oldest != pool.recency.end(); ++oldest) {
        if (*oldest != entry->first) dropDrawInputMirror(drawSnapshots.find(*oldest));
    }
    while (pool.bytes + bytes > DrawInputBudget && pool.recency.front() != entry->first) eraseDrawSnapshot(drawSnapshots.find(pool.recency.front()));
    const auto commands = Commands();
    const auto timing = BeginGpuTiming(CommandClass::InputMirror);
    CopyBuffer(context, commands, host->Handle(), 0, mirror->Handle(), 0, copied);
    RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT);
    CountBarriers(CommandClass::InputMirror);
    EndGpuTiming(timing, copied);
    Keep(host);
    Keep(mirror);
    pool.bytes += bytes;
    drawInputMirrorBytes += bytes;
    return mirror;
}

Recorder::UploadSlice Recorder::DrawUpload(std::size_t bytes) {
    const VkDeviceSize alignment = std::max<VkDeviceSize>(context.limits.minStorageBufferOffsetAlignment, 16);
    auto offset = (drawUploadUsed + alignment - 1) & ~(alignment - 1);
    if (drawUpload == nullptr || offset + bytes > drawUpload->Bytes().size()) {
        drawUpload = std::make_shared<Buffer>(context, std::max(DrawUploadChunk, bytes), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        offset = 0;
    }
    drawUploadUsed = offset + bytes;
    return {drawUpload, offset, drawUpload->Bytes().data() + offset};
}

void Recorder::retireUnwrittenSnapshots(const std::array<std::uint64_t, 3>& stamp) {
    if (stamp == unwrittenStamp) return;
    unwrittenSnapshots.clear();
    unwrittenBytes = 0;
    unwrittenStamp = stamp;
}

std::shared_ptr<Buffer> Recorder::UnwrittenDrawSnapshot(std::uint64_t address, std::size_t bytes, const std::array<std::uint64_t, 3>& stamp, VkDeviceSize* offset) {
    retireUnwrittenSnapshots(stamp);
    const auto found = unwrittenSnapshots.find(address);
    if (found == unwrittenSnapshots.end() || found->second.bytes != bytes) return {};
    if (offset != nullptr) *offset = found->second.offset;
    return found->second.buffer;
}

void Recorder::NoteUnwrittenDrawSnapshot(std::uint64_t address, std::size_t bytes, const std::array<std::uint64_t, 3>& stamp, std::shared_ptr<Buffer> buffer, VkDeviceSize offset) {
    retireUnwrittenSnapshots(stamp);
    if (const auto found = unwrittenSnapshots.find(address); found != unwrittenSnapshots.end()) {
        unwrittenBytes -= found->second.bytes;
        unwrittenSnapshots.erase(found);
    }
    if (unwrittenSnapshots.size() >= UnwrittenSnapshotEntries || bytes > DrawSnapshotBudget - unwrittenBytes) return;
    unwrittenSnapshots.emplace(address, UnwrittenSnapshot{bytes, std::move(buffer), offset});
    unwrittenBytes += bytes;
}

bool Recorder::ShorterDrawSnapshotKept(std::uint64_t address, std::size_t bytes, SnapshotUse use) const {
    const auto registry = GuestAllocations::GuestAllocationsGeneration_nid_postfix();
    for (auto entry = drawSnapshots.lower_bound({address, use, 0}); entry != drawSnapshots.end() && std::get<0>(entry->first) == address && std::get<1>(entry->first) == use && std::get<2>(entry->first) < bytes; ++entry) {
        const auto kept = std::get<2>(entry->first);
        const auto from = entry->second.from;
        if (entry->second.owned.words.empty() && entry->second.registryGeneration == registry && GuestMemory::UnchangedSince(address + from, kept - from, entry->second.generation)) return true;
    }
    return false;
}

bool Recorder::GuestWritesPendingIn(std::uint64_t address, std::size_t bytes) const {
    return PendingWriteOverlaps(address, bytes) || PendingLabelIn(address, bytes) || QueuedStoreOverlaps(address, bytes) || (QueuedLabelsOnThread::Get() && QueuedLabelOverlaps(address, bytes));
}

std::shared_ptr<Buffer> Recorder::ReusableDrawSnapshot(std::uint64_t address, std::size_t bytes, SnapshotUse use, std::uint32_t* derived, std::uint64_t generation, VkDeviceSize* offset, std::size_t from, std::uint32_t* lowest, bool mirrored) {
    Require(from == 0 || (use == SnapshotUse::Vertex && from < bytes), "only a vertex snapshot starts past its address");
    auto found = use == SnapshotUse::Vertex ? drawSnapshots.lower_bound({address, use, bytes}) : drawSnapshots.find({address, use, bytes});
    if (found == drawSnapshots.end() || std::get<0>(found->first) != address || std::get<1>(found->first) != use) {
        if (use != SnapshotUse::Storage || offset == nullptr) return {};
        return containingDrawSnapshot(address, bytes, offset);
    }
    if (offset != nullptr) *offset = 0;
    if (!found->second.owned.words.empty()) {
        eraseDrawSnapshot(found);
        return {};
    }
    const bool sameRegistry = found->second.registryGeneration == GuestAllocations::GuestAllocationsGeneration_nid_postfix();
    const auto guestBytes = use == SnapshotUse::PaddedVertex ? static_cast<std::size_t>(found->second.derived) : bytes;
    const auto held = std::max(from, found->second.from);
    if (!sameRegistry || (held < guestBytes && !GuestMemory::UnchangedSince(address + held, guestBytes - held, found->second.generation))) {
        if (!sameRegistry || generation == 0 || use != SnapshotUse::Storage || !refreshDrawSnapshot(found->second, address, bytes)) {
            eraseDrawSnapshot(found);
            return {};
        }
        found->second.generation = generation;
    }
    if (found->second.from > from) {
        const auto start = from - std::min(from, std::get<2>(found->first) - found->second.from);
        GuestMemory::Read(address + start, found->second.buffer->Bytes().subspan(start, found->second.from - start), 1);
        found->second.from = start;
        dropDrawInputMirror(found);
    }
    auto& recency = drawSnapshotPools[SnapshotPool(use)].recency;
    recency.splice(recency.end(), recency, found->second.recent);
    if (derived != nullptr) *derived = found->second.derived;
    if (lowest != nullptr) *lowest = found->second.lowest;
    if (!mirrored || use == SnapshotUse::Storage || !DrawInputMirrors()) return found->second.buffer;
    if (found->second.mirror == nullptr) found->second.mirror = mirrorDrawInput(found);
    return found->second.mirror != nullptr ? found->second.mirror : found->second.buffer;
}

std::shared_ptr<Buffer> Recorder::containingDrawSnapshot(std::uint64_t address, std::size_t bytes, VkDeviceSize* offset) {
    const VkDeviceSize alignment = std::max<VkDeviceSize>(context.limits.minStorageBufferOffsetAlignment, 4);
    const auto registry = GuestAllocations::GuestAllocationsGeneration_nid_postfix();
    auto entry = drawSnapshots.upper_bound({address, SnapshotUse::Storage, std::numeric_limits<std::size_t>::max()});
    for (std::size_t probe = 0; probe < ContainingSnapshotProbes && entry != drawSnapshots.begin(); ++probe) {
        --entry;
        const auto& [start, use, held] = entry->first;
        if (use != SnapshotUse::Storage || start + held < address + bytes || (address - start) % alignment != 0) continue;
        if (entry->second.registryGeneration != registry || !GuestMemory::UnchangedSince(address, bytes, entry->second.generation)) continue;
        auto& recency = drawSnapshotPools[SnapshotPool(use)].recency;
        recency.splice(recency.end(), recency, entry->second.recent);
        *offset = address - start;
        return entry->second.buffer;
    }
    return {};
}

bool Recorder::refreshDrawSnapshot(DrawSnapshot& entry, std::uint64_t address, std::size_t bytes) {
    const auto held = entry.buffer->Bytes();
    if (held.size() != bytes || bytes == 0) return false;
    constexpr std::uint64_t block = 65536;
    const auto aligned = address / block * block;
    const auto end = address + bytes;
    const auto count = static_cast<std::size_t>((end - 1) / block - address / block + 1);
    struct Scratch {
        std::vector<std::uint64_t> generations;
        std::vector<std::uint8_t> changed;
        std::vector<std::pair<std::size_t, std::size_t>> differing;
        std::vector<CompareSpan> spans;
        std::vector<std::uint8_t> equal;
    };
    auto& scratch = HostThreadLocal<Scratch, Scratch>();
    auto& generations = scratch.generations;
    auto& changed = scratch.changed;
    auto& differing = scratch.differing;
    auto& spans = scratch.spans;
    auto& equal = scratch.equal;
    generations.assign(count, entry.generation);
    changed.assign(count, GuestMemory::BlockWritten);
    differing.clear();
    spans.clear();
    const bool sole = entry.buffer.use_count() == 1;
    GuestMemory::ChangedBlocks(address, bytes, generations, changed);
    for (std::size_t k = 0; k < count; ++k) {
        if (changed[k] == GuestMemory::BlockUnchanged) continue;
        const auto from = std::max(address, aligned + k * block);
        const auto to = std::min(end, aligned + (k + 1) * block);
        const auto offset = static_cast<std::size_t>(from - address);
        spans.push_back({held.data() + offset, reinterpret_cast<const void*>(from), static_cast<std::size_t>(to - from)});
    }
    equal.assign(spans.size(), 0);
    CompareSpans(spans, equal);
    for (std::size_t k = 0; k < spans.size(); ++k) {
        if (equal[k] != 0) continue;
        const auto offset = static_cast<std::size_t>(static_cast<const std::byte*>(spans[k].first) - held.data());
        const auto length = spans[k].bytes;
        if (!sole) return false;
        if (!differing.empty() && differing.back().first + differing.back().second == offset) differing.back().second += length;
        else differing.emplace_back(offset, length);
    }
    for (const auto& [offset, length] : differing) std::memcpy(held.data() + offset, reinterpret_cast<const void*>(address + offset), length);
    return true;
}

static void OwnedDrawTraceCount(const char* name, std::uint64_t amount = 1) {
    PerformanceTrace::CountOwnedDraw(name, amount);
}

void Recorder::KeepDrawSnapshot(std::uint64_t address, std::size_t bytes, std::uint64_t generation, std::uint64_t registryGeneration, std::shared_ptr<Buffer> buffer, SnapshotUse use, std::uint32_t derived, std::size_t from, std::uint32_t lowest, bool ownedInsertion) {
    Require(from == 0 || (use == SnapshotUse::Vertex && from < bytes), "only a vertex snapshot starts past its address");
    const bool storage = use == SnapshotUse::Storage;
    const auto budget = storage ? DrawSnapshotBudget : DrawInputBudget;
    const auto maxEntries = storage ? DrawSnapshotEntries : DrawInputEntries;
    auto& pool = drawSnapshotPools[SnapshotPool(use)];
    if (generation == 0 || bytes > budget) return;
    if (use == SnapshotUse::Vertex) {
        for (auto it = drawSnapshots.lower_bound({address, use, 0}); it != drawSnapshots.end() && std::get<0>(it->first) == address && std::get<1>(it->first) == use && std::get<2>(it->first) <= bytes;) eraseDrawSnapshot(it++);
    } else if (const auto found = drawSnapshots.find({address, use, bytes}); found != drawSnapshots.end()) {
        eraseDrawSnapshot(found);
    }
    while (!pool.recency.empty() && (pool.bytes + bytes > budget || pool.recency.size() >= maxEntries)) {
        const auto victim = drawSnapshots.find(pool.recency.front());
        if (!storage) {
            const bool ownedVictim = !victim->second.owned.words.empty();
            OwnedDrawTraceCount(ownedVictim ? "OwnedDraw.evicted_owned" : "OwnedDraw.evicted_other");
            if (ownedInsertion) OwnedDrawTraceCount(ownedVictim ? "OwnedDraw.evicted_owned_by_owned" : "OwnedDraw.evicted_other_by_owned");
        }
        eraseDrawSnapshot(victim);
    }
    const DrawSnapshotKey key{address, use, bytes};
    pool.recency.push_back(key);
    try {
        drawSnapshots.emplace(key, DrawSnapshot{generation, registryGeneration, std::prev(pool.recency.end()), std::move(buffer), derived, from, lowest, nullptr});
    } catch (...) {
        pool.recency.pop_back();
        throw;
    }
    pool.bytes += bytes;
}

Recorder::OwnedDrawInputProof Recorder::ArmOwnedDrawInput(std::uint64_t address, std::size_t bytes) const {
    GuestMemory::AssertGpuLockHeld("arm owned draw input");
    OwnedDrawTraceCount("OwnedDraw.arm_attempt");
    if (bytes == 0 || bytes > DrawInputBudget || bytes > std::numeric_limits<std::uint64_t>::max() - address || !GuestMemory::WriteWatched() || PendingWriteOverlaps(address, bytes)) {
        OwnedDrawTraceCount("OwnedDraw.arm_refused");
        return {};
    }
    OwnedDrawInputProof proof;
    proof.words.resize((address + bytes - 1) / 65536 - address / 65536 + 1);
    OwnedDrawTraceCount("OwnedDraw.arm_blocks_requested", proof.words.size());
    if (!GuestArena::GuestArenaArmOwned_nid_no_patch(static_cast<std::uintptr_t>(address), bytes, proof.words.data(), proof.words.size(), 1)) {
        OwnedDrawTraceCount("OwnedDraw.arm_refused");
        return {};
    }
    proof.registry = GuestAllocations::GuestAllocationsGeneration_nid_postfix();
    proof.forget = GuestMemory::ForgetSerial();
    proof.since = GuestMemory::TrackerGeneration();
    proof.note = NewestWriteNote(address, bytes);
    if (proof.since == 0 || (proof.forget & 1u) != 0) {
        OwnedDrawTraceCount("OwnedDraw.arm_refused");
        return {};
    }
    OwnedDrawTraceCount("OwnedDraw.arm_success");
    return proof;
}

bool Recorder::ownedDrawInputHolds(std::uint64_t address, std::size_t bytes, const OwnedDrawInputProof& proof) const {
    GuestMemory::AssertGpuLockHeld("check owned draw input");
    OwnedDrawTraceCount("OwnedDraw.proof_check");
    if (proof.words.empty() || proof.since == 0 || (proof.forget & 1u) != 0 || !GuestMemory::WriteWatched()) return false;
    if (proof.registry != GuestAllocations::GuestAllocationsGeneration_nid_postfix() || proof.forget != GuestMemory::ForgetSerial()) return false;
    if (PendingWriteOverlaps(address, bytes) || proof.note != NewestWriteNote(address, bytes) || GuestMemory::NewestStamp(address, bytes) > proof.since) return false;
    OwnedDrawTraceCount("OwnedDraw.arena_check");
    OwnedDrawTraceCount("OwnedDraw.check_blocks_requested", proof.words.size());
    return GuestArena::GuestArenaOwnedUnchanged_nid_no_patch(static_cast<std::uintptr_t>(address), bytes, proof.words.data(), proof.words.size());
}

std::shared_ptr<Buffer> Recorder::ReusableOwnedDrawInput(std::uint64_t address, std::size_t bytes, SnapshotUse use, std::uint32_t* derived, std::size_t from, std::uint32_t* lowest) {
    GuestMemory::AssertGpuLockHeld("reuse owned draw input");
    Require(use != SnapshotUse::Storage, "an owned draw input is a vertex or index buffer");
    const auto found = drawSnapshots.find({address, use, bytes});
    if (found == drawSnapshots.end() || found->second.owned.words.empty() || found->second.from > from) return {};
    if (!ownedDrawInputHolds(address, bytes, found->second.owned)) {
        OwnedDrawTraceCount("OwnedDraw.invalidated");
        eraseDrawSnapshot(found);
        return {};
    }
    static const bool verify = std::getenv("APS5_VERIFY_OWNED_DRAW_INPUTS") != nullptr;
    if (verify) {
        const auto held = found->second.from;
        const bool equal = GuestMemory::EqualsCommittedUnsynced(address + held, found->second.buffer->Bytes().subspan(held));
        if (!ownedDrawInputHolds(address, bytes, found->second.owned)) {
            eraseDrawSnapshot(found);
            return {};
        }
        Require(equal, "an owned draw input differs while its proof holds");
    }
    auto& recency = drawSnapshotPools[SnapshotPool(use)].recency;
    recency.splice(recency.end(), recency, found->second.recent);
    if (derived != nullptr) *derived = found->second.derived;
    if (lowest != nullptr) *lowest = found->second.lowest;
    OwnedDrawTraceCount("OwnedDraw.reused");
    return found->second.buffer;
}

void Recorder::KeepOwnedDrawInput(std::uint64_t address, std::size_t bytes, const OwnedDrawInputProof& proof, std::shared_ptr<Buffer> buffer, SnapshotUse use, std::uint32_t derived, std::size_t from, std::uint32_t lowest) {
    Require(use != SnapshotUse::Storage, "an owned draw input is a vertex or index buffer");
    if (buffer == nullptr || buffer->Bytes().size() != bytes || !ownedDrawInputHolds(address, bytes, proof)) return;
    auto kept = proof;
    KeepDrawSnapshot(address, bytes, proof.since, proof.registry, std::move(buffer), use, derived, from, lowest, true);
    if (const auto found = drawSnapshots.find({address, use, bytes}); found != drawSnapshots.end()) {
        found->second.owned = std::move(kept);
        ++ownedDrawInputs;
    }
}

bool Recorder::KnownHighestIndex(std::uint64_t address, std::size_t bytes, SnapshotUse use, std::optional<std::uint32_t>& highest, std::uint32_t* lowest) {
    const auto found = indexRanges.find({address, use, bytes});
    if (found == indexRanges.end()) return false;
    if (found->second.registryGeneration != GuestAllocations::GuestAllocationsGeneration_nid_postfix() || !GuestMemory::UnchangedSince(address, bytes, found->second.generation)) {
        indexRangeRecency.erase(found->second.recent);
        indexRanges.erase(found);
        return false;
    }
    indexRangeRecency.splice(indexRangeRecency.end(), indexRangeRecency, found->second.recent);
    highest = found->second.highest;
    if (lowest != nullptr) *lowest = found->second.lowest;
    return true;
}

void Recorder::KeepHighestIndex(std::uint64_t address, std::size_t bytes, SnapshotUse use, std::uint64_t generation, std::uint64_t registryGeneration, std::optional<std::uint32_t> highest, std::uint32_t lowest) {
    Require(use != SnapshotUse::Storage && use != SnapshotUse::Vertex, "a highest index belongs to an index buffer");
    if (generation == 0) return;
    const DrawSnapshotKey key{address, use, bytes};
    if (const auto found = indexRanges.find(key); found != indexRanges.end()) {
        indexRangeRecency.erase(found->second.recent);
        indexRanges.erase(found);
    }
    while (indexRanges.size() >= IndexRangeEntries) {
        indexRanges.erase(indexRangeRecency.front());
        indexRangeRecency.pop_front();
    }
    indexRangeRecency.push_back(key);
    try {
        indexRanges.emplace(key, IndexRange{generation, registryGeneration, std::prev(indexRangeRecency.end()), highest, lowest});
    } catch (...) {
        indexRangeRecency.pop_back();
        throw;
    }
}

void Recorder::OweHostRead() {
    ensureOpen();
    open->hostReadOwed = true;
}

void Recorder::OnComplete(std::function<void()> action) {
    ensureOpen();
    open->completions.push_back(std::move(action));
    ++open->writeBackCompletionCount;
    writeBackCompletions.fetch_add(1, std::memory_order_acq_rel);
}

void Recorder::OnDiscard(std::function<void()> action) {
    ensureOpen();
    open->discards.push_back(std::move(action));
}

void Recorder::ChangeUndoneOnDiscard(const std::function<void()>& change, std::function<void()> undo) {
    ensureOpen();
    if (injectedDiscardRegistrationFailures.load(std::memory_order_relaxed) != 0 && injectedDiscardRegistrationFailures.fetch_sub(1, std::memory_order_relaxed) != 0) throw std::bad_alloc();
    open->discards.reserve(open->discards.size() + 1u);
    change();
    open->discards.push_back(std::move(undo));
}

void Recorder::FailNextDiscardRegistrationsForTest(unsigned count) {
    injectedDiscardRegistrationFailures.store(count, std::memory_order_relaxed);
}

void Recorder::OnWriteComplete(std::uint64_t address, std::size_t bytes, std::function<void()> action) {
    const auto end = address + bytes;
    Batch* holder = open != nullptr && overlaps(*open, address, end) ? open.get() : nullptr;
    for (auto batch = inFlight.rbegin(); holder == nullptr && batch != inFlight.rend(); ++batch) {
        if (overlaps(**batch, address, end)) holder = batch->get();
    }
    if (holder == nullptr) {
        action();
        return;
    }
    holder->completions.push_back(std::move(action));
    ++holder->writeBackCompletionCount;
    writeBackCompletions.fetch_add(1, std::memory_order_acq_rel);
}

bool Recorder::noteWrite(std::uint64_t address, std::size_t bytes, bool ownLabel, int value, std::int64_t word) {
    CaptureTrace::Log("buffer-write batch=%llu address=%llx bytes=%zu label=%d", static_cast<unsigned long long>(submissions + 1), static_cast<unsigned long long>(address), bytes, ownLabel);
    if (bytes == 0) return false;
    GuestMemory::ForgetKnownZero(address, bytes);
    GuestBufferMemory::NoteGpuStore(address, address + bytes, value == ReachValue);
    ensureOpen();
    const auto end = address + bytes;
    open->writes.emplace_back(address, end);
    open->writeNotes.push_back(++writeNoteCount);
    if (published != nullptr && !SnapshotCovers(published.get(), address, end)) published = nullptr;
    open->writeValues.push_back(static_cast<std::int16_t>(value));
    open->writeQueues.push_back(writerQueue);
    noteOrder(*open, address, end, writerQueue);
    open->writeWords.push_back(word);
    if (HookSyncProfiled()) open->writeSources.push_back(writerSource);
    if (!ownLabel) markOverwritten(address, end);
    // A poller waiting on this range learns that the open batch may now hold its producer.
    if (activeRecorder == this) writeGeneration.fetch_add(1, std::memory_order_release);
    // Consecutive dispatches write the same output buffers: a range the snapshot already contains
    // leaves the published union unchanged, so the O(N log N) rebuild is skipped.
    if (SnapshotCovers(address, end)) {
        ++snapshotCovered;
        return false;
    }
    return true;
}

void Recorder::noteOrder(const Batch& batch, std::uint64_t begin, std::uint64_t end, std::uint32_t writer) const {
    if (activeRecorder != this) return;
    if (OrderedReadMode() != OrderedReads::Off) IndexOrderedWrite(&batch, begin, end, writer, writeNoteCount);
    notedWrites.store(writeNoteCount, std::memory_order_release);
}

void Recorder::noteWriteOn(Batch& batch, std::uint64_t address, std::size_t bytes, bool ownLabel) {
    if (bytes == 0) return;
    const NoteOriginScope origin(NoteOrigin::Label);
    if (&batch != open.get()) {
        GuestMemory::ForgetKnownZero(address, bytes);
        GuestBufferMemory::NoteGpuStore(address, address + bytes);
    }
    if (&batch == open.get()) {
        if (!noteWrite(address, bytes, ownLabel)) return;
        const std::array ranges{std::pair{address, address + bytes}};
        publishPendingWrites(ranges);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        return;
    }
    // An in-flight batch: its range joins the snapshot at once (the completion that stores it runs
    // when the batch finishes, and the hook must sync for a CPU read until then). The generation
    // moves as well, so a poller re-consults the label table for a completion label.
    batch.writes.emplace_back(address, address + bytes);
    batch.writeNotes.push_back(++writeNoteCount);
    if (published != nullptr && !SnapshotCovers(published.get(), address, address + bytes)) published = nullptr;
    batch.writeValues.push_back(-1);
    batch.writeQueues.push_back(UnknownWriter);
    noteOrder(batch, address, address + bytes, UnknownWriter);
    batch.writeWords.push_back(-1);
    if (HookSyncProfiled()) batch.writeSources.push_back(writerSource);
    if (!ownLabel) markOverwritten(address, address + bytes);
    if (activeRecorder == this) writeGeneration.fetch_add(1, std::memory_order_release);
    if (!SnapshotCovers(address, address + bytes)) {
        const std::array ranges{std::pair{address, address + bytes}};
        publishPendingWrites(ranges);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

void Recorder::markOverwritten(std::uint64_t address, std::uint64_t end) {
    if (recordedLabels.load(std::memory_order_relaxed) == 0 && recordedWideLabels.load(std::memory_order_relaxed) == 0) return;
    std::lock_guard tableLock(labelTableMutex);
    // A dword overlaps the range when it starts before the end and ends after the start.
    for (auto it = labels.lower_bound(address >= 3 ? address - 3 : 0); it != labels.end() && it->first < end; ++it) it->second.overwritten = true;
    for (auto it = wideLabels.lower_bound(address >= wideLabelBytes ? address - wideLabelBytes + 1 : 0); it != wideLabels.end() && it->first < end; ++it) {
        if (it->second.end > address) it->second.overwritten = true;
    }
}

void Recorder::NotePendingWrite(std::uint64_t address, std::size_t bytes) {
    if (!noteWrite(address, bytes)) return;
    const std::array ranges{std::pair{address, address + bytes}};
    publishPendingWrites(ranges);
    // The note precedes this thread's vkQueueSubmit and the label another queue polls for; the
    // fence makes that order hold without relying on x86 store ordering.
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

void Recorder::NotePendingFill(std::uint64_t address, std::size_t bytes, std::uint8_t value) {
    if (!noteWrite(address, bytes, false, value, value * std::int64_t{0x01010101})) return;
    const std::array ranges{std::pair{address, address + bytes}};
    publishPendingWrites(ranges);
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

void Recorder::NotePendingWordFill(std::uint64_t address, std::size_t bytes, std::uint32_t word) {
    const int value = word == (word & 0xffu) * 0x01010101u ? static_cast<int>(word & 0xffu) : -1;
    if (!noteWrite(address, bytes, false, value, word)) return;
    const std::array ranges{std::pair{address, address + bytes}};
    publishPendingWrites(ranges);
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

namespace {

thread_local Recorder::WriteLog* activeWriteLog = nullptr;
std::atomic<std::uint64_t> loggedShaderWrites{0};

}

Recorder::WriteLogScope::WriteLogScope(WriteLog* log) : previous(std::exchange(activeWriteLog, log)) {}

Recorder::WriteLogScope::~WriteLogScope() {
    activeWriteLog = previous;
}

bool Recorder::LogsShaderWrites() {
    return activeWriteLog != nullptr;
}

std::uint64_t Recorder::LoggedShaderWrites() {
    return loggedShaderWrites.load(std::memory_order_relaxed);
}

void Recorder::LogShaderWrites(std::span<const LoggedWrite> writes) {
    if (activeWriteLog == nullptr) return;
    activeWriteLog->insert(activeWriteLog->end(), writes.begin(), writes.end());
    loggedShaderWrites.fetch_add(writes.size(), std::memory_order_relaxed);
}

void Recorder::NotePendingWrites(std::span<const std::pair<std::uint64_t, std::uint64_t>> ranges) {
    notePendingRanges(ranges, -1);
}

bool Recorder::CountsTableStores() {
    return HookSyncProfiled();
}

std::array<std::uint64_t, 7> Recorder::TableStoreCountsForTest(std::uint64_t program) {
    auto& stats = TableStores();
    std::lock_guard lock(stats.mutex);
    const auto& noted = stats.programs[program];
    return {noted.totals[0].count, noted.totals[1].count, noted.totals[2].count, noted.totals[3].count, noted.uses, noted.usesBehindReach, noted.usesBehindWrite};
}

void Recorder::NoteStoreTables(std::uint64_t program, std::vector<std::pair<std::uint64_t, std::uint64_t>> tables) const {
    std::sort(tables.begin(), tables.end());
    tables.erase(std::unique(tables.begin(), tables.end()), tables.end());
    auto& stats = TableStores();
    std::lock_guard lock(stats.mutex);
    bool reached = false;
    bool written = false;
    const auto overlapsAny = [](const auto& ranges, std::uint64_t begin, std::uint64_t end) { return std::any_of(ranges.begin(), ranges.end(), [&](const auto& range) { return begin < range.second && range.first < end; }); };
    const auto readsOnly = [&](const WriterSource& source, std::uint64_t begin, std::uint64_t end) {
        const auto writer = source.shader ? stats.programs.find(source.program) : stats.programs.end();
        return writer != stats.programs.end() && overlapsAny(writer->second.tables, begin, end);
    };
    const auto scan = [&](const Batch& batch) {
        reached = reached || std::any_of(tables.begin(), tables.end(), [&](const auto& table) { return reaches(batch, table.first, table.second); });
        for (std::size_t index = 0; index < batch.writes.size(); ++index) {
            const auto& [begin, end] = batch.writes[index];
            if (!overlapsAny(tables, begin, end)) continue;
            const bool reach = batch.writeValues[index] == ReachValue || readsOnly(index < batch.writeSources.size() ? batch.writeSources[index] : WriterSource{}, begin, end);
            (reach ? reached : written) = true;
        }
    };
    if (open != nullptr) scan(*open);
    for (const auto& batch : inFlight) {
        if (!gpuDone(*batch)) scan(*batch);
    }
    auto& noted = stats.programs[program];
    ++noted.uses;
    if (written) ++noted.usesBehindWrite;
    else if (reached) ++noted.usesBehindReach;
    if (noted.tables == tables) return;
    noted.tables = std::move(tables);
    noted.read = false;
}

void Recorder::NotePendingReach(std::span<const std::pair<std::uint64_t, std::uint64_t>> ranges) {
    notePendingRanges(ranges, ReachValue);
}

std::uint64_t Recorder::ReachNotesDeduplicated() {
    return reachNotesDeduplicated.load(std::memory_order_relaxed);
}

bool Recorder::SharedReachNotes() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_SHARED_REACH_NOTES");
        return value != nullptr && std::string_view(value) != "0";
    }();
    return enabled;
}

bool Recorder::VerifiesReachNotes() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_SHARED_REACH_NOTES");
        return value != nullptr && std::string_view(value) == "verify";
    }();
    return enabled;
}

bool Recorder::VerifiesWaitedWrites() {
    static const bool enabled = std::getenv("APS5_VERIFY_WAITED_WRITES") != nullptr;
    return enabled;
}

Recorder::WaitedWriteScope::WaitedWriteScope(WaitedWriteSite site) : previous(std::exchange(waitedWriteSite, VerifiesWaitedWrites() ? static_cast<int>(site) : -1)) {}

Recorder::WaitedWriteScope::~WaitedWriteScope() {
    waitedWriteSite = previous;
}

std::uint64_t Recorder::NoteWaitedWrites(WaitedWriteSite site, std::span<const std::pair<std::uint64_t, std::uint64_t>> ranges, std::uint64_t serial) const {
    if (!VerifiesWaitedWrites() || serial == 0 || ranges.empty()) return 0;
    WaitedWriteRecord record;
    record.recorder = id;
    record.serial = serial;
    record.site = static_cast<std::size_t>(site);
    record.ranges.assign(ranges.begin(), ranges.end());
    const auto addWriter = [&](std::uint64_t program, std::uint32_t queue) {
        const std::pair writer{program, queue};
        if (record.writers.size() < 8u && std::find(record.writers.begin(), record.writers.end(), writer) == record.writers.end()) record.writers.push_back(writer);
    };
    const auto scan = [&](const Batch& batch) {
        bool reached = false;
        for (const auto& [address, end] : ranges) {
            if (end <= address) continue;
            for (std::size_t index = 0; index < batch.writes.size(); ++index) {
                if (address >= batch.writes[index].second || batch.writes[index].first >= end) continue;
                if (batch.writeValues[index] != ReachValue) {
                    record.exact = true;
                    continue;
                }
                reached = true;
                addWriter(index < batch.writeSources.size() ? batch.writeSources[index].program : 0u, batch.writeQueues[index]);
            }
            for (const auto& list : batch.reachLists) {
                if (!ReachesInto(*list.ranges, address, end)) continue;
                reached = true;
                addWriter(list.source.program, list.queue);
            }
        }
        record.reach = record.reach || reached;
        record.unlogged = record.unlogged || (reached && batch.unloggedReach);
    };
    if (open != nullptr && OpenSerial() <= serial) scan(*open);
    for (const auto& batch : inFlight) {
        if (batch->serial <= serial) scan(*batch);
    }
    auto& state = WaitedWriteState();
    std::lock_guard lock(state.mutex);
    const auto ticket = state.nextTicket++;
    auto& slot = state.ring[ticket % state.ring.size()];
    if (slot.ticket != 0) TallyWaitedWrite(state, slot, true);
    record.ticket = ticket;
    slot = std::move(record);
    return ticket;
}

void Recorder::TimeWaitedWrites(std::uint64_t ticket, double milliseconds) {
    if (ticket == 0) return;
    auto& state = WaitedWriteState();
    {
        std::lock_guard lock(state.mutex);
        auto& slot = state.ring[ticket % state.ring.size()];
        if (slot.ticket != ticket) return;
        slot.ms = milliseconds;
        slot.timed = true;
        if (slot.completed) TallyWaitedWrite(state, slot, false);
    }
    ReportWaitedWrites();
}

void Recorder::NoteWrittenPagesForWaits(std::uint64_t begin, std::uint64_t end) {
    if (!VerifiesWaitedWrites() || completingSerial == 0 || end <= begin) return;
    auto& state = WaitedWriteState();
    std::lock_guard lock(state.mutex);
    for (auto& record : state.ring) {
        if (record.ticket == 0 || record.hit || record.completed || record.recorder != completingRecorder || completingSerial > record.serial) continue;
        record.hit = std::any_of(record.ranges.begin(), record.ranges.end(), [&](const auto& range) { return begin < range.second && range.first < end; });
    }
}

void Recorder::NoteUnloggedReach() {
    if (!VerifiesWaitedWrites()) return;
    ensureOpen();
    open->unloggedReach = true;
}

void Recorder::NotePendingReachList(std::shared_ptr<const ReadList> ranges) {
    if (ranges == nullptr || ranges->empty()) return;
    if (CaptureTrace::Enabled()) {
        NotePendingReach(*ranges);
        return;
    }
    GuestMemory::ForgetKnownZero(*ranges);
    GuestBufferMemory::NoteGpuReach(*ranges);
    const bool dedup = RuntimeSwitches::Set(RuntimeSwitch::ReachNoteDedup);
    const bool repeat = dedup && activeRecorder == this && reachNoteActivation == activations && open != nullptr && !open->reachLists.empty() && open->reachLists.back().ranges == ranges && open->reachLists.back().note == writeNoteCount && open->reachLists.back().position == open->writes.size() && reachNoteLabelInsertions == labelInsertions.load(std::memory_order_acquire) && reachNotePublish == publishGeneration.load(std::memory_order_acquire);
    ensureOpen();
    if (dedup) {
        reachNoteLabelInsertions = labelInsertions.load(std::memory_order_acquire);
        reachNoteActivation = activations;
    } else {
        reachNoteActivation = 0;
    }
    open->reachLists.push_back({ranges, open->writes.size(), writeNoteCount + 1, writerQueue, writerSource});
    ++writeNoteCount;
    if (!repeat && published != nullptr && !SnapshotCoversAll(published.get(), *ranges)) published = nullptr;
    if (activeRecorder == this) {
        if (OrderedReadMode() != OrderedReads::Off) {
            for (const auto& [begin, end] : *ranges) IndexOrderedWrite(open.get(), begin, end, writerQueue, writeNoteCount);
        }
        notedWrites.store(writeNoteCount, std::memory_order_release);
    }
    if (repeat) {
        reachNotesDeduplicated.fetch_add(1, std::memory_order_relaxed);
    } else {
        markOverwritten(*ranges);
    }
    if (activeRecorder == this) writeGeneration.fetch_add(1, std::memory_order_release);
    if (!repeat) {
        if (SnapshotCoversAll(pendingWrites.load(std::memory_order_acquire).get(), *ranges)) {
            snapshotCovered += ranges->size();
        } else {
            publishPendingWrites(*ranges);
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
    }
    if (dedup) reachNotePublish = publishGeneration.load(std::memory_order_acquire);
    if (VerifiesReachNotes() && activeRecorder == this) Require(std::all_of(ranges->begin(), ranges->end(), [](const auto& range) { return SnapshotCovers(range.first, range.second); }), "APS5_SHARED_REACH_NOTES=verify: the published pending writes miss a range of a shared list");
}

void Recorder::markOverwritten(const ReadList& ranges) {
    if (recordedLabels.load(std::memory_order_relaxed) == 0 && recordedWideLabels.load(std::memory_order_relaxed) == 0) return;
    std::lock_guard tableLock(labelTableMutex);
    for (auto& [address, label] : labels) {
        if (!label.overwritten && ReachesInto(ranges, address, address + 4)) label.overwritten = true;
    }
    for (auto& [address, label] : wideLabels) {
        if (!label.overwritten && ReachesInto(ranges, address, label.end)) label.overwritten = true;
    }
}

void Recorder::notePendingRanges(std::span<const std::pair<std::uint64_t, std::uint64_t>> ranges, int value) {
    bool publish = false;
    for (const auto& [begin, end] : ranges) {
        if (end > begin && noteWrite(begin, static_cast<std::size_t>(end - begin), false, value)) publish = true;
    }
    if (!publish) return;
    publishPendingWrites(ranges);
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

void Recorder::NoteStampedWrites(std::span<const std::pair<std::uint64_t, std::uint64_t>> ranges) {
    const auto first = writeNoteCount + 1;
    NotePendingWrites(ranges);
    if (open == nullptr) return;
    for (auto note = first; note <= writeNoteCount; ++note) open->stampedNotes.push_back(note);
}

void Recorder::publishPendingWrites(std::span<const std::pair<std::uint64_t, std::uint64_t>> additions) const {
    if (activeRecorder != this) {
        publishedWriteRangesValid = false;
        return;
    }
    const auto started = DrawProfiled() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const auto previous = pendingWrites.load(std::memory_order_acquire);
    const auto owned = publishedWriteRanges.lock();
    const bool extend = !additions.empty() && previous != nullptr && previous == owned && publishedWriteRangesValid &&
        std::all_of(additions.begin(), additions.end(), [](const auto& range) { return range.second > range.first; });
    publishedWriteRangesValid = false;
    auto merged = std::make_shared<WriteRanges>();
    if (extend && additions.size() == 1) {
        auto range = additions.front();
        const auto first = std::partition_point(previous->begin(), previous->end(), [&](const auto& entry) { return entry.second < range.first; });
        auto last = first;
        while (last != previous->end() && last->first <= range.second) {
            range.first = std::min(range.first, last->first);
            range.second = std::max(range.second, last->second);
            ++last;
        }
        merged->reserve(previous->size() - static_cast<std::size_t>(last - first) + 1);
        merged->insert(merged->end(), previous->begin(), first);
        merged->push_back(range);
        merged->insert(merged->end(), last, previous->end());
    } else {
        if (extend) {
            merged->reserve(previous->size() + additions.size());
            merged->insert(merged->end(), previous->begin(), previous->end());
            merged->insert(merged->end(), additions.begin(), additions.end());
        } else {
            std::vector<const ReadList*> lists;
            if (open != nullptr) appendWrites(*open, lists, *merged);
            for (const auto& batch : inFlight) appendWrites(*batch, lists, *merged);
            for (const auto* batch : finishing) appendWrites(*batch, lists, *merged);
        }
        std::sort(merged->begin(), merged->end());
        std::size_t out = 0;
        for (const auto& [begin, end] : *merged) {
            if (out != 0 && begin <= (*merged)[out - 1].second) (*merged)[out - 1].second = std::max((*merged)[out - 1].second, end);
            else (*merged)[out++] = {begin, end};
        }
        merged->resize(out);
    }
    publishedWriteRangesValid = std::all_of(merged->begin(), merged->end(), [](const auto& range) { return range.second > range.first; });
    publishedWriteRanges = merged;
    published = merged;
    pendingWrites.store(std::move(merged), std::memory_order_release);
    publishGeneration.fetch_add(1, std::memory_order_release);
    ++snapshotRebuilds;
    if (DrawProfiled()) snapshotRebuildMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
}

bool Recorder::overlaps(const Batch& batch, std::uint64_t address, std::uint64_t end) {
    for (const auto& [begin, finish] : batch.writes) {
        if (address < finish && begin < end) return true;
    }
    return reaches(batch, address, end);
}

bool Recorder::reaches(const Batch& batch, std::uint64_t address, std::uint64_t end) {
    return std::any_of(batch.reachLists.begin(), batch.reachLists.end(), [&](const auto& list) { return ReachesInto(*list.ranges, address, end); });
}

void Recorder::appendWrites(const Batch& batch, std::vector<const ReadList*>& lists, ReadList& ranges) {
    ranges.insert(ranges.end(), batch.writes.begin(), batch.writes.end());
    for (const auto& list : batch.reachLists) {
        if (std::find(lists.begin(), lists.end(), list.ranges.get()) != lists.end()) continue;
        lists.push_back(list.ranges.get());
        ranges.insert(ranges.end(), list.ranges->begin(), list.ranges->end());
    }
}

const std::pair<std::uint64_t, std::uint64_t>* Recorder::firstWriteOver(const Batch& batch, std::uint64_t address, std::uint64_t end) {
    auto list = batch.reachLists.begin();
    const auto reachedBefore = [&](std::size_t position) -> const std::pair<std::uint64_t, std::uint64_t>* {
        for (; list != batch.reachLists.end() && list->position <= position; ++list) {
            if (const auto part = ReachedPart(*list->ranges, address, end); !part.empty()) return part.data();
        }
        return nullptr;
    };
    for (std::size_t index = 0; index < batch.writes.size(); ++index) {
        if (const auto* range = reachedBefore(index)) return range;
        if (address < batch.writes[index].second && batch.writes[index].first < end) return &batch.writes[index];
    }
    return reachedBefore(batch.writes.size());
}

bool Recorder::PendingWriteOverlaps(std::uint64_t address, std::size_t bytes) const {
    if (bytes == 0) return false;
    if (published != nullptr && !SnapshotOverlaps(published.get(), address, bytes)) return false;
    const auto end = address + bytes;
    if (open != nullptr && overlaps(*open, address, end)) return true;
    for (const auto& batch : inFlight) {
        if (overlaps(*batch, address, end)) return true;
    }
    return false;
}

Recorder::WriterScope::WriterScope(std::uint32_t queue) : WriterScope(queue, {}) {}

Recorder::WriterScope::WriterScope(std::uint32_t queue, const WriterSource& source) : previous(std::exchange(writerQueue, queue)), previousSource(std::exchange(writerSource, source)) {}

Recorder::WriterSource Recorder::CurrentWriterSource() {
    return writerSource;
}

Recorder::WriterScope::~WriterScope() {
    writerQueue = previous;
    writerSource = previousSource;
}

Recorder::NoteOriginScope::NoteOriginScope(NoteOrigin origin, std::uint64_t copySource) : previous(std::exchange(writerSource, WriterSource{false, copySource, 0, origin})) {}

Recorder::NoteOriginScope::~NoteOriginScope() {
    writerSource = previous;
}

void Recorder::SetReadOrder(const ReadOrder& order) {
    readOrder = order;
}

Recorder::ReadOrder Recorder::ThreadReadOrder() {
    return readOrder;
}

std::uint64_t Recorder::NotedWrites() {
    return notedWrites.load(std::memory_order_acquire);
}

namespace {

enum class WriterKind : std::uint8_t { Unknown, OwnReach, Own, ForeignOrdered, ForeignUnordered, Count };

WriterKind ClassifyWriter(std::uint32_t writer, std::uint64_t note, const Recorder::ReadOrder& order) {
    if (writer == Recorder::UnknownWriter || order.queue == Recorder::UnknownWriter) return WriterKind::Unknown;
    if (writer == order.queue) return WriterKind::Own;
    return note <= order.notes ? WriterKind::ForeignOrdered : WriterKind::ForeignUnordered;
}

struct OrderedReadCounters {
    std::atomic<std::uint64_t> unordered{0}, own{0}, ordered{0}, unknown{0}, unlanded{0};
    std::atomic<std::int64_t> reportedMs{0};
};

void CountOrderedRead(std::atomic<std::uint64_t> OrderedReadCounters::* counter) {
    static OrderedReadCounters counters;
    (counters.*counter).fetch_add(1, std::memory_order_relaxed);
    const auto nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    auto last = counters.reportedMs.load(std::memory_order_relaxed);
    if (nowMs - last < 10000 || !counters.reportedMs.compare_exchange_strong(last, nowMs)) return;
    const auto take = [](std::atomic<std::uint64_t>& value) { return static_cast<unsigned long long>(value.exchange(0, std::memory_order_relaxed)); };
    AgcDriver::ProfilePrint_nid_no_patch("[ordered-reads] queue reads over pending GPU writes (10 s): under other queues' unordered writes only %llu; waiting for the queue's own write %llu, another queue's ordered write %llu, a write without a known queue %llu, an unlanded label or image %llu\n", take(counters.unordered), take(counters.own), take(counters.ordered), take(counters.unknown), take(counters.unlanded));
}

std::atomic<int> orderedReadsForTest{-1};

}

Recorder::OrderedReads Recorder::OrderedReadMode() {
    static const OrderedReads mode = [] {
        const char* text = std::getenv("APS5_ORDERED_READS");
        if (text == nullptr || std::strcmp(text, "0") == 0) return OrderedReads::Off;
        return std::strcmp(text, "verify") == 0 ? OrderedReads::Verify : OrderedReads::On;
    }();
    const auto forced = orderedReadsForTest.load(std::memory_order_relaxed);
    return forced < 0 ? mode : static_cast<OrderedReads>(forced);
}

void Recorder::SetOrderedReadModeForTest(std::optional<OrderedReads> mode) {
    orderedReadsForTest.store(mode.has_value() ? static_cast<int>(*mode) : -1, std::memory_order_relaxed);
}

bool Recorder::NoUnlandedStore(std::uint64_t address, std::size_t bytes) {
    return !(QueuedLabelsOnThread::Get() && QueuedLabelOverlaps(address, bytes)) && StorageTexture::PendingClearOnThread(address, bytes) && LiveUnitsClear(address, bytes);
}

bool Recorder::WriteNotedSince(std::uint64_t address, std::size_t bytes, std::uint64_t note) const {
    const auto end = address + bytes;
    const auto noted = [&](const Batch& batch) {
        for (auto index = batch.writes.size(); index != 0 && batch.writeNotes[index - 1] > note; --index) {
            if (address < batch.writes[index - 1].second && batch.writes[index - 1].first < end) return true;
        }
        for (auto list = batch.reachLists.rbegin(); list != batch.reachLists.rend() && list->note > note; ++list) {
            if (ReachesInto(*list->ranges, address, end)) return true;
        }
        return false;
    };
    return (open != nullptr && noted(*open)) || std::any_of(inFlight.begin(), inFlight.end(), [&](const auto& batch) { return noted(*batch); });
}

void Recorder::KeepNotesOfFinishedBatches() {
    GuestMemory::AssertGpuLockHeld("Recorder::KeepNotesOfFinishedBatches");
    finishedNotes = FinishedNotes{writeNoteCount, {}, {}};
}

void Recorder::DropNotesOfFinishedBatches() {
    GuestMemory::AssertGpuLockHeld("Recorder::DropNotesOfFinishedBatches");
    finishedNotes.reset();
}

void Recorder::keepFinishedNotes(const Batch& batch) {
    if (!finishedNotes.has_value()) return;
    try {
        for (auto index = batch.writes.size(); index != 0 && batch.writeNotes[index - 1] > finishedNotes->since; --index) finishedNotes->writes.push_back(batch.writes[index - 1]);
        for (auto list = batch.reachLists.rbegin(); list != batch.reachLists.rend() && list->note > finishedNotes->since; ++list) finishedNotes->reaches.push_back(list->ranges);
    } catch (const std::bad_alloc&) {
        finishedNotes.reset();
    }
}

bool Recorder::UnwrittenSinceKept(std::uint64_t address, std::size_t bytes, std::uint64_t note) const {
    if (!finishedNotes.has_value() || finishedNotes->since > note || WriteNotedSince(address, bytes, note)) return false;
    const auto end = address + bytes;
    return std::ranges::none_of(finishedNotes->writes, [&](const auto& write) { return address < write.second && write.first < end; }) && std::ranges::none_of(finishedNotes->reaches, [&](const auto& ranges) { return ReachesInto(*ranges, address, end); });
}

bool Recorder::PendingWritesUnordered(std::uint64_t address, std::size_t bytes) {
    const auto& order = readOrder;
    if (bytes == 0 || order.queue == UnknownWriter) return false;
    const auto count = [](std::atomic<std::uint64_t> OrderedReadCounters::* counter) {
        if (DrawProfiled()) CountOrderedRead(counter);
    };
    if (!NoUnlandedStore(address, bytes)) {
        count(&OrderedReadCounters::unlanded);
        return false;
    }
    const auto end = address + bytes;
    {
        auto& index = OrderedWriteIndex();
        std::lock_guard lock(index.mutex);
        const bool waits = index.AnyOverlapping(address, end, [&](const OrderedWriteKey& key, const OrderedWriteBatches& batches) {
            for (const auto& [batch, note] : batches) {
                const auto kind = ClassifyWriter(key.writer, note, order);
                if (kind == WriterKind::ForeignUnordered) continue;
                count(kind == WriterKind::Unknown ? &OrderedReadCounters::unknown : kind == WriterKind::Own ? &OrderedReadCounters::own : &OrderedReadCounters::ordered);
                return true;
            }
            return false;
        });
        if (waits) return false;
    }
    count(&OrderedReadCounters::unordered);
    return true;
}

bool Recorder::ForeignUnorderedOnly(std::span<const PendingWrite> writes, std::uint64_t address, std::size_t bytes, const ReadOrder& order) const {
    if (bytes == 0 || writes.empty() || order.queue == UnknownWriter || activeRecorder != this) return false;
    if (!NoUnlandedStore(address, bytes)) return false;
    return std::all_of(writes.begin(), writes.end(), [&](const PendingWrite& write) { return ClassifyWriter(write.queue, write.note, order) == WriterKind::ForeignUnordered; });
}

std::size_t Recorder::OrderedWriteEntriesForTest() {
    auto& index = OrderedWriteIndex();
    std::lock_guard lock(index.mutex);
    return index.narrow.size() + index.wide.size() + index.byBatch.size();
}

std::array<bool, 5> Recorder::PendingWriterKinds(std::uint64_t address, std::size_t bytes, const ReadOrder& order) const {
    static_assert(static_cast<std::size_t>(WriterKind::Count) == 5);
    std::array<bool, 5> kinds{};
    const auto end = address + bytes;
    const auto scan = [&](const Batch& batch) {
        if (&batch != open.get() && gpuDone(batch)) return;
        for (std::size_t index = 0; index < batch.writes.size(); ++index) {
            if (address >= batch.writes[index].second || batch.writes[index].first >= end) continue;
            auto kind = ClassifyWriter(batch.writeQueues[index], batch.writeNotes[index], order);
            if (kind == WriterKind::Own && batch.writeValues[index] == ReachValue) kind = WriterKind::OwnReach;
            kinds[static_cast<std::size_t>(kind)] = true;
        }
        for (const auto& list : batch.reachLists) {
            if (!ReachesInto(*list.ranges, address, end)) continue;
            const auto kind = ClassifyWriter(list.queue, list.note, order);
            kinds[static_cast<std::size_t>(kind == WriterKind::Own ? WriterKind::OwnReach : kind)] = true;
        }
    };
    if (open != nullptr) scan(*open);
    for (const auto& batch : inFlight) scan(*batch);
    return kinds;
}

bool Recorder::PendingStoreOverlaps(std::uint64_t address, std::size_t bytes) const {
    if (bytes == 0) return false;
    if (published != nullptr && !SnapshotOverlaps(published.get(), address, bytes)) return false;
    const auto end = address + bytes;
    const auto stores = [&](const Batch& batch) {
        for (std::size_t index = 0; index < batch.writes.size(); ++index) {
            if (batch.writeValues[index] != ReachValue && address < batch.writes[index].second && batch.writes[index].first < end) return true;
        }
        return false;
    };
    if (open != nullptr && stores(*open)) return true;
    return std::any_of(inFlight.begin(), inFlight.end(), [&](const auto& batch) { return stores(*batch); });
}

bool Recorder::UnsafeReachSkip() {
    return UnsafeSkipReachWaits();
}

bool Recorder::PendingReachOverlaps(std::uint64_t address, std::size_t bytes) const {
    if (bytes == 0) return false;
    if (published != nullptr && !SnapshotOverlaps(published.get(), address, bytes)) return false;
    const auto end = address + bytes;
    const auto reached = [&](const Batch& batch) {
        for (std::size_t index = 0; index < batch.writes.size(); ++index) {
            if (batch.writeValues[index] == ReachValue && address < batch.writes[index].second && batch.writes[index].first < end) return true;
        }
        return reaches(batch, address, end);
    };
    if (open != nullptr && reached(*open)) return true;
    return std::any_of(inFlight.begin(), inFlight.end(), [&](const auto& batch) { return reached(*batch); });
}

bool Recorder::OpenWriteOverlaps(std::uint64_t address, std::size_t bytes) const {
    return bytes != 0 && open != nullptr && overlaps(*open, address, address + bytes);
}

std::uint64_t Recorder::PendingWriterSerial(std::uint64_t address, std::size_t bytes) const {
    if (bytes == 0) return 0;
    const auto end = address + bytes;
    const auto writes = [&](const Batch& batch) { return overlaps(batch, address, end) || readOverlap(batch, address, end, ReadKind::AddressBased).has_value(); };
    if (open != nullptr && writes(*open)) return OpenSerial();
    for (auto it = inFlight.rbegin(); it != inFlight.rend(); ++it) {
        if (writes(**it)) return (*it)->serial;
    }
    return 0;
}

std::uint64_t Recorder::PendingWriterSerial(std::uint64_t address, std::size_t bytes, std::span<const std::uint64_t> exceptNotes) const {
    if (exceptNotes.empty()) return PendingWriterSerial(address, bytes);
    if (bytes == 0) return 0;
    const auto end = address + bytes;
    const auto writes = [&](const Batch& batch) {
        for (std::size_t index = 0; index < batch.writes.size(); ++index) {
            const auto& [begin, finish] = batch.writes[index];
            if (address >= finish || begin >= end) continue;
            if (index < batch.writeNotes.size() && std::find(exceptNotes.begin(), exceptNotes.end(), batch.writeNotes[index]) != exceptNotes.end()) continue;
            return true;
        }
        for (const auto& list : batch.reachLists) {
            if (std::find(exceptNotes.begin(), exceptNotes.end(), list.note) == exceptNotes.end() && ReachesInto(*list.ranges, address, end)) return true;
        }
        return readOverlap(batch, address, end, ReadKind::AddressBased).has_value();
    };
    if (open != nullptr && writes(*open)) return OpenSerial();
    for (auto it = inFlight.rbegin(); it != inFlight.rend(); ++it) {
        if (writes(**it)) return (*it)->serial;
    }
    return 0;
}

std::uint64_t Recorder::PendingLeaseSerial(std::uint64_t address, std::size_t bytes) const {
    if (bytes == 0) return 0;
    const auto end = address + bytes;
    const auto leases = [&](const Batch& batch) { return readOverlap(batch, address, end, ReadKind::AddressBased).has_value(); };
    if (open != nullptr && leases(*open)) return OpenSerial();
    for (auto it = inFlight.rbegin(); it != inFlight.rend(); ++it) {
        if (leases(**it)) return (*it)->serial;
    }
    return 0;
}

bool Recorder::signaled(const Batch& batch) const {
    return batch.submitted && gpuDone(batch);
}

std::uint64_t Recorder::readTimeline() const {
    std::uint64_t value = 0;
    if (function(getSemaphoreCounterValue, "vkGetSemaphoreCounterValueKHR")(context.device, timeline, &value) == VK_SUCCESS && value > reachedSerial) reachedSerial = value;
    return reachedSerial;
}

bool Recorder::SubmittedWorkRunning() const {
    if (inFlight.empty()) return false;
    return !gpuDone(*inFlight.back());
}

bool Recorder::gpuDone(const Batch& batch) const {
    if (!fenceless) return fenceStatus(batch.fence) == VK_SUCCESS;
    return batch.serial != 0 && (batch.serial <= reachedSerial || batch.serial <= readTimeline());
}

bool Recorder::PendingWriteSettled(std::uint64_t address, std::size_t bytes) const {
    if (bytes == 0) return true;
    const auto end = address + bytes;
    if (open != nullptr && overlaps(*open, address, end)) return false;
    for (const auto& batch : inFlight) {
        if (overlaps(*batch, address, end) && !signaled(*batch)) return false;
    }
    return true;
}

std::vector<std::uint64_t> Recorder::StampedNotesSince(std::uint64_t note) const {
    std::vector<std::uint64_t> notes;
    const auto collect = [&](const Batch& batch) {
        for (const auto stamped : batch.stampedNotes) {
            if (stamped > note) notes.push_back(stamped);
        }
    };
    for (const auto& batch : inFlight) collect(*batch);
    if (open != nullptr) collect(*open);
    return notes;
}

std::uint64_t Recorder::LastWriteNote(std::uint64_t address, std::size_t bytes) const {
    if (open == nullptr || open->writes.empty() || open->writeNotes.size() != open->writes.size()) return 0;
    if (open->writes.back() != std::pair<std::uint64_t, std::uint64_t>{address, address + bytes}) return 0;
    return open->writeNotes.back() == writeNoteCount ? writeNoteCount : 0;
}

std::uint64_t Recorder::NewestWriteNote(std::uint64_t address, std::size_t bytes) const {
    return newestNote(address, bytes, true);
}

std::uint64_t Recorder::NewestStoreNote(std::uint64_t address, std::size_t bytes) const {
    return newestNote(address, bytes, false);
}

std::uint64_t Recorder::newestNote(std::uint64_t address, std::size_t bytes, bool reach) const {
    if (bytes == 0) return 0;
    const auto end = address + bytes;
    std::uint64_t newest = 0;
    const auto scan = [&](const Batch& batch) {
        for (std::size_t i = 0; i < batch.writes.size(); ++i) {
            if ((reach || batch.writeValues[i] != ReachValue) && address < batch.writes[i].second && batch.writes[i].first < end) newest = std::max(newest, batch.writeNotes[i]);
        }
        if (!reach) return;
        for (const auto& list : batch.reachLists) {
            if (list.note > newest && ReachesInto(*list.ranges, address, end)) newest = list.note;
        }
    };
    if (open != nullptr) scan(*open);
    for (const auto& batch : inFlight) scan(*batch);
    return newest;
}

std::vector<Recorder::PendingWrite> Recorder::PendingWritesOver(std::uint64_t address, std::size_t bytes) const {
    std::vector<PendingWrite> found;
    if (bytes == 0) return found;
    const auto end = address + bytes;
    const auto scan = [&](const Batch& batch) {
        std::optional<bool> done;
        auto list = batch.reachLists.begin();
        const auto addReachedBefore = [&](std::size_t position) {
            for (; list != batch.reachLists.end() && list->position <= position; ++list) {
                for (const auto& [begin, finish] : ReachedPart(*list->ranges, address, end)) {
                    if (!done.has_value()) done = &batch != open.get() && gpuDone(batch);
                    found.push_back({begin, finish, list->note, ReachValue, -1, list->queue, HookSyncProfiled() ? list->source : WriterSource{}, *done});
                }
            }
        };
        for (std::size_t i = 0; i < batch.writes.size(); ++i) {
            addReachedBefore(i);
            if (address >= batch.writes[i].second || batch.writes[i].first >= end) continue;
            if (!done.has_value()) done = &batch != open.get() && gpuDone(batch);
            found.push_back({batch.writes[i].first, batch.writes[i].second, batch.writeNotes[i], batch.writeValues[i], batch.writeWords[i], batch.writeQueues[i], i < batch.writeSources.size() ? batch.writeSources[i] : WriterSource{}, *done});
        }
        addReachedBefore(batch.writes.size());
    };
    if (open != nullptr) scan(*open);
    for (const auto& batch : inFlight) scan(*batch);
    return found;
}

void Recorder::PendingWriteRanges(std::vector<std::pair<std::uint64_t, std::uint64_t>>& ranges) const {
    ranges.clear();
    std::vector<const ReadList*> lists;
    if (open != nullptr) appendWrites(*open, lists, ranges);
    for (const auto& batch : inFlight) appendWrites(*batch, lists, ranges);
}

bool Recorder::ReadTracking() {
    return ReadTrackingEnabled();
}

void Recorder::NotePendingRead(std::uint64_t address, std::size_t bytes, ReadKind kind) {
    CaptureTrace::Log("buffer-read batch=%llu address=%llx bytes=%zu kind=%d", static_cast<unsigned long long>(submissions + 1), static_cast<unsigned long long>(address), bytes, static_cast<int>(kind));
    if (bytes != 0) {
        const std::array<std::pair<std::uint64_t, std::uint64_t>, 1> range{{{address, address + bytes}}};
        GuestBufferMemory::ObserveGpuReads(range, static_cast<std::uint8_t>(kind));
    }
    if (bytes == 0 || !ReadTrackingEnabled()) return;
    ensureOpen();
    open->reads.push_back({address, address + bytes, kind});
    readsNoted.Add(1);
}

void Recorder::NotePendingReads(std::span<const std::pair<std::uint64_t, std::uint64_t>> ranges, ReadKind kind) {
    GuestBufferMemory::ObserveGpuReads(ranges, static_cast<std::uint8_t>(kind));
    if (ranges.empty() || !ReadTrackingEnabled()) return;
    ensureOpen();
    for (const auto& [begin, end] : ranges) {
        CaptureTrace::Log("buffer-read batch=%llu address=%llx bytes=%llu kind=%d", static_cast<unsigned long long>(submissions + 1), static_cast<unsigned long long>(begin), static_cast<unsigned long long>(end - begin), static_cast<int>(kind));
        if (end > begin) open->reads.push_back({begin, end, kind});
    }
    readsNoted.Add(ranges.size());
}

void Recorder::NotePendingReadsOwned(ReadList ranges, ReadKind kind) {
    if (!RuntimeSwitches::Set(RuntimeSwitch::LazyReadNotes) || CaptureTrace::Enabled() || FlipReadCheck()) {
        NotePendingReads(ranges, kind);
        return;
    }
    GuestBufferMemory::ObserveGpuReads(ranges, static_cast<std::uint8_t>(kind));
    if (ranges.empty() || !ReadTrackingEnabled()) return;
    ensureOpen();
    readsNoted.Add(ranges.size());
    ownedReadLists.Add(1);
    open->readLists.push_back({std::make_shared<const ReadList>(std::move(ranges)), open->reads.size(), kind, false});
}

bool Recorder::ValidReadList(const ReadList& ranges) {
    for (std::size_t index = 0; index < ranges.size(); ++index) {
        if (ranges[index].second <= ranges[index].first) return false;
        if (index != 0 && ranges[index].first < ranges[index - 1].second) return false;
    }
    return true;
}

void Recorder::NotePendingReadList(std::shared_ptr<const ReadList> ranges, ReadKind kind) {
    if (ranges == nullptr || ranges->empty()) return;
    if (CaptureTrace::Enabled() || FlipReadCheck()) {
        if (ReadTrackingEnabled()) NotePendingReads(*ranges, kind);
        return;
    }
    GuestBufferMemory::ObserveGpuReads(*ranges, static_cast<std::uint8_t>(kind));
    if (!ReadTrackingEnabled()) return;
    ensureOpen();
    readsNoted.Add(ranges->size());
    for (const auto& note : open->readLists) {
        if (note.ranges == ranges && note.kind == kind) return;
    }
    open->readLists.push_back({std::move(ranges), open->reads.size(), kind});
}

std::optional<Recorder::ReadKind> Recorder::readOverlap(const Batch& batch, std::uint64_t address, std::uint64_t end, std::optional<ReadKind> only) {
    const auto listOverlaps = [&](const Batch::ReadListNote& note) {
        if (only.has_value() && note.kind != *only) return false;
        const auto& list = *note.ranges;
        if (!note.ordered) return std::any_of(list.begin(), list.end(), [&](const auto& range) { return address < range.second && range.first < end; });
        const auto found = std::partition_point(list.begin(), list.end(), [&](const auto& range) { return range.second <= address; });
        return found != list.end() && found->first < end;
    };
    std::size_t next = 0;
    for (std::size_t index = 0; index < batch.reads.size(); ++index) {
        for (; next < batch.readLists.size() && batch.readLists[next].position == index; ++next) {
            if (listOverlaps(batch.readLists[next])) return batch.readLists[next].kind;
        }
        const auto& read = batch.reads[index];
        if ((!only.has_value() || read.kind == *only) && address < read.end && read.begin < end) return read.kind;
    }
    for (; next < batch.readLists.size(); ++next) {
        if (listOverlaps(batch.readLists[next])) return batch.readLists[next].kind;
    }
    return std::nullopt;
}

std::vector<std::pair<std::uint64_t, std::uint64_t>> Recorder::notedReads(const Batch& batch) {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> result;
    std::size_t next = 0;
    const auto expand = [&](std::size_t position) {
        for (; next < batch.readLists.size() && batch.readLists[next].position == position; ++next) result.insert(result.end(), batch.readLists[next].ranges->begin(), batch.readLists[next].ranges->end());
    };
    for (std::size_t index = 0; index < batch.reads.size(); ++index) {
        expand(index);
        result.emplace_back(batch.reads[index].begin, batch.reads[index].end);
    }
    expand(batch.reads.size());
    return result;
}

bool Recorder::PendingReadOverlaps(std::uint64_t address, std::size_t bytes, bool ignoreSignaled) const {
    if (bytes == 0) return false;
    readQueries.Add(1);
    const auto end = address + bytes;
    if (open != nullptr) {
        if (const auto kind = readOverlap(*open, address, end)) {
            readHits[static_cast<std::size_t>(*kind)].Add(1);
            return true;
        }
    }
    // Newest first: the batch most likely still running decides without a status query per batch.
    for (auto it = inFlight.rbegin(); it != inFlight.rend(); ++it) {
        const auto kind = readOverlap(**it, address, end);
        if (!kind.has_value()) continue;
        if (ignoreSignaled && signaled(**it)) {
            readStaleIgnored.Add(1);
            continue;
        }
        readHits[static_cast<std::size_t>(*kind)].Add(1);
        return true;
    }
    return false;
}

std::optional<Recorder::PendingReadInfo> Recorder::DescribePendingRead(std::uint64_t address, std::size_t bytes) const {
    if (bytes == 0) return std::nullopt;
    const auto end = address + bytes;
    if (open != nullptr) {
        if (const auto kind = readOverlap(*open, address, end)) return PendingReadInfo{submissions + 1, open->queue, *kind, true, false};
    }
    for (auto it = inFlight.rbegin(); it != inFlight.rend(); ++it) {
        if (const auto kind = readOverlap(**it, address, end)) return PendingReadInfo{(*it)->serial, (*it)->queue, *kind, false, signaled(**it)};
    }
    return std::nullopt;
}

Recorder::ReadStatistics Recorder::ReadCounts() {
    ReadStatistics counts{readsNoted.Sum(), readQueries.Sum(), readStaleIgnored.Sum(), ownedReadLists.Sum(), {}};
    for (std::size_t kind = 0; kind < ReadKinds; ++kind) counts.hits[kind] = readHits[kind].Sum();
    return counts;
}

std::optional<Recorder::PendingWriteInfo> Recorder::DescribePendingWrite(std::uint64_t address, std::size_t bytes) const {
    if (bytes == 0) return std::nullopt;
    const auto end = address + bytes;
    // The same choice SyncThrough makes: the open batch forces a full Sync, otherwise the newest
    // overlapping in-flight batch is the target. Of that batch's ranges the first overlapping one
    // is reported (a dispatch notes each written V# once, so it is the range the access hit).
    const auto firstOverlap = [&](const Batch& batch) { return firstWriteOver(batch, address, end); };
    // With SyncThrough disabled every hit is a full Sync: the open batch (if any) is submitted and
    // everything in flight finishes, whichever batch noted the range.
    const bool syncAll = !SyncThroughEnabled();
    const auto allBatches = inFlight.size() + (open != nullptr ? 1 : 0);
    if (open != nullptr) {
        if (const auto* range = firstOverlap(*open)) return PendingWriteInfo{submissions + 1, true, false, range->first, range->second, inFlight.size() + 1};
    }
    std::size_t finished = inFlight.size();
    for (auto it = inFlight.rbegin(); it != inFlight.rend(); ++it, --finished) {
        const auto* range = firstOverlap(**it);
        if (range == nullptr) continue;
        // In flight means submitted, so the fence is live; signaled = the GPU already ran it.
        const bool signaled = gpuDone(**it);
        if (syncAll) return PendingWriteInfo{submissions + (open != nullptr ? 1 : 0), open != nullptr, signaled, range->first, range->second, allBatches};
        return PendingWriteInfo{(*it)->serial, false, signaled, range->first, range->second, finished};
    }
    return std::nullopt;
}

Recorder::PendingNotes Recorder::DescribePendingNotes(std::uint64_t address, std::size_t bytes) const {
    PendingNotes notes;
    if (bytes == 0) return notes;
    const auto end = address + bytes;
    const auto scan = [&](const Batch& batch) {
        std::uint32_t kinds = 0;
        auto list = batch.reachLists.rbegin();
        const auto addReachedFrom = [&](std::size_t position) {
            for (; list != batch.reachLists.rend() && list->position >= position; ++list) {
                const auto part = ReachedPart(*list->ranges, address, end);
                if (part.empty()) continue;
                if (notes.waitedFor == 0 && kinds == 0) {
                    notes.source = HookSyncProfiled() ? list->source : WriterSource{};
                    notes.sourceBytes = part.back().second - part.back().first;
                    notes.copySource = 0;
                }
                kinds |= ReachNote;
            }
        };
        for (std::size_t index = batch.writes.size(); index-- > 0;) {
            addReachedFrom(index + 1);
            const auto& [begin, finish] = batch.writes[index];
            if (address >= finish || begin >= end) continue;
            const auto source = index < batch.writeSources.size() ? batch.writeSources[index] : WriterSource{};
            const auto kind = batch.writeValues[index] == ReachValue ? ReachNote : batch.writeValues[index] >= 0 || batch.writeWords[index] >= 0 ? FillNote : source.shader ? ElementNote : OtherNote;
            if (notes.waitedFor == 0 && (kinds == 0 || (kinds == ReachNote && kind != ReachNote))) {
                notes.source = source;
                notes.sourceBytes = finish - begin;
                notes.copySource = source.origin == NoteOrigin::Copy ? std::exchange(notes.source.program, 0) : 0;
            }
            kinds |= kind;
        }
        addReachedFrom(0);
        if (notes.waitedFor == 0) notes.waitedFor = kinds;
        else notes.older |= kinds;
    };
    if (open != nullptr) scan(*open);
    for (auto batch = inFlight.rbegin(); batch != inFlight.rend(); ++batch) {
        if (notes.waitedFor == 0 || !gpuDone(**batch)) scan(**batch);
    }
    return notes;
}

bool Recorder::HasCompletions() const {
    if (open != nullptr && !open->completions.empty()) return true;
    for (const auto& batch : inFlight) {
        if (!batch->completions.empty()) return true;
    }
    return false;
}

void Recorder::noteLabelOn(Batch& batch, std::uint64_t address, std::span<const std::byte> bytes, std::uint64_t stamp, std::uint32_t queue, bool behindCompletion) {
    // One entry per dword; a label overlapping older entries (a 4-byte store inside an 8-byte one or
    // the reverse) replaces exactly the dwords it stores, so a lookup composes what memory will hold.
    std::lock_guard tableLock(labelTableMutex);
    for (std::size_t offset = 0; offset + 4 <= bytes.size(); offset += 4) {
        std::uint32_t value = 0;
        std::memcpy(&value, bytes.data() + offset, 4);
        const auto dword = address + offset;
        bool overPending = false;
        if (PendingWriteOverlaps(dword, 4)) {
            const auto previous = labels.find(dword);
            overPending = previous == labels.end() || previous->second.batch == nullptr || previous->second.overwritten || previous->second.overPending;
        }
        labels.insert_or_assign(dword, LabelEntry{value, queue, stamp, &batch, 0, false, behindCompletion, overPending});
        labelInsertions.store(labelInsertions.load(std::memory_order_relaxed) + 1, std::memory_order_release);
        batch.labelDwords.push_back(dword);
        LabelGroupDwords().emplace_back(dword, stamp);
    }
    recordedLabels.store(labels.size(), std::memory_order_relaxed);
}

void Recorder::markBehindCompletion(const Batch& batch, std::uint64_t begin, std::uint64_t end) {
    std::lock_guard tableLock(labelTableMutex);
    for (auto it = labels.lower_bound(begin); it != labels.end() && it->first < end; ++it) {
        if (it->second.batch == &batch) it->second.behindCompletion = true;
    }
}

void Recorder::NoteLabel(std::uint64_t address, std::span<const std::byte> bytes, std::uint64_t stamp, std::uint32_t queue) {
    ensureOpen();
    // The table entry before the write note: the note bumps the write generation a poller
    // watches, and a poller that sees the bump then finds the label without the GPU mutex.
    const bool tabled = bytes.size() <= LabelTableBytes;
    if (tabled) {
        noteLabelOn(*open, address, bytes, stamp, queue);
    } else {
        std::lock_guard tableLock(labelTableMutex);
        labels.erase(labels.lower_bound(address), labels.lower_bound(address + bytes.size()));
        recordedLabels.store(labels.size(), std::memory_order_relaxed);
        open->wideLabels.push_back(wideLabels.emplace(address, WideLabel{address + bytes.size(), {bytes.begin(), bytes.end()}, ++wideLabelSequence, false, open.get()}));
        wideLabelBytes = std::max<std::uint64_t>(wideLabelBytes, bytes.size());
        labelInsertions.store(labelInsertions.load(std::memory_order_relaxed) + 1, std::memory_order_release);
        recordedWideLabels.store(wideLabels.size(), std::memory_order_relaxed);
    }
    if (activeRecorder == this && pendingLabelSince.load(std::memory_order_relaxed) == NoPendingLabel) {
        pendingLabelSince.store(std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_release);
    }
    noteWriteOn(*open, address, bytes.size(), true);
}

std::optional<Recorder::LabelHit> Recorder::PendingLabel(std::uint64_t address, std::size_t bytes, std::uint64_t afterStamp, LabelRefusal* refusal) const {
    // Under the GPU mutex; the table mutex is taken too so this one path serves both lock regimes.
    std::lock_guard tableLock(labelTableMutex);
    return lookupLabel(address, bytes, afterStamp, refusal);
}

std::size_t Recorder::PendingLabels() const {
    std::lock_guard tableLock(labelTableMutex);
    return labels.size();
}

bool Recorder::PendingLabelIn(std::uint64_t address, std::size_t bytes) const {
    std::lock_guard tableLock(labelTableMutex);
    return pendingLabelInLocked(address, bytes);
}

bool Recorder::pendingLabelInLocked(std::uint64_t address, std::size_t bytes) const {
    if (bytes == 0) return false;
    const auto end = address + bytes;
    if (const auto first = labels.lower_bound(address); first != labels.end() && first->first < end) return true;
    if (wideLabelInLocked(address, bytes)) return true;
    // A queued label of another queue is unordered against the caller on hardware (nothing that
    // queue recorded could have satisfied a wait yet); it is still reported, since the table mutex
    // is held anyway and a caller deciding a CPU store wants the conservative answer.
    if (const auto first = queuedLabels.lower_bound(address); first != queuedLabels.end() && first->first < end) return true;
    return false;
}

bool Recorder::CompletionLabelIn(std::uint64_t address, std::size_t bytes) const {
    std::lock_guard tableLock(labelTableMutex);
    if (bytes == 0) return false;
    const auto end = address + bytes;
    for (auto it = labels.lower_bound(address); it != labels.end() && it->first < end; ++it) {
        if (it->second.behindCompletion) return true;
    }
    if (const auto first = queuedLabels.lower_bound(address); first != queuedLabels.end() && first->first < end) return true;
    return false;
}

std::optional<Recorder::LabelHit> Recorder::lookupLabel(std::uint64_t address, std::size_t bytes, std::uint64_t afterStamp, LabelRefusal* refusal) const {
    if (refusal != nullptr) *refusal = LabelRefusal::None;
    if ((labels.empty() && queuedLabels.empty()) || (bytes != 4 && bytes != 8) || address % 4 != 0) return std::nullopt;
    LabelHit hit{0, 0, 0, false, std::numeric_limits<std::uint64_t>::max()};
    bool queued = false;
    bool candidate = false;
    const auto tag = GuestMemory::GpuLockThreadTag();
    const auto refuse = [&](LabelRefusal reason, std::uint64_t LateStatistics::*counter, const LabelEntry& entry) {
        if (refusal != nullptr) *refusal = entry.behindCompletion ? LabelRefusal::BehindCompletion : reason;
        if (counter != nullptr) ++(lateCounts.*counter);
        return std::nullopt;
    };
    for (std::size_t offset = 0; offset < bytes; offset += 4) {
        const auto dword = address + offset;
        const LabelEntry* entry = nullptr;
        // A queued label is only good for its own queue's wait (see NoteQueuedLabel), where it is
        // that queue's newest store of the dword; everyone else sees the recorded entry.
        if (const auto own = queuedLabels.find(dword); own != queuedLabels.end() && own->second.queue == tag) {
            entry = &own->second;
            queued = true;
        } else if (const auto found = labels.find(dword); found != labels.end()) {
            entry = &found->second;
            if (entry->batch == nullptr) {
                if (entry->queue != tag) return std::nullopt;
                queued = true;
            }
        }
        if (entry == nullptr) return std::nullopt;
        if (entry->stamp <= afterStamp) {
            // The late rule (see NoteLabel): counted in both modes, so a control run shows the population.
            if (!candidate) ++lateCounts.candidates;
            candidate = true;
            if (!LateTrustEnabled()) return refuse(LabelRefusal::TrustOff, nullptr, *entry);
            if (entry->batch == nullptr) return refuse(LabelRefusal::Queued, &LateStatistics::queued, *entry);
            if (entry->overwritten) return refuse(LabelRefusal::Overwritten, &LateStatistics::overwritten, *entry);
            if (entry->generation == 0) return refuse(LabelRefusal::Unclosed, &LateStatistics::unclosed, *entry);
            hit.late = true;
            hit.generation = std::min(hit.generation, entry->generation);
        }
        hit.value |= static_cast<std::uint64_t>(entry->value) << (offset * 8u);
        if (offset == 0) {
            hit.queue = entry->queue;
            hit.stamp = entry->stamp;
        }
    }
    if (!hit.late) hit.generation = 0;
    if (queued) queuedLabelHits.fetch_add(1, std::memory_order_relaxed);
    return hit;
}

bool Recorder::unsignaled(std::uint64_t serial) const {
    for (const auto& batch : inFlight) {
        if (batch->serial == serial) return !gpuDone(*batch);
    }
    return false;
}

void Recorder::AfterCompletions(std::uint64_t address, std::span<const std::byte> bytes, std::uint64_t stamp, std::uint32_t queue, bool storedOnGpu) {
    Require(open != nullptr || !inFlight.empty(), "no batch to append a completion label to");
    Batch& batch = open != nullptr ? *open : *inFlight.back();
    std::vector<std::byte> copy(bytes.begin(), bytes.end());
    // The store bypasses the flush hook: it runs inside finish() under the mutex, and the hook would
    // find this very range noted (or a later label to it) and sync re-entrantly. Stamped like every
    // driver store so a collect memoized for the packet sees it.
    static const bool always = std::getenv("APS5_LABEL_STORE_ALWAYS") != nullptr;
    const auto sequence = [&] {
        std::lock_guard ringLock(writtenBackMutex);
        return writtenBackSequence;
    }();
    batch.completions.push_back([this, address, copy = std::move(copy), sequence, storedOnGpu] {
        if (storedOnGpu && !always && !writtenBackSince(sequence, address, address + copy.size())) {
            completionStoresSkipped.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        completionStoresRun.fetch_add(1, std::memory_order_relaxed);
        GuestMemory::CheckRange(reinterpret_cast<const void*>(address), copy.size(), 4, true);
        GuestMemory::StoreOwnBytes(address, copy);
    });
    // Counted per batch and counted down when the batch finishes, on every exit path of finish()
    // (a label whose range became unmapped is reported there, and a lost device throws before the
    // completions run): a label that will never land must not leave the workers reaping forever.
    // One stored on the GPU already needs no reap unless a write-back overlaps it (the store above
    // is skipped otherwise), so it enters the count at that write-back (NoteWrittenBack).
    const bool behindCompletion = !(storedOnGpu && !always && !CountAllCompletionLabels());
    if (!behindCompletion) {
        batch.completionLabelRanges.push_back({address, address + bytes.size(), false});
    } else {
        ++batch.completionLabelCount;
        completionLabels.fetch_add(1, std::memory_order_acq_rel);
        ++batch.completionStoreCount;
        completionStores.fetch_add(1, std::memory_order_acq_rel);
        GuestMemory::BreakProofs();
    }
    // The table entry before the write note: the note bumps the generation a poller watches, and a
    // poller that sees the bump then finds the label without the GPU mutex.
    noteLabelOn(batch, address, bytes, stamp, queue, behindCompletion);
    noteWriteOn(batch, address, bytes.size(), true);
    if (&batch == open.get() && activeRecorder == this && pendingLabelSince.load(std::memory_order_relaxed) == NoPendingLabel) {
        pendingLabelSince.store(std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_release);
    }
}

bool Recorder::AfterRecordedWork(std::function<void()> action) {
    if (Idle()) return false;
    Batch& batch = open != nullptr ? *open : *inFlight.back();
    batch.completions.push_back(std::move(action));
    ++batch.completionLabelCount;
    completionLabels.fetch_add(1, std::memory_order_acq_rel);
    if (&batch == open.get() && activeRecorder == this && pendingLabelSince.load(std::memory_order_relaxed) == NoPendingLabel) {
        pendingLabelSince.store(std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_release);
    }
    return true;
}

void Recorder::NoteWrittenBack(std::uint64_t address, std::size_t bytes) {
    Recorder* recorder = activeRecorder;
    if (recorder == nullptr || bytes == 0) return;
    GuestMemory::AssertGpuLockHeld("Recorder::NoteWrittenBack");
    const auto end = address + bytes;
    {
        std::lock_guard ringLock(recorder->writtenBackMutex);
        recorder->writtenBack.push_back({++recorder->writtenBackSequence, address, end});
        while (recorder->writtenBack.size() > 16384) recorder->writtenBack.pop_front();
    }
    if (recorder->recordedLabels.load(std::memory_order_relaxed) != 0 && recorder->PendingLabelIn(address, bytes)) writeBacksOverLabels.fetch_add(1, std::memory_order_relaxed);
    // The GPU-stored completion labels this write-back overlaps now need their completion store,
    // so they enter the pending count (once each; finish() subtracts the batch's count). Batches
    // in `finishing` run their own completions in the same finish(), so only open and in-flight
    // ones are scanned.
    const auto count = [&](Batch& batch) {
        for (auto& label : batch.completionLabelRanges) {
            if (label.counted || label.begin >= end || address >= label.end) continue;
            label.counted = true;
            ++batch.completionLabelCount;
            completionLabels.fetch_add(1, std::memory_order_acq_rel);
        GuestMemory::BreakProofs();
            completionLabelsCountedLate.fetch_add(1, std::memory_order_relaxed);
            ++batch.completionStoreCount;
            completionStores.fetch_add(1, std::memory_order_acq_rel);
            recorder->markBehindCompletion(batch, label.begin, label.end);
        }
    };
    if (recorder->open != nullptr) count(*recorder->open);
    for (auto& batch : recorder->inFlight) count(*batch);
}

void Recorder::NoteWrittenBack(std::span<const std::pair<std::uint64_t, std::uint64_t>> runs) {
    Recorder* recorder = activeRecorder;
    if (recorder == nullptr || runs.empty()) return;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> joined;
    {
        std::lock_guard tableLock(labelTableMutex);
        for (const auto& [begin, end] : runs) {
            if (!joined.empty() && (begin <= joined.back().second || !recorder->pendingLabelInLocked(joined.back().second, static_cast<std::size_t>(begin - joined.back().second)))) joined.back().second = std::max(joined.back().second, end);
            else joined.emplace_back(begin, end);
        }
    }
    for (const auto& [begin, end] : joined) NoteWrittenBack(begin, static_cast<std::size_t>(end - begin));
}

std::uint64_t Recorder::WriteBacksOverLabels() {
    return writeBacksOverLabels.load(std::memory_order_relaxed);
}

bool Recorder::writtenBackSince(std::uint64_t sequence, std::uint64_t begin, std::uint64_t end) {
    std::lock_guard ringLock(writtenBackMutex);
    if (writtenBack.empty() || writtenBack.back()[0] <= sequence) return false;
    if (writtenBack.front()[0] > sequence + 1) return true;
    for (auto it = writtenBack.rbegin(); it != writtenBack.rend() && (*it)[0] > sequence; ++it) {
        if ((*it)[1] < end && begin < (*it)[2]) return true;
    }
    return false;
}

namespace {

std::atomic<std::uint64_t> deferredFills{0};
std::atomic<std::uint64_t> ownerFills{0};
std::atomic<std::uint64_t> submitFills{0};

std::vector<std::shared_ptr<DeferredFill>>& ThreadFills() {
    struct ThreadFillsStorage {};
    return HostThreadLocal<std::vector<std::shared_ptr<DeferredFill>>, ThreadFillsStorage>();
}

}

bool DeferredFill::Run() {
    int expected = Pending;
    if (state.compare_exchange_strong(expected, Running, std::memory_order_acq_rel)) {
        try {
            work();
        } catch (...) {
            state.store(Failed, std::memory_order_release);
            throw;
        }
        work = nullptr;
        state.store(Finished, std::memory_order_release);
        return true;
    }
    for (int seen = expected; seen != Finished; seen = state.load(std::memory_order_acquire)) {
        if (seen == Failed) throw std::runtime_error("a deferred fill of recorded work failed on another thread");
        std::this_thread::yield();
    }
    return false;
}

bool Recorder::DeferredTableFills() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_BDA_TABLE_DEFERRED_FILL");
        return text != nullptr && text[0] != '\0' && text[0] != '0';
    }();
    return enabled;
}

void Recorder::DeferFill(std::shared_ptr<DeferredFill> fill) {
    GuestMemory::AssertGpuLockHeld("Recorder::DeferFill");
    if (fill == nullptr || fill->Done()) return;
    ensureOpen();
    open->fills.push_back(fill);
    ThreadFills().push_back(std::move(fill));
    deferredFills.fetch_add(1, std::memory_order_relaxed);
}

void Recorder::RunThreadFills() {
    auto& fills = ThreadFills();
    if (fills.empty()) return;
    auto taken = std::move(fills);
    fills.clear();
    for (const auto& fill : taken) {
        try {
            if (fill->Run()) ownerFills.fetch_add(1, std::memory_order_relaxed);
        } catch (...) {
        }
    }
}

Recorder::DeferredFillStatistics Recorder::DeferredFillCounts() {
    return {deferredFills.load(std::memory_order_relaxed), ownerFills.load(std::memory_order_relaxed), submitFills.load(std::memory_order_relaxed)};
}

void Recorder::runBatchFills(Batch& batch) {
    for (const auto& fill : batch.fills) {
        if (fill->Run()) submitFills.fetch_add(1, std::memory_order_relaxed);
    }
    batch.fills.clear();
}

void Recorder::HoldNextSubmit(VkSemaphore semaphore, std::uint64_t value) {
    submitHold = semaphore;
    submitHoldValue = value;
}

bool Recorder::SubmitHeld() const {
    return submitHold != VK_NULL_HANDLE || (heldSerial != 0 && unsignaled(heldSerial));
}

void Recorder::FailNextSubmitsForTest(unsigned count) {
    injectedSubmitFailures.store(count, std::memory_order_relaxed);
}

Recorder::QueueAccess::QueueAccess() {
    QueueMutex().lock();
    DrainUnlockedSubmits(DrainReason::QueueUse);
}

Recorder::QueueAccess::~QueueAccess() {
    QueueMutex().unlock();
}

bool Recorder::SubmitsUnlocked() {
    return RuntimeSwitches::Set(RuntimeSwitch::SubmitUnlocked);
}

void Recorder::FlushUnlockedSubmits() {
    if (unlockedSubmitsPending.load(std::memory_order_acquire) == 0) return;
    const std::lock_guard queueLock(QueueMutex());
    DrainUnlockedSubmits(DrainReason::Release);
}

void Recorder::settleUnlockedSubmitFailure() {
    if (timeline == VK_NULL_HANDLE || unlockedFailureCount.load(std::memory_order_acquire) == 0) return;
    UnlockedSubmitFailure failure;
    {
        const std::lock_guard queueLock(QueueMutex());
        std::lock_guard lock(unlockedSubmitsMutex);
        const auto found = std::find_if(unlockedFailures.begin(), unlockedFailures.end(), [&](const UnlockedSubmitFailure& entry) { return entry.timeline == timeline; });
        if (found == unlockedFailures.end()) return;
        failure = *found;
        unlockedFailures.erase(found);
        unlockedFailureCount.fetch_sub(1, std::memory_order_release);
        const auto removed = std::erase_if(unlockedSubmits, [&](const UnlockedSubmit& entry) { return entry.timeline == timeline; });
        unlockedSubmitsPending.fetch_sub(removed, std::memory_order_release);
        unlockedDropped.fetch_add(removed, std::memory_order_relaxed);
    }
    while (!inFlight.empty() && inFlight.back()->serial >= failure.serial) {
        auto batch = std::move(inFlight.back());
        inFlight.pop_back();
        uncountInFlight(*batch);
        discard(std::move(batch));
    }
    Check(failure.result, "vkQueueSubmit recorder");
}

void Recorder::SetDeviceLostHookForTest(std::function<void()> hook) {
    DeviceLostHook() = std::move(hook);
}

void Recorder::SettleUnlockedSubmits() {
    if (timeline == VK_NULL_HANDLE) return;
    DrainUnlockedSubmitsThrough(timeline, submissions);
    settleUnlockedSubmitFailure();
}

std::size_t Recorder::UnlockedSubmitsPending() {
    return unlockedSubmitsPending.load(std::memory_order_acquire);
}

Recorder::UnlockedSubmitStatistics Recorder::UnlockedSubmitCounts() {
    return {unlockedDeferred.load(std::memory_order_relaxed), unlockedOutside.load(std::memory_order_relaxed), unlockedUnderWait.load(std::memory_order_relaxed), unlockedUnderQueue.load(std::memory_order_relaxed), unlockedFailed.load(std::memory_order_relaxed), unlockedDropped.load(std::memory_order_relaxed), static_cast<double>(unlockedOutsideNs.load(std::memory_order_relaxed)) / 1e3, static_cast<double>(unlockedMaxNs.load(std::memory_order_relaxed)) / 1e3};
}

bool Recorder::SubmitsWhenIdle() {
    return RuntimeSwitches::Set(RuntimeSwitch::SubmitWhenIdle);
}

std::uint32_t Recorder::IdleSubmitCommands() {
    static const std::uint32_t commands = [] {
        const char* text = std::getenv("APS5_SUBMIT_WHEN_IDLE_COMMANDS");
        const auto value = text != nullptr ? std::strtoul(text, nullptr, 10) : 4ul;
        return static_cast<std::uint32_t>(std::clamp(value, 1ul, 1ul << 20));
    }();
    return commands;
}

void Recorder::CountCommand(VkCommandBuffer commands) {
    if (open != nullptr && open->commands == commands && open->commandCount++ == 0 && OpenWorkDeadline().count() != 0) open->firstCommandAt = std::chrono::steady_clock::now();
}

std::chrono::microseconds Recorder::OpenWorkDeadline() {
    static const std::chrono::microseconds deadline = [] {
        const char* text = std::getenv("APS5_SUBMIT_OPEN_WORK_US");
        if (text == nullptr || text[0] == '\0') return std::chrono::microseconds(0);
        char* end = nullptr;
        const auto value = std::strtoull(text, &end, 10);
        if (end == text || *end != '\0' || value > 1000000ull) throw std::runtime_error(std::string("APS5_SUBMIT_OPEN_WORK_US=") + text + ": expected a whole number of microseconds up to 1000000");
        return std::chrono::microseconds(value);
    }();
    return deadline;
}

bool Recorder::SubmitWhenIdle() {
    if (!SubmitsWhenIdle() || open == nullptr || open->commandCount < IdleSubmitCommands()) return false;
    if (!inFlight.empty() && !gpuDone(*inFlight.back())) {
        const auto deadline = OpenWorkDeadline();
        if (deadline.count() == 0 || std::chrono::steady_clock::now() - open->firstCommandAt < deadline) {
            idleBusyChecks.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        const auto commands = open->commandCount;
        Submit();
        overdueSubmits.fetch_add(1, std::memory_order_relaxed);
        overdueSubmitCommands.fetch_add(commands, std::memory_order_relaxed);
        return true;
    }
    const auto commands = open->commandCount;
    Submit();
    idleSubmits.fetch_add(1, std::memory_order_relaxed);
    idleSubmitCommands.fetch_add(commands, std::memory_order_relaxed);
    return true;
}

Recorder::IdleSubmitStatistics Recorder::IdleSubmitCounts() {
    return {idleSubmits.load(std::memory_order_relaxed), idleSubmitCommands.load(std::memory_order_relaxed), idleBusyChecks.load(std::memory_order_relaxed)};
}

void Recorder::Submit() {
    PerformanceTimer frameTiming("Recorder.Submit");
    // The work count is cleared even when nothing is open: the driver counts a dispatch after its
    // call returns (outside the mutex), so a submit by another thread in between leaves a stale
    // count behind, and the callers that act on it would otherwise take the mutex for nothing at
    // every packet or submission end until a real batch is next submitted.
    if (activeRecorder == this) workSinceSubmit.store(0, std::memory_order_relaxed);
    dropStaleHoldKept();
    if (open == nullptr) return;
    GuestMemory::AssertGpuLockHeld("Recorder::Submit");
    if (!open->fills.empty()) runBatchFills(*open);
    settleUnlockedSubmitFailure();
    flushDeferredDispatch();
    if (!open->keyStores.empty()) recordKeyStores(false);
    if (open->renderPass.open) endOpenRenderPass(PassBreak::NewBatch);
    const bool segments = segmentMode();
    if (!segments) {
        endSamples(*open);
        if (pendingSamples.size() >= SampleFoldCapacity) {
            foldSamples(*open, 0);
            capacityFolds.fetch_add(1, std::memory_order_relaxed);
        }
    }
    const bool hostReadCovered = (open->run.open || !open->run.queued.empty()) && closeStoreRun(true);
    if (segments && pendingSamples.size() >= SampleFoldCapacity) foldSegments();
    if (BarrierValidate()) validateBatchEnds.fetch_add(1, std::memory_order_relaxed);
    if (open->hostReadOwed && !hostReadCovered) {
        // A fence makes nothing visible to the host: a lean draw's writes (no download barrier of
        // its own) get the batch's one here.
        recordBarrier(open->commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
        CountBarriers(CommandClass::Draw);
    }
    GuestBufferMemory::CheckPageCoherenceAtSubmit(*this, open->commands);
    EndGpuTiming(open->batchTiming);
    if (open->timingRequests != 0) timingHighWater = std::max(open->timingRequests, timingHighWater - timingHighWater / 16u);
    if (!GpuTimingEnabled()) reportBarriers();
    if (FlipReadCheck()) {
        // A CPU write into a noted read after this collect (and so possibly before the GPU read
        // it) fails UnchangedSince at the presenter's check (VulkanDevice RetirePresents).
        for (const auto& [begin, end] : notedReads(*open)) open->readGeneration = std::max(open->readGeneration, GuestMemory::CollectWrites(begin, end - begin));
    }
    auto batch = std::move(open);
    setWriteOnlyHazards(false);
    struct DiscardUnsubmitted {
        Recorder& recorder;
        std::unique_ptr<Batch>& batch;
        ~DiscardUnsubmitted() {
            if (batch != nullptr && !batch->submitted) recorder.discard(std::move(batch));
        }
    } discardUnsubmitted{*this, batch};
    if (batch->prologue != VK_NULL_HANDLE) Check(function(endCommandBuffer, "vkEndCommandBuffer")(batch->prologue), "vkEndCommandBuffer recorder prologue");
    for (const auto& split : batch->writerSplits) {
        if (split.slot != VK_NULL_HANDLE) Check(function(endCommandBuffer, "vkEndCommandBuffer")(split.slot), "vkEndCommandBuffer recorder writer slot");
    }
    Check(function(endCommandBuffer, "vkEndCommandBuffer")(batch->commands), "vkEndCommandBuffer recorder");
    if (injectedSubmitFailures.load(std::memory_order_relaxed) != 0 && injectedSubmitFailures.fetch_sub(1, std::memory_order_relaxed) != 0) throw std::runtime_error("vkQueueSubmit recorder: injected failure");
    VkSubmitInfo submission{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    std::vector<VkCommandBuffer> submitted;
    if (batch->prologue != VK_NULL_HANDLE || !batch->writerSplits.empty()) {
        submitted.reserve(2u + batch->writerSplits.size() * 2u);
        if (batch->prologue != VK_NULL_HANDLE) submitted.push_back(batch->prologue);
        for (const auto& split : batch->writerSplits) {
            submitted.push_back(split.body);
            if (split.slot != VK_NULL_HANDLE) submitted.push_back(split.slot);
        }
        submitted.push_back(batch->commands);
    }
    submission.commandBufferCount = submitted.empty() ? 1u : static_cast<std::uint32_t>(submitted.size());
    submission.pCommandBuffers = submitted.empty() ? &batch->commands : submitted.data();
    // The timeline reaches this batch's serial when it completes (see WaitSerial).
    const std::uint64_t serial = submissions + 1;
    if (CheckpointMarkersEnabled() && batch->queue == 0 && batch->predictedSerial != 0) {
        Require(batch->predictedSerial == serial, "Recorder::Submit submit serial mismatch");
        try {
            if (const auto snapshot = GuestBufferMemory::TrySnapshotAddressSpace(); snapshot.has_value()) AgcDriver::SubmissionSnapshots::DeviceSnapshots().NoteSubmit(serial, snapshot->first, snapshot->second, AgcDriver::SubmitBracket{serial, CompletedThrough(), batch->firstToken, batch->lastToken});
        } catch (...) {
        }
    }
    std::string tokensStr = "[";
    for (std::size_t i = 0; i < batch->drawTraceTokens.size(); ++i) {
        if (i > 0) tokensStr += ",";
        tokensStr += std::to_string(batch->drawTraceTokens[i]);
    }
    tokensStr += "]";
    CaptureTrace::Log("submit batch=%llu tokens=%s", static_cast<unsigned long long>(serial), tokensStr.c_str());
    VkTimelineSemaphoreSubmitInfoKHR timelineInfo{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO_KHR};
    const VkSemaphore hold = std::exchange(submitHold, VK_NULL_HANDLE);
    const std::uint64_t holdValue = submitHoldValue;
    VkPipelineStageFlags holdStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    if (hold != VK_NULL_HANDLE) {
        submission.waitSemaphoreCount = 1;
        submission.pWaitSemaphores = &hold;
        submission.pWaitDstStageMask = &holdStage;
        timelineInfo.waitSemaphoreValueCount = 1;
        timelineInfo.pWaitSemaphoreValues = &holdValue;
    }
    if (timeline != VK_NULL_HANDLE) {
        timelineInfo.signalSemaphoreValueCount = 1;
        timelineInfo.pSignalSemaphoreValues = &serial;
        submission.signalSemaphoreCount = 1;
        submission.pSignalSemaphores = &timeline;
    }
    if (hold != VK_NULL_HANDLE || timeline != VK_NULL_HANDLE) submission.pNext = &timelineInfo;
    DestroyDeferredAtIdle(context);
    const auto submitStart = std::chrono::steady_clock::now();
    const bool deferSubmit = timeline != VK_NULL_HANDLE && SubmitsUnlocked() && GuestMemory::GpuMutex().HeldByThisThread();
    if (deferSubmit) {
        UnlockedSubmit entry;
        entry.queue = context.queue;
        entry.submit = function(queueSubmit, "vkQueueSubmit");
        entry.device = context.device;
        entry.waitIdle = context.Function<PFN_vkDeviceWaitIdle>("vkDeviceWaitIdle");
        entry.commands = batch->commands;
        entry.fence = batch->fence;
        entry.timeline = timeline;
        entry.serial = serial;
        entry.hold = hold;
        entry.holdValue = holdValue;
        batch->submitStarted.store(true, std::memory_order_release);
        PushUnlockedSubmit(entry);
    } else {
        const QueueAccess access;
        batch->submitStarted.store(true, std::memory_order_release);
        const auto result = function(queueSubmit, "vkQueueSubmit")(context.queue, 1, &submission, batch->fence);
        if (result == VK_ERROR_DEVICE_LOST) {
            const auto idle = context.Function<PFN_vkDeviceWaitIdle>("vkDeviceWaitIdle")(context.device);
            if (idle != VK_SUCCESS && idle != VK_ERROR_DEVICE_LOST) std::terminate();
        }
        Check(result, "vkQueueSubmit recorder");
    }
    if (batch->guestWork) LibcRunReportMilestone_nid_no_patch(2);
    batch->submitted = true;
    batch->serial = ++submissions;
    if (AgcDriver::CriticalPath::Recording()) AgcDriver::CriticalPath::Record(AgcDriver::CriticalPath::Kind::Batch, batch->serial, batch->traceId, batch->queue, deferSubmit ? 1u : 0u);
    if (hold != VK_NULL_HANDLE) heldSerial = batch->serial;
    batch->submittedAt = std::chrono::steady_clock::now();
    CaptureTrace::Log("submit-confirmed batch=%llu tokens=%s", static_cast<unsigned long long>(batch->serial), tokensStr.c_str());
    if (DrawProfiled() && !deferSubmit) {
        const auto us = std::chrono::duration<double, std::micro>(batch->submittedAt - submitStart).count();
        ++submitCount;
        submitUs += us;
        submitMaxUs = std::max(submitMaxUs, us);
        if (auto* frame = PerformanceContext::Current()) frame->Add(frame->Get("Recorder", "submit"), batch->submittedAt - submitStart);
    }
    {
        std::lock_guard lock(completedMutex);
        newestSubmitted = batch->serial;
        newestSubmittedAt = batch->submittedAt;
    }
    if (timeline != VK_NULL_HANDLE) {
        if (!progressWatcher) {
            progressWatcher = std::make_unique<ProgressWatcher>(context.device, timeline, context.Function<PFN_vkWaitSemaphoresKHR>("vkWaitSemaphoresKHR"),
                                                                context.Function<PFN_vkGetSemaphoreCounterValueKHR>("vkGetSemaphoreCounterValueKHR"));
        }
        progressWatcher->Submitted(batch->serial);
    }
    inFlight.push_back(std::move(batch));
    countInFlight(*inFlight.back());
    if (activeRecorder == this) pendingLabelSince.store(NoPendingLabel, std::memory_order_release);
}

std::uint64_t Recorder::SubmitAndEpoch() {
    Submit();
    return inFlight.empty() ? 0 : submissions;
}

std::uint64_t Recorder::OpenBatchSerial() {
    return open != nullptr ? submissions + 1 : 0;
}

namespace {

// One thread's registration as a timeline waiter (see `unlockedWaiters`): constructed while the
// caller still holds the mutex (or the device), so a teardown that starts after the mutex is
// released sees it and keeps the semaphore until the wait returned.
struct UnlockedWaiter {
    std::atomic<int>& count;
    explicit UnlockedWaiter(std::uint64_t recorderId) : count(WaitersOf(recorderId)) { count.fetch_add(1, std::memory_order_acq_rel); }
    ~UnlockedWaiter() { count.fetch_sub(1, std::memory_order_acq_rel); }
    UnlockedWaiter(const UnlockedWaiter&) = delete;
    UnlockedWaiter& operator=(const UnlockedWaiter&) = delete;
};

// Restores the thread's active sync-site entry on every exit path (a Check throw on a lost device
// included), so the next sync on the thread is not attributed to this one's site.
struct RestoreSyncSite {
    std::size_t site;
    ~RestoreSyncSite() { activeSyncSite = site; }
};

// The timeline wait itself, on handles copied out of the recorder: the caller holds no mutex, and
// the recorder may be torn down meanwhile (its destructor waits for the registered waiters to
// leave after completing every batch, so the handles stay valid until this returns).
VkResult WaitTimeline(VkDevice device, VkSemaphore timeline, PFN_vkWaitSemaphoresKHR waitSemaphores, std::uint64_t serial) {
    const bool critical = AgcDriver::CriticalPath::Recording();
    const auto waitStart = critical ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    struct CriticalWait {
        bool critical;
        std::chrono::steady_clock::time_point start;
        std::uint64_t serial;
        ~CriticalWait() {
            if (critical && std::chrono::steady_clock::now() - start >= std::chrono::microseconds(20)) AgcDriver::CriticalPath::RecordSpan(AgcDriver::CriticalPath::Kind::GpuWait, start, serial);
        }
    } criticalWait{critical, waitStart, serial};
    FlushUnlockedSubmitsThrough(timeline, serial);
    const CommitterActivity::GpuWaitScope committerWait;
    VkSemaphoreWaitInfoKHR wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO_KHR};
    wait.semaphoreCount = 1;
    wait.pSemaphores = &timeline;
    wait.pValues = &serial;
    auto result = waitSemaphores(device, &wait, 5'000'000'000ull);
    for (int waited = 5; result == VK_TIMEOUT; waited += 5) {
        // As for the fence wait in finish(): a hung batch is reported every 5 s.
        std::fprintf(stderr, "[gpu] recorded batch %llu still running on the GPU after %d s (timeline wait)\n", static_cast<unsigned long long>(serial), waited);
        result = waitSemaphores(device, &wait, 5'000'000'000ull);
    }
    return result;
}

}

void Recorder::WaitSerial(std::uint64_t serial) {
    PerformanceTimer frameTiming("Recorder.WaitSerial");
    if (timeline == VK_NULL_HANDLE || serial == 0) return;
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    const auto start = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const UnlockedWaiter waiter{id};
    const auto result = WaitTimeline(context.device, timeline, context.Function<PFN_vkWaitSemaphoresKHR>("vkWaitSemaphoresKHR"), serial);
    if (profile) {
        unlockedWaits.fetch_add(1, std::memory_order_relaxed);
        unlockedWaitedUs.fetch_add(static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count()), std::memory_order_relaxed);
    }
    Check(result, "vkWaitSemaphoresKHR recorder");
}

bool Recorder::WaitSerialFor(std::uint64_t serial, std::uint64_t timeoutNanos) {
    PerformanceTimer frameTiming("Recorder.WaitSerialFor");
    if (timeline == VK_NULL_HANDLE || serial == 0) return false;
    FlushUnlockedSubmitsThrough(timeline, serial);
    const UnlockedWaiter waiter{id};
    VkSemaphoreWaitInfoKHR wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO_KHR};
    wait.semaphoreCount = 1;
    wait.pSemaphores = &timeline;
    wait.pValues = &serial;
    const auto result = context.Function<PFN_vkWaitSemaphoresKHR>("vkWaitSemaphoresKHR")(context.device, &wait, timeoutNanos);
    if (result == VK_TIMEOUT) return false;
    Check(result, "vkWaitSemaphoresKHR submission progress");
    return true;
}

void Recorder::FinishUpTo(std::uint64_t serial) {
    // A drain: the wait already happened (unlocked), the fences are signaled, so the source-0 wait
    // recorded here is the bookkeeping only (a caller that did not wait first, WaitForLeases, shows
    // up in the site table by its own address).
    ++syncCounts[0];
    announcedSource = 4;
    const void* site = std::exchange(announcedSite, nullptr);
    const auto previousSite = inFlight.empty() || inFlight.front()->serial > serial ? activeSyncSite : BeginSyncSite(0, site != nullptr ? site : __builtin_return_address(0));
    while (!inFlight.empty() && inFlight.front()->serial <= serial) {
        auto batch = std::move(inFlight.front());
        inFlight.pop_front();
        finish(std::move(batch), true, 0);
    }
    activeSyncSite = previousSite;
}

Recorder::UnlockedFinish Recorder::FinishUpToUnlocked(std::uint64_t serial, GuestMemory::GpuLockSite site) {
    UnlockedFinish outcome;
    if (serial == 0) return outcome;
    if (open != nullptr && serial >= OpenSerial()) Submit();
    auto& mutex = GuestMemory::GpuMutex();
    if (timeline == VK_NULL_HANDLE || mutex.DepthOnThisThread() != 1 || completionDepth() != 0 || inFlight.empty() || !unsignaled(std::min(serial, inFlight.back()->serial))) {
        FinishUpTo(serial);
        return outcome;
    }
    const auto target = std::min(serial, inFlight.back()->serial);
    outcome = waitUnlocked(target, site);
    if (outcome.alive) FinishUpTo(target);
    return outcome;
}

Recorder::UnlockedFinish Recorder::waitUnlocked(std::uint64_t target, GuestMemory::GpuLockSite site) {
    UnlockedFinish outcome;
    auto& mutex = GuestMemory::GpuMutex();
    const auto myId = id;
    const auto device = context.device;
    const auto semaphore = timeline;
    const auto waitSemaphores = context.Function<PFN_vkWaitSemaphoresKHR>("vkWaitSemaphoresKHR");
    const auto start = std::chrono::steady_clock::now();
    VkResult result = VK_SUCCESS;
    {
        const UnlockedWaiter waiter{myId};
        mutex.unlock();
        result = WaitTimeline(device, semaphore, waitSemaphores, target);
    }
    const auto waited = std::chrono::steady_clock::now();
    GuestMemory::TagGpuLockSite(site);
    mutex.lock();
    outcome.unlocked = true;
    outcome.waitedMs = std::chrono::duration<double, std::milli>(waited - start).count();
    outcome.relockMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - waited).count();
    if (DrawProfiled()) {
        unlockedWaits.fetch_add(1, std::memory_order_relaxed);
        unlockedWaitedUs.fetch_add(static_cast<std::uint64_t>(outcome.waitedMs * 1000.0), std::memory_order_relaxed);
    }
    outcome.alive = RecorderAlive(myId);
    Check(result, "vkWaitSemaphoresKHR recorder");
    return outcome;
}

void Recorder::Sync() {
    PerformanceTimer frameTiming("Recorder.Sync");
    const auto source = std::exchange(announcedSource, 4);
    const void* site = std::exchange(announcedSite, nullptr);
    Submit();
    // Counted only when something is waited for: an idle recorder's Sync is free and would only
    // swamp the site table with the callers that check nothing first.
    const auto previousSite = inFlight.empty() ? activeSyncSite : BeginSyncSite(source, site != nullptr ? site : __builtin_return_address(0));
    while (!inFlight.empty()) {
        auto batch = std::move(inFlight.front());
        inFlight.pop_front();
        finish(std::move(batch), true, source);
    }
    activeSyncSite = previousSite;
}

void Recorder::FlushDeferredReleases() {
    holdKept.clear();
    ReleaseDeferredKeeps();
}

bool Recorder::WaitThroughUnlocked(std::uint64_t address, std::size_t bytes) {
    if (bytes == 0 || completionDepth() != 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address) return false;
    const GuestMemory::GpuWaitScope waitScope(nullptr, address, bytes);
    return syncThroughUnlocked(address, address + bytes, 1, __builtin_return_address(0));
}

void Recorder::SyncThrough(std::uint64_t address, std::size_t bytes, bool waitUnlocked) {
    if (bytes == 0) return;
    const GuestMemory::GpuWaitScope waitScope(nullptr, address, bytes);
    const auto end = address + bytes;
    if (completionDepth() != 0 && !CompletionStoreSyncs()) {
        // A store made by a completion action (a copied buffer's write-back, GuestBufferMemory::
        // WriteBack) reached the flush hook, and a batch still in flight notes the range. Every
        // batch in flight now was recorded after the completing one (finish runs front to back),
        // so in program order this store precedes their writes: landing it before them is the
        // order the hardware gives; waiting for them first (what the hook would do) lands the
        // completing batch's bytes over the later batch's, which is wrong, and does so under the
        // hold of whoever reaped (the [hooksync] 'store' entries, up to tens of ms per reap). The
        // later batch's own ordering against this write-back is its recorder's business at record
        // time (FillBuffer and DispatchIndirect consult copiedWriters; a later copied writer's
        // write-back runs after this one in finish order; a label behind completions lands after).
        announcedSource = 4;
        announcedSite = nullptr;
        ++holdCounters.completionSyncsSkipped;
        return;
    }
    if (UnsafeSkipReachWaits() && !PendingStoreOverlaps(address, bytes)) {
        announcedSource = 4;
        announcedSite = nullptr;
        CountSkippedReachWait(PendingReachOverlaps(address, bytes));
        return;
    }
    if (GuestBufferMemory::UnsafeNoCopyBackSkipsWait(address, bytes)) {
        announcedSource = 4;
        announcedSite = nullptr;
        return;
    }
    if (completionDepth() != 0) ++holdCounters.completionSyncsWaited;
    const auto completionWaitStart = completionDepth() != 0 && DrawProfiled() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    struct CompletionWait {
        std::chrono::steady_clock::time_point start;
        ~CompletionWait() {
            if (start != std::chrono::steady_clock::time_point{}) holdCounters.completionSyncWaitMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        }
    } completionWait{completionWaitStart};
    if (waitUnlocked) {
        // The hook's wait without the mutex: its own acquisition is the outermost on this thread.
        const auto source = announcedSource;
        const void* site = announcedSite != nullptr ? announcedSite : __builtin_return_address(0);
        if (syncThroughUnlocked(address, end, source, site)) return;
        // A completion-store wait (kill switch above) is already counted as 'waited'.
        if (completionDepth() == 0) ++holdCounters.hookLockedWaits;
    }
    if (!SyncThroughEnabled() || (open != nullptr && overlaps(*open, address, end))) {
        // The announced site (or this call's caller) names the sync, not this function.
        if (announcedSite == nullptr) announcedSite = __builtin_return_address(0);
        // The open batch's work has not run; without one the newest in flight is the target.
        if (open != nullptr || (!inFlight.empty() && unsignaled(inFlight.back()->serial))) ++hookRealWaits;
        const int verifySite = std::exchange(waitedWriteSite, -1);
        const std::array waitedRange{std::pair{address, end}};
        const auto verifyTicket = verifySite >= 0 ? NoteWaitedWrites(static_cast<WaitedWriteSite>(verifySite), waitedRange, open != nullptr ? OpenSerial() : inFlight.empty() ? 0 : inFlight.back()->serial) : 0;
        const auto verifyStart = verifyTicket != 0 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        Sync();
        if (verifyTicket != 0) TimeWaitedWrites(verifyTicket, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - verifyStart).count());
        return;
    }
    const auto source = std::exchange(announcedSource, 4);
    const void* site = std::exchange(announcedSite, nullptr);
    std::uint64_t targetSerial = 0;
    for (auto it = inFlight.rbegin(); it != inFlight.rend(); ++it) {
        if (overlaps(**it, address, end)) {
            targetSerial = (*it)->serial;
            break;
        }
    }
    if (targetSerial == 0) return;
    if (unsignaled(targetSerial)) ++hookRealWaits;
    targetedSyncs.fetch_add(1, std::memory_order_relaxed);
    const RestoreSyncSite restoreSite{BeginSyncSite(source, site != nullptr ? site : __builtin_return_address(0))};
    const int verifySite = std::exchange(waitedWriteSite, -1);
    const std::array waitedRange{std::pair{address, end}};
    const auto verifyTicket = verifySite >= 0 ? NoteWaitedWrites(static_cast<WaitedWriteSite>(verifySite), waitedRange, targetSerial) : 0;
    const auto verifyStart = verifyTicket != 0 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    // Batches are in flight in serial order. A completion's own guest access can sync re-entrantly
    // and finish the target first (and a new batch may reuse its allocation, so the serial, not the
    // pointer, identifies it); the loop stops then, and later batches stay in flight either way.
    while (!inFlight.empty() && inFlight.front()->serial <= targetSerial) {
        auto batch = std::move(inFlight.front());
        inFlight.pop_front();
        finish(std::move(batch), true, source);
    }
    if (verifyTicket != 0) TimeWaitedWrites(verifyTicket, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - verifyStart).count());
    batchesLeftInFlight.fetch_add(inFlight.size(), std::memory_order_relaxed);
}

namespace {

// What the unlocked hook waits waited for, per read site (the [syncwait] line every 10 s under
// APS5_PROFILE_DRAW): the batches up to the target, how many of them the GPU had not finished when
// the wait began, and whether the target was the newest submission. APS5_TRACE_CAPSYNC=1 prints
// every such wait ([capsync] sync lines).
struct SyncWaitSite {
    std::uint64_t count = 0;
    std::uint64_t batchesToTarget = 0;
    std::uint64_t unsignaledAtStart = 0;
    std::uint64_t newest = 0;
    double waitedMs = 0;
    // The target batch's submit -> wait-end latency: what the wait's length is made of when the
    // batches ahead of it carry little GPU work (submission latency, not throughput).
    double targetAgeMs = 0;
};

struct SyncWaitStats {
    std::array<SyncWaitSite, static_cast<std::size_t>(GuestMemory::ReadSite::Count)> bySite{};
    // Batches up to the targets, by the queue that opened them: whether a wait for one queue's
    // producer is really a wait for the other queues' batches ahead of it on the one timeline.
    std::map<std::uint32_t, std::uint64_t> aheadByQueue;
    std::chrono::steady_clock::time_point lastReport = std::chrono::steady_clock::now();
};

SyncWaitStats& SyncWaits() {
    static SyncWaitStats stats;
    return stats;
}

bool TraceCapSync() {
    static const bool trace = std::getenv("APS5_TRACE_CAPSYNC") != nullptr;
    return trace;
}

void ReportSyncWaits(SyncWaitStats& stats) {
    std::string report = "[syncwait] unlocked hook waits by read site (10 s; count/GPU wait, avg batches up to the target, avg of them unsignaled at the start, target was the newest submission, avg target submit-to-signal ms):";
    for (std::size_t site = 0; site < stats.bySite.size(); ++site) {
        const auto& entry = stats.bySite[site];
        if (entry.count == 0) continue;
        char text[160];
        std::snprintf(text, sizeof(text), " %s %llu/%.0fms %.1f %.1f %.0f%% %.1f", GuestMemory::ReadSiteName(static_cast<GuestMemory::ReadSite>(site)), static_cast<unsigned long long>(entry.count), entry.waitedMs, static_cast<double>(entry.batchesToTarget) / entry.count, static_cast<double>(entry.unsignaledAtStart) / entry.count, entry.newest * 100.0 / entry.count, entry.targetAgeMs / entry.count);
        report += text;
    }
    report += "; batches ahead by queue:";
    for (const auto& [queue, count] : stats.aheadByQueue) {
        char text[48];
        if (queue == 0xffffffffu) std::snprintf(text, sizeof(text), " untagged %llu", static_cast<unsigned long long>(count));
        else std::snprintf(text, sizeof(text), " 0x%x %llu", queue, static_cast<unsigned long long>(count));
        report += text;
    }
    AgcDriver::ProfilePrint_nid_no_patch("%s\n", report.c_str());
    stats = SyncWaitStats{};
}

}

bool Recorder::syncThroughUnlocked(std::uint64_t address, std::uint64_t end, int source, const void* site) {
    // Only for the outermost acquisition: a nested hook (inside a dispatch's hold) must not give
    // up the caller's mutex, and a thread that waits here holds nothing the relock could invert
    // (the hook took the mutex from a depth of 0 with the same locks held).
    if (HookLockedWait() || timeline == VK_NULL_HANDLE || GuestMemory::GpuMutex().DepthOnThisThread() != 1) return false;
    // The target as SyncThrough chooses it: the open batch (submitted here, so the GPU can reach
    // it) makes everything the target, else the newest overlapping in-flight batch; with
    // SyncThrough disabled everything is the target as well.
    std::uint64_t targetSerial = 0;
    if (!SyncThroughEnabled() || (open != nullptr && overlaps(*open, address, end))) {
        Submit();
        targetSerial = submissions;
    } else {
        for (auto it = inFlight.rbegin(); it != inFlight.rend(); ++it) {
            if (overlaps(**it, address, end)) {
                targetSerial = (*it)->serial;
                break;
            }
        }
    }
    announcedSource = 4;
    announcedSite = nullptr;
    if (targetSerial == 0) return true;
    if (unsignaled(targetSerial)) ++hookRealWaits;
    // Everything the wait needs is copied out: the recorder may be torn down while the mutex is
    // released (its destructor completes every batch and waits for the semaphore to be left, see
    // WaitTimeline), after which `this` must not be touched. The id re-check below relies on the
    // teardown running under the GpuMutex (the driver's drain and failure paths reset the device
    // under it; a worker dropping its last device reference outside its lock would not).
    const auto myId = id;
    const auto device = context.device;
    const auto semaphore = timeline;
    const auto waitSemaphores = context.Function<PFN_vkWaitSemaphoresKHR>("vkWaitSemaphoresKHR");
    // The site entry is taken under the mutex (the table is only touched under it; entries are
    // appended, never removed, so the index stays valid across the release).
    const RestoreSyncSite restoreSite{BeginSyncSite(source, site)};
    const bool profile = DrawProfiled();
    const bool trace = TraceCapSync();
    const auto readSite = GuestMemory::CurrentReadSite();
    const auto newestSerial = submissions;
    std::size_t batchesToTarget = 0, unsignaledAtStart = 0, targetRanges = 0;
    std::pair<std::uint64_t, std::uint64_t> hit{0, 0};
    std::chrono::steady_clock::time_point targetSubmittedAt{};
    std::map<std::uint32_t, std::uint64_t> aheadByQueue;
    if (profile || trace) {
        for (const auto& batch : inFlight) {
            if (batch->serial > targetSerial) break;
            ++batchesToTarget;
            ++aheadByQueue[batch->queue];
            if (!gpuDone(*batch)) ++unsignaledAtStart;
            if (batch->serial != targetSerial) continue;
            targetSubmittedAt = batch->submittedAt;
            targetRanges = batch->writes.size();
            for (const auto& list : batch->reachLists) targetRanges += list.ranges->size();
            if (const auto* range = firstWriteOver(*batch, address, end)) hit = *range;
        }
    }
    const int verifySite = std::exchange(waitedWriteSite, -1);
    const std::array waitedRange{std::pair{address, end}};
    const auto verifyTicket = verifySite >= 0 ? NoteWaitedWrites(static_cast<WaitedWriteSite>(verifySite), waitedRange, targetSerial) : 0;
    const auto verifyStart = verifyTicket != 0 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const auto start = profile || trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    auto waited = start;
    auto& mutex = GuestMemory::GpuMutex();
    VkResult result = VK_SUCCESS;
    {
        // Registered before the release: a teardown can only start once the mutex is free.
        const UnlockedWaiter waiter{myId};
        mutex.unlock();
        result = WaitTimeline(device, semaphore, waitSemaphores, targetSerial);
        // Read before the relock: the GPU wait, not the wait for the mutex behind it.
        if (profile || trace) waited = std::chrono::steady_clock::now();
    }
    if (verifyTicket != 0) TimeWaitedWrites(verifyTicket, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - verifyStart).count());
    GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Hook);
    mutex.lock();
    const auto ms = std::chrono::duration<double, std::milli>(waited - start).count();
    if (profile) {
        // The GPU wait is charged like a locked wait, so the per-source, per-thread and per-site
        // totals of the [recorder] line keep their meaning; the unlocked count says how many were
        // not held. The relock's wait for the mutex is kept apart (the [lock] line also counts it
        // under 'hook' waits, for a cross-check).
        syncWaitedMs[source] += ms;
        CountThreadSync(source, ms);
        CountSiteWait(ms);
        ++holdCounters.hookUnlockedWaits;
        holdCounters.hookUnlockedWaitMs += ms;
        if (source >= 0 && source < 5) {
            ++holdCounters.hookUnlockedWaitsBySource[source];
            holdCounters.hookUnlockedWaitMsBySource[source] += ms;
        }
        holdCounters.hookRelockMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - waited).count();
        auto& stats = SyncWaits();
        auto& siteStats = stats.bySite[static_cast<std::size_t>(readSite)];
        ++siteStats.count;
        siteStats.waitedMs += ms;
        siteStats.batchesToTarget += batchesToTarget;
        siteStats.unsignaledAtStart += unsignaledAtStart;
        if (targetSerial == newestSerial) ++siteStats.newest;
        if (targetSubmittedAt != std::chrono::steady_clock::time_point{}) siteStats.targetAgeMs += std::chrono::duration<double, std::milli>(waited - targetSubmittedAt).count();
        for (const auto& [queue, count] : aheadByQueue) stats.aheadByQueue[queue] += count;
        if (std::chrono::steady_clock::now() - stats.lastReport > std::chrono::seconds(10)) ReportSyncWaits(stats);
    }
    if (trace) {
        static std::atomic<int> lines{0};
        if (lines.fetch_add(1) < 600) {
            const auto packet = GuestMemory::CurrentPacket();
            std::fprintf(stderr, "[capsync] sync q0x%x %s %s 0x%llx+0x%llx: target %llu (newest %llu), %zu batches up to it (%zu unsignaled at the start), target noted %zu ranges, hit 0x%llx+0x%llx, GPU wait %.1f ms\n", packet.queue, PacketName(packet.opcode).c_str(), GuestMemory::ReadSiteName(readSite), static_cast<unsigned long long>(address), static_cast<unsigned long long>(end - address), static_cast<unsigned long long>(targetSerial), static_cast<unsigned long long>(newestSerial), batchesToTarget, unsignaledAtStart, targetRanges, static_cast<unsigned long long>(hit.first), static_cast<unsigned long long>(hit.second - hit.first), ms);
        }
    }
    if (!RecorderAlive(myId)) {
        // Torn down meanwhile: its destructor's Sync() ran every completion, nothing is pending.
        ++holdCounters.hookUnlockedTornDown;
        Check(result, "vkWaitSemaphoresKHR recorder");
        return true;
    }
    Check(result, "vkWaitSemaphoresKHR recorder");
    // The completions up to the target, under the mutex again; the fences are signaled, so the
    // waits inside finish() return at once (charged to the same site entry). Another thread may
    // have finished some meanwhile.
    targetedSyncs.fetch_add(1, std::memory_order_relaxed);
    while (!inFlight.empty() && inFlight.front()->serial <= targetSerial) {
        auto batch = std::move(inFlight.front());
        inFlight.pop_front();
        finish(std::move(batch), true, source);
    }
    batchesLeftInFlight.fetch_add(inFlight.size(), std::memory_order_relaxed);
    return true;
}

bool Recorder::Reap() {
    PerformanceTimer frameTiming("Recorder.Reap");
    dropStaleHoldKept();
    const bool profile = DrawProfiled();
    const auto start = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    std::uint64_t retired = 0;
    if (fenceless && !inFlight.empty() && inFlight.back()->serial > reachedSerial) readTimeline();
    while (!inFlight.empty()) {
        if (fenceless ? inFlight.front()->serial > reachedSerial : fenceStatus(inFlight.front()->fence) != VK_SUCCESS) break;
        auto batch = std::move(inFlight.front());
        inFlight.pop_front();
        finish(std::move(batch), false, 4);
        ++retired;
    }
    if (profile) {
        ++holdCounters.reaps;
        if (retired != 0) ++holdCounters.reapsWithWork;
        holdCounters.reapBatches += retired;
        holdCounters.reapMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }
    return inFlight.empty();
}

void Recorder::finish(std::unique_ptr<Batch> batch, bool wait, int source, bool releaseNow) {
    if (timeline != VK_NULL_HANDLE && batch->serial != 0) {
        if (wait) DrainUnlockedSubmitsThrough(timeline, batch->serial);
        if (UnlockedFailureAtOrBefore(timeline, batch->serial)) {
            inFlight.push_front(std::move(batch));
            settleUnlockedSubmitFailure();
            return;
        }
    }
    static const bool finishAfterLaterWork = std::getenv("APS5_FINISH_AFTER_LATER_WORK") != nullptr;
    if (finishAfterLaterWork && timeline != VK_NULL_HANDLE && !inFlight.empty() && inFlight.back()->serial != 0) WaitSerial(inFlight.back()->serial);
    uncountInFlight(*batch);
    // The batch's writes stay published until its completions ran, on every exit path.
    struct Finishing {
        Recorder& recorder;
        const Batch* batch;
        ~Finishing() {
            auto& list = recorder.finishing;
            list.erase(std::remove(list.begin(), list.end(), batch), list.end());
            // The batch's completion labels have landed, or never will (fence failure below).
            if (batch->completionLabelCount != 0) completionLabels.fetch_sub(batch->completionLabelCount, std::memory_order_acq_rel);
            if (batch->completionStoreCount != 0) completionStores.fetch_sub(batch->completionStoreCount, std::memory_order_acq_rel);
            if (batch->writeBackCompletionCount != 0) writeBackCompletions.fetch_sub(batch->writeBackCompletionCount, std::memory_order_acq_rel);
            // This also runs while the fence-failure throw unwinds: an allocation failure in the
            // rebuild keeps the previous snapshot, which is a superset (a stale entry only causes a
            // false hit, never a miss) rather than terminating.
            try {
                recorder.publishPendingWrites();
            } catch (...) {
            }
            DropOrderedWrites(batch);
            try {
                BdaResources::NoteFinished(recorder.context.device, batch->serial);
            } catch (...) {
            }
        }
    } finishingScope{*this, batch.get()};
    finishing.push_back(batch.get());
    keepFinishedNotes(*batch);
    if (wait) {
        // APS5_PROFILE_DRAW: how long the CPU waits for recorded GPU work, reported every 10 s.
        static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
        static double waitedMs = 0;
        static std::uint64_t waits = 0;
        static auto lastReport = std::chrono::steady_clock::now();
        const auto waitStart = std::chrono::steady_clock::now();
        // A fence still unsignaled here makes this a real GPU wait under the mutex (finish runs
        // under it): the [lock] line's 'locked GPU waits'.
        const bool signaledAtStart = !profile || gpuDone(*batch);
        struct Report {
            bool enabled;
            int source;
            std::chrono::steady_clock::time_point start;
            const Recorder& recorder;
            bool signaledAtStart;
            ~Report() {
                if (!enabled) return;
                const auto now = std::chrono::steady_clock::now();
                const auto ms = std::chrono::duration<double, std::milli>(now - start).count();
                waitedMs += ms;
                syncWaitedMs[source] += ms;
                ++waits;
                CountThreadSync(source, ms);
                CountSiteWait(ms);
                if (!signaledAtStart) GuestMemory::NoteLockedGpuWait(ms);
                if (now - lastReport > std::chrono::seconds(10)) {
                    lastReport = now;
                    const auto& h = holdCounters;
                    AgcDriver::ProfilePrint_nid_no_patch("[recorder] %llu syncs waited %.1f s for the GPU in total (sources, count/wait: idle %llu/%.1fs, pending write %llu/%.1fs, recorded store %llu/%.1fs, address-based %llu/%.1fs, other %llu/%.1fs); hook %llu calls, %llu locked; %llu targeted syncs left %llu batches in flight; snapshot %llu rebuilds %.0f ms, %llu notes covered; %llu unlocked timeline waits %.1f s; %llu submissions, %zu label entries, %llu completion labels pending; fence waits by thread (count/wait):%s; top sync sites (source@caller syncs/batches/wait):%s; under holds (cumulative): %llu completions ran %.0f ms (kept objects released %.0f ms), pending-write syncs from completions: %llu skipped, %llu waited %.0f ms; %llu reaps (%llu with work) retired %llu batches in %.0f ms; hook waits unlocked %llu / %.0f ms GPU (pending write %llu / %.0f ms, recorded store %llu / %.0f ms) + %.0f ms relock (%llu found the recorder torn down), locked %llu; deferred releases: on the release thread %llu batches (%llu objects) in %.0f ms, inline %llu batches (%llu objects) in %.0f ms (%llu batches over the queue bound of %zu), queue max %llu batches, %llu pending\n",static_cast<unsigned long long>(waits), waitedMs / 1000, static_cast<unsigned long long>(syncCounts[0]), syncWaitedMs[0] / 1000, static_cast<unsigned long long>(syncCounts[1]), syncWaitedMs[1] / 1000, static_cast<unsigned long long>(syncCounts[2]), syncWaitedMs[2] / 1000, static_cast<unsigned long long>(syncCounts[3]), syncWaitedMs[3] / 1000, static_cast<unsigned long long>(syncCounts[4]), syncWaitedMs[4] / 1000, static_cast<unsigned long long>(hookCalls.load()), static_cast<unsigned long long>(hookLocks.load()), static_cast<unsigned long long>(targetedSyncs.load()), static_cast<unsigned long long>(batchesLeftInFlight.load()), static_cast<unsigned long long>(snapshotRebuilds), snapshotRebuildMs, static_cast<unsigned long long>(snapshotCovered), static_cast<unsigned long long>(unlockedWaits.load()), unlockedWaitedUs.load() / 1e6, static_cast<unsigned long long>(recorder.submissions), recorder.PendingLabels(), static_cast<unsigned long long>(completionLabels.load()), ThreadSyncReport().c_str(), SyncSiteReport().c_str(), static_cast<unsigned long long>(h.completions), h.completionMs, h.keptReleaseMs, static_cast<unsigned long long>(h.completionSyncsSkipped), static_cast<unsigned long long>(h.completionSyncsWaited), h.completionSyncWaitMs, static_cast<unsigned long long>(h.reaps), static_cast<unsigned long long>(h.reapsWithWork), static_cast<unsigned long long>(h.reapBatches), h.reapMs, static_cast<unsigned long long>(h.hookUnlockedWaits), h.hookUnlockedWaitMs, static_cast<unsigned long long>(h.hookUnlockedWaitsBySource[1]), h.hookUnlockedWaitMsBySource[1], static_cast<unsigned long long>(h.hookUnlockedWaitsBySource[2]), h.hookUnlockedWaitMsBySource[2], h.hookRelockMs, static_cast<unsigned long long>(h.hookUnlockedTornDown), static_cast<unsigned long long>(h.hookLockedWaits), static_cast<unsigned long long>(threadReleases.load()), static_cast<unsigned long long>(threadObjects.load()), threadReleaseUs.load() / 1000.0, static_cast<unsigned long long>(inlineReleases.load()), static_cast<unsigned long long>(inlineObjects.load()), inlineReleaseUs.load() / 1000.0, static_cast<unsigned long long>(inlineOverBound.load()), ReleaseQueueBound(), static_cast<unsigned long long>(releaseQueueMax.load()), static_cast<unsigned long long>(deferredPending.load()));
                    AgcDriver::ProfilePrint_nid_no_patch("[recorder] completion label stores: %llu run, %llu skipped (no CPU write-back overlapped them); %llu counted pending at a write-back; %llu write-backs over a tracked label; %llu write-back completions pending\n", static_cast<unsigned long long>(completionStoresRun.load()), static_cast<unsigned long long>(completionStoresSkipped.load()), static_cast<unsigned long long>(completionLabelsCountedLate.load()), static_cast<unsigned long long>(writeBacksOverLabels.load()), static_cast<unsigned long long>(writeBackCompletions.load()));
                    AgcDriver::ProfilePrint_nid_no_patch("[recorder] submits %llu, vkQueueSubmit mean %.1f us, max %.1f us; command buffers freed at batch release %llu, fences kept for reuse %llu\n", static_cast<unsigned long long>(submitCount), submitCount != 0 ? submitUs / static_cast<double>(submitCount) : 0.0, submitMaxUs, static_cast<unsigned long long>(commandBuffersFreed.load()), static_cast<unsigned long long>(fencesKept.load()));
                    const auto idle = Recorder::IdleSubmitCounts();
                    const auto unlocked = Recorder::UnlockedSubmitCounts();
                    AgcDriver::ProfilePrint_nid_no_patch("[early-submit] (cumulative) APS5_SUBMIT_WHEN_IDLE %s: %llu batches submitted on a dry GPU after %.1f commands on average (minimum %u), %llu checks found the GPU busy; APS5_SUBMIT_UNLOCKED %s: %llu submits deferred past the GPU mutex, %llu made outside it (%.1f us mean, %.1f us max), %llu made under it by a wait for the batch, %llu by another queue use, %llu failed, %llu dropped behind a failure, %zu pending\n", Recorder::SubmitsWhenIdle() ? "on" : "off", static_cast<unsigned long long>(idle.submits), idle.submits != 0 ? static_cast<double>(idle.commands) / static_cast<double>(idle.submits) : 0.0, Recorder::IdleSubmitCommands(), static_cast<unsigned long long>(idle.busyChecks), Recorder::SubmitsUnlocked() ? "on" : "off", static_cast<unsigned long long>(unlocked.deferred), static_cast<unsigned long long>(unlocked.outsideMutex), unlocked.outsideMutex != 0 ? unlocked.outsideUs / static_cast<double>(unlocked.outsideMutex) : 0.0, unlocked.maxUs, static_cast<unsigned long long>(unlocked.underWait), static_cast<unsigned long long>(unlocked.underQueueUse), static_cast<unsigned long long>(unlocked.failed), static_cast<unsigned long long>(unlocked.dropped), Recorder::UnlockedSubmitsPending());
                    if (Recorder::OpenWorkDeadline().count() != 0) {
                        const auto overdue = overdueSubmits.load(std::memory_order_relaxed);
                        AgcDriver::ProfilePrint_nid_no_patch("[early-submit] (cumulative) APS5_SUBMIT_OPEN_WORK_US=%lld: %llu batches submitted to a busy GPU because their first command was older than the deadline, %.1f commands on average\n", static_cast<long long>(Recorder::OpenWorkDeadline().count()), static_cast<unsigned long long>(overdue), overdue != 0 ? static_cast<double>(overdueSubmitCommands.load(std::memory_order_relaxed)) / static_cast<double>(overdue) : 0.0);
                    }
                    const auto reads = Recorder::ReadCounts();
                    AgcDriver::ProfilePrint_nid_no_patch("[recorder] in-place reads: %llu noted, %llu queries, hits by reader: dispatch element %llu, gpu copy %llu, address-based %llu, indirect %llu, storage upload %llu, copy source %llu, draw input %llu, address-based read-only %llu; %llu hits on signaled batches ignored; APS5_LAZY_READ_NOTES %s: %llu owned read lists; APS5_REACH_NOTE_DEDUP %s: %llu repeated reach notes skipped\n", static_cast<unsigned long long>(reads.noted), static_cast<unsigned long long>(reads.queries), static_cast<unsigned long long>(reads.hits[0]), static_cast<unsigned long long>(reads.hits[1]), static_cast<unsigned long long>(reads.hits[2]), static_cast<unsigned long long>(reads.hits[3]), static_cast<unsigned long long>(reads.hits[4]), static_cast<unsigned long long>(reads.hits[5]), static_cast<unsigned long long>(reads.hits[6]), static_cast<unsigned long long>(reads.hits[7]), static_cast<unsigned long long>(reads.staleIgnored), RuntimeSwitches::Set(RuntimeSwitch::LazyReadNotes) ? "on" : "off", static_cast<unsigned long long>(reads.ownedLists), RuntimeSwitches::Set(RuntimeSwitch::ReachNoteDedup) ? "on" : "off", static_cast<unsigned long long>(Recorder::ReachNotesDeduplicated()));
                }
            }
        } report{profile, source, waitStart, *this, signaledAtStart};
        const auto waitTimeline = [&] {
            VkResult reached = VK_SUCCESS;
            if (batch->serial > reachedSerial && batch->serial > readTimeline()) reached = WaitTimeline(context.device, timeline, context.Function<PFN_vkWaitSemaphoresKHR>("vkWaitSemaphoresKHR"), batch->serial);
            if (reached == VK_SUCCESS) reachedSerial = std::max(reachedSerial, batch->serial);
            return reached;
        };
        const auto waitFences = function(waitForFences, "vkWaitForFences");
        const CommitterActivity::GpuWaitScope committerWait;
        auto result = fenceless ? waitTimeline() : waitFences(context.device, 1, &batch->fence, VK_TRUE, 5'000'000'000ull);
        for (int waited = 5; result == VK_TIMEOUT; waited += 5) {
            // A batch still running after 5 s is reported (every 5 s) so a GPU-side hang is visible.
            std::fprintf(stderr, "[gpu] recorded batch still running on the GPU after %d s\n", waited);
            result = waitFences(context.device, 1, &batch->fence, VK_TRUE, 5'000'000'000ull);
        }
        if (result != VK_SUCCESS && result != VK_ERROR_DEVICE_LOST) {
            VkResult idle = VK_SUCCESS;
            {
                const QueueAccess queueAccess;
                idle = context.Function<PFN_vkDeviceWaitIdle>("vkDeviceWaitIdle")(context.device);
            }
            Check(idle, "vkDeviceWaitIdle after recorder fence failure");
        }
        if (result != VK_SUCCESS) {
            release(*batch);
            Check(result, fenceless ? "vkWaitSemaphoresKHR recorder" : "vkWaitForFences recorder");
        }
    }
    readGpuTiming(*batch);
    readSamples(*batch);
    if (batch->serial != 0) {
        std::lock_guard ringLock(completedMutex);
        auto& entry = completed[batch->serial % completed.size()];
        entry.serial = batch->serial;
        entry.gpuStartNs = batch->gpuStartNs;
        entry.gpuEndNs = batch->gpuEndNs;
        entry.submittedAt = batch->submittedAt;
        entry.fenceSeenAt = std::chrono::steady_clock::now();
        entry.readGeneration = batch->readGeneration;
        entry.reads.clear();
        if (FlipReadCheck()) {
            entry.reads = notedReads(*batch);
        }
    }
    // Completions store GPU results to guest memory; a failing one is reported, the rest still run.
    // Timed (APS5_PROFILE_DRAW) with the release of the kept objects: both run under whichever hold
    // reaped or synced the batch. Inside them the flush hook makes no pending-write wait (SyncThrough).
    const bool profile = DrawProfiled();
    const auto completionStart = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const bool verifyWaits = VerifiesWaitedWrites() && batch->serial != 0;
    {
        struct InCompletion {
            InCompletion() { HostThreadSlot<int, CompletionDepthSlot>::Set(completionDepth() + 1); }
            ~InCompletion() { HostThreadSlot<int, CompletionDepthSlot>::Set(completionDepth() - 1); }
        } inCompletion;
        struct Completing {
            bool enabled;
            std::uint64_t recorder;
            std::uint64_t serial;
            Completing(bool enabled, std::uint64_t recorderId, std::uint64_t batchSerial) : enabled(enabled), recorder(enabled ? std::exchange(completingRecorder, recorderId) : 0), serial(enabled ? std::exchange(completingSerial, batchSerial) : 0) {}
            ~Completing() {
                if (!enabled) return;
                completingRecorder = recorder;
                completingSerial = serial;
            }
        } completing{verifyWaits, id, batch->serial};
        for (auto& action : batch->completions) {
            try {
                action();
            } catch (const BdaUnalignedAccess& error) {
                static std::mutex failuresMutex;
                static std::unordered_map<std::uint32_t, std::uint64_t> failures;
                constexpr std::uint64_t kDeferredFailureFirst = 8, kDeferredFailureEvery = 1024;
                const auto count = [&] {
                    std::lock_guard lock(failuresMutex);
                    return ++failures[error.instruction];
                }();
                if (count <= kDeferredFailureFirst) std::fprintf(stderr, "[gpu] deferred write-back failed: %s\n", error.what());
                else if (count % kDeferredFailureEvery == 0) std::fprintf(stderr, "[gpu] deferred write-back failed with an unaligned BDA access at pc 0x%x %llu times so far; latest: %s\n", error.instruction, static_cast<unsigned long long>(count), error.what());
            } catch (const std::exception& error) {
                AgcDriver::LogCoalescedStderr_nid_no_patch("[gpu] deferred write-back failed: %s\n", error.what());
            }
        }
    }
    if (!batch->completions.empty()) KernelWakeSleepers_nid_no_patch();
    if (verifyWaits) WaitedWriteBatchDone(id, batch->serial);
    if (profile) holdCounters.completions += batch->completions.size();
    const auto keptStart = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    // Deferred only from inside a hold: the unlock that releases the list is this thread's own, and
    // a caller finishing batches without the mutex (a test) might never make one.
    if (releaseNow || ReleaseUnderLock() || !GuestMemory::GpuMutex().HeldByThisThread()) {
        batch->completions.clear();
        batch->kept.clear();
    } else {
        // To this thread's unlock (see ReleaseDeferredKeeps); the completions go with the objects,
        // their captures hold the same ones. The push comes first: a failed one (the list's growth)
        // destroys the batch's objects here, under the mutex, counts nothing the destructor would
        // wait for and must not escape (the rest of finish() releases the fence and command buffer).
        try {
            DeferredBatches().push_back({std::move(batch->kept), std::move(batch->completions)});
            deferredPending.fetch_add(1, std::memory_order_acq_rel);
            DeferredBytes() += batch->keptBytes;
        } catch (...) {
        }
        batch->completions.clear();
        batch->kept.clear();
    }
    if (profile) {
        const auto now = std::chrono::steady_clock::now();
        holdCounters.keptReleaseMs += std::chrono::duration<double, std::milli>(now - keptStart).count();
        holdCounters.completionMs += std::chrono::duration<double, std::milli>(now - completionStart).count();
    }
    // The batch's label entries leave the table (a later label to the same dword already replaced
    // its entry and belongs to another batch). Correctness never depended on this removal.
    removeLabels(*batch);
    release(*batch);
}

void Recorder::discard(std::unique_ptr<Batch> batch) noexcept {
    std::erase_if(pendingSamples, [&](const SampleSegment& sample) { return sample.batch == batch->sampleBatch; });
    std::erase_if(batch->foldedSamples, [&](const SampleSegment& sample) { return sample.batch == batch->sampleBatch; });
    if (pendingSamples.size() + batch->foldedSamples.size() <= pendingSamples.capacity()) {
        pendingSamples.insert(pendingSamples.begin(), std::make_move_iterator(batch->foldedSamples.begin()), std::make_move_iterator(batch->foldedSamples.end()));
    } else {
        std::fprintf(stderr, "[samples] %zu occlusion samples folded by a discarded batch are lost: no capacity was reserved to restore them\n", batch->foldedSamples.size());
    }
    for (auto& action : batch->discards) {
        try {
            action();
        } catch (const std::exception& error) {
            std::fprintf(stderr, "[recorder] a discarded batch's discard action failed: %s\n", error.what());
        } catch (...) {
            std::fprintf(stderr, "[recorder] a discarded batch's discard action failed with a non-standard exception\n");
        }
    }
    batch->discards.clear();
    removeLabels(*batch);
    if (batch->completionLabelCount != 0) completionLabels.fetch_sub(batch->completionLabelCount, std::memory_order_acq_rel);
    if (batch->completionStoreCount != 0) completionStores.fetch_sub(batch->completionStoreCount, std::memory_order_acq_rel);
    if (batch->writeBackCompletionCount != 0) writeBackCompletions.fetch_sub(batch->writeBackCompletionCount, std::memory_order_acq_rel);
    if (activeRecorder == this) pendingLabelSince.store(NoPendingLabel, std::memory_order_release);
    release(*batch);
    try {
        publishPendingWrites();
    } catch (...) {
    }
    DropOrderedWrites(batch.get());
}

void Recorder::removeLabels(Batch& batch) {
    if (!batch.labelDwords.empty() || !batch.wideLabels.empty()) {
        std::lock_guard tableLock(labelTableMutex);
        for (const auto dword : batch.labelDwords) {
            const auto found = labels.find(dword);
            if (found != labels.end() && found->second.batch == &batch) labels.erase(found);
        }
        for (const auto entry : batch.wideLabels) wideLabels.erase(entry);
        recordedLabels.store(labels.size(), std::memory_order_relaxed);
        recordedWideLabels.store(wideLabels.size(), std::memory_order_relaxed);
    }
    batch.labelDwords.clear();
    batch.wideLabels.clear();
}

void Recorder::release(Batch& batch) noexcept {
    if (batch.queries != VK_NULL_HANDLE) {
        if (sparePools.size() < SparePoolLimit) {
            try {
                sparePools.emplace_back(batch.queries, batch.queryCapacity);
                batch.queries = VK_NULL_HANDLE;
            } catch (...) {
            }
        }
        if (batch.queries != VK_NULL_HANDLE) context.Function<PFN_vkDestroyQueryPool>("vkDestroyQueryPool")(context.device, batch.queries, nullptr);
    }
    batch.queries = VK_NULL_HANDLE;
    if (batch.samples != VK_NULL_HANDLE && batch.samplePool == nullptr) context.Function<PFN_vkDestroyQueryPool>("vkDestroyQueryPool")(context.device, batch.samples, nullptr);
    batch.samples = VK_NULL_HANDLE;
    batch.samplePool.reset();
    for (const auto pool : batch.endedSamples) context.Function<PFN_vkDestroyQueryPool>("vkDestroyQueryPool")(context.device, pool, nullptr);
    batch.endedSamples.clear();
    batch.segments = VK_NULL_HANDLE;
    batch.segmentPool.reset();
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    if (batch.commands != VK_NULL_HANDLE) {
        context.Function<PFN_vkFreeCommandBuffers>("vkFreeCommandBuffers")(context.device, context.pool, 1, &batch.commands);
        if (profile) commandBuffersFreed.fetch_add(1, std::memory_order_relaxed);
    }
    batch.commands = VK_NULL_HANDLE;
    if (batch.prologue != VK_NULL_HANDLE) context.Function<PFN_vkFreeCommandBuffers>("vkFreeCommandBuffers")(context.device, context.pool, 1, &batch.prologue);
    batch.prologue = VK_NULL_HANDLE;
    for (auto& split : batch.writerSplits) {
        if (split.body != VK_NULL_HANDLE) context.Function<PFN_vkFreeCommandBuffers>("vkFreeCommandBuffers")(context.device, context.pool, 1, &split.body);
        if (split.slot != VK_NULL_HANDLE) context.Function<PFN_vkFreeCommandBuffers>("vkFreeCommandBuffers")(context.device, context.pool, 1, &split.slot);
    }
    batch.writerSplits.clear();
    batch.passSlot = ~std::size_t{0};
    if (batch.fence != VK_NULL_HANDLE && spare.size() < 64 && function(resetFences, "vkResetFences")(context.device, 1, &batch.fence) == VK_SUCCESS) {
        try {
            spare.push_back(batch.fence);
            batch.fence = VK_NULL_HANDLE;
            if (profile) fencesKept.fetch_add(1, std::memory_order_relaxed);
            return;
        } catch (const std::bad_alloc&) {
        }
    }
    if (batch.fence != VK_NULL_HANDLE) context.Function<PFN_vkDestroyFence>("vkDestroyFence")(context.device, batch.fence, nullptr);
    batch.fence = VK_NULL_HANDLE;
}

}
