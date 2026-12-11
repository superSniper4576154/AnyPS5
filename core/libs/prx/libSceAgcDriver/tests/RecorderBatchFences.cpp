#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

using namespace AgcDriver::Graphics;

namespace {

enum class Mode { Fenceless, Fenced, NoTimeline };

constexpr std::array<Mode, 3> Modes{Mode::Fenceless, Mode::Fenced, Mode::NoTimeline};

const char* Name(Mode mode) {
    return mode == Mode::Fenceless ? "fenceless" : mode == Mode::Fenced ? "fenced timeline" : "no timeline";
}

int failures = 0;

void Expect(Mode mode, bool condition, const std::string& what) {
    if (condition) return;
    std::fprintf(stderr, "FAIL (%s): %s\n", Name(mode), what.c_str());
    ++failures;
}

struct Entry {
    VkFence fence = VK_NULL_HANDLE;
    std::uint64_t signal = 0;
    std::uint64_t waitValue = 0;
    bool done = false;
};

struct MockDevice {
    std::uintptr_t next = 1;
    std::thread::id owner;
    std::map<VkFence, bool> signaled;
    std::vector<Entry> queue;
    std::uint64_t timelineValue = 0;
    std::uint64_t fenceCreates = 0;
    std::uint64_t fenceStatusCalls = 0;
    std::uint64_t fenceWaits = 0;
    std::uint64_t counterReads = 0;
    std::uint64_t semaphoreWaits = 0;
    std::uint64_t submits = 0;
    std::uint64_t submitsWithFence = 0;
    std::uint64_t semaphoresCreated = 0;
    std::uint64_t semaphoresDestroyed = 0;
    std::uint64_t allocatedCommands = 0;
    std::uint64_t freedCommands = 0;
    std::uint64_t idleWaits = 0;
    std::uint64_t holdsRequested = 0;
    std::uint64_t holdsReleased = 0;
    VkResult submitResult = VK_SUCCESS;
    VkResult createSemaphoreResult = VK_SUCCESS;
    VkResult waitResult = VK_SUCCESS;
    VkResult pollResult = VK_SUCCESS;
    VkResult idleResult = VK_SUCCESS;
    std::uint64_t lockedGpuWaits = 0;
    std::uint64_t unlockedGpuWaits = 0;
    std::function<void()> duringWait;
};

MockDevice mock;

void CountGpuWait(bool pending) {
    if (!pending) return;
    if (AgcDriver::GuestMemory::GpuMutex().HeldByThisThread()) ++mock.lockedGpuWaits;
    else ++mock.unlockedGpuWaits;
}
std::mutex mockLock;

bool Owner() {
    return std::this_thread::get_id() == mock.owner;
}

void Finish(Entry& entry) {
    entry.done = true;
    if (entry.fence != VK_NULL_HANDLE) mock.signaled.at(entry.fence) = true;
    if (entry.signal != 0) mock.timelineValue = std::max(mock.timelineValue, entry.signal);
}

void CompleteUntil(const std::function<bool(const Entry&)>& reached) {
    for (auto& entry : mock.queue) {
        if (entry.done) continue;
        if (entry.waitValue > mock.holdsReleased) return;
        Finish(entry);
        if (reached(entry)) return;
    }
}

void Complete(std::size_t count) {
    std::lock_guard lock(mockLock);
    std::size_t remaining = count;
    CompleteUntil([&](const Entry&) { return --remaining == 0; });
}

void CompleteAll() {
    Complete(std::numeric_limits<std::size_t>::max());
}

void ReleaseHeld() {
    std::lock_guard lock(mockLock);
    mock.holdsReleased = mock.holdsRequested;
}

VKAPI_ATTR VkResult VKAPI_CALL mockAllocateCommandBuffers(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer* commands) {
    *commands = reinterpret_cast<VkCommandBuffer>(mock.next++);
    ++mock.allocatedCommands;
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL mockFreeCommandBuffers(VkDevice, VkCommandPool, std::uint32_t count, const VkCommandBuffer*) {
    mock.freedCommands += count;
}

VKAPI_ATTR VkResult VKAPI_CALL mockCreateFence(VkDevice, const VkFenceCreateInfo*, const VkAllocationCallbacks*, VkFence* fence) {
    std::lock_guard lock(mockLock);
    *fence = reinterpret_cast<VkFence>(mock.next++);
    mock.signaled[*fence] = false;
    ++mock.fenceCreates;
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL mockDestroyFence(VkDevice, VkFence fence, const VkAllocationCallbacks*) {
    std::lock_guard lock(mockLock);
    mock.signaled.erase(fence);
}

VKAPI_ATTR VkResult VKAPI_CALL mockGetFenceStatus(VkDevice, VkFence fence) {
    std::lock_guard lock(mockLock);
    ++mock.fenceStatusCalls;
    if (mock.pollResult != VK_SUCCESS) return mock.pollResult;
    return mock.signaled.at(fence) ? VK_SUCCESS : VK_NOT_READY;
}

VKAPI_ATTR VkResult VKAPI_CALL mockWaitForFences(VkDevice, std::uint32_t, const VkFence* fences, VkBool32, std::uint64_t) {
    std::lock_guard lock(mockLock);
    ++mock.fenceWaits;
    if (mock.waitResult != VK_SUCCESS) return mock.waitResult;
    const auto fence = fences[0];
    CountGpuWait(!mock.signaled.at(fence));
    if (!mock.signaled.at(fence)) CompleteUntil([&](const Entry& entry) { return entry.fence == fence; });
    return mock.signaled.at(fence) ? VK_SUCCESS : VK_TIMEOUT;
}

VKAPI_ATTR VkResult VKAPI_CALL mockResetFences(VkDevice, std::uint32_t count, const VkFence* fences) {
    std::lock_guard lock(mockLock);
    for (std::uint32_t index = 0; index < count; ++index) mock.signaled.at(fences[index]) = false;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL mockCreateSemaphore(VkDevice, const VkSemaphoreCreateInfo*, const VkAllocationCallbacks*, VkSemaphore* semaphore) {
    std::lock_guard lock(mockLock);
    if (mock.createSemaphoreResult != VK_SUCCESS) return mock.createSemaphoreResult;
    *semaphore = reinterpret_cast<VkSemaphore>(mock.next++);
    ++mock.semaphoresCreated;
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL mockDestroySemaphore(VkDevice, VkSemaphore, const VkAllocationCallbacks*) {
    std::lock_guard lock(mockLock);
    ++mock.semaphoresDestroyed;
}

VKAPI_ATTR VkResult VKAPI_CALL mockGetSemaphoreCounterValue(VkDevice, VkSemaphore, std::uint64_t* value) {
    std::lock_guard lock(mockLock);
    if (!Owner()) {
        *value = mock.timelineValue;
        return VK_SUCCESS;
    }
    ++mock.counterReads;
    if (mock.pollResult != VK_SUCCESS) return mock.pollResult;
    *value = mock.timelineValue;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL mockWaitSemaphores(VkDevice, const VkSemaphoreWaitInfo* info, std::uint64_t) {
    if (!Owner()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return VK_TIMEOUT;
    }
    if (mock.duringWait) mock.duringWait();
    std::lock_guard lock(mockLock);
    ++mock.semaphoreWaits;
    if (mock.waitResult != VK_SUCCESS) return mock.waitResult;
    const auto target = info->pValues[0];
    CountGpuWait(mock.timelineValue < target);
    if (mock.timelineValue < target) CompleteUntil([&](const Entry& entry) { return entry.signal >= target; });
    return mock.timelineValue >= target ? VK_SUCCESS : VK_TIMEOUT;
}

VKAPI_ATTR VkResult VKAPI_CALL mockBeginCommandBuffer(VkCommandBuffer, const VkCommandBufferBeginInfo*) {
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL mockEndCommandBuffer(VkCommandBuffer) {
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL mockQueueSubmit(VkQueue, std::uint32_t, const VkSubmitInfo* submissions, VkFence fence) {
    std::lock_guard lock(mockLock);
    if (mock.submitResult != VK_SUCCESS) return mock.submitResult;
    Entry entry;
    entry.fence = fence;
    const auto* timeline = static_cast<const VkTimelineSemaphoreSubmitInfoKHR*>(submissions[0].pNext);
    if (submissions[0].waitSemaphoreCount != 0) entry.waitValue = timeline->pWaitSemaphoreValues[0];
    if (submissions[0].signalSemaphoreCount != 0) entry.signal = timeline->pSignalSemaphoreValues[0];
    ++mock.submits;
    if (fence != VK_NULL_HANDLE) ++mock.submitsWithFence;
    mock.queue.push_back(entry);
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL mockDeviceWaitIdle(VkDevice) {
    ++mock.idleWaits;
    return mock.idleResult;
}

VKAPI_ATTR void VKAPI_CALL mockCmdUpdateBuffer(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, const void*) {}
VKAPI_ATTR void VKAPI_CALL mockCmdPipelineBarrier(VkCommandBuffer, VkPipelineStageFlags, VkPipelineStageFlags, VkDependencyFlags, std::uint32_t, const VkMemoryBarrier*, std::uint32_t, const VkBufferMemoryBarrier*, std::uint32_t, const VkImageMemoryBarrier*) {}
VKAPI_ATTR void VKAPI_CALL mockCmdBeginQuery(VkCommandBuffer, VkQueryPool, std::uint32_t, VkQueryControlFlags) {}
VKAPI_ATTR void VKAPI_CALL mockCmdEndQuery(VkCommandBuffer, VkQueryPool, std::uint32_t) {}
VKAPI_ATTR void VKAPI_CALL mockCmdResetQueryPool(VkCommandBuffer, VkQueryPool, std::uint32_t, std::uint32_t) {}
VKAPI_ATTR void VKAPI_CALL mockCmdCopyQueryPoolResults(VkCommandBuffer, VkQueryPool, std::uint32_t, std::uint32_t, VkBuffer, VkDeviceSize, VkDeviceSize, VkQueryResultFlags) {}
VKAPI_ATTR void VKAPI_CALL mockCmdBindPipeline(VkCommandBuffer, VkPipelineBindPoint, VkPipeline) {}
VKAPI_ATTR void VKAPI_CALL mockCmdPushConstants(VkCommandBuffer, VkPipelineLayout, VkShaderStageFlags, std::uint32_t, std::uint32_t, const void*) {}
VKAPI_ATTR void VKAPI_CALL mockCmdDispatch(VkCommandBuffer, std::uint32_t, std::uint32_t, std::uint32_t) {}

PFN_vkVoidFunction VKAPI_CALL mockProc(VkDevice, const char* name) {
    static const std::map<std::string_view, PFN_vkVoidFunction> table{
        {"vkAllocateCommandBuffers", reinterpret_cast<PFN_vkVoidFunction>(mockAllocateCommandBuffers)},
        {"vkFreeCommandBuffers", reinterpret_cast<PFN_vkVoidFunction>(mockFreeCommandBuffers)},
        {"vkCreateFence", reinterpret_cast<PFN_vkVoidFunction>(mockCreateFence)},
        {"vkDestroyFence", reinterpret_cast<PFN_vkVoidFunction>(mockDestroyFence)},
        {"vkGetFenceStatus", reinterpret_cast<PFN_vkVoidFunction>(mockGetFenceStatus)},
        {"vkWaitForFences", reinterpret_cast<PFN_vkVoidFunction>(mockWaitForFences)},
        {"vkResetFences", reinterpret_cast<PFN_vkVoidFunction>(mockResetFences)},
        {"vkCreateSemaphore", reinterpret_cast<PFN_vkVoidFunction>(mockCreateSemaphore)},
        {"vkDestroySemaphore", reinterpret_cast<PFN_vkVoidFunction>(mockDestroySemaphore)},
        {"vkGetSemaphoreCounterValueKHR", reinterpret_cast<PFN_vkVoidFunction>(mockGetSemaphoreCounterValue)},
        {"vkWaitSemaphoresKHR", reinterpret_cast<PFN_vkVoidFunction>(mockWaitSemaphores)},
        {"vkBeginCommandBuffer", reinterpret_cast<PFN_vkVoidFunction>(mockBeginCommandBuffer)},
        {"vkEndCommandBuffer", reinterpret_cast<PFN_vkVoidFunction>(mockEndCommandBuffer)},
        {"vkQueueSubmit", reinterpret_cast<PFN_vkVoidFunction>(mockQueueSubmit)},
        {"vkDeviceWaitIdle", reinterpret_cast<PFN_vkVoidFunction>(mockDeviceWaitIdle)},
        {"vkCmdUpdateBuffer", reinterpret_cast<PFN_vkVoidFunction>(mockCmdUpdateBuffer)},
        {"vkCmdPipelineBarrier", reinterpret_cast<PFN_vkVoidFunction>(mockCmdPipelineBarrier)},
        {"vkCmdBeginQuery", reinterpret_cast<PFN_vkVoidFunction>(mockCmdBeginQuery)},
        {"vkCmdEndQuery", reinterpret_cast<PFN_vkVoidFunction>(mockCmdEndQuery)},
        {"vkCmdResetQueryPool", reinterpret_cast<PFN_vkVoidFunction>(mockCmdResetQueryPool)},
        {"vkCmdCopyQueryPoolResults", reinterpret_cast<PFN_vkVoidFunction>(mockCmdCopyQueryPoolResults)},
        {"vkCmdBindPipeline", reinterpret_cast<PFN_vkVoidFunction>(mockCmdBindPipeline)},
        {"vkCmdPushConstants", reinterpret_cast<PFN_vkVoidFunction>(mockCmdPushConstants)},
        {"vkCmdDispatch", reinterpret_cast<PFN_vkVoidFunction>(mockCmdDispatch)},
    };
    const auto it = table.find(name);
    return it == table.end() ? nullptr : it->second;
}

Context mockContext() {
    Context context{};
    context.device = reinterpret_cast<VkDevice>(mock.next++);
    context.queue = reinterpret_cast<VkQueue>(mock.next++);
    context.deviceProc = mockProc;
    return context;
}

void SetBatchFences(bool enabled) {
#ifdef _WIN32
    _putenv_s("APS5_BATCH_FENCES", enabled ? "1" : "");
#else
    if (enabled) setenv("APS5_BATCH_FENCES", "1", 1);
    else unsetenv("APS5_BATCH_FENCES");
#endif
}

std::array<std::byte, 0x20000> memory{};

std::uint64_t Address(int index) {
    return reinterpret_cast<std::uint64_t>(memory.data()) + 0x100u * static_cast<std::uint64_t>(index);
}

constexpr std::size_t Length = 0x100;

void Batch(Recorder& recorder, int index, bool hold = false) {
    recorder.NotePendingWrite(Address(index), Length);
    if (hold) recorder.HoldNextSubmit(reinterpret_cast<VkSemaphore>(std::uintptr_t{0xfeed}), ++mock.holdsRequested);
    recorder.Submit();
    if (Recorder::SubmitsUnlocked()) Recorder::FlushUnlockedSubmits();
}

bool Deferred(Mode mode) {
    return mode != Mode::NoTimeline && Recorder::SubmitsUnlocked();
}

bool Settled(const Recorder& recorder, int index) {
    return recorder.PendingWriteSettled(Address(index), Length);
}

void Begin(Mode mode) {
    mock = MockDevice{};
    mock.owner = std::this_thread::get_id();
    SetBatchFences(mode == Mode::Fenced);
}

std::unique_ptr<Recorder> Make(Mode mode) {
    auto recorder = std::make_unique<Recorder>(mockContext(), mode != Mode::NoTimeline);
    SetBatchFences(false);
    Expect(mode, recorder->HasTimeline() == (mode != Mode::NoTimeline), "the recorder's timeline does not match its configuration");
    return recorder;
}

void ExpectNoLeaks(Mode mode) {
    Expect(mode, mock.signaled.empty(), "a batch fence outlived the recorder");
    Expect(mode, mock.allocatedCommands == mock.freedCommands, "a command buffer outlived the recorder");
    Expect(mode, mock.semaphoresCreated == mock.semaphoresDestroyed, "the timeline outlived the recorder");
}

std::string Count(std::uint64_t value) {
    return std::to_string(value);
}

void Configuration(Mode mode) {
    Begin(mode);
    std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
    {
        const auto recorder = Make(mode);
        for (int index = 0; index < 20; ++index) {
            Batch(*recorder, index);
            if (index % 3 == 2) CompleteAll();
            recorder->Reap();
        }
        recorder->Sync();
        Expect(mode, recorder->Idle() && recorder->Submissions() == 20 && mock.submits == 20, "twenty batches were not all submitted and completed");
        if (mode == Mode::Fenceless) {
            Expect(mode, mock.fenceCreates == 0 && mock.submitsWithFence == 0, "fenceless batches made " + Count(mock.fenceCreates) + " fences and submitted " + Count(mock.submitsWithFence) + " with one");
            Expect(mode, mock.fenceStatusCalls == 0 && mock.fenceWaits == 0, "fenceless batches polled or waited on a fence");
        } else {
            Expect(mode, mock.fenceCreates != 0 && mock.submitsWithFence == mock.submits, "fenced batches were submitted without a fence of their own");
        }
    }
    ExpectNoLeaks(mode);
}

void ReapCost(Mode mode) {
    Begin(mode);
    std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
    {
        const auto recorder = Make(mode);
        for (int index = 0; index < 8; ++index) Batch(*recorder, index);
        Complete(4);
        mock.counterReads = mock.fenceStatusCalls = 0;
        Expect(mode, !recorder->Reap() && recorder->InFlightBatches() == 4, "a reap with four of eight batches complete did not retire exactly four");
        if (mode == Mode::Fenceless) Expect(mode, mock.counterReads == 1 && mock.fenceStatusCalls == 0, "a fenceless reap made " + Count(mock.counterReads) + " timeline reads and " + Count(mock.fenceStatusCalls) + " fence queries, not one read");
        else Expect(mode, mock.counterReads == 0 && mock.fenceStatusCalls == 5, "a fenced reap made " + Count(mock.counterReads) + " timeline reads and " + Count(mock.fenceStatusCalls) + " fence queries, not five");
        CompleteAll();
        mock.counterReads = mock.fenceStatusCalls = 0;
        Expect(mode, Settled(*recorder, 7) && Settled(*recorder, 4) && Settled(*recorder, 5) && Settled(*recorder, 7), "completed batches are not settled");
        if (mode == Mode::Fenceless) Expect(mode, mock.counterReads == 1, "the settled queries made " + Count(mock.counterReads) + " timeline reads, not one for all four");
        else Expect(mode, mock.fenceStatusCalls == 4, "the settled queries made " + Count(mock.fenceStatusCalls) + " fence queries, not four");
        mock.counterReads = mock.fenceStatusCalls = 0;
        Expect(mode, recorder->Reap() && recorder->Idle(), "a reap with every batch complete did not retire them all");
        if (mode == Mode::Fenceless) Expect(mode, mock.counterReads == 0 && mock.fenceStatusCalls == 0, "a reap after a read that covered every batch read the timeline again");
        else Expect(mode, mock.fenceStatusCalls == 4, "a fenced reap made " + Count(mock.fenceStatusCalls) + " fence queries, not four");
        mock.counterReads = mock.fenceStatusCalls = 0;
        Expect(mode, recorder->Reap() && mock.counterReads == 0 && mock.fenceStatusCalls == 0, "a reap with nothing in flight queried the GPU");
    }
    ExpectNoLeaks(mode);
}

void HeldFirstBatch(Mode mode) {
    Begin(mode);
    std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
    {
        const auto recorder = Make(mode);
        Batch(*recorder, 0, true);
        Batch(*recorder, 1);
        Batch(*recorder, 2);
        CompleteAll();
        Expect(mode, !recorder->Reap() && recorder->InFlightBatches() == 3, "a reap retired a batch behind a submission still waiting on its semaphore");
        Expect(mode, !Settled(*recorder, 0) && !Settled(*recorder, 1) && !Settled(*recorder, 2), "a batch behind a waiting submission counted as settled");
        Expect(mode, recorder->UnsignaledBatches() == 3, "batches behind a waiting submission were not all unsignaled");
        const auto info = recorder->DescribePendingWrite(Address(2), Length);
        Expect(mode, info.has_value() && !info->signaled && info->serial == 3, "the newest batch behind a waiting submission described as signaled");
        ReleaseHeld();
        CompleteAll();
        Expect(mode, Settled(*recorder, 0) && Settled(*recorder, 2) && recorder->UnsignaledBatches() == 0, "released batches are not settled");
        const auto done = recorder->DescribePendingWrite(Address(1), Length);
        Expect(mode, done.has_value() && done->signaled, "a completed batch described as unsignaled");
        Expect(mode, recorder->Reap() && recorder->Idle(), "a reap did not retire the released batches");
        Expect(mode, !recorder->DescribePendingWrite(Address(1), Length).has_value(), "a retired batch still describes a pending write");
    }
    ExpectNoLeaks(mode);
}

void DeferredFills(Mode mode) {
    Begin(mode);
    std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
    {
        const auto recorder = Make(mode);
        std::atomic<int> ran{0};
        const auto atSubmit = std::make_shared<DeferredFill>([&] { ran += 1; });
        recorder->DeferFill(atSubmit);
        Expect(mode, ran == 0 && !atSubmit->Done(), "a deferred fill ran before its batch was submitted or its owner released the mutex");
        Batch(*recorder, 0);
        Expect(mode, ran == 1 && atSubmit->Done(), "a submit did not run the deferred fill of its batch");
        Recorder::RunThreadFills();
        Expect(mode, ran == 1, "the owner ran again a fill the submit had already run");
        const auto byOwner = std::make_shared<DeferredFill>([&] { ran += 10; });
        recorder->DeferFill(byOwner);
        Recorder::RunThreadFills();
        Expect(mode, ran == 11 && byOwner->Done(), "the owner did not run its deferred fill");
        Batch(*recorder, 1);
        Expect(mode, ran == 11, "a submit ran again a fill its owner had already run");
        std::atomic<bool> started{false};
        std::atomic<bool> release{false};
        const auto racing = std::make_shared<DeferredFill>([&] {
            started = true;
            while (!release) std::this_thread::yield();
            ran += 100;
        });
        recorder->DeferFill(racing);
        std::thread owner([&] { racing->Run(); });
        while (!started) std::this_thread::yield();
        std::thread unblock([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            release = true;
        });
        Batch(*recorder, 2);
        Expect(mode, ran == 111 && racing->Done(), "a submit did not wait for the fill another thread was running");
        owner.join();
        unblock.join();
        Expect(mode, ran == 111, "a fill ran twice when its owner and a submit raced");
        const auto counts = Recorder::DeferredFillCounts();
        Expect(mode, counts.deferred >= 3 && counts.ranAtSubmit >= 1 && counts.ranByOwner >= 1, "the deferred fill counters missed a fill");
        CompleteAll();
        static_cast<void>(recorder->Reap());
    }
    ExpectNoLeaks(mode);
}

void PartialPrefix(Mode mode) {
    Begin(mode);
    std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
    {
        const auto recorder = Make(mode);
        Batch(*recorder, 0);
        Batch(*recorder, 1);
        Batch(*recorder, 2, true);
        Batch(*recorder, 3);
        CompleteAll();
        Expect(mode, Settled(*recorder, 0) && Settled(*recorder, 1), "the batches ahead of a waiting submission are not settled");
        Expect(mode, !Settled(*recorder, 2) && !Settled(*recorder, 3), "the waiting submission or the batch behind it counted as settled");
        const auto ahead = recorder->DescribePendingWrite(Address(1), Length);
        Expect(mode, ahead.has_value() && ahead->signaled && ahead->serial == 2, "the newest batch ahead of a waiting submission did not describe as signaled");
        const auto held = recorder->DescribePendingWrite(Address(2), Length);
        Expect(mode, held.has_value() && !held->signaled && held->serial == 3, "the waiting submission described as signaled");
        Expect(mode, !recorder->Reap() && recorder->InFlightBatches() == 2, "a reap did not stop at the waiting submission");
        Expect(mode, !Settled(*recorder, 2) && !Settled(*recorder, 3) && recorder->UnsignaledBatches() == 2, "the batches from the waiting submission on are not unsignaled");
        ReleaseHeld();
        CompleteAll();
        Expect(mode, recorder->Reap() && recorder->Idle(), "a reap did not retire the rest once the submission was released");
    }
    ExpectNoLeaks(mode);
}

void TimelineWaits(Mode mode) {
    if (mode == Mode::NoTimeline) return;
    Begin(mode);
    std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
    {
        const auto recorder = Make(mode);
        for (int index = 0; index < 5; ++index) Batch(*recorder, index, index == 3);
        recorder->WaitSerial(2);
        recorder->FinishUpTo(2);
        Expect(mode, recorder->InFlightBatches() == 3 && mock.semaphoreWaits == 1, "a wait for serial 2 and the completions up to it left " + Count(recorder->InFlightBatches()) + " batches in flight after " + Count(mock.semaphoreWaits) + " timeline waits");
        Expect(mode, mock.fenceWaits == (mode == Mode::Fenceless ? 0u : 2u), "the completions up to serial 2 made " + Count(mock.fenceWaits) + " fence waits");
        Expect(mode, Settled(*recorder, 0) && Settled(*recorder, 1) && !Settled(*recorder, 3), "the completions up to serial 2 changed what is settled beyond it");
        mock.semaphoreWaits = mock.fenceWaits = 0;
        recorder->SyncThrough(Address(2), Length, true);
        Expect(mode, recorder->InFlightBatches() == 2 && mock.semaphoreWaits == 1, "a sync through serial 3 left " + Count(recorder->InFlightBatches()) + " batches in flight after " + Count(mock.semaphoreWaits) + " timeline waits");
        Expect(mode, mock.fenceWaits == (mode == Mode::Fenceless ? 0u : 1u), "the sync through serial 3 made " + Count(mock.fenceWaits) + " fence waits");
        ReleaseHeld();
        recorder->Sync();
        Expect(mode, recorder->Idle(), "a sync left batches in flight");
    }
    ExpectNoLeaks(mode);
}

void LockedSyncThrough(Mode mode) {
    Begin(mode);
    std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
    {
        const auto recorder = Make(mode);
        for (int index = 0; index < 4; ++index) Batch(*recorder, index, index == 3);
        recorder->SyncThrough(Address(1), Length, false);
        Expect(mode, recorder->InFlightBatches() == 2, "a sync through serial 2 left " + Count(recorder->InFlightBatches()) + " batches in flight");
        Expect(mode, !Settled(*recorder, 2) && !Settled(*recorder, 3), "a sync through serial 2 completed the batches beyond it");
        CompleteAll();
        Expect(mode, Settled(*recorder, 2) && !Settled(*recorder, 3), "the batch ahead of a waiting submission is not settled after the sync");
        ReleaseHeld();
        recorder->Sync();
        Expect(mode, recorder->Idle(), "a sync left batches in flight");
    }
    ExpectNoLeaks(mode);
}

void SubmitFailure(Mode mode) {
    Begin(mode);
    std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
    {
        const auto recorder = Make(mode);
        Batch(*recorder, 0);
        mock.submitResult = VK_ERROR_OUT_OF_HOST_MEMORY;
        const bool deferred = Deferred(mode);
        bool failed = false;
        try {
            Batch(*recorder, 1);
            if (deferred) recorder->SettleUnlockedSubmits();
        } catch (const std::exception& error) {
            failed = std::string_view(error.what()).find("vkQueueSubmit recorder") != std::string_view::npos;
        }
        Expect(mode, failed, "a failed submission did not report its Vulkan failure");
        Expect(mode, !recorder->Recording() && recorder->Submissions() == (deferred ? 2u : 1u) && recorder->InFlightBatches() == 1 && mock.submits == 1, "a failed submission changed the batches in flight");
        mock.submitResult = VK_SUCCESS;
        Batch(*recorder, 2);
        if (mode != Mode::NoTimeline) Expect(mode, mock.queue.size() == 2 && mock.queue.back().signal == (deferred ? 3u : 2u), "the submission after a failed one did not take the next serial");
        CompleteAll();
        Expect(mode, Settled(*recorder, 0) && Settled(*recorder, 2) && recorder->Reap() && recorder->Idle(), "the batches around a failed submission did not complete");
        if (mode == Mode::Fenceless) Expect(mode, mock.fenceCreates == 0, "a failed submission made a fence");
    }
    ExpectNoLeaks(mode);
}

void FailedWait(Mode mode, VkResult result) {
    Begin(mode);
    std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
    {
        const auto recorder = Make(mode);
        Batch(*recorder, 0);
        Batch(*recorder, 1);
        mock.waitResult = result;
        bool failed = false;
        try {
            recorder->Sync();
        } catch (const std::exception& error) {
            const auto operation = mode == Mode::Fenceless ? "vkWaitSemaphoresKHR recorder" : "vkWaitForFences recorder";
            failed = std::string_view(error.what()).find(operation) != std::string_view::npos;
        }
        Expect(mode, failed, "a failed wait did not report its Vulkan failure");
        Expect(mode, recorder->InFlightBatches() == 1 && !recorder->Recording(), "a failed wait left " + Count(recorder->InFlightBatches()) + " batches in flight, not the one it did not reach");
        Expect(mode, mock.idleWaits == (result == VK_ERROR_DEVICE_LOST ? 0u : 1u), "a failed wait settled the device " + Count(mock.idleWaits) + " times");
        Expect(mode, !Settled(*recorder, 1), "a batch the GPU never completed counted as settled after a failed wait");
        mock.waitResult = VK_SUCCESS;
        recorder->Sync();
        Expect(mode, recorder->Idle(), "a sync after a failed wait left batches in flight");
    }
    ExpectNoLeaks(mode);
}

void FailedPoll(Mode mode) {
    Begin(mode);
    std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
    {
        const auto recorder = Make(mode);
        Batch(*recorder, 0);
        Batch(*recorder, 1);
        CompleteAll();
        mock.pollResult = VK_ERROR_DEVICE_LOST;
        Expect(mode, !recorder->Reap() && recorder->InFlightBatches() == 2, "a reap retired batches whose completion could not be read");
        Expect(mode, !Settled(*recorder, 0) && !Settled(*recorder, 1) && recorder->UnsignaledBatches() == 2, "batches whose completion could not be read counted as settled");
        mock.pollResult = VK_SUCCESS;
        Expect(mode, Settled(*recorder, 1) && recorder->Reap() && recorder->Idle(), "the batches were not retired once their completion could be read");
    }
    ExpectNoLeaks(mode);
}

void KeptBytesSettle(Mode mode) {
    const bool lockedWait = std::getenv("APS5_LOCKED_KEPT_BYTES_WAIT") != nullptr;
    const bool expectSettle = mode != Mode::NoTimeline && !lockedWait;
    constexpr auto Budget = Recorder::KeptBytesBudget;
    const auto site = std::getenv("APS5_DRAW_KEPT_BYTES_SETTLE") != nullptr ? AgcDriver::GuestMemory::GpuLockSite::Draw : AgcDriver::GuestMemory::GpuLockSite::Dispatch;
    Begin(mode);
    auto& gpu = AgcDriver::GuestMemory::GpuMutex();
    std::lock_guard hold(gpu);
    {
        const auto recorder = Make(mode);
        std::vector<std::weak_ptr<int>> kept;
        std::vector<int> completed;
        const auto submit = [&](int index) {
            auto object = std::make_shared<int>(index);
            kept.push_back(object);
            recorder->Keep(std::move(object), Budget);
            recorder->OnComplete([&completed, index] { completed.push_back(index); });
            recorder->Submit();
        };
        for (int index = 0; index < 2; ++index) submit(index);
        Expect(mode, !recorder->SettleKeptBytesUnlocked(site) && mock.lockedGpuWaits + mock.unlockedGpuWaits == 0, "a settle with twice the budget in flight waited for the GPU");
        for (int index = 2; index < 4; ++index) submit(index);
        bool otherTook = false;
        mock.duringWait = [&] {
            std::thread other([&] {
                if (!gpu.try_lock()) return;
                otherTook = true;
                gpu.unlock();
            });
            other.join();
        };
        const bool settled = recorder->SettleKeptBytesUnlocked(site);
        mock.duringWait = nullptr;
        Expect(mode, settled == expectSettle, std::string("the settle with four budgets in flight ") + (settled ? "waited" : "did not wait") + " without the mutex");
        Expect(mode, otherTook == expectSettle, std::string("another thread ") + (otherTook ? "took" : "could not take") + " the GPU mutex during the settle's wait");
        Expect(mode, gpu.HeldByThisThread() && gpu.DepthOnThisThread() == 1, "the settle did not take the GPU mutex back at the caller's depth");
        Expect(mode, mock.lockedGpuWaits == 0 && mock.unlockedGpuWaits == (expectSettle ? 1u : 0u), "the settle made " + Count(mock.lockedGpuWaits) + " GPU waits under the mutex and " + Count(mock.unlockedGpuWaits) + " without it");
        Expect(mode, completed.empty() && recorder->InFlightBatches() == 4 && recorder->InFlightKeptBytes() == 4 * Budget, "the settle finished batches or ran completions; the bound finishes them where it did before");
        Expect(mode, std::none_of(kept.begin(), kept.end(), [](const auto& object) { return object.expired(); }), "the settle released kept objects");
        recorder->BoundKeptBytes();
        Expect(mode, completed == std::vector<int>{0, 1}, "the bound did not run the completions of the two oldest batches in order");
        Expect(mode, recorder->InFlightBatches() == 2 && recorder->InFlightKeptBytes() == 2 * Budget, "the bound left " + Count(recorder->InFlightBatches()) + " batches and " + Count(recorder->InFlightKeptBytes()) + " kept bytes in flight");
        Expect(mode, kept[0].expired() && kept[1].expired() && !kept[2].expired() && !kept[3].expired(), "the bound did not release exactly the two oldest batches' objects");
        Expect(mode, mock.lockedGpuWaits == (expectSettle ? 0u : 2u), "the bound made " + Count(mock.lockedGpuWaits) + " GPU waits under the mutex after the settle");
        for (int index = 4; index < 6; ++index) submit(index);
        mock.lockedGpuWaits = mock.unlockedGpuWaits = 0;
        {
            std::lock_guard nested(gpu);
            Expect(mode, !recorder->SettleKeptBytesUnlocked(site) && gpu.DepthOnThisThread() == 2 && mock.lockedGpuWaits + mock.unlockedGpuWaits == 0, "a settle inside a nested hold gave up the caller's mutex or waited");
        }
        recorder->Sync();
        Expect(mode, completed == std::vector<int>{0, 1, 2, 3, 4, 5} && recorder->InFlightKeptBytes() == 0, "the sync after the settles did not complete every batch in order");
    }
    ExpectNoLeaks(mode);
}

void KeptBytesSettleOpenBatch(Mode mode) {
    const bool earlySwitch = std::getenv("APS5_EARLY_KEPT_BYTES_SETTLE") != nullptr && std::getenv("APS5_LOCKED_KEPT_BYTES_WAIT") == nullptr;
    const bool expectEarly = mode != Mode::NoTimeline && earlySwitch;
    constexpr auto Budget = Recorder::KeptBytesBudget;
    const auto site = std::getenv("APS5_DRAW_KEPT_BYTES_SETTLE") != nullptr ? AgcDriver::GuestMemory::GpuLockSite::Draw : AgcDriver::GuestMemory::GpuLockSite::Dispatch;
    Begin(mode);
    auto& gpu = AgcDriver::GuestMemory::GpuMutex();
    std::lock_guard hold(gpu);
    {
        const auto recorder = Make(mode);
        std::vector<std::shared_ptr<int>> owners;
        const auto submit = [&](std::size_t bytes) {
            auto object = std::make_shared<int>(static_cast<int>(owners.size()));
            recorder->KeepBytes(object.get(), bytes);
            recorder->Keep(object);
            owners.push_back(std::move(object));
            recorder->Submit();
        };
        for (int index = 0; index < 4; ++index) submit(Budget / 2);
        Expect(mode, recorder->InFlightKeptBytes() == 2 * Budget, "four half-budget batches do not fill the bound");
        recorder->KeepBytes(owners[3].get(), Budget / 2);
        Expect(mode, !recorder->SettleKeptBytesUnlocked(site) && mock.lockedGpuWaits + mock.unlockedGpuWaits == 0, "a settle waited for an open batch whose bytes are already in flight");
        recorder->Submit();
        mock.lockedGpuWaits = mock.unlockedGpuWaits = 0;
        recorder->Sync();
        mock.lockedGpuWaits = mock.unlockedGpuWaits = 0;
        owners.clear();
        for (int index = 0; index < 4; ++index) submit(Budget / 2);
        auto small = std::make_shared<int>(-1);
        recorder->KeepBytes(small.get(), Budget / 4);
        Expect(mode, !recorder->SettleKeptBytesUnlocked(site) && mock.lockedGpuWaits + mock.unlockedGpuWaits == 0, "a settle waited for an open batch under half the budget");
        auto big = std::make_shared<int>(-2);
        recorder->KeepBytes(big.get(), Budget);
        bool otherTook = false;
        mock.duringWait = [&] {
            std::thread other([&] {
                if (!gpu.try_lock()) return;
                otherTook = true;
                gpu.unlock();
            });
            other.join();
        };
        const bool settled = recorder->SettleKeptBytesUnlocked(site);
        mock.duringWait = nullptr;
        Expect(mode, settled == expectEarly && otherTook == expectEarly, std::string("the settle before a budget open batch ") + (settled ? "waited" : "did not wait") + " without the mutex");
        Expect(mode, gpu.DepthOnThisThread() == 1, "the settle did not take the GPU mutex back at the caller's depth");
        recorder->BoundKeptBytes();
        Expect(mode, recorder->InFlightKeptBytes() <= 2 * Budget, "the bound left more than twice the budget in flight");
        Expect(mode, !expectEarly || mock.lockedGpuWaits == 0, "the bound after an early settle made " + Count(mock.lockedGpuWaits) + " GPU waits under the mutex");
        Expect(mode, expectEarly || mode == Mode::NoTimeline || mock.lockedGpuWaits != 0, "without the early settle the bound did not wait under the mutex; the test no longer shows the cause");
        recorder->Sync();
        Expect(mode, recorder->InFlightKeptBytes() == 0, "the sync left kept bytes in flight");
    }
    ExpectNoLeaks(mode);
}

void TimelineCreationFails() {
    const auto mode = Mode::NoTimeline;
    Begin(mode);
    mock.createSemaphoreResult = VK_ERROR_OUT_OF_HOST_MEMORY;
    std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
    {
        Recorder recorder(mockContext(), true);
        Expect(mode, !recorder.HasTimeline(), "a recorder whose timeline failed to create still reports one");
        for (int index = 0; index < 3; ++index) Batch(recorder, index);
        Expect(mode, mock.fenceCreates != 0 && mock.submitsWithFence == mock.submits, "batches without a timeline were submitted without a fence");
        Complete(2);
        Expect(mode, !recorder.Reap() && recorder.InFlightBatches() == 1, "a reap without a timeline did not retire the two completed batches");
        recorder.Sync();
        Expect(mode, recorder.Idle(), "a sync without a timeline left batches in flight");
    }
    ExpectNoLeaks(mode);
}

std::vector<std::string> Walk(Mode mode) {
    std::vector<std::string> trace;
    Begin(mode);
    std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
    {
        const auto recorder = Make(mode);
        std::uint32_t state = 20260101;
        const auto next = [&](std::uint32_t bound) {
            state = state * 1664525u + 1013904223u;
            return (state >> 16) % bound;
        };
        int submitted = 0;
        for (int step = 0; step < 400; ++step) {
            std::string line;
            switch (next(8)) {
            case 0:
            case 1:
            case 2:
                if (submitted < 120) Batch(*recorder, submitted++, next(5) == 0);
                line = "submit";
                break;
            case 3:
            case 4:
                Complete(1 + next(3));
                line = "complete";
                break;
            case 5:
                ReleaseHeld();
                line = "release";
                break;
            case 6:
                line = std::string("reap ") + (recorder->Reap() ? "idle" : "busy");
                break;
            default:
                if (next(4) == 0) {
                    ReleaseHeld();
                    recorder->Sync();
                    line = "sync";
                } else {
                    line = "skip";
                }
                break;
            }
            line += " flight=" + std::to_string(recorder->InFlightBatches()) + " unsignaled=" + std::to_string(recorder->UnsignaledBatches()) + " settled=";
            for (int index = std::max(0, submitted - 12); index < submitted; ++index) line += Settled(*recorder, index) ? '1' : '0';
            trace.push_back(line);
        }
        ReleaseHeld();
        recorder->Sync();
        Expect(mode, recorder->Idle(), "the walk left batches in flight");
    }
    ExpectNoLeaks(mode);
    return trace;
}

void WalksAgree() {
    const auto reference = Walk(Mode::NoTimeline);
    for (const auto mode : {Mode::Fenceless, Mode::Fenced}) {
        const auto trace = Walk(mode);
        std::size_t step = 0;
        while (step < trace.size() && step < reference.size() && trace[step] == reference[step]) ++step;
        Expect(mode, step == reference.size() && trace.size() == reference.size(), "the walk of random submissions and completions diverged from the fence-only recorder at step " + std::to_string(step) + (step < trace.size() ? ": " + trace[step] + " against " + (step < reference.size() ? reference[step] : std::string("nothing")) : std::string()));
    }
}

}

int main() {
    try {
        for (const auto mode : Modes) {
            Configuration(mode);
            ReapCost(mode);
            HeldFirstBatch(mode);
            DeferredFills(mode);
            PartialPrefix(mode);
            TimelineWaits(mode);
            LockedSyncThrough(mode);
            SubmitFailure(mode);
            FailedWait(mode, VK_ERROR_DEVICE_LOST);
            FailedWait(mode, VK_ERROR_OUT_OF_HOST_MEMORY);
            FailedPoll(mode);
            KeptBytesSettle(mode);
            KeptBytesSettleOpenBatch(mode);
        }
        TimelineCreationFails();
        WalksAgree();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    if (failures != 0) {
        std::fprintf(stderr, "%d recorder batch fence checks failed\n", failures);
        return 1;
    }
    std::printf("recorder batch fence tests passed\n");
    return 0;
}
