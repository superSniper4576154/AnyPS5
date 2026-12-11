#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/RuntimeSwitches.hpp"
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
#include <utility>
#include <vector>

using namespace AgcDriver::Graphics;

namespace {

enum class Mode { Fenceless, Fenced };

constexpr std::array<Mode, 2> Modes{Mode::Fenceless, Mode::Fenced};

const char* Name(Mode mode) {
    return mode == Mode::Fenceless ? "fenceless" : "fenced timeline";
}

int failures = 0;

void Expect(Mode mode, bool condition, const std::string& what) {
    if (condition) return;
    std::fprintf(stderr, "FAIL (%s): %s\n", Name(mode), what.c_str());
    ++failures;
}

std::string Count(std::uint64_t value) {
    return std::to_string(value);
}

struct Entry {
    VkFence fence = VK_NULL_HANDLE;
    std::uint64_t signal = 0;
    bool done = false;
    bool underGpuMutex = false;
    std::uint64_t directOpsBefore = 0;
};

struct MockDevice {
    std::uintptr_t next = 1;
    std::thread::id owner = std::this_thread::get_id();
    std::map<VkFence, bool> signaled;
    std::vector<Entry> queue;
    std::uint64_t timelineValue = 0;
    std::uint64_t directOps = 0;
    std::vector<std::uint64_t> submitsBeforeDirectOp;
    std::uint64_t allocatedCommands = 0;
    std::uint64_t freedCommands = 0;
    std::atomic<bool> blockSubmits{false};
    std::atomic<bool> inSubmit{false};
    std::atomic<bool> releaseSubmit{false};
    VkResult failNext = VK_SUCCESS;
    std::uint64_t idleWaits = 0;
};

MockDevice* mock = nullptr;
std::recursive_mutex mockLock;

void Finish(Entry& entry) {
    entry.done = true;
    if (entry.fence != VK_NULL_HANDLE) mock->signaled.at(entry.fence) = true;
    mock->timelineValue = std::max(mock->timelineValue, entry.signal);
}

void CompleteThrough(std::uint64_t serial) {
    std::lock_guard lock(mockLock);
    for (auto& entry : mock->queue) {
        if (entry.signal > serial) return;
        if (!entry.done) Finish(entry);
    }
}

void CompleteAll() {
    CompleteThrough(std::numeric_limits<std::uint64_t>::max());
}

std::size_t Submitted() {
    std::lock_guard lock(mockLock);
    return mock->queue.size();
}

VKAPI_ATTR VkResult VKAPI_CALL mockAllocateCommandBuffers(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer* commands) {
    std::lock_guard lock(mockLock);
    *commands = reinterpret_cast<VkCommandBuffer>(mock->next++);
    ++mock->allocatedCommands;
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL mockFreeCommandBuffers(VkDevice, VkCommandPool, std::uint32_t count, const VkCommandBuffer*) {
    std::lock_guard lock(mockLock);
    mock->freedCommands += count;
}

VKAPI_ATTR VkResult VKAPI_CALL mockCreateFence(VkDevice, const VkFenceCreateInfo*, const VkAllocationCallbacks*, VkFence* fence) {
    std::lock_guard lock(mockLock);
    *fence = reinterpret_cast<VkFence>(mock->next++);
    mock->signaled[*fence] = false;
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL mockDestroyFence(VkDevice, VkFence fence, const VkAllocationCallbacks*) {
    std::lock_guard lock(mockLock);
    mock->signaled.erase(fence);
}

VKAPI_ATTR VkResult VKAPI_CALL mockGetFenceStatus(VkDevice, VkFence fence) {
    std::lock_guard lock(mockLock);
    return mock->signaled.at(fence) ? VK_SUCCESS : VK_NOT_READY;
}

VKAPI_ATTR VkResult VKAPI_CALL mockWaitForFences(VkDevice, std::uint32_t, const VkFence* fences, VkBool32, std::uint64_t) {
    std::lock_guard lock(mockLock);
    for (auto& entry : mock->queue) {
        if (!entry.done) Finish(entry);
        if (entry.fence == fences[0]) return VK_SUCCESS;
    }
    return VK_ERROR_DEVICE_LOST;
}

VKAPI_ATTR VkResult VKAPI_CALL mockResetFences(VkDevice, std::uint32_t count, const VkFence* fences) {
    std::lock_guard lock(mockLock);
    for (std::uint32_t index = 0; index < count; ++index) mock->signaled.at(fences[index]) = false;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL mockCreateSemaphore(VkDevice, const VkSemaphoreCreateInfo*, const VkAllocationCallbacks*, VkSemaphore* semaphore) {
    std::lock_guard lock(mockLock);
    *semaphore = reinterpret_cast<VkSemaphore>(mock->next++);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL mockDestroySemaphore(VkDevice, VkSemaphore, const VkAllocationCallbacks*) {}

VKAPI_ATTR VkResult VKAPI_CALL mockGetSemaphoreCounterValue(VkDevice, VkSemaphore, std::uint64_t* value) {
    std::lock_guard lock(mockLock);
    *value = mock->timelineValue;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL mockWaitSemaphores(VkDevice, const VkSemaphoreWaitInfo* info, std::uint64_t timeout) {
    if (std::this_thread::get_id() != mock->owner) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return VK_TIMEOUT;
    }
    std::lock_guard lock(mockLock);
    const auto target = info->pValues[0];
    for (auto& entry : mock->queue) {
        if (mock->timelineValue >= target) break;
        if (!entry.done) Finish(entry);
    }
    if (mock->timelineValue >= target) return VK_SUCCESS;
    if (timeout < 1'000'000'000ull) return VK_TIMEOUT;
    return VK_ERROR_DEVICE_LOST;
}

VKAPI_ATTR VkResult VKAPI_CALL mockBeginCommandBuffer(VkCommandBuffer, const VkCommandBufferBeginInfo*) {
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL mockEndCommandBuffer(VkCommandBuffer) {
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL mockQueueSubmit(VkQueue, std::uint32_t, const VkSubmitInfo* submissions, VkFence fence) {
    if (mock->blockSubmits.load()) {
        mock->inSubmit.store(true);
        const auto start = std::chrono::steady_clock::now();
        while (!mock->releaseSubmit.load() && std::chrono::steady_clock::now() - start < std::chrono::seconds(5)) std::this_thread::yield();
        mock->inSubmit.store(false);
    }
    std::lock_guard lock(mockLock);
    if (mock->failNext != VK_SUCCESS) return std::exchange(mock->failNext, VK_SUCCESS);
    Entry entry;
    entry.fence = fence;
    entry.underGpuMutex = AgcDriver::GuestMemory::GpuMutex().HeldByThisThread();
    entry.directOpsBefore = mock->directOps;
    if (submissions[0].signalSemaphoreCount != 0) {
        const auto* timeline = static_cast<const VkTimelineSemaphoreSubmitInfoKHR*>(submissions[0].pNext);
        entry.signal = timeline->pSignalSemaphoreValues[0];
    }
    mock->queue.push_back(entry);
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL mockDeviceWaitIdle(VkDevice) {
    std::lock_guard lock(mockLock);
    ++mock->idleWaits;
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL mockCmdPipelineBarrier(VkCommandBuffer, VkPipelineStageFlags, VkPipelineStageFlags, VkDependencyFlags, std::uint32_t, const VkMemoryBarrier*, std::uint32_t, const VkBufferMemoryBarrier*, std::uint32_t, const VkImageMemoryBarrier*) {}
VKAPI_ATTR void VKAPI_CALL mockCmdUpdateBuffer(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, const void*) {}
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
        {"vkCmdPipelineBarrier", reinterpret_cast<PFN_vkVoidFunction>(mockCmdPipelineBarrier)},
        {"vkCmdUpdateBuffer", reinterpret_cast<PFN_vkVoidFunction>(mockCmdUpdateBuffer)},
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
    context.device = reinterpret_cast<VkDevice>(mock->next++);
    context.queue = reinterpret_cast<VkQueue>(mock->next++);
    context.deviceProc = mockProc;
    return context;
}

void SetEnvironment(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value != nullptr ? value : "");
#else
    if (value != nullptr) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

auto& Gpu() {
    return AgcDriver::GuestMemory::GpuMutex();
}

std::unique_ptr<MockDevice> current;

std::unique_ptr<Recorder> Begin(Mode mode, bool whenIdle, bool unlocked) {
    current = std::make_unique<MockDevice>();
    mock = current.get();
    RuntimeSwitches::Assign(RuntimeSwitch::SubmitWhenIdle, whenIdle);
    RuntimeSwitches::Assign(RuntimeSwitch::SubmitUnlocked, unlocked);
    SetEnvironment("APS5_BATCH_FENCES", mode == Mode::Fenced ? "1" : nullptr);
    auto recorder = std::make_unique<Recorder>(mockContext(), true);
    SetEnvironment("APS5_BATCH_FENCES", nullptr);
    return recorder;
}

void End(Mode mode, std::unique_ptr<Recorder> recorder, bool contiguous = true) {
    {
        std::lock_guard gpu(Gpu());
        recorder.reset();
    }
    Expect(mode, Recorder::UnlockedSubmitsPending() == 0, "a deferred submit outlived the recorder");
    std::lock_guard lock(mockLock);
    Expect(mode, mock->signaled.empty() && mock->allocatedCommands == mock->freedCommands, "a batch outlived the recorder");
    for (std::size_t index = 0; contiguous && index < mock->queue.size(); ++index) Expect(mode, mock->queue[index].signal == index + 1, "submission " + Count(index) + " signaled the timeline with " + Count(mock->queue[index].signal) + ", not its serial " + Count(index + 1));
    RuntimeSwitches::Assign(RuntimeSwitch::SubmitWhenIdle, false);
    RuntimeSwitches::Assign(RuntimeSwitch::SubmitUnlocked, false);
}

void Record(Recorder& recorder, std::uint32_t commands) {
    for (std::uint32_t index = 0; index < commands; ++index) recorder.CountCommand(recorder.Commands());
}

void IdleSubmitWaitsForMinimumAndDryGpu(Mode mode) {
    auto recorder = Begin(mode, true, false);
    const auto minimum = Recorder::IdleSubmitCommands();
    Expect(mode, minimum == 4, "the default idle submit minimum is " + Count(minimum) + ", not 4");
    {
        std::lock_guard gpu(Gpu());
        Record(*recorder, minimum - 1);
        Expect(mode, !recorder->SubmitWhenIdle() && Submitted() == 0 && recorder->OpenCommands() == minimum - 1, "a batch below the minimum was submitted to an idle GPU");
        Record(*recorder, 1);
        Expect(mode, recorder->SubmitWhenIdle() && Submitted() == 1 && !recorder->Recording(), "a batch at the minimum was not submitted to an idle GPU");
        Record(*recorder, minimum + 3);
        const auto busyBefore = Recorder::IdleSubmitCounts().busyChecks;
        Expect(mode, !recorder->SubmitWhenIdle() && Submitted() == 1 && recorder->OpenCommands() == minimum + 3, "a batch was submitted while the GPU still ran the previous one");
        Expect(mode, Recorder::IdleSubmitCounts().busyChecks == busyBefore + 1, "a check that found the GPU busy was not counted");
        CompleteAll();
        Expect(mode, recorder->SubmitWhenIdle() && Submitted() == 2 && recorder->OpenCommands() == 0, "a batch was not submitted once the GPU ran dry");
        Expect(mode, !recorder->SubmitWhenIdle() && Submitted() == 2, "an idle submit was made with no batch open");
        recorder->Sync();
    }
    End(mode, std::move(recorder));
}

void OpenWorkDeadlineSubmitsToBusyGpu(Mode mode) {
    auto recorder = Begin(mode, true, false);
    const auto minimum = Recorder::IdleSubmitCommands();
    Expect(mode, Recorder::OpenWorkDeadline() == std::chrono::microseconds(2000), "APS5_SUBMIT_OPEN_WORK_US did not take effect");
    {
        std::lock_guard gpu(Gpu());
        Record(*recorder, minimum);
        Expect(mode, recorder->SubmitWhenIdle() && Submitted() == 1, "a batch at the minimum was not submitted to an idle GPU");
        Record(*recorder, minimum);
        Expect(mode, !recorder->SubmitWhenIdle() && Submitted() == 1, "a batch younger than the deadline was submitted while the GPU still ran the previous one");
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        Expect(mode, recorder->SubmitWhenIdle() && Submitted() == 2 && recorder->OpenCommands() == 0, "a batch older than the deadline was not submitted to the busy GPU");
        Record(*recorder, minimum - 1);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        Expect(mode, !recorder->SubmitWhenIdle() && Submitted() == 2, "a batch below the minimum was submitted at the deadline");
        recorder->Submit();
        CompleteAll();
        recorder->Sync();
    }
    End(mode, std::move(recorder));
}

void IdleSubmitOffByDefault(Mode mode) {
    auto recorder = Begin(mode, false, false);
    {
        std::lock_guard gpu(Gpu());
        Record(*recorder, 64);
        Expect(mode, !recorder->SubmitWhenIdle() && Submitted() == 0 && recorder->Recording(), "with APS5_SUBMIT_WHEN_IDLE off a batch was submitted to an idle GPU");
        recorder->Submit();
        recorder->Sync();
    }
    End(mode, std::move(recorder));
}

void IdleSubmitCountsUnmatchedBuffers(Mode mode) {
    auto recorder = Begin(mode, true, false);
    {
        std::lock_guard gpu(Gpu());
        const auto commands = recorder->Commands();
        recorder->CountCommand(reinterpret_cast<VkCommandBuffer>(std::uintptr_t{0xdead}));
        Expect(mode, recorder->OpenCommands() == 0, "a command recorded into another command buffer was counted in the open batch");
        recorder->NoteGuestWork(commands);
        Expect(mode, recorder->OpenCommands() == 1, "guest work noted in the open batch was not counted");
        recorder->Submit();
        recorder->Sync();
    }
    End(mode, std::move(recorder));
}

void UnlockedSubmitsAfterRelease(Mode mode) {
    auto recorder = Begin(mode, false, true);
    Gpu().lock();
    for (int index = 0; index < 3; ++index) {
        Record(*recorder, 1);
        recorder->Submit();
    }
    Expect(mode, Submitted() == 0, "with APS5_SUBMIT_UNLOCKED a batch reached vkQueueSubmit while the GPU mutex was held");
    Expect(mode, recorder->Submissions() == 3 && recorder->InFlightBatches() == 3 && Recorder::UnlockedSubmitsPending() == 3, "deferred batches did not take their serials and go in flight at Submit");
    Gpu().lock();
    Gpu().unlock();
    Expect(mode, Submitted() == 0, "an inner release of the GPU mutex made the deferred submits");
    Gpu().unlock();
    {
        std::lock_guard lock(mockLock);
        Expect(mode, mock->queue.size() == 3, "the outermost release of the GPU mutex made " + Count(mock->queue.size()) + " of the 3 deferred submits");
        for (const auto& entry : mock->queue) Expect(mode, !entry.underGpuMutex, "a deferred submit was made under the GPU mutex");
    }
    Expect(mode, Recorder::UnlockedSubmitsPending() == 0, "deferred submits stayed pending after the release");
    {
        std::lock_guard gpu(Gpu());
        recorder->Sync();
        Expect(mode, recorder->Idle(), "a sync after deferred submits left batches in flight");
    }
    End(mode, std::move(recorder));
}

void UnlockedSubmitsBeforeQueueUse(Mode mode) {
    auto recorder = Begin(mode, false, true);
    {
        std::lock_guard gpu(Gpu());
        Record(*recorder, 1);
        recorder->Submit();
        Record(*recorder, 1);
        recorder->Submit();
        {
            const Recorder::QueueAccess access;
            std::lock_guard lock(mockLock);
            mock->submitsBeforeDirectOp.push_back(mock->queue.size());
            ++mock->directOps;
        }
        Record(*recorder, 1);
        recorder->Submit();
        Expect(mode, Submitted() == 2, "a submit deferred after a direct queue use was made before the release");
    }
    {
        std::lock_guard lock(mockLock);
        Expect(mode, mock->submitsBeforeDirectOp.size() == 1 && mock->submitsBeforeDirectOp[0] == 2, "a direct queue use under the GPU mutex ran before the 2 batches deferred ahead of it were submitted");
        Expect(mode, mock->queue.size() == 3 && mock->queue[2].directOpsBefore == 1 && mock->queue[1].directOpsBefore == 0, "the deferred submits and the direct queue use reached the queue out of order");
        Expect(mode, mock->queue[0].underGpuMutex && mock->queue[1].underGpuMutex && !mock->queue[2].underGpuMutex, "the queue use did not make the earlier deferred submits itself, or the later one was not left to the release");
    }
    {
        std::lock_guard gpu(Gpu());
        recorder->Sync();
    }
    End(mode, std::move(recorder));
}

void UnlockedSubmitsBeforeWaits(Mode mode) {
    auto recorder = Begin(mode, false, true);
    {
        std::lock_guard gpu(Gpu());
        Record(*recorder, 1);
        recorder->Submit();
        Record(*recorder, 1);
        recorder->Submit();
        Expect(mode, Submitted() == 0, "deferred batches were submitted before any wait");
        recorder->Sync();
        Expect(mode, recorder->Idle() && Submitted() == 2, "a sync under the GPU mutex did not submit and finish its own deferred batches");
        Record(*recorder, 1);
        const auto serial = recorder->SubmitAndEpoch();
        Expect(mode, serial == 3 && Submitted() == 2, "the third deferred batch was submitted early or took serial " + Count(serial));
        recorder->WaitSerial(serial);
        Expect(mode, Submitted() == 3, "a timeline wait under the GPU mutex did not submit the batch it waits for");
        recorder->FinishUpTo(serial);
        Record(*recorder, 1);
        recorder->Submit();
        Expect(mode, Submitted() == 3, "the fourth deferred batch was submitted before the release or a wait");
        const bool reached = recorder->WaitSerialFor(4, 0);
        Expect(mode, reached && Submitted() == 4, "a polled wait did not submit the deferred batch it polls for");
        recorder->Sync();
    }
    End(mode, std::move(recorder));
}

void UnlockedSubmitLeavesMutexFree(Mode mode) {
    auto recorder = Begin(mode, false, true);
    mock->blockSubmits.store(true);
    std::thread submitter([&] {
        std::lock_guard gpu(Gpu());
        Record(*recorder, 1);
        recorder->Submit();
    });
    const auto start = std::chrono::steady_clock::now();
    while (!mock->inSubmit.load() && std::chrono::steady_clock::now() - start < std::chrono::seconds(5)) std::this_thread::yield();
    Expect(mode, mock->inSubmit.load(), "the deferred submit never reached vkQueueSubmit");
    const bool free = Gpu().try_lock();
    mock->releaseSubmit.store(true);
    if (free) Gpu().unlock();
    Expect(mode, free, "the GPU mutex stayed held while vkQueueSubmit ran");
    submitter.join();
    mock->blockSubmits.store(false);
    {
        std::lock_guard gpu(Gpu());
        recorder->Sync();
    }
    End(mode, std::move(recorder));
}

void UnlockedSubmitsKeepOrderAcrossThreads(Mode mode) {
    auto recorder = Begin(mode, false, true);
    constexpr int Threads = 4;
    constexpr int PerThread = 200;
    std::vector<std::thread> threads;
    for (int thread = 0; thread < Threads; ++thread) {
        threads.emplace_back([&] {
            for (int index = 0; index < PerThread; ++index) {
                std::lock_guard gpu(Gpu());
                Record(*recorder, 1);
                recorder->Submit();
                if (index % 16 == 0) recorder->Reap();
            }
        });
    }
    for (auto& thread : threads) thread.join();
    Expect(mode, Submitted() == static_cast<std::size_t>(Threads * PerThread), "only " + Count(Submitted()) + " of the deferred submits reached the queue");
    {
        std::lock_guard gpu(Gpu());
        recorder->Sync();
    }
    End(mode, std::move(recorder));
}

void LockedSubmitWithSwitchOff(Mode mode) {
    auto recorder = Begin(mode, false, false);
    {
        std::lock_guard gpu(Gpu());
        Record(*recorder, 1);
        recorder->Submit();
        Expect(mode, Submitted() == 1 && Recorder::UnlockedSubmitsPending() == 0, "with APS5_SUBMIT_UNLOCKED off the submit was deferred");
        recorder->Sync();
    }
    End(mode, std::move(recorder));
}

void IdleSubmitWithUnlockedSubmits(Mode mode) {
    auto recorder = Begin(mode, true, true);
    Gpu().lock();
    Record(*recorder, Recorder::IdleSubmitCommands());
    Expect(mode, recorder->SubmitWhenIdle(), "an idle GPU did not take the batch");
    Record(*recorder, Recorder::IdleSubmitCommands());
    CompleteAll();
    Expect(mode, !recorder->SubmitWhenIdle(), "a batch went out while the previous one was only deferred, not yet on the GPU");
    Gpu().unlock();
    CompleteAll();
    Gpu().lock();
    Expect(mode, recorder->SubmitWhenIdle(), "the batch did not go out once the deferred one was submitted and done");
    recorder->Sync();
    Gpu().unlock();
    End(mode, std::move(recorder));
}

void UnlockedWaitSubmitsOnlyThrough(Mode mode) {
    auto recorder = Begin(mode, false, true);
    {
        std::lock_guard gpu(Gpu());
        for (int index = 0; index < 3; ++index) {
            Record(*recorder, 1);
            recorder->Submit();
        }
        const auto before = Recorder::UnlockedSubmitCounts();
        recorder->WaitSerial(1);
        Expect(mode, Submitted() == 1, "a wait for the first deferred batch under the GPU mutex submitted " + Count(Submitted()) + " batches, not only the one it waits for");
        recorder->FinishUpTo(1);
        Expect(mode, Submitted() == 1 && Recorder::UnlockedSubmitsPending() == 2, "finishing the first batch submitted the deferred batches behind it under the GPU mutex");
        Record(*recorder, 1);
        recorder->Submit();
        CompleteAll();
        recorder->Reap();
        Expect(mode, Submitted() == 1, "a reap submitted deferred batches under the GPU mutex");
        const auto after = Recorder::UnlockedSubmitCounts();
        Expect(mode, after.underWait == before.underWait + 1 && after.underQueueUse == before.underQueueUse, "the submits under the GPU mutex were not counted by the wait that made them");
    }
    {
        std::lock_guard lock(mockLock);
        Expect(mode, mock->queue.size() == 4, "the release left " + Count(4 - mock->queue.size()) + " deferred submits unmade");
        Expect(mode, mock->queue.size() == 4 && mock->queue[0].underGpuMutex && !mock->queue[1].underGpuMutex && !mock->queue[2].underGpuMutex && !mock->queue[3].underGpuMutex, "a batch other than the waited-for one was submitted under the GPU mutex");
    }
    {
        std::lock_guard gpu(Gpu());
        recorder->Sync();
    }
    End(mode, std::move(recorder));
}

bool ReportsSubmitFailure(const std::function<void()>& action) {
    try {
        action();
    } catch (const std::exception& error) {
        const std::string_view what(error.what());
        return what.find("vkQueueSubmit recorder") != std::string_view::npos && what.find(std::to_string(VK_ERROR_DEVICE_LOST)) != std::string_view::npos;
    }
    return false;
}

int deviceLostReports = 0;

void UnlockedSubmitFailureReported(Mode mode) {
    auto recorder = Begin(mode, false, true);
    {
        std::lock_guard gpu(Gpu());
        Record(*recorder, 1);
        recorder->Submit();
    }
    const auto before = Recorder::UnlockedSubmitCounts();
    {
        std::lock_guard lock(mockLock);
        mock->failNext = VK_ERROR_DEVICE_LOST;
    }
    {
        std::lock_guard gpu(Gpu());
        for (int index = 0; index < 2; ++index) {
            Record(*recorder, 1);
            recorder->Submit();
        }
    }
    const auto after = Recorder::UnlockedSubmitCounts();
    Expect(mode, Submitted() == 1 && Recorder::UnlockedSubmitsPending() == 0, "the deferred submits after a failed one were made or left pending");
    Expect(mode, after.failed == before.failed + 1 && after.dropped == before.dropped + 1, "the failed deferred submit and the one dropped behind it were not counted");
    Expect(mode, deviceLostReports == 1, "a deferred submit that lost the device was not reported to the device-lost hook");
    {
        std::lock_guard lock(mockLock);
        Expect(mode, mock->idleWaits == 1, "a deferred submit that lost the device did not wait for the device to go idle");
    }
    Expect(mode, ReportsSubmitFailure([&] { recorder->WaitSerial(3); }), "a wait without the GPU mutex for a batch behind a failed deferred submit did not report the failure");
    {
        std::lock_guard gpu(Gpu());
        Record(*recorder, 1);
        Expect(mode, ReportsSubmitFailure([&] { recorder->Submit(); }), "the next submit did not report the failed deferred submit");
        Expect(mode, recorder->Recording() && recorder->InFlightBatches() == 1 && recorder->Submissions() == 3, "the failed deferred submit left " + Count(recorder->InFlightBatches()) + " batches in flight, not the one submitted before it");
        Expect(mode, !ReportsSubmitFailure([&] { recorder->Submit(); }), "a failed deferred submit was reported twice");
        recorder->Sync();
        Expect(mode, recorder->Idle() && Submitted() == 2, "the batch after a reported failure was not submitted and finished");
    }
    {
        std::lock_guard lock(mockLock);
        Expect(mode, mock->queue.back().signal == 4, "the batch after a failed deferred submit signaled " + Count(mock->queue.back().signal) + ", not the next serial 4");
    }
    End(mode, std::move(recorder), false);
}

void UnlockedSubmitFailureAtWait(Mode mode) {
    auto recorder = Begin(mode, false, true);
    {
        std::lock_guard lock(mockLock);
        mock->failNext = VK_ERROR_DEVICE_LOST;
    }
    {
        std::lock_guard gpu(Gpu());
        Record(*recorder, 1);
        recorder->Submit();
        Record(*recorder, 1);
        recorder->Submit();
        Expect(mode, ReportsSubmitFailure([&] { recorder->Sync(); }), "a sync did not report the failure of its deferred submit");
        Expect(mode, recorder->Idle() && Submitted() == 0 && Recorder::UnlockedSubmitsPending() == 0, "the batches of a failed deferred submit stayed in flight or pending");
        Record(*recorder, 1);
        recorder->Submit();
        recorder->Sync();
        Expect(mode, recorder->Idle() && Submitted() == 1, "the batch after a failed deferred submit was not submitted and finished");
    }
    End(mode, std::move(recorder), false);
}

}

int main(int argc, char** argv) {
    Recorder::SetDeviceLostHookForTest([] { ++deviceLostReports; });
    if (argc == 2 && std::string_view(argv[1]) == "--open-work-deadline") {
        SetEnvironment("APS5_SUBMIT_OPEN_WORK_US", "2000");
        try {
            for (const auto mode : Modes) OpenWorkDeadlineSubmitsToBusyGpu(mode);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "%s\n", error.what());
            return 1;
        }
        if (failures != 0) {
            std::fprintf(stderr, "%d open work deadline checks failed\n", failures);
            return 1;
        }
        std::printf("open work deadline tests passed\n");
        return 0;
    }
    try {
        for (const auto mode : Modes) {
            IdleSubmitWaitsForMinimumAndDryGpu(mode);
            IdleSubmitOffByDefault(mode);
            IdleSubmitCountsUnmatchedBuffers(mode);
            LockedSubmitWithSwitchOff(mode);
            UnlockedSubmitsAfterRelease(mode);
            UnlockedSubmitsBeforeQueueUse(mode);
            UnlockedSubmitsBeforeWaits(mode);
            UnlockedSubmitLeavesMutexFree(mode);
            UnlockedSubmitsKeepOrderAcrossThreads(mode);
            IdleSubmitWithUnlockedSubmits(mode);
            UnlockedWaitSubmitsOnlyThrough(mode);
            UnlockedSubmitFailureReported(mode);
            UnlockedSubmitFailureAtWait(mode);
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    if (failures != 0) {
        std::fprintf(stderr, "%d recorder early submit checks failed\n", failures);
        return 1;
    }
    std::printf("recorder early submit tests passed\n");
    return 0;
}
