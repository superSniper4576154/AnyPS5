#include "BatchHold.hpp"
#include "VulkanTestDevice.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestBufferMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/SpanIndex.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace AgcDriver {

struct VulkanDeviceTestAccess {
    static Graphics::Context ContextOf(const VulkanDevice& device) { return device.graphicsContext(); }
};

}

namespace {

using namespace AgcDriver::Graphics;
using AgcDriver::GuestMemory::GpuMutex;

constexpr std::size_t BlockBytes = std::size_t{1} << 20u;
constexpr auto Settle = std::chrono::milliseconds(30);

bool Reached(const std::function<bool()>& condition, std::chrono::milliseconds limit = std::chrono::seconds(5)) {
    const auto deadline = std::chrono::steady_clock::now() + limit;
    while (!condition()) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    return true;
}

bool UnderMutex(const std::function<bool()>& condition) {
    return Reached([&] {
        std::unique_lock lock(GpuMutex(), std::try_to_lock);
        return lock.owns_lock() && condition();
    });
}

class Allocation {
public:
    Allocation() {
#ifdef _WIN32
        data = VirtualAlloc(nullptr, BlockBytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
        data = std::aligned_alloc(65536, BlockBytes);
#endif
        Require(data != nullptr, "cannot allocate guest memory");
        GuestAllocations::Mutation().Add(data, BlockBytes, true, true, true);
    }

    ~Allocation() {
        if (data == nullptr) return;
        try {
            GuestAllocations::Mutation().Remove(data);
        } catch (const std::exception& error) {
            std::cerr << "allocation cleanup failed: " << error.what() << '\n';
        }
        Free();
    }

    Allocation(const Allocation&) = delete;
    Allocation& operator=(const Allocation&) = delete;

    std::uint64_t Address() const { return reinterpret_cast<std::uint64_t>(data); }
    void* Data() const { return data; }

    void Free() {
#ifdef _WIN32
        VirtualFree(data, 0, MEM_RELEASE);
#else
        std::free(data);
#endif
        data = nullptr;
    }

private:
    void* data = nullptr;
};

class Unmapping {
public:
    Unmapping(Allocation& allocation, std::function<void()> check = {}) : worker([this, &allocation, check = std::move(check)] {
        try {
            GuestAllocations::Mutation mutation;
            mutation.Unmap(allocation.Data(), BlockBytes, [&](const void*, std::size_t, const void*, bool) {
                if (check) check();
                allocation.Free();
                applied.store(true);
            });
        } catch (...) {
            failure = std::current_exception();
        }
        finished.store(true);
    }) {}

    ~Unmapping() {
        if (worker.joinable()) worker.join();
    }

    bool Applied() const { return applied.load(); }

    void Finish(const std::string& what) {
        const bool ended = Reached([&] { return finished.load(); });
        if (!ended) {
            std::cerr << what << ": the unmap never finished\n";
            std::_Exit(1);
        }
        worker.join();
        if (failure) std::rethrow_exception(failure);
        Require(applied.load(), what + ": the unmap was not applied");
    }

private:
    std::atomic<bool> applied{false};
    std::atomic<bool> finished{false};
    std::exception_ptr failure;
    std::thread worker;
};

class Fixture {
public:
    explicit Fixture(const AgcDriver::VulkanDevice& device) : context(AgcDriver::VulkanDeviceTestAccess::ContextOf(device)), first(context.device), second(context.device) {
        Allocation probe;
        std::lock_guard gpu(GpuMutex());
        Replace();
        importable = HostImportFor(context, probe.Address(), BlockBytes) != nullptr;
    }

    ~Fixture() {
        static_cast<void>(first.Release());
        static_cast<void>(second.Release());
        std::lock_guard gpu(GpuMutex());
        recorder.reset();
    }

    void Replace() {
        recorder.reset();
        recorder = std::make_unique<Recorder>(context, true);
        recorder->Activate();
        context.recorder = recorder.get();
        Require(recorder->HasTimeline(), "the device has no timeline semaphores");
    }

    std::uint64_t HoldLease(BatchHold& hold, std::shared_ptr<GuestAllocations::Lease> lease, bool submit) {
        std::lock_guard gpu(GpuMutex());
        static_cast<void>(recorder->Commands());
        recorder->Keep(std::move(lease));
        hold.Arm(*recorder);
        const auto serial = recorder->OpenSerial();
        CountLeaseOutcome(false, serial, false);
        if (submit) recorder->Submit();
        return serial;
    }

    bool Submitted(std::uint64_t serial) {
        return UnderMutex([&] { return recorder->Submissions() >= serial && !recorder->Recording(); });
    }

    Context context;
    BatchHold first;
    BatchHold second;
    std::unique_ptr<Recorder> recorder;
    bool importable = false;
};

std::shared_ptr<GuestAllocations::Lease> TakeLease() {
    return std::make_shared<GuestAllocations::Lease>(GuestAllocations::GuestAllocationsAcquire_nid_postfix());
}

void IndexMatchesScan() {
    std::mt19937_64 random(0x5eed);
    SpanIndex index;
    std::map<std::uint64_t, std::pair<std::uint64_t, std::uint64_t>> spans;
    constexpr std::uint64_t space = std::uint64_t{1} << 36u;
    for (int step = 0; step < 20000; ++step) {
        const auto key = random() % 4096;
        if (random() % 3 == 0) {
            index.Erase(key);
            spans.erase(key);
        } else {
            const auto bytes = std::uint64_t{1} << (random() % 34);
            const auto begin = random() % space;
            const auto end = begin + bytes + random() % bytes;
            index.Insert(key, begin, end);
            spans[key] = {begin, end};
        }
        const auto from = random() % 8 == 0 ? random() % 65536 : random() % space;
        const auto to = from + (std::uint64_t{1} << (random() % 30));
        std::vector<std::uint64_t> expected;
        for (const auto& [at, span] : spans) {
            if (span.first < to && from < span.second) expected.push_back(at);
        }
        std::vector<std::uint64_t> found;
        index.VisitCandidates(from, to, [&](std::uint64_t at) {
            const auto& span = spans.at(at);
            if (span.first < to && from < span.second) found.push_back(at);
        });
        std::sort(found.begin(), found.end());
        Require(found == expected, "the span index differs from a scan of its spans");
        Require(index.Size() == spans.size(), "the span index holds a different number of spans");
    }
    index.Clear();
    Require(index.Size() == 0, "a cleared span index still holds spans");
}

void LockedWaitsAreNamed(Fixture& fixture) {
    static_cast<void>(AgcDriver::GuestMemory::LockedGpuWaitReport());
    std::thread release;
    {
        AgcDriver::GuestMemory::TagGpuLockSite(AgcDriver::GuestMemory::GpuLockSite::Depth);
        std::lock_guard gpu(GpuMutex());
        static_cast<void>(fixture.recorder->Commands());
        fixture.first.Arm(*fixture.recorder);
        fixture.recorder->Submit();
        release = std::thread([&] {
            std::this_thread::sleep_for(Settle);
            static_cast<void>(fixture.first.Release());
        });
        const AgcDriver::GuestMemory::GpuWaitScope outer("outer work", 0x10000, 0x20000);
        const AgcDriver::GuestMemory::GpuWaitScope inner("inner work");
        fixture.recorder->Sync();
    }
    release.join();
    const auto report = AgcDriver::GuestMemory::LockedGpuWaitReport();
    std::cout << report;
    Require(report.find("/depth outer work>inner work ") != std::string::npos && report.find(" <=1M 1 ") != std::string::npos && report.find("0x10000-0x30000") != std::string::npos, "a GPU wait under the mutex was not reported with its lock site, work, size and range");
}

void LeaseWaitsWithoutTheMutex(Fixture& fixture) {
    Allocation allocation;
    const auto before = UnlockedLeaseCounters();
    const auto serial = fixture.HoldLease(fixture.first, TakeLease(), false);
    Unmapping unmapping(allocation);
    const bool free = fixture.Submitted(serial);
    std::this_thread::sleep_for(Settle);
    const bool early = unmapping.Applied();
    static_cast<void>(fixture.first.Release());
    unmapping.Finish("a leased allocation");
    Require(free, "the unmap waited for the GPU with the mutex held, or never submitted the lease's batch");
    Require(!early, "the unmap was applied while the lease's batch was running");
    const auto after = UnlockedLeaseCounters();
    Require(after.unlockedWaits > before.unlockedWaits, "the unmap counted no wait without the mutex");
}

void LeaseRecordedDuringTheWait(Fixture& fixture) {
    Allocation allocation;
    auto late = TakeLease();
    const auto serial = fixture.HoldLease(fixture.first, TakeLease(), false);
    Unmapping unmapping(allocation);
    const bool free = fixture.Submitted(serial);
    const auto lateSerial = fixture.HoldLease(fixture.second, std::move(late), true);
    static_cast<void>(fixture.first.Release());
    const bool finished = UnderMutex([&] { return fixture.recorder->CompletedThrough() >= serial; });
    std::this_thread::sleep_for(Settle);
    const bool early = unmapping.Applied();
    const bool stillFree = UnderMutex([&] { return fixture.recorder->CompletedThrough() < lateSerial; });
    static_cast<void>(fixture.second.Release());
    unmapping.Finish("a lease recorded during the wait");
    Require(free && finished && stillFree, "the mutex was held while a lease's batch was running");
    Require(!early, "the unmap was applied while a lease recorded during its wait was still held by a running batch");
}

void ImportRetiredBehindRunningWork(Fixture& fixture) {
    Allocation allocation;
    std::uint64_t serial = 0;
    {
        std::lock_guard gpu(GpuMutex());
        Require(HostImportFor(fixture.context, allocation.Address(), BlockBytes) != nullptr, "the allocation was not imported");
        static_cast<void>(fixture.recorder->Commands());
        fixture.first.Arm(*fixture.recorder);
        serial = fixture.recorder->OpenSerial();
    }
    const auto pinnedBefore = HostImportCounters().retiredPinnedBytes;
    Unmapping unmapping(allocation, [&] {
        Require(HostImportCounters().retiredPinnedBytes <= pinnedBefore, "the unmap was applied before the retired import was freed");
        Require(!HostImportCovers(fixture.context, allocation.Address(), BlockBytes), "the unmap was applied with an import left over its range");
    });
    const bool waiting = fixture.Submitted(serial);
    std::uint64_t laterSerial = 0;
    bool reimported = false;
    {
        std::lock_guard gpu(GpuMutex());
        static_cast<void>(fixture.recorder->Commands());
        fixture.second.Arm(*fixture.recorder);
        laterSerial = fixture.recorder->OpenSerial();
        fixture.recorder->Submit();
        reimported = HostImportFor(fixture.context, allocation.Address(), BlockBytes) != nullptr;
    }
    static_cast<void>(fixture.first.Release());
    const bool retired = UnderMutex([&] { return HostImportCounters().retiredPinnedBytes > pinnedBefore; });
    std::this_thread::sleep_for(Settle);
    const bool early = unmapping.Applied();
    const bool kept = HostImportCounters().retiredPinnedBytes > pinnedBefore;
    const bool stillFree = UnderMutex([&] { return fixture.recorder->CompletedThrough() < laterSerial; });
    static_cast<void>(fixture.second.Release());
    unmapping.Finish("an import retired behind running work");
    std::cout << "an import asked for during the wait was " << (reimported ? "made or found" : "refused") << '\n';
    Require(waiting && retired && stillFree, "the mutex was held while the batch that may use a retired import was running");
    Require(kept && !early, "a retired import was released while a batch that may use it was running");
}

void TwoUnmapsOfOneImport(Fixture& fixture) {
    Allocation allocation;
    {
        std::lock_guard gpu(GpuMutex());
        Require(HostImportFor(fixture.context, allocation.Address(), BlockBytes) != nullptr, "the allocation was not imported");
        static_cast<void>(fixture.recorder->Commands());
        fixture.first.Arm(*fixture.recorder);
        fixture.recorder->Submit();
    }
    std::atomic<int> applied{0};
    std::exception_ptr failures[2];
    const auto protect = [&](std::size_t half) {
        try {
            GuestAllocations::Mutation mutation;
            mutation.Protect(static_cast<std::byte*>(allocation.Data()) + half * (BlockBytes / 2), BlockBytes / 2, true, true, true, [&] { applied.fetch_add(1); });
        } catch (...) {
            failures[half] = std::current_exception();
        }
    };
    std::thread low(protect, 0);
    std::thread high(protect, 1);
    std::this_thread::sleep_for(Settle);
    const int early = applied.load();
    static_cast<void>(fixture.first.Release());
    low.join();
    high.join();
    for (const auto& failure : failures) {
        if (failure) std::rethrow_exception(failure);
    }
    Require(early == 0, "a protection change was applied while a batch that may use the range's import was running");
    Require(applied.load() == 2, "two protection changes over one import did not both finish");
}

void RecorderReplacedDuringTheWait(Fixture& fixture) {
    Allocation allocation;
    const auto before = UnlockedLeaseCounters();
    const auto serial = fixture.HoldLease(fixture.first, TakeLease(), false);
    Unmapping unmapping(allocation);
    const bool free = fixture.Submitted(serial);
    {
        std::lock_guard gpu(GpuMutex());
        static_cast<void>(fixture.first.Release());
        fixture.Replace();
        static_cast<void>(fixture.recorder->Commands());
        fixture.recorder->Submit();
    }
    unmapping.Finish("a recorder replaced during the wait");
    Require(free, "the mutex was held while the lease's batch was running");
    Require(UnlockedLeaseCounters().tornDown > before.tornDown, "the wait did not notice that its recorder was torn down");
}

}

int main() {
    try {
        if (std::getenv("APS5_UNLOCKED_LEASE_WAIT") == nullptr) setenv("APS5_UNLOCKED_LEASE_WAIT", "verify", 1);
        setenv("APS5_PROFILE_DRAW", "1", 1);
        IndexMatchesScan();
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        device->WaitIdle();
        {
            Fixture fixture(*device);
            if (fixture.context.hostImportAlignment == 0 || !fixture.importable) {
                std::puts("skipped, the device imports no host memory");
                return VulkanTestSkipped;
            }
            LockedWaitsAreNamed(fixture);
            LeaseWaitsWithoutTheMutex(fixture);
            LeaseRecordedDuringTheWait(fixture);
            ImportRetiredBehindRunningWork(fixture);
            TwoUnmapsOfOneImport(fixture);
            RecorderReplacedDuringTheWait(fixture);
        }
        const auto counts = UnlockedLeaseCounters();
        std::cout << counts.calls << " waits, " << counts.unlockedWaits << " without the mutex, " << counts.importRounds << " import rounds, " << counts.lockedFallbacks << " locked fallbacks, " << counts.verified << " checks, " << counts.mismatched << " mismatches\n";
        Require(counts.mismatched == 0, "the verify mode found a mismatch");
        std::puts("unlocked lease wait tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
