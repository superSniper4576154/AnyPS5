#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestBufferMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Resources.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "prx/libc/include/GuestArena.hpp"
#include "prx/libc/include/GuestWriteWatch.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#endif
#include "VulkanTestDevice.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <span>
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

namespace GuestMemory = AgcDriver::GuestMemory;
using AgcDriver::Graphics::GuestBufferMemory;
using AgcDriver::Graphics::Require;

constexpr std::size_t BlockBytes = 0x40000;
constexpr std::size_t Words = BlockBytes / 4;

std::uint32_t* NewBlock() {
#ifdef _WIN32
    auto* block = static_cast<std::uint32_t*>(GuestArena::GuestArenaAllocate_nid_postfix(BlockBytes, 65536));
    if (block != nullptr) GuestArena::GuestArenaCommit_nid_postfix(block, BlockBytes, PAGE_READWRITE, BlockBytes);
#else
    constexpr std::uintptr_t alignment = 65536;
    void* mapped = mmap(nullptr, BlockBytes + alignment, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    auto* block = mapped == MAP_FAILED ? nullptr : reinterpret_cast<std::uint32_t*>((reinterpret_cast<std::uintptr_t>(mapped) + alignment - 1) & ~(alignment - 1));
    if (block != nullptr) GuestWriteWatch::GuestWriteWatchRegister_nid_postfix(block, BlockBytes);
#endif
    Require(block != nullptr, "epoch uploads: cannot allocate a guest block");
    std::fill(block, block + Words, 1u);
    GuestAllocations::Mutation().Add(block, BlockBytes, true, true, true);
    return block;
}

std::uint64_t Address(const std::uint32_t* block) {
    return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(block));
}

struct Built {
    VkBuffer buffer = VK_NULL_HANDLE;
    std::uint32_t first = 0;
    std::uint32_t last = 0;
    std::uint64_t shared = 0;
    std::uint64_t copied = 0;
};

Built Build(const AgcDriver::Graphics::Context& context, const std::uint32_t* block) {
    const auto before = GuestBufferMemory::EpochUploadTotals();
    GuestBufferMemory memory(context);
    memory.AddReadable(Address(block), BlockBytes);
    memory.Upload(false);
    std::uint32_t adjustment = 0;
    const auto descriptor = memory.Descriptor(Address(block), BlockBytes, adjustment);
    AgcDriver::Graphics::Buffer readback(context, BlockBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    AgcDriver::Graphics::CommandBatch batch(context);
    AgcDriver::Graphics::RecordMemoryBarrier(context, batch.Handle(), VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    AgcDriver::Graphics::CopyBuffer(context, batch.Handle(), descriptor.buffer, descriptor.offset, readback.Handle(), 0, BlockBytes);
    batch.SubmitAndWait();
    readback.Invalidate();
    const auto after = GuestBufferMemory::EpochUploadTotals();
    Built built{descriptor.buffer, 0, 0, after.shared - before.shared, after.copied - before.copied};
    std::memcpy(&built.first, readback.Bytes().data(), 4);
    std::memcpy(&built.last, readback.Bytes().data() + BlockBytes - 4, 4);
    return built;
}

void Expect(const Built& built, bool shared, std::uint32_t first, std::uint32_t last, const std::string& what) {
    std::printf("epoch uploads: %s: %llu shared, %llu copied, words %u and %u\n", what.c_str(), static_cast<unsigned long long>(built.shared), static_cast<unsigned long long>(built.copied), built.first, built.last);
    Require(built.first == first && built.last == last, "epoch uploads: " + what + " read " + std::to_string(built.first) + " and " + std::to_string(built.last) + ", expected " + std::to_string(first) + " and " + std::to_string(last));
    Require(built.shared == (shared ? 1u : 0u), "epoch uploads: " + what + (shared ? " did not share the copy" : " shared a stale copy"));
}

void StoredElements(const AgcDriver::Graphics::Context& context, const std::uint32_t* block) {
    const auto widest = [&](std::span<const std::pair<std::uint64_t, std::uint64_t>> reads) {
        GuestBufferMemory memory(context);
        memory.AcquireRegistered();
        memory.AddWritable(Address(block) + 0x10000, 0x1000);
        for (const auto& [offset, bytes] : reads) memory.AddReadable(Address(block) + offset, static_cast<std::size_t>(bytes));
        memory.Upload(true);
        std::pair<std::uint64_t, std::uint64_t> range{0, 0};
        for (const auto& [begin, end] : memory.Writes()) {
            if (end - begin > range.second) range = {begin - Address(block), end - begin};
        }
        std::printf("epoch uploads: an address-based build that stores 0x1000 bytes notes 0x%llx+0x%llx\n", static_cast<unsigned long long>(range.first), static_cast<unsigned long long>(range.second));
        return range;
    };
    Require(widest({}) == std::pair<std::uint64_t, std::uint64_t>{0x10000, 0x1000}, "epoch uploads: a registered range was noted as written because one element inside it is");
    const std::array<std::pair<std::uint64_t, std::uint64_t>, 2> reads{{{0x8000, 0x9000}, {0x20000, 0x1000}}};
    Require(widest(reads) == std::pair<std::uint64_t, std::uint64_t>{0x8000, 0x9000}, "epoch uploads: a read element merged with a stored one is not noted as written");
}

std::uint32_t* landing = nullptr;

void LandOnAccess(std::uint64_t address, std::size_t bytes) {
    if (landing == nullptr || address > Address(landing) || address + bytes <= Address(landing)) return;
    auto* const target = landing;
    landing = nullptr;
    *target = 7u;
    static_cast<void>(GuestMemory::MarkWritten(Address(target), 4));
}

VkBuffer BuildWritable(const AgcDriver::Graphics::Context& context, const std::uint32_t* block) {
    GuestBufferMemory memory(context);
    memory.AddWritable(Address(block), BlockBytes);
    memory.Upload(false);
    std::uint32_t adjustment = 0;
    return memory.Descriptor(Address(block), BlockBytes, adjustment).buffer;
}

void NoteWrite(AgcDriver::Graphics::Recorder& recorder, std::uint64_t address, std::size_t bytes) {
    std::lock_guard lock(GuestMemory::GpuMutex());
    recorder.NotePendingWrite(address, bytes);
}

void NoteReachList(AgcDriver::Graphics::Recorder& recorder, AgcDriver::Graphics::Recorder::ReadList ranges) {
    std::lock_guard lock(GuestMemory::GpuMutex());
    std::sort(ranges.begin(), ranges.end());
    recorder.NotePendingReachList(std::make_shared<const AgcDriver::Graphics::Recorder::ReadList>(std::move(ranges)));
}

}

int main() {
    try {
#ifdef _WIN32
        _putenv_s("APS5_NO_LEASE_MIRROR", "1");
#else
        setenv("APS5_NO_LEASE_MIRROR", "1", 1);
#endif
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        if (!GuestMemory::WriteWatched()) {
            std::puts("skipped, guest memory has no write watch");
            return VulkanTestSkipped;
        }
        const char* text = std::getenv("APS5_EPOCH_UPLOADS");
        const bool enabled = text != nullptr && text[0] != '\0' && text[0] != '0';
        const char* firstText = std::getenv("APS5_EPOCH_UPLOADS_FIRST");
        const bool servesFirst = enabled && firstText != nullptr && firstText[0] != '\0' && firstText[0] != '0';
        const bool verify = std::getenv("APS5_VERIFY_EPOCH_UPLOADS") != nullptr;
        auto context = AgcDriver::VulkanDeviceTestAccess::ContextOf(*device);
        context.hostImportAlignment = 0;
        auto* block = NewBlock();
        auto* other = NewBlock();
        GuestMemory::Unwatch(Address(block), BlockBytes);
        GuestMemory::Unwatch(Address(other), BlockBytes);
        Require(!GuestMemory::Watched(Address(block), BlockBytes), "epoch uploads: the block is still write-watched");

        Expect(Build(context, block), false, 1u, 1u, "a build on a thread without an epoch");
        Expect(Build(context, block), false, 1u, 1u, "a second build on a thread without an epoch");

        StoredElements(context, block);
        GuestMemory::BumpCollectEpoch();
        const auto first = Build(context, block);
        Expect(first, false, 1u, 1u, "the first build of an epoch");
        const auto second = Build(context, block);
        Expect(second, enabled, 1u, 1u, "the second build of an epoch");
        Expect(Build(context, other), false, 1u, 1u, "a build of another range");
        Expect(Build(context, block), enabled, 1u, 1u, "a third build of an epoch");

        block[0] = 2u;
        if (verify) {
            const auto mismatched = GuestBufferMemory::EpochUploadTotals().mismatched;
            Expect(Build(context, block), false, 2u, 1u, "a verified build after a CPU store within the epoch");
            Require(GuestBufferMemory::EpochUploadTotals().mismatched == mismatched + (enabled ? 1u : 0u), "epoch uploads: the verification missed a changed range");
        }
        GuestMemory::BumpCollectEpoch();
        Expect(Build(context, block), false, 2u, 1u, "a build after a CPU store and an ordering point");
        Expect(Build(context, block), enabled, 2u, 1u, "a second build after the ordering point");

        const std::uint32_t stored = 3u;
        GuestMemory::Write(Address(block) + BlockBytes - 4, std::as_bytes(std::span(&stored, 1)));
        Expect(Build(context, block), false, 2u, 3u, "a build after a driver store within the epoch");
        Expect(Build(context, block), enabled, 2u, 3u, "a second build after the driver store");

        const std::uint32_t elsewhere = 4u;
        GuestMemory::Write(Address(other), std::as_bytes(std::span(&elsewhere, 1)));
        Expect(Build(context, block), enabled, 2u, 3u, "a build after a driver store to another range");

        auto* const recorder = AgcDriver::Graphics::Recorder::Active();
        Require(recorder != nullptr, "epoch uploads: no active recorder");
        const auto dropped = GuestBufferMemory::EpochUploadTotals().dropped;
        NoteWrite(*recorder, Address(block) + 0x10000, 64);
        block[1] = 5u;
        block[0] = 5u;
        device->WaitIdle();
        Expect(Build(context, block), false, 5u, 3u, "a build after a recorded GPU write that finished within the epoch");
        Require(!enabled || GuestBufferMemory::EpochUploadTotals().dropped == dropped + 1, "epoch uploads: a recorded GPU write did not drop the copy under it");
        NoteWrite(*recorder, Address(other) + 0x10000, 64);
        device->WaitIdle();
        Expect(Build(context, block), enabled, 5u, 3u, "a build after a recorded GPU write to another range");

        const auto reachDropped = GuestBufferMemory::EpochUploadTotals().dropped;
        NoteReachList(*recorder, {{Address(other) + 0x10000, Address(other) + 0x10040}, {Address(block) + 0x10000, Address(block) + 0x10040}});
        block[0] = 8u;
        device->WaitIdle();
        Expect(Build(context, block), false, 8u, 3u, "a build after a shared list of reached ranges that finished within the epoch");
        Require(!enabled || GuestBufferMemory::EpochUploadTotals().dropped == reachDropped + 1, "epoch uploads: a shared list of reached ranges did not drop the copy under it");
        NoteReachList(*recorder, {{Address(other) + 0x10000, Address(other) + 0x10040}});
        device->WaitIdle();
        Expect(Build(context, block), enabled, 8u, 3u, "a build after a shared list that reaches another range only");
        block[0] = 5u;
        NoteWrite(*recorder, Address(block) + 0x10000, 64);
        device->WaitIdle();
        Expect(Build(context, block), false, 5u, 3u, "a build after the list's range was written again");

        GuestArena::GuestArenaSetHostWriteEndHook_nid_no_patch(&GuestBufferMemory::NoteHostWrite);
        const auto hostDropped = GuestBufferMemory::EpochUploadTotals().hostDropped;
        {
            const GuestArena::HostWrite read(reinterpret_cast<std::byte*>(block) + 0x10000, 0x10000);
            Require(read.Open(), "epoch uploads: the file read's destination did not open");
            if (!verify) Expect(Build(context, block), enabled, 5u, 3u, "a build while a file is read into the range");
            block[0x10000 / 4] = 11u;
            block[0] = 12u;
        }
        Expect(Build(context, block), false, 12u, 3u, "a build after a file read into the range within the epoch");
        Require(!enabled || GuestBufferMemory::EpochUploadTotals().hostDropped == hostDropped + 1, "epoch uploads: a finished file read did not drop the copy under it");
        Expect(Build(context, block), enabled, 12u, 3u, "a second build after the file read");
        {
            const GuestArena::HostWrite read(other, 64);
            Require(read.Open(), "epoch uploads: another range did not open for a file read");
        }
        Expect(Build(context, block), enabled, 12u, 3u, "a build after a file read into another range");

        const auto epoch = GuestMemory::ThreadCollectEpoch();
        std::thread([&] {
            GuestMemory::BumpCollectEpoch();
            block[0] = 6u;
            Expect(Build(context, block), false, 6u, 3u, "a build of another queue's newer epoch");
        }).join();
        Require(GuestMemory::ThreadCollectEpoch() == epoch, "epoch uploads: another thread moved this thread's epoch");
        Expect(Build(context, block), enabled, 6u, 3u, "a build of an older epoch over a newer copy");

        const auto held = Build(context, block);
        Expect(held, enabled, 6u, 3u, "a build before a descriptor writes the range");
        Require(!enabled || BuildWritable(context, block) != held.buffer, "epoch uploads: a written descriptor bound the shared copy");

        GuestMemory::BumpCollectEpoch();
        Expect(Build(context, block), false, 6u, 3u, "the first build before a result lands");
        Expect(Build(context, block), enabled, 6u, 3u, "the second build before a result lands");
        {
            const auto hook = GuestMemory::CurrentFlushHook();
            landing = block;
            GuestMemory::SetFlushHook(&LandOnAccess);
            const auto landed = Build(context, block);
            GuestMemory::SetFlushHook(hook);
            Expect(landed, false, 7u, 3u, "a build whose access lands a pending result");
            Require(!enabled || landing == nullptr, "epoch uploads: the build did not ask for pending results");
            landing = nullptr;
        }
        Expect(Build(context, block), enabled, 7u, 3u, "a build after the pending result landed");

        static_cast<void>(NewBlock());
        Expect(Build(context, block), false, 7u, 3u, "a build after the guest registered another range");
        Expect(Build(context, block), enabled, 7u, 3u, "a second build after the guest registered another range");

        GuestAllocations::GuestAllocationsInvalidate_nid_postfix(static_cast<std::uintptr_t>(Address(block)), BlockBytes);
        GuestMemory::Unwatch(Address(block), BlockBytes);
        Expect(Build(context, block), false, 7u, 3u, "a build after the mapping of the range changed");
        Expect(Build(context, block), enabled, 7u, 3u, "a second build after the mapping of the range changed");

        const auto totals = GuestBufferMemory::EpochUploadTotals();
        Require(totals.servedFirst == (servesFirst ? totals.shared : 0u), "epoch uploads: " + std::to_string(totals.servedFirst) + " of " + std::to_string(totals.shared) + " shared copies were taken before the import search");
        Require(enabled || (totals.shared == 0 && totals.copied == 0), "epoch uploads: copies were counted with APS5_EPOCH_UPLOADS off");
        std::puts("epoch uploads tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
