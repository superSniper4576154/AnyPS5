#include "prx/libkernel/include/Api.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestBufferMemory.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "prx/libc/include/GuestArena.hpp"
#include "prx/libc/include/GuestWriteWatch.hpp"
#include "Recompiler.hpp"
#include "VulkanTestDevice.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#endif
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using AgcDriver::Graphics::PageCoherenceCounters;
using AgcDriver::Graphics::PageCoherenceCounts;
using ShaderRecompiler::ShaderStage;

constexpr std::uint32_t Threads = 64;
constexpr std::uint64_t Block = 65536;
constexpr std::uint64_t HeapBytes = 32 * Block;
constexpr std::uint64_t HeapGap = 16 * Block;
constexpr std::uint32_t Marker = 0x5a000000u;
constexpr std::uint64_t ThreadBytes = Threads * sizeof(std::uint32_t);

alignas(256) constexpr std::array<std::uint32_t, 6> StoreCode{0x34020082, 0x380402ff, Marker, 0xdc708000, 0x00000201, 0xbf810000};
alignas(256) constexpr std::array<std::uint32_t, 7> LoadCode{0x34020082, 0xdc308000, 0x03000001, 0xbf8c3f70, 0xe0701000, 0x80010301, 0xbf810000};
alignas(256) constexpr std::array<std::uint32_t, 7> CopyCode{0x34060082, 0xe0301000, 0x80000403, 0xbf8c3f70, 0xe0701000, 0x80010403, 0xbf810000};

void check(bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error("page coherence: " + what);
}

void setVariable(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

std::string Hex(std::uint64_t value) {
    char text[24];
    std::snprintf(text, sizeof(text), "0x%llx", static_cast<unsigned long long>(value));
    return text;
}

class OutputBlock {
public:
    OutputBlock() {
#ifdef _WIN32
        block = static_cast<std::uint32_t*>(VirtualAlloc(nullptr, Block, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
        block = static_cast<std::uint32_t*>(std::aligned_alloc(Block, Block));
#endif
        check(block != nullptr, "cannot allocate an output block");
        GuestAllocations::Mutation().Add(block, Block, true, true, true);
    }

    ~OutputBlock() {
        GuestAllocations::Mutation().Remove(block);
#ifdef _WIN32
        VirtualFree(block, 0, MEM_RELEASE);
#else
        std::free(block);
#endif
    }

    OutputBlock(const OutputBlock&) = delete;
    OutputBlock& operator=(const OutputBlock&) = delete;

    std::uint32_t* Data() const { return block; }

private:
    std::uint32_t* block = nullptr;
};

class GuestHeap {
public:
    GuestHeap() {
#ifdef _WIN32
        raw = GuestArena::GuestArenaAllocate_nid_postfix(HeapBytes + HeapGap, Block);
        check(raw != nullptr, "cannot allocate the guest heap");
        base = static_cast<std::uint8_t*>(raw);
        GuestArena::GuestArenaCommit_nid_postfix(raw, HeapBytes, PAGE_READWRITE, HeapBytes);
#else
        raw = mmap(nullptr, HeapBytes + Block, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        check(raw != MAP_FAILED, "cannot map the guest heap");
        base = reinterpret_cast<std::uint8_t*>((reinterpret_cast<std::uintptr_t>(raw) + Block - 1) / Block * Block);
#endif
        GuestWriteWatch::GuestWriteWatchRegister_nid_postfix(base, HeapBytes);
        GuestAllocations::Mutation().Add(base, HeapBytes, true, true, true);
    }

    ~GuestHeap() {
        if (shown) GuestAllocations::Mutation().Remove(base);
        GuestWriteWatch::GuestWriteWatchUnregister_nid_postfix(base, HeapBytes);
#ifdef _WIN32
        GuestArena::GuestArenaReset_nid_postfix(raw, HeapBytes + HeapGap);
        GuestArena::GuestArenaRelease_nid_postfix(raw, HeapBytes + HeapGap);
#else
        munmap(raw, HeapBytes + Block);
#endif
    }

    GuestHeap(const GuestHeap&) = delete;
    GuestHeap& operator=(const GuestHeap&) = delete;

    std::uint64_t Address() const { return reinterpret_cast<std::uintptr_t>(base); }

    void Hide() {
        GuestAllocations::Mutation().Remove(base);
        shown = false;
    }

    void Show() {
        GuestAllocations::Mutation().Add(base, HeapBytes, true, true, true);
        shown = true;
    }

    void Store(std::uint64_t offset, std::uint32_t value) const { std::memcpy(base + offset, &value, sizeof(value)); }

    std::uint32_t Load(std::uint64_t offset) const {
        AgcDriver::GuestMemory::FlushGpuWrites(Address() + offset, sizeof(std::uint32_t));
        std::uint32_t value = 0;
        std::memcpy(&value, base + offset, sizeof(value));
        return value;
    }

private:
    void* raw = nullptr;
    std::uint8_t* base = nullptr;
    bool shown = true;
};

std::array<std::uint32_t, 4> BufferDescriptor(std::uint64_t address, std::uint32_t bytes) {
    return {static_cast<std::uint32_t>(address), static_cast<std::uint32_t>((address >> 32u) & 0xffffu), bytes, 0x31016facu};
}

std::uint32_t Stored(std::uint32_t thread) {
    return Marker | (thread * 4u);
}

ShaderRecompiler::RecompileResult Compile(AgcDriver::VulkanDevice& device, std::span<const std::uint32_t> code, const std::vector<std::uint32_t>& userData) {
    const std::array<ShaderRecompiler::MemoryRegion, 1> regions{{{reinterpret_cast<std::uintptr_t>(code.data()), std::as_bytes(code)}}};
    const ShaderRecompiler::ShaderComputeStageInfo compute{{Threads, 1, 1}, 0, {false, false, false}, false, 1};
    ShaderRecompiler::RecompileRequest request{
        {ShaderStage::Compute, reinterpret_cast<std::uintptr_t>(code.data()), code, 0, {}},
        {32, 0, userData, compute, std::nullopt, std::nullopt, regions},
        device.Target(),
        {0, 0, 0, 128}
    };
    request.useCache = false;
    return ShaderRecompiler::Recompile(request);
}

struct Work {
    std::span<const std::uint32_t> code;
    std::vector<std::uint32_t> userData;
};

Work LoadWork(std::uint64_t address, const OutputBlock& output) {
    std::fill(output.Data(), output.Data() + Threads, 0xdeadbeefu);
    std::vector<std::uint32_t> userData(8, 0u);
    userData[0] = static_cast<std::uint32_t>(address);
    userData[1] = static_cast<std::uint32_t>(address >> 32u);
    const auto out = BufferDescriptor(reinterpret_cast<std::uintptr_t>(output.Data()), static_cast<std::uint32_t>(ThreadBytes));
    std::copy(out.begin(), out.end(), userData.begin() + 4);
    return {LoadCode, std::move(userData)};
}

Work StoreWork(std::uint64_t address) {
    return {StoreCode, {static_cast<std::uint32_t>(address), static_cast<std::uint32_t>(address >> 32u)}};
}

Work CopyWork(std::uint64_t source, std::uint64_t target) {
    std::vector<std::uint32_t> userData(8, 0u);
    const auto in = BufferDescriptor(source, static_cast<std::uint32_t>(ThreadBytes));
    const auto out = BufferDescriptor(target, static_cast<std::uint32_t>(ThreadBytes));
    std::copy(in.begin(), in.end(), userData.begin());
    std::copy(out.begin(), out.end(), userData.begin() + 4);
    return {CopyCode, std::move(userData)};
}

void Submit(AgcDriver::VulkanDevice& device, const std::vector<Work>& works) {
    std::vector<ShaderRecompiler::RecompileResult> compiled;
    compiled.reserve(works.size());
    for (const auto& work : works) compiled.push_back(Compile(device, work.code, work.userData));
    for (std::size_t index = 0; index < works.size(); ++index) device.Dispatch(compiled[index], 1, 1, 1, {}, reinterpret_cast<std::uintptr_t>(works[index].code.data()));
    device.WaitIdle();
}

void ExpectOutput(const OutputBlock& output, const std::function<std::uint32_t(std::uint32_t)>& expected, const std::string& what) {
    for (std::uint32_t thread = 0; thread < Threads; ++thread) {
        const auto value = output.Data()[thread];
        check(value == expected(thread), what + ": thread " + std::to_string(thread) + " read " + Hex(value) + ", expected " + Hex(expected(thread)));
    }
}

std::uint32_t Seeded(std::uint64_t offset) {
    return 0x10000000u | static_cast<std::uint32_t>(offset / sizeof(std::uint32_t));
}

void Seed(const GuestHeap& heap) {
    for (std::uint64_t offset = 0; offset < HeapBytes; offset += sizeof(std::uint32_t)) heap.Store(offset, Seeded(offset));
}

std::function<std::uint32_t(std::uint32_t)> SeededAt(std::uint64_t offset) {
    return [offset](std::uint32_t thread) { return Seeded(offset + thread * sizeof(std::uint32_t)); };
}

PageCoherenceCounts Since(const PageCoherenceCounts& before) {
    auto after = PageCoherenceCounters();
    after.builds -= before.builds;
    after.servedBuilds -= before.servedBuilds;
    after.fills -= before.fills;
    after.refreshes -= before.refreshes;
    after.copiedBytes -= before.copiedBytes;
    after.cpuBlocks -= before.cpuBlocks;
    after.gpuRanges -= before.gpuRanges;
    after.keptStores -= before.keptStores;
    after.keptReach -= before.keptReach;
    after.keptUnwatched -= before.keptUnwatched;
    after.keptMemory -= before.keptMemory;
    after.fillBytes -= before.fillBytes;
    after.evictions -= before.evictions;
    after.admitted -= before.admitted;
    after.readmitted -= before.readmitted;
    after.declinedReuse -= before.declinedReuse;
    after.declinedWrites -= before.declinedWrites;
    after.reuseHits -= before.reuseHits;
    after.capHits -= before.capHits;
    after.capBytes -= before.capBytes;
    after.keptAliased -= before.keptAliased;
    after.reused -= before.reused;
    return after;
}

std::string Describe(const PageCoherenceCounts& counts) {
    return "builds " + std::to_string(counts.builds) + ", served " + std::to_string(counts.servedBuilds) + ", fills " + std::to_string(counts.fills) + ", refreshes " + std::to_string(counts.refreshes) + " (" + std::to_string(counts.cpuBlocks) + " CPU blocks, " + std::to_string(counts.gpuRanges) + " GPU ranges), copied " + std::to_string(counts.copiedBytes) + ", stores kept " + std::to_string(counts.keptStores) + ", reach kept " + std::to_string(counts.keptReach) + ", unwatched " + std::to_string(counts.keptUnwatched) + ", memory " + std::to_string(counts.keptMemory) + ", small " + std::to_string(counts.keptSmall) + ", device-local " + std::to_string(counts.keptDeviceLocal) + ", admitted " + std::to_string(counts.admitted) + " (" + std::to_string(counts.readmitted) + " again), declined " + std::to_string(counts.declinedReuse) + " for reuse " + std::to_string(counts.declinedWrites) + " for writes, cap " + std::to_string(counts.capHits) + ", reuse hits " + std::to_string(counts.reuseHits) + ", evicted " + std::to_string(counts.evictions);
}

void SwitchOffTest(AgcDriver::VulkanDevice& device, const GuestHeap& heap, const OutputBlock& output) {
    AgcDriver::Graphics::SetPageCoherence(false);
    const auto before = PageCoherenceCounters();
    Submit(device, {LoadWork(heap.Address() + 3 * Block, output)});
    ExpectOutput(output, SeededAt(3 * Block), "a read with the switch off");
    const auto counted = Since(before);
    check(counted.builds == 0 && counted.servedBuilds == 0 && counted.copiedBytes == 0, "the switch off still counted page coherence work: " + Describe(counted));
    std::puts("page coherence: with the switch off nothing is served from device pages");
}

void AdmissionTest(AgcDriver::VulkanDevice& device, const GuestHeap& heap, const OutputBlock& output) {
    AgcDriver::Graphics::SetPageCoherence(true);
    check(AgcDriver::Graphics::PageCoherenceLimitsInUse().admitBatches == 2, "the default admission is not two batches");
    const auto before = PageCoherenceCounters();
    Submit(device, {LoadWork(heap.Address() + 7 * Block + 0x100, output)});
    ExpectOutput(output, SeededAt(7 * Block + 0x100), "the first read of the heap");
    const auto once = Since(before);
    check(once.servedBuilds == 0 && once.copiedBytes == 0 && once.declinedReuse != 0 && once.admitted == 0, "a range read in one batch was copied: " + Describe(once));
    std::puts("page coherence: a range read in one batch stays in place");
    const auto second = PageCoherenceCounters();
    Submit(device, {LoadWork(heap.Address() + 7 * Block + 0x100, output)});
    ExpectOutput(output, SeededAt(7 * Block + 0x100), "the first read from device pages");
    const auto counted = Since(second);
    check(counted.servedBuilds == 1 && counted.admitted == 1 && counted.fills == 1 && counted.copiedBytes == HeapBytes, "a range read in a second batch was not admitted and filled once: " + Describe(counted));
    const auto again = PageCoherenceCounters();
    Submit(device, {LoadWork(heap.Address() + 7 * Block + 0x100, output)});
    ExpectOutput(output, SeededAt(7 * Block + 0x100), "a second read of unchanged device pages");
    const auto quiet = Since(again);
    check(quiet.servedBuilds == 1 && quiet.copiedBytes == 0 && quiet.reuseHits == 1, "a read of unchanged pages copied from the import: " + Describe(quiet));
    std::puts("page coherence: a range read in a second batch is filled once and read from device pages after that");
}

void PartialPageTest(AgcDriver::VulkanDevice& device, const GuestHeap& heap, const OutputBlock& output) {
    constexpr std::uint64_t Offset = 11 * Block + 0x7f0;
    const auto before = PageCoherenceCounters();
    heap.Store(Offset + 5 * sizeof(std::uint32_t), 0x77777777u);
    Submit(device, {LoadWork(heap.Address() + Offset, output)});
    ExpectOutput(output, [](std::uint32_t thread) { return thread == 5 ? 0x77777777u : Seeded(Offset + thread * sizeof(std::uint32_t)); }, "a read after a CPU store of one dword");
    const auto counted = Since(before);
    check(counted.servedBuilds == 1 && counted.copiedBytes != 0 && counted.copiedBytes <= Block, "a CPU store of one dword refreshed " + std::to_string(counted.copiedBytes) + " bytes: " + Describe(counted));
    heap.Store(Offset + 5 * sizeof(std::uint32_t), Seeded(Offset + 5 * sizeof(std::uint32_t)));
    Submit(device, {LoadWork(heap.Address() + Offset, output)});
    ExpectOutput(output, SeededAt(Offset), "a read after the dword was restored");
    std::printf("page coherence: a CPU store of one dword refreshed %llu bytes\n", static_cast<unsigned long long>(counted.copiedBytes));
}

void ManyPagesTest(AgcDriver::VulkanDevice& device, const GuestHeap& heap) {
    const std::array<std::uint64_t, 4> offsets{0x40, 9 * Block + 0x1000, 20 * Block + 0xff00, 31 * Block + 0x200};
    for (std::uint64_t block = 0; block < HeapBytes / Block; ++block) heap.Store(block * Block + 0x40, 0x60000000u | static_cast<std::uint32_t>(block));
    std::array<std::unique_ptr<OutputBlock>, 4> outputs;
    std::vector<Work> works;
    for (std::size_t index = 0; index < offsets.size(); ++index) {
        outputs[index] = std::make_unique<OutputBlock>();
        works.push_back(LoadWork(heap.Address() + offsets[index], *outputs[index]));
    }
    const auto before = PageCoherenceCounters();
    Submit(device, works);
    const auto counted = Since(before);
    for (std::size_t index = 0; index < offsets.size(); ++index) {
        const auto offset = offsets[index];
        ExpectOutput(*outputs[index], [&](std::uint32_t thread) {
            const auto at = offset + thread * sizeof(std::uint32_t);
            return at % Block == 0x40 ? 0x60000000u | static_cast<std::uint32_t>(at / Block) : Seeded(at);
        }, "read " + std::to_string(index) + " after CPU stores into every block");
    }
    check(counted.servedBuilds == offsets.size() && counted.copiedBytes == HeapBytes && counted.cpuBlocks == HeapBytes / Block, "CPU stores into every block were not refreshed once each in one submission: " + Describe(counted) + ", CPU blocks " + std::to_string(counted.cpuBlocks));
    for (std::uint64_t block = 0; block < HeapBytes / Block; ++block) heap.Store(block * Block + 0x40, Seeded(block * Block + 0x40));
    std::printf("page coherence: CPU stores into %llu blocks were refreshed once for %zu reads in one submission\n", static_cast<unsigned long long>(HeapBytes / Block), offsets.size());
}

void GpuStoreTest(AgcDriver::VulkanDevice& device, const GuestHeap& heap, const OutputBlock& output) {
    constexpr std::uint64_t Offset = 14 * Block + 0x300;
    const auto before = PageCoherenceCounters();
    Submit(device, {StoreWork(heap.Address() + Offset)});
    const auto stored = Since(before);
    check(stored.keptStores != 0, "a build storing through addresses read its writable heap from device pages: " + Describe(stored));
    for (std::uint32_t thread = 0; thread < Threads; ++thread) {
        const auto value = heap.Load(Offset + thread * sizeof(std::uint32_t));
        check(value == Stored(thread), "the CPU read " + Hex(value) + " after a GPU store of " + Hex(Stored(thread)) + " for thread " + std::to_string(thread));
    }
    const auto after = PageCoherenceCounters();
    Submit(device, {LoadWork(heap.Address() + Offset, output)});
    ExpectOutput(output, Stored, "a read from device pages after a completed GPU store");
    const auto counted = Since(after);
    check(counted.servedBuilds == 1 && counted.refreshes == 1 && counted.copiedBytes != 0, "the GPU store was not refreshed into the device pages: " + Describe(counted));
    std::puts("page coherence: a GPU store through an address reached the CPU and the device pages");
}

void ChainedStoreTest(AgcDriver::VulkanDevice& device, const GuestHeap& heap, const OutputBlock& output) {
    constexpr std::uint64_t Offset = 17 * Block + 0x80;
    const auto before = PageCoherenceCounters();
    auto load = LoadWork(heap.Address() + Offset, output);
    Submit(device, {StoreWork(heap.Address() + Offset), std::move(load)});
    ExpectOutput(output, Stored, "a read right after a GPU store through an address, with no wait");
    const auto counted = Since(before);
    check(counted.keptReach != 0, "a read under a pending store through an address was served from device pages: " + Describe(counted));
    std::puts("page coherence: a read under a pending address store reads in place");
}

void DescriptorStoreTest(AgcDriver::VulkanDevice& device, const GuestHeap& heap, const OutputBlock& output) {
    constexpr std::uint64_t Offset = 23 * Block + 0x40;
    const OutputBlock source;
    for (std::uint32_t thread = 0; thread < Threads; ++thread) source.Data()[thread] = 0x3c000000u | thread;
    const auto before = PageCoherenceCounters();
    auto load = LoadWork(heap.Address() + Offset, output);
    Submit(device, {CopyWork(reinterpret_cast<std::uintptr_t>(source.Data()), heap.Address() + Offset), std::move(load)});
    ExpectOutput(output, [](std::uint32_t thread) { return 0x3c000000u | thread; }, "a read right after another build's descriptor store into the heap");
    const auto counted = Since(before);
    check(counted.servedBuilds == 1 && counted.copiedBytes != 0 && counted.copiedBytes < HeapBytes, "a descriptor store into the heap was not refreshed into the device pages by its write note: " + Describe(counted));
    for (std::uint32_t thread = 0; thread < Threads; ++thread) {
        check(heap.Load(Offset + thread * sizeof(std::uint32_t)) == (0x3c000000u | thread), "the CPU lost a descriptor store of thread " + std::to_string(thread));
    }
    std::puts("page coherence: another build's descriptor store reached the next read through its write note");
}

void ReusedBuildTest(AgcDriver::VulkanDevice& device, const GuestHeap& heap, const OutputBlock& output) {
    constexpr std::uint64_t Offset = 19 * Block + 0x300;
    const auto load = LoadWork(heap.Address() + Offset, output);
    const auto compiled = Compile(device, load.code, load.userData);
    const auto dispatch = [&] {
        std::fill(output.Data(), output.Data() + Threads, 0xdeadbeefu);
        device.Dispatch(compiled, 1, 1, 1, {}, reinterpret_cast<std::uintptr_t>(load.code.data()));
        device.WaitIdle();
    };
    const auto before = PageCoherenceCounters();
    for (int batch = 0; batch < 4; ++batch) {
        dispatch();
        ExpectOutput(output, SeededAt(Offset), "a reused build's read of the heap");
    }
    const OutputBlock source;
    for (std::uint32_t round = 0; round < 3; ++round) {
        for (std::uint32_t thread = 0; thread < Threads; ++thread) source.Data()[thread] = (0x31000000u + (round << 16u)) | thread;
        Submit(device, {CopyWork(reinterpret_cast<std::uintptr_t>(source.Data()), heap.Address() + Offset)});
        dispatch();
        ExpectOutput(output, [round](std::uint32_t thread) { return (0x31000000u + (round << 16u)) | thread; }, "a reused build's read after another build's GPU store, round " + std::to_string(round));
        heap.Store(Offset + 8 * sizeof(std::uint32_t), 0x32000000u | round);
        dispatch();
        ExpectOutput(output, [round](std::uint32_t thread) { return thread == 8 ? 0x32000000u | round : (0x31000000u + (round << 16u)) | thread; }, "a reused build's read after a CPU store, round " + std::to_string(round));
    }
    for (std::uint32_t thread = 0; thread < Threads; ++thread) heap.Store(Offset + thread * sizeof(std::uint32_t), Seeded(Offset + thread * sizeof(std::uint32_t)));
    const auto counted = Since(before);
    std::printf("page coherence: a reused build read every GPU and CPU store (%llu builds, %llu reused)\n", static_cast<unsigned long long>(counted.builds), static_cast<unsigned long long>(counted.reused));
}

void AliasTest(AgcDriver::VulkanDevice& device, const OutputBlock& output) {
    constexpr std::uint64_t Offset = 6 * Block + 0x200;
    std::int64_t physical = 0;
    check(sceKernelAllocateDirectMemory(0, 0x7fffffffffll, HeapBytes, Block, 0, &physical) == 0, "cannot allocate direct memory");
    void* first = nullptr;
    void* second = nullptr;
    check(sceKernelMapDirectMemory(&first, HeapBytes, 0x33, 0, physical, Block) == 0, "cannot map the first view of direct memory");
    check(sceKernelMapDirectMemory(&second, HeapBytes, 0x33, 0, physical, Block) == 0 && second != first, "cannot map the second view of direct memory");
    const auto firstAddress = reinterpret_cast<std::uintptr_t>(first);
    const auto secondAddress = reinterpret_cast<std::uintptr_t>(second);
    auto* words = static_cast<std::uint32_t*>(first);
    for (std::uint64_t offset = 0; offset < HeapBytes; offset += sizeof(std::uint32_t)) words[offset / sizeof(std::uint32_t)] = Seeded(offset);
    const OutputBlock source;
    for (std::uint32_t thread = 0; thread < Threads; ++thread) source.Data()[thread] = 0x3d000000u | thread;
    const auto before = PageCoherenceCounters();
    for (int batch = 0; batch < 3; ++batch) {
        Submit(device, {LoadWork(firstAddress + Offset, output)});
        ExpectOutput(output, SeededAt(Offset), "a read of the first view of direct memory");
    }
    Submit(device, {CopyWork(reinterpret_cast<std::uintptr_t>(source.Data()), secondAddress + Offset)});
    Submit(device, {LoadWork(firstAddress + Offset, output)});
    ExpectOutput(output, [](std::uint32_t thread) { return 0x3d000000u | thread; }, "a read of a view after a GPU store through another view of the same memory");
    const auto counted = Since(before);
    check(counted.keptAliased != 0, "an aliased range was not counted as read in place: " + Describe(counted));
    check(sceKernelMunmap(secondAddress, HeapBytes) == 0 && sceKernelMunmap(firstAddress, HeapBytes) == 0, "cannot unmap the views of direct memory");
    check(sceKernelReleaseDirectMemory(physical, HeapBytes) == 0, "cannot release direct memory");
    std::puts("page coherence: a range whose physical memory another view maps is read in place");
}

void LaterAliasTest(AgcDriver::VulkanDevice& device, const OutputBlock& output) {
    constexpr std::uint64_t Offset = 13 * Block + 0x80;
    std::int64_t physical = 0;
    check(sceKernelAllocateDirectMemory(0, 0x7fffffffffll, HeapBytes, Block, 0, &physical) == 0, "cannot allocate direct memory");
    void* first = nullptr;
    check(sceKernelMapDirectMemory(&first, HeapBytes, 0x33, 0, physical, Block) == 0, "cannot map direct memory");
    const auto firstAddress = reinterpret_cast<std::uintptr_t>(first);
    auto* words = static_cast<std::uint32_t*>(first);
    for (std::uint64_t offset = 0; offset < HeapBytes; offset += sizeof(std::uint32_t)) words[offset / sizeof(std::uint32_t)] = Seeded(offset);
    const auto before = PageCoherenceCounters();
    for (int batch = 0; batch < 3; ++batch) {
        Submit(device, {LoadWork(firstAddress + Offset, output)});
        ExpectOutput(output, SeededAt(Offset), "a read of direct memory with one view");
    }
    const auto copied = Since(before);
    check(copied.admitted != 0 && copied.keptAliased == 0, "direct memory with one view was not copied: " + Describe(copied));
    void* second = nullptr;
    check(sceKernelMapDirectMemory(&second, HeapBytes, 0x33, 0, physical, Block) == 0 && second != first, "cannot map a later view of direct memory");
    const auto secondAddress = reinterpret_cast<std::uintptr_t>(second);
    const OutputBlock source;
    for (std::uint32_t thread = 0; thread < Threads; ++thread) source.Data()[thread] = 0x3e000000u | thread;
    const auto aliased = PageCoherenceCounters();
    Submit(device, {CopyWork(reinterpret_cast<std::uintptr_t>(source.Data()), secondAddress + Offset)});
    Submit(device, {LoadWork(firstAddress + Offset, output)});
    ExpectOutput(output, [](std::uint32_t thread) { return 0x3e000000u | thread; }, "a read of a copied range after a GPU store through a view mapped later");
    const auto counted = Since(aliased);
    check(counted.keptAliased != 0, "a range mapped again later was still read from its copy: " + Describe(counted));
    check(sceKernelMunmap(secondAddress, HeapBytes) == 0 && sceKernelMunmap(firstAddress, HeapBytes) == 0, "cannot unmap the views of direct memory");
    check(sceKernelReleaseDirectMemory(physical, HeapBytes) == 0, "cannot release direct memory");
    std::puts("page coherence: a copied range stops being served once another view maps its physical memory");
}

void WriteRateTest(AgcDriver::VulkanDevice& device, const OutputBlock& output) {
    const GuestHeap busy;
    Seed(busy);
    const auto before = PageCoherenceCounters();
    Submit(device, {LoadWork(busy.Address() + 2 * Block + 0x100, output)});
    ExpectOutput(output, SeededAt(2 * Block + 0x100), "the first read of a busy heap");
    for (std::uint64_t block = 0; block < HeapBytes / Block; ++block) busy.Store(block * Block + 0x10, 0x4b000000u | static_cast<std::uint32_t>(block));
    Submit(device, {LoadWork(busy.Address() + 2 * Block + 0x100, output)});
    ExpectOutput(output, SeededAt(2 * Block + 0x100), "a read of a heap whose every block the CPU wrote");
    const auto counted = Since(before);
    check(counted.declinedWrites != 0 && counted.admitted == 0 && counted.fills == 0, "a range whose every block the CPU wrote between its batches was copied: " + Describe(counted));
    std::puts("page coherence: a range the CPU rewrites between batches stays in place");
}

void FillCapTest(AgcDriver::VulkanDevice& device, const GuestHeap& second, const OutputBlock& output) {
    AgcDriver::Graphics::SetPageCoherenceLimits({0, HeapBytes / 2, 0});
    const auto before = PageCoherenceCounters();
    Submit(device, {LoadWork(second.Address() + 5 * Block, output)});
    Submit(device, {LoadWork(second.Address() + 5 * Block, output)});
    ExpectOutput(output, SeededAt(5 * Block), "a read of a range over the fill cap");
    const auto capped = Since(before);
    check(capped.capHits != 0 && capped.capBytes >= HeapBytes && capped.fills == 0 && capped.admitted == 0, "a fill over the per-batch cap was made: " + Describe(capped));
    AgcDriver::Graphics::SetPageCoherenceLimits({0, HeapBytes, 0});
    const auto opened = PageCoherenceCounters();
    Submit(device, {LoadWork(second.Address() + 5 * Block, output)});
    ExpectOutput(output, SeededAt(5 * Block), "a read of a range that fits the fill cap");
    const auto counted = Since(opened);
    check(counted.admitted == 1 && counted.fills == 1 && counted.copiedBytes == HeapBytes, "a range that fits the fill cap was not admitted: " + Describe(counted));
    AgcDriver::Graphics::SetPageCoherenceLimits({});
    std::puts("page coherence: the per-batch fill cap holds and the range is admitted once it fits");
}

void EvictionTest(AgcDriver::VulkanDevice& device, GuestHeap& first, const OutputBlock& output) {
    AgcDriver::Graphics::SetPageCoherenceLimits({2 * HeapBytes, 0, 0});
    GuestHeap third;
    Seed(third);
    const auto before = PageCoherenceCounters();
    for (int batch = 0; batch < 3; ++batch) {
        Submit(device, {LoadWork(third.Address() + 9 * Block, output)});
        ExpectOutput(output, SeededAt(9 * Block), "a read of a range over the budget");
    }
    const auto full = Since(before);
    check(full.evictions == 0 && full.fills == 0 && full.keptMemory != 0, "a working set over the budget evicted copies it reads: " + Describe(full));
    std::puts("page coherence: a working set over the budget keeps the copies it reads and reads the rest in place");
    first.Hide();
    const auto hidden = PageCoherenceCounters();
    int waited = 0;
    while (Since(hidden).admitted == 0 && waited < 40) {
        Submit(device, {LoadWork(third.Address() + 9 * Block, output)});
        ExpectOutput(output, SeededAt(9 * Block), "a read while an idle copy ages");
        ++waited;
    }
    const auto aged = Since(hidden);
    check(aged.admitted == 1 && aged.evictions == 1 && aged.fills == 1 && aged.readmitted == 0, "an idle copy was not replaced by a range read in every batch: " + Describe(aged));
    std::printf("page coherence: an idle copy was evicted for a range read in every batch after %d batches\n", waited);
    first.Show();
    const auto shown = PageCoherenceCounters();
    Submit(device, {LoadWork(first.Address() + 7 * Block + 0x100, output)});
    ExpectOutput(output, SeededAt(7 * Block + 0x100), "a read of an evicted range");
    Submit(device, {LoadWork(first.Address() + 7 * Block + 0x100, output)});
    ExpectOutput(output, SeededAt(7 * Block + 0x100), "a second read of an evicted range");
    const auto back = Since(shown);
    check(back.fills == 0 && back.evictions == 0 && back.declinedReuse != 0, "an evicted range was refilled at once: " + Describe(back));
    std::puts("page coherence: an evicted range is not refilled at its next reads");
    third.Hide();
    const auto swapped = PageCoherenceCounters();
    waited = 0;
    while (Since(swapped).admitted == 0 && waited < 40) {
        Submit(device, {LoadWork(first.Address() + 7 * Block + 0x100, output)});
        ExpectOutput(output, SeededAt(7 * Block + 0x100), "a read of an evicted range while another copy ages");
        ++waited;
    }
    const auto readmitted = Since(swapped);
    check(readmitted.admitted == 1 && readmitted.readmitted == 1 && readmitted.evictions == 1, "an evicted range read in every batch was not admitted again: " + Describe(readmitted));
    std::printf("page coherence: an evicted range proved its reuse again and was admitted after %d batches\n", waited);
    AgcDriver::Graphics::SetPageCoherenceLimits({});
}

}

class GuestAllocationSet {
public:
    GuestAllocationSet(std::size_t count, std::uint64_t bytes, std::uint64_t stride, bool watched) : count(count), bytes(bytes), stride(stride), watched(watched) {
#ifdef _WIN32
        raw = GuestArena::GuestArenaAllocate_nid_postfix(count * stride, Block);
        check(raw != nullptr, "cannot allocate guest allocations");
        base = static_cast<std::uint8_t*>(raw);
        for (std::size_t index = 0; index < count; ++index) GuestArena::GuestArenaCommit_nid_postfix(base + index * stride, bytes, PAGE_READWRITE, bytes);
#else
        raw = mmap(nullptr, count * stride + Block, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        check(raw != MAP_FAILED, "cannot map guest allocations");
        base = reinterpret_cast<std::uint8_t*>((reinterpret_cast<std::uintptr_t>(raw) + Block - 1) / Block * Block);
#endif
        for (std::size_t index = 0; index < count; ++index) {
            if (watched) GuestWriteWatch::GuestWriteWatchRegister_nid_postfix(base + index * stride, bytes);
            GuestAllocations::Mutation().Add(base + index * stride, bytes, true, true, true);
        }
    }

    ~GuestAllocationSet() {
        for (std::size_t index = 0; index < count; ++index) {
            GuestAllocations::Mutation().Remove(base + index * stride);
            if (watched) GuestWriteWatch::GuestWriteWatchUnregister_nid_postfix(base + index * stride, bytes);
        }
#ifdef _WIN32
        GuestArena::GuestArenaReset_nid_postfix(raw, count * stride);
        GuestArena::GuestArenaRelease_nid_postfix(raw, count * stride);
#else
        munmap(raw, count * stride + Block);
#endif
    }

    GuestAllocationSet(const GuestAllocationSet&) = delete;
    GuestAllocationSet& operator=(const GuestAllocationSet&) = delete;

private:
    std::size_t count;
    std::uint64_t bytes;
    std::uint64_t stride;
    bool watched;
    void* raw = nullptr;
    std::uint8_t* base = nullptr;
};

void SnapshotCompareTest(AgcDriver::VulkanDevice& device, const GuestHeap& heap, const OutputBlock& output) {
    const auto offset = 7 * Block + 0x80;
    std::array<std::uint32_t, 4> words{};
    for (std::size_t index = 0; index < words.size(); ++index) words[index] = Seeded(offset + index * sizeof(std::uint32_t)) ^ 0xffffffffu;
    const std::array<AgcDriver::Graphics::GuestMemorySnapshot, 1> snapshots{{{heap.Address() + offset, std::as_bytes(std::span<const std::uint32_t>(words))}}};
    const auto work = LoadWork(heap.Address() + 3 * Block, output);
    const auto compiled = Compile(device, work.code, work.userData);
    std::string reported;
    try {
        device.Dispatch(compiled, 1, 1, 1, snapshots, reinterpret_cast<std::uintptr_t>(work.code.data()));
        device.WaitIdle();
    } catch (const std::exception& error) {
        reported = error.what();
    }
    check(reported.find("guest snapshot differs") != std::string::npos, "a snapshot whose words differ from the live memory of an address-based build with device pages was not reported (APS5_SNAPSHOT_CHECK_FATAL): " + (reported.empty() ? std::string("no error") : reported));
    std::puts("page coherence: a snapshot over live memory of an address-based build is still compared");
}

void CostTest(AgcDriver::VulkanDevice& device, const GuestHeap& heap, const OutputBlock& output) {
    const GuestAllocationSet small(1500, Block, 2 * Block, false);
    const GuestAllocationSet middle(16, 8 * Block, 16 * Block, false);
    const GuestAllocationSet large(4, 512 * Block, 520 * Block, true);
    AgcDriver::Graphics::SetPageCoherenceLimits({0, 32 * Block, 0});
    for (int warm = 0; warm < 12; ++warm) Submit(device, {LoadWork(heap.Address() + 3 * Block, output)});
    const auto before = PageCoherenceCounters();
    constexpr int Builds = 40;
    const auto started = std::chrono::steady_clock::now();
    for (int build = 0; build < Builds; ++build) Submit(device, {LoadWork(heap.Address() + 3 * Block, output)});
    const auto wall = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - started).count();
    ExpectOutput(output, SeededAt(3 * Block), "a read beside many small, unwatched and large guest allocations");
    const auto after = PageCoherenceCounters();
    const auto builds = after.builds - before.builds;
    check(builds == Builds, "the cost builds were not all address-based: " + std::to_string(builds));
    AgcDriver::Graphics::SetPageCoherenceLimits({});
    AgcDriver::Graphics::SetPageCoherence(false);
    const auto offStarted = std::chrono::steady_clock::now();
    for (int build = 0; build < Builds; ++build) Submit(device, {LoadWork(heap.Address() + 3 * Block, output)});
    const auto offWall = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - offStarted).count();
    AgcDriver::Graphics::SetPageCoherence(true);
    std::printf("page coherence: %.1f us per submission with the switch off\n", offWall / Builds);
    std::printf("page coherence: per address-based build beside %d guest allocations: %.1f us in page coherence, %.1f us per submission; per build %.1f small, %.1f unwatched, %.1f over the fill cap, %.1f admitted, %.1f served ranges, %.1f KiB copied\n", 1500 + 16 + 4, static_cast<double>(after.microseconds - before.microseconds) / Builds, wall / Builds, static_cast<double>(after.keptSmall - before.keptSmall) / Builds, static_cast<double>(after.keptUnwatched - before.keptUnwatched) / Builds, static_cast<double>(after.capHits - before.capHits) / Builds, static_cast<double>(after.admitted - before.admitted) / Builds, static_cast<double>(after.ranges - before.ranges) / Builds, static_cast<double>(after.copiedBytes - before.copiedBytes) / 1024.0 / Builds);
}

int main() {
    const bool verifying = std::getenv("APS5_VERIFY_PAGE_COHERENCE") == nullptr || std::strtoull(std::getenv("APS5_VERIFY_PAGE_COHERENCE"), nullptr, 10) != 0;
    if (std::getenv("APS5_VERIFY_PAGE_COHERENCE") == nullptr) setVariable("APS5_VERIFY_PAGE_COHERENCE", "1");
    setVariable("APS5_SNAPSHOT_CHECK_FATAL", "1");
    setVariable("APS5_PAGE_COHERENCE_MIN_KIB", "256");
    try {
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
#ifdef _WIN32
        const bool watched = GuestArena::GuestArenaWriteWatched_nid_postfix();
#else
        const bool watched = GuestWriteWatch::GuestWriteWatchAvailable_nid_postfix();
#endif
        if (!watched) {
            std::puts("skipped, no guest write watch: device pages need one");
            return VulkanTestSkipped;
        }
        if (device->graphicsContext().hostImportAlignment == 0) {
            std::puts("skipped, the device imports no host memory: nothing is read in place");
            return VulkanTestSkipped;
        }
        GuestHeap heap;
        const OutputBlock output;
        Seed(heap);
        SwitchOffTest(*device, heap, output);
        AdmissionTest(*device, heap, output);
        PartialPageTest(*device, heap, output);
        ManyPagesTest(*device, heap);
        GpuStoreTest(*device, heap, output);
        ChainedStoreTest(*device, heap, output);
        DescriptorStoreTest(*device, heap, output);
        ReusedBuildTest(*device, heap, output);
        AliasTest(*device, output);
        LaterAliasTest(*device, output);
        WriteRateTest(*device, output);
        const GuestHeap second;
        Seed(second);
        FillCapTest(*device, second, output);
        EvictionTest(*device, heap, output);
        CostTest(*device, heap, output);
        SnapshotCompareTest(*device, heap, output);
        const auto totals = PageCoherenceCounters();
        check((totals.verified != 0 || !verifying) && totals.mismatches == 0, "verification compared " + std::to_string(totals.verified) + " windows and found " + std::to_string(totals.mismatches) + " mismatches");
        std::printf("page coherence: %llu windows verified, %llu raced, no mismatch\n", static_cast<unsigned long long>(totals.verified), static_cast<unsigned long long>(totals.raced));
        AgcDriver::Graphics::SetPageCoherence(false);
        std::puts("page coherence tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
