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
        raw = GuestArena::GuestArenaAllocate_nid_postfix(HeapBytes, Block);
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
        GuestAllocations::Mutation().Remove(base);
        GuestWriteWatch::GuestWriteWatchUnregister_nid_postfix(base, HeapBytes);
#ifdef _WIN32
        GuestArena::GuestArenaReset_nid_postfix(raw, HeapBytes);
        GuestArena::GuestArenaRelease_nid_postfix(raw, HeapBytes);
#else
        munmap(raw, HeapBytes + Block);
#endif
    }

    GuestHeap(const GuestHeap&) = delete;
    GuestHeap& operator=(const GuestHeap&) = delete;

    std::uint64_t Address() const { return reinterpret_cast<std::uintptr_t>(base); }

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
    after.snapshotSkips -= before.snapshotSkips;
    return after;
}

std::string Describe(const PageCoherenceCounts& counts) {
    return "builds " + std::to_string(counts.builds) + ", served " + std::to_string(counts.servedBuilds) + ", fills " + std::to_string(counts.fills) + ", refreshes " + std::to_string(counts.refreshes) + " (" + std::to_string(counts.cpuBlocks) + " CPU blocks, " + std::to_string(counts.gpuRanges) + " GPU ranges), copied " + std::to_string(counts.copiedBytes) + ", stores kept " + std::to_string(counts.keptStores) + ", reach kept " + std::to_string(counts.keptReach) + ", unwatched " + std::to_string(counts.keptUnwatched) + ", memory " + std::to_string(counts.keptMemory) + ", small " + std::to_string(counts.keptSmall) + ", device-local " + std::to_string(counts.keptDeviceLocal);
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

void FirstUseTest(AgcDriver::VulkanDevice& device, const GuestHeap& heap, const OutputBlock& output) {
    AgcDriver::Graphics::SetPageCoherence(true);
    const auto before = PageCoherenceCounters();
    Submit(device, {LoadWork(heap.Address() + 7 * Block + 0x100, output)});
    ExpectOutput(output, SeededAt(7 * Block + 0x100), "the first read from device pages");
    const auto counted = Since(before);
    check(counted.servedBuilds == 1 && counted.fills >= 1 && counted.copiedBytes >= HeapBytes, "the first read of the heap was not served from freshly filled device pages: " + Describe(counted));
    const auto again = PageCoherenceCounters();
    Submit(device, {LoadWork(heap.Address() + 7 * Block + 0x100, output)});
    ExpectOutput(output, SeededAt(7 * Block + 0x100), "a second read of unchanged device pages");
    const auto quiet = Since(again);
    check(quiet.servedBuilds == 1 && quiet.copiedBytes == 0, "a read of unchanged pages copied from the import: " + Describe(quiet));
    std::puts("page coherence: the heap is filled once and read from device pages after that");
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

}

int main() {
    setVariable("APS5_VERIFY_PAGE_COHERENCE", "1");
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
        const GuestHeap heap;
        const OutputBlock output;
        Seed(heap);
        SwitchOffTest(*device, heap, output);
        FirstUseTest(*device, heap, output);
        PartialPageTest(*device, heap, output);
        ManyPagesTest(*device, heap);
        GpuStoreTest(*device, heap, output);
        ChainedStoreTest(*device, heap, output);
        DescriptorStoreTest(*device, heap, output);
        const auto totals = PageCoherenceCounters();
        check(totals.verified != 0 && totals.mismatches == 0, "verification compared " + std::to_string(totals.verified) + " windows and found " + std::to_string(totals.mismatches) + " mismatches");
        std::printf("page coherence: %llu windows verified, %llu raced, no mismatch\n", static_cast<unsigned long long>(totals.verified), static_cast<unsigned long long>(totals.raced));
        AgcDriver::Graphics::SetPageCoherence(false);
        std::puts("page coherence tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
