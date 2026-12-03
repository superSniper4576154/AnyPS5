#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestBufferMemory.hpp"
#include "prx/libSceAgcDriver/Submit/include/Dcb.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "prx/libc/include/GuestArena.hpp"
#include "prx/libc/include/GuestWriteWatch.hpp"
#include "VulkanTestDevice.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#endif
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using AgcDriver::Graphics::PageCoherenceCounters;
using AgcDriver::Graphics::PageCoherenceCounts;

constexpr std::uint32_t Threads = 64;
constexpr std::uint64_t Block = 65536;
constexpr std::uint64_t HeapBytes = 32 * Block;
constexpr std::uint64_t ThreadBytes = Threads * sizeof(std::uint32_t);
constexpr std::uint64_t Offset = 19 * Block + 0x300;

constexpr std::array<std::uint32_t, 7> LoadCode{0x34020082, 0xdc308000, 0x03000001, 0xbf8c3f70, 0xe0701000, 0x80010301, 0xbf810000};
constexpr std::array<std::uint32_t, 7> CopyCode{0x34060082, 0xe0301000, 0x80000403, 0xbf8c3f70, 0xe0701000, 0x80010403, 0xbf810000};

void check(bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error("page coherence reuse: " + what);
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

class GuestRange {
public:
    explicit GuestRange(std::uint64_t bytes, bool watched) : size(bytes), watched(watched) {
#ifdef _WIN32
        raw = GuestArena::GuestArenaAllocate_nid_postfix(size + Block, Block);
        check(raw != nullptr, "cannot allocate guest memory");
        base = static_cast<std::uint8_t*>(raw);
        GuestArena::GuestArenaCommit_nid_postfix(raw, size, PAGE_READWRITE, size);
#else
        raw = mmap(nullptr, size + 2 * Block, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        check(raw != MAP_FAILED, "cannot map guest memory");
        base = reinterpret_cast<std::uint8_t*>((reinterpret_cast<std::uintptr_t>(raw) + Block - 1) / Block * Block);
#endif
        if (watched) GuestWriteWatch::GuestWriteWatchRegister_nid_postfix(base, size);
        GuestAllocations::Mutation().Add(base, size, true, true, true);
    }

    ~GuestRange() {
        GuestAllocations::Mutation().Remove(base);
        if (watched) GuestWriteWatch::GuestWriteWatchUnregister_nid_postfix(base, size);
#ifdef _WIN32
        GuestArena::GuestArenaReset_nid_postfix(raw, size + Block);
        GuestArena::GuestArenaRelease_nid_postfix(raw, size + Block);
#else
        munmap(raw, size + 2 * Block);
#endif
    }

    GuestRange(const GuestRange&) = delete;
    GuestRange& operator=(const GuestRange&) = delete;

    std::uint64_t Address(std::uint64_t offset = 0) const { return reinterpret_cast<std::uintptr_t>(base) + offset; }
    std::uint32_t* Words(std::uint64_t offset = 0) const { return reinterpret_cast<std::uint32_t*>(base + offset); }

    std::uint32_t Load(std::uint64_t offset) const {
        AgcDriver::GuestMemory::FlushGpuWrites(Address(offset), sizeof(std::uint32_t));
        std::uint32_t value = 0;
        std::memcpy(&value, base + offset, sizeof(value));
        return value;
    }

private:
    std::uint64_t size;
    bool watched;
    void* raw = nullptr;
    std::uint8_t* base = nullptr;
};

std::array<std::uint32_t, 4> BufferDescriptor(std::uint64_t address, std::uint32_t bytes) {
    return {static_cast<std::uint32_t>(address), static_cast<std::uint32_t>((address >> 32u) & 0xffffu), bytes, 0x31016facu};
}

std::vector<std::uint32_t> Pm4(std::uint32_t opcode, std::initializer_list<std::uint32_t> body) {
    std::vector<std::uint32_t> words{0xc0000000u | (static_cast<std::uint32_t>(body.size() - 1) << 16u) | (opcode << 8u)};
    words.insert(words.end(), body);
    return words;
}

void Run(std::uint64_t kernel, const std::array<std::uint32_t, 8>& user) {
    std::vector<std::uint32_t> words;
    for (const auto& packet : {Pm4(0x76, {0x20c, static_cast<std::uint32_t>(kernel >> 8u)}), Pm4(0x76, {0x20d, static_cast<std::uint32_t>(kernel >> 40u) & 0xffu}), Pm4(0x76, {0x207, Threads}), Pm4(0x76, {0x208, 1}), Pm4(0x76, {0x209, 1}), Pm4(0x76, {0x213, 8u << 1u}), Pm4(0x76, {0x240, user[0], user[1], user[2], user[3], user[4], user[5], user[6], user[7]}), Pm4(0x15, {1, 1, 1, 0x41})}) {
        words.insert(words.end(), packet.begin(), packet.end());
    }
    Packet dcb{words.data(), static_cast<std::uint32_t>(words.size()), 0, {}};
    check(sceAgcDriverSubmitDcb(&dcb) == 0, "the dispatch submission failed");
    AgcDriverWaitIdle_nid_postfix();
}

std::uint32_t Seeded(std::uint64_t offset) {
    return 0x10000000u | static_cast<std::uint32_t>(offset / sizeof(std::uint32_t));
}

struct Fixture {
    GuestRange heap{HeapBytes, true};
    GuestRange code{Block, false};
    GuestRange output{Block, false};
    GuestRange source{Block, false};

    Fixture() {
        for (std::uint64_t offset = 0; offset < HeapBytes; offset += sizeof(std::uint32_t)) heap.Words()[offset / sizeof(std::uint32_t)] = Seeded(offset);
        std::memcpy(code.Words(0), LoadCode.data(), sizeof(LoadCode));
        std::memcpy(code.Words(0x100), CopyCode.data(), sizeof(CopyCode));
    }

    void Load() {
        std::fill(output.Words(), output.Words() + Threads, 0xdeadbeefu);
        const auto out = BufferDescriptor(output.Address(), static_cast<std::uint32_t>(ThreadBytes));
        const auto address = heap.Address(Offset);
        Run(code.Address(0), {static_cast<std::uint32_t>(address), static_cast<std::uint32_t>(address >> 32u), 0, 0, out[0], out[1], out[2], out[3]});
    }

    void Store(std::uint32_t tag) {
        for (std::uint32_t thread = 0; thread < Threads; ++thread) source.Words()[thread] = tag | thread;
        const auto in = BufferDescriptor(source.Address(), static_cast<std::uint32_t>(ThreadBytes));
        const auto out = BufferDescriptor(heap.Address(Offset), static_cast<std::uint32_t>(ThreadBytes));
        Run(code.Address(0x100), {in[0], in[1], in[2], in[3], out[0], out[1], out[2], out[3]});
    }

    void Expect(const std::function<std::uint32_t(std::uint32_t)>& expected, const std::string& what) {
        for (std::uint32_t thread = 0; thread < Threads; ++thread) {
            const auto value = output.Load(thread * sizeof(std::uint32_t));
            check(value == expected(thread), what + ": thread " + std::to_string(thread) + " read " + Hex(value) + ", expected " + Hex(expected(thread)));
        }
    }
};

std::uint64_t Served(const PageCoherenceCounts& before) {
    return PageCoherenceCounters().reuseHits - before.reuseHits;
}

}

int main() {
    setVariable("APS5_VERIFY_PAGE_COHERENCE", "1");
    setVariable("APS5_VERIFY_PAGE_COHERENCE_FULL", "1");
    try {
        {
            const auto device = OpenVulkanTestDevice();
            if (!device) return VulkanTestSkipped;
            if (device->graphicsContext().hostImportAlignment == 0) {
                std::puts("skipped, the device imports no host memory: nothing is read in place");
                return VulkanTestSkipped;
            }
        }
#ifdef _WIN32
        if (!GuestArena::GuestArenaWriteWatched_nid_postfix()) {
#else
        if (!GuestWriteWatch::GuestWriteWatchAvailable_nid_postfix()) {
#endif
            std::puts("skipped, no guest write watch: device pages need one");
            return VulkanTestSkipped;
        }
        AgcDriver::Graphics::SetPageCoherence(true);
        Fixture fixture;
        const auto before = PageCoherenceCounters();
        for (int batch = 0; batch < 4; ++batch) {
            fixture.Load();
            fixture.Expect([](std::uint32_t thread) { return Seeded(Offset + thread * sizeof(std::uint32_t)); }, "a repeated read of the heap");
        }
        check(Served(before) != 0, "the repeated reads of the heap were never served from device pages");
        for (std::uint32_t round = 0; round < 4; ++round) {
            const std::uint32_t tag = 0x31000000u + (round << 16u);
            fixture.Store(tag);
            fixture.Load();
            fixture.Expect([tag](std::uint32_t thread) { return tag | thread; }, "a repeated read after another program's GPU store, round " + std::to_string(round));
            fixture.heap.Words(Offset)[8] = 0x32000000u | round;
            fixture.Load();
            fixture.Expect([tag, round](std::uint32_t thread) { return thread == 8 ? 0x32000000u | round : tag | thread; }, "a repeated read after a CPU store, round " + std::to_string(round));
        }
        const auto after = PageCoherenceCounters();
        check(after.verified != 0 && after.mismatches == 0, "verification compared " + std::to_string(after.verified) + " windows and found " + std::to_string(after.mismatches) + " mismatches");
        check(after.fullChecks - before.fullChecks >= 2 * Served(before), "the full check compared " + std::to_string(after.fullChecks - before.fullChecks) + " ranges for " + std::to_string(Served(before)) + " reuse hits, fewer than one before the dispatch and one after the batch for each");
        std::printf("page coherence reuse: a repeated program read every GPU and CPU store (%llu builds, %llu reused builds refreshed, %llu reuse hits, %llu full checks, %llu raced)\n", static_cast<unsigned long long>(after.builds - before.builds), static_cast<unsigned long long>(after.reused - before.reused), static_cast<unsigned long long>(after.reuseHits - before.reuseHits), static_cast<unsigned long long>(after.fullChecks - before.fullChecks), static_cast<unsigned long long>(after.fullRaced - before.fullRaced));
        AgcDriver::Graphics::SetPageCoherence(false);
        AgcDriverShutdown_nid_postfix();
        std::puts("page coherence reuse tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        AgcDriverShutdown_nid_postfix();
        return 1;
    }
}
