#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Draw.hpp"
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
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <string>
#include <vector>

namespace {

using AgcDriver::Graphics::Require;
using AgcDriver::DriverDetail::ShapeKeyCounters;
using AgcDriver::DriverDetail::ShapeKeyKind;
using AgcDriver::DriverDetail::ShapeKeyMiss;

constexpr std::array<std::uint32_t, 7> Code{0xf4080100u, 0xfa000000u, 0xbf8cc07fu, 0x7e020281u, 0xe0702000u, 0x80010100u, 0xbf810000u};
constexpr std::size_t FirstSrt = 4096;
constexpr std::size_t SecondSrt = 4352;
constexpr std::size_t FirstOutput = 0;
constexpr std::size_t SecondOutput = 8192;
constexpr std::uint32_t Threads = 64;
constexpr std::size_t BlockBytes = 65536;

bool Set(const char* name) {
    const char* text = std::getenv(name);
    return text != nullptr && text[0] != '\0' && text[0] != '0';
}

class GuestBlock {
public:
    GuestBlock() {
#ifdef _WIN32
        block = static_cast<std::uint8_t*>(GuestArena::GuestArenaAllocate_nid_postfix(BlockBytes, 65536));
        if (block != nullptr) GuestArena::GuestArenaCommit_nid_postfix(block, BlockBytes, PAGE_READWRITE, BlockBytes);
#else
        void* mapped = mmap(nullptr, BlockBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mapped != MAP_FAILED) {
            block = static_cast<std::uint8_t*>(mapped);
            GuestWriteWatch::GuestWriteWatchRegister_nid_postfix(block, BlockBytes);
        }
#endif
        Require(block != nullptr, "shape keys: cannot allocate the guest block");
        GuestAllocations::Mutation().Add(block, BlockBytes, true, true, true);
    }

    GuestBlock(const GuestBlock&) = delete;
    GuestBlock& operator=(const GuestBlock&) = delete;

    std::uint64_t At(std::size_t offset) const { return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(block + offset)); }
    std::uint8_t* Bytes(std::size_t offset) const { return block + offset; }

private:
    std::uint8_t* block = nullptr;
};

std::vector<std::uint32_t> Pm4(std::uint32_t opcode, std::initializer_list<std::uint32_t> body) {
    std::vector<std::uint32_t> words{0xc0000000u | (static_cast<std::uint32_t>(body.size() - 1) << 16u) | (opcode << 8u)};
    words.insert(words.end(), body);
    return words;
}

void WriteSrt(const GuestBlock& block, const GuestBlock& outputs, std::size_t srt, std::size_t output, std::uint32_t records) {
    const auto address = outputs.At(output);
    const std::array<std::uint32_t, 4> words{static_cast<std::uint32_t>(address), static_cast<std::uint32_t>((address >> 32u) & 0xffffu) | (4u << 16u), records, 0x00014204u};
    std::memcpy(block.Bytes(srt), words.data(), sizeof(words));
}

void Dispatch(const GuestBlock& block, std::size_t srt, std::uint32_t unread) {
    const auto kernel = block.At(0);
    const auto pointer = block.At(srt);
    std::vector<std::uint32_t> words;
    for (const auto& packet : {Pm4(0x76, {0x20c, static_cast<std::uint32_t>(kernel >> 8u)}), Pm4(0x76, {0x20d, static_cast<std::uint32_t>(kernel >> 40u) & 0xffu}), Pm4(0x76, {0x207, Threads}), Pm4(0x76, {0x208, 1}), Pm4(0x76, {0x209, 1}), Pm4(0x76, {0x213, 3u << 1u}), Pm4(0x76, {0x240, static_cast<std::uint32_t>(pointer)}), Pm4(0x76, {0x241, static_cast<std::uint32_t>(pointer >> 32u)}), Pm4(0x76, {0x242, unread}), Pm4(0x15, {1, 1, 1, 0x41})}) {
        words.insert(words.end(), packet.begin(), packet.end());
    }
    Packet dcb{words.data(), static_cast<std::uint32_t>(words.size()), 0, {}};
    Require(sceAgcDriverSubmitDcb(&dcb) == 0, "shape keys: the dispatch submission failed");
    AgcDriverWaitIdle_nid_postfix();
}

struct Snapshot {
    std::uint64_t lookups = 0, hits = 0, avoided = 0, stamps = 0, restamped = 0, newShape = 0, stale = 0, specialization = 0;

    static Snapshot Take() {
        const auto& stats = ShapeKeyCounters(ShapeKeyKind::Dispatch);
        Snapshot now;
        now.lookups = stats.lookups.load();
        now.hits = stats.hits.load();
        now.avoided = stats.capturesAvoided.load();
        now.stamps = stats.stampProofs.load();
        now.restamped = stats.restamped.load();
        now.newShape = stats.misses[static_cast<std::size_t>(ShapeKeyMiss::NewShape)].load();
        now.stale = stats.misses[static_cast<std::size_t>(ShapeKeyMiss::StaleMemory)].load();
        now.specialization = stats.misses[static_cast<std::size_t>(ShapeKeyMiss::SpecializationWord)].load();
        return now;
    }

    Snapshot Since(const Snapshot& before) const {
        return {lookups - before.lookups, hits - before.hits, avoided - before.avoided, stamps - before.stamps, restamped - before.restamped, newShape - before.newShape, stale - before.stale, specialization - before.specialization};
    }

    std::string Text() const {
        return std::to_string(lookups) + " lookups, " + std::to_string(hits) + " hits (" + std::to_string(avoided) + " captures avoided, " + std::to_string(stamps) + " stamp proofs, " + std::to_string(restamped) + " restamped), misses: new shape " + std::to_string(newShape) + ", stale " + std::to_string(stale) + ", specialization word " + std::to_string(specialization);
    }
};

void Clear(const GuestBlock& outputs);

Snapshot Step(const GuestBlock& block, const GuestBlock& outputs, std::size_t srt, std::uint32_t unread) {
    Clear(outputs);
    const auto before = Snapshot::Take();
    Dispatch(block, srt, unread);
    return Snapshot::Take().Since(before);
}

void ExpectFilled(const GuestBlock& block, std::size_t output, const std::string& what) {
    AgcDriver::GuestMemory::FlushGpuWrites(block.At(output), Threads * 4u);
    for (std::uint32_t lane = 0; lane < Threads; ++lane) {
        std::uint32_t value = 0;
        std::memcpy(&value, block.Bytes(output + lane * 4u), sizeof(value));
        Require(value == 1u, "shape keys, " + what + ": lane " + std::to_string(lane) + " wrote " + std::to_string(value) + ", expected 1");
    }
}

void Clear(const GuestBlock& outputs) {
    std::memset(outputs.Bytes(FirstOutput), 0, Threads * 4u);
    std::memset(outputs.Bytes(SecondOutput), 0, Threads * 4u);
}

void Run(const GuestBlock& block, const GuestBlock& outputs) {
    const bool shape = Set("APS5_SHAPE_KEYS");
    const bool stamped = Set("APS5_DISPATCH_STAMP_VALIDATE");
    const bool runtime = Set("APS5_RUNTIME_BUFFER_DESCRIPTORS");
    WriteSrt(block, outputs, FirstSrt, FirstOutput, Threads);
    WriteSrt(block, outputs, SecondSrt, SecondOutput, Threads);
    Clear(outputs);

    const auto first = Step(block, outputs, FirstSrt, 0x11u);
    ExpectFilled(outputs, FirstOutput, "first dispatch");
    const auto repeated = Step(block, outputs, FirstSrt, 0x11u);
    Clear(outputs);
    const auto unread = Step(block, outputs, FirstSrt, 0x22u);
    ExpectFilled(outputs, FirstOutput, "a dispatch with a moved unread user word");
    if (!shape) {
        const auto total = first.lookups + repeated.lookups + unread.lookups + first.hits + repeated.hits + unread.hits;
        Require(total == 0, "shape keys: the counters moved with the switch off: " + unread.Text());
        Clear(outputs);
        Dispatch(block, SecondSrt, 0x22u);
        ExpectFilled(outputs, SecondOutput, "a dispatch with a moved SRT pointer, switch off");
        std::puts("shape keys off: no shape counters, dispatches unchanged");
        return;
    }
    Require(first.lookups == 1 && first.newShape == 1, "the first dispatch of a shape was not a new-shape miss: " + first.Text());
    Require(repeated.hits == 1 && repeated.avoided == 0, "a repeated dispatch did not hit its shape: " + repeated.Text());
    if (stamped) Require(repeated.stamps + repeated.restamped == 1, "a repeated dispatch was neither proven by write stamps nor restamped after a compare: " + repeated.Text());
    Require(unread.hits == 1 && unread.avoided == 1, "a dispatch that moved only an unread user word did not hit across the moved word: " + unread.Text());

    Clear(outputs);
    const auto moved = Step(block, outputs, SecondSrt, 0x22u);
    ExpectFilled(outputs, SecondOutput, "a dispatch with a moved SRT pointer");
    if (runtime) {
        Require(moved.hits == 1 && moved.avoided == 1, "with run-time buffer descriptors, a dispatch whose descriptor pointer moved did not hit: " + moved.Text());
    } else {
        Require(moved.hits == 0 && moved.specialization == 1, "a dispatch whose walked SRT pointer moved was not a specialization-word miss: " + moved.Text());
    }

    Dispatch(block, FirstSrt, 0x22u);
    Dispatch(block, FirstSrt, 0x22u);
    WriteSrt(block, outputs, FirstSrt, FirstOutput, Threads + 1u);
    Clear(outputs);
    const auto rewritten = Step(block, outputs, FirstSrt, 0x22u);
    ExpectFilled(outputs, FirstOutput, "a dispatch after its SRT was rewritten");
    if (runtime) {
        Require(rewritten.hits == 1, "with run-time buffer descriptors, a rewritten V# that the shader reads at run time missed: " + rewritten.Text());
    } else {
        Require(rewritten.hits == 0 && rewritten.stale == 1, "a dispatch whose captured SRT changed was not a stale-memory miss: " + rewritten.Text());
    }
    std::printf("shape keys on (%s, %s): moved unread word hit, moved pointer %s, rewritten SRT %s\n", stamped ? "stamp proofs" : "byte compares", runtime ? "run-time buffers" : "specialized buffers", runtime ? "hit" : "specialization miss", runtime ? "hit" : "stale miss");
}

}

int main() {
    try {
#ifdef _WIN32
        _putenv_s("APS5_PROFILE_DRAW", "1");
#else
        setenv("APS5_PROFILE_DRAW", "1", 1);
#endif
        {
            const auto device = OpenVulkanTestDevice();
            if (!device) return VulkanTestSkipped;
        }
        GuestBlock block;
        GuestBlock outputs;
        std::memcpy(block.Bytes(0), Code.data(), sizeof(Code));
        Run(block, outputs);
        AgcDriverShutdown_nid_postfix();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        try { AgcDriverShutdown_nid_postfix(); } catch (...) {}
        return 1;
    }
}
