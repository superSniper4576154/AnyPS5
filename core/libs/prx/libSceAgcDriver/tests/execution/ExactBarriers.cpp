#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/RuntimeSwitches.hpp"
#include "prx/libSceAgcDriver/Submit/include/Acb.hpp"
#include "prx/libSceAgcDriver/Submit/include/Dcb.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "prx/libc/include/Shutdown.hpp"
#include "VulkanTestDevice.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using AgcDriver::Graphics::Recorder;
using AgcDriver::Graphics::RuntimeSwitch;
using AgcDriver::Graphics::RuntimeSwitches::Assign;

constexpr std::uint32_t Lanes = 64;
constexpr std::uint32_t BufferBytes = Lanes * 4u;
constexpr std::uint32_t ComputeQueue = 0x20;
constexpr std::uint32_t GraphicsQueue = 0;
constexpr std::size_t BlockBytes = 65536;
constexpr std::uint32_t Builds = 4;

alignas(256) constexpr std::array<std::uint32_t, 5> StoreOne{0x34020082u, 0x4a040081u, 0xe0701000u, 0x80000201u, 0xbf810000u};
alignas(256) constexpr std::array<std::uint32_t, 5> StoreTwo{0x34020082u, 0x4a040082u, 0xe0701000u, 0x80000201u, 0xbf810000u};
alignas(256) constexpr std::array<std::uint32_t, 5> StoreThree{0x34020082u, 0x4a040083u, 0xe0701000u, 0x80000201u, 0xbf810000u};
alignas(256) constexpr std::array<std::uint32_t, 5> StoreFour{0x34020082u, 0x4a040084u, 0xe0701000u, 0x80000201u, 0xbf810000u};
alignas(256) constexpr std::array<std::uint32_t, 7> CopyCode{0x34020082u, 0xe0301000u, 0x80000201u, 0xbf8c3f70u, 0xe0701000u, 0x80010201u, 0xbf810000u};

const std::array<const std::uint32_t*, Builds> StoreCodes{StoreOne.data(), StoreTwo.data(), StoreThree.data(), StoreFour.data()};

std::array<std::uint32_t*, Builds> Targets{};
std::uint32_t* Copied = nullptr;

std::uint32_t* NewBlock() {
#ifdef _WIN32
    auto* block = static_cast<std::uint32_t*>(VirtualAlloc(nullptr, BlockBytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
    auto* block = static_cast<std::uint32_t*>(std::aligned_alloc(BlockBytes, BlockBytes));
#endif
    if (block == nullptr) throw std::runtime_error("exact barriers: cannot allocate a guest block");
    std::memset(block, 0, BlockBytes);
    GuestAllocations::Mutation().Add(block, BlockBytes, true, true, true);
    return block;
}

void check(bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error("exact barriers: " + what);
}

void Register(const std::uint32_t* code, std::size_t bytes) {
    Shader shader{};
    shader.file_header = 0x34333231;
    shader.version = 0x18;
    shader.header_size = sizeof(Shader);
    shader.shader_size = static_cast<std::uint32_t>(bytes);
    shader.code = code;
    AgcDriverRegisterShader_nid_postfix(&shader);
}

void AddBuffer(std::vector<std::uint32_t>& words, std::uint32_t reg, const std::uint32_t* memory) {
    const auto address = reinterpret_cast<std::uintptr_t>(memory);
    words.insert(words.end(), {0xc0047600u, reg, static_cast<std::uint32_t>(address), static_cast<std::uint32_t>((address >> 32u) & 0xffffu), BufferBytes, 0x31016facu});
}

void AddDispatch(std::vector<std::uint32_t>& words, const std::uint32_t* code) {
    const auto codeAddress = reinterpret_cast<std::uintptr_t>(code);
    words.insert(words.end(), {0xc0027600u, 0x20cu, static_cast<std::uint32_t>(codeAddress >> 8u), static_cast<std::uint32_t>(codeAddress >> 40u), 0xc0031500u, 1u, 1u, 1u, 0x8041u});
}

void AddPartialFlush(std::vector<std::uint32_t>& words) {
    words.insert(words.end(), {0xc0004600u, 0x407u});
}

std::vector<std::uint32_t> Header() {
    return {0xc0037600u, 0x207u, Lanes, 1u, 1u};
}

void AddUserSgprs(std::vector<std::uint32_t>& words, std::uint32_t count) {
    words.insert(words.end(), {0xc0017600u, 0x213u, count << 1u});
}

struct Counts {
    std::uint64_t joined = 0;
    std::uint64_t hazards = 0;
    std::uint64_t trusted = 0;
};

Counts Submit(std::uint32_t queue, std::vector<std::uint32_t>& words) {
    const auto before = Recorder::OverlapCounts();
    Packet packet{words.data(), static_cast<std::uint32_t>(words.size()), 0, {}};
    if (queue == GraphicsQueue) check(sceAgcDriverSubmitDcb(&packet) == 0, "the graphics submission failed");
    else check(sceAgcDriverSubmitAcb(queue, &packet) == 0, "the compute submission failed");
    AgcDriverWaitIdle_nid_postfix();
    const auto after = Recorder::OverlapCounts();
    return {after.overlapped - before.overlapped, after.hazards - before.hazards, after.ringTrusted - before.ringTrusted};
}

void Clear() {
    for (auto* target : Targets) std::memset(target, 0xff, BufferBytes);
    std::memset(Copied, 0xff, BufferBytes);
}

void Expect(const std::uint32_t* memory, std::uint32_t add, const std::string& what) {
    AgcDriver::GuestMemory::FlushGpuWrites(reinterpret_cast<std::uintptr_t>(memory), BufferBytes);
    for (std::uint32_t lane = 0; lane < Lanes; ++lane) {
        const auto value = std::atomic_ref<std::uint32_t>(const_cast<std::uint32_t&>(memory[lane])).load(std::memory_order_acquire);
        check(value == lane + add, what + ": lane " + std::to_string(lane) + " is " + std::to_string(value) + ", expected " + std::to_string(lane + add));
    }
}

void ExpectCounts(const Counts& counts, std::uint64_t joined, std::uint64_t hazards, const std::string& what) {
    check(counts.joined == joined, what + ": " + std::to_string(counts.joined) + " dispatches joined a run without their own barriers, expected " + std::to_string(joined));
    check(counts.hazards == hazards, what + ": " + std::to_string(counts.hazards) + " hazard barriers, expected " + std::to_string(hazards));
}

std::string QueueName(std::uint32_t queue) {
    return queue == GraphicsQueue ? "graphics queue" : "compute queue";
}

Counts DeclaredBuilds(std::uint32_t queue, bool declared) {
    Clear();
    auto words = Header();
    AddUserSgprs(words, 4);
    for (std::uint32_t build = 0; build < Builds; ++build) {
        if (declared && build != 0) AddPartialFlush(words);
        AddBuffer(words, 0x240u, Targets[build]);
        AddDispatch(words, StoreCodes[build]);
    }
    AddPartialFlush(words);
    AddUserSgprs(words, 8);
    AddBuffer(words, 0x240u, Targets[Builds - 1]);
    AddBuffer(words, 0x244u, Copied);
    AddDispatch(words, CopyCode.data());
    const auto counts = Submit(queue, words);
    const std::string kind = QueueName(queue) + (declared ? ", independent dispatches the title ordered by partial flushes" : ", independent dispatches without partial flushes");
    for (std::uint32_t build = 0; build < Builds; ++build) Expect(Targets[build], build + 1, kind + ", build " + std::to_string(build + 1));
    Expect(Copied, Builds, kind + ", the copy of the last result");
    return counts;
}

Counts ReadAfterWrite(std::uint32_t queue, bool dependent) {
    Clear();
    for (std::uint32_t lane = 0; lane < Lanes; ++lane) Targets[1][lane] = lane + 5u;
    auto words = Header();
    AddUserSgprs(words, 4);
    AddBuffer(words, 0x240u, Targets[0]);
    AddDispatch(words, StoreCodes[0]);
    AddUserSgprs(words, 8);
    AddBuffer(words, 0x240u, dependent ? Targets[0] : Targets[1]);
    AddBuffer(words, 0x244u, Copied);
    AddDispatch(words, CopyCode.data());
    const auto counts = Submit(queue, words);
    const std::string kind = QueueName(queue) + (dependent ? ", a dispatch reading the previous one's output" : ", a dispatch reading memory the previous one does not write");
    Expect(Targets[0], 1, kind + ", the writer");
    Expect(Copied, dependent ? 1u : 5u, kind + ", the reader");
    return counts;
}

Counts WriteAfterAccess(std::uint32_t queue, bool afterRead) {
    Clear();
    for (std::uint32_t lane = 0; lane < Lanes; ++lane) Targets[0][lane] = lane + 5u;
    auto words = Header();
    if (afterRead) {
        AddUserSgprs(words, 8);
        AddBuffer(words, 0x240u, Targets[0]);
        AddBuffer(words, 0x244u, Copied);
        AddDispatch(words, CopyCode.data());
    } else {
        AddUserSgprs(words, 4);
        AddBuffer(words, 0x240u, Targets[0]);
        AddDispatch(words, StoreCodes[0]);
    }
    AddUserSgprs(words, 4);
    AddBuffer(words, 0x240u, Targets[0]);
    AddDispatch(words, StoreCodes[1]);
    const auto counts = Submit(queue, words);
    const std::string kind = QueueName(queue) + (afterRead ? ", a dispatch overwriting what the previous one read" : ", a dispatch overwriting what the previous one wrote");
    if (afterRead) Expect(Copied, 5, kind + ", the reader");
    Expect(Targets[0], 2, kind + ", the last writer");
    return counts;
}

Counts ChainAfterHazard(std::uint32_t queue) {
    Clear();
    auto words = Header();
    AddUserSgprs(words, 4);
    AddBuffer(words, 0x240u, Targets[0]);
    AddDispatch(words, StoreCodes[0]);
    AddUserSgprs(words, 8);
    AddBuffer(words, 0x240u, Targets[0]);
    AddBuffer(words, 0x244u, Copied);
    AddDispatch(words, CopyCode.data());
    AddUserSgprs(words, 4);
    AddBuffer(words, 0x240u, Targets[1]);
    AddDispatch(words, StoreCodes[1]);
    AddBuffer(words, 0x240u, Targets[2]);
    AddDispatch(words, StoreCodes[2]);
    const auto counts = Submit(queue, words);
    const std::string kind = QueueName(queue) + ", independent dispatches after a hazard barrier";
    Expect(Targets[0], 1, kind + ", the first writer");
    Expect(Copied, 1, kind + ", the dependent reader");
    Expect(Targets[1], 2, kind + ", the second writer");
    Expect(Targets[2], 3, kind + ", the third writer");
    return counts;
}

void ExactRound(std::uint32_t queue, int round) {
    const auto at = ", round " + std::to_string(round + 1);
    const auto name = QueueName(queue);
    ExpectCounts(DeclaredBuilds(queue, true), Builds, 1, name + ", " + std::to_string(Builds) + " independent dispatches ordered by partial flushes and a copy reading the last one's output" + at);
    ExpectCounts(DeclaredBuilds(queue, false), Builds, 1, name + ", " + std::to_string(Builds) + " independent dispatches and a copy reading the last one's output" + at);
    ExpectCounts(ReadAfterWrite(queue, true), 1, 1, name + ", read after write" + at);
    ExpectCounts(ReadAfterWrite(queue, false), 1, 0, name + ", disjoint read" + at);
    ExpectCounts(WriteAfterAccess(queue, true), 1, 1, name + ", write after read" + at);
    ExpectCounts(WriteAfterAccess(queue, false), 1, 1, name + ", write after write" + at);
    ExpectCounts(ChainAfterHazard(queue), 3, 1, name + ", independent writers after a read after write" + at);
}

void ExpectEither(const std::uint32_t* memory, std::uint32_t first, std::uint32_t second, const std::string& what) {
    AgcDriver::GuestMemory::FlushGpuWrites(reinterpret_cast<std::uintptr_t>(memory), BufferBytes);
    for (std::uint32_t lane = 0; lane < Lanes; ++lane) {
        const auto value = std::atomic_ref<std::uint32_t>(const_cast<std::uint32_t&>(memory[lane])).load(std::memory_order_acquire);
        check(value == lane + first || value == lane + second, what + ": lane " + std::to_string(lane) + " is " + std::to_string(value) + ", expected " + std::to_string(lane + first) + " or " + std::to_string(lane + second));
    }
}

Counts UnorderedWriters(std::uint32_t queue, bool flushed) {
    Clear();
    auto words = Header();
    AddUserSgprs(words, 4);
    AddBuffer(words, 0x240u, Targets[0]);
    AddDispatch(words, StoreCodes[0]);
    if (flushed) AddPartialFlush(words);
    AddBuffer(words, 0x240u, Targets[0]);
    AddDispatch(words, StoreCodes[1]);
    const auto counts = Submit(queue, words);
    const std::string kind = QueueName(queue) + (flushed ? ", writers of one buffer ordered by a partial flush" : ", writers of one buffer the ring left unordered");
    if (flushed) Expect(Targets[0], 2, kind);
    else ExpectEither(Targets[0], 1, 2, kind);
    return counts;
}

Counts TrustAfterOrderedJoin(std::uint32_t queue) {
    Clear();
    auto words = Header();
    AddUserSgprs(words, 4);
    AddBuffer(words, 0x240u, Targets[0]);
    AddDispatch(words, StoreCodes[0]);
    AddPartialFlush(words);
    AddBuffer(words, 0x240u, Targets[1]);
    AddDispatch(words, StoreCodes[1]);
    AddBuffer(words, 0x240u, Targets[0]);
    AddDispatch(words, StoreCodes[2]);
    const auto counts = Submit(queue, words);
    const std::string kind = QueueName(queue) + ", a writer the ring left unordered after its previous dispatch but ordered after an earlier run member";
    Expect(Targets[0], 3, kind + ", the rewritten buffer");
    Expect(Targets[1], 2, kind + ", the disjoint buffer");
    return counts;
}

void ExpectTrusted(const Counts& counts, std::uint64_t joined, std::uint64_t hazards, std::uint64_t trusted, const std::string& what) {
    ExpectCounts(counts, joined, hazards, what);
    check(counts.trusted == trusted, what + ": " + std::to_string(counts.trusted) + " joins over guest overlaps, expected " + std::to_string(trusted));
}

void TrustRound(std::uint32_t queue, int round) {
    const auto at = ", round " + std::to_string(round + 1);
    const auto name = QueueName(queue);
    ExpectTrusted(UnorderedWriters(queue, false), 1, 0, 1, name + ", trusted ring order, unordered writers of one buffer" + at);
    ExpectTrusted(UnorderedWriters(queue, true), 1, 1, 0, name + ", trusted ring order, writers ordered by a partial flush" + at);
    ExpectTrusted(TrustAfterOrderedJoin(queue), 2, 1, 0, name + ", trusted ring order, ordered member earlier in the run" + at);
}

void DefaultRound(int round) {
    const auto at = ", round " + std::to_string(round + 1);
    ExpectCounts(DeclaredBuilds(ComputeQueue, true), 0, 0, "switch off, compute queue, dispatches ordered by partial flushes" + at);
    ExpectCounts(DeclaredBuilds(ComputeQueue, false), Builds - 1, 0, "switch off, compute queue, unordered dispatches" + at);
    ExpectCounts(ReadAfterWrite(ComputeQueue, true), 0, 0, "switch off, compute queue, read after write" + at);
    ExpectCounts(DeclaredBuilds(GraphicsQueue, false), 0, 0, "switch off, graphics queue, unordered dispatches" + at);
    ExpectCounts(ReadAfterWrite(GraphicsQueue, false), 0, 0, "switch off, graphics queue, disjoint read" + at);
}

}

void CountedRound(bool profiled) {
    const auto before = Recorder::PipelineBarrierCalls();
    static_cast<void>(DeclaredBuilds(ComputeQueue, true));
    static_cast<void>(ReadAfterWrite(GraphicsQueue, true));
    const auto calls = Recorder::PipelineBarrierCalls() - before;
    if (profiled) check(calls != 0, "under APS5_PROFILE_DRAW the device's vkCmdPipelineBarrier calls were not counted");
    else check(calls == 0, std::to_string(calls) + " vkCmdPipelineBarrier calls were counted without APS5_PROFILE_DRAW");
}

int main(int argc, char** argv) {
    const bool counted = argc > 1 && std::strcmp(argv[1], "--counted") == 0;
    const bool trust = argc > 1 && std::strcmp(argv[1], "--trust") == 0;
    try {
        {
            const auto probe = OpenVulkanTestDevice();
            if (!probe) return VulkanTestSkipped;
        }
        constexpr VkPipelineStageFlags wide = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_HOST_BIT;
        check((Recorder::ExactHazardBarrier.srcStage & wide) == 0 && (Recorder::ExactHazardBarrier.dstStage & wide) == 0, "the hazard barrier waits for or blocks stages beyond compute and transfer");
        check((Recorder::ExactHazardBarrier.srcAccess & (VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT)) == 0 && (Recorder::ExactHazardBarrier.dstAccess & (VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_READ_BIT)) == 0, "the hazard barrier names memory or host accesses");
        for (const auto* code : StoreCodes) Register(code, sizeof(StoreOne));
        Register(CopyCode.data(), sizeof(CopyCode));
        for (auto& target : Targets) target = NewBlock();
        Copied = NewBlock();

        if (counted) {
            CountedRound(std::getenv("APS5_PROFILE_DRAW") != nullptr);
            LibcRunShutdown_nid_postfix();
            std::puts("exact barriers: vkCmdPipelineBarrier calls counted");
            return 0;
        }
        if (trust) {
            check(Recorder::TrustRingOrder(), "--trust needs APS5_TRUST_RING_ORDER");
            Assign(RuntimeSwitch::ExactBarriers, true);
            for (int round = 0; round < 2; ++round) {
                TrustRound(ComputeQueue, round);
                TrustRound(GraphicsQueue, round);
            }
            Assign(RuntimeSwitch::ExactBarriers, false);
            ExpectTrusted(DeclaredBuilds(GraphicsQueue, false), Builds - 1, 0, 0, "trusted ring order without exact barriers, graphics queue, unordered dispatches");
            ExpectTrusted(UnorderedWriters(GraphicsQueue, false), 1, 0, 1, "trusted ring order without exact barriers, graphics queue, unordered writers of one buffer");
            LibcRunShutdown_nid_postfix();
            std::puts("exact barriers: dispatches the ring left unordered joined runs over guest overlaps, ordered ones kept their barriers");
            return 0;
        }
        for (int round = 0; round < 2; ++round) {
            Assign(RuntimeSwitch::ExactBarriers, false);
            DefaultRound(round);
            Assign(RuntimeSwitch::ExactBarriers, true);
            ExactRound(ComputeQueue, round);
            ExactRound(GraphicsQueue, round);
        }
        Assign(RuntimeSwitch::ExactBarriers, false);
        std::puts("exact barriers: independent dispatches joined runs without barriers, dependent ones got one compute-to-compute barrier each, results kept");

        LibcRunShutdown_nid_postfix();
        std::puts("exact barriers tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        try { Assign(RuntimeSwitch::ExactBarriers, false); } catch (...) {}
        try { LibcRunShutdown_nid_postfix(); } catch (...) {}
        return 1;
    }
}
