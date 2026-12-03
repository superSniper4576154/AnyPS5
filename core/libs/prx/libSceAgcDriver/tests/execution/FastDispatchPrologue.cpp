#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Dispatch/DispatchTiming.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Draw/DrawPipeline.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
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
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using AgcDriver::DriverDetail::DeferredDrainCounts;
using AgcDriver::DriverDetail::DeferredDrainTotals;
using AgcDriver::DriverDetail::DrawPipeline;

constexpr std::uint32_t Lanes = 32;
constexpr std::uint32_t BufferBytes = Lanes * 4u;
constexpr std::uint32_t DispatchOpcode = 0x15;
constexpr std::size_t BlockBytes = 65536;

alignas(256) constexpr std::array<std::uint32_t, 8> Code{0x34020082u, 0xe0301000u, 0x80000201u, 0xbf8c3f70u, 0x4a060481u, 0xe0701000u, 0x80010301u, 0xbf810000u};

alignas(256) constexpr std::array<std::uint32_t, 11> TableCode{0xf4080200u, 0xfa000000u, 0xbf8cc07fu, 0x34020082u, 0xe0301000u, 0x80020201u, 0xbf8c3f70u, 0x4a060481u, 0xe0701000u, 0x80010301u, 0xbf810000u};

void check(bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error("fast dispatch prologue: " + what);
}

std::uint32_t* NewBlock() {
#ifdef _WIN32
    auto* block = static_cast<std::uint32_t*>(VirtualAlloc(nullptr, BlockBytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
    auto* block = static_cast<std::uint32_t*>(std::aligned_alloc(BlockBytes, BlockBytes));
#endif
    check(block != nullptr, "cannot allocate a guest block");
    std::memset(block, 0, BlockBytes);
    GuestAllocations::Mutation().Add(block, BlockBytes, true, true, false);
    return block;
}

template <typename Ready>
void WaitUntil(Ready ready, const std::string& what) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!ready()) {
        if (std::chrono::steady_clock::now() >= deadline) throw std::runtime_error("fast dispatch prologue: timed out waiting for " + what);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

std::array<std::uint32_t, 7> FillPacket(std::uint32_t value, const void* destination, std::uint32_t bytes) {
    const auto address = reinterpret_cast<std::uintptr_t>(destination);
    return {0xc0055000u, 2u << 29u, value, 0u, static_cast<std::uint32_t>(address), static_cast<std::uint32_t>(address >> 32u), bytes};
}

std::vector<std::uint32_t> Words(const std::array<std::uint32_t, 7>& packet) {
    return {packet.begin(), packet.end()};
}

std::array<std::uint32_t, 4> BufferDescriptor(const void* data, std::uint32_t bytes) {
    const auto address = reinterpret_cast<std::uintptr_t>(data);
    return {static_cast<std::uint32_t>(address), static_cast<std::uint32_t>((address >> 32u) & 0xffffu), bytes, 0x31016facu};
}

std::vector<std::uint32_t> InputDispatch(const void* input, const void* output) {
    const auto codeAddress = reinterpret_cast<std::uintptr_t>(Code.data());
    const auto in = BufferDescriptor(input, BufferBytes);
    const auto out = BufferDescriptor(output, BufferBytes);
    return {
        0xc0027600u, 0x20cu, static_cast<std::uint32_t>(codeAddress >> 8u), static_cast<std::uint32_t>(codeAddress >> 40u),
        0xc0037600u, 0x207u, Lanes, 1u, 1u,
        0xc0017600u, 0x213u, 8u << 1u,
        0xc0087600u, 0x240u, in[0], in[1], in[2], in[3], out[0], out[1], out[2], out[3],
        0xc0031500u, 1u, 1u, 1u, 0x8041u,
    };
}

std::vector<std::uint32_t> TableDispatch(const void* table, const void* output) {
    const auto codeAddress = reinterpret_cast<std::uintptr_t>(TableCode.data());
    const auto tableAddress = reinterpret_cast<std::uintptr_t>(table);
    const auto out = BufferDescriptor(output, BufferBytes);
    return {
        0xc0027600u, 0x20cu, static_cast<std::uint32_t>(codeAddress >> 8u), static_cast<std::uint32_t>(codeAddress >> 40u),
        0xc0037600u, 0x207u, Lanes, 1u, 1u,
        0xc0017600u, 0x213u, 8u << 1u,
        0xc0087600u, 0x240u, static_cast<std::uint32_t>(tableAddress), static_cast<std::uint32_t>(tableAddress >> 32u), 0u, 0u, out[0], out[1], out[2], out[3],
        0xc0031500u, 1u, 1u, 1u, 0x8041u,
    };
}

void Submit(std::vector<std::uint32_t> words) {
    Packet packet{words.data(), static_cast<std::uint32_t>(words.size()), 0, {}};
    check(sceAgcDriverSubmitDcb(&packet) == 0, "submission failed");
}

void Settle(std::vector<std::uint32_t> words) {
    Submit(std::move(words));
    AgcDriverWaitIdle_nid_postfix();
}

struct Outcome {
    DeferredDrainCounts counts{};
    std::uint64_t drains = 0;
    std::uint64_t captureDrains = 0;
};

Outcome RunBehindGate(const std::vector<std::uint32_t>& pending, const void* pendingTarget, const std::vector<std::uint32_t>& dispatch, const std::string& what) {
    WaitUntil([] { return DrawPipeline::QueuedItems() == 0; }, "the pipeline to empty before " + what);
    const auto released = std::make_shared<std::atomic<bool>>(false);
    struct Release {
        std::atomic<bool>& flag;
        ~Release() { flag.store(true, std::memory_order_release); }
    } release{*released};
    const auto before = DeferredDrainTotals();
    const auto drainsBefore = DrawPipeline::DrainRequestsByOpcode(DispatchOpcode);
    const auto captureDrainsBefore = DrawPipeline::DrainRequestsByReason(DrawPipeline::DrainReason::Capture);
    DrawPipeline::Queue0().Enqueue([released] {
        while (!released->load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }, {});
    if (!pending.empty()) {
        Submit(pending);
        const auto address = reinterpret_cast<std::uintptr_t>(pendingTarget);
        WaitUntil([address] { return DrawPipeline::Queue0().Overlaps(address, 4); }, "the pending fill to queue behind the gate in " + what);
    }
    Submit(dispatch);
    WaitUntil([&] { return DrawPipeline::DrainRequestsByOpcode(DispatchOpcode) > drainsBefore || DrawPipeline::DrainRequestsByReason(DrawPipeline::DrainReason::Capture) > captureDrainsBefore; }, "the dispatch to drain the held pipeline in " + what);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    released->store(true, std::memory_order_release);
    AgcDriverWaitIdle_nid_postfix();
    const auto after = DeferredDrainTotals();
    Outcome outcome;
    outcome.counts = {after.deferred - before.deferred, after.overlapRestarts - before.overlapRestarts, after.viewRestarts - before.viewRestarts, after.drained - before.drained, after.idle - before.idle};
    outcome.drains = DrawPipeline::DrainRequestsByOpcode(DispatchOpcode) - drainsBefore;
    outcome.captureDrains = DrawPipeline::DrainRequestsByReason(DrawPipeline::DrainReason::Capture) - captureDrainsBefore;
    return outcome;
}

std::string Describe(const Outcome& outcome) {
    return std::to_string(outcome.counts.deferred) + " deferred, " + std::to_string(outcome.counts.overlapRestarts) + " overlap restarts, " + std::to_string(outcome.counts.viewRestarts) + " view restarts, " + std::to_string(outcome.counts.drained) + " drained late, " + std::to_string(outcome.drains) + " dispatch drain requests, " + std::to_string(outcome.captureDrains) + " capture drain requests";
}

void CheckOutput(const std::uint32_t* output, std::uint32_t expected, const std::string& what) {
    AgcDriver::GuestMemory::FlushGpuWrites(reinterpret_cast<std::uintptr_t>(output), BufferBytes);
    for (std::uint32_t lane = 0; lane < Lanes; ++lane) {
        check(output[lane] == expected, what + ": lane " + std::to_string(lane) + " is " + std::to_string(output[lane]) + ", expected " + std::to_string(expected));
    }
}

}

int main() {
#ifdef _WIN32
    _putenv_s("APS5_PIPELINED_DRAWS", "1");
#else
    setenv("APS5_PIPELINED_DRAWS", "1", 1);
#endif
    try {
        {
            const auto probe = OpenVulkanTestDevice();
            if (!probe) return VulkanTestSkipped;
        }
        const bool fast = AgcDriver::DriverDetail::FastDispatchPrologue();

        Shader shader{};
        shader.file_header = 0x34333231;
        shader.version = 0x18;
        shader.header_size = sizeof(Shader);
        shader.shader_size = sizeof(Code);
        shader.code = Code.data();
        AgcDriverRegisterShader_nid_postfix(&shader);
        Shader tableShader{};
        tableShader.file_header = 0x34333231;
        tableShader.version = 0x18;
        tableShader.header_size = sizeof(Shader);
        tableShader.shader_size = sizeof(TableCode);
        tableShader.code = TableCode.data();
        AgcDriverRegisterShader_nid_postfix(&tableShader);

        auto* input = NewBlock();
        auto* other = NewBlock();
        auto* output = NewBlock();
        auto* table = NewBlock();
        auto* targetA = NewBlock();
        auto* targetB = NewBlock();

        const std::array<std::uint32_t, 3> clearValues{0x10203040u, 0x50607080u, 0x0badf00du};
        for (std::size_t round = 0; round < clearValues.size(); ++round) {
            const auto value = clearValues[round];
            Settle(Words(FillPacket(value, input, BufferBytes)));
            const auto fill = FillPacket(value ^ 0xffu, other, BufferBytes);
            const auto outcome = RunBehindGate(Words(fill), other, InputDispatch(input, output), "clear round " + std::to_string(round));
            CheckOutput(output, value + 1u, "clear round " + std::to_string(round));
            std::printf("fast dispatch prologue: clear round %zu: %s\n", round, Describe(outcome).c_str());
            check(outcome.drains >= 1, "clear round " + std::to_string(round) + ": the dispatch did not drain the pipeline before recording");
            if (fast) check(outcome.counts.deferred == 1 && outcome.counts.overlapRestarts == 0 && outcome.counts.drained == 1, "clear round " + std::to_string(round) + ": the dispatch did not defer its drain past the capture: " + Describe(outcome));
            else check(outcome.counts.deferred == 0, "clear round " + std::to_string(round) + ": the drain was deferred with APS5_FAST_DISPATCH_PROLOGUE off");
        }

        const std::array<std::uint32_t, 3> gpuReadValues{0x0a0b0c0du, 0x11223344u, 0x55667788u};
        for (std::size_t round = 0; round < gpuReadValues.size(); ++round) {
            const auto value = gpuReadValues[round];
            const auto fill = FillPacket(value, input, BufferBytes);
            const auto outcome = RunBehindGate(Words(fill), input, InputDispatch(input, output), "queued input round " + std::to_string(round));
            CheckOutput(output, value + 1u, "queued input round " + std::to_string(round) + " (the dispatch ran before the queued fill of its input)");
            std::printf("fast dispatch prologue: queued input round %zu: %s\n", round, Describe(outcome).c_str());
            if (fast) check(outcome.counts.deferred == 1 && outcome.counts.overlapRestarts == 0, "queued input round " + std::to_string(round) + ": " + Describe(outcome));
        }

        const auto descriptorA = BufferDescriptor(targetA, BufferBytes);
        std::memcpy(table, descriptorA.data(), sizeof(descriptorA));
        const std::array<std::uint32_t, 4> tableValues{0x6a6a0001u, 0x6b6b0002u, 0x6c6c0003u, 0x6d6d0004u};
        for (std::size_t round = 0; round < tableValues.size(); ++round) {
            auto* target = round % 2 == 0 ? targetB : targetA;
            const auto value = tableValues[round];
            Settle(Words(FillPacket(value, target, BufferBytes)));
            const auto tableFill = FillPacket(static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(target)), table, 4u);
            const auto outcome = RunBehindGate(Words(tableFill), table, TableDispatch(table, output), "queued table round " + std::to_string(round));
            CheckOutput(output, value + 1u, "queued table round " + std::to_string(round) + " (the dispatch captured its table before the queued fill of the table)");
            std::printf("fast dispatch prologue: queued table round %zu: %s\n", round, Describe(outcome).c_str());
            if (fast) check(outcome.counts.overlapRestarts + outcome.captureDrains >= 1, "queued table round " + std::to_string(round) + ": a capture over a queued write neither drained inside the capture nor restarted after the drain: " + Describe(outcome));
        }

        LibcRunShutdown_nid_postfix();
        std::puts("fast dispatch prologue tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        try { LibcRunShutdown_nid_postfix(); } catch (...) {}
        return 1;
    }
}
