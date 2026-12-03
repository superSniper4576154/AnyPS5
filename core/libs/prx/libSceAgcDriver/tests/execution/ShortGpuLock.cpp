#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Dispatch/DispatchTiming.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/RuntimeSwitches.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ShaderResources.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "VulkanTestDevice.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

using AgcDriver::Graphics::RuntimeSwitch;
using AgcDriver::Graphics::RuntimeSwitches::Assign;
using AgcDriver::Graphics::SplitCommitCounts;
using AgcDriver::DriverDetail::ShortLockHeldCounts;

void Require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

alignas(256) constexpr std::array<std::uint32_t, 7> AddressWriterCode{0x7e000202u, 0x7e020203u, 0x7e040204u, 0x7e060280u, 0xdc7c8000u, 0x00000003u, 0xbf810000u};

class GuestBlock {
public:
    GuestBlock() {
#ifdef _WIN32
        data = static_cast<std::uint32_t*>(VirtualAlloc(nullptr, Bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
        data = static_cast<std::uint32_t*>(std::aligned_alloc(Bytes, Bytes));
#endif
        Require(data != nullptr, "cannot allocate a guest block");
        std::fill_n(data, Bytes / 4, 0);
        GuestAllocations::Mutation().Add(data, Bytes, true, true, true);
    }
    ~GuestBlock() {
        GuestAllocations::Mutation().Remove(data);
#ifdef _WIN32
        VirtualFree(data, 0, MEM_RELEASE);
#else
        std::free(data);
#endif
    }
    GuestBlock(const GuestBlock&) = delete;
    GuestBlock& operator=(const GuestBlock&) = delete;
    std::uint32_t* Data() const { return data; }

private:
    static constexpr std::size_t Bytes = 65536;
    std::uint32_t* data = nullptr;
};

std::vector<std::uint32_t> Commands(std::uint32_t* target, std::array<std::uint32_t, 3> values) {
    std::vector<std::uint32_t> words;
    const auto registers = [&](std::uint32_t first, std::span<const std::uint32_t> list) {
        words.push_back(0xc0007600u | (static_cast<std::uint32_t>(list.size()) << 16u));
        words.push_back(first);
        words.insert(words.end(), list.begin(), list.end());
    };
    const std::array<std::uint32_t, 3> shape{1, 1, 1};
    registers(0x207, shape);
    const auto code = reinterpret_cast<std::uintptr_t>(AddressWriterCode.data());
    const std::array<std::uint32_t, 2> program{static_cast<std::uint32_t>(code >> 8u), static_cast<std::uint32_t>(code >> 40u)};
    registers(0x20c, program);
    const auto address = reinterpret_cast<std::uintptr_t>(target);
    const std::array<std::uint32_t, 5> data{static_cast<std::uint32_t>(address), static_cast<std::uint32_t>(address >> 32u), values[0], values[1], values[2]};
    const std::array<std::uint32_t, 1> resource{static_cast<std::uint32_t>(data.size()) << 1u};
    registers(0x213, resource);
    registers(0x240, data);
    words.insert(words.end(), {0xc0031500u, 1, 1, 1, 0x41u});
    return words;
}

void Submit(std::vector<std::uint32_t>& words) {
    Packet packet{words.data(), static_cast<std::uint32_t>(words.size()), 0, {}};
    AgcDriver::Submit(&packet, 0);
}

void Expect(std::uint32_t* target, std::array<std::uint32_t, 3> values, const char* what) {
    AgcDriver::GuestMemory::FlushGpuWrites(reinterpret_cast<std::uintptr_t>(target), 3 * sizeof(std::uint32_t));
    Require(target[0] == values[0] && target[1] == values[1] && target[2] == values[2], std::string(what) + ": the address-based store wrote " + std::to_string(target[0]) + ", " + std::to_string(target[1]) + ", " + std::to_string(target[2]));
}

void Run(std::uint32_t* target, std::array<std::uint32_t, 3> values, const char* what) {
    auto words = Commands(target, values);
    Submit(words);
    AgcDriverWaitIdle_nid_postfix();
    Expect(target, values, what);
}

void SwitchOff(std::uint32_t* target) {
    Assign(RuntimeSwitch::ShortGpuLock, false);
    const auto splits = SplitCommitCounts();
    const auto held = ShortLockHeldCounts();
    for (std::uint32_t round = 0; round < 3; ++round) Run(target + round * 4, {round + 1, round + 2, round + 3}, "switch off");
    const auto after = SplitCommitCounts();
    const auto heldAfter = ShortLockHeldCounts();
    if (std::getenv("APS5_SPLIT_BUFFER_COMMIT") == nullptr) Require(after.prepared == splits.prepared && after.committed == splits.committed, "with APS5_SHORT_GPU_LOCK unset an address-based build was prepared outside the GPU mutex");
    Require(heldAfter.holds == held.holds, "with APS5_SHORT_GPU_LOCK unset the [lock-held] counters moved");
    std::cout << "switch off: results equal, no build prepared outside the GPU mutex\n";
}

void SwitchOn(std::uint32_t* target) {
    Assign(RuntimeSwitch::ShortGpuLock, true);
    const auto held = ShortLockHeldCounts();
    Run(target, {11, 12, 13}, "switch on, first build");
    const auto before = SplitCommitCounts();
    for (std::uint32_t round = 0; round < 3; ++round) Run(target + 4 + round * 4, {20 + round, 30 + round, 40 + round}, "switch on, cached address space");
    const auto committed = SplitCommitCounts();
    Require(committed.committed > before.committed, "with APS5_SHORT_GPU_LOCK no address-based build was committed after a stage A outside the GPU mutex (prepared " + std::to_string(committed.prepared - before.prepared) + ", refused " + std::to_string(committed.refusedAtCommit - before.refusedAtCommit) + ")");
    const auto heldAfter = ShortLockHeldCounts();
    if (std::getenv("APS5_PROFILE_DRAW") != nullptr) {
        Require(heldAfter.holds > held.holds, "with APS5_SHORT_GPU_LOCK and APS5_PROFILE_DRAW the dispatch holds were not counted");
        const auto heldMs = heldAfter.heldMs - held.heldMs;
        const auto parts = heldAfter.subPhaseMs - held.subPhaseMs;
        Require(parts <= heldMs * 1.01 + 0.05 && parts >= heldMs * 0.5, "the held sub-phases add up to " + std::to_string(parts) + " ms of " + std::to_string(heldMs) + " ms held");
    }
    std::cout << "switch on: results equal, " << committed.committed - before.committed << " builds committed after an unlocked stage A\n";
}

void PreparedWhileLocked(std::uint32_t* target) {
    Assign(RuntimeSwitch::ShortGpuLock, true);
    Run(target, {50, 51, 52}, "warm-up");
    Run(target + 4, {53, 54, 55}, "warm-up");
    const auto before = SplitCommitCounts();
    std::uint32_t* changing = target + 8;
    auto words = Commands(changing, {60, 61, 62});
    {
        std::unique_lock gpuLock(AgcDriver::GuestMemory::GpuMutex());
        Submit(words);
        const auto start = std::chrono::steady_clock::now();
        while (SplitCommitCounts().prepared == before.prepared) {
            Require(std::chrono::steady_clock::now() - start < std::chrono::seconds(60), "with APS5_SHORT_GPU_LOCK the address-based build did not run its stage A while another thread held the GPU mutex");
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        Require(changing[0] == 0, "the dispatch stored while another thread held the GPU mutex");
        GuestBlock unrelated;
        unrelated.Data()[0] = 1;
        gpuLock.unlock();
        AgcDriverWaitIdle_nid_postfix();
    }
    Expect(changing, {60, 61, 62}, "registry changed between the unlocked stage A and the commit");
    const auto after = SplitCommitCounts();
    Require(after.refusedAtCommit > before.refusedAtCommit, "the build prepared before a registry change was committed instead of being built again under the GPU mutex");
    Run(target + 12, {70, 71, 72}, "after the fallback");
    std::cout << "registry change between stage A and commit: rebuilt under the GPU mutex, result equal\n";
}

}

int main() {
    try {
        {
            const auto device = OpenVulkanTestDevice();
            if (!device) return VulkanTestSkipped;
        }
        GuestBlock block;
        SwitchOff(block.Data());
        SwitchOn(block.Data() + 64);
        PreparedWhileLocked(block.Data() + 128);
        AgcDriverShutdown_nid_postfix();
        std::cout << "short GPU lock tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        try {
            AgcDriverShutdown_nid_postfix();
        } catch (...) {
        }
        return 1;
    }
}
