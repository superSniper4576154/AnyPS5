#include "VulkanTestDevice.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Synchronization/GpuLabelSync.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Submit/include/Acb.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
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
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace Sync = AgcDriver::DriverDetail::GpuLabelSync;

void Require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

alignas(256) std::array<std::uint32_t, 15> SpinCode{0xf4080200u, 0xfa000000u, 0xbe840381u, 0x9304ff04u, 0x0019660du, 0x8004ff04u, 0x3c6ef35fu, 0x80828102u, 0xbf078002u, 0xbf85fff9u, 0xbf8cc07fu, 0x7e000204u, 0xe0700000u, 0x80020000u, 0xbf810000u};

constexpr std::uint32_t SpinIterations = 1u << 20u;
constexpr std::uint32_t ProducerIterations = 1u << 23u;
constexpr std::uint32_t SlowProducerIterations = 1u << 27u;
constexpr std::size_t BlockBytes = 65536;
constexpr std::chrono::seconds Deadline{20};

struct Slot {
    alignas(256) std::array<std::uint32_t, 4> spinOutput{};
    alignas(256) std::array<std::uint32_t, 4> spinDescriptor{};
    alignas(256) std::array<std::uint32_t, 4> consumerOutput{};
    alignas(256) std::array<std::uint32_t, 4> consumerDescriptor{};
    alignas(256) volatile std::uint32_t label = 0;
    alignas(256) volatile std::uint32_t consumerDone = 0;
    alignas(256) volatile std::uint32_t producerDone = 0;
    alignas(256) volatile std::uint32_t cpuFlag = 0;
    alignas(4096) std::array<std::uint32_t, 1024> fill{};
};

class GuestBlock {
public:
    GuestBlock() {
#ifdef _WIN32
        block = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, BlockBytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
        block = static_cast<std::uint8_t*>(std::aligned_alloc(BlockBytes, BlockBytes));
#endif
        Require(block != nullptr, "GPU label sync: cannot allocate the guest block");
        std::memset(block, 0, BlockBytes);
        GuestAllocations::Mutation().Add(block, BlockBytes, true, true, true);
    }

    ~GuestBlock() {
        GuestAllocations::Mutation().Remove(block);
#ifdef _WIN32
        VirtualFree(block, 0, MEM_RELEASE);
#else
        std::free(block);
#endif
    }

    GuestBlock(const GuestBlock&) = delete;
    GuestBlock& operator=(const GuestBlock&) = delete;

    Slot& Data() { return *reinterpret_cast<Slot*>(block); }

private:
    std::uint8_t* block = nullptr;
};

std::uint32_t Low(const volatile void* pointer) {
    return static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(pointer));
}

std::uint32_t High(const volatile void* pointer) {
    return static_cast<std::uint32_t>(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(pointer)) >> 32u);
}

std::uint32_t SpinResult(std::uint32_t iterations) {
    std::uint32_t value = 1;
    for (std::uint32_t index = 0; index < iterations; ++index) value = value * 1664525u + 1013904223u;
    return value;
}

void SetShaderRegister(std::vector<std::uint32_t>& words, std::uint32_t offset, std::uint32_t value) {
    words.insert(words.end(), {0xc0017600u, offset, value});
}

void Dispatch(std::vector<std::uint32_t>& words, const void* code, std::initializer_list<std::uint32_t> userData) {
    const auto address = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(code));
    SetShaderRegister(words, 0x20c, static_cast<std::uint32_t>(address >> 8u));
    SetShaderRegister(words, 0x20d, static_cast<std::uint32_t>(address >> 40u) & 0xffu);
    for (const std::uint32_t offset : {0x207u, 0x208u, 0x209u}) SetShaderRegister(words, offset, 1);
    SetShaderRegister(words, 0x212, 0);
    SetShaderRegister(words, 0x213, static_cast<std::uint32_t>(userData.size()) << 1u);
    std::uint32_t offset = 0x240;
    for (const auto value : userData) SetShaderRegister(words, offset++, value);
    words.insert(words.end(), {0xc0031500u, 1, 1, 1, 0x8041u});
}

void ReleaseLabel(std::vector<std::uint32_t>& words, volatile std::uint32_t* target, std::uint32_t value) {
    words.insert(words.end(), {0xc0064900u, 0x514u, (1u << 29u) | (2u << 24u), Low(target), High(target), value, 0u, 0u});
}

void WriteData(std::vector<std::uint32_t>& words, volatile std::uint32_t* target, std::uint32_t value) {
    words.insert(words.end(), {0xc0033700u, 0x00100200u, Low(target), High(target), value});
}

void Wait(std::vector<std::uint32_t>& words, volatile std::uint32_t* target, std::uint32_t function, std::uint32_t value) {
    words.insert(words.end(), {0xc0053c00u, 0x10u | function, Low(target), High(target), value, 0xffffffffu, 0x19u});
}

void Submit(std::uint32_t queue, std::vector<std::uint32_t>& words, const char* what) {
    Packet packet{words.data(), static_cast<std::uint32_t>(words.size()), 0, {}};
    Require(sceAgcDriverSubmitAcb(queue, &packet) == 0, std::string(what) + " submit failed");
}

void AwaitWord(volatile std::uint32_t& word, std::uint32_t value, const std::string& what) {
    const auto start = std::chrono::steady_clock::now();
    while (word != value) {
        Require(std::chrono::steady_clock::now() - start < Deadline, what + " never happened: the queues deadlocked or the label was lost");
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}

void Reset(Slot& slot) {
    slot.spinOutput = {};
    slot.spinDescriptor = {Low(slot.spinOutput.data()), High(slot.spinOutput.data()) & 0xffffu, sizeof(slot.spinOutput), 0x31016facu};
    slot.consumerOutput = {};
    slot.consumerDescriptor = {Low(slot.consumerOutput.data()), High(slot.consumerOutput.data()) & 0xffffu, sizeof(slot.consumerOutput), 0x31016facu};
    slot.label = 0;
    slot.consumerDone = 0;
    slot.producerDone = 0;
    slot.cpuFlag = 0;
}

std::vector<std::uint32_t> ProducerWords(Slot& slot, std::uint32_t value, std::uint32_t iterations = ProducerIterations) {
    std::vector<std::uint32_t> words;
    Dispatch(words, SpinCode.data(), {Low(slot.spinDescriptor.data()), High(slot.spinDescriptor.data()), iterations});
    ReleaseLabel(words, &slot.label, value);
    WriteData(words, &slot.producerDone, value);
    return words;
}

std::vector<std::uint32_t> ConsumerWords(Slot& slot, std::uint32_t function, std::uint32_t reference, std::uint32_t value) {
    std::vector<std::uint32_t> words;
    Wait(words, &slot.label, function, reference);
    Dispatch(words, SpinCode.data(), {Low(slot.consumerDescriptor.data()), High(slot.consumerDescriptor.data()), SpinIterations});
    WriteData(words, &slot.consumerDone, value);
    return words;
}

void CheckOrdered(Slot& slot, std::uint32_t value, std::uint32_t expected, const std::string& what, std::uint32_t producerIterations = ProducerIterations) {
    const std::uint32_t label = slot.label;
    const std::uint32_t output = slot.spinOutput[0];
    Require(label == value, what + ": the consumer finished before the producer's label landed (label " + std::to_string(label) + ", expected " + std::to_string(value) + ")");
    Require(output == SpinResult(producerIterations), what + ": the consumer finished before the producer's dispatch result landed");
    Require(slot.consumerOutput[0] == expected, what + ": the consumer's own dispatch result did not land before its completion label");
}

std::uint64_t GpuSideTotal(const Sync::Counters& counters) {
    return counters.taken[static_cast<std::size_t>(Sync::Taken::InQueue)] + counters.taken[static_cast<std::size_t>(Sync::Taken::Timeline)] + counters.parkedWaits;
}

std::uint64_t Fallbacks(const Sync::Counters& counters, Sync::Fallback reason) {
    return counters.fallbacks[static_cast<std::size_t>(reason)];
}

void ConsumerFirst(Slot& slot, std::uint32_t round, std::uint32_t expected) {
    Reset(slot);
    const std::uint32_t value = 0x100u + round;
    auto consumer = ConsumerWords(slot, 3, value, value);
    Submit(0x21, consumer, "consumer");
    std::this_thread::sleep_for(std::chrono::milliseconds(5 + round % 4 * 5));
    Require(slot.consumerDone == 0, "the consumer passed its wait before any producer existed");
    auto producer = ProducerWords(slot, value);
    Submit(0x20, producer, "producer");
    AwaitWord(slot.consumerDone, value, "the consumer submitted before its producer finishing");
    CheckOrdered(slot, value, expected, "consumer submitted first, round " + std::to_string(round));
    AwaitWord(slot.producerDone, value, "the producer finishing");
    AgcDriverWaitIdle_nid_postfix();
}

void ProducerFirst(Slot& slot, std::uint32_t round, std::uint32_t expected) {
    Reset(slot);
    const std::uint32_t value = 0x200u + round;
    auto producer = ProducerWords(slot, value);
    auto consumer = ConsumerWords(slot, 5, value, value);
    Submit(0x20, producer, "producer");
    Submit(0x21, consumer, "consumer");
    AwaitWord(slot.consumerDone, value, "the consumer submitted after its producer finishing");
    CheckOrdered(slot, value, expected, "producer submitted first, round " + std::to_string(round));
    AgcDriverWaitIdle_nid_postfix();
}

void SlowProducer(Slot& slot, std::uint32_t expected) {
    Reset(slot);
    const std::uint32_t value = 0x400u;
    auto producer = ProducerWords(slot, value, SlowProducerIterations);
    auto consumer = ConsumerWords(slot, 3, value, value);
    const auto start = std::chrono::steady_clock::now();
    Submit(0x20, producer, "slow producer");
    Submit(0x21, consumer, "slow producer's consumer");
    AwaitWord(slot.consumerDone, value, "the consumer of a slow producer finishing");
    std::cout << "slow producer: consumer done after " << std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count() << " ms\n";
    CheckOrdered(slot, value, expected, "slow producer", SlowProducerIterations);
    AgcDriverWaitIdle_nid_postfix();
}

void NonMonotonicCompare(Slot& slot, std::uint32_t expected) {
    Reset(slot);
    const std::uint32_t value = 0x300u;
    auto consumer = ConsumerWords(slot, 4, 0, value);
    Submit(0x21, consumer, "not-equal consumer");
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    Require(slot.consumerDone == 0, "the not-equal consumer passed its wait before the label changed");
    auto producer = ProducerWords(slot, value);
    Submit(0x20, producer, "not-equal producer");
    AwaitWord(slot.consumerDone, value, "the not-equal consumer finishing");
    CheckOrdered(slot, value, expected, "not-equal compare");
    AgcDriverWaitIdle_nid_postfix();
}

void PendingWriteSerials(AgcDriver::VulkanDevice& device, Slot& slot) {
    if (!device.CanWaitUnlocked()) {
        std::cout << "pending write serials not tested: the recorder has no timeline semaphore\n";
        return;
    }
    const std::array<std::uint32_t, 4> pattern{0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u};
    const auto address = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(slot.fill.data()));
    const auto unwritten = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(&slot.cpuFlag));
    std::uint64_t serial = 0;
    {
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        if (!device.FillBuffer(address, sizeof(slot.fill), pattern)) {
            std::cout << "pending write serials not tested: the device does not import guest memory\n";
            return;
        }
        Require(device.PendingWriteSerial(address + 64, 4, false) == 0, "a write of the open batch got a timeline serial without its batch being submitted");
        serial = device.PendingWriteSerial(address + 64, 4, true);
        Require(serial != 0, "a write of the open batch got no timeline serial once its batch was submitted");
        Require(device.PendingWriteSerial(unwritten, 4, true) == 0, "memory no recorded work writes got a timeline serial");
    }
    Require(device.WaitRecordedFor(serial, 10'000'000'000ull), "the timeline never reached the serial of a recorded write");
    {
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        Require(device.PendingWriteSerial(address + 64, 4, true) == 0, "a write whose batch the GPU finished still reported a timeline serial");
    }
    Require(slot.fill[16] == pattern[0] && slot.fill[17] == pattern[1], "the recorded fill did not land when the timeline reached its serial");
    device.WaitIdle();
    std::cout << "pending write serials follow the recorder timeline\n";
}

void CpuWrittenLabel(Slot& slot) {
    Reset(slot);
    std::vector<std::uint32_t> words;
    Wait(words, &slot.cpuFlag, 3, 7);
    WriteData(words, &slot.consumerDone, 7);
    Submit(0x21, words, "CPU flag consumer");
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    Require(slot.consumerDone == 0, "the CPU flag consumer passed its wait before the flag was written");
    slot.cpuFlag = 7;
    AwaitWord(slot.consumerDone, 7, "the CPU flag consumer finishing");
    AgcDriverWaitIdle_nid_postfix();
}

}

int main() {
    try {
        GuestBlock block;
        auto& slot = block.Data();
        auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        PendingWriteSerials(*device, slot);
        device.reset();
        const auto expected = SpinResult(SpinIterations);
        const bool enabled = Sync::Enabled();
        std::cout << "APS5_GPU_LABEL_SYNC " << (enabled ? "on" : "off") << "\n";

        const auto beforeOrdered = Sync::Snapshot();
        for (std::uint32_t round = 0; round < 8; ++round) ConsumerFirst(slot, round, expected);
        for (std::uint32_t round = 0; round < 4; ++round) ProducerFirst(slot, round, expected);
        SlowProducer(slot, expected);
        const auto afterOrdered = Sync::Snapshot();
        std::cout << "cross-queue ordering: " << GpuSideTotal(afterOrdered) - GpuSideTotal(beforeOrdered) << " GPU-side waits (in-queue " << afterOrdered.taken[0] - beforeOrdered.taken[0] << ", timeline " << afterOrdered.taken[1] - beforeOrdered.taken[1] << ", parked " << afterOrdered.parkedWaits - beforeOrdered.parkedWaits << "), "
                  << Fallbacks(afterOrdered, Sync::Fallback::NoProducer) - Fallbacks(beforeOrdered, Sync::Fallback::NoProducer) << " fell back with no producer\n";

        NonMonotonicCompare(slot, expected);
        const auto afterCompare = Sync::Snapshot();
        CpuWrittenLabel(slot);
        const auto afterCpu = Sync::Snapshot();

        if (enabled) {
            Require(GpuSideTotal(afterOrdered) > GpuSideTotal(beforeOrdered), "no cross-queue wait was ordered on the GPU side");
            Require(Fallbacks(afterCompare, Sync::Fallback::Compare) > Fallbacks(afterOrdered, Sync::Fallback::Compare), "a not-equal wait did not fall back to the CPU path");
            Require(GpuSideTotal(afterCompare) == GpuSideTotal(afterOrdered), "a not-equal wait was counted on the GPU side");
            Require(Fallbacks(afterCpu, Sync::Fallback::NoProducer) > Fallbacks(afterCompare, Sync::Fallback::NoProducer), "a wait on a CPU-written flag did not fall back to the CPU path");
            Require(afterCpu.parkedWaits == afterCompare.parkedWaits, "a wait on a CPU-written flag parked behind a producer that does not exist");
        } else {
            Require(GpuSideTotal(afterCpu) == 0, "GPU-side waits were counted with APS5_GPU_LABEL_SYNC off");
        }
        std::cout << "GPU label sync test passed\n";
        AgcDriverShutdown_nid_postfix();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        try {
            AgcDriverShutdown_nid_postfix();
        } catch (const std::exception& shutdownError) {
            std::cerr << shutdownError.what() << '\n';
        }
        return 1;
    }
}
