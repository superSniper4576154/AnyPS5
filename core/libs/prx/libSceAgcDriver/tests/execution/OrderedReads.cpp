#include "BatchHold.hpp"
#include "VulkanTestDevice.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/ShaderMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Submit/include/Acb.hpp"
#include "prx/libSceAgcDriver/Submit/include/Dcb.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using AgcDriver::Graphics::Recorder;
using Mode = Recorder::OrderedReads;

void Require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

alignas(256) std::array<std::uint32_t, 7> AddressWriterCode{0x7e000202u, 0x7e020203u, 0x7e040204u, 0x7e060280u, 0xdc7c8000u, 0x00000003u, 0xbf810000u};
alignas(256) std::array<std::uint32_t, 7> CounterCode{0xf4080200u, 0xfa000000u, 0xbf8cc07fu, 0x7e000281u, 0xe0c80000u, 0x80020000u, 0xbf810000u};

constexpr std::uint32_t GroupCounts = 0x8041u;
constexpr std::uint32_t Reader = 0x20u;
constexpr std::uint32_t Writer = 0x28u;
constexpr std::size_t GuestBytes = 1u << 20u;

struct Slot {
    alignas(256) std::array<std::uint32_t, 4> before{};
    alignas(256) std::array<std::uint32_t, 4> after{};
    alignas(256) std::array<std::uint32_t, 4> descriptor{};
    alignas(256) std::uint32_t label = 0;
};

enum class Order { OtherQueue, OtherQueueBehindLabel, SameQueue, SameQueueBehindBarrier };

struct Scenario {
    const char* name;
    Order order;
    bool ordered;
};

constexpr std::array<Scenario, 4> Scenarios{{
    {"another queue's store without a wait", Order::OtherQueue, false},
    {"another queue's store behind its label", Order::OtherQueueBehindLabel, true},
    {"the queue's own store without a barrier", Order::SameQueue, true},
    {"the queue's own store behind a barrier", Order::SameQueueBehindBarrier, true},
}};

constexpr std::array<std::pair<const char*, Mode>, 3> Modes{{{"off", Mode::Off}, {"on", Mode::On}, {"verify", Mode::Verify}}};

std::uint32_t Low(const volatile void* pointer) {
    return static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(pointer));
}

std::uint32_t High(const volatile void* pointer) {
    return static_cast<std::uint32_t>(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(pointer)) >> 32u);
}

std::uint32_t Load(const std::uint32_t& value) {
    return reinterpret_cast<const volatile std::uint32_t&>(value);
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
    words.insert(words.end(), {0xc0031500u, 1, 1, 1, GroupCounts});
}

void Store(std::vector<std::uint32_t>& words, Slot& slot) {
    Dispatch(words, AddressWriterCode.data(), {Low(slot.descriptor.data()), High(slot.descriptor.data()), Low(slot.after.data()), High(slot.after.data()) & 0xffffu, sizeof(slot.after)});
}

void Count(std::vector<std::uint32_t>& words, Slot& slot) {
    Dispatch(words, CounterCode.data(), {Low(slot.descriptor.data()), High(slot.descriptor.data())});
}

void Submit(std::uint32_t queue, std::vector<std::uint32_t>& words) {
    Packet packet{words.data(), static_cast<std::uint32_t>(words.size()), 0, {}};
    Require(sceAgcDriverSubmitAcb(queue, &packet) == 0, "the compute submission failed");
}

Recorder& ActiveRecorder() {
    std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
    auto* recorder = Recorder::Active();
    Require(recorder != nullptr, "there is no active recorder");
    return *recorder;
}

void CheckOrdering(Recorder& recorder, std::uint64_t address) {
    std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
    constexpr std::size_t bytes = 64;
    const std::array range{std::pair{address, address + bytes}};
    const auto note = [&](std::uint32_t queue) {
        const Recorder::WriterScope writer(queue);
        recorder.NotePendingWrites(range);
    };
    const auto unordered = [&] { return Recorder::PendingWritesUnordered(address + 16, 4); };
    const auto point = [&](std::uint32_t queue) { Recorder::SetReadOrder({queue, Recorder::NotedWrites()}); };
    const auto finish = [&] { recorder.Sync(); };
    const auto previous = Recorder::ThreadReadOrder();

    Recorder::SetReadOrder({});
    note(Writer);
    Require(!unordered(), "a thread without a queue skipped a pending write");
    finish();

    point(Reader);
    note(Writer);
    Require(unordered(), "another queue's later write was not recognized");
    point(Reader);
    Require(!unordered(), "another queue's write was skipped behind an ordering point");
    note(Writer);
    Require(!unordered(), "a later write hid the earlier ordered one of the same range");
    finish();

    point(Reader);
    note(Recorder::UnknownWriter);
    Require(!unordered(), "a write without a known queue was skipped");
    finish();

    point(Reader);
    note(Reader);
    Require(!unordered(), "the queue's own write was skipped");
    finish();

    point(Reader);
    std::thread([&] {
        const Recorder::WriterScope writer(Reader);
        recorder.NotePendingWrites(range);
    }).join();
    Require(!unordered(), "the queue's write noted by another thread was skipped");
    finish();

    point(Reader);
    note(Writer);
    point(Reader);
    recorder.Submit();
    note(Writer);
    Require(!unordered(), "an ordered write of an earlier batch was skipped");
    recorder.Sync();
    note(Writer);
    Require(unordered(), "a finished batch's write still counted as ordered");
    finish();

    const auto noteRange = [&](std::uint32_t queue, std::uint64_t begin, std::uint64_t end) {
        const Recorder::WriterScope writer(queue);
        const std::array ranges{std::pair{begin, end}};
        recorder.NotePendingWrites(ranges);
    };
    constexpr std::uint64_t mebibyte = std::uint64_t{1} << 20u;
    point(Reader);
    noteRange(Reader, address + 64 - 2u * mebibyte, address + 64);
    Require(!unordered(), "the queue's own write over more than a mebibyte that starts far below the read was skipped");
    finish();

    point(Reader);
    noteRange(Reader, address + 20 - mebibyte, address + 20);
    Require(!unordered(), "the queue's own write of one mebibyte that ends inside the read was skipped");
    finish();

    point(Reader);
    noteRange(Reader, address + 16 - mebibyte, address + 16);
    noteRange(Writer, address - 2u * mebibyte, address + 2u * mebibyte);
    Require(unordered(), "another queue's later write over the read was not recognized next to the queue's own write that ends at the read");
    noteRange(Reader, address + 4096, address + 4096 + 2u * mebibyte);
    Require(unordered(), "the queue's own write above the read hid another queue's later write");
    noteRange(Reader, address + 19, address + 4096);
    Require(!unordered(), "the queue's own write that begins inside the read was skipped");
    finish();
    Recorder::SetReadOrder(previous);
}

bool Run(Slot& slot, const Scenario& scenario, const char* modeName, Mode mode) {
    const auto name = std::string(scenario.name) + " (" + modeName + ")";
    slot.descriptor = {Low(slot.before.data()), High(slot.before.data()) & 0xffffu, sizeof(slot.before), 0x31016facu};
    slot.before = {};
    slot.after = {};
    slot.label = 0;
    AgcDriverWaitIdle_nid_postfix();
    auto& recorder = ActiveRecorder();
    BatchHold hold(recorder.Device());
    std::uint64_t first = 0;
    {
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        Recorder::SetOrderedReadModeForTest(mode);
        static_cast<void>(recorder.Commands());
        hold.Arm(recorder);
        first = recorder.OpenSerial();
    }
    const bool sameQueue = scenario.order == Order::SameQueue || scenario.order == Order::SameQueueBehindBarrier;
    std::vector<std::uint32_t> writes;
    std::vector<std::uint32_t> reads;
    Store(writes, slot);
    if (scenario.order == Order::OtherQueueBehindLabel) {
        writes.insert(writes.end(), {0xc0033700u, 0x00100200u, Low(&slot.label), High(&slot.label), 1u});
        reads.insert(reads.end(), {0xc0053c00u, 0x13u, Low(&slot.label), High(&slot.label), 1u, 0xffffffffu, 0x19u});
    }
    if (scenario.order == Order::SameQueueBehindBarrier) writes.insert(writes.end(), {0xc0004600u, 0x407u});
    const auto syncsBefore = Recorder::HookSyncCount();
    const auto pollsBefore = Recorder::HeldPolls().avoided;
    const auto blocked = [&] { return Recorder::HookSyncCount() != syncsBefore || Recorder::HeldPolls().avoided != pollsBefore; };
    const auto rawBefore = AgcDriver::ShaderMemory::RawValues();
    if (sameQueue) {
        Count(writes, slot);
    } else {
        Submit(Writer, writes);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        bool submitted = false;
        while (!submitted && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
            std::unique_lock lock(AgcDriver::GuestMemory::GpuMutex(), std::try_to_lock);
            submitted = lock.owns_lock() && recorder.PendingWriteOverlaps(reinterpret_cast<std::uintptr_t>(slot.descriptor.data()), 4) && recorder.Submissions() >= first && !recorder.Recording();
        }
        if (!submitted) {
            Recorder::SetOrderedReadModeForTest(std::nullopt);
            Require(hold.Release() == VK_SUCCESS, name + ": the held batch could not be released");
            AgcDriverWaitIdle_nid_postfix();
            AgcDriver::GuestMemory::FlushGpuWrites(reinterpret_cast<std::uintptr_t>(&slot), sizeof(slot));
            return false;
        }
        Count(reads, slot);
    }
    bool waited = false;
    std::thread release([&] {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        bool recorded = false;
        while (!waited && !recorded && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            waited = blocked();
            std::unique_lock lock(AgcDriver::GuestMemory::GpuMutex(), std::try_to_lock);
            recorded = lock.owns_lock() && (sameQueue ? recorder.Submissions() >= first && !recorder.Recording() : recorder.Recording() || recorder.Submissions() > first);
        }
        waited = blocked();
        static_cast<void>(hold.Release());
    });
    try {
        Submit(Reader, sameQueue ? writes : reads);
        AgcDriverWaitIdle_nid_postfix();
    } catch (...) {
        release.join();
        throw;
    }
    release.join();
    Recorder::SetOrderedReadModeForTest(std::nullopt);
    AgcDriver::GuestMemory::FlushGpuWrites(reinterpret_cast<std::uintptr_t>(&slot), sizeof(slot));
    const auto before = Load(slot.before[0]), after = Load(slot.after[0]);
    std::cout << name << ": " << (waited ? "waited" : "did not wait") << ", counters " << before << " and " << after << '\n';
    Require(Load(slot.descriptor[0]) == Low(slot.after.data()), name + ": the store did not land");
    Require(before + after == 1, name + ": the counting dispatch did not run once");
    const bool skips = mode == Mode::On && !scenario.ordered;
    const auto raw = AgcDriver::ShaderMemory::RawValues();
    const bool verifies = mode == Mode::Verify && !scenario.ordered;
    const bool labelLanded = scenario.order == Order::OtherQueueBehindLabel && Recorder::PollsHeldOnly();
    Require(labelLanded || (raw.served != rawBefore.served) == (skips || verifies), name + ": " + std::to_string(raw.served - rawBefore.served) + " words were read without waiting");
    Require((raw.mismatches != rawBefore.mismatches) == verifies, name + ": the check found " + std::to_string(raw.mismatches - rawBefore.mismatches) + " words changed by the write");
    Require(waited == !skips, name + (skips ? ": the capture waited for an unordered write" : ": the capture did not wait for the pending write"));
    if (!skips) Require(after == 1, name + ": the dispatch read the descriptor from before the store it waited for");
    return true;
}

}

int main() {
    try {
        auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        device.reset();
#ifdef _WIN32
        auto* block = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, GuestBytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
        auto* block = static_cast<std::uint8_t*>(std::aligned_alloc(GuestBytes, GuestBytes));
#endif
        Require(block != nullptr, "cannot allocate guest memory");
        GuestAllocations::Mutation().Add(block, GuestBytes, true, true, true);
        auto* slots = new (block) Slot[Scenarios.size() * Modes.size() + 1];
        std::vector<std::uint32_t> warm;
        auto& first = slots[Scenarios.size() * Modes.size()];
        first.descriptor = {Low(first.before.data()), High(first.before.data()) & 0xffffu, sizeof(first.before), 0x31016facu};
        Count(warm, first);
        Submit(Reader, warm);
        AgcDriverWaitIdle_nid_postfix();
        Recorder::SetOrderedReadModeForTest(Mode::On);
        CheckOrdering(ActiveRecorder(), reinterpret_cast<std::uintptr_t>(block) + GuestBytes / 2);
        Recorder::SetOrderedReadModeForTest(std::nullopt);
        std::size_t index = 0;
        for (const auto& scenario : Scenarios) {
            for (const auto& [name, mode] : Modes) {
                auto& slot = slots[index++];
                int attempts = 0;
                while (!Run(slot, scenario, name, mode)) Require(++attempts < 5, std::string(scenario.name) + ": the writer's batch was never submitted behind the gate");
            }
        }
        std::cout << "ordered read tests passed\n";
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
