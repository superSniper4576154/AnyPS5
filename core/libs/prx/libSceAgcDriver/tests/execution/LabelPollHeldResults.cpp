#include "BatchHold.hpp"
#include "VulkanTestDevice.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Texture.hpp"
#include "prx/libSceAgcDriver/Submit/include/Acb.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using AgcDriver::GuestMemory::GpuMutex;
using AgcDriver::Graphics::Recorder;
using AgcDriver::Graphics::Require;
using AgcDriver::Graphics::StorageTexture;

constexpr std::uint32_t Width = 128;
constexpr std::uint32_t Height = 120;
constexpr std::uint32_t FormatRgba16Float = 71;
constexpr std::uint32_t Type2D = 9;
constexpr std::uint32_t Standard64KB = 0x09;
constexpr std::size_t SurfaceBytes = 0x20000;
constexpr std::size_t NotedBytes = std::size_t{64} << 20u;
constexpr std::uint32_t WaitQueue = 0x20;
constexpr std::uint64_t EnoughPolls = 20;

alignas(256) constexpr std::array<std::uint32_t, 11> WriteCode{0xd7460004u, 0x0401060eu, 0xd7460005u, 0x0405060fu, 0x7e100d04u, 0x7e120d05u, 0x7e140c0du, 0x7e1602f2u, 0xf0200f08u, 0x00000804u, 0xbf810000u};

class GuestBlock {
public:
    explicit GuestBlock(std::size_t bytes) : bytes(bytes) {
#ifdef _WIN32
        block = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
        block = static_cast<std::uint8_t*>(std::aligned_alloc(65536, bytes));
#endif
        Require(block != nullptr, "cannot allocate guest memory");
        GuestAllocations::Mutation().Add(block, bytes, true, true, true);
    }

    ~GuestBlock() {
        try {
            GuestAllocations::Mutation().Remove(block);
        } catch (const std::exception& error) {
            std::cerr << "guest block cleanup failed: " << error.what() << '\n';
        }
#ifdef _WIN32
        VirtualFree(block, 0, MEM_RELEASE);
#else
        std::free(block);
#endif
    }

    GuestBlock(const GuestBlock&) = delete;
    GuestBlock& operator=(const GuestBlock&) = delete;

    std::uint8_t* Data() const { return block; }
    std::uint64_t Address(std::size_t offset = 0) const { return reinterpret_cast<std::uint64_t>(block) + offset; }
    std::atomic_ref<std::uint32_t> Word(std::size_t offset) const { return std::atomic_ref<std::uint32_t>(*reinterpret_cast<std::uint32_t*>(block + offset)); }

private:
    std::size_t bytes = 0;
    std::uint8_t* block = nullptr;
};

void Dispatch(const GuestBlock& surface) {
    const auto address = surface.Address();
    std::vector<std::uint32_t> data{
        static_cast<std::uint32_t>(address >> 8u),
        static_cast<std::uint32_t>((address >> 40u) & 0xffu) | (FormatRgba16Float << 20u) | (((Width - 1u) & 3u) << 30u),
        ((Width - 1u) >> 2u) | ((Height - 1u) << 14u),
        0xfacu | (Standard64KB << 20u) | (Type2D << 28u),
    };
    data.resize(14, 0u);
    data[13] = 7u;
    std::vector<std::uint32_t> words;
    const auto registers = [&](std::uint32_t first, std::span<const std::uint32_t> values) {
        words.push_back(0xc0007600u | (static_cast<std::uint32_t>(values.size()) << 16u));
        words.push_back(first);
        words.insert(words.end(), values.begin(), values.end());
    };
    const std::array<std::uint32_t, 3> shape{8, 8, 1};
    registers(0x207, shape);
    const auto code = reinterpret_cast<std::uintptr_t>(WriteCode.data());
    const std::array<std::uint32_t, 2> program{static_cast<std::uint32_t>(code >> 8u), static_cast<std::uint32_t>(code >> 40u)};
    registers(0x20c, program);
    const std::array<std::uint32_t, 1> resource{(static_cast<std::uint32_t>(data.size()) << 1u) | (7u << 7u) | (1u << 11u)};
    registers(0x213, resource);
    registers(0x240, data);
    words.insert(words.end(), {0xc0031500u, Width / 8u, Height / 8u, 1u, 0x41u});
    Packet packet{words.data(), static_cast<std::uint32_t>(words.size()), 0, {}};
    AgcDriver::Submit(&packet, 0);
    AgcDriverWaitIdle_nid_postfix();
}

bool Reached(const std::function<bool()>& condition, std::chrono::milliseconds limit = std::chrono::seconds(5)) {
    const auto deadline = std::chrono::steady_clock::now() + limit;
    while (!condition()) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    return true;
}

bool PollsStop() {
    return Reached([] {
        const auto polls = Recorder::HeldPolls().polls;
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        return Recorder::HeldPolls().polls == polls;
    });
}

class LabelWait {
public:
    LabelWait(std::uint64_t label, std::uint32_t value) : done(65536) {
        const auto target = done.Address();
        words = {0xc0053c00u, 0x13u, static_cast<std::uint32_t>(label), static_cast<std::uint32_t>(label >> 32u), value, 0xffffffffu, 0x19u};
        words.insert(words.end(), {0xc0033700u, 0x00100200u, static_cast<std::uint32_t>(target), static_cast<std::uint32_t>(target >> 32u), 1u});
        Packet packet{words.data(), static_cast<std::uint32_t>(words.size()), 0, {}};
        Require(sceAgcDriverSubmitAcb(WaitQueue, &packet) == 0, "the waiting submission failed");
    }

    bool Done() const { return done.Word(0).load(std::memory_order_acquire) == 1; }

private:
    GuestBlock done;
    std::vector<std::uint32_t> words;
};

Recorder& ActiveRecorder() {
    std::lock_guard lock(GpuMutex());
    auto* recorder = Recorder::Active();
    Require(recorder != nullptr, "there is no active recorder");
    return *recorder;
}

void HeldImageIsPublished(const std::vector<std::uint32_t>& reference) {
    const auto at = static_cast<std::size_t>(std::find_if(reference.begin(), reference.end(), [](std::uint32_t word) { return word != 0; }) - reference.begin());
    Require(at < reference.size(), "the image wrote no texel");
    const auto offset = at * sizeof(std::uint32_t);
    {
        GuestBlock surface(SurfaceBytes);
        std::memset(surface.Data(), 0, SurfaceBytes);
        Dispatch(surface);
        Require(surface.Word(offset).load() == 0, "the image's results reached memory before anything read them");
        Require(StorageTexture::HeldOver(surface.Address(offset), 4), "an image with results pending over a label is not seen as held");
        const auto before = Recorder::HeldPolls();
        unsigned tries = 0;
        Recorder::PollHeldResults(surface.Address(offset), 4, tries);
        Require(Recorder::HeldPolls().held == before.held + 1, "a poll over an image's pending results did not flush them");
        Require(surface.Word(offset).load() == reference[at], "a poll over an image's pending results did not land them");
        Require(!StorageTexture::HeldOver(surface.Address(offset), 4), "a stored image is still seen as held");
    }
    GuestBlock surface(SurfaceBytes);
    std::memset(surface.Data(), 0, SurfaceBytes);
    Dispatch(surface);
    LabelWait wait(surface.Address(offset), reference[at]);
    Require(Reached([&] { return wait.Done(); }), "a wait for a label inside an image's pending results never ended");
    AgcDriverWaitIdle_nid_postfix();
}

void UnrelatedNotedRange(GuestBlock& noted) {
    constexpr std::size_t labelOffset = NotedBytes / 2;
    const auto label = noted.Address(labelOffset);
    noted.Word(labelOffset).store(0);
    auto& recorder = ActiveRecorder();
    BatchHold hold(recorder.Device());
    std::uint64_t serial = 0;
    const std::array range{std::pair{noted.Address(), noted.Address(NotedBytes)}};
    {
        std::lock_guard lock(GpuMutex());
        static_cast<void>(recorder.Commands());
        recorder.NotePendingWrites(range);
        hold.Arm(recorder);
        serial = recorder.OpenSerial();
    }
    const auto before = Recorder::HeldPolls();
    const auto syncs = Recorder::HookSyncCount();
    LabelWait wait(label, 1);
    const auto start = std::chrono::steady_clock::now();
    const bool polled = Reached([&] { return Recorder::HeldPolls().avoided >= before.avoided + EnoughPolls; });
    const bool often = std::chrono::steady_clock::now() - start < std::chrono::milliseconds(1250);
    bool submitted = false;
    bool running = false;
    {
        std::lock_guard lock(GpuMutex());
        submitted = recorder.Submissions() >= serial;
        running = recorder.CompletedThrough() < serial;
    }
    const auto after = Recorder::HeldPolls();
    const auto waited = Recorder::HookSyncCount() - syncs;
    noted.Word(labelOffset).store(1, std::memory_order_release);
    const bool ended = PollsStop();
    bool stillRunning = false;
    {
        std::lock_guard lock(GpuMutex());
        stillRunning = recorder.CompletedThrough() < serial;
    }
    static_cast<void>(hold.Release());
    const bool done = Reached([&] { return wait.Done(); });
    AgcDriverWaitIdle_nid_postfix();
    Require(polled && often, "the wait did not poll past a noted range that only contains its label");
    Require(submitted && running, "the open batch that notes the label's range was not submitted");
    Require(after.held == before.held && waited == 0, "a noted range that only contains the label forced " + std::to_string(waited) + " GPU waits and " + std::to_string(after.held - before.held) + " flushes");
    Require(ended && stillRunning && done, "the wait did not see a label stored by the CPU while a batch that notes its range was running");
}

void CompletionLandsTheLabel(GuestBlock& noted) {
    constexpr std::size_t labelOffset = NotedBytes / 4;
    const auto label = noted.Address(labelOffset);
    noted.Word(labelOffset).store(0);
    auto& recorder = ActiveRecorder();
    BatchHold hold(recorder.Device());
    const std::array range{std::pair{noted.Address(), noted.Address(NotedBytes)}};
    {
        std::lock_guard lock(GpuMutex());
        static_cast<void>(recorder.Commands());
        recorder.NotePendingWrites(range);
        recorder.OnComplete([&noted] { noted.Word(labelOffset).store(7, std::memory_order_release); });
        hold.Arm(recorder);
    }
    const auto before = Recorder::HeldPolls();
    LabelWait wait(label, 7);
    const bool polled = Reached([&] { return Recorder::HeldPolls().avoided >= before.avoided + EnoughPolls; });
    const bool early = wait.Done();
    static_cast<void>(hold.Release());
    const bool ended = Reached([&] { return wait.Done(); });
    Require(polled && !early, "the wait ended before the batch whose completion stores its label");
    Require(ended, "a label that a finished batch's completion stores never landed for its wait");
    AgcDriverWaitIdle_nid_postfix();
}

void BusyMutexIsNotStarved(GuestBlock& noted) {
    auto& recorder = ActiveRecorder();
    const std::array range{std::pair{noted.Address(), noted.Address(NotedBytes)}};
    std::uint64_t serial = 0;
    {
        std::lock_guard lock(GpuMutex());
        static_cast<void>(recorder.Commands());
        recorder.NotePendingWrites(range);
        serial = recorder.OpenSerial();
    }
    const auto before = Recorder::HeldPolls();
    std::atomic<bool> stop{false};
    std::atomic<bool> holding{false};
    std::thread holder([&] {
        std::lock_guard lock(GpuMutex());
        holding.store(true);
        while (!stop.load() && GpuMutex().Waiters() == 0) std::this_thread::yield();
    });
    while (!holding.load()) std::this_thread::yield();
    unsigned tries = 0;
    bool submitted = false;
    for (int poll = 0; poll < 64 && !submitted; ++poll) {
        Recorder::PollHeldResults(noted.Address(4096), 4, tries);
        submitted = Recorder::HeldPolls().submits > before.submits;
    }
    stop.store(true);
    holder.join();
    Require(submitted && Recorder::HeldPolls().blockingLocks == before.blockingLocks + 1, "polls that found the mutex taken never submitted the batch over their label");
    std::lock_guard lock(GpuMutex());
    Require(recorder.Submissions() >= serial, "the batch over the polled label was not submitted");
    recorder.Sync();
}

}

int main() {
    try {
        setenv("APS5_NO_IDLE_STORE", "1", 1);
        if (std::getenv("APS5_LABEL_POLL_HELD_ONLY") == nullptr) setenv("APS5_LABEL_POLL_HELD_ONLY", "1", 1);
        const bool verify = std::string(std::getenv("APS5_LABEL_POLL_HELD_ONLY")) == "verify";
        {
            const auto device = OpenVulkanTestDevice();
            if (!device) return VulkanTestSkipped;
        }
        std::vector<std::uint32_t> reference(SurfaceBytes / sizeof(std::uint32_t));
        {
            GuestBlock surface(SurfaceBytes);
            std::memset(surface.Data(), 0, SurfaceBytes);
            Dispatch(surface);
            AgcDriver::GuestMemory::FlushGpuWrites(surface.Address(), SurfaceBytes);
            std::memcpy(reference.data(), surface.Data(), SurfaceBytes);
        }
        HeldImageIsPublished(reference);
        {
            GuestBlock noted(NotedBytes);
            if (!verify) {
                UnrelatedNotedRange(noted);
                CompletionLandsTheLabel(noted);
                BusyMutexIsNotStarved(noted);
            } else {
                auto& recorder = ActiveRecorder();
                const std::array range{std::pair{noted.Address(), noted.Address(NotedBytes)}};
                for (int round = 0; round < 8; ++round) {
                    {
                        std::lock_guard lock(GpuMutex());
                        static_cast<void>(recorder.Commands());
                        recorder.NotePendingWrites(range);
                    }
                    unsigned tries = 0;
                    Recorder::PollHeldResults(noted.Address(65536), 4, tries);
                }
                Require(Recorder::HeldPolls().verified >= 8, "the verify mode made no check");
            }
            AgcDriverWaitIdle_nid_postfix();
        }
        const auto counts = Recorder::HeldPolls();
        std::cout << counts.polls << " polls, " << counts.held << " held, " << counts.avoided << " avoided, " << counts.submits << " submits, " << counts.reapsWithWork << " reaps with work, " << counts.mismatched << " mismatches\n";
        Require(counts.mismatched == 0, "the verify mode found a mismatch");
        AgcDriverShutdown_nid_postfix();
        std::puts("label poll held results tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        AgcDriverShutdown_nid_postfix();
        return 1;
    }
}
