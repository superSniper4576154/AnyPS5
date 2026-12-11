#include "VulkanTestDevice.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Submit/include/Acb.hpp"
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
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <system_error>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using AgcDriver::Graphics::Recorder;
namespace GuestMemory = AgcDriver::GuestMemory;

void Require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

alignas(256) std::array<std::uint32_t, 7> CounterCode{0xf4080200u, 0xfa000000u, 0xbf8cc07fu, 0x7e000281u, 0xe0c80000u, 0x80020000u, 0xbf810000u};

constexpr std::uint32_t GroupCounts = 0x8041u;
constexpr std::uint32_t ComputeQueue = 0x20u;
constexpr std::uint32_t WriterQueue = 0x28u;
constexpr std::size_t GuestBytes = 1u << 20u;
constexpr std::uint32_t DrawIndirect = 0x24u;
constexpr std::uint32_t DispatchDirect = 0x15u;
constexpr std::uint32_t Before = 0x11111111u;
constexpr std::uint32_t After = 0x22222222u;
constexpr std::uint64_t Program = 0x1234500u;

std::uint32_t Low(const volatile void* pointer) {
    return static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(pointer));
}

std::uint32_t High(const volatile void* pointer) {
    return static_cast<std::uint32_t>(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(pointer)) >> 32u);
}

void SetShaderRegister(std::vector<std::uint32_t>& words, std::uint32_t offset, std::uint32_t value) {
    words.insert(words.end(), {0xc0017600u, offset, value});
}

void Count(std::vector<std::uint32_t>& words, std::uint32_t* descriptor) {
    const auto address = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(CounterCode.data()));
    SetShaderRegister(words, 0x20c, static_cast<std::uint32_t>(address >> 8u));
    SetShaderRegister(words, 0x20d, static_cast<std::uint32_t>(address >> 40u) & 0xffu);
    for (const std::uint32_t offset : {0x207u, 0x208u, 0x209u}) SetShaderRegister(words, offset, 1);
    SetShaderRegister(words, 0x212, 0);
    SetShaderRegister(words, 0x213, 2u << 1u);
    SetShaderRegister(words, 0x240, Low(descriptor));
    SetShaderRegister(words, 0x241, High(descriptor));
    words.insert(words.end(), {0xc0031500u, 1, 1, 1, GroupCounts});
}

Recorder& ActiveRecorder() {
    std::lock_guard lock(GuestMemory::GpuMutex());
    auto* recorder = Recorder::Active();
    Require(recorder != nullptr, "there is no active recorder");
    return *recorder;
}

void NoteWrite(Recorder& recorder, std::uint64_t address) {
    std::lock_guard lock(GuestMemory::GpuMutex());
    const Recorder::WriterScope writer(WriterQueue);
    const std::array range{std::pair{address, address + 64}};
    recorder.NotePendingWrites(range);
}

void FinishWrite(Recorder& recorder) {
    std::lock_guard lock(GuestMemory::GpuMutex());
    recorder.Sync();
}

std::uint32_t CaptureRead(std::uint32_t opcode, std::uint64_t address) {
    GuestMemory::SetCurrentPacket(opcode, 0);
    const GuestMemory::ReadSiteScope site(GuestMemory::ReadSite::Capture);
    std::uint32_t value = 0;
    const auto bytes = std::as_writable_bytes(std::span(&value, 1));
    if (Recorder::SpeculatesCaptureRead()) {
        Recorder::SpeculativeReadScope speculation;
        GuestMemory::Read(address, bytes, alignof(std::uint32_t));
        speculation.Consumed(address, std::as_bytes(std::span(&value, 1)), Program);
    } else {
        GuestMemory::Read(address, bytes, alignof(std::uint32_t));
    }
    GuestMemory::SetCurrentPacket(GuestMemory::NoPacket, 0);
    return value;
}

void Store(std::uint64_t address, std::uint32_t value) {
    *reinterpret_cast<volatile std::uint32_t*>(address) = value;
}

}

int RunChangedInChild(const char* self) {
    const auto log = std::filesystem::temp_directory_path() / ("speculative-capture-reads-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".txt");
    std::string command = std::string("\"") + self + "\" --changed-child 2>\"" + log.string() + "\"";
#ifdef _WIN32
    command = "\"" + command + "\"";
#endif
    const int status = std::system(command.c_str());
    std::ifstream file(log);
    const std::string output((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    file.close();
    std::error_code ignored;
    std::filesystem::remove(log, ignored);
    const auto line = output.find("[speculative-read] the capture of program 0x1234500 for DRAW_INDIRECT on queue 0x0 read 4 bytes at 0x");
    const bool named = line != std::string::npos && output.find("as 0x11111111 without waiting", line) != std::string::npos && output.find("they were 0x22222222 when that batch completed", line) != std::string::npos && output.find("so the run stops", line) != std::string::npos;
    if (output.find("speculative capture read tests skipped") != std::string::npos) return VulkanTestSkipped;
    if (status == 0 || !named) {
        std::cerr << "the run with a changed speculative read did not stop with the speculative-read line (exit status " << status << "); its output:\n" << output << '\n';
        return 1;
    }
    std::cout << "a changed speculative read stopped the run\n";
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string_view(argv[1]) == "--changed") return RunChangedInChild(argv[0]);
    const bool changed = argc > 1 && std::string_view(argv[1]) == "--changed-child";
    try {
        auto device = OpenVulkanTestDevice();
        if (!device) {
            std::cerr << "speculative capture read tests skipped: no Vulkan device\n";
            return VulkanTestSkipped;
        }
        device.reset();
#ifdef _WIN32
        auto* block = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, GuestBytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
        auto* block = static_cast<std::uint8_t*>(std::aligned_alloc(GuestBytes, GuestBytes));
#endif
        Require(block != nullptr, "cannot allocate guest memory");
        GuestAllocations::Mutation().Add(block, GuestBytes, true, true, true);
        auto* descriptor = reinterpret_cast<std::uint32_t*>(block);
        auto* counter = reinterpret_cast<std::uint32_t*>(block + 0x100);
        descriptor[0] = Low(counter);
        descriptor[1] = High(counter) & 0xffffu;
        descriptor[2] = 16;
        descriptor[3] = 0x31016facu;
        std::vector<std::uint32_t> warm;
        Count(warm, descriptor);
        Packet packet{warm.data(), static_cast<std::uint32_t>(warm.size()), 0, {}};
        Require(sceAgcDriverSubmitAcb(ComputeQueue, &packet) == 0, "the warm-up submission failed");
        AgcDriverWaitIdle_nid_postfix();
        auto& recorder = ActiveRecorder();
        const auto word = reinterpret_cast<std::uint64_t>(block + 0x8000);
        Require(!Recorder::SpeculatesCaptureRead(), "a read outside a capture was eligible for speculation");

        Store(word, Before);
        NoteWrite(recorder, word);
        const auto syncsBefore = Recorder::HookSyncCount();
        Require(CaptureRead(DispatchDirect, word) == Before, "the synced read of a DISPATCH_DIRECT capture returned the wrong word");
        Require(Recorder::HookSyncCount() != syncsBefore, "a DISPATCH_DIRECT capture read skipped its pending-write wait");
        FinishWrite(recorder);

        GuestMemory::SetCurrentPacket(DrawIndirect, 0);
        const bool speculating = [] {
            const GuestMemory::ReadSiteScope site(GuestMemory::ReadSite::Capture);
            return Recorder::SpeculatesCaptureRead();
        }();
        GuestMemory::SetCurrentPacket(GuestMemory::NoPacket, 0);
        if (!speculating) {
            Require(!changed, "the changed-word run needs APS5_SPECULATE_CAPTURE_READS");
            Store(word, Before);
            NoteWrite(recorder, word);
            const auto waits = Recorder::HookSyncCount();
            Require(CaptureRead(DrawIndirect, word) == Before, "the synced read of a DRAW_INDIRECT capture returned the wrong word");
            Require(Recorder::HookSyncCount() != waits, "with APS5_SPECULATE_CAPTURE_READS off a DRAW_INDIRECT capture read skipped its pending-write wait");
            FinishWrite(recorder);
            std::cout << "speculative capture read tests passed with the switch off: every capture read waited\n";
            AgcDriverShutdown_nid_postfix();
            return 0;
        }

        Store(word, Before);
        NoteWrite(recorder, word);
        const auto counts = Recorder::SpeculativeReads();
        const auto syncs = Recorder::HookSyncCount();
        Require(CaptureRead(DrawIndirect, word) == Before, "the speculative read returned the wrong word");
        Require(Recorder::HookSyncCount() == syncs, "a DRAW_INDIRECT capture read waited for its pending write");
        Require(Recorder::SpeculativeReads().speculated == counts.speculated + 1, "the DRAW_INDIRECT capture read was not speculated");
        if (changed) Store(word, After);
        FinishWrite(recorder);
        Require(!changed, "the writer changed the speculatively read word and the run did not stop");
        Require(Recorder::SpeculativeReads().verified == counts.verified + 1, "the unchanged speculative read was not verified at its writer's completion");
        std::cout << "speculative capture read tests passed\n";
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
