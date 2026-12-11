#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Diagnostics.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Draw.hpp"
#include "VulkanTestDevice.hpp"
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

using AgcDriver::Graphics::Require;
namespace Detail = AgcDriver::DriverDetail;

alignas(256) constexpr std::array<std::uint32_t, 7> Code{0xd7460000u, 0x04010c04u, 0x7e0202ffu, 0x12345678u, 0xe0702000u, 0x80000100u, 0xbf810000u};
constexpr std::uint32_t StoredFormat = 0x00014204u;
constexpr std::uint32_t Untouched = 0xcafebabeu;
constexpr std::uint32_t Stored = 0x12345678u;
alignas(256) std::array<std::uint32_t, 64> Output{};

void Dispatch() {
    const auto address = reinterpret_cast<std::uintptr_t>(Output.data());
    const std::array<std::uint32_t, 4> data{static_cast<std::uint32_t>(address), static_cast<std::uint32_t>((address >> 32u) & 0xffffu) | (4u << 16u), static_cast<std::uint32_t>(Output.size()), StoredFormat};
    const auto program = reinterpret_cast<std::uintptr_t>(Code.data());
    std::vector<std::uint32_t> words{
        0xc0037600u, 0x207, 64, 1, 1,
        0xc0027600u, 0x20c, static_cast<std::uint32_t>(program >> 8u), static_cast<std::uint32_t>(program >> 40u),
        0xc0017600u, 0x213, (4u << 1u) | (1u << 7u),
        0xc0047600u, 0x240, data[0], data[1], data[2], data[3],
        0xc0031500u, 1, 1, 1, 0x41u,
    };
    Packet packet{words.data(), static_cast<std::uint32_t>(words.size()), 0, {}};
    AgcDriver::Submit(&packet, 0);
    AgcDriverWaitIdle_nid_postfix();
    AgcDriver::GuestMemory::FlushGpuWrites(address, sizeof(Output));
}

bool Done() {
    for (const auto word : Output) {
        if (word != Stored) return false;
    }
    return true;
}

std::size_t DispatchUntilStored() {
    Output.fill(Untouched);
    std::size_t attempts = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    do {
        Dispatch();
        ++attempts;
        if (Done()) break;
        for (const auto word : Output) Require(word == Untouched || word == Stored, "a skipped dispatch stored a partial result");
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    } while (std::chrono::steady_clock::now() < deadline);
    Require(Done(), "the dispatch never stored");
    return attempts;
}

void CheckGeneric() {
    const auto before = Detail::PipelineGateTotals();
    const auto waitsBefore = Detail::BackgroundWaitTotals();
    const auto attempts = DispatchUntilStored();
    const auto after = Detail::PipelineGateTotals();
    const auto waits = Detail::BackgroundWaitTotals();
    Require(attempts == 1, "a generic dispatch whose shader and pipeline were not ready was skipped or dropped (" + std::to_string(attempts) + " attempts)");
    Require(waits.pipelineSkips == waitsBefore.pipelineSkips && waits.dispatchesDropped == waitsBefore.dispatchesDropped, "a generic dispatch counted a skip or a drop");
    Require(after.blocked == before.blocked + 1 && after.blockedMs > before.blockedMs, "the generic dispatch that waited for its pipeline did not report one blocked dispatch");
    Require(after.blockedNew + after.blockedBuilding == after.blocked, "blocked dispatches are not split into new programs and programs building ahead");
    Require(after.blockedNew == 0 || after.newPrograms >= 1, "a dispatch blocked on a new program did not count the program");
    Require(after.ready == before.ready, "a dispatch that waited for its pipeline was counted as served by a ready one");
    const auto repeated = DispatchUntilStored();
    const auto again = Detail::PipelineGateTotals();
    Require(repeated == 1, "a second generic dispatch of a built program needed " + std::to_string(repeated) + " attempts");
    Require(again.blocked == after.blocked && again.ready == after.ready + 1, "a generic dispatch of a built program blocked or was not counted as ready");
}

void CheckSpecialized() {
    const auto waitsBefore = Detail::BackgroundWaitTotals();
    const auto attempts = DispatchUntilStored();
    const auto gate = Detail::PipelineGateTotals();
    const auto waits = Detail::BackgroundWaitTotals();
    Require(gate.ready == 0 && gate.blocked == 0 && gate.newPrograms == 0, "a dispatch without APS5_GENERIC_COMPUTE went through the generic pipeline gate");
    const auto lost = (waits.pipelineSkips - waitsBefore.pipelineSkips) + (waits.dispatchesDropped - waitsBefore.dispatchesDropped);
    Require(lost == attempts - 1, "without APS5_GENERIC_COMPUTE " + std::to_string(attempts) + " attempts ran with " + std::to_string(lost) + " skips or drops; the old skip and drop paths changed");
    Require(Detail::AsyncDrawCompile() || attempts == 1, "a dispatch without APS5_ASYNC_DRAW_COMPILE needed more than one attempt");
}

}

int main() {
    try {
        {
            const auto device = OpenVulkanTestDevice();
            if (!device) return VulkanTestSkipped;
        }
        const bool generic = Detail::GenericDispatch();
        if (generic) CheckGeneric();
        else CheckSpecialized();
        AgcDriverShutdown_nid_postfix();
        std::printf("generic dispatch gate tests passed (%s)\n", generic ? "generic" : "specialized");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        try {
            AgcDriverShutdown_nid_postfix();
        } catch (const std::exception&) {
        }
        return 1;
    }
}
