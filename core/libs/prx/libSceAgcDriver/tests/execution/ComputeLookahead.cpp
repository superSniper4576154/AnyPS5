#include "VulkanTestDevice.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Dispatch/ComputeLookahead.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Submit/include/Acb.hpp"
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

void Require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

constexpr std::uint32_t Compute = 0x20u;
constexpr std::size_t Programs = 4;
constexpr std::size_t WarmUp = Programs;

struct alignas(256) Program {
    std::array<std::uint32_t, 7> words;
};

Program Code[Programs + 3]{
    {{0xf4080200u, 0xfa000000u, 0xbf8cc07fu, 0x7e000202u, 0xe0700004u, 0x80020000u, 0xbf810000u}},
    {{0xf4080200u, 0xfa000000u, 0xbf8cc07fu, 0x7e000202u, 0xe0700008u, 0x80020000u, 0xbf810000u}},
    {{0xf4080200u, 0xfa000000u, 0xbf8cc07fu, 0x7e000202u, 0xe070000cu, 0x80020000u, 0xbf810000u}},
    {{0xf4080200u, 0xfa000000u, 0xbf8cc07fu, 0x7e000202u, 0xe0700010u, 0x80020000u, 0xbf810000u}},
    {{0xf4080200u, 0xfa000000u, 0xbf8cc07fu, 0x7e000202u, 0xe0700000u, 0x80020000u, 0xbf810000u}},
    {{0xf4080200u, 0xfa000000u, 0xbf8cc07fu, 0x7e000202u, 0xe0700014u, 0x80020000u, 0xbf810000u}},
    {{0xf4080200u, 0xfa000000u, 0xbf8cc07fu, 0x7e000202u, 0xe0700018u, 0x80020000u, 0xbf810000u}},
};

alignas(256) std::array<std::uint32_t, 8> Sum{};
alignas(256) std::array<std::uint32_t, 4> SumDescriptor{};
alignas(256) volatile std::uint32_t Gate = 0;
alignas(256) volatile std::uint32_t IndirectGate = 0;
alignas(256) std::array<std::array<std::uint32_t, 20>, 2> Lists{};
alignas(256) volatile std::uint32_t Done = 0;

std::uint32_t Low(const volatile void* pointer) {
    return static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(pointer));
}

std::uint32_t High(const volatile void* pointer) {
    return static_cast<std::uint32_t>(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(pointer)) >> 32u);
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

void IndirectDispatch(std::vector<std::uint32_t>& words, std::size_t list, const void* code, std::initializer_list<std::uint32_t> userData) {
    const auto address = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(code));
    auto& pairs = Lists[list];
    std::size_t at = 0;
    const auto put = [&](std::uint32_t offset, std::uint32_t value) {
        pairs[at++] = offset;
        pairs[at++] = value;
    };
    put(0x20c, static_cast<std::uint32_t>(address >> 8u));
    put(0x20d, static_cast<std::uint32_t>(address >> 40u) & 0xffu);
    for (const std::uint32_t offset : {0x207u, 0x208u, 0x209u}) put(offset, 1);
    put(0x212, 0);
    put(0x213, static_cast<std::uint32_t>(userData.size()) << 1u);
    std::uint32_t offset = 0x240;
    for (const auto value : userData) put(offset++, value);
    words.insert(words.end(), {0xc0036300u, Low(pairs.data()), High(pairs.data()), 0x80000000u, static_cast<std::uint32_t>(at / 2)});
    words.insert(words.end(), {0xc0031500u, 1, 1, 1, 0x8041u});
}

void WriteData(std::vector<std::uint32_t>& words, const volatile std::uint32_t* target, std::uint32_t value) {
    words.insert(words.end(), {0xc0033700u, 0x00100200u, Low(target), High(target), value});
}

void Submit(std::uint32_t queue, std::vector<std::uint32_t>& words) {
    Packet packet{words.data(), static_cast<std::uint32_t>(words.size()), 0, {}};
    Require(sceAgcDriverSubmitAcb(queue, &packet) == 0, "compute submit failed");
}

void WaitIdle() {
    AgcDriverWaitIdle_nid_postfix();
    AgcDriver::GuestMemory::FlushGpuWrites(reinterpret_cast<std::uintptr_t>(Sum.data()), sizeof(Sum));
}

void CheckScanSlicing() {
    namespace Lookahead = AgcDriver::DriverDetail::ComputeLookahead;
    using namespace std::chrono_literals;
    const auto now = std::chrono::steady_clock::now();
    Require(!Lookahead::Blocking(), "the compute lookahead blocks with APS5_COMPUTE_LOOKAHEAD_SLICE");
    Require(Lookahead::ScanDeadline(now) > now && Lookahead::ScanDeadline(now) < now + 1s, "a scan has no short deadline");
    Lookahead::SubmissionState state;
    Require(Lookahead::ReadyToScan(state, now), "a new submission is not ready to scan");
    state.scans = 3;
    Lookahead::SettleScan(state, Lookahead::ScanOutcome::Pending, now);
    Require(state.scans == 2, "a scan that found shaders still preparing used up a scan");
    Require(!Lookahead::ReadyToScan(state, now) && !Lookahead::ReadyToScan(state, now + 100ms), "a scan retried before its shaders had time to prepare");
    Require(Lookahead::ReadyToScan(state, now + 1s), "a scan was never retried after shaders were still preparing");
    Lookahead::SettleScan(state, Lookahead::ScanOutcome::More, now);
    Require(state.scans == 1, "a scan that ran out of its slice used up a scan");
    Lookahead::SettleScan(state, Lookahead::ScanOutcome::More, now);
    Lookahead::SettleScan(state, Lookahead::ScanOutcome::More, now);
    Require(state.scans == 0, "the scan count went below zero");
    Lookahead::SettleScan(state, Lookahead::ScanOutcome::Done, now);
    Require(state.scans == Lookahead::ScansPerSubmission, "a scan that resolved everything ahead left scans for the submission");
}

void CheckFruitlessPrograms() {
    namespace Lookahead = AgcDriver::DriverDetail::ComputeLookahead;
    constexpr std::uint64_t address = 0x7a00000100ull;
    Require(Lookahead::WorthResolving(address), "an unknown program is not worth resolving ahead");
    Lookahead::NoteProgram(address, 64);
    Require(Lookahead::WorthResolving(address), "a known large program is not worth resolving ahead");
    for (std::uint64_t index = 0; index < Lookahead::FruitlessLimit(); ++index) Lookahead::NoteResolvedAhead(address, false);
    Require(!Lookahead::WorthResolving(address), "a program whose resolves started nothing is still resolved ahead");
    Lookahead::NoteResolvedAhead(address, true);
    Require(Lookahead::WorthResolving(address), "a resolve that started a pipeline did not turn the program back on");
}

}

int main() {
    try {
        setenv("APS5_COMPUTE_LOOKAHEAD_WORDS", "1", 1);
        setenv("APS5_COMPUTE_LOOKAHEAD_SLICE", "1", 1);
        CheckScanSlicing();
        CheckFruitlessPrograms();
        auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        device.reset();
        auto& totals = AgcDriver::DriverDetail::ComputeLookahead::Counters();
        SumDescriptor = {Low(Sum.data()), High(Sum.data()) & 0xffffu, sizeof(Sum), 0x31016facu};
        const std::uint32_t low = Low(SumDescriptor.data());
        const std::uint32_t high = High(SumDescriptor.data());

        std::vector<std::uint32_t> warmUp;
        Dispatch(warmUp, Code[WarmUp].words.data(), {low, high, 5u});
        WriteData(warmUp, &Done, 1);
        Submit(Compute, warmUp);
        WaitIdle();
        Require(Done == 1 && Sum[0] == 5, "the warm-up dispatch did not run (done " + std::to_string(Done) + ", sum " + std::to_string(Sum[0]) + ")");
        Sum = {};
        Done = 0;

        std::vector<std::uint32_t> words;
        Dispatch(words, Code[0].words.data(), {low, high, 1u});
        words.insert(words.end(), {0xc0053c00u, 0x13u, Low(&Gate), High(&Gate), 1u, 0xffffffffu, 0x19u});
        for (std::size_t index = 1; index < Programs; ++index) Dispatch(words, Code[index].words.data(), {low, high, static_cast<std::uint32_t>(index + 1)});
        WriteData(words, &Done, 1);
        Submit(Compute, words);

        const auto start = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - start < std::chrono::seconds(30) && totals.started.load() < Programs - 1) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        const auto started = totals.started.load();
        const auto resolved = totals.resolved.load();
        Gate = 1;
        WaitIdle();
        Require(Done == 1, "the submission did not finish");
        Require(started >= Programs - 1, "only " + std::to_string(started) + " of " + std::to_string(Programs - 1) + " dispatches behind an unsatisfied wait had their pipelines started before the wait passed");
        Require(resolved >= Programs - 1, "only " + std::to_string(resolved) + " dispatches were resolved ahead of the wait");
        Require(Sum[1] == 1 && Sum[2] == 2 && Sum[3] == 3 && Sum[4] == 4, "the dispatches stored " + std::to_string(Sum[1]) + ", " + std::to_string(Sum[2]) + ", " + std::to_string(Sum[3]) + ", " + std::to_string(Sum[4]) + " instead of 1, 2, 3, 4");
        Require(totals.hits.load() >= Programs - 1, "only " + std::to_string(totals.hits.load()) + " dispatches found the pipeline their lookahead started");
        Done = 0;
        const auto startedBefore = totals.started.load();
        const auto hitsBefore = totals.hits.load();
        std::vector<std::uint32_t> indirect;
        Dispatch(indirect, Code[WarmUp].words.data(), {low, high, 5u});
        indirect.insert(indirect.end(), {0xc0053c00u, 0x13u, Low(&IndirectGate), High(&IndirectGate), 1u, 0xffffffffu, 0x19u});
        IndirectDispatch(indirect, 0, Code[Programs + 1].words.data(), {low, high, 6u});
        IndirectDispatch(indirect, 1, Code[Programs + 2].words.data(), {low, high, 7u});
        WriteData(indirect, &Done, 1);
        Submit(Compute, indirect);
        const auto indirectStart = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - indirectStart < std::chrono::seconds(30) && totals.started.load() < startedBefore + 2) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        const auto indirectStarted = totals.started.load() - startedBefore;
        IndirectGate = 1;
        WaitIdle();
        Require(Done == 1, "the submission with register lists did not finish");
        Require(indirectStarted >= 2, "only " + std::to_string(indirectStarted) + " of 2 dispatches set up by register lists behind an unsatisfied wait had their pipelines started before the wait passed");
        Require(Sum[5] == 6 && Sum[6] == 7, "the dispatches set up by register lists stored " + std::to_string(Sum[5]) + ", " + std::to_string(Sum[6]) + " instead of 6, 7");
        Require(totals.hits.load() >= hitsBefore + 2, "the dispatches set up by register lists did not find the pipelines their lookahead started");
        std::cout << "compute lookahead test passed (started " << started << ", resolved " << resolved << ", hits " << totals.hits.load() << ")\n";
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
