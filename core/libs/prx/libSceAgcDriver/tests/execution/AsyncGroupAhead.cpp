#include "VulkanTestDevice.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Submit/include/Acb.hpp"
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void Require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

alignas(256) std::array<std::uint32_t, 7> CounterCode{0xf4080200u, 0xfa000000u, 0xbf8cc07fu, 0x7e000281u, 0xe0c80000u, 0x80020000u, 0xbf810000u};
alignas(256) std::array<std::uint32_t, 7> StoreCode{0xf4080200u, 0xfa000000u, 0xbf8cc07fu, 0x7e000202u, 0xe0700000u, 0x80020000u, 0xbf810000u};
alignas(256) std::array<std::uint32_t, 15> SpinCode{0xf4080200u, 0xfa000000u, 0xbe840381u, 0x9304ff04u, 0x0019660du, 0x8004ff04u, 0x3c6ef35fu, 0x80828102u, 0xbf078002u, 0xbf85fff9u, 0xbf8cc07fu, 0x7e000204u, 0xe0700000u, 0x80020000u, 0xbf810000u};

constexpr std::uint32_t Compute = 0x20u;
constexpr std::uint32_t SpinIterations = 1u << 20u;
constexpr std::uint32_t SpinDispatches = 24;

alignas(256) std::array<std::uint32_t, 4> Stale{};
alignas(256) std::array<std::uint32_t, 4> Fresh{};
alignas(256) std::array<std::uint32_t, 4> Target{};
alignas(256) std::array<std::uint32_t, 4> TargetDescriptor{};
alignas(256) std::array<std::uint32_t, 4> Spun{};
alignas(256) std::array<std::uint32_t, 4> SpunDescriptor{};
alignas(256) volatile std::uint32_t Done = 0;

std::atomic<bool> StorePending{false};

std::uint32_t Low(const volatile void* pointer) {
    return static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(pointer));
}

std::uint32_t High(const volatile void* pointer) {
    return static_cast<std::uint32_t>(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(pointer)) >> 32u);
}

std::array<std::uint32_t, 4> Descriptor(const void* pointer, std::uint32_t bytes) {
    return {Low(pointer), High(pointer) & 0xffffu, bytes, 0x31016facu};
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

void WriteData(std::vector<std::uint32_t>& words, const volatile std::uint32_t* target, std::uint32_t value) {
    words.insert(words.end(), {0xc0033700u, 0x00100200u, Low(target), High(target), value});
}

void Submit(std::vector<std::uint32_t>& words) {
    Packet packet{words.data(), static_cast<std::uint32_t>(words.size()), 0, {}};
    Require(sceAgcDriverSubmitAcb(Compute, &packet) == 0, "compute submit failed");
}

void WaitIdle() {
    AgcDriverWaitIdle_nid_postfix();
    for (const auto* buffer : {&Stale, &Fresh, &Target}) AgcDriver::GuestMemory::FlushGpuWrites(reinterpret_cast<std::uintptr_t>(buffer->data()), sizeof(*buffer));
}

void Reset() {
    WaitIdle();
    Stale = {};
    Fresh = {};
    Target = Descriptor(Stale.data(), sizeof(Stale));
    Done = 0;
}

void BeforeAdoption() {
    if (StorePending.exchange(false)) reinterpret_cast<volatile std::uint32_t&>(Target[0]) = Low(Fresh.data());
}

void Run(bool storeBeforeAdoption) {
    Reset();
    std::vector<std::uint32_t> words;
    for (std::uint32_t index = 0; index < SpinDispatches; ++index) Dispatch(words, SpinCode.data(), {Low(SpunDescriptor.data()), High(SpunDescriptor.data()), SpinIterations});
    Dispatch(words, CounterCode.data(), {Low(Target.data()), High(Target.data())});
    WriteData(words, &Done, 1);
    StorePending = storeBeforeAdoption;
    Submit(words);
    WaitIdle();
    StorePending = false;
    Require(Done == 1, "the submission did not finish");
}

}

int main() {
    try {
        setenv("APS5_ASYNC_GROUP_AHEAD", "1", 1);
        setenv("APS5_ASYNC_LOOKAHEAD", "1", 1);
        setenv("APS5_GROUP_CAPTURE_ALL_QUEUES", "1", 1);
        auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        device.reset();
        TargetDescriptor = Descriptor(Target.data(), sizeof(Target));
        SpunDescriptor = Descriptor(Spun.data(), sizeof(Spun));
        AgcDriverSetAheadAdoptHook_nid_postfix(&BeforeAdoption);
        Reset();
        std::vector<std::uint32_t> warmUp;
        Dispatch(warmUp, CounterCode.data(), {Low(Target.data()), High(Target.data())});
        Dispatch(warmUp, SpinCode.data(), {Low(SpunDescriptor.data()), High(SpunDescriptor.data()), SpinIterations});
        Dispatch(warmUp, StoreCode.data(), {Low(TargetDescriptor.data()), High(TargetDescriptor.data()), Low(Fresh.data())});
        WriteData(warmUp, &Done, 1);
        Submit(warmUp);
        WaitIdle();
        Require(Done == 1 && Target[0] == Low(Fresh.data()), "the warm-up dispatches did not run");

        const auto adoptedBefore = AgcDriverDispatchesAdoptedAhead_nid_postfix();
        Run(false);
        Require(Stale[0] == 1 && Fresh[0] == 0, "a dispatch resolved ahead on a worker did not count into the stale buffer (stale " + std::to_string(Stale[0]) + ", fresh " + std::to_string(Fresh[0]) + ")");
        Require(AgcDriverDispatchesAdoptedAhead_nid_postfix() > adoptedBefore, "no dispatch resolved on the worker was adopted by its queue");
        std::cout << "adopted " << (AgcDriverDispatchesAdoptedAhead_nid_postfix() - adoptedBefore) << " dispatches resolved on a worker\n";

        for (int repeat = 0; repeat < 3; ++repeat) {
            Run(true);
            Require(Fresh[0] == 1 && Stale[0] == 0, "a dispatch resolved on a worker whose descriptor the CPU replaced used the old descriptor (stale " + std::to_string(Stale[0]) + ", fresh " + std::to_string(Fresh[0]) + ")");
        }
        AgcDriverSetAheadAdoptHook_nid_postfix(nullptr);
        std::cout << "async group ahead test passed\n";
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
