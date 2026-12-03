#include "VulkanTestDevice.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Dispatch/IndirectDispatch.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ShaderResources.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void Require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

alignas(256) std::array<std::uint32_t, 6> ArgumentWriterCode{0x7e000204u, 0x7e020205u, 0x7e040206u, 0xe07c0000u, 0x80000000u, 0xbf810000u};
alignas(256) std::array<std::uint32_t, 7> CounterCode{0xf4080200u, 0xfa000000u, 0xbf8cc07fu, 0x7e000281u, 0xe0c80000u, 0x80020000u, 0xbf810000u};

constexpr std::array<std::uint32_t, 3> Stale{0xdeadu, 0xbeefu, 0x7u};
constexpr std::size_t GuestBytes = 1u << 20u;

struct Slot {
    alignas(256) std::array<std::uint32_t, 4> arguments{};
    alignas(256) std::array<std::uint32_t, 4> counter{};
    alignas(256) std::array<std::uint32_t, 4> counterDescriptor{};
};

std::uint32_t Low(const volatile void* pointer) {
    return static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(pointer));
}

std::uint32_t High(const volatile void* pointer) {
    return static_cast<std::uint32_t>(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(pointer)) >> 32u);
}

std::array<std::uint32_t, 4> Descriptor(const void* pointer, std::uint32_t bytes) {
    return {Low(pointer), High(pointer) & 0xffffu, bytes, 0x31016facu};
}

std::uint64_t Address(const void* pointer) {
    return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(pointer));
}

ShaderRecompiler::RecompileResult Recompile(AgcDriver::VulkanDevice& device, std::span<const std::uint32_t> code, std::span<const ShaderRecompiler::MemoryRegion> data, const std::vector<std::uint32_t>& userData) {
    std::vector<ShaderRecompiler::MemoryRegion> memory{{reinterpret_cast<std::uintptr_t>(code.data()), std::as_bytes(code)}};
    memory.insert(memory.end(), data.begin(), data.end());
    const ShaderRecompiler::ShaderComputeStageInfo compute{{1, 1, 1}, 0, {false, false, false}, false, 1};
    ShaderRecompiler::RecompileRequest request{
        {ShaderRecompiler::ShaderStage::Compute, reinterpret_cast<std::uintptr_t>(code.data()), code, 0, {}},
        {32, 0, userData, compute, std::nullopt, std::nullopt, memory},
        device.ComputeTarget(32),
        {0, 0, 0, 128}
    };
    request.useCache = false;
    return ShaderRecompiler::Recompile(request);
}

ShaderRecompiler::RecompileResult Producer(AgcDriver::VulkanDevice& device, Slot& slot, std::uint32_t groups) {
    const auto descriptor = Descriptor(slot.arguments.data(), 12);
    return Recompile(device, ArgumentWriterCode, {}, {descriptor[0], descriptor[1], descriptor[2], descriptor[3], groups, 1u, 1u});
}

struct Result {
    int cpuReason;
    std::uint64_t fromWriters;
};

Result Run(AgcDriver::VulkanDevice& device, Slot& slot, std::initializer_list<std::uint32_t> producedGroups) {
    slot.arguments = {Stale[0], Stale[1], Stale[2], 0};
    slot.counter = {};
    slot.counterDescriptor = Descriptor(slot.counter.data(), sizeof(slot.counter));
    std::vector<ShaderRecompiler::RecompileResult> producers;
    for (const auto groups : producedGroups) producers.push_back(Producer(device, slot, groups));
    const std::array<ShaderRecompiler::MemoryRegion, 1> counterMemory{{{Address(slot.counterDescriptor.data()), std::as_bytes(std::span(slot.counterDescriptor))}}};
    const auto consumer = Recompile(device, CounterCode, counterMemory, {Low(slot.counterDescriptor.data()), High(slot.counterDescriptor.data())});
    const auto& context = device.graphicsContext();
    Result result{};
    {
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        for (const auto& producer : producers) device.Dispatch(producer, 1, 1, 1, {}, Address(ArgumentWriterCode.data()));
        if (!AgcDriver::Graphics::AnyPendingCpuWrites(context)) return {-1, 0};
        const auto before = AgcDriver::VulkanDevice::IndirectArgumentsFromWriters();
        result.cpuReason = device.DispatchIndirect(consumer, Address(slot.arguments.data()), {}, Address(CounterCode.data())).cpuReason;
        result.fromWriters = AgcDriver::VulkanDevice::IndirectArgumentsFromWriters() - before;
    }
    device.WaitIdle();
    const std::uint32_t expected = *(producedGroups.end() - 1);
    Require(slot.arguments[0] == expected && slot.arguments[1] == 1 && slot.arguments[2] == 1, "the producers' copied stores did not reach the indirect arguments");
    Require(slot.counter[0] == expected, "the indirect dispatch ran " + std::to_string(slot.counter[0]) + " workgroups, expected the " + std::to_string(expected) + " its last producer wrote (CPU reason " + std::to_string(result.cpuReason) + ")");
    return result;
}

void SetEnvironment(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

}

int main(int argc, char** argv) {
    const bool native = !(argc > 1 && std::string(argv[1]) == "fallback");
    try {
        SetEnvironment("APS5_NO_HOST_IMPORT", "1");
        SetEnvironment("APS5_NATIVE_INDIRECT", native ? "1" : "0");
        auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        Require(AgcDriver::VulkanDevice::NativeIndirect() == native, "APS5_NATIVE_INDIRECT was not read as set");
#ifdef _WIN32
        auto* block = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, GuestBytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
        auto* block = static_cast<std::uint8_t*>(std::aligned_alloc(GuestBytes, GuestBytes));
#endif
        Require(block != nullptr, "cannot allocate guest memory");
        GuestAllocations::Mutation().Add(block, GuestBytes, true, true, true);
        auto* slot = new (block) Slot;

        const auto single = Run(*device, *slot, {5u});
        if (single.cpuReason < 0) {
            std::puts("skipped, the producer's stores were not copied");
            return VulkanTestSkipped;
        }
        if (native) {
            Require(single.cpuReason == 0 && single.fromWriters == 1, "one copied writer: the counts were not read from its buffer on the GPU (CPU reason " + std::to_string(single.cpuReason) + ")");
        } else {
            Require(single.cpuReason == AgcDriver::DriverDetail::IndirectCopiedWrite && single.fromWriters == 0, "one copied writer without APS5_NATIVE_INDIRECT: expected the CPU read (CPU reason " + std::to_string(single.cpuReason) + ")");
        }
        std::cout << "one copied writer: CPU reason " << single.cpuReason << ", passed\n";

        const auto several = Run(*device, *slot, {3u, 7u});
        Require(several.cpuReason >= 0, "two copied writers: the producers' stores were not copied");
        if (native) {
            const bool fellBack = several.cpuReason == AgcDriver::DriverDetail::IndirectWriters && several.fromWriters == 0;
            const bool lastListed = several.cpuReason == 0 && several.fromWriters == 1;
            Require(fellBack || lastListed, "two copied writers: expected the CPU fallback for several listed writers, or the GPU read when only the last is still listed (CPU reason " + std::to_string(several.cpuReason) + ")");
        } else {
            Require(several.cpuReason == AgcDriver::DriverDetail::IndirectCopiedWrite, "two copied writers without APS5_NATIVE_INDIRECT: expected the CPU read (CPU reason " + std::to_string(several.cpuReason) + ")");
        }
        std::cout << "two copied writers: CPU reason " << several.cpuReason << ", passed\n";

        std::cout << "native indirect tests passed (" << (native ? "APS5_NATIVE_INDIRECT=1" : "fallback") << ")\n";
        device.reset();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
