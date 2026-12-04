#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestBufferMemory.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "Recompiler.hpp"
#include "VulkanTestDevice.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <span>
#include <string>
#include <vector>

namespace AgcDriver {

struct VulkanDeviceTestAccess {
    static Graphics::Context ContextOf(const VulkanDevice& device) { return device.graphicsContext(); }
};

}

namespace {

using AgcDriver::Graphics::ImpliedWrite;
using AgcDriver::Graphics::ImpliedWriteCounters;
using AgcDriver::Graphics::ImpliedWriteTotals;
using AgcDriver::Graphics::Require;
using ShaderRecompiler::ShaderStage;

constexpr std::uint32_t Threads = 1024;
constexpr std::size_t HeapBytes = std::size_t{4} << 20u;
constexpr std::size_t ElementBytes = std::size_t{64} << 10u;
constexpr std::size_t OutputBytes = std::size_t{32} << 10u;
constexpr std::size_t ElementOffset = std::size_t{1} << 20u;
constexpr std::size_t OutputOffset = std::size_t{2} << 20u;
constexpr std::size_t StoresBeside = 8192;
constexpr std::uint32_t Marker = 0x5a000000u;
constexpr std::uint32_t Background = 0x77777777u;

alignas(256) constexpr std::array<std::uint32_t, 22> ReadStoreReadCode{
    0x34020082,
    0xe0301000, 0x80000401,
    0xbf8c3f70,
    0xe0701000, 0x80010401,
    0x380402ff, Marker,
    0xdc708000, 0x00080201,
    0xbbfd0000,
    0xe0305000, 0x80000501,
    0xbf8c3f70,
    0x4a0602ff, 0x00001000,
    0xe0701000, 0x80010503,
    0xbf810000, 0xbf9f0000, 0xbf9f0000, 0xbf9f0000};

alignas(256) constexpr std::array<std::uint32_t, 8> AtomicCode{
    0x34020082,
    0x380402ff, Marker,
    0xe0c81000, 0x80000201,
    0xdc708000, 0x00080201,
    0xbf810000};

class Heap {
public:
    Heap() {
#ifdef _WIN32
        block = static_cast<std::uint32_t*>(VirtualAlloc(nullptr, HeapBytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
        block = static_cast<std::uint32_t*>(std::aligned_alloc(65536, HeapBytes));
#endif
        Require(block != nullptr, "implied writes: cannot allocate the test heap");
        GuestAllocations::Mutation().Add(block, HeapBytes, true, true, true);
    }

    ~Heap() {
        GuestAllocations::Mutation().Remove(block);
#ifdef _WIN32
        VirtualFree(block, 0, MEM_RELEASE);
#else
        std::free(block);
#endif
    }

    Heap(const Heap&) = delete;
    Heap& operator=(const Heap&) = delete;

    std::uint64_t Address(std::size_t offset) const { return reinterpret_cast<std::uintptr_t>(block) + offset; }

    void Fill(std::uint32_t seed) const {
        std::fill(block, block + HeapBytes / 4u, Background);
        for (std::size_t index = 0; index <= ElementBytes / 4u; ++index) block[ElementOffset / 4u + index] = seed + static_cast<std::uint32_t>(index);
    }

    std::vector<std::uint32_t> Contents() const { return {block, block + HeapBytes / 4u}; }

private:
    std::uint32_t* block = nullptr;
};

std::array<std::uint32_t, 4> Descriptor(std::uint64_t address, std::size_t bytes) {
    return {static_cast<std::uint32_t>(address), static_cast<std::uint32_t>((address >> 32u) & 0xffffu), static_cast<std::uint32_t>(bytes), 0x31016facu};
}

std::vector<std::uint32_t> UserData(std::uint64_t element, std::uint64_t output, std::size_t outputBytes, std::uint64_t stores) {
    std::vector<std::uint32_t> words;
    const auto in = Descriptor(element, ElementBytes);
    const auto out = Descriptor(output, outputBytes);
    words.insert(words.end(), in.begin(), in.end());
    words.insert(words.end(), out.begin(), out.end());
    words.push_back(static_cast<std::uint32_t>(stores));
    words.push_back(static_cast<std::uint32_t>(stores >> 32u));
    return words;
}

ShaderRecompiler::RecompileResult Compile(AgcDriver::VulkanDevice& device, std::span<const std::uint32_t> code, const std::vector<std::uint32_t>& userData) {
    const std::array<ShaderRecompiler::MemoryRegion, 1> regions{{{reinterpret_cast<std::uintptr_t>(code.data()), std::as_bytes(code)}}};
    const ShaderRecompiler::ShaderComputeStageInfo compute{{Threads, 1, 1}, 0, {false, false, false}, false, 1};
    ShaderRecompiler::RecompileRequest request{
        {ShaderStage::Compute, reinterpret_cast<std::uintptr_t>(code.data()), code, 0, {}},
        {32, 0, userData, compute, std::nullopt, std::nullopt, regions},
        device.Target(),
        {0, 0, 0, 128}
    };
    request.useCache = false;
    return ShaderRecompiler::Recompile(request);
}

ImpliedWriteCounters Run(AgcDriver::VulkanDevice& device, std::span<const std::uint32_t> code, const std::vector<std::uint32_t>& userData) {
    const auto program = Compile(device, code, userData);
    const auto before = ImpliedWriteTotals();
    device.Dispatch(program, 1, 1, 1, {}, reinterpret_cast<std::uintptr_t>(code.data()));
    device.WaitIdle();
    auto used = ImpliedWriteTotals();
    for (std::size_t index = 0; index < used.implied.size(); ++index) {
        used.implied[index].elements -= before.implied[index].elements;
        used.implied[index].bytes -= before.implied[index].bytes;
    }
    used.declaredStaged.elements -= before.declaredStaged.elements;
    used.declaredStaged.bytes -= before.declaredStaged.bytes;
    return used;
}

const char* Name(std::size_t outcome) {
    constexpr std::array<const char*, AgcDriver::Graphics::ImpliedWriteCount> names{"in place", "not stageable", "joined with a declared write", "misaligned", "read-only memory", "below the minimum", "switched off"};
    return names[outcome];
}

void RequireOutcome(const ImpliedWriteCounters& used, ImpliedWrite expected, std::uint64_t elements, std::uint64_t bytes, std::uint64_t declaredBytes, const std::string& what) {
    for (std::size_t index = 0; index < used.implied.size(); ++index) {
        const bool wanted = index == static_cast<std::size_t>(expected);
        const auto& actual = used.implied[index];
        Require(actual.elements == (wanted ? elements : 0u) && actual.bytes == (wanted ? bytes : 0u), "implied writes: " + what + " counted " + std::to_string(actual.elements) + " elements, " + std::to_string(actual.bytes) + " bytes as '" + Name(index) + "', expected " + std::to_string(wanted ? elements : 0u) + " elements, " + std::to_string(wanted ? bytes : 0u) + " bytes");
    }
    Require(used.declaredStaged.elements == (declaredBytes != 0 ? 1u : 0u) && used.declaredStaged.bytes == declaredBytes, "implied writes: " + what + " staged " + std::to_string(used.declaredStaged.elements) + " declared writes, " + std::to_string(used.declaredStaged.bytes) + " bytes, expected " + std::to_string(declaredBytes) + " bytes");
}

void RequireContents(const Heap& heap, const std::vector<std::uint32_t>& expected, const std::string& what) {
    const auto actual = heap.Contents();
    for (std::size_t index = 0; index < expected.size(); ++index) {
        if (actual[index] == expected[index]) continue;
        char text[256];
        std::snprintf(text, sizeof(text), "implied writes: %s left 0x%08x at heap offset 0x%zx, expected 0x%08x", what.c_str(), actual[index], index * 4u, expected[index]);
        throw std::runtime_error(text);
    }
}

std::uint32_t Stored(std::uint32_t thread) {
    return Marker | (thread * 4u);
}

void ReadStoreRead(AgcDriver::VulkanDevice& device, const Heap& heap, std::size_t misalignment, std::size_t storeOffset, std::uint32_t seed, ImpliedWrite expected, const std::string& what) {
    heap.Fill(seed);
    auto contents = heap.Contents();
    const auto element = ElementOffset + misalignment;
    for (std::uint32_t thread = 0; thread < Threads; ++thread) {
        const auto read = contents[element / 4u + thread];
        contents[OutputOffset / 4u + thread] = read;
        contents[OutputOffset / 4u + Threads + thread] = storeOffset == 0 ? Stored(thread) : read;
        contents[(element + storeOffset) / 4u + thread] = Stored(thread);
    }
    const auto used = Run(device, ReadStoreReadCode, UserData(heap.Address(element), heap.Address(OutputOffset), OutputBytes, heap.Address(element + storeOffset)));
    RequireContents(heap, contents, what);
    RequireOutcome(used, expected, 1, ElementBytes, OutputBytes, what);
}

void JoinedWithDeclaredWrite(AgcDriver::VulkanDevice& device, const Heap& heap) {
    heap.Fill(0x90000u);
    auto contents = heap.Contents();
    const auto output = ElementOffset + ElementBytes / 2u;
    for (std::uint32_t thread = 0; thread < Threads; ++thread) {
        const auto read = contents[ElementOffset / 4u + thread];
        contents[output / 4u + thread] = read;
        contents[output / 4u + Threads + thread] = read;
        contents[(ElementOffset + StoresBeside) / 4u + thread] = Stored(thread);
    }
    const std::string what = "an element overlapping one the shader declares as written";
    const auto used = Run(device, ReadStoreReadCode, UserData(heap.Address(ElementOffset), heap.Address(output), ElementBytes, heap.Address(ElementOffset + StoresBeside)));
    RequireContents(heap, contents, what);
    RequireOutcome(used, ImpliedWrite::DeclaredWrite, 2, ElementBytes + ElementBytes / 2u, 0, what);
}

void AtomicElement(AgcDriver::VulkanDevice& device, const Heap& heap) {
    heap.Fill(0xa0000u);
    auto contents = heap.Contents();
    for (std::uint32_t thread = 0; thread < Threads; ++thread) {
        contents[ElementOffset / 4u + thread] += Stored(thread);
        contents[(ElementOffset + StoresBeside) / 4u + thread] = Stored(thread);
    }
    const std::string what = "an element updated atomically";
    const auto used = Run(device, AtomicCode, UserData(heap.Address(ElementOffset), heap.Address(OutputOffset), OutputBytes, heap.Address(ElementOffset + StoresBeside)));
    RequireContents(heap, contents, what);
    RequireOutcome(used, ImpliedWrite::Count, 0, 0, ElementBytes, what);
}

}

int main() {
    try {
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        const auto context = AgcDriver::VulkanDeviceTestAccess::ContextOf(*device);
        if (context.hostImportAlignment == 0 || !context.bufferDeviceAddress) {
            std::puts("skipped, host imports are unavailable: nothing is bound in place");
            return VulkanTestSkipped;
        }
        const char* setting = std::getenv("APS5_IMPLIED_WRITES_IN_PLACE");
        const auto minimum = setting != nullptr ? std::strtoull(setting, nullptr, 10) << 10u : 0ull;
        const auto aligned = minimum == 0 ? ImpliedWrite::SwitchedOff : ElementBytes < minimum ? ImpliedWrite::BelowMinimum : ImpliedWrite::InPlace;
        const auto misaligned = minimum == 0 ? ImpliedWrite::SwitchedOff : ImpliedWrite::Misaligned;
        {
            const Heap heap;
            for (std::uint32_t use = 0; use < 3; ++use) ReadStoreRead(*device, heap, 0, StoresBeside, 0x10000u * (use + 1u), aligned, "use " + std::to_string(use) + " of an element with stores beside the bytes it reads");
            for (std::uint32_t use = 0; use < 3; ++use) ReadStoreRead(*device, heap, 0, 0, 0x40000u * (use + 1u), aligned, "use " + std::to_string(use) + " of an element with stores over the bytes it reads");
            if (context.limits.minStorageBufferOffsetAlignment > 4) ReadStoreRead(*device, heap, 4, StoresBeside, 0x50000u, misaligned, "an element off the storage buffer offset alignment");
            JoinedWithDeclaredWrite(*device, heap);
            AtomicElement(*device, heap);
        }
        if (aligned == ImpliedWrite::InPlace && std::getenv("APS5_VERIFY_IMPLIED_WRITES_IN_PLACE") != nullptr) Require(ImpliedWriteTotals().verified != 0, "implied writes: no build verified the address table of an element bound in place");
        std::printf("implied writes in place tests passed (minimum %llu KiB)\n", minimum >> 10u);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
