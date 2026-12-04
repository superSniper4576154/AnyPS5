#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestBufferMemory.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "VulkanTestDevice.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <string>
#include <vector>

namespace AgcDriver {

struct VulkanDeviceTestAccess {
    static Graphics::Context ContextOf(const VulkanDevice& device) { return device.graphicsContext(); }
};

}

namespace {

using AgcDriver::Graphics::GuestBufferMemory;
using AgcDriver::Graphics::Require;

constexpr std::size_t Group = 65536;
constexpr std::size_t Page = 4096;

struct Shape {
    std::size_t groups = 64;
    std::size_t perGroup = 8;
    std::size_t steps = 8;
};

class Heap {
public:
    explicit Heap(const Shape& shape) : shape(shape), piece(Group / shape.perGroup) {
        const auto bytes = shape.groups * 2 * Group;
#ifdef _WIN32
        base = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
        base = static_cast<std::uint8_t*>(std::aligned_alloc(Group, bytes));
#endif
        Require(base != nullptr, "address space churn: cannot allocate the guest heap");
        GuestAllocations::Mutation mutation;
        for (std::size_t group = 0; group < shape.groups; ++group) {
            std::memset(base + group * 2 * Group, static_cast<int>(group & 0xffu), Group);
            for (std::size_t index = 0; index < shape.perGroup; ++index) mutation.Add(At(group, index), piece, true, true, true);
        }
        mutation.Add(Spare(), piece, true, true, false);
    }
    ~Heap() {
        {
            GuestAllocations::Mutation mutation;
            for (std::size_t group = 0; group < shape.groups; ++group) {
                for (std::size_t index = 0; index < shape.perGroup; ++index) mutation.Remove(At(group, index));
            }
            mutation.Remove(Spare());
        }
#ifdef _WIN32
        VirtualFree(base, 0, MEM_RELEASE);
#else
        std::free(base);
#endif
    }
    Heap(const Heap&) = delete;
    Heap& operator=(const Heap&) = delete;
    std::uint8_t* At(std::size_t group, std::size_t index) const { return base + group * 2 * Group + index * piece; }
    std::uint8_t* Spare() const { return base + Group; }
    std::uint64_t Address(std::size_t group, std::size_t index) const { return reinterpret_cast<std::uint64_t>(At(group, index)); }
    std::size_t Piece() const { return piece; }

private:
    Shape shape;
    std::size_t piece;
    std::uint8_t* base = nullptr;
};

double Milliseconds(std::chrono::steady_clock::time_point from) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
}

struct Series {
    std::vector<double> values;
    void Add(double value) { values.push_back(value); }
    double Median() {
        if (values.empty()) return 0;
        std::sort(values.begin(), values.end());
        return values[values.size() / 2];
    }
    double Largest() const { return values.empty() ? 0 : *std::max_element(values.begin(), values.end()); }
};

struct Timings {
    Series acquire;
    Series imports;
    Series upload;
};

bool Serves(const GuestBufferMemory& memory, std::uint64_t address, std::size_t bytes) {
    auto cursor = address;
    for (const auto& range : memory.AddressRanges()) {
        if (range.end <= cursor || range.begin > cursor) continue;
        cursor = range.end;
        if (cursor >= address + bytes) return true;
    }
    return false;
}

void Build(const AgcDriver::Graphics::Context& context, Timings& timings, std::uint64_t address, std::size_t bytes, bool served) {
    std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
    GuestBufferMemory memory(context);
    const auto importUs = AgcDriver::Graphics::IncrementalSpaceCounters().importUs;
    auto start = std::chrono::steady_clock::now();
    memory.AcquireRegistered();
    timings.acquire.Add(Milliseconds(start));
    timings.imports.Add(static_cast<double>(AgcDriver::Graphics::IncrementalSpaceCounters().importUs - importUs) / 1000.0);
    start = std::chrono::steady_clock::now();
    memory.Upload(true);
    timings.upload.Add(Milliseconds(start));
    Require(Serves(memory, address, bytes) == served, served ? "address space churn: a registered range is not served" : "address space churn: a freed range is still served");
    memory.WriteBack();
}

double Descriptor(const AgcDriver::Graphics::Context& context, std::uint64_t address, std::size_t bytes) {
    std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
    GuestBufferMemory memory(context);
    memory.AddReadable(address, bytes);
    const auto start = std::chrono::steady_clock::now();
    memory.Upload(false);
    const auto elapsed = Milliseconds(start);
    std::uint32_t adjustment = 0;
    Require(memory.Descriptor(address, bytes, adjustment).buffer != VK_NULL_HANDLE, "address space churn: a descriptor upload bound nothing");
    memory.WriteBack();
    return elapsed;
}

void Run(const AgcDriver::Graphics::Context& context, const Shape& shape) {
    Heap heap(shape);
    Timings first;
    Build(context, first, heap.Address(0, 0), heap.Piece(), true);
    Timings again;
    for (int round = 0; round < 3; ++round) Build(context, again, heap.Address(0, 0), heap.Piece(), true);
    Timings freed;
    Timings mapped;
    Timings unrelated;
    Series bumped;
    Series quiet;
    Series mutation;
    const auto changeSpare = [&] {
        GuestAllocations::Mutation().Remove(heap.Spare());
        GuestAllocations::Mutation().Add(heap.Spare(), heap.Piece(), true, true, false);
    };
    for (std::size_t step = 0; step < shape.steps; ++step) {
        const auto group = (step * 7919 + 1) % shape.groups;
        const auto together = std::max<std::size_t>(1, Page / heap.Piece());
        const auto index = step * together % shape.perGroup;
        auto start = std::chrono::steady_clock::now();
        for (std::size_t piece = index; piece < index + together; ++piece) GuestAllocations::Mutation().Remove(heap.At(group, piece));
        mutation.Add(Milliseconds(start));
        Build(context, freed, heap.Address(group, index), heap.Piece(), false);
        start = std::chrono::steady_clock::now();
        for (std::size_t piece = index; piece < index + together; ++piece) GuestAllocations::Mutation().Add(heap.At(group, piece), heap.Piece(), true, true, true);
        mutation.Add(Milliseconds(start));
        Build(context, mapped, heap.Address(group, index), heap.Piece(), true);
        changeSpare();
        Build(context, unrelated, heap.Address(group, index), heap.Piece(), true);
        changeSpare();
        const auto other = (group + 1) % shape.groups;
        bumped.Add(Descriptor(context, heap.Address(other, 0), heap.Piece()));
        quiet.Add(Descriptor(context, heap.Address(other, 0), heap.Piece()));
    }
    const auto report = [](const char* name, Series& series) { std::printf("  %-44s median %9.3f ms, largest %9.3f ms\n", name, series.Median(), series.Largest()); };
    std::printf("%zu ranges in %zu runs of %zu KiB, %zu steps\n", shape.groups * shape.perGroup, shape.groups, Group / 1024, shape.steps);
    report("first build", first.acquire);
    report("build in an unchanged registry", again.acquire);
    report("  its upload", again.upload);
    report("build after a free in the space", freed.acquire);
    if (AgcDriver::Graphics::IncrementalAddressSpace()) report("  of it creating imports", freed.imports);
    report("  its upload", freed.upload);
    report("build after an allocation in the space", mapped.acquire);
    if (AgcDriver::Graphics::IncrementalAddressSpace()) report("  of it creating imports", mapped.imports);
    report("  its upload", mapped.upload);
    report("build after a CPU-only change", unrelated.acquire);
    report("  its upload", unrelated.upload);
    report("descriptor upload after a CPU-only change", bumped);
    report("descriptor upload in an unchanged registry", quiet);
    report("guest free or allocation", mutation);
    std::fflush(stdout);
}

}

int main(int argc, char** argv) {
    try {
        Shape shape;
        if (argc > 1) shape.groups = std::strtoull(argv[1], nullptr, 10);
        if (argc > 2) shape.perGroup = std::strtoull(argv[2], nullptr, 10);
        if (argc > 3) shape.steps = std::strtoull(argv[3], nullptr, 10);
        Require(shape.groups >= 2 && shape.steps != 0 && shape.perGroup != 0 && Group % shape.perGroup == 0, "usage: address_space_churn [runs] [ranges per run] [steps]");
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        const auto context = AgcDriver::VulkanDeviceTestAccess::ContextOf(*device);
        if (context.hostImportAlignment == 0) {
            std::puts("skipped, the device does not import guest memory");
            return VulkanTestSkipped;
        }
        Run(context, shape);
        std::puts("address space churn passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
