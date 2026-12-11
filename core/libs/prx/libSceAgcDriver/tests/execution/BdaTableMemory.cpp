#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/BdaResources.hpp"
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
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace AgcDriver {

struct VulkanDeviceTestAccess {
    static Graphics::Context ContextOf(const VulkanDevice& device) { return device.graphicsContext(); }
};

}

namespace {

using AgcDriver::Graphics::BdaResources;
using AgcDriver::Graphics::GuestBufferMemory;
using AgcDriver::Graphics::Require;
using ShaderRecompiler::ShaderStage;
using Fault = BdaResources::TableMemoryFault;
using Range = ShaderRecompiler::BdaAbi::Range;

constexpr std::uint32_t Threads = 64;
constexpr std::size_t Piece = 65536;
constexpr std::size_t Pieces = 24;
constexpr std::uint32_t InputDwords = 1024;
constexpr std::uint32_t Fill = 0xcdcdcdcdu;
constexpr std::uint32_t OutputBase = 0x8000;
constexpr std::uint32_t OutputDwords = 8;

alignas(256) constexpr std::array<std::uint32_t, 33> Code{
    0x34040082, 0x34060085, 0x4a0606ff, OutputBase,
    0xdc308010, 0x04000002, 0xdc308014, 0x05000002, 0xdc308018, 0x06000002,
    0xdc308403, 0x07000002,
    0xf4000100, 0xfa000203, 0xf4000140, 0xfa0002f6,
    0xbf8c3f70, 0xbf8cc07f, 0x7e100204, 0x7e120205,
    0xdc708000, 0x00000403, 0xdc708004, 0x00000503, 0xdc708008, 0x00000603, 0xdc70800c, 0x00000703,
    0xdc708010, 0x00000803, 0xdc708014, 0x00000903, 0xbf810000};

class GuestPieces {
public:
    GuestPieces() {
#ifdef _WIN32
        data = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, Piece * Pieces, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
        data = static_cast<std::uint8_t*>(std::aligned_alloc(Piece, Piece * Pieces));
#endif
        Require(data != nullptr, "BDA table memory: cannot allocate guest pieces");
    }

    ~GuestPieces() {
        for (std::size_t index = 0; index < Pieces; ++index) {
            if (registered[index]) GuestAllocations::Mutation().Remove(At(index));
        }
#ifdef _WIN32
        VirtualFree(data, 0, MEM_RELEASE);
#else
        std::free(data);
#endif
    }

    GuestPieces(const GuestPieces&) = delete;
    GuestPieces& operator=(const GuestPieces&) = delete;

    std::uint8_t* At(std::size_t index) const { return data + index * Piece; }
    std::uint64_t Address(std::size_t index) const { return reinterpret_cast<std::uintptr_t>(At(index)); }

    void Add(std::size_t index) {
        GuestAllocations::Mutation().Add(At(index), Piece, true, true, true);
        registered[index] = true;
    }

    void Remove(std::size_t index) {
        GuestAllocations::Mutation().Remove(At(index));
        registered[index] = false;
    }

private:
    std::uint8_t* data = nullptr;
    bool registered[Pieces]{};
};

std::string Hex(std::uint32_t value) {
    char text[16];
    std::snprintf(text, sizeof(text), "0x%08x", value);
    return text;
}

std::vector<std::uint32_t> Initial() {
    std::vector<std::uint32_t> memory(Piece / 4u, Fill);
    for (std::uint32_t dword = 0; dword < InputDwords; ++dword) memory[dword] = 0x61000000u + dword * 0x00010307u;
    return memory;
}

std::uint32_t Bytes(const std::vector<std::uint32_t>& memory, std::uint32_t address) {
    std::uint32_t value = 0;
    for (std::uint32_t byte = 0; byte < 4u; ++byte) {
        const std::uint32_t at = address + byte;
        value |= ((memory[at / 4u] >> (at % 4u * 8u)) & 0xffu) << (byte * 8u);
    }
    return value;
}

std::vector<std::uint32_t> Expected() {
    const auto initial = Initial();
    auto memory = initial;
    for (std::uint32_t tid = 0; tid < Threads; ++tid) {
        auto* out = &memory[OutputBase / 4u + tid * OutputDwords];
        out[0] = Bytes(initial, tid * 4u + 0x10u);
        out[1] = Bytes(initial, tid * 4u + 0x14u);
        out[2] = Bytes(initial, tid * 4u + 0x18u);
        out[3] = Bytes(initial, tid * 4u + 0x403u);
        out[4] = Bytes(initial, 0x200u);
        out[5] = Bytes(initial, 0x2f4u);
    }
    return memory;
}

ShaderRecompiler::RecompileResult Recompile(std::uint32_t waveSize, std::span<const std::uint32_t> userData, std::span<const std::byte> guest, const ShaderRecompiler::SpirvTarget& target) {
    const std::span<const std::uint32_t> code(Code);
    const std::array<ShaderRecompiler::MemoryRegion, 2> regions{{{reinterpret_cast<std::uintptr_t>(code.data()), std::as_bytes(code)}, {reinterpret_cast<std::uintptr_t>(guest.data()), guest}}};
    const ShaderRecompiler::ShaderComputeStageInfo compute{{Threads, 1, 1}, 0, {false, false, false}, false, 1};
    ShaderRecompiler::RecompileRequest request{
        {ShaderStage::Compute, reinterpret_cast<std::uintptr_t>(code.data()), code, 0, {}},
        {waveSize, 0, userData, compute, std::nullopt, std::nullopt, regions},
        target,
        {0, 0, 0, 128}
    };
    request.useCache = false;
    return ShaderRecompiler::Recompile(request);
}

struct Built {
    std::unique_ptr<GuestBufferMemory> memory;
    std::unique_ptr<BdaResources> bda;
};

Built Build(const AgcDriver::Graphics::Context& context, bool expectDevice, const std::string& what) {
    std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
    Built built{std::make_unique<GuestBufferMemory>(context), nullptr};
    built.memory->AcquireRegistered();
    built.memory->Upload(true);
    const auto before = BdaResources::TableMemoryCounters();
    built.bda = std::make_unique<BdaResources>(context, *built.memory);
    const auto made = BdaResources::TableMemoryCounters();
    const auto ranges = built.memory->AddressRanges();
    const auto bytes = built.bda->TableBytes();
    const auto read = BdaResources::TableMemoryCounters();
    Require(built.bda->TableBytes().data() == bytes.data() && BdaResources::TableMemoryCounters().cpuCopyBytes == read.cpuCopyBytes, "BDA table memory: " + what + " copied its table again for a second read");
    if (made.deviceMade != before.deviceMade) {
        const char* direct = std::getenv("APS5_BDA_TABLE_DIRECT_WRITE");
        const bool cheap = AgcDriver::Graphics::CheapComputePrepare() || (direct != nullptr && direct[0] != '\0' && direct[0] != '0');
        Require(made.cpuCopyBytes - before.cpuCopyBytes == (cheap ? 0u : bytes.size()), "BDA table memory: " + what + (cheap ? " made a CPU copy of a new device-local table with APS5_CHEAP_COMPUTE_PREPARE" : " made no CPU copy of a new device-local table"));
        Require(read.cpuCopyBytes - made.cpuCopyBytes == (cheap ? bytes.size() : 0u), "BDA table memory: " + what + (cheap ? " did not copy its device-local table on the first read" : " copied its device-local table again on the first read"));
    }
    const ShaderRecompiler::BdaAbi::Header header{ShaderRecompiler::BdaAbi::Version, static_cast<std::uint32_t>(ranges.size()), sizeof(Range), 0};
    Require(!ranges.empty() && bytes.size() == sizeof(header) + ranges.size() * sizeof(Range) && built.bda->Table().range == bytes.size(), "BDA table memory: " + what + " has a table of another size than its ranges");
    Require(std::memcmp(bytes.data(), &header, sizeof(header)) == 0 && std::memcmp(bytes.data() + sizeof(header), ranges.data(), ranges.size() * sizeof(Range)) == 0, "BDA table memory: " + what + " has a table other than its ranges");
    Require(built.bda->TableGuardCurrent(context.device, ranges), "BDA table memory: " + what + " has a table that is not current");
    Require(built.bda->TableInDeviceMemory() == expectDevice, "BDA table memory: " + what + (expectDevice ? " has its table in host memory" : " has its table in device memory"));
    return built;
}

void Release(Built& built) {
    std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
    built.bda.reset();
    built.memory->WriteBack();
    built.memory.reset();
}

bool Serves(const Built& built, std::uint64_t address) {
    const auto bytes = built.bda->TableBytes().subspan(sizeof(ShaderRecompiler::BdaAbi::Header));
    for (std::size_t offset = 0; offset < bytes.size(); offset += sizeof(Range)) {
        Range range;
        std::memcpy(&range, bytes.data() + offset, sizeof(range));
        if (range.begin <= address && address + Piece <= range.end) return true;
    }
    return false;
}

void Dispatch(AgcDriver::VulkanDevice& device, const GuestPieces& pieces, std::size_t piece, const std::string& what) {
    const auto initial = Initial();
    std::memcpy(pieces.At(piece), initial.data(), Piece);
    const auto address = pieces.Address(piece);
    const std::vector<std::uint32_t> userData{static_cast<std::uint32_t>(address), static_cast<std::uint32_t>(address >> 32u)};
    const auto result = Recompile(32, userData, std::span<const std::byte>(reinterpret_cast<const std::byte*>(pieces.At(piece)), InputDwords * sizeof(std::uint32_t)), device.Target());
    device.Dispatch(result, 1, 1, 1, {}, reinterpret_cast<std::uintptr_t>(Code.data()));
    device.WaitIdle();
    std::vector<std::uint32_t> memory(Piece / 4u);
    std::memcpy(memory.data(), pieces.At(piece), Piece);
    const auto expected = Expected();
    for (std::size_t dword = 0; dword < memory.size(); ++dword) {
        Require(memory[dword] == expected[dword], "BDA table memory: " + what + " left " + Hex(memory[dword]) + " at byte " + std::to_string(dword * 4u) + ", expected " + Hex(expected[dword]));
    }
}

void Scenario(AgcDriver::VulkanDevice& device, const AgcDriver::Graphics::Context& context, GuestPieces& pieces, std::size_t first, Fault fault, bool on, bool available, const std::string& what) {
    BdaResources::SetTableMemoryFault(fault);
    const bool expectDevice = on && available && fault == Fault::None;
    const auto before = BdaResources::TableMemoryCounters();
    pieces.Add(first);
    pieces.Add(first + 2);
    auto built = Build(context, expectDevice, what);
    Require(Serves(built, pieces.Address(first)) && Serves(built, pieces.Address(first + 2)), "BDA table memory: " + what + " does not serve its ranges");
    auto again = Build(context, expectDevice, what + " built again");
    Require(again.bda->Table().buffer == built.bda->Table().buffer, "BDA table memory: " + what + " built twice does not share its table");
    const auto held = BdaResources::TableMemoryCounters();
    Require(held.deviceTables - before.deviceTables == (expectDevice ? 1u : 0u) && held.hostTables - before.hostTables == (expectDevice ? 0u : 1u), "BDA table memory: " + what + " is not counted as one live table in its memory");
    Require((expectDevice ? held.deviceBytes - before.deviceBytes : held.hostBytes - before.hostBytes) == built.bda->Table().range, "BDA table memory: " + what + " is not counted with its bytes");
    Require(held.unavailable - before.unavailable == (on && (fault == Fault::NoType || !available) ? 1u : 0u) && held.refused - before.refused == (on && available && fault == Fault::NoHeadroom ? 1u : 0u) && held.failed - before.failed == (on && available && fault == Fault::AllocationFails ? 1u : 0u), "BDA table memory: " + what + " counted another reason for its memory");
    Dispatch(device, pieces, first, what);

    Release(again);
    pieces.Add(first + 4);
    auto grown = Build(context, expectDevice, what + " with a range added");
    Require(Serves(grown, pieces.Address(first)) && Serves(grown, pieces.Address(first + 4)) && !Serves(built, pieces.Address(first + 4)), "BDA table memory: " + what + " did not get a table of its own for an added range");
    if (on && available && (fault == Fault::NoHeadroom || fault == Fault::AllocationFails)) {
        const auto paused = BdaResources::TableMemoryCounters();
        Require(paused.failed + paused.refused > held.failed + held.refused, "BDA table memory: " + what + " made another table without counting its reason");
    }
    Dispatch(device, pieces, first + 4, what + " with a range added");
    Release(grown);
    Release(built);

    pieces.Remove(first + 2);
    auto shrunk = Build(context, expectDevice, what + " with a range removed");
    Require(Serves(shrunk, pieces.Address(first)) && !Serves(shrunk, pieces.Address(first + 2)), "BDA table memory: " + what + " still serves a removed range");
    Dispatch(device, pieces, first, what + " with a range removed");
    Release(shrunk);
    pieces.Remove(first);
    pieces.Remove(first + 4);
}

}

int main() {
    try {
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        const auto context = AgcDriver::VulkanDeviceTestAccess::ContextOf(*device);
        if (context.hostImportAlignment == 0) {
            std::puts("skipped, the device does not import guest memory");
            return VulkanTestSkipped;
        }
        constexpr VkMemoryPropertyFlags wanted = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const bool available = std::any_of(context.memory.memoryTypes, context.memory.memoryTypes + context.memory.memoryTypeCount, [](const VkMemoryType& type) { return (type.propertyFlags & wanted) == wanted; });
        const char* setting = std::getenv("APS5_BDA_TABLE_DEVICE_LOCAL");
        const bool on = setting != nullptr && setting[0] != '\0' && setting[0] != '0';
        GuestPieces pieces;
        Scenario(*device, context, pieces, 0, Fault::None, on, available, "a table");
        Scenario(*device, context, pieces, 1, Fault::NoType, on, available, "a table without a memory type");
        Scenario(*device, context, pieces, 8, Fault::NoHeadroom, on, available, "a table without headroom");
        Scenario(*device, context, pieces, 9, Fault::AllocationFails, on, available, "a table whose allocation fails");
        Scenario(*device, context, pieces, 16, Fault::None, on, available, "a table after the failures");
        std::printf("BDA table memory tests passed (switch %s, device-local host-visible memory %s, APS5_CHEAP_COMPUTE_PREPARE %s)\n", on ? "on" : "off", available ? "available" : "missing", AgcDriver::Graphics::CheapComputePrepare() ? "on" : "off");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
