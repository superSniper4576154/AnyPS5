#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Draw.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "Recompiler.hpp"
#include "VulkanTestDevice.hpp"
#ifdef _WIN32
#include <windows.h>
#endif
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <vector>

namespace {

using AgcDriver::Graphics::Require;
using ShaderRecompiler::ShaderStage;

constexpr std::uint32_t CaseBytes = 32u;
constexpr std::uint32_t MaxCases = 160u;
constexpr std::size_t Wave32Chunk = 16u;
constexpr std::size_t Wave64Chunk = 8u;
constexpr std::uint32_t NullOffset = 0x7du;
constexpr std::uint32_t DataRegister = 16u;
constexpr std::uint32_t Filler = 0x5a5a5a5au;
constexpr std::uint32_t Sentinel = 0xc0ffee00u;

constexpr std::size_t OutputBytes = 64u * 1024u;
static_assert(MaxCases * CaseBytes <= OutputBytes);
std::span<std::uint32_t> Output;
alignas(256) std::array<std::uint32_t, MaxCases * 16u + 16u> Code{};

class GuestBlock {
public:
    GuestBlock() {
#ifdef _WIN32
        block = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, OutputBytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
        block = static_cast<std::uint8_t*>(std::aligned_alloc(OutputBytes, OutputBytes));
#endif
        Require(block != nullptr, "smem atomic operations: cannot allocate the guest block");
        GuestAllocations::Mutation().Add(block, OutputBytes, true, true, true);
    }

    ~GuestBlock() {
        GuestAllocations::Mutation().Remove(block);
#ifdef _WIN32
        VirtualFree(block, 0, MEM_RELEASE);
#else
        std::free(block);
#endif
    }

    GuestBlock(const GuestBlock&) = delete;
    GuestBlock& operator=(const GuestBlock&) = delete;

    std::span<std::uint32_t> Words() { return {reinterpret_cast<std::uint32_t*>(block), OutputBytes / 4u}; }

private:
    std::uint8_t* block = nullptr;
};

enum class Operation { Swap, CmpSwap, Add, Sub, SMin, UMin, SMax, UMax, And, Or, Xor, Inc, Dec };

constexpr std::array<Operation, 13> Operations{
    Operation::Swap, Operation::CmpSwap, Operation::Add, Operation::Sub, Operation::SMin, Operation::UMin, Operation::SMax,
    Operation::UMax, Operation::And, Operation::Or, Operation::Xor, Operation::Inc, Operation::Dec,
};

struct Case {
    std::uint32_t opcode;
    Operation operation;
    bool wide;
    bool raw;
    bool glc;
    std::uint64_t memory;
    std::uint64_t data;
    std::uint64_t compare;
};

std::uint64_t Mask(bool wide) {
    return wide ? ~0ull : 0xffffffffull;
}

std::int64_t Signed(std::uint64_t value, bool wide) {
    return wide ? static_cast<std::int64_t>(value) : static_cast<std::int64_t>(static_cast<std::int32_t>(static_cast<std::uint32_t>(value)));
}

std::uint64_t Apply(const Case& test) {
    const std::uint64_t mask = Mask(test.wide);
    const std::uint64_t m = test.memory & mask;
    const std::uint64_t d = test.data & mask;
    switch (test.operation) {
        case Operation::Swap: return d;
        case Operation::CmpSwap: return m == (test.compare & mask) ? d : m;
        case Operation::Add: return (m + d) & mask;
        case Operation::Sub: return (m - d) & mask;
        case Operation::SMin: return Signed(m, test.wide) < Signed(d, test.wide) ? m : d;
        case Operation::UMin: return std::min(m, d);
        case Operation::SMax: return Signed(m, test.wide) > Signed(d, test.wide) ? m : d;
        case Operation::UMax: return std::max(m, d);
        case Operation::And: return m & d;
        case Operation::Or: return m | d;
        case Operation::Xor: return m ^ d;
        case Operation::Inc: return m >= d ? 0u : (m + 1u) & mask;
        case Operation::Dec: return (m == 0u || m > d) ? d : m - 1u;
    }
    return m;
}

struct Values {
    std::uint64_t memory;
    std::uint64_t data;
    std::uint64_t compare;
};

std::vector<Values> ValuesFor(Operation operation, bool wide) {
    const std::uint64_t top = wide ? 0x8000000000000000ull : 0x80000000ull;
    const std::uint64_t minusTwo = wide ? ~1ull : 0xfffffffeull;
    switch (operation) {
        case Operation::Swap: return {{wide ? 0x0123456789abcdefull : 0x01234567u, wide ? 0xfedcba9876543210ull : 0x89abcdefu, 0u}};
        case Operation::CmpSwap:
            return {{wide ? 0x1111000022220000ull : 0x1111u, wide ? 0x3333000044440000ull : 0x2222u, wide ? 0x1111000022220000ull : 0x1111u},
                    {wide ? 0x1111000022220000ull : 0x1111u, wide ? 0x3333000044440000ull : 0x2222u, wide ? 0x1111000022220001ull : 0x1112u},
                    {wide ? 0x1111000022220000ull : 0x1111u, wide ? 0x3333000044440000ull : 0x2222u, wide ? 0x0000000022220000ull : 0x11110000u}};
        case Operation::Add: return {{wide ? 0x00000000ffffffffull : 0xfffffff0u, wide ? 1u : 0x20u, 0u}, {Mask(wide), 2u, 0u}};
        case Operation::Sub: return {{5u, 7u, 0u}, {wide ? 0x0000000100000000ull : 0x10000u, 1u, 0u}};
        case Operation::SMin:
        case Operation::UMin:
        case Operation::SMax:
        case Operation::UMax: return {{5u, minusTwo, 0u}, {top, top - 1u, 0u}, {wide ? 0x0000000100000000ull : 0x10000u, wide ? 0x00000000ffffffffull : 0xffffu, 0u}};
        case Operation::And:
        case Operation::Or:
        case Operation::Xor: return {{wide ? 0xff00ff00f0f0f0f0ull : 0xff00ff00u, wide ? 0x0ff00ff03c3c3c3cull : 0x0ff00ff0u, 0u}};
        case Operation::Inc:
            return {{5u, 10u, 0u}, {10u, 10u, 0u}, {11u, 10u, 0u}, {wide ? 0x00000000ffffffffull : 0xfffffffeu, wide ? 0x0000000100000000ull : 0xffffffffu, 0u}, {Mask(wide), Mask(wide), 0u}};
        case Operation::Dec:
            return {{5u, 10u, 0u}, {0u, 10u, 0u}, {20u, 10u, 0u}, {10u, 10u, 0u}, {wide ? 0x0000000100000000ull : 0x10000u, Mask(wide), 0u}};
    }
    return {};
}

std::vector<Case> BuildCases(bool int64Atomics) {
    std::vector<Case> cases;
    for (const bool raw : {false, true}) {
        for (const bool wide : {false, true}) {
            if (wide && !int64Atomics) continue;
            const std::uint32_t group = (raw ? 0x80u : 0x40u) + (wide ? 0x20u : 0u);
            for (std::uint32_t index = 0u; index < Operations.size(); ++index) {
                bool glc = true;
                for (const Values& values : ValuesFor(Operations[index], wide)) {
                    cases.push_back({group + index, Operations[index], wide, raw, glc, values.memory & Mask(wide), values.data & Mask(wide), values.compare & Mask(wide)});
                    glc = !glc;
                }
                if (ValuesFor(Operations[index], wide).size() == 1u) {
                    Case again = cases.back();
                    again.glc = false;
                    cases.push_back(again);
                }
            }
        }
    }
    Require(cases.size() <= MaxCases, "smem atomic operations: too many cases");
    return cases;
}

std::array<std::uint32_t, 4> DataRegisters(const Case& test) {
    const auto low = [](std::uint64_t value) { return static_cast<std::uint32_t>(value); };
    const auto high = [](std::uint64_t value) { return static_cast<std::uint32_t>(value >> 32u); };
    if (!test.wide) {
        return {low(test.data), test.operation == Operation::CmpSwap ? low(test.compare) : Filler, Filler + 1u, Filler + 2u};
    }
    if (test.operation == Operation::CmpSwap) return {low(test.data), high(test.data), low(test.compare), high(test.compare)};
    return {low(test.data), high(test.data), Filler + 1u, Filler + 2u};
}

std::uint32_t MemoryOffset(std::uint32_t index) {
    return index * CaseBytes;
}

std::uint32_t ReturnOffset(std::uint32_t index) {
    return index * CaseBytes + 16u;
}

std::size_t EmitCode(const std::vector<Case>& cases) {
    std::size_t next = 0;
    const auto emit = [&](std::uint32_t word) { Code[next++] = word; };
    const auto smem = [&](std::uint32_t opcode, std::uint32_t data, std::uint32_t base, std::uint32_t offset, bool glc) {
        emit(0xf4000000u | (opcode << 18u) | (glc ? 1u << 16u : 0u) | (data << 6u) | (base >> 1u));
        emit(offset | (NullOffset << 25u));
    };
    for (std::uint32_t index = 0u; index < cases.size(); ++index) {
        const Case& test = cases[index];
        const auto data = DataRegisters(test);
        for (std::uint32_t component = 0u; component < 4u; ++component) {
            emit(0xbe8003ffu | ((DataRegister + component) << 16u));
            emit(data[component]);
        }
        smem(test.opcode, DataRegister, test.raw ? 4u : 0u, MemoryOffset(index), test.glc);
        emit(0xbf8cc07fu);
        smem(0x12u, DataRegister, 4u, ReturnOffset(index), false);
    }
    emit(0xbf8cc07fu);
    smem(0x21u, 0u, 0u, 0u, false);
    emit(0xbf810000u);
    emit(0xbf800000u);
    Require(next <= Code.size(), "smem atomic operations: code buffer too small");
    return next;
}

std::array<std::uint32_t, 4> BufferDescriptor(const void* data, std::uint32_t bytes) {
    const auto address = reinterpret_cast<std::uintptr_t>(data);
    return {static_cast<std::uint32_t>(address), static_cast<std::uint32_t>((address >> 32u) & 0xffffu), bytes, 0x31016facu};
}

std::string Hex(std::uint64_t value) {
    char text[24];
    std::snprintf(text, sizeof(text), "0x%llx", static_cast<unsigned long long>(value));
    return text;
}

ShaderRecompiler::RecompileResult Compile(AgcDriver::VulkanDevice& device, std::span<const std::uint32_t> code, std::uint32_t waveSize, bool spanned) {
    std::vector<std::uint32_t> userData(8, 0u);
    const auto output = BufferDescriptor(Output.data(), static_cast<std::uint32_t>(Output.size() * 4u));
    std::copy(output.begin(), output.end(), userData.begin());
    const auto address = reinterpret_cast<std::uintptr_t>(Output.data());
    userData[4] = static_cast<std::uint32_t>(address);
    userData[5] = static_cast<std::uint32_t>(address >> 32u);
    const std::array<ShaderRecompiler::MemoryRegion, 1> memory{{{reinterpret_cast<std::uintptr_t>(code.data()), std::as_bytes(code)}}};
    const ShaderRecompiler::ShaderComputeStageInfo compute{{waveSize, 1, 1}, 0u, {false, false, false}, false, 1};
    ShaderRecompiler::RecompileRequest request{
        {ShaderStage::Compute, reinterpret_cast<std::uintptr_t>(code.data()), code, 0, {}},
        {waveSize, 0, userData, compute, std::nullopt, std::nullopt, memory},
        device.Target(),
        {0, 0, 0, 128}
    };
    request.target.spannedWaves = spanned;
    request.useCache = false;
    return ShaderRecompiler::Recompile(request);
}

void Run(AgcDriver::VulkanDevice& device, const std::vector<Case>& cases, std::span<const std::uint32_t> code, std::uint32_t waveSize, bool spanned) {
    std::fill(Output.begin(), Output.end(), 0xdeadbeefu);
    for (std::uint32_t index = 0u; index < cases.size(); ++index) {
        const std::uint32_t word = MemoryOffset(index) / 4u;
        Output[word] = static_cast<std::uint32_t>(cases[index].memory);
        Output[word + 1u] = cases[index].wide ? static_cast<std::uint32_t>(cases[index].memory >> 32u) : Sentinel + index;
    }
    const auto result = Compile(device, code, waveSize, spanned);
    device.Dispatch(result, 1, 1, 1, {}, reinterpret_cast<std::uintptr_t>(code.data()));
    device.WaitIdle();
}

std::string Describe(const Case& test, std::uint32_t index, const std::string& layout) {
    return "smem atomic operations " + layout + ": case " + std::to_string(index) + " opcode " + Hex(test.opcode) + (test.glc ? " glc" : "") +
           " memory " + Hex(test.memory) + " data " + Hex(test.data) + " compare " + Hex(test.compare);
}

void Check(const std::vector<Case>& cases, const std::string& layout) {
    std::vector<std::string> failures;
    const auto expect = [&](bool condition, const std::string& message) {
        if (!condition) failures.push_back(message);
    };
    for (std::uint32_t index = 0u; index < cases.size(); ++index) {
        const Case& test = cases[index];
        const std::uint32_t word = MemoryOffset(index) / 4u;
        const std::uint64_t expectedMemory = Apply(test);
        const std::uint64_t actualMemory = test.wide ? (static_cast<std::uint64_t>(Output[word + 1u]) << 32u) | Output[word] : Output[word];
        expect(actualMemory == expectedMemory, Describe(test, index, layout) + ": memory is " + Hex(actualMemory) + ", expected " + Hex(expectedMemory));
        if (!test.wide) expect(Output[word + 1u] == Sentinel + index, Describe(test, index, layout) + ": the next dword changed to " + Hex(Output[word + 1u]));
        auto expectedData = DataRegisters(test);
        if (test.glc) {
            expectedData[0] = static_cast<std::uint32_t>(test.memory);
            if (test.wide) expectedData[1] = static_cast<std::uint32_t>(test.memory >> 32u);
        }
        for (std::uint32_t component = 0u; component < 4u; ++component) {
            const std::uint32_t actual = Output[ReturnOffset(index) / 4u + component];
            expect(actual == expectedData[component], Describe(test, index, layout) + ": s" + std::to_string(DataRegister + component) + " is " + Hex(actual) + ", expected " + Hex(expectedData[component]));
        }
    }
    for (const std::string& failure : failures) std::cerr << failure << '\n';
    Require(failures.empty(), "smem atomic operations " + layout + ": " + std::to_string(failures.size()) + " mismatches");
}

}

int main() {
    try {
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        const bool int64Atomics = TargetHasCapability(device->Target(), spv::CapabilityInt64Atomics);
        GuestBlock guest;
        Output = guest.Words();
        const auto cases = BuildCases(int64Atomics);
        const auto runChunk = [&](const std::vector<Case>& chunk, std::uint32_t waveSize, bool spanned, const std::string& layout) {
            const std::span<const std::uint32_t> code(Code.data(), EmitCode(chunk));
            Run(*device, chunk, code, waveSize, spanned);
            Check(chunk, layout);
        };
        for (std::size_t first = 0u; first < cases.size(); first += Wave32Chunk) {
            const auto last = cases.begin() + static_cast<std::ptrdiff_t>(std::min(cases.size(), first + Wave32Chunk));
            runChunk(std::vector<Case>(cases.begin() + static_cast<std::ptrdiff_t>(first), last), 32u, false, "wave32");
        }
        const bool spannable = device->Target().subgroupSize == 32u && device->ComputeFullSubgroups();
        for (std::size_t first = 0u; first < cases.size();) {
            std::size_t end = first;
            while (end < cases.size() && cases[end].raw == cases[first].raw && cases[end].wide == cases[first].wide) ++end;
            const std::vector<Case> chunk(cases.begin() + static_cast<std::ptrdiff_t>(first), cases.begin() + static_cast<std::ptrdiff_t>(std::min(end, first + Wave64Chunk)));
            runChunk(chunk, 64u, false, "wave64");
            if (spannable) runChunk(chunk, 64u, true, "wave64 spanned");
            first = end;
        }
        if (!spannable) std::puts("skipped the spanned wave64 layout, the device has no full 32-lane compute subgroups");
        if (!int64Atomics) std::puts("skipped the 64-bit atomic cases, the device has no shaderBufferInt64Atomics");
        std::printf("smem atomic operations tests passed (%zu cases)\n", cases.size());
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
