#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Draw.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "Recompiler.hpp"
#include "RuntimeBufferDescriptors.hpp"
#include "Optimization/RequestMemoryView.hpp"
#include "Optimization/ResourceProgram.hpp"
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
#include <span>
#include <string>
#include <vector>

namespace {

using AgcDriver::Graphics::Require;
using ShaderRecompiler::ShaderStage;

constexpr std::uint32_t Lanes = 32;
constexpr std::size_t BlockBytes = 65536;
constexpr std::uint32_t Fill = 0xdeadbeefu;
constexpr std::uint32_t TableOffset = 0x0000u;
constexpr std::uint32_t InputOffsets[] = {0x1000u, 0x2000u, 0x3000u};
constexpr std::uint32_t OutputOffset = 0x8000u;
constexpr std::uint32_t RawWord3 = 0x31016facu;
constexpr std::uint32_t IndexWord3 = 0x11016facu;

alignas(256) constexpr std::array<std::uint32_t, 7> InPlaceCode{
    0x34020082u, 0xe0301000u, 0x80000201u, 0xbf8c3f70u, 0xe0701000u, 0x80010201u, 0xbf810000u,
};

alignas(256) constexpr std::array<std::uint32_t, 10> TableCode{
    0x34020082u, 0xf40c0100u, 0xfa000000u, 0xbf8cc07fu, 0xe0301000u, 0x80010201u, 0xbf8c3f70u, 0xe0701000u, 0x80020201u, 0xbf810000u,
};

constexpr std::uint32_t PointerOffset = 0x4000u;

alignas(256) constexpr std::array<std::uint32_t, 13> TwoLevelCode{
    0x34020082u, 0xf4040080u, 0xfa000000u, 0xbf8cc07fu, 0xf40c0101u, 0xfa000000u, 0xbf8cc07fu, 0xe0301000u, 0x80010201u, 0xbf8c3f70u, 0xe0701000u, 0x80020201u, 0xbf810000u,
};

alignas(256) constexpr std::array<std::uint32_t, 6> IndexedCode{
    0xe0302000u, 0x80000200u, 0xbf8c3f70u, 0xe0702000u, 0x80010200u, 0xbf810000u,
};

class GuestBlock {
public:
    GuestBlock() {
#ifdef _WIN32
        block = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, BlockBytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
        block = static_cast<std::uint8_t*>(std::aligned_alloc(BlockBytes, BlockBytes));
#endif
        Require(block != nullptr, "runtime buffer descriptors: cannot allocate the guest block");
        GuestAllocations::Mutation().Add(block, BlockBytes, true, true, true);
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

    std::uint8_t* At(std::uint32_t offset) { return block + offset; }
    std::uint32_t Word(std::uint32_t offset) const {
        std::uint32_t value = 0;
        std::memcpy(&value, block + offset, sizeof(value));
        return value;
    }
    std::span<const std::byte> Bytes() const { return {reinterpret_cast<const std::byte*>(block), BlockBytes}; }

private:
    std::uint8_t* block = nullptr;
};

std::string Hex(std::uint32_t value) {
    char text[16];
    std::snprintf(text, sizeof(text), "0x%08x", value);
    return text;
}

std::array<std::uint32_t, 4> Descriptor(const void* data, std::uint32_t records, std::uint32_t stride, std::uint32_t word3) {
    const auto address = reinterpret_cast<std::uintptr_t>(data);
    return {static_cast<std::uint32_t>(address), static_cast<std::uint32_t>((address >> 32u) & 0xffffu) | (stride << 16u), records, word3};
}

bool Enabled() {
    const char* value = std::getenv("APS5_RUNTIME_BUFFER_DESCRIPTORS");
    return value != nullptr && *value != '\0' && std::string(value) != "0" && std::string(value) != "learned" && std::string(value) != "synced";
}

struct Program {
    const char* name;
    std::span<const std::uint32_t> code;
};

class Harness {
public:
    Harness(AgcDriver::VulkanDevice& device, GuestBlock& guest, Program program) : device(device), guest(guest), program(program) {
        regions = {{{reinterpret_cast<std::uintptr_t>(program.code.data()), std::as_bytes(program.code)}, {reinterpret_cast<std::uintptr_t>(guest.At(0)), guest.Bytes()}}};
        const ShaderRecompiler::ShaderComputeStageInfo compute{{Lanes, 1, 1}, 0u, {false, false, false}, false, 1};
        request = {
            {ShaderStage::Compute, reinterpret_cast<std::uintptr_t>(program.code.data()), program.code, 0, {}},
            {Lanes, 0, userData, compute, std::nullopt, std::nullopt, regions},
            device.ComputeTarget(Lanes),
            {0, 0, 0, 128}
        };
        handle = ShaderRecompiler::PrepareShader(request);
    }

    std::shared_ptr<const ShaderRecompiler::RecompileResult> Run(std::span<const std::uint32_t> words) {
        std::fill(userData.begin(), userData.end(), 0u);
        std::copy(words.begin(), words.end(), userData.begin());
        std::fill_n(reinterpret_cast<std::uint32_t*>(guest.At(OutputOffset)), Lanes, Fill);
        ShaderRecompiler::RequestMemoryView view(request.context.memory);
        const auto runtime = view.MakeRuntime(request.context.userData, request.shader.codeAddress);
        const auto capture = ShaderRecompiler::CaptureResources(request, runtime, *handle);
        auto result = ShaderRecompiler::MaterializeShader(request, *capture, *handle);
        device.Dispatch(*result, 1, 1, 1, {}, request.shader.codeAddress);
        device.WaitIdle();
        return result;
    }

    void Expect(const std::string& what, const std::vector<std::uint32_t>& expected) const {
        for (std::uint32_t lane = 0; lane < Lanes; ++lane) {
            const auto value = guest.Word(OutputOffset + lane * 4u);
            Require(value == expected[lane], std::string("runtime buffer descriptors, ") + program.name + ", " + what + ": lane " + std::to_string(lane) + " is " + Hex(value) + ", expected " + Hex(expected[lane]));
        }
    }

private:
    AgcDriver::VulkanDevice& device;
    GuestBlock& guest;
    Program program;
    std::array<std::uint32_t, 16> userData{};
    std::array<ShaderRecompiler::MemoryRegion, 2> regions{};
    ShaderRecompiler::RecompileRequest request{};
    std::shared_ptr<const ShaderRecompiler::SourceHandle> handle;
};

bool BindsGuestBuffers(const ShaderRecompiler::RecompileResult& result) {
    return std::ranges::any_of(result.bindings, [](const ShaderRecompiler::DescriptorBinding& binding) { return binding.role == ShaderRecompiler::DescriptorRole::GuestBuffers; });
}

bool BindsAddressTable(const ShaderRecompiler::RecompileResult& result) {
    return std::ranges::any_of(result.bindings, [](const ShaderRecompiler::DescriptorBinding& binding) { return binding.role == ShaderRecompiler::DescriptorRole::BdaPagetable; });
}

bool SpecializesBuffers(const ShaderRecompiler::RecompileResult& result) {
    return std::ranges::any_of(result.specialization, [](const ShaderRecompiler::PipelineSpecializationConstant& constant) { return constant.id < ShaderRecompiler::PipelineSpecialization::ImageBase; });
}

void CheckShape(const ShaderRecompiler::RecompileResult& result, const std::string& name, bool runtime) {
    if (runtime) {
        Require(!BindsGuestBuffers(result), "runtime buffer descriptors, " + name + ": the result still binds guest buffers");
        Require(!SpecializesBuffers(result), "runtime buffer descriptors, " + name + ": the result still specializes buffer descriptor fields");
        Require(BindsAddressTable(result), "runtime buffer descriptors, " + name + ": the result does not bind the guest address table");
    } else {
        Require(BindsGuestBuffers(result), "runtime buffer descriptors, " + name + ": with the switch off the result does not bind guest buffers");
    }
}

void SameModule(const ShaderRecompiler::RecompileResult& first, const ShaderRecompiler::RecompileResult& next, const std::string& name) {
    Require(first.spirv.size() == next.spirv.size() && std::equal(first.spirv.begin(), first.spirv.end(), next.spirv.begin()), "runtime buffer descriptors, " + name + ": a moved V# changed the SPIR-V module");
    Require(first.specialization == next.specialization, "runtime buffer descriptors, " + name + ": a moved V# changed the specialization constants");
}

void Seed(GuestBlock& guest) {
    for (std::size_t region = 0; region < std::size(InputOffsets); ++region) {
        for (std::uint32_t word = 0; word < 64u; ++word) {
            const std::uint32_t value = 0x10000000u * static_cast<std::uint32_t>(region + 1u) + word * 0x01010101u;
            std::memcpy(guest.At(InputOffsets[region] + word * 4u), &value, sizeof(value));
        }
    }
}

std::vector<std::uint32_t> RawExpected(GuestBlock& guest, std::uint32_t input, std::uint32_t inputRecords, std::uint32_t outputRecords) {
    std::vector<std::uint32_t> expected(Lanes, Fill);
    for (std::uint32_t lane = 0; lane < Lanes; ++lane) {
        if (lane * 4u + 4u > outputRecords) continue;
        expected[lane] = lane * 4u + 4u <= inputRecords ? guest.Word(input + lane * 4u) : 0u;
    }
    return expected;
}

void InPlace(AgcDriver::VulkanDevice& device, GuestBlock& guest, bool runtime) {
    Harness harness(device, guest, {"in-place V#", InPlaceCode});
    struct Case {
        const char* name;
        std::uint32_t input;
        std::uint32_t inputRecords;
        std::uint32_t outputRecords;
    };
    constexpr std::array<Case, 5> cases{{
        {"first base", InputOffsets[0], 128u, 128u},
        {"moved base", InputOffsets[1], 128u, 128u},
        {"moved again", InputOffsets[2], 128u, 128u},
        {"short input", InputOffsets[0], 37u, 128u},
        {"short output", InputOffsets[1], 128u, 40u},
    }};
    std::shared_ptr<const ShaderRecompiler::RecompileResult> first;
    for (const auto& test : cases) {
        const auto input = Descriptor(guest.At(test.input), test.inputRecords, 0u, RawWord3);
        const auto output = Descriptor(guest.At(OutputOffset), test.outputRecords, 0u, RawWord3);
        std::array<std::uint32_t, 8> words{};
        std::copy(input.begin(), input.end(), words.begin());
        std::copy(output.begin(), output.end(), words.begin() + 4);
        const auto result = harness.Run(words);
        harness.Expect(test.name, RawExpected(guest, test.input, test.inputRecords, test.outputRecords));
        CheckShape(*result, std::string("in-place V#, ") + test.name, runtime);
        if (first == nullptr) first = result;
        else if (runtime) SameModule(*first, *result, std::string("in-place V#, ") + test.name);
    }
    const auto absent = Descriptor(nullptr, 128u, 0u, RawWord3);
    const auto output = Descriptor(guest.At(OutputOffset), 128u, 0u, RawWord3);
    std::array<std::uint32_t, 8> words{};
    std::copy(absent.begin(), absent.end(), words.begin());
    std::copy(output.begin(), output.end(), words.begin() + 4);
    static_cast<void>(harness.Run(words));
    harness.Expect("null V#", std::vector<std::uint32_t>(Lanes, 0u));
}

void Table(AgcDriver::VulkanDevice& device, GuestBlock& guest, bool runtime) {
    Harness harness(device, guest, {"V# table", TableCode});
    const auto table = reinterpret_cast<std::uintptr_t>(guest.At(TableOffset));
    const std::array<std::uint32_t, 2> words{static_cast<std::uint32_t>(table), static_cast<std::uint32_t>(table >> 32u)};
    std::shared_ptr<const ShaderRecompiler::RecompileResult> first;
    std::uint32_t round = 0;
    for (const auto input : InputOffsets) {
        for (const auto records : {128u, 52u}) {
            const auto in = Descriptor(guest.At(input), records, 0u, RawWord3);
            const auto out = Descriptor(guest.At(OutputOffset), 128u, 0u, RawWord3);
            std::memcpy(guest.At(TableOffset), in.data(), sizeof(in));
            std::memcpy(guest.At(TableOffset + 16u), out.data(), sizeof(out));
            const auto result = harness.Run(words);
            const auto name = "table round " + std::to_string(round++);
            harness.Expect(name, RawExpected(guest, input, records, 128u));
            CheckShape(*result, "V# table, " + name, runtime);
            if (first == nullptr) {
                first = result;
            } else if (runtime) {
                Require(result.get() == first.get(), "runtime buffer descriptors, V# table, " + name + ": a V# that moved in guest memory produced a new result");
            }
        }
    }
}

void TwoLevel(AgcDriver::VulkanDevice& device, GuestBlock& guest, bool runtime) {
    Harness harness(device, guest, {"V# table behind a loaded pointer", TwoLevelCode});
    const auto table = reinterpret_cast<std::uintptr_t>(guest.At(TableOffset));
    std::memcpy(guest.At(PointerOffset), &table, sizeof(table));
    const auto pointer = reinterpret_cast<std::uintptr_t>(guest.At(PointerOffset));
    const std::array<std::uint32_t, 2> words{static_cast<std::uint32_t>(pointer), static_cast<std::uint32_t>(pointer >> 32u)};
    std::uint32_t round = 0;
    for (const auto input : InputOffsets) {
        const auto in = Descriptor(guest.At(input), 128u, 0u, RawWord3);
        const auto out = Descriptor(guest.At(OutputOffset), 128u, 0u, RawWord3);
        std::memcpy(guest.At(TableOffset), in.data(), sizeof(in));
        std::memcpy(guest.At(TableOffset + 16u), out.data(), sizeof(out));
        const auto result = harness.Run(words);
        const auto name = "two-level round " + std::to_string(round++);
        harness.Expect(name, RawExpected(guest, input, 128u, 128u));
        CheckShape(*result, "two-level V# table, " + name, runtime);
    }
}

void Indexed(AgcDriver::VulkanDevice& device, GuestBlock& guest, bool runtime) {
    Harness harness(device, guest, {"indexed V#", IndexedCode});
    for (const auto& [inputRecords, outputRecords] : {std::pair{32u, 32u}, std::pair{13u, 32u}, std::pair{32u, 9u}, std::pair{0u, 32u}}) {
        const auto input = Descriptor(guest.At(InputOffsets[2]), inputRecords, 4u, IndexWord3);
        const auto output = Descriptor(guest.At(OutputOffset), outputRecords, 4u, IndexWord3);
        std::array<std::uint32_t, 8> words{};
        std::copy(input.begin(), input.end(), words.begin());
        std::copy(output.begin(), output.end(), words.begin() + 4);
        const auto result = harness.Run(words);
        std::vector<std::uint32_t> expected(Lanes, Fill);
        for (std::uint32_t lane = 0; lane < Lanes; ++lane) {
            if (lane < outputRecords) expected[lane] = lane < inputRecords ? guest.Word(InputOffsets[2] + lane * 4u) : 0u;
        }
        const auto name = "records " + std::to_string(inputRecords) + " into " + std::to_string(outputRecords);
        harness.Expect(name, expected);
        CheckShape(*result, "indexed V#, " + name, runtime);
    }
}

}

int main() {
    try {
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        const bool runtime = Enabled();
        Require(ShaderRecompiler::RuntimeBufferDescriptors::Requested() == runtime, "runtime buffer descriptors: the recompiler reads the switch differently from the test");
        GuestBlock guest;
        Seed(guest);
        if (ShaderRecompiler::RuntimeBufferDescriptors::SyncedRequested()) {
            namespace Runtime = ShaderRecompiler::RuntimeBufferDescriptors;
            if (std::getenv("APS5_RUNTIME_BUFFER_SYNCED_PROGRAMS") != nullptr) {
                Require(Runtime::SyncedSelected(0x1064adf000ull) && Runtime::SyncedSelected(0x20ull) && !Runtime::SyncedSelected(0x30ull) && Runtime::SyncedPrograms() == 2u, "runtime buffer descriptors (synced, fixed list): the selection is not exactly the listed programs");
                const auto address = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(InPlaceCode.data()));
                const auto before = Runtime::Totals();
                Require(!Runtime::SelectSynced(address) && !Runtime::SyncedSelected(address) && Runtime::SyncedPrograms() == 2u, "runtime buffer descriptors (synced, fixed list): a capture added a program to a fixed list");
                InPlace(*device, guest, false);
                Require(Runtime::Totals().programs == before.programs, "runtime buffer descriptors (synced, fixed list): an unlisted program took the run-time path");
                std::puts("runtime buffer descriptor tests passed (synced, fixed list)");
                return 0;
            }
            Runtime::ForgetSyncedForTest();
            const auto address = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(InPlaceCode.data()));
            const auto before = Runtime::Totals();
            InPlace(*device, guest, false);
            Require(Runtime::Totals().programs == before.programs, "runtime buffer descriptors (synced): a program nobody selected took the run-time path");
            Require(Runtime::SelectSynced(address), "runtime buffer descriptors (synced): selecting a program did not add it");
            Require(!Runtime::SelectSynced(address), "runtime buffer descriptors (synced): a program was selected twice");
            Require(Runtime::SyncedSelected(address) && !Runtime::SyncedSelected(address + 4u) && Runtime::SyncedPrograms() == 1u, "runtime buffer descriptors (synced): the selection does not name exactly the selected program");
            InPlace(*device, guest, true);
            const auto selected = Runtime::Totals();
            Require(selected.programs > before.programs, "runtime buffer descriptors (synced): the selected program did not take the run-time path");
            Table(*device, guest, false);
            Indexed(*device, guest, false);
            Require(Runtime::Totals().programs == selected.programs, "runtime buffer descriptors (synced): unselected programs took the run-time path");
            Require(Runtime::SelectSynced(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(TableCode.data()))), "runtime buffer descriptors (synced): selecting the V# table program did not add it");
            if (Runtime::SyncedMaxDwords() < TableCode.size()) {
                const auto capped = Runtime::Totals();
                Table(*device, guest, false);
                Require(Runtime::Totals().programs == capped.programs, "runtime buffer descriptors (synced): a selected program longer than APS5_RUNTIME_BUFFER_SYNCED_MAX_DWORDS took the run-time path");
                std::puts("runtime buffer descriptor tests passed (synced, size cap)");
                return 0;
            }
            const auto table = Runtime::Totals();
            Table(*device, guest, true);
            const auto deferred = Runtime::Totals();
            Require(deferred.programs > table.programs && deferred.deferredLoads >= table.deferredLoads + 8u, "runtime buffer descriptors (synced): the selected V# table program did not load its eight V# words from guest memory at run time" + std::string(": ") + Runtime::Report(deferred, table));
            TwoLevel(*device, guest, false);
            Require(Runtime::SelectSynced(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(TwoLevelCode.data()))), "runtime buffer descriptors (synced): selecting the two-level program did not add it");
            const auto twoLevel = Runtime::Totals();
            TwoLevel(*device, guest, true);
            const auto loaded = Runtime::Totals();
            Require(loaded.deferredLoads >= twoLevel.deferredLoads + 10u, "runtime buffer descriptors (synced): the selected two-level program did not load the table pointer and its eight V# words on the GPU" + std::string(": ") + Runtime::Report(loaded, twoLevel));
            std::puts("runtime buffer descriptor tests passed (synced)");
            return 0;
        }
        const auto before = ShaderRecompiler::RuntimeBufferDescriptors::Totals();
        InPlace(*device, guest, runtime);
        Table(*device, guest, runtime);
        Indexed(*device, guest, runtime);
        const auto after = ShaderRecompiler::RuntimeBufferDescriptors::Totals();
        const std::string counts = ": " + ShaderRecompiler::RuntimeBufferDescriptors::Report(after, before);
        if (runtime) {
            Require(after.programs >= before.programs + 3u, "runtime buffer descriptors: the counters did not record the three programs on the run-time path" + counts);
            Require(after.descriptors >= before.descriptors + 6u, "runtime buffer descriptors: the counters did not record the six V#s read at run time" + counts);
            Require(after.deferredLoads >= before.deferredLoads + 8u, "runtime buffer descriptors: the counters did not record the eight V# words loaded from guest memory at run time" + counts);
        } else {
            Require(after.programs == before.programs && after.descriptors == before.descriptors, "runtime buffer descriptors: the counters moved with the switch off" + counts);
        }
        std::printf("runtime buffer descriptor tests passed (switch %s)\n", runtime ? "on" : "off");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
