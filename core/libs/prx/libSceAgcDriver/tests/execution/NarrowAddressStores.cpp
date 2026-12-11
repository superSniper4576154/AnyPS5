#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/SpirvStoreProof.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "Recompiler.hpp"
#include "RuntimeBufferDescriptors.hpp"
#include "Optimization/RequestMemoryView.hpp"
#include "Optimization/ResourceProgram.hpp"
#include "VulkanTestDevice.hpp"
#include <spirv/unified1/spirv.hpp>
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
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

using AgcDriver::Graphics::Require;
using ShaderRecompiler::ShaderStage;

constexpr std::size_t BlockBytes = 1u << 20u;
constexpr std::size_t ReservedBytes = 3u * BlockBytes;
constexpr std::size_t SecondOffset = 2u * BlockBytes;
constexpr std::uint32_t Initial = 0x3f800000u;
constexpr std::uint32_t Stored = 0x22222222u;
constexpr std::uint32_t Forwarded = 0x33333333u;
constexpr std::uint32_t Described = 0x44444444u;
constexpr std::size_t BaseOffset = BlockBytes / 2u;
constexpr std::size_t QueryOffset = BaseOffset + 0x10000u;
constexpr std::size_t TargetOffset = BlockBytes / 4u;
constexpr std::size_t DescriptorOffset = BaseOffset + 0x2000u;

alignas(256) constexpr std::array<std::uint32_t, 7> StoreGlobalCode{0x7e000208u, 0x7e020209u, 0x7e0402ffu, Stored, 0xdc708100u, 0x007d0200u, 0xbf810000u};
alignas(256) constexpr std::array<std::uint32_t, 10> StoreLoadedPointerCode{0x7e000208u, 0x7e020209u, 0xdc348000u, 0x027d0000u, 0xbf8c3f70u, 0x7e0802ffu, Forwarded, 0xdc708100u, 0x007d0402u, 0xbf810000u};
alignas(256) constexpr std::array<std::uint32_t, 6> StoreDescriptorCode{0x34020082u, 0x7e0402ffu, Described, 0xe0701000u, 0x80010201u, 0xbf810000u};
constexpr std::uint32_t DescriptorLanes = 32;
constexpr std::uint32_t DescriptorStride = 4;
constexpr std::uint32_t RawWord3 = 0x31016facu;

class GuestBlocks {
public:
    GuestBlocks() {
#ifdef _WIN32
        reserved = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, ReservedBytes, MEM_RESERVE, PAGE_NOACCESS));
        Require(reserved != nullptr, "narrow address stores: cannot reserve the guest blocks");
        Require(VirtualAlloc(reserved, BlockBytes, MEM_COMMIT, PAGE_READWRITE) != nullptr && VirtualAlloc(reserved + SecondOffset, BlockBytes, MEM_COMMIT, PAGE_READWRITE) != nullptr, "narrow address stores: cannot commit the guest blocks");
#else
        reserved = static_cast<std::uint8_t*>(std::aligned_alloc(65536, ReservedBytes));
        Require(reserved != nullptr, "narrow address stores: cannot allocate the guest blocks");
#endif
        std::fill(Words(0), Words(0) + BlockBytes / 4u, Initial);
        std::fill(Words(SecondOffset), Words(SecondOffset) + BlockBytes / 4u, Initial);
        GuestAllocations::Mutation().Add(reserved, BlockBytes, true, true, true);
        GuestAllocations::Mutation().Add(reserved + SecondOffset, BlockBytes, true, true, true);
    }

    ~GuestBlocks() {
        GuestAllocations::Mutation().Remove(reserved + SecondOffset);
        GuestAllocations::Mutation().Remove(reserved);
#ifdef _WIN32
        VirtualFree(reserved, 0, MEM_RELEASE);
#else
        std::free(reserved);
#endif
    }

    GuestBlocks(const GuestBlocks&) = delete;
    GuestBlocks& operator=(const GuestBlocks&) = delete;

    std::uint32_t* Words(std::size_t offset) const { return reinterpret_cast<std::uint32_t*>(reserved + offset); }
    std::uint64_t First() const { return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(reserved)); }
    std::uint64_t Second() const { return First() + SecondOffset; }

private:
    std::uint8_t* reserved = nullptr;
};

ShaderRecompiler::RecompileResult Compile(std::span<const std::uint32_t> code, std::span<const std::uint32_t> userData, const ShaderRecompiler::SpirvTarget& target) {
    const std::array<ShaderRecompiler::MemoryRegion, 1> memory{{{reinterpret_cast<std::uintptr_t>(code.data()), std::as_bytes(code)}}};
    const ShaderRecompiler::ShaderComputeStageInfo compute{{64u, 1u, 1u}, 0u, {false, false, false}, false, 1u};
    ShaderRecompiler::RecompileRequest request{
        {ShaderStage::Compute, reinterpret_cast<std::uintptr_t>(code.data()), code, 0, {}},
        {64u, 0, userData, compute, std::nullopt, std::nullopt, memory},
        target,
        {0, 0, 0, 128}
    };
    request.useCache = false;
    return ShaderRecompiler::Recompile(request);
}

std::vector<std::uint32_t> BaseUserData(std::uint64_t base) {
    std::vector<std::uint32_t> userData(10, 0u);
    userData[8] = static_cast<std::uint32_t>(base);
    userData[9] = static_cast<std::uint32_t>(base >> 32u);
    return userData;
}

struct Pending {
    std::uint64_t writer;
    std::uint64_t open;
    bool reach;
};

Pending PendingAt(std::uint64_t address) {
    using AgcDriver::Graphics::Recorder;
    std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
    const auto* recorder = Recorder::Active();
    Require(recorder != nullptr, "narrow address stores: no active recorder");
    return {recorder->PendingWriterSerial(address, 64u), recorder->OpenSerial(), (recorder->DescribePendingNotes(address, 64u).waitedFor & Recorder::ReachNote) != 0u};
}

void StoreFromKnownBase(AgcDriver::VulkanDevice& device, const GuestBlocks& guest, const ShaderRecompiler::SpirvTarget& target, bool narrowed) {
    const auto storer = Compile(StoreGlobalCode, BaseUserData(guest.First() + BaseOffset), target);
    const auto bases = AgcDriver::Graphics::SpirvStoreBases(storer.spirv.Words());
    Require(bases.has_value() && bases->size() == 1u, "narrow address stores: the store from a user data base does not resolve to one base");
    device.Dispatch(storer, 1u, 1u, 1u, {}, reinterpret_cast<std::uintptr_t>(StoreGlobalCode.data()));
    const auto inside = PendingAt(guest.First() + QueryOffset);
    Require(inside.reach && inside.writer == inside.open, "narrow address stores: a read inside the stored block does not wait for the storing dispatch");
    const auto outside = PendingAt(guest.Second() + TargetOffset);
    if (narrowed) {
        Require(!outside.reach && outside.writer == 0u, "narrow address stores: a read of the other block waits for a store whose base lies in the first (serial " + std::to_string(outside.writer) + ")");
    } else {
        Require(outside.reach && outside.writer == outside.open, "narrow address stores: without the switch the store does not reach the whole space");
    }
    device.WaitIdle();
    Require(guest.Words(0)[(BaseOffset + 0x100u) / 4u] == Stored, "narrow address stores: the store from a known base did not reach guest memory");
}

void StoreThroughLoadedPointer(AgcDriver::VulkanDevice& device, const GuestBlocks& guest, const ShaderRecompiler::SpirvTarget& target) {
    const auto pointer = guest.Second() + TargetOffset;
    std::memcpy(guest.Words(BaseOffset), &pointer, sizeof(pointer));
    const auto storer = Compile(StoreLoadedPointerCode, BaseUserData(guest.First() + BaseOffset), target);
    Require(!AgcDriver::Graphics::SpirvStoreBases(storer.spirv.Words()).has_value(), "narrow address stores: a store through a pointer loaded on the GPU resolves to a base");
    device.Dispatch(storer, 1u, 1u, 1u, {}, reinterpret_cast<std::uintptr_t>(StoreLoadedPointerCode.data()));
    for (const auto address : {guest.First() + QueryOffset, guest.Second() + TargetOffset}) {
        const auto pending = PendingAt(address);
        Require(pending.reach && pending.writer == pending.open, "narrow address stores: a store through a loaded pointer does not reach the whole space");
    }
    device.WaitIdle();
    Require(guest.Words(SecondOffset)[(TargetOffset + 0x100u) / 4u] == Forwarded, "narrow address stores: the store through the loaded pointer did not reach guest memory");
}

std::vector<std::uint32_t> NestChains(std::span<const std::uint32_t> module) {
    std::uint32_t bound = module[3];
    std::unordered_map<std::uint32_t, std::pair<std::uint32_t, std::uint32_t>> pointers;
    std::unordered_map<std::uint32_t, std::uint32_t> firstMembers;
    std::unordered_map<std::uint32_t, std::uint32_t> zeros;
    std::unordered_map<std::uint32_t, std::pair<std::uint32_t, std::uint32_t>> variables;
    std::size_t functionsAt = 0;
    for (std::size_t at = 5; at < module.size(); at += module[at] >> 16u) {
        const auto opcode = module[at] & 0xffffu;
        const auto count = module[at] >> 16u;
        Require(count != 0u && at + count <= module.size(), "narrow address stores: malformed SPIR-V");
        if (opcode == spv::OpTypePointer && count == 4u) pointers[module[at + 1]] = {module[at + 2], module[at + 3]};
        if (opcode == spv::OpTypeStruct && count >= 3u) firstMembers[module[at + 1]] = module[at + 2];
        if (opcode == spv::OpConstant && count == 4u && module[at + 3] == 0u) zeros[module[at + 2]] = module[at + 1];
        if (opcode == spv::OpVariable && count >= 4u) variables[module[at + 2]] = {module[at + 3], module[at + 1]};
        if (opcode == spv::OpFunction && functionsAt == 0u) functionsAt = at;
    }
    std::unordered_map<std::uint64_t, std::uint32_t> wanted;
    for (const auto& [id, pointer] : pointers) wanted[std::uint64_t{pointer.first} << 32u | pointer.second] = id;
    std::vector<std::uint32_t> added;
    const auto pointerTo = [&](std::uint32_t storage, std::uint32_t type) {
        const auto key = std::uint64_t{storage} << 32u | type;
        if (const auto found = wanted.find(key); found != wanted.end()) return found->second;
        const auto id = bound++;
        added.insert(added.end(), {4u << 16u | spv::OpTypePointer, id, storage, type});
        wanted.emplace(key, id);
        return id;
    };
    std::vector<std::uint32_t> body;
    std::size_t nested = 0;
    for (std::size_t at = functionsAt; at < module.size(); at += module[at] >> 16u) {
        const auto opcode = module[at] & 0xffffu;
        const auto count = module[at] >> 16u;
        const auto variable = count == 6u ? variables.find(module[at + 3]) : variables.end();
        const bool storage = variable != variables.end() && (variable->second.first == spv::StorageClassPushConstant || variable->second.first == spv::StorageClassStorageBuffer);
        if (opcode == spv::OpAccessChain && storage && zeros.contains(module[at + 4])) {
            const auto block = firstMembers.find(pointers.at(variable->second.second).second);
            if (block != firstMembers.end()) {
                const auto inner = bound++;
                body.insert(body.end(), {5u << 16u | spv::OpAccessChain, pointerTo(variable->second.first, block->second), inner, module[at + 3], module[at + 4]});
                body.insert(body.end(), {5u << 16u | spv::OpAccessChain, module[at + 1], module[at + 2], inner, module[at + 5]});
                ++nested;
                continue;
            }
        }
        body.insert(body.end(), module.begin() + static_cast<std::ptrdiff_t>(at), module.begin() + static_cast<std::ptrdiff_t>(at + count));
    }
    Require(functionsAt != 0u && nested != 0u, "narrow address stores: the storing program has no access chain to nest");
    std::vector<std::uint32_t> words(module.begin(), module.begin() + static_cast<std::ptrdiff_t>(functionsAt));
    words.insert(words.end(), added.begin(), added.end());
    words.insert(words.end(), body.begin(), body.end());
    words[3] = bound;
    return words;
}

void NestedChainLoad(const GuestBlocks& guest, const ShaderRecompiler::SpirvTarget& target) {
    const auto storer = Compile(StoreGlobalCode, BaseUserData(guest.First() + BaseOffset), target);
    const auto direct = AgcDriver::Graphics::SpirvStoreBases(storer.spirv.Words());
    Require(direct.has_value() && direct->size() == 1u, "narrow address stores: the store from a user data base does not resolve to one base");
    const auto nested = NestChains(storer.spirv.Words());
    const auto folded = AgcDriver::Graphics::SpirvStoreBases(nested);
    Require(folded.has_value() && *folded == *direct, "narrow address stores: a base loaded through nested access chains does not fold to the same base");
}

enum class AddressTerm { ConstantHalves, MaskedHigh, LoadedHigh, ZeroJoin, OffsetJoin };

bool ValueOpcode(std::uint32_t opcode) {
    switch (opcode) {
    case spv::OpLoad: case spv::OpIAdd: case spv::OpISub: case spv::OpIMul: case spv::OpBitcast: case spv::OpUConvert: case spv::OpSConvert:
    case spv::OpCompositeConstruct: case spv::OpCompositeExtract: case spv::OpSelect: case spv::OpPhi: case spv::OpBitwiseOr: case spv::OpBitwiseAnd:
    case spv::OpBitwiseXor: case spv::OpShiftLeftLogical: case spv::OpShiftRightLogical: case spv::OpFunctionParameter: case spv::OpFunctionCall:
    case spv::OpCopyObject: case spv::OpIAddCarry: case spv::OpConvertPtrToU: case spv::OpGroupNonUniformBroadcastFirst: case spv::OpConstant:
        return true;
    default:
        return false;
    }
}

std::vector<std::uint32_t> WithAddressTerm(std::span<const std::uint32_t> module, AddressTerm term) {
    std::uint32_t bound = module[3];
    std::unordered_map<std::uint32_t, std::uint32_t> resultTypes;
    std::unordered_map<std::uint32_t, std::uint32_t> pairVectors;
    std::unordered_set<std::uint32_t> pushVariables;
    std::unordered_set<std::uint32_t> pushChains;
    std::uint32_t u32 = 0, u64 = 0, boolean = 0, pushLoad = 0;
    std::size_t functionsAt = 0;
    for (std::size_t at = 5; at < module.size(); at += module[at] >> 16u) {
        const auto opcode = module[at] & 0xffffu;
        const auto count = module[at] >> 16u;
        Require(count != 0u && at + count <= module.size(), "narrow address stores: malformed SPIR-V");
        if (opcode == spv::OpTypeInt && count == 4u && module[at + 3] == 0u && module[at + 2] == 32u) u32 = module[at + 1];
        if (opcode == spv::OpTypeInt && count == 4u && module[at + 3] == 0u && module[at + 2] == 64u) u64 = module[at + 1];
        if (opcode == spv::OpTypeBool && count == 2u) boolean = module[at + 1];
        if (opcode == spv::OpTypeVector && count == 4u && module[at + 3] == 2u) pairVectors[module[at + 2]] = module[at + 1];
        if (opcode == spv::OpVariable && count >= 4u && module[at + 3] == spv::StorageClassPushConstant) pushVariables.insert(module[at + 2]);
        if ((opcode == spv::OpAccessChain || opcode == spv::OpInBoundsAccessChain) && count >= 5u && (pushVariables.contains(module[at + 3]) || pushChains.contains(module[at + 3]))) pushChains.insert(module[at + 2]);
        if (opcode == spv::OpLoad && count >= 4u && pushLoad == 0u && module[at + 1] == u32 && pushChains.contains(module[at + 3])) pushLoad = module[at + 2];
        if (ValueOpcode(opcode) && count >= 3u) resultTypes[module[at + 2]] = module[at + 1];
        if (opcode == spv::OpFunction && functionsAt == 0u) functionsAt = at;
    }
    Require(functionsAt != 0u && u32 != 0u && u64 != 0u && pushLoad != 0u, "narrow address stores: the storing program lacks the types or the push constant load the address term needs");
    std::vector<std::uint32_t> added;
    if (boolean == 0u) {
        boolean = bound++;
        added.insert(added.end(), {2u << 16u | spv::OpTypeBool, boolean});
    }
    std::uint32_t pair = pairVectors.contains(u32) ? pairVectors.at(u32) : 0u;
    if (pair == 0u) {
        pair = bound++;
        added.insert(added.end(), {4u << 16u | spv::OpTypeVector, pair, u32, 2u});
    }
    const auto constant = [&](std::uint32_t value) {
        const auto id = bound++;
        added.insert(added.end(), {4u << 16u | spv::OpConstant, u32, id, value});
        return id;
    };
    const auto truth = bound++;
    added.insert(added.end(), {3u << 16u | spv::OpConstantTrue, boolean, truth});
    const auto zero = bound++;
    added.insert(added.end(), {5u << 16u | spv::OpConstant, u64, zero, 0u, 0u});
    const auto low = constant(5u);
    const auto firstHigh = constant(0xf0000000u);
    const auto secondHigh = constant(0xffc00000u);
    const auto scale = constant(4u);
    const auto threeBits = constant(7u);
    std::vector<std::uint32_t> body;
    std::size_t patched = 0;
    for (std::size_t at = functionsAt; at < module.size(); at += module[at] >> 16u) {
        const auto opcode = module[at] & 0xffffu;
        const auto count = module[at] >> 16u;
        const auto found = count == 7u && opcode == spv::OpFunctionCall ? resultTypes.find(module[at + 4]) : resultTypes.end();
        if (found == resultTypes.end() || found->second != u64) {
            body.insert(body.end(), module.begin() + static_cast<std::ptrdiff_t>(at), module.begin() + static_cast<std::ptrdiff_t>(at + count));
            continue;
        }
        const auto address = module[at + 4];
        auto replaced = address;
        if (term == AddressTerm::ConstantHalves || term == AddressTerm::MaskedHigh || term == AddressTerm::LoadedHigh) {
            auto chosen = term == AddressTerm::ConstantHalves ? firstHigh : pushLoad;
            if (term == AddressTerm::MaskedHigh) {
                chosen = bound++;
                body.insert(body.end(), {5u << 16u | spv::OpBitwiseAnd, u32, chosen, pushLoad, threeBits});
            }
            const auto high = bound++;
            body.insert(body.end(), {6u << 16u | spv::OpSelect, u32, high, truth, chosen, secondHigh});
            const auto halves = bound++;
            body.insert(body.end(), {5u << 16u | spv::OpCompositeConstruct, pair, halves, low, high});
            const auto offset = bound++;
            body.insert(body.end(), {4u << 16u | spv::OpBitcast, u64, offset, halves});
            replaced = bound++;
            body.insert(body.end(), {5u << 16u | spv::OpIAdd, u64, replaced, address, offset});
        } else {
            auto other = zero;
            if (term == AddressTerm::OffsetJoin) {
                const auto product = bound++;
                body.insert(body.end(), {5u << 16u | spv::OpIMul, u32, product, pushLoad, scale});
                other = bound++;
                body.insert(body.end(), {4u << 16u | spv::OpUConvert, u64, other, product});
            }
            replaced = bound++;
            body.insert(body.end(), {6u << 16u | spv::OpSelect, u64, replaced, truth, address, other});
        }
        body.insert(body.end(), module.begin() + static_cast<std::ptrdiff_t>(at), module.begin() + static_cast<std::ptrdiff_t>(at + count));
        body[body.size() - count + 4u] = replaced;
        ++patched;
    }
    Require(patched != 0u, "narrow address stores: the storing program has no address lookup call to give an address term");
    std::vector<std::uint32_t> words(module.begin(), module.begin() + static_cast<std::ptrdiff_t>(functionsAt));
    words.insert(words.end(), added.begin(), added.end());
    words.insert(words.end(), body.begin(), body.end());
    words[3] = bound;
    return words;
}

void AddressTerms(const GuestBlocks& guest, const ShaderRecompiler::SpirvTarget& target) {
    using AgcDriver::Graphics::AnalyzeStoreBases;
    using AgcDriver::Graphics::StoreBaseRefusalName;
    const auto storer = Compile(StoreGlobalCode, BaseUserData(guest.First() + BaseOffset), target);
    const auto direct = AgcDriver::Graphics::SpirvStoreBases(storer.spirv.Words());
    Require(direct.has_value() && direct->size() == 1u, "narrow address stores: the store from a user data base does not resolve to one base");
    const auto analyzed = [&](AddressTerm term) { return AnalyzeStoreBases(WithAddressTerm(storer.spirv.Words(), term)); };
    const auto describe = [](const AgcDriver::Graphics::StoreBaseAnalysis& analysis) { return std::string(StoreBaseRefusalName(analysis.refusal)) + " " + analysis.text; };
    const auto halves = analyzed(AddressTerm::ConstantHalves);
    Require(halves.bases.has_value() && *halves.bases == *direct, "narrow address stores: an offset composed from a constant low half and constant high halves does not leave the base as it is (" + describe(halves) + ")");
    const auto masked = analyzed(AddressTerm::MaskedHigh);
    Require(masked.bases.has_value() && *masked.bases == *direct, "narrow address stores: an offset whose high half is a loaded word masked to 3 bits does not leave the base as it is (" + describe(masked) + ")");
    const auto loaded = analyzed(AddressTerm::LoadedHigh);
    Require(!loaded.bases.has_value(), "narrow address stores: a value composed with a loaded high half that pairs with no low half was taken as an offset");
    const auto zero = analyzed(AddressTerm::ZeroJoin);
    Require(zero.bases.has_value() && *zero.bases == *direct, "narrow address stores: a select between the base and the constant 0 does not leave the base as it is (" + describe(zero) + ")");
    const auto offset = analyzed(AddressTerm::OffsetJoin);
    Require(!offset.bases.has_value(), "narrow address stores: a select between the base and a computed offset resolves to a base");
}

void StoreThroughDescriptor(AgcDriver::VulkanDevice& device, const GuestBlocks& guest, bool narrowed) {
    const auto base = guest.First() + DescriptorOffset;
    std::array<std::uint32_t, 16> userData{};
    userData[4] = static_cast<std::uint32_t>(base);
    userData[5] = static_cast<std::uint32_t>((base >> 32u) & 0xffffu) | (DescriptorStride << 16u);
    userData[6] = DescriptorLanes * 4u;
    userData[7] = RawWord3;
    const std::array<ShaderRecompiler::MemoryRegion, 2> regions{{
        {reinterpret_cast<std::uintptr_t>(StoreDescriptorCode.data()), std::as_bytes(std::span<const std::uint32_t>(StoreDescriptorCode))},
        {static_cast<std::uintptr_t>(guest.First()), std::as_bytes(std::span<const std::uint32_t>(guest.Words(0), BlockBytes / 4u))},
    }};
    const ShaderRecompiler::ShaderComputeStageInfo compute{{DescriptorLanes, 1, 1}, 0u, {false, false, false}, false, 1};
    ShaderRecompiler::RecompileRequest request{
        {ShaderStage::Compute, reinterpret_cast<std::uintptr_t>(StoreDescriptorCode.data()), StoreDescriptorCode, 0, {}},
        {DescriptorLanes, 0, userData, compute, std::nullopt, std::nullopt, regions},
        device.ComputeTarget(DescriptorLanes),
        {0, 0, 0, 128}
    };
    const auto handle = ShaderRecompiler::PrepareShader(request);
    ShaderRecompiler::RequestMemoryView view(request.context.memory);
    const auto runtime = view.MakeRuntime(request.context.userData, request.shader.codeAddress);
    const auto capture = ShaderRecompiler::CaptureResources(request, runtime, *handle);
    const auto result = ShaderRecompiler::MaterializeShader(request, *capture, *handle);
    const auto bases = AgcDriver::Graphics::SpirvStoreBases(result->spirv.Words());
    Require(bases.has_value() && bases->size() == 1u, "narrow address stores: the store through a buffer descriptor in user data does not resolve to one base");
    Require((bases->front().high.mask & 0xffff0000u) == 0u, "narrow address stores: the descriptor base's high half keeps the stride bits");
    device.Dispatch(*result, 1u, 1u, 1u, {}, request.shader.codeAddress);
    const auto inside = PendingAt(guest.First() + QueryOffset);
    Require(inside.reach && inside.writer == inside.open, "narrow address stores: a read inside the descriptor's block does not wait for the storing dispatch");
    const auto outside = PendingAt(guest.Second() + TargetOffset);
    if (narrowed) {
        Require(!outside.reach && outside.writer == 0u, "narrow address stores: a read of the other block waits for a store through a descriptor in the first (serial " + std::to_string(outside.writer) + ")");
    } else {
        Require(outside.reach && outside.writer == outside.open, "narrow address stores: without the switch the descriptor store does not reach the whole space");
    }
    device.WaitIdle();
    for (std::uint32_t lane = 0; lane < DescriptorLanes; ++lane) {
        Require(guest.Words(DescriptorOffset)[lane] == Described, "narrow address stores: lane " + std::to_string(lane) + " of the store through a descriptor did not reach guest memory");
    }
}

}

int main(int argc, char** argv) {
    try {
        if (argc >= 3 && std::string(argv[1]) == "--analyze") {
            for (int index = 2; index < argc; ++index) {
                std::FILE* file = std::fopen(argv[index], "rb");
                Require(file != nullptr, std::string("narrow address stores: cannot open ") + argv[index]);
                std::vector<std::uint32_t> words;
                std::uint32_t word = 0;
                while (std::fread(&word, sizeof(word), 1, file) == 1) words.push_back(word);
                std::fclose(file);
                const auto analysis = AgcDriver::Graphics::AnalyzeStoreBases(words);
                std::printf("%s: %s (detail 0x%x) %zu bases %s\n", argv[index], AgcDriver::Graphics::StoreBaseRefusalName(analysis.refusal), analysis.detail, analysis.bases ? analysis.bases->size() : 0u, analysis.text.c_str());
            }
            return 0;
        }
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        const bool narrowed = AgcDriver::Graphics::NarrowAddressStoresEnabled();
        GuestBlocks guest;
        const auto target = device->Target();
        device->WaitIdle();
        StoreFromKnownBase(*device, guest, target, narrowed);
        StoreThroughLoadedPointer(*device, guest, target);
        NestedChainLoad(guest, target);
        AddressTerms(guest, target);
        if (ShaderRecompiler::RuntimeBufferDescriptors::Requested()) StoreThroughDescriptor(*device, guest, narrowed);
        std::puts(narrowed ? "narrow address stores tests passed (narrowed)" : "narrow address stores tests passed (whole space)");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
