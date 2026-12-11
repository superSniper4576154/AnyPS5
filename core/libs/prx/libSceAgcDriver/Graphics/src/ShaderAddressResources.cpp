#include "prx/libSceAgcDriver/Graphics/include/ShaderResources.hpp"
#include "prx/libSceAgcDriver/Graphics/include/SpirvStoreProof.hpp"
#include "prx/libSceAgcDriver/Execution/include/ProfileOutput.hpp"
#include "SpirvStoredPointers.hpp"
#include <spirv/unified1/spirv.hpp>
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <map>
#include <mutex>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace AgcDriver::Graphics {

namespace {

bool definesNoPointerValue(std::uint32_t opcode) {
    switch (static_cast<spv::Op>(opcode)) {
    case spv::OpTypePointer:
    case spv::OpTypeUntypedPointerKHR:
    case spv::OpTypeForwardPointer:
    case spv::OpName:
    case spv::OpMemberName:
    case spv::OpDecorate:
    case spv::OpMemberDecorate:
    case spv::OpDecorateId:
    case spv::OpDecorateString:
    case spv::OpMemberDecorateString:
        return true;
    default:
        return false;
    }
}

bool referencesNoValue(std::uint32_t opcode) {
    switch (static_cast<spv::Op>(opcode)) {
    case spv::OpCapability:
    case spv::OpExtension:
    case spv::OpExtInstImport:
    case spv::OpMemoryModel:
    case spv::OpEntryPoint:
    case spv::OpExecutionMode:
    case spv::OpExecutionModeId:
    case spv::OpSource:
    case spv::OpSourceExtension:
    case spv::OpString:
    case spv::OpLine:
    case spv::OpNoLine:
    case spv::OpModuleProcessed:
    case spv::OpConstantTrue:
    case spv::OpConstantFalse:
    case spv::OpConstant:
    case spv::OpConstantComposite:
    case spv::OpConstantNull:
    case spv::OpSpecConstantTrue:
    case spv::OpSpecConstantFalse:
    case spv::OpSpecConstant:
    case spv::OpSpecConstantComposite:
    case spv::OpSpecConstantOp:
        return true;
    default:
        return definesNoPointerValue(opcode) || (opcode >= spv::OpTypeVoid && opcode <= spv::OpTypeForwardPointer);
    }
}

bool storesProvenOutsideGuestMemory(const ShaderRecompiler::SharedSpirv& spirv, std::uint64_t hash) {
    const auto started = std::chrono::steady_clock::now();
    const bool proven = SpirvStoresOutsideGuestMemory(spirv.Words()) || StoresProvenForTest();
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    if (!profile) return proven;
    static std::atomic<std::uint64_t> examined{0};
    static std::atomic<std::uint64_t> found{0};
    static std::atomic<std::uint64_t> microseconds{0};
    const auto us = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - started).count());
    const auto count = examined.fetch_add(1, std::memory_order_relaxed) + 1u;
    const auto provenCount = found.fetch_add(proven ? 1u : 0u, std::memory_order_relaxed) + (proven ? 1u : 0u);
    const auto total = microseconds.fetch_add(us, std::memory_order_relaxed) + us;
    if (proven || std::has_single_bit(count)) AgcDriver::ProfilePrint_nid_no_patch("[store-proof] module %016llx (%zu words) %s in %.2f ms; %llu of %llu storing modules proven to store outside guest memory, %.1f ms in all\n", static_cast<unsigned long long>(hash), spirv.Words().size(), proven ? "proven" : "open", static_cast<double>(us) / 1000.0, static_cast<unsigned long long>(provenCount), static_cast<unsigned long long>(count), static_cast<double>(total) / 1000.0);
    return proven;
}

bool storesThroughAddressesCached(const ShaderRecompiler::SharedSpirv& spirv) {
    static std::mutex mutex;
    static std::map<std::pair<std::uint64_t, std::uint64_t>, bool> known;
    const auto hash = spirv.ContentHash();
    const std::pair key{hash.low, hash.high};
    {
        std::lock_guard lock(mutex);
        if (const auto found = known.find(key); found != known.end()) return found->second;
    }
    const bool stores = SpirvStoresThroughAddresses(spirv.Words()) && !(StoreProofEnabled() && storesProvenOutsideGuestMemory(spirv, hash.low));
    std::lock_guard lock(mutex);
    known.emplace(key, stores);
    return stores;
}

bool faultReportOnlyCached(const ShaderRecompiler::SharedSpirv& spirv, std::uint32_t set, std::uint32_t binding) {
    static std::mutex mutex;
    static std::map<std::tuple<std::uint64_t, std::uint64_t, std::uint32_t, std::uint32_t>, bool> known;
    const auto hash = spirv.ContentHash();
    const std::tuple key{hash.low, hash.high, set, binding};
    {
        std::lock_guard lock(mutex);
        if (const auto found = known.find(key); found != known.end()) return found->second;
    }
    const bool reportOnly = SpirvFaultReportOnly(spirv.Words(), set, binding);
    std::lock_guard lock(mutex);
    known.emplace(key, reportOnly);
    return reportOnly;
}

StoreBaseAnalysis storeBasesCached(const ShaderRecompiler::SharedSpirv& spirv) {
    static std::mutex mutex;
    static std::map<std::pair<std::uint64_t, std::uint64_t>, StoreBaseAnalysis> known;
    const auto hash = spirv.ContentHash();
    const std::pair key{hash.low, hash.high};
    {
        std::lock_guard lock(mutex);
        if (const auto found = known.find(key); found != known.end()) return found->second;
    }
    auto analysis = AnalyzeStoreBases(spirv.Words());
    static const bool dumpRefused = std::getenv("APS5_DUMP_NARROW_REFUSED") != nullptr;
    if (dumpRefused && !analysis.bases.has_value()) {
        char path[96];
        std::snprintf(path, sizeof(path), "narrow-refused-%016llx%016llx.spv", static_cast<unsigned long long>(hash.high), static_cast<unsigned long long>(hash.low));
        const auto words = spirv.Words();
        if (auto* file = std::fopen(path, "wb"); file != nullptr) {
            std::fwrite(words.data(), sizeof(std::uint32_t), words.size(), file);
            std::fclose(file);
        }
    }
    std::lock_guard lock(mutex);
    return known.emplace(key, std::move(analysis)).first->second;
}

bool replacedSpecialization(std::uint32_t id) {
    namespace Specialization = ShaderRecompiler::PipelineSpecialization;
    return Specialization::IsAtomicLockTable(id) || id == Specialization::MeshLayerBase || id == Specialization::MeshLayerCount || id == Specialization::StorePages || id == Specialization::WorkgroupMergeSingle || (id >= Specialization::WorkgroupOffsetBase && id < Specialization::WorkgroupOffsetBase + Specialization::WorkgroupOffsetWords);
}

}

bool ShaderStoresThroughAddresses(const ShaderRecompiler::SharedSpirv& spirv) {
    return storesThroughAddressesCached(spirv);
}

bool SpirvStoresThroughAddresses(std::span<const std::uint32_t> words) {
    if (words.size() < 5 || words[0] != spv::MagicNumber) return true;
    std::unordered_set<std::uint32_t> pointerTypes;
    const bool readable = ForEachInstruction(words, [&](std::uint32_t opcode, std::span<const std::uint32_t> instruction) {
        if ((opcode == spv::OpTypePointer || opcode == spv::OpTypeUntypedPointerKHR) && instruction.size() > 2 && instruction[2] == spv::StorageClassPhysicalStorageBuffer) pointerTypes.insert(instruction[1]);
    });
    if (!readable) return true;
    if (pointerTypes.empty()) return false;
    std::unordered_set<std::uint32_t> pointers;
    ForEachInstruction(words, [&](std::uint32_t opcode, std::span<const std::uint32_t> instruction) {
        if (instruction.size() > 2 && !definesNoPointerValue(opcode) && pointerTypes.contains(instruction[1])) pointers.insert(instruction[2]);
    });
    const auto heapHeader = HeapHeaderPointers(words);
    bool stores = false;
    ForEachInstruction(words, [&](std::uint32_t opcode, std::span<const std::uint32_t> instruction) {
        const auto pointer = PointerOperandStored(opcode, instruction);
        const bool extendedWithPointer = opcode == spv::OpExtInst && std::any_of(instruction.begin() + static_cast<std::ptrdiff_t>(std::min<std::size_t>(5u, instruction.size())), instruction.end(), [&](std::uint32_t operand) { return pointers.contains(operand); });
        stores = stores || extendedWithPointer || (pointer != 0 && pointers.contains(pointer) && !heapHeader.contains(pointer));
    });
    return stores;
}

bool SpirvFaultReportOnly(std::span<const std::uint32_t> words, std::uint32_t set, std::uint32_t binding) {
    constexpr std::uint32_t reportWords = sizeof(ShaderRecompiler::BdaAbi::Fault) / sizeof(std::uint32_t);
    if (words.size() < 5 || words[0] != spv::MagicNumber) return false;
    std::unordered_map<std::uint32_t, std::uint32_t> sets;
    std::unordered_map<std::uint32_t, std::uint32_t> bindings;
    std::unordered_map<std::uint32_t, std::uint32_t> constants;
    std::unordered_map<std::uint32_t, std::pair<std::uint32_t, std::uint32_t>> selects;
    const bool readable = ForEachInstruction(words, [&](std::uint32_t opcode, std::span<const std::uint32_t> instruction) {
        if (opcode == spv::OpDecorate && instruction.size() == 4 && instruction[2] == spv::DecorationDescriptorSet) sets[instruction[1]] = instruction[3];
        if (opcode == spv::OpDecorate && instruction.size() == 4 && instruction[2] == spv::DecorationBinding) bindings[instruction[1]] = instruction[3];
        if (opcode == spv::OpConstant && instruction.size() == 4) constants[instruction[2]] = instruction[3];
        if (opcode == spv::OpSelect && instruction.size() == 6) selects[instruction[2]] = {instruction[4], instruction[5]};
    });
    if (!readable) return false;
    std::unordered_set<std::uint32_t> buffers;
    for (const auto& [id, number] : bindings) {
        if (const auto found = sets.find(id); number == binding && found != sets.end() && found->second == set) buffers.insert(id);
    }
    const auto constantBelow = [&](std::uint32_t id, std::uint32_t limit) {
        const auto below = [&](std::uint32_t value) {
            const auto found = constants.find(value);
            return found != constants.end() && found->second < limit;
        };
        const auto selected = selects.find(id);
        return below(id) || (selected != selects.end() && below(selected->second.first) && below(selected->second.second));
    };
    const auto chainsBuffer = [&](std::uint32_t opcode, std::span<const std::uint32_t> instruction) {
        return (opcode == spv::OpAccessChain || opcode == spv::OpInBoundsAccessChain) && instruction.size() > 3 && buffers.contains(instruction[3]);
    };
    bool reportOnly = !buffers.empty();
    std::unordered_set<std::uint32_t> reportPointers;
    ForEachInstruction(words, [&](std::uint32_t opcode, std::span<const std::uint32_t> instruction) {
        if (!chainsBuffer(opcode, instruction)) return;
        reportOnly = reportOnly && instruction.size() == 6 && constantBelow(instruction[4], 1) && constantBelow(instruction[5], reportWords);
        reportPointers.insert(instruction[2]);
    });
    ForEachInstruction(words, [&](std::uint32_t opcode, std::span<const std::uint32_t> instruction) {
        if (!reportOnly || referencesNoValue(opcode) || chainsBuffer(opcode, instruction) || (opcode == spv::OpVariable && instruction.size() > 2 && buffers.contains(instruction[2]))) return;
        const auto accessed = opcode == spv::OpLoad || opcode == spv::OpAtomicLoad ? (instruction.size() > 3 ? instruction[3] : 0u) : PointerOperandStored(opcode, instruction);
        const auto references = std::count_if(instruction.begin() + 1, instruction.end(), [&](std::uint32_t word) { return buffers.contains(word) || reportPointers.contains(word); });
        reportOnly = references == (reportPointers.contains(accessed) ? 1 : 0);
    });
    return reportOnly;
}

void ShaderResources::prepareAddressBindings(std::span<const CompiledShader> shaders, std::span<const GuestMemorySnapshot> snapshots) {
    checkAddressBindings(shaders);
    if (usesBda) {
        Require(context.bufferDeviceAddress, "buffer device address is not enabled");
        static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
        guestMemory.AcquireRegistered();
        if (!bdaReadOnly) guestMemory.AllowAddressStores();
        const auto snapshotsStart = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        for (const auto& snapshot : snapshots) guestMemory.AddSnapshot(snapshot);
        if (profile) GuestBufferMemory::CountAddressBuild(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - snapshotsStart).count());
    }
}

void ShaderResources::checkAddressBindings(std::span<const CompiledShader> shaders) {
    static const bool loopGuarded = std::getenv("APS5_LOOP_GUARD") != nullptr;
    for (const auto& shader : shaders) {
        Require(shader.program != nullptr, "missing compiled shader");
        std::uint32_t tables = 0;
        std::uint32_t faults = 0;
        for (const auto& binding : shader.program->bindings) {
            if (binding.role != ShaderRecompiler::DescriptorRole::BdaPagetable && binding.role != ShaderRecompiler::DescriptorRole::FaultBuffer) continue;
            Require(binding.kind == ShaderRecompiler::DescriptorKind::StorageBuffer && binding.count == 1 && binding.guestDescriptor.empty() && !binding.readOnly, "invalid BDA descriptor contract");
            if (binding.role == ShaderRecompiler::DescriptorRole::BdaPagetable) {
                ++tables;
            } else {
                ++faults;
                faultReportOnly = faultReportOnly && faultReportOnlyCached(shader.program->spirv, binding.descriptorSet, binding.binding);
            }
        }
        const bool faultOnly = tables == 0 && faults == 1 && shader.program->bdaAbiVersion == ShaderRecompiler::BdaAbi::Version;
        Require((tables == faults || faultOnly) && tables <= 1 && faults <= 1, "invalid BDA table and fault descriptors");
        Require(shader.program->bdaAbiVersion == (faults == 0 ? 0u : ShaderRecompiler::BdaAbi::Version), "incompatible BDA ABI version");
        // Rect-list validation needs a fault buffer, but never accesses guest addresses.
        usesBda = usesBda || tables != 0;
        if (tables != 0 && storesThroughAddressesCached(shader.program->spirv)) bdaReadOnly = false;
        usesFaultBuffer = usesFaultBuffer || faults != 0;
        faultsDropped = faultsDropped || (tables != 0 && (faults == 0 || (shader.program->leanOverhead & ShaderRecompiler::BdaAbi::LeanFaultRecords) != 0u));
        const bool tableFaultsOnly = std::any_of(shader.program->bindings.begin(), shader.program->bindings.end(), [](const ShaderRecompiler::DescriptorBinding& binding) { return binding.role == ShaderRecompiler::DescriptorRole::ImageTableMap; });
        faultChecks = faultChecks || tables != 0 || (faults != 0 && (!tableFaultsOnly || shader.program->imageTableFaults != 0 || shader.program->poisonedSrtReads != 0 || shader.program->windowLaneGuards != 0 || shader.program->descriptorFaults != 0 || shader.program->splitStateLanes != 0 || loopGuarded));
    }
}

void ShaderResources::collectStoreBases(std::span<const CompiledShader> shaders) {
    storeBases.reset();
    storeRefusal = StoreBaseRefusal::NotRun;
    storeRefusalDetail = 0;
    storeRefusalText.clear();
    const auto refuse = [&](StoreBaseRefusal reason, std::uint32_t detail) {
        storeRefusal = reason;
        storeRefusalDetail = detail;
    };
    if (!usesBda || bdaReadOnly) return;
    if (!NarrowAddressStoresEnabled()) return refuse(StoreBaseRefusal::Off, 0u);
    std::vector<std::uint64_t> result;
    for (const auto& shader : shaders) {
        Require(shader.program != nullptr, "missing compiled shader");
        const bool table = std::any_of(shader.program->bindings.begin(), shader.program->bindings.end(), [](const ShaderRecompiler::DescriptorBinding& binding) { return binding.role == ShaderRecompiler::DescriptorRole::BdaPagetable; });
        if (!table || !storesThroughAddressesCached(shader.program->spirv)) continue;
        const auto analysis = storeBasesCached(shader.program->spirv);
        if (!analysis.bases.has_value()) {
            storeRefusalText = analysis.text;
            return refuse(analysis.refusal, analysis.detail);
        }
        for (const auto& base : *analysis.bases) {
            StoreBaseRefusal why = StoreBaseRefusal::Other;
            std::uint32_t detail = 0;
            const auto low = storeBaseWord(shader, base.low, why, detail);
            if (!low.has_value()) return refuse(why, detail);
            const auto high = storeBaseWord(shader, base.high, why, detail);
            if (!high.has_value()) return refuse(why, detail);
            const auto address = std::uint64_t{*high} << 32u | *low;
            if (std::find(result.begin(), result.end(), address) == result.end()) result.push_back(address);
        }
    }
    storeBases = std::move(result);
    refuse(StoreBaseRefusal::None, 0u);
}

std::optional<std::uint32_t> ShaderResources::storeBaseWord(const CompiledShader& shader, const StoreBaseWord& word, StoreBaseRefusal& why, std::uint32_t& detail) const {
    const auto refuse = [&](StoreBaseRefusal reason, std::uint32_t value) {
        why = reason;
        detail = value;
        return std::nullopt;
    };
    const auto& program = *shader.program;
    if (word.source == StoreBaseWord::Source::Constant) return word.index & word.mask;
    auto element = word.index;
    if (word.specialized) {
        if (replacedSpecialization(word.specId)) return refuse(StoreBaseRefusal::Specialization, word.specId);
        const auto found = std::find_if(program.specialization.begin(), program.specialization.end(), [&](const ShaderRecompiler::PipelineSpecializationConstant& constant) { return constant.id == word.specId; });
        if (found == program.specialization.end()) return refuse(StoreBaseRefusal::Specialization, 0x80000000u | word.specId);
        element += found->value;
    }
    if (word.source == StoreBaseWord::Source::Push) {
        const auto& push = program.pushConstants;
        const auto pushDataBytes = program.stencilReferences.empty() ? push.size() : std::min<std::size_t>(push.size(), program.stencilReferenceDword * sizeof(std::uint32_t));
        const auto byte = std::uint64_t{element} * 4u;
        if (byte < shader.pushConstantOffset || byte + 4u > std::uint64_t{shader.pushConstantOffset} + pushDataBytes) return refuse(StoreBaseRefusal::PushRange, element);
        const bool patched = std::any_of(allocations.begin(), allocations.end(), [&](const Allocation& allocation) { return allocation.pushByte >= 0 && static_cast<std::uint64_t>(allocation.pushByte) >= byte && static_cast<std::uint64_t>(allocation.pushByte) < byte + 4u; });
        if (patched) return refuse(StoreBaseRefusal::Patched, 1u);
        std::uint32_t value = 0;
        std::memcpy(&value, push.data() + (byte - shader.pushConstantOffset), sizeof(value));
        return value & word.mask;
    }
    const auto binding = std::find_if(program.bindings.begin(), program.bindings.end(), [&](const ShaderRecompiler::DescriptorBinding& candidate) { return candidate.descriptorSet == word.set && candidate.binding == word.binding; });
    if (binding == program.bindings.end()) return refuse(StoreBaseRefusal::Source, 0x100000u | word.binding);
    if (word.arrayed) return refuse(StoreBaseRefusal::Source, 0x400000u | static_cast<std::uint32_t>(binding->role));
    if (binding->role != ShaderRecompiler::DescriptorRole::ShaderData && binding->role != ShaderRecompiler::DescriptorRole::FlattenedSrt) return refuse(StoreBaseRefusal::Source, 0x200000u | static_cast<std::uint32_t>(binding->role));
    if (element >= binding->guestDescriptor.size()) return refuse(StoreBaseRefusal::Index, 0x300000u | (element & 0xfffffu));
    const auto held = std::find_if(bindings.begin(), bindings.end(), [&](const Binding& candidate) { return candidate.layout.binding == binding->binding; });
    if (held == bindings.end() || held->allocations.size() != 1u) return refuse(StoreBaseRefusal::Other, 10u);
    const auto data = static_cast<std::int64_t>(held->allocations.front());
    const bool patched = std::any_of(allocations.begin(), allocations.end(), [&](const Allocation& allocation) { return allocation.dataAllocation == data && allocation.dataByte / 4u == element; });
    if (patched) return refuse(StoreBaseRefusal::Patched, 2u);
    return binding->guestDescriptor[element] & word.mask;
}

void ShaderResources::prepareSplit(std::span<const CompiledShader> shaders, std::span<const GuestMemorySnapshot> snapshots) {
    const auto start = std::chrono::steady_clock::now();
    checkAddressBindings(shaders);
    if (!usesBda) return;
    Require(context.bufferDeviceAddress, "buffer device address is not enabled");
    if (const auto refused = guestMemory.AcquireRegisteredUnordered(); refused.has_value()) {
        NoteSplitFallback(*refused, 0);
        return;
    }
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    const auto elapsedUs = [&] { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count(); };
    try {
        if (!bdaReadOnly) guestMemory.AllowAddressStores();
        const auto snapshotsStart = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        for (const auto& snapshot : snapshots) guestMemory.AddSnapshot(snapshot);
        if (profile) GuestBufferMemory::CountAddressBuild(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - snapshotsStart).count());
        buildPrepare(shaders, nullptr, 0, 0, 0);
    } catch (...) {
        splitState = SplitState::Abandoned;
        NoteSplitFallback(SplitFallback::Threw, elapsedUs());
        return;
    }
    if (!guestMemory.UnorderedIntact()) {
        splitState = SplitState::Abandoned;
        NoteSplitFallback(SplitFallback::Dissolved, elapsedUs());
        return;
    }
    unlockedPrepare = true;
    splitState = SplitState::Prepared;
    splitPrepareUs = elapsedUs();
    NoteSplitPrepared();
}

VkDescriptorBufferInfo ShaderResources::descriptor(Allocation& allocation) {
    if (allocation.guest) return wholeDwordRange(guestMemory.Descriptor(allocation.address, allocation.size, allocation.adjustment));
    if (allocation.role == ShaderRecompiler::DescriptorRole::GuestBuffers) {
        const auto placeholder = allocation.oversized ? context.oversizedBuffer : context.emptyBuffer;
        Require(placeholder != VK_NULL_HANDLE, "no placeholder buffer for a null V#");
        return {placeholder, 0, allocation.size};
    }
    if (allocation.role == ShaderRecompiler::DescriptorRole::BdaPagetable || allocation.role == ShaderRecompiler::DescriptorRole::FaultBuffer) {
        Require(bda != nullptr, "BDA descriptors have no memory owner");
        return allocation.role == ShaderRecompiler::DescriptorRole::BdaPagetable ? bda->Table() : bda->Fault();
    }
    Require(allocation.buffer != nullptr, "shader data has no buffer owner");
    return {allocation.buffer->Handle(), 0, allocation.size};
}

VkDescriptorBufferInfo ShaderResources::wholeDwordRange(VkDescriptorBufferInfo info) const {
    if (context.exactRobustLoads && info.range >= 4u) info.range &= ~VkDeviceSize{3};
    return info;
}

}
