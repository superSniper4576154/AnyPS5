#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Dispatch/DispatchCache.hpp"
#include "ControlFlow/GraphBuilder.hpp"
#include "Optimization/ResourceProgram.hpp"
#include "Optimization/SrtWalker.hpp"
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>

namespace AgcDriver::DriverDetail {

namespace {

struct HeldCharges {
    std::mutex mutex;
    std::map<std::pair<const void*, const void*>, std::uint64_t> counts;
};

HeldCharges& heldCharges() {
    static HeldCharges charges;
    return charges;
}

}

bool DispatchShapeKey() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_DISPATCH_SHAPE_KEY");
        return text != nullptr && text[0] != '\0' && text[0] != '0';
    }();
    return enabled;
}

bool DispatchHeldWords() {
    static const bool enabled = DispatchShapeKey() && std::getenv("APS5_NO_DISPATCH_HELD_WORDS") == nullptr;
    return enabled;
}

std::uint64_t VerifyDispatchHitsEvery() {
    static const std::uint64_t every = [] {
        const char* text = std::getenv("APS5_VERIFY_DISPATCH_HITS");
        return text != nullptr ? static_cast<std::uint64_t>(std::strtoull(text, nullptr, 10)) : std::uint64_t{0};
    }();
    return every;
}

UserWordsMatch MatchUserWords(const DispatchVariant& variant, std::span<const std::uint32_t> userData) {
    if (!variant.shapeKeyed || variant.userWords.size() != userData.size()) return UserWordsMatch::Fixed;
    auto match = UserWordsMatch::Equal;
    for (std::size_t index = 0; index < userData.size(); ++index) {
        if (variant.userWords[index] == userData[index]) continue;
        if (index >= 64u) return UserWordsMatch::Fixed;
        const auto bit = std::uint64_t{1} << index;
        if ((variant.userWordsFixed & bit) != 0) return UserWordsMatch::Fixed;
        if ((variant.userWordsData & bit) != 0) match = UserWordsMatch::Patched;
        else if (match == UserWordsMatch::Equal) match = UserWordsMatch::Ignored;
    }
    return match;
}

std::shared_ptr<const ShaderRecompiler::RecompileResult> PatchUserWords(const DispatchVariant& variant, const ShaderRecompiler::RecompileResult& compiled, std::span<const std::uint32_t> userData) {
    auto patched = std::make_shared<ShaderRecompiler::RecompileResult>(compiled);
    const auto slots = variant.userWordSlots.size();
    if (variant.userWordsBinding == DispatchVariant::NoFlatBinding) {
        if (patched->pushConstants.size() < slots * sizeof(std::uint32_t)) throw std::runtime_error("dispatch cache: a forwarded user word lies outside the push data");
    } else if (variant.userWordsBinding >= patched->bindings.size() || patched->bindings[variant.userWordsBinding].guestDescriptor.size() < slots) {
        throw std::runtime_error("dispatch cache: a forwarded user word lies outside the shader data");
    }
    for (std::size_t slot = 0; slot < slots; ++slot) {
        const auto index = variant.userWordSlots[slot];
        if (index >= userData.size()) throw std::runtime_error("dispatch cache: a forwarded user word is past the dispatch's user data");
        const auto value = userData[index];
        if (variant.userWordsBinding == DispatchVariant::NoFlatBinding) std::memcpy(patched->pushConstants.data() + slot * sizeof(std::uint32_t), &value, sizeof(value));
        else patched->bindings[variant.userWordsBinding].guestDescriptor[slot] = value;
    }
    return patched;
}

void ClassifyUserWords(DispatchVariant& variant, std::span<const std::uint32_t> userData, const ShaderRecompiler::ResourceCapture* capture) {
    variant.shapeKeyed = true;
    variant.userWords.assign(userData.begin(), userData.end());
    variant.userWordsFixed = ~std::uint64_t{0};
    variant.userWordsData = 0;
    variant.userWordsBinding = DispatchVariant::NoFlatBinding;
    variant.userWordSlots.clear();
    if (capture == nullptr || capture->plan == nullptr || !capture->plan->srtPlanComplete || variant.linking != nullptr || variant.compiled == nullptr || userData.size() > 64u) return;
    const auto& compiled = *variant.compiled;
    const auto& slots = compiled.shaderDataUserWords;
    std::uint32_t binding = DispatchVariant::NoFlatBinding;
    bool placed = !slots.empty();
    if (placed && !compiled.pushConstants.empty()) {
        placed = compiled.pushConstants.size() >= slots.size() * sizeof(std::uint32_t);
    } else if (placed) {
        for (std::size_t b = 0; b < compiled.bindings.size(); ++b) {
            if (compiled.bindings[b].role != ShaderRecompiler::DescriptorRole::ShaderData) continue;
            binding = static_cast<std::uint32_t>(b);
            break;
        }
        placed = binding != DispatchVariant::NoFlatBinding && compiled.bindings[binding].guestDescriptor.size() >= slots.size();
    }
    std::uint64_t forwarded = 0;
    for (std::size_t slot = 0; placed && slot < slots.size(); ++slot) {
        const auto index = slots[slot];
        if (index >= userData.size()) {
            placed = false;
            break;
        }
        std::uint32_t stored = 0;
        if (binding == DispatchVariant::NoFlatBinding) std::memcpy(&stored, compiled.pushConstants.data() + slot * sizeof(std::uint32_t), sizeof(stored));
        else stored = compiled.bindings[binding].guestDescriptor[slot];
        if (stored != userData[index]) {
            placed = false;
            break;
        }
        forwarded |= std::uint64_t{1} << index;
    }
    if (!placed) forwarded = 0;
    const auto fixed = capture->userDataUse.asBase | capture->userDataUse.asValue | (compiled.userDataRegisterReads & ~forwarded);
    variant.userWordsFixed = fixed;
    variant.userWordsData = forwarded & ~fixed;
    if (placed && variant.userWordsData != 0) {
        variant.userWordSlots = slots;
        variant.userWordsBinding = binding;
    } else {
        variant.userWordsData = 0;
    }
}

std::uint64_t ChargeHeldWords(const void* cache, const DispatchVariant& variant, bool added) {
    if (variant.held.empty()) return 0;
    auto& charges = heldCharges();
    std::lock_guard lock(charges.mutex);
    std::uint64_t bytes = 0;
    for (const auto& held : variant.held) {
        const auto key = std::pair<const void*, const void*>{cache, held.owner};
        if (added) {
            if (charges.counts[key]++ == 0) bytes += held.ownerBytes;
            continue;
        }
        const auto found = charges.counts.find(key);
        if (found == charges.counts.end()) throw std::logic_error("dispatch cache: held words released that were never charged");
        if (--found->second == 0) {
            bytes += held.ownerBytes;
            charges.counts.erase(found);
        }
    }
    return bytes;
}

void ForgetHeldCharges(const void* cache) {
    auto& charges = heldCharges();
    std::lock_guard lock(charges.mutex);
    auto it = charges.counts.lower_bound(std::pair<const void*, const void*>{cache, nullptr});
    while (it != charges.counts.end() && it->first.first == cache) it = charges.counts.erase(it);
}

bool Driver::stampValidate() {
    static const bool stamp = std::getenv("APS5_DISPATCH_STAMP_VALIDATE") != nullptr;
    return stamp;
}

bool Driver::dataHits() {
    static const bool hits = std::getenv("APS5_NO_DATA_HITS") == nullptr && VulkanDevice::TemplateDataRefresh();
    return hits;
}

bool Driver::verifyDataHits() {
    static const bool verify = std::getenv("APS5_VERIFY_DATA_HITS") != nullptr;
    return verify;
}

std::size_t Driver::dispatchVariants() {
    static const std::size_t variants = [] {
        if (stampValidate()) return std::size_t{1};
        const char* text = std::getenv("APS5_DISPATCH_VARIANTS");
        const auto parsed = text != nullptr ? std::strtoull(text, nullptr, 10) : DispatchShapeKey() ? static_cast<unsigned long long>(MaxDispatchVariants) : 4ull;
        return static_cast<std::size_t>(std::clamp<unsigned long long>(parsed, 1, MaxDispatchVariants));
    }();
    return variants;
}

bool Driver::insertCompare() {
    static const bool compare = std::getenv("APS5_INSERT_COMPARE") != nullptr;
    return compare;
}

std::size_t Driver::dispatchCacheEntries() {
    static const std::size_t entries = [] {
        const char* text = std::getenv("APS5_DISPATCH_CACHE_ENTRIES");
        const auto parsed = text != nullptr ? std::strtoull(text, nullptr, 10) : 0ull;
        if (parsed != 0) return static_cast<std::size_t>(parsed);
        if (stampValidate()) return std::size_t{4096};
        return dispatchVariants() > 2 ? std::size_t{8192} : std::size_t{16384};
    }();
    return entries;
}

std::uint64_t Driver::DispatchCacheBytes() {
    static const std::uint64_t bytes = [] {
        const char* text = std::getenv("APS5_DISPATCH_CACHE_BYTES");
        const auto parsed = text != nullptr ? std::strtoull(text, nullptr, 10) : 0ull;
        return parsed != 0 ? static_cast<std::uint64_t>(parsed) : std::uint64_t{1} << 30u;
    }();
    return bytes;
}

EntryCounters Driver::DispatchCacheCounters() {
    std::lock_guard lock(dispatchCacheMutex);
    return entryCounters;
}

Driver::DispatchCacheFootprint Driver::DispatchCacheSize() {
    std::lock_guard lock(dispatchCacheMutex);
    return {dispatchCache.size(), dispatchCacheVariantBytes};
}

std::uint64_t Driver::variantBytes(const DispatchVariant& variant) {
    const auto held = [](const auto& values) { return static_cast<std::uint64_t>(values.capacity() * sizeof(values[0])); };
    auto bytes = sizeof(DispatchVariant) + held(variant.runs) + held(variant.words) + held(variant.shared) + held(variant.dataPositions) + held(variant.dataSlots) + held(variant.runBases) + held(variant.shaderDataPatches) + held(variant.held) + held(variant.userWords) + held(variant.userWordSlots) + held(variant.captured) + held(variant.spans) + (variant.registeredViews != nullptr ? held(*variant.registeredViews) : 0u) + (variant.vertexInfo != nullptr ? sizeof(ShaderRecompiler::ShaderVertexStageInfo) : 0) + (variant.memory != nullptr ? variant.memory->Bytes() : 0);
    if (variant.linking != nullptr) {
        const auto& link = *variant.linking;
        bytes += sizeof(link) + held(link.callees) + held(link.code) + held(link.tableUserData) + held(link.dependencies);
        for (const auto& code : link.code) bytes += held(code);
        for (const auto& dependency : link.dependencies) bytes += sizeof(*dependency) + held(dependency->words) + held(dependency->runs) + (dependency->stamp != nullptr ? sizeof(*dependency->stamp) : 0u);
        if (link.linked != nullptr) bytes += sizeof(*link.linked) + held(link.linked->code) + held(link.linked->fallbacks);
    }
    return bytes;
}

void Driver::accountVariant(const DispatchVariant& variant, bool added) {
    const auto shared = ChargeHeldWords(this, variant, added);
    if (added) {
        ++dispatchCacheVariants;
        dispatchCacheVariantBytes += variantBytes(variant) + shared;
    } else {
        --dispatchCacheVariants;
        dispatchCacheVariantBytes -= variantBytes(variant) + shared;
    }
}

void Driver::eraseDispatchEntry(std::unordered_map<std::uint64_t, std::shared_ptr<DispatchEntry>>::iterator it) {
    for (const auto& variant : it->second->variants) accountVariant(*variant, false);
    dispatchOrder.erase(it->second->order);
    dispatchCache.erase(it);
}

}
