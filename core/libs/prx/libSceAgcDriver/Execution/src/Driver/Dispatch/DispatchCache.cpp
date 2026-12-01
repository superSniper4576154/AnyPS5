#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Dispatch/DispatchCache.hpp"
#include "ControlFlow/GraphBuilder.hpp"
#include "Optimization/ResourceProgram.hpp"
#include "Optimization/SrtWalker.hpp"
#include "IntermediateRepresentation/GuestRegister.hpp"
#include "IntermediateRepresentation/IrValue.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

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

struct PlanUserWords {
    std::uint64_t used = 0;
    std::uint64_t baseOnly = 0;
};

PlanUserWords AnalyzePlanUserWords(const ShaderRecompiler::IrResourcePlan& plan) {
    using ShaderRecompiler::IrOpcode;
    using ShaderRecompiler::IrValue;
    std::vector<IrValue*> roots;
    for (const auto& source : plan.descriptorSources) {
        for (auto* dword : source.dwords) roots.push_back(dword);
    }
    for (const auto& read : plan.srtReads) roots.push_back(read.value);
    for (const auto& block : plan.controlFlow) roots.push_back(block.condition);
    for (auto* value : plan.uniformFill.values) roots.push_back(value);
    const auto resolved = [](IrValue* value) -> IrValue* {
        if (value == nullptr) return nullptr;
        value = value->Resolve();
        return value == nullptr || value->HasImmediate() ? nullptr : value;
    };
    std::unordered_set<const IrValue*> seen;
    std::vector<IrValue*> stack;
    std::vector<IrValue*> nodes;
    const auto push = [&](IrValue* value) {
        value = resolved(value);
        if (value != nullptr && seen.insert(value).second) stack.push_back(value);
    };
    for (auto* root : roots) push(root);
    while (!stack.empty()) {
        auto* value = stack.back();
        stack.pop_back();
        nodes.push_back(value);
        if (value->Opcode() == IrOpcode::GetUserData) continue;
        for (std::size_t index = 0; index < value->ArgumentCount(); ++index) push(value->Argument(index));
    }
    const auto mark = [&](std::uint64_t& mask, const IrValue& userData) {
        const auto* registerValue = userData.ArgumentCount() >= 1 ? userData.Argument(0) : nullptr;
        if (registerValue == nullptr) {
            mask = ~std::uint64_t{0};
            return;
        }
        const auto reg = ShaderRecompiler::RegIndex(static_cast<ShaderRecompiler::ScalarReg>(registerValue->Register().index));
        if (reg < plan.userDataBase) return;
        const auto word = reg - plan.userDataBase;
        mask |= word < 64u ? std::uint64_t{1} << word : ~std::uint64_t{0};
    };
    const auto rawRead = [](const IrValue& value) { return value.Opcode() == IrOpcode::LoadAddressU32 || value.Opcode() == IrOpcode::ReadConstBuffer; };
    std::unordered_map<const IrValue*, std::pair<std::size_t, std::size_t>> consumers;
    for (auto* value : nodes) {
        if (value->Opcode() == IrOpcode::GetUserData) continue;
        const bool read = rawRead(*value);
        for (std::size_t index = 0; index < value->ArgumentCount(); ++index) {
            auto* argument = resolved(value->Argument(index));
            if (argument == nullptr) continue;
            auto& count = consumers[argument];
            ++count.first;
            if (read && index == 0) ++count.second;
        }
    }
    std::uint64_t baseUse = 0;
    std::uint64_t valueUse = 0;
    for (auto* root : roots) {
        auto* value = resolved(root);
        if (value != nullptr && value->Opcode() == IrOpcode::GetUserData) mark(valueUse, *value);
    }
    for (auto* value : nodes) {
        if (value->Opcode() == IrOpcode::GetUserData) continue;
        const auto found = consumers.find(value);
        const bool handle = found != consumers.end() && found->second.second != 0 && found->second.first == found->second.second;
        for (std::size_t index = 0; index < value->ArgumentCount(); ++index) {
            auto* argument = resolved(value->Argument(index));
            if (argument == nullptr || argument->Opcode() != IrOpcode::GetUserData) continue;
            mark(handle && index == 0 ? baseUse : valueUse, *argument);
        }
    }
    return {baseUse | valueUse, baseUse & ~valueUse};
}

PlanUserWords UserWordsOfPlan(const std::shared_ptr<const ShaderRecompiler::IrResourcePlan>& plan) {
    struct Memo {
        std::mutex mutex;
        std::unordered_map<const void*, std::pair<std::weak_ptr<const ShaderRecompiler::IrResourcePlan>, PlanUserWords>> plans;
    };
    static Memo memo;
    {
        std::lock_guard lock(memo.mutex);
        const auto found = memo.plans.find(plan.get());
        if (found != memo.plans.end() && found->second.first.lock() == plan) return found->second.second;
    }
    const auto words = AnalyzePlanUserWords(*plan);
    std::lock_guard lock(memo.mutex);
    if (memo.plans.size() >= 4096) std::erase_if(memo.plans, [](const auto& entry) { return entry.second.first.expired(); });
    if (memo.plans.size() >= 4096) memo.plans.clear();
    memo.plans[plan.get()] = {plan, words};
    return words;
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

bool DispatchRebase() {
    static const bool enabled = DispatchShapeKey() && std::getenv("APS5_DISPATCH_REBASE") != nullptr;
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
    variant.untrackedReads = true;
    variant.rebaseRefusal = static_cast<std::uint8_t>(RebaseRefusal::Unclassified);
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
    std::vector<std::uint64_t> walked;
    walked.reserve(capture->userDataUse.reads.size());
    for (const auto& read : capture->userDataUse.reads) walked.push_back(read.first & ~std::uint64_t{3});
    std::sort(walked.begin(), walked.end());
    walked.erase(std::unique(walked.begin(), walked.end()), walked.end());
    bool tracked = true;
    for (const auto& [begin, end] : variant.runs) {
        for (auto at = begin; tracked && at + sizeof(std::uint32_t) <= end; at += sizeof(std::uint32_t)) tracked = std::binary_search(walked.begin(), walked.end(), at);
        if (!tracked) break;
    }
    variant.untrackedReads = !tracked;
    if (!tracked) placed = false;
    if (!placed) forwarded = 0;
    const auto planWords = UserWordsOfPlan(capture->plan);
    const auto fixed = capture->userDataUse.asBase | capture->userDataUse.asValue | planWords.used | (compiled.userDataRegisterReads & ~forwarded);
    variant.userWordsFixed = fixed;
    variant.userWordsData = forwarded & ~fixed;
    variant.userWordsForwarded = forwarded;
    if (placed && forwarded != 0) {
        variant.userWordSlots = slots;
        variant.userWordsBinding = binding;
    } else {
        variant.userWordsData = 0;
        variant.userWordsForwarded = 0;
    }
    if (!tracked) {
        variant.userWordsFixed = ~std::uint64_t{0};
        variant.userWordsData = 0;
        variant.userWordsForwarded = 0;
        variant.userWordSlots.clear();
        variant.userWordsBinding = DispatchVariant::NoFlatBinding;
        variant.rebaseRefusal = static_cast<std::uint8_t>(RebaseRefusal::RunsNotOwned);
        return;
    }
    if (!DispatchRebase()) return;
    const auto baseOnly = capture->userDataUse.asBase & ~capture->userDataUse.asValue;
    auto rebasable = baseOnly & planWords.baseOnly & ~(compiled.userDataRegisterReads & ~variant.userWordsForwarded);
    if (rebasable == 0) {
        variant.rebaseRefusal = static_cast<std::uint8_t>(baseOnly == 0 ? RebaseRefusal::NoBaseOnlyWord : RebaseRefusal::ReadByProgram);
        return;
    }
    const auto& runs = variant.runs;
    const auto runOf = [&](std::uint64_t address) {
        const auto it = std::upper_bound(runs.begin(), runs.end(), address, [](std::uint64_t value, const std::pair<std::uint64_t, std::uint64_t>& run) { return value < run.first; });
        if (it == runs.begin()) return runs.size();
        const auto index = static_cast<std::size_t>(std::prev(it) - runs.begin());
        return address >= runs[index].first && address + sizeof(std::uint32_t) <= runs[index].second ? index : runs.size();
    };
    std::vector<std::uint64_t> masks(runs.size(), 0);
    std::vector<std::uint8_t> plain(runs.size(), 0);
    std::vector<std::pair<std::size_t, std::uint64_t>> covered;
    for (const auto& [address, origin] : capture->userDataUse.reads) {
        const auto run = runOf(address);
        const bool tracked = origin >= 0 && origin < 64 && ((rebasable >> origin) & 1u) != 0;
        if (!tracked) {
            if (run < runs.size()) plain[run] = 1;
            continue;
        }
        const auto bit = std::uint64_t{1} << origin;
        if (run == runs.size()) {
            rebasable &= ~bit;
            continue;
        }
        masks[run] |= bit;
        covered.emplace_back(run, address);
    }
    std::sort(covered.begin(), covered.end());
    covered.erase(std::unique(covered.begin(), covered.end()), covered.end());
    std::vector<std::size_t> coveredWords(runs.size(), 0);
    for (const auto& entry : covered) ++coveredWords[entry.first];
    for (std::size_t run = 0; run < runs.size(); ++run) {
        if (masks[run] == 0) continue;
        const auto words = static_cast<std::size_t>((runs[run].second - runs[run].first) / sizeof(std::uint32_t));
        if (std::popcount(masks[run]) != 1 || plain[run] != 0 || coveredWords[run] != words) rebasable &= ~masks[run];
    }
    std::vector<std::int8_t> origins(runs.size(), -1);
    std::uint64_t present = 0;
    for (std::size_t run = 0; run < runs.size(); ++run) {
        if (masks[run] == 0 || (masks[run] & rebasable) != masks[run]) continue;
        origins[run] = static_cast<std::int8_t>(std::countr_zero(masks[run]));
        present |= masks[run];
    }
    rebasable &= present;
    if (rebasable == 0) {
        variant.rebaseRefusal = static_cast<std::uint8_t>(RebaseRefusal::RunsNotOwned);
        return;
    }
    for (std::size_t index = 0; index < userData.size() && index < 64u; ++index) {
        if (userData[index] == 0) rebasable &= ~(std::uint64_t{1} << index);
    }
    for (auto& origin : origins) {
        if (origin >= 0 && ((rebasable >> origin) & 1u) == 0) origin = -1;
    }
    if (rebasable == 0) {
        variant.rebaseRefusal = static_cast<std::uint8_t>(RebaseRefusal::NullBase);
        return;
    }
    const auto addressed = [&](std::uint64_t low, std::uint64_t high) {
        std::uint64_t hit = 0;
        for (std::size_t run = 0; run < runs.size(); ++run) {
            if (origins[run] < 0) continue;
            const auto [begin, end] = runs[run];
            const bool wide = high > begin && low < end;
            const bool narrow = (begin >> 32u) == ((end - 1u) >> 32u) && (low & 0xfffffffcu) >= (begin & 0xffffffffu) && (low & 0xfffffffcu) < (((end - 1u) & 0xffffffffu) + 1u);
            if (wide || narrow) hit |= std::uint64_t{1} << origins[run];
        }
        return hit;
    };
    std::uint64_t inResult = 0;
    const auto scanWords = [&](std::span<const std::uint32_t> words) {
        for (std::size_t index = 0; index < words.size(); ++index) {
            const std::uint64_t low = words[index];
            inResult |= addressed(low, low + 1u);
            if (index + 1u < words.size()) {
                const auto wide = low | static_cast<std::uint64_t>(words[index + 1u]) << 32u;
                const auto narrow = low | static_cast<std::uint64_t>(words[index + 1u] & 0xffffu) << 32u;
                inResult |= addressed(wide, wide + 1u) | addressed(narrow, narrow + 1u);
            }
        }
    };
    for (const auto& resultBinding : compiled.bindings) scanWords(resultBinding.guestDescriptor);
    std::vector<std::uint32_t> pushWords(compiled.pushConstants.size() / sizeof(std::uint32_t));
    if (!pushWords.empty()) std::memcpy(pushWords.data(), compiled.pushConstants.data(), pushWords.size() * sizeof(std::uint32_t));
    scanWords(pushWords);
    for (const auto& [begin, bytes] : compiled.imageTableRanges) inResult |= addressed(begin, begin + std::max<std::uint64_t>(bytes, 1u));
    for (const auto& ranges : compiled.imageTableReadRanges) {
        for (const auto& [begin, bytes] : ranges) inResult |= addressed(begin, begin + std::max<std::uint64_t>(bytes, 1u));
    }
    if ((rebasable & ~inResult) == 0) {
        variant.rebaseRefusal = static_cast<std::uint8_t>(RebaseRefusal::AddressInResult);
        return;
    }
    rebasable &= ~inResult;
    for (auto& origin : origins) {
        if (origin >= 0 && ((rebasable >> origin) & 1u) == 0) origin = -1;
    }
    variant.rebaseRefusal = static_cast<std::uint8_t>(RebaseRefusal::None);
    variant.userWordsRebasable = rebasable;
    variant.runOrigins = std::move(origins);
}

std::shared_ptr<DispatchVariant> RebaseVariant(const DispatchVariant& variant, std::span<const std::uint32_t> userData) {
    if (!variant.shapeKeyed || variant.userWordsRebasable == 0 || variant.linking != nullptr || variant.userWords.size() != userData.size() || variant.runOrigins.size() != variant.runs.size()) return nullptr;
    std::array<std::int64_t, 64> shift{};
    bool moved = false;
    bool forwardedMoved = false;
    for (std::size_t index = 0; index < userData.size(); ++index) {
        if (variant.userWords[index] == userData[index]) continue;
        if (index >= 64u) return nullptr;
        const auto bit = std::uint64_t{1} << index;
        if ((variant.userWordsRebasable & bit) == 0) {
            if ((variant.userWordsFixed & bit) != 0) return nullptr;
            continue;
        }
        if (userData[index] == 0) return nullptr;
        shift[index] = static_cast<std::int64_t>(userData[index] & ~3u) - static_cast<std::int64_t>(variant.userWords[index] & ~3u);
        moved = true;
        if ((variant.userWordsForwarded & bit) != 0) forwardedMoved = true;
    }
    if (!moved) return nullptr;
    auto copy = std::make_shared<DispatchVariant>();
    copy->runs = variant.runs;
    for (std::size_t run = 0; run < copy->runs.size(); ++run) {
        const auto origin = variant.runOrigins[run];
        if (origin < 0) continue;
        const auto delta = shift[static_cast<std::size_t>(origin)];
        if (delta == 0) continue;
        auto& range = copy->runs[run];
        const auto magnitude = delta < 0 ? static_cast<std::uint64_t>(-delta) : static_cast<std::uint64_t>(delta);
        if (delta < 0 ? range.first < magnitude : range.second > std::numeric_limits<std::uint64_t>::max() - magnitude) return nullptr;
        range.first += static_cast<std::uint64_t>(delta);
        range.second += static_cast<std::uint64_t>(delta);
    }
    copy->words = variant.words;
    copy->held = variant.held;
    copy->forgetSerial = variant.forgetSerial;
    copy->compiled = forwardedMoved ? PatchUserWords(variant, *variant.compiled, userData) : variant.compiled;
    copy->registeredViews = variant.registeredViews;
    copy->meshIndexDescriptor = variant.meshIndexDescriptor;
    copy->shader = variant.shader;
    if (!forwardedMoved) copy->recipe.store(variant.recipe.load(std::memory_order_acquire), std::memory_order_release);
    copy->dataPositions = variant.dataPositions;
    copy->dataSlots = variant.dataSlots;
    copy->flatBinding = variant.flatBinding;
    copy->shapeKeyed = true;
    copy->userWords = variant.userWords;
    for (std::size_t index = 0; index < userData.size() && index < 64u; ++index) {
        if ((variant.userWordsRebasable >> index & 1u) != 0) copy->userWords[index] = userData[index];
    }
    copy->userWordsFixed = variant.userWordsFixed;
    copy->userWordsData = variant.userWordsData;
    copy->userWordsBinding = variant.userWordsBinding;
    copy->userWordSlots = variant.userWordSlots;
    copy->userWordsRebasable = variant.userWordsRebasable;
    copy->userWordsForwarded = variant.userWordsForwarded;
    copy->runOrigins = variant.runOrigins;
    copy->rebasedFrom = variant.rebasedFrom.empty() ? variant.userWords : variant.rebasedFrom;
    copy->rebased = true;
    return copy;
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
    auto bytes = sizeof(DispatchVariant) + held(variant.runs) + held(variant.words) + held(variant.shared) + held(variant.dataPositions) + held(variant.dataSlots) + held(variant.runBases) + held(variant.shaderDataPatches) + held(variant.held) + held(variant.userWords) + held(variant.userWordSlots) + held(variant.runOrigins) + held(variant.captured) + held(variant.spans) + (variant.registeredViews != nullptr ? held(*variant.registeredViews) : 0u) + (variant.vertexInfo != nullptr ? sizeof(ShaderRecompiler::ShaderVertexStageInfo) : 0) + (variant.memory != nullptr ? variant.memory->Bytes() : 0);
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
