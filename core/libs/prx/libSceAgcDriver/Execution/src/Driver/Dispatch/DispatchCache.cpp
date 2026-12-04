#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Dispatch/DispatchCache.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Dispatch/DispatchInsertGuard.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/ProfileOutput.hpp"
#include "ControlFlow/GraphBuilder.hpp"
#include "Optimization/ResourceProgram.hpp"
#include "Optimization/SrtWalker.hpp"
#include "IntermediateRepresentation/GuestRegister.hpp"
#include "IntermediateRepresentation/IrValue.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdio>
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

struct ShapeAdmission {
    std::uint32_t inserts = 0;
    std::uint32_t attempts = 0;
    bool hit = false;
};

struct ShapeKeyState {
    std::array<ShapeKeyStats, static_cast<std::size_t>(ShapeKeyKind::Count)> stats;
    std::mutex mutex;
    std::array<std::unordered_map<std::uint64_t, ShapeAdmission>, static_cast<std::size_t>(ShapeKeyKind::Count)> admissions;
    std::unordered_map<std::uint64_t, std::uint64_t> shapeKeys;
    std::mutex reportMutex;
    std::chrono::steady_clock::time_point lastReport = std::chrono::steady_clock::now();
    struct Reported {
        std::uint64_t lookups = 0, hits = 0, capturesAvoided = 0, stampProofs = 0, restamped = 0, inserts = 0, insertsSkipped = 0, missCostNs = 0, missCostSamples = 0;
        std::array<std::uint64_t, static_cast<std::size_t>(ShapeKeyMiss::Count)> misses{};
    };
    std::array<Reported, static_cast<std::size_t>(ShapeKeyKind::Count)> reported;
};

ShapeKeyState& shapeKeyState() {
    static ShapeKeyState state;
    return state;
}

constexpr std::uint32_t BarrenInserts = 4;
constexpr std::uint32_t BarrenProbeEvery = 16;
constexpr std::size_t ShapeTrackedKeys = 65536;

}

bool ShapeKeys() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_SHAPE_KEYS");
        return text != nullptr && text[0] != '\0' && text[0] != '0';
    }();
    return enabled;
}

bool DispatchShapeKey() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_DISPATCH_SHAPE_KEY");
        return ShapeKeys() || (text != nullptr && text[0] != '\0' && text[0] != '0');
    }();
    return enabled;
}

bool DispatchInsertGuardEnabled() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_DISPATCH_INSERT_GUARD");
        return text != nullptr && text[0] != '\0' && text[0] != '0';
    }();
    return enabled;
}

DispatchInsertGuard& GlobalDispatchInsertGuard() {
    static DispatchInsertGuard guard;
    return guard;
}

ShapeKeyStats& ShapeKeyCounters(ShapeKeyKind kind) {
    return shapeKeyState().stats[static_cast<std::size_t>(kind)];
}

void NoteShapeMiss(ShapeKeyKind kind, ShapeKeyMiss reason) {
    ShapeKeyCounters(kind).misses[static_cast<std::size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
}

void NoteShapeHit(ShapeKeyKind kind, std::uint64_t key, bool userWordsMoved) {
    auto& stats = ShapeKeyCounters(kind);
    stats.hits.fetch_add(1, std::memory_order_relaxed);
    if (userWordsMoved) stats.capturesAvoided.fetch_add(1, std::memory_order_relaxed);
    auto& state = shapeKeyState();
    std::lock_guard lock(state.mutex);
    auto& admissions = state.admissions[static_cast<std::size_t>(kind)];
    if (const auto found = admissions.find(key); found != admissions.end()) found->second.hit = true;
}

void NoteShapeMissCost(ShapeKeyKind kind, double milliseconds) {
    if (!(milliseconds > 0.0)) return;
    auto& stats = ShapeKeyCounters(kind);
    stats.missCostNs.fetch_add(static_cast<std::uint64_t>(milliseconds * 1e6), std::memory_order_relaxed);
    stats.missCostSamples.fetch_add(1, std::memory_order_relaxed);
}

bool ShapeInsertDue(ShapeKeyKind kind, std::uint64_t key) {
    auto& state = shapeKeyState();
    auto& stats = ShapeKeyCounters(kind);
    std::lock_guard lock(state.mutex);
    auto& admissions = state.admissions[static_cast<std::size_t>(kind)];
    if (admissions.size() >= ShapeTrackedKeys && !admissions.contains(key)) admissions.clear();
    auto& admission = admissions[key];
    const bool due = admission.hit || admission.inserts < BarrenInserts || ++admission.attempts % BarrenProbeEvery == 0;
    if (!due) {
        stats.insertsSkipped.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (admission.inserts != std::numeric_limits<std::uint32_t>::max()) ++admission.inserts;
    stats.inserts.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool ShapeSeenWithOtherKey(std::uint64_t shape, std::uint64_t key) {
    if (shape == 0) return false;
    auto& state = shapeKeyState();
    std::lock_guard lock(state.mutex);
    if (state.shapeKeys.size() >= ShapeTrackedKeys && !state.shapeKeys.contains(shape)) state.shapeKeys.clear();
    auto& last = state.shapeKeys[shape];
    const bool other = last != 0 && last != key;
    last = key;
    return other;
}

std::string ShapeKeyReport(ShapeKeyKind kind) {
    auto& state = shapeKeyState();
    const auto& stats = ShapeKeyCounters(kind);
    auto& before = state.reported[static_cast<std::size_t>(kind)];
    ShapeKeyState::Reported now;
    now.lookups = stats.lookups.load(std::memory_order_relaxed);
    now.hits = stats.hits.load(std::memory_order_relaxed);
    now.capturesAvoided = stats.capturesAvoided.load(std::memory_order_relaxed);
    now.stampProofs = stats.stampProofs.load(std::memory_order_relaxed);
    now.restamped = stats.restamped.load(std::memory_order_relaxed);
    now.inserts = stats.inserts.load(std::memory_order_relaxed);
    now.insertsSkipped = stats.insertsSkipped.load(std::memory_order_relaxed);
    now.missCostNs = stats.missCostNs.load(std::memory_order_relaxed);
    now.missCostSamples = stats.missCostSamples.load(std::memory_order_relaxed);
    for (std::size_t reason = 0; reason < now.misses.size(); ++reason) now.misses[reason] = stats.misses[reason].load(std::memory_order_relaxed);
    const auto delta = [](std::uint64_t after, std::uint64_t earlier) { return static_cast<unsigned long long>(after - earlier); };
    const double missCostMs = now.missCostSamples != 0 ? static_cast<double>(now.missCostNs) / 1e6 / static_cast<double>(now.missCostSamples) : 0.0;
    const double savedMs = missCostMs * static_cast<double>(now.capturesAvoided - before.capturesAvoided);
    char line[1024];
    std::snprintf(line, sizeof(line), "[shape-keys] %s (10 s): %llu lookups, %llu hits (%llu with moved user words: captures avoided), %llu proven by write stamps (%llu restamped after a byte compare); misses: new shape %llu, stale stamps or changed memory %llu, specialization word changed %llu; %llu inserts, %llu skipped for keys that never hit; a miss costs %.3f ms (capture and specialization, %llu sampled), so ~%.1f ms saved\n",
            kind == ShapeKeyKind::Dispatch ? "dispatches" : "draws", delta(now.lookups, before.lookups), delta(now.hits, before.hits), delta(now.capturesAvoided, before.capturesAvoided), delta(now.stampProofs, before.stampProofs), delta(now.restamped, before.restamped),
            delta(now.misses[static_cast<std::size_t>(ShapeKeyMiss::NewShape)], before.misses[static_cast<std::size_t>(ShapeKeyMiss::NewShape)]), delta(now.misses[static_cast<std::size_t>(ShapeKeyMiss::StaleMemory)], before.misses[static_cast<std::size_t>(ShapeKeyMiss::StaleMemory)]), delta(now.misses[static_cast<std::size_t>(ShapeKeyMiss::SpecializationWord)], before.misses[static_cast<std::size_t>(ShapeKeyMiss::SpecializationWord)]),
            delta(now.inserts, before.inserts), delta(now.insertsSkipped, before.insertsSkipped), missCostMs, static_cast<unsigned long long>(now.missCostSamples), savedMs);
    before = now;
    return line;
}

void MaybeReportShapeKeys() {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    if (!profile || !ShapeKeys()) return;
    auto& state = shapeKeyState();
    std::unique_lock lock(state.reportMutex, std::try_to_lock);
    if (!lock.owns_lock()) return;
    const auto now = std::chrono::steady_clock::now();
    if (now - state.lastReport < std::chrono::seconds(10)) return;
    state.lastReport = now;
    const auto text = ShapeKeyReport(ShapeKeyKind::Dispatch) + ShapeKeyReport(ShapeKeyKind::Draw);
    AgcDriver::ProfilePrint_nid_no_patch("%s", text.c_str());
}

bool StampVariant(DispatchVariant& variant, std::span<const ShaderRecompiler::MemoryRegion> regions) {
    variant.spans.clear();
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    ranges.reserve(regions.size());
    for (const auto& region : regions) {
        if (!region.bytes.empty()) ranges.emplace_back(region.guestAddress, region.guestAddress + region.bytes.size());
    }
    std::sort(ranges.begin(), ranges.end());
    for (const auto& [begin, end] : ranges) {
        if (!variant.spans.empty() && begin <= variant.spans.back().first + variant.spans.back().second + 65536) {
            auto& last = variant.spans.back();
            last.second = static_cast<std::size_t>(std::max(last.first + last.second, end) - last.first);
        } else {
            variant.spans.emplace_back(begin, static_cast<std::size_t>(end - begin));
        }
    }
    std::uint64_t generation = 0;
    for (const auto& [begin, bytes] : variant.spans) generation = std::max(generation, GuestMemory::CollectWrites(begin, bytes));
    variant.generation.store(generation, std::memory_order_release);
    if (generation == 0) variant.spans.clear();
    return generation != 0;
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
        if (stampValidate() && !ShapeKeys()) return std::size_t{1};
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
