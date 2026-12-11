#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Draw/DrawCache.hpp"
#include <algorithm>
#include <bit>
#include <cassert>
#include "prx/libSceAgcDriver/Execution/include/Driver/Synchronization/DeferredLabels.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Memory/WriteEvidence.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include <cstdlib>
#include <mutex>

namespace AgcDriver::DriverDetail {

bool DrawRecipeRecord::Matches(const std::vector<std::shared_ptr<DispatchVariant>>& variants) const {
    if (stages.size() != variants.size()) return false;
    for (std::size_t i = 0; i < stages.size(); ++i) {
        if (stages[i].owner_before(variants[i]) || variants[i].owner_before(stages[i])) return false;
    }
    return true;
}

bool DrawRecipeRecord::Expired() const {
    return std::any_of(stages.begin(), stages.end(), [](const std::weak_ptr<const DispatchVariant>& stage) { return stage.expired(); });
}

bool Driver::drawEntries() {
    static const bool entries = std::getenv("APS5_NO_DRAW_SRT_ENTRIES") == nullptr && (!stampValidate() || ShapeKeys());
    return entries;
}

bool Driver::drawDataHits() {
    static const bool hits = std::getenv("APS5_NO_DRAW_DATA_HITS") == nullptr;
    return hits;
}

bool Driver::drawStageDataHits() {
    static const bool hits = std::getenv("APS5_NO_DRAW_STAGE_DATA_HITS") == nullptr && !stampValidate();
    return hits;
}

bool Driver::verifyDrawDataHits() {
    static const bool verify = std::getenv("APS5_VERIFY_DRAW_DATA_HITS") != nullptr;
    return verify;
}

bool Driver::verifyDrawEntries() {
    static const bool verify = std::getenv("APS5_VERIFY_DRAW_ENTRIES") != nullptr;
    return verify;
}

bool Driver::registerKeyEnabled() {
    static const bool registerKey = std::getenv("APS5_NO_DRAW_KEY") == nullptr;
    return registerKey;
}

bool Driver::verifyDrawRecipe() {
    static const bool verify = std::getenv("APS5_VERIFY_DRAW_RECIPE") != nullptr;
    return verify;
}

std::size_t Driver::DrawCacheEntries() {
    static const std::size_t entries = [] {
        const char* text = std::getenv("APS5_DRAW_CACHE_ENTRIES");
        const auto parsed = text != nullptr ? std::strtoull(text, nullptr, 10) : 0ull;
        return parsed != 0 ? static_cast<std::size_t>(parsed) : std::size_t{262144};
    }();
    return entries;
}

std::size_t Driver::DrawKeySightingKeys() {
    return std::min<std::size_t>(DrawCacheEntries(), 65536) * DrawKeySightings::Ways;
}

std::uint64_t Driver::DrawCacheBytes() {
    static const std::uint64_t bytes = [] {
        const char* text = std::getenv("APS5_DRAW_CACHE_BYTES");
        const auto parsed = text != nullptr ? std::strtoull(text, nullptr, 10) : 0ull;
        return parsed != 0 ? static_cast<std::uint64_t>(parsed) : std::uint64_t{256} << 20u;
    }();
    return bytes;
}

bool Driver::drawCacheIndirect() {
    static const bool indirect = std::getenv("APS5_DRAW_CACHE_INDIRECT") != nullptr || DrawShapeKeys();
    return indirect;
}

bool Driver::drawCachePushWord() {
    static const bool pushWord = std::getenv("APS5_DRAW_CACHE_PUSH_WORD") != nullptr || DrawShapeKeys();
    return pushWord;
}

bool DrawShapeKeys() {
    static const bool enabled = std::getenv("APS5_DRAW_SHAPE_KEY") != nullptr || ShapeKeys();
    return enabled;
}

bool Driver::stampedDraws() {
    static const bool enabled = ShapeKeys() && stampValidate();
    return enabled;
}

std::uint64_t VerifyDrawHitsEvery() {
    static const std::uint64_t every = [] {
        const char* text = std::getenv("APS5_VERIFY_DRAW_HITS");
        return text != nullptr ? static_cast<std::uint64_t>(std::strtoull(text, nullptr, 10)) : std::uint64_t{0};
    }();
    return every;
}

bool DrawHitVerifyDue(std::atomic<std::uint64_t>& counter) {
    const auto every = VerifyDrawHitsEvery();
    return every != 0 && counter.fetch_add(1, std::memory_order_relaxed) % every == 0;
}

std::uint64_t PinnedUserWords(std::uint64_t used, std::uint64_t walked, const ShaderRecompiler::RecompileResult& compiled, const ShaderRecompiler::ShaderVertexStageInfo* vertexInfo, const DrawProgram& program) {
    constexpr auto all = ~std::uint64_t{0};
    if (used == all) return all;
    std::uint64_t pinned = used & walked;
    const auto pinPair = [&](std::uint32_t reg) { pinned |= reg + 1u < 64u ? std::uint64_t{3} << reg : all; };
    if (vertexInfo != nullptr) {
        pinPair(static_cast<std::uint32_t>(vertexInfo->fetchAttribReg));
        pinPair(static_cast<std::uint32_t>(vertexInfo->fetchBufferReg));
    }
    if (program.snapshot != nullptr && program.snapshot->userDataTailRegister) {
        const auto reg = *program.snapshot->userDataTailRegister;
        if (reg < program.firstUserSgpr) return all;
        pinPair(reg - program.firstUserSgpr);
    }
    const auto& forwarded = compiled.shaderDataUserWords;
    for (std::uint32_t word = 0; word < 64u; ++word) {
        const auto bit = std::uint64_t{1} << word;
        if ((used & bit) == 0 || (pinned & bit) != 0) continue;
        if (word >= ShaderRecompiler::SrtUserDataUse::TrackedWords || word < program.hiddenUserWords || std::find(forwarded.begin(), forwarded.end(), word) == forwarded.end()) pinned |= bit;
    }
    return pinned;
}

std::uint64_t UnpinRecordWords(std::uint64_t pinned, std::uint64_t exempt, std::uint64_t walked) {
    if (pinned == ~std::uint64_t{0}) return pinned;
    return pinned & ~(exempt & ~walked);
}

void AppendPinnedRegisters(const DrawProgram& program, std::uint64_t pinned, std::vector<std::uint32_t>& registers) {
    const auto hidden = static_cast<std::size_t>(program.hiddenUserWords);
    const auto words = program.userData.size();
    const auto appendAll = [&] {
        for (std::size_t index = 0; index + hidden < words && index < 32; ++index) registers.push_back(program.userDataBase + static_cast<std::uint32_t>(index));
        if (program.merged) {
            registers.push_back(program.mergedPointer);
            registers.push_back(program.mergedPointer + 1u);
        }
    };
    if (pinned == ~std::uint64_t{0} || words > 64) {
        appendAll();
        return;
    }
    for (std::size_t word = 0; word < words; ++word) {
        if ((pinned >> word & 1u) == 0) continue;
        if (word < hidden) {
            if (program.merged && word < 2) registers.push_back(program.mergedPointer + static_cast<std::uint32_t>(word));
            continue;
        }
        const auto index = word - hidden;
        if (index >= 32) {
            appendAll();
            return;
        }
        registers.push_back(program.userDataBase + static_cast<std::uint32_t>(index));
    }
}

bool Driver::verifyDrawPushWord() {
    static const bool verify = std::getenv("APS5_VERIFY_DRAW_PUSH_WORD") != nullptr;
    return verify;
}

void Driver::accountDrawVariant(const DispatchVariant& variant, bool added) {
    auto bytes = variantBytes(variant);
    std::uint64_t metadata = 0;
    if (const auto* result = variant.compiled.get(); result != nullptr) {
        if (added) {
            if (drawCacheResultReferences[result]++ == 0) metadata = ShaderRecompiler::MetadataBytes(*result);
            bytes += metadata;
        } else {
            const auto found = drawCacheResultReferences.find(result);
            assert(found != drawCacheResultReferences.end());
            if (--found->second == 0) {
                bytes += ShaderRecompiler::MetadataBytes(*result);
                drawCacheResultReferences.erase(found);
            }
        }
    }
    if (added) {
        ++drawCacheVariants;
        drawCacheVariantBytes += bytes;
        NoteDrawVariantInsert(static_cast<std::uint64_t>(variant.words.capacity() * sizeof(std::uint32_t)), metadata, bytes);
    } else {
        --drawCacheVariants;
        drawCacheVariantBytes -= bytes;
    }
}

DrawKeySightings::DrawKeySightings(std::size_t keyCount) {
    Graphics::Require(keyCount >= Ways, "draw key sightings need at least one bucket");
    const auto buckets = std::bit_ceil(keyCount / Ways);
    keys.assign(buckets * Ways, 0);
    filled.assign(buckets, 0);
    next.assign(buckets, 0);
    bucketMask = buckets - 1;
}

bool DrawKeySightings::SeenBefore(std::uint64_t key) {
    auto mixed = key;
    mixed = (mixed ^ (mixed >> 30u)) * 0xbf58476d1ce4e5b9ull;
    mixed = (mixed ^ (mixed >> 27u)) * 0x94d049bb133111ebull;
    mixed ^= mixed >> 31u;
    const auto bucket = static_cast<std::size_t>(mixed) & bucketMask;
    auto* ways = keys.data() + bucket * Ways;
    if (std::find(ways, ways + filled[bucket], key) != ways + filled[bucket]) return true;
    ways[next[bucket]] = key;
    next[bucket] = static_cast<std::uint8_t>((next[bucket] + 1u) % Ways);
    if (filled[bucket] < Ways) ++filled[bucket];
    return false;
}

bool DrawInsertGuardEnabled() {
    static const bool enabled = std::getenv("APS5_DRAW_INSERT_GUARD") != nullptr;
    return enabled;
}

DrawInsertGuard& GlobalDrawInsertGuard() {
    static DrawInsertGuard guard;
    return guard;
}

std::atomic<std::uint64_t>& Driver::drawCacheUseful() {
    static std::atomic<std::uint64_t> useful{0};
    return useful;
}

namespace {

struct EntryBackoff {
    static constexpr std::uint64_t Window = 4096;
    static constexpr std::uint64_t ProbeEvery = 16;
    static constexpr std::uint64_t UsefulShare = 32;
    std::uint64_t draws = 0;
    std::uint64_t windowStart = 0;
    std::uint64_t probes = 0;
    std::uint64_t usefulAtWindow = 0;
    bool backingOff = false;

    bool use(std::uint64_t useful) {
        ++draws;
        if (draws - windowStart >= Window) {
            const auto measured = backingOff ? probes : draws - windowStart;
            backingOff = (useful - usefulAtWindow) * UsefulShare < measured;
            usefulAtWindow = useful;
            windowStart = draws;
            probes = 0;
        }
        if (backingOff && draws % ProbeEvery != 0) return false;
        ++probes;
        return true;
    }
};

}

bool Driver::drawEntriesThisDraw() {
    if (DrawShapeKeys()) return true;
    static std::mutex mutex;
    static EntryBackoff backoff;
    std::lock_guard lock(mutex);
    return backoff.use(drawCacheUseful().load(std::memory_order_relaxed));
}

bool Driver::admitDrawKey(std::uint64_t key, std::uint64_t shape) {
    std::lock_guard cacheLock(drawCacheMutex);
    if (drawCache.contains(key)) return true;
    if (!drawKeySightings) drawKeySightings.emplace(DrawKeySightingKeys());
    bool seen = drawKeySightings->SeenBefore(key);
    const auto& pending = drawRelocationPending;
    if (pending.key == key && pending.identity != 0) {
        if (pending.alias != 0) {
            const auto trial = drawRelocationTrials.find(pending.identity);
            if (drawKeySightings->SeenBefore(pending.alias ^ 0x9e3779b97f4a7c15ull) && trial != drawRelocationTrials.end()) {
                auto& state = trial->second;
                if (state.productive || state.hits != 0 || state.admissions < DrawRelocationTrial::ProbationAdmissions) {
                    if (!state.productive && state.hits == 0) ++state.admissions;
                    seen = true;
                }
            }
        } else if (!drawRelocations.contains(pending.identity)) {
            if (drawKeySightings->SeenBefore(pending.identity ^ 0xc2b2ae3d27d4eb4full)) seen = true;
        }
    }
    if (seen || shape == 0 || drawShapes.contains(shape)) return seen;
    if (!drawShapeSightings) drawShapeSightings.emplace(DrawKeySightingKeys());
    return drawShapeSightings->SeenBefore(shape);
}

void Driver::insertDrawEntry(std::uint64_t key, std::vector<std::shared_ptr<DispatchVariant>>& fresh, std::shared_ptr<const DrawDecode> decode, std::uint64_t shape, bool replaceShape) {
    std::lock_guard cacheLock(drawCacheMutex);
    struct CacheUpdate {
        Driver& driver;
        bool committed = false;
        ~CacheUpdate() {
            if (committed) return;
            driver.drawCacheResultReferences.clear();
            driver.drawCache.clear();
            driver.drawShapes.clear();
            driver.drawOrder.clear();
            driver.drawCacheVariants = 0;
            driver.drawCacheVariantBytes = 0;
        }
    } update{*this};
    auto& counters = drawEntryCounters;
    if (replaceShape && shape != 0) {
        ++counters.shapeUpdates;
        if (const auto shapeOf = drawShapes.find(shape); shapeOf != drawShapes.end() && shapeOf->second != key) {
            if (const auto previous = drawCache.find(shapeOf->second); previous != drawCache.end()) {
                for (const auto& variants : previous->second->stages) {
                    for (const auto& variant : variants) accountDrawVariant(*variant, false);
                }
                drawOrder.erase(previous->second->order);
                drawCache.erase(previous);
            }
            drawShapes.erase(shapeOf);
        }
    } else {
        ++counters.inserts;
        LabProfile::Add(LabProfile::DrawCacheInserts, 1);
        if (DrawInsertGuardEnabled()) GlobalDrawInsertGuard().NoteInsert();
    }
    const auto found = drawCache.find(key);
    auto replacement = std::make_shared<DrawEntry>();
    replacement->stages.resize(fresh.size());
    replacement->decode = std::move(decode);
    replacement->shape = shape;
    if (found != drawCache.end()) {
        if (found->second->stages.size() == fresh.size()) replacement->stages = found->second->stages;
        if (found->second->decode != nullptr) replacement->decode = found->second->decode;
        replacement->recipes.store(found->second->recipes.load());
    }
    for (std::size_t i = 0; i < fresh.size(); ++i) {
        if (fresh[i] == nullptr) continue;
        auto& variants = replacement->stages[i];
        const auto present = std::find_if(variants.begin(), variants.end(), [&](const std::shared_ptr<DispatchVariant>& kept) { return kept->pushOffset == fresh[i]->pushOffset && kept->meshIndexDescriptor == fresh[i]->meshIndexDescriptor && kept->runs == fresh[i]->runs && SameCapturedWords(kept->words, kept->shared, fresh[i]->words, fresh[i]->shared); });
        if (present != variants.end()) {
            ++counters.present;
            fresh[i] = *present;
            continue;
        }
        accountDrawVariant(*fresh[i], true);
        ++counters.variantsInserted;
        variants.insert(variants.begin(), fresh[i]);
        while (variants.size() > dispatchVariants()) {
            accountDrawVariant(*variants.back(), false);
            variants.pop_back();
            ++counters.variantsEvicted;
        }
    }
    replacement->touched = drawCacheHits;
    if (replacement->decode != nullptr && shape != 0) drawShapes[shape] = key;
    if (found == drawCache.end()) {
        drawOrder.push_front(key);
        replacement->order = drawOrder.begin();
        drawCache.emplace(key, std::move(replacement));
    } else {
        if (found->second->stages.size() != replacement->stages.size()) {
            for (const auto& variants : found->second->stages) {
                for (const auto& variant : variants) accountDrawVariant(*variant, false);
            }
        }
        replacement->order = found->second->order;
        drawOrder.splice(drawOrder.begin(), drawOrder, replacement->order);
        found->second = std::move(replacement);
    }
    while (drawCache.size() > DrawCacheEntries() || (drawCache.size() > 1 && drawCacheVariantBytes > DrawCacheBytes())) {
        const bool overBytes = drawCache.size() <= DrawCacheEntries();
        const auto last = drawCache.find(drawOrder.back());
        for (const auto& variants : last->second->stages) {
            for (const auto& variant : variants) accountDrawVariant(*variant, false);
        }
        if (traceDrawCache()) traceInsert(traceKeysEvicted, last->first);
        NoteDrawKeyEvicted(last->first);
        if (const auto shapeOf = drawShapes.find(last->second->shape); shapeOf != drawShapes.end() && shapeOf->second == last->first) drawShapes.erase(shapeOf);
        drawOrder.erase(last->second->order);
        drawCache.erase(last);
        ++drawCacheEvictions;
        ++counters.evictions;
        LabProfile::Add(LabProfile::DrawCacheEvictions, 1);
        if (DrawInsertGuardEnabled()) GlobalDrawInsertGuard().NoteEviction();
        if (overBytes) {
            ++drawCacheByteEvictions;
            ++counters.byteEvictions;
        }
    }
    update.committed = true;
}

void Driver::eraseDrawEntry(std::uint64_t key, const std::shared_ptr<DrawEntry>& expected) {
    const auto found = drawCache.find(key);
    if (found == drawCache.end() || found->second != expected) return;
    for (const auto& variants : found->second->stages) {
        for (const auto& variant : variants) accountDrawVariant(*variant, false);
    }
    if (const auto shapeOf = drawShapes.find(found->second->shape); shapeOf != drawShapes.end() && shapeOf->second == key) drawShapes.erase(shapeOf);
    drawOrder.erase(found->second->order);
    drawCache.erase(found);
}

bool DecodeProgramsCurrent(const DrawDecode& decode, const ShaderRegistry&) {
    return std::all_of(decode.programs.begin(), decode.programs.end(), [&](const DrawProgram& program) {
        if (!program.snapshot->header.empty()) return true;
        return ReadRawShader(program.snapshot->codeAddress + program.codeOffset * sizeof(std::uint32_t), program.snapshot) == program.snapshot &&
            (program.tailContinuation == nullptr || ReadRawShader(program.tailContinuation->codeAddress, program.tailContinuation) == program.tailContinuation);
    });
}

std::shared_ptr<const DrawRecipe> Driver::findDrawRecipe(std::uint64_t key, const std::vector<std::shared_ptr<DispatchVariant>>& stages, const std::shared_ptr<DrawEntry>& donor) {
    std::shared_ptr<const std::vector<DrawRecipeRecord>> records;
    if (donor != nullptr) {
        records = donor->recipes.load();
    } else {
        std::lock_guard cacheLock(drawCacheMutex);
        const auto found = drawCache.find(key);
        if (found == drawCache.end()) return nullptr;
        records = found->second->recipes.load();
    }
    if (records == nullptr) return nullptr;
    for (const auto& record : *records) {
        if (record.Matches(stages)) return record.recipe;
    }
    return nullptr;
}

void Driver::attachDrawRecipe(std::uint64_t key, const std::vector<std::shared_ptr<DispatchVariant>>& stages, std::shared_ptr<const DrawRecipe> recipe, const std::shared_ptr<DrawEntry>& donor) {
    std::shared_ptr<DrawEntry> entry = donor;
    if (entry == nullptr) {
        std::lock_guard cacheLock(drawCacheMutex);
        const auto found = drawCache.find(key);
        if (found == drawCache.end()) return;
        entry = found->second;
    }
    const DrawRecipeRecord attached{std::vector<std::weak_ptr<const DispatchVariant>>(stages.begin(), stages.end()), std::move(recipe)};
    auto old = entry->recipes.load();
    std::shared_ptr<const std::vector<DrawRecipeRecord>> records;
    do {
        auto next = std::make_shared<std::vector<DrawRecipeRecord>>();
        next->push_back(attached);
        if (old != nullptr) {
            for (const auto& record : *old) {
                if (record.Matches(stages) || record.Expired() || next->size() >= dispatchVariants()) continue;
                next->push_back(record);
            }
        }
        records = std::move(next);
    } while (!entry->recipes.compare_exchange_strong(old, records));
    VulkanDevice::NoteRecipe(VulkanDevice::RecipeEvent::Attach, VulkanDevice::RecipeKind::Draw);
}

}
