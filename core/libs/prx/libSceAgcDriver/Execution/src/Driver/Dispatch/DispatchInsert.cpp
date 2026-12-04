#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Dispatch/DispatchInsertGuard.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Memory/AppendWords.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "Optimization/ResourceProgram.hpp"
#include "ImageTableAbi.hpp"
#include "Optimization/SrtWalker.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace AgcDriver::DriverDetail {

namespace {

struct InternedRun {
    std::vector<std::uint32_t> words;
};

struct RunInterner {
    std::mutex mutex;
    std::unordered_map<std::uint64_t, std::vector<std::weak_ptr<const InternedRun>>> runs;
    std::size_t entries = 0;
    std::size_t sweepAt = 4096;
};

RunInterner& runInterner() {
    static RunInterner interner;
    return interner;
}

std::uint64_t RunHash(std::span<const std::uint32_t> words) {
    std::uint64_t hash = 0xcbf29ce484222325ull ^ static_cast<std::uint64_t>(words.size());
    for (const auto word : words) {
        hash ^= word;
        hash *= 0x100000001b3ull;
    }
    return hash;
}

std::shared_ptr<const InternedRun> InternRun(std::span<const std::uint32_t> words) {
    const auto hash = RunHash(words);
    auto& interner = runInterner();
    std::lock_guard lock(interner.mutex);
    auto& bucket = interner.runs[hash];
    for (auto it = bucket.begin(); it != bucket.end();) {
        auto kept = it->lock();
        if (kept == nullptr) {
            it = bucket.erase(it);
            --interner.entries;
            continue;
        }
        if (std::ranges::equal(kept->words, words)) return kept;
        ++it;
    }
    auto made = std::make_shared<InternedRun>();
    made->words.assign(words.begin(), words.end());
    std::shared_ptr<const InternedRun> created = std::move(made);
    bucket.push_back(created);
    if (++interner.entries > interner.sweepAt) {
        for (auto it = interner.runs.begin(); it != interner.runs.end();) {
            auto& list = it->second;
            const auto before = list.size();
            std::erase_if(list, [](const std::weak_ptr<const InternedRun>& weak) { return weak.expired(); });
            interner.entries -= before - list.size();
            it = list.empty() ? interner.runs.erase(it) : std::next(it);
        }
        interner.sweepAt = std::max<std::size_t>(4096, interner.entries * 2);
    }
    return created;
}

HeldWords HoldRun(std::span<const SharedWords> shared, std::size_t first, std::span<const std::uint32_t> words) {
    HeldWords held;
    held.first = first;
    held.count = words.size();
    for (const auto& entry : shared) {
        if (entry.first > first || first + words.size() > entry.first + entry.count) continue;
        const auto block = entry.block.lock();
        if (block == nullptr) break;
        const auto at = entry.offset + (first - entry.first);
        if (at + words.size() > block->words.size() || !std::equal(words.begin(), words.end(), block->words.begin() + static_cast<std::ptrdiff_t>(at))) break;
        held.data = std::shared_ptr<const std::uint32_t>(block, block->words.data() + at);
        held.owner = block.get();
        held.ownerBytes = sizeof(ShaderRecompiler::SrtGuestWords) + block->words.capacity() * sizeof(std::uint32_t) + block->runs.capacity() * sizeof(block->runs[0]);
        return held;
    }
    const auto interned = InternRun(words);
    held.data = std::shared_ptr<const std::uint32_t>(interned, interned->words.data());
    held.owner = interned.get();
    held.ownerBytes = sizeof(InternedRun) + interned->words.capacity() * sizeof(std::uint32_t);
    return held;
}

}

void HoldVariantWords(DispatchVariant& variant) {
    if (variant.linking != nullptr || !variant.held.empty()) return;
    std::vector<std::uint32_t> kept;
    std::vector<HeldWords> held;
    std::size_t offset = 0;
    for (const auto& [begin, end] : variant.runs) {
        const auto count = static_cast<std::size_t>((end - begin) / sizeof(std::uint32_t));
        if (offset + count > variant.words.size()) throw std::logic_error("dispatch cache: a variant's runs cover more words than it captured");
        const auto words = std::span<const std::uint32_t>(variant.words).subspan(offset, count);
        if (count >= MinHeldWords) held.push_back(HoldRun(variant.shared, offset, words));
        else kept.insert(kept.end(), words.begin(), words.end());
        offset += count;
    }
    if (held.empty()) return;
    kept.shrink_to_fit();
    variant.words = std::move(kept);
    variant.held = std::move(held);
}

bool CacheableResult(const ShaderRecompiler::RecompileResult& compiled) {
    return compiled.poisonedSrtReads == 0u && std::none_of(compiled.imageTablePoison.begin(), compiled.imageTablePoison.end(), [](const ShaderRecompiler::ImageTableEntryPoison& poison) {
        return poison.reason == static_cast<std::uint32_t>(ShaderRecompiler::ImageTableAbi::PoisonReason::Unmapped) || poison.reason == static_cast<std::uint32_t>(ShaderRecompiler::ImageTableAbi::PoisonReason::Inactive);
    });
}

std::vector<ShaderRecompiler::MemoryRegion> Driver::dispatchRegions(std::span<const ShaderRecompiler::MemoryRegion> memory, std::span<const ShaderRecompiler::MemoryRegion> captured, const PreparedShaderState::UserDataLink* linking) {
    std::vector<ShaderRecompiler::MemoryRegion> linkRegions;
    if (linking != nullptr) linking->AppendRegions(linkRegions);
    std::stable_sort(linkRegions.begin(), linkRegions.end(), [](const auto& left, const auto& right) { return left.guestAddress < right.guestAddress; });
    std::vector<ShaderRecompiler::MemoryRegion> srtRegions;
    for (const auto& region : captured) {
        const bool registered = std::any_of(memory.begin(), memory.end(), [&](const auto& known) { return region.guestAddress >= known.guestAddress && region.guestAddress < known.guestAddress + known.bytes.size(); });
        const bool dependency = std::any_of(linkRegions.begin(), linkRegions.end(), [&](const auto& linked) { return region.guestAddress == linked.guestAddress && region.bytes.data() == linked.bytes.data() && region.bytes.size() == linked.bytes.size(); });
        if (registered || dependency) continue;
        auto address = region.guestAddress;
        const auto end = address + region.bytes.size();
        const auto append = [&](std::uint64_t begin, std::uint64_t stop, std::span<const std::byte> bytes) {
            if (begin < stop) srtRegions.push_back({begin, bytes.first(static_cast<std::size_t>(stop - begin))});
        };
        for (const auto& linked : linkRegions) {
            const auto low = std::max(address, linked.guestAddress);
            const auto high = std::min(end, linked.guestAddress + linked.bytes.size());
            if (low >= high || (low - region.guestAddress) % sizeof(std::uint32_t) != 0 || (high - low) % sizeof(std::uint32_t) != 0) continue;
            append(address, low, region.bytes.subspan(static_cast<std::size_t>(address - region.guestAddress)));
            const auto original = region.bytes.subspan(static_cast<std::size_t>(low - region.guestAddress), static_cast<std::size_t>(high - low));
            const auto dependency = linked.bytes.subspan(static_cast<std::size_t>(low - linked.guestAddress), original.size());
            append(low, high, std::ranges::equal(original, dependency) ? dependency : original);
            address = high;
        }
        append(address, end, region.bytes.subspan(static_cast<std::size_t>(address - region.guestAddress)));
    }
    srtRegions.insert(srtRegions.end(), linkRegions.begin(), linkRegions.end());
    std::stable_sort(srtRegions.begin(), srtRegions.end(), [](const auto& left, const auto& right) { return left.guestAddress < right.guestAddress; });
    return srtRegions;
}

void Driver::insertDispatch(std::uint64_t address, std::uint64_t key, bool noDispatchCache, bool profile, const std::shared_ptr<const ShaderSnapshot>& registeredShader, std::uint64_t forgetAtCapture, std::span<const ShaderRecompiler::MemoryRegion> memory, const std::shared_ptr<ShaderMemory>& shaderMemory, const std::vector<ShaderRecompiler::MemoryRegion>& captured, const std::shared_ptr<const ShaderRecompiler::ResourceCapture>& capture, const std::shared_ptr<const ShaderRecompiler::RecompileResult>& compiledResult, const std::shared_ptr<DispatchEntry>& missedEntry, bool missedDiffering, std::shared_ptr<DispatchVariant>& attachVariant, DispatchPhaseTiming& phaseTiming, const std::shared_ptr<const PreparedShaderState::UserDataLink>& linking) {
    const bool shape = DispatchShapeKey() && (!stampValidate() || ShapeKeys());
    if (!noDispatchCache && !(shape && capture == nullptr)) {
        if (shape && ShapeKeys() && !ShapeInsertDue(ShapeKeyKind::Dispatch, key)) {
            phaseTiming.Phase(PhaseInsert);
            return;
        }
        if (!shape && DispatchInsertGuardEnabled() && !GlobalDispatchInsertGuard().AllowInsert(address)) {
            phaseTiming.Phase(PhaseInsert);
            return;
        }
        auto fresh = std::make_shared<DispatchVariant>();
        fresh->compiled = compiledResult;
        if (capture != nullptr && !capture->snapshot.registeredImages.empty()) fresh->registeredViews = std::make_shared<const std::vector<ShaderRecompiler::RegisteredImageView>>(capture->snapshot.registeredImages);
        fresh->shader = registeredShader;
        fresh->linking = linking;
        fresh->forgetSerial = forgetAtCapture;

        const auto srtRegions = dispatchRegions(memory, captured, linking.get());
        std::size_t capturedWords = 0;
        for (const auto& region : srtRegions) capturedWords += region.bytes.size() / sizeof(std::uint32_t);
        auto supplied = shaderMemory->SuppliedBlocks();
        if (linking != nullptr) supplied.insert(supplied.end(), linking->dependencies.begin(), linking->dependencies.end());
        fresh->runs.reserve(srtRegions.size());
        fresh->words.reserve(capturedWords);
        for (const auto& region : srtRegions) {
            fresh->runs.emplace_back(region.guestAddress, region.guestAddress + region.bytes.size());
            const auto offset = fresh->words.size();
            AppendWords(fresh->words, region.bytes, AppendWordsUnzeroed());
            AppendSharedWords(fresh->shared, fresh->runs.size() - 1u, offset, region.bytes, supplied);
        }

        DataWordPositionCounts dataCounts;
        if (dataHits() && !stampValidate() && capture != nullptr && !capture->readTrace.leaves.empty()) {
            auto otherReads = capture->readTrace.otherReads;
            if (linking != nullptr) {
                for (const auto& [slot, address] : capture->readTrace.leaves) {
                    if (linking->Overlaps(address, sizeof(std::uint32_t))) otherReads.push_back(address);
                }
                std::sort(otherReads.begin(), otherReads.end());
                otherReads.erase(std::unique(otherReads.begin(), otherReads.end()), otherReads.end());
            }
            for (std::size_t b = 0; b < compiledResult->bindings.size(); ++b) {
                if (compiledResult->bindings[b].role != ShaderRecompiler::DescriptorRole::FlattenedSrt) continue;
                fresh->flatBinding = static_cast<std::uint32_t>(b);
                dataCounts = DataWordPositions(fresh->runs, capture->readTrace.leaves, otherReads, fresh->words, compiledResult->bindings[b].guestDescriptor, fresh->dataPositions, fresh->dataSlots);
                break;
            }
        }
        if (shape) {
            ClassifyUserWords(*fresh, capture->snapshot.userData, capture.get());
            if (DispatchHeldWords()) HoldVariantWords(*fresh);
        }
        bool stable = true;
        if (stampValidate() && linking == nullptr) {

            fresh->memory = shaderMemory;
            fresh->captured = captured;
            for (const auto& region : captured) {
                const auto begin = region.guestAddress;
                const auto end = begin + region.bytes.size();
                if (!fresh->spans.empty() && begin <= fresh->spans.back().first + fresh->spans.back().second + 65536) {
                    auto& last = fresh->spans.back();
                    last.second = static_cast<std::size_t>(std::max(last.first + last.second, end) - last.first);
                } else {
                    fresh->spans.emplace_back(begin, static_cast<std::size_t>(end - begin));
                }
            }
            std::uint64_t generation = 0;
            for (const auto& [begin, bytes] : fresh->spans) generation = std::max(generation, GuestMemory::CollectWrites(begin, bytes));
            stable = generation != 0;
            if (stable) {
                const GuestMemory::ReadSiteScope site(GuestMemory::ReadSite::DispatchCache);
                stable = captureStable(captured);
            }
            fresh->generation.store(generation, std::memory_order_release);
        } else if (insertCompare()) {
            const GuestMemory::ReadSiteScope site(GuestMemory::ReadSite::DispatchCache);
            stable = captureStable(srtRegions);
        }
        std::lock_guard cacheLock(dispatchCacheMutex);
        if (profile && missedEntry != nullptr && missedDiffering) classifyDiffering(address, key, *missedEntry->variants.front(), *fresh, capture.get(), entryCounters);
        if (stable) {
            if (shape) {
                ++(fresh->userWordsData != 0 ? entryCounters.shapeInsertsPatchable : entryCounters.shapeInsertsFixedAll);
                if (fresh->userWordsRebasable != 0) ++entryCounters.shapeInsertsRebasable;
                if (fresh->untrackedReads) ++entryCounters.shapeInsertsUntracked;
                if (fresh->rebaseRefusal < entryCounters.rebaseRefusals.size()) ++entryCounters.rebaseRefusals[fresh->rebaseRefusal];
                for (const auto& held : fresh->held) entryCounters.heldWords += held.count;
                entryCounters.heldRuns += fresh->held.size();
                entryCounters.storedWords += fresh->words.size();
            }
            ++entryCounters.inserts;
            entryCounters.runsInserted += fresh->runs.size();
            if (!fresh->dataPositions.empty()) {
                ++entryCounters.dataInserts;
                entryCounters.dataPositionsInserted += fresh->dataPositions.size();
            }
            entryCounters.dataLeavesUnmapped += dataCounts.unmapped;
            entryCounters.dataLeavesMismatched += dataCounts.mismatched;
            entryCounters.dataLeavesAliased += dataCounts.aliased;
            attachVariant = fresh;
            const auto found = dispatchCache.find(key);
            if (found == dispatchCache.end()) {
                auto created = std::make_shared<DispatchEntry>();
                created->touched = dispatchCacheHits;
                accountVariant(*fresh, true);
                created->variants.push_back(std::move(fresh));
                dispatchOrder.push_front(key);
                created->order = dispatchOrder.begin();
                dispatchCache.emplace(key, std::move(created));
            } else if (found->second != missedEntry && !found->second->variants.empty() && found->second->variants.front()->userWords == fresh->userWords && SameVariantWords(*found->second->variants.front(), *fresh)) {

                attachVariant = found->second->variants.front();
            } else {

                const auto& old = found->second;
                auto replacement = std::make_shared<DispatchEntry>();
                replacement->variants.reserve(dispatchVariants());
                accountVariant(*fresh, true);
                replacement->variants.push_back(std::move(fresh));
                for (const auto& kept : old->variants) {
                    if (replacement->variants.size() < dispatchVariants()) {
                        replacement->variants.push_back(kept);
                    } else {
                        accountVariant(*kept, false);
                        ++entryCounters.variantsEvicted;
                    }
                }
                ++entryCounters.variantsInserted;
                replacement->touched = dispatchCacheHits;
                replacement->order = old->order;
                dispatchOrder.splice(dispatchOrder.begin(), dispatchOrder, replacement->order);
                found->second = std::move(replacement);
            }

            static const bool lru = std::getenv("APS5_NO_DISPATCH_LRU") == nullptr;
            const auto over = [&] { return dispatchCache.size() > dispatchCacheEntries() || (dispatchCache.size() > 1 && dispatchCacheVariantBytes > DispatchCacheBytes()); };
            if (over()) {
                if (lru) {
                    while (over()) {
                        eraseDispatchEntry(dispatchCache.find(dispatchOrder.back()));
                        ++dispatchCacheEvictions;
                    }
                } else {
                    dispatchCacheEvictions += dispatchCache.size();
                    dispatchCache.clear();
                    dispatchOrder.clear();
                    dispatchCacheVariants = 0;
                    dispatchCacheVariantBytes = 0;
                    ForgetHeldCharges(this);
                }
            }
        } else {
            ++entryCounters.unstable;
        }
        phaseTiming.Phase(PhaseInsert);
    }
}

}
