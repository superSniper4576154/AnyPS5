#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_DISPATCHCACHE_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_DISPATCHCACHE_HPP

#include "prx/libSceAgcDriver/Execution/include/Driver/Shaders/ShaderRegistry.hpp"
#include "prx/libSceAgcDriver/Execution/include/Recipe.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "IntermediateRepresentation/IrMetadata/ResourcePlan.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>
#include "prx/libc/include/general/AtomicSharedPtr.hpp"

namespace AgcDriver::DriverDetail {

inline bool CaptureRegisteredViewsCurrent(std::span<const ShaderRecompiler::RegisteredImageView> views) {
    if (views.empty()) return true;
    std::vector<std::uintptr_t> addresses;
    addresses.reserve(views.size());
    for (const auto& view : views) addresses.push_back(static_cast<std::uintptr_t>(view.address));
    std::vector<std::shared_ptr<const GuestAllocations::Range>> ranges(views.size());
    GuestAllocations::GuestAllocationsLookupEach_nid_postfix(addresses.data(), addresses.size(), ranges.data());
    for (std::size_t index = 0; index < views.size(); ++index) {
        const auto& view = views[index];
        const auto& range = ranges[index];
        if (view.hasRange != (range != nullptr)) return false;
        if (range != nullptr && (range->address != view.rangeAddress || range->bytes != view.rangeBytes || range->allocationAddress != view.allocationAddress || range->allocationBytes != view.allocationBytes || range->backingSerial != view.backingSerial || range->readable != view.readable || range->writable != view.writable || range->gpu != view.gpu)) return false;
    }
    return true;
}

inline constexpr std::size_t MaxDispatchVariants = 8;
inline constexpr std::size_t MinHeldWords = 64;

struct HeldWords {
    std::size_t first = 0;
    std::size_t count = 0;
    std::shared_ptr<const std::uint32_t> data;
    const void* owner = nullptr;
    std::uint64_t ownerBytes = 0;
};

struct DispatchVariant {

    std::vector<std::pair<std::uint64_t, std::uint64_t>> runs;
    std::vector<std::uint32_t> words;
    std::vector<SharedWords> shared;
    std::uint64_t forgetSerial = 0;
    std::shared_ptr<const ShaderRecompiler::RecompileResult> compiled;
    std::shared_ptr<const std::vector<ShaderRecompiler::RegisteredImageView>> registeredViews;
    std::array<std::uint32_t, 4> meshIndexDescriptor{};

    std::shared_ptr<const ShaderSnapshot> shader;
    std::shared_ptr<const PreparedShaderState::UserDataLink> linking;

    AtomicSharedPtr<const Recipe> recipe;

    static constexpr std::uint32_t NoFlatBinding = std::numeric_limits<std::uint32_t>::max();
    std::vector<std::uint32_t> dataPositions;
    std::vector<std::uint32_t> dataSlots;
    std::uint32_t flatBinding = NoFlatBinding;

    std::uint32_t pushOffset = 0;
    std::vector<std::int8_t> runBases;
    std::uint64_t relocatableWords = 0;
    std::uint64_t userWordsWalked = 0;
    std::uint64_t valueWords = 0;
    std::vector<std::array<std::uint32_t, 3>> valueSlots;
    std::vector<std::array<std::uint32_t, 3>> descriptorPatches;
    std::uint64_t calleeWords = 0;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> calleeReads;
    std::shared_ptr<DispatchVariant> donor;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> shaderDataPatches;
    std::uint64_t userDataMask = ~std::uint64_t{0};
    std::shared_ptr<const ShaderRecompiler::ShaderVertexStageInfo> vertexInfo;

    std::shared_ptr<ShaderMemory> memory;
    std::vector<ShaderRecompiler::MemoryRegion> captured;
    std::vector<std::pair<std::uint64_t, std::size_t>> spans;
    std::atomic<std::uint64_t> generation{0};

    std::vector<HeldWords> held;
    bool shapeKeyed = false;
    std::vector<std::uint32_t> userWords;
    std::uint64_t userWordsFixed = ~std::uint64_t{0};
    std::uint64_t userWordsData = 0;
    std::uint32_t userWordsBinding = NoFlatBinding;
    std::vector<std::uint32_t> userWordSlots;
    std::uint64_t userWordsRebasable = 0;
    std::uint64_t userWordsForwarded = 0;
    std::vector<std::uint32_t> rebasedFrom;
    std::vector<std::int8_t> runOrigins;
    bool rebased = false;
    bool untrackedReads = false;
    std::uint8_t rebaseRefusal = 0;
};

enum class RebaseRefusal : std::uint8_t { None, Unclassified, NoBaseOnlyWord, ReadByProgram, RunsNotOwned, NullBase, AddressInResult, Count };

struct DispatchEntry {
    std::vector<std::shared_ptr<DispatchVariant>> variants;

    std::uint64_t touched = 0;

    std::list<std::uint64_t>::iterator order;
};

struct EntryCounters {
    std::uint64_t lookups = 0, absent = 0, equal = 0, differing = 0, queuedStores = 0, inaccessible = 0, queuedLabel = 0, flushingImage = 0, publishMoved = 0, pendingMoved = 0, forgetMoved = 0, imagesFlushed = 0, runsSynced = 0, forgetSinceInsert = 0, replaced = 0, inserts = 0, unstable = 0, touches = 0;

    std::uint64_t runsValidated = 0, runsInserted = 0, retriesEqual = 0, retriesMoved = 0;
    double validateUs = 0;

    std::uint64_t differingClassified = 0, differingAddress = 0, differingData = 0, differingWalk = 0, differingMixed = 0, differingRunsChanged = 0, differingMatchedPrior = 0, differingWords = 0;
    std::array<std::uint64_t, 4> differingWordBuckets{};

    std::array<std::uint64_t, MaxDispatchVariants> variantHitsByRank{};
    std::uint64_t variantsCompared = 0, variantsInserted = 0, variantsEvicted = 0;

    std::uint64_t dataHits = 0, dataWordsRefreshed = 0, dataVerified = 0, dataInserts = 0, dataPositionsInserted = 0, dataLeavesUnmapped = 0, dataLeavesMismatched = 0, dataLeavesAliased = 0;
    std::array<std::uint64_t, MaxDispatchVariants> dataHitsByRank{};
    std::uint64_t shapeHits = 0, shapeUserPatched = 0, shapeUserIgnored = 0, shapeVariantsRejected = 0, shapeMissUserWords = 0, shapeMissMemory = 0, shapeInsertsFixedAll = 0, shapeInsertsPatchable = 0, shapeAheadRejected = 0, verifiedHits = 0, verifiedRecaptured = 0, shapeRebasedHits = 0, shapeRebasedTried = 0, shapeRebaseRefused = 0, shapeInsertsRebasable = 0, shapeInsertsUntracked = 0;
    std::array<std::uint64_t, 8> rebaseRefusals{};
    std::uint64_t heldRuns = 0, heldWords = 0, storedWords = 0;
    std::set<std::size_t> differingPositions;
    std::size_t differingFirstPosition = std::numeric_limits<std::size_t>::max(), differingLastPosition = 0;
    std::map<std::uint64_t, std::uint64_t> differingByProgram;
    std::chrono::steady_clock::time_point lastReport = std::chrono::steady_clock::now();
};

struct DataMask {
    std::span<const std::uint32_t> positions;
    std::vector<std::pair<std::uint32_t, std::uint32_t>>* live;
};

enum class EntryOutcome { Equal, EqualData, Differing, QueuedStores, Inaccessible, QueuedLabel, FlushingImage, PublishMoved, PendingMoved, ForgetMoved };

bool CacheableResult(const ShaderRecompiler::RecompileResult& compiled);

bool ShapeKeys();
bool DispatchShapeKey();
bool DispatchHeldWords();

enum class ShapeKeyKind : std::size_t { Dispatch, Draw, Count };
enum class ShapeKeyMiss : std::size_t { NewShape, StaleMemory, SpecializationWord, Count };

struct ShapeKeyStats {
    std::atomic<std::uint64_t> lookups{0}, hits{0}, capturesAvoided{0}, stampProofs{0}, restamped{0}, inserts{0}, insertsSkipped{0}, missCostNs{0}, missCostSamples{0};
    std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(ShapeKeyMiss::Count)> misses{};
};

ShapeKeyStats& ShapeKeyCounters(ShapeKeyKind kind);
void NoteShapeMiss(ShapeKeyKind kind, ShapeKeyMiss reason);
void NoteShapeHit(ShapeKeyKind kind, std::uint64_t key, bool userWordsMoved);
void NoteShapeMissCost(ShapeKeyKind kind, double milliseconds);
bool ShapeInsertDue(ShapeKeyKind kind, std::uint64_t key);
bool ShapeSeenWithOtherKey(std::uint64_t shape, std::uint64_t key);
std::string ShapeKeyReport(ShapeKeyKind kind);
void MaybeReportShapeKeys();
bool StampVariant(DispatchVariant& variant, std::span<const ShaderRecompiler::MemoryRegion> regions);
std::uint64_t VerifyDispatchHitsEvery();
bool DispatchRebase();

enum class UserWordsMatch { Equal, Ignored, Patched, Fixed };
UserWordsMatch MatchUserWords(const DispatchVariant& variant, std::span<const std::uint32_t> userData);
std::shared_ptr<const ShaderRecompiler::RecompileResult> PatchUserWords(const DispatchVariant& variant, const ShaderRecompiler::RecompileResult& compiled, std::span<const std::uint32_t> userData);
void ClassifyUserWords(DispatchVariant& variant, std::span<const std::uint32_t> userData, const ShaderRecompiler::ResourceCapture* capture);
std::shared_ptr<DispatchVariant> RebaseVariant(const DispatchVariant& variant, std::span<const std::uint32_t> userData);

void AppendVariantRegions(const DispatchVariant& variant, std::vector<ShaderRecompiler::MemoryRegion>& regions, const std::vector<std::uint32_t>* words);
std::vector<std::uint32_t> LogicalVariantWords(const DispatchVariant& variant);
bool SameVariantWords(const DispatchVariant& left, const DispatchVariant& right);
void HoldVariantWords(DispatchVariant& variant);

std::uint64_t ChargeHeldWords(const void* cache, const DispatchVariant& variant, bool added);
void ForgetHeldCharges(const void* cache);

class DispatchUserWordsScope {
public:
    explicit DispatchUserWordsScope(const std::vector<std::uint32_t>* words);
    ~DispatchUserWordsScope();
    DispatchUserWordsScope(const DispatchUserWordsScope&) = delete;
    DispatchUserWordsScope& operator=(const DispatchUserWordsScope&) = delete;
    static const std::vector<std::uint32_t>* Current();

private:
    const std::vector<std::uint32_t>* previous;
};

}

#endif
