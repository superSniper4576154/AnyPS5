#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_GUESTBUFFERMEMORY_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_GUESTBUFFERMEMORY_HPP

#include "prx/libSceAgcDriver/Graphics/include/Resources.hpp"
#include "BdaAbi.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace AgcDriver::GuestMemory {
struct Commitment;
}

namespace AgcDriver::Graphics {

void ShutdownGuestBufferWorkers();

struct GuestMemorySnapshot {
    std::uint64_t address;
    std::span<const std::byte> bytes;
    bool compared = false;
};

// A guest allocation imported with VK_EXT_external_memory_host, usable by the GPU in place.
struct HostImport {
    std::uint64_t base;
    std::uint64_t bytes;
    VkBuffer buffer;
    VkDeviceMemory memory;
    VkDeviceAddress address;
    void* alias = nullptr;
    std::shared_ptr<const GuestAllocations::Range> range {};
    std::vector<std::shared_ptr<const GuestAllocations::Range>> ranges {};
    // Identity for the life of this import (see HostImportSerial); 0 until first asked for.
    std::uint64_t serial = 0;
    bool unwatched = false;
    bool settleOnDemand = false;
    bool dmaBuf = false;
    bool joined = false;
    bool label = false;
    std::shared_ptr<void> chunk;
    mutable std::uint64_t lastUse = 0;
    std::uint64_t lead = 0;
    std::uint64_t memoryBase = 0;
    std::uint64_t pinnedBytes = 0;
    std::uint32_t memoryType = std::numeric_limits<std::uint32_t>::max();
    std::uint64_t backingSerial = 0;
    mutable std::uint64_t spaceSerial = 0;
    std::uint64_t runBegin = 0;
    std::uint64_t runEnd = 0;
};

inline VkDeviceSize HostImportOffset(const HostImport& import, std::uint64_t address) {
    return address - import.base + import.lead;
}

inline bool HostImportDeviceLocal(const Context& context, const HostImport& import) {
    return import.memoryType < context.memory.memoryTypeCount && (context.memory.memoryHeaps[context.memory.memoryTypes[import.memoryType].heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
}

struct HostImportStart {
    std::uint64_t guest;
    VkDeviceAddress device;
};

inline HostImportStart HostImportBufferStart(const HostImport& import) {
    return {import.base - import.lead, import.address - import.lead};
}

enum class ImportWatch : std::uint8_t { Watch, Unwatch };
enum class SnapshotService : std::uint8_t { Served, Outside, Partial, Changed };

struct ImportProbe {
    const char* failure = nullptr;
    VkResult result = VK_SUCCESS;
    std::uint32_t pages = 0;
    std::uint32_t writtenAtImport = 0;
    std::uint32_t writtenAfterSubmit = 0;
    std::uint32_t writtenAfterSecondSubmit = 0;
    std::uint32_t writtenDuringSettle = 0;
    std::uint32_t writtenAfterSettle = 0;
    std::uint32_t writtenByCpu = 0;
    std::uint32_t writtenAfterFill = 0;
    std::uint32_t staleAfterFill = 0;
};

ImportProbe ProbeImportWriteProtection(const Context& context);
ImportProbe ProbeDmaBufImportWriteProtection(const Context& context);
ImportWatch PrepareImportWatch(const Context& context);
void SetImportWatch(const Context& context, ImportWatch watch);
bool DmaBufImportSelected(const Context& context);

enum class ImportRequester : std::uint8_t { Map, Build, Access, Join, Segment, ColorTarget, Label };
inline constexpr std::size_t ImportRequesterCount = 7;

struct HostImportRequesterCounts {
    std::uint64_t made = 0;
    std::uint64_t madeBytes = 0;
    std::uint64_t refused = 0;
    std::uint64_t refusedBytes = 0;
    std::uint64_t failed = 0;
    std::uint64_t remembered = 0;
};

struct HostImportCounts {
    std::uint64_t live = 0;
    std::uint64_t liveBytes = 0;
    std::array<HostImportRequesterCounts, ImportRequesterCount> requesters{};
    std::uint64_t growing = 0;
    std::uint64_t budgetChecks = 0;
    std::uint64_t retiredPinnedBytes = 0;
    std::uint64_t credited = 0;
    std::uint64_t creditedBytes = 0;
    std::uint64_t labelBytes = 0;
};

const char* ImportRequesterName(ImportRequester requester);
HostImportCounts HostImportCounters();
std::string FormatHostImportCounts(const HostImportCounts& counts);
void ReportHostImports();

// The host import of the registered allocation containing [address, address + bytes), made on demand
// (alignment and budget permitting), or null. Bytes at `address` are at `HostImportOffset(*import,
// address)` in the import's buffer.
const HostImport* HostImportFor(const Context& context, std::uint64_t address, std::size_t bytes, ImportRequester requester = ImportRequester::Access);
bool HostImportUsesDmaBuf(const Context& context, std::uint64_t address, std::size_t bytes);
const HostImport* ExistingHostImportFor(const Context& context, std::uint64_t address, std::size_t bytes);
const HostImport* HostImportJoinedFor(const Context& context, std::uint64_t address, std::size_t bytes);
struct HostImportCopy {
    VkBuffer buffer;
    VkDeviceSize offset;
    VkDeviceSize bytes;
};
std::vector<HostImportCopy> ExistingHostImportCopies(const Context& context, std::uint64_t address, std::size_t bytes);
void RequireGpuLockBeforeImports(const char* where);
bool ImportsHeldByThisThread();
bool WatchedAfterSettle(const Context& context, std::uint64_t address, std::size_t bytes);
void SettleOwnImports(const Context& context, std::uint64_t address, std::size_t bytes);
std::shared_ptr<HostImport> UnregisteredHostImport(const Context& context, std::uint64_t address, std::size_t bytes);
void SetHostImportWindow(std::uint64_t bytes);
// Tests: the window of one large registered range (64 MiB) and the import budget (0: the configured one).
void SetHostImportRangeWindow(std::uint64_t bytes);
void SetHostImportWholeRangeBytes(std::uint64_t bytes);
void SetHostImportBudget(std::uint64_t bytes);
std::uint64_t HostImportBudgetFor(const VkPhysicalDeviceMemoryProperties& memory, const VkPhysicalDeviceMemoryBudgetPropertiesEXT* reported, std::uint64_t configured, std::uint64_t liveBytes);
bool HostImportsInHeapUsage(VkDriverId driver);
VkPhysicalDeviceMemoryBudgetPropertiesEXT UsageWithoutHostImports(const VkPhysicalDeviceMemoryProperties& memory, VkPhysicalDeviceMemoryBudgetPropertiesEXT reported, std::uint64_t liveBytes, bool importsInUsage);
std::uint64_t HostImportBudgetWith(std::uint64_t configured, bool set, std::uint64_t reported, bool allocationFailed, std::uint64_t ceiling);
void SetAddressCopyLimit(std::uint64_t bytes);
void SetHostImportDeferredSettles(bool enabled);
void SetHeapMirrorRetry(bool enabled);
void SetSpaceGenerationBump(bool enabled);
bool SpaceGenerationBump();
void SetSpaceTrimLease(bool enabled);
bool SpaceTrimLease();
void SetPatchAddressSpace(bool enabled);
bool PatchAddressSpace();
void SetCheapComputePrepare(bool enabled);
bool CheapComputePrepare();
void SetVerifyPatchAddressSpace(std::uint64_t every);
void SetStableAddressSpace(bool enabled);
bool StableAddressSpace();
void SetVerifyStableAddressSpace(bool enabled);
void SetIncrementalAddressSpace(bool enabled);
bool IncrementalAddressSpace();
void SetVerifyIncrementalAddressSpace(std::uint64_t every);
void SetImportRetireCredit(bool enabled);
// The larger of 6 GiB and half the physical memory, at most the largest host heap less the larger of 2 GiB and half
// that heap: the other half stays for the buffers, mirrors and textures that share it.
std::uint64_t HostImportBudget(const VkPhysicalDeviceMemoryProperties& memory, std::uint64_t physicalBytes);
void SetHostImportMaxBytes(std::uint64_t bytes);
std::uint64_t HostImportLiveBytes();
// A flip ends a frame: an import used in the current or the previous frame is never evicted for another one.
void NoteHostImportFrame();
std::uint64_t HostImportFramesEnded();
std::uint64_t HostImportEpoch();
std::uint64_t HostImportBudgetRemaining(const Context& context);
struct HostImportSettleCounts {
    std::uint64_t submitted = 0;
    std::uint64_t waited = 0;
    std::uint64_t rewatched = 0;
    std::uint64_t parked = 0;
    std::uint64_t unmapWaits = 0;
    std::uint64_t keptCompared = 0;
};
HostImportSettleCounts HostImportSettles();
// Tests: how many imports settleImport has used on the settle queue.
std::uint64_t HostImportsSettled();
bool ImportMappedRanges(const Context& context, const GuestAllocations::Mapped& ranges, std::uint64_t generation, bool adoptDevice);
// Whether an existing import covers [address, address + bytes), without reconciling the imports
// with the registry or making one (HostImportFor may take a registry lease): a hint for choices
// made outside the device lock (a sampled texture's path, a dispatch's pre-sync); the path taken
// re-checks with HostImportFor when it binds the import.
bool HostImportOverlaps(const Context& context, std::uint64_t address, std::size_t bytes);
bool HostImportCovers(const Context& context, std::uint64_t address, std::size_t bytes);
bool HostImportSegmentsCover(const Context& context, std::uint64_t address, std::size_t bytes);
bool ReadTrappableHostImportCovers(const Context& context, std::uint64_t address, std::size_t bytes, std::uint64_t page);
bool ComparedHostImportCovers(const Context& context, std::uint64_t address, std::size_t bytes);
std::uint64_t HostImportSetGeneration();
struct RegisteredPiece {
    std::uint64_t address;
    std::uint64_t bytes;
    bool writable;
    bool gpu;
};
// Whether a readable registered allocation contains [address, address + bytes) right now (one
// registry lease): a storage image whose memory was freed or re-registered has nothing to store to.
bool RegisteredReadableCovers(std::uint64_t address, std::size_t bytes, std::vector<RegisteredPiece>* pieces = nullptr);
std::uint64_t RegisteredReadableEnd(std::uint64_t address);

// A persistent device copy of one registered range of the main guest image (which cannot be host
// imported); see GuestBufferMemory.cpp.
struct ImageMirror;
class Recorder;
class StorageTexture;

struct MirrorPublishEntry {
    std::shared_ptr<StorageTexture> image;
    std::uint64_t base = 0;
    std::uint64_t serial = 0;
    std::uint64_t since = 0;
};

template<typename TList>
void OverlappedRanges(const TList& sorted, std::size_t first, std::span<const std::pair<std::uint64_t, std::uint64_t>> writes, std::vector<std::size_t>& indices) {
    indices.clear();
    for (const auto& [begin, end] : writes) {
        auto it = std::partition_point(sorted.begin() + static_cast<std::ptrdiff_t>(first), sorted.end(), [&](const auto& range) { return range.end <= begin; });
        for (; it != sorted.end() && it->begin < end; ++it) indices.push_back(static_cast<std::size_t>(it - sorted.begin()));
    }
    std::sort(indices.begin(), indices.end());
    indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
}

// Identity of the import serving [address, address + bytes): a serial unique for the life of one
// import, 0 when no import serves the range. An equal serial later means the same VkBuffer still
// backs the range (a re-import gets a new serial), which is what a descriptor set written against it
// needs to stay valid (see the ShaderResources cache). With `reconcile`, imports whose registered
// range changed are dropped first, as an upload does; without it (right after an upload, before the
// work using the import is recorded) the imports are left as they are.
std::uint64_t HostImportSerial(const Context& context, std::uint64_t address, std::size_t bytes, bool reconcile);

bool HostImportView(const Context& context, std::uint64_t address, std::size_t bytes, VkDescriptorBufferInfo& view, std::uint64_t& serial);


// The import table's identity (the fast Revalidate): serials proved under one identity stand
// while the table still has it, i.e. the same device, the same epoch (bumped by every retire)
// and the registry generation it was reconciled with, which must still be the live one.
struct HostImportsProof {
    VkDevice device = VK_NULL_HANDLE;
    std::uint64_t epoch = 0;
    std::uint64_t refreshedGeneration = 0;
    std::uint64_t inserted = 0;
};
// Whether the table still matches `proof` (one lock); false for an empty or stale proof.
bool HostImportsUnchanged(const Context& context, const HostImportsProof& proof);
bool TouchHostImportsIfUnchanged(const Context& context, const HostImportsProof& proof, std::span<const HostImport* const> imports);
bool HostImportsReconciledUnchanged(const Context& context, const HostImportsProof& proof);
// The table's identity when it is reconciled with the live registry (one lock), else empty.
HostImportsProof HostImportsIdentity(const Context& context);
std::uint64_t RetiredImportSerial();
void SetDeviceLocalFullForTests(bool full);
std::uint64_t StagingShadowsRefused();
std::uint64_t ChangedCopySnapshotBytes();
std::uint64_t ChangedCopySnapshotsMade();
struct ResidentShadowCounts {
    std::uint64_t captures = 0;
    std::uint64_t fromResident = 0;
    std::uint64_t keptResident = 0;
    std::uint64_t refreshed = 0;
    std::uint64_t refreshedBytes = 0;
    std::uint64_t refreshedPages = 0;
    std::uint64_t adopted = 0;
    std::uint64_t adoptHeld = 0;
    std::uint64_t trackerMisses = 0;
    std::uint64_t absentMisses = 0;
    std::uint64_t importMisses = 0;
    std::uint64_t captureRefusals = 0;
    std::uint64_t refusedAliased = 0;
    std::uint64_t aliasedMisses = 0;
    std::uint64_t gpuDirtyNotes = 0;
    std::uint64_t gpuWriteDrops = 0;
    std::uint64_t residentSnapshots = 0;
    std::uint64_t snapshotCopies = 0;
    std::uint64_t pairsCaptured = 0;
    std::uint64_t pairsUsed = 0;
    std::uint64_t aliasStampMisses = 0;
    std::uint64_t evictions = 0;
    std::uint64_t copiedBack = 0;
    std::uint64_t copiedBackBytes = 0;
    std::uint64_t fromImport = 0;
    std::uint64_t vramMade = 0;
    std::uint64_t vramShared = 0;
    std::uint64_t vramRefused = 0;
    std::uint64_t vramLiveBytes = 0;
    std::uint64_t captureWindow = 0;
    std::uint64_t mismatches = 0;
    std::uint64_t verified = 0;
    std::uint64_t peerBytes = 0;
};
ResidentShadowCounts ResidentShadowCountsForTests();
bool PersistentVramBuffers();
bool ResidentCopyBackSnapshots();
bool ResidentSnapshotPairs();

struct PageCoherenceCounts {
    std::uint64_t builds = 0;
    std::uint64_t servedBuilds = 0;
    std::uint64_t ranges = 0;
    std::uint64_t fills = 0;
    std::uint64_t fillBytes = 0;
    std::uint64_t refreshes = 0;
    std::uint64_t cpuBlocks = 0;
    std::uint64_t gpuRanges = 0;
    std::uint64_t copiedBytes = 0;
    std::uint64_t keptStores = 0;
    std::uint64_t keptWrites = 0;
    std::uint64_t keptReach = 0;
    std::uint64_t keptUnwatched = 0;
    std::uint64_t keptSmall = 0;
    std::uint64_t keptDeviceLocal = 0;
    std::uint64_t keptMemory = 0;
    std::uint64_t evictions = 0;
    std::uint64_t reused = 0;
    std::uint64_t verified = 0;
    std::uint64_t raced = 0;
    std::uint64_t mismatches = 0;
    std::uint64_t liveRanges = 0;
    std::uint64_t liveBytes = 0;
    std::uint64_t microseconds = 0;
    std::uint64_t admitted = 0;
    std::uint64_t readmitted = 0;
    std::uint64_t declinedReuse = 0;
    std::uint64_t declinedWrites = 0;
    std::uint64_t reuseHits = 0;
    std::uint64_t evictedHits = 0;
    std::uint64_t capHits = 0;
    std::uint64_t capBytes = 0;
    std::uint64_t keptAliased = 0;
    std::uint64_t fullChecks = 0;
    std::uint64_t fullRaced = 0;
};
struct PageCoherenceLimits {
    std::uint64_t budgetBytes = 0;
    std::uint64_t fillBytesPerBatch = 0;
    std::uint64_t admitBatches = 0;
};
PageCoherenceCounts PageCoherenceCounters();
PageCoherenceLimits PageCoherenceLimitsInUse();
void SetPageCoherenceLimits(const PageCoherenceLimits& limits);
void SetPageCoherence(bool enabled);
bool PageCoherence();

// Identity of the read-only image mirror serving [address, address + bytes) (the counterpart of
// HostImportSerial for main-image ranges, which no import serves): a serial unique for the life of
// one mirror with its top bit set, 0 when no read-only mirror whose registered range still exists
// covers the range. A read-only mirror's bytes and VkBuffer never change, so a descriptor set written
// against it stays valid while the serial is unchanged.
std::uint64_t ImageMirrorSerial(const Context& context, std::uint64_t address, std::size_t bytes);

// Deferred lease release (see GuestBufferMemory.cpp). An address-based build leases every readable
// registered allocation until its write-back, which runs when its batch completed; the guest's
// unmap/mprotect/free of a leased allocation waits for that through the registry's pin waiter, which
// submits the recorder and finishes its batches up to the newest one recorded with a lease. SyncLeaseWork
// says whether the build's work must instead be synced as soon as it is recorded
// (APS5_SYNC_LEASE_DISPATCH=1, the behaviour before deferral). The driver and the draw path count
// their choice with CountLeaseOutcome right after the lease-holding resources were kept by the open
// batch: `batchSerial` is that batch's serial (Recorder::Submissions() + 1 under the device lock), 0
// when synced, and the waiter targets the newest of them. Under APS5_PROFILE_DRAW CountLeaseOutcome
// prints the [address-sync] leases line every 10 s from LeaseCounters (cumulative).
bool SyncLeaseWork();
void CountLeaseOutcome(bool synced, std::uint64_t batchSerial, bool writes);
void FinishLeaseWork();
struct BufferElementRange {
    std::uint64_t begin = 0;
    std::uint64_t end = 0;
    bool written = false;
};
std::vector<std::pair<std::uint64_t, std::uint64_t>> StoredBufferSpans(std::vector<BufferElementRange> elements);
void FinishLeaseWrites();
bool LeaseWorkPending();
bool LeaseWritesMayBePending();
bool UploadsFinishLeaseWrites();
std::uint64_t UploadLeaseFinishes();
struct LeaseStats {
    std::uint64_t deferred = 0;
    std::uint64_t synced = 0;
    std::uint64_t writing = 0;
    // Pin-contention waits made by guest threads (the waiter calls), how many of them finished the
    // newest lease batch, how many had to drain the whole recorder instead (no lease batch noted),
    // how many only dropped the cached address space (no GPU wait, see AddressSpaceStats), and
    // their total time.
    std::uint64_t contentionWaits = 0;
    std::uint64_t contentionSyncs = 0;
    std::uint64_t contentionDrains = 0;
    std::uint64_t cacheDrops = 0;
    double contentionMs = 0;
    std::uint64_t retireSnapshots = 0;
    std::uint64_t retireSnapshotsSkipped = 0;
};
LeaseStats LeaseCounters();
struct UnlockedLeaseStats {
    std::uint64_t calls = 0;
    std::uint64_t unlockedWaits = 0;
    double unlockedMs = 0;
    double relockMs = 0;
    std::uint64_t lockedWaits = 0;
    std::uint64_t tornDown = 0;
    std::uint64_t importRounds = 0;
    std::uint64_t extraRounds = 0;
    std::uint64_t lockedFallbacks = 0;
    std::uint64_t releaseWaits = 0;
    std::uint64_t releaseTimeouts = 0;
    double releaseMs = 0;
    std::uint64_t lookups = 0;
    std::uint64_t lookupCandidates = 0;
    std::uint64_t verified = 0;
    std::uint64_t mismatched = 0;
};
UnlockedLeaseStats UnlockedLeaseCounters();

// The cached address space of address-based builds (see GuestBufferMemory.cpp): builds served by
// the cached space, rebuilds by reason, builds whose space could not be published (an import
// retired while it was built) and the pin waiter's drops (cumulative). `enabled` is false under
// APS5_NO_ADDRESS_SPACE_CACHE=1, when every build takes the per-build path.
struct AddressSpaceStats {
    bool enabled = true;
    std::uint64_t hits = 0;
    std::uint64_t rebuiltFirst = 0;
    std::uint64_t rebuiltGeneration = 0;
    std::uint64_t rebuiltEpoch = 0;
    std::uint64_t rebuiltDevice = 0;
    std::uint64_t rebuiltWaiterDrop = 0;
    std::uint64_t unpublished = 0;
    // Builds that left the space for the per-build path: a region partially overlapping one of
    // its regions, or an import retired under it before the upload.
    std::uint64_t dissolvedOverlap = 0;
    std::uint64_t dissolvedImports = 0;
    std::uint64_t waiterDrops = 0;
    std::uint64_t patchedEpoch = 0;
    std::uint64_t rebuiltGrowth = 0;
    std::uint64_t heapRetries = 0;
    std::uint64_t heapRetryImports = 0;
    std::uint64_t heapRetryOwed = 0;
    std::uint64_t heapRetryRetakes = 0;
    std::uint64_t bumpedGeneration = 0;
    std::uint64_t refusedBump = 0;
    std::uint64_t builtAnew = 0;
    std::uint64_t builtAnewUs = 0;
    std::uint64_t waiterDropsGpu = 0;
    std::uint64_t waiterDropsOther = 0;
    std::uint64_t patchedGeneration = 0;
    std::uint64_t patchedWaiterDrop = 0;
    std::uint64_t patchedImports = 0;
    std::uint64_t patchedGrowth = 0;
    std::uint64_t patchedOther = 0;
    std::uint64_t patchedUs = 0;
    std::uint64_t patchKeptRegions = 0;
    std::uint64_t patchRebuiltRanges = 0;
    std::uint64_t patchMappedRanges = 0;
    std::uint64_t patchAbandoned = 0;
    std::uint64_t patchVerified = 0;
    std::uint64_t patchVerifySkipped = 0;
    std::uint64_t changesOutside = 0;
    std::uint64_t changesOver = 0;
    std::uint64_t changesUnknown = 0;
    std::uint64_t stableKept = 0;
    std::uint64_t stableKeptSplit = 0;
    std::uint64_t stableVerified = 0;
    std::uint64_t stableVerifySkipped = 0;
    std::uint64_t waiterSpansUnpinned = 0;
    std::uint64_t waiterDropsSkipped = 0;
};
AddressSpaceStats AddressSpaceCounters();

enum class IncrementalFallback : std::uint8_t { NoSpace, Form, Device, Window, HeapRetry, Evicted, Reconcile, LogTruncated, SpanLimit, ImportLog, Unsettled, MirrorPressure, Count };
inline constexpr std::size_t IncrementalFallbacks = static_cast<std::size_t>(IncrementalFallback::Count);
const char* IncrementalFallbackName(IncrementalFallback reason);

struct IncrementalSpaceStats {
    std::uint64_t patches = 0;
    std::uint64_t patchUs = 0;
    std::uint64_t importUs = 0;
    std::uint64_t rangesWalked = 0;
    std::uint64_t rangesRebuilt = 0;
    std::uint64_t entriesCopied = 0;
    std::uint64_t serialsKept = 0;
    std::uint64_t retries = 0;
    std::uint64_t keptInPlace = 0;
    std::uint64_t waiterTrims = 0;
    std::uint64_t reconciledFromLog = 0;
    std::uint64_t reconciledWhole = 0;
    std::uint64_t importsChecked = 0;
    std::uint64_t resolutionHits = 0;
    std::uint64_t resolutionMisses = 0;
    std::uint64_t verified = 0;
    std::uint64_t mismatched = 0;
    std::uint64_t verifySkipped = 0;
    std::array<std::uint64_t, IncrementalFallbacks> fallbacks{};
};
IncrementalSpaceStats IncrementalSpaceCounters();

struct MirrorStats {
    std::uint64_t heapMirrors = 0;
    std::uint64_t heapBytes = 0;
    std::uint64_t rebuilds = 0;
    std::uint64_t blocksCopied = 0;
    std::uint64_t heapRefills = 0;
    std::uint64_t sweeps = 0;
    std::uint64_t heapChecks = 0;
    std::uint64_t sparseBinds = 0;
    std::uint64_t evictions = 0;
    std::uint64_t rangeMirrors = 0;
};
MirrorStats MirrorCounters();
struct AddressStoreStats {
    std::uint64_t spanBytes = 0;
    std::uint64_t comparedBytes = 0;
    std::uint64_t copiedReferenceBytes = 0;
    std::uint64_t readReferenceBytes = 0;
    std::uint64_t gatheredBytes = 0;
    std::uint64_t spilledBytes = 0;
    std::uint64_t readbackBytes = 0;
    std::uint64_t maskedBytes = 0;
};
AddressStoreStats AddressStoreCounters();
std::uint64_t SnapshotMismatches();
struct HeapMirrorHold {
    std::uint64_t mirrors = 0;
    std::uint64_t bytes = 0;
    std::uint64_t resident = 0;
};
HeapMirrorHold HeapMirrorsWithin(std::uint64_t begin, std::uint64_t end);
void ClearSnapshotCopies(VkDevice device);
std::vector<std::uint64_t> AddressTableKey(std::span<const std::pair<std::uint64_t, std::uint64_t>> writes, std::span<const ShaderRecompiler::BdaAbi::Range> own);
void ClearImageMirrors(VkDevice device);
void ClearHostImports(VkDevice device);

struct RetainedAddressSpace {
    std::shared_ptr<const void> space;
    VkDevice device = VK_NULL_HANDLE;
    std::uint64_t recorder = 0;
    std::uint64_t serial = 0;
    RetainedAddressSpace* next = nullptr;
};
void ClearRetainedSpaces(VkDevice device);
void ClearUploadCopies(VkDevice device);
std::size_t RetainedSpaceCount();

struct AddressCopy {
    std::uint64_t begin;
    std::uint64_t end;
    std::uint64_t committed;
    const char* reason;
    bool heap = false;
    bool overBudget = false;
};
std::string AddressCopyOverflow(std::vector<AddressCopy> copies, std::uint64_t limit);

enum class SplitFallback : std::uint8_t { CacheOff, NoSpace, Device, Generation, Epoch, Growth, HeapRetry, Replaced, Missed, Sparse, Dissolved, Threw, Count };
inline constexpr std::size_t SplitFallbackCount = static_cast<std::size_t>(SplitFallback::Count);
const char* SplitFallbackName(SplitFallback reason);

class AddressCopyCounters {
public:
    struct Totals {
        std::uint64_t bytes = 0;
        std::uint64_t largest = 0;
    };

    static AddressCopyCounters& ThisThread();
    static Totals Fold();
    static std::uint64_t Limit();

    void Count(std::uint64_t copied);

private:
    alignas(64) std::atomic<std::uint64_t> bytes{0};
    std::atomic<std::uint64_t> largest{0};
};

enum class ImpliedWrite : std::uint8_t { InPlace, NotStageable, DeclaredWrite, Misaligned, ReadOnlyMemory, BelowMinimum, SwitchedOff, Count };
inline constexpr std::size_t ImpliedWriteCount = static_cast<std::size_t>(ImpliedWrite::Count);

struct ImpliedWriteUses {
    std::uint64_t elements = 0;
    std::uint64_t bytes = 0;
};

struct ImpliedWriteCounters {
    std::array<ImpliedWriteUses, ImpliedWriteCount> implied{};
    ImpliedWriteUses declaredStaged;
    std::uint64_t verified = 0;
};
ImpliedWriteCounters ImpliedWriteTotals();

class GuestBufferMemory {
public:
    explicit GuestBufferMemory(const Context& context);
    ~GuestBufferMemory();
    void AcquireRegistered();
    std::optional<SplitFallback> AcquireRegisteredUnordered();
    bool UnorderedIntact() const;
    std::optional<SplitFallback> CommitUnordered();
    std::vector<std::uint64_t> SplitSignature() const;
    // APS5_PROFILE_DRAW: the parts of one address-based build ([address] line every 10 s): the
    // registry lease, the imports pass, the mirror preparation and the mirror compare (blocks and
    // copied blocks) are timed by AcquireRegistered on the calling thread; the caller adds the
    // snapshot compares it made after it (ShaderResources::prepareAddressBindings).
    static void CountAddressBuild(double snapshotsUs);
    // A guest range bound through a descriptor. Both read live guest memory at upload and bind the
    // same way (a storage buffer); AddWritable also notes the range in Writes(), so it gets the
    // write-back's reference copy, a write-back, the recorder's pending-write note and the
    // direct-write marks. AddReadable is for an element the shader is proved never to store to
    // (DescriptorBinding::bufferWritten): the CPU never has to wait for it. `atomic` marks an
    // element the shader updates atomically (DescriptorBinding::bufferAtomic), staged in device
    // memory whatever its size (see AllowDeviceStaging).
    void AddWritable(std::uint64_t address, std::size_t bytes, bool atomic = false, bool swept = false, bool implied = false);
    void AddReadable(std::uint64_t address, std::size_t bytes);
    // Device-local staging of written and atomic elements inside host imports (see
    // GuestBufferMemory.cpp): allowed only for a build whose every use records its work and then
    // calls RecordCopyBacks (a dispatch or a recorded draw), since a staged region's results reach
    // guest memory by that copy alone. Call before Upload.
    void AllowDeviceStaging() { stagingAllowed = true; }
    void AllowPassStaging() { passStaging = true; }
    void PrepareAhead();
    bool AheadPagesCurrent() const;
    void DisallowAddressStaging() { addressStaging = false; }
    void AllowAdjustedRegions() { adjustedRegions = true; }
    bool HoldsMirror(const std::shared_ptr<ImageMirror>& mirror) const;
    bool EvictMirror(const std::shared_ptr<ImageMirror>& mirror);
    bool WasEvicted(std::uint64_t address) const;
    void RecordEvicted(std::uint64_t address);
    void AllowAddressStores() { addressStores = true; }
    void NoteAddressStores(std::vector<std::pair<std::uint64_t, std::uint64_t>> pages);
    struct StoreSpan {
        std::uint64_t begin = 0;
        std::uint64_t end = 0;
        VkDeviceAddress device = 0;
        bool resident = false;
    };
    struct StorePage {
        std::uint64_t address = 0;
        std::vector<std::byte> data;
        std::array<std::uint32_t, ShaderRecompiler::BdaAbi::StoreMaskWords> mask{};
    };
    std::vector<StoreSpan> AddressStoreSpans() const;
    void NoteStorePages(std::vector<StorePage> pages);
    // Records the copy-in of every staged region anew for another use of this upload (a resource
    // cache hit, from ShaderResources::Revalidate, under GuestMemory::GpuMutex, once the imports
    // were confirmed unchanged): the previous use's copy-back left the shadow behind, and the next
    // RecordCopyBacks copies it back again. Nothing to do without staged regions.
    void RecordStagingCopies(Recorder& recorder);
    bool StagingDecisionsCurrent() const;
    void AddSnapshot(const GuestMemorySnapshot& snapshot);
    // Upload is the two stages below back to back. UploadPrepare needs no device lock: it merges the
    // regions, binds the image mirrors and host imports that already serve them (an import pointer is
    // re-checked against the registry epoch later) and copies read-only regions. UploadFinish runs
    // under GuestMemory::GpuMutex: it reconciles and makes imports (retiring one hands its buffer to
    // the recorder), refreshes writable mirrors and flushes pending results (both may wait for
    // recorded work) and copies the regions a descriptor may write, so the window between that copy
    // and the recorder's pending-write note stays closed.
    void Upload(bool addressable);
    void UploadPrepare(bool addressable);
    void UploadFinish(bool addressable, std::optional<std::pair<std::uint64_t, std::size_t>> htileClear = std::nullopt);
    enum class UploadStage : std::uint8_t { PrepareMerge, PrepareMirrors, PrepareImports, PrepareCopies, FinishFlushes, FinishImports, FinishMirrorRefresh, FinishCopies, FinishLoopOther, FinishGpuCopies, FinishPublish, Count };
    const std::array<std::uint64_t, static_cast<std::size_t>(UploadStage::Count)>& UploadStageMicroseconds() const { return uploadStageUs; }
    VkDescriptorBufferInfo Descriptor(std::uint64_t address, std::size_t bytes, std::uint32_t& adjustment) const;
    static std::uint64_t ViewBytes(std::uint64_t bytes, std::uint32_t adjustment);
    std::vector<ShaderRecompiler::BdaAbi::Range> AddressRanges() const;
    // The BDA table of the cached address space when it serves this upload alone (an address-based
    // build with no region outside it): its ranges, immutable while the space lives, and the
    // space's serial, by which BdaResources reuses the table buffer built for it without a
    // compare. Nothing when a region of this build is not in the space (AddressRanges then merges).
    struct CachedTable {
        std::uint64_t serial;
        const std::vector<ShaderRecompiler::BdaAbi::Range>* ranges;
        std::shared_ptr<const std::vector<ShaderRecompiler::BdaAbi::Range>> shared;
    };
    std::optional<CachedTable> CachedAddressTable() const;
    static std::optional<std::pair<std::uint64_t, std::shared_ptr<const std::vector<ShaderRecompiler::BdaAbi::Range>>>> TrySnapshotAddressSpace() noexcept;
    // The registered memory an address-based build maps, shared by consecutive builds (see
    // GuestBufferMemory.cpp): its lease and the sorted, immutable regions of the ranges served in
    // place by imports and mirrors. Opaque outside GuestBufferMemory.cpp.
    struct AddressSpace;
    void WriteBack();
    bool WritesOverlap(std::uint64_t address, std::size_t bytes) const;
    bool CopiedWritesOverlap(std::uint64_t address, std::size_t bytes) const;
    struct WrittenCopy {
        std::shared_ptr<Buffer> buffer;
        VkDeviceSize offset;
    };
    std::optional<WrittenCopy> CopiedWriteSource(std::uint64_t address, std::size_t bytes) const;
    // Guest ranges the shader may write through descriptors, as [begin, end).
    const std::vector<std::pair<std::uint64_t, std::uint64_t>>& Writes() const { return writes; }
    // Whether any written range lives in a copied buffer, so a write-back must run once the GPU is done.
    bool HasCopiedWrites() const;
    // Reports writes into host-imported memory (made by the GPU in place, or copied back into it by
    // RecordCopyBacks) to the write tracking now.
    void MarkDirectWrites() const;
    // Records, into the recorder's open batch, the copy of every written sub-range of a region the
    // GPU copied out of a host import (see Region::gpuCopy) back into the import: what the shader
    // wrote lands in guest memory by the GPU, ordered after the recorded work, so the region needs
    // no CPU write-back (HasCopiedWrites no longer counts it) and the caller notes the ranges as
    // pending writes and marks them as MarkDirectWrites does. Called right after the work using the
    // regions was recorded (ShaderResources::MarkGpuWrites), under GuestMemory::GpuMutex. A use that
    // never calls it (a synchronous draw) stores the staging bytes from the CPU in WriteBack.
    void RecordCopyBacks(Recorder& recorder);
    void DeferCopyBacks(Recorder& recorder);
    void NotePassShadows(const Recorder& recorder);
    struct PassStagingCounts {
        std::uint64_t joined = 0;
        std::uint64_t deferred = 0;
        std::uint64_t landed = 0;
        std::uint64_t shared = 0;
    };
    static PassStagingCounts PassStagingTotals();
    bool HasGpuCopies() const {
        for (const auto& region : regions) if (region.gpuCopy) return true;
        return false;
    }
    void RunAccesses(std::vector<std::array<std::uint64_t, 3>>& out) const;
    void ProfileBacking(std::uint64_t program) const;
    bool HasHostGpuCopies() const {
        for (const auto& region : regions) if (region.gpuCopy && !region.deviceLocal) return true;
        return false;
    }
    bool HasStagedCopies() const {
        for (const auto& region : regions) if (region.gpuCopy && region.deviceLocal) return true;
        return false;
    }
    struct InputSnapshot {
        std::uint64_t begin = 0;
        std::uint64_t bytes = 0;
        bool copied = false;
        std::vector<std::byte> recorded;
        std::shared_ptr<Buffer> gpu;
    };
    void RecordInputSnapshots(const Context& context, VkCommandBuffer commands, std::vector<InputSnapshot>& out, std::uint64_t maxBytes) const;
    void MarkStagedWrites() const;
    void NoteCarriedShadows(const Recorder& recorder) const;
    void NoteDeferredCaptures(const Recorder& recorder);
    static void DropCarriedShadowsOver(std::span<const std::pair<std::uint64_t, std::uint64_t>> ranges);
    static std::uint64_t CarriedShadowReadDrops();
    static std::uint64_t CarriedShadowCopies();
    static void NoteGpuStore(std::uint64_t begin, std::uint64_t end, bool reach = false);
    static void NoteGpuReach(std::span<const std::pair<std::uint64_t, std::uint64_t>> ranges);
    static void NoteHostWrite(std::uintptr_t address, std::size_t bytes);
    static void ObserveCpuAccess(std::uint64_t address, std::size_t bytes);
    static void ObserveGpuReads(std::span<const std::pair<std::uint64_t, std::uint64_t>> ranges, std::uint8_t kind);
    static void FlushLazyCopyBacks(std::uint64_t address, std::size_t bytes, bool cpu, const char* site = nullptr);
    static std::size_t LazyCopyBacksHeld();
    struct LazyCopyBackCounts {
        std::uint64_t deferred = 0;
        std::uint64_t refused = 0;
        std::uint64_t flushedCpu = 0;
        std::uint64_t flushedGpu = 0;
        std::uint64_t flushedRefresh = 0;
        std::uint64_t flushedPeer = 0;
        std::uint64_t flushedBudget = 0;
        std::uint64_t released = 0;
        std::uint64_t bypassed = 0;
    };
    static LazyCopyBackCounts LazyCopyBackTotals();
    static bool UnsafeNoCopyBackSkipsWait(std::uint64_t address, std::size_t bytes);
    std::vector<std::pair<std::uint64_t, std::uint64_t>> PersistentShadowRanges() const;
    using ReachToken = std::shared_ptr<std::atomic<bool>>;
    static ReachToken NarrowReachToken();
    class NarrowReachScope {
    public:
        explicit NarrowReachScope(const ReachToken& token);
        ~NarrowReachScope();
        NarrowReachScope(const NarrowReachScope&) = delete;
        NarrowReachScope& operator=(const NarrowReachScope&) = delete;

    private:
        const ReachToken* previous;
    };
    struct EpochUploadCounts {
        std::uint64_t shared = 0;
        std::uint64_t sharedBytes = 0;
        std::uint64_t copied = 0;
        std::uint64_t copiedBytes = 0;
        std::uint64_t absent = 0;
        std::uint64_t epochPassed = 0;
        std::uint64_t stored = 0;
        std::uint64_t remapped = 0;
        std::uint64_t dropped = 0;
        std::uint64_t evicted = 0;
        std::uint64_t unpublished = 0;
        std::uint64_t verified = 0;
        std::uint64_t mismatched = 0;
        std::uint64_t hostDropped = 0;
        std::uint64_t servedFirst = 0;
        std::uint64_t refusedFirst = 0;
        std::uint64_t firstBuilds = 0;
        std::uint64_t firstUs = 0;
    };
    static EpochUploadCounts EpochUploadTotals();
    static void CheckPageCoherenceAtSubmit(Recorder& recorder, VkCommandBuffer commands);
    bool HasCoherentReads() const { return !coherentReads.empty(); }
    // Whether registered allocations are pinned until write-back (address-based shaders): by this
    // build's own lease, or by the cached address space it holds.
    bool HoldsLease() const { return !lease.empty() || space != nullptr || leaseSource != nullptr; }
    std::string DescribeRegions() const;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> RegionSpans() const;
    bool HasSpace() const { return space != nullptr; }
    bool SpaceOnly() const;
    enum class SpaceOutside : std::uint8_t { None, NoSpace, Lease, LeaseSource, SparseMirrors, CopiedRanges, Writes, SnapshotCopies, LiveCopies, Staged, Mirrors, InPlace, Count };
    SpaceOutside OutsideSpace() const;
    std::shared_ptr<const void> ReleaseSpace();
    bool RetakeSpace();
    static std::array<std::uint64_t, 5> RetakeRefusals();
    static std::array<std::uint64_t, 9> RetakeRefusalsByMiss();
    bool SpaceHeld() const;
    void HoldSpaceThrough(std::uint64_t recorder, std::uint64_t serial);
    bool ReleaseCompletedSpace(std::uint64_t recorder, std::uint64_t completedThrough);
    static void ReleaseRetainedSpaces(std::uint64_t recorder, std::uint64_t completedThrough);
    SnapshotService SnapshotsServedInPlace(std::span<const GuestMemorySnapshot> snapshots) const;    std::size_t CopiedBytes() const {
        std::size_t bytes = 0;
        for (const auto& region : regions) if (region.buffer != nullptr) bytes += static_cast<std::size_t>((region.bufferEnd != 0 ? region.bufferEnd : region.end) - region.begin);
        return bytes;
    }
    // Every uploaded region as [begin, end) when all of them are served by host imports, in place or
    // through a device-local staging copy of the import (nothing was copied through the CPU, so the
    // upload can serve a later identical build), else nothing.
    std::optional<std::vector<std::pair<std::uint64_t, std::uint64_t>>> DirectRegions(bool own = false) const;
    struct CutRegion {
        std::uint64_t begin;
        std::uint64_t end;
        std::uint64_t committedEnd;
    };
    std::vector<CutRegion> CutRegions() const;
    // Every region the recorded work reads in place through a host import, as [begin, end): the
    // regions bound in place (`direct`), an address-based build's leased heaps included. A region
    // the GPU copies out of an import (gpuCopy) notes its read itself when the copy is recorded.
    // For the recorder's read tracking (ShaderResources::MarkGpuWrites); nothing once committed.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> InPlaceReads() const;
    void InPlaceReads(std::vector<std::pair<std::uint64_t, std::uint64_t>>& out) const;
    struct SplitReads {
        std::shared_ptr<const std::vector<std::pair<std::uint64_t, std::uint64_t>>> space;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> own;
    };
    std::optional<SplitReads> SplitInPlaceReads() const;
    bool InPlaceReadsOverlap(std::uint64_t address, std::size_t bytes) const;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> DeviceReads() const;
    const std::vector<std::pair<std::uint64_t, std::uint64_t>>& DescriptorReads() const { return reads; }
    void DeviceReads(std::vector<std::pair<std::uint64_t, std::uint64_t>>& out) const;
    void AddressStores(std::vector<std::pair<std::uint64_t, std::uint64_t>>& out) const;
    std::optional<SplitReads> SplitAddressStores() const;
    bool NarrowAddressStores(std::span<const std::uint64_t> bases, std::string* outside = nullptr);
    bool AddressStoresNarrowed() const { return storeWindow.has_value(); }
    std::vector<std::pair<std::uint64_t, std::uint64_t>> FenceRangesFor(std::vector<std::pair<std::uint64_t, std::uint64_t>> htiles) const;
    void FenceStores(std::vector<std::pair<std::uint64_t, std::uint64_t>> fence);
    const std::vector<std::pair<std::uint64_t, std::uint64_t>>& FencedStores() const { return storeFence; }
    void SplitByStoreWindow(std::span<const std::pair<std::uint64_t, std::uint64_t>> ranges, std::vector<std::pair<std::uint64_t, std::uint64_t>>& inside, std::vector<std::pair<std::uint64_t, std::uint64_t>>& outside) const;

private:
    struct Region {
        std::uint64_t begin;
        std::uint64_t end;
        bool writable;
        std::vector<std::byte> snapshot;
        // Shared so a recorded GPU copy into it (see gpuCopy) can keep it in the batch itself, before
        // the caller keeps the whole resources: a throw between the two would otherwise return it to
        // the pool under an unsubmitted copy command.
        std::shared_ptr<Buffer> buffer;
        // Guest bytes as uploaded; write-back only stores bytes the GPU changed.
        std::vector<std::byte> uploaded {};
        // Registered allocation that is imported: its bytes are read from live guest memory, not a snapshot.
        bool hostBacked = false;
        // Set when the region is served by an imported allocation; nothing is copied or written back.
        const HostImport* direct = nullptr;
        // Set when the region covers uncommitted pages: only the `backed` parts (possibly none) are guest
        // memory; the rest reads as zeros and is never stored.
        bool sparse = false;
        bool sparseHeap = false;
        bool runCut = false;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> backed {};
        std::uint64_t lastView = 0;
        std::uint64_t bufferEnd = 0;
        // Set when the region is served by an image mirror: nothing is copied; writable mirrors are
        // written back by comparing with the mirror's shadow. Kept alive here for recorded work.
        std::shared_ptr<ImageMirror> mirror {};
        // The mirror is a descriptor sub-range one found by UploadPrepare (not a lease mirror), which
        // UploadFinish confirms still has its Range before the region binds it.
        bool subrangeMirror = false;
        // Set by UploadPrepare when UploadFinish still has device-lock work for the region: a copy a
        // descriptor writes, a writable mirror's refresh, an import to reconcile or make, or the
        // pending-results flush of an import it took.
        bool pending = false;
        // The region lies inside a host import but is misaligned for binding in place: `buffer` is
        // filled by a vkCmdCopyBuffer from the import recorded into the batch (no CPU read, so no
        // flush-hook wait), from `copySource` (the import's VkBuffer, alive until the batch
        // completed, with the guest address of its first byte). `copiedBack` once RecordCopyBacks
        // recorded the written sub-ranges' copies back into the import.
        bool gpuCopy = false;
        VkBuffer copySource = VK_NULL_HANDLE;
        std::uint64_t copySourceBase = 0;
        VkDeviceAddress copySourceAddress = 0;
        bool copiedBack = false;
        std::shared_ptr<Buffer> shadowCopy;
        std::weak_ptr<Buffer> releasedShadowCopy;
        std::shared_ptr<Buffer> residentSnapshot;
        std::shared_ptr<Buffer> pairedSnapshot;
        bool shadowFromResident = false;
        // An element the shader updates atomically lies inside (AddWritable's `atomic`).
        bool atomic = false;
        bool swept = false;
        // The gpuCopy buffer is a device-local staging shadow (see stagingEligible): no host
        // mapping, so nothing is ever stored from it by the CPU, and the region is taken even when
        // the import could bind it in place.
        bool deviceLocal = false;
        // The device refused the shadow (memory or allocations exhausted): the region takes the
        // path it would take without staging, in both upload stages.
        bool unstaged = false;
        bool overlay = false;
        bool implied = false;
        ImpliedWrite impliedWrite = ImpliedWrite::Count;
        std::uint32_t elements = 1;
        bool adaptiveInPlace = false;
        bool sharedShadow = false;
        bool epochHeld = false;
        std::shared_ptr<void> passShadow;
        bool persistentVram = false;
        std::uint64_t persistentFrom = 0;
        std::uint64_t persistentAliasStamp = 0;
    };

    // How [begin, end) lies against the space's base regions.
    enum class BaseOverlap { None, Inside, Partial };
    BaseOverlap baseOverlap(std::uint64_t begin, std::uint64_t end, const Region** owner) const;
    std::shared_ptr<const AddressSpace> takeCachedSpace(std::uint64_t generation, std::uint64_t expectedSerial, std::optional<SplitFallback>& refused);
    struct AddressBuild;
    void buildLeasedRanges(AddressBuild& build);
    void mergeAdjacentRegions();
    std::shared_ptr<const AddressSpace> patchIncrementally(const std::shared_ptr<const AddressSpace>& from, AddressBuild& build);
    enum class SpaceMiss : std::uint8_t { None, First, Device, Generation, Epoch, Growth, WaiterDrop, HeapImport, Sparse };
    SpaceMiss spaceMiss = SpaceMiss::None;
    // Copies the space's base regions into this build's own regions (today's per-build form) and
    // drops the space: for a region that partially overlaps a base region, and for a build whose
    // imports changed under the space (`resolve`: the direct regions are re-resolved by UploadFinish).
    void dissolveSpace(bool resolve);
    void completeSpaceWrites() const;
    // The region containing `address`: this build's own regions (sorted after UploadPrepare) or
    // the space's base regions, or null.
    const Region* owner(std::uint64_t address, std::uint64_t end) const;
    // Builds this build's regions from a lease as the per-build path always did: `base` gets the
    // ranges served in place (imports, mirrors), `copied` the ones copied per build.
    struct CopiedRange {
        std::uint64_t begin;
        std::uint64_t end;
        bool writable;
    };
    void addCopiedRange(const CopiedRange& range);
    static std::uint64_t copiedEnd(const Region& region);
    bool epochShareable(const Region& region) const;
    void findEpochHeld(bool addressable);
    void serveEpochHeld(bool addressable);
    // The BDA table entry of an uploaded region.
    static ShaderRecompiler::BdaAbi::Range addressRange(const Region& region);
    static std::uint64_t servedEnd(const Region& region);
    static std::uint64_t inPlaceEnd(const Region& region);
    static bool addressWritable(const Region& region);
    void validate(std::uint64_t address, std::size_t bytes) const;
    // The region of a descriptor-bound range (AddWritable/AddReadable), committed pages only. A
    // range inside a base region of the space adds nothing: the region serves it, as today's merge
    // of the two did.
    void addDescriptorRegion(std::uint64_t address, std::size_t bytes, bool atomic, bool swept, bool readOnly, bool implied = false);
    static bool servesView(const Region& region, std::uint64_t view);
    static bool sparseHeapCandidate(const Region& region);
    bool bindSparseMirror(Region& region, const GuestAllocations::Lease& lease);
    // Gives a region a buffer of its own with its bytes (guest memory for host-backed and writable
    // ranges, plus the write-back's reference copy for a range a descriptor writes; else its snapshot).
    void copyRegion(Region& region, bool addressable);
    // Whether a region inside a host import that cannot be bound in place is copied by the GPU
    // instead of the CPU (see Region::gpuCopy): live guest bytes, not sparse, at most the size
    // APS5_GPU_COPY_MAX_KIB allows, and APS5_CPU_COPIES unset.
    bool gpuCopyEligible(const Region& region) const;
    bool copyBehindGpuWork(const Region& region, bool locked) const;
    // Whether a region inside a host import is staged in device memory instead of bound in place
    // (see GuestBufferMemory.cpp): staging allowed, not address-based unless an overlay region, a
    // written element inside, and an atomic element or a size within the written-shadow window.
    // Independent of the import, so UploadPrepare and UploadFinish decide alike.
    bool stagingEligible(const Region& region, bool addressable) const;
    bool stagingWanted(const Region& region, bool addressable) const;
    bool defaultStagingWanted(const Region& region) const;
    bool adaptiveInPlace(const Region& region, bool use) const;
    bool overlayCandidate(const Region& inside, bool readOnly) const;
    void resolveOverlays();
    struct ImpliedElement {
        std::uint64_t begin;
        std::uint64_t end;
        std::uint32_t elements;
        ImpliedWrite outcome;
    };
    static ImpliedWrite impliedWrite(const Region& inside, const Region& cluster, bool declared, bool misaligned);
    void countImpliedInPlace() const;
    void verifyImpliedInPlace() const;
    bool bindableInPlace(std::uint64_t offset, bool addressable) const;
    // Records the import-to-buffer copies of the given gpuCopy regions into the open batch, with
    // the barriers that order them after earlier recorded writes and before the shaders reading them.
    void recordGpuCopies(std::span<Region* const> copies, bool addressable, bool fresh = false);
    struct CoherentRead {
        std::uint64_t begin = 0;
        std::uint64_t end = 0;
        std::uint64_t importDelta = 0;
        VkDeviceAddress mirror = 0;
        VkBuffer source = VK_NULL_HANDLE;
        VkDeviceSize sourceOffset = 0;
        std::shared_ptr<void> pages;
        std::shared_ptr<Buffer> buffer;
    };
    std::vector<CoherentRead> coherentReads;
    void prepareCoherentReads();
    void refreshCoherentReads(Recorder& recorder, bool reuse);
    bool coherentReadsCurrent() const;
    std::vector<ShaderRecompiler::BdaAbi::Range> inPlaceAddressRanges() const;
    void reachRanges(std::vector<std::pair<std::uint64_t, std::uint64_t>>& out) const;
    void writableReach(std::vector<std::pair<std::uint64_t, std::uint64_t>>& out) const;
    std::vector<ShaderRecompiler::BdaAbi::Range> narrowStores(std::vector<ShaderRecompiler::BdaAbi::Range> ranges) const;
    std::vector<ShaderRecompiler::BdaAbi::Range> deviceHeaps(std::vector<ShaderRecompiler::BdaAbi::Range> ranges) const;
    std::optional<std::vector<std::pair<std::uint64_t, std::uint64_t>>> storeWindow;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> storeBlocked;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> storeFence;
    void addAddressStoreSpans();
    bool joinPassShadows(Recorder& recorder, std::span<Region* const> copies);
    std::shared_ptr<Buffer> regionShadow(Region& region, bool addressable) const;
    void takeHeapReferences();
    void recordHeapReferences();
    std::span<const std::byte> heapReference(std::uint64_t begin);
    void releaseHeapReferences() noexcept;
    void publishIntoMirrors();
    std::vector<MirrorPublishEntry> mirrorPublishes;
    Context context;
    bool stagingAllowed = false;
    bool passStaging = false;
    bool addressStaging = true;
    bool adjustedRegions = false;
    bool addressStores = false;
    struct DeferredCapture {
        std::uint64_t begin;
        std::uint64_t end;
        std::uint64_t serial;
        std::uint64_t generation;
        std::uint64_t note;
        std::uint64_t recorder;
        std::uint64_t aliasStamp = 0;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> pending;
    };
    mutable std::vector<DeferredCapture> deferredCaptures;
    std::size_t declaredWrites = 0;
    std::optional<std::vector<std::pair<std::uint64_t, std::uint64_t>>> storedPages;
    std::vector<StorePage> storePageEntries;
    GuestAllocations::Lease lease;
    // The cached address space this build maps through (its lease pins the ranges); `regions` then
    // holds only the regions outside it (V#s, snapshots, ranges copied per build).
    std::shared_ptr<const AddressSpace> space;
    std::shared_ptr<const AddressSpace> leaseSource;
    std::weak_ptr<const AddressSpace> releasedSpace;
    std::uint64_t spaceHeldThrough = 0;
    std::uint64_t spaceHeldBy = 0;
    std::unique_ptr<RetainedAddressSpace> retention;
    void ensureRetention();
    mutable std::uint64_t tableSerial = 0;
    mutable std::shared_ptr<const std::vector<ShaderRecompiler::BdaAbi::Range>> tableRanges;
    // Import registry epoch when `direct` pointers were taken at acquire time; they are reused while
    // no import was destroyed since.
    std::uint64_t importsEpoch = 0;
    std::uint64_t importFloor = 0;
    bool unordered = false;
    std::uint64_t unorderedSerial = 0;
    struct AheadPages {
        std::uint64_t begin;
        std::uint64_t end;
        bool whole;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    };
    GuestMemory::Commitment describePages(std::uint64_t begin, std::size_t bytes);
    bool ahead = false;
    std::uint64_t aheadSerial = 0;
    std::vector<AheadPages> aheadPages;
    std::vector<Region> regions;
    // Whether `regions` is in ascending address order (true right after AcquireRegistered, whose
    // regions follow the registry's order), so AddSnapshot can search instead of scanning.
    bool regionsSorted = false;
    bool regionsOverlap = false;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> writes;
    std::array<std::uint64_t, static_cast<std::size_t>(UploadStage::Count)> uploadStageUs{};
    std::vector<std::pair<std::uint64_t, std::uint64_t>> reads;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> readsOverBase;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> servedInsideBase;
    std::vector<ImpliedElement> impliedElements;
    std::vector<std::pair<std::uint64_t, std::vector<std::byte>>> heapReferences;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> pendingReferenceCopies;
    std::vector<std::pair<std::uint64_t, std::shared_ptr<Buffer>>> heapReferenceCopies;
    std::vector<std::pair<std::uint64_t, std::shared_ptr<Buffer>>> heapReadbacks;
    std::vector<std::uint64_t> evictedRanges;
    // UploadPrepare ran (regions are frozen); `uploaded` once UploadFinish ran.
    bool prepared = false;
    bool uploaded = false;
    bool committed = false;
    mutable std::uint64_t directWritesGeneration = 0;
};

}

#endif
