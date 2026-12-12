#include "prx/libSceAgcDriver/Graphics/include/MemoryAccounting.hpp"
#include "prx/libSceAgcDriver/Execution/include/ProfileOutput.hpp"
#include "prx/libSceAgcDriver/Execution/include/LabProfile.hpp"
#include "prx/libkernel/include/Api.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestBufferMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ChunkedList.hpp"
#include "prx/libSceAgcDriver/Graphics/include/MapImportGate.hpp"
#include "prx/libSceAgcDriver/Graphics/include/AdaptiveStaging.hpp"
#include "prx/libSceAgcDriver/Graphics/include/DepthSurface.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Draw.hpp"
#include "prx/libSceAgcDriver/Execution/include/Mutex.hpp"
#include "ThreadOwned.hpp"
#include "prx/libSceAgcDriver/Graphics/include/SnapshotCopies.hpp"
#include "prx/libSceAgcDriver/Graphics/include/SpanIndex.hpp"
#include "prx/libSceAgcDriver/Graphics/include/BdaResources.hpp"
#include "prx/libSceAgcDriver/Graphics/include/DepthSurface.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Texture.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/RuntimeSwitches.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ResidentMirror.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ReferenceStorage.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ShaderResources.hpp"
#include "prx/libSceAgcDriver/Graphics/include/UnitShadow.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/CaptureTrace.hpp"
#include "prx/libc/include/CpuTopology.hpp"
#include "prx/libc/include/HostThread.hpp"
#include "prx/libc/include/GuestArena.hpp"
#include "prx/libc/include/GuestWriteWatch.hpp"
#include "prx/libc/include/HostThreadLocal.hpp"
#include "prx/libc/include/general/AtomicSharedPtr.hpp"
#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#ifdef __APPLE__
struct udmabuf_create {
    std::uint32_t memfd;
    std::uint32_t flags;
    std::uint64_t offset;
    std::uint64_t size;
};
struct udmabuf_create_item {
    std::uint32_t memfd;
    std::uint32_t pad;
    std::uint64_t offset;
    std::uint64_t size;
};
struct udmabuf_create_list {
    std::uint32_t flags;
    std::uint32_t count;
    udmabuf_create_item list[];
};
constexpr std::uint32_t UDMABUF_FLAGS_CLOEXEC = 0x01;
constexpr unsigned long UDMABUF_CREATE = 0;
constexpr unsigned long UDMABUF_CREATE_LIST = 0;
#include <mach/mach.h>
#include <mach/mach_vm.h>
#else
#include <linux/fs.h>
#include <linux/udmabuf.h>
#endif
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <array>
#include <vector>
#include <span>
#include <atomic>
#include <tuple>
#include <utility>
#include <functional>
#include <bit>
#include <condition_variable>
#include <deque>
#include <iterator>
#include <list>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <unordered_set>
#include <thread>
#include <stop_token>
#include <cerrno>
#include <cstdarg>
#include <cstdlib>
#include <cstdio>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

namespace AgcDriver::Graphics {

// Image mirrors. The main guest image (the PE at 0x7ff6b...) is MEM_IMAGE memory, which
// VK_EXT_external_memory_host refuses, and address-based shaders map every registered range, so each
// of their builds copied the whole image (~55 MiB: ~40 MiB of read-only sections snapshotted and copied
// again, ~15 MiB of writable ones copied twice). Instead one host-cached device buffer per registered
// image range persists here. Read-only ranges are filled once: their pages change only through an
// mprotect, which replaces the registered Range object, and a mirror whose Range is gone is rebuilt.
// Writable ranges keep a shadow of the guest bytes and copy the 64 KiB blocks that differ on each use.
// A mirror never holds the Range shared_ptr: a pinned range makes the guest's mprotect spin and fail.
struct ImageMirror {
    std::uint64_t base = 0;
    std::uint64_t bytes = 0;
    bool writable = false;
    bool heap = false;
    bool joinedHeap = false;
    bool sparse = false;
    std::uint64_t reserved = 0;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> committed;
    std::vector<std::uint64_t> generations;
    std::weak_ptr<const GuestAllocations::Range> range;
    std::shared_ptr<Buffer> buffer;
    std::shared_ptr<ResidentBuffer> resident;
    std::uint64_t accounted = 0;
    bool listed = false;
    // Writable ranges only: the guest bytes the mirror holds, compared on refresh and at write-back.
    std::vector<std::byte> shadow;
    // Identity for the life of this mirror (see ImageMirrorSerial); the top bit keeps mirror serials
    // apart from host import serials.
    std::uint64_t serial = 0;
    std::atomic<std::uint64_t> watchedSerial{0};
    std::uint64_t lastDispatch = 0;
    std::atomic<std::uint64_t> refills{0};
    std::uint64_t refillsTried = 0;
};

// The address space. An address-based build maps every readable registered range; building that
// list per build (the lease's ~1200 shared_ptrs, an import lookup per range, the sort and merge, the
// upload loop, the BDA table) repeated the same result while the registry stood still. One space is
// cached per device and taken by every build made while it is current: a pure function of the
// registry generation read BEFORE its lease was acquired (a mutation bumps the generation before it
// releases the registry, so an unchanged generation means the lease is the one a build would
// acquire now), the import registry's epoch (bumped by every retire, so the `direct` pointers of
// its regions stand) and the device. `base` holds the ranges served in place (imports, mirrors),
// sorted and free of per-build state; the ranges copied per build are `copied`, re-added to each
// build's own regions, as are the V#s and snapshots outside the space. The space's lease pins its
// ranges while any build, batch or the cache holds it; the registry's pin waiter (WaitForLeases)
// drops the cache's reference first, lock-free, so a guest free of a range held only by the cache
// costs no GPU wait. APS5_NO_ADDRESS_SPACE_CACHE=1 restores the per-build path.
struct GuestBufferMemory::AddressSpace {
    mutable std::atomic<std::uint64_t> generation{0};
    std::uint64_t importsEpoch = 0;
    VkDevice device = VK_NULL_HANDLE;
    // Identity for the life of this space (see CachedAddressTable).
    std::uint64_t serial = 0;
    GuestAllocations::Lease lease;
    struct MappedRange {
        std::uint64_t begin;
        std::uint64_t end;
        std::weak_ptr<const GuestAllocations::Range> range;
    };
    std::vector<MappedRange> mapped;
    struct MirroredRegion {
        bool operator()(const Region& region) const { return region.mirror != nullptr; }
    };
    struct UnmarkedRange {
        bool operator()(const std::shared_ptr<const GuestAllocations::Range>&) const { return false; }
    };
    using Regions = ChunkedList<Region, 64, MirroredRegion>;
    using LeasedRanges = ChunkedList<std::shared_ptr<const GuestAllocations::Range>, 128, UnmarkedRange>;
    using AddressTable = std::vector<ShaderRecompiler::BdaAbi::Range>;
    Regions base;
    bool incremental = false;
    std::uint64_t lineage = 0;
    std::uint64_t window = 0;
    LeasedRanges leased;
    mutable GuestAllocations::Lease pin;
    GuestAllocations::Spans omitted;
    std::size_t trims = 0;
    struct HeapRun {
        std::uint64_t begin;
        std::uint64_t bytes;
        std::size_t first;
        std::size_t last;
    };
    bool mirrored = false;
    std::vector<ImageMirror*> mirrors;
    std::vector<std::size_t> writableMirrors;
    std::vector<ImageMirror*> heapMirrors;
    std::vector<HeapRun> heapRuns;
    std::vector<ImageMirror*> sparseMirrors;
    std::unique_ptr<std::atomic<std::uint64_t>[]> verified;
    mutable std::atomic<std::uint64_t> refreshedEpoch{0};
    mutable std::atomic<std::uint64_t> refreshedProof{0};
    std::vector<CopiedRange> copied;
    // The BDA table entries of `base`, in its order.
    std::shared_ptr<const AddressTable> ranges = std::make_shared<const AddressTable>();
    std::shared_ptr<const std::vector<std::pair<std::uint64_t, std::uint64_t>>> directReads;
    mutable AgcDriver::Mutex tableMutex;
    struct Table {
        std::uint64_t serial;
        std::shared_ptr<const std::vector<ShaderRecompiler::BdaAbi::Range>> ranges;
        std::list<const std::vector<std::uint64_t>*>::iterator recent;
    };
    mutable std::map<std::vector<std::uint64_t>, Table> tables;
    mutable std::list<const std::vector<std::uint64_t>*> tableRecency;
    mutable std::once_flag storesOnce;
    mutable std::shared_ptr<const std::vector<std::pair<std::uint64_t, std::uint64_t>>> addressStores;
    mutable AgcDriver::Mutex phantomMutex;
    mutable std::shared_ptr<const AddressSpace> phantom;
};

std::atomic<std::uint64_t> testHeapMirrorBudget{0};

void SetHeapMirrorBudget(std::uint64_t bytes) {
    testHeapMirrorBudget.store(bytes, std::memory_order_release);
}

std::atomic<bool> heapMirrorRetry{std::getenv("APS5_HEAP_MIRROR_RETRY") != nullptr};

void SetHeapMirrorRetry(bool enabled) {
    heapMirrorRetry.store(enabled, std::memory_order_relaxed);
}

std::atomic<bool> spaceGenerationBump{std::getenv("APS5_SPACE_GENERATION_BUMP") != nullptr};

void SetSpaceGenerationBump(bool enabled) {
    spaceGenerationBump.store(enabled, std::memory_order_relaxed);
}

bool SpaceGenerationBump() {
    return spaceGenerationBump.load(std::memory_order_relaxed);
}

std::atomic<bool> spaceTrimLease{std::getenv("APS5_SPACE_TRIM_LEASE") != nullptr};

void SetSpaceTrimLease(bool enabled) {
    spaceTrimLease.store(enabled, std::memory_order_relaxed);
}

bool SpaceTrimLease() {
    return spaceTrimLease.load(std::memory_order_relaxed);
}

std::atomic<bool> patchAddressSpace{std::getenv("APS5_PATCH_ADDRESS_SPACE") != nullptr};

void SetPatchAddressSpace(bool enabled) {
    patchAddressSpace.store(enabled, std::memory_order_relaxed);
}

bool PatchAddressSpace() {
    return patchAddressSpace.load(std::memory_order_relaxed);
}

std::atomic<bool> cheapComputePrepare{[] {
    const char* value = std::getenv("APS5_CHEAP_COMPUTE_PREPARE");
    return value != nullptr && value[0] != '\0' && value[0] != '0';
}()};

void SetCheapComputePrepare(bool enabled) {
    cheapComputePrepare.store(enabled, std::memory_order_relaxed);
}

bool CheapComputePrepare() {
    return cheapComputePrepare.load(std::memory_order_relaxed);
}

std::atomic<std::uint64_t> verifyPatchAddressSpace{[] {
    const char* value = std::getenv("APS5_VERIFY_PATCH_ADDRESS_SPACE");
    return value != nullptr ? std::strtoull(value, nullptr, 10) : 0ull;
}()};

void SetVerifyPatchAddressSpace(std::uint64_t every) {
    verifyPatchAddressSpace.store(every, std::memory_order_relaxed);
}

std::atomic<bool> stableAddressSpace{[] {
    const char* value = std::getenv("APS5_STABLE_ADDRESS_SPACE");
    return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
}()};

void SetStableAddressSpace(bool enabled) {
    stableAddressSpace.store(enabled, std::memory_order_relaxed);
}

bool StableAddressSpace() {
    return stableAddressSpace.load(std::memory_order_relaxed);
}

std::atomic<bool> verifyStableAddressSpace{std::getenv("APS5_VERIFY_STABLE_ADDRESS_SPACE") != nullptr};

void SetVerifyStableAddressSpace(bool enabled) {
    verifyStableAddressSpace.store(enabled, std::memory_order_relaxed);
}

std::atomic<bool> incrementalAddressSpace{[] {
    const char* value = std::getenv("APS5_INCREMENTAL_ADDRESS_SPACE");
    return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
}()};

void SetIncrementalAddressSpace(bool enabled) {
    incrementalAddressSpace.store(enabled, std::memory_order_relaxed);
}

bool IncrementalAddressSpace() {
    return incrementalAddressSpace.load(std::memory_order_relaxed);
}

std::atomic<std::uint64_t> verifyIncrementalAddressSpace{[] {
    const char* value = std::getenv("APS5_VERIFY_INCREMENTAL_ADDRESS_SPACE");
    return value != nullptr ? std::strtoull(value, nullptr, 10) : 0ull;
}()};

void SetVerifyIncrementalAddressSpace(std::uint64_t every) {
    verifyIncrementalAddressSpace.store(every, std::memory_order_relaxed);
}

const char* IncrementalFallbackName(IncrementalFallback reason) {
    switch (reason) {
        case IncrementalFallback::NoSpace: return "no space to patch";
        case IncrementalFallback::Form: return "space built without it";
        case IncrementalFallback::Device: return "device";
        case IncrementalFallback::Window: return "import window";
        case IncrementalFallback::HeapRetry: return "heap mirror retry";
        case IncrementalFallback::Evicted: return "mirror evicted";
        case IncrementalFallback::Reconcile: return "imports not reconciled from the log";
        case IncrementalFallback::LogTruncated: return "change log truncated";
        case IncrementalFallback::SpanLimit: return "too many changes";
        case IncrementalFallback::ImportLog: return "import log truncated";
        case IncrementalFallback::Unsettled: return "unsettled";
        case IncrementalFallback::MirrorPressure: return "heap mirror budget";
        case IncrementalFallback::Count: break;
    }
    return "unknown";
}

std::atomic<bool> importRetireCredit{std::getenv("APS5_IMPORT_RETIRE_CREDIT") != nullptr};

void SetImportRetireCredit(bool enabled) {
    importRetireCredit.store(enabled, std::memory_order_relaxed);
}

namespace {
void clearCarriedShadows(VkDevice device);
void clearPassShadows(VkDevice device);
void clearResidentShadows(VkDevice device);
void clearPersistentVramBuffers(VkDevice device);
void reportCopyBackObservations(bool force);
bool persistentVramObserveEnabled();
bool persistentVramLazyEnabled();

using LazyKey = std::pair<std::uint64_t, std::uint64_t>;

enum class LazyReason : std::uint8_t { Cpu, Gpu, Refresh, Peer, Verify, Budget, Teardown, Count };

void flushLazyWaiting(std::uint64_t begin, std::uint64_t end, LazyReason reason, bool exempting);
bool persistentContested(std::uint64_t begin, std::uint64_t end);
bool lazyHeldOver(std::uint64_t begin, std::uint64_t end);
void noteLazyImportBlocked();
bool persistentVramShadowable(std::uint64_t begin, std::uint64_t end);
void dropLazyCopyBacks(VkDevice device);
void flushLazyIntoRetiring(VkDevice device, const HostImport& import);

thread_local std::span<const LazyKey> lazyExempt;
thread_local const char* lazySite = nullptr;

class LazySiteScope {
public:
    explicit LazySiteScope(const char* site) : previous(lazySite) { lazySite = site; }
    ~LazySiteScope() { lazySite = previous; }
    LazySiteScope(const LazySiteScope&) = delete;
    LazySiteScope& operator=(const LazySiteScope&) = delete;

private:
    const char* previous;
};

class LazyExemptScope {
public:
    explicit LazyExemptScope(std::span<const LazyKey> keys) : previous(lazyExempt) { lazyExempt = keys; }
    ~LazyExemptScope() { lazyExempt = previous; }
    LazyExemptScope(const LazyExemptScope&) = delete;
    LazyExemptScope& operator=(const LazyExemptScope&) = delete;

private:
    std::span<const LazyKey> previous;
};
std::shared_ptr<Buffer> persistentVramBuffer(const Context& context, std::uint64_t begin, std::uint64_t end, VkBufferUsageFlags usage);
bool persistentVramAvailable(const Context& context, std::uint64_t begin, std::uint64_t end);
void clearCoherentPages(VkDevice device);
void reportPersistent();

std::atomic<int> pageCoherenceSetting{-1};

bool pageCoherenceEnabled() {
    auto setting = pageCoherenceSetting.load(std::memory_order_relaxed);
    if (setting >= 0) return setting != 0;
    const char* value = std::getenv("APS5_PAGE_COHERENCE");
    const int read = value != nullptr && value[0] != '\0' && value[0] != '0' ? 1 : 0;
    pageCoherenceSetting.compare_exchange_strong(setting, read, std::memory_order_relaxed);
    return pageCoherenceSetting.load(std::memory_order_relaxed) != 0;
}

struct CoherenceLimitSettings {
    std::atomic<std::uint64_t> budget{0};
    std::atomic<std::uint64_t> fill{0};
    std::atomic<std::uint64_t> admit{0};
};

CoherenceLimitSettings& CoherenceLimitOverrides() {
    static CoherenceLimitSettings overrides;
    return overrides;
}

std::uint64_t pageCoherenceBudget() {
    static const std::uint64_t bytes = [] {
        const char* value = std::getenv("APS5_PAGE_COHERENCE_MIB");
        return (value != nullptr ? std::strtoull(value, nullptr, 10) : 2048ull) << 20u;
    }();
    const auto chosen = CoherenceLimitOverrides().budget.load(std::memory_order_relaxed);
    return chosen != 0 ? chosen : bytes;
}

std::uint64_t pageCoherenceFillCap() {
    static const std::uint64_t bytes = [] {
        const char* value = std::getenv("APS5_PAGE_COHERENCE_FILL_MIB");
        return (value != nullptr ? std::strtoull(value, nullptr, 10) : 256ull) << 20u;
    }();
    const auto chosen = CoherenceLimitOverrides().fill.load(std::memory_order_relaxed);
    return chosen != 0 ? chosen : bytes;
}

std::uint64_t pageCoherenceAdmitBatches() {
    static const std::uint64_t batches = [] {
        const char* value = std::getenv("APS5_PAGE_COHERENCE_ADMIT");
        const auto read = value != nullptr ? std::strtoull(value, nullptr, 10) : 2ull;
        return std::max<std::uint64_t>(read, 1u);
    }();
    const auto chosen = CoherenceLimitOverrides().admit.load(std::memory_order_relaxed);
    return chosen != 0 ? chosen : batches;
}

std::uint64_t pageCoherenceMinBytes() {
    static const std::uint64_t bytes = [] {
        const char* value = std::getenv("APS5_PAGE_COHERENCE_MIN_KIB");
        return (value != nullptr ? std::strtoull(value, nullptr, 10) : 256ull) << 10u;
    }();
    return bytes;
}

std::uint64_t pageCoherenceVerifyEvery() {
    static const std::uint64_t every = [] {
        const char* value = std::getenv("APS5_VERIFY_PAGE_COHERENCE");
        return value != nullptr ? std::strtoull(value, nullptr, 10) : 0ull;
    }();
    return every;
}

bool pageCoherenceFullCheck() {
    static const bool full = [] {
        const char* value = std::getenv("APS5_VERIFY_PAGE_COHERENCE_FULL");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    return full;
}

struct CoherenceStats {
    std::atomic<std::uint64_t> builds{0};
    std::atomic<std::uint64_t> servedBuilds{0};
    std::atomic<std::uint64_t> ranges{0};
    std::atomic<std::uint64_t> fills{0};
    std::atomic<std::uint64_t> fillBytes{0};
    std::atomic<std::uint64_t> refreshes{0};
    std::atomic<std::uint64_t> cpuBlocks{0};
    std::atomic<std::uint64_t> gpuRanges{0};
    std::atomic<std::uint64_t> copiedBytes{0};
    std::atomic<std::uint64_t> keptStores{0};
    std::atomic<std::uint64_t> keptWrites{0};
    std::atomic<std::uint64_t> keptReach{0};
    std::atomic<std::uint64_t> keptUnwatched{0};
    std::atomic<std::uint64_t> keptSmall{0};
    std::atomic<std::uint64_t> keptDeviceLocal{0};
    std::atomic<std::uint64_t> keptMemory{0};
    std::atomic<std::uint64_t> evictions{0};
    std::atomic<std::uint64_t> reused{0};
    std::atomic<std::uint64_t> verified{0};
    std::atomic<std::uint64_t> raced{0};
    std::atomic<std::uint64_t> mismatches{0};
    std::atomic<std::uint64_t> microseconds{0};
    std::atomic<std::uint64_t> admitted{0};
    std::atomic<std::uint64_t> readmitted{0};
    std::atomic<std::uint64_t> declinedReuse{0};
    std::atomic<std::uint64_t> declinedWrites{0};
    std::atomic<std::uint64_t> reuseHits{0};
    std::atomic<std::uint64_t> evictedHits{0};
    std::atomic<std::uint64_t> capHits{0};
    std::atomic<std::uint64_t> capBytes{0};
    std::atomic<std::uint64_t> keptAliased{0};
    std::atomic<std::uint64_t> fullChecks{0};
    std::atomic<std::uint64_t> fullRaced{0};
    std::atomic<std::int64_t> lastReport{0};
};

CoherenceStats& Coherence() {
    static CoherenceStats stats;
    return stats;
}

std::uint64_t mibSetting(const char* name, std::uint64_t defaultMib) {
    const char* value = std::getenv(name);
    return (value != nullptr && value[0] != '\0' ? std::strtoull(value, nullptr, 10) : defaultMib) << 20u;
}

std::uint64_t persistentVramBudget() {
    static const std::uint64_t bytes = mibSetting("APS5_PERSISTENT_VRAM_MIB", 6144);
    return bytes;
}

std::uint64_t persistentVramRangeMax() {
    static const std::uint64_t bytes = mibSetting("APS5_PERSISTENT_VRAM_RANGE_MIB", 512);
    return bytes;
}

std::uint64_t persistentVramRangeMin() {
    static const std::uint64_t bytes = [] {
        const char* value = std::getenv("APS5_PERSISTENT_VRAM_MIN_KIB");
        return (value != nullptr && value[0] != '\0' ? std::strtoull(value, nullptr, 10) : 64ull) << 10u;
    }();
    return bytes;
}

bool persistentVramEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_PERSISTENT_VRAM_BUFFERS");
        const bool on = value != nullptr && value[0] != '\0' && value[0] != '0';
        if (on) std::fprintf(stderr, "[persistent-vram] APS5_PERSISTENT_VRAM_BUFFERS=1: descriptor-bound buffer ranges of %llu KiB to %llu MiB keep a device-local shadow across uses (budget %llu MiB), refreshed from CPU-written 4 KiB pages and GPU write notes, copied back after each written use\n", static_cast<unsigned long long>(persistentVramRangeMin() >> 10u), static_cast<unsigned long long>(persistentVramRangeMax() >> 20u), static_cast<unsigned long long>(persistentVramBudget() >> 20u));
        return on;
    }();
    return enabled;
}

bool persistentVramBlindCopyBacks() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_PERSISTENT_VRAM_BLIND_COPY_BACK");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    return enabled;
}

bool persistentVramObserveEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_PERSISTENT_VRAM_OBSERVE");
        const bool on = persistentVramEnabled() && value != nullptr && value[0] != '\0' && value[0] != '0';
        if (on) std::fprintf(stderr, "[persistent-vram] APS5_PERSISTENT_VRAM_OBSERVE=1: each copied-back persistent range is read-trapped until its next copy-back, and the first CPU or GPU observer of it is counted\n");
        return on;
    }();
    return enabled;
}

bool persistentVramAddressedEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_PERSISTENT_VRAM_ADDRESSED");
        const bool on = persistentVramEnabled() && value != nullptr && value[0] != '\0' && value[0] != '0';
        if (on) std::fprintf(stderr, "[persistent-vram] APS5_PERSISTENT_VRAM_ADDRESSED=1: written descriptor elements of address-based builds (overlays inside a heap) bind the persistent shadow too, and the address table points their range at it\n");
        return on;
    }();
    return enabled;
}

bool unsafeNoCopyBackEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_UNSAFE_NO_COPY_BACK");
        const bool on = persistentVramEnabled() && value != nullptr && value[0] != '\0' && value[0] != '0';
        if (on) std::fprintf(stderr, "[unsafe-no-copy-back] APS5_UNSAFE_NO_COPY_BACK is set: GPU-written persistent VRAM ranges are never copied back to guest memory and pending-write syncs inside them do not wait; results are wrong by design (diagnostic only)\n");
        return on;
    }();
    return enabled;
}

struct UnsafeSkips {
    AgcDriver::Mutex mutex;
    std::map<std::pair<std::uint64_t, std::uint64_t>, bool> ranges;
    std::uint64_t longest = 0;
    std::atomic<std::uint64_t> copyBacks{0};
    std::atomic<std::uint64_t> copyBackBytes{0};
    std::atomic<std::uint64_t> waits{0};
    std::atomic<std::int64_t> reportedMs{0};
};

UnsafeSkips& Unsafe() {
    static UnsafeSkips skips;
    return skips;
}

void reportUnsafeSkips() {
    auto& skips = Unsafe();
    const auto nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    auto last = skips.reportedMs.load(std::memory_order_relaxed);
    if (last == 0) {
        skips.reportedMs.compare_exchange_strong(last, nowMs);
        return;
    }
    if (nowMs - last < 10000 || !skips.reportedMs.compare_exchange_strong(last, nowMs)) return;
    std::size_t ranges = 0;
    {
        std::lock_guard lock(skips.mutex);
        ranges = skips.ranges.size();
    }
    AgcDriver::ProfilePrint_nid_no_patch("[unsafe-no-copy-back] (10 s) copy-backs skipped %llu (%.1f MiB), pending-write syncs skipped %llu; %zu ranges never copied back\n", static_cast<unsigned long long>(skips.copyBacks.exchange(0, std::memory_order_relaxed)), static_cast<double>(skips.copyBackBytes.exchange(0, std::memory_order_relaxed)) / 1048576.0, static_cast<unsigned long long>(skips.waits.exchange(0, std::memory_order_relaxed)), ranges);
}

void noteUnsafeSkippedCopyBack(std::uint64_t begin, std::uint64_t end, std::uint64_t bytes) {
    auto& skips = Unsafe();
    {
        std::lock_guard lock(skips.mutex);
        skips.ranges.try_emplace({begin, end}, true);
        skips.longest = std::max(skips.longest, end - begin);
    }
    skips.copyBacks.fetch_add(1, std::memory_order_relaxed);
    skips.copyBackBytes.fetch_add(bytes, std::memory_order_relaxed);
    reportUnsafeSkips();
}

std::uint64_t persistentVramLazyBudget() {
    static const std::uint64_t bytes = mibSetting("APS5_PERSISTENT_VRAM_LAZY_MIB", 2048);
    return bytes;
}

bool persistentVramLazyEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_PERSISTENT_VRAM_LAZY");
        const bool asked = value != nullptr && value[0] != '\0' && value[0] != '0';
        if (asked && !persistentVramEnabled()) throw std::runtime_error("APS5_PERSISTENT_VRAM_LAZY=1 requires APS5_PERSISTENT_VRAM_BUFFERS=1");
        if (asked && persistentVramObserveEnabled()) throw std::runtime_error("APS5_PERSISTENT_VRAM_LAZY=1 and APS5_PERSISTENT_VRAM_OBSERVE=1 cannot be combined");
        if (asked && unsafeNoCopyBackEnabled()) throw std::runtime_error("APS5_PERSISTENT_VRAM_LAZY=1 and APS5_UNSAFE_NO_COPY_BACK=1 cannot be combined");
        const bool on = asked;
        if (on) std::fprintf(stderr, "[persistent-vram] APS5_PERSISTENT_VRAM_LAZY=1: a persistent shadow's written ranges stay in VRAM, read-trapped in guest memory, until a CPU access, a GPU use of the memory through its import, or the lazy budget (%llu MiB) copies them back\n", static_cast<unsigned long long>(persistentVramLazyBudget() >> 20u));
        return on;
    }();
    return enabled;
}

bool stagingDirtyPagesEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_STAGING_DIRTY_PAGES");
        return persistentVramEnabled() || (value != nullptr && value[0] != '\0' && value[0] != '0');
    }();
    return enabled;
}

bool stagingDirtyBlocksEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_STAGING_DIRTY_BLOCKS");
        return stagingDirtyPagesEnabled() || (value != nullptr && value[0] != '\0' && value[0] != '0');
    }();
    return enabled;
}

bool residentCopyBackSnapshotsEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_RESIDENT_COPY_BACK_SNAPSHOT");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    return enabled;
}

bool residentSnapshotPairsEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_RESIDENT_SNAPSHOT_PAIRS");
        return persistentVramEnabled() || (value != nullptr && value[0] != '\0' && value[0] != '0');
    }();
    return enabled;
}

bool adoptResidentShadowsEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_ADOPT_RESIDENT_SHADOWS");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    return enabled;
}

bool persistentGuestMemoryEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_PERSISTENT_GUEST_MEMORY");
        return stagingDirtyBlocksEnabled() || adoptResidentShadowsEnabled() || (value != nullptr && value[0] != '\0' && value[0] != '0');
    }();
    return enabled;
}

std::uint64_t persistentVerifyEvery() {
    static const std::uint64_t every = [] {
        const char* value = std::getenv("APS5_VERIFY_PERSISTENT_GUEST_MEMORY");
        return value != nullptr ? std::strtoull(value, nullptr, 10) : 0ull;
    }();
    return every;
}

enum class StageReason : std::uint8_t { Atomic, Overlay, Swept, Written, Misaligned, CpuCopy, Count };
constexpr std::array<const char*, static_cast<std::size_t>(StageReason::Count)> StageReasonNames{"atomic", "address-overlay", "swept-window", "written-window", "misaligned", "cpu-copy"};

enum class ResidentMiss : std::uint8_t { Absent, Device, Import, Tracker, Aliased, AliasStamp, Count };
constexpr std::array<const char*, static_cast<std::size_t>(ResidentMiss::Count)> ResidentMissNames{"absent", "device", "import", "tracker-stamp", "aliased", "aliased-since-capture"};

struct PersistentTally {
    std::atomic<std::uint64_t> count{0};
    std::atomic<std::uint64_t> bytes{0};

    void Add(std::uint64_t amount) {
        count.fetch_add(1, std::memory_order_relaxed);
        bytes.fetch_add(amount, std::memory_order_relaxed);
    }
};

struct PersistentStats {
    std::atomic<std::uint64_t> hullFolds{0};
    std::atomic<std::uint64_t> fineCoarsened{0};
    PersistentTally reachDeferred;
    PersistentTally reachUnresolved;
    PersistentTally reachResolved;
    std::atomic<std::uint64_t> reachOverflow{0};
    PersistentTally inPlace;
    PersistentTally fromImport;
    PersistentTally fromResident;
    PersistentTally keptResident;
    PersistentTally copiedBack;
    PersistentTally impliedInPlace;
    std::array<PersistentTally, static_cast<std::size_t>(StageReason::Count)> reasons;
    std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(ResidentMiss::Count)> misses{};
    std::atomic<std::uint64_t> captures{0};
    std::atomic<std::uint64_t> captureRefusals{0};
    std::atomic<std::uint64_t> gpuWriteDrops{0};
    std::atomic<std::uint64_t> readDrops{0};
    std::atomic<std::uint64_t> evictions{0};
    std::atomic<std::uint64_t> verified{0};
    std::atomic<std::uint64_t> mismatches{0};
    PersistentTally refreshed;
    std::atomic<std::uint64_t> refreshedBlocks{0};
    std::atomic<std::uint64_t> refreshedPages{0};
    PersistentTally adopted;
    PersistentTally residentSnapshots;
    PersistentTally snapshotCopies;
    std::atomic<std::uint64_t> adoptHeld{0};
    std::atomic<std::uint64_t> adoptRefused{0};
    std::atomic<std::uint64_t> gpuDirtyNotes{0};
    std::atomic<std::uint64_t> refusedAddressStores{0};
    std::atomic<std::uint64_t> refusedDeferredCopyBack{0};
    std::atomic<std::uint64_t> refusedAliased{0};
    PersistentTally pairsCaptured;
    PersistentTally pairsUsed;
    PersistentTally vramMade;
    PersistentTally vramShared;
    PersistentTally vramRefused;
    PersistentTally captureWindow;
    PersistentTally markedStores;
    PersistentTally markedReach;
    PersistentTally refreshCpu;
    PersistentTally refreshGpu;
    PersistentTally refreshPending;
    PersistentTally refreshPeer;
    PersistentTally selfRestamps;
    std::atomic<std::uint64_t> stampCpuBlocks{0};
    std::atomic<std::uint64_t> stampDriverBlocks{0};
    std::atomic<std::uint64_t> vramLiveBytes{0};
    std::atomic<std::uint64_t> vramLiveBuffers{0};
    std::atomic<std::int64_t> lastReport{0};
};

PersistentStats& Persistent() {
    static PersistentStats stats;
    return stats;
}

std::uint64_t impliedInPlaceMinimum() {
    static const std::uint64_t bytes = [] {
        const char* value = std::getenv("APS5_IMPLIED_WRITES_IN_PLACE");
        return (value != nullptr ? std::strtoull(value, nullptr, 10) : 0ull) << 10u;
    }();
    return bytes;
}

std::uint64_t impliedVerifyEvery() {
    static const std::uint64_t every = [] {
        const char* value = std::getenv("APS5_VERIFY_IMPLIED_WRITES_IN_PLACE");
        return value != nullptr ? std::strtoull(value, nullptr, 10) : 0ull;
    }();
    return every;
}

struct ImpliedTally {
    std::atomic<std::uint64_t> elements{0};
    std::atomic<std::uint64_t> bytes{0};

    void Add(std::uint64_t count, std::uint64_t amount) {
        elements.fetch_add(count, std::memory_order_relaxed);
        bytes.fetch_add(amount, std::memory_order_relaxed);
    }

    ImpliedWriteUses Read() const { return {elements.load(std::memory_order_relaxed), bytes.load(std::memory_order_relaxed)}; }
};

struct ImpliedWriteStats {
    std::array<ImpliedTally, ImpliedWriteCount> implied;
    ImpliedTally declaredStaged;
    std::atomic<std::uint64_t> builds{0};
    std::atomic<std::uint64_t> verified{0};
};

ImpliedWriteStats& ImpliedWriteTallies() {
    static ImpliedWriteStats stats;
    return stats;
}

void reportImpliedWrites() {
    static ImpliedWriteCounters previous;
    const auto current = ImpliedWriteTotals();
    std::string text;
    char piece[192];
    const auto append = [&](const char* name, const ImpliedWriteUses& now, const ImpliedWriteUses& before) {
        std::snprintf(piece, sizeof(piece), "%s %llu %.1f MiB", name, static_cast<unsigned long long>(now.elements - before.elements), static_cast<double>(now.bytes - before.bytes) / 1048576.0);
        text += piece;
    };
    const auto implied = [&](const char* name, ImpliedWrite outcome) {
        const auto index = static_cast<std::size_t>(outcome);
        append(name, current.implied[index], previous.implied[index]);
    };
    implied("in place: by the switch", ImpliedWrite::InPlace);
    implied(", not stageable", ImpliedWrite::NotStageable);
    implied("; staged: joined with a declared write", ImpliedWrite::DeclaredWrite);
    implied(", misaligned", ImpliedWrite::Misaligned);
    implied(", in read-only memory", ImpliedWrite::ReadOnlyMemory);
    implied(", below the minimum", ImpliedWrite::BelowMinimum);
    implied(", switched off", ImpliedWrite::SwitchedOff);
    append("; declared writes staged", current.declaredStaged, previous.declaredStaged);
    AgcDriver::ProfilePrint_nid_no_patch("[implied-writes] (10 s, APS5_IMPLIED_WRITES_IN_PLACE=%llu): elements of address-based builds written only through computed addresses, per use: %s; verified builds %llu\n", static_cast<unsigned long long>(impliedInPlaceMinimum() >> 10u), text.c_str(), static_cast<unsigned long long>(current.verified - previous.verified));
    previous = current;
}

void countStageReason(StageReason reason, std::uint64_t bytes) {
    Persistent().reasons[static_cast<std::size_t>(reason)].Add(bytes);
}

enum class StagingSource : std::uint8_t { Import, ResidentCopy, ResidentKept, Snapshot, Count };
constexpr std::array<const char*, static_cast<std::size_t>(StagingSource::Count)> StagingSourceNames{"host import", "resident shadow copied", "resident shadow kept", "CPU snapshot"};
constexpr std::array<const char*, 6> StagingBucketNames{"<64K", "<256K", "<1M", "<4M", "<16M", ">=16M"};

std::uint64_t stagingProfileEvery() {
    static const std::uint64_t every = [] {
        const char* text = std::getenv("APS5_PROFILE_STAGING");
        return text != nullptr ? std::strtoull(text, nullptr, 10) : 0ull;
    }();
    return every;
}

struct StagingTally {
    std::uint64_t count = 0;
    std::uint64_t bytes = 0;
    void Add(std::uint64_t amount) {
        ++count;
        bytes += amount;
    }
};

struct StagingProfile {
    std::mutex mutex;
    std::array<StagingTally, static_cast<std::size_t>(StagingSource::Count)> in{};
    std::array<StagingTally, static_cast<std::size_t>(StageReason::Count)> inReasons{};
    std::array<StagingTally, 6> inSizes{};
    StagingTally out, outWhole, outPartial;
    std::array<StagingTally, 6> outSizes{};
    StagingTally importHashed, importUnchanged, importNoHistory, importPending;
    StagingTally completionHashed, completionSame;
    std::map<std::pair<std::uint64_t, std::uint64_t>, std::uint64_t> lastCopyBack;
    std::chrono::steady_clock::time_point lastReport = std::chrono::steady_clock::now();
};

StagingProfile& stagingProfile() {
    static auto* profile = new StagingProfile();
    return *profile;
}

std::size_t stagingBucket(std::uint64_t bytes) {
    std::size_t bucket = 0;
    for (std::uint64_t limit = 64u << 10u; bucket < 5 && bytes >= limit; limit <<= 2u) ++bucket;
    return bucket;
}

bool stagingSampled(std::uint64_t begin) {
    const auto every = stagingProfileEvery();
    if (every <= 1) return true;
    const auto mixed = (begin >> 8u) * 0x9e3779b97f4a7c15ull;
    return (mixed >> 32u) % every == 0;
}

std::optional<std::uint64_t> stagingHash(std::uint64_t begin, std::uint64_t end) {
    std::array<std::uint64_t, 4096> chunk;
    std::uint64_t hash = 0xcbf29ce484222325ull ^ (end - begin);
    for (auto at = begin; at < end;) {
        const auto bytes = static_cast<std::size_t>(std::min<std::uint64_t>(end - at, sizeof(chunk)));
        auto view = std::as_writable_bytes(std::span(chunk)).first(bytes);
        if (GuestMemory::CopyMapped(at, view) != GuestMemory::Compare::Equal) return std::nullopt;
        const auto words = bytes / sizeof(std::uint64_t);
        for (std::size_t word = 0; word < words; ++word) hash = (hash ^ chunk[word]) * 0x100000001b3ull + (hash >> 29u);
        for (std::size_t tail = words * sizeof(std::uint64_t); tail < bytes; ++tail) hash = (hash ^ std::to_integer<std::uint64_t>(view[tail])) * 0x100000001b3ull;
        at += bytes;
    }
    return hash;
}

void reportStagingProfile(StagingProfile& profile) {
    const auto now = std::chrono::steady_clock::now();
    if (now - profile.lastReport < std::chrono::seconds(10)) return;
    profile.lastReport = now;
    const auto mib = [](const StagingTally& tally) { return static_cast<double>(tally.bytes) / 1048576.0; };
    const auto count = [](const StagingTally& tally) { return static_cast<unsigned long long>(tally.count); };
    std::string text = "[staging] (10 s, APS5_PROFILE_STAGING) in by source:";
    char item[512];
    for (std::size_t index = 0; index < profile.in.size(); ++index) {
        std::snprintf(item, sizeof(item), "%s %s %llu %.1f MiB", index == 0 ? "" : ",", StagingSourceNames[index], count(profile.in[index]), mib(profile.in[index]));
        text += item;
    }
    text += "; in by reason:";
    for (std::size_t index = 0; index < profile.inReasons.size(); ++index) {
        std::snprintf(item, sizeof(item), "%s %s %llu %.1f MiB", index == 0 ? "" : ",", StageReasonNames[index], count(profile.inReasons[index]), mib(profile.inReasons[index]));
        text += item;
    }
    text += "; in by size:";
    for (std::size_t index = 0; index < profile.inSizes.size(); ++index) {
        std::snprintf(item, sizeof(item), "%s %s %llu %.1f MiB", index == 0 ? "" : ",", StagingBucketNames[index], count(profile.inSizes[index]), mib(profile.inSizes[index]));
        text += item;
    }
    std::snprintf(item, sizeof(item), "; out %llu %.1f MiB (whole region %llu %.1f MiB, part of it %llu %.1f MiB); out by size:", count(profile.out), mib(profile.out), count(profile.outWhole), mib(profile.outWhole), count(profile.outPartial), mib(profile.outPartial));
    text += item;
    for (std::size_t index = 0; index < profile.outSizes.size(); ++index) {
        std::snprintf(item, sizeof(item), "%s %s %llu %.1f MiB", index == 0 ? "" : ",", StagingBucketNames[index], count(profile.outSizes[index]), mib(profile.outSizes[index]));
        text += item;
    }
    std::snprintf(item, sizeof(item), "; round trips (sampled 1/%llu by range): import copy-ins hashed %llu %.1f MiB, unchanged since their range's last copy-back %llu %.1f MiB, no earlier copy-back %llu %.1f MiB, behind a pending GPU write (not hashed) %llu %.1f MiB;", static_cast<unsigned long long>(std::max<std::uint64_t>(stagingProfileEvery(), 1)), count(profile.importHashed), mib(profile.importHashed), count(profile.importUnchanged), mib(profile.importUnchanged), count(profile.importNoHistory), mib(profile.importNoHistory), count(profile.importPending), mib(profile.importPending));
    text += item;
    std::snprintf(item, sizeof(item), " copy-backs hashed at completion %llu %.1f MiB, same bytes as the range's previous copy-back %llu %.1f MiB\n", count(profile.completionHashed), mib(profile.completionHashed), count(profile.completionSame), mib(profile.completionSame));
    text += item;
    AgcDriver::ProfilePrint_nid_no_patch("%s", text.c_str());
    profile.in = {};
    profile.inReasons = {};
    profile.inSizes = {};
    profile.outSizes = {};
    profile.out = profile.outWhole = profile.outPartial = StagingTally{};
    profile.importHashed = profile.importUnchanged = profile.importNoHistory = profile.importPending = StagingTally{};
    profile.completionHashed = profile.completionSame = StagingTally{};
}

void noteStagingIn(StagingSource source, StageReason reason, std::uint64_t begin, std::uint64_t end, bool pendingWriter) {
    if (stagingProfileEvery() == 0) return;
    const auto bytes = end - begin;
    std::optional<std::uint64_t> hash;
    const bool sampled = source == StagingSource::Import && !pendingWriter && stagingSampled(begin);
    if (sampled) hash = stagingHash(begin, end);
    auto& profile = stagingProfile();
    std::lock_guard lock(profile.mutex);
    profile.in[static_cast<std::size_t>(source)].Add(bytes);
    profile.inReasons[static_cast<std::size_t>(reason)].Add(bytes);
    profile.inSizes[stagingBucket(bytes)].Add(bytes);
    if (source == StagingSource::Import && pendingWriter && stagingSampled(begin)) profile.importPending.Add(bytes);
    if (hash.has_value()) {
        profile.importHashed.Add(bytes);
        const auto found = profile.lastCopyBack.find({begin, end});
        if (found == profile.lastCopyBack.end()) profile.importNoHistory.Add(bytes);
        else if (found->second == *hash) profile.importUnchanged.Add(bytes);
    }
    reportStagingProfile(profile);
}

void noteStagingOut(std::uint64_t regionBegin, std::uint64_t regionEnd, std::uint64_t from, std::uint64_t to) {
    if (stagingProfileEvery() == 0) return;
    auto& profile = stagingProfile();
    std::lock_guard lock(profile.mutex);
    profile.out.Add(to - from);
    profile.outSizes[stagingBucket(to - from)].Add(to - from);
    (from == regionBegin && to == regionEnd ? profile.outWhole : profile.outPartial).Add(to - from);
}

void noteStagingCompletion(std::uint64_t begin, std::uint64_t end) {
    if (stagingProfileEvery() == 0 || !stagingSampled(begin)) return;
    const auto hash = stagingHash(begin, end);
    if (!hash.has_value()) return;
    auto& profile = stagingProfile();
    std::lock_guard lock(profile.mutex);
    profile.completionHashed.Add(end - begin);
    if (profile.lastCopyBack.size() >= 262144 && !profile.lastCopyBack.contains({begin, end})) profile.lastCopyBack.clear();
    auto& last = profile.lastCopyBack[{begin, end}];
    if (last == *hash) profile.completionSame.Add(end - begin);
    last = *hash;
}

struct RefreshBlock;
static thread_local GuestBufferMemory* buildingBufferMemory = nullptr;
static thread_local std::vector<RefreshBlock>* buildingBlocks = nullptr;
static thread_local std::vector<MirrorPublishEntry>* publishing = nullptr;

std::atomic<std::uint64_t> importSetGeneration{1};

struct RetiredImport;

std::atomic<std::uint64_t> retiredPinnedBytes{0};
std::atomic<std::uint64_t> retiredLabelBytes{0};
std::atomic<bool> retiredPinnedReleased{false};
constexpr std::uint64_t HeapRetryBuilds = 64;

struct AddressSpaceCache {
    AtomicSharedPtr<const GuestBufferMemory::AddressSpace> current;
    AtomicSharedPtr<const GuestBufferMemory::AddressSpace> remnant;
    std::mutex publishMutex;
    std::atomic<std::uint64_t> patchedGeneration{0};
    std::atomic<std::uint64_t> patchedWaiterDrop{0};
    std::atomic<std::uint64_t> patchedImports{0};
    std::atomic<std::uint64_t> patchedGrowth{0};
    std::atomic<std::uint64_t> patchedOther{0};
    std::atomic<std::uint64_t> patchedUs{0};
    std::atomic<std::uint64_t> patchKeptRegions{0};
    std::atomic<std::uint64_t> patchRebuiltRanges{0};
    std::atomic<std::uint64_t> patchMappedRanges{0};
    std::atomic<std::uint64_t> patchAbandoned{0};
    std::atomic<std::uint64_t> patchSerials{0};
    std::atomic<std::uint64_t> patchVerified{0};
    std::atomic<std::uint64_t> patchVerifySkipped{0};
    std::atomic<std::uint64_t> serials{0};
    // Set by the waiter's drop, cleared by the next publish: the rebuild's reason.
    std::atomic<bool> droppedByWaiter{false};
    std::atomic<std::uint64_t> hits{0};
    std::atomic<std::uint64_t> rebuiltFirst{0};
    std::atomic<std::uint64_t> rebuiltGeneration{0};
    std::atomic<std::uint64_t> bumpedGeneration{0};
    std::atomic<std::uint64_t> refusedBump{0};
    std::atomic<std::uint64_t> waiterDropsGpu{0};
    std::atomic<std::uint64_t> waiterDropsOther{0};
    std::atomic<std::uint64_t> builtAnew{0};
    std::atomic<std::uint64_t> builtAnewUs{0};
    std::atomic<std::uint64_t> rebuiltEpoch{0};
    std::atomic<std::uint64_t> rebuiltDevice{0};
    std::atomic<std::uint64_t> rebuiltWaiterDrop{0};
    std::atomic<std::uint64_t> unpublished{0};
    std::atomic<std::uint64_t> dissolvedOverlap{0};
    std::atomic<std::uint64_t> dissolvedImports{0};
    std::atomic<std::uint64_t> waiterDrops{0};
    std::atomic<std::uint64_t> patchedEpoch{0};
    std::atomic<std::uint64_t> rebuiltGrowth{0};
    std::atomic<std::uint64_t> heapRetries{0};
    std::atomic<std::uint64_t> heapRetryImports{0};
    std::atomic<std::uint64_t> heapRetryOwed{0};
    std::atomic<std::uint64_t> heapRetryRetakes{0};
    std::atomic<std::uint64_t> changesOutside{0};
    std::atomic<std::uint64_t> changesOver{0};
    std::atomic<std::uint64_t> changesUnknown{0};
    std::atomic<std::uint64_t> stableKept{0};
    std::atomic<std::uint64_t> stableKeptSplit{0};
    std::atomic<std::uint64_t> stableVerified{0};
    std::atomic<std::uint64_t> stableVerifySkipped{0};
    std::atomic<std::uint64_t> waiterSpansUnpinned{0};
    std::atomic<std::uint64_t> waiterDropsSkipped{0};
};

struct IncrementalCounters {
    std::atomic<std::uint64_t> patches{0};
    std::atomic<std::uint64_t> patchUs{0};
    std::atomic<std::uint64_t> importUs{0};
    std::atomic<std::uint64_t> rangesWalked{0};
    std::atomic<std::uint64_t> rangesRebuilt{0};
    std::atomic<std::uint64_t> entriesCopied{0};
    std::atomic<std::uint64_t> serialsKept{0};
    std::atomic<std::uint64_t> retries{0};
    std::atomic<std::uint64_t> keptInPlace{0};
    std::atomic<std::uint64_t> waiterTrims{0};
    std::atomic<std::uint64_t> reconciledFromLog{0};
    std::atomic<std::uint64_t> reconciledWhole{0};
    std::atomic<std::uint64_t> importsChecked{0};
    std::atomic<std::uint64_t> resolutionHits{0};
    std::atomic<std::uint64_t> resolutionMisses{0};
    std::atomic<std::uint64_t> verified{0};
    std::atomic<std::uint64_t> mismatched{0};
    std::atomic<std::uint64_t> verifySkipped{0};
    std::atomic<std::uint64_t> verifyTurns{0};
    std::array<std::atomic<std::uint64_t>, IncrementalFallbacks> fallbacks{};
};

IncrementalCounters& Incremental() {
    static IncrementalCounters counters;
    return counters;
}

void countFallback(IncrementalFallback reason) {
    Incremental().fallbacks[static_cast<std::size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
}

AddressSpaceCache& Spaces() {
    static AddressSpaceCache cache;
    return cache;
}

std::atomic<RetainedAddressSpace*> retainedSpaces{nullptr};

void pushRetained(RetainedAddressSpace* node) noexcept {
    node->next = retainedSpaces.load(std::memory_order_acquire);
    while (!retainedSpaces.compare_exchange_weak(node->next, node, std::memory_order_acq_rel, std::memory_order_acquire)) {}
}

template <typename Done>
void pruneRetained(Done done) {
    auto* node = retainedSpaces.exchange(nullptr, std::memory_order_acq_rel);
    while (node != nullptr) {
        auto* const next = node->next;
        if (done(*node)) delete node;
        else pushRetained(node);
        node = next;
    }
}

bool spaceGenerationBumpEnabled() {
    return spaceGenerationBump.load(std::memory_order_relaxed);
}

bool sameAddressRanges(const GuestAllocations::Lease& left, const GuestAllocations::Lease& right) {
    if (left.Snapshot() != nullptr && left.Snapshot() == right.Snapshot()) return true;
    const auto relevant = [](const std::shared_ptr<const GuestAllocations::Range>& range) { return range != nullptr && range->gpu && range->HostReadable() && range->bytes != 0; };
    auto first = left.begin();
    auto second = right.begin();
    for (;;) {
        while (first != left.end() && !relevant(*first)) ++first;
        while (second != right.end() && !relevant(*second)) ++second;
        if (first == left.end() || second == right.end()) return first == left.end() && second == right.end();
        if (*first != *second) return false;
        ++first;
        ++second;
    }
}

GuestAllocations::Lease trimmedAddressLease(const GuestAllocations::Lease& full) {
    if (!SpaceTrimLease()) return full;
    GuestAllocations::Mapped mapped;
    mapped.reserve(full.size());
    for (const auto& range : full) {
        if (range != nullptr && range->gpu && range->HostReadable() && range->bytes != 0) mapped.push_back(range);
    }
    if (mapped.size() == full.size()) return full;
    // A snapshot of its own, registered with the registry like any lease, so a mutation still waits for
    // the batches that hold the space. It is taken after the full lease, so a range a mutation marked
    // retiring in between is missing from it: then the space keeps the full lease it was built from.
    auto trimmed = GuestAllocations::GuestAllocationsAcquireMapped_nid_no_patch(mapped);
    return sameAddressRanges(full, trimmed) ? trimmed : full;
}

bool addressSpaceCacheEnabled() {
    static const bool disabled = std::getenv("APS5_NO_ADDRESS_SPACE_CACHE") != nullptr;
    return !disabled;
}

bool profileAddressSpace() {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    return profile;
}

bool importOverResidentRuns() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_IMPORT_OVER_RESIDENT_RUNS");
        return text != nullptr && text[0] != '\0' && text[0] != '0';
    }();
    return enabled;
}

bool importRunRemapRetire() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_IMPORT_RUN_REMAP_RETIRE");
        return text != nullptr && text[0] != '\0' && text[0] != '0';
    }();
    return enabled;
}

std::atomic<std::uint64_t> runRemapRetired{0};

void noteSpaceCopied(std::uint32_t reason, std::uint64_t bytes, bool writable, std::uint32_t importCause = 0, std::uint32_t mirrorCause = 0) {
    constexpr std::array<const char*, 5> names{"device imports nothing", "import over the pin budget", "image mirrors off", "evicted mirror", "no import or mirror made"};
    struct Counts {
        std::array<std::atomic<std::uint64_t>, 5> ranges{};
        std::array<std::atomic<std::uint64_t>, 5> bytes{};
        std::atomic<std::uint64_t> writable{0};
        std::atomic<std::uint64_t> largest{0};
        std::array<std::atomic<std::uint64_t>, 4> imports{};
        std::array<std::atomic<std::uint64_t>, 4> mirrors{};
        std::atomic<std::int64_t> reported{0};
    };
    static Counts counts;
    counts.ranges[reason].fetch_add(1, std::memory_order_relaxed);
    counts.bytes[reason].fetch_add(bytes, std::memory_order_relaxed);
    if (writable) counts.writable.fetch_add(1, std::memory_order_relaxed);
    if (reason == 4) {
        counts.imports[importCause].fetch_add(1, std::memory_order_relaxed);
        counts.mirrors[mirrorCause].fetch_add(1, std::memory_order_relaxed);
    }
    for (auto seen = counts.largest.load(std::memory_order_relaxed); bytes > seen && !counts.largest.compare_exchange_weak(seen, bytes, std::memory_order_relaxed);) {
    }
    const auto now = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    auto due = counts.reported.load(std::memory_order_relaxed);
    if (now < due + 10 || !counts.reported.compare_exchange_strong(due, now, std::memory_order_relaxed)) return;
    std::string line = "[space-copied] (10 s) registered ranges an address-space build copies instead of importing or mirroring, by reason (ranges, MiB):";
    for (std::size_t index = 0; index < names.size(); ++index) {
        char item[96];
        std::snprintf(item, sizeof item, "%s %s %llu %.1f", index == 0 ? "" : ",", names[index], static_cast<unsigned long long>(counts.ranges[index].exchange(0, std::memory_order_relaxed)), static_cast<double>(counts.bytes[index].exchange(0, std::memory_order_relaxed)) / 1048576.0);
        line += item;
    }
    char causes[320];
    std::snprintf(causes, sizeof causes, "; of 'no import or mirror made', the import: misaligned %llu, failed before %llu, refused in the run %llu; the mirror: not writable-accessible %llu, failed before %llu, refused at creation %llu",
        static_cast<unsigned long long>(counts.imports[1].exchange(0, std::memory_order_relaxed)), static_cast<unsigned long long>(counts.imports[2].exchange(0, std::memory_order_relaxed)), static_cast<unsigned long long>(counts.imports[0].exchange(0, std::memory_order_relaxed)),
        static_cast<unsigned long long>(counts.mirrors[1].exchange(0, std::memory_order_relaxed)), static_cast<unsigned long long>(counts.mirrors[2].exchange(0, std::memory_order_relaxed)), static_cast<unsigned long long>(counts.mirrors[0].exchange(0, std::memory_order_relaxed)));
    line += causes;
    char tail[128];
    std::snprintf(tail, sizeof tail, "; %llu writable, largest %.1f KiB\n", static_cast<unsigned long long>(counts.writable.exchange(0, std::memory_order_relaxed)), static_cast<double>(counts.largest.exchange(0, std::memory_order_relaxed)) / 1024.0);
    line += tail;
    AgcDriver::ProfilePrint_nid_no_patch("%s", line.c_str());
}

using PatchSpans = std::vector<std::pair<std::uint64_t, std::uint64_t>>;

bool patchRelevant(const GuestAllocations::Range& range) {
    return range.HostReadable() && range.gpu && range.bytes != 0;
}

void mergePatchSpans(PatchSpans& spans) {
    std::sort(spans.begin(), spans.end());
    std::size_t merged = 0;
    for (const auto& span : spans) {
        if (span.first >= span.second) continue;
        if (merged != 0 && span.first <= spans[merged - 1].second) spans[merged - 1].second = std::max(spans[merged - 1].second, span.second);
        else spans[merged++] = span;
    }
    spans.resize(merged);
}

bool patchSpansOverlap(const PatchSpans& spans, std::uint64_t begin, std::uint64_t end) {
    const auto found = std::upper_bound(spans.begin(), spans.end(), begin, [](std::uint64_t value, const auto& span) { return value < span.second; });
    return found != spans.end() && found->first < end;
}

void alignPatchSpans(PatchSpans& spans, std::uint64_t window) {
    for (auto& [begin, end] : spans) {
        begin -= begin % window;
        end = end > std::numeric_limits<std::uint64_t>::max() - window ? std::numeric_limits<std::uint64_t>::max() : (end + window - 1) / window * window;
    }
    mergePatchSpans(spans);
}

bool patchSpansCover(const PatchSpans& merged, const PatchSpans& spans) {
    return std::all_of(spans.begin(), spans.end(), [&](const auto& span) {
        const auto found = std::upper_bound(merged.begin(), merged.end(), span.first, [](std::uint64_t value, const auto& held) { return value < held.second; });
        return found != merged.end() && found->first <= span.first && span.second <= found->second;
    });
}

using LeasedRanges = GuestBufferMemory::AddressSpace::LeasedRanges;

LeasedRanges::const_iterator firstLeased(const LeasedRanges& leased, std::uint64_t address) {
    return std::partition_point(leased.begin(), leased.end(), [&](const std::shared_ptr<const GuestAllocations::Range>& range) { return range->address + range->bytes <= address; });
}

struct LeasedDifference {
    std::vector<LeasedRanges::Edit> edits;
    GuestAllocations::Lease::Ranges items;
    PatchSpans spans;
};

LeasedDifference leasedDifference(const LeasedRanges& leased, const GuestAllocations::Lease& fresh, const PatchSpans& changed) {
    LeasedDifference difference;
    auto& items = difference.items;
    std::size_t oldReached = 0;
    std::size_t freshReached = 0;
    for (const auto& [begin, end] : changed) {
        auto old = firstLeased(leased, begin);
        if (static_cast<std::size_t>(old - leased.begin()) < oldReached) old = leased.begin() + static_cast<std::ptrdiff_t>(oldReached);
        const auto first = static_cast<std::size_t>(old - leased.begin());
        auto last = first;
        const auto start = std::partition_point(fresh.begin(), fresh.end(), [limit = begin](const auto& range) { return range->address + range->bytes <= limit; });
        freshReached = std::max(freshReached, static_cast<std::size_t>(start - fresh.begin()));
        const auto from = items.size();
        for (; freshReached < fresh.size() && fresh[freshReached]->address < end; ++freshReached) {
            if (patchRelevant(*fresh[freshReached])) items.push_back(fresh[freshReached]);
        }
        auto next = from;
        bool same = true;
        const auto differs = [&](const GuestAllocations::Range& range) {
            difference.spans.emplace_back(range.address, range.address + range.bytes);
            same = false;
        };
        for (; old != leased.end() && (*old)->address < end; ++old, ++last) {
            const auto& range = *old;
            for (; next < items.size() && items[next]->address < range->address; ++next) differs(*items[next]);
            if (next < items.size() && items[next] == range) ++next;
            else differs(*range);
        }
        for (; next < items.size(); ++next) differs(*items[next]);
        oldReached = last;
        if (same) items.resize(from);
        else difference.edits.push_back({first, last, from, items.size()});
    }
    mergePatchSpans(difference.spans);
    return difference;
}

constexpr std::size_t StableSpanLimit = 4096;

bool leasePinsSpan(const GuestAllocations::Lease& lease, std::uint64_t begin, std::uint64_t end) {
    const auto found = std::partition_point(lease.begin(), lease.end(), [&](const std::shared_ptr<const GuestAllocations::Range>& range) { return range == nullptr || range->address + range->bytes <= begin; });
    return found != lease.end() && *found != nullptr && (*found)->address < end;
}

bool spacePinsSpan(const GuestBufferMemory::AddressSpace& space, std::uint64_t begin, std::uint64_t end) {
    if (!space.incremental) return leasePinsSpan(space.lease, begin, end);
    const auto found = firstLeased(space.leased, begin);
    return found != space.leased.end() && (*found)->address < end;
}

bool spaceMapsSpan(const GuestBufferMemory::AddressSpace& space, std::uint64_t begin, std::uint64_t end) {
    const auto& mapped = space.mapped;
    const auto found = std::partition_point(mapped.begin(), mapped.end(), [&](const GuestBufferMemory::AddressSpace::MappedRange& range) { return range.end <= begin; });
    if (found != mapped.end() && found->begin < end) return true;
    return std::any_of(space.copied.begin(), space.copied.end(), [&](const auto& range) { return range.begin < end && begin < range.end; });
}

bool registryMapsGpuIn(std::uint64_t begin, std::uint64_t end) {
    for (auto at = begin; at < end;) {
        const auto range = GuestAllocations::GuestAllocationsLookup_nid_postfix(static_cast<std::uintptr_t>(at), true);
        if (range == nullptr || range->bytes == 0 || range->address >= end) return false;
        if (range->gpu && range->HostReadable()) return true;
        const auto next = range->address + range->bytes;
        if (next <= at) return true;
        at = next;
    }
    return false;
}

enum class SpaceChanges : std::uint8_t { Outside, Over, Unknown };

SpaceChanges classifySpaceChanges(const GuestBufferMemory::AddressSpace& space, std::uint64_t since, std::uint64_t& through) {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> spans;
    if (!GuestAllocations::GuestAllocationsChangesSince_nid_no_patch(since, spans, through)) return SpaceChanges::Unknown;
    if (spans.size() > StableSpanLimit || (space.mapped.empty() && !space.base.empty())) return SpaceChanges::Unknown;
    for (const auto& [begin, end] : spans) {
        if (spaceMapsSpan(space, begin, end) || registryMapsGpuIn(begin, end)) return SpaceChanges::Over;
    }
    return SpaceChanges::Outside;
}

void countSpaceChanges(SpaceChanges changes) {
    auto& spaces = Spaces();
    (changes == SpaceChanges::Outside ? spaces.changesOutside : changes == SpaceChanges::Over ? spaces.changesOver : spaces.changesUnknown).fetch_add(1, std::memory_order_relaxed);
}

bool verifiedStableSpace(const GuestBufferMemory::AddressSpace& space, std::uint64_t through) {
    if (!verifyStableAddressSpace.load(std::memory_order_relaxed)) return true;
    const auto fresh = GuestAllocations::GuestAllocationsAcquireRegistered_nid_postfix();
    if (GuestAllocations::GuestAllocationsGeneration_nid_postfix() != through) {
        Spaces().stableVerifySkipped.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    Require(sameAddressRanges(space.lease, fresh), "a cached address space kept across a registry change does not lease the registry's GPU ranges (APS5_VERIFY_STABLE_ADDRESS_SPACE)");
    Spaces().stableVerified.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool sameLeasedRanges(const LeasedRanges& leased, const GuestAllocations::Lease& lease) {
    auto at = leased.begin();
    for (const auto& range : lease) {
        if (!patchRelevant(*range)) continue;
        if (at == leased.end() || *at != range) return false;
        ++at;
    }
    return at == leased.end();
}

bool verifyIncrementalTurn() {
    const auto every = verifyIncrementalAddressSpace.load(std::memory_order_relaxed);
    return every != 0 && (Incremental().verifyTurns.fetch_add(1, std::memory_order_relaxed) + 1) % every == 0;
}

bool keepIncrementalSpace(const GuestBufferMemory::AddressSpace& space, std::uint64_t generation) {
    auto seen = space.generation.load(std::memory_order_acquire);
    if (seen == generation) return true;
    if (seen > generation || !space.omitted.empty() || !incrementalAddressSpace.load(std::memory_order_relaxed)) return false;
    GuestAllocations::RegistryDelta delta;
    if (GuestAllocations::GuestAllocationsDelta_nid_no_patch(seen, {}, StableSpanLimit, delta) != GuestAllocations::DeltaStatus::Complete) return false;
    if (!delta.retiring.empty() || delta.generation < generation) return false;
    Incremental().rangesWalked.fetch_add(delta.ranges.size(), std::memory_order_relaxed);
    if (!leasedDifference(space.leased, delta.ranges, delta.changed).edits.empty()) return false;
    if (std::any_of(space.copied.begin(), space.copied.end(), [&](const auto& range) { return patchSpansOverlap(delta.changed, range.begin, range.end); })) return false;
    if (verifyIncrementalTurn()) {
        const auto fresh = GuestAllocations::GuestAllocationsAcquire_nid_postfix();
        if (GuestAllocations::GuestAllocationsGeneration_nid_postfix() != delta.generation) {
            Incremental().verifySkipped.fetch_add(1, std::memory_order_relaxed);
        } else if (!sameLeasedRanges(space.leased, fresh)) {
            Incremental().mismatched.fetch_add(1, std::memory_order_relaxed);
            std::fprintf(stderr, "[incremental-space] MISMATCH: a space kept in place across a registry change does not hold the registry's GPU ranges; it is patched or built anew (APS5_VERIFY_INCREMENTAL_ADDRESS_SPACE)\n");
            return false;
        } else {
            Incremental().verified.fetch_add(1, std::memory_order_relaxed);
        }
    }
    while (seen < generation && !space.generation.compare_exchange_weak(seen, generation, std::memory_order_acq_rel, std::memory_order_acquire)) {}
    if (space.generation.load(std::memory_order_acquire) != generation) return false;
    Incremental().keptInPlace.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool keepStableSpace(const GuestBufferMemory::AddressSpace& space, std::uint64_t generation, bool split) {
    if (space.incremental) return keepIncrementalSpace(space, generation);
    auto seen = space.generation.load(std::memory_order_acquire);
    if (seen == generation) return true;
    if (seen > generation) return false;
    const bool stable = stableAddressSpace.load(std::memory_order_relaxed);
    if (!stable && !(profileAddressSpace() && !split)) return false;
    std::uint64_t through = 0;
    const auto changes = classifySpaceChanges(space, seen, through);
    if (!split) countSpaceChanges(changes);
    if (!stable || changes != SpaceChanges::Outside || through < generation) return false;
    if (!verifiedStableSpace(space, through)) return false;
    while (seen < generation && !space.generation.compare_exchange_weak(seen, generation, std::memory_order_acq_rel, std::memory_order_acquire)) {}
    if (space.generation.load(std::memory_order_acquire) != generation) return false;
    (split ? Spaces().stableKeptSplit : Spaces().stableKept).fetch_add(1, std::memory_order_relaxed);
    return true;
}

struct DmaBufImportFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct ImportFailure {
    std::uint64_t base;
    std::uint64_t bytes;
    GuestAllocations::Mapped ranges;
};

struct ImportRefusal {
    std::uint64_t base;
    std::uint64_t bytes;
    GuestAllocations::Mapped ranges;
    std::uint64_t pinnedBytes;
    std::uint64_t budget;
};

struct GateRefusal {
    std::uint64_t base;
    std::uint64_t bytes;
    GuestAllocations::Mapped ranges;
    std::uint64_t commits;
    std::uint64_t watches;
};

struct EvictingRefusal {
    std::uint64_t base;
    std::uint64_t bytes;
    GuestAllocations::Mapped ranges;
    std::uint64_t epoch;
    std::uint64_t frames;
    std::uint64_t pinnedBytes;
    std::uint64_t budget;
    std::uint64_t room;
    std::uint64_t window;
    std::uint64_t floor;
    std::uint64_t ready;
    std::uint64_t readyHeld;
    bool joined;
    bool immediate;
};

#ifdef _WIN32
constexpr std::size_t settleBatchCount = 4;
constexpr std::uint32_t settleBatchCopies = 256;

struct SettleBatch {
    VkCommandBuffer commands = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    std::vector<std::uint64_t> bases;
    std::vector<VkBuffer> aliases;
    std::vector<std::shared_ptr<RetiredImport>> retired;
    bool busy = false;
};

enum class SettlePhase : std::uint8_t { Wanted, Submitted, Settled };

struct PendingSettle {
    SettlePhase phase = SettlePhase::Wanted;
    std::size_t batch = 0;
    VkDevice device = VK_NULL_HANDLE;
};
#endif

struct ImportSettle {
    VkBuffer settleTarget = VK_NULL_HANDLE;
    VkDeviceMemory settleMemory = VK_NULL_HANDLE;
    VkCommandBuffer settleCommands = VK_NULL_HANDLE;
    VkFence settleFence = VK_NULL_HANDLE;
    PFN_vkDestroyFence destroyFence = nullptr;
    PFN_vkDestroyBuffer settleDestroyBuffer = nullptr;
    PFN_vkFreeMemory settleFreeMemory = nullptr;
#ifdef _WIN32
    PFN_vkWaitForFences waitForFences = nullptr;
    VkBuffer batchTarget = VK_NULL_HANDLE;
    VkDeviceMemory batchMemory = VK_NULL_HANDLE;
    std::array<SettleBatch, settleBatchCount> batches{};
#endif
};

const bool importsLockOrderChecked = MapImportGate::LockOrderChecked();

thread_local std::uint32_t importsHeld = 0;

class ImportsMutex {
public:
    void lock() noexcept {
        if (importsLockOrderChecked && MapImportGate::LeafLockHeld()) {
            std::fprintf(stderr, "[lock] ASSERT: the host imports mutex is taken while this thread holds the live or pending storage image mutex\n");
            std::abort();
        }
        mutex.lock();
        if (importsLockOrderChecked) ++importsHeld;
    }

    bool try_lock() noexcept {
        if (!mutex.try_lock()) return false;
        if (importsLockOrderChecked) ++importsHeld;
        return true;
    }

    void unlock() noexcept {
        if (importsLockOrderChecked) --importsHeld;
        mutex.unlock();
    }

private:
    AgcDriver::Mutex mutex;
};

// Imports persist across draws, keyed by allocation base, and are dropped when their allocation leaves
// the registered set; a dropped import is destroyed once the recorded work that may read it completed.
struct RefreshedRange {
    std::uint64_t address;
    std::uint64_t bytes;
    std::weak_ptr<const GuestAllocations::Range> range;
};

enum class GrowthBlock : std::uint8_t { Untried, Held, Budget, Failed };

struct GrowthRun {
    std::uint64_t end = 0;
    GrowthBlock blocked = GrowthBlock::Untried;
    std::uint64_t budget = 0;
    std::uint64_t pinnedBytes = 0;
};

enum class LeaseWaitMode : std::uint8_t { Locked, Unlocked, Verify };

LeaseWaitMode leaseWaitMode() {
    static const LeaseWaitMode mode = [] {
        const auto* requested = std::getenv("APS5_UNLOCKED_LEASE_WAIT");
        if (requested == nullptr || std::string_view(requested) == "0") return LeaseWaitMode::Locked;
        return std::string_view(requested) == "verify" ? LeaseWaitMode::Verify : LeaseWaitMode::Unlocked;
    }();
    return mode;
}

struct DrainingImport {
    std::uint64_t begin = 0;
    std::uint64_t end = 0;
    std::uint64_t recorder = 0;
    std::uint64_t serial = 0;
    std::shared_ptr<std::atomic<bool>> freed;
};

struct HostImports {
    ImportsMutex mutex;
    SpanIndex index;
    std::vector<DrainingImport> draining;
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkDestroyBuffer destroyBuffer = nullptr;
    PFN_vkFreeMemory freeMemory = nullptr;
    std::map<std::uint64_t, HostImport> imports;
    std::map<VkDevice, std::vector<std::shared_ptr<RetiredImport>>> parked;
    std::uint64_t liveBytes = 0;
    std::uint64_t labelBytes = 0;
    std::map<std::uint64_t, ImportFailure> failed;
    std::map<std::uint64_t, ImportFailure> failedJoins;
    std::map<std::uint64_t, std::uint64_t> sparseRunEnds;
    std::map<std::uint64_t, std::uint32_t> sparseRunJoins;
    std::set<std::pair<std::uint64_t, std::size_t>> importedAtMap;
    std::map<std::pair<std::uint64_t, std::uint64_t>, ImportFailure> failedBlocks;
    std::map<std::pair<std::uint64_t, std::uint64_t>, ImportRefusal> refusals;
    std::map<std::pair<std::uint64_t, std::uint64_t>, EvictingRefusal> evictingRefusals;
    std::map<std::pair<std::uint64_t, std::uint64_t>, GateRefusal> gateRefusals;
    // Registry generation the imports were last reconciled with.
    std::uint64_t refreshedGeneration = 0;
    std::vector<RefreshedRange> refreshedRanges;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> loggedChanges;
    std::vector<const HostImport*> loggedImports;
    GuestAllocations::Mapped loggedMapped;
    std::uint64_t refreshedWindow = 0;
    std::set<std::uint64_t> pendingImports;
    std::set<std::uint64_t> aliasRunBases;
    std::map<std::uint64_t, GrowthRun> growth;
    std::uint64_t growthFloor = std::numeric_limits<std::uint64_t>::max();
    bool growthDue = false;
    std::uint64_t heapBuilds = 0;
    std::uint64_t heapTriedAt = 0;
    std::uint64_t heapOwedBase = 0;
    std::uint64_t heapOwedBytes = 0;
    std::uint64_t heapOwedAt = 0;
    bool heapOwedFired = false;
    std::uint64_t credited = 0;
    std::uint64_t creditedBytes = 0;
    bool heapRetrying = false;
    std::uint64_t budgetChecks = 0;
    // Bumped whenever an import is dropped, so HostImport pointers taken under the lock earlier can be
    // reused while it is unchanged.
    std::uint64_t epoch = 1;
    std::uint64_t inserted = 0;
    VkDevice watchDevice = VK_NULL_HANDLE;
    bool unwatchImports = false;
    bool unwatchDmaBufImports = false;
    // dma-buf imports are assumed CPU-coherent until the probe measures otherwise, so the
    // fallback keeps main's pre-probe behaviour and only an incoherent measurement skips it.
    bool dmaBufImportsCoherent = true;
    bool watchPrivateImports = false;
    std::map<VkDevice, ImportSettle> settles;
#ifdef _WIN32
    std::map<std::uint64_t, PendingSettle> pendingSettles;
    std::vector<std::uint64_t> settleWanted;
    std::vector<std::uint64_t> settleReady;
    std::chrono::steady_clock::time_point settlePolled{};
    std::uint64_t settlesSubmitted = 0;
    std::uint64_t settlesWaited = 0;
    std::uint64_t settlesRewatched = 0;
    std::uint64_t settlesKeptCompared = 0;
    std::uint64_t settlesParked = 0;
    std::uint64_t settleUnmapWaits = 0;
#endif
    std::uint64_t useCounter = 0;
    std::uint64_t buildFloor = 0;
    std::uint64_t frameFloor = 0;
    std::uint64_t previousFrameFloor = 0;
    std::uint64_t framesEnded = 0;
    bool mirrorsYield = false;
    std::array<HostImportRequesterCounts, ImportRequesterCount> counts{};
    VkPhysicalDevice reportedDevice = VK_NULL_HANDLE;
    std::chrono::steady_clock::time_point reportedAt{};
    std::uint64_t reportedBudget = 0;
    std::uint32_t reportedHeap = 0;
    std::uint64_t reportedHeapBudget = 0;
    std::uint64_t reportedHeapUsage = 0;
    std::uint64_t ceiling = 0;
    std::uint32_t allocationFailures = 0;
    bool allocationFailed = false;
    std::uint8_t reportNoted = 0;
    std::map<std::uint64_t, std::uint64_t> spaceUses;
    bool dmaBufSelected = false;
    std::uint64_t budgetRefusals = 0;
    std::array<const HostImport*, 16> recentImports{};
    std::uint64_t recentEpoch = std::numeric_limits<std::uint64_t>::max();
    std::size_t recentSize = 0;
    std::size_t recentNext = 0;
    struct RetiredSpan {
        std::uint64_t epoch;
        std::uint64_t begin;
        std::uint64_t end;
    };
    std::deque<RetiredSpan> retireLog;
    std::uint64_t retireLogSince = 1;
    struct Resolution {
        std::uint64_t begin = 0;
        std::uint64_t end = 0;
        const HostImport* entry = nullptr;
        std::uint64_t epoch = 0;
    };
    std::vector<Resolution> resolutions;
};

constexpr std::size_t RetireLogEntries = 16384;
constexpr std::size_t ResolutionSlots = 4096;
constexpr std::uint64_t ResolutionEpochs = 64;

HostImports& Imports() {
    static HostImports imports;
    return imports;
}

bool recentImportsEnabled() {
    static const bool enabled = std::getenv("APS5_NO_RECENT_IMPORTS") == nullptr;
    return enabled;
}

const HostImport* recentImport(HostImports& state, std::uint64_t begin, std::uint64_t end) {
    if (state.recentEpoch != state.epoch || state.recentSize != state.imports.size()) return nullptr;
    for (const auto* entry : state.recentImports) {
        if (entry != nullptr && begin >= entry->base && end <= entry->base + entry->bytes) {
            entry->lastUse = ++state.useCounter;
            return entry;
        }
    }
    return nullptr;
}

void rememberImport(HostImports& state, const HostImport* entry) {
    if (state.recentEpoch != state.epoch || state.recentSize != state.imports.size()) {
        state.recentImports = {};
        state.recentEpoch = state.epoch;
        state.recentSize = state.imports.size();
        state.recentNext = 0;
    }
    state.recentImports[state.recentNext++ % state.recentImports.size()] = entry;
}

void importSetChanged() {
    importSetGeneration.fetch_add(1, std::memory_order_release);
}

void resetEpoch(HostImports& state) {
    ++state.epoch;
    state.retireLog.clear();
    state.retireLogSince = state.epoch;
    importSetChanged();
}

void logRetired(HostImports& state, std::uint64_t begin, std::uint64_t end) {
    state.retireLog.push_back({state.epoch, begin, end});
    if (state.retireLog.size() <= RetireLogEntries) return;
    state.retireLogSince = state.retireLog.front().epoch;
    state.retireLog.pop_front();
}

void bumpEpoch(HostImports& state, std::uint64_t begin, std::uint64_t end) {
    ++state.epoch;
    logRetired(state, begin, end);
    importSetChanged();
}

template<typename Visit>
bool forRetiredSince(const HostImports& state, std::uint64_t since, Visit visit) {
    if (since < state.retireLogSince) return false;
    auto at = std::partition_point(state.retireLog.begin(), state.retireLog.end(), [since](const auto& entry) { return entry.epoch <= since; });
    for (; at != state.retireLog.end(); ++at) visit(at->begin, at->end);
    return true;
}

HostImports::Resolution& resolutionSlot(HostImports& state, std::uint64_t begin, std::uint64_t end) {
    if (state.resolutions.empty()) state.resolutions.resize(ResolutionSlots);
    return state.resolutions[static_cast<std::size_t>(((begin ^ std::rotl(end, 29)) * 0x9e3779b97f4a7c15ull) >> 52u)];
}

const HostImport* resolvedImport(const HostImports& state, HostImports::Resolution& slot, std::uint64_t begin, std::uint64_t end) {
    if (slot.entry == nullptr || slot.begin != begin || slot.end != end) return nullptr;
    if (slot.epoch == state.epoch) return slot.entry;
    bool retired = state.epoch - slot.epoch > ResolutionEpochs;
    const bool logged = !retired && forRetiredSince(state, slot.epoch, [&](std::uint64_t from, std::uint64_t to) { retired = retired || (from < end && begin < to); });
    if (!logged || retired) {
        slot.entry = nullptr;
        return nullptr;
    }
    slot.epoch = state.epoch;
    return slot.entry;
}

#ifdef _WIN32
void waitSettleBatch(const ImportSettle& settle, VkDevice device, const SettleBatch& batch) {
    if (batch.busy && settle.waitForFences != nullptr) Check(settle.waitForFences(device, 1, &batch.fence, VK_TRUE, 60'000'000'000ull), "vkWaitForFences (settle batch)");
}

bool settleBatchRunning(const ImportSettle& settle, VkDevice device, const SettleBatch& batch) {
    return batch.busy && settle.waitForFences != nullptr && settle.waitForFences(device, 1, &batch.fence, VK_TRUE, 0) == VK_TIMEOUT;
}

SettleBatch* forgetSettle(HostImports& state, std::uint64_t base) {
    const auto found = state.pendingSettles.find(base);
    if (found == state.pendingSettles.end()) return nullptr;
    SettleBatch* running = nullptr;
    if (const auto settle = state.settles.find(found->second.device); found->second.phase == SettlePhase::Submitted && settle != state.settles.end()) {
        auto& batch = settle->second.batches[found->second.batch];
        if (batch.busy) running = &batch;
    }
    state.pendingSettles.erase(found);
    return running;
}

void drainSettles(HostImports& state) {
    for (auto& [device, settle] : state.settles) {
        for (auto& batch : settle.batches) {
            waitSettleBatch(settle, device, batch);
            for (const auto alias : batch.aliases) settle.settleDestroyBuffer(device, alias, nullptr);
            batch.aliases.clear();
            batch.retired.clear();
            batch.bases.clear();
            batch.busy = false;
        }
    }
    state.pendingSettles.clear();
    state.settleWanted.clear();
    state.settleReady.clear();
}

void releaseSettleBatches(VkDevice device, ImportSettle& settle) {
    for (auto& batch : settle.batches) {
        waitSettleBatch(settle, device, batch);
        for (const auto alias : batch.aliases) settle.settleDestroyBuffer(device, alias, nullptr);
        if (batch.fence != VK_NULL_HANDLE) settle.destroyFence(device, batch.fence, nullptr);
        batch = SettleBatch{};
    }
    if (settle.batchTarget != VK_NULL_HANDLE) settle.settleDestroyBuffer(device, settle.batchTarget, nullptr);
    if (settle.batchMemory != VK_NULL_HANDLE) MemoryAccounting::Free(settle.settleFreeMemory, device, settle.batchMemory);
    settle.batchTarget = VK_NULL_HANDLE;
    settle.batchMemory = VK_NULL_HANDLE;
}
#endif

void destroyImport(const Context& context, const HostImport& entry) {
    context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer")(context.device, entry.buffer, nullptr);
    MemoryAccounting::Free(context, entry.memory);
#ifdef _WIN32
    GuestArena::GuestArenaUnmapAlias_nid_postfix(entry.alias);
#endif
}

#ifndef _WIN32
void discardFailedImport(const Context& context, HostImport& entry) {
    if (entry.buffer != VK_NULL_HANDLE || entry.memory != VK_NULL_HANDLE) destroyImport(context, entry);
    entry.buffer = VK_NULL_HANDLE;
    entry.memory = VK_NULL_HANDLE;
    entry.address = 0;
    entry.lead = 0;
    entry.chunk.reset();
    entry.dmaBuf = false;
}
#endif

using ImportNode = std::map<std::uint64_t, HostImport>::node_type;

// Frees a dropped import's Vulkan objects when it is released. Never copied: a copy would destroy the
// same handles twice (and a temporary would destroy them at once).
struct RetiredImport {
    RetiredImport(VkDevice device, PFN_vkDestroyBuffer destroyBuffer, PFN_vkFreeMemory freeMemory, ImportNode node)
        : device(device), destroyBuffer(destroyBuffer), freeMemory(freeMemory), node(std::move(node)) {}
    RetiredImport(const RetiredImport&) = delete;
    RetiredImport& operator=(const RetiredImport&) = delete;
    ~RetiredImport() {
        const auto& entry = node.mapped();
        destroyBuffer(device, entry.buffer, nullptr);
        MemoryAccounting::Free(freeMemory, device, entry.memory);
#ifdef _WIN32
        GuestArena::GuestArenaUnmapAlias_nid_postfix(entry.alias);
#endif
        if (freed != nullptr) freed->store(true, std::memory_order_release);
        if (!pinned) return;
        retiredPinnedBytes.fetch_sub(entry.pinnedBytes, std::memory_order_acq_rel);
        if (entry.label) retiredLabelBytes.fetch_sub(entry.pinnedBytes, std::memory_order_acq_rel);
        retiredPinnedReleased.store(true, std::memory_order_release);
    }
    void Pin() {
        if (pinned) return;
        pinned = true;
        retiredPinnedBytes.fetch_add(node.mapped().pinnedBytes, std::memory_order_acq_rel);
        if (node.mapped().label) retiredLabelBytes.fetch_add(node.mapped().pinnedBytes, std::memory_order_acq_rel);
    }
    VkDevice device;
    PFN_vkDestroyBuffer destroyBuffer;
    PFN_vkFreeMemory freeMemory;
    ImportNode node;
    bool pinned = false;
    std::shared_ptr<std::atomic<bool>> freed;
};

std::uint64_t importedTotal(const HostImports& state) {
    return state.liveBytes + retiredPinnedBytes.load(std::memory_order_acquire);
}

std::uint64_t budgetedLive(const HostImports& state) {
    return state.liveBytes - state.labelBytes;
}

std::uint64_t pinnedTotal(const HostImports& state) {
    return budgetedLive(state) + retiredPinnedBytes.load(std::memory_order_acquire) - retiredLabelBytes.load(std::memory_order_acquire);
}

class UntrappedImport {
public:
    UntrappedImport(std::uint64_t base, std::uint64_t bytes) : pointer(reinterpret_cast<const void*>(base)), size(static_cast<std::size_t>(bytes)), held(GuestWriteWatch::GuestWriteWatchBeginUntrappedAccess_nid_postfix(pointer, size)) {}
    ~UntrappedImport() {
        if (held) GuestWriteWatch::GuestWriteWatchEndUntrappedAccess_nid_postfix(pointer, size);
    }
    UntrappedImport(const UntrappedImport&) = delete;
    UntrappedImport& operator=(const UntrappedImport&) = delete;
    bool Held() const { return held; }

private:
    const void* pointer;
    std::size_t size;
    bool held;
};

bool holdsRangeOver(const HostImport& entry, std::uint64_t begin, std::uint64_t end) {
    const auto over = [&](const std::shared_ptr<const GuestAllocations::Range>& range) { return range != nullptr && range->address < end && begin < range->address + range->bytes; };
    return (entry.base < end && begin < entry.base + entry.bytes) || over(entry.range) || std::any_of(entry.ranges.begin(), entry.ranges.end(), over);
}

std::pair<std::uint64_t, std::uint64_t> pinnedSpan(const HostImport& entry) {
    const auto base = entry.memoryBase != 0 ? entry.memoryBase : entry.base;
    return {base, base + (entry.pinnedBytes != 0 ? entry.pinnedBytes : entry.bytes)};
}

std::pair<std::uint64_t, std::uint64_t> touchedSpan(const HostImport& entry) {
    auto [begin, end] = pinnedSpan(entry);
    const auto cover = [&](std::uint64_t from, std::uint64_t to) {
        begin = std::min(begin, from);
        end = std::max(end, to);
    };
    cover(entry.base, entry.base + entry.bytes);
    if (entry.range != nullptr) cover(entry.range->address, entry.range->address + entry.range->bytes);
    for (const auto& range : entry.ranges) {
        if (range != nullptr) cover(range->address, range->address + range->bytes);
    }
    return {begin, end};
}

const GuestAllocations::Range* containingRange(const GuestAllocations::Lease& lease, std::uint64_t begin, std::uint64_t end);
bool runCovers(const GuestAllocations::Lease& lease, std::uint64_t begin, std::uint64_t end);
bool joinedCovers(const GuestAllocations::Lease& lease, std::uint64_t begin, std::uint64_t end);

bool retireFreesAtOnce(bool hold) {
    const auto* recorder = Recorder::Active();
    return recorder == nullptr || (!hold && recorder->Idle());
}

std::atomic<std::uint64_t> retiredImports{0};

void retireImport(VkDevice device, HostImports& state, std::map<std::uint64_t, HostImport>::iterator it, const GuestAllocations::Lease& lease, bool hold = true) {
#ifdef _WIN32
    auto* reading = forgetSettle(state, it->first);
#endif
    state.pendingImports.erase(it->first);
    // Results shadowed for the import reach its (old) buffer first where the memory is still a
    // readable registered range (the import retires because its registration vanished or changed
    // size); the holder below outlives the batch that copies them.
    RetireShadow(device, it->second, [&lease, joined = it->second.joined](std::uint64_t begin, std::uint64_t end) { return runCovers(lease, begin, end) || (joined && joinedCovers(lease, begin, end)); });
    if (persistentVramLazyEnabled()) flushLazyIntoRetiring(device, it->second);
    bumpEpoch(state, it->second.base, it->second.base + it->second.bytes);
    retiredImports.fetch_add(1, std::memory_order_release);
    state.liveBytes -= it->second.pinnedBytes;
    if (it->second.label) state.labelBytes -= std::min(state.labelBytes, it->second.pinnedBytes);
    DrainingImport draining;
    if (!hold && leaseWaitMode() != LeaseWaitMode::Locked) {
        std::tie(draining.begin, draining.end) = touchedSpan(it->second);
        draining.freed = std::make_shared<std::atomic<bool>>(false);
        state.draining.push_back(draining);
    }
    state.index.Erase(it->first);
    auto holder = std::make_shared<RetiredImport>(state.device, state.destroyBuffer, state.freeMemory, state.imports.extract(it));
    holder->freed = std::move(draining.freed);
#ifdef _WIN32
    if (reading != nullptr) {
        holder->Pin();
        reading->retired.push_back(holder);
        ++state.settlesParked;
    }
#endif
    if (retireFreesAtOnce(hold)) return;
    auto* recorder = Recorder::Active();
    if (hold) {
        holder->Pin();
        recorder->KeepThroughHold(std::move(holder));
    } else {
        holder->Pin();
        recorder->Keep(std::move(holder));
        if (leaseWaitMode() != LeaseWaitMode::Locked) {
            state.draining.back().recorder = recorder->Id();
            state.draining.back().serial = recorder->OpenSerial();
        }
    }
}

bool releaseParkedImports(HostImports& state, std::uint64_t begin, std::uint64_t end) {
    std::vector<std::shared_ptr<RetiredImport>> released;
    {
        std::lock_guard lock(state.mutex);
        for (auto device = state.parked.begin(); device != state.parked.end();) {
            auto& list = device->second;
            for (auto it = list.begin(); it != list.end();) {
                if (holdsRangeOver((*it)->node.mapped(), begin, end)) {
                    released.push_back(std::move(*it));
                    it = list.erase(it);
                } else {
                    ++it;
                }
            }
            device = list.empty() ? state.parked.erase(device) : std::next(device);
        }
    }
    return !released.empty();
}

#ifdef _WIN32
bool releaseSettleRetired(HostImports& state, std::uint64_t begin, std::uint64_t end) {
    std::vector<std::shared_ptr<RetiredImport>> released;
    {
        std::lock_guard lock(state.mutex);
        for (auto& [device, settle] : state.settles) {
            for (auto& batch : settle.batches) {
                const bool overlaps = std::any_of(batch.retired.begin(), batch.retired.end(), [&](const std::shared_ptr<RetiredImport>& holder) { return holdsRangeOver(holder->node.mapped(), begin, end); });
                if (!overlaps) continue;
                if (settleBatchRunning(settle, device, batch)) {
                    ++state.settleUnmapWaits;
                    waitSettleBatch(settle, device, batch);
                }
                for (const auto alias : batch.aliases) settle.settleDestroyBuffer(device, alias, nullptr);
                batch.aliases.clear();
                for (auto& holder : batch.retired) released.push_back(std::move(holder));
                batch.retired.clear();
            }
        }
    }
    return !released.empty();
}
#endif

#ifndef _WIN32
struct ImportFamilies {
    std::array<std::uint32_t, 3> indices{};
    std::uint32_t count = 0;
};

// A dma-buf import's buffer is used on the main queue, on the settle queue (settleImport) and, when
// sparse, on the sparse queue.
void shareDmaBufImport(const Context& context, VkBufferCreateInfo& info, ImportFamilies& families, bool sparse) {
    const auto add = [&](std::uint32_t family) {
        if (std::find(families.indices.begin(), families.indices.begin() + families.count, family) == families.indices.begin() + families.count) families.indices[families.count++] = family;
    };
    add(context.queueFamily);
    if (context.settleQueue != VK_NULL_HANDLE) add(context.settleFamily);
    if (sparse && context.sparseQueue != VK_NULL_HANDLE) add(context.sparseFamily);
    const bool concurrent = families.count > 1;
    info.sharingMode = concurrent ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE;
    info.queueFamilyIndexCount = concurrent ? families.count : 0u;
    info.pQueueFamilyIndices = concurrent ? families.indices.data() : nullptr;
}
#endif

VkResult createImportBuffer(const Context& context, VkExternalMemoryHandleTypeFlagBits handleType, VkDeviceSize size, VkBuffer* buffer) {
    const VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, nullptr, static_cast<VkExternalMemoryHandleTypeFlags>(handleType)};
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &external};
    info.size = size;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    return context.Function<PFN_vkCreateBuffer>("vkCreateBuffer")(context.device, &info, nullptr, buffer);
}

std::optional<std::uint32_t> coherentImportType(const Context& context, std::uint32_t types) {
    constexpr VkMemoryPropertyFlags coherent = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    std::optional<std::uint32_t> plain;
    for (std::uint32_t i = 0; i < context.memory.memoryTypeCount; ++i) {
        if ((types & (1u << i)) == 0) continue;
        const auto flags = context.memory.memoryTypes[i].propertyFlags;
        if ((flags & coherent) != coherent) continue;
        if ((flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0) return i;
        if (!plain.has_value()) plain = i;
    }
    return plain;
}

const char* bindImport(const Context& context, HostImport& entry, VkExternalMemoryHandleTypeFlagBits handleType, const void* import, std::uint32_t importTypes, bool& allocated, VkResult& failure, bool hostCoherent = false) {
    const auto failed = [&](const char* step, VkResult result) -> const char* {
        if (entry.buffer) context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer")(context.device, entry.buffer, nullptr);
        if (allocated && entry.memory) MemoryAccounting::Free(context, entry.memory);
        entry.buffer = VK_NULL_HANDLE;
        entry.memory = VK_NULL_HANDLE;
        failure = result;
        return step;
    };
    allocated = false;
    const VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, nullptr, static_cast<VkExternalMemoryHandleTypeFlags>(handleType)};
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &external};
    info.size = entry.bytes;
    // INDIRECT_BUFFER: DISPATCH_INDIRECT group counts are read in place (VulkanDevice::DispatchIndirect).
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
#ifndef _WIN32
    ImportFamilies families;
    if (handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT) shareDmaBufImport(context, info, families, false);
#endif
    VkBuffer buffer = VK_NULL_HANDLE;
    if (const auto result = context.Function<PFN_vkCreateBuffer>("vkCreateBuffer")(context.device, &info, nullptr, &buffer); result != VK_SUCCESS) return failed("vkCreateBuffer", result);
    entry.buffer = buffer;
    VkMemoryRequirements requirements{};
    context.Function<PFN_vkGetBufferMemoryRequirements>("vkGetBufferMemoryRequirements")(context.device, entry.buffer, &requirements);
    const auto types = requirements.memoryTypeBits & importTypes;
    if (types == 0) return failed("memory type selection", VK_ERROR_FORMAT_NOT_SUPPORTED);
    std::uint32_t type = static_cast<std::uint32_t>(std::countr_zero(types));
    if (hostCoherent && context.memory.memoryTypeCount != 0) {
        const auto coherent = coherentImportType(context, types);
        if (!coherent.has_value()) return failed("memory type selection without host coherency", VK_ERROR_FORMAT_NOT_SUPPORTED);
        type = *coherent;
    }
    const VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, import, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
    VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
    allocation.allocationSize = entry.bytes;
    allocation.memoryTypeIndex = type;
    if (const auto result = MemoryAccounting::Allocate(context, allocation, "guest memory import", &entry.memory); result != VK_SUCCESS) return failed("vkAllocateMemory", result);
    allocated = true;
    entry.memoryType = allocation.memoryTypeIndex;
    if (const auto result = context.Function<PFN_vkBindBufferMemory>("vkBindBufferMemory")(context.device, entry.buffer, entry.memory, 0); result != VK_SUCCESS) return failed("vkBindBufferMemory", result);
    const VkBufferDeviceAddressInfo addressInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, entry.buffer};
    entry.address = context.Function<PFN_vkGetBufferDeviceAddressKHR>("vkGetBufferDeviceAddressKHR")(context.device, &addressInfo);
    if (entry.address == 0) return failed("vkGetBufferDeviceAddressKHR", VK_ERROR_UNKNOWN);
    return nullptr;
}

const char* createHostPointerImport(const Context& context, HostImport& entry, VkResult& failure) {
    if (!context.hostPointerImport) {
        failure = VK_ERROR_EXTENSION_NOT_PRESENT;
        return "VK_EXT_external_memory_host";
    }
    void* const host = entry.alias != nullptr ? entry.alias : reinterpret_cast<void*>(entry.base);
    VkMemoryHostPointerPropertiesEXT pointer{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    if (const auto result = context.Function<PFN_vkGetMemoryHostPointerPropertiesEXT>("vkGetMemoryHostPointerPropertiesEXT")(context.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, host, &pointer); result != VK_SUCCESS) {
        failure = result;
        return "vkGetMemoryHostPointerPropertiesEXT";
    }
    const VkImportMemoryHostPointerInfoEXT import{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT, nullptr, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, host};
    bool allocated = false;
    return bindImport(context, entry, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, &import, pointer.memoryTypeBits, allocated, failure, true);
}

#ifndef _WIN32
int udmabufDevice() {
#ifdef __APPLE__
    return -1;
#endif
    static const int device = [] {
        const int result = open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
        if (result < 0) {
            const int error = errno;
            std::fprintf(stderr, "[gpu] open /dev/udmabuf: %s; shared direct memory is copied instead of imported, and GPU stores through FLAT/GLOBAL addresses do not reach it%s\n",
                std::strerror(error), error == EACCES ? " (give the user read-write access to /dev/udmabuf, for example through the kvm group)" : "");
        }
        return result;
    }();
    return device;
}

struct OwnedDescriptor {
    explicit OwnedDescriptor(int descriptor) : file(descriptor) {}
    OwnedDescriptor(const OwnedDescriptor&) = delete;
    OwnedDescriptor& operator=(const OwnedDescriptor&) = delete;
    ~OwnedDescriptor() {
        if (file >= 0) close(file);
    }
    int Release() { return std::exchange(file, -1); }
    int file;
};

constexpr std::size_t DmaBufRunLimit = 1024;

const char* createDmaBufImport(const Context& context, HostImport& entry, int file, std::span<const GuestArena::SharedBackingRun> runs, VkResult& failure) {
    OwnedDescriptor owned(file);
    const int device = udmabufDevice();
    int buffer = -1;
    if (device >= 0 && runs.size() == 1) {
        udmabuf_create request{};
        request.memfd = static_cast<std::uint32_t>(file);
        request.flags = UDMABUF_FLAGS_CLOEXEC;
        request.offset = runs[0].offset;
        request.size = runs[0].bytes;
        buffer = ioctl(device, UDMABUF_CREATE, &request);
    } else if (device >= 0) {
        std::vector<std::byte> storage(sizeof(udmabuf_create_list) + runs.size() * sizeof(udmabuf_create_item));
        auto* request = reinterpret_cast<udmabuf_create_list*>(storage.data());
        request->flags = UDMABUF_FLAGS_CLOEXEC;
        request->count = static_cast<std::uint32_t>(runs.size());
        for (std::size_t index = 0; index < runs.size(); ++index) request->list[index] = udmabuf_create_item{static_cast<std::uint32_t>(file), 0, runs[index].offset, runs[index].bytes};
        buffer = ioctl(device, UDMABUF_CREATE_LIST, request);
    }
    close(owned.Release());
    if (buffer < 0) {
        failure = VK_ERROR_INVALID_EXTERNAL_HANDLE;
        return device < 0 ? "open /dev/udmabuf" : runs.size() == 1 ? "UDMABUF_CREATE" : "UDMABUF_CREATE_LIST";
    }
    VkMemoryFdPropertiesKHR properties{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
    if (const auto result = context.Function<PFN_vkGetMemoryFdPropertiesKHR>("vkGetMemoryFdPropertiesKHR")(context.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, buffer, &properties); result != VK_SUCCESS) {
        close(buffer);
        failure = result;
        return "vkGetMemoryFdPropertiesKHR";
    }
    const VkImportMemoryFdInfoKHR import{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, nullptr, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, buffer};
    bool allocated = false;
    const char* step = bindImport(context, entry, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &import, properties.memoryTypeBits, allocated, failure);
    if (!allocated) close(buffer);
    entry.dmaBuf = step == nullptr;
    return step;
}
#endif

#ifndef _WIN32
constexpr std::uint64_t ImportChunkBytes = std::uint64_t{64} << 20u;
constexpr VkBufferUsageFlags ChunkImportUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
constexpr std::uint64_t SparseBlockBytes = 65536;

struct ImportChunk {
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkFreeMemory freeMemory = nullptr;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    std::uint32_t memoryType = 0;
    ImportChunk() = default;
    ImportChunk(const ImportChunk&) = delete;
    ImportChunk& operator=(const ImportChunk&) = delete;
    ~ImportChunk() {
        if (memory != VK_NULL_HANDLE) MemoryAccounting::Free(freeMemory, device, memory);
    }
};

struct ImportChunks {
    AgcDriver::Mutex mutex;
    VkDevice device = VK_NULL_HANDLE;
    std::map<std::tuple<dev_t, ino_t, std::uint64_t>, std::weak_ptr<ImportChunk>> chunks;
};

ImportChunks& Chunks() {
    static ImportChunks chunks;
    return chunks;
}

std::shared_ptr<ImportChunk> importChunk(const Context& context, int file, std::uint64_t start, std::uint32_t bufferTypes, const char*& step, VkResult& failure) {
    struct stat info {};
    if (fstat(file, &info) != 0) {
        failure = VK_ERROR_INVALID_EXTERNAL_HANDLE;
        step = "fstat of the shared backing";
        return nullptr;
    }
    auto& chunks = Chunks();
    std::lock_guard lock(chunks.mutex);
    if (chunks.device != context.device) {
        chunks.chunks.clear();
        chunks.device = context.device;
    }
    const auto key = std::make_tuple(info.st_dev, info.st_ino, start);
    if (const auto found = chunks.chunks.find(key); found != chunks.chunks.end()) {
        if (auto chunk = found->second.lock()) return chunk;
        chunks.chunks.erase(found);
    }
    if (static_cast<std::uint64_t>(info.st_size) < start + ImportChunkBytes) {
        failure = VK_ERROR_INVALID_EXTERNAL_HANDLE;
        step = "a chunk past the end of the shared backing";
        return nullptr;
    }
    udmabuf_create request{};
    request.memfd = static_cast<std::uint32_t>(file);
    request.flags = UDMABUF_FLAGS_CLOEXEC;
    request.offset = start;
    request.size = ImportChunkBytes;
    const int device = udmabufDevice();
    const int buffer = device < 0 ? -1 : ioctl(device, UDMABUF_CREATE, &request);
    if (buffer < 0) {
        failure = VK_ERROR_INVALID_EXTERNAL_HANDLE;
        step = device < 0 ? "open /dev/udmabuf" : "UDMABUF_CREATE";
        return nullptr;
    }
    VkMemoryFdPropertiesKHR properties{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
    if (const auto result = context.Function<PFN_vkGetMemoryFdPropertiesKHR>("vkGetMemoryFdPropertiesKHR")(context.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, buffer, &properties); result != VK_SUCCESS) {
        close(buffer);
        failure = result;
        step = "vkGetMemoryFdPropertiesKHR";
        return nullptr;
    }
    const auto types = properties.memoryTypeBits & bufferTypes;
    if (types == 0) {
        close(buffer);
        failure = VK_ERROR_FORMAT_NOT_SUPPORTED;
        step = "memory type selection";
        return nullptr;
    }
    const VkImportMemoryFdInfoKHR import{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, nullptr, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, buffer};
    const VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, &import, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
    VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
    allocation.allocationSize = ImportChunkBytes;
    allocation.memoryTypeIndex = static_cast<std::uint32_t>(std::countr_zero(types));
    auto chunk = std::make_shared<ImportChunk>();
    if (const auto result = MemoryAccounting::Allocate(context, allocation, "dma-buf import", &chunk->memory); result != VK_SUCCESS) {
        close(buffer);
        failure = result;
        step = "vkAllocateMemory";
        return nullptr;
    }
    chunk->device = context.device;
    chunk->freeMemory = context.Function<PFN_vkFreeMemory>("vkFreeMemory");
    chunk->memoryType = allocation.memoryTypeIndex;
    for (auto it = chunks.chunks.begin(); it != chunks.chunks.end();) it = it->second.expired() ? chunks.chunks.erase(it) : std::next(it);
    chunks.chunks[key] = chunk;
    return chunk;
}

const char* createChunkedDmaBufImport(const Context& context, HostImport& entry, int file, std::uint64_t offset, bool& fits, VkResult& failure) {
    auto start = offset / ImportChunkBytes * ImportChunkBytes;
    if (offset - start + entry.bytes > ImportChunkBytes && offset >= ImportChunkBytes / 2) start = (offset - ImportChunkBytes / 2) / ImportChunkBytes * ImportChunkBytes + ImportChunkBytes / 2;
    const auto within = offset - start;
    fits = entry.bytes != 0 && within + entry.bytes <= ImportChunkBytes;
    if (!fits) return nullptr;
    const VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, nullptr, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &external};
    info.size = entry.bytes;
    info.usage = ChunkImportUsage;
    ImportFamilies families;
    shareDmaBufImport(context, info, families, false);
    VkBuffer buffer = VK_NULL_HANDLE;
    if (const auto result = context.Function<PFN_vkCreateBuffer>("vkCreateBuffer")(context.device, &info, nullptr, &buffer); result != VK_SUCCESS) {
        failure = result;
        return "vkCreateBuffer";
    }
    const auto destroy = [&] { context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer")(context.device, buffer, nullptr); };
    VkMemoryRequirements requirements{};
    context.Function<PFN_vkGetBufferMemoryRequirements>("vkGetBufferMemoryRequirements")(context.device, buffer, &requirements);
    if (requirements.alignment == 0 || within % requirements.alignment != 0 || within + requirements.size > ImportChunkBytes) {
        destroy();
        fits = false;
        return nullptr;
    }
    const char* step = nullptr;
    auto chunk = importChunk(context, file, start, requirements.memoryTypeBits, step, failure);
    if (chunk == nullptr) {
        destroy();
        return step;
    }
    if (((requirements.memoryTypeBits >> chunk->memoryType) & 1u) == 0) {
        destroy();
        fits = false;
        return nullptr;
    }
    if (const auto result = context.Function<PFN_vkBindBufferMemory>("vkBindBufferMemory")(context.device, buffer, chunk->memory, within); result != VK_SUCCESS) {
        destroy();
        failure = result;
        return "vkBindBufferMemory";
    }
    const VkBufferDeviceAddressInfo addressInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, buffer};
    entry.buffer = buffer;
    entry.memory = VK_NULL_HANDLE;
    entry.address = context.Function<PFN_vkGetBufferDeviceAddressKHR>("vkGetBufferDeviceAddressKHR")(context.device, &addressInfo);
    entry.chunk = std::move(chunk);
    entry.dmaBuf = true;
    return nullptr;
}

constexpr VkBufferUsageFlags SparseImportUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT;

[[noreturn]] void throwSparseImport(const HostImport& entry, const char* step, VkResult result) {
    char text[256];
    std::snprintf(text, sizeof(text), "AGC graphics: sparse dma-buf import of 0x%llx+0x%llx failed at %s (%d)", static_cast<unsigned long long>(entry.base), static_cast<unsigned long long>(entry.bytes), step, static_cast<int>(result));
    throw std::runtime_error(text);
}

VkMemoryRequirements dmaBufBufferRequirements(const Context& context, const HostImport& entry, VkBufferCreateFlags flags, VkBufferUsageFlags usage, VkDeviceSize size, VkBuffer* kept) {
    const VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, nullptr, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &external};
    info.flags = flags;
    info.size = size;
    info.usage = usage;
    ImportFamilies families;
    shareDmaBufImport(context, info, families, (flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT) != 0);
    VkBuffer buffer = VK_NULL_HANDLE;
    if (const auto result = context.Function<PFN_vkCreateBuffer>("vkCreateBuffer")(context.device, &info, nullptr, &buffer); result != VK_SUCCESS) throwSparseImport(entry, "vkCreateBuffer", result);
    VkMemoryRequirements requirements{};
    context.Function<PFN_vkGetBufferMemoryRequirements>("vkGetBufferMemoryRequirements")(context.device, buffer, &requirements);
    if (kept != nullptr) {
        *kept = buffer;
    } else {
        context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer")(context.device, buffer, nullptr);
    }
    return requirements;
}

bool createSparseDmaBufImport(const Context& context, HostImport& entry, int file, std::span<const GuestArena::SharedBackingRun> runs) {
    if (runs.empty()) return false;
    const auto lead = runs[0].offset % SparseBlockBytes;
    const bool ownQueue = context.sparseQueue != VK_NULL_HANDLE && context.sparseQueueMutex != nullptr;
    if (!context.sparseBinding || (runs.size() == 1 && entry.bytes <= ImportChunkBytes / 2) || (!ownQueue && !GuestMemory::GpuMutex().HeldByThisThread()) || udmabufDevice() < 0) return false;
    struct stat backing {};
    if (fstat(file, &backing) != 0) throwSparseImport(entry, "fstat of the shared backing", VK_ERROR_INVALID_EXTERNAL_HANDLE);
    const auto chunkTypes = dmaBufBufferRequirements(context, entry, 0, ChunkImportUsage, ImportChunkBytes, nullptr).memoryTypeBits;
    VkBuffer buffer = VK_NULL_HANDLE;
    const auto requirements = dmaBufBufferRequirements(context, entry, VK_BUFFER_CREATE_SPARSE_BINDING_BIT, SparseImportUsage, lead + entry.bytes, &buffer);
    const auto alignment = requirements.alignment;
    struct Piece {
        std::uint64_t fileOffset;
        VkDeviceSize resource;
        VkDeviceSize bytes;
    };
    std::vector<Piece> pieces;
    bool chosen = alignment != 0 && ImportChunkBytes % alignment == 0 && (chunkTypes & ~requirements.memoryTypeBits) == 0 && (requirements.memoryTypeBits & chunkTypes) != 0;
    VkDeviceSize resource = 0;
    for (std::size_t index = 0; chosen && index < runs.size(); ++index) {
        const auto fileOffset = index == 0 ? runs[0].offset - lead : runs[index].offset;
        const VkDeviceSize bytes = index == 0 ? lead + runs[0].bytes : runs[index].bytes;
        const auto length = index + 1 == runs.size() ? requirements.size - resource : bytes;
        chosen = fileOffset % alignment == 0 && resource % alignment == 0 && (index + 1 == runs.size() || bytes % alignment == 0) && resource + bytes <= requirements.size &&
            (fileOffset + length + ImportChunkBytes - 1) / ImportChunkBytes * ImportChunkBytes <= static_cast<std::uint64_t>(backing.st_size);
        pieces.push_back({fileOffset, resource, length});
        resource += bytes;
    }
    const auto fail = [&](const char* step, VkResult result) {
        context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer")(context.device, buffer, nullptr);
        throwSparseImport(entry, step, result);
    };
    if (!chosen) {
        context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer")(context.device, buffer, nullptr);
        return false;
    }
    auto chunks = std::make_shared<std::vector<std::shared_ptr<ImportChunk>>>();
    std::vector<VkSparseMemoryBind> binds;
    for (const auto& piece : pieces) {
        for (VkDeviceSize done = 0; done < piece.bytes;) {
            const auto position = piece.fileOffset + done;
            const auto index = position / ImportChunkBytes;
            const auto within = position - index * ImportChunkBytes;
            const auto size = std::min<VkDeviceSize>(ImportChunkBytes - within, piece.bytes - done);
            const char* step = nullptr;
            VkResult failure = VK_SUCCESS;
            auto chunk = importChunk(context, file, index * ImportChunkBytes, requirements.memoryTypeBits, step, failure);
            if (chunk == nullptr) fail(step, failure);
            if (((requirements.memoryTypeBits >> chunk->memoryType) & 1u) == 0) fail("the memory type of a chunk import", VK_ERROR_FORMAT_NOT_SUPPORTED);
            binds.push_back({piece.resource + done, size, chunk->memory, within, 0});
            chunks->push_back(std::move(chunk));
            done += size;
        }
    }
    const VkSparseBufferMemoryBindInfo bufferBinds{buffer, static_cast<std::uint32_t>(binds.size()), binds.data()};
    VkBindSparseInfo bind{VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
    bind.bufferBindCount = 1;
    bind.pBufferBinds = &bufferBinds;
    const VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    if (const auto result = context.Function<PFN_vkCreateFence>("vkCreateFence")(context.device, &fenceInfo, nullptr, &fence); result != VK_SUCCESS) fail("vkCreateFence", result);
    VkResult bound = VK_SUCCESS;
    VkResult waited = VK_SUCCESS;
    {
        std::unique_lock<std::mutex> queueLock;
        if (ownQueue) queueLock = std::unique_lock(*context.sparseQueueMutex);
        {
            std::optional<Recorder::QueueAccess> queueAccess;
            if (!ownQueue) queueAccess.emplace();
            bound = context.Function<PFN_vkQueueBindSparse>("vkQueueBindSparse")(ownQueue ? context.sparseQueue : context.queue, 1, &bind, fence);
        }
        if (bound == VK_SUCCESS) waited = context.Function<PFN_vkWaitForFences>("vkWaitForFences")(context.device, 1, &fence, VK_TRUE, UINT64_MAX);
    }
    context.Function<PFN_vkDestroyFence>("vkDestroyFence")(context.device, fence, nullptr);
    if (bound != VK_SUCCESS) fail("vkQueueBindSparse", bound);
    if (waited != VK_SUCCESS) fail("vkWaitForFences", waited);
    const VkBufferDeviceAddressInfo addressInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, buffer};
    const auto address = context.Function<PFN_vkGetBufferDeviceAddressKHR>("vkGetBufferDeviceAddressKHR")(context.device, &addressInfo);
    if (address == 0) fail("vkGetBufferDeviceAddressKHR", VK_ERROR_UNKNOWN);
    entry.buffer = buffer;
    entry.memory = VK_NULL_HANDLE;
    entry.address = address + lead;
    entry.chunk = std::move(chunks);
    entry.dmaBuf = true;
    entry.lead = lead;
    return true;
}
#endif

#ifndef _WIN32
// The shared-backing resolver hands out a duplicated descriptor, so this function owns it on every
// exit. Neither import path below consumes it: a udmabuf holds its own reference to the memfd, so
// without closing the duplicate here every imported buffer leaks one descriptor.
const char* createBackingImport(const Context& context, HostImport& entry, int file, const GuestArena::SharedBackingRun* runs, std::size_t count, VkResult& failure) {
    bool fits = false;
    VkResult chunkFailure = VK_SUCCESS;
    OwnedDescriptor owned(file);
    if (count == 1 && createChunkedDmaBufImport(context, entry, owned.file, runs[0].offset, fits, chunkFailure) == nullptr && fits) return nullptr;
    if ((count > 1 || !fits) && createSparseDmaBufImport(context, entry, owned.file, std::span<const GuestArena::SharedBackingRun>(runs, count))) return nullptr;
    return createDmaBufImport(context, entry, owned.Release(), std::span<const GuestArena::SharedBackingRun>(runs, count), failure);
}

bool resolveBackingRuns(std::uint64_t rangeBase, std::uint64_t rangeBytes, int& file, std::array<GuestArena::SharedBackingRun, DmaBufRunLimit>& runs, std::size_t& count) {
    const auto base = static_cast<std::uintptr_t>(rangeBase);
    const auto bytes = static_cast<std::size_t>(rangeBytes);
    if (GuestArena::GuestArenaSharedBackingRuns_nid_postfix(base, bytes, &file, runs.data(), runs.size(), &count)) return true;
    std::uint64_t offset = 0;
    if (!GuestArena::GuestArenaSharedBacking_nid_postfix(base, bytes, &file, &offset)) return false;
    runs[0] = GuestArena::SharedBackingRun{offset, bytes};
    count = 1;
    return true;
}

bool resolveBackingRuns(const HostImport& entry, int& file, std::array<GuestArena::SharedBackingRun, DmaBufRunLimit>& runs, std::size_t& count) {
    return resolveBackingRuns(entry.base, entry.bytes, file, runs, count);
}

bool sharedBacked(const Context& context, std::uint64_t base, std::uint64_t bytes) {
    if (!context.dmaBufImport) return false;
    int file = -1;
    std::array<GuestArena::SharedBackingRun, DmaBufRunLimit> runs{};
    std::size_t count = 0;
    if (!resolveBackingRuns(base, bytes, file, runs, count)) return false;
    OwnedDescriptor owned(file);
    return true;
}

const char* createSharedBackingImport(const Context& context, HostImport& entry, VkResult& failure) {
    int file = -1;
    std::array<GuestArena::SharedBackingRun, DmaBufRunLimit> runs{};
    std::size_t count = 0;
    if (resolveBackingRuns(entry, file, runs, count)) return createBackingImport(context, entry, file, runs.data(), count, failure);
    failure = VK_ERROR_INVALID_EXTERNAL_HANDLE;
    return "shared backing runs";
}
#endif

const char* createImport(const Context& context, HostImport& entry, VkResult& failure, bool dmaBufFallback) {
    const char* step = createHostPointerImport(context, entry, failure);
#ifndef _WIN32
    if (step != nullptr && dmaBufFallback && context.dmaBufImport) step = createSharedBackingImport(context, entry, failure);
#else
    static_cast<void>(dmaBufFallback);
#endif
    return step;
}

#ifndef _WIN32
enum class ImportWatchRequest : std::uint8_t { Probe, Watch, Unwatch };

ImportWatchRequest importWatchRequest() {
    static const auto request = [] {
        const char* value = std::getenv("APS5_WRITE_WATCH_IMPORTS");
        if (value == nullptr || std::strcmp(value, "probe") == 0) return ImportWatchRequest::Probe;
        if (std::strcmp(value, "watch") == 0) return ImportWatchRequest::Watch;
        if (std::strcmp(value, "unwatch") == 0) return ImportWatchRequest::Unwatch;
        throw std::runtime_error(std::string("APS5_WRITE_WATCH_IMPORTS=") + value + ": expected probe, watch or unwatch");
    }();
    return request;
}
#endif

bool importsStale(const Context& context, const HostImports& state);

constexpr std::uint64_t settleFloorBytes = 0x100000;
constexpr std::uint64_t writeWatchBlockBytes = 0x10000;
#ifdef _WIN32
constexpr std::uint64_t settleBlockBytes = writeWatchBlockBytes;
constexpr std::uint64_t settlePageBytes = 0x1000;
std::uint64_t PrivateSettleFloorBytes() {
    static const std::uint64_t bytes = [] {
        const char* text = std::getenv("APS5_SETTLE_FLOOR_KIB");
        return text != nullptr ? std::strtoull(text, nullptr, 10) << 10u : settleBlockBytes + 1;
    }();
    return bytes;
}
constexpr auto settlePollPeriod = std::chrono::microseconds(100);
std::atomic<bool> deferredSettles{std::getenv("APS5_NO_DEFERRED_SETTLES") == nullptr};
#endif

ImportSettle& settleFor(const Context& context, HostImports& state) {
    auto& settle = state.settles[context.device];
    settle.destroyFence = context.Function<PFN_vkDestroyFence>("vkDestroyFence");
    settle.settleDestroyBuffer = context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer");
    settle.settleFreeMemory = context.Function<PFN_vkFreeMemory>("vkFreeMemory");
#ifdef _WIN32
    settle.waitForFences = context.Function<PFN_vkWaitForFences>("vkWaitForFences");
#endif
    return settle;
}

std::atomic<std::uint64_t> settledImports{0};

const char* settleImport(const Context& context, HostImports& state, const HostImport& entry, VkResult& result) {
    std::unique_lock queueLock(*context.settleQueueMutex);
    auto& settle = settleFor(context, state);
    if (settle.settleTarget == VK_NULL_HANDLE) {
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = 256;
        info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if ((result = context.Function<PFN_vkCreateBuffer>("vkCreateBuffer")(context.device, &info, nullptr, &settle.settleTarget)) != VK_SUCCESS) {
            settle.settleTarget = VK_NULL_HANDLE;
            return "vkCreateBuffer (settle)";
        }
        VkMemoryRequirements requirements{};
        context.Function<PFN_vkGetBufferMemoryRequirements>("vkGetBufferMemoryRequirements")(context.device, settle.settleTarget, &requirements);
        VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocation.allocationSize = requirements.size;
        allocation.memoryTypeIndex = static_cast<std::uint32_t>(std::countr_zero(requirements.memoryTypeBits));
        if ((result = MemoryAccounting::Allocate(context, allocation, "host import settle", &settle.settleMemory)) != VK_SUCCESS || (result = context.Function<PFN_vkBindBufferMemory>("vkBindBufferMemory")(context.device, settle.settleTarget, settle.settleMemory, 0)) != VK_SUCCESS) {
            context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer")(context.device, settle.settleTarget, nullptr);
            if (settle.settleMemory != VK_NULL_HANDLE) MemoryAccounting::Free(context, settle.settleMemory);
            settle.settleTarget = VK_NULL_HANDLE;
            settle.settleMemory = VK_NULL_HANDLE;
            return "the settle target";
        }
        VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocate.commandPool = context.settlePool;
        allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocate.commandBufferCount = 1;
        if ((result = context.Function<PFN_vkAllocateCommandBuffers>("vkAllocateCommandBuffers")(context.device, &allocate, &settle.settleCommands)) != VK_SUCCESS) {
            settle.settleCommands = VK_NULL_HANDLE;
            return "vkAllocateCommandBuffers (settle)";
        }
        const VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if ((result = context.Function<PFN_vkCreateFence>("vkCreateFence")(context.device, &fenceInfo, nullptr, &settle.settleFence)) != VK_SUCCESS) {
            settle.settleFence = VK_NULL_HANDLE;
            return "vkCreateFence (settle)";
        }
    }
    if (settle.settleCommands == VK_NULL_HANDLE || settle.settleFence == VK_NULL_HANDLE) return "the settle commands";
    VkBuffer source = entry.buffer;
    VkBuffer alias = VK_NULL_HANDLE;
    const auto run = [&]() -> const char* {
#ifdef _WIN32
        if (context.settleFamily != context.queueFamily) {
            VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
            external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
            VkBufferCreateInfo aliasInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &external};
            aliasInfo.size = std::min<VkDeviceSize>(entry.bytes, 65536);
            aliasInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            if ((result = context.Function<PFN_vkCreateBuffer>("vkCreateBuffer")(context.device, &aliasInfo, nullptr, &alias)) != VK_SUCCESS) return "vkCreateBuffer (settle alias)";
            if ((result = context.Function<PFN_vkBindBufferMemory>("vkBindBufferMemory")(context.device, alias, entry.memory, 0)) != VK_SUCCESS) return "vkBindBufferMemory (settle alias)";
            source = alias;
        }
#endif
        if ((result = context.Function<PFN_vkResetFences>("vkResetFences")(context.device, 1, &settle.settleFence)) != VK_SUCCESS) return "vkResetFences (settle)";
        if ((result = context.Function<PFN_vkResetCommandBuffer>("vkResetCommandBuffer")(settle.settleCommands, 0)) != VK_SUCCESS) return "vkResetCommandBuffer (settle)";
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if ((result = context.Function<PFN_vkBeginCommandBuffer>("vkBeginCommandBuffer")(settle.settleCommands, &begin)) != VK_SUCCESS) return "vkBeginCommandBuffer (settle)";
        const VkBufferCopy region{0, 0, 4};
        context.Function<PFN_vkCmdCopyBuffer>("vkCmdCopyBuffer")(settle.settleCommands, source, settle.settleTarget, 1, &region);
        if ((result = context.Function<PFN_vkEndCommandBuffer>("vkEndCommandBuffer")(settle.settleCommands)) != VK_SUCCESS) return "vkEndCommandBuffer (settle)";
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &settle.settleCommands;
        if ((result = context.Function<PFN_vkQueueSubmit>("vkQueueSubmit")(context.settleQueue, 1, &submit, settle.settleFence)) != VK_SUCCESS) return "vkQueueSubmit (settle)";
#ifdef _WIN32
        ++state.settlesWaited;
#endif
        if ((result = context.Function<PFN_vkWaitForFences>("vkWaitForFences")(context.device, 1, &settle.settleFence, VK_TRUE, 10'000'000'000ull)) != VK_SUCCESS) return "vkWaitForFences (settle)";
        return nullptr;
    };
    const char* step = run();
    if (step != nullptr) context.Function<PFN_vkQueueWaitIdle>("vkQueueWaitIdle")(context.settleQueue);
    if (alias != VK_NULL_HANDLE) context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer")(context.device, alias, nullptr);
    if (step == nullptr) settledImports.fetch_add(1, std::memory_order_relaxed);
    return step;
}

#ifdef _WIN32
const char* prepareSettleBatch(const Context& context, ImportSettle& settle, SettleBatch& batch, VkResult& result) {
    if (settle.batchTarget == VK_NULL_HANDLE) {
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = VkDeviceSize{settleBatchCount} * settleBatchCopies * 4u;
        info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if ((result = context.Function<PFN_vkCreateBuffer>("vkCreateBuffer")(context.device, &info, nullptr, &settle.batchTarget)) != VK_SUCCESS) {
            settle.batchTarget = VK_NULL_HANDLE;
            return "vkCreateBuffer (settle batch)";
        }
        VkMemoryRequirements requirements{};
        context.Function<PFN_vkGetBufferMemoryRequirements>("vkGetBufferMemoryRequirements")(context.device, settle.batchTarget, &requirements);
        VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocation.allocationSize = requirements.size;
        allocation.memoryTypeIndex = static_cast<std::uint32_t>(std::countr_zero(requirements.memoryTypeBits));
        if ((result = MemoryAccounting::Allocate(context, allocation, "host import batch", &settle.batchMemory)) != VK_SUCCESS || (result = context.Function<PFN_vkBindBufferMemory>("vkBindBufferMemory")(context.device, settle.batchTarget, settle.batchMemory, 0)) != VK_SUCCESS) {
            context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer")(context.device, settle.batchTarget, nullptr);
            if (settle.batchMemory != VK_NULL_HANDLE) MemoryAccounting::Free(context, settle.batchMemory);
            settle.batchTarget = VK_NULL_HANDLE;
            settle.batchMemory = VK_NULL_HANDLE;
            return "the settle batch target";
        }
    }
    if (batch.commands == VK_NULL_HANDLE) {
        VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocate.commandPool = context.pool;
        allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocate.commandBufferCount = 1;
        if ((result = context.Function<PFN_vkAllocateCommandBuffers>("vkAllocateCommandBuffers")(context.device, &allocate, &batch.commands)) != VK_SUCCESS) {
            batch.commands = VK_NULL_HANDLE;
            return "vkAllocateCommandBuffers (settle batch)";
        }
    }
    if (batch.fence == VK_NULL_HANDLE) {
        const VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if ((result = context.Function<PFN_vkCreateFence>("vkCreateFence")(context.device, &fenceInfo, nullptr, &batch.fence)) != VK_SUCCESS) {
            batch.fence = VK_NULL_HANDLE;
            return "vkCreateFence (settle batch)";
        }
    }
    return nullptr;
}

void dropWantedSettles(HostImports& state) {
    for (const auto base : state.settleWanted) {
        if (const auto settle = state.pendingSettles.find(base); settle != state.pendingSettles.end() && settle->second.phase == SettlePhase::Wanted) state.pendingSettles.erase(settle);
    }
    state.settleWanted.clear();
}

void submitSettleBatch(const Context& context, HostImports& state) {
    if (state.settleWanted.empty()) return;
    auto& deviceSettle = settleFor(context, state);
    const auto free = std::find_if(deviceSettle.batches.begin(), deviceSettle.batches.end(), [](const SettleBatch& batch) { return !batch.busy; });
    if (free == deviceSettle.batches.end()) return;
    const auto index = static_cast<std::size_t>(free - deviceSettle.batches.begin());
    auto& batch = *free;
    std::unique_lock queueLock(*context.settleQueueMutex);
    VkResult result = VK_SUCCESS;
    const auto destroyBuffer = context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer");
    const auto fail = [&](const char* step) {
        for (const auto alias : batch.aliases) destroyBuffer(context.device, alias, nullptr);
        batch.aliases.clear();
        for (const auto base : batch.bases) state.pendingSettles.erase(base);
        batch.bases.clear();
        dropWantedSettles(state);
        std::fprintf(stderr, "[gpu] settling host imports under %llu KiB without waiting failed at %s (%d); they stay compared\n", static_cast<unsigned long long>(PrivateSettleFloorBytes() >> 10u), step, static_cast<int>(result));
    };
    if (const char* step = prepareSettleBatch(context, deviceSettle, batch, result)) return fail(step);
    if ((result = context.Function<PFN_vkResetFences>("vkResetFences")(context.device, 1, &batch.fence)) != VK_SUCCESS) return fail("vkResetFences (settle batch)");
    if ((result = context.Function<PFN_vkResetCommandBuffer>("vkResetCommandBuffer")(batch.commands, 0)) != VK_SUCCESS) return fail("vkResetCommandBuffer (settle batch)");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if ((result = context.Function<PFN_vkBeginCommandBuffer>("vkBeginCommandBuffer")(batch.commands, &begin)) != VK_SUCCESS) return fail("vkBeginCommandBuffer (settle batch)");
    const auto copy = context.Resolved(&DeviceFunctions::cmdCopyBuffer, "vkCmdCopyBuffer");
    RecordMemoryBarrier(context, batch.commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    std::size_t consumed = 0;
    for (; consumed < state.settleWanted.size() && batch.bases.size() < settleBatchCopies; ++consumed) {
        const auto base = state.settleWanted[consumed];
        const auto settle = state.pendingSettles.find(base);
        if (settle == state.pendingSettles.end() || settle->second.phase != SettlePhase::Wanted) continue;
        const auto import = state.imports.find(base);
        if (import == state.imports.end() || !import->second.unwatched) {
            state.pendingSettles.erase(settle);
            continue;
        }
        const VkBufferCopy region{0, (VkDeviceSize{index} * settleBatchCopies + batch.bases.size()) * 4u, 4};
        copy(batch.commands, import->second.buffer, deviceSettle.batchTarget, 1, &region);
        settle->second = PendingSettle{SettlePhase::Submitted, index, context.device};
        batch.bases.push_back(base);
    }
    state.settleWanted.erase(state.settleWanted.begin(), state.settleWanted.begin() + static_cast<std::ptrdiff_t>(consumed));
    RecordMemoryBarrier(context, batch.commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_WRITE_BIT);
    if ((result = context.Function<PFN_vkEndCommandBuffer>("vkEndCommandBuffer")(batch.commands)) != VK_SUCCESS) return fail("vkEndCommandBuffer (settle batch)");
    if (batch.bases.empty()) return;
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &batch.commands;
    {
        const Recorder::QueueAccess queueAccess;
        result = context.Function<PFN_vkQueueSubmit>("vkQueueSubmit")(context.queue, 1, &submit, batch.fence);
    }
    if (result != VK_SUCCESS) return fail("vkQueueSubmit (settle batch)");
    batch.busy = true;
    state.settlesSubmitted += batch.bases.size();
}

void reapSettleBatches(const Context& context, HostImports& state) {
    const auto found = state.settles.find(context.device);
    if (found == state.settles.end()) return;
    auto& deviceSettle = found->second;
    const auto status = context.Resolved(&DeviceFunctions::getFenceStatus, "vkGetFenceStatus");
    for (std::size_t index = 0; index < deviceSettle.batches.size(); ++index) {
        auto& batch = deviceSettle.batches[index];
        if (!batch.busy) continue;
        const auto result = status(context.device, batch.fence);
        if (result == VK_NOT_READY) continue;
        for (const auto base : batch.bases) {
            const auto settle = state.pendingSettles.find(base);
            if (settle == state.pendingSettles.end() || settle->second.phase != SettlePhase::Submitted || settle->second.batch != index || settle->second.device != context.device) continue;
            if (result != VK_SUCCESS) {
                state.pendingSettles.erase(settle);
                continue;
            }
            settle->second.phase = SettlePhase::Settled;
            state.settleReady.push_back(base);
        }
        for (const auto alias : batch.aliases) deviceSettle.settleDestroyBuffer(context.device, alias, nullptr);
        batch.aliases.clear();
        batch.retired.clear();
        batch.bases.clear();
        batch.busy = false;
    }
}

bool comparedImportShares(const HostImports& state, std::uint64_t own, std::uint64_t begin, std::uint64_t end) {
    const auto shares = [&](const HostImport& entry) { return entry.unwatched && entry.memoryBase < end && begin < entry.memoryBase + entry.pinnedBytes; };
    for (const auto& [base, entry] : state.imports) {
        if (base != own && shares(entry)) return true;
    }
    for (const auto& [device, list] : state.parked) {
        for (const auto& retired : list) {
            if (shares(retired->node.mapped())) return true;
        }
    }
    return false;
}

void rewatchSettledImports(HostImports& state) {
    if (state.settleReady.empty()) return;
    std::vector<std::uint64_t> bases;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    for (const auto base : state.settleReady) {
        const auto settle = state.pendingSettles.find(base);
        if (settle == state.pendingSettles.end() || settle->second.phase != SettlePhase::Settled) continue;
        state.pendingSettles.erase(settle);
        const auto import = state.imports.find(base);
        if (import == state.imports.end() || !import->second.unwatched) continue;
        const auto first = base & ~(settleBlockBytes - 1);
        const auto stop = (base + import->second.bytes + settleBlockBytes - 1) & ~(settleBlockBytes - 1);
        if ((first != base || stop != base + import->second.bytes) && comparedImportShares(state, base, first, stop)) continue;
        const std::array<std::pair<std::uint64_t, std::uint64_t>, 1> span{{{first, stop}}};
        static const bool keepUnderImages = std::getenv("APS5_NO_REWATCH_UNDER_IMAGES") != nullptr;
        if (keepUnderImages && StorageTexture::AnyLiveOverlaps(span)) {
            ++state.settlesKeptCompared;
            continue;
        }
        if (DepthSurfacePendingResultsOverlap(first, stop - first)) {
            ++state.settlesKeptCompared;
            continue;
        }
        bases.push_back(base);
        ranges.emplace_back(base & ~(settlePageBytes - 1), (base + import->second.bytes + settlePageBytes - 1) & ~(settlePageBytes - 1));
    }
    state.settleReady.clear();
    if (ranges.empty()) return;
    GuestMemory::Rewatch(ranges);
    for (const auto base : bases) {
        const auto import = state.imports.find(base);
        if (import == state.imports.end() || !GuestMemory::Watched(base, static_cast<std::size_t>(import->second.bytes))) continue;
        import->second.unwatched = false;
        ++state.settlesRewatched;
    }
}

void settleUnwatchedImports(const Context& context, HostImports& state) {
    if (state.pendingSettles.empty() || importsStale(context, state) || context.settleQueue == VK_NULL_HANDLE || context.settleQueueMutex == nullptr || !GuestMemory::GpuMutex().HeldByThisThread()) return;
    const auto now = std::chrono::steady_clock::now();
    if (now - state.settlePolled < settlePollPeriod) return;
    state.settlePolled = now;
    reapSettleBatches(context, state);
    rewatchSettledImports(state);
    submitSettleBatch(context, state);
}

void settleImportsNow(const Context& context, HostImports& state, std::uint64_t begin, std::uint64_t end) {
    if (context.settleQueue == VK_NULL_HANDLE || context.settleQueueMutex == nullptr || !GuestMemory::GpuMutex().HeldByThisThread()) return;
    std::vector<std::uint64_t> needed;
    auto it = state.imports.lower_bound(begin);
    if (it != state.imports.begin()) --it;
    for (; it != state.imports.end() && it->first < end; ++it) {
        auto& entry = it->second;
        if (entry.base + entry.bytes <= begin || !entry.unwatched) continue;
        auto settle = state.pendingSettles.find(it->first);
        if (settle == state.pendingSettles.end()) {
            if (!entry.settleOnDemand || !deferredSettles.load(std::memory_order_relaxed)) continue;
            entry.settleOnDemand = false;
            settle = state.pendingSettles.insert_or_assign(it->first, PendingSettle{}).first;
        }
        if (settle->second.phase == SettlePhase::Wanted) {
            std::erase(state.settleWanted, it->first);
            state.settleWanted.insert(state.settleWanted.begin(), it->first);
        }
        needed.push_back(it->first);
    }
    if (needed.empty()) return;
    auto& deviceSettle = settleFor(context, state);
    const auto wanted = [&] {
        return std::any_of(needed.begin(), needed.end(), [&](std::uint64_t base) {
            const auto settle = state.pendingSettles.find(base);
            return settle != state.pendingSettles.end() && settle->second.phase == SettlePhase::Wanted;
        });
    };
    while (wanted()) {
        if (std::all_of(deviceSettle.batches.begin(), deviceSettle.batches.end(), [](const SettleBatch& batch) { return batch.busy; })) {
            for (const auto& batch : deviceSettle.batches) waitSettleBatch(deviceSettle, context.device, batch);
            reapSettleBatches(context, state);
        }
        submitSettleBatch(context, state);
    }
    for (const auto base : needed) {
        const auto settle = state.pendingSettles.find(base);
        if (settle != state.pendingSettles.end() && settle->second.phase == SettlePhase::Submitted && settle->second.device == context.device) waitSettleBatch(deviceSettle, context.device, deviceSettle.batches[settle->second.batch]);
    }
    reapSettleBatches(context, state);
    rewatchSettledImports(state);
}
#endif

void decideImportWatch(const Context& context, HostImports& state) {
    if (state.watchDevice == context.device) return;
#ifdef _WIN32
    state.watchDevice = context.device;
    state.unwatchImports = true;
    state.unwatchDmaBufImports = false;
    state.watchPrivateImports = false;
    state.dmaBufSelected = false;
    if (context.hostImportAlignment == 0 || !GuestMemory::WriteWatched()) return;
    if (context.settleQueue == VK_NULL_HANDLE || context.settleQueueMutex == nullptr) {
        std::fprintf(stderr, "[write-watch] Windows direct host imports use comparisons (no second queue to settle imports on); separate shared aliases retain guest write tracking\n");
        return;
    }
    const auto probe = ProbeImportWriteProtection(context);
    if (probe.failure != nullptr) {
        std::fprintf(stderr, "[write-watch] host imports of write-watched memory keep the write watch: unknown (probe failed at %s, %d); direct host imports use comparisons, separate shared aliases retain guest write tracking\n", probe.failure, static_cast<int>(probe.result));
        return;
    }
    state.watchPrivateImports = probe.writtenAfterSettle == 0 && probe.writtenAfterSubmit == 0 && probe.writtenAfterSecondSubmit == 0 && probe.writtenAfterFill == 0 && probe.writtenByCpu != 0;
    std::fprintf(stderr, "[write-watch] host imports of write-watched memory keep the write watch: %s (%u of %u scratch pages reported written at the import, %u by its 4-byte settle read, %u after it, %u after a full GPU read, %u after a second, %u after a GPU write, %u after a CPU store); direct host imports of private memory %s, separate shared aliases retain guest write tracking\n", state.watchPrivateImports ? "yes" : "no", probe.writtenAtImport, probe.pages, probe.writtenDuringSettle, probe.writtenAfterSettle, probe.writtenAfterSubmit, probe.writtenAfterSecondSubmit, probe.writtenAfterFill, probe.writtenByCpu, state.watchPrivateImports ? "are settled and stay watched" : "use comparisons");
#else
    const auto request = importWatchRequest();
    state.watchDevice = context.device;
    state.unwatchImports = false;
    state.unwatchDmaBufImports = false;
    state.dmaBufSelected = false;
    if (context.hostImportAlignment == 0) return;
    if (!GuestMemory::WriteWatched()) {
        // Without a write watch the write-protection probes cannot measure, but the dma-buf
        // coherence probe still runs: its stale measurement is a plain CPU read after a GPU
        // fill. Leaving it unmeasured kept dmaBufImportsCoherent at its default and skipped
        // the dma-buf fallback, which forced the copy path on these devices.
        if (context.dmaBufImport) {
            const auto dmaBuf = ProbeDmaBufImportWriteProtection(context);
            if (dmaBuf.failure != nullptr) {
                std::fprintf(stderr, "[write-watch] no write watch: host imports are compared; dma-buf coherence not measured (probe failed at %s, %d), dma-buf imports %s used\n", dmaBuf.failure, static_cast<int>(dmaBuf.result), state.dmaBufImportsCoherent ? "are" : "are not");
            } else {
                state.dmaBufImportsCoherent = dmaBuf.staleAfterFill == 0;
                std::fprintf(stderr, "[write-watch] no write watch: host imports are compared; dma-buf imports %s CPU-coherent (%u of %u pages stale after a GPU store over CPU writes)\n", state.dmaBufImportsCoherent ? "are" : "are not", dmaBuf.staleAfterFill, dmaBuf.pages);
            }
        }
        return;
    }
    if (request == ImportWatchRequest::Watch) {
        std::fprintf(stderr, "[write-watch] host imports stay watched (APS5_WRITE_WATCH_IMPORTS=watch)\n");
        return;
    }
    if (request == ImportWatchRequest::Unwatch) {
        state.unwatchImports = true;
        state.unwatchDmaBufImports = true;
        std::fprintf(stderr, "[write-watch] host imports are compared, not watched (APS5_WRITE_WATCH_IMPORTS=unwatch)\n");
        return;
    }
    const auto probe = context.hostPointerImport ? ProbeImportWriteProtection(context) : ImportProbe{};
    if (!context.hostPointerImport) {
        state.unwatchImports = true;
        std::fprintf(stderr, "[write-watch] no host pointer imports (the device has no VK_EXT_external_memory_host); only dma-buf imports are probed\n");
    } else if (probe.failure != nullptr) {
        state.unwatchImports = true;
        std::fprintf(stderr, "[write-watch] host imports resolve write protection: unknown (probe failed at %s, %d); imported ranges are compared\n", probe.failure, static_cast<int>(probe.result));
    } else {
        state.unwatchImports = probe.writtenAfterSubmit != 0 || probe.writtenAfterFill != 0;
        std::fprintf(stderr, "[write-watch] host imports resolve write protection: %s (%u of %u scratch pages written after a GPU read, %u after a GPU write, %u after the import); imported ranges %s\n", state.unwatchImports ? "yes" : "no", probe.writtenAfterSubmit, probe.pages, probe.writtenAfterFill, probe.writtenAtImport, state.unwatchImports ? "are compared" : "stay watched");
    }
    state.unwatchDmaBufImports = state.unwatchImports;
    if (!context.dmaBufImport) return;
    const auto dmaBuf = ProbeDmaBufImportWriteProtection(context);
    if (dmaBuf.failure != nullptr) {
        state.unwatchDmaBufImports = true;
        std::fprintf(stderr, "[write-watch] dma-buf imports keep write protection: unknown (probe failed at %s, %d); imported ranges are compared\n", dmaBuf.failure, static_cast<int>(dmaBuf.result));
        return;
    }
    state.unwatchDmaBufImports = dmaBuf.writtenAfterSubmit != 0 || dmaBuf.writtenAfterFill != 0 || dmaBuf.writtenByCpu == 0;
    state.dmaBufImportsCoherent = dmaBuf.staleAfterFill == 0;
    std::fprintf(stderr, "[write-watch] dma-buf imports keep write protection: %s (%u of %u scratch pages written after a GPU read, %u after a GPU write, %u after the import, %u seen after a CPU store, %u stale after a GPU store over CPU writes); imported ranges %s%s\n", state.unwatchDmaBufImports ? "no" : "yes", dmaBuf.writtenAfterSubmit, dmaBuf.pages, dmaBuf.writtenAfterFill, dmaBuf.writtenAtImport, dmaBuf.writtenByCpu, dmaBuf.staleAfterFill, state.unwatchDmaBufImports ? "are compared" : "stay watched", state.dmaBufImportsCoherent ? "" : "; dma-buf imports are not CPU-coherent and are not used");
    state.dmaBufSelected = state.unwatchImports && !state.unwatchDmaBufImports && state.dmaBufImportsCoherent;
#endif
}

#ifdef _WIN32
bool settlesPrivateImports(const Context& context, const HostImports& state) {
    return state.watchPrivateImports && context.settleQueue != VK_NULL_HANDLE && context.settleQueueMutex != nullptr;
}
#endif

struct ImportWatching {
    bool settled = false;
    bool hostPointer = false;
    bool dmaBuf = false;
};

ImportWatching importWatching(const Context& context, HostImports& state, bool alias, bool writable, std::uint64_t bytes) {
    decideImportWatch(context, state);
#ifdef _WIN32
    const bool settled = !alias && settlesPrivateImports(context, state) && writable && bytes >= PrivateSettleFloorBytes();
    const bool watched = alias || !state.unwatchImports || settled;
    return {settled, watched, watched};
#else
    static_cast<void>(alias);
    static_cast<void>(writable);
    static_cast<void>(bytes);
    return {false, !state.unwatchImports, !state.unwatchDmaBufImports};
#endif
}

#ifdef _WIN32
struct ImportPages {
    bool committed = true;
    bool writable = true;
    bool readOnly = true;
    bool shared = true;
    MEMORY_BASIC_INFORMATION refused{};
};

bool writableProtection(std::uint32_t protection) {
    protection &= 0xffu;
    return protection == PAGE_READWRITE || protection == PAGE_EXECUTE_READWRITE || protection == PAGE_WRITECOPY || protection == PAGE_EXECUTE_WRITECOPY;
}

ImportPages importPages(std::uint64_t base, std::uint64_t bytes, bool opening = false) {
    ImportPages pages;
    for (std::uint64_t cursor = base; cursor < base + bytes;) {
        MEMORY_BASIC_INFORMATION info{};
        bool queried = VirtualQuery(reinterpret_cast<const void*>(cursor), &info, sizeof(info)) != 0;
        if (queried && info.State != MEM_COMMIT) queried = GuestArena::GuestArenaQuerySettled_nid_no_patch(static_cast<std::uintptr_t>(cursor), &info);
        if (!queried || info.State != MEM_COMMIT || (info.Protect & (PAGE_NOACCESS | PAGE_GUARD)) != 0) {
            pages.committed = false;
            return pages;
        }
        const auto protection = info.Protect & 0xffu;
        const bool pageWritable = (info.Type == MEM_PRIVATE || info.Type == MEM_IMAGE) && writableProtection(protection);
        const bool pageReadOnly = (info.Type != MEM_MAPPED || (info.AllocationProtect & 0xffu) == PAGE_READONLY) && (protection == PAGE_READONLY || protection == PAGE_EXECUTE_READ);
        if (!pageReadOnly) pages.readOnly = false;
        if (info.Type != MEM_MAPPED) pages.shared = false;
        if (info.Type != MEM_MAPPED && !pageWritable && !pageReadOnly && pages.refused.BaseAddress == nullptr) pages.refused = info;
        if (!pageWritable) pages.writable = false;
        if (opening && !pages.writable && !pages.shared) return pages;
        cursor = reinterpret_cast<std::uint64_t>(info.BaseAddress) + info.RegionSize;
    }
    return pages;
}
#endif

std::shared_ptr<const GuestAllocations::Range> leasedRangeOwner(const GuestAllocations::Lease& lease, std::uint64_t base) {
    const auto found = std::lower_bound(lease.begin(), lease.end(), base, [](const auto& range, std::uint64_t value) { return range->address < value; });
    return found != lease.end() && (*found)->address == base ? *found : nullptr;
}

std::shared_ptr<const GuestAllocations::Range> leasedRangeOwner(const GuestAllocations::Lease& lease, std::uint64_t begin, std::uint64_t end) {
    const auto found = std::upper_bound(lease.begin(), lease.end(), begin, [](std::uint64_t value, const auto& range) { return value < range->address; });
    if (found == lease.begin()) return nullptr;
    const auto& range = *std::prev(found);
    return begin >= range->address && end <= range->address + range->bytes ? range : nullptr;
}

struct ImportRun {
    std::uint64_t base = 0;
    std::uint64_t bytes = 0;
    std::vector<std::shared_ptr<const GuestAllocations::Range>> ranges;
};

bool importStaysWatched(const Context& context, HostImports& state, const ImportRun& run) {
    if (std::any_of(run.ranges.begin(), run.ranges.end(), [](const auto& range) { return !range->HostWritable(); })) return false;
    if (!GuestMemory::Watched(run.base, static_cast<std::size_t>(run.bytes))) return false;
#ifdef _WIN32
    MEMORY_BASIC_INFORMATION first{};
    if (!importWatching(context, state, false, true, run.bytes).hostPointer && (VirtualQuery(reinterpret_cast<const void*>(run.base), &first, sizeof(first)) == 0 || first.Type != MEM_MAPPED)) return false;
    const auto pages = importPages(run.base, run.bytes, true);
    if (!pages.committed || (!pages.writable && !pages.shared)) return false;
    return importWatching(context, state, !pages.writable, pages.writable, run.bytes).hostPointer;
#else
    const auto watching = importWatching(context, state, false, true, run.bytes);
    return sharedBacked(context, run.base, run.bytes) ? watching.dmaBuf && (watching.hostPointer || state.dmaBufSelected) : watching.hostPointer;
#endif
}

bool continuesRun(const GuestAllocations::Range& before, const GuestAllocations::Range& after) {
    return before.address + before.bytes == after.address && before.HostReadable() && after.HostReadable() && before.readable == after.readable && before.writable == after.writable && before.gpu == after.gpu && before.HostWritable() == after.HostWritable();
}

std::size_t leasedIndexContaining(const GuestAllocations::Lease& lease, std::uint64_t address) {
    const auto found = std::upper_bound(lease.begin(), lease.end(), address, [](std::uint64_t value, const auto& range) { return value < range->address; });
    if (found == lease.begin()) return lease.size();
    const auto index = static_cast<std::size_t>(std::prev(found) - lease.begin());
    const auto& range = *lease[index];
    return range.HostReadable() && address < range.address + range.bytes ? index : lease.size();
}

std::atomic<std::uint64_t> importWindow{0};

ImportRun leasedRun(const GuestAllocations::Lease& lease, std::size_t first, std::size_t last) {
    ImportRun run{lease[first]->address, lease[last]->address + lease[last]->bytes - lease[first]->address, {}};
    run.ranges.assign(lease.begin() + static_cast<std::ptrdiff_t>(first), lease.begin() + static_cast<std::ptrdiff_t>(last) + 1);
    return run;
}

template<typename Remembered>
const Remembered* rememberedRun(const std::map<std::pair<std::uint64_t, std::uint64_t>, Remembered>& runs, const GuestAllocations::Lease& lease, std::size_t first, std::size_t last) {
    const auto base = lease[first]->address;
    const auto found = runs.find({base, lease[last]->address + lease[last]->bytes - base});
    if (found == runs.end() || found->second.ranges.size() != last - first + 1) return nullptr;
    for (std::size_t index = first; index <= last; ++index) {
        const auto& remembered = found->second.ranges[index - first];
        if (remembered.owner_before(lease[index]) || lease[index].owner_before(remembered)) return nullptr;
    }
    return &found->second;
}

bool stillRefused(const HostImports& state, const ImportRefusal* refusal, std::uint64_t budget) {
    return refusal != nullptr && budget != 0 && budget <= refusal->budget && pinnedTotal(state) >= refusal->pinnedBytes;
}

struct RunBounds {
    std::size_t first = 0;
    std::size_t last = 0;
    bool found = false;
};

std::pair<std::size_t, std::size_t> walkRun(const GuestAllocations::Lease& lease, std::size_t index, std::uint64_t low, std::uint64_t high) {
    auto first = index;
    while (first > 0 && lease[first - 1]->address >= low && continuesRun(*lease[first - 1], *lease[first])) --first;
    auto last = index;
    while (last + 1 < lease.size() && lease[last + 1]->address + lease[last + 1]->bytes <= high && continuesRun(*lease[last], *lease[last + 1])) ++last;
    return {first, last};
}

std::pair<std::size_t, std::size_t> continuedRun(const GuestAllocations::Lease& lease, std::size_t index, std::uint64_t window, std::uint64_t low, std::uint64_t high) {
    static const bool memo = std::getenv("APS5_NO_RUN_MEMO") == nullptr;
    if (!memo) return walkRun(lease, index, low, high);
    struct Memo {
        std::weak_ptr<const GuestAllocations::Lease::Ranges> snapshot;
        std::size_t index = 0;
        std::uint64_t window = 0;
        std::uint64_t low = 0;
        std::pair<std::size_t, std::size_t> run;
    };
    struct MemoStorage {};
    auto& memos = HostThreadLocal<std::array<Memo, 1024>, MemoStorage>();
    const auto& snapshot = lease.Snapshot();
    const auto block = window != 0 ? low / window : 0;
    const auto slot = (reinterpret_cast<std::uintptr_t>(snapshot.get()) / 16u ^ index * 0x9e3779b1u ^ block * 0x85ebca6bu) % memos.size();
    auto& entry = memos[slot];
    if (!entry.snapshot.owner_before(snapshot) && !snapshot.owner_before(entry.snapshot) && entry.index == index && entry.window == window && entry.low == low) return entry.run;
    entry = Memo{snapshot, index, window, low, walkRun(lease, index, low, high)};
    return entry.run;
}

bool joinedWithin(const HostImports& state, std::uint64_t begin, std::uint64_t end) {
    auto it = state.imports.lower_bound(begin);
    if (it != state.imports.begin() && std::prev(it)->second.joined && std::prev(it)->first + std::prev(it)->second.bytes > begin) return true;
    for (; it != state.imports.end() && it->first < end; ++it) {
        if (it->second.joined) return true;
    }
    return false;
}

RunBounds importRunBounds(const GuestAllocations::Lease& lease, std::uint64_t address, std::uint64_t largest = std::numeric_limits<std::uint64_t>::max(), std::uint64_t budget = 0) {
    const auto index = leasedIndexContaining(lease, address);
    if (index == lease.size()) return {};
    const RunBounds single{index, index, true};
    const auto& containing = *lease[index];
    const auto& state = Imports();
    const auto window = importWindow.load(std::memory_order_relaxed);
    std::uint64_t low = 0;
    std::uint64_t high = std::numeric_limits<std::uint64_t>::max();
    if (window != 0) {
        low = address / window * window;
        high = low + window;
        if (containing.address < low || containing.address + containing.bytes > high) return single;
    }
    const auto [first, last] = continuedRun(lease, index, window, low, high);
    const auto skipped = [&](std::size_t from, std::size_t to) { return rememberedRun(state.failedBlocks, lease, from, to) != nullptr || stillRefused(state, rememberedRun(state.refusals, lease, from, to), budget); };
    if (window == 0) return first == last || lease[last]->address + lease[last]->bytes - lease[first]->address > largest || skipped(first, last) ? single : RunBounds{first, last, true};
    const auto bounding = [&](std::size_t from, std::size_t to, std::uint64_t value, bool start) {
        const auto found = std::lower_bound(lease.begin() + static_cast<std::ptrdiff_t>(from), lease.begin() + static_cast<std::ptrdiff_t>(to) + 1, value, [start](const auto& range, std::uint64_t wanted) { return (start ? range->address : range->address + range->bytes) < wanted; });
        const auto position = static_cast<std::size_t>(found - lease.begin());
        return position <= to && (start ? (*found)->address : (*found)->address + (*found)->bytes) == value ? position : lease.size();
    };
    for (auto size = window; size >= containing.bytes; size /= 2) {
        if (size > largest) continue;
        const auto blockLow = address / size * size;
        const auto blockHigh = blockLow + size;
        if (containing.address < blockLow || containing.address + containing.bytes > blockHigh) break;
        if (blockLow < lease[first]->address || blockHigh > lease[last]->address + lease[last]->bytes) continue;
        const auto blockFirst = bounding(first, index, blockLow, true);
        const auto blockLast = bounding(index, last, blockHigh, false);
        if (blockFirst == lease.size() || blockLast == lease.size()) continue;
        if (blockFirst == blockLast) break;
        if (skipped(blockFirst, blockLast) || joinedWithin(state, blockLow, blockHigh)) continue;
        return {blockFirst, blockLast, true};
    }
    return single;
}

ImportRun importRun(const GuestAllocations::Lease& lease, std::uint64_t address, std::uint64_t largest = std::numeric_limits<std::uint64_t>::max(), std::uint64_t budget = 0) {
    const auto bounds = importRunBounds(lease, address, largest, budget);
    return bounds.found ? leasedRun(lease, bounds.first, bounds.last) : ImportRun{};
}

template<typename Entry>
bool sameRun(const Entry& entry, const GuestAllocations::Lease& lease, const RunBounds& bounds) {
    if (!bounds.found || lease[bounds.first]->address != entry.base || lease[bounds.last]->address + lease[bounds.last]->bytes - entry.base != entry.bytes || bounds.last - bounds.first + 1 != entry.ranges.size()) return false;
    for (std::size_t index = 0; index < entry.ranges.size(); ++index) {
        if (entry.ranges[index].owner_before(lease[bounds.first + index]) || lease[bounds.first + index].owner_before(entry.ranges[index])) return false;
    }
    return true;
}

ImportRun exactRun(const GuestAllocations::Lease& lease, std::uint64_t base, std::uint64_t bytes) {
    const auto first = leasedIndexContaining(lease, base);
    if (first == lease.size() || lease[first]->address != base) return {};
    auto last = first;
    while (lease[last]->address + lease[last]->bytes < base + bytes) {
        if (last + 1 == lease.size() || !continuesRun(*lease[last], *lease[last + 1])) return {};
        ++last;
    }
    return lease[last]->address + lease[last]->bytes == base + bytes ? leasedRun(lease, first, last) : ImportRun{};
}

bool runCovers(const GuestAllocations::Lease& lease, std::uint64_t begin, std::uint64_t end) {
    const auto bounds = importRunBounds(lease, begin);
    return bounds.found && end <= lease[bounds.last]->address + lease[bounds.last]->bytes;
}

ImportRun crossedRun(const GuestAllocations::Lease& lease, std::uint64_t begin, std::uint64_t end) {
    auto last = leasedIndexContaining(lease, begin);
    if (last == lease.size()) return {};
    const auto first = last;
    while (lease[last]->address + lease[last]->bytes < end) {
        if (last + 1 == lease.size() || !continuesRun(*lease[last], *lease[last + 1])) return {};
        ++last;
    }
    if (first == last) return {};
    ImportRun run{lease[first]->address, lease[last]->address + lease[last]->bytes - lease[first]->address, {}};
    run.ranges.assign(lease.begin() + static_cast<std::ptrdiff_t>(first), lease.begin() + static_cast<std::ptrdiff_t>(last) + 1);
    return run;
}

bool JoinStraddleHead() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_JOIN_STRADDLE_HEAD");
        return value != nullptr && value[0] != '\0' && std::string_view(value) != "0";
    }();
    return enabled;
}

ImportRun joinedRun(const GuestAllocations::Lease& lease, std::uint64_t begin, std::uint64_t end, bool straddling = false) {
    const auto window = importWindow.load(std::memory_order_relaxed);
    if (window == 0) return {};
    auto run = crossedRun(lease, begin, end);
    if (run.ranges.empty()) return run;
    if (std::all_of(run.ranges.begin(), run.ranges.end(), [window](const auto& range) { return range->bytes > window; })) return run;
    if (begin == run.base) return run;
    if (run.ranges.front()->bytes > window && run.bytes - run.ranges.front()->bytes <= window) return run;
    if (straddling && run.ranges.front()->bytes <= window && run.bytes <= end - begin + 2 * window) return run;
    if (straddling && JoinStraddleHead() && run.ranges.size() == 2 && run.ranges.front()->bytes <= window) return run;
    return {};
}

bool joinedCovers(const GuestAllocations::Lease& lease, std::uint64_t begin, std::uint64_t end) {
    return !crossedRun(lease, begin, end).ranges.empty();
}

template<typename Entry>
bool sameRun(const Entry& entry, const ImportRun& run) {
    if (run.base != entry.base || run.bytes != entry.bytes || run.ranges.size() != entry.ranges.size()) return false;
    for (std::size_t index = 0; index < run.ranges.size(); ++index) {
        if (entry.ranges[index].owner_before(run.ranges[index]) || run.ranges[index].owner_before(entry.ranges[index])) return false;
    }
    return true;
}

bool wouldRetireImport(const HostImports& state, const ImportRun& run) {
    if (run.ranges.empty()) return false;
    const auto next = state.imports.lower_bound(run.base);
    if (next != state.imports.end()) {
        if (next->first == run.base && sameRun(next->second, run)) return false;
        if (next->first < run.base + run.bytes) return true;
    }
    if (next == state.imports.begin()) return false;
    const auto& previous = std::prev(next)->second;
    return previous.base + previous.bytes > run.base;
}

bool sameRange(const ImportFailure& entry, const GuestAllocations::Lease& lease, std::uint64_t budget = 0) {
    const auto current = entry.ranges.size() == 1 ? leasedRangeOwner(lease, entry.base, entry.base + entry.bytes) : nullptr;
    if (current != nullptr && entry.bytes < current->bytes) return !entry.ranges.front().owner_before(current) && !current.owner_before(entry.ranges.front());
    return sameRun(entry, lease, importRunBounds(lease, entry.base, std::numeric_limits<std::uint64_t>::max(), budget));
}

bool sameRange(const HostImport& entry, const GuestAllocations::Lease& lease) {
    return std::all_of(entry.ranges.begin(), entry.ranges.end(), [&](const auto& range) {
        const auto current = leasedRangeOwner(lease, range->address);
        return current != nullptr && !range.owner_before(current) && !current.owner_before(range);
    });
}

std::uint64_t effectiveUse(const HostImports& state, const HostImport& entry) {
    if (entry.spaceSerial == 0) return entry.lastUse;
    const auto found = state.spaceUses.find(entry.spaceSerial);
    return found == state.spaceUses.end() ? entry.lastUse : std::max(entry.lastUse, found->second);
}

bool pointerHeld(const HostImports& state, const HostImport& entry) {
    return effectiveUse(state, entry) >= state.buildFloor;
}

constexpr std::uint64_t ProtectedUses = 256;

bool mirrorsEnabled();

bool mirrorStandsIn(const HostImport& entry) {
    return mirrorsEnabled() && !entry.joined && entry.ranges.size() == 1 && entry.range != nullptr && entry.range->releasable && GuestMemory::Watched(entry.range->address, entry.range->bytes);
}

bool hasFrameHistory(const HostImports& state) {
    return state.previousFrameFloor != 0;
}

bool evictable(const HostImports& state, const HostImport& entry) {
    if (pointerHeld(state, entry)) return false;
    if (state.mirrorsYield && mirrorStandsIn(entry)) return true;
    if (!hasFrameHistory(state)) return effectiveUse(state, entry) + ProtectedUses < state.useCounter;
    return effectiveUse(state, entry) < state.previousFrameFloor;
}

struct MirrorsYield {
    HostImports& state;
    std::uint64_t floor;
    MirrorsYield(HostImports& state, std::uint64_t buildFloor) : state(state), floor(state.buildFloor) {
        state.mirrorsYield = true;
        state.buildFloor = buildFloor;
    }
    ~MirrorsYield() {
        state.mirrorsYield = false;
        state.buildFloor = floor;
    }
    MirrorsYield(const MirrorsYield&) = delete;
    MirrorsYield& operator=(const MirrorsYield&) = delete;
};

bool evictingRefusalCurrent(const HostImports& state, const EvictingRefusal& refusal, std::uint64_t budget) {
    return refusal.epoch == state.epoch && refusal.frames == state.framesEnded && refusal.pinnedBytes == pinnedTotal(state) && refusal.immediate == retireFreesAtOnce(true) && budget <= refusal.budget && refusal.window == importWindow.load(std::memory_order_relaxed) && state.useCounter < refusal.ready && (state.buildFloor <= refusal.floor || state.useCounter < refusal.readyHeld);
}

void noteRetiredUnwatched(std::vector<std::pair<std::uint64_t, std::uint64_t>>& spans, const HostImport& entry, const GuestAllocations::Lease& lease) {
    if (!entry.unwatched) return;
    for (const auto& range : entry.ranges) {
        if (leasedRangeOwner(lease, range->address) != range) continue;
        const auto begin = std::max(range->address, entry.base);
        const auto end = std::min(range->address + range->bytes, entry.base + entry.bytes);
        if (begin < end) spans.emplace_back(begin, end);
    }
}

void rewatchRetired(const HostImports& state, std::vector<std::pair<std::uint64_t, std::uint64_t>> spans) {
    std::erase_if(spans, [&](const auto& span) {
        auto it = state.imports.upper_bound(span.first);
        if (it != state.imports.begin()) --it;
        for (; it != state.imports.end() && it->first < span.second; ++it) {
            if (it->second.unwatched && span.first < it->first + it->second.bytes) return true;
        }
        const std::array<std::pair<std::uint64_t, std::uint64_t>, 1> one{{span}};
        if (StorageTexture::AnyLiveOverlaps(one)) return true;
        const auto first = span.first & ~(writeWatchBlockBytes - 1);
        const auto stop = (span.second + writeWatchBlockBytes - 1) & ~(writeWatchBlockBytes - 1);
        return DepthSurfacePendingResultsOverlap(first, stop - first);
    });
    if (!spans.empty()) GuestMemory::Rewatch(spans);
}

std::pair<std::uint64_t, std::uint64_t> importBlocks(std::uint64_t base, std::uint64_t bytes, std::uint64_t window) {
    const auto end = base + bytes;
    const auto high = end > std::numeric_limits<std::uint64_t>::max() - window ? std::numeric_limits<std::uint64_t>::max() : (end + window - 1) / window * window;
    return {base / window * window, high};
}

GuestAllocations::Lease blocksLease(const HostImport& entry, const GuestAllocations::Lease& lease) {
    const auto window = importWindow.load(std::memory_order_relaxed);
    if (window == 0 || !IncrementalAddressSpace()) return lease;
    return GuestAllocations::GuestAllocationsAcquireOver_nid_no_patch({importBlocks(entry.base, entry.bytes, window)});
}

void retireVictim(const Context& context, HostImports& state, std::map<std::uint64_t, HostImport>::iterator victim, std::vector<std::pair<std::uint64_t, std::uint64_t>>& unwatched, const GuestAllocations::Lease& lease) {
    const auto over = blocksLease(victim->second, lease);
    noteRetiredUnwatched(unwatched, victim->second, over);
    retireImport(context.device, state, victim, over);
}

std::uint64_t retireLeastRecent(const Context& context, HostImports& state, const GuestAllocations::Lease& lease, std::uint64_t wanted, std::uint64_t begin, std::uint64_t end) {
    std::uint64_t freed = 0;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> unwatched;
    while (freed < wanted) {
        auto oldest = state.imports.end();
        for (auto it = state.imports.begin(); it != state.imports.end(); ++it) {
            if (it->second.label || (it->second.base + it->second.bytes > begin && it->second.base < end)) continue;
            if (evictable(state, it->second) && (oldest == state.imports.end() || effectiveUse(state, it->second) < effectiveUse(state, oldest->second))) oldest = it;
        }
        if (oldest == state.imports.end()) break;
        freed += oldest->second.pinnedBytes;
        retireVictim(context, state, oldest, unwatched, lease);
    }
    rewatchRetired(state, std::move(unwatched));
    return freed;
}

std::uint64_t queryPhysicalMemoryBytes() {
#ifdef _WIN32
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    return GlobalMemoryStatusEx(&status) ? status.ullTotalPhys : 0;
#else
    const auto pages = sysconf(_SC_PHYS_PAGES);
    const auto pageSize = sysconf(_SC_PAGESIZE);
    return pages > 0 && pageSize > 0 ? static_cast<std::uint64_t>(pages) * static_cast<std::uint64_t>(pageSize) : 0;
#endif
}

std::uint64_t physicalMemoryBytes() {
    static const std::uint64_t bytes = queryPhysicalMemoryBytes();
    return bytes;
}

std::atomic<std::uint64_t> budgetOverride{0};
std::atomic<std::uint64_t> addressCopyLimitOverride{0};

std::uint64_t addressCopyLimit() {
    static const std::uint64_t configured = [] {
        const char* value = std::getenv("APS5_ADDRESS_COPY_MAX_MIB");
        return (value ? std::strtoull(value, nullptr, 10) : 64ull) << 20u;
    }();
    const auto limit = addressCopyLimitOverride.load(std::memory_order_relaxed);
    return limit != 0 ? limit : configured;
}

constexpr unsigned AddressCopyEpochShift = 48;
constexpr std::uint64_t AddressCopyEpochMask = 0xffff;
constexpr std::uint64_t AddressCopyLargestMask = (std::uint64_t{1} << AddressCopyEpochShift) - 1;
std::atomic<std::uint64_t> addressCopyEpoch{0};

struct AddressCopyRegistry {
    std::mutex mutex;
    std::deque<AddressCopyCounters> counters;
    std::vector<AddressCopyCounters*> unused;
};

AddressCopyRegistry& addressCopyRegistry() {
    static auto* registry = new AddressCopyRegistry;
    return *registry;
}

struct AddressCopyLease {
    AddressCopyCounters* counters = nullptr;
    ~AddressCopyLease() {
        if (counters == nullptr) return;
        auto& registry = addressCopyRegistry();
        std::lock_guard lock(registry.mutex);
        registry.unused.push_back(counters);
    }
};

// Pinned imports count against the driver's system memory heap, which imports, type-3 mirrors, buffers and textures
// placed in host memory share; past it ordinary host allocations fail. The budget is APS5_HOST_IMPORT_MIB, else
// HostImportBudget.
std::uint64_t configuredBudget() {
    if (const auto set = budgetOverride.load(std::memory_order_relaxed); set != 0) return set;
    static const std::uint64_t configured = []() -> std::uint64_t {
        const char* value = std::getenv("APS5_HOST_IMPORT_MIB");
        return value != nullptr ? std::strtoull(value, nullptr, 10) << 20u : 0u;
    }();
    return configured;
}

std::uint64_t importBudget(const Context& context) {
    if (const auto configured = configuredBudget(); configured != 0) return configured;
    return HostImportBudget(context.memory, physicalMemoryBytes());
}

std::optional<std::uint32_t> hostHeapIndex(const VkPhysicalDeviceMemoryProperties& memory) {
    std::optional<std::uint32_t> heap;
    for (std::uint32_t index = 0; index < memory.memoryHeapCount; ++index) {
        if ((memory.memoryHeaps[index].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0 && (!heap || memory.memoryHeaps[index].size > memory.memoryHeaps[*heap].size)) heap = index;
    }
    if (heap) return heap;
    constexpr VkMemoryPropertyFlags shared = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (std::uint32_t index = 0; index < std::min<std::uint32_t>(memory.memoryTypeCount, VK_MAX_MEMORY_TYPES); ++index) {
        const auto candidate = memory.memoryTypes[index].heapIndex;
        if ((memory.memoryTypes[index].propertyFlags & shared) == shared && candidate < memory.memoryHeapCount && (!heap || memory.memoryHeaps[candidate].size > memory.memoryHeaps[*heap].size)) heap = candidate;
    }
    return heap;
}

void noteReportedBudget(HostImports& state, std::uint64_t configured, bool set, std::uint64_t reported) {
    if (reported >= configured || state.reportedHeapBudget == 0) return;
    const std::uint8_t stage = !set && state.allocationFailed ? 2 : 1;
    if (state.reportNoted >= stage) return;
    state.reportNoted = stage;
    const char* outcome = set ? "the setting stays, as the report never lowers it" : stage == 2 ? "imports are held to it since an import's vkAllocateMemory failed" : "the default stays until an import's vkAllocateMemory fails";
    std::fprintf(stderr, "[gpu] host import budget: host heap %u reports a VK_EXT_memory_budget budget of %llu MiB and a usage of %llu MiB with %llu MiB of imports live, which leaves imports %llu MiB of the %llu MiB %s; %s\n", state.reportedHeap, static_cast<unsigned long long>(state.reportedHeapBudget >> 20u), static_cast<unsigned long long>(state.reportedHeapUsage >> 20u), static_cast<unsigned long long>(state.liveBytes >> 20u), static_cast<unsigned long long>(reported >> 20u), static_cast<unsigned long long>(configured >> 20u), set ? "APS5_HOST_IMPORT_MIB sets" : "of the default", outcome);
}

std::uint64_t effectiveBudget(const Context& context, HostImports& state) {
    ++state.budgetChecks;
    const auto configured = importBudget(context);
    const bool set = configuredBudget() != 0;
    auto reported = std::numeric_limits<std::uint64_t>::max();
    if (context.memoryProperties2 != nullptr && context.physical != VK_NULL_HANDLE) {
        const auto now = std::chrono::steady_clock::now();
        if (state.reportedDevice != context.physical || now - state.reportedAt >= std::chrono::seconds(1)) {
            VkPhysicalDeviceMemoryBudgetPropertiesEXT report{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
            VkPhysicalDeviceMemoryProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &report};
            context.memoryProperties2(context.physical, &properties);
            state.reportedBudget = HostImportBudgetFor(context.memory, &report, std::numeric_limits<std::uint64_t>::max(), importedTotal(state));
            const auto heap = hostHeapIndex(context.memory);
            state.reportedHeap = heap.value_or(0);
            state.reportedHeapBudget = heap ? report.heapBudget[*heap] : 0;
            state.reportedHeapUsage = heap ? report.heapUsage[*heap] : 0;
            state.reportedDevice = context.physical;
            state.reportedAt = now;
        }
        reported = state.reportedBudget;
    }
    noteReportedBudget(state, configured, set, reported);
    const auto budget = HostImportBudgetWith(configured, set, reported, state.allocationFailed, state.ceiling);
    if (budget > state.growthFloor) state.growthDue = true;
    return budget;
}

std::string budgetSource(const Context& context, const HostImports& state, std::uint64_t budget) {
    const auto configured = importBudget(context);
    const char* source = state.ceiling != 0 && budget == state.ceiling ? "lowered after vkAllocateMemory failed" : budget < configured ? "the host heap's VK_EXT_memory_budget report" : configuredBudget() != 0 ? "APS5_HOST_IMPORT_MIB" : "the default";
    if (state.reportedHeapBudget == 0) return source;
    char text[192];
    std::snprintf(text, sizeof(text), "%s; host heap %u reports a budget of %llu MiB and a usage of %llu MiB", source, state.reportedHeap, static_cast<unsigned long long>(state.reportedHeapBudget >> 20u), static_cast<unsigned long long>(state.reportedHeapUsage >> 20u));
    return text;
}

constexpr std::uint64_t LabelImportWindow = 64ull << 10u;
constexpr std::uint64_t LabelImportLimit = 16ull << 20u;
std::atomic<std::uint64_t> rangeImportWindow{64ull << 20u};
std::atomic<std::uint64_t> importMaxBytes{0};
std::atomic<std::uint64_t> wholeRangeImportOverride{0};

std::uint64_t wholeRangeImportBytes(const Context& context) {
    static const std::uint64_t configured = []() -> std::uint64_t {
        const char* value = std::getenv("APS5_WHOLE_RANGE_IMPORT_MIB");
        return value != nullptr ? std::strtoull(value, nullptr, 10) << 20u : 0u;
    }();
    const auto set = wholeRangeImportOverride.load(std::memory_order_relaxed);
    auto bytes = set != 0 ? set : configured;
    if (bytes == 0) return 0;
    bytes = std::min(bytes, importBudget(context) / 2);
    if (const auto limit = importMaxBytes.load(std::memory_order_relaxed); limit != 0) bytes = std::min(bytes, limit);
    return bytes;
}

// The import of an access to a registered range larger than the range window: the cells the access touches, grown to
// the union of the range's imports it overlaps, so accesses across neighbouring cell edges share one import instead of
// replacing each other's.
std::optional<std::pair<std::uint64_t, std::uint64_t>> importWindowBounds(const GuestAllocations::Range& range, std::uint64_t begin, std::uint64_t end, std::uint64_t alignment, std::uint64_t window = rangeImportWindow.load(std::memory_order_relaxed)) {
    if (window == 0 || alignment == 0 || window % alignment != 0 || range.bytes <= window || begin < range.address || end > range.address + range.bytes || end <= begin) return std::nullopt;
    const auto lastCell = range.bytes / window - 1;
    const auto cell = [&](std::uint64_t address) { return std::min((address - range.address) / window, lastCell); };
    const auto windowBegin = range.address + cell(begin) * window;
    const auto endCell = cell(end - 1);
    const auto windowEnd = endCell == lastCell ? range.address + range.bytes : range.address + (endCell + 1) * window;
    if (windowBegin % alignment != 0 || (windowEnd - windowBegin) % alignment != 0) return std::nullopt;
    return std::pair{windowBegin, windowEnd};
}

ImportRun windowRun(const HostImports& state, ImportRun run, std::uint64_t begin, std::uint64_t end, std::uint64_t alignment, std::uint64_t window = rangeImportWindow.load(std::memory_order_relaxed)) {
    if (run.ranges.size() != 1) return run;
    const auto& range = *run.ranges.front();
    const auto bounds = importWindowBounds(range, begin, end, alignment, window);
    if (!bounds) return run;
    auto [windowBegin, windowEnd] = *bounds;
    for (bool grown = true; grown;) {
        grown = false;
        auto it = state.imports.upper_bound(windowBegin);
        if (it != state.imports.begin()) --it;
        for (; it != state.imports.end() && it->first < windowEnd; ++it) {
            const auto importEnd = it->second.base + it->second.bytes;
            if (importEnd <= windowBegin || it->second.base < range.address || importEnd > range.address + range.bytes) continue;
            if (it->second.base < windowBegin || importEnd > windowEnd) grown = true;
            windowBegin = std::min(windowBegin, it->second.base);
            windowEnd = std::max(windowEnd, importEnd);
        }
    }
    if (windowBegin % alignment != 0 || (windowEnd - windowBegin) % alignment != 0) return run;
    const auto committed = GuestMemory::DescribeCommitted(windowBegin, windowEnd - windowBegin);
    if (!committed.whole) {
        const auto part = std::find_if(committed.ranges.begin(), committed.ranges.end(), [&](const auto& span) { return span.first <= begin && span.second >= end; });
        if (part == committed.ranges.end()) return run;
        const auto clippedBegin = part->first + (alignment - part->first % alignment) % alignment;
        const auto clippedEnd = part->second - part->second % alignment;
        if (clippedBegin > begin || clippedEnd < end) return run;
        auto it = state.imports.upper_bound(clippedBegin);
        if (it != state.imports.begin()) --it;
        for (; it != state.imports.end() && it->first < clippedEnd; ++it) {
            const auto importEnd = it->second.base + it->second.bytes;
            if (importEnd > clippedBegin && (it->second.base < clippedBegin || importEnd > clippedEnd)) return run;
        }
        windowBegin = clippedBegin;
        windowEnd = clippedEnd;
    }
    run.base = windowBegin;
    run.bytes = windowEnd - windowBegin;
    return run;
}

const HostImport* peekImport(const HostImports& state, std::uint64_t begin, std::uint64_t end);
const HostImport* findImport(HostImports& state, std::uint64_t begin, std::uint64_t end);
const HostImport* importRunAt(const Context& context, HostImports& state, ImportRun run, bool joined, std::uint64_t address, const GuestAllocations::Lease& lease, std::uint64_t end, bool evict, ImportRequester requester);

std::optional<std::pair<std::uint64_t, std::uint64_t>> desiredRun(const GuestAllocations::Lease& lease, std::uint64_t address, std::uint64_t alignment) {
    const auto limit = importMaxBytes.load(std::memory_order_relaxed);
    const auto bounds = importRunBounds(lease, address, limit != 0 ? limit : std::numeric_limits<std::uint64_t>::max());
    if (!bounds.found || bounds.first == bounds.last) return std::nullopt;
    const auto begin = lease[bounds.first]->address;
    const auto end = lease[bounds.last]->address + lease[bounds.last]->bytes;
    if (alignment == 0 || begin % alignment != 0 || (end - begin) % alignment != 0) return std::nullopt;
    return std::pair{begin, end};
}

std::map<std::uint64_t, GrowthRun>::iterator growthAt(HostImports& state, std::uint64_t begin, std::uint64_t end) {
    auto it = state.growth.lower_bound(begin);
    if (it != state.growth.begin() && std::prev(it)->second.end > begin) --it;
    while (it != state.growth.end() && it->first < end) {
        if (it->first == begin && it->second.end == end) return it;
        it = state.growth.erase(it);
    }
    return state.growth.emplace_hint(it, begin, GrowthRun{end});
}

void oweGrowth(const Context& context, HostImports& state, const GuestAllocations::Lease& lease, std::uint64_t base, std::uint64_t bytes, GrowthBlock blocked, std::uint64_t budget) {
    const auto desired = desiredRun(lease, base, context.hostImportAlignment);
    if (!desired || desired->first != base || desired->second != base + bytes) return;
    auto& run = growthAt(state, base, base + bytes)->second;
    run.blocked = blocked;
    run.budget = budget;
    run.pinnedBytes = pinnedTotal(state);
    if (blocked == GrowthBlock::Budget) state.growthFloor = std::min(state.growthFloor, budget);
}

void resetGrowthFloor(HostImports& state) {
    state.growthFloor = std::numeric_limits<std::uint64_t>::max();
    for (const auto& [begin, run] : state.growth) {
        if (run.blocked == GrowthBlock::Budget) state.growthFloor = std::min(state.growthFloor, run.budget);
    }
}

void coverGrowth(HostImports& state, std::uint64_t base, std::uint64_t bytes) {
    const auto first = state.growth.lower_bound(base);
    auto last = first;
    while (last != state.growth.end() && last->second.end <= base + bytes) ++last;
    if (first == last) return;
    state.growth.erase(first, last);
    resetGrowthFloor(state);
}

// The bytes retireLeastRecent could free outside [begin, end). Before two frames have ended the imports age by lookups as they
// did before frames existed. After that readyHeld is 0 when an import a build still holds is already two frames old: it becomes
// evictable as soon as that build's floor rises, which ends a remembered refusal.
std::uint64_t evictableBytes(const HostImports& state, std::uint64_t begin, std::uint64_t end, std::uint64_t& ready, std::uint64_t& readyHeld) {
    std::uint64_t bytes = 0;
    for (const auto& [base, entry] : state.imports) {
        if (entry.label || (entry.base + entry.bytes > begin && entry.base < end)) continue;
        if (evictable(state, entry)) {
            bytes += entry.pinnedBytes;
            continue;
        }
        if (!hasFrameHistory(state)) {
            auto& horizon = pointerHeld(state, entry) ? readyHeld : ready;
            horizon = std::min(horizon, effectiveUse(state, entry) + ProtectedUses + 1);
        } else if (pointerHeld(state, entry) && effectiveUse(state, entry) < state.previousFrameFloor) readyHeld = 0;
    }
    return bytes;
}

thread_local std::chrono::steady_clock::duration importCreation{};

class ImportCreationTimer {
public:
    ImportCreationTimer() : before(importCreation), start(std::chrono::steady_clock::now()) {}
    ~ImportCreationTimer() { importCreation = before + (std::chrono::steady_clock::now() - start); }
    ImportCreationTimer(const ImportCreationTimer&) = delete;
    ImportCreationTimer& operator=(const ImportCreationTimer&) = delete;

private:
    std::chrono::steady_clock::duration before;
    std::chrono::steady_clock::time_point start;
};

struct ImportConstruction {
    ImportConstruction(const Context& context, std::uint64_t base, std::uint64_t bytes)
        : device(context.device), destroyBuffer(context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer")), freeMemory(context.Function<PFN_vkFreeMemory>("vkFreeMemory")), entry{base, bytes, VK_NULL_HANDLE, VK_NULL_HANDLE, 0} {}
    ImportConstruction(const ImportConstruction&) = delete;
    ImportConstruction& operator=(const ImportConstruction&) = delete;
    ~ImportConstruction() {
        if (!armed) return;
        if (entry.buffer != VK_NULL_HANDLE) destroyBuffer(device, entry.buffer, nullptr);
        if (entry.memory != VK_NULL_HANDLE) MemoryAccounting::Free(freeMemory, device, entry.memory);
#ifdef _WIN32
        GuestArena::GuestArenaUnmapAlias_nid_postfix(entry.alias);
#endif
    }
    VkDevice device;
    PFN_vkDestroyBuffer destroyBuffer;
    PFN_vkFreeMemory freeMemory;
    HostImport entry;
    bool armed = true;
};

void ensurePinWaiter();

const HostImport* importAllocation(const Context& context, HostImports& state, std::uint64_t address, const GuestAllocations::Lease& lease, ImportRequester requester, std::uint64_t end = 0, bool evict = true, std::uint64_t largest = std::numeric_limits<std::uint64_t>::max(), bool whole = false) {
    if (!whole && requester != ImportRequester::Label && end != 0 && largest == std::numeric_limits<std::uint64_t>::max()) {
        const auto index = leasedIndexContaining(lease, address);
        const auto window = rangeImportWindow.load(std::memory_order_relaxed);
        if (index != lease.size() && window != 0 && lease[index]->bytes > window && end <= lease[index]->address + lease[index]->bytes && lease[index]->bytes <= wholeRangeImportBytes(context)) {
            if (const auto* entry = importAllocation(context, state, address, lease, requester, end, evict, largest, true)) return entry;
        }
    }
    ensurePinWaiter();
#ifdef _WIN32
    settleUnwatchedImports(context, state);
#endif
    const bool fresh = !importsStale(context, state);
    const auto wholeIndex = whole ? leasedIndexContaining(lease, address) : lease.size();
    if (fresh && end != 0 && wholeIndex != lease.size()) {
        if (const auto* current = findImport(state, lease[wholeIndex]->address, lease[wholeIndex]->address + lease[wholeIndex]->bytes)) return current;
    } else if (fresh && end != 0) {
        if (const auto* current = findImport(state, address, end)) return current;
    } else if (!fresh) {
        if (const auto* current = peekImport(state, address, address + 1); current != nullptr && current->joined && sameRange(*current, lease)) {
            current->lastUse = ++state.useCounter;
            return current;
        }
    }
    const auto budget = evict ? 0 : effectiveBudget(context, state);
    const auto index = leasedIndexContaining(lease, address);
    const auto window = requester == ImportRequester::Label ? std::max<std::uint64_t>(LabelImportWindow, context.hostImportAlignment) : whole ? 0 : rangeImportWindow.load(std::memory_order_relaxed);
    const auto windowBounds = index != lease.size() && end != 0 ? importWindowBounds(*lease[index], address, end, context.hostImportAlignment, window) : std::nullopt;
    if (requester == ImportRequester::Label && !windowBounds) return nullptr;
    const bool complete = !windowBounds || (windowBounds->first == lease[index]->address && windowBounds->second == lease[index]->address + lease[index]->bytes);
    if (budget != 0 && index != lease.size() && complete && stillRefused(state, rememberedRun(state.refusals, lease, index, index), budget) && findImport(state, address, address + 1) == nullptr) {
        auto& counts = state.counts[static_cast<std::size_t>(requester)];
        ++counts.refused;
        counts.refusedBytes += lease[index]->bytes;
        ++counts.remembered;
        ++state.budgetRefusals;
        return nullptr;
    }
    const auto bounds = importRunBounds(lease, address, largest, budget);
    // Without an end the caller views the whole run through the import (AcquireRegistered): a window that holds the
    // first byte is shorter than that, so only an import of the whole run is a hit; a window is replaced below.
    if (fresh && end == 0) {
        if (const auto* current = findImport(state, address, bounds.found ? lease[bounds.last]->address + lease[bounds.last]->bytes : address + 1)) return current;
    }
    auto run = bounds.found ? leasedRun(lease, bounds.first, bounds.last) : ImportRun{};
    if (end != 0) run = windowRun(state, std::move(run), address, end, context.hostImportAlignment, window);
    if (run.ranges.empty()) return nullptr;
    return importRunAt(context, state, std::move(run), false, address, lease, end, evict, requester);
}

struct ImportPiece {
    std::uint64_t begin;
    std::uint64_t end;
    const HostImport* entry;
};

std::vector<ImportPiece> importPieces(const Context& context, HostImports& state, const GuestAllocations::Range& range, const GuestAllocations::Lease& lease) {
    const auto limit = importMaxBytes.load(std::memory_order_relaxed);
    const auto window = rangeImportWindow.load(std::memory_order_relaxed);
    const auto alignment = context.hostImportAlignment;
    if (limit < 2 * window || window == 0 || alignment == 0 || window % alignment != 0 || range.address % alignment != 0) return {};
    const auto step = (limit / window - 1) * window;
    const auto end = range.address + range.bytes;
    std::vector<ImportPiece> pieces;
    for (auto cursor = range.address; cursor < end;) {
        const auto wanted = end - cursor < step + window ? end : cursor + step;
        const auto* entry = importAllocation(context, state, cursor, lease, ImportRequester::Build, wanted, false);
        if (entry == nullptr || entry->base > cursor || entry->bytes > limit) return {};
        const auto to = std::min(end, entry->base + entry->bytes);
        if (to <= cursor) return {};
        pieces.push_back({cursor, to, entry});
        cursor = to;
    }
    return pieces;
}

std::vector<ImportPiece> budgetedImportPieces(const Context& context, HostImports& state, const GuestAllocations::Range& range, const GuestAllocations::Lease& lease) {
    const auto window = rangeImportWindow.load(std::memory_order_relaxed);
    const auto alignment = context.hostImportAlignment;
    if (!range.releasable || !GuestMemory::Watched(range.address, range.bytes) || window == 0 || alignment == 0 || window % alignment != 0 || range.address % alignment != 0 || range.bytes <= window) return {};
    const auto end = range.address + range.bytes;
    std::vector<ImportPiece> pieces;
    for (auto cursor = range.address; cursor < end;) {
        const HostImport* entry = nullptr;
        if (const auto* previous = peekImport(state, cursor, cursor + 1); previous != nullptr && previous->base >= range.address && previous->base + previous->bytes <= end) {
            entry = importAllocation(context, state, cursor, lease, ImportRequester::Build, std::min(end, previous->base + previous->bytes), false);
        }
        if (entry == nullptr) {
            const auto budget = effectiveBudget(context, state);
            auto room = budget - std::min(budget, pinnedTotal(state));
            if (const auto limit = importMaxBytes.load(std::memory_order_relaxed); limit != 0) room = std::min(room, limit);
            if (room < window) break;
            auto wanted = cursor + std::min(end - cursor, window);
            if (const auto bounds = importWindowBounds(range, cursor, wanted, alignment); bounds && bounds->second - bounds->first > room) {
                wanted = range.address + (range.bytes / window - 1) * window;
                if (wanted <= cursor) break;
            }
            entry = importAllocation(context, state, cursor, lease, ImportRequester::Build, wanted, false);
        }
        if (entry == nullptr || entry->base > cursor) break;
        const auto to = std::min(end, entry->base + entry->bytes);
        if (to <= cursor) break;
        pieces.push_back({cursor, to, entry});
        cursor = to;
    }
    if (pieces.empty()) return {};
    if (pieces.back().end != end) pieces.push_back({pieces.back().end, end, nullptr});
    return pieces;
}

const HostImport* importJoined(const Context& context, HostImports& state, std::uint64_t begin, std::uint64_t end, const GuestAllocations::Lease& lease, bool straddling = false) {
    if (const auto* low = peekImport(state, begin, begin + 1); low != nullptr && low->joined) begin = low->base;
    if (const auto* high = peekImport(state, end - 1, end); high != nullptr && high->joined) end = high->base + high->bytes;
    auto run = joinedRun(lease, begin, end, straddling);
    if (run.ranges.empty()) return nullptr;
    if (const auto failed = state.failedJoins.find(run.base); failed != state.failedJoins.end() && sameRun(failed->second, run)) return nullptr;
    const auto existing = state.imports.find(run.base);
    const bool existed = existing != state.imports.end() && sameRun(existing->second, run);
    static const bool traceJoins = std::getenv("APS5_TRACE_IMPORT_JOINS") != nullptr;
    std::string displaced;
    if (traceJoins && !existed) {
        for (auto it = state.imports.lower_bound(run.base > (1ull << 32u) ? run.base - (1ull << 32u) : 0); it != state.imports.end() && it->first < run.base + run.bytes; ++it) {
            if (it->first + it->second.bytes <= run.base) continue;
            char text[96];
            std::snprintf(text, sizeof(text), " [0x%llx+0x%llx%s]", static_cast<unsigned long long>(it->first), static_cast<unsigned long long>(it->second.bytes), it->second.joined ? " joined" : "");
            displaced += text;
        }
    }
    const auto runBase = run.base;
    const auto runBytes = run.bytes;
    const auto runRanges = run.ranges.size();
    const auto* entry = importRunAt(context, state, std::move(run), true, begin, lease, end, true, ImportRequester::Join);
    if (traceJoins && !existed) {
        static std::atomic<int> printed{0};
        if (printed.fetch_add(1, std::memory_order_relaxed) < 400) std::fprintf(stderr, "[import-join] buffer 0x%llx-0x%llx: join 0x%llx+0x%llx over %zu ranges %s; overlapping imports before:%s\n", static_cast<unsigned long long>(begin), static_cast<unsigned long long>(end), static_cast<unsigned long long>(runBase), static_cast<unsigned long long>(runBytes), runRanges, entry != nullptr ? "made" : "FAILED", displaced.empty() ? " none" : displaced.c_str());
    }
    if (entry != nullptr && !existed) {
        ++state.epoch;
        logRetired(state, entry->base, entry->base + entry->bytes);
    }
    return entry;
}

bool reserveLabelImport(const Context& context, HostImports& state, const GuestAllocations::Lease& lease, std::uint64_t base, std::uint64_t bytes) {
    if (bytes > LabelImportLimit) return false;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> unwatched;
    bool reserved = true;
    while (state.labelBytes + bytes > LabelImportLimit) {
        auto oldest = state.imports.end();
        for (auto it = state.imports.begin(); it != state.imports.end(); ++it) {
            if (!it->second.label || !evictable(state, it->second) || (it->second.base < base + bytes && base < it->second.base + it->second.bytes)) continue;
            if (oldest == state.imports.end() || effectiveUse(state, it->second) < effectiveUse(state, oldest->second)) oldest = it;
        }
        if (oldest == state.imports.end()) {
            reserved = false;
            break;
        }
        retireVictim(context, state, oldest, unwatched, lease);
    }
    rewatchRetired(state, std::move(unwatched));
    return reserved;
}

enum class ImportFailureCause : std::size_t { Trapped, Uncommitted, ReadOnly, ResidentRunOutside, HostWriteOpen, Count };

struct ImportFailureCounts {
    std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(ImportFailureCause::Count)> count{}, address{}, bytes{};
};

ImportFailureCounts& importFailureCounts() {
    static ImportFailureCounts counts;
    return counts;
}

void noteImportFailure(ImportFailureCause cause, std::uint64_t address, std::uint64_t bytes) {
    auto& counts = importFailureCounts();
    const auto index = static_cast<std::size_t>(cause);
    counts.count[index].fetch_add(1, std::memory_order_relaxed);
    counts.address[index].store(address, std::memory_order_relaxed);
    counts.bytes[index].store(bytes, std::memory_order_relaxed);
}

std::string describeImportFailures() {
    constexpr std::array<const char*, static_cast<std::size_t>(ImportFailureCause::Count)> names{"trapped", "uncommitted", "read-only", "resident run extends outside", "host write open"};
    auto& counts = importFailureCounts();
    std::string text;
    for (std::size_t index = 0; index < names.size(); ++index) {
        char part[128];
        std::snprintf(part, sizeof(part), "%s%s %llu (last 0x%llx+0x%llx)", index == 0 ? "" : ", ", names[index], static_cast<unsigned long long>(counts.count[index].load(std::memory_order_relaxed)), static_cast<unsigned long long>(counts.address[index].load(std::memory_order_relaxed)), static_cast<unsigned long long>(counts.bytes[index].load(std::memory_order_relaxed)));
        text += part;
    }
    return text;
}

const HostImport* importRunAt(const Context& context, HostImports& state, ImportRun run, bool joined, std::uint64_t address, const GuestAllocations::Lease& lease, std::uint64_t end, bool evict, ImportRequester requester) {
    auto& counts = state.counts[static_cast<std::size_t>(requester)];
    const auto base = run.base;
    const auto bytes = run.bytes;
    auto& failures = joined ? state.failedJoins : state.failed;
    const bool stepDown = !joined && run.ranges.size() > 1 && importWindow.load(std::memory_order_relaxed) != 0;
    const auto alignment = context.hostImportAlignment;
    if (joined && (alignment == 0 || base % alignment != 0 || bytes % alignment != 0)) {
        failures.insert_or_assign(base, ImportFailure{base, bytes, GuestAllocations::Mapped(run.ranges.begin(), run.ranges.end())});
        return nullptr;
    }
    if (const auto found = state.imports.find(base); found != state.imports.end() && sameRun(found->second, run)) {
        found->second.lastUse = ++state.useCounter;
        return &found->second;
    }
    if (alignment == 0 || base % alignment != 0 || bytes % alignment != 0) return nullptr;
    if (const auto limit = importMaxBytes.load(std::memory_order_relaxed); limit != 0 && bytes > limit) return nullptr;
    if (const auto failed = failures.find(base); !stepDown && failed != failures.end()) {
        if (sameRun(failed->second, run)) return nullptr;
        failures.erase(failed);
    }
    const auto budget = effectiveBudget(context, state);
    const auto containing = std::find_if(run.ranges.begin(), run.ranges.end(), [address](const auto& range) { return address >= range->address && address < range->address + range->bytes; });
    if (const auto remembered = state.evictingRefusals.find({base, bytes}); evict && requester != ImportRequester::Label && !state.mirrorsYield && remembered != state.evictingRefusals.end()) {
        if (remembered->second.joined == joined && evictingRefusalCurrent(state, remembered->second, budget) && sameRun(remembered->second, run)) {
            ++counts.refused;
            counts.refusedBytes += bytes;
            ++counts.remembered;
            if (!joined) oweGrowth(context, state, lease, base, bytes, GrowthBlock::Budget, budget);
            const auto room = remembered->second.room - std::min(remembered->second.room, remembered->second.budget - budget);
            if (stepDown && containing != run.ranges.end() && room >= (*containing)->bytes) return importAllocation(context, state, address, lease, requester, end, evict, std::min(bytes / 2, room));
            return nullptr;
        }
        state.evictingRefusals.erase(remembered);
    }
    if (requester == ImportRequester::ColorTarget) {
#ifdef _WIN32
        const auto commits = GuestArena::GuestArenaCommitGeneration_nid_postfix();
#else
        const std::uint64_t commits = 0;
#endif
        const auto watches = GuestMemory::UnwatchSerial();
        const std::pair key{base, bytes};
        if (const auto refused = state.gateRefusals.find(key); refused != state.gateRefusals.end() && refused->second.commits == commits && refused->second.watches == watches && sameRun(refused->second, run)) return nullptr;
        if (!importStaysWatched(context, state, run)) {
            state.gateRefusals.insert_or_assign(key, GateRefusal{base, bytes, GuestAllocations::Mapped(run.ranges.begin(), run.ranges.end()), commits, watches});
            return nullptr;
        }
        state.gateRefusals.erase(key);
    }
    auto first = state.imports.lower_bound(base);
    if (first != state.imports.begin() && std::prev(first)->second.base + std::prev(first)->second.bytes > base) --first;
    std::uint64_t replaced = 0;
    // A join may replace imports this build already looked up: it runs before any region confirms an import
    // (UploadFinish's pre-pass re-resolves every pointer after it), and a retired import stays alive through the
    // hold (KeepThroughHold). Refusing it there would keep the run copied for good.
    const auto held = [&](const HostImport& entry) {
        if (joined || !pointerHeld(state, entry)) return false;
        const bool expandedWindow = run.ranges.size() == 1 && entry.ranges.size() == 1 && entry.range == run.ranges.front() && base <= entry.base && base + bytes >= entry.base + entry.bytes && bytes > entry.bytes;
        return !expandedWindow || Recorder::Active() == nullptr;
    };
    for (auto it = first; it != state.imports.end() && it->first < base + bytes; ++it) {
        if (held(it->second)) {
            oweGrowth(context, state, lease, base, bytes, GrowthBlock::Held, budget);
            return stepDown ? importAllocation(context, state, address, lease, requester, end, evict, bytes / 2) : nullptr;
        }
        if (!it->second.label) replaced += it->second.pinnedBytes;
    }
    const bool freed = retireFreesAtOnce(true);
    const auto pinned = pinnedTotal(state);
    const auto retired = pinned - budgetedLive(state);
    const auto allowance = !freed && importRetireCredit.load(std::memory_order_relaxed) ? budget / 4 : 0;
    const bool immediate = freed || (allowance != 0 && retired + replaced <= allowance);
    const auto reserved = state.heapOwedBytes != 0 && requester != ImportRequester::Build && (base + bytes <= state.heapOwedBase || base >= state.heapOwedBase + state.heapOwedBytes) ? state.heapOwedBytes : 0;
    const auto live = pinned - (immediate ? replaced : 0) + reserved;
    auto ready = std::numeric_limits<std::uint64_t>::max();
    auto readyHeld = std::numeric_limits<std::uint64_t>::max();
    const bool label = requester == ImportRequester::Label;
    if (label && !reserveLabelImport(context, state, lease, base, bytes)) {
        ++counts.refused;
        counts.refusedBytes += bytes;
        return nullptr;
    }
    const auto evictable = !label && evict && live + bytes > budget ? std::min(evictableBytes(state, base, base + bytes, ready, readyHeld), freed ? std::numeric_limits<std::uint64_t>::max() : immediate ? allowance - retired - replaced : 0) : 0;
    if (!label && live + bytes > budget + evictable) {
        if (state.heapRetrying && !immediate && !joined && state.heapOwedBytes == 0) {
            auto idleReady = std::numeric_limits<std::uint64_t>::max();
            auto idleReadyHeld = std::numeric_limits<std::uint64_t>::max();
            if (const auto idle = evictableBytes(state, base, base + bytes, idleReady, idleReadyHeld); idle != 0 && live + bytes <= budget + idle) {
                retireLeastRecent(context, state, lease, live + bytes - budget, base, base + bytes);
                state.heapOwedBase = base;
                state.heapOwedBytes = bytes;
                state.heapOwedAt = state.heapBuilds;
                state.heapOwedFired = false;
            }
        }
        // A refused import turns every later use of the range into CPU copies, so say so.
        static auto lastReport = std::chrono::steady_clock::now() - std::chrono::seconds(60);
        ++counts.refused;
        counts.refusedBytes += bytes;
        const auto remember = [&](std::uint64_t at, std::uint64_t size, GuestAllocations::Mapped ranges) {
            if (!evict && !joined) state.refusals.insert_or_assign(std::pair{at, size}, ImportRefusal{at, size, std::move(ranges), pinned, budget});
        };
        remember(base, bytes, GuestAllocations::Mapped(run.ranges.begin(), run.ranges.end()));
        if (!joined) oweGrowth(context, state, lease, base, bytes, GrowthBlock::Budget, budget);
        if (std::chrono::steady_clock::now() - lastReport > std::chrono::seconds(10)) {
            lastReport = std::chrono::steady_clock::now();
            std::uint64_t refused = 0;
            std::uint64_t refusedBytes = 0;
            std::uint64_t remembered = 0;
            for (const auto& requested : state.counts) {
                refused += requested.refused;
                refusedBytes += requested.refusedBytes;
                remembered += requested.remembered;
            }
            std::fprintf(stderr, "[gpu] host import budget: %llu MiB pinned of %llu MiB (%s); %llu imports (%llu MiB) refused so far, %llu of them remembered, last 0x%llx+0x%llx by %s\n", static_cast<unsigned long long>(pinned >> 20u), static_cast<unsigned long long>(budget >> 20u), budgetSource(context, state, budget).c_str(), static_cast<unsigned long long>(refused), static_cast<unsigned long long>(refusedBytes >> 20u), static_cast<unsigned long long>(remembered), static_cast<unsigned long long>(base), static_cast<unsigned long long>(bytes), ImportRequesterName(requester));
        }
        const auto room = budget + evictable > live ? budget + evictable - live : 0;
        if (evict) state.evictingRefusals.insert_or_assign(std::pair{base, bytes}, EvictingRefusal{base, bytes, GuestAllocations::Mapped(run.ranges.begin(), run.ranges.end()), state.epoch, state.framesEnded, pinned, budget, room, importWindow.load(std::memory_order_relaxed), state.buildFloor, ready, readyHeld, joined, freed});
        if (stepDown && containing != run.ranges.end() && room >= (*containing)->bytes) return importAllocation(context, state, address, lease, requester, end, evict, std::min(bytes / 2, room));
        if (containing != run.ranges.end() && run.ranges.size() > 1) remember((*containing)->address, (*containing)->bytes, GuestAllocations::Mapped{*containing});
        ++state.budgetRefusals;
        return nullptr;
    }
    const ImportCreationTimer creation;
    const UntrappedImport untrapped(base, bytes);
    if (!untrapped.Held()) {
        noteImportFailure(ImportFailureCause::Trapped, base, bytes);
        return nullptr;
    }
    if (!label && live + bytes > budget) retireLeastRecent(context, state, lease, live + bytes - budget, base, base + bytes);
    ImportConstruction owner(context, base, bytes);
    auto& entry = owner.entry;
    entry.range = run.ranges.front();
    entry.ranges = std::move(run.ranges);
    entry.memoryBase = base;
    entry.pinnedBytes = bytes;
    entry.backingSerial = entry.ranges.size() == 1 ? entry.range->backingSerial : 0;
    const auto failedBlockImport = [&]() -> const HostImport* {
        ++counts.failed;
        state.failedBlocks.insert_or_assign(std::pair{base, bytes}, ImportFailure{base, bytes, GuestAllocations::Mapped(entry.ranges.begin(), entry.ranges.end())});
        return importAllocation(context, state, address, lease, requester, end, evict);
    };
    const auto failedImport = [&]() -> const HostImport* {
        if (stepDown) return failedBlockImport();
        ++counts.failed;
        failures.insert_or_assign(base, ImportFailure{base, bytes, GuestAllocations::Mapped(entry.ranges.begin(), entry.ranges.end())});
        if (!joined) oweGrowth(context, state, lease, base, bytes, GrowthBlock::Failed, budget);
        return nullptr;
    };
#ifdef _WIN32
    // Drivers pin imported pages, so every page must be committed and accessible.
    const GuestArena::HostImportAccess importAccess(reinterpret_cast<void*>(base), static_cast<std::size_t>(bytes));
    const auto pages = importPages(base, bytes);
    if (!pages.committed) {
        noteImportFailure(ImportFailureCause::Uncommitted, base, bytes);
        return failedImport();
    }
    const bool writable = pages.writable;
    if (!writable && pages.readOnly) {
        noteImportFailure(ImportFailureCause::ReadOnly, base, bytes);
        return failedImport();
    }
    if (!writable) {
        if (pages.refused.BaseAddress != nullptr) {
            char text[256];
            std::snprintf(text, sizeof(text), "AGC graphics: host import of 0x%llx+0x%llx: memory at 0x%llx (type 0x%lx, protection 0x%lx) is neither read-write, read-only nor a shared mapping", static_cast<unsigned long long>(base), static_cast<unsigned long long>(bytes), reinterpret_cast<unsigned long long>(pages.refused.BaseAddress), pages.refused.Type, pages.refused.Protect);
            throw std::runtime_error(text);
        }
        if (stepDown && !pages.shared) {
            state.failedBlocks.insert_or_assign(std::pair{base, bytes}, ImportFailure{base, bytes, GuestAllocations::Mapped(entry.ranges.begin(), entry.ranges.end())});
            return importAllocation(context, state, address, lease, requester, end, evict);
        }
        std::erase_if(state.gateRefusals, [&](const auto& refusal) { return refusal.first.first < base + bytes && base < refusal.first.first + refusal.first.second; });
        std::uintptr_t aliasRunBegin = 0;
        std::uintptr_t aliasRunEnd = 0;
        if (entry.ranges.size() == 1 && importOverResidentRuns() && importRunRemapRetire()) {
            std::uintptr_t spanBegin = 0;
            std::uintptr_t spanEnd = 0;
            if (GuestArena::GuestArenaResidentSpan_nid_postfix(static_cast<std::uintptr_t>(base), static_cast<std::size_t>(bytes), &spanBegin, &spanEnd) && spanBegin < spanEnd && (spanBegin < base || spanEnd > base + bytes)) {
                aliasRunBegin = std::min<std::uintptr_t>(spanBegin, static_cast<std::uintptr_t>(base));
                aliasRunEnd = std::max<std::uintptr_t>(spanEnd, static_cast<std::uintptr_t>(base + bytes));
            }
        }
        bool boundsRefused = false;
        try {
            entry.alias = entry.ranges.size() == 1
                ? (importOverResidentRuns() ? GuestArena::GuestArenaMapAliasOverRunsForImport_nid_no_patch(static_cast<std::uintptr_t>(base), static_cast<std::size_t>(bytes), &boundsRefused) : GuestArena::GuestArenaMapAliasForImport_nid_no_patch(static_cast<std::uintptr_t>(base), static_cast<std::size_t>(bytes), &boundsRefused))
                : GuestArena::GuestArenaMapAlias_nid_postfix(static_cast<std::uintptr_t>(base), static_cast<std::size_t>(bytes));
        } catch (const std::runtime_error&) {
            if (entry.ranges.size() == 1) {
                if (!boundsRefused) throw;
                noteImportFailure(ImportFailureCause::ResidentRunOutside, base, bytes);
                return failedImport();
            }
            return joined ? failedImport() : failedBlockImport();
        }
        if (entry.alias == nullptr) {
            noteImportFailure(ImportFailureCause::HostWriteOpen, base, bytes);
            return nullptr;
        }
        if (aliasRunEnd != 0) {
            entry.runBegin = aliasRunBegin;
            entry.runEnd = aliasRunEnd;
            state.aliasRunBases.insert(base);
        }
    }
#else
    if (!GuestMemory::Accessible(reinterpret_cast<const void*>(base), static_cast<std::size_t>(bytes), true)) return failedImport();
#endif
    VkResult result = VK_SUCCESS;
    const char* step = nullptr;
#ifdef _WIN32
    const auto watching = importWatching(context, state, entry.alias != nullptr, writable, bytes);
    const bool settled = watching.settled;
#else
    const auto watching = importWatching(context, state, false, true, bytes);
#endif
    const bool watchedHostPointer = watching.hostPointer;
    const bool watchedDmaBuf = watching.dmaBuf;
#ifndef _WIN32
    const bool dmaBufOnly = state.dmaBufSelected && sharedBacked(context, base, bytes);
#else
    constexpr bool dmaBufOnly = false;
#endif
    if (!dmaBufOnly) GuestMemory::ImportWatched(base, bytes, [&] {
        step = watchedDmaBuf == watchedHostPointer ? createImport(context, entry, result, state.dmaBufImportsCoherent) : createHostPointerImport(context, entry, result);
#ifdef _WIN32
        if (step == nullptr && settled && (step = settleImport(context, state, entry, result)) != nullptr) {
            destroyImport(context, entry);
            entry.buffer = VK_NULL_HANDLE;
            entry.memory = VK_NULL_HANDLE;
        }
#endif
        return step == nullptr;
    }, watchedHostPointer);
#ifndef _WIN32
    if (dmaBufOnly) {
        const bool hostFallback = GuestArena::GuestArenaSharedBackingHostFallback_nid_no_patch(static_cast<std::uintptr_t>(base), static_cast<std::size_t>(bytes));
        GuestMemory::ImportWatched(base, bytes, [&] {
            try {
                step = createSharedBackingImport(context, entry, result);
            } catch (const std::exception& error) {
                if (!hostFallback) throw DmaBufImportFailure(error.what());
                std::fprintf(stderr, "[gpu] dma-buf import of 0x%llx+0x%llx failed (%s)\n", static_cast<unsigned long long>(base), static_cast<unsigned long long>(bytes), error.what());
                step = "dma-buf import";
            }
            return step == nullptr;
        }, watchedDmaBuf);
        const bool refused = step != nullptr && (std::strcmp(step, "UDMABUF_CREATE") == 0 || std::strcmp(step, "UDMABUF_CREATE_LIST") == 0);
        if (step != nullptr && (refused || hostFallback)) {
            if (requester == ImportRequester::ColorTarget && !watchedHostPointer) return failedImport();
            std::fprintf(stderr, "[gpu] dma-buf import of 0x%llx+0x%llx %s at %s; host-pointer import\n", static_cast<unsigned long long>(base), static_cast<unsigned long long>(bytes), refused ? "refused by udmabuf" : "of flexible memory failed", step);
            discardFailedImport(context, entry);
            GuestMemory::ImportWatched(base, bytes, [&] {
                step = createHostPointerImport(context, entry, result);
                return step == nullptr;
            }, watchedHostPointer);
        } else if (step != nullptr) {
            char message[160];
            std::snprintf(message, sizeof(message), "AGC graphics: dma-buf import of 0x%llx+0x%llx failed at %s (%d)", static_cast<unsigned long long>(base), static_cast<unsigned long long>(bytes), step, static_cast<int>(result));
            throw DmaBufImportFailure(message);
        }
    } else if (step != nullptr && watchedDmaBuf != watchedHostPointer && state.dmaBufImportsCoherent) {
        int runsFile = -1;
        std::array<GuestArena::SharedBackingRun, DmaBufRunLimit> runs{};
        std::size_t count = 0;
        if (resolveBackingRuns(entry, runsFile, runs, count)) {
            OwnedDescriptor owned(runsFile);
            GuestMemory::ImportWatched(base, bytes, [&] {
                step = createBackingImport(context, entry, owned.Release(), runs.data(), count, result);
                return step == nullptr;
            }, watchedDmaBuf, false);
        }
    }
    if (step == nullptr && entry.dmaBuf && bytes >= settleFloorBytes && context.settleQueue != VK_NULL_HANDLE && context.settleQueueMutex != nullptr) {
        static const bool traceSettle = std::getenv("APS5_TRACE_HOST_IMPORT") != nullptr;
        const auto start = std::chrono::steady_clock::now();
        if ((step = settleImport(context, state, entry, result)) != nullptr) {
            destroyImport(context, entry);
            entry.buffer = VK_NULL_HANDLE;
            entry.memory = VK_NULL_HANDLE;
            entry.chunk.reset();
            if (dmaBufOnly) {
                char message[160];
                std::snprintf(message, sizeof(message), "AGC graphics: dma-buf import of 0x%llx+0x%llx failed at %s (%d)", static_cast<unsigned long long>(base), static_cast<unsigned long long>(bytes), step, static_cast<int>(result));
                throw DmaBufImportFailure(message);
            }
        } else if (traceSettle) {
            std::fprintf(stderr, "[gpu] settled the dma-buf import of 0x%llx+0x%llx on the settle queue in %.2f ms\n", static_cast<unsigned long long>(base), static_cast<unsigned long long>(bytes), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        }
    }
#endif
    entry.unwatched = step == nullptr && !(entry.dmaBuf ? watchedDmaBuf : watchedHostPointer);
    if (step != nullptr) {
#ifdef _WIN32
        GuestArena::GuestArenaUnmapAlias_nid_postfix(std::exchange(entry.alias, nullptr));
#endif
        std::fprintf(stderr, "[gpu] host import of 0x%llx+0x%llx failed at %s (%d); falling back to copies, requested by %s\n", static_cast<unsigned long long>(base), static_cast<unsigned long long>(bytes), step, static_cast<int>(result), ImportRequesterName(requester));
        const bool exhausted = result == VK_ERROR_OUT_OF_HOST_MEMORY || result == VK_ERROR_OUT_OF_DEVICE_MEMORY;
        if (std::string_view(step) == "vkAllocateMemory") {
            state.allocationFailed = true;
            if (!exhausted) state.allocationFailures = 0;
            if (exhausted && (++state.allocationFailures >= 3 || live + bytes + budget / 8 >= budget)) {
                state.ceiling = std::max<std::uint64_t>(pinnedTotal(state), 1);
                std::fprintf(stderr, "[gpu] host import budget lowered to the %.1f MiB pinned after vkAllocateMemory failed %s\n", pinnedTotal(state) / 1048576.0, state.allocationFailures >= 3 ? "3 times in a row" : "within an eighth of the budget");
            }
        }
#ifdef _WIN32
        static const bool trace = std::getenv("APS5_TRACE_HOST_IMPORT") != nullptr;
        for (std::uint64_t cursor = base; trace && cursor < base + bytes;) {
            MEMORY_BASIC_INFORMATION info{};
            if (VirtualQuery(reinterpret_cast<const void*>(cursor), &info, sizeof(info)) == 0) break;
            const auto regionEnd = reinterpret_cast<std::uint64_t>(info.BaseAddress) + info.RegionSize;
            std::fprintf(stderr, "[gpu]   0x%llx+0x%llx state 0x%lx protect 0x%lx type 0x%lx allocation 0x%llx\n", static_cast<unsigned long long>(cursor), static_cast<unsigned long long>(std::min(regionEnd, base + bytes) - cursor), info.State, info.Protect, info.Type, reinterpret_cast<unsigned long long>(info.AllocationBase));
            cursor = regionEnd;
        }
#else
        static const bool trace = std::getenv("APS5_TRACE_HOST_IMPORT") != nullptr;
        if (std::FILE* maps = trace ? std::fopen("/proc/self/maps", "r") : nullptr) {
            char line[512];
            while (std::fgets(line, sizeof(line), maps) != nullptr) {
                unsigned long long first = 0;
                unsigned long long last = 0;
                if (std::sscanf(line, "%llx-%llx", &first, &last) != 2 || last <= base || first >= base + bytes) continue;
                std::fprintf(stderr, "[gpu]   %s", line);
            }
            std::fclose(maps);
        }
#endif
        return failedImport();
    }
    if (requester == ImportRequester::ColorTarget && !GuestMemory::Watched(base, static_cast<std::size_t>(bytes))) return failedImport();
    first = state.imports.lower_bound(base);
    if (first != state.imports.begin() && std::prev(first)->second.base + std::prev(first)->second.bytes > base) --first;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> unwatched;
    for (auto it = first; it != state.imports.end() && it->first < base + bytes;) {
        const auto next = std::next(it);
        retireVictim(context, state, it, unwatched, lease);
        it = next;
    }
    if (const auto held = !freed && immediate ? budgetedLive(state) : pinnedTotal(state); !label && held + bytes > budget) retireLeastRecent(context, state, lease, held + bytes - budget, base, base + bytes);
    static std::uint64_t importedBytes = 0;
    importedBytes += bytes;
    static const bool trace = std::getenv("APS5_TRACE_HOST_IMPORT") != nullptr;
    state.liveBytes += bytes;
    if (label) {
        entry.label = true;
        state.labelBytes += bytes;
    }
    state.allocationFailures = 0;
    ++counts.made;
    counts.madeBytes += bytes;
    if (!freed && immediate && pinned + reserved + bytes > budget) {
        ++state.credited;
        state.creditedBytes += bytes;
    }
    for (auto it = state.refusals.lower_bound({base, 0}); it != state.refusals.end() && it->first.first < base + bytes;) it = it->first.first + it->first.second <= base + bytes ? state.refusals.erase(it) : std::next(it);
    if (trace) std::fprintf(stderr, "[gpu] host import of 0x%llx+0x%llx ok (%zu live, %.1f MiB live, %.1f MiB ever)%s by %s\n", static_cast<unsigned long long>(base), static_cast<unsigned long long>(bytes), state.imports.size() + 1, state.liveBytes / 1048576.0, importedBytes / 1048576.0, joined ? ", joined at bind" : "", ImportRequesterName(requester));
    entry.joined = joined;
    entry.lastUse = ++state.useCounter;
    state.pendingImports.insert(base);
#ifdef _WIN32
    if (deferredSettles.load(std::memory_order_relaxed) && entry.alias == nullptr && settlesPrivateImports(context, state) && writable) {
        if (entry.unwatched) {
            state.pendingSettles.insert_or_assign(base, PendingSettle{});
            state.settleWanted.push_back(base);
        } else if (base % settleBlockBytes == 0 && bytes % settleBlockBytes == 0 && settled && !GuestMemory::Watched(base, static_cast<std::size_t>(bytes))) {
            entry.unwatched = true;
            state.pendingSettles.insert_or_assign(base, PendingSettle{SettlePhase::Settled, 0});
            state.settleReady.push_back(base);
        }
    }
#endif
    const auto [placed, added] = state.imports.emplace(base, entry);
    if (added && leaseWaitMode() != LeaseWaitMode::Locked) {
        const auto [from, to] = touchedSpan(placed->second);
        state.index.Insert(base, from, to);
    }
    if (added) {
        ++state.inserted;
        importSetChanged();
    }
    coverGrowth(state, base, bytes);
    owner.armed = false;
    rewatchRetired(state, std::move(unwatched));
    return &placed->second;
}

// The readable registered range containing [begin, end), or null.
const GuestAllocations::Range* containingRange(const GuestAllocations::Lease& lease, std::uint64_t begin, std::uint64_t end) {
    const auto found = std::upper_bound(lease.begin(), lease.end(), begin, [](std::uint64_t value, const auto& range) { return value < range->address; });
    if (found == lease.begin()) return nullptr;
    const auto& range = *std::prev(found);
    return range->HostReadable() && begin >= range->address && end <= range->address + range->bytes ? range.get() : nullptr;
}

std::vector<std::pair<std::uint64_t, std::uint64_t>> changedSpans(std::vector<RefreshedRange>& refreshed, const GuestAllocations::Lease& lease) {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> spans;
    std::vector<RefreshedRange> next;
    next.reserve(lease.size());
    const auto add = [&](std::uint64_t address, std::uint64_t bytes) {
        if (!spans.empty() && address <= spans.back().second) spans.back().second = std::max(spans.back().second, address + bytes);
        else spans.emplace_back(address, address + bytes);
    };
    const auto take = [&](const std::shared_ptr<const GuestAllocations::Range>& range) {
        add(range->address, range->bytes);
        next.push_back({range->address, range->bytes, range});
    };
    std::size_t first = 0;
    std::size_t second = 0;
    while (first < refreshed.size() || second < lease.size()) {
        if (second == lease.size() || (first < refreshed.size() && refreshed[first].address < lease[second]->address)) {
            add(refreshed[first].address, refreshed[first].bytes);
            ++first;
        } else if (first == refreshed.size() || lease[second]->address < refreshed[first].address) {
            take(lease[second++]);
        } else {
            if (refreshed[first].range.owner_before(lease[second]) || lease[second].owner_before(refreshed[first].range)) {
                add(refreshed[first].address, refreshed[first].bytes);
                take(lease[second]);
            } else {
                next.push_back(std::move(refreshed[first]));
            }
            ++first;
            ++second;
        }
    }
    refreshed = std::move(next);
    return spans;
}

void applyChangedSpans(const Context& context, HostImports& state, const GuestAllocations::Lease& lease, const std::vector<std::pair<std::uint64_t, std::uint64_t>>& changed, bool whole) {
    state.gateRefusals.clear();
    const auto budget = effectiveBudget(context, state);
    const auto window = importWindow.load(std::memory_order_relaxed);
    auto pending = std::exchange(state.pendingImports, {});
    const auto affected = [&](std::uint64_t base, std::uint64_t bytes) {
        if (whole) return true;
        const auto low = base / window * window;
        const auto high = std::max(low + window, base + bytes);
        const auto found = std::upper_bound(changed.begin(), changed.end(), low, [](std::uint64_t value, const auto& span) { return value < span.second; });
        return found != changed.end() && found->first < high;
    };
    const auto starts = [&](std::uint64_t address) {
        const auto index = leasedIndexContaining(lease, address);
        return index != lease.size() && lease[index]->address == address;
    };
    std::erase_if(state.sparseRunEnds, [&](const auto& entry) { return affected(entry.first, 1) && !starts(entry.first); });
    std::erase_if(state.sparseRunJoins, [&](const auto& entry) { return affected(entry.first, 1) && !starts(entry.first); });
    std::vector<std::pair<std::uint64_t, std::uint64_t>> unwatched;
    std::vector<std::uint64_t> kept;
    const auto check = [&](std::map<std::uint64_t, HostImport>::iterator it) {
        if (sameRange(it->second, lease)) {
            if (it->second.unwatched) GuestMemory::Unwatch(it->first, it->second.bytes);
            kept.push_back(it->first);
            return std::next(it);
        }
        static const bool trace = std::getenv("APS5_TRACE_HOST_IMPORT") != nullptr;
        if (trace && leasedRangeOwner(lease, it->first, it->first + it->second.bytes) != nullptr) std::fprintf(stderr, "[gpu] host import of 0x%llx+0x%llx retired: the range was mapped again\n", static_cast<unsigned long long>(it->first), static_cast<unsigned long long>(it->second.bytes));
        const auto next = std::next(it);
        noteRetiredUnwatched(unwatched, it->second, lease);
        retireImport(context.device, state, it, lease);
        return next;
    };
    if (whole) {
        for (auto it = state.imports.begin(); it != state.imports.end();) it = check(it);
    } else {
        std::uint64_t unchecked = 0;
        for (const auto& [begin, end] : changed) {
            auto it = state.imports.lower_bound(std::max(begin / window * window, unchecked));
            if (it != state.imports.begin() && std::prev(it)->first >= unchecked && std::prev(it)->first + std::prev(it)->second.bytes > begin) --it;
            while (it != state.imports.end() && it->first / window * window < end) {
                pending.erase(it->first);
                it = check(it);
            }
            unchecked = it == state.imports.end() ? std::numeric_limits<std::uint64_t>::max() : it->first;
        }
        for (const auto base : pending) {
            if (const auto it = state.imports.find(base); it != state.imports.end()) check(it);
        }
    }
    if (importRunRemapRetire()) {
        for (auto base = state.aliasRunBases.begin(); base != state.aliasRunBases.end();) {
            const auto it = state.imports.find(*base);
            if (it == state.imports.end() || it->second.runEnd == 0) {
                base = state.aliasRunBases.erase(base);
                continue;
            }
            if (!whole && !affected(it->second.runBegin, it->second.runEnd - it->second.runBegin)) {
                ++base;
                continue;
            }
            std::erase(kept, *base);
            noteRetiredUnwatched(unwatched, it->second, lease);
            retireImport(context.device, state, it, lease);
            runRemapRetired.fetch_add(1, std::memory_order_relaxed);
            base = state.aliasRunBases.erase(base);
        }
    }
    rewatchRetired(state, std::move(unwatched));
    for (auto it = state.failed.begin(); it != state.failed.end();) it = !affected(it->second.base, it->second.bytes) || sameRange(it->second, lease, budget) ? std::next(it) : state.failed.erase(it);
    for (auto it = state.failedJoins.begin(); it != state.failedJoins.end();) it = !affected(it->second.base, it->second.bytes) || sameRun(it->second, joinedRun(lease, it->second.base, it->second.base + it->second.bytes)) ? std::next(it) : state.failedJoins.erase(it);
    for (auto it = state.failedBlocks.begin(); it != state.failedBlocks.end();) it = !affected(it->first.first, it->first.second) || sameRun(it->second, exactRun(lease, it->first.first, it->first.second)) ? std::next(it) : state.failedBlocks.erase(it);
    for (auto it = state.refusals.begin(); it != state.refusals.end();) it = !affected(it->first.first, it->first.second) || (stillRefused(state, &it->second, budget) && sameRun(it->second, exactRun(lease, it->first.first, it->first.second))) ? std::next(it) : state.refusals.erase(it);
    for (auto it = state.evictingRefusals.begin(); it != state.evictingRefusals.end();) it = !affected(it->first.first, it->first.second) || (evictingRefusalCurrent(state, it->second, budget) && sameRun(it->second, exactRun(lease, it->first.first, it->first.second))) ? std::next(it) : state.evictingRefusals.erase(it);
    const auto alignment = context.hostImportAlignment;
    for (auto it = state.growth.begin(); it != state.growth.end();) {
        if (!affected(it->first, it->second.end - it->first)) {
            ++it;
            continue;
        }
        const auto desired = desiredRun(lease, it->first, alignment);
        if (!desired || desired->first != it->first || desired->second != it->second.end || peekImport(state, it->first, it->second.end) != nullptr) {
            it = state.growth.erase(it);
            continue;
        }
        if (it->second.blocked == GrowthBlock::Failed) it->second.blocked = GrowthBlock::Untried;
        ++it;
    }
    for (const auto base : kept) {
        const auto found = state.imports.find(base);
        if (found == state.imports.end() || found->second.joined) continue;
        const auto desired = desiredRun(lease, base, alignment);
        if (!desired || desired->first > base || base + found->second.bytes > desired->second || peekImport(state, desired->first, desired->second) != nullptr) continue;
        auto& run = growthAt(state, desired->first, desired->second)->second;
        if (run.blocked == GrowthBlock::Failed) run.blocked = GrowthBlock::Untried;
    }
    resetGrowthFloor(state);
}

void refreshImports(const Context& context, HostImports& state, const GuestAllocations::Lease& lease) {
    if (state.device != context.device) {
#ifdef _WIN32
        drainSettles(state);
#endif
        state.index.Clear();
        while (!state.imports.empty()) {
            auto node = state.imports.extract(state.imports.begin());
            if (state.device != VK_NULL_HANDLE && state.destroyBuffer != nullptr && state.freeMemory != nullptr) {
                auto parked = std::make_shared<RetiredImport>(state.device, state.destroyBuffer, state.freeMemory, std::move(node));
                parked->Pin();
                state.parked[state.device].push_back(std::move(parked));
                continue;
            }
#ifdef _WIN32
            GuestArena::GuestArenaUnmapAlias_nid_postfix(node.mapped().alias);
#endif
        }
        state.liveBytes = 0;
        state.labelBytes = 0;
        state.failed.clear();
        state.failedJoins.clear();
        state.failedBlocks.clear();
        state.refusals.clear();
        state.evictingRefusals.clear();
        state.gateRefusals.clear();
        state.ceiling = 0;
        state.allocationFailures = 0;
        state.allocationFailed = false;
        state.reportNoted = 0;
        state.sparseRunEnds.clear();
        state.sparseRunJoins.clear();
        state.importedAtMap.clear();
        state.device = context.device;
        state.destroyBuffer = context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer");
        state.freeMemory = context.Function<PFN_vkFreeMemory>("vkFreeMemory");
        state.refreshedRanges.clear();
        state.refreshedWindow = 0;
        state.pendingImports.clear();
        state.growth.clear();
        state.growthFloor = std::numeric_limits<std::uint64_t>::max();
        state.growthDue = false;
        state.heapOwedBytes = 0;
        state.heapOwedFired = false;
        state.refreshedGeneration = 0;
        resetEpoch(state);
    }
    if (state.destroyBuffer == nullptr) state.destroyBuffer = context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer");
    if (state.freeMemory == nullptr) state.freeMemory = context.Function<PFN_vkFreeMemory>("vkFreeMemory");
    const auto generation = GuestAllocations::GuestAllocationsGeneration_nid_postfix();
    if (generation == state.refreshedGeneration) return;
    state.refreshedGeneration = generation;
    const auto window = importWindow.load(std::memory_order_relaxed);
    const bool whole = window == 0 || window != state.refreshedWindow;
    const auto changed = changedSpans(state.refreshedRanges, lease);
    state.refreshedWindow = window;
    if (IncrementalAddressSpace()) Incremental().reconciledWhole.fetch_add(1, std::memory_order_relaxed);
    applyChangedSpans(context, state, lease, changed, whole);
}

void promoteGrowth(const Context& context, HostImports& state, const GuestAllocations::Lease& everywhere) {
    state.growthDue = false;
    retiredPinnedReleased.store(false, std::memory_order_release);
    if (state.growth.empty()) return;
    const auto budget = effectiveBudget(context, state);
    std::vector<std::pair<std::uint64_t, std::uint64_t>> due;
    for (const auto& [begin, run] : state.growth) {
        if (run.blocked == GrowthBlock::Untried || run.blocked == GrowthBlock::Held || (run.blocked == GrowthBlock::Budget && (budget > run.budget || pinnedTotal(state) < run.pinnedBytes))) due.emplace_back(begin, run.end);
    }
    if (due.empty()) {
        resetGrowthFloor(state);
        return;
    }
    GuestAllocations::Lease local;
    if (const auto window = importWindow.load(std::memory_order_relaxed); everywhere.empty() && window != 0) {
        PatchSpans blocks;
        for (const auto& [begin, end] : due) blocks.push_back(importBlocks(begin, end - begin, window));
        local = GuestAllocations::GuestAllocationsAcquireOver_nid_no_patch(blocks);
    }
    const auto& lease = everywhere.empty() ? local : everywhere;
    const auto owed = [&](std::uint64_t begin, std::uint64_t end) {
        const auto found = state.growth.find(begin);
        return found != state.growth.end() && found->second.end == end ? found : state.growth.end();
    };
    for (const auto& [begin, end] : due) {
        auto found = owed(begin, end);
        if (found == state.growth.end()) continue;
        found->second.blocked = GrowthBlock::Failed;
        importAllocation(context, state, begin, lease, ImportRequester::Build, 0, false);
        found = owed(begin, end);
        if (found == state.growth.end()) continue;
        const auto desired = desiredRun(lease, begin, context.hostImportAlignment);
        if (!desired || desired->first != begin || desired->second != end || peekImport(state, begin, end) != nullptr) {
            state.growth.erase(found);
            continue;
        }
        if (const auto refused = state.refusals.find({begin, end - begin}); found->second.blocked == GrowthBlock::Failed && refused != state.refusals.end()) found->second = GrowthRun{end, GrowthBlock::Budget, refused->second.budget, refused->second.pinnedBytes};
    }
    resetGrowthFloor(state);
    state.growthDue = false;
}

const HostImport* peekImport(const HostImports& state, std::uint64_t begin, std::uint64_t end) {
    auto found = state.imports.upper_bound(begin);
    if (found == state.imports.begin()) return nullptr;
    --found;
    const auto& entry = found->second;
    return begin < entry.base || end > entry.base + entry.bytes ? nullptr : &entry;
}

const HostImport* findImport(HostImports& state, std::uint64_t begin, std::uint64_t end) {
    if (IncrementalAddressSpace()) {
        auto& slot = resolutionSlot(state, begin, end);
        const auto* held = resolvedImport(state, slot, begin, end);
        (held != nullptr ? Incremental().resolutionHits : Incremental().resolutionMisses).fetch_add(1, std::memory_order_relaxed);
        if (held == nullptr) held = peekImport(state, begin, end);
        if (held == nullptr) return nullptr;
        slot = {begin, end, held, state.epoch};
        held->lastUse = ++state.useCounter;
        return held;
    }
    if (recentImportsEnabled()) {
        if (const auto* recent = recentImport(state, begin, end)) return recent;
    }
    const auto* entry = peekImport(state, begin, end);
    if (entry != nullptr) {
        entry->lastUse = ++state.useCounter;
        if (recentImportsEnabled()) rememberImport(state, entry);
    }
    return entry;
}

const HostImport* importAccess(const Context& context, HostImports& state, std::uint64_t begin, std::uint64_t end, const GuestAllocations::Lease& lease, ImportRequester requester) {
    if (!runCovers(lease, begin, end)) return findImport(state, begin, end);
    const auto* entry = importAllocation(context, state, begin, lease, requester, end);
    return entry != nullptr && findImport(state, begin, end) == entry ? entry : nullptr;
}

// Whether the imports need reconciling before a lookup: the registry changed since the last walk.
bool importsStale(const Context& context, const HostImports& state) {
    return state.device != context.device || GuestAllocations::GuestAllocationsGeneration_nid_postfix() != state.refreshedGeneration;
}

bool refreshedFromLoggedChanges(const Context& context, HostImports& state) {
    const auto window = importWindow.load(std::memory_order_relaxed);
    if (state.device != context.device || window == 0 || window != state.refreshedWindow) return false;
    auto& spans = state.loggedChanges;
    spans.clear();
    std::uint64_t current = 0;
    if (!GuestAllocations::GuestAllocationsChangesSince_nid_no_patch(state.refreshedGeneration, spans, current)) return false;
    std::sort(spans.begin(), spans.end());
    std::size_t merged = 0;
    for (const auto& span : spans) {
        if (merged != 0 && span.first <= spans[merged - 1].second) spans[merged - 1].second = std::max(spans[merged - 1].second, span.second);
        else spans[merged++] = span;
    }
    spans.resize(merged);
    const auto touched = [&](std::uint64_t base, std::uint64_t bytes) {
        const auto low = base / window * window;
        const auto high = std::max(low + window, base + bytes);
        const auto found = std::upper_bound(spans.begin(), spans.end(), low, [](std::uint64_t value, const auto& span) { return value < span.second; });
        return found != spans.end() && found->first < high;
    };
    for (const auto& [key, failure] : state.failed) {
        if (touched(failure.base, failure.bytes)) return false;
    }
    for (const auto& [key, failure] : state.failedJoins) {
        if (touched(failure.base, failure.bytes)) return false;
    }
    for (const auto& [key, failure] : state.failedBlocks) {
        if (touched(key.first, key.second)) return false;
    }
    for (const auto& [key, refusal] : state.refusals) {
        if (touched(key.first, key.second)) return false;
    }
    for (const auto& [key, refusal] : state.evictingRefusals) {
        if (touched(key.first, key.second)) return false;
    }
    for (const auto& [begin, run] : state.growth) {
        if (touched(begin, run.end - begin)) return false;
    }
    for (const auto& [base, end] : state.sparseRunEnds) {
        if (touched(base, 1)) return false;
    }
    for (const auto& [base, joins] : state.sparseRunJoins) {
        if (touched(base, 1)) return false;
    }
    auto& checked = state.loggedImports;
    checked.clear();
    std::uint64_t unchecked = 0;
    for (const auto& [begin, end] : spans) {
        auto it = state.imports.lower_bound(std::max(begin / window * window, unchecked));
        if (it != state.imports.begin() && std::prev(it)->first >= unchecked && std::prev(it)->first + std::prev(it)->second.bytes > begin) --it;
        for (; it != state.imports.end() && it->first / window * window < end; ++it) checked.push_back(&it->second);
        unchecked = it == state.imports.end() ? std::numeric_limits<std::uint64_t>::max() : it->first;
    }
    const auto walked = checked.size();
    for (const auto base : state.pendingImports) {
        const auto seen = std::lower_bound(checked.begin(), checked.begin() + walked, base, [](const HostImport* entry, std::uint64_t value) { return entry->base < value; });
        if (seen != checked.begin() + walked && (*seen)->base == base) continue;
        if (const auto found = state.imports.find(base); found != state.imports.end()) checked.push_back(&found->second);
    }
    auto& mapped = state.loggedMapped;
    mapped.clear();
    for (const auto* entry : checked) {
        for (const auto& range : entry->ranges) mapped.emplace_back(range);
    }
    const auto local = mapped.empty() ? GuestAllocations::Lease{} : GuestAllocations::GuestAllocationsAcquireMapped_nid_no_patch(mapped);
    mapped.clear();
    for (const auto* entry : checked) {
        if (!sameRange(*entry, local)) return false;
    }
    const auto alignment = context.hostImportAlignment;
    for (const auto* entry : checked) {
        if (entry->unwatched) GuestMemory::Unwatch(entry->base, entry->bytes);
        if (entry->joined) continue;
        const auto desired = desiredRun(local, entry->base, alignment);
        if (!desired || desired->first > entry->base || entry->base + entry->bytes > desired->second || peekImport(state, desired->first, desired->second) != nullptr) continue;
        auto& run = growthAt(state, desired->first, desired->second)->second;
        if (run.blocked == GrowthBlock::Failed) run.blocked = GrowthBlock::Untried;
    }
    resetGrowthFloor(state);
    state.refreshedGeneration = current;
    state.gateRefusals.clear();
    state.pendingImports.clear();
    return true;
}

bool reconcileLoggedImports(const Context& context, HostImports& state) {
    const auto window = importWindow.load(std::memory_order_relaxed);
    if (state.device != context.device || state.destroyBuffer == nullptr || window == 0 || window != state.refreshedWindow) return false;
    GuestAllocations::RegistryDelta delta;
    PatchSpans around;
    PatchSpans needed;
    for (int round = 0; round < 4; ++round) {
        if (GuestAllocations::GuestAllocationsDelta_nid_no_patch(state.refreshedGeneration, around, StableSpanLimit, delta) != GuestAllocations::DeltaStatus::Complete) return false;
        needed.clear();
        const auto need = [&](std::uint64_t base, std::uint64_t bytes) {
            const auto blocks = importBlocks(base, bytes, window);
            if (patchSpansOverlap(delta.changed, blocks.first, blocks.second)) needed.push_back(blocks);
        };
        for (const auto& [key, failure] : state.failed) need(failure.base, failure.bytes);
        for (const auto& [key, failure] : state.failedJoins) need(failure.base, failure.bytes);
        for (const auto& [key, failure] : state.failedBlocks) need(key.first, key.second);
        for (const auto& [key, refusal] : state.refusals) need(key.first, key.second);
        for (const auto& [key, refusal] : state.evictingRefusals) need(key.first, key.second);
        for (const auto& [begin, run] : state.growth) need(begin, run.end - begin);
        for (const auto& [base, end] : state.sparseRunEnds) need(base, 1);
        for (const auto& [base, joins] : state.sparseRunJoins) need(base, 1);
        std::uint64_t checked = 0;
        std::uint64_t unchecked = 0;
        for (const auto& [begin, end] : delta.changed) {
            auto it = state.imports.lower_bound(std::max(begin / window * window, unchecked));
            if (it != state.imports.begin() && std::prev(it)->first >= unchecked && std::prev(it)->first + std::prev(it)->second.bytes > begin) --it;
            for (; it != state.imports.end() && it->first / window * window < end; ++it, ++checked) needed.push_back(importBlocks(it->first, it->second.bytes, window));
            unchecked = it == state.imports.end() ? std::numeric_limits<std::uint64_t>::max() : it->first;
        }
        for (const auto base : state.pendingImports) {
            if (const auto found = state.imports.find(base); found != state.imports.end()) needed.push_back(importBlocks(base, found->second.bytes, window));
        }
        mergePatchSpans(needed);
        auto covered = delta.changed;
        covered.insert(covered.end(), around.begin(), around.end());
        mergePatchSpans(covered);
        if (patchSpansCover(covered, needed)) {
            Incremental().reconciledFromLog.fetch_add(1, std::memory_order_relaxed);
            Incremental().importsChecked.fetch_add(checked + state.pendingImports.size(), std::memory_order_relaxed);
            state.refreshedGeneration = delta.generation;
            applyChangedSpans(context, state, delta.ranges, delta.changed, false);
            return true;
        }
        around.insert(around.end(), needed.begin(), needed.end());
        mergePatchSpans(around);
    }
    return false;
}

bool reconciledFromLog(const Context& context, HostImports& state) {
    return IncrementalAddressSpace() ? reconcileLoggedImports(context, state) : refreshedFromLoggedChanges(context, state);
}

void reconcileImports(const Context& context, HostImports& state) {
    if (!importsStale(context, state) || (IncrementalAddressSpace() && reconcileLoggedImports(context, state))) return;
    refreshImports(context, state, GuestAllocations::GuestAllocationsAcquire_nid_postfix());
}

GuestAllocations::Lease accessLease(const HostImports* state, std::uint64_t begin, std::uint64_t end) {
    const auto window = importWindow.load(std::memory_order_relaxed);
    if (window == 0 || !IncrementalAddressSpace()) return GuestAllocations::GuestAllocationsAcquire_nid_postfix();
    if (state != nullptr) {
        if (const auto* low = peekImport(*state, begin, begin + 1)) begin = std::min(begin, low->base);
        if (const auto* high = peekImport(*state, end - 1, end)) end = std::max(end, high->base + high->bytes);
    }
    return GuestAllocations::GuestAllocationsAcquireOver_nid_no_patch({importBlocks(begin, end - begin, window)});
}

// The mirror registry: by range base. The map is protected by `mutex` (findMirror runs in a build's
// unlocked stage A, UploadPrepare); the mirrors' contents (fills, refreshes, sweeps) change under
// GuestMemory::GpuMutex only (every completion and every stage B holds it). APS5_NO_LEASE_MIRROR=1
// restores copies.
struct ImageMirrors {
    AgcDriver::Mutex mutex;
    VkDevice device = VK_NULL_HANDLE;
    std::map<std::uint64_t, std::shared_ptr<ImageMirror>> entries;
    std::set<std::uint64_t> failed;
    std::uint64_t heapBytes = 0;
    // APS5_PROFILE_DRAW counters, reported every 10 s as [buffers] image mirrors.
    std::uint64_t builds = 0;
    std::uint64_t heapRefills = 0;
    std::uint64_t heapUnwatched = 0;
    std::uint64_t heapImported = 0;
    std::uint64_t heapImportedBytes = 0;
    std::uint64_t subranges = 0;
    std::uint64_t sparseBinds = 0;
    std::uint64_t rebuilds = 0;
    std::uint64_t refreshes = 0;
    std::uint64_t blocksCompared = 0;
    std::uint64_t blocksCopied = 0;
    // Refreshes that had to wait for recorded work writing the range.
    std::uint64_t syncs = 0;
    std::uint64_t serials = 0;
    std::uint64_t version = 0;
    std::uint64_t pinnedSpace = 0;
    std::uint64_t pinnedVersion = 0;
    std::uint64_t sweeps = 0;
    std::uint64_t heapChecks = 0;
    std::uint64_t evictions = 0;
    std::uint64_t dispatchCounter = 0;
    std::chrono::steady_clock::time_point lastReport = std::chrono::steady_clock::now();
};

// APS5_PROFILE_DRAW: the parts of one address-based build (see GuestBufferMemory::CountAddressBuild),
// timed on the building thread by AcquireRegistered, summed into the totals with the caller's
// snapshot compares and printed as the [address] line every 10 s.
struct AddressBuildTiming {
    double leaseUs = 0;
    double importsUs = 0;
    double mirrorsUs = 0;
    double compareUs = 0;
    std::uint64_t blocksCompared = 0;
    std::uint64_t blocksCopied = 0;
};

AddressBuildTiming& ThreadAddressTiming() {
    thread_local AddressBuildTiming timing;
    return timing;
}

struct AddressBuildTotals {
    AgcDriver::Mutex mutex;
    std::uint64_t builds = 0;
    AddressBuildTiming sums;
    double snapshotsUs = 0;
    std::uint64_t lifetimeBuilds = 0;
    AddressBuildTiming lifetimeSums;
    double lifetimeSnapshotsUs = 0;
    BdaResources::TableCacheStats tableSeen;
    AddressSpaceStats spaceSeen;
    IncrementalSpaceStats incrementalSeen;
    std::chrono::steady_clock::time_point lastReport = std::chrono::steady_clock::now();
};

AddressBuildTotals& AddressBuilds() {
    static AddressBuildTotals totals;
    return totals;
}

ImageMirrors& Mirrors() {
    static ImageMirrors mirrors;
    return mirrors;
}

using SnapshotCopies = Detail::SnapshotCopies;

SnapshotCopies& SnapshotCopyCache() {
    static SnapshotCopies copies;
    return copies;
}

std::shared_ptr<Buffer> snapshotCopy(const Context& context, std::uint64_t address, std::span<const std::byte> bytes, VkBufferUsageFlags usage) {
    auto& copies = SnapshotCopyCache();
    std::lock_guard lock(copies.mutex);
    if (copies.device != context.device) {
        copies.Clear();
        copies.device = context.device;
    }
    const SnapshotCopies::Key key{address, bytes.size(), usage};
    if (const auto found = copies.entries.find(key); found != copies.entries.end()) {
        if (std::memcmp(found->second.bytes.data(), bytes.data(), bytes.size()) == 0) {
            copies.recency.splice(copies.recency.end(), copies.recency, found->second.recent);
            return found->second.buffer;
        }
        copies.recency.erase(found->second.recent);
        copies.bytes -= bytes.size();
        copies.entries.erase(found);
    }
    auto buffer = std::make_shared<Buffer>(context, bytes.size(), usage);
    std::memcpy(buffer->Bytes().data(), bytes.data(), bytes.size());
    if (bytes.size() > SnapshotCopies::Budget) return buffer;
    while (!copies.recency.empty() && (copies.bytes + bytes.size() > SnapshotCopies::Budget || copies.entries.size() >= SnapshotCopies::MaxEntries)) {
        const auto oldest = copies.entries.find(copies.recency.front());
        copies.bytes -= std::get<1>(oldest->first);
        copies.entries.erase(oldest);
        copies.recency.pop_front();
    }
    copies.Insert(key, buffer, bytes);
    return buffer;
}

struct UploadCopies {
    struct SparseSpan {
        std::uint64_t first;
        std::uint64_t last;
        std::uint64_t generation;
    };
    using Spans = std::vector<SparseSpan>;
    using Key = std::tuple<std::uint64_t, std::size_t, VkBufferUsageFlags>;
    using Pieces = std::vector<std::pair<std::uint64_t, std::uint64_t>>;
    AgcDriver::Mutex mutex;
    VkDevice device = VK_NULL_HANDLE;
    struct Entry {
        std::shared_ptr<Buffer> buffer;
        std::uint64_t generation = 0;
        Pieces pieces;
        std::shared_ptr<const Spans> sparseSpans;
        std::list<Key>::iterator recent;
    };
    std::map<Key, Entry> entries;
    std::list<Key> recency;
    std::size_t bytes = 0;
};

std::size_t uploadCacheBudget() {
    static const std::size_t bytes = [] {
        const char* value = std::getenv("APS5_UPLOAD_CACHE_MIB");
        return static_cast<std::size_t>(value != nullptr ? std::strtoull(value, nullptr, 10) : 512ull) << 20u;
    }();
    return bytes;
}

constexpr std::size_t uploadCacheEntries = 256;

UploadCopies& UploadCopyCache() {
    static UploadCopies copies;
    return copies;
}

void resetUploadCache(UploadCopies& copies, VkDevice device) {
    copies.entries.clear();
    copies.recency.clear();
    copies.bytes = 0;
    copies.device = device;
}

std::uint64_t collectUploadWrites(std::uint64_t begin, bool sparse, const UploadCopies::Pieces& backed, std::size_t bytes) {
    if (!GuestMemory::WriteWatched()) return 0;
    if (!sparse) return GuestMemory::CollectWrites(begin, bytes);
    std::uint64_t generation = 0;
    for (const auto& [first, last] : backed) {
        generation = GuestMemory::CollectWrites(first, static_cast<std::size_t>(last - first));
        if (generation == 0) return 0;
    }
    return generation;
}

bool uploadUnchanged(std::uint64_t begin, bool sparse, const UploadCopies::Pieces& backed, std::size_t bytes, std::uint64_t generation) {
    if (generation == 0) return false;
    if (!sparse) return GuestMemory::CollectWritesUncached(begin, bytes) != 0 && GuestMemory::UnchangedSince(begin, bytes, generation);
    for (const auto& [first, last] : backed) {
        const auto size = static_cast<std::size_t>(last - first);
        if (GuestMemory::CollectWritesUncached(first, size) == 0 || !GuestMemory::UnchangedSince(first, size, generation)) return false;
    }
    return true;
}

std::shared_ptr<Buffer> findUploaded(const Context& context, std::uint64_t begin, bool sparse, const UploadCopies::Pieces& backed, std::size_t bytes, VkBufferUsageFlags usage, std::uint64_t& generation) {
    generation = 0;
    if (uploadCacheBudget() == 0) return nullptr;
    auto& copies = UploadCopyCache();
    const UploadCopies::Key key{begin, bytes, usage};
    {
        std::lock_guard lock(copies.mutex);
        if (copies.device != context.device) {
            resetUploadCache(copies, context.device);
            return nullptr;
        }
        const auto found = copies.entries.find(key);
        if (found == copies.entries.end() || found->second.pieces != backed) return nullptr;
        generation = found->second.generation;
    }
    if (!uploadUnchanged(begin, sparse, backed, bytes, generation)) return nullptr;
    std::lock_guard lock(copies.mutex);
    const auto found = copies.entries.find(key);
    if (found == copies.entries.end() || found->second.generation != generation) return nullptr;
    copies.recency.splice(copies.recency.end(), copies.recency, found->second.recent);
    return found->second.buffer;
}

bool epochUploadsEnabled() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_EPOCH_UPLOADS");
        return text != nullptr && text[0] != '\0' && text[0] != '0';
    }();
    return enabled;
}

bool epochUploadsFirstEnabled() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_EPOCH_UPLOADS_FIRST");
        return text != nullptr && text[0] != '\0' && text[0] != '0' && epochUploadsEnabled();
    }();
    return enabled;
}

std::uint64_t verifyEpochUploadsEvery() {
    static const std::uint64_t every = [] {
        const char* text = std::getenv("APS5_VERIFY_EPOCH_UPLOADS");
        return text != nullptr ? std::strtoull(text, nullptr, 10) : 0ull;
    }();
    return every;
}

struct EpochUploads {
    struct State {
        std::uint64_t tick = 0;
        std::uint64_t stored = 0;
        std::uint64_t forgotten = 0;
        std::uint64_t registered = 0;
    };
    struct Entry {
        std::shared_ptr<Buffer> buffer;
        State state;
        UploadCopies::Pieces pieces;
        std::uint64_t ticket = 0;
        std::list<UploadCopies::Key>::iterator recent;

        bool Remapped(const UploadCopies::Pieces& now, const State& at) const { return pieces != now || state.forgotten != at.forgotten || state.registered != at.registered; }
        bool Holds(const UploadCopies::Pieces& now, const State& at, std::uint64_t epoch) const { return buffer != nullptr && !Remapped(now, at) && state.stored == at.stored && state.tick >= epoch; }
    };
    using Entries = std::map<UploadCopies::Key, Entry>;
    static constexpr std::size_t MaxEntries = 4096;
    AgcDriver::Mutex mutex;
    VkDevice device = VK_NULL_HANDLE;
    Entries entries;
    std::list<UploadCopies::Key> recency;
    std::size_t bytes = 0;
    std::uint64_t longest = 0;
    std::uint64_t tickets = 0;
    std::atomic<std::size_t> live{0};
    std::atomic<std::uint64_t> shared{0}, sharedBytes{0}, copied{0}, copiedBytes{0}, absent{0}, epochPassed{0}, stored{0}, remapped{0}, dropped{0}, evicted{0}, unpublished{0}, verified{0}, mismatched{0}, hostDropped{0}, servedFirst{0}, refusedFirst{0}, firstBuilds{0}, firstUs{0};

    Entries::iterator Erase(Entries::iterator entry, std::vector<std::shared_ptr<Buffer>>& released) {
        bytes -= std::get<1>(entry->first);
        recency.erase(entry->second.recent);
        if (entry->second.buffer != nullptr) released.push_back(std::move(entry->second.buffer));
        entry = entries.erase(entry);
        live.store(entries.size(), std::memory_order_release);
        return entry;
    }
};

EpochUploads& EpochUploadCache() {
    static EpochUploads uploads;
    return uploads;
}

EpochUploads::State epochUploadState(std::uint64_t begin, std::size_t bytes) {
    const auto tick = GuestMemory::NewestCollectEpoch();
    return {tick, GuestMemory::NewestStamp(begin, bytes), GuestMemory::ForgetStamp(begin, bytes), GuestAllocations::GuestAllocationsGeneration_nid_postfix()};
}

std::shared_ptr<Buffer> findEpochUpload(const Context& context, const UploadCopies::Key& key, const UploadCopies::Pieces& pieces, const EpochUploads::State& now, std::uint64_t epoch, std::uint64_t& ticket) {
    auto& uploads = EpochUploadCache();
    std::vector<std::shared_ptr<Buffer>> released;
    std::lock_guard lock(uploads.mutex);
    if (uploads.device != context.device) {
        while (!uploads.entries.empty()) uploads.Erase(uploads.entries.begin(), released);
        uploads.device = context.device;
        uploads.longest = 0;
    }
    if (const auto found = uploads.entries.find(key); found != uploads.entries.end()) {
        const auto& entry = found->second;
        const bool remapped = entry.Remapped(pieces, now);
        if (entry.Holds(pieces, now, epoch)) {
            uploads.recency.splice(uploads.recency.end(), uploads.recency, entry.recent);
            return entry.buffer;
        }
        (entry.buffer == nullptr ? uploads.unpublished : remapped ? uploads.remapped : entry.state.stored != now.stored ? uploads.stored : uploads.epochPassed).fetch_add(1, std::memory_order_relaxed);
        uploads.Erase(found, released);
    } else uploads.absent.fetch_add(1, std::memory_order_relaxed);
    const auto bytes = std::get<1>(key);
    if (bytes > uploadCacheBudget()) return nullptr;
    while (!uploads.recency.empty() && (uploads.bytes + bytes > uploadCacheBudget() || uploads.entries.size() >= EpochUploads::MaxEntries)) {
        uploads.Erase(uploads.entries.find(uploads.recency.front()), released);
        uploads.evicted.fetch_add(1, std::memory_order_relaxed);
    }
    ticket = ++uploads.tickets;
    uploads.recency.push_back(key);
    uploads.entries.emplace(key, EpochUploads::Entry{nullptr, now, pieces, ticket, std::prev(uploads.recency.end())});
    uploads.bytes += bytes;
    uploads.longest = std::max<std::uint64_t>(uploads.longest, bytes);
    uploads.live.store(uploads.entries.size(), std::memory_order_seq_cst);
    return nullptr;
}

void publishEpochUpload(const UploadCopies::Key& key, std::uint64_t ticket, const std::shared_ptr<Buffer>& buffer) {
    auto& uploads = EpochUploadCache();
    std::lock_guard lock(uploads.mutex);
    if (const auto found = uploads.entries.find(key); found != uploads.entries.end() && found->second.ticket == ticket) found->second.buffer = buffer;
    else uploads.unpublished.fetch_add(1, std::memory_order_relaxed);
}

void dropEpochUploads(std::uint64_t begin, std::uint64_t end, bool host = false) {
    auto& uploads = EpochUploadCache();
    if (uploads.live.load(std::memory_order_seq_cst) == 0) return;
    std::vector<std::shared_ptr<Buffer>> released;
    std::lock_guard lock(uploads.mutex);
    const auto from = begin > uploads.longest ? begin - uploads.longest : 0;
    for (auto entry = uploads.entries.lower_bound({from, 0, 0}); entry != uploads.entries.end() && std::get<0>(entry->first) < end;) {
        if (std::get<0>(entry->first) + std::get<1>(entry->first) <= begin) {
            ++entry;
            continue;
        }
        entry = uploads.Erase(entry, released);
        (host ? uploads.hostDropped : uploads.dropped).fetch_add(1, std::memory_order_relaxed);
    }
}

void dropEpochUploadsOver(std::span<const std::pair<std::uint64_t, std::uint64_t>> ranges) {
    auto& uploads = EpochUploadCache();
    if (uploads.live.load(std::memory_order_seq_cst) == 0) return;
    std::vector<std::shared_ptr<Buffer>> released;
    std::lock_guard lock(uploads.mutex);
    const auto hullBegin = ranges.front().first;
    const auto from = hullBegin > uploads.longest ? hullBegin - uploads.longest : 0;
    for (auto entry = uploads.entries.lower_bound({from, 0, 0}); entry != uploads.entries.end() && std::get<0>(entry->first) < ranges.back().second;) {
        const auto begin = std::get<0>(entry->first);
        const auto range = std::partition_point(ranges.begin(), ranges.end(), [&](const auto& reached) { return reached.second <= begin; });
        if (range == ranges.end() || range->first >= begin + std::get<1>(entry->first)) {
            ++entry;
            continue;
        }
        entry = uploads.Erase(entry, released);
        uploads.dropped.fetch_add(1, std::memory_order_relaxed);
    }
    if (!Recorder::VerifiesReachNotes()) return;
    for (const auto& [key, entry] : uploads.entries) {
        const auto begin = std::get<0>(key);
        const auto end = begin + std::get<1>(key);
        Require(std::none_of(ranges.begin(), ranges.end(), [&](const auto& range) { return begin < range.second && range.first < end; }), "APS5_SHARED_REACH_NOTES=verify: an epoch upload outlived a store range over it");
    }
}

bool epochUploadCurrent(const UploadCopies::Key& key, const UploadCopies::Pieces& pieces, bool sparse, Buffer& buffer) {
    const auto begin = std::get<0>(key);
    const auto bytes = buffer.Bytes();
    const auto equal = [&](std::uint64_t first, std::uint64_t last) { return GuestMemory::CompareMapped(first, std::span<const std::byte>(bytes).subspan(static_cast<std::size_t>(first - begin), static_cast<std::size_t>(last - first))) == GuestMemory::Compare::Equal; };
    if (!sparse) return equal(begin, begin + std::get<1>(key));
    return std::all_of(pieces.begin(), pieces.end(), [&](const auto& piece) { return equal(piece.first, piece.second); });
}

void noteEpochMismatch(const UploadCopies::Key& key) {
    const auto seen = EpochUploadCache().mismatched.fetch_add(1, std::memory_order_relaxed);
    if (seen < 32) std::fprintf(stderr, "[epoch-uploads] MISMATCH 0x%llx+0x%llx changed after it was copied in this epoch, with no driver store, GPU write or mapping change noted over it\n", static_cast<unsigned long long>(std::get<0>(key)), static_cast<unsigned long long>(std::get<1>(key)));
}

VkBufferUsageFlags uploadUsage(bool addressable) {
    return VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | (addressable ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0u);
}

void reportEpochUploads() {
    static AgcDriver::Mutex mutex;
    static auto last = std::chrono::steady_clock::now();
    static GuestBufferMemory::EpochUploadCounts reported;
    std::lock_guard lock(mutex);
    const auto now = std::chrono::steady_clock::now();
    if (now - last < std::chrono::seconds(10)) return;
    last = now;
    const auto counts = GuestBufferMemory::EpochUploadTotals();
    auto& uploads = EpochUploadCache();
    std::size_t entries = 0;
    std::size_t bytes = 0;
    {
        std::lock_guard held(uploads.mutex);
        entries = uploads.entries.size();
        bytes = uploads.bytes;
    }
    const auto over = [&](std::uint64_t GuestBufferMemory::EpochUploadCounts::*count) { return static_cast<unsigned long long>(counts.*count - reported.*count); };
    using Counts = GuestBufferMemory::EpochUploadCounts;
    AgcDriver::ProfilePrint_nid_no_patch("[epoch-uploads] (10 s): shared %llu copies of unwatched ranges (%.0f MiB), copied %llu (%.0f MiB); copied because: absent %llu, new epoch %llu, driver store %llu, remapped %llu, still copying %llu; dropped for a GPU write %llu, for a host write %llu, evicted %llu; %zu held (%.0f MiB); cumulative: verified %llu, changed by the CPU within an epoch %llu\n", over(&Counts::shared), static_cast<double>(counts.sharedBytes - reported.sharedBytes) / 1048576.0, over(&Counts::copied), static_cast<double>(counts.copiedBytes - reported.copiedBytes) / 1048576.0, over(&Counts::absent), over(&Counts::epochPassed), over(&Counts::stored), over(&Counts::remapped), over(&Counts::unpublished), over(&Counts::dropped), over(&Counts::hostDropped), over(&Counts::evicted), entries, static_cast<double>(bytes) / 1048576.0, static_cast<unsigned long long>(counts.verified), static_cast<unsigned long long>(counts.mismatched));
    if (const auto builds = over(&Counts::firstBuilds); builds != 0) AgcDriver::ProfilePrint_nid_no_patch("[epoch-uploads] before the import search (10 s): %llu builds took %llu copies, %llu refused, %.1f us per build\n", builds, over(&Counts::servedFirst), over(&Counts::refusedFirst), static_cast<double>(over(&Counts::firstUs)) / static_cast<double>(builds));
    AgcDriver::ProfilePrint_nid_no_patch("[import-failures] (cumulative) %s\n", describeImportFailures().c_str());
    reported = counts;
}

void observeSparseSpans(const UploadCopies::Pieces& pieces, UploadCopies::Spans& spans) {
    constexpr std::uint64_t blockBytes = 64 * 1024;
    spans.clear();
    for (const auto& [first, last] : pieces) {
        const auto generation = GuestMemory::CollectWritesUncached(first, last - first);
        if (generation || last - first <= blockBytes || !GuestMemory::WriteWatched()) {
            spans.push_back({first, last, generation});
            continue;
        }
        for (auto address = first; address < last;) {
            const auto bytes = std::min(blockBytes - address % blockBytes, last - address);
            const auto stamp = GuestMemory::CollectWritesUncached(address, bytes);
            if (address != first && (spans.back().generation == 0) == (stamp == 0)) {
                spans.back().last = address + bytes;
                spans.back().generation = std::min(spans.back().generation, stamp);
            } else {
                spans.push_back({address, address + bytes, stamp});
            }
            address += bytes;
        }
    }
}

std::shared_ptr<Buffer> refreshSparseUpload(const Context& context, const UploadCopies::Key& key, const UploadCopies::Pieces& pieces, UploadCopies::Spans& spans) {
    auto& copies = UploadCopyCache();
    std::shared_ptr<Buffer> buffer;
    bool exclusive = false;
    {
        std::lock_guard lock(copies.mutex);
        if (copies.device != context.device) return nullptr;
        const auto found = copies.entries.find(key);
        if (found == copies.entries.end() || !found->second.sparseSpans || found->second.pieces != pieces) return nullptr;
        spans = *found->second.sparseSpans;
        exclusive = (std::get<2>(key) & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) == 0 && found->second.buffer.use_count() == 1;
        buffer = found->second.buffer;
        if (exclusive) {
            copies.bytes -= std::get<1>(key);
            copies.recency.erase(found->second.recent);
            copies.entries.erase(found);
        }
    }

    const GuestMemory::ReadSiteScope site(GuestMemory::ReadSite::BufferUpload);
    const auto target = buffer->Bytes();
    const auto begin = std::get<0>(key);
    const bool copyUntracked = exclusive && std::none_of(spans.begin(), spans.end(), [](const auto& span) { return span.generation != 0; });
    if (!copyUntracked) {
        for (const auto& [first, last] : pieces) {
            GuestMemory::GuardRead(first, last - first);
            GuestMemory::FlushGpuWrites(first, last - first);
        }
    }
    std::size_t compared = 0, copied = 0, tracked = 0;
    for (auto& [first, last, generation] : spans) {
        const auto size = static_cast<std::size_t>(last - first);
        const auto previous = generation;
        if (copyUntracked) {
            generation = GuestMemory::CollectWritesUncached(first, size);
            GuestMemory::Read(first, target.subspan(first - begin, size));
            copied += size;
            continue;
        }
        generation = GuestMemory::CollectWritesUncached(first, size);
        if (previous && generation && GuestMemory::UnchangedSince(first, size, previous)) {
            tracked += size;
            continue;
        }
        constexpr std::size_t refreshBytes = 256 * 1024;
        for (auto address = first; address < last;) {
            const auto count = exclusive ? std::min<std::uint64_t>(refreshBytes, last - address) : last - address;
            const auto chunk = target.subspan(address - begin, count);
            compared += count;
            if (GuestMemory::CompareMapped(address, chunk) != GuestMemory::Compare::Equal) {
                if (!exclusive) return nullptr;
                GuestMemory::Read(address, chunk);
                copied += count;
            }
            address += count;
        }
    }
    static const bool trace = std::getenv("APS5_TRACE_BIGBUF") != nullptr;
    if (trace) std::fprintf(stderr, "[sparse-refresh] begin=%llx bytes=%zu exclusive=%d tracked=%zu compared=%zu copied=%zu\n", static_cast<unsigned long long>(std::get<0>(key)), std::get<1>(key), exclusive, tracked, compared, copied);
    return buffer;
}

void insertUploaded(const Context& context, std::uint64_t begin, const UploadCopies::Pieces& backed, std::size_t bytes, VkBufferUsageFlags usage, const std::shared_ptr<Buffer>& buffer, std::uint64_t generation, std::shared_ptr<const UploadCopies::Spans> sparseSpans = {}) {
    const auto budget = uploadCacheBudget();
    if (budget == 0 || (!generation && !sparseSpans) || bytes > budget) return;
    auto& copies = UploadCopyCache();
    const UploadCopies::Key key{begin, bytes, usage};
    std::lock_guard lock(copies.mutex);
    if (copies.device != context.device) resetUploadCache(copies, context.device);
    if (const auto found = copies.entries.find(key); found != copies.entries.end()) {
        copies.recency.erase(found->second.recent);
        copies.bytes -= std::get<1>(found->first);
        copies.entries.erase(found);
    }
    while (!copies.recency.empty() && (copies.bytes + bytes > budget || copies.entries.size() >= uploadCacheEntries)) {
        const auto oldest = copies.entries.find(copies.recency.front());
        copies.bytes -= std::get<1>(oldest->first);
        copies.entries.erase(oldest);
        copies.recency.pop_front();
    }
    copies.recency.push_back(key);
    copies.entries.emplace(key, UploadCopies::Entry{buffer, generation, backed, std::move(sparseSpans), std::prev(copies.recency.end())});
    copies.bytes += bytes;
}

void forgetUploaded(const Context& context, std::uint64_t begin, std::size_t bytes, VkBufferUsageFlags usage) {
    auto& copies = UploadCopyCache();
    std::lock_guard lock(copies.mutex);
    if (copies.device != context.device) return;
    const UploadCopies::Key key{begin, bytes, usage};
    if (const auto found = copies.entries.find(key); found != copies.entries.end()) {
        copies.recency.erase(found->second.recent);
        copies.bytes -= std::get<1>(found->first);
        copies.entries.erase(found);
    }
}

bool mirrorsEnabled() {
    static const bool disabled = std::getenv("APS5_NO_LEASE_MIRROR") != nullptr;
    return !disabled;
}

std::uint64_t heapMirrorBudget() {
    if (const auto test = testHeapMirrorBudget.load(std::memory_order_acquire); test != 0) return test;
    static const std::uint64_t bytes = [] {
        const char* value = std::getenv("APS5_HEAP_MIRROR_MIB");
        return (value ? std::strtoull(value, nullptr, 10) : 24576ull) << 20u;
    }();
    return bytes;
}

std::string heapMirrorError(std::uint64_t address, std::uint64_t bytes, std::uint64_t held, std::string_view reason) {
    constexpr std::string_view prefix = "AGC graphics: ";
    if (reason.starts_with(prefix)) reason.remove_prefix(prefix.size());
    char where[64];
    std::snprintf(where, sizeof(where), "heap mirror of 0x%llx+0x%llx: ", static_cast<unsigned long long>(address), static_cast<unsigned long long>(bytes));
    char holding[96];
    std::snprintf(holding, sizeof(holding), "; heap mirrors hold %llu MiB of %llu MiB (APS5_HEAP_MIRROR_MIB)", static_cast<unsigned long long>(held >> 20u), static_cast<unsigned long long>(heapMirrorBudget() >> 20u));
    return std::string(prefix) + where + std::string(reason) + holding;
}

void sweepMirrors(std::uint64_t neededBytes = 0, std::uint64_t protectAddress = 0);

void unlistMirror(ImageMirrors& state, ImageMirror& mirror) {
    if (!mirror.listed) return;
    state.heapBytes -= mirror.accounted;
    mirror.listed = false;
}

struct JoinedHeapRange {
    std::vector<std::weak_ptr<const GuestAllocations::Range>> members;
    std::shared_ptr<const GuestAllocations::Range> range;
};

struct JoinedHeapRanges {
    std::mutex mutex;
    std::map<std::uint64_t, JoinedHeapRange> entries;
};

JoinedHeapRanges& JoinedHeaps() {
    static JoinedHeapRanges ranges;
    return ranges;
}

bool releaseExpiredJoinedHeaps() {
    std::vector<std::shared_ptr<const GuestAllocations::Range>> released;
    {
        auto& joined = JoinedHeaps();
        std::lock_guard lock(joined.mutex);
        for (auto it = joined.entries.begin(); it != joined.entries.end();) {
            const auto& members = it->second.members;
            if (std::none_of(members.begin(), members.end(), [](const auto& member) { return member.expired(); })) {
                ++it;
                continue;
            }
            released.push_back(std::move(it->second.range));
            it = joined.entries.erase(it);
        }
    }
    return !released.empty();
}

std::uint64_t blockBytes(const GuestRuns& runs) {
    constexpr std::uint64_t block = ResidentBuffer::BlockBytes;
    std::uint64_t blocks = 0;
    std::uint64_t last = 0;
    bool any = false;
    for (const auto& [first, end] : runs) {
        if (first >= end) continue;
        auto index = first / block;
        if (any && index == last) ++index;
        if (index <= (end - 1) / block) blocks += (end - 1) / block - index + 1;
        last = (end - 1) / block;
        any = true;
    }
    return blocks * block;
}

void reserveHeapBytes(std::uint64_t address, std::uint64_t bytes, std::uint64_t need) {
    auto& state = Mirrors();
    for (int attempt = 0;; ++attempt) {
        {
            std::lock_guard lock(state.mutex);
            std::uint64_t held = state.heapBytes;
            if (const auto found = state.entries.find(address); found != state.entries.end() && found->second->heap && found->second->listed) held -= found->second->accounted;
            if (held + need <= heapMirrorBudget()) {
                state.heapBytes += need;
                return;
            }
            if (attempt != 0) throw std::runtime_error(heapMirrorError(address, bytes, held, "past the budget"));
        }
        sweepMirrors(need, address);
    }
}

void growResident(ImageMirror& mirror, const GuestRuns& runs) {
    if (mirror.resident == nullptr) return;
    const auto need = mirror.resident->UnboundBytes(runs);
    if (need == 0) return;
    auto& state = Mirrors();
    bool counted = false;
    for (int attempt = 0; !counted; ++attempt) {
        {
            std::lock_guard lock(state.mutex);
            if (!mirror.listed) break;
            if (state.heapBytes + need <= heapMirrorBudget()) {
                state.heapBytes += need;
                mirror.accounted += need;
                counted = true;
                break;
            }
            if (attempt != 0) throw std::runtime_error(heapMirrorError(mirror.base, mirror.reserved, state.heapBytes, "past the budget"));
        }
        sweepMirrors(need, mirror.base);
    }
    try {
        mirror.resident->Bind(runs);
    } catch (const std::runtime_error& error) {
        std::uint64_t held = 0;
        {
            std::lock_guard lock(state.mutex);
            if (counted && mirror.listed) {
                state.heapBytes -= need;
                mirror.accounted -= need;
            }
            held = state.heapBytes;
        }
        throw std::runtime_error(heapMirrorError(mirror.base, mirror.reserved, held, error.what()));
    }
}

std::uint64_t mirrorStart(const ImageMirror& mirror) {
    return mirror.resident != nullptr ? mirror.resident->Origin() : mirror.base;
}

VkBuffer mirrorHandle(const ImageMirror& mirror) {
    return mirror.resident != nullptr ? mirror.resident->Handle() : mirror.buffer->Handle();
}

VkDeviceAddress mirrorAddress(const ImageMirror& mirror) {
    return mirror.resident != nullptr ? mirror.resident->DeviceAddress() : mirror.buffer->DeviceAddress();
}

bool sameRange(const std::weak_ptr<const GuestAllocations::Range>& mirrored, const std::shared_ptr<const GuestAllocations::Range>& range) {
    return !mirrored.owner_before(range) && !range.owner_before(mirrored);
}

// One 64 KiB (or shorter, at a range's ends) block of a writable mirror to compare with guest memory.
struct RefreshBlock {
    ImageMirror* mirror;
    std::uint64_t address;
    std::size_t length;
    std::uint64_t generation = 0;
    std::uint8_t fill = 0;
    mutable bool unchanged = false;
};

constexpr std::uint8_t SparseCopy = 1;
constexpr std::uint8_t SparseZero = 2;

// Compares a block's guest bytes with the mirror's shadow and copies a changed block into the device
bool compareBlock(const RefreshBlock& block) {
    const auto offset = static_cast<std::size_t>(block.address - block.mirror->base);
    const auto* guest = reinterpret_cast<const std::byte*>(block.address);
    if (block.mirror->resident != nullptr) {
        auto* target = block.mirror->resident->Block(block.address);
        if (block.fill == SparseZero) {
            if (target != nullptr) std::memset(target, 0, block.length);
            return true;
        }
        const auto index = static_cast<std::size_t>(block.address / 65536 - block.mirror->base / 65536);
        if (target != nullptr && block.fill == 0 && block.generation != 0 && std::memcmp(target, guest, block.length) == 0) {
            block.mirror->generations[index] = block.generation;
            block.unchanged = true;
            return false;
        }
        if (target != nullptr) std::memcpy(target, guest, block.length);
        if (block.fill == 0) block.mirror->generations[index] = block.generation;
        return target != nullptr;
    }
    if (block.fill != 0) {
        auto* target = block.mirror->buffer->Bytes().data() + offset;
        if (block.fill == SparseZero) std::memset(target, 0, block.length);
        else std::memcpy(target, guest, block.length);
        return true;
    }
    if (block.mirror->heap) {
        const auto index = static_cast<std::size_t>(block.address / 65536 - block.mirror->base / 65536);
        auto* target = block.mirror->buffer->Bytes().data() + offset;
        const bool same = block.generation != 0 && std::memcmp(target, guest, block.length) == 0;
        if (!same) std::memcpy(target, guest, block.length);
        block.mirror->generations[index] = block.generation;
        return !same;
    }
    if (std::memcmp(block.mirror->shadow.data() + offset, guest, block.length) == 0) return false;
    std::memcpy(block.mirror->buffer->Bytes().data() + offset, guest, block.length);
    std::memcpy(block.mirror->shadow.data() + offset, guest, block.length);
    return true;
}

class RefreshPool {
public:
    static RefreshPool& Get() {
        if (instance == nullptr) instance = new RefreshPool;
        return *instance;
    }

    static void Shutdown() {
        delete std::exchange(instance, nullptr);
    }

    // Compares `blocks` and returns how many were copied.
    std::uint64_t Run(std::span<const RefreshBlock> blocks) {
        // Small jobs are not worth waking the helpers (a sub-range refresh at Upload is a few blocks).
        if (helpers == 0 || blocks.size() < 8) {
            std::uint64_t copied = 0;
            for (const auto& block : blocks) copied += compareBlock(block) ? 1 : 0;
            return copied;
        }
        // Every caller holds the device lock today; the pool serializes its jobs regardless.
        std::lock_guard running(runMutex);
        {
            std::lock_guard lock(mutex);
            job = blocks;
            next.store(0, std::memory_order_relaxed);
            copiedBlocks.store(0, std::memory_order_relaxed);
            finished = 0;
            ++serial;
        }
        wake.notify_all();
        work(blocks);
        std::unique_lock lock(mutex);
        done.wait(lock, [&] { return finished == helpers; });
        job = {};
        return copiedBlocks.load(std::memory_order_relaxed);
    }

private:
    RefreshPool() {
        static const bool disabled = std::getenv("APS5_NO_PARALLEL_MIRROR_REFRESH") != nullptr;
        const char* text = std::getenv("APS5_MIRROR_REFRESH_THREADS");
        const auto requested = text != nullptr ? std::atoi(text) : 3;
        const auto wanted = disabled ? 0u : static_cast<unsigned>(std::clamp(requested, 0, 16));
        for (unsigned i = 0; i < wanted; ++i) {
            threads.push_back(Libc::StartHostJThread([this](std::stop_token token) {
                CpuTopology::PinHelperThread("mirror refresh");
                helper(token);
            }));
            ++helpers;
        }
    }

    // Takes blocks until none is left.
    void work(std::span<const RefreshBlock> blocks) {
        std::uint64_t copied = 0;
        for (auto index = next.fetch_add(1, std::memory_order_relaxed); index < blocks.size(); index = next.fetch_add(1, std::memory_order_relaxed)) copied += compareBlock(blocks[index]) ? 1 : 0;
        copiedBlocks.fetch_add(copied, std::memory_order_relaxed);
    }

    void helper(std::stop_token token) {
        std::uint64_t seen = 0;
        for (;;) {
            std::span<const RefreshBlock> blocks;
            {
                std::unique_lock lock(mutex);
                if (!wake.wait(lock, token, [&] { return serial != seen; })) return;
                seen = serial;
                blocks = job;
            }
            work(blocks);
            {
                std::lock_guard lock(mutex);
                ++finished;
            }
            done.notify_all();
        }
    }

    inline static RefreshPool* instance = nullptr;
    unsigned helpers = 0;
    AgcDriver::Mutex runMutex;
    std::mutex mutex;
    std::condition_variable_any wake;
    std::condition_variable done;
    std::span<const RefreshBlock> job;
    std::uint64_t serial = 0;
    unsigned finished = 0;
    std::atomic<std::size_t> next{0};
    std::atomic<std::uint64_t> copiedBlocks{0};
    std::vector<std::jthread> threads;
};

// The device-lock work before [address, address + bytes) of a writable mirror can be compared with
// guest memory: recorded GPU work that writes the range (a descriptor dispatch bound to a sub-range)
// completes first, so its results reach the guest and the shadow before the compare and no batch
// writes a block being replaced; GPU reads of the mirror by earlier recorded work (an address-based
// dispatch whose lease is released at completion) see the newer bytes, as they would on hardware.
void syncRange(std::uint64_t address, std::uint64_t bytes) {
    // Named for the [hooksync] attribution: the flush goes through the hook, which waits when
    // recorded work notes a write inside the range (a descriptor written inside a writable exe
    // range; the lease itself maps the range read-only). The access is the whole range.
    const GuestMemory::ReadSiteScope site(GuestMemory::ReadSite::MirrorRefresh);
    GuestMemory::FlushGpuWrites(address, static_cast<std::size_t>(bytes));
    auto& state = Mirrors();
    if (auto* recorder = Recorder::Active(); recorder != nullptr && recorder->PendingWriteOverlaps(address, static_cast<std::size_t>(bytes))) {
        Recorder::CountSync(4);
        ++state.syncs;
        recorder->Sync();
    }
    ++state.refreshes;
}

void prepareRange(std::uint64_t address, std::uint64_t bytes) {
    Require(GuestMemory::Accessible(reinterpret_cast<const void*>(address), static_cast<std::size_t>(bytes)), "image mirror range became inaccessible");
    syncRange(address, bytes);
}

void syncHeapRange(std::uint64_t address, std::uint64_t bytes, std::span<ImageMirror* const> mirrors) {
    const bool resident = !mirrors.empty() && std::all_of(mirrors.begin(), mirrors.end(), [](const ImageMirror* mirror) { return mirror->resident != nullptr; });
    if (publishing == nullptr || !resident || !StorageTexture::MirrorPublishEnabled()) {
        if (publishing != nullptr && !resident && StorageTexture::MirrorPublishEnabled() && StorageTexture::AnyPendingOverlaps(std::array<std::pair<std::uint64_t, std::uint64_t>, 1>{{{address, address + bytes}}})) StorageTexture::NoteMirrorPublishFallback(StorageTexture::MirrorFallback::Copied, bytes);
        syncRange(address, bytes);
        return;
    }
    std::vector<std::shared_ptr<StorageTexture>> deferred;
    const auto since = GuestMemory::TrackerGeneration();
    {
        const StorageTexture::MirrorPublishScope scope(deferred, address, static_cast<std::size_t>(bytes));
        syncRange(address, bytes);
    }
    for (auto& image : deferred) {
        const auto imageBegin = image->Descriptor().baseAddress;
        const auto imageEnd = imageBegin + image->GuestBytes();
        for (auto* mirror : mirrors) {
            if (imageBegin < mirror->base + mirror->bytes && mirror->base < imageEnd) publishing->push_back({image, mirror->base, mirror->serial, since});
        }
    }
}

void prepareHeapRange(std::uint64_t address, std::uint64_t bytes, std::span<ImageMirror* const> mirrors) {
    Require(GuestMemory::Accessible(reinterpret_cast<const void*>(address), static_cast<std::size_t>(bytes)), "image mirror range became inaccessible");
    syncHeapRange(address, bytes, mirrors);
}

bool prepareRefresh(ImageMirror& mirror, std::uint64_t address, std::uint64_t bytes) {
    if ((!mirror.writable && !mirror.heap) || bytes == 0) return false;
    prepareRange(address, bytes);
    return true;
}

void appendBlocks(std::vector<RefreshBlock>& blocks, ImageMirror& mirror, std::uint64_t address, std::uint64_t bytes) {
    constexpr std::uint64_t block = 65536;
    const auto end = address + bytes;
    for (auto at = address; at < end;) {
        const auto next = std::min(end, (at / block + 1) * block);
        blocks.push_back({&mirror, at, static_cast<std::size_t>(next - at)});
        at = next;
    }
}

// Compares the gathered blocks (of one or many mirrors) and counts them.
void bindHeapBlocks(std::span<const RefreshBlock> blocks) {
    std::vector<std::pair<ImageMirror*, GuestRuns>> wanted;
    for (const auto& block : blocks) {
        if (block.mirror->resident == nullptr || block.fill == SparseZero) continue;
        if (block.mirror->resident->Block(block.address) == nullptr && GuestBytesZero(block.address, block.address + block.length)) continue;
        if (wanted.empty() || wanted.back().first != block.mirror) {
            const auto found = std::find_if(wanted.begin(), wanted.end(), [&](const auto& entry) { return entry.first == block.mirror; });
            if (found == wanted.end()) wanted.emplace_back(block.mirror, GuestRuns{});
            else std::rotate(found, std::next(found), wanted.end());
        }
        auto& runs = wanted.back().second;
        if (!runs.empty() && runs.back().second == block.address) runs.back().second = block.address + block.length;
        else runs.emplace_back(block.address, block.address + block.length);
    }
    for (auto& [mirror, runs] : wanted) {
        std::sort(runs.begin(), runs.end());
        growResident(*mirror, runs);
    }
}

void compareBlocks(std::span<const RefreshBlock> blocks) {
    if (blocks.empty()) return;
    bindHeapBlocks(blocks);
    const auto copied = RefreshPool::Get().Run(blocks);
    for (const auto& block : blocks) {
        if (!block.unchanged && block.mirror->resident != nullptr && block.mirror->resident->Block(block.address) != nullptr) block.mirror->resident->MarkChanged(block.address, block.address + block.length);
    }
    auto& state = Mirrors();
    state.blocksCompared += blocks.size();
    state.blocksCopied += copied;
}

// Brings [address, address + bytes) of a writable mirror up to date with guest memory.
void refreshMirror(ImageMirror& mirror, std::uint64_t address, std::uint64_t bytes) {
    if (!prepareRefresh(mirror, address, bytes)) return;
    std::vector<RefreshBlock> blocks;
    appendBlocks(blocks, mirror, address, bytes);
    compareBlocks(blocks);
}

void appendChangedBlocks(std::span<ImageMirror* const> mirrors, std::uint64_t generation, std::vector<RefreshBlock>& blocks) {
    constexpr std::uint64_t block = 65536;
    thread_local std::vector<std::uint8_t>* changedSlot = nullptr;
    auto& changed = ShaderRecompiler::ThreadOwned(changedSlot);
    Mirrors().heapChecks += mirrors.size();
    for (auto* const pointer : mirrors) {
        auto& mirror = *pointer;
        changed.assign(mirror.generations.size(), 0);
        GuestMemory::ChangedBlocks(mirror.base, static_cast<std::size_t>(mirror.bytes), mirror.generations, changed);
        const auto aligned = mirror.base / block * block;
        const auto end = mirror.base + mirror.bytes;
        bool refilled = false;
        for (std::size_t at = 0; at < changed.size(); ++at) {
            if (changed[at] == 0) continue;
            const auto from = std::max(mirror.base, aligned + at * block);
            blocks.push_back({&mirror, from, static_cast<std::size_t>(std::min(end, aligned + (at + 1) * block) - from), generation});
            refilled = true;
        }
        if (refilled) {
            ++Mirrors().heapRefills;
            mirror.refills.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

void markUnwatched(ImageMirror& mirror) {
    ++Mirrors().heapUnwatched;
    std::fill(mirror.generations.begin(), mirror.generations.end(), 0);
}

void appendHeapRun(std::span<ImageMirror* const> mirrors, std::uint64_t generation, std::vector<RefreshBlock>& blocks) {
    if (generation != 0) {
        appendChangedBlocks(mirrors, generation, blocks);
        return;
    }
    for (std::size_t index = 0; index < mirrors.size(); ++index) {
        auto& mirror = *mirrors[index];
        const auto own = GuestMemory::CollectWrites(mirror.base, static_cast<std::size_t>(mirror.bytes));
        if (own == 0) markUnwatched(mirror);
        appendChangedBlocks(mirrors.subspan(index, 1), own, blocks);
    }
}

void refreshHeapMirrors(std::vector<ImageMirror*>& mirrors, std::vector<RefreshBlock>& blocks) {
    std::sort(mirrors.begin(), mirrors.end(), [](const ImageMirror* left, const ImageMirror* right) { return left->base < right->base; });
    for (std::size_t first = 0; first < mirrors.size();) {
        auto last = first + 1;
        while (last < mirrors.size() && mirrors[last]->base == mirrors[last - 1]->base + mirrors[last - 1]->bytes) ++last;
        const auto begin = mirrors[first]->base;
        const auto bytes = mirrors[last - 1]->base + mirrors[last - 1]->bytes - begin;
        prepareHeapRange(begin, bytes, std::span<ImageMirror* const>(mirrors).subspan(first, last - first));
        const auto generation = GuestMemory::CollectWrites(begin, static_cast<std::size_t>(bytes));
        appendHeapRun(std::span<ImageMirror* const>(mirrors).subspan(first, last - first), generation, blocks);
        first = last;
    }
}

bool sparseMirrorsEnabled() {
    static const bool disabled = std::getenv("APS5_NO_SPARSE_HEAP_MIRROR") != nullptr;
    return !disabled;
}

constexpr std::uint32_t MaxSparseRunJoins = 64;

using Pieces = std::vector<std::pair<std::uint64_t, std::uint64_t>>;

std::uint64_t sparseExtent(std::uint64_t base, std::uint64_t reserved, const Pieces& pieces) {
    constexpr std::uint64_t granule = std::uint64_t{1} << 20u;
    const auto used = pieces.empty() ? 0 : pieces.back().second - base;
    const auto wanted = used + used / 8;
    return std::min(reserved, std::max<std::uint64_t>(granule, (wanted + granule - 1) / granule * granule));
}

std::uint64_t collectPieces(const Pieces& pieces) {
    std::uint64_t generation = 0;
    for (const auto& [first, last] : pieces) {
        generation = GuestMemory::CollectWrites(first, static_cast<std::size_t>(last - first));
        if (generation == 0) return 0;
    }
    return generation != 0 ? generation : GuestMemory::TrackerGeneration();
}

bool covers(const Pieces& pieces, std::uint64_t address) {
    return std::any_of(pieces.begin(), pieces.end(), [&](const auto& piece) { return piece.first <= address && address < piece.second; });
}

void forgetCommitChanges(ImageMirror& mirror, const Pieces& pieces) {
    if (pieces == mirror.committed) return;
    std::vector<std::uint64_t> edges;
    for (const auto* list : std::array<const Pieces*, 2>{&pieces, &mirror.committed}) {
        for (const auto& [first, last] : *list) {
            edges.push_back(first);
            edges.push_back(last);
        }
    }
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    constexpr std::uint64_t block = 65536;
    const auto end = mirror.base + mirror.bytes;
    for (std::size_t at = 0; at + 1 < edges.size(); ++at) {
        const auto from = std::max(edges[at], mirror.base);
        const auto to = std::min(edges[at + 1], end);
        if (from >= to || covers(pieces, from) == covers(mirror.committed, from)) continue;
        for (auto index = from / block - mirror.base / block; index <= (to - 1) / block - mirror.base / block; ++index) mirror.generations[static_cast<std::size_t>(index)] = 0;
    }
}

void appendSparseBlocks(ImageMirror& mirror, Pieces pieces, std::uint64_t generation, std::vector<RefreshBlock>& blocks) {
    constexpr std::uint64_t block = 65536;
    thread_local std::vector<std::uint8_t>* changedSlot = nullptr;
    auto& changed = ShaderRecompiler::ThreadOwned(changedSlot);
    forgetCommitChanges(mirror, pieces);
    ++Mirrors().heapChecks;
    changed.assign(mirror.generations.size(), 0);
    GuestMemory::ChangedBlocks(mirror.base, static_cast<std::size_t>(mirror.bytes), mirror.generations, changed);
    const auto aligned = mirror.base / block * block;
    const auto end = mirror.base + mirror.bytes;
    bool refilled = false;
    std::size_t piece = 0;
    for (std::size_t at = 0; at < changed.size(); ++at) {
        if (changed[at] == 0) continue;
        refilled = true;
        mirror.generations[at] = generation;
        const auto from = std::max(mirror.base, aligned + at * block);
        const auto to = std::min(end, aligned + (at + 1) * block);
        auto cursor = from;
        while (piece < pieces.size() && pieces[piece].second <= from) ++piece;
        for (auto next = piece; next < pieces.size() && pieces[next].first < to; ++next) {
            const auto first = std::max(pieces[next].first, from);
            const auto last = std::min(pieces[next].second, to);
            if (cursor < first) blocks.push_back({&mirror, cursor, static_cast<std::size_t>(first - cursor), 0, SparseZero});
            blocks.push_back({&mirror, first, static_cast<std::size_t>(last - first), 0, SparseCopy});
            cursor = last;
        }
        if (cursor < to) blocks.push_back({&mirror, cursor, static_cast<std::size_t>(to - cursor), 0, SparseZero});
    }
    if (refilled) ++Mirrors().heapRefills;
    mirror.committed = std::move(pieces);
}

Pieces clipPieces(const Pieces& pieces, std::uint64_t begin, std::uint64_t end) {
    Pieces result;
    for (const auto& [first, last] : pieces) {
        if (std::max(first, begin) < std::min(last, end)) result.emplace_back(std::max(first, begin), std::min(last, end));
    }
    return result;
}

bool refreshSparseMirror(ImageMirror& mirror, std::vector<RefreshBlock>& blocks) {
    auto pieces = GuestMemory::DescribeCommitted(mirror.base, static_cast<std::size_t>(mirror.reserved)).ranges;
    if (!pieces.empty() && pieces.back().second > mirror.base + mirror.bytes) return false;
    ImageMirror* const heap[1]{&mirror};
    syncHeapRange(mirror.base, mirror.bytes, heap);
    const auto generation = collectPieces(pieces);
    if (generation == 0) markUnwatched(mirror);
    appendSparseBlocks(mirror, std::move(pieces), generation, blocks);
    return true;
}

void planSpaceMirrors(GuestBufferMemory::AddressSpace& space) {
    space.base.VisitMarked([&](std::size_t index, const auto& region) {
        space.mirrored = true;
        space.mirrors.push_back(region.mirror.get());
        if (!region.mirror->heap) {
            if (region.mirror->writable) space.writableMirrors.push_back(index);
            return;
        }
        auto* mirror = region.mirror.get();
        if (mirror->sparse) {
            space.sparseMirrors.push_back(mirror);
            return;
        }
        if (space.heapRuns.empty() || mirror->base != space.heapMirrors.back()->base + space.heapMirrors.back()->bytes) space.heapRuns.push_back({mirror->base, 0, space.heapMirrors.size(), 0});
        space.heapMirrors.push_back(mirror);
        auto& run = space.heapRuns.back();
        run.bytes = mirror->base + mirror->bytes - run.begin;
        run.last = space.heapMirrors.size();
    });
    space.verified = std::make_unique<std::atomic<std::uint64_t>[]>(space.heapRuns.size());
}

std::vector<std::pair<std::size_t, std::uint64_t>> refreshHeapRuns(const GuestBufferMemory::AddressSpace& space, std::vector<RefreshBlock>& blocks) {
    std::vector<std::pair<std::size_t, std::uint64_t>> checked;
    checked.reserve(space.heapRuns.size());
    for (std::size_t index = 0; index < space.heapRuns.size(); ++index) {
        const auto& run = space.heapRuns[index];
        prepareHeapRange(run.begin, run.bytes, std::span<ImageMirror* const>(space.heapMirrors).subspan(run.first, run.last - run.first));
        const auto generation = GuestMemory::CollectWrites(run.begin, static_cast<std::size_t>(run.bytes));
        const auto since = space.verified[index].load(std::memory_order_relaxed);
        if (since == 0 || !GuestMemory::UnchangedSince(run.begin, static_cast<std::size_t>(run.bytes), since)) appendHeapRun(std::span<ImageMirror* const>(space.heapMirrors).subspan(run.first, run.last - run.first), generation, blocks);
        checked.emplace_back(index, generation);
    }
    return checked;
}

bool heapMirrorWatched(ImageMirror& mirror) {
    const auto serial = GuestMemory::UnwatchSerial();
    if (mirror.watchedSerial.load(std::memory_order_relaxed) == serial) return true;
    if (!GuestMemory::Watched(mirror.base, static_cast<std::size_t>(mirror.bytes))) return false;
    mirror.watchedSerial.store(serial, std::memory_order_relaxed);
    return true;
}

bool importsNow(const Context& context, HostImports& state, const GuestAllocations::Lease& lease, std::uint64_t address) {
    if (context.hostImportAlignment == 0) return false;
    if (importsStale(context, state)) return true;
    const MirrorsYield yield(state, state.useCounter + 1);
    const auto local = lease.empty() ? accessLease(&state, address, address + 1) : GuestAllocations::Lease{};
    return importAllocation(context, state, address, lease.empty() ? local : lease, ImportRequester::Build, 0, true) != nullptr;
}

const char* heapCopyReason(bool overBudget, bool watched) {
    if (overBudget) return watched ? "import over the host import budget, heap mirror refused" : "import over the host import budget, heap not fully write-watched";
    return watched ? "heap mirror refused" : "heap not fully write-watched";
}

// The mirror for a leased image range: the existing one, or a new one when none exists or the
// registered Range object changed (a protection change). Null when the range cannot be mirrored. An
// existing writable mirror's blocks are appended to `blocks` for the caller's one compare of every
std::shared_ptr<ImageMirror> acquireMirror(const Context& context, const std::shared_ptr<const GuestAllocations::Range>& range, std::vector<RefreshBlock>& blocks, bool heap, std::uint64_t begin = 0, std::uint64_t bytes = 0, bool joinedHeap = false) {
    auto selected = *range;
    if (bytes != 0) {
        Require(begin >= range->address && bytes <= range->bytes && begin - range->address <= range->bytes - bytes, "heap mirror selection exceeds its registered range");
        selected.address = begin;
        selected.bytes = static_cast<std::size_t>(bytes);
    }
    auto& state = Mirrors();
    std::shared_ptr<ImageMirror> mirror;
    {
        std::lock_guard lock(state.mutex);
        if (state.device != context.device) {
            for (auto& [base, entry] : state.entries) entry->listed = false;
            state.entries.clear();
            state.failed.clear();
            state.heapBytes = 0;
            state.device = context.device;
            ++state.version;
        }
        if (state.failed.contains(selected.address)) return nullptr;
        const auto found = state.entries.find(selected.address);
        if (found != state.entries.end() && sameRange(found->second->range, range) && found->second->reserved == selected.bytes && found->second->writable == range->HostWritable() && found->second->heap == heap && found->second->joinedHeap == joinedHeap) mirror = found->second;
    }
    if (mirror != nullptr) {
        if (!mirror->sparse) {
            if (!heap && prepareRefresh(*mirror, selected.address, selected.bytes)) appendBlocks(blocks, *mirror, selected.address, selected.bytes);
            return mirror;
        }
        if (refreshSparseMirror(*mirror, blocks)) return mirror;
    }
    Pieces pieces;
    if (!GuestMemory::Accessible(reinterpret_cast<const void*>(selected.address), selected.bytes, range->HostWritable() && !heap)) {
        if (!heap || !sparseMirrorsEnabled()) return nullptr;
        pieces = GuestMemory::DescribeCommitted(selected.address, selected.bytes).ranges;
        if (pieces.empty()) return nullptr;
    }
    const bool sparse = !pieces.empty();
    mirror = std::make_shared<ImageMirror>();
    mirror->base = selected.address;
    mirror->bytes = sparse ? sparseExtent(selected.address, selected.bytes, pieces) : selected.bytes;
    mirror->reserved = selected.bytes;
    mirror->sparse = sparse;
    mirror->writable = range->HostWritable();
    mirror->heap = heap;
    mirror->joinedHeap = joinedHeap;
    mirror->range = range;
    GuestRuns backed;
    if (heap) {
        std::uint64_t generation = 0;
        const auto serial = GuestMemory::UnwatchSerial();
        if (sparse) {
            syncRange(mirror->base, mirror->bytes);
            if (GuestMemory::Watched(mirror->base, static_cast<std::size_t>(mirror->bytes))) generation = collectPieces(pieces);
        } else {
            prepareRefresh(*mirror, selected.address, selected.bytes);
            generation = GuestMemory::CollectWrites(selected.address, selected.bytes);
        }
        constexpr std::uint64_t block = 65536;
        mirror->generations.assign(static_cast<std::size_t>(((mirror->base + mirror->bytes + block - 1) / block) - mirror->base / block), generation);
        if (generation == 0) {
            std::shared_ptr<ImageMirror> stale;
            std::lock_guard lock(state.mutex);
            ++state.heapUnwatched;
            if (const auto found = state.entries.find(selected.address); found != state.entries.end() && found->second->heap) {
                unlistMirror(state, *found->second);
                stale = std::move(found->second);
                state.entries.erase(found);
                ++state.version;
            }
            return nullptr;
        }
        mirror->watchedSerial.store(serial, std::memory_order_relaxed);
        if (context.sparseBinding && context.sparseResidencyBuffer && context.sparseResidencyAliased) backed = GuestNonzeroBlocks(sparse ? clipPieces(pieces, mirror->base, mirror->base + mirror->bytes) : GuestRuns{{mirror->base, mirror->base + mirror->bytes}});
        auto need = blockBytes(backed);
        reserveHeapBytes(selected.address, selected.bytes, need);
        try {
            mirror->resident = ResidentBuffer::Create(context, mirror->base, mirror->bytes, backed);
        } catch (const std::runtime_error& error) {
            std::uint64_t held = 0;
            {
                std::lock_guard lock(state.mutex);
                state.heapBytes -= need;
                held = state.heapBytes;
            }
            throw std::runtime_error(heapMirrorError(selected.address, selected.bytes, held, error.what()));
        }
        if (mirror->resident == nullptr) {
            {
                std::lock_guard lock(state.mutex);
                state.heapBytes -= need;
            }
            need = mirror->bytes;
            reserveHeapBytes(selected.address, selected.bytes, need);
        }
        mirror->accounted = need;
    }
    if (mirror->resident != nullptr) {
        {
            const GuestMemory::ReadSiteScope site(GuestMemory::ReadSite::MirrorRefresh);
            for (const auto& [first, last] : backed) {
                for (auto at = first; at < last;) {
                    const auto next = std::min(last, (at / ResidentBuffer::BlockBytes + 1) * ResidentBuffer::BlockBytes);
                    GuestMemory::Read(at, std::span<std::byte>(mirror->resident->Block(at), static_cast<std::size_t>(next - at)));
                    at = next;
                }
                mirror->resident->MarkChanged(first / ResidentBuffer::BlockBytes * ResidentBuffer::BlockBytes, (last + ResidentBuffer::BlockBytes - 1) / ResidentBuffer::BlockBytes * ResidentBuffer::BlockBytes);
            }
        }
        mirror->committed = std::move(pieces);
        std::lock_guard lock(state.mutex);
        ++state.rebuilds;
        mirror->serial = (1ull << 63u) | ++state.serials;
        if (const auto found = state.entries.find(selected.address); found != state.entries.end() && found->second->heap) unlistMirror(state, *found->second);
        mirror->listed = true;
        state.entries[selected.address] = mirror;
        ++state.version;
        return mirror;
    }
    try {
        mirror->buffer = std::make_shared<Buffer>(context, static_cast<std::size_t>(mirror->bytes), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | (heap ? VK_BUFFER_USAGE_TRANSFER_SRC_BIT : VkBufferUsageFlags{0}));
    } catch (const std::runtime_error& error) {
        if (heap) {
            std::uint64_t held = 0;
            {
                std::lock_guard lock(state.mutex);
                state.heapBytes -= mirror->accounted;
                held = state.heapBytes;
            }
            throw std::runtime_error(heapMirrorError(selected.address, selected.bytes, held, error.what()));
        }
        std::fprintf(stderr, "[gpu] image mirror of 0x%llx+0x%llx failed: %s; falling back to copies\n", static_cast<unsigned long long>(selected.address), static_cast<unsigned long long>(selected.bytes), error.what());
        std::lock_guard lock(state.mutex);
        state.failed.insert(selected.address);
        return nullptr;
    }
    // Read stores GPU results pending in the range first (write-backs of earlier copies of it);
    // named for the [hooksync] attribution like the refresh's flush.
    {
        const GuestMemory::ReadSiteScope site(GuestMemory::ReadSite::MirrorRefresh);
        const auto target = mirror->buffer->Bytes().first(static_cast<std::size_t>(mirror->bytes));
        if (!sparse) GuestMemory::Read(selected.address, target);
        std::size_t cursor = 0;
        for (const auto& [first, last] : pieces) {
            const auto at = static_cast<std::size_t>(first - mirror->base);
            std::memset(target.data() + cursor, 0, at - cursor);
            GuestMemory::Read(first, target.subspan(at, static_cast<std::size_t>(last - first)));
            cursor = static_cast<std::size_t>(last - mirror->base);
        }
        if (sparse) std::memset(target.data() + cursor, 0, target.size() - cursor);
        mirror->committed = std::move(pieces);
    }
    if (range->HostWritable() && !heap) mirror->shadow.assign(mirror->buffer->Bytes().begin(), mirror->buffer->Bytes().end());
    std::lock_guard lock(state.mutex);
    ++state.rebuilds;
    mirror->serial = (1ull << 63u) | ++state.serials;
    // A replaced mirror lives on in the regions of recorded work that bound it.
    if (const auto found = state.entries.find(selected.address); found != state.entries.end() && found->second->heap) unlistMirror(state, *found->second);
    mirror->listed = heap;
    state.entries[selected.address] = mirror;
    ++state.version;
    return mirror;
}

std::shared_ptr<ImageMirror> findMirror(const Context& context, std::uint64_t begin, std::uint64_t end) {
    auto& state = Mirrors();
    std::lock_guard lock(state.mutex);
    if (state.device != context.device || state.entries.empty()) return nullptr;
    auto found = state.entries.upper_bound(begin);
    if (found == state.entries.begin()) return nullptr;
    --found;
    const auto& mirror = found->second;
    if (mirror->heap || begin < mirror->base || end > mirror->base + mirror->bytes || mirror->range.expired()) return nullptr;
    return mirror;
}

std::shared_ptr<const GuestAllocations::Range> fixedImageRange(std::uint64_t begin, std::uint64_t end) {
    if (IncrementalAddressSpace()) {
        auto range = GuestAllocations::GuestAllocationsReadableContaining_nid_postfix(begin, end);
        return range != nullptr && range->readable && !range->HostWritable() && !range->releasable ? range : nullptr;
    }
    const auto lease = GuestAllocations::GuestAllocationsAcquire_nid_postfix();
    auto found = std::upper_bound(lease.begin(), lease.end(), begin, [](std::uint64_t address, const auto& range) { return address < range->address; });
    if (found == lease.begin()) return nullptr;
    const auto& range = *--found;
    if (!range->readable || range->HostWritable() || range->releasable || end > range->address + range->bytes) return nullptr;
    return range;
}

void sweepMirrors(std::uint64_t neededBytes, std::uint64_t protectAddress) {
    ReferenceStorage::Shared().ReleaseIdle();
    const bool released = releaseExpiredJoinedHeaps();
    auto space = Spaces().current.load();
    auto& state = Mirrors();
    std::vector<std::shared_ptr<ImageMirror>> dropped;
    std::lock_guard lock(state.mutex);
    if (released) ++state.version;
    if (neededBytes == 0 && space != nullptr && state.pinnedSpace == space->serial && state.pinnedVersion == state.version) return;
    if (neededBytes != 0 && state.heapBytes + neededBytes > heapMirrorBudget()) {
        if (auto cached = Spaces().current.exchange(nullptr); cached != nullptr) {
            space.reset();
            cached.reset();
        }
        Spaces().remnant.exchange(nullptr).reset();
    }
    ++state.sweeps;
    bool pinned = space != nullptr;
    std::size_t leased = 0;
    for (auto it = state.entries.begin(); it != state.entries.end();) {
        if (!it->second->range.expired()) {
            if (pinned && space->incremental) {
                const auto found = firstLeased(space->leased, it->first);
                pinned = found != space->leased.end() && (*found)->address == it->first && sameRange(it->second->range, *found);
            } else if (pinned) {
                while (leased < space->lease.size() && space->lease[leased]->address < it->first) ++leased;
                pinned = leased < space->lease.size() && sameRange(it->second->range, space->lease[leased]);
            }
            ++it;
            continue;
        }
        if (it->second->heap) unlistMirror(state, *it->second);
        dropped.push_back(std::move(it->second));
        it = state.entries.erase(it);
        ++state.version;
    }
    if (neededBytes != 0 && state.heapBytes + neededBytes > heapMirrorBudget()) {
        std::unordered_set<const ImageMirror*> queued;
        if (buildingBlocks != nullptr) {
            for (const auto& block : *buildingBlocks) queued.insert(block.mirror);
        }
        while (state.heapBytes + neededBytes > heapMirrorBudget()) {
            auto victim = state.entries.end();
            for (auto it = state.entries.begin(); it != state.entries.end(); ++it) {
                if (!it->second->heap || it->first == protectAddress || queued.count(it->second.get()) != 0) continue;
                const bool buildingHolds = buildingBufferMemory != nullptr && buildingBufferMemory->HoldsMirror(it->second);
                const auto allowedCount = (buildingHolds && !it->second->writable) ? 2 : 1;
                if (it->second.use_count() == allowedCount) {
                    if (victim == state.entries.end()) {
                        victim = it;
                    } else if (it->second->lastDispatch != victim->second->lastDispatch) {
                        if (it->second->lastDispatch < victim->second->lastDispatch) victim = it;
                    } else if (it->second->writable != victim->second->writable) {
                        if (!it->second->writable && victim->second->writable) victim = it;
                    } else if (it->first < victim->first) {
                        victim = it;
                    }
                }
            }
            if (victim == state.entries.end()) break;
            if (buildingBufferMemory != nullptr) {
                buildingBufferMemory->RecordEvicted(victim->first);
                if (buildingBufferMemory->HoldsMirror(victim->second)) {
                    buildingBufferMemory->EvictMirror(victim->second);
                }
            }
            unlistMirror(state, *victim->second);
            dropped.push_back(std::move(victim->second));
            state.entries.erase(victim);
            ++state.version;
            ++state.evictions;
        }
    }
    state.pinnedSpace = pinned ? space->serial : 0;
    state.pinnedVersion = state.version;
}

void releaseImportedMirrors(const Context& context, std::span<const std::pair<std::uint64_t, std::uint64_t>> imported) {
    if (imported.empty()) return;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> coverage(imported.begin(), imported.end());
    std::sort(coverage.begin(), coverage.end());
    std::size_t count = 0;
    for (const auto& interval : coverage) {
        if (count != 0 && interval.first <= coverage[count - 1].second) coverage[count - 1].second = std::max(coverage[count - 1].second, interval.second);
        else coverage[count++] = interval;
    }
    coverage.resize(count);
    std::vector<std::shared_ptr<ImageMirror>> released;
    auto& state = Mirrors();
    std::lock_guard lock(state.mutex);
    if (state.device != context.device || state.entries.empty()) return;
    for (const auto& [begin, end] : imported) {
        auto it = state.entries.upper_bound(begin);
        if (it != state.entries.begin()) --it;
        while (it != state.entries.end() && it->first < end) {
            const auto& mirror = it->second;
            if (!mirror->heap || mirror->base + mirror->bytes <= begin) {
                ++it;
                continue;
            }
            if (mirror->joinedHeap) {
                const auto covered = std::upper_bound(coverage.begin(), coverage.end(), mirror->base, [](std::uint64_t address, const auto& interval) { return address < interval.first; });
                if (covered == coverage.begin() || std::prev(covered)->second < mirror->base + mirror->reserved) {
                    ++it;
                    continue;
                }
            }
            ++state.heapImported;
            state.heapImportedBytes += mirror->accounted;
            unlistMirror(state, *mirror);
            released.push_back(std::move(it->second));
            it = state.entries.erase(it);
            ++state.version;
        }
    }
}

void reportMirrors() {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    if (!profile) return;
    auto& state = Mirrors();
    const auto now = std::chrono::steady_clock::now();
    if (now - state.lastReport < std::chrono::seconds(10)) return;
    state.lastReport = now;
    std::size_t count = 0;
    std::size_t writable = 0;
    std::size_t heaps = 0;
    std::uint64_t bytes = 0;
    std::uint64_t heapBytes = 0;
    {
        std::lock_guard lock(state.mutex);
        for (const auto& [base, mirror] : state.entries) {
            ++count;
            bytes += mirror->bytes;
            if (mirror->writable) ++writable;
            if (mirror->heap) ++heaps;
        }
        heapBytes = state.heapBytes;
    }
    AgcDriver::ProfilePrint_nid_no_patch("[buffers] image mirrors: %zu ranges (%.1f MiB, %zu writable, %zu heap %.1f MiB), %llu address-based builds served, %llu descriptor sub-ranges bound, %llu sparse heaps bound, %llu rebuilds, %llu refreshes: %llu blocks compared, %llu copied, %llu refresh syncs; heap refills %llu, unwatched heaps %llu, %llu heap mirrors evicted for budget, %llu heap mirrors released for imports (%.1f MiB)\n", count, bytes / 1048576.0, writable, heaps, heapBytes / 1048576.0, static_cast<unsigned long long>(state.builds), static_cast<unsigned long long>(state.subranges), static_cast<unsigned long long>(state.sparseBinds), static_cast<unsigned long long>(state.rebuilds), static_cast<unsigned long long>(state.refreshes), static_cast<unsigned long long>(state.blocksCompared), static_cast<unsigned long long>(state.blocksCopied), static_cast<unsigned long long>(state.syncs), static_cast<unsigned long long>(state.heapRefills), static_cast<unsigned long long>(state.heapUnwatched), static_cast<unsigned long long>(state.evictions), static_cast<unsigned long long>(state.heapImported), state.heapImportedBytes / 1048576.0);
#ifdef _WIN32
    auto& imports = Imports();
    std::lock_guard importsLock(imports.mutex);
    if (imports.settlesSubmitted != 0 || imports.settlesWaited != 0 || !imports.settles.empty()) AgcDriver::ProfilePrint_nid_no_patch("[buffers] host imports under %llu KiB: %llu settle reads submitted, %llu back in the write watch, %llu kept compared under a storage image, %llu retired during their read (%llu unmaps waited for it), %zu pending; %llu larger imports settled inside their window\n", static_cast<unsigned long long>(PrivateSettleFloorBytes() >> 10u), static_cast<unsigned long long>(imports.settlesSubmitted), static_cast<unsigned long long>(imports.settlesRewatched), static_cast<unsigned long long>(imports.settlesKeptCompared), static_cast<unsigned long long>(imports.settlesParked), static_cast<unsigned long long>(imports.settleUnmapWaits), imports.settles.size(), static_cast<unsigned long long>(imports.settlesWaited));
#endif
}

// Deferred lease release. The lease an address-based build takes (AcquireRegistered) is dropped by its
// write-back, which runs as a completion action when the batch that recorded the work finished; the
// work is no longer synced as soon as it is recorded (that sync was ~30000 waits per 200 s). A guest
// thread that unmaps, mprotects or frees a leased allocation finds it pinned in the registry and calls
// this waiter (with the registry lock released, see GuestAllocationsRequireUnpinned): under the device
// lock it submits the recorder and finishes its batches up to the newest one that was recorded with a
// lease (CountLeaseOutcome notes that serial); the completions release the leases, later batches stay
// in flight, and the registry rescans. A lease held by a build in progress belongs to a worker holding
// the device lock, so the waiter waits for that worker first; once it holds the lock every lease of
// recorded work is in a batch. A lease whose batch was not noted (the record threw between the keep
// and the note) is covered by draining the recorder when the noted serial is already finished. The
// waiter yields instead when its own thread holds the device lock (a driver thread mutating the
// registry mid-packet, as the plain spin did) and reports whether it finished any work.
struct LeaseState {
    AgcDriver::Mutex mutex;
    LeaseStats stats;
    std::chrono::steady_clock::time_point lastReport = std::chrono::steady_clock::now();
    // Under GuestMemory::GpuMutex: the recorder whose batches hold leases (serials restart with a
    // replaced device's recorder), the serial of its newest batch recorded with a lease, and the
    // newest one a waiter finished.
    const Recorder* leaseRecorder = nullptr;
    std::uint64_t newestLeaseSerial = 0;
    std::uint64_t finishedLeaseSerial = 0;
    std::uint64_t newestWritingLeaseSerial = 0;
    std::atomic<std::uint64_t> notedWritingLeases{0};
    std::atomic<std::uint64_t> finishedWritingLeases{0};
};

LeaseState& Leases() {
    static LeaseState state;
    return state;
}

// APS5_PROFILE_DRAW: AddSnapshot's consistency compares of a captured region against the region
// serving it, made and skipped (see AddSnapshot); printed in the [address-sync] line. Atomic: the
// unlocked stage A of descriptor builds adds snapshots too.
struct SnapshotStats {
    std::atomic<std::uint64_t> checked{0};
    std::atomic<std::uint64_t> skipped{0};
    std::atomic<std::uint64_t> mismatched{0};
};

SnapshotStats& Snapshots() {
    static SnapshotStats stats;
    return stats;
}

struct UnlockedLeaseState {
    AgcDriver::Mutex mutex;
    UnlockedLeaseStats stats;
    std::chrono::steady_clock::time_point lastReport = std::chrono::steady_clock::now();
    std::atomic<std::uint64_t> lookups{0};
    std::atomic<std::uint64_t> lookupCandidates{0};
    std::atomic<std::uint64_t> verified{0};
    std::atomic<std::uint64_t> mismatched{0};
};

UnlockedLeaseState& UnlockedLeases() {
    static UnlockedLeaseState state;
    return state;
}

void leaseWaitMismatch(const char* what, std::uint64_t begin, std::uint64_t end) {
    const auto count = UnlockedLeases().mismatched.fetch_add(1, std::memory_order_relaxed) + 1;
    if (count <= 16 || count % 1024 == 0) std::fprintf(stderr, "[lease-wait] verify: %s over 0x%llx-0x%llx (%llu mismatches)\n", what, static_cast<unsigned long long>(begin), static_cast<unsigned long long>(end), static_cast<unsigned long long>(count));
}

template<typename Matches>
std::vector<std::uint64_t> importsMatching(const HostImports& imports, std::uint64_t begin, std::uint64_t end, Matches matches) {
    std::vector<std::uint64_t> bases;
    const auto mode = leaseWaitMode();
    if (mode != LeaseWaitMode::Unlocked) {
        for (const auto& [base, entry] : imports.imports) {
            if (matches(entry)) bases.push_back(base);
        }
        if (mode == LeaseWaitMode::Locked) return bases;
    }
    std::vector<std::uint64_t> indexed;
    std::uint64_t candidates = 0;
    imports.index.VisitCandidates(begin, end, [&](std::uint64_t base) {
        ++candidates;
        const auto found = imports.imports.find(base);
        if (found != imports.imports.end() && matches(found->second)) indexed.push_back(base);
    });
    auto& counters = UnlockedLeases();
    counters.lookups.fetch_add(1, std::memory_order_relaxed);
    counters.lookupCandidates.fetch_add(candidates, std::memory_order_relaxed);
    std::sort(indexed.begin(), indexed.end());
    if (mode != LeaseWaitMode::Verify) return indexed;
    counters.verified.fetch_add(1, std::memory_order_relaxed);
    if (indexed != bases) leaseWaitMismatch("the import index differs from the imports", begin, end);
    return bases;
}

std::vector<std::uint64_t> importsHolding(const HostImports& imports, std::uint64_t begin, std::uint64_t end) {
    return importsMatching(imports, begin, end, [begin, end](const HostImport& entry) { return holdsRangeOver(entry, begin, end); });
}

void forgetFreedImports(HostImports& imports) {
    std::erase_if(imports.draining, [](const DrainingImport& entry) { return entry.freed->load(std::memory_order_acquire); });
}

bool retireImportsOver(HostImports& imports, std::uint64_t address, std::uint64_t end) {
    GuestAllocations::Lease lease;
    bool leased = false;
    bool retired = false;
    for (;;) {
        bool needed = false;
        {
            std::lock_guard importsLock(imports.mutex);
            for (const auto base : importsHolding(imports, address, end)) {
                const auto it = imports.imports.find(base);
                if (!leased && RetireShadowReadsRegistered(it->second)) {
                    needed = true;
                    break;
                }
                retireImport(imports.device, imports, it, lease, false);
                retired = true;
            }
        }
        if (!needed) break;
        lease = GuestAllocations::GuestAllocationsAcquireRegistered_nid_postfix();
        leased = true;
    }
    if (leased || retired) {
        auto& state = Leases();
        std::lock_guard lock(state.mutex);
        ++(leased ? state.stats.retireSnapshots : state.stats.retireSnapshotsSkipped);
    }
    return retired;
}

// Whether a live or parked import maps any byte of [address, address + bytes), by the span it actually
// pins. The registry asks this while it holds its own lock, so a busy imports mutex answers "covered"
// rather than waiting for it.
bool ImportedSpansCover(std::uintptr_t address, std::size_t bytes) {
    const auto end = static_cast<std::uint64_t>(address) + bytes;
    const auto covers = [&](const HostImport& entry) {
        const auto [from, to] = pinnedSpan(entry);
        return from < end && address < to;
    };
    auto& state = Imports();
    if (!state.mutex.try_lock()) return true;
    const std::lock_guard lock(state.mutex, std::adopt_lock);
    if (leaseWaitMode() == LeaseWaitMode::Locked) {
        for (const auto& [base, entry] : state.imports) {
            if (covers(entry)) return true;
        }
    } else {
        if (!importsMatching(state, address, end, covers).empty()) return true;
        if (std::any_of(state.draining.begin(), state.draining.end(), [&](const DrainingImport& entry) { return entry.begin < end && address < entry.end && !entry.freed->load(std::memory_order_acquire); })) return true;
    }
    for (const auto& [device, list] : state.parked) {
        for (const auto& retired : list) {
            if (covers(retired->node.mapped())) return true;
        }
    }
    return false;
}

std::shared_ptr<const GuestBufferMemory::AddressSpace> unorderedPhantom(const GuestBufferMemory::AddressSpace& source);

std::shared_ptr<const GuestBufferMemory::AddressSpace> trimmedSpace(const GuestBufferMemory::AddressSpace& source, std::uint64_t begin, std::uint64_t end) {
    if (source.trims == StableSpanLimit) return nullptr;
    auto made = std::make_shared<GuestBufferMemory::AddressSpace>();
    made->generation.store(source.generation.load(std::memory_order_acquire), std::memory_order_relaxed);
    made->importsEpoch = source.importsEpoch;
    made->device = source.device;
    made->serial = source.serial;
    made->incremental = true;
    made->lineage = source.lineage;
    made->window = source.window;
    made->base = source.base;
    made->copied = source.copied;
    made->ranges = source.ranges;
    made->directReads = source.directReads;
    made->trims = source.trims + 1;
    PatchSpans leaving{{begin, end}};
    GuestAllocations::GuestAllocationsRetiring_nid_no_patch(leaving, made->pin);
    mergePatchSpans(leaving);
    auto dropped = leasedDifference(source.leased, {}, leaving);
    made->leased = dropped.edits.empty() ? source.leased : source.leased.Edited(dropped.edits, dropped.items);
    made->omitted = source.omitted;
    made->omitted.insert(made->omitted.end(), leaving.begin(), leaving.end());
    made->omitted.insert(made->omitted.end(), dropped.spans.begin(), dropped.spans.end());
    mergePatchSpans(made->omitted);
    return made;
}

bool trimAddressSpaces(std::uint64_t begin, std::uint64_t end) {
    auto& spaces = Spaces();
    bool trimmed = false;
    std::shared_ptr<const GuestBufferMemory::AddressSpace> current;
    std::shared_ptr<const GuestBufferMemory::AddressSpace> remnant;
    {
        std::lock_guard lock(spaces.publishMutex);
        current = spaces.current.load();
        remnant = spaces.remnant.load();
        if (current != nullptr && current->incremental && spacePinsSpan(*current, begin, end)) {
            spaces.remnant.store(trimmedSpace(*current, begin, end));
            auto expected = current;
            spaces.current.compare_exchange_strong(expected, std::shared_ptr<const GuestBufferMemory::AddressSpace>{});
            spaces.droppedByWaiter.store(true, std::memory_order_relaxed);
            spaces.waiterDrops.fetch_add(1, std::memory_order_relaxed);
            spaces.waiterDropsGpu.fetch_add(1, std::memory_order_relaxed);
            trimmed = true;
        } else if (remnant != nullptr && remnant->incremental) {
            trimmed = spacePinsSpan(*remnant, begin, end);
            auto expected = remnant;
            spaces.remnant.compare_exchange_strong(expected, trimmedSpace(*remnant, begin, end));
        }
    }
    if (trimmed) Incremental().waiterTrims.fetch_add(1, std::memory_order_relaxed);
    return trimmed;
}

void repinAddressSpace(const std::shared_ptr<const GuestBufferMemory::AddressSpace>& space) {
    GuestAllocations::Spans retiring;
    GuestAllocations::Lease pin;
    GuestAllocations::GuestAllocationsRetiring_nid_no_patch(retiring, pin);
    if (std::any_of(retiring.begin(), retiring.end(), [&](const auto& span) { return spacePinsSpan(*space, span.first, span.second); })) return;
    std::lock_guard lock(Spaces().publishMutex);
    std::swap(space->pin, pin);
}

std::atomic<std::uint8_t>& lastPublishedMiss() {
    static std::atomic<std::uint8_t> miss{0};
    return miss;
}

std::array<std::atomic<std::uint64_t>, 9>& retakeRefusalsByMiss() {
    static std::array<std::atomic<std::uint64_t>, 9> refusals{};
    return refusals;
}

void publishSpace(std::shared_ptr<const GuestBufferMemory::AddressSpace> space, std::uint8_t miss) {
    lastPublishedMiss().store(miss, std::memory_order_relaxed);
    auto& spaces = Spaces();
    std::shared_ptr<const GuestBufferMemory::AddressSpace> current;
    std::shared_ptr<const GuestBufferMemory::AddressSpace> remnant;
    std::lock_guard lock(spaces.publishMutex);
    current = spaces.current.exchange(std::move(space));
    remnant = spaces.remnant.exchange(std::shared_ptr<const GuestBufferMemory::AddressSpace>{});
}

struct PinWaitOutcome {
    bool synced = false;
    bool drained = false;
    bool retiredImport = false;
};

void retireImportsLocked(HostImports& imports, Recorder* recorder, std::uint64_t address, std::uint64_t end, PinWaitOutcome& outcome) {
    const auto drain = [&] {
        if (recorder == nullptr || recorder->Idle()) return;
        Recorder::CountSync(4);
        recorder->Sync();
        outcome.synced = true;
        outcome.drained = true;
    };
    drain();
    if (retireImportsOver(imports, address, end)) outcome.retiredImport = true;
    if (outcome.retiredImport) drain();
}

void finishLeasesLocked(std::uint64_t address, std::uint64_t end, PinWaitOutcome& outcome) {
    GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Lease);
    std::lock_guard lock(GuestMemory::GpuMutex());
    auto& state = Leases();
    auto* recorder = Recorder::Active();
    const auto target = state.newestLeaseSerial;
    if (recorder != nullptr && recorder == state.leaseRecorder && target > state.finishedLeaseSerial) {
        Recorder::CountSync(4);
        recorder->Submit();
        recorder->FinishUpTo(target);
        state.finishedLeaseSerial = target;
        outcome.synced = true;
    } else if (recorder != nullptr && !recorder->Idle()) {
        Recorder::CountSync(4);
        recorder->Sync();
        outcome.synced = true;
        outcome.drained = true;
    } else {
        std::this_thread::yield();
    }
    if (recorder != nullptr) recorder->FlushDeferredReleases();
    if (recorder != nullptr) GuestBufferMemory::ReleaseRetainedSpaces(recorder->Id(), recorder->CompletedThrough());

    auto& imports = Imports();
    if (releaseParkedImports(imports, address, end)) outcome.retiredImport = true;
    bool overlapsImport = false;
    {
        std::lock_guard importsLock(imports.mutex);
        overlapsImport = std::any_of(imports.imports.begin(), imports.imports.end(), [&](const auto& import) { return holdsRangeOver(import.second, address, end); });
    }
    if (overlapsImport) retireImportsLocked(imports, recorder, address, end, outcome);
#ifdef _WIN32
    if (releaseSettleRetired(imports, address, end)) outcome.retiredImport = true;
#endif
}

std::uint64_t drainingSerial(HostImports& imports, const Recorder& recorder, std::uint64_t begin, std::uint64_t end) {
    std::uint64_t serial = 0;
    std::lock_guard lock(imports.mutex);
    forgetFreedImports(imports);
    for (const auto& entry : imports.draining) {
        if (entry.recorder == recorder.Id() && entry.serial > recorder.CompletedThrough() && entry.begin < end && begin < entry.end) serial = std::max(serial, entry.serial);
    }
    return serial;
}

void reportLeaseWaits(const UnlockedLeaseStats& stats) {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    if (!profile) return;
    auto& state = UnlockedLeases();
    {
        const auto now = std::chrono::steady_clock::now();
        std::lock_guard lock(state.mutex);
        if (now - state.lastReport < std::chrono::seconds(10)) return;
        state.lastReport = now;
    }
    AgcDriver::ProfilePrint_nid_no_patch("[lease-wait] unmap waiter without the GPU mutex (cumulative): %llu calls; %llu unlocked GPU waits %.0f ms, %.0f ms relocking, %llu under the mutex; %llu import rounds (%llu after the first), %llu locked fallbacks, %llu recorders torn down; %llu waits for released imports %.0f ms (%llu timed out); import lookups %llu, %llu candidates; verify %llu checks, %llu mismatches\n", static_cast<unsigned long long>(stats.calls), static_cast<unsigned long long>(stats.unlockedWaits), stats.unlockedMs, stats.relockMs, static_cast<unsigned long long>(stats.lockedWaits), static_cast<unsigned long long>(stats.importRounds), static_cast<unsigned long long>(stats.extraRounds), static_cast<unsigned long long>(stats.lockedFallbacks), static_cast<unsigned long long>(stats.tornDown), static_cast<unsigned long long>(stats.releaseWaits), stats.releaseMs, static_cast<unsigned long long>(stats.releaseTimeouts), static_cast<unsigned long long>(stats.lookups), static_cast<unsigned long long>(stats.lookupCandidates), static_cast<unsigned long long>(stats.verified), static_cast<unsigned long long>(stats.mismatched));
}

void waitForFreedImports(const std::vector<std::shared_ptr<std::atomic<bool>>>& retired, UnlockedLeaseStats& round) {
    constexpr auto limit = std::chrono::milliseconds(50);
    const auto freed = [&] { return std::all_of(retired.begin(), retired.end(), [](const auto& flag) { return flag->load(std::memory_order_acquire); }); };
    if (freed()) return;
    const auto start = std::chrono::steady_clock::now();
    ++round.releaseWaits;
    while (!freed()) {
        if (std::chrono::steady_clock::now() - start >= limit) {
            ++round.releaseTimeouts;
            break;
        }
        if (std::chrono::steady_clock::now() - start < std::chrono::microseconds(500)) std::this_thread::yield();
        else std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    round.releaseMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

void finishLeasesUnlocked(std::uint64_t address, std::uint64_t end, PinWaitOutcome& outcome) {
    constexpr std::uint64_t Rounds = 4;
    UnlockedLeaseStats counted;
    ++counted.calls;
    auto& imports = Imports();
    std::vector<std::shared_ptr<std::atomic<bool>>> retired;
    {
        GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Lease);
        std::lock_guard lock(GuestMemory::GpuMutex());
        auto& state = Leases();
        auto* recorder = Recorder::Active();
        const auto finish = [&](std::uint64_t serial) {
            const auto finished = recorder->FinishUpToUnlocked(serial, GuestMemory::GpuLockSite::Lease);
            ++(finished.unlocked ? counted.unlockedWaits : counted.lockedWaits);
            counted.unlockedMs += finished.waitedMs;
            counted.relockMs += finished.relockMs;
            if (!finished.alive) ++counted.tornDown;
            outcome.synced = true;
            return finished.alive;
        };
        if (const auto target = state.newestLeaseSerial; recorder != nullptr && recorder == state.leaseRecorder && target > state.finishedLeaseSerial) {
            if (finish(target) && state.leaseRecorder == recorder) state.finishedLeaseSerial = std::max(state.finishedLeaseSerial, target);
        } else if (recorder != nullptr && !recorder->Idle()) {
            outcome.drained = true;
            finish(recorder->SubmitAndEpoch());
        }
        for (std::uint64_t round = 0;; ++round) {
            recorder = Recorder::Active();
            if (recorder != nullptr) {
                recorder->FlushDeferredReleases();
                GuestBufferMemory::ReleaseRetainedSpaces(recorder->Id(), recorder->CompletedThrough());
            }
            if (releaseParkedImports(imports, address, end)) outcome.retiredImport = true;
            bool overlapsImport = false;
            {
                std::lock_guard importsLock(imports.mutex);
                overlapsImport = !importsHolding(imports, address, end).empty();
            }
            const auto owed = recorder != nullptr ? drainingSerial(imports, *recorder, address, end) : 0;
            if (!overlapsImport && owed == 0) break;
            ++counted.importRounds;
            if (round != 0) ++counted.extraRounds;
            if (round == Rounds) {
                ++counted.lockedFallbacks;
                retireImportsLocked(imports, recorder, address, end, outcome);
                if (recorder != nullptr && !recorder->Idle()) recorder->Sync();
                break;
            }
            if (overlapsImport && retireImportsOver(imports, address, end)) outcome.retiredImport = true;
            if (recorder == nullptr) continue;
            if (const auto serial = std::max(owed, drainingSerial(imports, *recorder, address, end)); serial != 0) finish(serial);
        }
#ifdef _WIN32
        if (releaseSettleRetired(imports, address, end)) outcome.retiredImport = true;
#endif
        recorder = Recorder::Active();
        if (leaseWaitMode() == LeaseWaitMode::Verify && recorder != nullptr && drainingSerial(imports, *recorder, address, end) != 0) leaseWaitMismatch("a retired import's batch is still running at the end of the wait", address, end);
        std::lock_guard importsLock(imports.mutex);
        if (leaseWaitMode() == LeaseWaitMode::Verify && std::any_of(imports.imports.begin(), imports.imports.end(), [&](const auto& import) { return holdsRangeOver(import.second, address, end); })) leaseWaitMismatch("an import is left at the end of the wait", address, end);
        forgetFreedImports(imports);
        for (const auto& entry : imports.draining) {
            if (entry.begin < end && address < entry.end) retired.push_back(entry.freed);
        }
    }
    waitForFreedImports(retired, counted);
    if (!outcome.synced && !outcome.retiredImport) std::this_thread::yield();
    auto& totals = UnlockedLeases();
    {
        std::lock_guard lock(totals.mutex);
        auto& into = totals.stats;
        into.calls += counted.calls;
        into.unlockedWaits += counted.unlockedWaits;
        into.unlockedMs += counted.unlockedMs;
        into.relockMs += counted.relockMs;
        into.lockedWaits += counted.lockedWaits;
        into.tornDown += counted.tornDown;
        into.importRounds += counted.importRounds;
        into.extraRounds += counted.extraRounds;
        into.lockedFallbacks += counted.lockedFallbacks;
        into.releaseWaits += counted.releaseWaits;
        into.releaseTimeouts += counted.releaseTimeouts;
        into.releaseMs += counted.releaseMs;
    }
    reportLeaseWaits(UnlockedLeaseCounters());
}

bool WaitForLeasesAndImports(std::uintptr_t address, std::size_t bytes) {
    const GuestMemory::GpuWaitScope waitScope("lease and import waiter", address, bytes);
    const auto start = std::chrono::steady_clock::now();
    bool synced = false;
    bool drained = false;
    bool retiredImport = false;
    bool droppedAddressSpace = false;
    // A range pinned only by the cached address space is released by dropping the cache's
    // reference: no GPU wait, no device lock (the mutating thread may be a driver thread holding
    // it). The registry rescans; a range still pinned by a build or a batch holding the space comes
    // back here and finishes lease batches below.
    bool keepSpace = false;
    bool trimmedSpaces = false;
    if (const auto held = Spaces().current.load(); held != nullptr && !spacePinsSpan(*held, address, static_cast<std::uint64_t>(address) + bytes)) {
        Spaces().waiterSpansUnpinned.fetch_add(1, std::memory_order_relaxed);
        keepSpace = stableAddressSpace.load(std::memory_order_relaxed) || held->incremental;
        if (keepSpace) Spaces().waiterDropsSkipped.fetch_add(1, std::memory_order_relaxed);
        if (held->incremental) repinAddressSpace(held);
    } else if (held == nullptr || held->incremental) {
        trimmedSpaces = trimAddressSpaces(address, static_cast<std::uint64_t>(address) + bytes);
        keepSpace = true;
    }
    if (auto dropped = keepSpace ? std::shared_ptr<const GuestBufferMemory::AddressSpace>{} : Spaces().current.exchange(nullptr); dropped != nullptr || trimmedSpaces) {
        if (dropped != nullptr) {
            Spaces().droppedByWaiter.store(true, std::memory_order_relaxed);
            Spaces().waiterDrops.fetch_add(1, std::memory_order_relaxed);
            const auto mutatedEnd = static_cast<std::uint64_t>(address) + bytes;
            const auto holds = [&](const auto& list) {
                const auto found = std::upper_bound(list.begin(), list.end(), static_cast<std::uint64_t>(address), [](std::uint64_t value, const auto& entry) { return value < entry.end; });
                return found != list.end() && found->begin < mutatedEnd;
            };
            const bool gpu = holds(dropped->base) || holds(dropped->copied);
            (gpu ? Spaces().waiterDropsGpu : Spaces().waiterDropsOther).fetch_add(1, std::memory_order_relaxed);
        }
        if (dropped != nullptr && patchAddressSpace.load(std::memory_order_relaxed)) Spaces().remnant.store(unorderedPhantom(*dropped));
        dropped.reset();
        droppedAddressSpace = true;
        auto& imports = Imports();
        const auto end = static_cast<std::uint64_t>(address) + bytes;
        bool overlapsImport = false;
        {
            std::lock_guard importsLock(imports.mutex);
            const auto next = imports.imports.lower_bound(address);
            const auto previous = next == imports.imports.begin() ? imports.imports.end() : std::prev(next);
            overlapsImport = (next != imports.imports.end() && next->first < end) || (previous != imports.imports.end() && previous->first + previous->second.bytes > address);
        }
        if (!overlapsImport) {
            auto& state = Leases();
            std::lock_guard lock(state.mutex);
            ++state.stats.contentionWaits;
            ++state.stats.cacheDrops;
            state.stats.contentionMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            return true;
        }
    }
    if (Recorder::InCompletion()) throw std::runtime_error("guest allocation mutation cannot wait for an active GPU completion");
    if (GuestMemory::GpuMutex().HeldByThisThread()) {
        auto* recorder = Recorder::Active();
        if (recorder != nullptr && !recorder->Idle()) {
            Recorder::CountSync(4);
            recorder->Sync();
            synced = true;
            drained = true;
        }
        if (recorder != nullptr) recorder->FlushDeferredReleases();
        if (recorder != nullptr) GuestBufferMemory::ReleaseRetainedSpaces(recorder->Id(), recorder->CompletedThrough());
        const auto end = static_cast<std::uint64_t>(address) + bytes;
        auto& imports = Imports();
        if (releaseParkedImports(imports, address, end)) retiredImport = true;
        if (retireImportsOver(imports, address, end)) retiredImport = true;
#ifdef _WIN32
        if (releaseSettleRetired(imports, address, end)) retiredImport = true;
#endif
        if (retiredImport && recorder != nullptr && !recorder->Idle()) {
            Recorder::CountSync(4);
            recorder->Sync();
            synced = true;
            drained = true;
        }
        if (retiredImport && recorder != nullptr) recorder->FlushDeferredReleases();
    } else {
        PinWaitOutcome outcome;
        const auto end = static_cast<std::uint64_t>(address) + bytes;
        if (leaseWaitMode() == LeaseWaitMode::Locked) finishLeasesLocked(address, end, outcome);
        else finishLeasesUnlocked(address, end, outcome);
        synced = outcome.synced;
        drained = outcome.drained;
        retiredImport = outcome.retiredImport;
    }
    auto& state = Leases();
    std::lock_guard lock(state.mutex);
    ++state.stats.contentionWaits;
    if (droppedAddressSpace) ++state.stats.cacheDrops;
    if (synced) ++state.stats.contentionSyncs;
    if (drained) ++state.stats.contentionDrains;
    state.stats.contentionMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return synced || retiredImport;
}

void ensurePinWaiter() {
    static const bool registered = [] {
        GuestAllocations::GuestAllocationsSetPinWaiter_nid_postfix(&WaitForLeasesAndImports);
        GuestAllocations::GuestAllocationsSetSpanQuery_nid_postfix(&ImportedSpansCover);
        return true;
    }();
    static_cast<void>(registered);
}

void finishLeaseBatches(std::uint64_t target, const void* site) {
    const auto& state = Leases();
    auto* recorder = Recorder::Active();
    if (recorder == nullptr || recorder != state.leaseRecorder || target <= recorder->CompletedThrough()) return;
    if (target >= recorder->OpenSerial()) recorder->Submit();
    Recorder::AnnounceSyncSite(site);
    recorder->FinishUpTo(target);
}

}

bool SyncLeaseWork() {
    static const bool sync = std::getenv("APS5_SYNC_LEASE_DISPATCH") != nullptr;
    return sync;
}

void CountLeaseOutcome(bool synced, std::uint64_t batchSerial, bool writes) {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    auto& state = Leases();
    if (!synced) {
        // Serials grow with the submissions, so the newest noted one covers every earlier lease batch
        // of the same recorder.
        GuestMemory::AssertGpuLockHeld("CountLeaseOutcome");
        if (const auto* recorder = Recorder::Active(); recorder != state.leaseRecorder) {
            state.leaseRecorder = recorder;
            state.newestLeaseSerial = 0;
            state.finishedLeaseSerial = 0;
            state.newestWritingLeaseSerial = 0;
        }
        state.newestLeaseSerial = std::max(state.newestLeaseSerial, batchSerial);
        if (writes) {
            state.newestWritingLeaseSerial = std::max(state.newestWritingLeaseSerial, batchSerial);
            state.notedWritingLeases.fetch_add(1);
        }
    }
    std::lock_guard lock(state.mutex);
    ++(synced ? state.stats.synced : state.stats.deferred);
    if (writes) ++state.stats.writing;
    if (!profile) return;
    // APS5_PROFILE_DRAW: the leases (dispatches and draws) deferred and synced, the guest's
    // pin-contention waits and the BDA table cache, every 10 s (cumulative counts, like the
    // [recorder] line's), printed by whichever path counts a lease.
    const auto now = std::chrono::steady_clock::now();
    if (now - state.lastReport < std::chrono::seconds(10)) return;
    state.lastReport = now;
    const auto& stats = state.stats;
    const auto table = BdaResources::TableCacheCounters();
    const auto& snapshots = Snapshots();
    AgcDriver::ProfilePrint_nid_no_patch("[address-sync] leases: %llu released at completion, %llu synced at once; %llu by builds that store through addresses; %llu pin-contention waits by guest threads (%llu finished the lease batch, %llu drained the recorder, %llu cache-only drops) %.1f s; BDA table cache %llu hits / %llu misses (%zu tables held); snapshot compares: %llu skipped (live-backed region), %llu made; retire registry snapshots: %llu taken, %llu skipped (no live shadow unit)\n", static_cast<unsigned long long>(stats.deferred), static_cast<unsigned long long>(stats.synced), static_cast<unsigned long long>(stats.writing), static_cast<unsigned long long>(stats.contentionWaits), static_cast<unsigned long long>(stats.contentionSyncs), static_cast<unsigned long long>(stats.contentionDrains), static_cast<unsigned long long>(stats.cacheDrops), stats.contentionMs / 1000, static_cast<unsigned long long>(table.hits), static_cast<unsigned long long>(table.misses), table.held, static_cast<unsigned long long>(snapshots.skipped.load(std::memory_order_relaxed)), static_cast<unsigned long long>(snapshots.checked.load(std::memory_order_relaxed)), static_cast<unsigned long long>(stats.retireSnapshots), static_cast<unsigned long long>(stats.retireSnapshotsSkipped));
}

void FinishLeaseWork() {
    GuestMemory::AssertGpuLockHeld("FinishLeaseWork");
    finishLeaseBatches(Leases().newestLeaseSerial, __builtin_return_address(0));
}

void FinishLeaseWrites() {
    GuestMemory::AssertGpuLockHeld("FinishLeaseWrites");
    auto& state = Leases();
    const auto noted = state.notedWritingLeases.load();
    finishLeaseBatches(state.newestWritingLeaseSerial, __builtin_return_address(0));
    state.finishedWritingLeases.store(noted);
}

bool LeaseWorkPending() {
    GuestMemory::AssertGpuLockHeld("LeaseWorkPending");
    const auto& state = Leases();
    const auto* recorder = Recorder::Active();
    return recorder != nullptr && recorder == state.leaseRecorder && state.newestLeaseSerial > recorder->CompletedThrough();
}

bool LeaseWritesMayBePending() {
    const auto& state = Leases();
    return state.notedWritingLeases.load() > state.finishedWritingLeases.load();
}

LeaseStats LeaseCounters() {
    auto& state = Leases();
    std::lock_guard lock(state.mutex);
    return state.stats;
}

UnlockedLeaseStats UnlockedLeaseCounters() {
    auto& state = UnlockedLeases();
    std::lock_guard lock(state.mutex);
    auto stats = state.stats;
    stats.lookups = state.lookups.load(std::memory_order_relaxed);
    stats.lookupCandidates = state.lookupCandidates.load(std::memory_order_relaxed);
    stats.verified = state.verified.load(std::memory_order_relaxed);
    stats.mismatched = state.mismatched.load(std::memory_order_relaxed);
    return stats;
}

AddressSpaceStats AddressSpaceCounters() {
    const auto& cache = Spaces();
    const auto load = [](const std::atomic<std::uint64_t>& counter) { return counter.load(std::memory_order_relaxed); };
    return {addressSpaceCacheEnabled(), load(cache.hits), load(cache.rebuiltFirst), load(cache.rebuiltGeneration), load(cache.rebuiltEpoch), load(cache.rebuiltDevice), load(cache.rebuiltWaiterDrop), load(cache.unpublished), load(cache.dissolvedOverlap), load(cache.dissolvedImports), load(cache.waiterDrops), load(cache.patchedEpoch), load(cache.rebuiltGrowth), load(cache.heapRetries), load(cache.heapRetryImports), load(cache.heapRetryOwed), load(cache.heapRetryRetakes), load(cache.bumpedGeneration), load(cache.refusedBump), load(cache.builtAnew), load(cache.builtAnewUs), load(cache.waiterDropsGpu), load(cache.waiterDropsOther), load(cache.patchedGeneration), load(cache.patchedWaiterDrop), load(cache.patchedImports), load(cache.patchedGrowth), load(cache.patchedOther), load(cache.patchedUs), load(cache.patchKeptRegions), load(cache.patchRebuiltRanges), load(cache.patchMappedRanges), load(cache.patchAbandoned), load(cache.patchVerified), load(cache.patchVerifySkipped), load(cache.changesOutside), load(cache.changesOver), load(cache.changesUnknown), load(cache.stableKept), load(cache.stableKeptSplit), load(cache.stableVerified), load(cache.stableVerifySkipped), load(cache.waiterSpansUnpinned), load(cache.waiterDropsSkipped)};
}

IncrementalSpaceStats IncrementalSpaceCounters() {
    const auto& counters = Incremental();
    const auto load = [](const std::atomic<std::uint64_t>& counter) { return counter.load(std::memory_order_relaxed); };
    IncrementalSpaceStats stats{load(counters.patches), load(counters.patchUs), load(counters.importUs), load(counters.rangesWalked), load(counters.rangesRebuilt), load(counters.entriesCopied), load(counters.serialsKept), load(counters.retries), load(counters.keptInPlace), load(counters.waiterTrims), load(counters.reconciledFromLog), load(counters.reconciledWhole), load(counters.importsChecked), load(counters.resolutionHits), load(counters.resolutionMisses), load(counters.verified), load(counters.mismatched), load(counters.verifySkipped)};
    for (std::size_t reason = 0; reason < IncrementalFallbacks; ++reason) stats.fallbacks[reason] = load(counters.fallbacks[reason]);
    return stats;
}

std::string AddressCopyOverflow(std::vector<AddressCopy> copies, std::uint64_t limit) {
    std::uint64_t total = 0;
    for (const auto& copy : copies) total += copy.committed;
    if (total <= limit) return {};
    std::sort(copies.begin(), copies.end(), [](const AddressCopy& left, const AddressCopy& right) { return left.committed > right.committed; });
    char text[256];
    std::snprintf(text, sizeof(text), "an address-based build copies %llu MiB of %zu registered ranges, past %llu MiB (APS5_ADDRESS_COPY_MAX_MIB); the largest:", static_cast<unsigned long long>(total >> 20u), copies.size(), static_cast<unsigned long long>(limit >> 20u));
    std::string message = text;
    for (std::size_t index = 0; index < copies.size() && index < 8; ++index) {
        const auto& copy = copies[index];
        const char* reason = copy.heap ? heapCopyReason(copy.overBudget, GuestMemory::Watched(copy.begin, copy.end - copy.begin)) : copy.reason;
        std::snprintf(text, sizeof(text), " 0x%llx+0x%llx (%.1f MiB committed, %s)", static_cast<unsigned long long>(copy.begin), static_cast<unsigned long long>(copy.end - copy.begin), copy.committed / 1048576.0, reason);
        message += text;
    }
    return message;
}

MirrorStats MirrorCounters() {
    auto& state = Mirrors();
    std::lock_guard lock(state.mutex);
    MirrorStats stats{0, state.heapBytes, state.rebuilds, state.blocksCopied, state.heapRefills, state.sweeps, state.heapChecks, state.sparseBinds, state.evictions};
    for (const auto& [base, mirror] : state.entries) {
        stats.heapMirrors += mirror->heap ? 1 : 0;
        stats.rangeMirrors += mirror->heap ? 0 : 1;
    }
    return stats;
}

std::uint64_t SnapshotMismatches() {
    return Snapshots().mismatched.load(std::memory_order_relaxed);
}

std::shared_ptr<void> HoldHeapMirror(std::uint64_t address) {
    auto& state = Mirrors();
    std::lock_guard lock(state.mutex);
    auto it = state.entries.find(address);
    if (it != state.entries.end()) return it->second;
    return nullptr;
}

HeapMirrorHold HeapMirrorsWithin(std::uint64_t begin, std::uint64_t end) {
    auto& state = Mirrors();
    std::lock_guard lock(state.mutex);
    HeapMirrorHold hold;
    for (auto it = state.entries.lower_bound(begin); it != state.entries.end() && it->first < end; ++it) {
        if (!it->second->heap || it->second->range.expired()) continue;
        ++hold.mirrors;
        if (it->second->resident != nullptr) ++hold.resident;
        if (it->second->listed) hold.bytes += it->second->accounted;
    }
    return hold;
}

std::vector<std::uint64_t> AddressTableKey(std::span<const std::pair<std::uint64_t, std::uint64_t>> writes, std::span<const ShaderRecompiler::BdaAbi::Range> own) {
    std::vector<std::uint64_t> key;
    key.reserve(writes.size() * 2u + 1u + own.size() * 4u);
    for (const auto& [begin, end] : writes) key.insert(key.end(), {begin, end});
    key.push_back(std::numeric_limits<std::uint64_t>::max());
    for (const auto& range : own) key.insert(key.end(), {range.begin, range.end, range.deviceAddress, (static_cast<std::uint64_t>(range.reserved) << 32u) | range.permissions});
    return key;
}

void ClearSnapshotCopies(VkDevice device) {
    auto& copies = SnapshotCopyCache();
    std::lock_guard lock(copies.mutex);
    if (copies.device != device) return;
    copies.Clear();
    copies.device = VK_NULL_HANDLE;
}

void ClearImageMirrors(VkDevice device) {
    auto space = Spaces().current.load();
    if (space != nullptr && space->device == device) {
        Spaces().current.compare_exchange_strong(space, std::shared_ptr<const GuestBufferMemory::AddressSpace>{});
    }
    auto remnant = Spaces().remnant.load();
    if (remnant != nullptr && remnant->device == device) Spaces().remnant.compare_exchange_strong(remnant, std::shared_ptr<const GuestBufferMemory::AddressSpace>{});
    remnant.reset();
    auto& state = Mirrors();
    std::map<std::uint64_t, std::shared_ptr<ImageMirror>> entries;
    {
        std::lock_guard lock(state.mutex);
        if (state.device != device) return;
        entries.swap(state.entries);
        for (auto& [base, entry] : entries) entry->listed = false;
        state.failed.clear();
        state.heapBytes = 0;
        state.device = VK_NULL_HANDLE;
    }
}

void ClearHostImports(VkDevice device) {
    clearCarriedShadows(device);
    clearPassShadows(device);
    clearResidentShadows(device);
    clearCoherentPages(device);
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    state.parked.erase(device);
    state.importedAtMap.clear();
#ifdef _WIN32
    if (device == state.device) drainSettles(state);
#endif
    if (const auto found = state.settles.find(device); found != state.settles.end()) {
#ifdef _WIN32
        releaseSettleBatches(device, found->second);
        std::erase_if(state.pendingSettles, [device](const auto& settle) { return settle.second.phase == SettlePhase::Submitted && settle.second.device == device; });
#endif
        const auto& settle = found->second;
        if (settle.settleFence != VK_NULL_HANDLE) settle.destroyFence(device, settle.settleFence, nullptr);
        if (settle.settleTarget != VK_NULL_HANDLE) settle.settleDestroyBuffer(device, settle.settleTarget, nullptr);
        if (settle.settleMemory != VK_NULL_HANDLE) MemoryAccounting::Free(settle.settleFreeMemory, device, settle.settleMemory);
        state.settles.erase(found);
    }
    if (state.device != device) return;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> unwatched;
    GuestAllocations::Lease lease;
    if (std::any_of(state.imports.begin(), state.imports.end(), [](const auto& import) { return import.second.unwatched; })) {
        lease = GuestAllocations::GuestAllocationsAcquire_nid_postfix();
        for (const auto& [address, entry] : state.imports) noteRetiredUnwatched(unwatched, entry, lease);
    }
    for (const auto& [address, entry] : state.imports) {
        state.destroyBuffer(state.device, entry.buffer, nullptr);
        MemoryAccounting::Free(state.freeMemory, state.device, entry.memory);
#ifdef _WIN32
        GuestArena::GuestArenaUnmapAlias_nid_postfix(entry.alias);
#endif
    }
    state.imports.clear();
    state.index.Clear();
    rewatchRetired(state, std::move(unwatched));
    state.pendingImports.clear();
    state.growth.clear();
    state.growthFloor = std::numeric_limits<std::uint64_t>::max();
    state.growthDue = false;
    state.liveBytes = 0;
    state.labelBytes = 0;
    state.failed.clear();
    state.failedJoins.clear();
    state.failedBlocks.clear();
    state.refusals.clear();
    state.evictingRefusals.clear();
    state.gateRefusals.clear();
    state.ceiling = 0;
    state.allocationFailures = 0;
    state.allocationFailed = false;
    state.reportNoted = 0;
    state.device = VK_NULL_HANDLE;
    state.refreshedGeneration = 0;
    resetEpoch(state);
}

namespace {

void runImportProbe(const Context& context, std::uint64_t base, std::uint64_t bytes, const std::function<const char*(HostImport&, VkResult&)>& importStep, const std::function<bool(std::uint32_t&)>& collect, ImportProbe& probe, const std::function<const char*(HostImport&, VkResult&)>& settleStep = {}) {
    HostImport import{base, bytes, VK_NULL_HANDLE, VK_NULL_HANDLE, 0};
    VkBuffer destination = VK_NULL_HANDLE;
    VkDeviceMemory destinationMemory = VK_NULL_HANDLE;
    VkCommandBuffer commands[3]{};
    VkFence fence = VK_NULL_HANDLE;
    bool submitted = false;
    const auto run = [&]() -> const char* {
        std::uint32_t quiet = 0;
        if (!collect(quiet)) return "the first collect";
        if (!collect(quiet)) return "the second collect";
        if (quiet != 0) return "an unwritten scratch range";
        if (const char* step = importStep(import, probe.result)) return step;
        if (!collect(probe.writtenAtImport)) return "the collect after the import";
        if (settleStep) {
            if (const char* step = settleStep(import, probe.result)) return step;
            if (!collect(probe.writtenDuringSettle)) return "the collect after the settle";
            if (!collect(probe.writtenAfterSettle)) return "the collect after a settled import";
        }
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = bytes;
        info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if ((probe.result = context.Function<PFN_vkCreateBuffer>("vkCreateBuffer")(context.device, &info, nullptr, &destination)) != VK_SUCCESS) return "vkCreateBuffer";
        VkMemoryRequirements requirements{};
        context.Function<PFN_vkGetBufferMemoryRequirements>("vkGetBufferMemoryRequirements")(context.device, destination, &requirements);
        if (requirements.memoryTypeBits == 0) return "the destination memory type";
        VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocation.allocationSize = requirements.size;
        allocation.memoryTypeIndex = static_cast<std::uint32_t>(std::countr_zero(requirements.memoryTypeBits));
        if ((probe.result = MemoryAccounting::Allocate(context, allocation, "host import probe", &destinationMemory)) != VK_SUCCESS) return "vkAllocateMemory";
        if ((probe.result = context.Function<PFN_vkBindBufferMemory>("vkBindBufferMemory")(context.device, destination, destinationMemory, 0)) != VK_SUCCESS) return "vkBindBufferMemory";
        VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocate.commandPool = context.pool;
        allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocate.commandBufferCount = 3;
        if ((probe.result = context.Function<PFN_vkAllocateCommandBuffers>("vkAllocateCommandBuffers")(context.device, &allocate, commands)) != VK_SUCCESS) return "vkAllocateCommandBuffers";
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        if ((probe.result = context.Function<PFN_vkBeginCommandBuffer>("vkBeginCommandBuffer")(commands[0], &begin)) != VK_SUCCESS) return "vkBeginCommandBuffer";
        const VkBufferCopy region{0, 0, bytes};
        context.Function<PFN_vkCmdCopyBuffer>("vkCmdCopyBuffer")(commands[0], import.buffer, destination, 1, &region);
        if ((probe.result = context.Function<PFN_vkEndCommandBuffer>("vkEndCommandBuffer")(commands[0])) != VK_SUCCESS) return "vkEndCommandBuffer";
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if ((probe.result = context.Function<PFN_vkBeginCommandBuffer>("vkBeginCommandBuffer")(commands[1], &begin)) != VK_SUCCESS) return "vkBeginCommandBuffer";
        context.Function<PFN_vkCmdFillBuffer>("vkCmdFillBuffer")(commands[1], import.buffer, 0, bytes, 0x02020202u);
        if ((probe.result = context.Function<PFN_vkEndCommandBuffer>("vkEndCommandBuffer")(commands[1])) != VK_SUCCESS) return "vkEndCommandBuffer";
        if ((probe.result = context.Function<PFN_vkBeginCommandBuffer>("vkBeginCommandBuffer")(commands[2], &begin)) != VK_SUCCESS) return "vkBeginCommandBuffer";
        context.Function<PFN_vkCmdFillBuffer>("vkCmdFillBuffer")(commands[2], import.buffer, 0, bytes, 0x05050505u);
        if ((probe.result = context.Function<PFN_vkEndCommandBuffer>("vkEndCommandBuffer")(commands[2])) != VK_SUCCESS) return "vkEndCommandBuffer";
        const VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if ((probe.result = context.Function<PFN_vkCreateFence>("vkCreateFence")(context.device, &fenceInfo, nullptr, &fence)) != VK_SUCCESS) return "vkCreateFence";
        const auto execute = [&](VkCommandBuffer buffer) -> const char* {
            if ((probe.result = context.Function<PFN_vkResetFences>("vkResetFences")(context.device, 1, &fence)) != VK_SUCCESS) return "vkResetFences";
            VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &buffer;
            {
                const Recorder::QueueAccess queueAccess;
                probe.result = context.Function<PFN_vkQueueSubmit>("vkQueueSubmit")(context.queue, 1, &submit, fence);
            }
            if (probe.result != VK_SUCCESS) return "vkQueueSubmit";
            submitted = true;
            if ((probe.result = context.Function<PFN_vkWaitForFences>("vkWaitForFences")(context.device, 1, &fence, VK_TRUE, 10'000'000'000ull)) != VK_SUCCESS) return "vkWaitForFences";
            submitted = false;
            return nullptr;
        };
        if (const char* step = execute(commands[0])) return step;
        if (!collect(probe.writtenAfterSubmit)) return "the collect after the submission";
        if (const char* step = execute(commands[0])) return step;
        if (!collect(probe.writtenAfterSecondSubmit)) return "the collect after the second submission";
        if (const char* step = execute(commands[1])) return step;
        if (!collect(probe.writtenAfterFill)) return "the collect after the fill";
        *reinterpret_cast<volatile std::uint8_t*>(base) = 2;
        if (!collect(probe.writtenByCpu)) return "the collect after a CPU store";
        for (std::uint64_t offset = 0; offset < bytes; offset += 4096) reinterpret_cast<volatile std::uint8_t*>(base)[offset] = 4;
        if (const char* step = execute(commands[2])) return step;
        for (std::uint64_t offset = 0; offset < bytes; offset += 4096) {
            if (reinterpret_cast<volatile std::uint8_t*>(base)[offset] != 5) ++probe.staleAfterFill;
        }
        return nullptr;
    };
    probe.failure = run();
    if (submitted) {
        const Recorder::QueueAccess queueAccess;
        context.Function<PFN_vkQueueWaitIdle>("vkQueueWaitIdle")(context.queue);
    }
    if (fence != VK_NULL_HANDLE) context.Function<PFN_vkDestroyFence>("vkDestroyFence")(context.device, fence, nullptr);
    if (commands[0] != VK_NULL_HANDLE) context.Function<PFN_vkFreeCommandBuffers>("vkFreeCommandBuffers")(context.device, context.pool, 3, commands);
    if (destination != VK_NULL_HANDLE) context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer")(context.device, destination, nullptr);
    if (destinationMemory != VK_NULL_HANDLE) MemoryAccounting::Free(context, destinationMemory);
    if (import.buffer != VK_NULL_HANDLE) destroyImport(context, import);
}

#ifndef _WIN32
bool collectWriteWatch(std::uint64_t base, std::uint64_t bytes, std::uint32_t& pages) {
    pages = 0;
    return GuestWriteWatch::GuestWriteWatchCollect_nid_postfix(static_cast<std::uintptr_t>(base), static_cast<std::size_t>(bytes), [](void* count, std::uintptr_t begin, std::uintptr_t end) { *static_cast<std::uint32_t*>(count) += static_cast<std::uint32_t>((end - begin) / 4096); }, &pages);
}
#endif

}

ImportProbe ProbeImportWriteProtection(const Context& context) {
    ImportProbe probe;
#ifdef _WIN32
    if (context.hostImportAlignment == 0) {
        probe.failure = "host import support";
        return probe;
    }
    constexpr std::uint64_t page = 4096;
    const std::uint64_t alignment = std::max<std::uint64_t>(context.hostImportAlignment, page);
    const std::uint64_t bytes = (4096 * page + alignment - 1) / alignment * alignment;
    probe.pages = static_cast<std::uint32_t>(bytes / page);
    void* raw = VirtualAlloc(nullptr, static_cast<SIZE_T>(bytes + alignment), MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE);
    if (raw == nullptr) {
        probe.failure = "VirtualAlloc";
        return probe;
    }
    const auto base = (reinterpret_cast<std::uint64_t>(raw) + alignment - 1) / alignment * alignment;
    auto* scratch = reinterpret_cast<volatile std::uint8_t*>(base);
    for (std::uint64_t offset = 0; offset < bytes; offset += page) scratch[offset] = 1;
    std::vector<void*> written(static_cast<std::size_t>(bytes / page));
    const auto collect = [&](std::uint32_t& pages) {
        ULONG_PTR count = written.size();
        DWORD granularity = 0;
        if (GetWriteWatch(WRITE_WATCH_FLAG_RESET, reinterpret_cast<void*>(base), static_cast<SIZE_T>(bytes), written.data(), &count, &granularity) != 0) return false;
        pages = static_cast<std::uint32_t>(count);
        return true;
    };
    std::uint32_t touched = 0;
    if (!collect(touched)) probe.failure = "GetWriteWatch";
    else if (context.settleQueue == VK_NULL_HANDLE || context.settleQueueMutex == nullptr) probe.failure = "the settle queue";
    else runImportProbe(context, base, bytes, [&](HostImport& import, VkResult& result) { return createImport(context, import, result, false); }, collect, probe, [&](HostImport& import, VkResult& result) { return settleImport(context, Imports(), import, result); });
    VirtualFree(raw, 0, MEM_RELEASE);
    return probe;
#else
    if (context.hostImportAlignment == 0) {
        probe.failure = "host import support";
        return probe;
    }
    // Without a write watch the write-protection fields stay empty (the collect reports none),
    // but the coherence measurement still runs: a plain CPU read after a GPU fill.
    constexpr std::uint64_t page = 4096;
    const std::uint64_t alignment = std::max<std::uint64_t>(context.hostImportAlignment, page);
    const std::uint64_t bytes = (4 * page + alignment - 1) / alignment * alignment;
    probe.pages = static_cast<std::uint32_t>(bytes / page);
    void* raw = mmap(nullptr, bytes + alignment, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) {
        probe.failure = "mmap";
        return probe;
    }
    const auto base = (reinterpret_cast<std::uint64_t>(raw) + alignment - 1) / alignment * alignment;
    auto* scratch = reinterpret_cast<volatile std::uint8_t*>(base);
    for (std::uint64_t offset = 0; offset < bytes; offset += page) scratch[offset] = 1;
    if (GuestWriteWatch::GuestWriteWatchAvailable_nid_postfix()) GuestWriteWatch::GuestWriteWatchRegister_nid_postfix(reinterpret_cast<const void*>(base), bytes);
    runImportProbe(context, base, bytes, [&](HostImport& import, VkResult& result) { return createImport(context, import, result, false); }, [&](std::uint32_t& pages) { return collectWriteWatch(base, bytes, pages); }, probe);
    if (GuestWriteWatch::GuestWriteWatchAvailable_nid_postfix()) GuestWriteWatch::GuestWriteWatchUnregister_nid_postfix(reinterpret_cast<const void*>(base), bytes);
    munmap(raw, bytes + alignment);
    return probe;
#endif
}

ImportProbe ProbeDmaBufImportWriteProtection(const Context& context) {
    ImportProbe probe;
#ifdef _WIN32
    static_cast<void>(context);
    probe.failure = "the Linux write watch";
    return probe;
#elif defined(__APPLE__)
    static_cast<void>(context);
    probe.failure = "dma-buf import support";
    return probe;
#else
    if (!context.dmaBufImport) {
        probe.failure = "dma-buf import support";
        return probe;
    }
    constexpr std::uint64_t page = 4096;
    const std::uint64_t alignment = std::max<std::uint64_t>(context.hostImportAlignment, page);
    const std::uint64_t bytes = (4 * page + alignment - 1) / alignment * alignment;
    probe.pages = static_cast<std::uint32_t>(bytes / page);
    const int file = memfd_create("aps5-dma-buf-import-probe", MFD_CLOEXEC | MFD_ALLOW_SEALING);
    if (file < 0) {
        probe.failure = "memfd_create";
        return probe;
    }
    void* mapped = MAP_FAILED;
    if (ftruncate(file, static_cast<off_t>(bytes)) == 0 && fcntl(file, F_ADD_SEALS, F_SEAL_SHRINK) == 0) mapped = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, file, 0);
    if (mapped == MAP_FAILED) {
        close(file);
        probe.failure = "the shared scratch mapping";
        return probe;
    }
    const auto base = reinterpret_cast<std::uint64_t>(mapped);
    auto* scratch = reinterpret_cast<volatile std::uint8_t*>(base);
    for (std::uint64_t offset = 0; offset < bytes; offset += page) scratch[offset] = 1;
    if (GuestWriteWatch::GuestWriteWatchAvailable_nid_postfix()) GuestWriteWatch::GuestWriteWatchRegister_nid_postfix(reinterpret_cast<const void*>(base), bytes);
    runImportProbe(context, base, bytes, [&](HostImport& import, VkResult& result) -> const char* {
        const int copy = dup(file);
        if (copy < 0) {
            result = VK_ERROR_INITIALIZATION_FAILED;
            return "dup";
        }
        const GuestArena::SharedBackingRun whole{0, import.bytes};
        return createDmaBufImport(context, import, copy, std::span<const GuestArena::SharedBackingRun>(&whole, 1), result);
    }, [&](std::uint32_t& pages) { return GuestWriteWatch::GuestWriteWatchAvailable_nid_postfix() ? collectWriteWatch(base, bytes, pages) : (pages = 0, true); }, probe);
    if (GuestWriteWatch::GuestWriteWatchAvailable_nid_postfix()) GuestWriteWatch::GuestWriteWatchUnregister_nid_postfix(reinterpret_cast<const void*>(base), bytes);
    munmap(mapped, bytes);
    close(file);
    return probe;
#endif
}

ImportWatch PrepareImportWatch(const Context& context) {
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    decideImportWatch(context, state);
    return state.unwatchImports ? ImportWatch::Unwatch : ImportWatch::Watch;
}

bool DmaBufImportSelected(const Context& context) {
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    decideImportWatch(context, state);
    return state.dmaBufSelected;
}

void SetImportWatch(const Context& context, ImportWatch watch) {
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    state.watchDevice = context.device;
    state.unwatchImports = watch == ImportWatch::Unwatch;
    state.unwatchDmaBufImports = state.unwatchImports;
    state.dmaBufSelected = false;
    state.gateRefusals.clear();
}

void SetHostImportWindow(std::uint64_t bytes) {
    importWindow.store(bytes, std::memory_order_relaxed);
}

void SetHostImportRangeWindow(std::uint64_t bytes) {
    rangeImportWindow.store(bytes, std::memory_order_relaxed);
}

void SetHostImportWholeRangeBytes(std::uint64_t bytes) {
    wholeRangeImportOverride.store(bytes, std::memory_order_relaxed);
}

void SetHostImportMaxBytes(std::uint64_t bytes) {
    importMaxBytes.store(bytes, std::memory_order_relaxed);
}

void NoteHostImportFrame() {
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    state.previousFrameFloor = state.frameFloor;
    state.frameFloor = state.useCounter + 1;
    ++state.framesEnded;
}

std::uint64_t HostImportEpoch() {
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    return state.epoch;
}

std::uint64_t HostImportFramesEnded() {
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    return state.framesEnded;
}

void SetHostImportBudget(std::uint64_t bytes) {
    budgetOverride.store(bytes, std::memory_order_relaxed);
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    state.ceiling = 0;
    state.allocationFailures = 0;
    state.allocationFailed = false;
    state.reportNoted = 0;
    state.growthDue = state.growthFloor != std::numeric_limits<std::uint64_t>::max();
}

std::uint64_t HostImportBudgetFor(const VkPhysicalDeviceMemoryProperties& memory, const VkPhysicalDeviceMemoryBudgetPropertiesEXT* reported, std::uint64_t configured, std::uint64_t liveBytes) {
    const auto heap = hostHeapIndex(memory);
    if (reported == nullptr || !heap || reported->heapBudget[*heap] == 0) return configured;
    const auto granted = reported->heapBudget[*heap];
    const auto others = reported->heapUsage[*heap] - std::min<std::uint64_t>(reported->heapUsage[*heap], liveBytes);
    const auto held = others + granted / 8u;
    constexpr std::uint64_t step = 64ull << 20u;
    return std::min(configured, granted > held ? (granted - held) / step * step : 0u);
}

bool HostImportsInHeapUsage(VkDriverId driver) {
    return driver == VK_DRIVER_ID_MOLTENVK;
}

VkPhysicalDeviceMemoryBudgetPropertiesEXT UsageWithoutHostImports(const VkPhysicalDeviceMemoryProperties& memory, VkPhysicalDeviceMemoryBudgetPropertiesEXT reported, std::uint64_t liveBytes, bool importsInUsage) {
    if (!importsInUsage) return reported;
    if (const auto heap = hostHeapIndex(memory)) reported.heapUsage[*heap] -= std::min<VkDeviceSize>(reported.heapUsage[*heap], liveBytes);
    return reported;
}

std::uint64_t HostImportBudgetWith(std::uint64_t configured, bool set, std::uint64_t reported, bool allocationFailed, std::uint64_t ceiling) {
    const auto budget = set || !allocationFailed ? configured : std::max<std::uint64_t>(std::min(configured, reported), 1);
    return ceiling != 0 ? std::min(budget, ceiling) : budget;
}

void SetAddressCopyLimit(std::uint64_t bytes) {
    addressCopyLimitOverride.store(bytes, std::memory_order_relaxed);
}

AddressCopyCounters& AddressCopyCounters::ThisThread() {
    auto& lease = HostThreadLocal<AddressCopyLease, AddressCopyLease>();
    if (lease.counters == nullptr) {
        auto& registry = addressCopyRegistry();
        std::lock_guard lock(registry.mutex);
        if (registry.unused.empty()) {
            lease.counters = &registry.counters.emplace_back();
        } else {
            lease.counters = registry.unused.back();
            registry.unused.pop_back();
        }
    }
    return *lease.counters;
}

void AddressCopyCounters::Count(std::uint64_t copied) {
    bytes.store(bytes.load(std::memory_order_relaxed) + copied, std::memory_order_relaxed);
    const auto epoch = addressCopyEpoch.load(std::memory_order_relaxed) & AddressCopyEpochMask;
    const auto kept = largest.load(std::memory_order_relaxed);
    const auto clamped = std::min(copied, AddressCopyLargestMask);
    if ((kept >> AddressCopyEpochShift) != epoch || (kept & AddressCopyLargestMask) < clamped) largest.store(epoch << AddressCopyEpochShift | clamped, std::memory_order_relaxed);
}

AddressCopyCounters::Totals AddressCopyCounters::Fold() {
    auto& registry = addressCopyRegistry();
    std::lock_guard lock(registry.mutex);
    const auto epoch = addressCopyEpoch.load(std::memory_order_relaxed);
    Totals totals;
    for (const auto& counters : registry.counters) {
        totals.bytes += counters.bytes.load(std::memory_order_relaxed);
        const auto kept = counters.largest.load(std::memory_order_relaxed);
        if ((kept >> AddressCopyEpochShift) == (epoch & AddressCopyEpochMask)) totals.largest = std::max(totals.largest, kept & AddressCopyLargestMask);
    }
    addressCopyEpoch.store(epoch + 1, std::memory_order_relaxed);
    return totals;
}

std::uint64_t AddressCopyCounters::Limit() {
    return addressCopyLimit();
}

void SetHostImportDeferredSettles(bool enabled) {
#ifdef _WIN32
    deferredSettles.store(enabled, std::memory_order_relaxed);
#else
    static_cast<void>(enabled);
#endif
}

std::uint64_t HostImportBudget(const VkPhysicalDeviceMemoryProperties& memory, const std::uint64_t physicalBytes) {
    std::uint64_t hostHeap = 0;
    for (std::uint32_t index = 0; index < std::min<std::uint32_t>(memory.memoryHeapCount, VK_MAX_MEMORY_HEAPS); ++index) {
        if ((memory.memoryHeaps[index].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0) hostHeap = std::max<std::uint64_t>(hostHeap, memory.memoryHeaps[index].size);
    }
    const auto fromMemory = std::max<std::uint64_t>(6144ull << 20u, physicalBytes / 2);
    const auto reserve = std::max<std::uint64_t>(2048ull << 20u, std::min<std::uint64_t>(hostHeap / 2, 4096ull << 20u));
    return hostHeap > reserve ? std::min(fromMemory, hostHeap - reserve) : fromMemory;
}

std::uint64_t HostImportLiveBytes() {
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    return state.liveBytes;
}

std::uint64_t HostImportBudgetRemaining(const Context& context) {
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    const auto budget = effectiveBudget(context, state);
    const auto pinned = pinnedTotal(state);
    return budget > pinned ? budget - pinned : 0;
}

const char* ImportRequesterName(ImportRequester requester) {
    switch (requester) {
        case ImportRequester::Map: return "map";
        case ImportRequester::Build: return "build";
        case ImportRequester::Access: return "access";
        case ImportRequester::Join: return "join";
        case ImportRequester::Segment: return "segment";
        case ImportRequester::ColorTarget: return "color target";
        case ImportRequester::Label: return "label";
    }
    return "unknown";
}

HostImportCounts HostImportCounters() {
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    return {state.imports.size(), state.liveBytes, state.counts, state.growth.size(), state.budgetChecks, retiredPinnedBytes.load(std::memory_order_acquire), state.credited, state.creditedBytes, state.labelBytes};
}

std::string FormatHostImportCounts(const HostImportCounts& counts) {
    HostImportRequesterCounts total;
    std::string requesters;
    for (std::size_t index = 0; index < counts.requesters.size(); ++index) {
        const auto& requested = counts.requesters[index];
        total.made += requested.made;
        total.madeBytes += requested.madeBytes;
        total.refused += requested.refused;
        total.refusedBytes += requested.refusedBytes;
        total.failed += requested.failed;
        total.remembered += requested.remembered;
        char part[96];
        std::snprintf(part, sizeof(part), "%s%s %llu/%llu/%llu", index == 0 ? "" : ", ", ImportRequesterName(static_cast<ImportRequester>(index)), static_cast<unsigned long long>(requested.made), static_cast<unsigned long long>(requested.refused), static_cast<unsigned long long>(requested.failed));
        requesters += part;
    }
    char text[256];
    std::snprintf(text, sizeof(text), "%llu live (%.1f MiB); made %llu (%.1f MiB), refused %llu (%.1f MiB, %llu remembered), failed %llu; by requester (made/refused/failed): ", static_cast<unsigned long long>(counts.live), counts.liveBytes / 1048576.0, static_cast<unsigned long long>(total.made), total.madeBytes / 1048576.0, static_cast<unsigned long long>(total.refused), total.refusedBytes / 1048576.0, static_cast<unsigned long long>(total.remembered), static_cast<unsigned long long>(total.failed));
    if (counts.retiredPinnedBytes != 0) {
        char pinned[64];
        std::snprintf(pinned, sizeof(pinned), "; %.1f MiB retired and still pinned", counts.retiredPinnedBytes / 1048576.0);
        requesters += pinned;
    }
    if (counts.credited != 0) {
        char credited[96];
        std::snprintf(credited, sizeof(credited), "; %llu (%.1f MiB) admitted on retire credit", static_cast<unsigned long long>(counts.credited), counts.creditedBytes / 1048576.0);
        requesters += credited;
    }
    if (counts.labelBytes != 0) {
        char label[64];
        std::snprintf(label, sizeof(label), "; %.1f MiB of label windows", counts.labelBytes / 1048576.0);
        requesters += label;
    }
    return text + requesters;
}

void ReportHostImports() {
    const auto counts = HostImportCounters();
    if (std::all_of(counts.requesters.begin(), counts.requesters.end(), [](const HostImportRequesterCounts& requested) { return requested.made == 0 && requested.refused == 0 && requested.failed == 0; })) return;
    std::fprintf(stderr, "[gpu] host imports at shutdown: %s\n", FormatHostImportCounts(counts).c_str());
}

HostImportSettleCounts HostImportSettles() {
#ifdef _WIN32
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    return {state.settlesSubmitted, state.settlesWaited, state.settlesRewatched, state.settlesParked, state.settleUnmapWaits, state.settlesKeptCompared};
#else
    return {};
#endif
}

std::uint64_t HostImportsSettled() {
    return settledImports.load(std::memory_order_relaxed);
}

const HostImport* HostImportFor(const Context& context, std::uint64_t address, std::size_t bytes, ImportRequester requester) {
    if (context.hostImportAlignment == 0 || bytes == 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address) return nullptr;
    ensurePinWaiter();
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
#ifdef _WIN32
    settleUnwatchedImports(context, state);
#endif
    // A hit is only valid while the registry has not changed since the imports were reconciled.
    if (!importsStale(context, state) || reconciledFromLog(context, state)) {
        if (const auto* entry = findImport(state, address, address + bytes)) return entry;
    }
    if (IncrementalAddressSpace()) reconcileImports(context, state);
    const auto lease = accessLease(&state, address, address + bytes);
    if (!IncrementalAddressSpace()) refreshImports(context, state, lease);
    return importAccess(context, state, address, address + bytes, lease, requester);
}

void RequireGpuLockBeforeImports(const char* where) {
    if (!importsLockOrderChecked || importsHeld == 0 || GuestMemory::GpuMutex().HeldByThisThread()) return;
    std::fprintf(stderr, "[lock] ASSERT: %s takes GuestMemory::GpuMutex while this thread holds the host imports mutex without it\n", where);
    std::abort();
}

bool ImportsHeldByThisThread() {
    return importsHeld != 0;
}

bool HostImportUsesDmaBuf(const Context& context, std::uint64_t address, std::size_t bytes) {
    if (context.hostImportAlignment == 0 || bytes == 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address) return false;
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    if (importsStale(context, state)) return false;
    const auto* entry = peekImport(state, address, address + bytes);
    return entry != nullptr && entry->dmaBuf;
}

const HostImport* HostImportJoinedFor(const Context& context, std::uint64_t address, std::size_t bytes) {
    if (context.hostImportAlignment == 0 || bytes == 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address) return nullptr;
    ensurePinWaiter();
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
#ifdef _WIN32
    settleUnwatchedImports(context, state);
#endif
    const auto end = address + bytes;
    if (!importsStale(context, state) || reconciledFromLog(context, state)) {
        if (const auto* entry = findImport(state, address, end)) return entry;
    }
    if (IncrementalAddressSpace()) reconcileImports(context, state);
    const auto lease = accessLease(&state, address, end);
    if (!IncrementalAddressSpace()) refreshImports(context, state, lease);
    if (const auto* entry = importAccess(context, state, address, end, lease, ImportRequester::Access)) return entry;
    if (!joinedCovers(lease, address, end)) return nullptr;
    const auto* entry = importJoined(context, state, address, end, lease, true);
    return entry != nullptr && entry->base <= address && entry->base + entry->bytes >= end ? entry : nullptr;
}

const HostImport* ExistingHostImportFor(const Context& context, std::uint64_t address, std::size_t bytes) {
    if (context.hostImportAlignment == 0 || bytes == 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address) return nullptr;
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    if (importsStale(context, state)) return nullptr;
    return findImport(state, address, address + bytes);
}

std::vector<HostImportCopy> ExistingHostImportCopies(const Context& context, std::uint64_t address, std::size_t bytes) {
    if (context.hostImportAlignment == 0 || bytes == 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address) return {};
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    if (importsStale(context, state)) return {};
    std::vector<HostImportCopy> copies;
    const auto end = address + bytes;
    for (auto cursor = address; cursor < end;) {
        const auto* entry = peekImport(state, cursor, cursor + 1);
        if (entry == nullptr) return {};
        const auto next = std::min(end, entry->base + entry->bytes);
        copies.push_back({entry->buffer, HostImportOffset(*entry, cursor), next - cursor});
        cursor = next;
    }
    auto cursor = address;
    for (const auto& copy : copies) {
        static_cast<void>(findImport(state, cursor, cursor + copy.bytes));
        cursor += copy.bytes;
    }
    return copies;
}

bool WatchedAfterSettle(const Context& context, std::uint64_t address, std::size_t bytes) {
#ifdef _WIN32
    if (context.hostImportAlignment != 0 && bytes != 0 && bytes <= std::numeric_limits<std::uint64_t>::max() - address && GuestMemory::GpuMutex().HeldByThisThread()) {
        ensurePinWaiter();
        auto& state = Imports();
        std::lock_guard lock(state.mutex);
        reconcileImports(context, state);
        settleImportsNow(context, state, address, address + bytes);
    }
#endif
    return GuestMemory::Watched(address, bytes);
}

void SettleOwnImports(const Context& context, std::uint64_t address, std::size_t bytes) {
#ifdef _WIN32
    if (context.hostImportAlignment == 0 || bytes == 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address || !GuestMemory::GpuMutex().HeldByThisThread()) return;
    ensurePinWaiter();
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    if (state.device != context.device) return;
    reconcileImports(context, state);
    settleImportsNow(context, state, address, address + bytes);
#else
    static_cast<void>(context);
    static_cast<void>(address);
    static_cast<void>(bytes);
#endif
}

#ifndef _WIN32
namespace {

bool privateAnonymousReadWrite(std::uint64_t begin, std::uint64_t end) {
#ifdef __APPLE__
    const auto region = [&](vm_region_flavor_t flavor, auto& info, mach_msg_type_number_t count) {
        mach_vm_address_t address = begin;
        mach_vm_size_t size = 0;
        mach_port_t object = MACH_PORT_NULL;
        const bool found = mach_vm_region(mach_task_self(), &address, &size, flavor, reinterpret_cast<vm_region_info_t>(&info), &count, &object) == KERN_SUCCESS;
        if (object != MACH_PORT_NULL) mach_port_deallocate(mach_task_self(), object);
        return found && address <= begin && end <= address + size;
    };
    vm_region_basic_info_data_64_t basic{};
    vm_region_extended_info_data_t extended{};
    if (!region(VM_REGION_BASIC_INFO_64, basic, VM_REGION_BASIC_INFO_COUNT_64) || !region(VM_REGION_EXTENDED_INFO, extended, VM_REGION_EXTENDED_INFO_COUNT)) return false;
    return basic.protection == (VM_PROT_READ | VM_PROT_WRITE) && basic.inheritance == VM_INHERIT_COPY && extended.external_pager == 0;
#else
#ifdef PROCMAP_QUERY
    static const int mapsFile = open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
    if (mapsFile >= 0) {
        procmap_query query{};
        query.size = sizeof(query);
        query.query_addr = begin;
        if (ioctl(mapsFile, PROCMAP_QUERY, &query) == 0) return end <= query.vma_end && query.vma_flags == (PROCMAP_QUERY_VMA_READABLE | PROCMAP_QUERY_VMA_WRITABLE) && query.inode == 0;
        if (errno == ENOENT) return false;
    }
#endif
    std::FILE* maps = std::fopen("/proc/self/maps", "r");
    if (maps == nullptr) return false;
    bool covered = false;
    char line[512];
    while (std::fgets(line, sizeof(line), maps) != nullptr) {
        unsigned long long first = 0;
        unsigned long long last = 0;
        char permissions[5] = {};
        unsigned long long offset = 0;
        unsigned major = 0;
        unsigned minor = 0;
        unsigned long long inode = 0;
        if (std::sscanf(line, "%llx-%llx %4s %llx %x:%x %llu", &first, &last, permissions, &offset, &major, &minor, &inode) != 7 || begin < first || begin >= last) continue;
        covered = end <= last && std::strcmp(permissions, "rw-p") == 0 && inode == 0;
        break;
    }
    std::fclose(maps);
    return covered;
#endif
}

}
#endif

std::shared_ptr<HostImport> UnregisteredHostImport(const Context& context, std::uint64_t address, std::size_t bytes) {
    const auto alignment = context.hostImportAlignment;
    if (alignment == 0 || bytes == 0 || address > std::numeric_limits<std::uint64_t>::max() - bytes - 2 * alignment) return nullptr;
    const auto base = address / alignment * alignment;
    const auto end = (address + bytes + alignment - 1) / alignment * alignment;
    if (const auto range = GuestAllocations::GuestAllocationsLookup_nid_postfix(static_cast<std::uintptr_t>(base), true); range != nullptr && range->address < end) return nullptr;
#ifdef _WIN32
    const void* allocation = nullptr;
    for (std::uint64_t cursor = base; cursor < end;) {
        MEMORY_BASIC_INFORMATION info{};
        if (VirtualQuery(reinterpret_cast<const void*>(cursor), &info, sizeof(info)) == 0 || info.State != MEM_COMMIT || info.Type != MEM_PRIVATE || info.Protect != PAGE_READWRITE) return nullptr;
        if (allocation == nullptr) allocation = info.AllocationBase;
        if (info.AllocationBase != allocation) return nullptr;
        cursor = reinterpret_cast<std::uint64_t>(info.BaseAddress) + info.RegionSize;
    }
#else
    if (!privateAnonymousReadWrite(base, end)) return nullptr;
#endif
    std::map<std::uint64_t, HostImport> made;
    auto& entry = made.emplace(base, HostImport{base, end - base, VK_NULL_HANDLE, VK_NULL_HANDLE, 0}).first->second;
    VkResult failure = VK_SUCCESS;
    if (createHostPointerImport(context, entry, failure) != nullptr) return nullptr;
    auto holder = std::make_shared<RetiredImport>(context.device, context.Function<PFN_vkDestroyBuffer>("vkDestroyBuffer"), context.Function<PFN_vkFreeMemory>("vkFreeMemory"), made.extract(base));
    return std::shared_ptr<HostImport>(holder, &holder->node.mapped());
}

bool ImportMappedRanges(const Context& context, const GuestAllocations::Mapped& ranges, std::uint64_t generation, bool adoptDevice) {
    if (context.hostImportAlignment == 0) return true;
    ensurePinWaiter();
    const bool withoutGpu = !GuestMemory::GpuMutex().HeldByThisThread();
    auto& state = Imports();
    std::unique_lock lock(state.mutex);
    if (!adoptDevice && (state.device != context.device || state.watchDevice != context.device)) return false;
    const bool adopting = state.device != context.device;
    GuestAllocations::Lease current;
    if (adopting) {
        current = GuestAllocations::GuestAllocationsAcquire_nid_postfix();
        refreshImports(context, state, current);
    } else if (state.refreshedGeneration > generation) {
        return true;
    }
    for (const auto& mapped : ranges) {
        const auto range = mapped.lock();
        if (range == nullptr || range->bytes <= 0x10000) continue;
        if (current.empty()) current = GuestAllocations::GuestAllocationsAcquireMapped_nid_no_patch(ranges);
        if (leasedRangeOwner(current, range->address) != range) continue;
        try {
            auto run = importRun(current, range->address, std::numeric_limits<std::uint64_t>::max(), effectiveBudget(context, state));
            std::optional<MapImportGate::ImportHold> hold;
            if (withoutGpu) {
                auto stripes = MapImportGate::StripesOf(run.base, run.base + run.bytes);
                bool owned = true;
                for (;;) {
                    lock.unlock();
                    hold.reset();
                    hold.emplace(stripes);
                    MapImportGate::RunUnlockedHookForTest();
                    lock.lock();
                    if (state.device != context.device || state.watchDevice != context.device) return false;
                    if (state.refreshedGeneration > generation) return true;
                    current = GuestAllocations::GuestAllocationsAcquireMapped_nid_no_patch(ranges);
                    owned = leasedRangeOwner(current, range->address) == range;
                    if (!owned) break;
                    run = importRun(current, range->address, std::numeric_limits<std::uint64_t>::max(), effectiveBudget(context, state));
                    if (hold->Covers(run.base, run.base + run.bytes)) break;
                    MapImportGate::CountRetry();
                    stripes |= MapImportGate::StripesOf(run.base, run.base + run.bytes);
                }
                if (!owned) continue;
            }
            const bool replacing = wouldRetireImport(state, run);
            if (withoutGpu) {
                const std::array<std::pair<std::uint64_t, std::uint64_t>, 1> span{{{run.base, run.base + run.bytes}}};
                if (replacing || StorageTexture::UnwatchHookLocksGpu(span)) return false;
            } else if (replacing) {
                current = GuestAllocations::GuestAllocationsAcquire_nid_postfix();
                if (leasedRangeOwner(current, range->address) != range) continue;
            }
            if (!state.importedAtMap.emplace(range->address, range->bytes).second && findImport(state, range->address, range->address + range->bytes) == nullptr) continue;
            importAllocation(context, state, range->address, current, ImportRequester::Map, 0, false);
        } catch (const DmaBufImportFailure&) {
            throw;
        } catch (const std::exception& error) {
            std::fprintf(stderr, "[gpu] import of GPU memory mapped at 0x%llx+0x%zx failed: %s\n", static_cast<unsigned long long>(range->address), range->bytes, error.what());
        }
    }
    return true;
}

bool RegisteredReadableCovers(std::uint64_t address, std::size_t bytes, std::vector<RegisteredPiece>* pieces) {
    if (pieces != nullptr) pieces->clear();
    if (bytes == 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address) return false;
    // One registry lookup per range instead of a copy of the whole registry (AcquireRegistered): these
    // checks run per draw, copy and texture, and a title that keeps remapping small pieces of the AMM
    // window keeps a mutation retiring (so that lease is never cached) and the registry large.
    const auto end = address + bytes;
    for (auto at = address; at < end;) {
        const auto range = GuestAllocations::GuestAllocationsReadableContaining_nid_postfix(at, at + 1);
        if (range == nullptr) return false;
        if (pieces != nullptr) pieces->push_back({range->address, range->bytes, range->HostWritable(), range->gpu});
        at = range->address + range->bytes;
    }
    return true;
}

std::uint64_t RegisteredReadableEnd(std::uint64_t address) {
    if (address == std::numeric_limits<std::uint64_t>::max()) return 0;
    const auto range = GuestAllocations::GuestAllocationsReadableContaining_nid_postfix(address, address + 1);
    return range != nullptr ? range->address + range->bytes : 0;
}

std::uint64_t HostImportSetGeneration() {
    return importSetGeneration.load(std::memory_order_acquire);
}

bool HostImportCovers(const Context& context, std::uint64_t address, std::size_t bytes) {
    if (context.hostImportAlignment == 0 || bytes == 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address) return false;
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    // Imports of a replaced device are not this device's; a stale registry only means an import
    // may be dropped at the next reconcile, which the binding path handles.
    return state.device == context.device && peekImport(state, address, address + bytes) != nullptr;
}

bool ReadTrappableHostImportCovers(const Context& context, std::uint64_t address, std::size_t bytes, std::uint64_t page) {
    if (context.hostImportAlignment == 0 || bytes == 0 || page == 0 || (page & (page - 1)) != 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address - page) return false;
    const auto first = address & ~(page - 1);
    const auto last = (address + bytes + page - 1) & ~(page - 1);
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    if (state.device != context.device || peekImport(state, address, address + bytes) == nullptr) return false;
    auto it = state.imports.upper_bound(first);
    if (it != state.imports.begin()) --it;
    for (; it != state.imports.end() && it->first < last; ++it) {
        const auto& entry = it->second;
        if (entry.base + entry.bytes <= first) continue;
        if (!entry.dmaBuf && !context.readTrapsOverHostPointerImports) return false;
    }
    return true;
}

bool HostImportSegmentsCover(const Context& context, std::uint64_t address, std::size_t bytes) {
    if (context.hostImportAlignment == 0 || bytes == 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address) return false;
    std::vector<RegisteredPiece> pieces;
    if (!RegisteredReadableCovers(address, bytes, &pieces) || pieces.size() < 2) return false;
    if (std::any_of(pieces.begin(), pieces.end(), [&](const RegisteredPiece& piece) { return piece.writable != pieces.front().writable || piece.gpu != pieces.front().gpu; })) return false;
    const auto end = address + bytes;
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    if (state.device != context.device) return false;
    const HostImport* previous = nullptr;
    for (const auto& piece : pieces) {
        const auto from = std::max(piece.address, address);
        const auto to = std::min(piece.address + piece.bytes, end);
        const auto* import = peekImport(state, from, to);
        if (import == nullptr) return false;
        if (import != previous && previous != nullptr && from % 65536 != 0) return false;
        previous = import;
    }
    return true;
}

bool HostImportOverlaps(const Context& context, std::uint64_t address, std::size_t bytes) {
    if (context.hostImportAlignment == 0 || bytes == 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address) return false;
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    if (state.device != context.device) return false;
    const auto next = state.imports.lower_bound(address);
    if (next != state.imports.end() && next->first < address + bytes) return true;
    return next != state.imports.begin() && std::prev(next)->second.base + std::prev(next)->second.bytes > address;
}

bool ComparedHostImportCovers(const Context& context, std::uint64_t address, std::size_t bytes) {
#ifdef _WIN32
    static_cast<void>(context);
    static_cast<void>(address);
    static_cast<void>(bytes);
    return false;
#else
    if (context.hostImportAlignment == 0 || bytes == 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address) return false;
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    const auto* import = state.device == context.device ? peekImport(state, address, address + bytes) : nullptr;
    return import != nullptr && import->unwatched;
#endif
}

GuestBufferMemory::GuestBufferMemory(const Context& context) : context(context) {}

std::vector<std::pair<std::uint64_t, std::uint64_t>> StoredBufferSpans(std::vector<BufferElementRange> elements) {
    for (auto& element : elements) {
        element.begin &= ~std::uint64_t{3};
        element.end = (element.end + 3u) & ~std::uint64_t{3};
    }
    std::sort(elements.begin(), elements.end(), [](const auto& left, const auto& right) { return left.begin < right.begin; });
    std::vector<std::pair<std::uint64_t, std::uint64_t>> spans;
    for (std::size_t first = 0; first < elements.size();) {
        auto span = elements[first++];
        for (; first < elements.size() && elements[first].begin < span.end; ++first) {
            span.end = std::max(span.end, elements[first].end);
            span.written = span.written || elements[first].written;
        }
        if (span.written) spans.emplace_back(span.begin, span.end);
    }
    return spans;
}

bool GuestBufferMemory::WritesOverlap(std::uint64_t address, std::size_t bytes) const {
    return std::any_of(writes.begin(), writes.end(), [&](const auto& range) { return address < range.second && range.first < address + bytes; });
}

void GuestBufferMemory::CountAddressBuild(double snapshotsUs) {
    auto& totals = AddressBuilds();
    auto& timing = ThreadAddressTiming();
    std::lock_guard lock(totals.mutex);
    ++totals.builds;
    totals.sums.leaseUs += timing.leaseUs;
    totals.sums.importsUs += timing.importsUs;
    totals.sums.mirrorsUs += timing.mirrorsUs;
    totals.sums.compareUs += timing.compareUs;
    totals.sums.blocksCompared += timing.blocksCompared;
    totals.sums.blocksCopied += timing.blocksCopied;
    totals.snapshotsUs += snapshotsUs;
    ++totals.lifetimeBuilds;
    totals.lifetimeSums.leaseUs += timing.leaseUs;
    totals.lifetimeSums.importsUs += timing.importsUs;
    totals.lifetimeSums.mirrorsUs += timing.mirrorsUs;
    totals.lifetimeSums.compareUs += timing.compareUs;
    totals.lifetimeSums.blocksCompared += timing.blocksCompared;
    totals.lifetimeSums.blocksCopied += timing.blocksCopied;
    totals.lifetimeSnapshotsUs += snapshotsUs;
    timing = {};
    const auto now = std::chrono::steady_clock::now();
    if (now - totals.lastReport < std::chrono::seconds(10)) return;
    totals.lastReport = now;
    const auto per = [&](double us) { return us / static_cast<double>(totals.builds); };
    const auto table = BdaResources::TableCacheCounters();
    const auto& seen = totals.tableSeen;
    const auto delta = [](std::uint64_t now, std::uint64_t before) { return static_cast<unsigned long long>(now - before); };
    const auto space = AddressSpaceCounters();
    const auto& spaceSeen = totals.spaceSeen;
    const auto patched = delta(space.patchedGeneration, spaceSeen.patchedGeneration) + delta(space.patchedWaiterDrop, spaceSeen.patchedWaiterDrop) + delta(space.patchedImports, spaceSeen.patchedImports) + delta(space.patchedGrowth, spaceSeen.patchedGrowth) + delta(space.patchedOther, spaceSeen.patchedOther);
    AgcDriver::ProfilePrint_nid_no_patch("[address] %llu address-based builds (10 s), us per build: lease %.0f, imports pass %.0f, mirror prepare %.0f, compare %.0f (%.0f blocks, %.1f copied), snapshots %.0f; space hits %llu (patched after an import change %llu) / rebuilds: generation %llu, epoch %llu, growth %llu, device %llu, waiter drop %llu, first %llu; unpublished %llu, dissolved: overlap %llu, imports %llu%s; heap mirror retries %llu (imported %llu, owed %llu, %llu reuses sent to a build); [bda-table] hits %llu / misses %llu (space tables %llu), first entry: expired %llu, hash differs low %llu / heap %llu, same hash %llu, none held %llu; generation bumped in place %llu, refused %llu; %llu builds without a cached space took %.0f us each; pin-waiter drops over ranges the space maps %llu, over other ranges of its lease %llu; patched instead of rebuilt %llu (generation %llu, waiter drop %llu, imports %llu, growth %llu, other %llu) at %.0f us each, keeping %llu regions and rebuilding %llu of %llu ranges, %llu abandoned; patches verified %llu, verify skipped %llu\n", static_cast<unsigned long long>(totals.builds), per(totals.sums.leaseUs), per(totals.sums.importsUs), per(totals.sums.mirrorsUs), per(totals.sums.compareUs), per(static_cast<double>(totals.sums.blocksCompared)), per(static_cast<double>(totals.sums.blocksCopied)), per(totals.snapshotsUs), delta(space.hits, spaceSeen.hits), delta(space.patchedEpoch, spaceSeen.patchedEpoch), delta(space.rebuiltGeneration, spaceSeen.rebuiltGeneration), delta(space.rebuiltEpoch, spaceSeen.rebuiltEpoch), delta(space.rebuiltGrowth, spaceSeen.rebuiltGrowth), delta(space.rebuiltDevice, spaceSeen.rebuiltDevice), delta(space.rebuiltWaiterDrop, spaceSeen.rebuiltWaiterDrop), delta(space.rebuiltFirst, spaceSeen.rebuiltFirst), delta(space.unpublished, spaceSeen.unpublished), delta(space.dissolvedOverlap, spaceSeen.dissolvedOverlap), delta(space.dissolvedImports, spaceSeen.dissolvedImports), space.enabled ? "" : " (cache off)", delta(space.heapRetries, spaceSeen.heapRetries), delta(space.heapRetryImports, spaceSeen.heapRetryImports), delta(space.heapRetryOwed, spaceSeen.heapRetryOwed), delta(space.heapRetryRetakes, spaceSeen.heapRetryRetakes), delta(table.hits, seen.hits), delta(table.misses, seen.misses), delta(table.spaceTables, seen.spaceTables), delta(table.firstExpired, seen.firstExpired), delta(table.firstDiffersLow, seen.firstDiffersLow), delta(table.firstDiffersHeap, seen.firstDiffersHeap), delta(table.firstSameHash, seen.firstSameHash), delta(table.firstEmpty, seen.firstEmpty), delta(space.bumpedGeneration, spaceSeen.bumpedGeneration), delta(space.refusedBump, spaceSeen.refusedBump), delta(space.builtAnew, spaceSeen.builtAnew), delta(space.builtAnew, spaceSeen.builtAnew) != 0 ? static_cast<double>(delta(space.builtAnewUs, spaceSeen.builtAnewUs)) / static_cast<double>(delta(space.builtAnew, spaceSeen.builtAnew)) : 0.0, delta(space.waiterDropsGpu, spaceSeen.waiterDropsGpu), delta(space.waiterDropsOther, spaceSeen.waiterDropsOther), patched, delta(space.patchedGeneration, spaceSeen.patchedGeneration), delta(space.patchedWaiterDrop, spaceSeen.patchedWaiterDrop), delta(space.patchedImports, spaceSeen.patchedImports), delta(space.patchedGrowth, spaceSeen.patchedGrowth), delta(space.patchedOther, spaceSeen.patchedOther), patched != 0 ? static_cast<double>(delta(space.patchedUs, spaceSeen.patchedUs)) / static_cast<double>(patched) : 0.0, delta(space.patchKeptRegions, spaceSeen.patchKeptRegions), delta(space.patchRebuiltRanges, spaceSeen.patchRebuiltRanges), delta(space.patchMappedRanges, spaceSeen.patchMappedRanges), delta(space.patchAbandoned, spaceSeen.patchAbandoned), delta(space.patchVerified, spaceSeen.patchVerified), delta(space.patchVerifySkipped, spaceSeen.patchVerifySkipped));
    BdaResources::ReportTableMemory();
    BdaResources::ReportArena();
    static StorageTexture::MirrorPublishCounts publishSeen{};
    const auto publish = StorageTexture::MirrorPublishTotals();
    std::string fallbackReasons;
    for (std::size_t reason = 0; reason < StorageTexture::MirrorFallbackReasons; ++reason) {
        const auto count = publish.reasons[reason] - publishSeen.reasons[reason];
        if (count == 0) continue;
        char text[96];
        std::snprintf(text, sizeof(text), "%s%s %llu/%.1f MiB", fallbackReasons.empty() ? "" : ", ", StorageTexture::MirrorFallbackName(static_cast<StorageTexture::MirrorFallback>(reason)), static_cast<unsigned long long>(count), static_cast<double>(publish.reasonBytes[reason] - publishSeen.reasonBytes[reason]) / 1048576.0);
        fallbackReasons += text;
    }
    AgcDriver::ProfilePrint_nid_no_patch("[address] mirror publish (10 s): published %llu (%.1f MiB), skipped unchanged %llu, fallbacks %llu (%s), refreshes %llu%s\n", delta(publish.published, publishSeen.published), static_cast<double>(publish.bytes - publishSeen.bytes) / 1048576.0, delta(publish.skipped, publishSeen.skipped), delta(publish.fallbacks, publishSeen.fallbacks), fallbackReasons.empty() ? "none" : fallbackReasons.c_str(), delta(publish.refreshed, publishSeen.refreshed), StorageTexture::MirrorPublishEnabled() ? "" : " (off)");
    static GuestAllocations::BumpCounts bumpSeen{};
    GuestAllocations::BumpCounts bumps{};
    GuestAllocations::GuestAllocationsBumpCounts_nid_no_patch(&bumps);
    std::string sources;
    std::uint64_t bumpTotal = 0;
    for (std::size_t source = 0; source < GuestAllocations::BumpSources; ++source) {
        const auto count = bumps.bumps[source] - bumpSeen.bumps[source];
        const auto waits = bumps.pinWaits[source] - bumpSeen.pinWaits[source];
        const auto drains = bumps.importDrains[source] - bumpSeen.importDrains[source];
        bumpTotal += count;
        if (count == 0 && waits == 0 && drains == 0) continue;
        char text[160];
        std::snprintf(text, sizeof(text), "%s%s %llu (gpu %llu, pin waits %llu, import drains %llu)", sources.empty() ? "" : ", ", GuestAllocations::BumpSourceNames[source], static_cast<unsigned long long>(count), static_cast<unsigned long long>(bumps.gpu[source] - bumpSeen.gpu[source]), static_cast<unsigned long long>(waits), static_cast<unsigned long long>(drains));
        sources += text;
    }
    AgcDriver::ProfilePrint_nid_no_patch("[space-bumps] (10 s): registry generation moved %llu times by source: %s; generation misses whose changes lie outside the space %llu, over it %llu, unknown (log incomplete, retiring or over %zu spans) %llu; kept by APS5_STABLE_ADDRESS_SPACE %llu (split stage A %llu), verified %llu, verify skipped %llu; pin-waiter calls over spans the space's lease does not pin %llu (drops skipped %llu)%s\n", static_cast<unsigned long long>(bumpTotal), sources.empty() ? "none" : sources.c_str(), delta(space.changesOutside, spaceSeen.changesOutside), delta(space.changesOver, spaceSeen.changesOver), StableSpanLimit, delta(space.changesUnknown, spaceSeen.changesUnknown), delta(space.stableKept, spaceSeen.stableKept), delta(space.stableKeptSplit, spaceSeen.stableKeptSplit), delta(space.stableVerified, spaceSeen.stableVerified), delta(space.stableVerifySkipped, spaceSeen.stableVerifySkipped), delta(space.waiterSpansUnpinned, spaceSeen.waiterSpansUnpinned), delta(space.waiterDropsSkipped, spaceSeen.waiterDropsSkipped), stableAddressSpace.load(std::memory_order_relaxed) ? "" : " (APS5_STABLE_ADDRESS_SPACE off)");
    const auto incremental = IncrementalSpaceCounters();
    if (IncrementalAddressSpace() || incremental.patches != totals.incrementalSeen.patches) {
        const auto& seen = totals.incrementalSeen;
        std::string fallbacks;
        std::uint64_t fallbackTotal = 0;
        for (std::size_t reason = 0; reason < IncrementalFallbacks; ++reason) {
            const auto count = incremental.fallbacks[reason] - seen.fallbacks[reason];
            if (count == 0) continue;
            fallbackTotal += count;
            char text[96];
            std::snprintf(text, sizeof(text), "%s%s %llu", fallbacks.empty() ? "" : ", ", IncrementalFallbackName(static_cast<IncrementalFallback>(reason)), static_cast<unsigned long long>(count));
            fallbacks += text;
        }
        const auto patches = incremental.patches - seen.patches;
        AgcDriver::ProfilePrint_nid_no_patch("[incremental-space] (10 s): %llu patches at %.0f us each (%.0f us of it creating imports), walking %llu ranges, rebuilding %llu, copying %llu list entries, tables kept %llu, retries %llu; kept in place %llu; waiter trims %llu; imports reconciled from the log %llu (%llu checked), whole %llu; import lookups %llu hits / %llu misses; fell back to a full build %llu (%s); verified %llu, MISMATCHED %llu, verify skipped %llu%s\n", delta(incremental.patches, seen.patches), patches != 0 ? static_cast<double>(incremental.patchUs - seen.patchUs) / static_cast<double>(patches) : 0.0, patches != 0 ? static_cast<double>(incremental.importUs - seen.importUs) / static_cast<double>(patches) : 0.0, delta(incremental.rangesWalked, seen.rangesWalked), delta(incremental.rangesRebuilt, seen.rangesRebuilt), delta(incremental.entriesCopied, seen.entriesCopied), delta(incremental.serialsKept, seen.serialsKept), delta(incremental.retries, seen.retries), delta(incremental.keptInPlace, seen.keptInPlace), delta(incremental.waiterTrims, seen.waiterTrims), delta(incremental.reconciledFromLog, seen.reconciledFromLog), delta(incremental.importsChecked, seen.importsChecked), delta(incremental.reconciledWhole, seen.reconciledWhole), delta(incremental.resolutionHits, seen.resolutionHits), delta(incremental.resolutionMisses, seen.resolutionMisses), static_cast<unsigned long long>(fallbackTotal), fallbacks.empty() ? "none" : fallbacks.c_str(), delta(incremental.verified, seen.verified), delta(incremental.mismatched, seen.mismatched), delta(incremental.verifySkipped, seen.verifySkipped), IncrementalAddressSpace() ? "" : " (APS5_INCREMENTAL_ADDRESS_SPACE off)");
        totals.incrementalSeen = incremental;
        if (importRunRemapRetire()) AgcDriver::ProfilePrint_nid_no_patch("[import-runs] (cumulative, APS5_IMPORT_RUN_REMAP_RETIRE): %llu imports over a resident run retired after a guest mapping change over their run\n", static_cast<unsigned long long>(runRemapRetired.load(std::memory_order_relaxed)));
    }
    bumpSeen = bumps;
    publishSeen = publish;
    totals.tableSeen = table;
    totals.spaceSeen = space;
    totals.builds = 0;
    totals.sums = {};
    totals.snapshotsUs = 0;
}

bool GuestBufferMemory::HoldsMirror(const std::shared_ptr<ImageMirror>& mirror) const {
    for (const auto& region : regions) {
        if (region.mirror == mirror) return true;
    }
    return false;
}

bool GuestBufferMemory::EvictMirror(const std::shared_ptr<ImageMirror>& mirror) {
    bool found = false;
    for (auto& region : regions) {
        if (region.mirror == mirror) {
            region.mirror.reset();
            region.hostBacked = !region.writable;
            auto committed = GuestMemory::DescribeCommitted(region.begin, region.end - region.begin);
            if (!committed.whole) {
                region.sparse = true;
                region.backed = std::move(committed.ranges);
            } else {
                region.sparse = false;
                region.backed.clear();
            }
            found = true;
        }
    }
    return found;
}

bool GuestBufferMemory::WasEvicted(std::uint64_t address) const {
    return std::find(evictedRanges.begin(), evictedRanges.end(), address) != evictedRanges.end();
}

void GuestBufferMemory::RecordEvicted(std::uint64_t address) {
    if (!WasEvicted(address)) evictedRanges.push_back(address);
}

namespace {

void stampSpaceUse(HostImports& state, const GuestBufferMemory::AddressSpace& space) {
    const auto stamp = ++state.useCounter;
    static const bool stampOnce = std::getenv("APS5_NO_SPACE_STAMP_ONCE") == nullptr;
    auto& spaceUse = state.spaceUses[space.lineage];
    if (!stampOnce || spaceUse == 0) {
        for (const auto& region : space.base) {
            if (region.direct == nullptr) continue;
            region.direct->lastUse = stamp;
            if (stampOnce) region.direct->spaceSerial = space.lineage;
        }
    }
    spaceUse = stamp;
    if (state.spaceUses.size() > 64) {
        const auto oldest = std::min_element(state.spaceUses.begin(), state.spaceUses.end(), [](const auto& left, const auto& right) { return left.second < right.second; });
        for (auto& [base, entry] : state.imports) {
            if (entry.spaceSerial != oldest->first) continue;
            entry.lastUse = std::max(entry.lastUse, oldest->second);
            entry.spaceSerial = 0;
        }
        state.spaceUses.erase(oldest);
    }
}

std::shared_ptr<const GuestBufferMemory::AddressSpace> unorderedPhantom(const GuestBufferMemory::AddressSpace& source) {
    std::lock_guard lock(source.phantomMutex);
    if (source.phantom != nullptr) return source.phantom;
    auto made = std::make_shared<GuestBufferMemory::AddressSpace>();
    made->generation.store(source.generation.load(std::memory_order_acquire), std::memory_order_relaxed);
    made->importsEpoch = source.importsEpoch;
    made->device = source.device;
    made->serial = source.serial;
    made->lineage = source.lineage;
    made->window = source.window;
    made->mapped = source.mapped;
    made->base = source.base;
    made->mirrored = source.mirrored;
    made->copied = source.copied;
    made->ranges = source.ranges;
    made->directReads = source.directReads;
    source.phantom = made;
    return made;
}

struct PatchUnit {
    std::uint64_t begin;
    std::uint64_t end;
    std::size_t first;
    std::size_t last;
    bool rebuild;
};

std::vector<PatchUnit> patchUnits(const GuestAllocations::Lease& lease, std::uint64_t window) {
    std::vector<PatchUnit> units;
    bool open = false;
    bool openStraddles = false;
    std::uint64_t openBlock = 0;
    for (std::size_t index = 0; index < lease.size(); ++index) {
        const auto& range = *lease[index];
        if (!patchRelevant(range)) {
            open = false;
            continue;
        }
        const auto end = range.address + range.bytes;
        const bool straddles = window != 0 && range.address / window != (end - 1) / window;
        const auto block = window != 0 ? range.address / window : 0;
        if (open && !straddles && !openStraddles && block == openBlock && continuesRun(*lease[index - 1], range)) {
            units.back().last = index;
            units.back().end = end;
            continue;
        }
        units.push_back({range.address, end, index, index, false});
        open = true;
        openStraddles = straddles;
        openBlock = block;
    }
    return units;
}

PatchSpans patchDirt(const std::vector<GuestBufferMemory::AddressSpace::MappedRange>& old, const GuestAllocations::Lease& lease) {
    PatchSpans dirt;
    std::size_t at = 0;
    for (const auto& pointer : lease) {
        const auto& range = *pointer;
        if (!patchRelevant(range)) continue;
        while (at < old.size() && old[at].begin < range.address) {
            dirt.emplace_back(old[at].begin, old[at].end);
            ++at;
        }
        if (at < old.size() && old[at].begin == range.address && !old[at].range.owner_before(pointer) && !pointer.owner_before(old[at].range)) {
            ++at;
            continue;
        }
        dirt.emplace_back(range.address, range.address + range.bytes);
    }
    for (; at < old.size(); ++at) dirt.emplace_back(old[at].begin, old[at].end);
    mergePatchSpans(dirt);
    return dirt;
}

bool patchSpansMeet(const PatchSpans& spans, std::uint64_t begin, std::uint64_t end, std::uint64_t window) {
    auto found = std::lower_bound(spans.begin(), spans.end(), begin, [](const auto& span, std::uint64_t value) { return span.second < value; });
    for (; found != spans.end() && found->first <= end; ++found) {
        if (found->first < end && begin < found->second) return true;
        const auto point = found->second == begin ? begin : end;
        if (window == 0 || point % window != 0) return true;
    }
    return false;
}

template <typename Visit>
void forOutsidePatchSpans(const PatchSpans& spans, std::uint64_t begin, std::uint64_t end, Visit visit) {
    auto found = std::upper_bound(spans.begin(), spans.end(), begin, [](std::uint64_t value, const auto& span) { return value < span.second; });
    auto cursor = begin;
    for (; found != spans.end() && found->first < end && cursor < end; ++found) {
        if (cursor < found->first) visit(cursor, found->first);
        cursor = std::max(cursor, found->second);
    }
    if (cursor < end) visit(cursor, end);
}

struct PatchSegment {
    std::uint64_t begin;
    std::uint64_t end;
    const void* direct;
    const void* mirror;
    bool writable;
    bool sparse;
    std::uint32_t permissions;
    std::uint64_t deviceAddress;
    std::uint64_t tableEnd;
};

std::string patchSegmentDifference(const std::vector<PatchSegment>& patched, const std::vector<PatchSegment>& rebuilt) {
    std::vector<std::uint64_t> edges;
    edges.reserve(2 * (patched.size() + rebuilt.size()));
    for (const auto* list : {&patched, &rebuilt}) {
        for (const auto& segment : *list) {
            edges.push_back(segment.begin);
            edges.push_back(segment.end);
        }
    }
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    std::size_t first = 0;
    std::size_t second = 0;
    char text[256];
    for (std::size_t index = 0; index + 1 < edges.size(); ++index) {
        const auto from = edges[index];
        const auto to = edges[index + 1];
        while (first < patched.size() && patched[first].end <= from) ++first;
        while (second < rebuilt.size() && rebuilt[second].end <= from) ++second;
        const auto* left = first < patched.size() && patched[first].begin <= from ? &patched[first] : nullptr;
        const auto* right = second < rebuilt.size() && rebuilt[second].begin <= from ? &rebuilt[second] : nullptr;
        if (left == nullptr && right == nullptr) continue;
        const char* field = nullptr;
        if (left == nullptr || right == nullptr) field = left == nullptr ? "mapped only by the full rebuild" : "mapped only by the patched space";
        else if (left->direct != right->direct) field = "host import";
        else if (left->mirror != right->mirror) field = "image mirror";
        else if (left->writable != right->writable || left->permissions != right->permissions) field = "permissions";
        else if (left->sparse != right->sparse) field = "sparse backing";
        else if (left->deviceAddress + (from - left->begin) != right->deviceAddress + (from - right->begin)) field = "device address";
        else if (std::max(from, std::min(left->tableEnd, to)) != std::max(from, std::min(right->tableEnd, to))) field = "address table end";
        if (field == nullptr) continue;
        std::snprintf(text, sizeof(text), "a patched address space differs from its full rebuild at 0x%llx+0x%llx: %s", static_cast<unsigned long long>(from), static_cast<unsigned long long>(to - from), field);
        return text;
    }
    return {};
}

}

const char* SplitFallbackName(SplitFallback reason) {
    switch (reason) {
        case SplitFallback::CacheOff: return "space cache off";
        case SplitFallback::NoSpace: return "no cached space";
        case SplitFallback::Device: return "device";
        case SplitFallback::Generation: return "registry generation";
        case SplitFallback::Epoch: return "imports epoch";
        case SplitFallback::Growth: return "import growth due";
        case SplitFallback::HeapRetry: return "heap mirror retry or owed import";
        case SplitFallback::Replaced: return "space replaced";
        case SplitFallback::Missed: return "space refused at commit";
        case SplitFallback::Sparse: return "sparse mirror refresh";
        case SplitFallback::Dissolved: return "space dissolved in stage A";
        case SplitFallback::Threw: return "stage A threw";
        case SplitFallback::Count: break;
    }
    return "unknown";
}

std::shared_ptr<const GuestBufferMemory::AddressSpace> GuestBufferMemory::takeCachedSpace(std::uint64_t generation, std::uint64_t expectedSerial, std::optional<SplitFallback>& refused) {
    auto& spaces = Spaces();
    const bool importable = context.hostImportAlignment != 0;
    auto current = spaces.current.load();
    const auto published = current;
    if (current != nullptr && current->device == context.device) keepStableSpace(*current, generation, expectedSerial != 0);
    if (expectedSerial == 0 && current != nullptr && !current->incremental && current->device == context.device && current->generation.load(std::memory_order_acquire) < generation && spaceGenerationBumpEnabled()) {
        const auto fresh = GuestAllocations::GuestAllocationsAcquire_nid_postfix();
        if (sameAddressRanges(current->lease, fresh)) {
            auto seen = current->generation.load(std::memory_order_acquire);
            while (seen < generation && !current->generation.compare_exchange_weak(seen, generation, std::memory_order_acq_rel, std::memory_order_acquire)) {}
            spaces.bumpedGeneration.fetch_add(1, std::memory_order_relaxed);
        } else {
            spaces.refusedBump.fetch_add(1, std::memory_order_relaxed);
        }
    }
    bool hit = false;
    static const bool patchSpaces = std::getenv("APS5_NO_SPACE_PATCH") == nullptr;
    const auto patchedSpace = [&](HostImports& state, std::shared_ptr<const AddressSpace> old) -> std::shared_ptr<const AddressSpace> {
        if (!patchSpaces || old->incremental) return nullptr;
        if (heapMirrorRetry.load(std::memory_order_relaxed) && !old->heapMirrors.empty()) return nullptr;
        if (importable) refreshImports(context, state, old->lease);
        if (old->generation.load(std::memory_order_acquire) != GuestAllocations::GuestAllocationsGeneration_nid_postfix()) return nullptr;
        auto built = std::make_shared<AddressSpace>();
        std::vector<Region> base(old->base.begin(), old->base.end());
        for (auto& region : base) {
            if (region.direct == nullptr) continue;
            const auto* entry = peekImport(state, region.begin, region.end);
            if (entry == nullptr) return nullptr;
            region.direct = entry;
        }
        AddressSpace::AddressTable table;
        table.reserve(base.size());
        for (const auto& region : base) table.push_back(addressRange(region));
        built->base = AddressSpace::Regions(std::move(base), true);
        built->ranges = std::make_shared<const AddressSpace::AddressTable>(std::move(table));
        built->generation.store(old->generation.load(std::memory_order_acquire), std::memory_order_relaxed);
        built->importsEpoch = state.epoch;
        built->device = old->device;
        built->serial = spaces.serials.fetch_add(1, std::memory_order_relaxed) + 1;
        built->lineage = built->serial;
        built->window = old->window;
        built->lease = old->lease;
        built->mapped = old->mapped;
        built->copied = old->copied;
        built->directReads = old->directReads;
        planSpaceMirrors(*built);
        const auto imported = [&](ImageMirror* mirror) { return importsNow(context, state, old->lease, mirror->base); };
        if (std::any_of(built->heapMirrors.begin(), built->heapMirrors.end(), imported) || std::any_of(built->sparseMirrors.begin(), built->sparseMirrors.end(), imported)) return nullptr;
        for (std::size_t index = 0; index < built->heapRuns.size() && index < old->heapRuns.size(); ++index) built->verified[index].store(old->verified[index].load(std::memory_order_relaxed), std::memory_order_relaxed);
        return built;
    };
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    if (expectedSerial != 0) {
        const auto refusal = current == nullptr || current->serial != expectedSerial ? SplitFallback::Replaced
            : current->device != context.device ? SplitFallback::Device
            : current->generation.load(std::memory_order_acquire) != generation ? SplitFallback::Generation
            : current->importsEpoch != state.epoch ? SplitFallback::Epoch
            : state.growthDue || (state.growthFloor != std::numeric_limits<std::uint64_t>::max() && retiredPinnedReleased.load(std::memory_order_acquire)) ? SplitFallback::Growth
            : state.heapOwedBytes != 0 || heapMirrorRetry.load(std::memory_order_relaxed) ? SplitFallback::HeapRetry
            : SplitFallback::Count;
        if (refusal != SplitFallback::Count) {
            refused = refusal;
            return nullptr;
        }
    }
    const bool retry = heapMirrorRetry.load(std::memory_order_relaxed);
    if (retry) ++state.heapBuilds;
    if (state.heapOwedBytes != 0 && (!retry || state.heapBuilds - state.heapOwedAt >= HeapRetryBuilds || peekImport(state, state.heapOwedBase, state.heapOwedBase + state.heapOwedBytes) != nullptr)) state.heapOwedBytes = 0;
    const auto keeps = [&](ImageMirror* mirror) { return heapMirrorWatched(*mirror) || !importsNow(context, state, current->lease, mirror->base); };
    spaceMiss = SpaceMiss::None;
    if (current == nullptr) {
        const bool dropped = spaces.droppedByWaiter.exchange(false, std::memory_order_relaxed);
        (dropped ? spaces.rebuiltWaiterDrop : spaces.rebuiltFirst).fetch_add(1, std::memory_order_relaxed);
        spaceMiss = dropped ? SpaceMiss::WaiterDrop : SpaceMiss::First;
    } else if (current->device != context.device) {
        spaces.rebuiltDevice.fetch_add(1, std::memory_order_relaxed);
        spaceMiss = SpaceMiss::Device;
    } else if (current->generation != generation) {
        spaces.rebuiltGeneration.fetch_add(1, std::memory_order_relaxed);
        spaceMiss = SpaceMiss::Generation;
    } else if (current->importsEpoch != state.epoch && (current = patchedSpace(state, std::move(current))) == nullptr) {
        spaces.rebuiltEpoch.fetch_add(1, std::memory_order_relaxed);
        spaceMiss = SpaceMiss::Epoch;
    } else if (state.growthDue || (state.growthFloor != std::numeric_limits<std::uint64_t>::max() && retiredPinnedReleased.load(std::memory_order_acquire))) {
        spaces.rebuiltGrowth.fetch_add(1, std::memory_order_relaxed);
        spaceMiss = SpaceMiss::Growth;
    } else if (state.heapOwedBytes != 0 && !state.heapOwedFired && pinnedTotal(state) + state.heapOwedBytes <= effectiveBudget(context, state)) {
        state.heapOwedFired = true;
        spaces.rebuiltGrowth.fetch_add(1, std::memory_order_relaxed);
        spaceMiss = SpaceMiss::Growth;
    } else {
        hit = std::all_of(current->heapMirrors.begin(), current->heapMirrors.end(), keeps) && std::all_of(current->sparseMirrors.begin(), current->sparseMirrors.end(), keeps);
        if (!hit) spaceMiss = SpaceMiss::HeapImport;
    }
    if (hit && retry && state.heapOwedBytes == 0 && state.heapBuilds - state.heapTriedAt >= HeapRetryBuilds) {
        state.heapTriedAt = state.heapBuilds;
        for (auto* mirror : current->heapMirrors) {
            const auto refills = mirror->refills.load(std::memory_order_relaxed);
            const bool hot = refills - mirror->refillsTried >= HeapRetryBuilds / 2;
            mirror->refillsTried = refills;
            if (!hot) continue;
            spaces.heapRetries.fetch_add(1, std::memory_order_relaxed);
            state.heapRetrying = true;
            const bool imported = importsNow(context, state, current->lease, mirror->base);
            state.heapRetrying = false;
            if (imported) {
                spaces.heapRetryImports.fetch_add(1, std::memory_order_relaxed);
                hit = false;
            } else if (state.heapOwedBytes != 0) spaces.heapRetryOwed.fetch_add(1, std::memory_order_relaxed);
            if (!hit || state.heapOwedBytes != 0) break;
        }
        if (hit && current->importsEpoch != state.epoch) hit = false;
        if (!hit) {
            spaces.rebuiltEpoch.fetch_add(1, std::memory_order_relaxed);
            spaceMiss = SpaceMiss::Epoch;
        }
    }
    if (hit && current != published) {
        spaces.patchedEpoch.fetch_add(1, std::memory_order_relaxed);
        auto expected = published;
        spaces.current.compare_exchange_strong(expected, current);
    }
    importFloor = state.useCounter + 1;
    if (!hit) return nullptr;
    stampSpaceUse(state, *current);
    return current;
}

struct GuestBufferMemory::AddressBuild {
    std::vector<RefreshBlock> blocks;
    std::vector<ImageMirror*> heaps;
    std::vector<AddressCopy> copies;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> imported;
    std::vector<char> rebuildRange;
    std::uint64_t cap = addressCopyLimit();
    bool partial = false;
    bool mirrored = false;
    bool profile = false;
    std::chrono::steady_clock::time_point at{};

    void Lap(double& into) {
        if (!profile) return;
        const auto now = std::chrono::steady_clock::now();
        into += std::chrono::duration<double, std::micro>(now - at).count();
        at = now;
    }
};

void GuestBufferMemory::buildLeasedRanges(AddressBuild& build) {
    const bool importable = context.hostImportAlignment != 0;
    auto& timing = ThreadAddressTiming();
    auto& blocks = build.blocks;
    auto& copies = build.copies;
    auto& imported = build.imported;
    auto& mirrored = build.mirrored;
    const auto cap = build.cap;
    std::size_t leaseIndex = 0;
    const HostImport* covering = nullptr;
    std::uint64_t coveredBegin = 0;
    std::uint64_t coveredEnd = 0;
    std::uint64_t copiedBytes = 0;
    for (const auto& range : lease) {
        const auto leased = leaseIndex++;
        if (!range->HostReadable() || !range->gpu) continue;
        if (build.partial && build.rebuildRange[leased] == 0) continue;
        validate(range->address, range->bytes);
        Region region{range->address, range->address + range->bytes, range->HostWritable(), {}, nullptr};
        const HostImport* entry = nullptr;
        bool overBudget = false;
        std::vector<ImportPiece> pieces;
        const auto limit = importMaxBytes.load(std::memory_order_relaxed);
        if (importable && covering != nullptr && range->address >= coveredBegin && range->address + range->bytes <= coveredEnd) {
            entry = covering;
        } else if (importable && limit != 0 && range->bytes > limit) {
            auto& state = Imports();
            std::lock_guard lock(state.mutex);
            pieces = importPieces(context, state, *range, lease);
        } else if (importable) {
            auto& state = Imports();
            std::lock_guard lock(state.mutex);
            const auto refusals = state.budgetRefusals;
            entry = importAllocation(context, state, range->address, lease, ImportRequester::Build, 0, false);
            overBudget = state.budgetRefusals != refusals;
            covering = entry;
            if (entry != nullptr) {
                coveredBegin = entry->base;
                coveredEnd = entry->base + entry->bytes;
            }
        }
        if (importable && mirrorsEnabled() && entry == nullptr && pieces.empty()) {
            auto& state = Imports();
            std::lock_guard lock(state.mutex);
            pieces = budgetedImportPieces(context, state, *range, lease);
        }
        build.Lap(timing.importsUs);
        if (!pieces.empty()) {
            const auto firstImported = imported.size();
            for (const auto& piece : pieces) if (piece.entry != nullptr) imported.emplace_back(piece.begin, piece.end);
            releaseImportedMirrors(context, std::span(imported).subspan(firstImported));
            for (const auto& piece : pieces) {
                Region part{piece.begin, piece.end, range->HostWritable(), {}, nullptr};
                if (piece.entry != nullptr) {
                    part.hostBacked = true;
                    part.direct = piece.entry;
                } else {
                    part.mirror = acquireMirror(context, range, blocks, true, piece.begin, piece.end - piece.begin);
                    build.Lap(timing.mirrorsUs);
                    Require(part.mirror != nullptr, "a partial heap import has no mirror for its remaining bytes");
                    mirrored = true;
                    if (part.mirror->sparse) {
                        part.sparse = true;
                        part.backed = part.mirror->committed;
                    }
                }
                regions.push_back(std::move(part));
            }
            continue;
        }
        if (entry != nullptr) {
            region.hostBacked = true;
            region.direct = entry;
            regions.push_back(std::move(region));
            imported.emplace_back(range->address, range->address + range->bytes);
            continue;
        }
        if (mirrorsEnabled() && !WasEvicted(range->address)) {
            region.mirror = acquireMirror(context, range, blocks, range->releasable);
            build.Lap(timing.mirrorsUs);
            if (region.mirror != nullptr) {
                mirrored = true;
                if (region.mirror->sparse) {
                    region.sparse = true;
                    region.backed = region.mirror->committed;
                }
                regions.push_back(std::move(region));
                continue;
            }
        }
        if (profileAddressSpace()) {
            const auto reason = !importable ? 0u : overBudget ? 1u : !mirrorsEnabled() ? 2u : WasEvicted(range->address) ? 3u : 4u;
            std::uint32_t importCause = 0;
            std::uint32_t mirrorCause = 0;
            if (reason == 4u) {
                const auto alignment = context.hostImportAlignment;
                bool importFailed = false;
                {
                    auto& state = Imports();
                    std::lock_guard lock(state.mutex);
                    importFailed = state.failed.contains(range->address);
                }
                importCause = range->address % alignment != 0 || range->bytes % alignment != 0 ? 1u : importFailed ? 2u : 0u;
                bool mirrorFailed = false;
                {
                    auto& mirrors = Mirrors();
                    std::lock_guard lock(mirrors.mutex);
                    mirrorFailed = mirrors.failed.contains(range->address);
                }
                mirrorCause = !GuestMemory::Accessible(reinterpret_cast<const void*>(range->address), range->bytes, range->HostWritable() && !range->releasable) ? 1u : mirrorFailed ? 2u : 0u;
            }
            noteSpaceCopied(reason, range->bytes, range->HostWritable(), importCause, mirrorCause);
        }
        addCopiedRange({range->address, range->address + range->bytes, range->HostWritable()});
        const auto& copied = regions.back();
        std::uint64_t committed = copied.end - copied.begin;
        if (copied.sparse) {
            committed = 0;
            for (const auto& [first, last] : copied.backed) committed += last - first;
        }
        if (overBudget && copiedBytes + committed > cap) {
            auto& state = Imports();
            std::lock_guard lock(state.mutex);
            {
                const MirrorsYield yield(state, state.buildFloor);
                entry = importAllocation(context, state, range->address, lease, ImportRequester::Build, 0, true);
            }
            if (entry != nullptr) {
                covering = entry;
                coveredBegin = entry->base;
                coveredEnd = entry->base + entry->bytes;
            }
            static auto lastReport = std::chrono::steady_clock::now() - std::chrono::seconds(60);
            if (entry != nullptr && std::chrono::steady_clock::now() - lastReport > std::chrono::seconds(10)) {
                lastReport = std::chrono::steady_clock::now();
                std::fprintf(stderr, "[gpu] host import budget: 0x%llx+0x%llx imported by evicting idle imports, as copying it would pass APS5_ADDRESS_COPY_MAX_MIB\n", static_cast<unsigned long long>(range->address), static_cast<unsigned long long>(range->bytes));
            }
        }
        if (entry != nullptr) {
            regions.pop_back();
            region.hostBacked = true;
            region.direct = entry;
            regions.push_back(std::move(region));
            imported.emplace_back(range->address, range->address + range->bytes);
            continue;
        }
        copiedBytes += committed;
        const char* reason = !mirrorsEnabled() ? "mirrors disabled by APS5_NO_LEASE_MIRROR" : copied.sparse ? "unreadable pages" : !range->releasable ? "image mirror refused" : nullptr;
        copies.push_back({copied.begin, copied.end, committed, reason, reason == nullptr, overBudget});
    }
}

void GuestBufferMemory::mergeAdjacentRegions() {
    std::size_t kept = 0;
    for (std::size_t index = 0; index < regions.size(); ++index) {
        auto& region = regions[index];
        if (kept != 0) {
            auto& previous = regions[kept - 1];
            if (region.direct != nullptr && previous.direct == region.direct && previous.end == region.begin && previous.writable == region.writable && region.mirror == nullptr && previous.mirror == nullptr && !region.sparse && !previous.sparse && region.end <= region.direct->base + region.direct->bytes) {
                previous.end = region.end;
                continue;
            }
        }
        if (kept != index) regions[kept] = std::move(region);
        ++kept;
    }
    regions.erase(regions.begin() + static_cast<std::ptrdiff_t>(kept), regions.end());
}

void countAddressCopies(std::vector<AddressCopy> copies, std::uint64_t cap) {
    if (!copies.empty()) {
        std::uint64_t copied = 0;
        for (const auto& copy : copies) copied += copy.committed;
        AddressCopyCounters::ThisThread().Count(copied);
    }
    if (const auto overflow = AddressCopyOverflow(std::move(copies), cap); !overflow.empty()) {
        std::fprintf(stderr, "FATAL: %s\n", overflow.c_str());
        std::fflush(stderr);
        std::abort();
    }
}

void verifyPatchedSpace(const GuestBufferMemory::AddressSpace& patched, const GuestBufferMemory::AddressSpace& rebuilt, const GuestAllocations::Lease& lease) {
    auto& stats = Incremental();
    const auto generation = rebuilt.generation.load(std::memory_order_acquire);
    if (patched.generation.load(std::memory_order_acquire) != generation || patched.importsEpoch != rebuilt.importsEpoch || !patched.omitted.empty() || !rebuilt.omitted.empty() || GuestAllocations::GuestAllocationsGeneration_nid_postfix() != generation) {
        stats.verifySkipped.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const auto segments = [](const GuestBufferMemory::AddressSpace& space) {
        std::vector<PatchSegment> out;
        out.reserve(space.base.size());
        std::size_t index = 0;
        for (const auto& region : space.base) {
            const auto& table = (*space.ranges)[index++];
            out.push_back({region.begin, region.end, region.direct, region.mirror.get(), region.writable, region.sparse, table.permissions, table.deviceAddress, table.end});
        }
        return out;
    };
    std::string difference;
    if (!sameLeasedRanges(patched.leased, lease)) difference = "a patched address space does not lease the registry's GPU ranges";
    else if (patched.ranges->size() != patched.base.size()) difference = "a patched address space has a table of another size than its regions";
    else if (!std::equal(patched.copied.begin(), patched.copied.end(), rebuilt.copied.begin(), rebuilt.copied.end(), [](const auto& left, const auto& right) { return left.begin == right.begin && left.end == right.end && left.writable == right.writable; })) difference = "a patched address space copies other ranges than its full rebuild";
    else difference = patchSegmentDifference(segments(patched), segments(rebuilt));
    if (difference.empty()) {
        stats.verified.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    stats.mismatched.fetch_add(1, std::memory_order_relaxed);
    std::fprintf(stderr, "[incremental-space] MISMATCH: %s; the full rebuild is used (APS5_VERIFY_INCREMENTAL_ADDRESS_SPACE)\n", difference.c_str());
}

std::shared_ptr<const GuestBufferMemory::AddressSpace> GuestBufferMemory::patchIncrementally(const std::shared_ptr<const AddressSpace>& from, AddressBuild& build) {
    auto& stats = Incremental();
    const auto& base = from->base;
    const auto window = from->window;
    const auto firstRegion = [&](std::uint64_t address) {
        return static_cast<std::size_t>(std::partition_point(base.begin(), base.end(), [address](const Region& region) { return region.end <= address; }) - base.begin());
    };
    const auto overBase = [&](std::uint64_t begin, std::uint64_t end) {
        const auto index = firstRegion(begin);
        return index < base.size() && base[index].begin < end;
    };
    const auto discard = [&] {
        compareBlocks(build.blocks);
        build.blocks.clear();
        build.heaps.clear();
        build.copies.clear();
        build.imported.clear();
        build.mirrored = false;
        regions.clear();
        lease.clear();
    };
    const auto fail = [&](IncrementalFallback reason) {
        discard();
        evictedRanges.clear();
        countFallback(reason);
        return std::shared_ptr<const AddressSpace>{};
    };
    for (int attempt = 0; attempt < 4; ++attempt) {
        if (attempt != 0) stats.retries.fetch_add(1, std::memory_order_relaxed);
        PatchSpans seeds;
        std::uint64_t epoch = 0;
        {
            auto& state = Imports();
            std::lock_guard lock(state.mutex);
            if (importsStale(context, state) && !reconcileLoggedImports(context, state)) return fail(IncrementalFallback::Reconcile);
            if (importFloor == 0) importFloor = state.useCounter + 1;
            state.buildFloor = importFloor;
            promoteGrowth(context, state, {});
            const auto used = state.spaceUses.find(from->lineage);
            if (used != state.spaceUses.end()) {
                used->second = ++state.useCounter;
            } else {
                state.spaceUses.emplace(from->lineage, ++state.useCounter);
                for (const auto& region : base) {
                    const auto* entry = region.direct != nullptr ? peekImport(state, region.begin, region.end) : nullptr;
                    if (entry == nullptr) continue;
                    entry->lastUse = state.useCounter;
                    entry->spaceSerial = from->lineage;
                }
            }
            const bool logged = forRetiredSince(state, from->importsEpoch, [&](std::uint64_t begin, std::uint64_t end) {
                if (overBase(begin, end)) seeds.emplace_back(begin, end);
            });
            if (!logged) return fail(IncrementalFallback::ImportLog);
            epoch = state.epoch;
        }
        for (const auto& range : from->copied) seeds.emplace_back(range.begin, range.end);
        {
            auto& mirrors = Mirrors();
            std::lock_guard lock(mirrors.mutex);
            base.VisitMarked([&](std::size_t, const Region& region) {
                const auto found = mirrors.entries.find(region.mirror->base);
                if (region.mirror->heap || region.mirror->sparse || mirrors.device != context.device || found == mirrors.entries.end() || found->second != region.mirror || mirrors.failed.contains(region.mirror->base)) seeds.emplace_back(region.begin, region.end);
            });
        }
        mergePatchSpans(seeds);
        auto around = seeds;
        around.insert(around.end(), from->omitted.begin(), from->omitted.end());
        alignPatchSpans(around, window);
        const auto since = from->generation.load(std::memory_order_acquire);
        GuestAllocations::RegistryDelta delta;
        LeasedDifference difference;
        PatchSpans scope;
        bool settled = false;
        for (int round = 0; round < 16 && !settled; ++round) {
            const auto status = GuestAllocations::GuestAllocationsDelta_nid_no_patch(since, around, StableSpanLimit, delta);
            if (status != GuestAllocations::DeltaStatus::Complete) return fail(status == GuestAllocations::DeltaStatus::Truncated ? IncrementalFallback::LogTruncated : IncrementalFallback::SpanLimit);
            stats.rangesWalked.fetch_add(delta.ranges.size(), std::memory_order_relaxed);
            auto changed = delta.changed;
            changed.insert(changed.end(), from->omitted.begin(), from->omitted.end());
            mergePatchSpans(changed);
            difference = leasedDifference(from->leased, delta.ranges, changed);
            scope = seeds;
            scope.insert(scope.end(), difference.spans.begin(), difference.spans.end());
            alignPatchSpans(scope, window);
            for (bool grown = true; grown;) {
                grown = false;
                PatchSpans wider;
                for (const auto& span : scope) {
                    const auto widen = [&](std::uint64_t begin, std::uint64_t end) {
                        if (begin < span.first || end > span.second) wider.emplace_back(begin, end);
                    };
                    const auto first = firstRegion(span.first);
                    if (first < base.size() && base[first].begin < span.second) widen(base[first].begin, base[first].end);
                    const auto last = firstRegion(span.second);
                    if (last < base.size() && base[last].begin < span.second) widen(base[last].begin, base[last].end);
                    for (const auto address : {span.first, span.second}) {
                        const auto found = std::partition_point(delta.ranges.begin(), delta.ranges.end(), [address](const auto& range) { return range->address + range->bytes <= address; });
                        if (found != delta.ranges.end() && (*found)->address < span.second && patchRelevant(**found)) widen((*found)->address, (*found)->address + (*found)->bytes);
                    }
                }
                if (wider.empty()) break;
                scope.insert(scope.end(), wider.begin(), wider.end());
                alignPatchSpans(scope, window);
                grown = true;
            }
            auto covered = delta.changed;
            covered.insert(covered.end(), around.begin(), around.end());
            mergePatchSpans(covered);
            settled = patchSpansCover(covered, scope);
            if (settled) break;
            around.insert(around.end(), scope.begin(), scope.end());
            mergePatchSpans(around);
        }
        if (!settled) return fail(IncrementalFallback::Unsettled);
        build.Lap(ThreadAddressTiming().leaseUs);
        lease = delta.ranges;
        std::uint64_t rebuilt = 0;
        build.partial = true;
        build.rebuildRange.assign(lease.size(), 0);
        for (std::size_t index = 0; index < lease.size(); ++index) {
            const auto& range = *lease[index];
            if (!patchRelevant(range) || !patchSpansOverlap(scope, range.address, range.address + range.bytes)) continue;
            build.rebuildRange[index] = 1;
            ++rebuilt;
        }
        base.VisitMarked([&](std::size_t, const Region& region) {
            if (!region.mirror->writable || region.mirror->heap || patchSpansOverlap(scope, region.begin, region.end)) return;
            if (prepareRefresh(*region.mirror, region.begin, region.end - region.begin)) appendBlocks(build.blocks, *region.mirror, region.begin, region.end - region.begin);
        });
        build.Lap(ThreadAddressTiming().mirrorsUs);
        try {
            buildLeasedRanges(build);
        } catch (const std::runtime_error&) {
            if (from->heapMirrors.empty() && from->sparseMirrors.empty()) throw;
            return fail(IncrementalFallback::MirrorPressure);
        }
        releaseImportedMirrors(context, build.imported);
        if (!evictedRanges.empty()) return fail(IncrementalFallback::Evicted);
        const auto newlyCopied = [&](const Region& region) {
            if (region.direct != nullptr || region.mirror != nullptr) return false;
            return std::none_of(from->copied.begin(), from->copied.end(), [&](const CopiedRange& range) { return range.begin <= region.begin && region.end <= range.end; });
        };
        if ((!from->heapMirrors.empty() || !from->sparseMirrors.empty()) && std::any_of(regions.begin(), regions.end(), newlyCopied)) return fail(IncrementalFallback::MirrorPressure);
        for (const auto& region : regions) {
            if (region.mirror != nullptr && region.mirror->heap && !region.mirror->sparse) build.heaps.push_back(region.mirror.get());
        }
        mergeAdjacentRegions();
        std::vector<Region> items;
        std::vector<Region> extras;
        AddressSpace::AddressTable table;
        std::vector<AddressSpace::Regions::Edit> edits;
        bool sameTable = from->copied.empty();
        bool sameReads = true;
        std::uint64_t importsStand = 0;
        {
            auto& state = Imports();
            std::lock_guard lock(state.mutex);
            bool stand = state.device == context.device;
            stand = stand && forRetiredSince(state, epoch, [&](std::uint64_t begin, std::uint64_t end) {
                auto index = firstRegion(begin);
                for (; stand && index < base.size() && base[index].begin < end; ++index) stand = patchSpansOverlap(scope, base[index].begin, base[index].end);
            }) && stand;
            stand = stand && std::all_of(regions.begin(), regions.end(), [&](const Region& region) { return region.direct == nullptr || peekImport(state, region.begin, region.end) == region.direct; });
            if (!stand) {
                importsStand = 0;
            } else {
                importsStand = state.epoch;
                for (auto& region : regions) {
                    if (region.direct == nullptr && region.mirror == nullptr) {
                        extras.push_back(std::move(region));
                        continue;
                    }
                    table.push_back(addressRange(region));
                    items.push_back(std::move(region));
                }
                const auto stamp = ++state.useCounter;
                auto& spaceUse = state.spaceUses[from->lineage];
                std::size_t next = 0;
                for (const auto& [begin, end] : scope) {
                    const auto first = firstRegion(begin);
                    auto last = first;
                    const auto from0 = next;
                    while (next < items.size() && items[next].begin < end) ++next;
                    for (; last < base.size() && base[last].begin < end; ++last) {
                        const auto* entry = peekImport(state, base[last].begin, base[last].end);
                        if (entry == nullptr || entry->spaceSerial != from->lineage) continue;
                        entry->lastUse = std::max(entry->lastUse, spaceUse);
                        entry->spaceSerial = 0;
                    }
                    sameReads = sameReads && last - first == next - from0;
                    for (std::size_t index = 0; sameReads && index < last - first; ++index) {
                        const auto& old = base[first + index];
                        const auto& item = items[from0 + index];
                        sameReads = old.begin == item.begin && old.end == item.end && (old.direct != nullptr) == (item.direct != nullptr);
                    }
                    sameTable = sameTable && sameReads;
                    for (std::size_t index = 0; sameTable && index < last - first; ++index) {
                        sameTable = base[first + index].mirror == items[from0 + index].mirror && std::memcmp(&(*from->ranges)[first + index], &table[from0 + index], sizeof(table.front())) == 0;
                    }
                    if (first != last || from0 != next) edits.push_back({first, last, from0, next});
                }
                for (const auto& item : items) {
                    if (item.direct == nullptr) continue;
                    item.direct->lastUse = stamp;
                    item.direct->spaceSerial = from->lineage;
                }
                spaceUse = stamp;
            }
        }
        if (importsStand == 0) {
            discard();
            continue;
        }
        sameTable = sameTable && extras.empty();
        countAddressCopies(std::move(build.copies), build.cap);
        build.copies.clear();
        build.imported.clear();
        auto built = std::make_shared<AddressSpace>();
        built->generation.store(delta.generation, std::memory_order_relaxed);
        built->importsEpoch = importsStand;
        built->device = context.device;
        built->incremental = true;
        built->lineage = from->lineage;
        built->window = window;
        std::size_t copied = 0;
        built->leased = difference.edits.empty() ? from->leased : from->leased.Edited(difference.edits, difference.items, &copied);
        built->pin = delta.pin;
        built->omitted = delta.retiring;
        for (const auto& region : extras) built->copied.push_back({region.begin, region.end, region.writable});
        if (sameTable) {
            built->serial = from->serial;
            built->ranges = from->ranges;
            stats.serialsKept.fetch_add(1, std::memory_order_relaxed);
        } else {
            built->serial = Spaces().serials.fetch_add(1, std::memory_order_relaxed) + 1;
            AddressSpace::AddressTable joined;
            joined.reserve(from->ranges->size() + table.size());
            auto at = from->ranges->begin();
            for (const auto& edit : edits) {
                joined.insert(joined.end(), at, from->ranges->begin() + static_cast<std::ptrdiff_t>(edit.first));
                joined.insert(joined.end(), table.begin() + static_cast<std::ptrdiff_t>(edit.from), table.begin() + static_cast<std::ptrdiff_t>(edit.to));
                at = from->ranges->begin() + static_cast<std::ptrdiff_t>(edit.last);
            }
            joined.insert(joined.end(), at, from->ranges->end());
            built->ranges = std::make_shared<const AddressSpace::AddressTable>(std::move(joined));
        }
        built->base = edits.empty() ? from->base : from->base.Edited(edits, items, &copied);
        planSpaceMirrors(*built);
        if (sameReads) {
            built->directReads = from->directReads;
        } else {
            auto reads = std::make_shared<Recorder::ReadList>();
            reads->reserve(built->ranges->size());
            std::size_t next = 0;
            const auto append = [&](std::size_t limit) {
                for (; next < limit; ++next) reads->emplace_back((*built->ranges)[next].begin, (*built->ranges)[next].end);
            };
            built->base.VisitMarked([&](std::size_t index, const Region&) {
                append(index);
                next = index + 1;
            });
            append(built->ranges->size());
            if (Recorder::ValidReadList(*reads)) built->directReads = std::move(reads);
        }
        build.mirrored = built->mirrored;
        regions = std::move(extras);
        lease.clear();
        stats.rangesRebuilt.fetch_add(rebuilt, std::memory_order_relaxed);
        stats.entriesCopied.fetch_add(copied, std::memory_order_relaxed);
        build.Lap(ThreadAddressTiming().importsUs);
        return built;
    }
    return fail(IncrementalFallback::Unsettled);
}
void GuestBufferMemory::AcquireRegistered() {
    struct BuildingScope {
        explicit BuildingScope(GuestBufferMemory* self) {
            buildingBufferMemory = self;
            self->mirrorPublishes.clear();
            publishing = &self->mirrorPublishes;
        }
        ~BuildingScope() {
            buildingBufferMemory = nullptr;
            buildingBlocks = nullptr;
            publishing = nullptr;
        }
    };
    const BuildingScope buildingScope(this);
    Require(!uploaded && regions.empty() && lease.empty() && space == nullptr, "guest allocation lease must precede resource registration");
    ensurePinWaiter();
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    auto& timing = ThreadAddressTiming();
    const auto lap = [&](double& into, std::chrono::steady_clock::time_point& from) {
        if (!profile) return;
        const auto now = std::chrono::steady_clock::now();
        into += std::chrono::duration<double, std::micro>(now - from).count();
        from = now;
    };
    AddressBuild build;
    build.profile = profile;
    auto& at = build.at;
    if (profile) at = std::chrono::steady_clock::now();
    const bool importable = context.hostImportAlignment != 0;
    // APS5_NO_SORTED_SNAPSHOT_LOOKUP=1: AddSnapshot scans the regions as before instead of searching.
    static const bool sortedLookup = std::getenv("APS5_NO_SORTED_SNAPSHOT_LOOKUP") == nullptr;
    auto& blocks = build.blocks;
    buildingBlocks = &blocks;
    auto& heaps = build.heaps;
    auto& mirrored = build.mirrored;
    bool served = false;
    bool spliced = false;
    bool patched = false;
    auto& spaces = Spaces();
    struct BuiltAnewTimer {
        const bool& served;
        const bool& spliced;
        const bool& patched;
        std::chrono::steady_clock::time_point start;
        bool on;
        ~BuiltAnewTimer() {
            if (!on || served || spliced) return;
            auto& cache = Spaces();
            const auto us = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count());
            if (patched) {
                cache.patchedUs.fetch_add(us, std::memory_order_relaxed);
                return;
            }
            cache.builtAnew.fetch_add(1, std::memory_order_relaxed);
            cache.builtAnewUs.fetch_add(us, std::memory_order_relaxed);
        }
    } builtAnewTimer{served, spliced, patched, profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}, profile};
    // Read before the lease below is acquired: a mutation ending in between leaves the space
    // stale by its generation, never newer than it (see AddressSpace).
    const auto generation = GuestAllocations::GuestAllocationsGeneration_nid_postfix();
    std::shared_ptr<const AddressSpace> patchFrom;
    if (addressSpaceCacheEnabled()) {
        std::optional<SplitFallback> refused;
        auto current = takeCachedSpace(generation, 0, refused);
        bool hit = current != nullptr;
        if (hit) {
            for (auto* mirror : current->sparseMirrors) {
                if (refreshSparseMirror(*mirror, blocks)) continue;
                hit = false;
                blocks.clear();
                spaceMiss = SpaceMiss::Sparse;
                patchFrom = current;
                spaces.current.compare_exchange_strong(current, std::shared_ptr<const AddressSpace>{});
                break;
            }
        }
        if (hit) {
            spaces.hits.fetch_add(1, std::memory_order_relaxed);
            ensureRetention();
            space = std::move(current);
            lap(timing.leaseUs, at);
            for (const auto& range : space->copied) addCopiedRange(range);
            regionsSorted = sortedLookup;
            lap(timing.importsUs, at);
            // Writable mirrors are compared with guest memory per build, as acquireMirror does for
            // an existing mirror. The preparation may wait for recorded work, whose completions can
            // retire an import the space's regions point at: UploadFinish re-checks the epoch
            // before any of them is dereferenced.
            served = true;
            mirrored = space->mirrored;
            for (const auto index : space->writableMirrors) {
                const auto& region = space->base[index];
                if (prepareRefresh(*region.mirror, region.begin, region.end - region.begin)) appendBlocks(blocks, *region.mirror, region.begin, region.end - region.begin);
            }
            lap(timing.mirrorsUs, at);
        }
    }
    const bool patchable = space == nullptr && addressSpaceCacheEnabled() && patchAddressSpace.load(std::memory_order_relaxed) && evictedRanges.empty() && !heapMirrorRetry.load(std::memory_order_relaxed) && spaceMiss != SpaceMiss::None && spaceMiss != SpaceMiss::Device;
    std::shared_ptr<const AddressSpace> candidate;
    const bool incremental = space == nullptr && addressSpaceCacheEnabled() && IncrementalAddressSpace() && importable;
    if (incremental) {
        auto from = patchFrom;
        if (from == nullptr) from = spaces.current.load();
        if (from == nullptr) from = spaces.remnant.load();
        const auto window = importWindow.load(std::memory_order_relaxed);
        const auto refusal = from == nullptr ? IncrementalFallback::NoSpace
            : !from->incremental ? IncrementalFallback::Form
            : from->device != context.device ? IncrementalFallback::Device
            : window == 0 || from->window != window ? IncrementalFallback::Window
            : heapMirrorRetry.load(std::memory_order_relaxed) ? IncrementalFallback::HeapRetry
            : !evictedRanges.empty() ? IncrementalFallback::Evicted
            : IncrementalFallback::Count;
        if (refusal != IncrementalFallback::Count) {
            countFallback(refusal);
        } else {
            const auto start = std::chrono::steady_clock::now();
            const auto creationStart = importCreation;
            candidate = patchIncrementally(from, build);
            if (candidate != nullptr) {
                Incremental().patches.fetch_add(1, std::memory_order_relaxed);
                Incremental().patchUs.fetch_add(static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count()), std::memory_order_relaxed);
                Incremental().importUs.fetch_add(static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(importCreation - creationStart).count()), std::memory_order_relaxed);
            }
        }
        from.reset();
        patchFrom.reset();
        if (candidate != nullptr && verifyIncrementalTurn()) {
            compareBlocks(blocks);
            blocks.clear();
            heaps.clear();
            regions.clear();
            mirrored = false;
        } else if (candidate != nullptr) {
            ensureRetention();
            space = std::exchange(candidate, nullptr);
            spliced = true;
            regionsSorted = sortedLookup;
            publishSpace(space, static_cast<std::uint8_t>(spaceMiss));
            spaces.droppedByWaiter.store(false, std::memory_order_relaxed);
        }
    }
    if (!patchable || incremental) patchFrom.reset();
    if (space == nullptr) {
        GuestAllocations::Spans omitted;
        GuestAllocations::Lease pin;
        if (incremental) GuestAllocations::GuestAllocationsRetiring_nid_no_patch(omitted, pin);
        // Pending GPU results in these ranges are stored when Upload prepares each region.
        lease = GuestAllocations::GuestAllocationsAcquire_nid_postfix();
        lap(timing.leaseUs, at);
        if (patchable && !incremental) {
            if (patchFrom == nullptr) patchFrom = spaces.current.load();
            if (patchFrom == nullptr) patchFrom = spaces.remnant.load();
            if (patchFrom != nullptr && (patchFrom->device != context.device || patchFrom->incremental)) patchFrom.reset();
        }
        bool patching = patchFrom != nullptr;
        bool verifying = false;
        if (patching) {
            const auto every = verifyPatchAddressSpace.load(std::memory_order_relaxed);
            verifying = every != 0 && (spaces.patchSerials.fetch_add(1, std::memory_order_relaxed) + 1) % every == 0;
        }
        std::vector<PatchUnit> units;
        PatchSpans dirt;
        std::vector<char> alive;
        std::vector<const HostImport*> resolved;
        std::vector<Region> keptRegions;
        std::vector<char> rebuildRange;
        std::size_t mappedRanges = 0;
        std::size_t rebuiltRanges = 0;
        const auto window = importWindow.load(std::memory_order_relaxed);
        const auto firstRegion = [&](std::uint64_t address) {
            const auto& base = patchFrom->base;
            return static_cast<std::size_t>(std::upper_bound(base.begin(), base.end(), address, [](std::uint64_t value, const Region& region) { return value < region.end; }) - base.begin());
        };
        const auto firstUnit = [&](std::uint64_t address) {
            return std::upper_bound(units.begin(), units.end(), address, [](std::uint64_t value, const PatchUnit& unit) { return value < unit.end; });
        };
        const auto rebuildOver = [&](std::uint64_t begin, std::uint64_t end) {
            for (auto unit = firstUnit(begin); unit != units.end() && unit->begin < end; ++unit) unit->rebuild = true;
        };
        const auto dropRegion = [&](std::size_t index) {
            alive[index] = 0;
            rebuildOver(patchFrom->base[index].begin, patchFrom->base[index].end);
        };
        const auto settle = [&] {
            const auto& base = patchFrom->base;
            for (int round = 0; round < 8; ++round) {
                bool changed = false;
                for (std::size_t index = 0; index < base.size(); ++index) {
                    if (!alive[index]) continue;
                    const auto& region = base[index];
                    bool drop = patchSpansOverlap(dirt, region.begin, region.end);
                    if (!drop) {
                        auto reached = region.begin;
                        for (auto unit = firstUnit(region.begin); unit != units.end() && unit->begin <= reached && reached < region.end && !unit->rebuild; ++unit) reached = unit->end;
                        drop = reached < region.end;
                    }
                    if (!drop) continue;
                    dropRegion(index);
                    changed = true;
                }
                for (auto& unit : units) {
                    if (unit.rebuild) continue;
                    auto reached = unit.begin;
                    for (auto index = firstRegion(unit.begin); index < base.size() && base[index].begin <= reached && reached < unit.end && alive[index]; ++index) reached = std::max(reached, base[index].end);
                    if (reached >= unit.end) continue;
                    unit.rebuild = true;
                    changed = true;
                }
                if (!changed) return true;
            }
            return false;
        };
        if (patching) {
            units = patchUnits(lease, window);
            dirt = patchDirt(patchFrom->mapped, lease);
            for (const auto& copiedRange : patchFrom->copied) dirt.emplace_back(copiedRange.begin, copiedRange.end);
            mergePatchSpans(dirt);
            for (auto& unit : units) unit.rebuild = patchSpansMeet(dirt, unit.begin, unit.end, window);
            alive.assign(patchFrom->base.size(), 1);
            resolved.assign(patchFrom->base.size(), nullptr);
            for (std::size_t index = 0; index < patchFrom->base.size(); ++index) {
                const auto& mirror = patchFrom->base[index].mirror;
                if (mirror != nullptr && (mirror->heap || mirror->sparse)) dropRegion(index);
            }
            patching = settle();
        }
        {
            auto& state = Imports();
            std::lock_guard lock(state.mutex);
            if (importable) refreshImports(context, state, lease);
            if (importFloor == 0) importFloor = state.useCounter + 1;
            state.buildFloor = importFloor;
            if (importable) promoteGrowth(context, state, lease);
            if (patching) {
                const auto& base = patchFrom->base;
                for (bool dropped = true; patching && dropped;) {
                    dropped = false;
                    for (std::size_t index = 0; index < base.size(); ++index) {
                        if (!alive[index] || base[index].direct == nullptr) continue;
                        resolved[index] = peekImport(state, base[index].begin, base[index].end);
                        if (resolved[index] != nullptr) continue;
                        dropRegion(index);
                        dropped = true;
                    }
                    if (dropped) patching = settle();
                }
                if (patching) {
                    for (std::size_t index = 0; index < base.size(); ++index) {
                        if (alive[index] && resolved[index] != nullptr) resolved[index]->lastUse = ++state.useCounter;
                    }
                }
            }
            // Taken before the pass: the imports it takes are the registry's ones (just reconciled, so
            // none is retired by a make below), and a mirror's preparation may sync the recorder, whose
            // completions can retire an import already taken; that moves the epoch, and Upload then
            // re-checks every pointer instead of trusting it.
            importsEpoch = state.epoch;
        }
        if (patching) {
            const auto& base = patchFrom->base;
            {
                auto& mirrors = Mirrors();
                std::lock_guard lock(mirrors.mutex);
                for (std::size_t index = 0; index < base.size(); ++index) {
                    if (!alive[index] || base[index].mirror == nullptr) continue;
                    const auto found = mirrors.entries.find(base[index].mirror->base);
                    if (mirrors.device != context.device || found == mirrors.entries.end() || found->second != base[index].mirror || mirrors.failed.contains(base[index].mirror->base)) dropRegion(index);
                }
            }
            patching = settle();
        }
        if (patching) {
            const auto& base = patchFrom->base;
            for (std::size_t index = 0; index < base.size(); ++index) {
                if (!alive[index]) continue;
                keptRegions.push_back(base[index]);
                if (resolved[index] != nullptr) keptRegions.back().direct = resolved[index];
            }
            rebuildRange.assign(lease.size(), 0);
            for (const auto& unit : units) {
                mappedRanges += unit.last - unit.first + 1;
                if (!unit.rebuild) continue;
                rebuiltRanges += unit.last - unit.first + 1;
                std::fill(rebuildRange.begin() + static_cast<std::ptrdiff_t>(unit.first), rebuildRange.begin() + static_cast<std::ptrdiff_t>(unit.last) + 1, char{1});
            }
            const auto counter = spaceMiss == SpaceMiss::Generation ? &spaces.patchedGeneration : spaceMiss == SpaceMiss::WaiterDrop ? &spaces.patchedWaiterDrop : spaceMiss == SpaceMiss::Epoch || spaceMiss == SpaceMiss::HeapImport ? &spaces.patchedImports : spaceMiss == SpaceMiss::Growth ? &spaces.patchedGrowth : &spaces.patchedOther;
            if (!verifying) {
                counter->fetch_add(1, std::memory_order_relaxed);
                spaces.patchKeptRegions.fetch_add(keptRegions.size(), std::memory_order_relaxed);
                spaces.patchRebuiltRanges.fetch_add(rebuiltRanges, std::memory_order_relaxed);
                spaces.patchMappedRanges.fetch_add(mappedRanges, std::memory_order_relaxed);
                patched = true;
            }
        } else if (patchFrom != nullptr) {
            spaces.patchAbandoned.fetch_add(1, std::memory_order_relaxed);
            verifying = false;
        }
        patchFrom.reset();
        lap(timing.importsUs, at);
        // One pass in the registry's (ascending) order, so the regions come out sorted for AddSnapshot.
        // The import lock is taken per range: a mirror's preparation may wait for recorded work, which
        // must not happen under it.
        regions.reserve(lease.size());
        if (patched) {
            for (auto& region : keptRegions) {
                if (region.mirror != nullptr) {
                    mirrored = true;
                    if (!region.mirror->heap && prepareRefresh(*region.mirror, region.begin, region.end - region.begin)) appendBlocks(blocks, *region.mirror, region.begin, region.end - region.begin);
                }
                regions.push_back(std::move(region));
            }
            keptRegions.clear();
        }
        build.partial = patched;
        build.rebuildRange = std::move(rebuildRange);
        buildLeasedRanges(build);
        if (patched) std::sort(regions.begin(), regions.end(), [](const Region& left, const Region& right) { return left.begin < right.begin; });
        releaseImportedMirrors(context, build.imported);
        for (const auto& region : regions) {
            if (region.mirror != nullptr && region.mirror->heap && !region.mirror->sparse) heaps.push_back(region.mirror.get());
        }
        regionsSorted = sortedLookup;
        countAddressCopies(std::move(build.copies), build.cap);
        lap(timing.importsUs, at);
        if (addressSpaceCacheEnabled()) {
            // Published only while the imports the regions point at stand: the table entries below
            // read them, and a retire during the pass (a mirror preparation's sync) has already
            // moved the epoch, in which case this build keeps the per-build form and Upload
            // re-resolves every pointer as before.
            std::vector<ShaderRecompiler::BdaAbi::Range> ranges;
            bool publish = true;
            {
                auto& state = Imports();
                std::lock_guard lock(state.mutex);
                if (state.epoch != importsEpoch) {
                    publish = false;
                    spaces.unpublished.fetch_add(1, std::memory_order_relaxed);
                    if (candidate != nullptr) Incremental().verifySkipped.fetch_add(1, std::memory_order_relaxed);
                    if (verifying) spaces.patchVerifySkipped.fetch_add(1, std::memory_order_relaxed);
                } else {
                    mergeAdjacentRegions();
                    for (const auto& region : regions) {
                        if (region.direct != nullptr || region.mirror != nullptr) ranges.push_back(addressRange(region));
                    }
                    if (verifying) {
                        PatchSpans excluded = dirt;
                        for (const auto& unit : units) {
                            if (unit.rebuild) excluded.emplace_back(unit.begin, unit.end);
                        }
                        mergePatchSpans(excluded);
                        const auto segments = [&](const std::vector<Region>& list) {
                            std::vector<PatchSegment> out;
                            for (const auto& region : list) {
                                const bool inPlace = region.direct != nullptr || region.mirror != nullptr;
                                const auto table = inPlace ? addressRange(region) : ShaderRecompiler::BdaAbi::Range{};
                                forOutsidePatchSpans(excluded, region.begin, region.end, [&](std::uint64_t first, std::uint64_t last) {
                                    out.push_back({first, last, region.direct, region.mirror.get(), region.writable, region.sparse, inPlace ? table.permissions : 0u, inPlace ? table.deviceAddress + (first - region.begin) : 0, inPlace ? std::min(table.end, last) : last});
                                });
                            }
                            return out;
                        };
                        if (const auto difference = patchSegmentDifference(segments(keptRegions), segments(regions)); !difference.empty()) throw std::runtime_error(difference);
                        spaces.patchVerified.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
            if (publish) {
                auto built = std::make_shared<AddressSpace>();
                built->generation.store(generation, std::memory_order_relaxed);
                built->importsEpoch = importsEpoch;
                built->device = context.device;
                built->serial = spaces.serials.fetch_add(1, std::memory_order_relaxed) + 1;
                built->lineage = built->serial;
                built->window = window;
                built->incremental = incremental && window != 0 && evictedRanges.empty();
                if (built->incremental) {
                    GuestAllocations::Lease::Ranges leased;
                    leased.reserve(lease.size());
                    for (const auto& range : lease) {
                        if (patchRelevant(*range)) leased.push_back(range);
                    }
                    built->leased = AddressSpace::LeasedRanges(std::move(leased));
                    built->pin = std::move(pin);
                    GuestAllocations::Lease newer;
                    GuestAllocations::GuestAllocationsRetiring_nid_no_patch(omitted, newer);
                    mergePatchSpans(omitted);
                    built->omitted = std::move(omitted);
                } else {
                    built->lease = trimmedAddressLease(lease);
                }
                if (!built->incremental && (patchAddressSpace.load(std::memory_order_relaxed) || stableAddressSpace.load(std::memory_order_relaxed) || profileAddressSpace())) {
                    built->mapped.reserve(lease.size());
                    for (const auto& range : lease) {
                        if (range->HostReadable() && range->gpu) built->mapped.push_back({range->address, range->address + range->bytes, range});
                    }
                }
                built->ranges = std::make_shared<const AddressSpace::AddressTable>(std::move(ranges));
                std::vector<Region> extras;
                std::vector<Region> base;
                base.reserve(regions.size());
                for (auto& region : regions) {
                    if (region.direct != nullptr || region.mirror != nullptr) {
                        base.push_back(std::move(region));
                    } else {
                        built->copied.push_back({region.begin, region.end, region.writable});
                        extras.push_back(std::move(region));
                    }
                }
                regions = std::move(extras);
                built->base = AddressSpace::Regions(std::move(base), !built->incremental);
                if (candidate != nullptr) verifyPatchedSpace(*candidate, *built, lease);
                lease.clear();
                planSpaceMirrors(*built);
                {
                    auto reads = std::make_shared<Recorder::ReadList>();
                    for (const auto& region : built->base) {
                        if (region.direct != nullptr) reads->emplace_back(region.begin, region.end);
                    }
                    if (Recorder::ValidReadList(*reads)) built->directReads = std::move(reads);
                }
                ensureRetention();
                space = std::move(built);
                spaces.droppedByWaiter.store(false, std::memory_order_relaxed);
                if (evictedRanges.empty()) publishSpace(space, static_cast<std::uint8_t>(spaceMiss));
            }
        }
    }
    std::vector<std::pair<std::size_t, std::uint64_t>> checked;
    if (served) checked = refreshHeapRuns(*space, blocks);
    else refreshHeapMirrors(heaps, blocks);
    lap(timing.mirrorsUs, at);
    const auto copiedBefore = Mirrors().blocksCopied;
    compareBlocks(blocks);
    for (const auto& [run, collected] : checked) space->verified[run].store(collected, std::memory_order_relaxed);
    lap(timing.compareUs, at);
    if (profile) {
        timing.blocksCompared += blocks.size();
        timing.blocksCopied += Mirrors().blocksCopied - copiedBefore;
    }
    if (mirrorsEnabled()) {
        if (mirrored) ++Mirrors().builds;
        sweepMirrors();
        reportMirrors();
    }
}

std::optional<SplitFallback> GuestBufferMemory::AcquireRegisteredUnordered() {
    Require(!uploaded && regions.empty() && lease.empty() && space == nullptr, "guest allocation lease must precede resource registration");
    if (!addressSpaceCacheEnabled()) return SplitFallback::CacheOff;
    ensurePinWaiter();
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    static const bool sortedLookup = std::getenv("APS5_NO_SORTED_SNAPSHOT_LOOKUP") == nullptr;
    auto& timing = ThreadAddressTiming();
    const auto lap = [&](double& into, std::chrono::steady_clock::time_point& from) {
        if (!profile) return;
        const auto now = std::chrono::steady_clock::now();
        into += std::chrono::duration<double, std::micro>(now - from).count();
        from = now;
    };
    auto at = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const auto generation = GuestAllocations::GuestAllocationsGeneration_nid_postfix();
    std::shared_ptr<const AddressSpace> phantom;
    {
        auto current = Spaces().current.load();
        if (current == nullptr) return SplitFallback::NoSpace;
        if (current->device != context.device) return SplitFallback::Device;
        if (current->generation.load(std::memory_order_acquire) != generation && !((current->incremental || stableAddressSpace.load(std::memory_order_relaxed)) && keepStableSpace(*current, generation, true))) return SplitFallback::Generation;
        {
            auto& state = Imports();
            std::lock_guard lock(state.mutex);
            if (current->importsEpoch != state.epoch) return SplitFallback::Epoch;
            if (state.growthDue || (state.growthFloor != std::numeric_limits<std::uint64_t>::max() && retiredPinnedReleased.load(std::memory_order_acquire))) return SplitFallback::Growth;
            if (state.heapOwedBytes != 0 || heapMirrorRetry.load(std::memory_order_relaxed)) return SplitFallback::HeapRetry;
        }
        phantom = unorderedPhantom(*current);
    }
    ensureRetention();
    unorderedSerial = phantom->serial;
    space = std::move(phantom);
    unordered = true;
    lap(timing.leaseUs, at);
    for (const auto& range : space->copied) addCopiedRange(range);
    regionsSorted = sortedLookup;
    lap(timing.importsUs, at);
    return std::nullopt;
}

bool GuestBufferMemory::UnorderedIntact() const {
    return unordered && space != nullptr && space->serial == unorderedSerial && lease.empty();
}

std::optional<SplitFallback> GuestBufferMemory::CommitUnordered() {
    GuestMemory::AssertGpuLockHeld("GuestBufferMemory::CommitUnordered");
    Require(unordered && prepared && !uploaded, "no unordered address-based build to commit");
    if (!UnorderedIntact()) return SplitFallback::Dissolved;
    struct BuildingScope {
        explicit BuildingScope(GuestBufferMemory* self) {
            buildingBufferMemory = self;
            self->mirrorPublishes.clear();
            publishing = &self->mirrorPublishes;
        }
        ~BuildingScope() {
            buildingBufferMemory = nullptr;
            buildingBlocks = nullptr;
            publishing = nullptr;
        }
    };
    const BuildingScope buildingScope(this);
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    auto& timing = ThreadAddressTiming();
    const auto lap = [&](double& into, std::chrono::steady_clock::time_point& from) {
        if (!profile) return;
        const auto now = std::chrono::steady_clock::now();
        into += std::chrono::duration<double, std::micro>(now - from).count();
        from = now;
    };
    auto at = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    std::vector<RefreshBlock> blocks;
    buildingBlocks = &blocks;
    auto& spaces = Spaces();
    const auto generation = GuestAllocations::GuestAllocationsGeneration_nid_postfix();
    const auto preparedFloor = importFloor;
    std::optional<SplitFallback> refused;
    auto current = takeCachedSpace(generation, unorderedSerial, refused);
    if (preparedFloor != 0 && preparedFloor < importFloor) importFloor = preparedFloor;
    if (refused.has_value()) return refused;
    if (current == nullptr) return SplitFallback::Missed;
    if (current->serial != unorderedSerial) return SplitFallback::Replaced;
    for (auto* mirror : current->sparseMirrors) {
        if (refreshSparseMirror(*mirror, blocks)) continue;
        spaces.current.compare_exchange_strong(current, std::shared_ptr<const AddressSpace>{});
        return SplitFallback::Sparse;
    }
    spaces.hits.fetch_add(1, std::memory_order_relaxed);
    space = std::move(current);
    unordered = false;
    lap(timing.leaseUs, at);
    const bool mirrored = space->mirrored;
    for (const auto index : space->writableMirrors) {
        const auto& region = space->base[index];
        if (prepareRefresh(*region.mirror, region.begin, region.end - region.begin)) appendBlocks(blocks, *region.mirror, region.begin, region.end - region.begin);
    }
    const auto checked = refreshHeapRuns(*space, blocks);
    lap(timing.mirrorsUs, at);
    const auto copiedBefore = Mirrors().blocksCopied;
    compareBlocks(blocks);
    for (const auto& [run, collected] : checked) space->verified[run].store(collected, std::memory_order_relaxed);
    lap(timing.compareUs, at);
    if (profile) {
        timing.blocksCompared += blocks.size();
        timing.blocksCopied += Mirrors().blocksCopied - copiedBefore;
    }
    if (mirrorsEnabled()) {
        if (mirrored) ++Mirrors().builds;
        sweepMirrors();
        reportMirrors();
    }
    return std::nullopt;
}

std::vector<std::uint64_t> GuestBufferMemory::SplitSignature() const {
    std::vector<std::uint64_t> signature;
    signature.push_back(space != nullptr ? space->serial : 0u);
    signature.push_back(static_cast<std::uint64_t>(regions.size()));
    for (const auto& region : regions) {
        const std::uint64_t flags = (region.writable ? 1u : 0u) | (region.sparse ? 2u : 0u) | (region.mirror != nullptr ? 4u : 0u) | (region.overlay ? 8u : 0u);
        signature.insert(signature.end(), {region.begin, region.end, flags});
    }
    signature.push_back(static_cast<std::uint64_t>(writes.size()));
    for (const auto& [begin, end] : writes) signature.insert(signature.end(), {begin, end});
    if (uploaded && !committed) {
        const auto ranges = AddressRanges();
        signature.push_back(static_cast<std::uint64_t>(ranges.size()));
        for (const auto& range : ranges) signature.insert(signature.end(), {range.begin, range.end, static_cast<std::uint64_t>(range.permissions)});
    }
    return signature;
}

void GuestBufferMemory::validate(std::uint64_t address, std::size_t bytes) const {
    Require(!uploaded, "guest memory ownership is frozen for GPU execution");
    Require(address != 0 && bytes != 0, "empty guest memory range");
    Require(bytes <= std::numeric_limits<std::uint64_t>::max() - address, "guest memory range overflow");
}

void GuestBufferMemory::PrepareAhead() {
    Require(!prepared && !uploaded && regions.empty(), "guest memory was already registered");
    ahead = true;
    aheadSerial = GuestMemory::PageStateSerial();
}

GuestMemory::Commitment GuestBufferMemory::describePages(std::uint64_t begin, std::size_t bytes) {
    auto committed = GuestMemory::DescribeCommitted(begin, bytes);
    if (ahead) aheadPages.push_back({begin, begin + bytes, committed.whole, committed.whole ? std::vector<std::pair<std::uint64_t, std::uint64_t>>{} : committed.ranges});
    return committed;
}

bool GuestBufferMemory::AheadPagesCurrent() const {
    const bool moved = GuestMemory::PageStateSerial() != aheadSerial;
    return std::ranges::all_of(aheadPages, [&](const AheadPages& pages) {
        if (pages.whole && !moved) return true;
        const auto now = GuestMemory::DescribeCommitted(pages.begin, static_cast<std::size_t>(pages.end - pages.begin));
        return now.whole == pages.whole && (now.whole || now.ranges == pages.ranges);
    });
}

void GuestBufferMemory::addCopiedRange(const CopiedRange& range) {
    validate(range.begin, range.end - range.begin);
    Region region{range.begin, range.end, range.writable, {}, nullptr};
    // Read-only ranges are read from live guest memory at Upload: the lease pins them and the guest
    // cannot write them, so that equals a snapshot taken now without the extra copy. Reserved heaps
    // are registered whole while the guest commits pages on demand: committed pages only.
    region.hostBacked = !range.writable;
    auto committed = describePages(range.begin, range.end - range.begin);
    if (!committed.whole) {
        region.sparse = true;
        region.backed = std::move(committed.ranges);
    }
    regions.push_back(std::move(region));
}

GuestBufferMemory::BaseOverlap GuestBufferMemory::baseOverlap(std::uint64_t begin, std::uint64_t end, const Region** owner) const {
    if (space == nullptr || space->base.empty()) return BaseOverlap::None;
    const auto& base = space->base;
    const auto found = std::upper_bound(base.begin(), base.end(), begin, [](std::uint64_t value, const Region& region) { return value < region.begin; });
    if (found != base.begin()) {
        const auto& previous = *std::prev(found);
        if (begin < previous.end) {
            if (end > previous.end) return BaseOverlap::Partial;
            if (owner != nullptr) *owner = &previous;
            return BaseOverlap::Inside;
        }
    }
    return found != base.end() && found->begin < end ? BaseOverlap::Partial : BaseOverlap::None;
}

void GuestBufferMemory::dissolveSpace(bool resolve) {
    Require(space != nullptr, "no address space to dissolve");
    std::vector<Region> merged;
    merged.reserve(space->base.size() + regions.size());
    if (prepared) {
        std::merge(space->base.begin(), space->base.end(), std::make_move_iterator(regions.begin()), std::make_move_iterator(regions.end()), std::back_inserter(merged), [](const Region& left, const Region& right) { return left.begin < right.begin; });
        std::uint64_t reached = 0;
        for (const auto& region : merged) {
            regionsOverlap = regionsOverlap || region.begin < reached;
            reached = std::max(reached, region.end);
        }
    } else {
        merged.assign(space->base.begin(), space->base.end());
        merged.insert(merged.end(), std::make_move_iterator(regions.begin()), std::make_move_iterator(regions.end()));
        regionsSorted = false;
    }
    if (resolve) {
        for (auto& region : merged) {
            if (region.direct == nullptr) continue;
            region.pending = true;
            region.writable = region.writable || WritesOverlap(region.begin, static_cast<std::size_t>(region.end - region.begin));
        }
    }
    lease = space->lease;
    if (space->incremental) leaseSource = space;
    importsEpoch = space->importsEpoch;
    regions = std::move(merged);
    space.reset();
}

const GuestBufferMemory::Region* GuestBufferMemory::owner(std::uint64_t address, std::uint64_t end) const {
    const auto candidate = [address, end](const auto& list, bool overlapping) -> const Region* {
        const auto found = std::upper_bound(list.begin(), list.end(), address, [](std::uint64_t value, const Region& region) { return value < region.begin; });
        if (found == list.begin()) return nullptr;
        if (overlapping) {
            for (auto it = found; it != list.begin();) {
                --it;
                if (end <= it->end) return &*it;
            }
        }
        return &*std::prev(found);
    };
    const auto* own = candidate(regions, regionsOverlap);
    const auto* shared = space != nullptr ? candidate(space->base, false) : nullptr;
    const auto holds = [end](const Region* region) { return region != nullptr && end <= region->end; };
    if (holds(own) != holds(shared)) return holds(own) ? own : shared;
    if (own == nullptr || (shared != nullptr && shared->begin > own->begin)) return shared;
    return own;
}

namespace {

bool bdaStagingEnabled() {
    static const bool disabled = std::getenv("APS5_NO_BDA_STAGING") != nullptr;
    return !disabled;
}

template<typename Regions>
bool mirrorOverlaps(const Regions& base, std::uint64_t begin, std::uint64_t end) {
    auto found = std::upper_bound(base.begin(), base.end(), begin, [](std::uint64_t value, const auto& region) { return value < region.begin; });
    if (found != base.begin()) --found;
    for (; found != base.end() && found->begin < end; ++found) {
        if (found->end > begin && found->mirror != nullptr) return true;
    }
    return false;
}

}

void GuestBufferMemory::addDescriptorRegion(std::uint64_t address, std::size_t bytes, bool atomic, bool swept, bool readOnly, bool implied) {
    validate(address, bytes);
    const auto begin = address & ~std::uint64_t{3};
    const auto end = begin == address ? address + bytes : (address + bytes + 3) & ~std::uint64_t{3};
    const Region* inside = nullptr;
    bool overlay = false;
    switch (baseOverlap(begin, end, &inside)) {
        case BaseOverlap::Inside:
            if (!servesView(*inside, begin)) {
                dissolveSpace(false);
                break;
            }
            if (overlayCandidate(*inside, readOnly) && describePages(begin, static_cast<std::size_t>(end - begin)).whole) {
                if (!implied || !persistentGuestMemoryEnabled() || (persistentVramAddressedEnabled() && persistentVramShadowable(begin, end))) {
                    overlay = true;
                    break;
                }
                Persistent().impliedInPlace.Add(end - begin);
            }
            if (bdaStagingEnabled() && stagingAllowed) servedInsideBase.emplace_back(begin, end);
            return;
        case BaseOverlap::Partial:
            if (readOnly && !mirrorOverlaps(space->base, begin, end) && !WritesOverlap(begin, static_cast<std::size_t>(end - begin))) {
                readsOverBase.emplace_back(begin, end);
                break;
            }
            Spaces().dissolvedOverlap.fetch_add(1, std::memory_order_relaxed);
            dissolveSpace(false);
            break;
        case BaseOverlap::None:
            break;
    }
    // `writable` here means the bytes come from live guest memory (not a snapshot), whether or not
    // the shader stores to them; what is written back is decided by Writes() alone.
    Region region{begin, end, true, {}, nullptr};
    region.atomic = atomic;
    region.swept = swept;
    region.lastView = begin;
    region.overlay = overlay;
    region.implied = overlay && implied;
    auto committed = describePages(begin, static_cast<std::size_t>(end - begin));
    if (!committed.whole) {
        // A GPU heap bound whole while the guest commits its pages on demand, or a descriptor left
        region.sparse = true;
        region.sparseHeap = true;
        region.backed = std::move(committed.ranges);
    }
    regions.push_back(std::move(region));
    regionsSorted = false;
}

bool GuestBufferMemory::servesView(const Region& region, std::uint64_t view) {
    return region.mirror == nullptr || view + 4 <= region.mirror->base + region.mirror->bytes;
}

bool GuestBufferMemory::sparseHeapCandidate(const Region& region) {
    return region.sparseHeap && region.sparse && region.mirror == nullptr && region.direct == nullptr && (region.hostBacked || region.writable) && mirrorsEnabled() && sparseMirrorsEnabled();
}

std::shared_ptr<const GuestAllocations::Range> joinedHeapRange(const GuestAllocations::Lease& lease, std::uint64_t begin, std::uint64_t end) {
    const auto run = crossedRun(lease, begin, end);
    if (run.ranges.size() < 2 || std::any_of(run.ranges.begin(), run.ranges.end(), [](const auto& range) { return !range->releasable; })) return nullptr;
    releaseExpiredJoinedHeaps();
    auto& joined = JoinedHeaps();
    std::lock_guard lock(joined.mutex);
    auto& entry = joined.entries[run.base];
    bool same = entry.range != nullptr && entry.members.size() == run.ranges.size();
    for (std::size_t index = 0; same && index < run.ranges.size(); ++index) same = sameRange(entry.members[index], run.ranges[index]);
    if (!same) {
        const auto& first = *run.ranges.front();
        entry.members.assign(run.ranges.begin(), run.ranges.end());
        entry.range = std::make_shared<const GuestAllocations::Range>(GuestAllocations::Range{run.base, static_cast<std::size_t>(run.bytes), first.readable, first.writable, first.allocationAddress, first.allocationBytes, true, first.gpu, first.backingSerial, first.gpuWritable});
    }
    return entry.range;
}

bool GuestBufferMemory::bindSparseMirror(Region& region, const GuestAllocations::Lease& lease) {
    const auto backedEnd = region.backed.empty() ? region.begin : region.backed.back().second;
    const auto neededEnd = std::min(region.end, std::max(backedEnd, std::max(region.lastView, region.begin) + 4u));
    std::shared_ptr<const GuestAllocations::Range> owner;
    bool joined = false;
    if (const auto* range = containingRange(lease, region.begin, neededEnd); range != nullptr) {
        if (!range->releasable) return false;
        owner = leasedRangeOwner(lease, range->address);
    } else {
        joined = true;
        owner = joinedHeapRange(lease, region.begin, neededEnd);
        if (owner == nullptr) return false;
    }
    std::vector<RefreshBlock> blocks;
    std::shared_ptr<ImageMirror> mirror;
    try {
        mirror = acquireMirror(context, owner, blocks, true, 0, 0, joined);
    } catch (const std::runtime_error& error) {
        static std::atomic<int> reported{0};
        if (reported.fetch_add(1, std::memory_order_relaxed) < 4) std::fprintf(stderr, "[gpu] %s; copying the sparse heap instead\n", error.what());
        return false;
    }
    if (mirror != nullptr && mirror->heap && !mirror->sparse) {
        std::vector<ImageMirror*> whole{mirror.get()};
        refreshHeapMirrors(whole, blocks);
    }
    compareBlocks(blocks);
    if (mirror == nullptr || !mirror->heap || region.begin < mirror->base || (region.begin - mirrorStart(*mirror)) % context.limits.minStorageBufferOffsetAlignment != 0) return false;
    region.mirror = std::move(mirror);
    if (!servesView(region, std::max(region.lastView, region.begin))) {
        region.mirror = nullptr;
        return false;
    }
    if (region.mirror->sparse) region.backed = clipPieces(region.mirror->committed, region.begin, region.end);
    else region.backed = clipPieces({{region.mirror->base, region.mirror->base + region.mirror->bytes}}, region.begin, region.end);
    region.snapshot.clear();
    std::lock_guard lock(Mirrors().mutex);
    ++Mirrors().sparseBinds;
    return true;
}

void GuestBufferMemory::AddWritable(std::uint64_t address, std::size_t bytes, bool atomic, bool swept, bool implied) {
    if (space != nullptr && std::any_of(readsOverBase.begin(), readsOverBase.end(), [&](const auto& range) { return address < range.second && range.first < address + bytes; })) {
        Spaces().dissolvedOverlap.fetch_add(1, std::memory_order_relaxed);
        dissolveSpace(false);
    }
    addDescriptorRegion(address, bytes, atomic, swept, false, implied);
    writes.emplace_back(address, address + bytes);
}

void GuestBufferMemory::AddReadable(std::uint64_t address, std::size_t bytes) {
    // Not in `writes`: no reference copy (copyRegion), no write-back, no pending-write note, no
    // direct-write mark, and UploadPrepare copies it without the device lock. A written descriptor
    // overlapping the range still covers it through its own Writes() entry.
    addDescriptorRegion(address, bytes, false, false, true);
    reads.emplace_back(address, address + bytes);
}

bool GuestBufferMemory::SpaceOnly() const {
    return space != nullptr && lease.empty() && leaseSource == nullptr && regions.empty() && space->sparseMirrors.empty() && space->copied.empty();
}

GuestBufferMemory::SpaceOutside GuestBufferMemory::OutsideSpace() const {
    if (space == nullptr) return SpaceOutside::NoSpace;
    if (!lease.empty()) return SpaceOutside::Lease;
    if (leaseSource != nullptr) return SpaceOutside::LeaseSource;
    if (!space->sparseMirrors.empty()) return SpaceOutside::SparseMirrors;
    if (!space->copied.empty()) return SpaceOutside::CopiedRanges;
    if (regions.empty()) return SpaceOutside::None;
    if (!writes.empty()) return SpaceOutside::Writes;
    for (const auto& region : regions) {
        if (region.direct != nullptr && !region.gpuCopy) continue;
        if (region.mirror != nullptr && !region.mirror->writable && !region.mirror->heap) continue;
        if (region.gpuCopy) return SpaceOutside::Staged;
        if (region.mirror != nullptr) return SpaceOutside::Mirrors;
        return region.writable || region.hostBacked ? SpaceOutside::LiveCopies : SpaceOutside::SnapshotCopies;
    }
    return SpaceOutside::InPlace;
}

bool GuestBufferMemory::SpaceHeld() const {
    GuestMemory::AssertGpuLockHeld("GuestBufferMemory::SpaceHeld");
    return space != nullptr;
}

void GuestBufferMemory::HoldSpaceThrough(std::uint64_t recorder, std::uint64_t serial) {
    GuestMemory::AssertGpuLockHeld("GuestBufferMemory::HoldSpaceThrough");
    if (space == nullptr) return;
    spaceHeldBy = recorder;
    spaceHeldThrough = serial;
}

bool GuestBufferMemory::ReleaseCompletedSpace(std::uint64_t recorder, std::uint64_t completedThrough) {
    GuestMemory::AssertGpuLockHeld("GuestBufferMemory::ReleaseCompletedSpace");
    if (space == nullptr || spaceHeldThrough == 0) return false;
    if (spaceHeldBy == recorder ? spaceHeldThrough > completedThrough : Recorder::Alive(spaceHeldBy)) return false;
    static_cast<void>(ReleaseSpace());
    return true;
}

std::shared_ptr<const void> GuestBufferMemory::ReleaseSpace() {
    GuestMemory::AssertGpuLockHeld("GuestBufferMemory::ReleaseSpace");
    mirrorPublishes.clear();
    if (space == nullptr) return {};
    spaceHeldThrough = 0;
    spaceHeldBy = 0;
    releasedSpace = space;
    return std::move(space);
}

void GuestBufferMemory::ensureRetention() {
    if (retention == nullptr) retention = std::make_unique<RetainedAddressSpace>();
}

void GuestBufferMemory::ReleaseRetainedSpaces(std::uint64_t recorder, std::uint64_t completedThrough) {
    GuestMemory::AssertGpuLockHeld("GuestBufferMemory::ReleaseRetainedSpaces");
    if (retainedSpaces.load(std::memory_order_acquire) == nullptr) return;
    pruneRetained([&](const RetainedAddressSpace& node) { return node.recorder == recorder ? node.serial <= completedThrough : !Recorder::Alive(node.recorder); });
}

void ClearRetainedSpaces(VkDevice device) {
    pruneRetained([device](const RetainedAddressSpace& node) { return node.device == device; });
}

void ClearUploadCopies(VkDevice device) {
    auto& copies = UploadCopyCache();
    std::lock_guard lock(copies.mutex);
    if (copies.device == device) resetUploadCache(copies, VK_NULL_HANDLE);
}

std::size_t RetainedSpaceCount() {
    std::size_t count = 0;
    pruneRetained([&count](const RetainedAddressSpace&) {
        ++count;
        return false;
    });
    return count;
}

namespace {

bool epochMirrors() {
    return DrawPipelineEnabled();
}

void noteEpochMirrors(bool reused, const GuestBufferMemory::AddressSpace& space) {
    static std::atomic<std::uint64_t> reuses{0}, refreshes{0}, compared{0}, differing{0};
    static const bool verify = std::getenv("APS5_VERIFY_DRAW_PIPELINE") != nullptr;
    if (reused && verify && reuses.load(std::memory_order_relaxed) % 64u == 0u) {
        for (const auto index : space.writableMirrors) {
            const auto& region = space.base[index];
            const auto& mirror = *region.mirror;
            if (!mirror.writable || mirror.heap || mirror.shadow.empty()) continue;
            constexpr std::uint64_t block = 65536;
            for (auto at = region.begin; at < region.end;) {
                const auto next = std::min(region.end, (at / block + 1) * block);
                const auto offset = static_cast<std::size_t>(at - mirror.base);
                compared.fetch_add(1, std::memory_order_relaxed);
                if (std::memcmp(mirror.shadow.data() + offset, reinterpret_cast<const void*>(at), static_cast<std::size_t>(next - at)) != 0) differing.fetch_add(1, std::memory_order_relaxed);
                at = next;
            }
        }
    }
    const auto count = (reused ? reuses : refreshes).fetch_add(1, std::memory_order_relaxed) + 1u;
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    if (!verify && !profile) return;
    const bool report = count % 65536u == 0u || (count & (count - 1u)) == 0u;
    if (report) {
        AgcDriver::ProfilePrint_nid_no_patch("[epoch-mirrors] address space uses: %llu reused the epoch's refresh, %llu refreshed; verify: %llu blocks compared, %llu differ\n",
                     static_cast<unsigned long long>(reuses.load()), static_cast<unsigned long long>(refreshes.load()), static_cast<unsigned long long>(compared.load()), static_cast<unsigned long long>(differing.load()));
    }
}

}

namespace {

std::array<std::atomic<std::uint64_t>, 5>& retakeRefusals() {
    static std::array<std::atomic<std::uint64_t>, 5> refusals{};
    return refusals;
}

bool refuseRetake(std::size_t reason) {
    retakeRefusals()[reason].fetch_add(1, std::memory_order_relaxed);
    if (reason <= 1) retakeRefusalsByMiss()[std::min<std::size_t>(lastPublishedMiss().load(std::memory_order_relaxed), 8u)].fetch_add(1, std::memory_order_relaxed);
    return false;
}

}

std::array<std::uint64_t, 5> GuestBufferMemory::RetakeRefusals() {
    std::array<std::uint64_t, 5> counts{};
    for (std::size_t reason = 0; reason < counts.size(); ++reason) counts[reason] = retakeRefusals()[reason].load(std::memory_order_relaxed);
    return counts;
}

std::array<std::uint64_t, 9> GuestBufferMemory::RetakeRefusalsByMiss() {
    std::array<std::uint64_t, 9> counts{};
    for (std::size_t miss = 0; miss < counts.size(); ++miss) counts[miss] = retakeRefusalsByMiss()[miss].load(std::memory_order_relaxed);
    return counts;
}

bool GuestBufferMemory::RetakeSpace() {
    GuestMemory::AssertGpuLockHeld("GuestBufferMemory::RetakeSpace");
    if (space != nullptr) return true;
    ensureRetention();
    auto kept = releasedSpace.lock();
    if (kept == nullptr) return refuseRetake(0);
    auto& spaces = Spaces();
    auto current = spaces.current.load();
    if (current != kept) return refuseRetake(1);
    const auto generation = GuestAllocations::GuestAllocationsGeneration_nid_postfix();
    {
        auto& state = Imports();
        std::lock_guard lock(state.mutex);
        if (current->device != context.device || current->generation != generation || current->importsEpoch != state.epoch) return refuseRetake(2);
        if (heapMirrorRetry.load(std::memory_order_relaxed) && !current->heapMirrors.empty()) {
            ++state.heapBuilds;
            const bool due = state.heapOwedBytes == 0 ? state.heapBuilds - state.heapTriedAt >= HeapRetryBuilds : state.heapBuilds - state.heapOwedAt >= HeapRetryBuilds || (!state.heapOwedFired && pinnedTotal(state) + state.heapOwedBytes <= effectiveBudget(context, state));
            if (due) {
                spaces.heapRetryRetakes.fetch_add(1, std::memory_order_relaxed);
                return refuseRetake(3);
            }
        }
        importFloor = state.useCounter + 1;
        stampSpaceUse(state, *current);
    }
    spaces.hits.fetch_add(1, std::memory_order_relaxed);
    space = std::move(current);
    std::vector<RefreshBlock> blocks;
    const auto epoch = GuestMemory::CollectEpoch();
    const auto proof = GuestMemory::ProofSerial();
    const bool reuse = epochMirrors() && epoch != 0 && space->refreshedEpoch.load(std::memory_order_relaxed) == epoch && space->refreshedProof.load(std::memory_order_relaxed) == proof;
    if (reuse) {
        noteEpochMirrors(true, *space);
    } else {
        for (const auto index : space->writableMirrors) {
            const auto& region = space->base[index];
            if (prepareRefresh(*region.mirror, region.begin, region.end - region.begin)) appendBlocks(blocks, *region.mirror, region.begin, region.end - region.begin);
        }
        if (epochMirrors()) noteEpochMirrors(false, *space);
    }
    mirrorPublishes.clear();
    struct PublishingScope {
        explicit PublishingScope(std::vector<MirrorPublishEntry>& entries) { publishing = &entries; }
        ~PublishingScope() { publishing = nullptr; }
    };
    const PublishingScope publishingScope(mirrorPublishes);
    const auto checked = refreshHeapRuns(*space, blocks);
    compareBlocks(blocks);
    for (const auto& [run, collected] : checked) space->verified[run].store(collected, std::memory_order_relaxed);
    if (!reuse && epoch != 0) {
        space->refreshedEpoch.store(epoch, std::memory_order_relaxed);
        space->refreshedProof.store(proof, std::memory_order_relaxed);
    }
    {
        auto& state = Imports();
        std::lock_guard lock(state.mutex);
        if (space->importsEpoch != state.epoch) {
            releasedSpace = space;
            space.reset();
            mirrorPublishes.clear();
            return refuseRetake(4);
        }
    }
    if (mirrorsEnabled()) reportMirrors();
    return true;
}

SnapshotService GuestBufferMemory::SnapshotsServedInPlace(std::span<const GuestMemorySnapshot> snapshots) const {
    if (space == nullptr) return SnapshotService::Outside;
    for (const auto& snapshot : snapshots) {
        const Region* owner = nullptr;
        const auto overlap = baseOverlap(snapshot.address, snapshot.address + snapshot.bytes.size(), &owner);
        if (overlap == BaseOverlap::Partial) return SnapshotService::Partial;
        if (overlap != BaseOverlap::Inside || owner == nullptr) return SnapshotService::Outside;
        if (!(owner->writable || owner->hostBacked || owner->mirror != nullptr)) return SnapshotService::Outside;
        if (AnyShadowedOverlaps(snapshot.address, snapshot.bytes.size())) return SnapshotService::Changed;
        if (std::memcmp(reinterpret_cast<const void*>(snapshot.address), snapshot.bytes.data(), snapshot.bytes.size()) != 0) return SnapshotService::Changed;
    }
    return SnapshotService::Served;
}

void GuestBufferMemory::AddSnapshot(const GuestMemorySnapshot& snapshot) {
    validate(snapshot.address, snapshot.bytes.size());
    const auto end = snapshot.address + snapshot.bytes.size();
    if (persistentVramLazyEnabled()) {
        const LazySiteScope site("snapshot compare");
        flushLazyWaiting(snapshot.address, end, LazyReason::Cpu, false);
    }
    // A snapshot inside a region needs no copy: the region's bytes serve it (they are checked to
    // agree). Right after AcquireRegistered the regions are sorted and non-overlapping (registered
    // ranges), so the one that can contain the snapshot is found by search rather than by scanning
    // the ~1200 of an address-based build for each captured region.
    const Region* owner = nullptr;
    if (baseOverlap(snapshot.address, end, &owner) == BaseOverlap::Partial) {
        Spaces().dissolvedOverlap.fetch_add(1, std::memory_order_relaxed);
        dissolveSpace(false);
    }
    if (owner == nullptr && regionsSorted) {
        const auto found = std::upper_bound(regions.begin(), regions.end(), snapshot.address, [](std::uint64_t value, const Region& region) { return value < region.begin; });
        if (found != regions.begin() && end <= std::prev(found)->end) owner = &*std::prev(found);
    } else if (owner == nullptr) {
        for (const auto& region : regions) {
            if (region.begin <= snapshot.address && end <= region.end) {
                owner = &region;
                break;
            }
        }
    }
    if (owner != nullptr) {
        // A region read live (an import or mirror bound in place, a copy of live bytes) serves the
        // GPU whatever the snapshot holds: the compare only checked that the capture (made before
        // the device lock) still agreed with memory the guest, or a dispatch writing a descriptor
        // range around the captured words, may since have changed, and a difference failed the
        // whole dispatch where hardware would have run with the bytes in memory. A snapshot-backed
        // region uploads its own snapshot, so two snapshots of one range must agree. The live
        // compare reads the pages directly (no flush hook), so it costs no sync, only the memcmp;
        // it stays on because it is the one check that the words the recompiler baked into
        // descriptors and specialization still equal what the GPU reads. APS5_NO_SNAPSHOT_CHECK=1
        // skips the compare of live-backed regions (the region serves the GPU whatever the snapshot
        // held; only the diagnostic is lost).
        static const bool checkLive = std::getenv("APS5_NO_SNAPSHOT_CHECK") == nullptr;
        static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
        const bool live = owner->writable || owner->hostBacked || owner->mirror != nullptr;
        // A live region over a unit shadow's fresh results reads the import's stale bytes here
        // (the publish happens when the region is bound, under the device lock): not compared.
        if (live && (!checkLive || snapshot.compared || AnyShadowedOverlaps(snapshot.address, snapshot.bytes.size()))) {
            if (profile) Snapshots().skipped.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        const auto offset = static_cast<std::size_t>(snapshot.address - owner->begin);
        const auto* source = live ? reinterpret_cast<const std::byte*>(snapshot.address) : owner->snapshot.data() + offset;
        if (std::memcmp(source, snapshot.bytes.data(), snapshot.bytes.size()) != 0) {
            std::size_t first = 0;
            while (first < snapshot.bytes.size() && source[first] == snapshot.bytes[first]) ++first;
            char text[256];
            std::snprintf(text, sizeof(text), "guest snapshot differs from registered memory: snapshot 0x%llx+0x%zx (%s region 0x%llx+0x%llx%s%s%s) differs first at +0x%zx", static_cast<unsigned long long>(snapshot.address), snapshot.bytes.size(), live ? "live" : "snapshot-backed", static_cast<unsigned long long>(owner->begin), static_cast<unsigned long long>(owner->end - owner->begin), owner->writable ? ", writable" : "", owner->hostBacked ? ", host-backed" : "", owner->mirror != nullptr ? ", mirrored" : "", first);
            static const bool fatal = std::getenv("APS5_SNAPSHOT_CHECK_FATAL") != nullptr;
            if (!live || fatal) throw std::runtime_error(text);
            static AgcDriver::Mutex reportMutex;
            static auto lastReport = std::chrono::steady_clock::now() - std::chrono::seconds(60);
            std::lock_guard lock(reportMutex);
            const auto mismatches = Snapshots().mismatched.fetch_add(1, std::memory_order_relaxed) + 1;
            const auto now = std::chrono::steady_clock::now();
            if (now - lastReport >= std::chrono::seconds(10)) {
                lastReport = now;
                std::fprintf(stderr, "[gpu] %s; the live region serves the GPU (%llu mismatches so far; APS5_SNAPSHOT_CHECK_FATAL=1 fails the dispatch instead)\n", text, static_cast<unsigned long long>(mismatches));
            }
            return;
        }
        if (profile) Snapshots().checked.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    regions.push_back({snapshot.address, end, false, {snapshot.bytes.begin(), snapshot.bytes.end()}, nullptr});
    regionsSorted = false;
}

void GuestBufferMemory::Upload(bool addressable) {
    UploadPrepare(addressable);
    UploadFinish(addressable);
}

namespace {

// APS5_PROFILE_DRAW: sub-phase totals of the uploads in microseconds, reported every 2000 uploads
// ([buffers] line); atomic because the prepare stage of several builds runs at once.
std::atomic<std::uint64_t> importUs{0};
std::atomic<std::uint64_t> allocateUs{0};
std::atomic<std::uint64_t> readUs{0};
std::atomic<std::uint64_t> uploadsProfiled{0};

std::uint64_t microsecondsSince(std::chrono::steady_clock::time_point start) {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count());
}

// GPU-side copies. A descriptor sub-range inside a host import whose offset is not a multiple of
// minStorageBufferOffsetAlignment cannot be bound in place; ~31000 of them per run (about 34 bytes
// each) were copied through the CPU, and every such read went through the flush hook and waited
// for the producer batch ([hooksync] 'buffer-upload'). Instead the copy is a vkCmdCopyBuffer from
// the import into the region's buffer, recorded into the open batch after the producer, and the
// written sub-ranges are copied back into the import by the GPU (RecordCopyBacks), so neither
// direction touches guest memory from the CPU. APS5_CPU_COPIES=1 copies on the CPU as before;
// APS5_GPU_COPY_MAX_KIB (default 1024) bounds the region size the GPU copies (larger ones and
// regions outside imports keep the CPU path).
bool gpuCopiesEnabled() {
    static const bool disabled = std::getenv("APS5_CPU_COPIES") != nullptr;
    return !disabled;
}

bool joinStraddleEnabled() {
    static const bool disabled = std::getenv("APS5_NO_JOIN_STRADDLE") != nullptr;
    return !disabled;
}

std::uint64_t gpuCopyLimit() {
    static const std::uint64_t limit = [] {
        const char* value = std::getenv("APS5_GPU_COPY_MAX_KIB");
        return (value != nullptr ? std::strtoull(value, nullptr, 10) : 1024ull) << 10u;
    }();
    return limit;
}

bool changedCopyBacks(const Context& context) {
    static const bool disabled = std::getenv("APS5_NO_CHANGED_COPY_BACK") != nullptr;
    return !disabled && (context.pushDescriptors || context.bufferDeviceAddress);
}

bool addressedChangedCopyBacks(const Context& context) {
    return changedCopyBacks(context) && !context.pushDescriptors;
}

VkBufferUsageFlags gpuCopyUsage(const Context& context, bool addressable) {
    return VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | (addressable || addressedChangedCopyBacks(context) ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0u);
}

// Device-local staging. A written V# element bound in place makes the shader store into host
// memory over PCIe: the froxel culling kernel's ~248K scattered 4-byte stores took 2.8 ms per
// dispatch and the histogram kernels' ~60K atomics on a 1 KB bin table 1.4 ms, on a GPU that is
// otherwise idle. Instead an element the recompiler marks written (DescriptorBinding::bufferWritten,
// within a size window) or atomic (bufferAtomic, up to its own cap) that lies inside a host import
// takes the gpuCopy path above with a DEVICE_LOCAL buffer: copied in from the import before the
// work (never skipped for a write-only element: the copy-back is the whole written range, so every
// byte the shader leaves alone must hold the import's bytes), bound in the import's place, and
// copied back by RecordCopyBacks after the work, with the pending-write note and the direct-write
// marks of an in-place write. Only builds whose every use records the work and calls
// RecordCopyBacks take it (dispatches and recorded draws without BDA page tables, see
// AllowDeviceStaging; a synchronous draw would store the staging bytes from the CPU, which a
// device-local buffer cannot serve, so a draw that ends up synchronous is rebuilt unstaged).
// APS5_NO_DRAW_STAGING=1 keeps draws' elements in place. In an address-based build
// a written element inside one direct import region of the space becomes an overlay region
// (resolveOverlays), and AddressRanges cuts the import's range around it so that its pointers reach
// the shadow as its descriptor does. The
// shadow is per use, not resident: a reused build records its copy-in anew (RecordStagingCopies).
// Accepted trade-off, as for the misaligned copies above: the copy-back stores only the bytes the
// shader changed where the import still holds the copy-in (RecordChangedCopy), but a CPU write
// between the copy-in and the copy-back is rolled back at the unaligned ends of a range, in a region
// that is not 4-byte aligned and without a shadow copy; the staging window keeps the exposure to
// the elements named on the [buffers] staging line and APS5_TRACE_STAGING.
// APS5_NO_WRITTEN_SHADOW=1 and APS5_NO_ATOMIC_STAGING=1 bind those elements in place as before;
// APS5_WRITTEN_SHADOW_MIN_KIB / APS5_WRITTEN_SHADOW_MAX_KIB (16 / 2048, 8192 on a discrete GPU) bound
// the written window: on an integrated GPU a kernel streaming once through a large buffer (the
// engine's memcpy kernel over 4-8 MiB video frames) would only gain the two copies, while on a
// discrete GPU its stores into the host import cross the bus and cost more than the copies, so the
// window takes those elements there. APS5_ATOMIC_STAGE_MAX_KIB (1024) bounds the atomic one.
constexpr std::uint64_t SweptShadowMax = std::uint64_t{16} << 20u;
constexpr std::uint64_t DiscreteWrittenShadowMax = std::uint64_t{8} << 20u;
constexpr std::uint64_t DiscreteSweptShadowMax = std::uint64_t{256} << 20u;

bool writtenShadowEnabled() {
    static const bool disabled = std::getenv("APS5_NO_WRITTEN_SHADOW") != nullptr;
    return !disabled;
}

bool atomicStagingEnabled() {
    static const bool disabled = std::getenv("APS5_NO_ATOMIC_STAGING") != nullptr;
    return !disabled;
}

std::uint64_t kibSetting(const char* name, std::uint64_t defaultKib) {
    const char* value = std::getenv(name);
    return (value != nullptr ? std::strtoull(value, nullptr, 10) : defaultKib) << 10u;
}

std::uint64_t writtenShadowMin() {
    static const std::uint64_t bytes = kibSetting("APS5_WRITTEN_SHADOW_MIN_KIB", 16);
    return bytes;
}

std::uint64_t writtenShadowMax(bool discreteGpu) {
    static const std::uint64_t setting = kibSetting("APS5_WRITTEN_SHADOW_MAX_KIB", 0);
    if (setting != 0) return setting;
    return discreteGpu ? DiscreteWrittenShadowMax : std::uint64_t{2048} << 10u;
}

std::uint64_t atomicStageMax() {
    static const std::uint64_t bytes = kibSetting("APS5_ATOMIC_STAGE_MAX_KIB", 1024);
    return bytes;
}

std::uint64_t forcedReadStagingMax() {
    static const std::uint64_t bytes = kibSetting("APS5_FORCE_READ_STAGING_MAX_KIB", 0);
    return bytes;
}

bool persistentVramShadowable(std::uint64_t begin, std::uint64_t end) {
    if (end <= begin || end - begin > persistentVramRangeMax() || begin % 4u != 0) return false;
    const auto bytes = static_cast<std::size_t>(end - begin);
    return GuestMemory::Watched(begin, bytes) && !DirectMemoryAliased_nid_postfix(static_cast<std::uintptr_t>(begin), bytes);
}

bool unsafeDeviceHeaps() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_UNSAFE_DEVICE_HEAPS");
        const bool on = value != nullptr && value[0] != '\0' && value[0] != '0';
        if (on) std::fprintf(stderr, "[device-heaps] APS5_UNSAFE_DEVICE_HEAPS is set: address-based builds read and write device copies of host imports that are never copied back; results are wrong by design (diagnostic only)\n");
        return on;
    }();
    return enabled;
}

VkMemoryPropertyFlags copyBufferProperties(bool deviceLocal) {
    return deviceLocal ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT : (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
}

// [gputime] classes (APS5_PROFILE_GPU) of a build's GPU copies, barriers included: the copy-ins
// of its regions and their copy-backs (staged or host shadows alike).
constexpr auto StagingCopyInKey = Recorder::CommandClass::StagingIn;
constexpr auto StagingCopyBackKey = Recorder::CommandClass::StagingOut;

// APS5_PROFILE_DRAW: the GPU copies, reported in the [buffers] uploads line (cumulative), and the
// device-local staging counts, reported as [buffers] staging every 10 s (see reportStaging).
struct CopyStats {
    std::atomic<std::uint64_t> gpuCopies{0};
    std::atomic<std::uint64_t> gpuCopyBytes{0};
    std::atomic<std::uint64_t> gpuCopyBacks{0};
    std::atomic<std::uint64_t> gpuCopyBackBytes{0};
    // Written gpuCopy regions of a use that recorded no copy-back (a synchronous draw): stored
    // from the staging buffer by the CPU in WriteBack.
    std::atomic<std::uint64_t> stagingStores{0};
    // Staged regions copied in (every use), those with an atomic element, those of a reused build,
    // the bytes copied in and back, staged regions whose use recorded a copy-in but no copy-back
    // (counted when the build is reused or destroyed), and shadows the device refused.
    std::atomic<std::uint64_t> staged{0};
    std::atomic<std::uint64_t> stagedAtomic{0};
    std::atomic<std::uint64_t> stagedReused{0};
    std::atomic<std::uint64_t> stagedInBytes{0};
    std::atomic<std::uint64_t> stagedOutBytes{0};
    std::atomic<std::uint64_t> stagedLost{0};
    std::atomic<std::uint64_t> stagingRefused{0};
    std::atomic<std::int64_t> lastStagingReport{0};
};

CopyStats& Copies() {
    static CopyStats stats;
    return stats;
}

// A shadow the device cannot provide (device memory or the allocation count exhausted: every
// shadow is its own VkDeviceMemory, retained by cached builds) is no error: nullptr, and the
// region takes the path it would take without staging (Region::unstaged).
std::atomic<bool> deviceLocalFullForTests{false};

std::atomic<std::uint64_t> liveShadowBytes{0};
std::atomic<std::uint64_t> liveShadowLimit{std::numeric_limits<std::uint64_t>::max()};

std::uint64_t shadowBytesLimit(std::uint64_t heapBytes) {
    static const char* const setting = std::getenv("APS5_STAGING_SHADOW_MAX_MIB");
    if (setting != nullptr) return std::strtoull(setting, nullptr, 10) << 20u;
    return std::max<std::uint64_t>(std::uint64_t{256} << 20u, heapBytes / 16u);
}

bool deviceLocalHasRoom(const Context& context, std::size_t bytes) {
    if (deviceLocalFullForTests.load(std::memory_order_relaxed)) return false;
    static std::atomic<std::int64_t> checkedMs{std::numeric_limits<std::int64_t>::min()};
    static std::atomic<std::uint64_t> room{std::numeric_limits<std::uint64_t>::max()};
    static std::atomic<VkDevice> checkedDevice{VK_NULL_HANDLE};
    const auto nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    if (const auto last = checkedMs.load(std::memory_order_relaxed); last == std::numeric_limits<std::int64_t>::min() || nowMs - last >= 250 || checkedDevice.load(std::memory_order_relaxed) != context.device) {
        checkedDevice.store(context.device, std::memory_order_relaxed);
        VkPhysicalDeviceMemoryBudgetPropertiesEXT reported{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &reported};
        if (context.memoryProperties2 != nullptr && context.physical != VK_NULL_HANDLE) context.memoryProperties2(context.physical, &properties);
        std::optional<std::uint32_t> deviceHeap;
        for (std::uint32_t index = 0; index < context.memory.memoryTypeCount && !deviceHeap; ++index) {
            if ((context.memory.memoryTypes[index].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) deviceHeap = context.memory.memoryTypes[index].heapIndex;
        }
        if (!deviceHeap) {
            room.store(0, std::memory_order_relaxed);
            liveShadowLimit.store(shadowBytesLimit(0), std::memory_order_relaxed);
        } else {
            const auto heap = *deviceHeap;
            const auto budget = reported.heapBudget[heap];
            const auto usage = reported.heapUsage[heap];
            room.store(budget == 0 ? std::numeric_limits<std::uint64_t>::max() : usage + budget / 8u < budget ? budget - budget / 8u - usage : 0u, std::memory_order_relaxed);
            liveShadowLimit.store(shadowBytesLimit(budget != 0 ? budget : context.memory.memoryHeaps[heap].size), std::memory_order_relaxed);
        }
        checkedMs.store(nowMs, std::memory_order_relaxed);
    }
    return bytes <= room.load(std::memory_order_relaxed);
}

std::shared_ptr<Buffer> stagingBuffer(const Context& context, std::size_t bytes, VkBufferUsageFlags usage) {
    const bool room = deviceLocalHasRoom(context, bytes);
    if ((!room && (deviceLocalFullForTests.load(std::memory_order_relaxed) || RuntimeSwitches::Set(RuntimeSwitch::NoStagePoolReuse))) || liveShadowBytes.load(std::memory_order_relaxed) + bytes > liveShadowLimit.load(std::memory_order_relaxed)) {
        Copies().stagingRefused.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    try {
        if (auto buffer = Buffer::WithinDeviceLocalHeadroom(context, bytes, usage)) {
            liveShadowBytes.fetch_add(bytes, std::memory_order_relaxed);
            auto* shadow = buffer.get();
            return std::shared_ptr<Buffer>(shadow, [owner = std::move(buffer), bytes](Buffer*) mutable {
                owner.reset();
                liveShadowBytes.fetch_sub(bytes, std::memory_order_relaxed);
            });
        }
        static std::atomic<int> reported{0};
        if (reported.fetch_add(1, std::memory_order_relaxed) < 4) std::fprintf(stderr, "[buffers] staging shadow of %zu bytes refused: its device-local heap is within an eighth of its budget\n", bytes);
        Copies().stagingRefused.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    } catch (const std::exception& error) {
        static std::atomic<int> reported{0};
        if (reported.fetch_add(1, std::memory_order_relaxed) < 4) std::fprintf(stderr, "[buffers] staging shadow of %zu bytes refused: %s\n", bytes, error.what());
        Copies().stagingRefused.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
}

// APS5_TRACE_STAGING=1: every distinct staged range once, with its size and whether an atomic
// element lies in it, to see which elements the staging window admits at a stage.
void traceStaged(std::uint64_t begin, std::uint64_t end, bool atomic) {
    static const bool trace = std::getenv("APS5_TRACE_STAGING") != nullptr;
    if (!trace) return;
    static AgcDriver::Mutex mutex;
    static std::set<std::pair<std::uint64_t, std::uint64_t>> seen;
    std::lock_guard lock(mutex);
    if (!seen.insert({begin, end}).second) return;
    std::fprintf(stderr, "[staging] 0x%llx+0x%llx (%.1f KiB)%s\n", static_cast<unsigned long long>(begin), static_cast<unsigned long long>(end - begin), (end - begin) / 1024.0, atomic ? " atomic" : "");
}

class AdaptiveStagingGate {
public:
    static AdaptiveStagingGate& Get() {
        static AdaptiveStagingGate instance;
        return instance;
    }

    static bool Enabled() {
        static const bool disabled = std::getenv("APS5_NO_ADAPTIVE_STAGING") != nullptr;
        return !disabled;
    }

    bool InPlace(std::uint64_t begin, std::uint64_t end, bool use) {
        if (!Enabled()) return false;
        std::lock_guard lock(mutex);
        if (!stampsRequested) {
            Recorder::RequestBatchStamps();
            policy.report = [](const std::string& line) { AgcDriver::ProfilePrint_nid_no_patch("%s\n", line.c_str()); };
            stampsRequested = true;
        }
        const auto [frames, busyMs] = Recorder::StagingFrameBusy();
        const auto nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
        return policy.InPlace(begin, end, use, frames, busyMs, nowMs);
    }

private:
    std::mutex mutex;
    AdaptiveStaging policy;
    bool stampsRequested = false;
};

void reportStaging() {
    auto& stats = Copies();
    const auto nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    auto last = stats.lastStagingReport.load();
    if (nowMs - last < 10000 || !stats.lastStagingReport.compare_exchange_strong(last, nowMs)) return;
    // One reporter per period (the exchange above), so the previous totals need no lock.
    static std::uint64_t lastStaged = 0, lastIn = 0, lastOut = 0;
    const auto staged = stats.staged.load();
    const auto in = stats.stagedInBytes.load();
    const auto out = stats.stagedOutBytes.load();
    AgcDriver::ProfilePrint_nid_no_patch("[buffers] staging: %llu regions staged device-local (%llu with atomics, %llu of reused builds), %.0f KiB copied in, %.0f KiB copied back, %llu without copy-back, %llu shadows refused, %llu MiB in live shadows (limit %llu MiB); last 10 s: %llu regions, %.0f KiB in, %.0f KiB back\n", static_cast<unsigned long long>(staged), static_cast<unsigned long long>(stats.stagedAtomic.load()), static_cast<unsigned long long>(stats.stagedReused.load()), in / 1024.0, out / 1024.0, static_cast<unsigned long long>(stats.stagedLost.load()), static_cast<unsigned long long>(stats.stagingRefused.load()), static_cast<unsigned long long>(liveShadowBytes.load() >> 20u), static_cast<unsigned long long>(liveShadowLimit.load() >> 20u), static_cast<unsigned long long>(staged - lastStaged), (in - lastIn) / 1024.0, (out - lastOut) / 1024.0);
    lastStaged = staged;
    lastIn = in;
    lastOut = out;
}

}

void ShutdownGuestBufferWorkers() {
    RefreshPool::Shutdown();
}

GuestBufferMemory::~GuestBufferMemory() {
    if (space != nullptr && spaceHeldThrough != 0 && retention != nullptr) {
        retention->device = space->device;
        retention->recorder = spaceHeldBy;
        retention->serial = spaceHeldThrough;
        retention->space = std::move(space);
        pushRetained(retention.release());
    }
    releaseHeapReferences();
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    if (!profile) return;
    // A staged region whose last use recorded its copy-in but no copy-back (the use threw before
    // RecordCopyBacks, or never dispatched): whatever the shader stored stayed in the shadow.
    for (const auto& region : regions) {
        if (region.gpuCopy && region.deviceLocal && !region.copiedBack) Copies().stagedLost.fetch_add(1, std::memory_order_relaxed);
    }
}

bool GuestBufferMemory::gpuCopyEligible(const Region& region) const {
    if (!gpuCopiesEnabled() || region.sparse || !(region.hostBacked || region.writable)) return false;
    return region.end - region.begin <= gpuCopyLimit();
}

bool GuestBufferMemory::copyBehindGpuWork(const Region& region, bool locked) const {
    if (!gpuCopiesEnabled() || region.sparse || !(region.hostBacked || region.writable)) return false;
    const auto* recorder = Recorder::Active();
    if (recorder == nullptr) return false;
    const auto bytes = static_cast<std::size_t>(region.end - region.begin);
    const std::array<std::pair<std::uint64_t, std::uint64_t>, 1> range{{{region.begin, region.end}}};
    const bool written = locked ? recorder->PendingWriteOverlaps(region.begin, bytes) : Recorder::SnapshotWriteOverlaps(region.begin, bytes);
    return written || StorageTexture::AnyPendingOverlaps(range) || AnyShadowedOverlaps(region.begin, bytes);
}

bool GuestBufferMemory::bindableInPlace(std::uint64_t offset, bool addressable) const {
    if (adjustedRegions && !addressable) return offset % 4 == 0;
    return offset % context.limits.minStorageBufferOffsetAlignment == 0;
}

bool GuestBufferMemory::stagingEligible(const Region& region, bool addressable) const {
    return !region.adaptiveInPlace && stagingWanted(region, addressable);
}

bool GuestBufferMemory::adaptiveInPlace(const Region& region, bool use) const {
    if (!region.swept || region.atomic || region.overlay) return false;
    return AdaptiveStagingGate::Get().InPlace(region.begin, region.end, use);
}

bool GuestBufferMemory::StagingDecisionsCurrent() const {
    if (!coherentReadsCurrent()) return false;
    if (passStaging) {
        const bool shared = RuntimeSwitches::Set(RuntimeSwitch::PassStaging);
        for (const auto& region : regions) {
            if (region.gpuCopy && region.deviceLocal && region.sharedShadow != shared) return false;
        }
    }
    if (!AdaptiveStagingGate::Enabled()) return true;
    for (const auto& region : regions) {
        if (!(region.gpuCopy && region.deviceLocal) && !region.adaptiveInPlace) continue;
        if (adaptiveInPlace(region, true) != region.adaptiveInPlace) return false;
    }
    return true;
}

bool GuestBufferMemory::stagingWanted(const Region& region, bool addressable) const {
    if (!stagingAllowed || (addressable && !region.overlay) || region.unstaged || !gpuCopiesEnabled() || region.sparse || region.mirror != nullptr) return false;
    if (region.persistentVram && (!addressable || region.overlay) && region.end - region.begin >= persistentVramRangeMin()) {
        static const int kinds = [] {
            const char* value = std::getenv("APS5_PERSISTENT_VRAM_KINDS");
            if (value == nullptr) return 0;
            return std::strcmp(value, "read") == 0 ? 1 : std::strcmp(value, "written") == 0 ? 2 : std::strcmp(value, "none") == 0 ? 3 : 0;
        }();
        const bool written = WritesOverlap(region.begin, static_cast<std::size_t>(region.end - region.begin));
        if (kinds == 0 || (kinds == 1 && !written) || (kinds == 2 && written)) return true;
    }
    return defaultStagingWanted(region);
}

bool GuestBufferMemory::defaultStagingWanted(const Region& region) const {
    const auto bytes = region.end - region.begin;
    if (!WritesOverlap(region.begin, static_cast<std::size_t>(bytes))) return forcedReadStagingMax() != 0 && bytes <= forcedReadStagingMax();
    if (region.atomic && atomicStagingEnabled() && bytes <= atomicStageMax()) return true;
    return writtenShadowEnabled() && bytes >= writtenShadowMin() && bytes <= (region.swept ? std::max(writtenShadowMax(context.discreteGpu), context.discreteGpu ? DiscreteSweptShadowMax : SweptShadowMax) : writtenShadowMax(context.discreteGpu));
}

bool GuestBufferMemory::overlayCandidate(const Region& inside, bool readOnly) const {
    return !readOnly && bdaStagingEnabled() && stagingAllowed && addressStaging && gpuCopiesEnabled() && writtenShadowEnabled() && inside.direct != nullptr && inside.mirror == nullptr && !inside.sparse && Recorder::Active() != nullptr;
}

ImpliedWrite GuestBufferMemory::impliedWrite(const Region& inside, const Region& cluster, bool declared, bool misaligned) {
    const auto minimum = impliedInPlaceMinimum();
    if (declared) return ImpliedWrite::DeclaredWrite;
    if (minimum == 0) return ImpliedWrite::SwitchedOff;
    if (misaligned) return ImpliedWrite::Misaligned;
    if (!inside.writable) return ImpliedWrite::ReadOnlyMemory;
    return cluster.end - cluster.begin < minimum ? ImpliedWrite::BelowMinimum : ImpliedWrite::InPlace;
}

ImpliedWriteCounters ImpliedWriteTotals() {
    const auto& stats = ImpliedWriteTallies();
    ImpliedWriteCounters totals;
    for (std::size_t index = 0; index < ImpliedWriteCount; ++index) totals.implied[index] = stats.implied[index].Read();
    totals.declaredStaged = stats.declaredStaged.Read();
    totals.verified = stats.verified.load(std::memory_order_relaxed);
    return totals;
}

void GuestBufferMemory::countImpliedInPlace() const {
    for (const auto& element : impliedElements) ImpliedWriteTallies().implied[static_cast<std::size_t>(element.outcome)].Add(element.elements, element.end - element.begin);
}

void GuestBufferMemory::verifyImpliedInPlace() const {
    const auto every = impliedVerifyEvery();
    if (every == 0 || space == nullptr || std::none_of(impliedElements.begin(), impliedElements.end(), [](const auto& element) { return element.outcome == ImpliedWrite::InPlace; })) return;
    auto& stats = ImpliedWriteTallies();
    if ((stats.builds.fetch_add(1, std::memory_order_relaxed) + 1) % every != 0) return;
    const auto ranges = AddressRanges();
    for (const auto& element : impliedElements) {
        if (element.outcome != ImpliedWrite::InPlace) continue;
        const auto refuse = [&](const char* what, std::uint64_t at) {
            char text[256];
            std::snprintf(text, sizeof(text), "APS5_VERIFY_IMPLIED_WRITES_IN_PLACE: the element at 0x%llx+0x%llx written only through computed addresses %s at 0x%llx", static_cast<unsigned long long>(element.begin), static_cast<unsigned long long>(element.end - element.begin), what, static_cast<unsigned long long>(at));
            throw std::runtime_error(text);
        };
        const auto* bound = owner(element.begin, element.end);
        if (bound == nullptr || element.begin < bound->begin || element.end > bound->end || bound->direct == nullptr) refuse("is not served by a host import", element.begin);
        if (!WritesOverlap(element.begin, static_cast<std::size_t>(element.end - element.begin))) refuse("has no write note", element.begin);
        const auto device = bound->direct->address + (element.begin - bound->direct->base);
        auto reached = element.begin;
        for (auto range = std::partition_point(ranges.begin(), ranges.end(), [&](const auto& candidate) { return candidate.end <= element.begin; }); range != ranges.end() && range->begin < element.end; ++range) {
            if (range->begin > reached) refuse("has a hole in the address table", reached);
            if (range->deviceAddress + (reached - range->begin) != device + (reached - element.begin)) refuse("reaches other bytes through the address table than through its descriptor", reached);
            if ((range->permissions & ShaderRecompiler::BdaAbi::Write) == 0u) refuse("is read-only in the address table", reached);
            reached = range->end;
        }
        if (reached < element.end) refuse("has a hole in the address table", reached);
    }
    stats.verified.fetch_add(1, std::memory_order_relaxed);
}

void GuestBufferMemory::resolveOverlays() {
    std::vector<std::size_t> members;
    for (std::size_t index = 0; index < regions.size(); ++index) {
        if (regions[index].overlay) members.push_back(index);
    }
    if (members.empty()) return;
    std::vector<bool> drop(regions.size(), false);
    if (space == nullptr) {
        for (const auto member : members) drop[member] = true;
    }
    std::sort(members.begin(), members.end(), [&](std::size_t left, std::size_t right) { return regions[left].begin < regions[right].begin; });
    for (std::size_t first = 0; space != nullptr && first < members.size();) {
        Region cluster{regions[members[first]].begin, regions[members[first]].end, true, {}, nullptr};
        cluster.overlay = true;
        auto last = first;
        std::uint32_t impliedMembers = 0;
        bool misaligned = false;
        for (; last < members.size() && (last == first || regions[members[last]].begin < cluster.end); ++last) {
            impliedMembers += regions[members[last]].implied ? 1u : 0u;
            misaligned = misaligned || regions[members[last]].begin % context.limits.minStorageBufferOffsetAlignment != 0;
            cluster.end = std::max(cluster.end, regions[members[last]].end);
            cluster.atomic = cluster.atomic || regions[members[last]].atomic;
            cluster.swept = cluster.swept || regions[members[last]].swept;
        }
        cluster.persistentVram = persistentVramAddressedEnabled() && context.bufferDeviceAddress && context.hostImportAlignment != 0 && Recorder::Active() != nullptr && persistentVramShadowable(cluster.begin, cluster.end) && persistentVramAvailable(context, cluster.begin, cluster.end);
        const auto crosses = [&](std::uint64_t begin, std::uint64_t end) { return begin < cluster.end && cluster.begin < end && (begin < cluster.begin || end > cluster.end); };
        const Region* inside = nullptr;
        bool keep = baseOverlap(cluster.begin, cluster.end, &inside) == BaseOverlap::Inside && inside != nullptr && inside->direct != nullptr && inside->mirror == nullptr && stagingEligible(cluster, true);
        keep = keep && std::none_of(servedInsideBase.begin(), servedInsideBase.end(), [&](const auto& range) { return crosses(range.first, range.second); });
        keep = keep && std::none_of(regions.begin(), regions.end(), [&](const Region& region) { return !region.overlay && region.begin < cluster.end && cluster.begin < region.end; });
        if (impliedMembers != 0) {
            const auto outcome = keep ? impliedWrite(*inside, cluster, impliedMembers != last - first, misaligned) : ImpliedWrite::NotStageable;
            keep = keep && (outcome != ImpliedWrite::InPlace || cluster.persistentVram);
            if (!keep) impliedElements.push_back({cluster.begin, cluster.end, impliedMembers, outcome});
            for (auto member = first; member < last; ++member) regions[members[member]].impliedWrite = outcome;
        }
        for (auto member = first; member < last; ++member) drop[members[member]] = !keep;
        first = last;
    }
    std::size_t kept = 0;
    for (std::size_t index = 0; index < regions.size(); ++index) {
        if (drop[index]) continue;
        if (kept != index) regions[kept] = std::move(regions[index]);
        ++kept;
    }
    regions.erase(regions.begin() + static_cast<std::ptrdiff_t>(kept), regions.end());
}

namespace {

class UploadStageClock {
public:
    explicit UploadStageClock(std::array<std::uint64_t, static_cast<std::size_t>(GuestBufferMemory::UploadStage::Count)>& totals) : totals(totals), on(std::getenv("APS5_PROFILE_DRAW") != nullptr), last(on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}) {}
    void Lap(GuestBufferMemory::UploadStage stage) {
        if (!on) return;
        const auto now = std::chrono::steady_clock::now();
        totals[static_cast<std::size_t>(stage)] += static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(now - last).count());
        last = now;
    }
    void Add(GuestBufferMemory::UploadStage stage, std::uint64_t microseconds) {
        if (on) totals[static_cast<std::size_t>(stage)] += microseconds;
    }
    void Restart() {
        if (on) last = std::chrono::steady_clock::now();
    }

private:
    std::array<std::uint64_t, static_cast<std::size_t>(GuestBufferMemory::UploadStage::Count)>& totals;
    bool on;
    std::chrono::steady_clock::time_point last;
};

}

void GuestBufferMemory::UploadPrepare(bool addressable) {
    Require(!prepared && !uploaded, "guest memory was already uploaded");
    UploadStageClock stages(uploadStageUs);
    prepared = true;
    resolveOverlays();
    servedInsideBase.clear();
    const bool orderedDisjoint = std::adjacent_find(regions.begin(), regions.end(), [](const Region& previous, const Region& next) {
        return previous.begin >= next.begin || previous.end > next.begin;
    }) == regions.end();
    std::vector<std::uint32_t> order;
    if (!orderedDisjoint) {
        order.resize(regions.size());
        std::iota(order.begin(), order.end(), 0u);
        std::sort(order.begin(), order.end(), [&](std::uint32_t left, std::uint32_t right) { return regions[left].begin < regions[right].begin; });
    }
    // Merged regions stay sparse when either part covered uncommitted pages.
    const auto mergeBacked = [](Region& into, const Region& from) {
        if (!into.sparse && !from.sparse) return;
        auto ranges = into.sparse ? into.backed : decltype(into.backed){{into.begin, into.end}};
        if (from.sparse) ranges.insert(ranges.end(), from.backed.begin(), from.backed.end());
        else ranges.emplace_back(from.begin, from.end);
        std::sort(ranges.begin(), ranges.end());
        into.backed.clear();
        for (const auto& range : ranges) {
            if (!into.backed.empty() && range.first <= into.backed.back().second) into.backed.back().second = std::max(into.backed.back().second, range.second);
            else into.backed.push_back(range);
        }
        const auto end = std::max(into.end, from.end);
        into.sparse = !(into.backed.size() == 1 && into.backed.front().first <= into.begin && into.backed.front().second >= end);
        if (!into.sparse) into.backed.clear();
    };
    std::vector<Region> merged;
    merged.reserve(order.size());
    for (const auto index : order) {
        auto& region = regions[index];
        if (!merged.empty() && region.begin < merged.back().end) {
            auto& previous = merged.back();
            if (previous.mirror != nullptr || region.mirror != nullptr) {
                // A descriptor range inside a mirrored image range binds the mirror's bytes (registered
                // ranges never overlap, so the other part is such a descriptor; it sorts first when it
                // starts at the range's base). Writes into a read-only mirror are never stored. One
                // crossing the mirror's end cannot be served by it: this build copies the range.
                if (previous.mirror == nullptr) std::swap(previous, region);
                Require(region.mirror == nullptr, "image mirrors overlap");
                if (region.begin >= previous.begin && region.end <= previous.end && servesView(previous, std::max(region.lastView, region.begin))) continue;
                if (previous.mirror->sparse) previous.backed = clipPieces(previous.mirror->committed, previous.begin, previous.end);
                previous.mirror = nullptr;
                previous.hostBacked = true;
            }
            mergeBacked(previous, region);
            previous.lastView = std::max({previous.lastView, region.lastView, region.begin});
            if (region.end > previous.end) previous.direct = nullptr;
            previous.atomic = previous.atomic || region.atomic;
            previous.elements += region.elements;
            previous.swept = previous.swept || region.swept;
            previous.sparseHeap = previous.sparseHeap || region.sparseHeap;
            // A range starting before the mirror (only possible after the swap) keeps its prefix; the
            // earlier merged region ends at or before it, so the merged list stays sorted.
            previous.begin = std::min(previous.begin, region.begin);
            if (previous.hostBacked || region.hostBacked) {
                // Live guest bytes back the merged range, so snapshots inside it add nothing.
                previous.hostBacked = true;
                previous.writable = previous.writable || region.writable;
                previous.snapshot.clear();
                previous.end = std::max(previous.end, region.end);
                continue;
            }
            Require(previous.writable == region.writable, "writable guest memory overlaps an immutable snapshot");
            if (!region.writable) {
                const auto offset = static_cast<std::size_t>(region.begin - previous.begin);
                const auto overlap = static_cast<std::size_t>(std::min(previous.end, region.end) - region.begin);
                Require(std::memcmp(previous.snapshot.data() + offset, region.snapshot.data(), overlap) == 0, "inconsistent overlapping guest snapshots");
                if (region.end > previous.end) previous.snapshot.insert(previous.snapshot.end(), region.snapshot.begin() + overlap, region.snapshot.end());
            }
            previous.end = std::max(previous.end, region.end);
        } else {
            merged.push_back(std::move(region));
        }
    }
    if (!orderedDisjoint) regions = std::move(merged);
    static const bool wholeRegionWrites = std::getenv("APS5_NO_WHOLE_REGION_WRITES") == nullptr;
    if (wholeRegionWrites && !writes.empty()) {
        const auto declaredStores = writes;
        std::vector<BufferElementRange> elements;
        elements.reserve(reads.size() + declaredStores.size());
        for (const auto& [begin, end] : reads) elements.push_back({begin, end, false});
        for (const auto& [begin, end] : declaredStores) elements.push_back({begin, end, true});
        for (const auto& [begin, end] : StoredBufferSpans(std::move(elements))) {
            if (std::any_of(declaredStores.begin(), declaredStores.end(), [&](const auto& range) { return range.first <= begin && end <= range.second; })) continue;
            const auto after = std::upper_bound(regions.begin(), regions.end(), begin, [](std::uint64_t value, const Region& region) { return value < region.begin; });
            if (after == regions.begin()) continue;
            const auto& region = *std::prev(after);
            if (region.mirror != nullptr || region.sparse || !region.writable || end > region.end) continue;
            writes.emplace_back(begin, end);
        }
    }
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    stages.Lap(UploadStage::PrepareMerge);
    const auto started = std::chrono::steady_clock::now();
    if (epochUploadsFirstEnabled()) findEpochHeld(addressable);
    for (auto& region : regions) {
        Require(region.end - region.begin <= std::numeric_limits<std::size_t>::max(), "guest GPU allocation size overflow");
        // Served by a lease mirror, brought up to date when it was acquired.
        if (region.epochHeld || region.mirror != nullptr || region.direct != nullptr || !mirrorsEnabled()) continue;
        // A descriptor range inside a mirrored image range binds the mirror's sub-range. Looked up
        // before the imports: the image can never be imported, and the import fallback would acquire
        // a registry lease for it on nearly every descriptor upload.
        auto mirror = findMirror(context, region.begin, region.end);
        if (mirror == nullptr) {
            const auto range = fixedImageRange(region.begin, region.end);
            if (range != nullptr && (region.begin - range->address) % context.limits.minStorageBufferOffsetAlignment == 0) {
                std::vector<RefreshBlock> unused;
                mirror = acquireMirror(context, range, unused, false);
                if (mirror != nullptr) sweepMirrors();
            }
        }
        if (mirror == nullptr || (region.begin - mirror->base) % context.limits.minStorageBufferOffsetAlignment != 0) continue;
        // A read-only mirror's bytes never change while its Range exists; a writable one is
        // refreshed by UploadFinish (the refresh may wait for recorded work). Either is confirmed
        // there, under the lock, before it serves the region: the Range can go between the stages,
        // and until then the region keeps its snapshot for the copy it would need instead.
        region.pending = mirror->writable;
        region.mirror = std::move(mirror);
        region.subrangeMirror = true;
    }
    stages.Lap(UploadStage::PrepareMirrors);
    // Imports already serving regions, taken under one hold of the import lock so every pointer
    // belongs to the same registry epoch (UploadFinish trusts them while the epoch is unchanged). No
    // reconcile and no new import here: retiring one hands its buffer to the recorder, and a region
    // without an import waits for UploadFinish, which may make one.
    for (auto& region : regions) region.persistentVram = persistentVramEnabled() && (!addressable || (region.overlay && persistentVramAddressedEnabled() && context.bufferDeviceAddress)) && context.hostImportAlignment != 0 && !persistentContested(region.begin, region.end) && Recorder::Active() != nullptr && region.mirror == nullptr && !region.sparse && persistentVramShadowable(region.begin, region.end);
    if (context.hostImportAlignment != 0) {
        auto& state = Imports();
        std::lock_guard lock(state.mutex);
        if (importFloor == 0) importFloor = state.useCounter + 1;
        const bool stale = importsStale(context, state);
        for (auto& region : regions) {
            if (region.epochHeld || region.mirror != nullptr) continue;
            if (sparseHeapCandidate(region)) {
                region.direct = nullptr;
                region.pending = true;
                continue;
            }
            // An import found when the lease was acquired is reused while none was dropped since.
            const HostImport* entry = region.direct != nullptr && state.epoch == importsEpoch ? region.direct : nullptr;
            region.direct = nullptr;
            if (stale) {
                region.pending = true;
                continue;
            }
            if (entry == nullptr) entry = findImport(state, region.begin, region.end);
            if (entry == nullptr) {
                region.pending = true;
                continue;
            }
            // Misaligned inside an import: copied, whatever the registry does meanwhile. By the GPU
            // when eligible (see Region::gpuCopy): UploadFinish records the copy from the import it
            // confirms then (the pointer is provisional, as for an aligned region); the buffer the
            // copy fills is made here, without the device lock, and serves the CPU fallback too. A
            // staged region (see stagingEligible) takes the same path, aligned or not, with a
            // device-local buffer that the CPU fallback replaces (none without a recorder to
            // record the copies: UploadFinish then binds the region in place).
            region.adaptiveInPlace = Recorder::Active() != nullptr && stagingWanted(region, addressable) && adaptiveInPlace(region, true);
            bool staged = Recorder::Active() != nullptr && stagingEligible(region, addressable);
            const bool misaligned = !bindableInPlace(HostImportOffset(*entry, region.begin), addressable);
            if (staged) {
                const auto allocateStart = std::chrono::steady_clock::now();
                region.buffer = regionShadow(region, addressable);
                if (profile) allocateUs.fetch_add(microsecondsSince(allocateStart), std::memory_order_relaxed);
                if (region.buffer == nullptr) {
                    // No shadow to be had: in place when aligned, else the host copy below.
                    region.unstaged = true;
                    staged = false;
                }
            }
            if (misaligned || staged) {
                if (!staged) {
                    if (!gpuCopyEligible(region) && !copyBehindGpuWork(region, false)) continue;
                    const auto allocateStart = std::chrono::steady_clock::now();
                    region.buffer = std::make_shared<Buffer>(context, static_cast<std::size_t>(region.end - region.begin), gpuCopyUsage(context, addressable), copyBufferProperties(false));
                    if (profile) allocateUs.fetch_add(microsecondsSince(allocateStart), std::memory_order_relaxed);
                }
                region.deviceLocal = staged;
                region.direct = entry;
                region.pending = true;
                continue;
            }
            // Provisional until UploadFinish confirms it against the epoch; the snapshot stays for
            // the copy the region falls back to when the import is gone and none can be made.
            region.direct = entry;
            // Storage results pending in the range are flushed by UploadFinish.
            region.pending = true;
        }
        importsEpoch = state.epoch;
    }
    if (profile) importUs.fetch_add(microsecondsSince(started), std::memory_order_relaxed);
    stages.Lap(UploadStage::PrepareImports);
    // Copies that need no device work: a range no descriptor writes needs no reference copy, and
    // GuestMemory::Read stores pending GPU results first (the flush hook locks for itself).
    for (auto& region : regions) {
        if (region.pending || region.mirror != nullptr || region.direct != nullptr) continue;
        if (sparseHeapCandidate(region) || ((unordered || ahead) && (region.hostBacked || region.writable)) || (region.writable && WritesOverlap(region.begin, static_cast<std::size_t>(region.end - region.begin)))) {
            region.pending = true;
            continue;
        }
        copyRegion(region, addressable);
        countStageReason(StageReason::CpuCopy, region.end - region.begin);
    }
    stages.Lap(UploadStage::PrepareCopies);
}

void GuestBufferMemory::completeSpaceWrites() const {
    auto* recorder = Recorder::Active();
    if (recorder == nullptr || Recorder::InCompletion() || !AnyPendingCpuWrites(context)) return;
    const auto& base = space->base;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> writes;
    std::vector<std::size_t> candidates;
    std::size_t next = 0;
    while (next < base.size()) {
        recorder->PendingWriteRanges(writes);
        OverlappedRanges(base, next, writes, candidates);
        next = base.size();
        for (const auto index : candidates) {
            if (!CompletePendingCpuWrites(context, base[index].begin, static_cast<std::size_t>(base[index].end - base[index].begin))) continue;
            next = index + 1;
            break;
        }
    }
}

void GuestBufferMemory::UploadFinish(bool addressable, std::optional<std::pair<std::uint64_t, std::size_t>> htileClear) {
    Require(prepared && !uploaded, "guest memory upload was not prepared");
    UploadStageClock stages(uploadStageUs);
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    const auto started = std::chrono::steady_clock::now();
    const bool lazy = persistentVramLazyEnabled();
    std::vector<LazyKey> lazyOwn;
    if (lazy) {
        for (const auto& region : regions) {
            if (region.persistentVram) lazyOwn.emplace_back(region.begin, region.end);
        }
    }
    const LazyExemptScope lazyScope(lazyOwn);
    if (addressable) StoreDepthExpandWrites(context);
    for (const auto& region : regions) CompletePendingCpuWrites(context, region.begin, static_cast<std::size_t>(region.end - region.begin));
    if (space != nullptr) completeSpaceWrites();
    uploaded = true;
    {
        auto& state = Mirrors();
        std::lock_guard lock(state.mutex);
        const auto stamp = ++state.dispatchCounter;
        for (const auto& region : regions) {
            if (region.mirror != nullptr) region.mirror->lastDispatch = stamp;
        }
        if (space != nullptr) {
            for (auto* mirror : space->mirrors) mirror->lastDispatch = stamp;
        }
    }
    for (const auto& region : regions) static_cast<void>(FlushDepthPlanes(region.begin, static_cast<std::size_t>(region.end - region.begin)));
    for (const auto& [begin, end] : writes) RequireNoResidentDepthRead_nid_no_patch(begin, static_cast<std::size_t>(end - begin), htileClear);
    for (const auto& [begin, end] : writes) StorageTexture::FlushPending(begin, static_cast<std::size_t>(end - begin), nullptr, "written buffer range");
    if (addressable) {
        for (const auto& [begin, end] : reads) StorageTexture::FlushPending(begin, static_cast<std::size_t>(end - begin), nullptr, "imported buffer region");
    }
    stages.Lap(UploadStage::FinishFlushes);
    if (context.hostImportAlignment != 0) {
        auto& state = Imports();
        std::lock_guard lock(state.mutex);
        state.buildFloor = importFloor != 0 ? importFloor : state.useCounter + 1;
    }
    // Registered ranges to import from. Address-based shaders hold their lease until write-back;
    // descriptor-only uploads acquire one only when the registry changed or an import must be made
    // (a lease copies every registered range's shared_ptr under the registry lock), so the guest can
    // keep managing memory.
    GuestAllocations::Lease acquired;
    GuestAllocations::Lease nearby;
    std::uint64_t nearBegin = 0;
    std::uint64_t nearEnd = 0;
    const bool local = IncrementalAddressSpace() && importWindow.load(std::memory_order_relaxed) != 0;
    const auto importRanges = [&](const HostImports* state, std::uint64_t begin, std::uint64_t end) -> const GuestAllocations::Lease& {
        if (!lease.empty()) return lease;
        if (space != nullptr && !space->lease.empty()) return space->lease;
        if (!local) {
            if (acquired.empty()) acquired = GuestAllocations::GuestAllocationsAcquire_nid_postfix();
            return acquired;
        }
        if (begin < nearBegin || end > nearEnd) {
            nearby = accessLease(state, begin, end);
            nearBegin = begin;
            nearEnd = end;
        }
        return nearby;
    };
    const auto reconcile = [&](HostImports& state) {
        if (!importsStale(context, state) || (local && reconcileLoggedImports(context, state))) return;
        if (local) refreshImports(context, state, GuestAllocations::GuestAllocationsAcquire_nid_postfix());
        else refreshImports(context, state, importRanges(&state, 0, 1));
    };
    // Sub-range mirrors were found by UploadPrepare, possibly long before this lock was taken: one
    // whose Range went meanwhile (the guest reprotected its image) is dropped as findMirror would
    // have dropped it, and the region takes the import or copy path below instead; a confirmed one
    // serves the region, so its snapshot goes. (Lease mirrors need no check: the lease pins their
    // Range.)
    for (auto& region : regions) {
        if (region.mirror == nullptr || !region.subrangeMirror) continue;
        if (region.mirror->range.expired()) {
            region.mirror = nullptr;
            region.subrangeMirror = false;
            region.pending = true;
            continue;
        }
        region.snapshot.clear();
        std::lock_guard lock(Mirrors().mutex);
        ++Mirrors().subranges;
    }
    if (epochUploadsFirstEnabled()) serveEpochHeld(addressable);
    bool importsRefreshed = false;
    if (context.hostImportAlignment != 0) {
        auto& state = Imports();
        std::lock_guard lock(state.mutex);
        reconcile(state);
        importsRefreshed = true;
        const bool straddleJoins = joinStraddleEnabled();
        for (const auto& region : regions) {
            if (!region.pending || region.mirror != nullptr || region.direct != nullptr || sparseHeapCandidate(region)) continue;
            if (findImport(state, region.begin, region.end) != nullptr) continue;
            const auto& ranges = importRanges(&state, region.begin, region.end);
            if (runCovers(ranges, region.begin, region.end)) continue;
            static_cast<void>(importJoined(context, state, region.begin, region.end, ranges, straddleJoins && !region.sparse && (region.hostBacked || region.writable)));
        }
    }
    if (space != nullptr && context.hostImportAlignment != 0) {
        // The space's regions were confirmed against the imports when it was built; one check that
        // none was retired since (a mirror refresh or a flush between the stages can reconcile
        // them). If one was, every region takes the per-build path below, which re-resolves each
        // pointer instead of trusting it.
        auto& state = Imports();
        std::lock_guard lock(state.mutex);
        reconcile(state);
        importsRefreshed = true;
        if (state.epoch != space->importsEpoch) {
            Spaces().dissolvedImports.fetch_add(1, std::memory_order_relaxed);
            dissolveSpace(true);
        }
    }
    // Regions the GPU copies out of their import (see Region::gpuCopy), recorded together below.
    // No recorder (tests) keeps them on the CPU path.
    auto* recorder = Recorder::Active();
    std::vector<Region*> gpuCopies;
    // One clock pair around the loop (an address-based build has ~1200 regions): the [buffers]
    // 'import lookup' is the loop less the mirror refreshes and the CPU copies, timed apart.
    stages.Lap(UploadStage::FinishImports);
    const auto loopStart = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    std::uint64_t refreshUs = 0;
    std::uint64_t copyUs = 0;
    std::uint64_t heapsBegin = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t heapsEnd = 0;
    if (addressable && space != nullptr && !space->base.empty()) {
        heapsBegin = space->base.front().begin;
        heapsEnd = space->base.back().end;
    }
    if (lazy && space != nullptr && GuestBufferMemory::LazyCopyBacksHeld() != 0) {
        const LazySiteScope site("address-space base region");
        for (const auto& region : space->base) flushLazyWaiting(region.begin, region.end, LazyReason::Gpu, true);
    }
    static std::atomic<int> sparseImports{0};
    for (auto& region : regions) {
        if (!region.pending) continue;
        region.pending = false;
        const auto bytes = region.end - region.begin;
        if (region.mirror != nullptr) {
            // A writable sub-range mirror: refreshed here, where waiting for recorded work is allowed.
            // Read-only mirrors are never written back; a writable one is diffed for this sub-range
            // at write-back.
            const auto refreshStart = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (lazy) {
                const LazySiteScope site("mirror refresh");
                flushLazyWaiting(region.begin, region.end, LazyReason::Gpu, false);
            }
            refreshMirror(*region.mirror, region.begin, bytes);
            if (profile) refreshUs += microsecondsSince(refreshStart);
            continue;
        }
        bool copyOnGpu = false;
        if (lazy && context.hostImportAlignment != 0 && region.direct == nullptr && lazyHeldOver(region.begin & ~std::uint64_t{4095}, (region.end + 4095u) & ~std::uint64_t{4095}) && ExistingHostImportFor(context, region.begin, static_cast<std::size_t>(bytes)) == nullptr) {
            const LazySiteScope site("import made over held pages");
            noteLazyImportBlocked();
            flushLazyWaiting(region.begin, region.end, LazyReason::Cpu, false);
        }
        if (context.hostImportAlignment != 0) {
            auto& state = Imports();
            std::lock_guard lock(state.mutex);
            // Imports are made on demand for the registered range around each region.
            if (!importsRefreshed) {
                reconcile(state);
                importsRefreshed = true;
            }
            // An import taken by UploadPrepare (or at the lease) is still the registry's unless one
            // was dropped since.
            const HostImport* entry = region.direct != nullptr && state.epoch == importsEpoch ? region.direct : nullptr;
            region.direct = nullptr;
            if (entry == nullptr) entry = findImport(state, region.begin, region.end);
            const bool sparseRun = region.sparseHeap && region.sparse;
            if (entry == nullptr && !sparseRun) {
                entry = importAccess(context, state, region.begin, region.end, importRanges(&state, region.begin, region.end), ImportRequester::Build);
            }
            bool runImport = false;
            static const bool sparseImport = std::getenv("APS5_NO_SPARSE_HEAP_IMPORT") == nullptr;
            if (sparseImport && entry == nullptr && sparseRun && !region.backed.empty() && region.backed.front().first == region.begin) {
                const auto committedEnd = region.backed.back().second;
                const auto neededEnd = std::min(region.end, std::max(committedEnd, std::max(region.lastView, region.begin) + 4u));
                const auto covers = [&](const HostImport* candidate) { return candidate != nullptr && candidate->base <= region.begin && candidate->base + candidate->bytes >= neededEnd; };
                entry = findImport(state, region.begin, neededEnd);
                const auto& lease = importRanges(&state, region.begin, std::max(region.end, neededEnd));
                if (entry == nullptr && runCovers(lease, region.begin, neededEnd)) entry = importAllocation(context, state, region.begin, lease, ImportRequester::Build, neededEnd);
                if (!covers(entry)) entry = nullptr;
                const auto index = leasedIndexContaining(lease, region.begin);
                if (entry == nullptr && index != lease.size() && lease[index]->address == region.begin) {
                    const auto* low = peekImport(state, region.begin, region.begin + 1);
                    const auto joinBase = low != nullptr && low->joined ? low->base : region.begin;
                    const auto joins = state.sparseRunJoins.find(joinBase);
                    const auto made = joins == state.sparseRunJoins.end() ? 0u : joins->second;
                    const auto seen = state.sparseRunEnds.find(region.begin);
                    if (seen != state.sparseRunEnds.end() && seen->second == committedEnd && made < MaxSparseRunJoins) {
                        entry = importJoined(context, state, region.begin, neededEnd, lease);
                        if (covers(entry) && ++state.sparseRunJoins[entry->base] == MaxSparseRunJoins) std::fprintf(stderr, "[gpu] the sparse heap at 0x%llx was joined into one import %u times; it is not joined again and is copied once its run outgrows the import\n", static_cast<unsigned long long>(entry->base), MaxSparseRunJoins);
                    }
                    state.sparseRunEnds[region.begin] = committedEnd;
                }
                if (!covers(entry)) entry = nullptr;
                runImport = entry != nullptr;
            }
            // A staged region (see stagingEligible) is copied out of the import even when aligned;
            // without a recorder to record the copies it binds in place like any other.
            const bool staged = recorder != nullptr && stagingEligible(region, addressable);
            if (entry != nullptr && !staged && bindableInPlace(HostImportOffset(*entry, region.begin), addressable)) {
                region.direct = entry;
                region.runCut = runImport;
                if (runImport && profile) {
                    const auto count = sparseImports.fetch_add(1, std::memory_order_relaxed) + 1;
                    if (count <= 8 || count % 1000 == 0) AgcDriver::ProfilePrint_nid_no_patch("[buffers] sparse heap imported in place: 0x%llx+0x%llx, %d times\n", static_cast<unsigned long long>(region.begin), static_cast<unsigned long long>(entry->bytes), count);
                }
                region.snapshot.clear();
                // A buffer UploadPrepare made for a GPU copy is not needed: the import serves the
                // region in place (Descriptor prefers `direct`), and a kept buffer would count as copied.
                region.buffer.reset();
                region.deviceLocal = false;
                Persistent().inPlace.Add(bytes);
            } else if (entry != nullptr && recorder != nullptr && (staged || gpuCopyEligible(region) || copyBehindGpuWork(region, true))) {
                countStageReason(!staged ? StageReason::Misaligned : region.atomic ? StageReason::Atomic : region.overlay ? StageReason::Overlay : region.swept ? StageReason::Swept : StageReason::Written, bytes);
                // Misaligned in the import (or staged): the GPU copies the sub-range out of it. The
                // handle and base are taken now, under the import lock: a reconcile by the flush
                // below could retire the entry (the batch opened below keeps a retired import's
                // buffer alive).
                copyOnGpu = true;
                region.deviceLocal = staged;
                region.copySource = entry->buffer;
                const auto start = HostImportBufferStart(*entry);
                region.copySourceBase = start.guest;
                region.copySourceAddress = start.device;
            }
        }
        if (region.direct != nullptr) {
            // The GPU reads this range in place, so storage results pending in it must be stored first
            // (outside the import lock: the store may import memory itself). The whole registered heaps
            // an address-based shader maps are exempt (they hold every pending image, and such shaders
            // do not read texture memory through pointers); APS5_BDA_FLUSH=1 flushes for them too.
            static const bool bdaFlush = std::getenv("APS5_BDA_FLUSH") != nullptr;
            if (lazy) {
                const LazySiteScope site(addressable && region.hostBacked ? "in-place heap of an address-based build" : "in-place region");
                flushLazyWaiting(region.begin, region.end, LazyReason::Gpu, addressable && region.hostBacked && !region.persistentVram);
            }
            if (!(addressable && region.hostBacked) || bdaFlush) {
                StorageTexture::FlushPending(region.begin, static_cast<std::size_t>(bytes), nullptr, "imported buffer region");
            } else {
                heapsBegin = std::min(heapsBegin, region.begin);
                heapsEnd = std::max(heapsEnd, region.end);
            }
            continue;
        }
        if (copyOnGpu) {
            // As for a direct region, storage results pending in the range reach the import before
            // the copy reads it: the flush is recorded (GPU-direct into the import) ahead of the copy
            // in the same batch. The batch is opened first so that an import the flush's own
            // reconcile retires is handed to it (retireImport keeps nothing while the recorder is
            // idle) and outlives the copy.
            recorder->OpenBatch();
            StorageTexture::FlushPending(region.begin, static_cast<std::size_t>(bytes), nullptr, "copied buffer region");
            region.gpuCopy = true;
            gpuCopies.push_back(&region);
            continue;
        }
        if (lazy) {
            const LazySiteScope site("cpu copy or sparse mirror");
            flushLazyWaiting(region.begin, region.end, LazyReason::Gpu, false);
        }
        if (sparseHeapCandidate(region)) {
            const auto refreshStart = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const bool bound = bindSparseMirror(region, importRanges(nullptr, region.begin, std::max(region.end, region.lastView + 4u)));
            if (profile) refreshUs += microsecondsSince(refreshStart);
            if (bound) continue;
        }
        if (region.deviceLocal) {
            // The staging shadow UploadPrepare made cannot take the CPU copy (no host mapping): the
            // region falls back to a host buffer of its own.
            region.buffer.reset();
            region.deviceLocal = false;
        }
        const auto copyStart = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        copyRegion(region, addressable);
        countStageReason(StageReason::CpuCopy, bytes);
        if (profile) copyUs += microsecondsSince(copyStart);
    }
    {
        const auto loopUs = profile ? microsecondsSince(loopStart) : 0;
        stages.Add(UploadStage::FinishMirrorRefresh, refreshUs);
        stages.Add(UploadStage::FinishCopies, copyUs);
        stages.Add(UploadStage::FinishLoopOther, loopUs > refreshUs + copyUs ? loopUs - refreshUs - copyUs : 0);
        stages.Restart();
    }
    if (addressable) StoreDepthExpandWrites(context);
    if (heapsEnd > heapsBegin) StorageTexture::PublishShadowsOnly(heapsBegin, static_cast<std::size_t>(heapsEnd - heapsBegin), PublishScope::Whole, "address-based heaps");
    if (!gpuCopies.empty()) recordGpuCopies(gpuCopies, addressable, true);
    stages.Lap(UploadStage::FinishGpuCopies);
    addAddressStoreSpans();
    publishIntoMirrors();
    takeHeapReferences();
    ResidentBuffer::FlushChanged(context);
    recordHeapReferences();
    if (addressable) prepareCoherentReads();
    countImpliedInPlace();
    verifyImpliedInPlace();
    reportPersistent();
    stages.Lap(UploadStage::FinishPublish);
    if (!profile) return;
    const auto loopUs = microsecondsSince(loopStart);
    readUs.fetch_add(refreshUs, std::memory_order_relaxed);
    importUs.fetch_add(loopUs > refreshUs + copyUs ? loopUs - refreshUs - copyUs : 0, std::memory_order_relaxed);
    const auto uploads = uploadsProfiled.fetch_add(1, std::memory_order_relaxed) + 1;
    if (uploads % 2000 == 0) {
        const auto& copies = Copies();
        AgcDriver::ProfilePrint_nid_no_patch("[buffers] %llu uploads: import lookup %.0f ms, buffer allocation %.0f ms, guest read %.0f ms; copies on the GPU: %llu regions (%.0f KiB) copied out of imports, %llu written sub-ranges (%.0f KiB) copied back, %llu staging stores by the CPU at write-back\n", static_cast<unsigned long long>(uploads), importUs.load(std::memory_order_relaxed) / 1000.0, allocateUs.load(std::memory_order_relaxed) / 1000.0, readUs.load(std::memory_order_relaxed) / 1000.0, static_cast<unsigned long long>(copies.gpuCopies.load(std::memory_order_relaxed)), copies.gpuCopyBytes.load(std::memory_order_relaxed) / 1024.0, static_cast<unsigned long long>(copies.gpuCopyBacks.load(std::memory_order_relaxed)), copies.gpuCopyBackBytes.load(std::memory_order_relaxed) / 1024.0, static_cast<unsigned long long>(copies.stagingStores.load(std::memory_order_relaxed)));
    }
    const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    if (ms > 50) {
        std::uint64_t total = 0;
        std::uint64_t largest = 0;
        std::uint64_t copied = 0;
        for (const auto& region : regions) {
            total += region.end - region.begin;
            largest = std::max<std::uint64_t>(largest, region.end - region.begin);
            if (region.buffer != nullptr) copied += region.end - region.begin;
        }
        AgcDriver::ProfilePrint_nid_no_patch("[resources] guest upload of %zu regions, %.1f MiB (largest %.1f MiB, copied %.1f MiB, addressable %d) took %.0f ms to finish\n", regions.size(), total / 1048576.0, largest / 1048576.0, copied / 1048576.0, addressable ? 1 : 0, ms);
    }
    // Debug aid: APS5_TRACE_BIGBUF lists every copied region of at least 1 MiB.
    static const bool traceBig = std::getenv("APS5_TRACE_BIGBUF") != nullptr;
    if (traceBig) {
        for (const auto& region : regions) {
            if (region.buffer != nullptr && region.end - region.begin >= (1u << 20u)) std::fprintf(stderr, "[bigbuf] upload 0x%llx+0x%llx writable=%d hostBacked=%d sparse=%d addressable=%d\n", static_cast<unsigned long long>(region.begin), static_cast<unsigned long long>(region.end - region.begin), region.writable ? 1 : 0, region.hostBacked ? 1 : 0, region.sparse ? 1 : 0, addressable ? 1 : 0);
        }
    }
}

std::uint64_t GuestBufferMemory::copiedEnd(const Region& region) {
    if (!region.sparse || region.buffer != nullptr || (!region.hostBacked && !region.writable)) return region.bufferEnd;
    const auto backedEnd = region.backed.empty() ? region.begin : region.backed.back().second;
    const auto viewEnd = std::max(region.lastView, region.begin) + 4u;
    constexpr std::uint64_t granule = 256;
    const auto extent = std::max(backedEnd, viewEnd) - region.begin;
    const auto end = region.begin + std::min<std::uint64_t>((extent + granule - 1) / granule * granule, region.end - region.begin);
    return end < region.end ? end : 0;
}

bool GuestBufferMemory::epochShareable(const Region& region) const {
    if (region.buffer != nullptr || region.mirror != nullptr || (!region.hostBacked && !region.writable)) return false;
    return !region.writable || !WritesOverlap(region.begin, static_cast<std::size_t>(region.end - region.begin));
}

void GuestBufferMemory::findEpochHeld(bool addressable) {
    auto& uploads = EpochUploadCache();
    if (uploads.live.load(std::memory_order_acquire) == 0) return;
    const auto usage = uploadUsage(addressable);
    std::lock_guard lock(uploads.mutex);
    if (uploads.device != context.device) return;
    for (auto& region : regions) {
        if (region.pending || !epochShareable(region)) continue;
        const auto bufferEnd = copiedEnd(region);
        const auto found = uploads.entries.find({region.begin, static_cast<std::size_t>((bufferEnd != 0 ? bufferEnd : region.end) - region.begin), usage});
        if (found == uploads.entries.end() || found->second.buffer == nullptr || found->second.pieces != region.backed) continue;
        region.epochHeld = true;
        region.pending = true;
        region.direct = nullptr;
    }
}

void GuestBufferMemory::serveEpochHeld(bool addressable) {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    const auto started = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    struct Candidate {
        Region* region;
        std::uint64_t bufferEnd;
        UploadCopies::Key key;
    };
    const auto epoch = GuestMemory::ThreadCollectEpoch();
    const auto usage = uploadUsage(addressable);
    std::vector<Candidate> candidates;
    for (auto& region : regions) {
        if (!region.epochHeld) continue;
        region.epochHeld = false;
        if (epoch == 0 || !epochShareable(region)) continue;
        const auto bufferEnd = copiedEnd(region);
        candidates.push_back({&region, bufferEnd, {region.begin, static_cast<std::size_t>((bufferEnd != 0 ? bufferEnd : region.end) - region.begin), usage}});
    }
    if (candidates.empty()) return;
    const GuestMemory::ReadSiteScope site(GuestMemory::ReadSite::BufferUpload);
    if (const auto hook = GuestMemory::CurrentFlushHook()) {
        for (const auto& candidate : candidates) {
            if (!candidate.region->sparse) hook(candidate.region->begin, std::get<1>(candidate.key));
            else for (const auto& [first, last] : candidate.region->backed) hook(first, static_cast<std::size_t>(last - first));
        }
    }
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    ranges.reserve(candidates.size());
    for (const auto& candidate : candidates) ranges.emplace_back(candidate.region->begin, candidate.region->begin + std::get<1>(candidate.key));
    std::vector<std::uint64_t> stamps(ranges.size());
    GuestMemory::NewestStamps(ranges, stamps);
    const auto registered = GuestAllocations::GuestAllocationsGeneration_nid_postfix();
    auto& uploads = EpochUploadCache();
    {
        std::lock_guard lock(uploads.mutex);
        for (std::size_t index = 0; index < candidates.size() && uploads.device == context.device; ++index) {
            const auto& [region, bufferEnd, key] = candidates[index];
            const EpochUploads::State now{0, stamps[index], GuestMemory::ForgetStamp(region->begin, std::get<1>(key)), registered};
            const auto found = uploads.entries.find(key);
            if (found == uploads.entries.end() || !found->second.Holds(region->backed, now, epoch)) continue;
            uploads.recency.splice(uploads.recency.end(), uploads.recency, found->second.recent);
            region->buffer = found->second.buffer;
            region->bufferEnd = bufferEnd;
        }
    }
    const auto every = verifyEpochUploadsEvery();
    const auto sharedBefore = uploads.shared.load(std::memory_order_relaxed);
    std::uint64_t served = 0;
    std::uint64_t servedBytes = 0;
    for (const auto& [region, bufferEnd, key] : candidates) {
        if (region->buffer == nullptr) continue;
        if (every != 0 && (sharedBefore + served) % every == 0) {
            uploads.verified.fetch_add(1, std::memory_order_relaxed);
            if (!epochUploadCurrent(key, region->backed, region->sparse, *region->buffer)) {
                noteEpochMismatch(key);
                dropEpochUploads(region->begin, region->end);
                region->buffer.reset();
                region->bufferEnd = 0;
                continue;
            }
        }
        region->pending = false;
        region->snapshot.clear();
        ++served;
        servedBytes += std::get<1>(key);
        countStageReason(StageReason::CpuCopy, region->end - region->begin);
    }
    uploads.shared.fetch_add(served, std::memory_order_relaxed);
    uploads.sharedBytes.fetch_add(servedBytes, std::memory_order_relaxed);
    uploads.servedFirst.fetch_add(served, std::memory_order_relaxed);
    uploads.refusedFirst.fetch_add(candidates.size() - served, std::memory_order_relaxed);
    uploads.firstBuilds.fetch_add(1, std::memory_order_relaxed);
    if (!profile) return;
    uploads.firstUs.fetch_add(microsecondsSince(started), std::memory_order_relaxed);
    reportEpochUploads();
}

namespace {

std::atomic<std::uint64_t> uploadLeaseFinishes{0};

}

std::string GuestBufferMemory::DescribeRegions() const {
    std::string text;
    char line[256];
    for (const auto& region : regions) {
        const char* kind = region.direct != nullptr ? "import" : region.mirror != nullptr ? (region.mirror->heap ? "heap-mirror" : region.mirror->writable ? "writable-mirror" : "mirror") : region.gpuCopy ? (region.deviceLocal ? "gpu-copy-staged" : "gpu-copy") : region.buffer != nullptr ? "cpu-copy" : "none";
        std::uint64_t hash = 0xcbf29ce484222325ull;
        const auto bytes = static_cast<std::size_t>(region.end - region.begin);
        if (region.buffer != nullptr && !region.gpuCopy && region.mirror == nullptr) {
            const auto data = region.buffer->Bytes();
            for (std::size_t index = 0; index < std::min(bytes, data.size()); ++index) hash = (hash ^ static_cast<std::uint8_t>(data[index])) * 0x100000001b3ull;
        } else if (GuestMemory::Accessible(reinterpret_cast<const void*>(region.begin), bytes)) {
            const auto* data = reinterpret_cast<const std::uint8_t*>(region.begin);
            for (std::size_t index = 0; index < bytes; ++index) hash = (hash ^ data[index]) * 0x100000001b3ull;
        }
        std::snprintf(line, sizeof(line), " [%s 0x%llx+0x%zx%s%s%s bytes %016llx]", kind, static_cast<unsigned long long>(region.begin), bytes, region.writable ? " w" : "", region.hostBacked ? " host" : "", region.sparse ? " sparse" : "", static_cast<unsigned long long>(hash));
        text += line;
    }
    if (space != nullptr) {
        std::snprintf(line, sizeof(line), " [space %zu base ranges 0x%llx-0x%llx]", space->base.size(), static_cast<unsigned long long>(space->base.empty() ? 0 : space->base.front().begin), static_cast<unsigned long long>(space->base.empty() ? 0 : space->base.back().end));
        text += line;
    }
    return text;
}

std::vector<std::pair<std::uint64_t, std::uint64_t>> GuestBufferMemory::RegionSpans() const {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> spans;
    spans.reserve(regions.size() + reads.size() + writes.size());
    for (const auto& region : regions) spans.emplace_back(region.begin, region.end);
    spans.insert(spans.end(), reads.begin(), reads.end());
    spans.insert(spans.end(), writes.begin(), writes.end());
    return spans;
}

bool UploadsFinishLeaseWrites() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_UPLOAD_FINISHES_LEASE_WRITES");
        if (text == nullptr || text[0] == '\0' || std::strcmp(text, "0") == 0) return false;
        if (std::strcmp(text, "1") == 0) return true;
        throw std::runtime_error(std::string("APS5_UPLOAD_FINISHES_LEASE_WRITES=") + text + ": expected 0 or 1");
    }();
    return enabled;
}

std::uint64_t UploadLeaseFinishes() {
    return uploadLeaseFinishes.load(std::memory_order_relaxed);
}

namespace {

void noteCpuCopiedRegion(std::uint64_t begin, std::uint64_t bytes, bool written, bool inImport, bool hostBacked, bool sparse, bool addressable, unsigned extra) {
    struct Entry {
        std::uint64_t count = 0;
        std::uint64_t bytes = 0;
        std::uint64_t size = 0;
        unsigned flags = 0;
    };
    static AgcDriver::Mutex mutex;
    static std::unordered_map<std::uint64_t, Entry> entries;
    static std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
    std::lock_guard lock(mutex);
    auto& entry = entries[begin];
    ++entry.count;
    entry.bytes += bytes;
    entry.size = std::max(entry.size, bytes);
    entry.flags |= (written ? 1u : 0u) | (inImport ? 2u : 0u) | (hostBacked ? 4u : 0u) | (sparse ? 8u : 0u) | (addressable ? 16u : 0u) | extra;
    const auto now = std::chrono::steady_clock::now();
    if (now - last < std::chrono::seconds(10)) return;
    last = now;
    std::vector<std::pair<std::uint64_t, Entry>> sorted(entries.begin(), entries.end());
    entries.clear();
    std::sort(sorted.begin(), sorted.end(), [](const auto& left, const auto& right) { return left.second.bytes > right.second.bytes; });
    std::uint64_t total = 0;
    for (const auto& item : sorted) total += item.second.bytes;
    std::string text;
    for (std::size_t index = 0; index < sorted.size() && index < 6; ++index) {
        const auto& [address, item] = sorted[index];
        char line[260];
        std::snprintf(line, sizeof(line), " [0x%llx size %.1f MiB x%llu %.0f MiB%s%s%s%s%s%s%s%s]", static_cast<unsigned long long>(address), static_cast<double>(item.size) / 1048576.0, static_cast<unsigned long long>(item.count), static_cast<double>(item.bytes) / 1048576.0, item.flags & 1u ? " written" : "", item.flags & 2u ? " in-import" : "", item.flags & 4u ? " host-backed" : "", item.flags & 8u ? " sparse" : "", item.flags & 16u ? " address-based" : "", item.flags & 32u ? " registered" : "", item.flags & 64u ? " import-failed" : "", item.flags & 128u ? " import-refused(budget)" : "");
        text += line;
    }
    AgcDriver::ProfilePrint_nid_no_patch("[cpu-copies] (10 s) regions copied by the CPU: %zu ranges, %.0f MiB; largest by bytes:%s\n", sorted.size(), static_cast<double>(total) / 1048576.0, text.c_str());
}

}

void GuestBufferMemory::copyRegion(Region& region, bool addressable) {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    const auto bytes = region.end - region.begin;
    const auto usage = uploadUsage(addressable);
    if (UploadsFinishLeaseWrites() && LeaseWritesMayBePending() && !Recorder::InCompletion()) {
        GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Flush);
        std::lock_guard gpu(GuestMemory::GpuMutex());
        if (const auto* recorder = Recorder::Active(); recorder != nullptr && recorder->PendingLeaseSerial(region.begin, static_cast<std::size_t>(bytes)) != 0) {
            uploadLeaseFinishes.fetch_add(1, std::memory_order_relaxed);
            FinishLeaseWrites();
        }
    }
    std::uint64_t readBytes = 0;
    bool inImport = false;
    if (profile && context.hostImportAlignment != 0) {
        auto& state = Imports();
        std::lock_guard lock(state.mutex);
        inImport = peekImport(state, region.begin, region.end) != nullptr;
    }
    const auto allocateStart = std::chrono::steady_clock::now();
    region.bufferEnd = copiedEnd(region);
    const auto allocated = region.bufferEnd != 0 ? region.bufferEnd - region.begin : bytes;
    const bool written = region.writable && WritesOverlap(region.begin, static_cast<std::size_t>(bytes));
    const bool cacheable = region.buffer == nullptr && (region.hostBacked || region.writable) && !written;
    if (profile) {
        unsigned extra = 0;
        if (allocated >= (16u << 20u) && context.hostImportAlignment != 0) {
            const auto lease = GuestAllocations::GuestAllocationsAcquire_nid_postfix();
            if (runCovers(lease, region.begin, region.end)) extra |= 32u;
            static AgcDriver::Mutex describedMutex;
            static std::unordered_set<std::uint64_t> described;
            bool first = false;
            {
                std::lock_guard lock(describedMutex);
                first = described.insert(region.begin).second;
            }
            if (first) {
                std::string neighbours;
                for (const auto& range : lease) {
                    if (range->address + range->bytes + (1u << 20u) < region.begin || range->address > region.end) continue;
                    char text[200];
                    std::snprintf(text, sizeof(text), " [0x%llx+0x%zx alloc 0x%llx+0x%zx r%d w%d gpu%d gw%d]", static_cast<unsigned long long>(range->address), range->bytes, static_cast<unsigned long long>(range->allocationAddress), range->allocationBytes, range->readable ? 1 : 0, range->writable ? 1 : 0, range->gpu ? 1 : 0, range->gpuWritable ? 1 : 0);
                    neighbours += text;
                    if (neighbours.size() > 1500) break;
                }
                const auto image = fixedImageRange(region.begin, region.end);
                AgcDriver::ProfilePrint_nid_no_patch("[cpu-copies] 0x%llx+0x%llx: registry ranges within 1 MiB:%s; fixed image range %s\n", static_cast<unsigned long long>(region.begin), static_cast<unsigned long long>(allocated), neighbours.empty() ? " none" : neighbours.c_str(), image != nullptr ? "overlaps" : "none");
            }
            auto& state = Imports();
            std::lock_guard lock(state.mutex);
            for (const auto& [key, failure] : state.failed) {
                if (failure.base <= region.begin && region.begin < failure.base + failure.bytes) extra |= 64u;
            }
            for (const auto& [key, refusal] : state.refusals) {
                if (key.first <= region.begin && region.begin < key.first + key.second) extra |= 128u;
            }
        }
        noteCpuCopiedRegion(region.begin, allocated, written, inImport, region.hostBacked, region.sparse, addressable, extra);
    }
    std::uint64_t uploadGeneration = 0;
    if (cacheable) {
        if (auto cached = findUploaded(context, region.begin, region.sparse, region.backed, static_cast<std::size_t>(allocated), usage, uploadGeneration)) {
            bool unchanged = true;
            {
                const GuestMemory::ReadSiteScope site(GuestMemory::ReadSite::BufferUpload);
                if (const auto hook = GuestMemory::CurrentFlushHook()) {
                    if (!region.sparse) {
                        hook(region.begin, static_cast<std::size_t>(allocated));
                    } else {
                        for (const auto& [first, last] : region.backed) hook(first, static_cast<std::size_t>(last - first));
                    }
                    unchanged = uploadUnchanged(region.begin, region.sparse, region.backed, static_cast<std::size_t>(allocated), uploadGeneration);
                }
            }
            static const bool traceUploads = std::getenv("APS5_TRACE_UPLOAD_CACHE") != nullptr;
            if (traceUploads && unchanged && !region.sparse && GuestMemory::Accessible(reinterpret_cast<const void*>(region.begin), static_cast<std::size_t>(allocated))) {
                auto* recorder = Recorder::Active();
                const auto served = cached->Bytes();
                const auto* guest = reinterpret_cast<const std::byte*>(region.begin);
                const auto length = std::min<std::size_t>(served.size(), static_cast<std::size_t>(allocated));
                const bool differsNow = std::memcmp(served.data(), guest, length) != 0;
                const bool busy = recorder != nullptr && !recorder->Idle();
                const bool noted = recorder != nullptr && recorder->PendingWriteOverlaps(region.begin, length);
                bool differsAfterWait = differsNow;
                if (!differsNow && busy && recorder->HasTimeline() && recorder->Submissions() != 0) {
                    recorder->WaitSerial(recorder->Submissions());
                    differsAfterWait = std::memcmp(served.data(), guest, length) != 0;
                }
                if (differsNow || differsAfterWait) {
                    static std::atomic<std::uint64_t> printed{0};
                    if (printed.fetch_add(1, std::memory_order_relaxed) < 200) std::fprintf(stderr, "[upload-cache] stale hit 0x%llx+0x%zx: guest differs now %d, after waiting for submitted work %d; recorder busy %d, pending write noted %d, snapshot overlaps %d, open batch writes it %d\n", static_cast<unsigned long long>(region.begin), length, differsNow ? 1 : 0, differsAfterWait ? 1 : 0, busy ? 1 : 0, noted ? 1 : 0, Recorder::SnapshotWriteOverlaps(region.begin, length) ? 1 : 0, recorder != nullptr && recorder->PendingLeaseSerial(region.begin, length) != 0 ? 1 : 0);
                }
            }
            if (unchanged) {
                region.buffer = std::move(cached);
                region.snapshot.clear();
                static std::atomic<std::uint64_t> hits{0}, hitBytes{0};
                const auto hit = hits.fetch_add(1, std::memory_order_relaxed) + 1;
                hitBytes.fetch_add(allocated, std::memory_order_relaxed);
                if (profile && hit % 1000 == 0) {
                    AgcDriver::ProfilePrint_nid_no_patch("[buffers] %llu upload cache hits, %.0f MiB served\n", static_cast<unsigned long long>(hit), static_cast<double>(hitBytes.load(std::memory_order_relaxed)) / 1048576.0);
                }
                return;
            }
            forgetUploaded(context, region.begin, static_cast<std::size_t>(allocated), usage);
        }
        uploadGeneration = collectUploadWrites(region.begin, region.sparse, region.backed, static_cast<std::size_t>(allocated));
    } else if (written) {
        forgetUploaded(context, region.begin, static_cast<std::size_t>(allocated), usage);
    }
    const UploadCopies::Key epochKey{region.begin, static_cast<std::size_t>(allocated), usage};
    std::uint64_t epochTicket = 0;
    if (const auto epoch = cacheable && uploadGeneration == 0 && epochUploadsEnabled() ? GuestMemory::ThreadCollectEpoch() : 0; epoch != 0) {
        const GuestMemory::ReadSiteScope site(GuestMemory::ReadSite::BufferUpload);
        if (const auto hook = GuestMemory::CurrentFlushHook()) {
            if (!region.sparse) hook(region.begin, static_cast<std::size_t>(allocated));
            else for (const auto& [first, last] : region.backed) hook(first, static_cast<std::size_t>(last - first));
        }
        auto& uploads = EpochUploadCache();
        auto held = findEpochUpload(context, epochKey, region.backed, epochUploadState(region.begin, static_cast<std::size_t>(allocated)), epoch, epochTicket);
        if (held != nullptr && verifyEpochUploadsEvery() != 0 && uploads.shared.load(std::memory_order_relaxed) % verifyEpochUploadsEvery() == 0) {
            uploads.verified.fetch_add(1, std::memory_order_relaxed);
            if (!epochUploadCurrent(epochKey, region.backed, region.sparse, *held)) {
                noteEpochMismatch(epochKey);
                held = nullptr;
            }
        }
        if (profile) reportEpochUploads();
        if (held != nullptr) {
            uploads.shared.fetch_add(1, std::memory_order_relaxed);
            uploads.sharedBytes.fetch_add(allocated, std::memory_order_relaxed);
            region.buffer = std::move(held);
            region.snapshot.clear();
            return;
        }
        uploads.copied.fetch_add(1, std::memory_order_relaxed);
        uploads.copiedBytes.fetch_add(allocated, std::memory_order_relaxed);
    }
    static const bool compareSparse = std::getenv("APS5_COMPARE_SPARSE_UPLOADS") != nullptr;
    const bool fullyBacked = region.backed.size() == 1 && region.backed.front().first == region.begin && region.backed.front().second == region.begin + allocated;
    std::shared_ptr<UploadCopies::Spans> sparseSpans;
    if (compareSparse && cacheable && region.sparse && !region.backed.empty() && !uploadGeneration && allocated <= uploadCacheBudget() &&
        (!addressable || (!fullyBacked && !addressWritable(region) && !WritesOverlap(region.begin, static_cast<std::size_t>(bytes))))) {
        sparseSpans = std::make_shared<UploadCopies::Spans>();
        if (auto cached = refreshSparseUpload(context, {region.begin, allocated, usage}, region.backed, *sparseSpans)) {
            region.buffer = std::move(cached);
            region.snapshot.clear();
            insertUploaded(context, region.begin, region.backed, allocated, usage, region.buffer, 0, std::move(sparseSpans));
            return;
        }
        observeSparseSpans(region.backed, *sparseSpans);
    }
    // A buffer made by UploadPrepare for a GPU copy that fell back here (its import went) is kept.
    const bool shared = region.buffer == nullptr && !region.hostBacked && !region.writable && !region.sparse && region.bufferEnd == 0 && region.snapshot.size() == bytes;
    if (shared) region.buffer = snapshotCopy(context, region.begin, region.snapshot, usage);
    else if (region.buffer == nullptr) region.buffer = std::make_shared<Buffer>(context, static_cast<std::size_t>(allocated), usage);
    const auto readStart = std::chrono::steady_clock::now();
    if (profile) allocateUs.fetch_add(microsecondsSince(allocateStart), std::memory_order_relaxed);
    // Named for the [hooksync] attribution: the reads below go through the flush hook.
    const GuestMemory::ReadSiteScope site(GuestMemory::ReadSite::BufferUpload);
    if (region.hostBacked || region.writable) {
        // Only ranges a descriptor may write need the copy the write-back diffs against; the
        // registered ranges of an address-based shader are read-only to it (AddressRanges).
        if (!region.sparse) {
            GuestMemory::Read(region.begin, region.buffer->Bytes());
            readBytes += region.buffer->Bytes().size();
            if (written) region.uploaded.assign(region.buffer->Bytes().begin(), region.buffer->Bytes().end());
        } else {
            // `uploaded` holds the backed pieces back to back.
            const auto target = region.buffer->Bytes().first(static_cast<std::size_t>(allocated));
            std::size_t cursor = 0;
            for (const auto& [first, last] : region.backed) {
                const auto at = static_cast<std::size_t>(first - region.begin);
                if (at > cursor) std::memset(target.data() + cursor, 0, at - cursor);
                const auto piece = target.subspan(at, static_cast<std::size_t>(last - first));
                GuestMemory::Read(first, piece);
                readBytes += piece.size();
                if (written) region.uploaded.insert(region.uploaded.end(), piece.begin(), piece.end());
                cursor = at + piece.size();
            }
            if (cursor < target.size()) std::memset(target.data() + cursor, 0, target.size() - cursor);
        }
    }
    else {
        if (!shared) std::memcpy(region.buffer->Bytes().data(), region.snapshot.data(), region.snapshot.size());
        readBytes += region.snapshot.size();
    }
    if (epochTicket != 0) publishEpochUpload(epochKey, epochTicket, region.buffer);
    if (sparseSpans) insertUploaded(context, region.begin, region.backed, allocated, usage, region.buffer, 0, std::move(sparseSpans));
    region.snapshot.clear();
    if (uploadGeneration != 0 && uploadUnchanged(region.begin, region.sparse, region.backed, static_cast<std::size_t>(allocated), uploadGeneration)) insertUploaded(context, region.begin, region.backed, static_cast<std::size_t>(allocated), usage, region.buffer, uploadGeneration);
    if (profile) readUs.fetch_add(microsecondsSince(readStart), std::memory_order_relaxed);
    if (profile) {
        static AgcDriver::Mutex reasonsMutex;
        static std::uint64_t uploads = 0, noImport = 0, noImportBytes = 0, misaligned = 0, misalignedBytes = 0, snapshotOnly = 0, snapshotBytes = 0;
        static std::uint64_t logicalBytes = 0, readTotalBytes = 0;
        static std::map<std::uint64_t, std::pair<std::uint64_t, std::uint64_t>> outside;
        std::lock_guard lock(reasonsMutex);
        const auto bufferBytes = region.buffer->Bytes().size();
        logicalBytes += bytes;
        readTotalBytes += readBytes;
        if (!region.hostBacked && !region.writable) { ++snapshotOnly; snapshotBytes += bufferBytes; }
        else if (inImport) { ++misaligned; misalignedBytes += bufferBytes; }
        else {
            ++noImport;
            noImportBytes += bufferBytes;
            auto& bucket = outside[region.begin >> 28u];
            ++bucket.first;
            bucket.second += bufferBytes;
        }
        if (++uploads % 1000 == 0) {
            AgcDriver::ProfilePrint_nid_no_patch("[buffers] %llu completed CPU-copy operations: logical spans %.0f MiB, buffer spans %.0f MiB, bytes read %.0f MiB; %llu snapshots (%.0f MiB), %llu misaligned in imports (%.0f MiB), %llu outside imports (%.0f MiB):", static_cast<unsigned long long>(uploads), logicalBytes / 1048576.0, (snapshotBytes + misalignedBytes + noImportBytes) / 1048576.0, readTotalBytes / 1048576.0, static_cast<unsigned long long>(snapshotOnly), snapshotBytes / 1048576.0, static_cast<unsigned long long>(misaligned), misalignedBytes / 1048576.0, static_cast<unsigned long long>(noImport), noImportBytes / 1048576.0);
            for (const auto& [granule, counts] : outside) AgcDriver::ProfilePrint_nid_no_patch(" 0x%llx0000000:%llu/%.0fMiB", static_cast<unsigned long long>(granule), static_cast<unsigned long long>(counts.first), counts.second / 1048576.0);
            AgcDriver::ProfilePrint_nid_no_patch("\n");
        }
    }
}

namespace {

std::atomic<std::uint64_t> changedCopySnapshotBytes{0};
std::atomic<std::uint64_t> changedCopySnapshotsMade{0};

std::shared_ptr<Buffer> changedCopySnapshot(const Context& context, std::size_t bytes, bool addressed) {
    auto buffer = stagingBuffer(context, bytes, gpuCopyUsage(context, addressed));
    if (buffer == nullptr) return nullptr;
    changedCopySnapshotBytes.fetch_add(bytes, std::memory_order_relaxed);
    changedCopySnapshotsMade.fetch_add(1, std::memory_order_relaxed);
    auto* snapshot = buffer.get();
    return std::shared_ptr<Buffer>(snapshot, [owner = std::move(buffer), bytes](Buffer*) mutable {
        owner.reset();
        changedCopySnapshotBytes.fetch_sub(bytes, std::memory_order_relaxed);
    });
}

bool carriedShadowsEnabled() {
    static const bool enabled = std::getenv("APS5_NO_CARRIED_SHADOWS") == nullptr;
    return enabled;
}

std::atomic<std::uint64_t> carriedShadowCopies{0};
std::atomic<std::uint64_t> carriedShadowReadDrops{0};

struct CarriedShadow {
    std::shared_ptr<Buffer> buffer;
    VkDevice device = VK_NULL_HANDLE;
    std::uint64_t recorderId = 0;
    std::uint64_t importSerial = 0;
    std::uint64_t note = 0;
    std::uint64_t generation = 0;
};

struct CarriedShadows {
    static constexpr std::size_t MaxEntries = 256;
    static constexpr std::uint64_t MaxBytes = std::uint64_t{512} << 20u;
    AgcDriver::Mutex mutex;
    std::map<std::pair<std::uint64_t, std::uint64_t>, CarriedShadow> entries;
    std::uint64_t bytes = 0;
};

CarriedShadows& Carried() {
    static CarriedShadows shadows;
    return shadows;
}

void clearCarriedShadows(VkDevice device) {
    auto& shadows = Carried();
    std::lock_guard lock(shadows.mutex);
    for (auto entry = shadows.entries.begin(); entry != shadows.entries.end();) {
        if (entry->second.device != device) {
            ++entry;
            continue;
        }
        shadows.bytes -= entry->first.second - entry->first.first;
        entry = shadows.entries.erase(entry);
    }
}

std::shared_ptr<Buffer> takeCarriedShadow(const Context& context, const Recorder& recorder, std::uint64_t begin, std::uint64_t end) {
    if (!carriedShadowsEnabled()) return nullptr;
    auto& shadows = Carried();
    CarriedShadow shadow;
    {
        std::lock_guard lock(shadows.mutex);
        const auto found = shadows.entries.find({begin, end});
        if (found == shadows.entries.end()) return nullptr;
        shadow = std::move(found->second);
        shadows.bytes -= end - begin;
        shadows.entries.erase(found);
    }
    const auto bytes = static_cast<std::size_t>(end - begin);
    if (shadow.device != context.device || shadow.recorderId != recorder.Id() || shadow.note == 0 || recorder.NewestWriteNote(begin, bytes) != shadow.note) return nullptr;
    if (shadow.importSerial == 0 || HostImportSerial(context, begin, bytes, false) != shadow.importSerial) return nullptr;
    static_cast<void>(GuestMemory::CollectWrites(begin, bytes));
    if (!GuestMemory::UnchangedSince(begin, bytes, shadow.generation)) return nullptr;
    return shadow.buffer;
}

using DirtyRanges = std::vector<std::pair<std::uint64_t, std::uint64_t>>;

constexpr std::size_t MaxGpuDirtyRanges = 16;
constexpr std::uint64_t DirtyBlockBytes = 65536;

struct ReachMark {
    std::uint64_t from = 0;
    std::uint64_t to = 0;
    GuestBufferMemory::ReachToken token;
};

constexpr std::size_t MaxReachMarks = 64;

struct ResidentShadow {
    std::shared_ptr<Buffer> buffer;
    VkDevice device = VK_NULL_HANDLE;
    std::uint64_t importSerial = 0;
    std::uint64_t generation = 0;
    std::uint64_t stamp = 0;
    DirtyRanges gpuDirty;
    std::shared_ptr<Buffer> snapshot;
    std::uint64_t aliasStamp = 0;
    DirtyRanges pending;
    std::vector<std::array<std::uint64_t, 3>> restamps;
    std::vector<ReachMark> reach;
};

struct PeerCopy {
    std::uint64_t from = 0;
    std::uint64_t to = 0;
    std::shared_ptr<Buffer> source;
    std::uint64_t sourceBegin = 0;
};

struct ResidentTake {
    std::shared_ptr<Buffer> buffer;
    DirtyRanges dirty;
    std::shared_ptr<Buffer> snapshot;
    std::uint64_t importSerial = 0;
    std::vector<PeerCopy> peers;
};

void mergeDirtyRanges(DirtyRanges& ranges) {
    std::sort(ranges.begin(), ranges.end());
    std::size_t kept = 0;
    for (std::size_t index = 0; index < ranges.size(); ++index) {
        if (kept != 0 && ranges[index].first <= ranges[kept - 1].second) {
            ranges[kept - 1].second = std::max(ranges[kept - 1].second, ranges[index].second);
            continue;
        }
        ranges[kept++] = ranges[index];
    }
    ranges.resize(kept);
}

bool persistentFineDirtyEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_PERSISTENT_FINE_DIRTY");
        const bool on = value != nullptr && value[0] != '\0' && value[0] != '0';
        if (on) std::fprintf(stderr, "[persistent-vram] APS5_PERSISTENT_FINE_DIRTY=1: a resident shadow keeps its GPU-written ranges at 4 KiB pages (up to %zu runs, then 64 KiB blocks) instead of folding more than %zu ranges into one hull\n", std::size_t{8192}, MaxGpuDirtyRanges);
        return on;
    }();
    return enabled;
}

constexpr std::size_t MaxFineDirtyRuns = 8192;
constexpr std::uint64_t FineDirtyPage = 4096;

void coarsenDirtyRanges(DirtyRanges& dirty, std::uint64_t granule) {
    for (auto& [from, to] : dirty) {
        from &= ~(granule - 1u);
        to = to > std::numeric_limits<std::uint64_t>::max() - (granule - 1u) ? to : (to + granule - 1u) & ~(granule - 1u);
    }
    mergeDirtyRanges(dirty);
}

void addFineGpuDirty(DirtyRanges& dirty, std::uint64_t begin, std::uint64_t end) {
    begin &= ~(FineDirtyPage - 1u);
    end = end > std::numeric_limits<std::uint64_t>::max() - (FineDirtyPage - 1u) ? end : (end + FineDirtyPage - 1u) & ~(FineDirtyPage - 1u);
    auto first = std::lower_bound(dirty.begin(), dirty.end(), begin, [](const auto& range, std::uint64_t value) { return range.second < value; });
    auto last = first;
    while (last != dirty.end() && last->first <= end) {
        begin = std::min(begin, last->first);
        end = std::max(end, last->second);
        ++last;
    }
    if (first == last) {
        dirty.insert(first, {begin, end});
    } else {
        *first = {begin, end};
        dirty.erase(first + 1, last);
    }
    if (dirty.size() <= MaxFineDirtyRuns) return;
    Persistent().fineCoarsened.fetch_add(1, std::memory_order_relaxed);
    coarsenDirtyRanges(dirty, DirtyBlockBytes);
    if (dirty.size() <= MaxFineDirtyRuns) return;
    const auto low = dirty.front().first;
    const auto high = dirty.back().second;
    dirty.assign(1, {low, high});
}

bool persistentNarrowReachEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_PERSISTENT_NARROW_REACH");
        const bool on = value != nullptr && value[0] != '\0' && value[0] != '0';
        if (on) std::fprintf(stderr, "[persistent-vram] APS5_PERSISTENT_NARROW_REACH=1: the address-store reach of a BDA use that records its written pages marks resident shadows only until that use completed; its written pages, stamped at completion, mark them from then on\n");
        return on;
    }();
    return enabled;
}

thread_local const GuestBufferMemory::ReachToken* narrowReach = nullptr;

std::uint64_t traceRefreshMinBytes() {
    static const std::uint64_t bytes = [] {
        const char* value = std::getenv("APS5_TRACE_REFRESH_MIN_KIB");
        return value != nullptr && value[0] != '\0' ? std::strtoull(value, nullptr, 10) << 10u : 0ull;
    }();
    return bytes;
}

void traceShadowMark(const char* kind, std::uint64_t shadowBegin, std::uint64_t shadowEnd, std::uint64_t from, std::uint64_t to) {
    const auto minimum = traceRefreshMinBytes();
    if (minimum == 0 || shadowEnd - shadowBegin < minimum || to - from < (shadowEnd - shadowBegin) / 2u) return;
    static std::atomic<int> traced{0};
    if (traced.fetch_add(1, std::memory_order_relaxed) >= 400) return;
    const auto writer = Recorder::CurrentWriterSource();
    std::fprintf(stderr, "[refresh-trace] mark %s over 0x%llx+0x%llx: 0x%llx+0x%llx by %s program 0x%llx origin %d\n", kind, static_cast<unsigned long long>(shadowBegin), static_cast<unsigned long long>(shadowEnd - shadowBegin), static_cast<unsigned long long>(from), static_cast<unsigned long long>(to - from), writer.shader ? "shader" : "non-shader", static_cast<unsigned long long>(writer.program), static_cast<int>(writer.origin));
}

void addGpuDirty(DirtyRanges& dirty, std::uint64_t begin, std::uint64_t end);

void addReachMark(ResidentShadow& shadow, std::uint64_t from, std::uint64_t to) {
    if (narrowReach != nullptr && *narrowReach != nullptr) {
        if (shadow.reach.size() < MaxReachMarks) {
            shadow.reach.push_back({from, to, *narrowReach});
            Persistent().reachDeferred.Add(to - from);
            return;
        }
        Persistent().reachOverflow.fetch_add(1, std::memory_order_relaxed);
    }
    addGpuDirty(shadow.gpuDirty, from, to);
}

void addGpuDirty(DirtyRanges& dirty, std::uint64_t begin, std::uint64_t end) {
    if (persistentFineDirtyEnabled()) {
        addFineGpuDirty(dirty, begin, end);
        return;
    }
    dirty.emplace_back(begin, end);
    mergeDirtyRanges(dirty);
    if (dirty.size() <= MaxGpuDirtyRanges) return;
    Persistent().hullFolds.fetch_add(1, std::memory_order_relaxed);
    const auto low = dirty.front().first;
    const auto high = dirty.back().second;
    dirty.assign(1, {low, high});
}

bool cpuDirtyBlocks(std::uint64_t begin, std::uint64_t end, std::uint64_t generation, DirtyRanges& dirty, std::uint64_t& blocks) {
    const auto first = begin & ~(DirtyBlockBytes - 1u);
    const auto count = static_cast<std::size_t>(((end - 1u) & ~(DirtyBlockBytes - 1u)) - first) / DirtyBlockBytes + 1u;
    std::vector<std::uint64_t> generations(count, generation);
    std::vector<std::uint8_t> changed(count, GuestMemory::BlockWritten);
    if (!GuestMemory::ChangedBlocks(begin, static_cast<std::size_t>(end - begin), generations, changed)) return false;
    for (std::size_t block = 0; block < count; ++block) {
        if (changed[block] == GuestMemory::BlockUnchanged) continue;
        const auto from = std::max(begin, first + block * DirtyBlockBytes);
        const auto to = std::min(end, first + (block + 1u) * DirtyBlockBytes);
        if (!dirty.empty() && dirty.back().second == from) dirty.back().second = to;
        else dirty.emplace_back(from, to);
        ++blocks;
    }
    return true;
}

struct ResidentShadows {
    static constexpr std::size_t MaxEntries = 256;
    static constexpr std::uint64_t MaxBytes = std::uint64_t{512} << 20u;
    AgcDriver::Mutex mutex;
    std::map<std::pair<std::uint64_t, std::uint64_t>, ResidentShadow> entries;
    std::vector<std::shared_ptr<Buffer>> released;
    std::uint64_t bytes = 0;
    std::uint64_t longest = 0;
    std::uint64_t clock = 0;
    std::atomic<std::size_t> live{0};
    std::atomic<std::uint64_t> liveBytes{0};
};

ResidentShadows& Residents() {
    static ResidentShadows shadows;
    return shadows;
}

void publishResidentCounts(ResidentShadows& shadows) {
    if (shadows.entries.empty()) shadows.longest = 0;
    shadows.live.store(shadows.entries.size(), std::memory_order_release);
    shadows.liveBytes.store(shadows.bytes, std::memory_order_relaxed);
}

std::size_t dropResidentLocked(ResidentShadows& shadows, std::uint64_t begin, std::uint64_t end) {
    if (shadows.entries.empty() || begin >= end) return 0;
    const auto from = begin > shadows.longest ? begin - shadows.longest : 0;
    std::size_t dropped = 0;
    for (auto entry = shadows.entries.lower_bound({from, 0}); entry != shadows.entries.end() && entry->first.first < end;) {
        if (entry->first.second <= begin) {
            ++entry;
            continue;
        }
        shadows.bytes -= entry->first.second - entry->first.first;
        shadows.released.push_back(std::move(entry->second.buffer));
        if (entry->second.snapshot != nullptr) shadows.released.push_back(std::move(entry->second.snapshot));
        entry = shadows.entries.erase(entry);
        ++dropped;
    }
    publishResidentCounts(shadows);
    return dropped;
}

void clearResidentShadows(VkDevice device) {
    auto& shadows = Residents();
    std::vector<std::shared_ptr<Buffer>> released;
    {
        std::lock_guard lock(shadows.mutex);
        released.swap(shadows.released);
        for (auto entry = shadows.entries.begin(); entry != shadows.entries.end();) {
            if (entry->second.device != device) {
                ++entry;
                continue;
            }
            shadows.bytes -= entry->first.second - entry->first.first;
            released.push_back(std::move(entry->second.buffer));
            if (entry->second.snapshot != nullptr) released.push_back(std::move(entry->second.snapshot));
            entry = shadows.entries.erase(entry);
        }
        publishResidentCounts(shadows);
    }
    released.clear();
    clearPersistentVramBuffers(device);
}

std::uint64_t residentCaptureLimit() {
    if (persistentVramEnabled()) return persistentVramRangeMax();
    return std::min<std::uint64_t>(ResidentShadows::MaxBytes, liveShadowLimit.load(std::memory_order_relaxed) / 2u);
}

std::uint64_t residentBytesLimit() {
    if (persistentVramEnabled()) return persistentVramBudget();
    return residentCaptureLimit();
}

std::size_t residentEntriesLimit() {
    return persistentVramEnabled() ? std::size_t{8192} : ResidentShadows::MaxEntries;
}

struct PersistentVramBuffer {
    std::weak_ptr<Buffer> buffer;
    VkDevice device = VK_NULL_HANDLE;
    VkBufferUsageFlags usage = 0;
};

struct PersistentVramBuffers {
    AgcDriver::Mutex mutex;
    std::map<std::pair<std::uint64_t, std::uint64_t>, PersistentVramBuffer> entries;
};

PersistentVramBuffers& VramBuffers() {
    static PersistentVramBuffers buffers;
    return buffers;
}

void clearPersistentVramBuffers(VkDevice device) {
    if (persistentVramObserveEnabled()) reportCopyBackObservations(true);
    if (persistentVramLazyEnabled()) dropLazyCopyBacks(device);
    auto& registry = VramBuffers();
    std::lock_guard lock(registry.mutex);
    std::erase_if(registry.entries, [&](const auto& entry) { return entry.second.device == device || entry.second.buffer.expired(); });
}

bool persistentVramAvailable(const Context& context, std::uint64_t begin, std::uint64_t end) {
    auto& registry = VramBuffers();
    {
        std::lock_guard lock(registry.mutex);
        const auto found = registry.entries.find({begin, end});
        if (found != registry.entries.end() && found->second.device == context.device && !found->second.buffer.expired()) return true;
    }
    const auto bytes = end - begin;
    return Persistent().vramLiveBytes.load(std::memory_order_relaxed) + bytes <= persistentVramBudget() && deviceLocalHasRoom(context, static_cast<std::size_t>(bytes));
}

std::shared_ptr<Buffer> persistentVramBuffer(const Context& context, std::uint64_t begin, std::uint64_t end, VkBufferUsageFlags usage) {
    auto& registry = VramBuffers();
    auto& stats = Persistent();
    const std::pair key{begin, end};
    const auto bytes = end - begin;
    const auto live = [&]() -> std::shared_ptr<Buffer> {
        const auto found = registry.entries.find(key);
        if (found == registry.entries.end() || found->second.device != context.device || found->second.usage != usage) return nullptr;
        return found->second.buffer.lock();
    };
    {
        std::lock_guard lock(registry.mutex);
        if (auto buffer = live()) {
            stats.vramShared.Add(bytes);
            return buffer;
        }
    }
    if (stats.vramLiveBytes.load(std::memory_order_relaxed) + bytes > persistentVramBudget() || !deviceLocalHasRoom(context, static_cast<std::size_t>(bytes))) {
        stats.vramRefused.Add(bytes);
        return nullptr;
    }
    std::shared_ptr<Buffer> made;
    try {
        auto owned = Buffer::WithinDeviceLocalHeadroom(context, static_cast<std::size_t>(bytes), usage);
        if (owned == nullptr) {
            stats.vramRefused.Add(bytes);
            return nullptr;
        }
        stats.vramLiveBytes.fetch_add(bytes, std::memory_order_relaxed);
        stats.vramLiveBuffers.fetch_add(1, std::memory_order_relaxed);
        auto* raw = owned.get();
        made = std::shared_ptr<Buffer>(raw, [owner = std::move(owned), bytes](Buffer*) mutable {
            owner.reset();
            Persistent().vramLiveBytes.fetch_sub(bytes, std::memory_order_relaxed);
            Persistent().vramLiveBuffers.fetch_sub(1, std::memory_order_relaxed);
        });
    } catch (const std::exception& error) {
        static std::atomic<int> reported{0};
        if (reported.fetch_add(1, std::memory_order_relaxed) < 4) std::fprintf(stderr, "[persistent-vram] shadow of %llu bytes refused: %s\n", static_cast<unsigned long long>(bytes), error.what());
        stats.vramRefused.Add(bytes);
        return nullptr;
    }
    std::shared_ptr<Buffer> shared;
    {
        std::lock_guard lock(registry.mutex);
        shared = live();
        if (shared == nullptr) {
            std::erase_if(registry.entries, [](const auto& entry) { return entry.second.buffer.expired(); });
            registry.entries[key] = PersistentVramBuffer{made, context.device, usage};
            stats.vramMade.Add(bytes);
            return made;
        }
    }
    stats.vramShared.Add(bytes);
    return shared;
}

enum class Observer : std::uint8_t { TrapFault, HostWrite, DriverRead, GpuDispatchElement, GpuPeerCopy, GpuAddressBased, GpuIndirect, GpuStorageUpload, GpuCopySource, GpuDrawInput, GpuAddressBasedReadOnly, Count };

constexpr std::array<const char*, static_cast<std::size_t>(Observer::Count)> ObserverNames{"cpu-trap", "host-write", "driver-read", "gpu-dispatch-element", "gpu-peer-copy", "gpu-address-based", "gpu-indirect", "gpu-storage-upload", "gpu-copy-source", "gpu-draw-input", "gpu-address-based-read-only"};

bool cpuObserver(Observer observer) {
    return observer == Observer::TrapFault || observer == Observer::HostWrite || observer == Observer::DriverRead;
}

struct ObservedCopyBack {
    std::uint64_t bytes = 0;
    bool trapped = false;
    bool cpuSeen = false;
    Observer first = Observer::Count;
    Observer firstCpu = Observer::Count;
};

struct CopyBackObservations {
    AgcDriver::Mutex mutex;
    std::map<std::pair<std::uint64_t, std::uint64_t>, ObservedCopyBack> entries;
    std::uint64_t longest = 0;
    std::atomic<std::size_t> live{0};
    PersistentTally copiedBack;
    PersistentTally trapped;
    PersistentTally untrapped;
    PersistentTally unobserved;
    PersistentTally gpuOnly;
    PersistentTally cpuObserved;
    PersistentTally selfCopies;
    std::array<PersistentTally, static_cast<std::size_t>(Observer::Count)> firstBy;
    std::array<PersistentTally, static_cast<std::size_t>(Observer::Count)> cpuFirstBy;
    std::array<PersistentTally, static_cast<std::size_t>(Observer::Count)> observations;
    std::atomic<std::int64_t> lastReport{0};
};

CopyBackObservations& CopyBackObserved() {
    static CopyBackObservations observations;
    return observations;
}

void retireObservedLocked(CopyBackObservations& registry, const ObservedCopyBack& entry) {
    if (entry.first == Observer::Count) registry.unobserved.Add(entry.bytes);
    else if (!entry.cpuSeen) registry.gpuOnly.Add(entry.bytes);
    else registry.cpuObserved.Add(entry.bytes);
    if (entry.first != Observer::Count) registry.firstBy[static_cast<std::size_t>(entry.first)].Add(entry.bytes);
    if (entry.firstCpu != Observer::Count) registry.cpuFirstBy[static_cast<std::size_t>(entry.firstCpu)].Add(entry.bytes);
}

void reportCopyBackObservations(bool force) {
    auto& registry = CopyBackObserved();
    const auto nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    auto last = registry.lastReport.load(std::memory_order_relaxed);
    if (!force && (nowMs - last < 10000 || !registry.lastReport.compare_exchange_strong(last, nowMs))) return;
    std::uint64_t openBytes = 0, openUnobserved = 0, openGpuOnly = 0, openCpu = 0;
    {
        std::lock_guard lock(registry.mutex);
        for (const auto& [key, entry] : registry.entries) {
            openBytes += entry.bytes;
            if (entry.first == Observer::Count) openUnobserved += entry.bytes;
            else if (!entry.cpuSeen) openGpuOnly += entry.bytes;
            else openCpu += entry.bytes;
        }
    }
    const auto mib = [](const PersistentTally& tally) { return static_cast<double>(tally.bytes.load(std::memory_order_relaxed)) / 1048576.0; };
    const auto count = [](const PersistentTally& tally) { return static_cast<unsigned long long>(tally.count.load(std::memory_order_relaxed)); };
    std::string text;
    char piece[512];
    std::snprintf(piece, sizeof(piece), "[lazy-observe] cumulative: copied back %llu uses %.1f MiB (trapped %llu %.1f MiB, untrappable %llu %.1f MiB); retired before the next copy-back: never observed %llu %.1f MiB, GPU-observed only %llu %.1f MiB, CPU-observed %llu %.1f MiB; still open %.1f MiB (unobserved %.1f, GPU only %.1f, CPU %.1f); own-range refresh reads %llu", count(registry.copiedBack), mib(registry.copiedBack), count(registry.trapped), mib(registry.trapped), count(registry.untrapped), mib(registry.untrapped), count(registry.unobserved), mib(registry.unobserved), count(registry.gpuOnly), mib(registry.gpuOnly), count(registry.cpuObserved), mib(registry.cpuObserved), static_cast<double>(openBytes) / 1048576.0, static_cast<double>(openUnobserved) / 1048576.0, static_cast<double>(openGpuOnly) / 1048576.0, static_cast<double>(openCpu) / 1048576.0, count(registry.selfCopies));
    text += piece;
    text += "; first observer (retired):";
    for (std::size_t index = 0; index < ObserverNames.size(); ++index) {
        if (registry.firstBy[index].count.load(std::memory_order_relaxed) == 0) continue;
        std::snprintf(piece, sizeof(piece), " %s %llu %.1f MiB", ObserverNames[index], count(registry.firstBy[index]), mib(registry.firstBy[index]));
        text += piece;
    }
    text += "; first CPU observer (retired):";
    for (std::size_t index = 0; index < ObserverNames.size(); ++index) {
        if (registry.cpuFirstBy[index].count.load(std::memory_order_relaxed) == 0) continue;
        std::snprintf(piece, sizeof(piece), " %s %llu %.1f MiB", ObserverNames[index], count(registry.cpuFirstBy[index]), mib(registry.cpuFirstBy[index]));
        text += piece;
    }
    text += "; observations (calls, MiB asked):";
    for (std::size_t index = 0; index < ObserverNames.size(); ++index) {
        if (registry.observations[index].count.load(std::memory_order_relaxed) == 0) continue;
        std::snprintf(piece, sizeof(piece), " %s %llu %.1f", ObserverNames[index], count(registry.observations[index]), mib(registry.observations[index]));
        text += piece;
    }
    AgcDriver::ProfilePrint_nid_no_patch("%s\n", text.c_str());
}

void noteObservedCopyBack(std::uint64_t begin, std::uint64_t end, std::uint64_t bytes) {
    auto& registry = CopyBackObserved();
    registry.copiedBack.Add(bytes);
    bool trap = false;
    {
        std::lock_guard lock(registry.mutex);
        auto [entry, inserted] = registry.entries.try_emplace({begin, end});
        if (!inserted) retireObservedLocked(registry, entry->second);
        const bool held = !inserted && entry->second.trapped;
        entry->second = ObservedCopyBack{bytes, held};
        registry.longest = std::max(registry.longest, end - begin);
        registry.live.store(registry.entries.size(), std::memory_order_release);
        trap = !held;
    }
    bool trapped = !trap;
    if (trap && ReadTrapsReady()) trapped = GuestWriteWatch::GuestWriteWatchTrapReads_nid_postfix(static_cast<std::uintptr_t>(begin), static_cast<std::size_t>(end - begin));
    (trapped ? registry.trapped : registry.untrapped).Add(bytes);
    if (trap && trapped) {
        std::lock_guard lock(registry.mutex);
        if (const auto entry = registry.entries.find({begin, end}); entry != registry.entries.end()) entry->second.trapped = true;
        else GuestWriteWatch::GuestWriteWatchReleaseReads_nid_postfix(static_cast<std::uintptr_t>(begin), static_cast<std::size_t>(end - begin));
    }
    reportCopyBackObservations(false);
}

template <typename TRanges>
void observeCopyBacks(const TRanges& ranges, Observer observer, bool selfCopies) {
    auto& registry = CopyBackObserved();
    if (registry.live.load(std::memory_order_acquire) == 0) return;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> released;
    {
        std::lock_guard lock(registry.mutex);
        for (const auto& [begin, end] : ranges) {
            if (end <= begin) continue;
            registry.observations[static_cast<std::size_t>(observer)].Add(end - begin);
            const auto from = begin > registry.longest ? begin - registry.longest : 0;
            for (auto entry = registry.entries.lower_bound({from, 0}); entry != registry.entries.end() && entry->first.first < end; ++entry) {
                if (entry->first.second <= begin) continue;
                if (selfCopies && entry->first.first == begin && entry->first.second == end) {
                    registry.selfCopies.Add(end - begin);
                    continue;
                }
                auto& seen = entry->second;
                if (seen.first == Observer::Count) seen.first = observer;
                if (!cpuObserver(observer) || seen.cpuSeen) continue;
                seen.cpuSeen = true;
                seen.firstCpu = observer;
                if (!seen.trapped) continue;
                seen.trapped = false;
                if (observer != Observer::TrapFault) released.push_back(entry->first);
            }
        }
    }
    for (const auto& [begin, end] : released) GuestWriteWatch::GuestWriteWatchReleaseReads_nid_postfix(static_cast<std::uintptr_t>(begin), static_cast<std::size_t>(end - begin));
}

std::optional<DirtyRanges> captureWindowWrites(std::uint64_t begin, std::uint64_t end, std::uint64_t from, std::span<const std::pair<std::uint64_t, std::uint64_t>> own) {
    if (from == 0) return std::nullopt;
    DirtyRanges changed;
    GuestMemory::ChangedPageCounts counts;
    if (!GuestMemory::ChangedPages(begin, static_cast<std::size_t>(end - begin), from, changed, counts)) return std::nullopt;
    DirtyRanges written(own.begin(), own.end());
    mergeDirtyRanges(written);
    DirtyRanges kept;
    for (auto [first, last] : changed) {
        for (const auto& [ownBegin, ownEnd] : written) {
            if (ownEnd <= first || ownBegin >= last) continue;
            if (ownBegin > first) kept.emplace_back(first, ownBegin);
            first = std::max(first, ownEnd);
            if (first >= last) break;
        }
        if (first < last) kept.emplace_back(first, last);
    }
    mergeDirtyRanges(kept);
    if (!kept.empty()) {
        std::uint64_t bytes = 0;
        for (const auto& [first, last] : kept) bytes += last - first;
        Persistent().captureWindow.Add(bytes);
    }
    return kept;
}

void captureResident(const Context& context, std::uint64_t begin, std::uint64_t end, const std::shared_ptr<Buffer>& buffer, std::uint64_t serial, std::uint64_t generation, const std::shared_ptr<Buffer>& snapshot, std::uint64_t aliasStamp, DirtyRanges pending = {}) {
    auto& shadows = Residents();
    auto& stats = Persistent();
    const auto bytes = end - begin;
    const auto limit = residentBytesLimit();
    const auto entriesLimit = residentEntriesLimit();
    std::vector<std::shared_ptr<Buffer>> released;
    std::lock_guard lock(shadows.mutex);
    if (persistentVramEnabled()) {
        if (const auto same = shadows.entries.find({begin, end}); same != shadows.entries.end()) {
            shadows.bytes -= bytes;
            released.push_back(std::move(same->second.buffer));
            if (same->second.snapshot != nullptr) released.push_back(std::move(same->second.snapshot));
            shadows.entries.erase(same);
        }
    } else {
        static_cast<void>(dropResidentLocked(shadows, begin, end));
    }
    const bool paired = residentSnapshotPairsEnabled() && snapshot != nullptr && snapshot != buffer;
    if (paired) stats.pairsCaptured.Add(bytes);
    shadows.entries[{begin, end}] = ResidentShadow{buffer, context.device, serial, generation, ++shadows.clock, {}, paired ? snapshot : nullptr, aliasStamp, std::move(pending)};
    shadows.bytes += bytes;
    shadows.longest = std::max(shadows.longest, bytes);
    while (shadows.entries.size() > entriesLimit || shadows.bytes > limit) {
        auto oldest = shadows.entries.begin();
        for (auto entry = shadows.entries.begin(); entry != shadows.entries.end(); ++entry) {
            if (entry->second.stamp < oldest->second.stamp) oldest = entry;
        }
        shadows.bytes -= oldest->first.second - oldest->first.first;
        released.push_back(std::move(oldest->second.buffer));
        if (oldest->second.snapshot != nullptr) released.push_back(std::move(oldest->second.snapshot));
        shadows.entries.erase(oldest);
        stats.evictions.fetch_add(1, std::memory_order_relaxed);
    }
    for (auto& held : shadows.released) released.push_back(std::move(held));
    shadows.released.clear();
    publishResidentCounts(shadows);
    stats.captures.fetch_add(1, std::memory_order_relaxed);
}

void notePersistentRestamp(std::uint64_t regionBegin, std::uint64_t regionEnd, const Buffer* buffer, std::uint64_t from, std::uint64_t to, std::uint64_t stamp) {
    if (stamp == 0 || from >= to || buffer == nullptr) return;
    auto& shadows = Residents();
    std::lock_guard lock(shadows.mutex);
    const auto entry = shadows.entries.find({regionBegin, regionEnd});
    if (entry == shadows.entries.end() || entry->second.buffer.get() != buffer) return;
    auto& restamps = entry->second.restamps;
    if (restamps.size() >= 16) restamps.erase(restamps.begin());
    restamps.push_back({from, to, stamp});
}

void takePeerCopies(const Context& context, std::uint64_t begin, std::uint64_t end, DirtyRanges& dirty, std::vector<PeerCopy>& peers) {
    struct Candidate {
        std::uint64_t begin;
        std::uint64_t end;
        std::shared_ptr<Buffer> buffer;
        std::uint64_t importSerial;
        std::uint64_t generation;
        std::uint64_t aliasStamp;
        DirtyRanges stale;
    };
    std::vector<Candidate> candidates;
    {
        auto& shadows = Residents();
        std::lock_guard lock(shadows.mutex);
        const auto from = begin > shadows.longest ? begin - shadows.longest : 0;
        for (auto entry = shadows.entries.lower_bound({from, 0}); entry != shadows.entries.end() && entry->first.first < end; ++entry) {
            if (entry->first.second <= begin || entry->second.device != context.device || entry->second.buffer == nullptr) continue;
            DirtyRanges stale = entry->second.gpuDirty;
            stale.insert(stale.end(), entry->second.pending.begin(), entry->second.pending.end());
            for (const auto& mark : entry->second.reach) {
                if (!mark.token->load(std::memory_order_acquire)) stale.emplace_back(mark.from, mark.to);
            }
            mergeDirtyRanges(stale);
            candidates.push_back({entry->first.first, entry->first.second, entry->second.buffer, entry->second.importSerial, entry->second.generation, entry->second.aliasStamp, std::move(stale)});
        }
    }
    if (candidates.empty()) return;
    auto& stats = Persistent();
    for (const auto& candidate : candidates) {
        const auto bytes = static_cast<std::size_t>(candidate.end - candidate.begin);
        if (candidate.importSerial == 0 || HostImportSerial(context, candidate.begin, bytes, false) != candidate.importSerial) continue;
        if (DirectMemoryAliasStamp_nid_postfix(static_cast<std::uintptr_t>(candidate.begin), bytes) != candidate.aliasStamp) continue;
        DirtyRanges remaining;
        for (const auto& [first, last] : dirty) {
            const auto low = std::max(first, candidate.begin);
            const auto high = std::min(last, candidate.end);
            const bool stale = low >= high || std::any_of(candidate.stale.begin(), candidate.stale.end(), [&](const auto& range) { return range.first < high && low < range.second; }) || !GuestMemory::UnchangedSince(low, static_cast<std::size_t>(high - low), candidate.generation);
            if (stale) {
                remaining.emplace_back(first, last);
                continue;
            }
            if (first < low) remaining.emplace_back(first, low);
            if (high < last) remaining.emplace_back(high, last);
            peers.push_back({low, high, candidate.buffer, candidate.begin});
            stats.refreshPeer.Add(high - low);
        }
        dirty = std::move(remaining);
        if (dirty.empty()) break;
    }
    mergeDirtyRanges(dirty);
}

std::atomic<std::uint64_t> persistentTracedBegin{0};

void tracePersistent(std::uint64_t begin, const char* format, ...) {
    static const bool trace = std::getenv("APS5_TRACE_PERSISTENT_MISSES") != nullptr;
    static const std::uint64_t chosen = [] {
        const char* value = std::getenv("APS5_TRACE_PERSISTENT_BEGIN");
        return value != nullptr ? std::strtoull(value, nullptr, 16) : 0ull;
    }();
    if (!trace || begin != (chosen != 0 ? chosen : persistentTracedBegin.load(std::memory_order_relaxed))) return;
    static std::atomic<int> lines{0};
    if (lines.fetch_add(1, std::memory_order_relaxed) >= 20000) return;
    char text[256];
    va_list arguments;
    va_start(arguments, format);
    std::vsnprintf(text, sizeof(text), format, arguments);
    va_end(arguments);
    std::fprintf(stderr, "[persistent-trace] 0x%llx %s\n", static_cast<unsigned long long>(begin), text);
}

ResidentTake takeResidentShadow(const Context& context, std::uint64_t begin, std::uint64_t end) {
    auto& shadows = Residents();
    auto& stats = Persistent();
    std::vector<std::shared_ptr<Buffer>> released;
    ResidentShadow shadow;
    bool found = false;
    {
        std::lock_guard lock(shadows.mutex);
        released.swap(shadows.released);
        const auto entry = shadows.entries.find({begin, end});
        if (entry != shadows.entries.end()) {
            shadow = std::move(entry->second);
            shadows.bytes -= end - begin;
            shadows.entries.erase(entry);
            publishResidentCounts(shadows);
            found = true;
        } else if (static const bool trace = std::getenv("APS5_TRACE_PERSISTENT_MISSES") != nullptr; trace && end - begin >= (std::uint64_t{1} << 20u)) {
            static std::atomic<int> traced{0};
            std::uint64_t expected = 0;
            persistentTracedBegin.compare_exchange_strong(expected, begin);
            if (traced.fetch_add(1, std::memory_order_relaxed) < 300) {
                const auto from = begin > shadows.longest ? begin - shadows.longest : 0;
                std::string overlapping;
                for (auto other = shadows.entries.lower_bound({from, 0}); other != shadows.entries.end() && other->first.first < end; ++other) {
                    if (other->first.second <= begin) continue;
                    char item[64];
                    std::snprintf(item, sizeof(item), " 0x%llx+0x%llx", static_cast<unsigned long long>(other->first.first), static_cast<unsigned long long>(other->first.second - other->first.first));
                    overlapping += item;
                }
                std::fprintf(stderr, "[persistent-miss] absent 0x%llx+0x%llx; overlapping entries:%s\n", static_cast<unsigned long long>(begin), static_cast<unsigned long long>(end - begin), overlapping.empty() ? " none" : overlapping.c_str());
            }
        }
    }
    const auto miss = [&](ResidentMiss reason) -> ResidentTake {
        stats.misses[static_cast<std::size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
        return {};
    };
    if (!found) return miss(ResidentMiss::Absent);
    tracePersistent(begin, "take found +0x%llx", static_cast<unsigned long long>(end - begin));
    const auto bytes = static_cast<std::size_t>(end - begin);
    if (shadow.device != context.device || shadow.buffer == nullptr) return miss(ResidentMiss::Device);
    if (shadow.importSerial == 0 || HostImportSerial(context, begin, bytes, false) != shadow.importSerial) return miss(ResidentMiss::Import);
    if (DirectMemoryAliased_nid_postfix(static_cast<std::uintptr_t>(begin), bytes)) return miss(ResidentMiss::Aliased);
    if (DirectMemoryAliasStamp_nid_postfix(static_cast<std::uintptr_t>(begin), bytes) != shadow.aliasStamp) return miss(ResidentMiss::AliasStamp);
    static_cast<void>(GuestMemory::CollectWrites(begin, bytes));
    ResidentTake taken;
    const auto rangeBytes = [](const DirtyRanges& ranges) {
        std::uint64_t total = 0;
        for (const auto& [from, to] : ranges) total += to - from;
        return total;
    };
    if (!shadow.pending.empty()) stats.refreshPending.Add(rangeBytes(shadow.pending));
    if (!shadow.gpuDirty.empty()) stats.refreshGpu.Add(rangeBytes(shadow.gpuDirty));
    taken.dirty = std::move(shadow.pending);
    const auto pendingCount = taken.dirty.size();
    if (!GuestMemory::UnchangedSince(begin, bytes, shadow.generation)) {
        if (!stagingDirtyBlocksEnabled()) return miss(ResidentMiss::Tracker);
        if (stagingDirtyPagesEnabled()) {
            GuestMemory::ChangedPageCounts changed;
            if (!GuestMemory::ChangedPages(begin, bytes, shadow.generation, taken.dirty, changed)) return miss(ResidentMiss::Tracker);
            stats.refreshedBlocks.fetch_add(changed.blocks, std::memory_order_relaxed);
            stats.refreshedPages.fetch_add(changed.pages, std::memory_order_relaxed);
        } else {
            std::uint64_t blocks = 0;
            if (!cpuDirtyBlocks(begin, end, shadow.generation, taken.dirty, blocks)) return miss(ResidentMiss::Tracker);
            stats.refreshedBlocks.fetch_add(blocks, std::memory_order_relaxed);
        }
        if (taken.dirty.size() > pendingCount && !shadow.restamps.empty()) {
            DirtyRanges kept(taken.dirty.begin(), taken.dirty.begin() + static_cast<std::ptrdiff_t>(pendingCount));
            for (std::size_t index = pendingCount; index < taken.dirty.size(); ++index) {
                auto [first, last] = taken.dirty[index];
                for (const auto& [from, to, stamp] : shadow.restamps) {
                    const auto low = std::max(first, from);
                    const auto high = std::min(last, to);
                    if (low >= high) continue;
                    const auto span = static_cast<std::size_t>(high - low);
                    if (GuestMemory::NewestStamp(low, span) != stamp || !GuestMemory::CpuUnchangedSinceCollected(low, span, shadow.generation)) continue;
                    if (first < low) kept.emplace_back(first, low);
                    stats.selfRestamps.Add(high - low);
                    first = high;
                    if (first >= last) break;
                }
                if (first < last) kept.emplace_back(first, last);
            }
            taken.dirty = std::move(kept);
        }
        if (taken.dirty.size() > pendingCount) {
            stats.refreshCpu.Add(rangeBytes(DirtyRanges(taken.dirty.begin() + static_cast<std::ptrdiff_t>(pendingCount), taken.dirty.end())));
            static const bool split = std::getenv("APS5_PROFILE_PERSISTENT_STAMPS") != nullptr;
            if (split) {
                const auto first = begin & ~(DirtyBlockBytes - 1u);
                const auto count = static_cast<std::size_t>(((end - 1u) & ~(DirtyBlockBytes - 1u)) - first) / DirtyBlockBytes + 1u;
                std::vector<std::uint64_t> generations(count, shadow.generation);
                std::vector<std::uint8_t> changed(count, GuestMemory::BlockWritten);
                std::vector<std::uint8_t> cpu(count, 1);
                if (GuestMemory::ChangedBlocks(begin, bytes, generations, changed, cpu)) {
                    for (std::size_t block = 0; block < count; ++block) {
                        if (changed[block] == GuestMemory::BlockUnchanged) continue;
                        (cpu[block] != 0 ? stats.stampCpuBlocks : stats.stampDriverBlocks).fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        }
    }
    std::uint64_t cpuChangedBytes = 0;
    for (std::size_t index = std::min(pendingCount, taken.dirty.size()); index < taken.dirty.size(); ++index) cpuChangedBytes += taken.dirty[index].second - taken.dirty[index].first;
    const auto cpuChangedRuns = taken.dirty.size() - std::min(pendingCount, taken.dirty.size());
    for (const auto& [from, to] : shadow.gpuDirty) {
        const auto clippedFrom = std::max(from, begin);
        const auto clippedTo = std::min(to, end);
        if (clippedFrom < clippedTo) taken.dirty.emplace_back(clippedFrom, clippedTo);
    }
    for (const auto& mark : shadow.reach) {
        const auto clippedFrom = std::max(mark.from, begin);
        const auto clippedTo = std::min(mark.to, end);
        if (clippedFrom >= clippedTo) continue;
        if (mark.token->load(std::memory_order_acquire)) {
            stats.reachResolved.Add(clippedTo - clippedFrom);
            continue;
        }
        stats.reachUnresolved.Add(clippedTo - clippedFrom);
        taken.dirty.emplace_back(clippedFrom, clippedTo);
    }
    mergeDirtyRanges(taken.dirty);
    const auto mergedRuns = taken.dirty.size();
    const auto mergedBytes = rangeBytes(taken.dirty);
    if (persistentVramEnabled() && !taken.dirty.empty()) takePeerCopies(context, begin, end, taken.dirty, taken.peers);
    tracePersistent(begin, "take refresh: gpu-dirty %zu runs %llu bytes, reach marks %zu, merged %zu runs %llu bytes, after peers %zu runs %llu bytes from the import (%zu peer copies)", shadow.gpuDirty.size(), static_cast<unsigned long long>(rangeBytes(shadow.gpuDirty)), shadow.reach.size(), mergedRuns, static_cast<unsigned long long>(mergedBytes), taken.dirty.size(), static_cast<unsigned long long>(rangeBytes(taken.dirty)), taken.peers.size());
    static const std::uint64_t traceRefreshMin = [] {
        const char* value = std::getenv("APS5_TRACE_REFRESH_MIN_KIB");
        return value != nullptr && value[0] != '\0' ? std::strtoull(value, nullptr, 10) << 10u : 0ull;
    }();
    if (traceRefreshMin != 0 && bytes >= traceRefreshMin && !taken.dirty.empty()) {
        static std::atomic<int> traced{0};
        if (traced.fetch_add(1, std::memory_order_relaxed) < 400) {
            std::fprintf(stderr, "[refresh-trace] 0x%llx+0x%llx: cpu or driver stamped %zu runs %llu bytes, ", static_cast<unsigned long long>(begin), static_cast<unsigned long long>(bytes), cpuChangedRuns, static_cast<unsigned long long>(cpuChangedBytes));
            std::fprintf(stderr, "[refresh-trace] 0x%llx+0x%llx: pending %zu runs, gpu-dirty %zu runs %llu bytes (hull folds so far %llu), reach marks %zu, refresh %zu runs %llu bytes before peers, %zu runs %llu bytes from the import after peers\n", static_cast<unsigned long long>(begin), static_cast<unsigned long long>(bytes), pendingCount, shadow.gpuDirty.size(), static_cast<unsigned long long>(rangeBytes(shadow.gpuDirty)), static_cast<unsigned long long>(stats.hullFolds.load(std::memory_order_relaxed)), shadow.reach.size(), mergedRuns, static_cast<unsigned long long>(mergedBytes), taken.dirty.size(), static_cast<unsigned long long>(rangeBytes(taken.dirty)));
        }
    }
    taken.buffer = std::move(shadow.buffer);
    taken.snapshot = std::move(shadow.snapshot);
    taken.importSerial = shadow.importSerial;
    return taken;
}

struct PersistentMismatch {
    AgcDriver::Mutex mutex;
    std::string text;
    std::atomic<bool> pending{false};
};

PersistentMismatch& Mismatches() {
    static PersistentMismatch mismatch;
    return mismatch;
}

void throwPersistentMismatch() {
    auto& mismatch = Mismatches();
    if (!mismatch.pending.load(std::memory_order_acquire)) return;
    std::string text;
    {
        std::lock_guard lock(mismatch.mutex);
        if (!mismatch.pending.exchange(false, std::memory_order_acq_rel)) return;
        text = std::move(mismatch.text);
        mismatch.text.clear();
    }
    throw std::runtime_error(text);
}

void recordResidentVerify(const Context& context, Recorder& recorder, VkCommandBuffer commands, VkBuffer bound, VkBuffer source, std::uint64_t sourceOffset, std::uint64_t begin, std::uint64_t bytes, bool pair = false) {
    auto seen = std::make_shared<Buffer>(context, static_cast<std::size_t>(bytes), VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    auto fresh = std::make_shared<Buffer>(context, static_cast<std::size_t>(bytes), VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    CopyBuffer(context, commands, bound, 0, seen->Handle(), 0, bytes);
    CopyBuffer(context, commands, source, sourceOffset, fresh->Handle(), 0, bytes);
    RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
    recorder.Keep(seen, seen->Bytes().size());
    recorder.Keep(fresh, fresh->Bytes().size());
    recorder.OnComplete([seen, fresh, begin, pair] {
        const auto left = seen->Bytes();
        const auto right = fresh->Bytes();
        Persistent().verified.fetch_add(1, std::memory_order_relaxed);
        const auto first = std::mismatch(left.begin(), left.end(), right.begin(), right.end());
        if (first.first == left.end()) return;
        std::size_t differing = 0;
        for (std::size_t index = 0; index < left.size(); ++index) differing += left[index] != right[index] ? 1u : 0u;
        Persistent().mismatches.fetch_add(1, std::memory_order_relaxed);
        char text[400];
        if (pair) std::snprintf(text, sizeof(text), "APS5_VERIFY_PERSISTENT_GUEST_MEMORY: the paired compare snapshot of the resident device shadow for 0x%llx+0x%llx differs from the shadow at offset 0x%llx (%zu of %zu bytes) before the work: the last copy-back missed a changed dword or a refresh reached only one of them", static_cast<unsigned long long>(begin), static_cast<unsigned long long>(left.size()), static_cast<unsigned long long>(first.first - left.begin()), differing, left.size());
        else std::snprintf(text, sizeof(text), "APS5_VERIFY_PERSISTENT_GUEST_MEMORY: the resident device shadow bound for 0x%llx+0x%llx differs from its host import at offset 0x%llx (%zu of %zu bytes): a write reached the import that no recorder write note and no write-tracker stamp reported, or a guest CPU store raced the GPU read", static_cast<unsigned long long>(begin), static_cast<unsigned long long>(left.size()), static_cast<unsigned long long>(first.first - left.begin()), differing, left.size());
        std::fprintf(stderr, "[persistent] %s\n", text);
        auto& mismatch = Mismatches();
        std::lock_guard lock(mismatch.mutex);
        if (mismatch.pending.load(std::memory_order_relaxed)) return;
        mismatch.text = text;
        mismatch.pending.store(true, std::memory_order_release);
    });
}

void reportPersistent() {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    if (!profile && !persistentGuestMemoryEnabled()) return;
    auto& stats = Persistent();
    const auto nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    auto last = stats.lastReport.load(std::memory_order_relaxed);
    if (last == 0) {
        stats.lastReport.compare_exchange_strong(last, nowMs);
        return;
    }
    if (nowMs - last < 10000 || !stats.lastReport.compare_exchange_strong(last, nowMs)) return;
    std::vector<std::uint64_t> current;
    const auto take = [&](const PersistentTally& tally) {
        current.push_back(tally.count.load(std::memory_order_relaxed));
        current.push_back(tally.bytes.load(std::memory_order_relaxed));
    };
    take(stats.fromImport);
    take(stats.fromResident);
    take(stats.keptResident);
    take(stats.copiedBack);
    take(stats.inPlace);
    take(stats.impliedInPlace);
    for (const auto& reason : stats.reasons) take(reason);
    for (const auto& miss : stats.misses) current.push_back(miss.load(std::memory_order_relaxed));
    for (const auto* counter : {&stats.captures, &stats.captureRefusals, &stats.gpuWriteDrops, &stats.readDrops, &stats.evictions, &stats.verified, &stats.mismatches}) current.push_back(counter->load(std::memory_order_relaxed));
    take(stats.refreshed);
    for (const auto* counter : {&stats.refreshedBlocks, &stats.gpuDirtyNotes, &stats.refusedAddressStores, &stats.refusedDeferredCopyBack, &stats.refusedAliased, &stats.refreshedPages}) current.push_back(counter->load(std::memory_order_relaxed));
    take(stats.adopted);
    for (const auto* counter : {&stats.adoptHeld, &stats.adoptRefused}) current.push_back(counter->load(std::memory_order_relaxed));
    take(stats.residentSnapshots);
    take(stats.snapshotCopies);
    take(stats.pairsCaptured);
    take(stats.pairsUsed);
    take(stats.vramMade);
    take(stats.vramShared);
    take(stats.vramRefused);
    take(stats.captureWindow);
    take(stats.markedStores);
    take(stats.markedReach);
    take(stats.refreshCpu);
    take(stats.refreshGpu);
    take(stats.refreshPending);
    take(stats.refreshPeer);
    take(stats.selfRestamps);
    current.push_back(stats.stampCpuBlocks.load(std::memory_order_relaxed));
    current.push_back(stats.stampDriverBlocks.load(std::memory_order_relaxed));
    static std::vector<std::uint64_t> previous;
    previous.resize(current.size(), 0);
    std::vector<std::uint64_t> delta(current.size());
    for (std::size_t index = 0; index < current.size(); ++index) delta[index] = current[index] - previous[index];
    previous = current;
    const auto mib = [](std::uint64_t bytes) { return bytes / 1048576.0; };
    std::size_t at = 0;
    const auto nextTally = [&] {
        const auto count = delta[at];
        const auto bytes = delta[at + 1];
        at += 2;
        return std::pair{static_cast<unsigned long long>(count), mib(bytes)};
    };
    const auto [importCount, importMiB] = nextTally();
    const auto [residentCount, residentMiB] = nextTally();
    const auto [keptCount, keptMiB] = nextTally();
    const auto [backCount, backMiB] = nextTally();
    const auto [placeCount, placeMiB] = nextTally();
    const auto [impliedCount, impliedMiB] = nextTally();
    char piece[1024];
    std::string text;
    std::snprintf(piece, sizeof(piece), "[persistent] (10 s, APS5_PERSISTENT_GUEST_MEMORY=%d): staged in %llu regions %.1f MiB: from host imports %llu %.1f MiB, from resident shadows %llu %.1f MiB, resident in place %llu %.1f MiB; ", persistentGuestMemoryEnabled() ? 1 : 0, importCount + residentCount + keptCount, importMiB + residentMiB + keptMiB, importCount, importMiB, residentCount, residentMiB, keptCount, keptMiB);
    text += piece;
    std::snprintf(piece, sizeof(piece), "copied back %llu ranges %.1f MiB; descriptor regions bound in place %llu %.1f MiB; address-implied writes kept in place %llu %.1f MiB; GPU copies by reason:", backCount, backMiB, placeCount, placeMiB, impliedCount, impliedMiB);
    text += piece;
    for (const auto* name : StageReasonNames) {
        const auto [count, bytes] = nextTally();
        std::snprintf(piece, sizeof(piece), " %s %llu %.1f MiB", name, count, bytes);
        text += piece;
    }
    text += "; resident misses:";
    for (const auto* name : ResidentMissNames) {
        std::snprintf(piece, sizeof(piece), " %s %llu", name, static_cast<unsigned long long>(delta[at++]));
        text += piece;
    }
    const auto captures = delta[at++];
    const auto refusals = delta[at++];
    const auto gpuDrops = delta[at++];
    const auto readDrops = delta[at++];
    const auto evictions = delta[at++];
    const auto verified = delta[at++];
    const auto mismatches = delta[at++];
    const auto [refreshCount, refreshMiB] = nextTally();
    const auto refreshBlocks = delta[at++];
    const auto gpuDirty = delta[at++];
    const auto refusedStores = delta[at++];
    const auto refusedDeferred = delta[at++];
    const auto refusedAliased = delta[at++];
    const auto refreshPages = delta[at++];
    const auto [adoptCount, adoptMiB] = nextTally();
    const auto adoptHeld = delta[at++];
    const auto adoptRefused = delta[at++];
    const auto [residentSnapshotCount, residentSnapshotMiB] = nextTally();
    const auto [snapshotCopyCount, snapshotCopyMiB] = nextTally();
    const auto [pairCaptureCount, pairCaptureMiB] = nextTally();
    const auto [pairUseCount, pairUseMiB] = nextTally();
    const auto [vramMadeCount, vramMadeMiB] = nextTally();
    const auto [vramSharedCount, vramSharedMiB] = nextTally();
    const auto [vramRefusedCount, vramRefusedMiB] = nextTally();
    const auto [windowCount, windowMiB] = nextTally();
    const auto [storeMarkCount, storeMarkMiB] = nextTally();
    const auto [reachMarkCount, reachMarkMiB] = nextTally();
    const auto [cpuRefreshCount, cpuRefreshMiB] = nextTally();
    const auto [gpuRefreshCount, gpuRefreshMiB] = nextTally();
    const auto [pendingRefreshCount, pendingRefreshMiB] = nextTally();
    const auto [peerRefreshCount, peerRefreshMiB] = nextTally();
    const auto [selfCount, selfMiB] = nextTally();
    const auto cpuStampBlocks = delta[at++];
    const auto driverStampBlocks = delta[at++];
    auto& shadows = Residents();
    std::snprintf(piece, sizeof(piece), "; captured %llu, refused %llu, dropped by GPU write notes %llu, by read-only bindings %llu, evicted %llu, live %zu %.1f MiB; verified %llu, mismatches %llu", static_cast<unsigned long long>(captures), static_cast<unsigned long long>(refusals), static_cast<unsigned long long>(gpuDrops), static_cast<unsigned long long>(readDrops), static_cast<unsigned long long>(evictions), shadows.live.load(std::memory_order_relaxed), mib(shadows.liveBytes.load(std::memory_order_relaxed)), static_cast<unsigned long long>(verified), static_cast<unsigned long long>(mismatches));
    text += piece;
    std::snprintf(piece, sizeof(piece), "; refused for address stores %llu, for a deferred copy-back %llu, for another view of the memory %llu; dirty refresh (APS5_STAGING_DIRTY_BLOCKS=%d): %llu uses %.1f MiB copied from imports, %llu CPU-written 64 KiB blocks, %llu GPU write notes marked", static_cast<unsigned long long>(refusedStores), static_cast<unsigned long long>(refusedDeferred), static_cast<unsigned long long>(refusedAliased), stagingDirtyBlocksEnabled() ? 1 : 0, refreshCount, refreshMiB, static_cast<unsigned long long>(refreshBlocks), static_cast<unsigned long long>(gpuDirty));
    text += piece;
    std::snprintf(piece, sizeof(piece), "; refreshed 4 KiB pages (APS5_STAGING_DIRTY_PAGES=%d) %llu", stagingDirtyPagesEnabled() ? 1 : 0, static_cast<unsigned long long>(refreshPages));
    text += piece;
    std::snprintf(piece, sizeof(piece), "; shadows adopted by new builds (APS5_ADOPT_RESIDENT_SHADOWS=%d) %llu %.1f MiB, held elsewhere %llu, refused %llu", adoptResidentShadowsEnabled() ? 1 : 0, adoptCount, adoptMiB, static_cast<unsigned long long>(adoptHeld), static_cast<unsigned long long>(adoptRefused));
    text += piece;
    std::snprintf(piece, sizeof(piece), "; copy-back compare snapshots: resident shadows used (APS5_RESIDENT_COPY_BACK_SNAPSHOT=%d) %llu %.1f MiB, snapshot copies made %llu %.1f MiB", residentCopyBackSnapshotsEnabled() ? 1 : 0, residentSnapshotCount, residentSnapshotMiB, snapshotCopyCount, snapshotCopyMiB);
    text += piece;
    std::snprintf(piece, sizeof(piece), "; snapshot pairs (APS5_RESIDENT_SNAPSHOT_PAIRS=%d): captured %llu %.1f MiB, compared in place %llu %.1f MiB", residentSnapshotPairsEnabled() ? 1 : 0, pairCaptureCount, pairCaptureMiB, pairUseCount, pairUseMiB);
    text += piece;
    if (persistentVramEnabled()) {
        std::snprintf(piece, sizeof(piece), "; persistent VRAM buffers (APS5_PERSISTENT_VRAM_BUFFERS=1): made %llu %.1f MiB, shared by builds %llu %.1f MiB, refused %llu %.1f MiB, live %llu %.1f MiB of %llu MiB; capture-window refreshes %llu %.1f MiB", vramMadeCount, vramMadeMiB, vramSharedCount, vramSharedMiB, vramRefusedCount, vramRefusedMiB, static_cast<unsigned long long>(stats.vramLiveBuffers.load(std::memory_order_relaxed)), mib(stats.vramLiveBytes.load(std::memory_order_relaxed)), static_cast<unsigned long long>(persistentVramBudget() >> 20u), windowCount, windowMiB);
        text += piece;
    }
    std::snprintf(piece, sizeof(piece), "; GPU write notes on shadows: stores %llu %.1f MiB, reach %llu %.1f MiB; refresh sources: CPU pages %llu %.1f MiB, GPU notes %llu %.1f MiB, capture window %llu %.1f MiB; served from current peer shadows in VRAM %llu %.1f MiB; skipped as the shadow's own completion restamp %llu %.1f MiB; changed 64 KiB blocks by newest stamp (APS5_PROFILE_PERSISTENT_STAMPS): CPU %llu, driver %llu", storeMarkCount, storeMarkMiB, reachMarkCount, reachMarkMiB, cpuRefreshCount, cpuRefreshMiB, gpuRefreshCount, gpuRefreshMiB, pendingRefreshCount, pendingRefreshMiB, peerRefreshCount, peerRefreshMiB, selfCount, selfMiB, static_cast<unsigned long long>(cpuStampBlocks), static_cast<unsigned long long>(driverStampBlocks));
    text += piece;
    const auto cumulative = [](const PersistentTally& tally) { return std::pair{static_cast<unsigned long long>(tally.count.load(std::memory_order_relaxed)), static_cast<double>(tally.bytes.load(std::memory_order_relaxed)) / 1048576.0}; };
    const auto [deferredCount, deferredMiB] = cumulative(stats.reachDeferred);
    const auto [unresolvedCount, unresolvedMiB] = cumulative(stats.reachUnresolved);
    const auto [resolvedCount, resolvedMiB] = cumulative(stats.reachResolved);
    std::snprintf(piece, sizeof(piece), "; dirty sets (cumulative): hull folds %llu (APS5_PERSISTENT_FINE_DIRTY=%d, coarsened to 64 KiB %llu); reach marks held to completion (APS5_PERSISTENT_NARROW_REACH=%d) %llu %.1f MiB, refreshed before completion %llu %.1f MiB, skipped after completion %llu %.1f MiB, over the mark cap %llu", static_cast<unsigned long long>(stats.hullFolds.load(std::memory_order_relaxed)), persistentFineDirtyEnabled() ? 1 : 0, static_cast<unsigned long long>(stats.fineCoarsened.load(std::memory_order_relaxed)), persistentNarrowReachEnabled() ? 1 : 0, deferredCount, deferredMiB, unresolvedCount, unresolvedMiB, resolvedCount, resolvedMiB, static_cast<unsigned long long>(stats.reachOverflow.load(std::memory_order_relaxed)));
    text += piece;
    AgcDriver::ProfilePrint_nid_no_patch("%s\n", text.c_str());
    reportImpliedWrites();
}

constexpr std::size_t MaxCoherentDirtyRanges = 256;

struct CoherentPages {
    std::uint64_t begin = 0;
    std::uint64_t end = 0;
    std::shared_ptr<Buffer> buffer;
    std::uint64_t importSerial = 0;
    std::uint64_t since = 0;
    bool filled = false;
    bool retired = false;
    DirtyRanges gpuDirty;
    std::uint64_t lastUse = 0;
    std::uint64_t uses = 0;
    std::uint64_t verifyCursor = 0;
    std::uint64_t lastBatch = 0;
    std::uint64_t batches = 0;
    std::uint64_t hits = 0;
    std::uint64_t admittedBatch = 0;
    std::uint64_t refreshedBatch = 0;
    std::uint64_t checkedBatch = 0;
    std::uint64_t checkedSince = 0;
};

struct CoherentHistory {
    std::uint64_t end = 0;
    std::uint64_t importSerial = 0;
    std::uint64_t lastBatch = 0;
    std::uint64_t batches = 0;
    std::uint64_t since = 0;
    std::uint64_t intervals = 0;
    std::uint64_t changedBlocks = 0;
    std::uint64_t lastUse = 0;
    bool evicted = false;
};

constexpr std::size_t MaxCoherentHistory = 16384;

struct CoherentServe {
    std::shared_ptr<CoherentPages> pages;
    const Context* context = nullptr;
    VkBuffer source = VK_NULL_HANDLE;
    VkDeviceSize sourceOffset = 0;
    std::uint64_t importSerial = 0;
    const void* build = nullptr;
    std::uint64_t previousRefresh = 0;
    bool refreshed = false;
};

struct CoherentRegistry {
    std::mutex mutex;
    VkDevice device = VK_NULL_HANDLE;
    std::map<std::uint64_t, std::shared_ptr<CoherentPages>> entries;
    std::unordered_map<std::uint64_t, CoherentHistory> history;
    std::uint64_t bytes = 0;
    std::uint64_t longest = 0;
    std::uint64_t clock = 0;
    std::uint64_t fillBatch = 0;
    std::uint64_t fillBytes = 0;
    std::unordered_map<const void*, std::pair<std::uint64_t, std::vector<CoherentServe>>> served;
    std::atomic<std::size_t> live{0};
    std::atomic<std::uint64_t> liveBytes{0};
};

double coherentScore(std::uint64_t batches, std::uint64_t lastBatch, std::uint64_t batch) {
    return static_cast<double>(batches) / static_cast<double>(1u + (batch > lastBatch ? batch - lastBatch : 0u));
}

void forgetCoherentHistoryLocked(CoherentRegistry& registry) {
    if (registry.history.size() <= MaxCoherentHistory) return;
    std::vector<std::uint64_t> uses;
    uses.reserve(registry.history.size());
    for (const auto& [begin, entry] : registry.history) uses.push_back(entry.lastUse);
    const auto middle = uses.begin() + static_cast<std::ptrdiff_t>(uses.size() / 2u);
    std::nth_element(uses.begin(), middle, uses.end());
    const auto cutoff = *middle;
    std::erase_if(registry.history, [&](const auto& entry) { return entry.second.lastUse < cutoff && registry.entries.find(entry.first) == registry.entries.end(); });
}

CoherentRegistry& CoherentPagesRegistry() {
    static CoherentRegistry registry;
    return registry;
}

void publishCoherentLocked(CoherentRegistry& registry) {
    registry.live.store(registry.entries.size(), std::memory_order_release);
    registry.liveBytes.store(registry.bytes, std::memory_order_relaxed);
}

void retireCoherentLocked(CoherentRegistry& registry, std::map<std::uint64_t, std::shared_ptr<CoherentPages>>::iterator entry, std::vector<std::shared_ptr<CoherentPages>>& released) {
    entry->second->retired = true;
    registry.bytes -= entry->second->end - entry->second->begin;
    released.push_back(std::move(entry->second));
    registry.entries.erase(entry);
}

void clearCoherentPages(VkDevice device) {
    std::vector<std::shared_ptr<CoherentPages>> released;
    auto& registry = CoherentPagesRegistry();
    std::lock_guard lock(registry.mutex);
    if (registry.device != device) return;
    while (!registry.entries.empty()) retireCoherentLocked(registry, registry.entries.begin(), released);
    registry.history.clear();
    registry.longest = 0;
    registry.device = VK_NULL_HANDLE;
    publishCoherentLocked(registry);
}

void addCoherentDirty(DirtyRanges& dirty, std::uint64_t begin, std::uint64_t end) {
    dirty.emplace_back(begin, end);
    mergeDirtyRanges(dirty);
    if (dirty.size() <= MaxCoherentDirtyRanges) return;
    const auto low = dirty.front().first;
    const auto high = dirty.back().second;
    dirty.assign(1, {low, high});
}

void markCoherentGpuStore(std::uint64_t begin, std::uint64_t end) {
    auto& registry = CoherentPagesRegistry();
    if (registry.live.load(std::memory_order_acquire) == 0 || begin >= end) return;
    std::lock_guard lock(registry.mutex);
    const auto from = begin > registry.longest ? begin - registry.longest : 0;
    for (auto entry = registry.entries.lower_bound(from); entry != registry.entries.end() && entry->first < end; ++entry) {
        auto& pages = *entry->second;
        if (pages.end <= begin) continue;
        addCoherentDirty(pages.gpuDirty, std::max(begin, pages.begin), std::min(end, pages.end));
    }
}

struct CoherenceMismatch {
    AgcDriver::Mutex mutex;
    std::string text;
    std::atomic<bool> pending{false};
};

CoherenceMismatch& CoherenceMismatches() {
    static CoherenceMismatch mismatch;
    return mismatch;
}

void throwCoherenceMismatch() {
    auto& mismatch = CoherenceMismatches();
    if (!mismatch.pending.load(std::memory_order_acquire)) return;
    std::string text;
    {
        std::lock_guard lock(mismatch.mutex);
        if (!mismatch.pending.exchange(false, std::memory_order_acq_rel)) return;
        text = std::move(mismatch.text);
        mismatch.text.clear();
    }
    throw std::runtime_error(text);
}

void recordCoherentVerify(const Context& context, Recorder& recorder, VkCommandBuffer commands, VkBuffer mirror, VkBuffer source, VkDeviceSize sourceOffset, std::uint64_t begin, std::uint64_t offset, std::uint64_t bytes, std::uint64_t generation) {
    auto seen = std::make_shared<Buffer>(context, static_cast<std::size_t>(bytes), VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    auto fresh = std::make_shared<Buffer>(context, static_cast<std::size_t>(bytes), VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    CopyBuffer(context, commands, mirror, offset, seen->Handle(), 0, bytes);
    CopyBuffer(context, commands, source, sourceOffset + offset, fresh->Handle(), 0, bytes);
    RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
    recorder.Keep(seen, seen->Bytes().size());
    recorder.Keep(fresh, fresh->Bytes().size());
    const auto address = begin + offset;
    recorder.OnComplete([seen, fresh, address, generation] {
        const auto left = seen->Bytes();
        const auto right = fresh->Bytes();
        auto& stats = Coherence();
        stats.verified.fetch_add(1, std::memory_order_relaxed);
        const auto first = std::mismatch(left.begin(), left.end(), right.begin(), right.end());
        if (first.first == left.end()) return;
        const auto at = static_cast<std::uint64_t>(first.first - left.begin());
        const auto blockBegin = std::max(address, (address + at) & ~(DirtyBlockBytes - 1u));
        const auto blockEnd = std::min<std::uint64_t>(address + left.size(), ((address + at) & ~(DirtyBlockBytes - 1u)) + DirtyBlockBytes);
        static_cast<void>(GuestMemory::CollectWritesUncached(blockBegin, static_cast<std::size_t>(blockEnd - blockBegin)));
        if (!GuestMemory::UnchangedSince(blockBegin, static_cast<std::size_t>(blockEnd - blockBegin), generation)) {
            stats.raced.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        std::size_t differing = 0;
        for (std::size_t index = 0; index < left.size(); ++index) differing += left[index] != right[index] ? 1u : 0u;
        stats.mismatches.fetch_add(1, std::memory_order_relaxed);
        char text[400];
        std::snprintf(text, sizeof(text), "APS5_VERIFY_PAGE_COHERENCE: the device pages read for 0x%llx+0x%zx differ from their host import at 0x%llx (%zu bytes differ) and the write tracker stamped no CPU store there since the refresh: a write reached the import that no recorder write note and no tracker stamp reported", static_cast<unsigned long long>(address), left.size(), static_cast<unsigned long long>(address + at), differing);
        std::fprintf(stderr, "[coherence] %s\n", text);
        auto& mismatch = CoherenceMismatches();
        std::lock_guard lock(mismatch.mutex);
        if (mismatch.pending.load(std::memory_order_relaxed)) return;
        mismatch.text = text;
        mismatch.pending.store(true, std::memory_order_release);
    });
}

struct CoherentFullCheck {
    bool before = false;
    std::uint64_t begin = 0;
    std::uint64_t bytes = 0;
    std::uint64_t source = 0;
    std::uint64_t sourceOffset = 0;
    std::uint64_t importSerial = 0;
    const void* build = nullptr;
    std::uint64_t batch = 0;
    std::uint64_t admittedBatch = 0;
    std::uint64_t previousRefresh = 0;
    bool refreshed = false;
    std::uint64_t generation = 0;
    DirtyRanges excluded;
};

void recordCoherentFullCheck(const Context& context, Recorder& recorder, VkCommandBuffer commands, VkBuffer mirror, VkBuffer source, CoherentFullCheck check) {
    auto seen = std::make_shared<Buffer>(context, static_cast<std::size_t>(check.bytes), VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    auto fresh = std::make_shared<Buffer>(context, static_cast<std::size_t>(check.bytes), VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    CopyBuffer(context, commands, mirror, 0, seen->Handle(), 0, check.bytes);
    CopyBuffer(context, commands, source, check.sourceOffset, fresh->Handle(), 0, check.bytes);
    RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
    recorder.Keep(seen, seen->Bytes().size());
    recorder.Keep(fresh, fresh->Bytes().size());
    mergeDirtyRanges(check.excluded);
    recorder.OnComplete([seen, fresh, check = std::move(check)] {
        const auto left = seen->Bytes();
        const auto right = fresh->Bytes();
        auto& stats = Coherence();
        stats.fullChecks.fetch_add(1, std::memory_order_relaxed);
        if (std::memcmp(left.data(), right.data(), left.size()) == 0) return;
        const auto excluded = [&](std::uint64_t address) {
            const auto at = std::partition_point(check.excluded.begin(), check.excluded.end(), [&](const auto& range) { return range.second <= address; });
            return at != check.excluded.end() && at->first <= address;
        };
        const auto end = check.begin + check.bytes;
        std::uint64_t first = end;
        std::uint64_t differing = 0;
        std::uint64_t excludedBytes = 0;
        bool raced = false;
        for (auto block = check.begin & ~(DirtyBlockBytes - 1u); block < end; block += DirtyBlockBytes) {
            const auto from = std::max(block, check.begin);
            const auto to = std::min(block + DirtyBlockBytes, end);
            const auto low = static_cast<std::size_t>(from - check.begin);
            const auto high = static_cast<std::size_t>(to - check.begin);
            if (std::memcmp(left.data() + low, right.data() + low, high - low) == 0) continue;
            std::uint64_t blockDiffering = 0;
            std::uint64_t blockFirst = end;
            for (auto at = low; at < high; ++at) {
                if (left[at] == right[at]) continue;
                if (excluded(check.begin + at)) {
                    ++excludedBytes;
                    continue;
                }
                ++blockDiffering;
                blockFirst = std::min<std::uint64_t>(blockFirst, check.begin + at);
            }
            if (blockDiffering == 0) continue;
            static_cast<void>(GuestMemory::CollectWritesUncached(from, static_cast<std::size_t>(to - from)));
            if (!GuestMemory::UnchangedSince(from, static_cast<std::size_t>(to - from), check.generation)) {
                raced = true;
                continue;
            }
            differing += blockDiffering;
            first = std::min(first, blockFirst);
        }
        if (differing == 0) {
            if (raced) stats.fullRaced.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        stats.mismatches.fetch_add(1, std::memory_order_relaxed);
        const auto since = [&](std::uint64_t from) { return from != 0 && check.batch >= from ? static_cast<long long>(check.batch - from) : -1ll; };
        char text[1024];
        std::snprintf(text, sizeof(text), "APS5_VERIFY_PAGE_COHERENCE_FULL: %s, the device pages of 0x%llx+0x%llx differ from their host import (import buffer 0x%llx at offset 0x%llx, import serial %llu) read by build %p: first at 0x%llx (+0x%llx), %llu bytes differ in blocks the write tracker stamped no CPU store in since the refresh (%llu differing bytes excluded as this batch's own write notes); batch %llu, %lld batches since admission, %lld since the previous refresh that copied bytes, %s in this batch: %s", check.before ? "before the dispatch (right after the refresh)" : "after the batch completed", static_cast<unsigned long long>(check.begin), static_cast<unsigned long long>(check.bytes), static_cast<unsigned long long>(check.source), static_cast<unsigned long long>(check.sourceOffset), static_cast<unsigned long long>(check.importSerial), check.build, static_cast<unsigned long long>(first), static_cast<unsigned long long>(first - check.begin), static_cast<unsigned long long>(differing), static_cast<unsigned long long>(excludedBytes), static_cast<unsigned long long>(check.batch), since(check.admittedBatch), since(check.previousRefresh), check.refreshed ? "refreshed" : "not refreshed", check.before ? "the refresh left the copy stale, so the copy missed a write made before it (an import write with no write note and no tracker stamp) or the refresh copied the wrong runs" : "with no before-the-dispatch report for this range the copy matched at its refresh, so the import changed after the refresh in this batch without a write note (a GPU store the recorder did not note, or a write through another path), and reads of the copy later in the batch saw old bytes");
        std::fprintf(stderr, "[coherence] %s\n", text);
        auto& mismatch = CoherenceMismatches();
        std::lock_guard lock(mismatch.mutex);
        if (mismatch.pending.load(std::memory_order_relaxed)) return;
        mismatch.text = text;
        mismatch.pending.store(true, std::memory_order_release);
    });
}

void reportCoherence() {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    if (!profile) return;
    auto& stats = Coherence();
    const auto nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    auto last = stats.lastReport.load(std::memory_order_relaxed);
    if (last == 0) {
        stats.lastReport.compare_exchange_strong(last, nowMs);
        return;
    }
    if (nowMs - last < 10000 || !stats.lastReport.compare_exchange_strong(last, nowMs)) return;
    const std::array<const std::atomic<std::uint64_t>*, 33> counters{&stats.builds, &stats.servedBuilds, &stats.ranges, &stats.fills, &stats.fillBytes, &stats.refreshes, &stats.cpuBlocks, &stats.gpuRanges, &stats.copiedBytes, &stats.reused, &stats.keptStores, &stats.keptWrites, &stats.keptReach, &stats.keptUnwatched, &stats.keptSmall, &stats.keptDeviceLocal, &stats.keptMemory, &stats.evictions, &stats.fullChecks, &stats.fullRaced, &stats.verified, &stats.raced, &stats.mismatches, &stats.microseconds, &stats.admitted, &stats.readmitted, &stats.declinedReuse, &stats.declinedWrites, &stats.reuseHits, &stats.evictedHits, &stats.capHits, &stats.capBytes, &stats.keptAliased};
    static std::array<std::uint64_t, 33> previous{};
    std::array<unsigned long long, 33> delta{};
    for (std::size_t index = 0; index < counters.size(); ++index) {
        const auto current = counters[index]->load(std::memory_order_relaxed);
        delta[index] = static_cast<unsigned long long>(current - previous[index]);
        previous[index] = current;
    }
    const auto mib = [](unsigned long long bytes) { return static_cast<double>(bytes) / 1048576.0; };
    auto& registry = CoherentPagesRegistry();
    AgcDriver::ProfilePrint_nid_no_patch("[coherence] APS5_PAGE_COHERENCE (10 s): %llu address-based builds, %llu read %llu ranges from device pages; %llu first fills %.1f MiB, %llu refreshes (%llu CPU-written 64 KiB blocks, %llu GPU write ranges), %.1f MiB copied from imports in all, %llu reused builds refreshed; read in place: %llu writable ranges of builds storing through addresses, %llu ranges the build writes through descriptors, %llu under a pending address store, %llu unwatched, %llu under APS5_PAGE_COHERENCE_MIN_KIB, %llu imports already device-local, %llu mapped at another address of the same physical memory, %llu refused for memory; admission: %llu admitted (%llu after an eviction), %llu declined under APS5_PAGE_COHERENCE_ADMIT=%llu batches, %llu declined for CPU writes, %llu over APS5_PAGE_COHERENCE_FILL_MIB=%llu (%.1f MiB); %llu reuse hits; held %zu ranges %.1f MiB of %llu MiB, %llu evicted (%.1f reuse hits each); verified %llu, raced %llu, full checks %llu (%llu raced), mismatches %llu; %.1f ms\n", delta[0], delta[1], delta[2], delta[3], mib(delta[4]), delta[5], delta[6], delta[7], mib(delta[8]), delta[9], delta[10], delta[11], delta[12], delta[13], delta[14], delta[15], delta[32], delta[16], delta[24], delta[25], delta[26], static_cast<unsigned long long>(pageCoherenceAdmitBatches()), delta[27], delta[30], static_cast<unsigned long long>(pageCoherenceFillCap() >> 20u), mib(delta[31]), delta[28], registry.live.load(std::memory_order_relaxed), mib(registry.liveBytes.load(std::memory_order_relaxed)), static_cast<unsigned long long>(pageCoherenceBudget() >> 20u), delta[17], delta[17] != 0 ? static_cast<double>(delta[29]) / static_cast<double>(delta[17]) : 0.0, delta[20], delta[21], delta[18], delta[19], delta[22], static_cast<double>(delta[23]) / 1000.0);
}

struct StagedCopyBack {
    const std::shared_ptr<Buffer>& buffer;
    const std::shared_ptr<Buffer>& snapshot;
    VkBuffer copySource;
    std::uint64_t copySourceBase;
    VkDeviceAddress copySourceAddress;
    std::uint64_t begin;
    std::uint64_t end;
};

bool recordStagedCopyBack(const Context& context, Recorder& recorder, VkCommandBuffer commands, const StagedCopyBack& staged, std::uint64_t from, std::uint64_t to, bool updateSnapshot = false, bool blind = false) {
    auto whole = from;
    auto wholeEnd = to;
    bool updated = false;
    const bool addressed = addressedChangedCopyBacks(context);
    if (staged.snapshot != nullptr && (addressed ? staged.copySourceAddress != 0 : staged.copySource != VK_NULL_HANDLE) && staged.begin % 4u == 0 && staged.copySourceBase % 4u == 0) {
        const auto alignedFrom = (from + 3u) & ~std::uint64_t{3};
        const auto alignedTo = to & ~std::uint64_t{3};
        static const bool traceDivergence = std::getenv("APS5_TRACE_COPY_BACK") != nullptr;
        std::shared_ptr<Buffer> counter;
        if (traceDivergence && alignedFrom < alignedTo) {
            counter = std::make_shared<Buffer>(context, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | (addressed ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0u));
            std::memset(counter->Bytes().data(), 0, 16);
        }
        const auto dwords = static_cast<std::uint32_t>((alignedTo - alignedFrom) / 4u);
        const auto recordChanged = [&] {
            if (addressed) return recorder.RecordChangedCopy(commands, staged.buffer->DeviceAddress() + (alignedFrom - staged.begin), staged.snapshot->DeviceAddress() + (alignedFrom - staged.begin), staged.copySourceAddress + (alignedFrom - staged.copySourceBase), dwords, counter != nullptr ? counter->DeviceAddress() : 0, updateSnapshot, blind && counter == nullptr);
            return recorder.RecordBoundChangedCopy(commands, {staged.buffer->Handle(), alignedFrom - staged.begin}, {staged.snapshot->Handle(), alignedFrom - staged.begin}, {staged.copySource, alignedFrom - staged.copySourceBase}, dwords, counter != nullptr ? counter->Handle() : VK_NULL_HANDLE, updateSnapshot, blind && counter == nullptr);
        };
        if (alignedFrom < alignedTo && recordChanged()) {
            if (counter != nullptr) {
                recorder.Keep(counter);
                recorder.OnComplete([counter, alignedFrom, alignedTo, regionBegin = staged.begin, regionEnd = staged.end] {
                    std::uint32_t diverged = 0;
                    std::memcpy(&diverged, counter->Bytes().data(), sizeof(diverged));
                    static const bool alwaysCopy = std::getenv("APS5_CHANGED_COPY_ALWAYS") != nullptr;
                    if (diverged != 0) std::fprintf(stderr, "[copy-back] 0x%llx+0x%llx (region 0x%llx+0x%llx): %u dwords where the shader and the CPU changed the same bytes; %s\n", static_cast<unsigned long long>(alignedFrom), static_cast<unsigned long long>(alignedTo - alignedFrom), static_cast<unsigned long long>(regionBegin), static_cast<unsigned long long>(regionEnd - regionBegin), diverged, alwaysCopy ? "the shader's bytes were stored (APS5_CHANGED_COPY_ALWAYS)" : "the CPU's bytes were kept");
                });
            }
            if (from < alignedFrom) CopyBuffer(context, commands, staged.buffer->Handle(), from - staged.begin, staged.copySource, from - staged.copySourceBase, alignedFrom - from);
            if (alignedTo < to) CopyBuffer(context, commands, staged.buffer->Handle(), alignedTo - staged.begin, staged.copySource, alignedTo - staged.copySourceBase, to - alignedTo);
            if (updateSnapshot) {
                if (from < alignedFrom) CopyBuffer(context, commands, staged.buffer->Handle(), from - staged.begin, staged.snapshot->Handle(), from - staged.begin, alignedFrom - from);
                if (alignedTo < to) CopyBuffer(context, commands, staged.buffer->Handle(), alignedTo - staged.begin, staged.snapshot->Handle(), alignedTo - staged.begin, to - alignedTo);
                updated = true;
            }
            whole = wholeEnd;
            recorder.Keep(staged.snapshot);
        }
    }
    if (whole < wholeEnd) CopyBuffer(context, commands, staged.buffer->Handle(), whole - staged.begin, staged.copySource, whole - staged.copySourceBase, wholeEnd - whole);
    recorder.Keep(staged.buffer);
    return updated;
}

struct LazyImport {
    std::uint64_t serial = 0;
    VkBuffer buffer = VK_NULL_HANDLE;
    std::uint64_t base = 0;
    VkDeviceAddress address = 0;
};

struct LazyCopyBack {
    std::shared_ptr<const Context> context;
    std::shared_ptr<Buffer> shadow;
    std::shared_ptr<Buffer> snapshot;
    DirtyRanges written;
    std::uint64_t generation = 0;
    bool flushing = false;
    LazyImport import;
    std::uint64_t trapBegin = 0;
    std::uint64_t trapEnd = 0;
};

struct LazyFlush {
    LazyKey key;
    std::uint64_t generation = 0;
    std::shared_ptr<const Context> context;
    std::shared_ptr<Buffer> shadow;
    std::shared_ptr<Buffer> snapshot;
    DirtyRanges written;
    LazyImport import;
    std::uint64_t trapBegin = 0;
    std::uint64_t trapEnd = 0;
};

constexpr std::array<const char*, static_cast<std::size_t>(LazyReason::Count)> LazyReasonNames{"cpu access", "gpu use through the import", "own refresh over written bytes", "overlapping persistent range", "verify", "lazy budget", "device teardown"};

struct LazyCopyBacks {
    AgcDriver::Mutex mutex;
    std::map<LazyKey, LazyCopyBack> entries;
    std::uint64_t longest = 0;
    std::uint64_t generations = 0;
    std::uint64_t bytes = 0;
    std::atomic<std::size_t> live{0};
    PersistentTally deferred;
    PersistentTally merged;
    PersistentTally rearmed;
    PersistentTally refusedInFlight;
    PersistentTally blind;
    PersistentTally refusedTrap;
    PersistentTally refusedOverlap;
    PersistentTally released;
    std::array<PersistentTally, static_cast<std::size_t>(LazyReason::Count)> flushed;
    std::atomic<std::uint64_t> bypassedOwed{0};
    std::atomic<std::uint64_t> bypassedFlushing{0};
    std::atomic<std::uint64_t> reimported{0};
    std::atomic<std::uint64_t> untrappedFlushes{0};
    std::atomic<std::uint64_t> retired{0};
    std::atomic<std::uint64_t> unsafeSkipped{0};
    std::atomic<std::uint64_t> importBlocked{0};
    AgcDriver::Mutex contestedMutex;
    std::map<LazyKey, std::pair<std::uint32_t, std::uint32_t>> contestedFlushes;
    std::atomic<std::uint64_t> contestedRanges{0};
    std::atomic<std::uint64_t> contestedRefusals{0};
    std::array<PersistentTally, 12> trapRefusals;
    AgcDriver::Mutex sitesMutex;
    std::map<std::string, PersistentTally> gpuSites;
    std::atomic<std::int64_t> lastReport{0};
};

LazyCopyBacks& Lazies() {
    static LazyCopyBacks lazies;
    return lazies;
}

std::uint64_t dirtyBytes(const DirtyRanges& ranges) {
    std::uint64_t total = 0;
    for (const auto& [from, to] : ranges) total += to - from;
    return total;
}

bool rangesOverlap(const DirtyRanges& left, const DirtyRanges& right) {
    return std::any_of(left.begin(), left.end(), [&](const auto& one) { return std::any_of(right.begin(), right.end(), [&](const auto& other) { return one.first < other.second && other.first < one.second; }); });
}

void reportLazyCopyBacks(bool force = false) {
    auto& lazies = Lazies();
    const auto nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    auto last = lazies.lastReport.load(std::memory_order_relaxed);
    if (!force && (nowMs - last < 10000 || !lazies.lastReport.compare_exchange_strong(last, nowMs))) return;
    std::size_t entries = 0;
    std::uint64_t held = 0, owed = 0;
    {
        std::lock_guard lock(lazies.mutex);
        entries = lazies.entries.size();
        held = lazies.bytes;
        for (const auto& [key, entry] : lazies.entries) owed += dirtyBytes(entry.written);
    }
    const auto mib = [](const PersistentTally& tally) { return static_cast<double>(tally.bytes.load(std::memory_order_relaxed)) / 1048576.0; };
    const auto count = [](const PersistentTally& tally) { return static_cast<unsigned long long>(tally.count.load(std::memory_order_relaxed)); };
    std::string text;
    char piece[1024];
    std::snprintf(piece, sizeof(piece), "[lazy-copy-back] cumulative: deferred %llu uses %.1f MiB (merged into a held range %llu, re-armed behind an ordered flush %llu, held without a compare snapshot %llu), refused: copy-back in flight %llu, trap %llu %.1f MiB, overlapping range %llu %.1f MiB; flushed:", count(lazies.deferred), mib(lazies.deferred), count(lazies.merged), count(lazies.rearmed), count(lazies.blind), count(lazies.refusedInFlight), count(lazies.refusedTrap), mib(lazies.refusedTrap), count(lazies.refusedOverlap), mib(lazies.refusedOverlap));
    text += piece;
    for (std::size_t index = 0; index < LazyReasonNames.size(); ++index) {
        if (lazies.flushed[index].count.load(std::memory_order_relaxed) == 0) continue;
        std::snprintf(piece, sizeof(piece), " %s %llu %.1f MiB,", LazyReasonNames[index], count(lazies.flushed[index]), mib(lazies.flushed[index]));
        text += piece;
    }
    std::snprintf(piece, sizeof(piece), " traps released %llu; held now %zu ranges %.1f MiB, %.1f MiB owed; GPU-mutex reads opened without a copy-back: %llu owed, %llu in flight; flushed into a retiring import %llu, import made again under a lifted trap %llu (trap not restored %llu); GPU-use flushes skipped by APS5_UNSAFE_LAZY_CPU_ONLY %llu", count(lazies.released), entries, static_cast<double>(held) / 1048576.0, static_cast<double>(owed) / 1048576.0, static_cast<unsigned long long>(lazies.bypassedOwed.load(std::memory_order_relaxed)), static_cast<unsigned long long>(lazies.bypassedFlushing.load(std::memory_order_relaxed)), static_cast<unsigned long long>(lazies.retired.load(std::memory_order_relaxed)), static_cast<unsigned long long>(lazies.reimported.load(std::memory_order_relaxed)), static_cast<unsigned long long>(lazies.untrappedFlushes.load(std::memory_order_relaxed)), static_cast<unsigned long long>(lazies.unsafeSkipped.load(std::memory_order_relaxed)));
    text += piece;
    AgcDriver::ProfilePrint_nid_no_patch("%s\n", text.c_str());
    static constexpr std::array<const char*, 12> refusalNames{"trappable on recheck", "empty", "no resolver", "outside the arena", "shared view the write watch protects", "host write in progress", "page shared with another trap", "query failed", "uncommitted", "mapped view not read-write", "private memory not read-write", "unknown"};
    std::string detail = "[lazy-copy-back] imports made over held pages " + std::to_string(lazies.importBlocked.load(std::memory_order_relaxed)) + "; contested ranges demoted (APS5_PERSISTENT_EXCLUDE_CONTESTED) " + std::to_string(lazies.contestedRanges.load(std::memory_order_relaxed)) + ", uses refused persistence " + std::to_string(lazies.contestedRefusals.load(std::memory_order_relaxed)) + "; trap refusals by reason (cumulative):";
    for (std::size_t index = 0; index < refusalNames.size(); ++index) {
        if (lazies.trapRefusals[index].count.load(std::memory_order_relaxed) == 0) continue;
        std::snprintf(piece, sizeof(piece), " %s %llu %.1f MiB,", refusalNames[index], count(lazies.trapRefusals[index]), mib(lazies.trapRefusals[index]));
        detail += piece;
    }
    detail += " flushes for GPU uses by site (cumulative):";
    {
        std::lock_guard lock(lazies.sitesMutex);
        for (const auto& [site, tally] : lazies.gpuSites) {
            std::snprintf(piece, sizeof(piece), " %s %llu %.1f MiB,", site.c_str(), count(tally), mib(tally));
            detail += piece;
        }
    }
    AgcDriver::ProfilePrint_nid_no_patch("%s\n", detail.c_str());
}

bool persistentExcludeContested() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_PERSISTENT_EXCLUDE_CONTESTED");
        const bool on = value != nullptr && value[0] != '\0' && value[0] != '0';
        if (on) std::fprintf(stderr, "[persistent-vram] APS5_PERSISTENT_EXCLUDE_CONTESTED=1: a persistent range whose held results were copied back for address-based builds' uses on at least half of its first APS5_PERSISTENT_CONTESTED_USES (default 8) or more held uses stops being persistent and is staged or bound as without APS5_PERSISTENT_VRAM_BUFFERS\n");
        return on;
    }();
    return enabled;
}

std::uint32_t contestedUses() {
    static const auto uses = [] {
        const char* value = std::getenv("APS5_PERSISTENT_CONTESTED_USES");
        const auto parsed = value != nullptr && value[0] != '\0' ? std::strtoul(value, nullptr, 10) : 8ul;
        return static_cast<std::uint32_t>(std::max(1ul, parsed));
    }();
    return uses;
}

void noteContestedUse(const LazyKey& key) {
    if (!persistentExcludeContested()) return;
    auto& lazies = Lazies();
    std::lock_guard lock(lazies.contestedMutex);
    ++lazies.contestedFlushes[key].second;
}

void noteContestedFlushes(const std::vector<LazyFlush>& taken) {
    if (!persistentExcludeContested() || taken.empty()) return;
    auto& lazies = Lazies();
    std::lock_guard lock(lazies.contestedMutex);
    for (const auto& flush : taken) {
        auto& [flushes, uses] = lazies.contestedFlushes[flush.key];
        const bool before = uses >= contestedUses() && 2u * flushes >= uses;
        ++flushes;
        if (!before && uses >= contestedUses() && 2u * flushes >= uses) lazies.contestedRanges.fetch_add(1, std::memory_order_relaxed);
    }
}

bool persistentContested(std::uint64_t begin, std::uint64_t end) {
    if (!persistentExcludeContested()) return false;
    auto& lazies = Lazies();
    std::lock_guard lock(lazies.contestedMutex);
    const auto found = lazies.contestedFlushes.find({begin, end});
    if (found == lazies.contestedFlushes.end()) return false;
    const auto [flushes, uses] = found->second;
    if (uses < contestedUses() || 2u * flushes < uses) return false;
    lazies.contestedRefusals.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void noteLazyImportBlocked() {
    Lazies().importBlocked.fetch_add(1, std::memory_order_relaxed);
}

bool lazyHeldOver(std::uint64_t begin, std::uint64_t end) {
    auto& lazies = Lazies();
    if (lazies.live.load(std::memory_order_acquire) == 0 || end <= begin) return false;
    std::lock_guard lock(lazies.mutex);
    const auto from = begin > lazies.longest ? begin - lazies.longest : 0;
    for (auto entry = lazies.entries.lower_bound({from, 0}); entry != lazies.entries.end() && entry->first.first < end; ++entry) {
        if (entry->first.second > begin) return true;
    }
    return false;
}

bool lazyHeldWith(std::uint64_t begin, std::uint64_t end, const Buffer* shadow) {
    auto& lazies = Lazies();
    if (lazies.live.load(std::memory_order_acquire) == 0) return false;
    std::lock_guard lock(lazies.mutex);
    const auto entry = lazies.entries.find({begin, end});
    return entry != lazies.entries.end() && !entry->second.flushing && entry->second.shadow.get() == shadow;
}

bool lazyExempted(const LazyKey& key) {
    return std::find(lazyExempt.begin(), lazyExempt.end(), key) != lazyExempt.end();
}

template <typename TSelect>
std::vector<LazyFlush> takeLazy(std::uint64_t begin, std::uint64_t end, LazyReason reason, TSelect select, std::vector<std::pair<LazyKey, std::uint64_t>>* inFlight = nullptr) {
    auto& lazies = Lazies();
    std::vector<LazyFlush> taken;
    if (lazies.live.load(std::memory_order_acquire) == 0 || end <= begin) return taken;
    std::lock_guard lock(lazies.mutex);
    const auto from = begin > lazies.longest ? begin - lazies.longest : 0;
    for (auto entry = lazies.entries.lower_bound({from, 0}); entry != lazies.entries.end() && entry->first.first < end; ++entry) {
        if (entry->first.second <= begin || !select(entry->first, entry->second)) continue;
        if (entry->second.flushing) {
            if (inFlight != nullptr) inFlight->emplace_back(entry->first, entry->second.generation);
            continue;
        }
        entry->second.flushing = true;
        lazies.flushed[static_cast<std::size_t>(reason)].Add(dirtyBytes(entry->second.written));
        taken.push_back({entry->first, entry->second.generation, entry->second.context, entry->second.shadow, entry->second.snapshot, entry->second.written, entry->second.import, entry->second.trapBegin, entry->second.trapEnd});
        if (inFlight != nullptr) inFlight->emplace_back(entry->first, entry->second.generation);
    }
    return taken;
}

void completeLazy(const LazyKey& key, std::uint64_t generation) {
    auto& lazies = Lazies();
    bool release = false;
    std::uint64_t trapBegin = 0, trapEnd = 0;
    {
        std::lock_guard lock(lazies.mutex);
        const auto entry = lazies.entries.find(key);
        if (entry != lazies.entries.end() && entry->second.generation == generation && entry->second.flushing) {
            trapBegin = entry->second.trapBegin;
            trapEnd = entry->second.trapEnd;
            lazies.bytes -= key.second - key.first;
            lazies.entries.erase(entry);
            lazies.live.store(lazies.entries.size(), std::memory_order_release);
            release = true;
        }
    }
    if (!release || trapEnd <= trapBegin) return;
    GuestWriteWatch::GuestWriteWatchReleaseReads_nid_postfix(static_cast<std::uintptr_t>(trapBegin), static_cast<std::size_t>(trapEnd - trapBegin));
    lazies.released.Add(key.second - key.first);
}

void forgiveOwnGpuDirty(const LazyKey& key, const Buffer* shadow, const DirtyRanges& written) {
    auto& shadows = Residents();
    std::lock_guard lock(shadows.mutex);
    const auto entry = shadows.entries.find(key);
    if (entry == shadows.entries.end() || entry->second.buffer.get() != shadow) return;
    DirtyRanges kept;
    for (auto [first, last] : entry->second.gpuDirty) {
        for (const auto& [from, to] : written) {
            if (to <= first || from >= last) continue;
            if (from > first) kept.emplace_back(first, from);
            first = std::max(first, to);
            if (first >= last) break;
        }
        if (first < last) kept.emplace_back(first, last);
    }
    entry->second.gpuDirty = std::move(kept);
}

LazyImport lazyImportOf(const HostImport& import) {
    const auto start = HostImportBufferStart(import);
    return {import.serial, import.buffer, start.guest, start.device};
}

LazyImport currentLazyImport(const LazyFlush& flush) {
    const auto& context = *flush.context;
    const auto bytes = static_cast<std::size_t>(flush.key.second - flush.key.first);
    if (flush.import.serial != 0 && HostImportSerial(context, flush.key.first, bytes, false) == flush.import.serial) return flush.import;
    const auto lookUp = [&]() -> const HostImport* {
        if (const auto* import = HostImportFor(context, flush.key.first, bytes)) return import;
        return HostImportJoinedFor(context, flush.key.first, bytes);
    };
    if (const auto* import = lookUp()) return lazyImportOf(*import);
    Lazies().reimported.fetch_add(1, std::memory_order_relaxed);
    GuestWriteWatch::GuestWriteWatchReleaseReads_nid_postfix(static_cast<std::uintptr_t>(flush.trapBegin), static_cast<std::size_t>(flush.trapEnd - flush.trapBegin));
    const auto* import = lookUp();
    if (!GuestWriteWatch::GuestWriteWatchTrapReads_nid_postfix(static_cast<std::uintptr_t>(flush.trapBegin), static_cast<std::size_t>(flush.trapEnd - flush.trapBegin))) Lazies().untrappedFlushes.fetch_add(1, std::memory_order_relaxed);
    if (import != nullptr) return lazyImportOf(*import);
    char text[256];
    std::snprintf(text, sizeof(text), "AGC graphics: the lazy copy-back of 0x%llx+0x%llx found no host import of its guest memory, with its read trap lifted", static_cast<unsigned long long>(flush.key.first), static_cast<unsigned long long>(bytes));
    throw std::runtime_error(text);
}

void recordLazyFlushes(Recorder& recorder, VkCommandBuffer commands, const std::vector<LazyFlush>& taken, bool timed, const HostImport* retiring = nullptr) {
    if (taken.empty()) return;
    const auto timing = timed ? recorder.BeginGpuTiming(StagingCopyBackKey) : Recorder::NoTiming;
    RecordMemoryBarrier(*taken.front().context, commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    Recorder::CountBarriers(Recorder::CommandClass::StagingOut);
    std::uint64_t copiedBytes = 0;
    DirtyRanges notes;
    for (const auto& flush : taken) {
        const auto& context = *flush.context;
        const auto import = retiring != nullptr && retiring->serial == flush.import.serial ? lazyImportOf(*retiring) : currentLazyImport(flush);
        for (const auto& [from, to] : flush.written) {
            recordStagedCopyBack(context, recorder, commands, StagedCopyBack{flush.shadow, flush.snapshot, import.buffer, import.base, import.address, flush.key.first, flush.key.second}, from, to, false, flush.snapshot == nullptr);
            copiedBytes += to - from;
            notes.emplace_back(from, to);
        }
        recorder.Keep(flush.shadow);
        if (flush.snapshot != nullptr) recorder.Keep(flush.snapshot);
    }
    constexpr VkAccessFlags copiedAccess = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_HOST_READ_BIT;
    RecordMemoryBarrier(*taken.front().context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, copiedAccess);
    Recorder::CountBarriers(Recorder::CommandClass::StagingOut);
    recorder.MarkCovered(copiedAccess);
    if (timed) recorder.EndGpuTiming(timing, copiedBytes);
    mergeDirtyRanges(notes);
    recorder.NotePendingWrites(notes);
    for (const auto& flush : taken) forgiveOwnGpuDirty(flush.key, flush.shadow.get(), flush.written);
    for (const auto& flush : taken) {
        recorder.OnComplete([key = flush.key, generation = flush.generation] { completeLazy(key, generation); });
    }
    reportLazyCopyBacks();
}

bool unsafeLazyCpuOnly() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_UNSAFE_LAZY_CPU_ONLY");
        const bool on = persistentVramLazyEnabled() && value != nullptr && value[0] != '\0' && value[0] != '0';
        if (on) std::fprintf(stderr, "[unsafe-lazy-cpu-only] APS5_UNSAFE_LAZY_CPU_ONLY is set: held persistent VRAM results are copied back only for CPU accesses (driver reads through the flush hook, read-trap faults, host reads and writes), never for GPU uses of the memory through its import; results are wrong by design (diagnostic only)\n");
        return on;
    }();
    return enabled;
}

void flushLazyWaiting(std::uint64_t begin, std::uint64_t end, LazyReason reason, bool exempting) {
    auto& lazies = Lazies();
    if (lazies.live.load(std::memory_order_acquire) == 0 || end <= begin) return;
    if (reason == LazyReason::Gpu && unsafeLazyCpuOnly()) {
        lazies.unsafeSkipped.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    constexpr std::uint64_t TrapPage = 4096;
    if (reason == LazyReason::Cpu) {
        begin &= ~(TrapPage - 1u);
        end = end > std::numeric_limits<std::uint64_t>::max() - (TrapPage - 1u) ? end : (end + TrapPage - 1u) & ~(TrapPage - 1u);
    }
    const auto select = [&](const LazyKey& key, const LazyCopyBack&) { return !exempting || !lazyExempted(key); };
    {
        bool any = false;
        std::lock_guard lock(lazies.mutex);
        const auto from = begin > lazies.longest ? begin - lazies.longest : 0;
        for (auto entry = lazies.entries.lower_bound({from, 0}); entry != lazies.entries.end() && entry->first.first < end && !any; ++entry) any = entry->first.second > begin && select(entry->first, entry->second);
        if (!any) return;
    }
    GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Hook);
    std::lock_guard gpu(GuestMemory::GpuMutex());
    auto* recorder = Recorder::Active();
    if (recorder == nullptr) throw std::logic_error("AGC graphics: a lazy copy-back is owed with no active recorder");
    std::vector<std::pair<LazyKey, std::uint64_t>> awaited;
    const auto taken = takeLazy(begin, end, reason, select, &awaited);
    if (awaited.empty()) return;
    if (!taken.empty()) {
        if (reason == LazyReason::Gpu) {
            std::uint64_t flushedBytes = 0;
            for (const auto& flush : taken) flushedBytes += dirtyBytes(flush.written);
            {
                std::lock_guard lock(lazies.sitesMutex);
                lazies.gpuSites[lazySite != nullptr ? lazySite : "unattributed"].Add(flushedBytes);
            }
            if (lazySite != nullptr && (std::strcmp(lazySite, "address-space base region") == 0 || std::strcmp(lazySite, "in-place heap of an address-based build") == 0)) noteContestedFlushes(taken);
        }
        recorder->OpenBatch();
        recordLazyFlushes(*recorder, recorder->Commands(), taken, true);
    }
    auto first = begin;
    auto last = end;
    for (const auto& [key, generation] : awaited) {
        first = std::min(first, key.first);
        last = std::max(last, key.second);
    }
    if (Recorder::InCompletion()) recorder->Sync();
    else recorder->SyncThrough(first, static_cast<std::size_t>(last - first), true);
    for (const auto& [key, generation] : awaited) completeLazy(key, generation);
}

void observeLazyBypass(std::uintptr_t page, std::uintptr_t code) {
    auto& lazies = Lazies();
    if (lazies.live.load(std::memory_order_acquire) == 0) return;
    bool owed = false;
    bool flushing = false;
    {
        std::lock_guard lock(lazies.mutex);
        const auto from = page > lazies.longest ? page - lazies.longest : 0;
        for (auto entry = lazies.entries.lower_bound({from, 0}); entry != lazies.entries.end() && entry->first.first < page + 4096u; ++entry) {
            if (entry->first.second <= page) continue;
            owed = true;
            flushing = entry->second.flushing;
        }
    }
    if (!owed) return;
    const auto seen = (flushing ? lazies.bypassedFlushing : lazies.bypassedOwed).fetch_add(1, std::memory_order_relaxed);
    if (seen >= 8) return;
    std::string frames;
#ifdef _WIN32
    if (const auto top = GuestWriteWatch::GuestWriteWatchFaultStack_nid_postfix(); top != 0) {
        const auto* slots = reinterpret_cast<const std::uintptr_t*>(top);
        int found = 0;
        for (int index = 0; index < 512 && found < 16; ++index) {
            MEMORY_BASIC_INFORMATION memory{};
            const auto value = slots[index];
            if (value < 0x10000 || VirtualQuery(reinterpret_cast<const void*>(value), &memory, sizeof(memory)) != sizeof(memory) || memory.Type != MEM_IMAGE || (memory.Protect & (PAGE_EXECUTE_READ | PAGE_EXECUTE | PAGE_EXECUTE_READWRITE)) == 0) continue;
            char frame[64];
            std::snprintf(frame, sizeof(frame), " 0x%llx(+0x%llx)", static_cast<unsigned long long>(value), GuestMemory::CodeOffset(reinterpret_cast<const void*>(value)));
            frames += frame;
            ++found;
        }
    }
#endif
    std::fprintf(stderr, "[lazy-copy-back] a thread holding the GPU mutex read the read-trapped page 0x%llx of a held range %s; it was opened without a copy-back (code 0x%llx, module offset +0x%llx); stack:%s\n", static_cast<unsigned long long>(page), flushing ? "whose copy-back is recorded but maybe not complete" : "with GPU results not copied back", static_cast<unsigned long long>(code), GuestMemory::CodeOffset(reinterpret_cast<const void*>(code)), frames.c_str());
}

bool lazyInnerTraps() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_LAZY_INNER_TRAPS");
        const bool on = value != nullptr && value[0] != '\0' && value[0] != '0';
        if (on) std::fprintf(stderr, "[persistent-vram] APS5_LAZY_INNER_TRAPS=1: a held range traps only the 4 KiB pages wholly inside it; its written bytes in the partial pages at either end are copied back at once\n");
        return on;
    }();
    return enabled;
}

bool deferLazyCopyBack(const Context& context, std::uint64_t begin, std::uint64_t end, const std::shared_ptr<Buffer>& shadow, const std::shared_ptr<Buffer>& snapshot, const DirtyRanges& written, LazyImport import, std::uint64_t trapBegin, std::uint64_t trapEnd) {
    if (written.empty() || shadow == nullptr || import.buffer == VK_NULL_HANDLE || trapEnd <= trapBegin || !ReadTrapsReady()) return false;
    static const bool observed = [] {
        GuestWriteWatch::GuestWriteWatchSetReadTrapBypassObserver_nid_postfix(&observeLazyBypass);
        return true;
    }();
    static_cast<void>(observed);
    import.serial = HostImportSerial(context, begin, static_cast<std::size_t>(end - begin), false);
    if (import.serial == 0) return false;
    auto& lazies = Lazies();
    const LazyKey key{begin, end};
    const auto owed = dirtyBytes(written);
    noteContestedUse(key);
    {
        std::lock_guard lock(lazies.mutex);
        if (const auto found = lazies.entries.find(key); found != lazies.entries.end()) {
            auto& entry = found->second;
            if (!entry.flushing) {
                entry.import = import;
                entry.shadow = shadow;
                entry.written.insert(entry.written.end(), written.begin(), written.end());
                mergeDirtyRanges(entry.written);
                lazies.merged.Add(owed);
                lazies.deferred.Add(owed);
                return true;
            }
            if (entry.trapBegin == trapBegin && entry.trapEnd == trapEnd && GuestWriteWatch::GuestWriteWatchTrapReads_nid_postfix(static_cast<std::uintptr_t>(trapBegin), static_cast<std::size_t>(trapEnd - trapBegin))) {
                entry = LazyCopyBack{entry.context, shadow, snapshot, written, ++lazies.generations, false, import, trapBegin, trapEnd};
                if (snapshot == nullptr) lazies.blind.Add(owed);
                lazies.rearmed.Add(owed);
                lazies.deferred.Add(owed);
                return true;
            }
            lazies.refusedInFlight.Add(owed);
            return false;
        }
        const auto from = begin > lazies.longest ? begin - lazies.longest : 0;
        for (auto entry = lazies.entries.lower_bound({from, 0}); entry != lazies.entries.end() && entry->first.first < end; ++entry) {
            if (entry->first.second <= begin) continue;
            lazies.refusedOverlap.Add(owed);
            return false;
        }
    }
    std::uint64_t generation = 0;
    {
        std::lock_guard lock(lazies.mutex);
        generation = ++lazies.generations;
        lazies.entries[key] = LazyCopyBack{std::make_shared<const Context>(context), shadow, snapshot, written, generation, false, import, trapBegin, trapEnd};
        lazies.longest = std::max(lazies.longest, end - begin);
        lazies.bytes += end - begin;
        lazies.live.store(lazies.entries.size(), std::memory_order_release);
    }
    if (GuestWriteWatch::GuestWriteWatchTrapReads_nid_postfix(static_cast<std::uintptr_t>(trapBegin), static_cast<std::size_t>(trapEnd - trapBegin))) {
        if (snapshot == nullptr) lazies.blind.Add(owed);
        lazies.deferred.Add(owed);
        return true;
    }
    {
        std::lock_guard lock(lazies.mutex);
        if (const auto found = lazies.entries.find(key); found != lazies.entries.end() && found->second.generation == generation && !found->second.flushing) {
            lazies.bytes -= end - begin;
            lazies.entries.erase(found);
            lazies.live.store(lazies.entries.size(), std::memory_order_release);
            lazies.refusedTrap.Add(owed);
            const auto refusal = GuestWriteWatch::GuestWriteWatchTrapRefusal_nid_postfix(static_cast<std::uintptr_t>(trapBegin), static_cast<std::size_t>(trapEnd - trapBegin));
            lazies.trapRefusals[static_cast<std::size_t>(std::clamp(refusal, 0, static_cast<int>(lazies.trapRefusals.size()) - 1))].Add(owed);
            return false;
        }
    }
    lazies.deferred.Add(owed);
    return true;
}

void flushLazyIntoRetiring(VkDevice device, const HostImport& import) {
    if (import.serial == 0 || Lazies().live.load(std::memory_order_acquire) == 0 || !GuestMemory::GpuMutex().HeldByThisThread()) return;
    auto* recorder = Recorder::Active();
    if (recorder == nullptr || recorder->Device() != device) return;
    const auto taken = takeLazy(import.base, import.base + import.bytes, LazyReason::Gpu, [&](const LazyKey&, const LazyCopyBack& entry) { return entry.import.serial == import.serial; });
    if (taken.empty()) return;
    Lazies().retired.fetch_add(taken.size(), std::memory_order_relaxed);
    recordLazyFlushes(*recorder, recorder->Commands(), taken, true, &import);
}

void dropLazyCopyBacks(VkDevice device) {
    reportLazyCopyBacks(true);
    auto& lazies = Lazies();
    std::vector<LazyKey> dropped;
    std::uint64_t owed = 0;
    {
        std::lock_guard lock(lazies.mutex);
        for (auto entry = lazies.entries.begin(); entry != lazies.entries.end();) {
            if (entry->second.context->device != device) {
                ++entry;
                continue;
            }
            owed += dirtyBytes(entry->second.written);
            lazies.bytes -= entry->first.second - entry->first.first;
            dropped.emplace_back(entry->second.trapBegin, entry->second.trapEnd);
            entry = lazies.entries.erase(entry);
        }
        lazies.live.store(lazies.entries.size(), std::memory_order_release);
    }
    if (dropped.empty()) return;
    for (const auto& [begin, end] : dropped) GuestWriteWatch::GuestWriteWatchReleaseReads_nid_postfix(static_cast<std::uintptr_t>(begin), static_cast<std::size_t>(end - begin));
    lazies.flushed[static_cast<std::size_t>(LazyReason::Teardown)].Add(owed);
    std::fprintf(stderr, "[lazy-copy-back] device teardown dropped %zu held ranges with %.1f MiB of GPU results that never reached guest memory\n", dropped.size(), static_cast<double>(owed) / 1048576.0);
}

void flushLazyOverBudget(Recorder& recorder, VkCommandBuffer commands) {
    reportLazyCopyBacks();
    auto& lazies = Lazies();
    std::vector<LazyFlush> taken;
    {
        std::lock_guard lock(lazies.mutex);
        std::uint64_t held = 0;
        for (const auto& [key, entry] : lazies.entries) {
            if (!entry.flushing) held += key.second - key.first;
        }
        while (held > persistentVramLazyBudget()) {
            auto oldest = lazies.entries.end();
            for (auto entry = lazies.entries.begin(); entry != lazies.entries.end(); ++entry) {
                if (!entry->second.flushing && (oldest == lazies.entries.end() || entry->second.generation < oldest->second.generation)) oldest = entry;
            }
            if (oldest == lazies.entries.end()) break;
            oldest->second.flushing = true;
            held -= oldest->first.second - oldest->first.first;
            lazies.flushed[static_cast<std::size_t>(LazyReason::Budget)].Add(dirtyBytes(oldest->second.written));
            taken.push_back({oldest->first, oldest->second.generation, oldest->second.context, oldest->second.shadow, oldest->second.snapshot, oldest->second.written, oldest->second.import, oldest->second.trapBegin, oldest->second.trapEnd});
        }
    }
    if (taken.empty()) return;
    recordLazyFlushes(recorder, commands != VK_NULL_HANDLE ? commands : recorder.Commands(), taken, commands == VK_NULL_HANDLE);
}

struct PassShadow {
    VkDevice device = VK_NULL_HANDLE;
    std::uint64_t recorderId = 0;
    std::uint64_t begin = 0;
    std::uint64_t end = 0;
    std::shared_ptr<Buffer> buffer;
    std::shared_ptr<Buffer> snapshot;
    VkBuffer copySource = VK_NULL_HANDLE;
    std::uint64_t copySourceBase = 0;
    VkDeviceAddress copySourceAddress = 0;
    std::uint64_t importSerial = 0;
    std::uint64_t note = 0;
    std::uint64_t generation = 0;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> owed;
    std::weak_ptr<void> owedToken;
};

struct SharedShadow {
    std::weak_ptr<Buffer> buffer;
    VkDevice device = VK_NULL_HANDLE;
    VkBufferUsageFlags usage = 0;
};

struct PassShadows {
    static constexpr std::size_t MaxEntries = 256;
    static constexpr std::uint64_t MaxBytes = std::uint64_t{256} << 20u;
    AgcDriver::Mutex mutex;
    std::map<std::pair<std::uint64_t, std::uint64_t>, std::shared_ptr<PassShadow>> entries;
    std::map<std::pair<std::uint64_t, std::uint64_t>, SharedShadow> shared;
};

PassShadows& Passes() {
    static PassShadows shadows;
    return shadows;
}

std::atomic<std::uint64_t> passShadowsJoined{0};
std::atomic<std::uint64_t> passShadowsDeferred{0};
std::atomic<std::uint64_t> passShadowsLanded{0};
std::atomic<std::uint64_t> passShadowsShared{0};

void clearPassShadows(VkDevice device) {
    auto& shadows = Passes();
    std::lock_guard lock(shadows.mutex);
    std::erase_if(shadows.entries, [&](const auto& entry) { return entry.second->device == device; });
    std::erase_if(shadows.shared, [&](const auto& entry) { return entry.second.device == device; });
}

std::shared_ptr<Buffer> sharedStagingBuffer(const Context& context, std::uint64_t begin, std::uint64_t end, VkBufferUsageFlags usage) {
    auto& shadows = Passes();
    const std::pair key{begin, end};
    const auto live = [&]() -> std::shared_ptr<Buffer> {
        const auto found = shadows.shared.find(key);
        if (found == shadows.shared.end() || found->second.device != context.device || found->second.usage != usage) return nullptr;
        return found->second.buffer.lock();
    };
    {
        std::lock_guard lock(shadows.mutex);
        if (auto buffer = live()) {
            passShadowsShared.fetch_add(1, std::memory_order_relaxed);
            return buffer;
        }
    }
    auto made = stagingBuffer(context, static_cast<std::size_t>(end - begin), usage);
    if (made == nullptr) return nullptr;
    std::lock_guard lock(shadows.mutex);
    if (auto buffer = live()) {
        passShadowsShared.fetch_add(1, std::memory_order_relaxed);
        return buffer;
    }
    std::erase_if(shadows.shared, [](const auto& entry) { return entry.second.buffer.expired(); });
    shadows.shared[key] = SharedShadow{made, context.device, usage};
    return made;
}

void forgetPassShadow(std::uint64_t begin, std::uint64_t end) {
    auto& shadows = Passes();
    std::lock_guard lock(shadows.mutex);
    shadows.entries.erase(std::pair{begin, end});
}

void rememberPassShadow(const std::shared_ptr<PassShadow>& shadow) {
    auto& shadows = Passes();
    std::lock_guard lock(shadows.mutex);
    shadows.entries[{shadow->begin, shadow->end}] = shadow;
    std::uint64_t bytes = 0;
    for (const auto& [range, entry] : shadows.entries) bytes += 2u * (range.second - range.first);
    if (shadows.entries.size() <= PassShadows::MaxEntries && bytes <= PassShadows::MaxBytes) return;
    shadows.entries.clear();
    shadows.entries[{shadow->begin, shadow->end}] = shadow;
}

std::shared_ptr<PassShadow> currentPassShadow(const Context& context, const Recorder& recorder, std::uint64_t begin, std::uint64_t end, const Buffer& buffer, VkBuffer copySource, std::uint64_t copySourceBase) {
    std::shared_ptr<PassShadow> shadow;
    {
        auto& shadows = Passes();
        std::lock_guard lock(shadows.mutex);
        const auto found = shadows.entries.find({begin, end});
        if (found == shadows.entries.end()) return nullptr;
        shadow = found->second;
    }
    const auto bytes = static_cast<std::size_t>(end - begin);
    if (shadow->device != context.device || shadow->recorderId != recorder.Id() || shadow->buffer == nullptr || shadow->snapshot == nullptr || shadow->buffer->Handle() != buffer.Handle()) return nullptr;
    if (shadow->copySource != copySource || shadow->copySourceBase != copySourceBase) return nullptr;
    if (!shadow->owed.empty() && shadow->owedToken.expired()) return nullptr;
    if (shadow->note == 0 || recorder.NewestWriteNote(begin, bytes) != shadow->note) return nullptr;
    if (shadow->importSerial == 0 || HostImportSerial(context, begin, bytes, false) != shadow->importSerial) return nullptr;
    static_cast<void>(GuestMemory::CollectWrites(begin, bytes));
    if (!GuestMemory::UnchangedSince(begin, bytes, shadow->generation)) return nullptr;
    return shadow;
}

void reportPassStaging() {
    static std::atomic<std::int64_t> reported{0};
    const auto nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    auto last = reported.load();
    if (nowMs - last < 10000 || !reported.compare_exchange_strong(last, nowMs)) return;
    AgcDriver::ProfilePrint_nid_no_patch("[buffers] pass staging: %llu uses joined a resident shadow, %llu armed one, %llu copy-backs landed at a pass end, %llu builds bound a shared shadow\n", static_cast<unsigned long long>(passShadowsJoined.load()), static_cast<unsigned long long>(passShadowsDeferred.load()), static_cast<unsigned long long>(passShadowsLanded.load()), static_cast<unsigned long long>(passShadowsShared.load()));
}

void recordPassShadowCopyBack(const Context& context, PassShadow& shadow, Recorder& recorder) {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    auto owed = std::move(shadow.owed);
    shadow.owed.clear();
    shadow.owedToken.reset();
    if (owed.empty()) return;
    VkAccessFlags covered = 0;
    const auto commands = recorder.Commands(&covered);
    const auto timing = recorder.BeginGpuTiming(StagingCopyBackKey);
    constexpr BarrierMask leading{VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT};
    if (!Recorder::ElideCovered(Recorder::CommandClass::StagingOut, leading, covered)) {
        RecordMemoryBarrier(context, commands, leading.srcStage, leading.dstStage, leading.srcAccess, leading.dstAccess);
        Recorder::CountBarriers(Recorder::CommandClass::StagingOut);
    }
    std::uint64_t copiedBytes = 0;
    for (const auto& [from, to] : owed) {
        recordStagedCopyBack(context, recorder, commands, StagedCopyBack{shadow.buffer, shadow.snapshot, shadow.copySource, shadow.copySourceBase, shadow.copySourceAddress, shadow.begin, shadow.end}, from, to);
        copiedBytes += to - from;
        if (profile) {
            Copies().gpuCopyBacks.fetch_add(1, std::memory_order_relaxed);
            Copies().gpuCopyBackBytes.fetch_add(to - from, std::memory_order_relaxed);
            Copies().stagedOutBytes.fetch_add(to - from, std::memory_order_relaxed);
        }
    }
    RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    Recorder::CountBarriers(Recorder::CommandClass::StagingOut);
    for (const auto& [from, to] : owed) CopyBuffer(context, commands, shadow.buffer->Handle(), from - shadow.begin, shadow.snapshot->Handle(), from - shadow.begin, to - from);
    recorder.Keep(shadow.snapshot);
    if (Recorder::BarrierValidate()) recorder.NoteAccess(Recorder::CommandClass::StagingOut, Recorder::Access{{}, owed, {}, VK_PIPELINE_STAGE_TRANSFER_BIT});
    constexpr VkAccessFlags copiedAccess = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_HOST_READ_BIT;
    RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, copiedAccess);
    Recorder::CountBarriers(Recorder::CommandClass::StagingOut);
    recorder.MarkCovered(copiedAccess);
    recorder.EndGpuTiming(timing, copiedBytes);
    passShadowsLanded.fetch_add(1, std::memory_order_relaxed);
    if (profile) reportPassStaging();
}

void owePassShadow(Recorder& recorder, const Context& context, const std::shared_ptr<PassShadow>& shadow) {
    if (!shadow->owedToken.expired()) return;
    if (!recorder.RenderPassOpen()) {
        recordPassShadowCopyBack(context, *shadow, recorder);
        return;
    }
    const auto token = std::make_shared<int>(0);
    shadow->owedToken = token;
    recorder.AfterRenderPass([context, shadow, token](Recorder& after) {
        static_cast<void>(token);
        recordPassShadowCopyBack(context, *shadow, after);
    });
}

void addOwedRange(std::vector<std::pair<std::uint64_t, std::uint64_t>>& ranges, std::uint64_t begin, std::uint64_t end) {
    ranges.emplace_back(begin, end);
    std::sort(ranges.begin(), ranges.end());
    std::size_t out = 0;
    for (std::size_t index = 0; index < ranges.size(); ++index) {
        const auto range = ranges[index];
        if (out != 0 && range.first <= ranges[out - 1].second) ranges[out - 1].second = std::max(ranges[out - 1].second, range.second);
        else ranges[out++] = range;
    }
    ranges.resize(out);
}

}

std::uint64_t GuestBufferMemory::CarriedShadowCopies() {
    return carriedShadowCopies.load(std::memory_order_relaxed);
}

std::uint64_t GuestBufferMemory::CarriedShadowReadDrops() {
    return carriedShadowReadDrops.load(std::memory_order_relaxed);
}

GuestBufferMemory::PassStagingCounts GuestBufferMemory::PassStagingTotals() {
    return {passShadowsJoined.load(std::memory_order_relaxed), passShadowsDeferred.load(std::memory_order_relaxed), passShadowsLanded.load(std::memory_order_relaxed), passShadowsShared.load(std::memory_order_relaxed)};
}

std::shared_ptr<Buffer> GuestBufferMemory::regionShadow(Region& region, bool addressable) const {
    const auto usage = gpuCopyUsage(context, addressable);
    if (region.persistentVram && (!addressable || region.overlay)) {
        region.sharedShadow = false;
        const auto persistentUsage = persistentVramAddressedEnabled() && context.bufferDeviceAddress ? usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : usage;
        if (auto buffer = persistentVramBuffer(context, region.begin, region.end, persistentUsage)) return buffer;
        if (!defaultStagingWanted(region)) return nullptr;
    }
    region.sharedShadow = passStaging && !addressable && RuntimeSwitches::Set(RuntimeSwitch::PassStaging);
    if (region.sharedShadow) return sharedStagingBuffer(context, region.begin, region.end, usage);
    return stagingBuffer(context, static_cast<std::size_t>(region.end - region.begin), usage);
}

bool GuestBufferMemory::joinPassShadows(Recorder& recorder, std::span<Region* const> copies) {
    if (!passStaging || !RuntimeSwitches::Set(RuntimeSwitch::PassStaging)) return false;
    std::vector<std::shared_ptr<PassShadow>> joined;
    joined.reserve(copies.size());
    for (const auto* region : copies) {
        if (!region->deviceLocal || !region->sharedShadow || region->buffer == nullptr || region->sparse || region->mirror != nullptr || region->bufferEnd != 0) break;
        auto shadow = currentPassShadow(context, recorder, region->begin, region->end, *region->buffer, region->copySource, region->copySourceBase);
        if (shadow == nullptr) break;
        joined.push_back(std::move(shadow));
    }
    if (copies.empty() || joined.size() != copies.size()) {
        for (const auto* region : copies) forgetPassShadow(region->begin, region->end);
        return false;
    }
    for (std::size_t index = 0; index < copies.size(); ++index) {
        auto* region = copies[index];
        region->passShadow = std::move(joined[index]);
        region->copiedBack = true;
        region->shadowCopy = nullptr;
        region->snapshot.clear();
        recorder.Keep(region->buffer);
        recorder.NotePendingRead(region->begin, static_cast<std::size_t>(region->end - region->begin), Recorder::ReadKind::GpuCopy);
    }
    passShadowsJoined.fetch_add(copies.size(), std::memory_order_relaxed);
    return true;
}

void GuestBufferMemory::DeferCopyBacks(Recorder& recorder) {
    if (!uploaded || committed || !passStaging) return;
    const bool defer = RuntimeSwitches::Set(RuntimeSwitch::PassStaging) && recorder.RenderPassOpen() && changedCopyBacks(context);
    const bool addressed = addressedChangedCopyBacks(context);
    for (auto& region : regions) {
        if (!region.gpuCopy || !region.deviceLocal) continue;
        auto shadow = std::static_pointer_cast<PassShadow>(region.passShadow);
        if (shadow == nullptr) {
            if (!defer || region.copiedBack || !region.sharedShadow || region.buffer == nullptr || region.shadowCopy == nullptr || region.sparse || region.mirror != nullptr || region.bufferEnd != 0) continue;
            if (region.begin % 4u != 0 || region.copySourceBase % 4u != 0 || (addressed ? region.copySourceAddress == 0 : region.copySource == VK_NULL_HANDLE)) continue;
            shadow = std::make_shared<PassShadow>();
            shadow->device = context.device;
            shadow->recorderId = recorder.Id();
            shadow->begin = region.begin;
            shadow->end = region.end;
            shadow->buffer = region.buffer;
            shadow->snapshot = std::move(region.shadowCopy);
            shadow->copySource = region.copySource;
            shadow->copySourceBase = region.copySourceBase;
            shadow->copySourceAddress = region.copySourceAddress;
            region.shadowCopy = nullptr;
            region.releasedShadowCopy.reset();
            region.passShadow = shadow;
            region.copiedBack = true;
            rememberPassShadow(shadow);
            passShadowsDeferred.fetch_add(1, std::memory_order_relaxed);
        }
        for (const auto& [begin, end] : writes) {
            const auto from = std::max(begin, region.begin);
            const auto to = std::min(end, region.end);
            if (from < to) addOwedRange(shadow->owed, from, to);
        }
        owePassShadow(recorder, context, shadow);
    }
}

void GuestBufferMemory::NotePassShadows(const Recorder& recorder) {
    if (!passStaging) return;
    for (auto& region : regions) {
        const auto shadow = std::static_pointer_cast<PassShadow>(std::exchange(region.passShadow, nullptr));
        if (shadow == nullptr) continue;
        const auto bytes = static_cast<std::size_t>(region.end - region.begin);
        shadow->importSerial = HostImportSerial(context, region.begin, bytes, false);
        shadow->note = recorder.NewestWriteNote(region.begin, bytes);
        shadow->generation = shadow->generation == 0 ? GuestMemory::CollectWrites(region.begin, bytes) : GuestMemory::TrackerGeneration();
    }
}

GuestBufferMemory::EpochUploadCounts GuestBufferMemory::EpochUploadTotals() {
    const auto& uploads = EpochUploadCache();
    const auto read = [](const std::atomic<std::uint64_t>& count) { return count.load(std::memory_order_relaxed); };
    return {read(uploads.shared), read(uploads.sharedBytes), read(uploads.copied), read(uploads.copiedBytes), read(uploads.absent), read(uploads.epochPassed), read(uploads.stored), read(uploads.remapped), read(uploads.dropped), read(uploads.evicted), read(uploads.unpublished), read(uploads.verified), read(uploads.mismatched), read(uploads.hostDropped), read(uploads.servedFirst), read(uploads.refusedFirst), read(uploads.firstBuilds), read(uploads.firstUs)};
}

void GuestBufferMemory::NoteHostWrite(std::uintptr_t address, std::size_t bytes) {
    if (epochUploadsEnabled() && bytes != 0) dropEpochUploads(address, address + bytes, true);
}

void GuestBufferMemory::ObserveCpuAccess(std::uint64_t address, std::size_t bytes) {
    if (bytes == 0 || !persistentVramObserveEnabled()) return;
    const auto observer = ResolvingReadTrap() ? Observer::TrapFault : GuestMemory::CurrentReadSite() == GuestMemory::ReadSite::HostWrite ? Observer::HostWrite : Observer::DriverRead;
    const std::array<std::pair<std::uint64_t, std::uint64_t>, 1> range{{{address, address + bytes}}};
    observeCopyBacks(range, observer, false);
}

void GuestBufferMemory::FlushLazyCopyBacks(std::uint64_t address, std::size_t bytes, bool cpu, const char* site) {
    if (bytes == 0 || !persistentVramLazyEnabled()) return;
    const LazySiteScope scope(site != nullptr ? site : cpu ? "cpu access" : "storage flush");
    flushLazyWaiting(address, address + bytes, cpu ? LazyReason::Cpu : LazyReason::Gpu, !cpu);
}

GuestBufferMemory::ReachToken GuestBufferMemory::NarrowReachToken() {
    if (!persistentNarrowReachEnabled()) return nullptr;
    return std::make_shared<std::atomic<bool>>(false);
}

GuestBufferMemory::NarrowReachScope::NarrowReachScope(const ReachToken& token) : previous(narrowReach) {
    narrowReach = &token;
}

GuestBufferMemory::NarrowReachScope::~NarrowReachScope() {
    narrowReach = previous;
}

bool GuestBufferMemory::UnsafeNoCopyBackSkipsWait(std::uint64_t address, std::size_t bytes) {
    if (!unsafeNoCopyBackEnabled() || bytes == 0) return false;
    auto& skips = Unsafe();
    const auto end = address + bytes;
    bool inside = false;
    {
        std::lock_guard lock(skips.mutex);
        const auto from = address > skips.longest ? address - skips.longest : 0;
        for (auto range = skips.ranges.lower_bound({from, 0}); range != skips.ranges.end() && range->first.first <= address && !inside; ++range) inside = range->first.second >= end;
    }
    if (!inside) return false;
    skips.waits.fetch_add(1, std::memory_order_relaxed);
    reportUnsafeSkips();
    return true;
}

std::size_t GuestBufferMemory::LazyCopyBacksHeld() {
    return Lazies().live.load(std::memory_order_acquire);
}

GuestBufferMemory::LazyCopyBackCounts GuestBufferMemory::LazyCopyBackTotals() {
    auto& lazies = Lazies();
    const auto count = [](const PersistentTally& tally) { return tally.count.load(std::memory_order_relaxed); };
    const auto flushed = [&](LazyReason reason) { return count(lazies.flushed[static_cast<std::size_t>(reason)]); };
    return {count(lazies.deferred), count(lazies.refusedTrap) + count(lazies.refusedOverlap) + count(lazies.refusedInFlight), flushed(LazyReason::Cpu), flushed(LazyReason::Gpu), flushed(LazyReason::Refresh), flushed(LazyReason::Peer), flushed(LazyReason::Budget), count(lazies.released), lazies.bypassedOwed.load(std::memory_order_relaxed) + lazies.bypassedFlushing.load(std::memory_order_relaxed)};
}

void GuestBufferMemory::ObserveGpuReads(std::span<const std::pair<std::uint64_t, std::uint64_t>> ranges, std::uint8_t kind) {
    if (ranges.empty() || !persistentVramObserveEnabled()) return;
    constexpr std::array<Observer, 8> observers{Observer::GpuDispatchElement, Observer::GpuPeerCopy, Observer::GpuAddressBased, Observer::GpuIndirect, Observer::GpuStorageUpload, Observer::GpuCopySource, Observer::GpuDrawInput, Observer::GpuAddressBasedReadOnly};
    if (kind >= observers.size()) throw std::invalid_argument("unknown GPU read kind for the copy-back observer");
    observeCopyBacks(ranges, observers[kind], observers[kind] == Observer::GpuPeerCopy);
}

void GuestBufferMemory::NoteGpuStore(std::uint64_t begin, std::uint64_t end, bool reach) {
    if (epochUploadsEnabled()) dropEpochUploads(begin, end);
    if (!reach && pageCoherenceEnabled()) markCoherentGpuStore(begin, end);
    if (!persistentGuestMemoryEnabled()) return;
    auto& shadows = Residents();
    if (shadows.live.load(std::memory_order_acquire) == 0) return;
    if (stagingDirtyBlocksEnabled()) {
        std::size_t marked = 0;
        {
            std::lock_guard lock(shadows.mutex);
            const auto from = begin > shadows.longest ? begin - shadows.longest : 0;
            for (auto entry = shadows.entries.lower_bound({from, 0}); entry != shadows.entries.end() && entry->first.first < end; ++entry) {
                if (entry->first.second <= begin) continue;
                traceShadowMark(reach ? "reach" : "store", entry->first.first, entry->first.second, std::max(begin, entry->first.first), std::min(end, entry->first.second));
                if (reach) addReachMark(entry->second, std::max(begin, entry->first.first), std::min(end, entry->first.second));
                else addGpuDirty(entry->second.gpuDirty, std::max(begin, entry->first.first), std::min(end, entry->first.second));
                ++marked;
                (reach ? Persistent().markedReach : Persistent().markedStores).Add(std::min(end, entry->first.second) - std::max(begin, entry->first.first));
            }
        }
        if (marked != 0) Persistent().gpuDirtyNotes.fetch_add(marked, std::memory_order_relaxed);
        return;
    }
    std::size_t dropped = 0;
    {
        std::lock_guard lock(shadows.mutex);
        dropped = dropResidentLocked(shadows, begin, end);
    }
    if (dropped != 0) Persistent().gpuWriteDrops.fetch_add(dropped, std::memory_order_relaxed);
}

void GuestBufferMemory::NoteGpuReach(std::span<const std::pair<std::uint64_t, std::uint64_t>> ranges) {
    if (ranges.empty()) return;
    const auto hullBegin = ranges.front().first;
    const auto hullEnd = ranges.back().second;
    const auto firstOver = [&](std::uint64_t begin) { return std::partition_point(ranges.begin(), ranges.end(), [&](const auto& range) { return range.second <= begin; }); };
    if (epochUploadsEnabled()) dropEpochUploadsOver(ranges);
    if (!persistentGuestMemoryEnabled()) return;
    auto& shadows = Residents();
    if (shadows.live.load(std::memory_order_acquire) == 0) return;
    std::size_t touched = 0;
    if (!stagingDirtyBlocksEnabled()) {
        {
            std::lock_guard lock(shadows.mutex);
            for (const auto& [begin, end] : ranges) touched += dropResidentLocked(shadows, begin, end);
        }
        if (touched != 0) Persistent().gpuWriteDrops.fetch_add(touched, std::memory_order_relaxed);
        return;
    }
    {
        std::lock_guard lock(shadows.mutex);
        const auto from = hullBegin > shadows.longest ? hullBegin - shadows.longest : 0;
        for (auto entry = shadows.entries.lower_bound({from, 0}); entry != shadows.entries.end() && entry->first.first < hullEnd; ++entry) {
            const auto [shadowBegin, shadowEnd] = entry->first;
            for (auto range = firstOver(shadowBegin); range != ranges.end() && range->first < shadowEnd;) {
                const auto begin = range->first;
                auto end = range->second;
                for (++range; range != ranges.end() && range->first == end && end < shadowEnd; ++range) end = range->second;
                traceShadowMark("reach list", shadowBegin, shadowEnd, std::max(begin, shadowBegin), std::min(end, shadowEnd));
                addReachMark(entry->second, std::max(begin, shadowBegin), std::min(end, shadowEnd));
                Persistent().markedReach.Add(std::min(end, shadowEnd) - std::max(begin, shadowBegin));
                ++touched;
            }
        }
        if (Recorder::VerifiesReachNotes()) {
            for (const auto& [key, shadow] : shadows.entries) {
                for (const auto& range : ranges) {
                    const auto begin = std::max(range.first, key.first);
                    const auto end = std::min(range.second, key.second);
                    Require(begin >= end || std::any_of(shadow.gpuDirty.begin(), shadow.gpuDirty.end(), [&](const auto& dirty) { return dirty.first <= begin && end <= dirty.second; }) || std::any_of(shadow.reach.begin(), shadow.reach.end(), [&](const ReachMark& mark) { return mark.from <= begin && end <= mark.to; }), "APS5_SHARED_REACH_NOTES=verify: a resident shadow misses a store range over it");
                }
            }
        }
    }
    if (touched != 0) Persistent().gpuDirtyNotes.fetch_add(touched, std::memory_order_relaxed);
}

void GuestBufferMemory::prepareCoherentReads() {
    coherentReads.clear();
    if (!pageCoherenceEnabled() || context.hostImportAlignment == 0) return;
    tableRanges.reset();
    auto* recorder = Recorder::Active();
    if (recorder == nullptr || recorder->Device() != context.device) return;
    const auto started = std::chrono::steady_clock::now();
    auto& stats = Coherence();
    stats.builds.fetch_add(1, std::memory_order_relaxed);
    const auto minimum = pageCoherenceMinBytes();
    const auto consider = [&](const Region& region) {
        if (region.direct == nullptr || region.sparse || region.mirror != nullptr || region.buffer != nullptr) return;
        const auto end = inPlaceEnd(region);
        if (end <= region.begin) return;
        const auto bytes = end - region.begin;
        if (bytes < minimum) {
            stats.keptSmall.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (addressStores && region.writable) {
            stats.keptStores.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (WritesOverlap(region.begin, static_cast<std::size_t>(bytes))) {
            stats.keptWrites.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (HostImportDeviceLocal(context, *region.direct)) {
            stats.keptDeviceLocal.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (DirectMemoryAliased_nid_postfix(static_cast<std::uintptr_t>(region.begin), static_cast<std::size_t>(bytes))) {
            stats.keptAliased.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (!GuestMemory::Watched(region.begin, static_cast<std::size_t>(bytes))) {
            stats.keptUnwatched.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        CoherentRead read;
        read.begin = region.begin;
        read.end = end;
        read.importDelta = region.direct->address + (region.begin - region.direct->base) - region.begin;
        read.source = region.direct->buffer;
        read.sourceOffset = HostImportOffset(*region.direct, region.begin);
        coherentReads.push_back(std::move(read));
    };
    if (space != nullptr) {
        for (const auto& region : space->base) consider(region);
    }
    for (const auto& region : regions) consider(region);
    std::sort(coherentReads.begin(), coherentReads.end(), [](const CoherentRead& left, const CoherentRead& right) { return left.begin < right.begin; });
    std::size_t kept = 0;
    for (std::size_t index = 0; index < coherentReads.size(); ++index) {
        if (kept != 0 && coherentReads[index].begin < coherentReads[kept - 1].end) continue;
        if (kept != index) coherentReads[kept] = std::move(coherentReads[index]);
        ++kept;
    }
    coherentReads.resize(kept);
    try {
        if (!coherentReads.empty()) refreshCoherentReads(*recorder, false);
    } catch (...) {
        coherentReads.clear();
        throw;
    }
    if (!coherentReads.empty()) {
        stats.servedBuilds.fetch_add(1, std::memory_order_relaxed);
        stats.ranges.fetch_add(coherentReads.size(), std::memory_order_relaxed);
    }
    stats.microseconds.fetch_add(static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - started).count()), std::memory_order_relaxed);
    reportCoherence();
}

void GuestBufferMemory::refreshCoherentReads(Recorder& recorder, bool reuse) {
    throwCoherenceMismatch();
    if (recorder.RunOpen()) static_cast<void>(recorder.Commands());
    auto& registry = CoherentPagesRegistry();
    auto& stats = Coherence();
    struct Plan {
        std::size_t read;
        std::shared_ptr<CoherentPages> pages;
        DirtyRanges runs;
        std::uint64_t generation;
        bool verify;
        std::uint64_t serial = 0;
        std::uint64_t previousRefresh = 0;
        bool check = false;
    };
    std::vector<Plan> plans;
    std::vector<std::shared_ptr<CoherentPages>> released;
    std::vector<CoherentRead> kept;
    std::uint64_t stamp = 0;
    const auto batch = recorder.OpenSerial();
    {
        std::lock_guard lock(registry.mutex);
        if (registry.device != context.device) {
            while (!registry.entries.empty()) retireCoherentLocked(registry, registry.entries.begin(), released);
            registry.history.clear();
            registry.longest = 0;
            registry.device = context.device;
            publishCoherentLocked(registry);
        }
        stamp = ++registry.clock;
        if (registry.fillBatch != batch) {
            registry.fillBatch = batch;
            registry.fillBytes = 0;
        }
        if (!reuse) {
            for (const auto& read : coherentReads) {
                if (const auto found = registry.entries.find(read.begin); found != registry.entries.end() && found->second->end == read.end) found->second->lastUse = stamp;
            }
        }
    }
    const auto refuse = [&](const char* why) {
        if (!reuse) return;
        throw std::runtime_error(std::string("AGC graphics: the device pages of a reused address-based build ") + why);
    };
    const auto budget = pageCoherenceBudget();
    const auto fillCap = pageCoherenceFillCap();
    const auto admitBatches = pageCoherenceAdmitBatches();
    const auto every = pageCoherenceVerifyEvery();
    const bool full = pageCoherenceFullCheck();
    for (std::size_t index = 0; index < coherentReads.size(); ++index) {
        auto read = coherentReads[index];
        const auto bytes = read.end - read.begin;
        bool admittedNow = false;
        if (!reuse) {
            const auto serial = HostImportSerial(context, read.begin, static_cast<std::size_t>(bytes), false);
            std::lock_guard lock(registry.mutex);
            const auto found = registry.entries.find(read.begin);
            const bool held = found != registry.entries.end() && found->second->end == read.end;
            if (!held && (bytes > fillCap || bytes > budget || registry.fillBytes + bytes > fillCap)) {
                auto& history = registry.history[read.begin];
                if (history.end != read.end || history.importSerial != serial) {
                    const bool evicted = history.end == read.end && history.evicted;
                    history = CoherentHistory{};
                    history.end = read.end;
                    history.importSerial = serial;
                    history.evicted = evicted;
                }
                if (history.lastBatch != batch) {
                    ++history.batches;
                    history.lastBatch = batch;
                }
                history.since = 0;
                history.intervals = 0;
                history.changedBlocks = 0;
                history.lastUse = stamp;
                forgetCoherentHistoryLocked(registry);
                stats.capHits.fetch_add(1, std::memory_order_relaxed);
                stats.capBytes.fetch_add(bytes, std::memory_order_relaxed);
                continue;
            }
        }
        recorder.FlushKeyStoresOverlapping(read.begin, static_cast<std::size_t>(bytes));
        recorder.FlushStoresOverlapping(read.begin, static_cast<std::size_t>(bytes));
        if (recorder.PendingReachOverlaps(read.begin, static_cast<std::size_t>(bytes))) {
            refuse("lie under a pending address store");
            stats.keptReach.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        const auto generation = GuestMemory::CollectWrites(read.begin, static_cast<std::size_t>(bytes));
        if (generation == 0 || !GuestMemory::Watched(read.begin, static_cast<std::size_t>(bytes))) {
            refuse("are no longer write-watched");
            stats.keptUnwatched.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        const auto serial = HostImportSerial(context, read.begin, static_cast<std::size_t>(bytes), false);
        std::shared_ptr<CoherentPages> pages;
        if (reuse) {
            pages = std::static_pointer_cast<CoherentPages>(read.pages);
            std::lock_guard lock(registry.mutex);
            if (pages == nullptr || pages->retired || pages->buffer != read.buffer) refuse("were evicted");
            pages->lastUse = stamp;
        } else {
            const auto rangeBlocks = (read.end - 1u) / DirtyBlockBytes - read.begin / DirtyBlockBytes + 1u;
            CoherentHistory history;
            {
                std::lock_guard lock(registry.mutex);
                if (const auto found = registry.entries.find(read.begin); found != registry.entries.end() && found->second->end == read.end) {
                    if (found->second->filled && found->second->importSerial != serial) {
                        retireCoherentLocked(registry, found, released);
                        publishCoherentLocked(registry);
                    } else {
                        pages = found->second;
                        pages->lastUse = stamp;
                    }
                }
                const auto found = registry.history.find(read.begin);
                if (found != registry.history.end() && found->second.end == read.end && found->second.importSerial == serial) {
                    history = found->second;
                } else {
                    history.end = read.end;
                    history.importSerial = serial;
                    history.evicted = found != registry.history.end() && found->second.end == read.end && found->second.evicted;
                }
            }
            const bool laterBatch = history.lastBatch != batch;
            if (pages == nullptr && laterBatch && history.since != 0) {
                std::uint64_t changed = 0;
                if (!GuestMemory::UnchangedSince(read.begin, static_cast<std::size_t>(bytes), history.since)) {
                    DirtyRanges scratch;
                    if (!cpuDirtyBlocks(read.begin, read.end, history.since, scratch, changed)) changed = rangeBlocks;
                }
                history.changedBlocks += changed;
                ++history.intervals;
            }
            if (laterBatch) {
                ++history.batches;
                history.lastBatch = batch;
            }
            history.since = generation;
            history.lastUse = stamp;
            const auto keepHistory = [&] {
                std::lock_guard lock(registry.mutex);
                registry.history[read.begin] = history;
                forgetCoherentHistoryLocked(registry);
            };
            if (pages != nullptr) {
                keepHistory();
            } else {
                if (history.batches < admitBatches) {
                    keepHistory();
                    stats.declinedReuse.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                if (history.intervals != 0 && history.changedBlocks * 2u > history.intervals * rangeBlocks) {
                    keepHistory();
                    stats.declinedWrites.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                bool fits = bytes <= budget;
                bool capped = false;
                {
                    std::lock_guard lock(registry.mutex);
                    if (registry.fillBytes + bytes > fillCap) {
                        capped = true;
                    } else if (fits) {
                        const auto candidate = static_cast<double>(history.batches);
                        while (registry.bytes + bytes > budget) {
                            auto victim = registry.entries.end();
                            double lowest = 0.0;
                            for (auto entry = registry.entries.begin(); entry != registry.entries.end(); ++entry) {
                                if (entry->second->lastUse == stamp) continue;
                                const auto score = coherentScore(entry->second->batches, entry->second->lastBatch, batch);
                                if (victim == registry.entries.end() || score < lowest) {
                                    victim = entry;
                                    lowest = score;
                                }
                            }
                            if (victim == registry.entries.end() || lowest >= candidate) {
                                fits = false;
                                break;
                            }
                            if (const auto forgotten = registry.history.find(victim->first); forgotten != registry.history.end()) {
                                forgotten->second.evicted = true;
                                forgotten->second.batches = 0;
                                forgotten->second.intervals = 0;
                                forgotten->second.changedBlocks = 0;
                            }
                            stats.evictedHits.fetch_add(victim->second->hits, std::memory_order_relaxed);
                            retireCoherentLocked(registry, victim, released);
                            stats.evictions.fetch_add(1, std::memory_order_relaxed);
                        }
                        publishCoherentLocked(registry);
                    }
                    if (!capped && fits) registry.fillBytes += bytes;
                }
                if (capped) {
                    keepHistory();
                    stats.capHits.fetch_add(1, std::memory_order_relaxed);
                    stats.capBytes.fetch_add(bytes, std::memory_order_relaxed);
                    continue;
                }
                if (!fits) {
                    keepHistory();
                    stats.keptMemory.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                std::shared_ptr<Buffer> buffer;
                try {
                    buffer = Buffer::WithinDeviceLocalHeadroom(context, static_cast<std::size_t>(bytes), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
                } catch (const std::exception& error) {
                    static std::atomic<int> reported{0};
                    if (reported.fetch_add(1, std::memory_order_relaxed) < 4) std::fprintf(stderr, "[coherence] device pages of %llu bytes refused: %s\n", static_cast<unsigned long long>(bytes), error.what());
                }
                if (buffer == nullptr) {
                    {
                        std::lock_guard lock(registry.mutex);
                        registry.fillBytes -= std::min(registry.fillBytes, bytes);
                    }
                    keepHistory();
                    stats.keptMemory.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                stats.admitted.fetch_add(1, std::memory_order_relaxed);
                if (history.evicted) stats.readmitted.fetch_add(1, std::memory_order_relaxed);
                history.evicted = false;
                keepHistory();
                admittedNow = true;
                pages = std::make_shared<CoherentPages>();
                pages->begin = read.begin;
                pages->end = read.end;
                pages->buffer = std::move(buffer);
                pages->lastUse = stamp;
                pages->lastBatch = batch;
                pages->batches = history.batches;
                pages->admittedBatch = batch;
                std::lock_guard lock(registry.mutex);
                const auto from = read.begin > registry.longest ? read.begin - registry.longest : 0;
                for (auto entry = registry.entries.lower_bound(from); entry != registry.entries.end() && entry->first < read.end;) {
                    if (entry->second->end <= read.begin) {
                        ++entry;
                        continue;
                    }
                    const auto next = std::next(entry);
                    retireCoherentLocked(registry, entry, released);
                    entry = next;
                }
                registry.entries[read.begin] = pages;
                registry.bytes += bytes;
                registry.longest = std::max(registry.longest, bytes);
                publishCoherentLocked(registry);
            }
        }
        Plan plan{index, pages, {}, generation, false, serial};
        bool fill = false;
        {
            std::lock_guard lock(registry.mutex);
            plan.runs.swap(pages->gpuDirty);
            fill = !pages->filled || pages->importSerial != serial;
        }
        const auto gpuRanges = plan.runs.size();
        std::uint64_t cpuBlocks = 0;
        if (!fill && !GuestMemory::UnchangedSince(read.begin, static_cast<std::size_t>(bytes), pages->since) && !cpuDirtyBlocks(read.begin, read.end, pages->since, plan.runs, cpuBlocks)) fill = true;
        if (fill && !admittedNow) {
            bool capped = false;
            {
                std::lock_guard lock(registry.mutex);
                if (!reuse && registry.fillBytes + bytes > fillCap) {
                    pages->filled = false;
                    capped = true;
                } else {
                    registry.fillBytes += bytes;
                }
            }
            if (capped) {
                stats.capHits.fetch_add(1, std::memory_order_relaxed);
                stats.capBytes.fetch_add(bytes, std::memory_order_relaxed);
                continue;
            }
        }
        if (fill) plan.runs.assign(1, {read.begin, read.end});
        mergeDirtyRanges(plan.runs);
        {
            std::lock_guard lock(registry.mutex);
            pages->since = generation;
            pages->filled = true;
            pages->importSerial = serial;
            ++pages->uses;
            if (pages->lastBatch != batch) {
                pages->lastBatch = batch;
                ++pages->batches;
            }
            if (!fill) ++pages->hits;
            plan.verify = every != 0 && pages->uses % every == 0;
            plan.previousRefresh = pages->refreshedBatch;
            if (!plan.runs.empty()) pages->refreshedBatch = batch;
            if (full && (!plan.runs.empty() || pages->checkedBatch != batch || pages->checkedSince != generation)) {
                pages->checkedBatch = batch;
                pages->checkedSince = generation;
                plan.check = true;
            }
        }
        if (!fill) stats.reuseHits.fetch_add(1, std::memory_order_relaxed);
        std::uint64_t copied = 0;
        for (const auto& [from, to] : plan.runs) copied += to - from;
        if (fill) {
            stats.fills.fetch_add(1, std::memory_order_relaxed);
            stats.fillBytes.fetch_add(copied, std::memory_order_relaxed);
        } else if (copied != 0) {
            stats.refreshes.fetch_add(1, std::memory_order_relaxed);
            stats.cpuBlocks.fetch_add(cpuBlocks, std::memory_order_relaxed);
            stats.gpuRanges.fetch_add(gpuRanges, std::memory_order_relaxed);
        }
        stats.copiedBytes.fetch_add(copied, std::memory_order_relaxed);
        read.pages = pages;
        read.buffer = pages->buffer;
        read.mirror = pages->buffer->DeviceAddress();
        plan.read = kept.size();
        kept.push_back(std::move(read));
        plans.push_back(std::move(plan));
    }
    coherentReads = std::move(kept);
    const bool copies = std::any_of(plans.begin(), plans.end(), [](const Plan& plan) { return !plan.runs.empty() || plan.verify || plan.check; });
    if (copies) {
        VkAccessFlags covered = 0;
        const auto commands = recorder.Commands(&covered);
        const auto timing = recorder.BeginGpuTiming(Recorder::CommandClass::PageCoherence);
        std::uint64_t copiedBytes = 0;
        RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        Recorder::CountBarriers(Recorder::CommandClass::PageCoherence, 2);
        for (const auto& plan : plans) {
            const auto& read = coherentReads[plan.read];
            for (const auto& [from, to] : plan.runs) copiedBytes += to - from;
            for (const auto& [from, to] : plan.runs) CopyBuffer(context, commands, read.source, read.sourceOffset + (from - read.begin), read.buffer->Handle(), from - read.begin, to - from);
        }
        RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
        for (const auto& plan : plans) {
            if (!plan.verify) continue;
            const auto& read = coherentReads[plan.read];
            const auto bytes = read.end - read.begin;
            constexpr std::uint64_t Window = std::uint64_t{1} << 20u;
            const auto length = std::min(bytes, Window);
            std::uint64_t offset = 0;
            {
                std::lock_guard lock(registry.mutex);
                offset = plan.pages->verifyCursor % bytes;
                if (offset + length > bytes) offset = bytes - length;
                plan.pages->verifyCursor = offset + length;
            }
            recordCoherentVerify(context, recorder, commands, read.buffer->Handle(), read.source, read.sourceOffset, read.begin, offset, length, plan.generation);
        }
        recorder.EndGpuTiming(timing, copiedBytes);
        for (const auto& plan : plans) {
            if (!plan.check) continue;
            const auto& read = coherentReads[plan.read];
            CoherentFullCheck check;
            check.before = true;
            check.begin = read.begin;
            check.bytes = read.end - read.begin;
            check.source = reinterpret_cast<std::uint64_t>(read.source);
            check.sourceOffset = read.sourceOffset;
            check.importSerial = plan.serial;
            check.build = this;
            check.batch = batch;
            check.admittedBatch = plan.pages->admittedBatch;
            check.previousRefresh = plan.previousRefresh;
            check.refreshed = !plan.runs.empty();
            check.generation = plan.generation;
            recordCoherentFullCheck(context, recorder, commands, read.buffer->Handle(), read.source, std::move(check));
        }
    }
    if (full && !plans.empty()) {
        std::lock_guard lock(registry.mutex);
        auto& served = registry.served[&recorder];
        if (served.first != batch) {
            served.first = batch;
            served.second.clear();
        }
        for (const auto& plan : plans) {
            const auto& read = coherentReads[plan.read];
            const auto same = std::find_if(served.second.begin(), served.second.end(), [&](const CoherentServe& serve) { return serve.pages == plan.pages; });
            const bool added = same == served.second.end();
            auto& serve = added ? served.second.emplace_back() : *same;
            if (added) {
                serve.pages = plan.pages;
                serve.previousRefresh = plan.previousRefresh;
            }
            serve.context = &context;
            serve.source = read.source;
            serve.sourceOffset = read.sourceOffset;
            serve.importSerial = plan.serial;
            serve.build = this;
            serve.refreshed = serve.refreshed || !plan.runs.empty();
        }
    }
    for (const auto& read : coherentReads) recorder.Keep(read.buffer);
}

void GuestBufferMemory::CheckPageCoherenceAtSubmit(Recorder& recorder, VkCommandBuffer commands) {
    if (!pageCoherenceFullCheck()) return;
    throwCoherenceMismatch();
    auto& registry = CoherentPagesRegistry();
    const auto batch = recorder.OpenSerial();
    std::vector<CoherentServe> serves;
    {
        std::lock_guard lock(registry.mutex);
        const auto found = registry.served.find(&recorder);
        if (found == registry.served.end()) return;
        if (found->second.first == batch) serves = std::move(found->second.second);
        registry.served.erase(found);
    }
    std::vector<std::pair<CoherentServe, CoherentFullCheck>> checks;
    for (auto& serve : serves) {
        CoherentFullCheck check;
        {
            std::lock_guard lock(registry.mutex);
            const auto& pages = *serve.pages;
            if (pages.retired || !pages.filled || pages.importSerial != serve.importSerial) continue;
            check.begin = pages.begin;
            check.bytes = pages.end - pages.begin;
            check.generation = pages.since;
            check.admittedBatch = pages.admittedBatch;
            check.excluded = pages.gpuDirty;
        }
        for (auto block = check.begin & ~(DirtyBlockBytes - 1u); block < check.begin + check.bytes; block += DirtyBlockBytes) {
            const auto from = std::max(block, check.begin);
            const auto to = std::min(block + DirtyBlockBytes, check.begin + check.bytes);
            if (recorder.PendingReachOverlaps(from, static_cast<std::size_t>(to - from))) check.excluded.emplace_back(from, to);
        }
        check.source = reinterpret_cast<std::uint64_t>(serve.source);
        check.sourceOffset = serve.sourceOffset;
        check.importSerial = serve.importSerial;
        check.build = serve.build;
        check.batch = batch;
        check.previousRefresh = serve.previousRefresh;
        check.refreshed = serve.refreshed;
        checks.emplace_back(std::move(serve), std::move(check));
    }
    if (checks.empty()) return;
    const auto& context = *checks.front().first.context;
    RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    for (auto& [serve, check] : checks) {
        const auto mirror = serve.pages->buffer;
        recorder.Keep(mirror);
        recordCoherentFullCheck(*serve.context, recorder, commands, mirror->Handle(), serve.source, std::move(check));
    }
}

bool GuestBufferMemory::coherentReadsCurrent() const {
    if (coherentReads.empty()) return true;
    {
        auto& registry = CoherentPagesRegistry();
        std::lock_guard lock(registry.mutex);
        if (registry.device != context.device) return false;
        for (const auto& read : coherentReads) {
            const auto* pages = static_cast<const CoherentPages*>(read.pages.get());
            if (pages == nullptr || pages->retired || pages->buffer != read.buffer) return false;
        }
    }
    if (std::any_of(coherentReads.begin(), coherentReads.end(), [](const CoherentRead& read) { return DirectMemoryAliased_nid_postfix(static_cast<std::uintptr_t>(read.begin), static_cast<std::size_t>(read.end - read.begin)); })) return false;
    auto* recorder = Recorder::Active();
    if (recorder == nullptr) return false;
    return std::none_of(coherentReads.begin(), coherentReads.end(), [&](const CoherentRead& read) { return recorder->PendingReachOverlaps(read.begin, static_cast<std::size_t>(read.end - read.begin)); });
}

void GuestBufferMemory::DropCarriedShadowsOver(std::span<const std::pair<std::uint64_t, std::uint64_t>> ranges) {
    static const bool enabled = std::getenv("APS5_NO_CARRIED_SHADOW_READ_DROP") == nullptr && !persistentVramEnabled();
    if (persistentGuestMemoryEnabled()) {
        auto& shadows = Residents();
        if (!enabled || ranges.empty() || shadows.live.load(std::memory_order_acquire) == 0) return;
        std::vector<std::shared_ptr<Buffer>> released;
        std::size_t dropped = 0;
        {
            std::lock_guard lock(shadows.mutex);
            for (const auto& [begin, end] : ranges) dropped += dropResidentLocked(shadows, begin, end);
            released.swap(shadows.released);
        }
        if (dropped != 0) Persistent().readDrops.fetch_add(dropped, std::memory_order_relaxed);
        return;
    }
    if (!enabled || ranges.empty() || !carriedShadowsEnabled()) return;
    auto& shadows = Carried();
    std::lock_guard lock(shadows.mutex);
    for (auto entry = shadows.entries.begin(); entry != shadows.entries.end();) {
        const auto [begin, end] = entry->first;
        if (std::none_of(ranges.begin(), ranges.end(), [&](const auto& range) { return range.first < end && begin < range.second; })) {
            ++entry;
            continue;
        }
        shadows.bytes -= end - begin;
        entry = shadows.entries.erase(entry);
        carriedShadowReadDrops.fetch_add(1, std::memory_order_relaxed);
    }
}

void GuestBufferMemory::NoteDeferredCaptures(const Recorder& recorder) {
    auto pending = std::exchange(deferredCaptures, {});
    for (const auto& capture : pending) {
        const auto found = std::find_if(regions.begin(), regions.end(), [&](const Region& region) { return region.begin == capture.begin && region.end == capture.end && region.gpuCopy && region.deviceLocal; });
        const auto bytes = static_cast<std::size_t>(capture.end - capture.begin);
        tracePersistent(capture.begin, "deferred capture: found %d copiedBack %d note same %d", found != regions.end() ? 1 : 0, found != regions.end() && found->copiedBack ? 1 : 0, recorder.NewestWriteNote(capture.begin, bytes) == capture.note ? 1 : 0);
        if (found == regions.end() || !found->copiedBack || found->buffer == nullptr || recorder.Id() != capture.recorder || recorder.NewestWriteNote(capture.begin, bytes) != capture.note) {
            Persistent().captureRefusals.fetch_add(1, std::memory_order_relaxed);
            Persistent().refusedDeferredCopyBack.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        captureResident(context, capture.begin, capture.end, found->buffer, capture.serial, capture.generation, found->pairedSnapshot, capture.aliasStamp, capture.pending);
    }
}

void GuestBufferMemory::NoteCarriedShadows(const Recorder& recorder) const {
    if (persistentGuestMemoryEnabled()) {
        auto& stats = Persistent();
        std::uint64_t generation = 0;
        if (!deferredCaptures.empty()) tracePersistent(deferredCaptures.front().begin, "pending deferred captures cleared: %zu", deferredCaptures.size());
        deferredCaptures.clear();
        for (const auto& region : regions) {
            tracePersistent(region.begin, "note: gpuCopy %d deviceLocal %d copiedBack %d buffer %d bufferEnd %llu shared %d addressStores %d persistentVram %d from %llu", region.gpuCopy ? 1 : 0, region.deviceLocal ? 1 : 0, region.copiedBack ? 1 : 0, region.buffer != nullptr ? 1 : 0, static_cast<unsigned long long>(region.bufferEnd), region.sharedShadow ? 1 : 0, addressStores ? 1 : 0, region.persistentVram ? 1 : 0, static_cast<unsigned long long>(region.persistentFrom));
            if (!region.gpuCopy || !region.deviceLocal) continue;
            const auto bytes = region.end - region.begin;
            const bool deferred = !region.copiedBack && stagingDirtyBlocksEnabled();
            const bool addressedShadow = region.overlay && region.persistentVram && persistentVramAddressedEnabled();
            if ((!region.copiedBack && !deferred) || region.buffer == nullptr || region.sparse || region.mirror != nullptr || region.bufferEnd != 0 || region.sharedShadow || (addressStores && !addressedShadow) || bytes > residentCaptureLimit()) {
                stats.captureRefusals.fetch_add(1, std::memory_order_relaxed);
                if (addressStores) stats.refusedAddressStores.fetch_add(1, std::memory_order_relaxed);
                else if (!region.copiedBack) stats.refusedDeferredCopyBack.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            const auto serial = HostImportSerial(context, region.begin, static_cast<std::size_t>(bytes), false);
            const bool aliased = serial != 0 && DirectMemoryAliased_nid_postfix(static_cast<std::uintptr_t>(region.begin), static_cast<std::size_t>(bytes));
            if (serial == 0 || aliased) {
                stats.captureRefusals.fetch_add(1, std::memory_order_relaxed);
                if (aliased) stats.refusedAliased.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            if (generation == 0) generation = GuestMemory::TrackerGeneration();
            DirtyRanges pending;
            if (persistentVramEnabled()) {
                auto window = captureWindowWrites(region.begin, region.end, region.persistentFrom, writes);
                if (!window.has_value()) {
                    tracePersistent(region.begin, "capture refused: no capture window");
                    stats.captureRefusals.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                pending = std::move(*window);
            }
            if (deferred) {
                tracePersistent(region.begin, "capture deferred");
                deferredCaptures.push_back({region.begin, region.end, serial, generation, recorder.NewestWriteNote(region.begin, static_cast<std::size_t>(bytes)), recorder.Id(), region.persistentAliasStamp, std::move(pending)});
                continue;
            }
            tracePersistent(region.begin, "captured");
            captureResident(context, region.begin, region.end, region.buffer, serial, generation, region.pairedSnapshot, region.persistentAliasStamp, std::move(pending));
        }
        return;
    }
    if (!carriedShadowsEnabled()) return;
    auto& shadows = Carried();
    std::uint64_t generation = 0;
    for (const auto& region : regions) {
        if (!region.gpuCopy || !region.deviceLocal || !region.copiedBack || region.buffer == nullptr || region.sparse || region.mirror != nullptr || region.bufferEnd != 0) continue;
        const auto bytes = region.end - region.begin;
        const auto serial = HostImportSerial(context, region.begin, static_cast<std::size_t>(bytes), false);
        if (serial == 0) continue;
        if (generation == 0) generation = GuestMemory::TrackerGeneration();
        const auto note = recorder.NewestWriteNote(region.begin, static_cast<std::size_t>(bytes));
        std::lock_guard lock(shadows.mutex);
        auto [entry, inserted] = shadows.entries.try_emplace({region.begin, region.end});
        if (inserted) shadows.bytes += bytes;
        entry->second = {region.buffer, context.device, recorder.Id(), serial, note, generation};
        if (shadows.entries.size() > CarriedShadows::MaxEntries || shadows.bytes > CarriedShadows::MaxBytes) {
            shadows.entries.clear();
            shadows.bytes = 0;
        }
    }
}

void GuestBufferMemory::recordGpuCopies(std::span<Region* const> copies, bool addressable, bool fresh) {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    static const bool capture = std::getenv("APS5_CAPTURE_GPU_COPIES") != nullptr;
    Require(!capture || CaptureTrace::Enabled(), "GPU copy capture requires APS5_CAPTURE_TRACE");
    auto* recorder = Recorder::Active();
    Require(recorder != nullptr, "GPU buffer copies need an active recorder");
    const bool persistent = persistentGuestMemoryEnabled();
    const bool lazy = persistentVramLazyEnabled();
    if (persistent) throwPersistentMismatch();
    // A queued DCC key store or label store over a copied range lands before the copy reads it.
    for (const auto* region : copies) {
        recorder->FlushKeyStoresOverlapping(region->begin, static_cast<std::size_t>(region->end - region->begin));
        recorder->FlushStoresOverlapping(region->begin, static_cast<std::size_t>(region->end - region->begin));
    }
    if (!capture && joinPassShadows(*recorder, copies)) return;
    VkAccessFlags covered = 0;
    bool inRun = false;
    std::vector<Recorder::RunAccess> runAccesses;
    const auto runKey = Recorder::DispatchOverlapEnabled() && recorder->RunOpen() ? Recorder::PeekUnorderedDispatch() : 0u;
    if (runKey != 0) RunAccesses(runAccesses);
    const auto commands = runKey != 0 ? recorder->RunCommands(runKey, this, runAccesses, inRun, &covered) : recorder->Commands(&covered);
    const auto timing = recorder->BeginGpuTiming(StagingCopyInKey);
    if (Recorder::BarrierValidate()) {
        std::vector<std::pair<std::uint64_t, std::uint64_t>> reads;
        for (const auto* region : copies) reads.emplace_back(region->begin, region->end);
        recorder->NoteAccess(Recorder::CommandClass::StagingIn, Recorder::Access{reads, {}, {}, VK_PIPELINE_STAGE_TRANSFER_BIT});
    }
    constexpr BarrierMask leading{VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
    if (!inRun && !Recorder::ElideCovered(Recorder::CommandClass::StagingIn, leading, covered)) {
        RecordMemoryBarrier(context, commands, leading.srcStage, leading.dstStage, leading.srcAccess, leading.dstAccess);
        Recorder::CountBarriers(Recorder::CommandClass::StagingIn);
    }
    bool stagedAny = false;
    std::uint64_t copiedBytes = 0;
    for (auto* region : copies) {
        const auto bytes = region->end - region->begin;
        copiedBytes += bytes;
        region->pairedSnapshot = nullptr;
        if (region->buffer == nullptr) {
            // Not made by UploadPrepare (the registry was stale then): made here, under the lock.
            const auto allocateStart = std::chrono::steady_clock::now();
            if (region->deviceLocal) region->buffer = regionShadow(*region, addressable);
            if (region->buffer == nullptr) {
                // Or no shadow to be had: a host copy serves the region instead, aligned or not.
                region->deviceLocal = false;
                region->unstaged = true;
                region->buffer = std::make_shared<Buffer>(context, static_cast<std::size_t>(bytes), gpuCopyUsage(context, addressable), copyBufferProperties(false));
            }
            if (profile) allocateUs.fetch_add(microsecondsSince(allocateStart), std::memory_order_relaxed);
        }
        std::vector<std::byte> expected;
        const auto address = region->begin;
        const auto batch = static_cast<unsigned long long>(recorder->Submissions() + 1);
        const bool pendingWriter = recorder->PendingWriteOverlaps(address, static_cast<std::size_t>(bytes));
        const bool writable = WritesOverlap(address, static_cast<std::size_t>(bytes));
        std::shared_ptr<Buffer> inputSnapshot;
        auto copySource = region->copySource;
        auto copyOffset = region->begin - region->copySourceBase;
        region->persistentFrom = 0;
        region->persistentAliasStamp = 0;
        if (region->deviceLocal && persistent) {
            region->persistentAliasStamp = DirectMemoryAliasStamp_nid_postfix(static_cast<std::uintptr_t>(address), static_cast<std::size_t>(bytes));
            if (persistentVramEnabled()) region->persistentFrom = GuestMemory::TrackerGeneration();
        }
        if (!pendingWriter && !writable && !(region->deviceLocal && (forcedReadStagingMax() != 0 || persistentVramEnabled())) && !(lazy && lazyHeldOver(address & ~std::uint64_t{4095}, (region->end + 4095u) & ~std::uint64_t{4095}))) {
            inputSnapshot =std::make_shared<Buffer>(context, static_cast<std::size_t>(bytes), VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
            std::memcpy(inputSnapshot->Bytes().data(), reinterpret_cast<const void*>(address), static_cast<std::size_t>(bytes));
            static const bool traceRace = std::getenv("APS5_TRACE_COPY_SNAPSHOT_RACE") != nullptr;
            if (traceRace && recorder->Submissions() > recorder->CompletedThrough()) {
                recorder->WaitSerial(recorder->Submissions());
                const auto taken = inputSnapshot->Bytes();
                const auto* now = reinterpret_cast<const std::byte*>(address);
                std::size_t changed = 0;
                std::size_t first = 0;
                for (std::size_t index = 0; index < static_cast<std::size_t>(bytes); ++index) {
                    if (taken[index] == now[index]) continue;
                    if (changed++ == 0) first = index;
                }
                if (changed != 0) {
                    static std::atomic<std::uint64_t> printed{0};
                    if (printed.fetch_add(1, std::memory_order_relaxed) < 400) std::fprintf(stderr, "[copy-snapshot-race] batch %llu: the snapshot of 0x%llx+0x%llx taken while submitted work ran differs in %zu bytes once it finished (first at +0x%zx); submitted %llu, completed %llu\n", batch, static_cast<unsigned long long>(address), static_cast<unsigned long long>(bytes), changed, first, static_cast<unsigned long long>(recorder->Submissions()), static_cast<unsigned long long>(recorder->CompletedThrough()));
                    std::memcpy(inputSnapshot->Bytes().data(), now, static_cast<std::size_t>(bytes));
                }
            }
            copySource = inputSnapshot->Handle();
            copyOffset = 0;
            recorder->Keep(inputSnapshot, inputSnapshot->Bytes().size());
            CaptureTrace::Log("copy-input-snapshot batch=%llu address=%llx bytes=%llu", batch, static_cast<unsigned long long>(address), static_cast<unsigned long long>(bytes));
        }
        if (capture && bytes == 32) {
            CaptureTrace::Log("copy-input-candidate batch=%llu address=%llx bytes=%llu pendingWriter=%d writable=%d", batch, static_cast<unsigned long long>(address), static_cast<unsigned long long>(bytes), pendingWriter, writable);
            if (inputSnapshot != nullptr) {
                const auto snapshotBytes = inputSnapshot->Bytes();
                expected.assign(snapshotBytes.begin(), snapshotBytes.end());
            }
        }
        recorder->Keep(region->buffer);
        ResidentTake taken;
        tracePersistent(region->begin, "copy: deviceLocal %d snapshot %d sparse %d mirror %d bufferEnd %llu +0x%llx", region->deviceLocal ? 1 : 0, inputSnapshot != nullptr ? 1 : 0, region->sparse ? 1 : 0, region->mirror != nullptr ? 1 : 0, static_cast<unsigned long long>(region->bufferEnd), static_cast<unsigned long long>(bytes));
        if (region->deviceLocal && inputSnapshot == nullptr && !region->sparse && region->mirror == nullptr && region->bufferEnd == 0) {
            if (persistent) taken = takeResidentShadow(context, region->begin, region->end);
            else taken.buffer = takeCarriedShadow(context, *recorder, region->begin, region->end);
        }
        const auto& carried = taken.buffer;
        if (lazy && GuestBufferMemory::LazyCopyBacksHeld() != 0) {
            const LazyKey own{region->begin, region->end};
            DirtyRanges importReads = carried != nullptr ? taken.dirty : DirtyRanges{{region->begin, region->end}};
            for (const auto& peer : taken.peers) importReads.emplace_back(peer.from, peer.to);
            auto owed = takeLazy(region->begin, region->end, LazyReason::Peer, [&](const LazyKey& key, const LazyCopyBack&) { return key != own; });
            auto ownOwed = takeLazy(region->begin, region->end, LazyReason::Refresh, [&](const LazyKey& key, const LazyCopyBack& entry) {
                const bool flush = key == own && (carried == nullptr || entry.shadow != carried || rangesOverlap(importReads, entry.written));
                static const bool trace = std::getenv("APS5_TRACE_LAZY_COPY_BACK") != nullptr;
                if (trace && flush) {
                    std::string reads;
                    for (const auto& [from, to] : importReads) reads += " " + std::to_string(from - key.first) + "-" + std::to_string(to - key.first);
                    std::string written;
                    for (const auto& [from, to] : entry.written) written += " " + std::to_string(from - key.first) + "-" + std::to_string(to - key.first);
                    std::fprintf(stderr, "[lazy-trace] own flush 0x%llx+0x%llx: carried %d same shadow %d pending %zu gpu-dirty-or-cpu reads%s; written%s\n", static_cast<unsigned long long>(key.first), static_cast<unsigned long long>(key.second - key.first), carried != nullptr ? 1 : 0, carried == entry.shadow ? 1 : 0, taken.dirty.size(), reads.c_str(), written.c_str());
                }
                return flush;
            });
            owed.insert(owed.end(), std::make_move_iterator(ownOwed.begin()), std::make_move_iterator(ownOwed.end()));
            recordLazyFlushes(*recorder, commands, owed, false);
        }
        if (carried != nullptr) {
            carriedShadowCopies.fetch_add(1, std::memory_order_relaxed);
            bool moved = carried->Handle() != region->buffer->Handle();
            if (moved && persistent && fresh && adoptResidentShadowsEnabled()) {
                if (addressable || region->sharedShadow) {
                    Persistent().adoptRefused.fetch_add(1, std::memory_order_relaxed);
                } else if (taken.buffer.use_count() != 1) {
                    Persistent().adoptHeld.fetch_add(1, std::memory_order_relaxed);
                } else {
                    region->buffer = taken.buffer;
                    recorder->Keep(region->buffer);
                    Persistent().adopted.Add(bytes);
                    moved = false;
                }
            }
            if (moved && !taken.peers.empty()) {
                for (const auto& peer : taken.peers) taken.dirty.emplace_back(peer.from, peer.to);
                mergeDirtyRanges(taken.dirty);
                taken.peers.clear();
            }
            const bool residentSnapshot = moved && residentCopyBackSnapshotsEnabled() && changedCopyBacks(context) && WritesOverlap(region->begin, static_cast<std::size_t>(bytes)) && !(addressedChangedCopyBacks(context) && (region->buffer->DeviceAddress() == 0 || carried->DeviceAddress() == 0));
            std::uint64_t refreshedFirst = 0;
            if (residentSnapshot) {
                for (const auto& [from, to] : taken.dirty) {
                    CopyBuffer(context, commands, copySource, from - region->copySourceBase, carried->Handle(), from - region->begin, to - from);
                    refreshedFirst += to - from;
                }
                if (!taken.dirty.empty()) RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
                region->residentSnapshot = carried;
            }
            if (moved) {
                CopyBuffer(context, commands, carried->Handle(), 0, region->buffer->Handle(), 0, bytes);
                recorder->Keep(carried);
                Persistent().fromResident.Add(bytes);
            } else {
                Persistent().keptResident.Add(bytes);
            }
            noteStagingIn(moved ? StagingSource::ResidentCopy : StagingSource::ResidentKept, !region->deviceLocal ? StageReason::Misaligned : region->atomic ? StageReason::Atomic : region->overlay ? StageReason::Overlay : region->swept ? StageReason::Swept : StageReason::Written, region->begin, region->end, pendingWriter);
            if (residentSnapshot) {
                if (!taken.dirty.empty()) Persistent().refreshed.Add(refreshedFirst);
            }
            const bool pairedUse = !moved && taken.snapshot != nullptr && residentSnapshotPairsEnabled() && changedCopyBacks(context) && WritesOverlap(region->begin, static_cast<std::size_t>(bytes)) && !(addressedChangedCopyBacks(context) && (region->buffer->DeviceAddress() == 0 || taken.snapshot->DeviceAddress() == 0));
            if (!residentSnapshot && (!taken.dirty.empty() || !taken.peers.empty())) {
                if (moved) RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
                std::uint64_t refreshed = 0;
                for (const auto& [from, to] : taken.dirty) {
                    CopyBuffer(context, commands, copySource, from - region->copySourceBase, region->buffer->Handle(), from - region->begin, to - from);
                    if (pairedUse) CopyBuffer(context, commands, copySource, from - region->copySourceBase, taken.snapshot->Handle(), from - region->begin, to - from);
                    refreshed += to - from;
                }
                for (const auto& peer : taken.peers) {
                    CopyBuffer(context, commands, peer.source->Handle(), peer.from - peer.sourceBegin, region->buffer->Handle(), peer.from - region->begin, peer.to - peer.from);
                    if (pairedUse) CopyBuffer(context, commands, peer.source->Handle(), peer.from - peer.sourceBegin, taken.snapshot->Handle(), peer.from - region->begin, peer.to - peer.from);
                    recorder->Keep(peer.source);
                    refreshed += peer.to - peer.from;
                }
                Persistent().refreshed.Add(refreshed);
            }
            if (pairedUse) {
                region->residentSnapshot = taken.snapshot;
                recorder->Keep(taken.snapshot);
                Persistent().pairsUsed.Add(bytes);
            }
            static std::atomic<std::uint64_t> residentUses{0};
            const auto every = persistentVerifyEvery();
            if (persistent && every != 0 && (residentUses.fetch_add(1, std::memory_order_relaxed) + 1) % every == 0) {
                if (lazy) {
                    const auto verified = takeLazy(region->begin, region->end, LazyReason::Verify, [](const LazyKey&, const LazyCopyBack&) { return true; });
                    if (!verified.empty()) {
                        RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT);
                        recordLazyFlushes(*recorder, commands, verified, false);
                    }
                }
                recordResidentVerify(context, *recorder, commands, region->buffer->Handle(), copySource, copyOffset, region->begin, bytes);
                if (pairedUse) recordResidentVerify(context, *recorder, commands, region->buffer->Handle(), taken.snapshot->Handle(), 0, region->begin, bytes, true);
            }
        } else {
            CopyBuffer(context, commands, copySource, copyOffset, region->buffer->Handle(), 0, bytes);
            if (region->deviceLocal) Persistent().fromImport.Add(bytes);
            noteStagingIn(inputSnapshot != nullptr ? StagingSource::Snapshot : StagingSource::Import, !region->deviceLocal ? StageReason::Misaligned : region->atomic ? StageReason::Atomic : region->overlay ? StageReason::Overlay : region->swept ? StageReason::Swept : StageReason::Written, region->begin, region->end, pendingWriter);
        }
        const bool kept = carried != nullptr && carried->Handle() == region->buffer->Handle();
        if (persistentVramEnabled() && region->persistentVram && region->persistentFrom != 0 && region->deviceLocal && inputSnapshot == nullptr && !region->sparse && region->mirror == nullptr && region->bufferEnd == 0 && (kept || carried == nullptr)) {
            const auto serial = kept ? taken.importSerial : HostImportSerial(context, region->begin, static_cast<std::size_t>(bytes), false);
            if (serial != 0) {
                DirtyRanges owed;
                for (const auto& [from, to] : writes) {
                    if (from < region->end && to > region->begin) owed.emplace_back(std::max(from, region->begin), std::min(to, region->end));
                }
                mergeDirtyRanges(owed);
                captureResident(context, region->begin, region->end, region->buffer, serial, region->persistentFrom, kept ? taken.snapshot : nullptr, region->persistentAliasStamp, std::move(owed));
            }
        }
        if (!expected.empty()) {
            auto readback = std::make_shared<Buffer>(context, expected.size(), VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            recorder->Keep(readback, readback->Bytes().size());
            RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            CopyBuffer(context, commands, region->buffer->Handle(), 0, readback->Handle(), 0, bytes);
            RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            recorder->OnComplete([readback, expected = std::move(expected), address, batch] {
                const auto actual = readback->Bytes();
                std::size_t changed = 0;
                for (std::size_t index = 0; index < expected.size(); ++index) {
                    if (expected[index] == actual[index]) continue;
                    ++changed;
                    CaptureTrace::Log("copy-input-byte batch=%llu address=%llx offset=%zu cpu=%02x gpu=%02x", batch, static_cast<unsigned long long>(address), index, std::to_integer<unsigned>(expected[index]), std::to_integer<unsigned>(actual[index]));
                }
                CaptureTrace::Log("copy-input-result batch=%llu address=%llx bytes=%zu changed=%zu", batch, static_cast<unsigned long long>(address), expected.size(), changed);
            });
        }
        if (inputSnapshot == nullptr) recorder->NotePendingRead(region->begin, static_cast<std::size_t>(bytes), Recorder::ReadKind::GpuCopy);
        region->snapshot.clear();
        if (region->deviceLocal) traceStaged(region->begin, region->end, region->atomic);
        if (region->deviceLocal && region->overlay) {
            auto& tallies = ImpliedWriteTallies();
            (region->impliedWrite == ImpliedWrite::Count ? tallies.declaredStaged : tallies.implied[static_cast<std::size_t>(region->impliedWrite)]).Add(region->elements, bytes);
        }
        if (profile) {
            Copies().gpuCopies.fetch_add(1, std::memory_order_relaxed);
            Copies().gpuCopyBytes.fetch_add(bytes, std::memory_order_relaxed);
            if (region->deviceLocal) {
                stagedAny = true;
                Copies().staged.fetch_add(1, std::memory_order_relaxed);
                Copies().stagedInBytes.fetch_add(bytes, std::memory_order_relaxed);
                if (region->atomic) Copies().stagedAtomic.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    std::vector<Region*> shadowed;
    for (auto* region : copies) {
        const auto bytes = static_cast<std::size_t>(region->end - region->begin);
        const bool addressed = addressedChangedCopyBacks(context);
        if (!changedCopyBacks(context) || (addressed && region->buffer->DeviceAddress() == 0) || !WritesOverlap(region->begin, bytes) || (lazy && lazyHeldWith(region->begin, region->end, region->buffer.get()))) {
            region->shadowCopy = nullptr;
            region->residentSnapshot = nullptr;
            continue;
        }
        if (region->residentSnapshot != nullptr) {
            region->shadowCopy = std::move(region->residentSnapshot);
            region->shadowFromResident = true;
            Persistent().residentSnapshots.Add(bytes);
            continue;
        }
        region->shadowFromResident = false;
        if (region->shadowCopy == nullptr) region->shadowCopy = region->releasedShadowCopy.lock();
        if (region->shadowCopy == nullptr) region->shadowCopy = changedCopySnapshot(context, bytes, addressed);
        if (region->shadowCopy == nullptr || (addressed && region->shadowCopy->DeviceAddress() == 0)) {
            region->shadowCopy = nullptr;
            continue;
        }
        shadowed.push_back(region);
    }
    if (!shadowed.empty()) {
        RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        Recorder::CountBarriers(Recorder::CommandClass::StagingIn);
        for (auto* region : shadowed) {
            CopyBuffer(context, commands, region->buffer->Handle(), 0, region->shadowCopy->Handle(), 0, region->end - region->begin);
            recorder->Keep(region->shadowCopy);
            Persistent().snapshotCopies.Add(region->end - region->begin);
        }
    }
    if (stagedAny) reportStaging();
    reportPersistent();
    // The copied bytes are visible to the shaders bound to the buffers, which may also store into
    // them. Every stage: dispatches and draws share this path, and draws run mesh, task and
    // tessellation shaders too (the batch's own barriers around dispatches are as wide).
    const VkAccessFlags stagedAccess = Recorder::ExactCovering(VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, stagedAccess);
    Recorder::CountBarriers(Recorder::CommandClass::StagingIn);
    recorder->MarkCovered(stagedAccess);
    recorder->EndGpuTiming(timing, copiedBytes);
}

namespace {

std::vector<std::pair<std::uint64_t, std::uint64_t>> mergeWrites(std::vector<std::pair<std::uint64_t, std::uint64_t>> writes);

struct AddressStoreTally {
    std::atomic<std::uint64_t> spanBytes{0};
    std::atomic<std::uint64_t> comparedBytes{0};
    std::atomic<std::uint64_t> copiedReferenceBytes{0};
    std::atomic<std::uint64_t> readReferenceBytes{0};
    std::atomic<std::uint64_t> gatheredBytes{0};
    std::atomic<std::uint64_t> spilledBytes{0};
    std::atomic<std::uint64_t> readbackBytes{0};
    std::atomic<std::uint64_t> maskedBytes{0};
};

AddressStoreTally& AddressStoreTallies() {
    static AddressStoreTally tally;
    return tally;
}

}

void GuestBufferMemory::RecordCopyBacks(Recorder& recorder) {
    if (!uploaded || committed) return;
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    // The written ranges, merged: a V# bound twice would otherwise copy the same bytes twice.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> merged;
    bool recording = false;
    VkCommandBuffer commands = VK_NULL_HANDLE;
    auto timing = Recorder::NoTiming;
    std::uint64_t copiedBytes = 0;
    if (!writes.empty()) {
        auto sorted = writes;
        std::sort(sorted.begin(), sorted.end());
        for (const auto& range : sorted) {
            if (!merged.empty() && range.first < merged.back().second) merged.back().second = std::max(merged.back().second, range.second);
            else merged.push_back(range);
        }
    }
    const auto declaredReadbacks = addressStores ? mergeWrites(Pieces(writes.begin(), writes.begin() + static_cast<std::ptrdiff_t>(declaredWrites))) : Pieces{};
    for (const auto& [begin, end] : addressStores ? declaredReadbacks : merged) {
        const auto* found = owner(begin, end);
        if (found == nullptr || found->mirror == nullptr || !found->mirror->heap || !found->mirror->writable || found->mirror->resident == nullptr) continue;
        const auto& region = *found;
        {
            const auto from = begin;
            const auto to = std::min(end, servedEnd(region));
            if (from >= to || std::any_of(heapReadbacks.begin(), heapReadbacks.end(), [&](const auto& entry) { return entry.first == from; })) continue;
            if (!recording) {
                commands = recorder.Commands();
                timing = recorder.BeginGpuTiming(StagingCopyBackKey);
                RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
                Recorder::CountBarriers(Recorder::CommandClass::StagingOut);
                recording = true;
            }
            heapReadbacks.emplace_back(from, region.mirror->resident->RecordReadback(commands, from, to - from));
            recorder.Keep(heapReadbacks.back().second);
            copiedBytes += to - from;
            if (addressStores) AddressStoreTallies().readbackBytes.fetch_add(to - from, std::memory_order_relaxed);
        }
    }
    const bool lazy = persistentVramLazyEnabled();
    const bool unsafeSkip = unsafeNoCopyBackEnabled();
    for (auto& region : regions) {
        if (!region.gpuCopy || region.copiedBack) continue;
        std::optional<DirtyRanges> heldEdges;
        if (unsafeSkip && region.persistentVram && region.deviceLocal && region.buffer != nullptr) {
            std::uint64_t skipped = 0;
            for (const auto& [begin, end] : merged) {
                const auto from = std::max(begin, region.begin);
                const auto to = std::min(end, region.end);
                if (from < to) skipped += to - from;
            }
            if (skipped != 0) noteUnsafeSkippedCopyBack(region.begin, region.end, skipped);
            region.copiedBack = true;
            region.pairedSnapshot = nullptr;
            region.releasedShadowCopy.reset();
            region.shadowFromResident = false;
            region.shadowCopy = nullptr;
            continue;
        }
        if (lazy && region.persistentVram && region.deviceLocal && region.buffer != nullptr && region.end - region.begin >= persistentVramRangeMin()) {
            DirtyRanges owed;
            for (const auto& [begin, end] : merged) {
                const auto from = std::max(begin, region.begin);
                const auto to = std::min(end, region.end);
                if (from < to) owed.emplace_back(from, to);
            }
            const auto snapshot = region.shadowCopy != region.buffer ? region.shadowCopy : nullptr;
            auto trapBegin = region.begin;
            auto trapEnd = region.end;
            DirtyRanges inner;
            DirtyRanges edges;
            if (lazyInnerTraps()) {
                trapBegin = (region.begin + 4095u) & ~std::uint64_t{4095};
                trapEnd = region.end & ~std::uint64_t{4095};
                for (const auto& [from, to] : owed) {
                    if (from < std::min(to, trapBegin)) edges.emplace_back(from, std::min(to, trapBegin));
                    if (std::max(from, trapBegin) < std::min(to, trapEnd)) inner.emplace_back(std::max(from, trapBegin), std::min(to, trapEnd));
                    if (std::max(from, trapEnd) < to) edges.emplace_back(std::max(from, trapEnd), to);
                }
            } else {
                inner = owed;
            }
            if (!inner.empty() && trapBegin < trapEnd && deferLazyCopyBack(context, region.begin, region.end, region.buffer, snapshot, inner, LazyImport{0, region.copySource, region.copySourceBase, region.copySourceAddress}, trapBegin, trapEnd)) {
                if (edges.empty()) {
                    region.copiedBack = true;
                    region.pairedSnapshot = nullptr;
                    region.releasedShadowCopy.reset();
                    region.shadowFromResident = false;
                    region.shadowCopy = nullptr;
                    continue;
                }
                heldEdges = std::move(edges);
            }
        }
        const bool edgesOnly = heldEdges.has_value();
        const bool pairing = !edgesOnly && residentSnapshotPairsEnabled() && region.deviceLocal && region.shadowCopy != nullptr && region.shadowCopy != region.buffer;
        bool paired = pairing;
        bool comparedAny = false;
        std::uint64_t regionCopied = 0;
        for (const auto& [begin, end] : edgesOnly ? *heldEdges : merged) {
            const auto from = std::max(begin, region.begin);
            const auto to = std::min(end, region.end);
            if (from >= to) continue;
            if (!recording) {
                VkAccessFlags covered = 0;
                commands = recorder.Commands(&covered);
                timing = recorder.BeginGpuTiming(StagingCopyBackKey);
                // The shader's stores into the buffer (whichever stage made them) precede the copy.
                constexpr BarrierMask leading{VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT};
                if (!Recorder::ElideCovered(Recorder::CommandClass::StagingOut, leading, covered)) {
                    RecordMemoryBarrier(context, commands, leading.srcStage, leading.dstStage, leading.srcAccess, leading.dstAccess);
                    Recorder::CountBarriers(Recorder::CommandClass::StagingOut);
                }
                recording = true;
            }
            // Exactly the sub-range the shader may write, in place in the import: what the shader
            // would have stored there itself had the range been bindable.
            paired = recordStagedCopyBack(context, recorder, commands, StagedCopyBack{region.buffer, region.shadowCopy, region.copySource, region.copySourceBase, region.copySourceAddress, region.begin, region.end}, from, to, pairing, persistentVramEnabled() && region.persistentVram && persistentVramBlindCopyBacks()) && paired;
            comparedAny = true;
            noteStagingOut(region.begin, region.end, from, to);
            copiedBytes += to - from;
            regionCopied += to - from;
            if (profile) {
                Copies().gpuCopyBacks.fetch_add(1, std::memory_order_relaxed);
                Copies().gpuCopyBackBytes.fetch_add(to - from, std::memory_order_relaxed);
                if (region.deviceLocal) Copies().stagedOutBytes.fetch_add(to - from, std::memory_order_relaxed);
            }
            if (region.deviceLocal) Persistent().copiedBack.Add(to - from);
        }
        // Only once its copies are recorded: a throw above leaves the region counted by
        // HasCopiedWrites, so the caller still registers the CPU write-back that stores the
        // staging bytes, instead of losing the shader's results.
        region.copiedBack = true;
        if (regionCopied != 0 && region.persistentVram && region.deviceLocal && persistentVramObserveEnabled()) noteObservedCopyBack(region.begin, region.end, regionCopied);
        region.pairedSnapshot = paired && comparedAny ? region.shadowCopy : nullptr;
        if (region.shadowFromResident || region.pairedSnapshot != nullptr || edgesOnly) region.releasedShadowCopy.reset();
        else region.releasedShadowCopy = region.shadowCopy;
        region.shadowFromResident = false;
        region.shadowCopy = nullptr;
    }
    if (lazy) flushLazyOverBudget(recorder, recording ? commands : VK_NULL_HANDLE);
    if (!recording) return;
    if (Recorder::BarrierValidate()) recorder.NoteAccess(Recorder::CommandClass::StagingOut, Recorder::Access{{}, merged, {}, VK_PIPELINE_STAGE_TRANSFER_BIT});
    // As a GPU label store or fill: visible to everything recorded after (shaders, transfers, an
    // indirect dispatch's arguments) and to the host once the batch completed; the caller's
    // pending-write note makes CPU readers wait for that.
    constexpr VkAccessFlags copiedAccess = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_HOST_READ_BIT;
    RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, copiedAccess);
    Recorder::CountBarriers(Recorder::CommandClass::StagingOut);
    recorder.MarkCovered(copiedAccess);
    recorder.EndGpuTiming(timing, copiedBytes);
}

VkDescriptorBufferInfo GuestBufferMemory::Descriptor(std::uint64_t address, std::size_t bytes, std::uint32_t& adjustment) const {
    Require(uploaded && !committed, "guest GPU memory is not available");
    Require(bytes != 0 && bytes <= std::numeric_limits<std::uint64_t>::max() - address, "invalid guest buffer view");
    const auto* found = owner(address, address + bytes);
    Require(found != nullptr, "guest buffer has no GPU owner");
    const auto& region = *found;
    const auto describe = [&](const char* what) {
        char text[256];
        std::snprintf(text, sizeof(text), "guest buffer view 0x%llx+0x%llx %s its GPU owner 0x%llx-0x%llx (buffer %d, direct %d, mirror %d)", static_cast<unsigned long long>(address), static_cast<unsigned long long>(bytes), what, static_cast<unsigned long long>(region.begin), static_cast<unsigned long long>(region.end), region.buffer != nullptr, region.direct != nullptr, region.mirror != nullptr);
        return std::string(text);
    };
    if (!(address >= region.begin && address + bytes <= region.end && (region.buffer != nullptr || region.direct != nullptr || region.mirror != nullptr))) Require(false, describe("exceeds"));
    const auto base = region.direct != nullptr ? region.direct->base - region.direct->lead : region.mirror != nullptr ? mirrorStart(*region.mirror) : region.begin;
    const auto offset = address - base;
    Require(context.limits.minStorageBufferOffsetAlignment != 0, "no storage buffer offset alignment");
    Require(base % 4 == 0, "a guest buffer view in a GPU owner that does not start at a DWORD boundary is not implemented");
    adjustment = static_cast<std::uint32_t>(offset % std::max<VkDeviceSize>(context.limits.minStorageBufferOffsetAlignment, 4));
    auto range = ViewBytes(bytes, adjustment);
    const auto end = region.direct != nullptr ? region.direct->base + region.direct->bytes : servedEnd(region);
    const bool cut = (region.direct == nullptr || region.runCut) && end < region.end;
    if (cut) {
        Require(address - adjustment < end, "guest buffer view starts past its copy");
        range = std::min<std::uint64_t>(range, end - (address - adjustment));
    }
    if (bytes <= context.limits.maxStorageBufferRange) range = std::min<std::uint64_t>(range, context.limits.maxStorageBufferRange & ~std::uint64_t{3});
    if (address - adjustment + range > end) Require(false, describe("rounded up to its view range exceeds"));
    Require(range <= context.limits.maxStorageBufferRange, "guest buffer view exceeds descriptor range limit");
    const auto handle = region.direct != nullptr ? region.direct->buffer : region.mirror != nullptr ? mirrorHandle(*region.mirror) : region.buffer->Handle();
    return {handle, offset - adjustment, range};
}

std::uint64_t GuestBufferMemory::ViewBytes(std::uint64_t bytes, std::uint32_t adjustment) {
    if (adjustment % 4 == 0) return bytes + adjustment;
    const auto dwords = adjustment / 4 + bytes / 4 + (adjustment % 4 + bytes % 4 + 3) / 4;
    Require(dwords <= std::numeric_limits<std::uint64_t>::max() / 4, "guest buffer view range overflow");
    return 4 * dwords;
}

ShaderRecompiler::BdaAbi::Range GuestBufferMemory::addressRange(const Region& region) {
    Require(region.buffer != nullptr || region.direct != nullptr || region.mirror != nullptr, "incomplete guest GPU upload");
    const auto address = region.direct != nullptr ? region.direct->address + (region.begin - region.direct->base) : region.mirror != nullptr ? mirrorAddress(*region.mirror) + (region.begin - region.mirror->base) : region.buffer->DeviceAddress();
    Require(region.end - region.begin <= std::numeric_limits<std::uint64_t>::max() - address, "GPU address range overflow");
    const bool shadowWritable = region.direct == nullptr && region.mirror == nullptr && region.overlay && region.persistentVram && region.gpuCopy && region.deviceLocal;
    const auto permissions = ShaderRecompiler::BdaAbi::Read | (addressWritable(region) || shadowWritable ? ShaderRecompiler::BdaAbi::Write : 0u);
    return {region.begin, region.direct != nullptr ? inPlaceEnd(region) : servedEnd(region), address, permissions, 0};
}

std::uint64_t GuestBufferMemory::servedEnd(const Region& region) {
    if (region.mirror != nullptr) return std::min(region.end, region.mirror->base + region.mirror->bytes);
    return region.bufferEnd != 0 ? region.bufferEnd : region.end;
}

namespace {

using AddressRange = ShaderRecompiler::BdaAbi::Range;

void AppendFrom(const AddressRange& range, std::uint64_t begin, std::uint64_t end, std::vector<AddressRange>& result) {
    if (begin >= end) return;
    auto part = range;
    part.begin = begin;
    part.end = end;
    part.deviceAddress += begin - range.begin;
    result.push_back(part);
}

void AppendDisjoint(const std::vector<AddressRange>& ranges, std::vector<AddressRange>& result) {
    std::uint64_t reached = 0;
    for (const auto& range : ranges) {
        AppendFrom(range, std::max(range.begin, reached), range.end, result);
        reached = std::max(reached, range.end);
    }
}

void AppendUncovered(const std::vector<AddressRange>& ranges, const std::vector<AddressRange>& covering, std::vector<AddressRange>& result) {
    for (const auto& range : ranges) {
        auto cursor = range.begin;
        auto cover = std::partition_point(covering.begin(), covering.end(), [&](const AddressRange& candidate) { return candidate.end <= range.begin; });
        for (; cover != covering.end() && cover->begin < range.end && cursor < range.end; ++cover) {
            AppendFrom(range, cursor, std::min(cover->begin, range.end), result);
            cursor = std::max(cursor, cover->end);
        }
        AppendFrom(range, cursor, range.end, result);
    }
}

std::vector<AddressRange> MergeByBegin(const std::vector<AddressRange>& left, const std::vector<AddressRange>& right) {
    std::vector<AddressRange> merged;
    merged.reserve(left.size() + right.size());
    std::merge(left.begin(), left.end(), right.begin(), right.end(), std::back_inserter(merged), [](const AddressRange& first, const AddressRange& second) { return first.begin < second.begin; });
    return merged;
}

}

std::vector<ShaderRecompiler::BdaAbi::Range> GuestBufferMemory::AddressRanges() const {
    auto ranges = inPlaceAddressRanges();
    if (coherentReads.empty()) return deviceHeaps(narrowStores(std::move(ranges)));
    std::vector<ShaderRecompiler::BdaAbi::Range> result;
    result.reserve(ranges.size() + coherentReads.size() * 2u);
    std::size_t first = 0;
    for (const auto& range : ranges) {
        while (first < coherentReads.size() && coherentReads[first].end <= range.begin) ++first;
        auto cursor = range.begin;
        for (auto index = first; index < coherentReads.size() && coherentReads[index].begin < range.end; ++index) {
            const auto& read = coherentReads[index];
            if (range.deviceAddress - range.begin != read.importDelta) continue;
            const auto from = std::max(cursor, read.begin);
            const auto to = std::min(range.end, read.end);
            if (from >= to) continue;
            AppendFrom(range, cursor, from, result);
            auto part = range;
            part.begin = from;
            part.end = to;
            part.deviceAddress = read.mirror + (from - read.begin);
            part.permissions &= ~ShaderRecompiler::BdaAbi::Write;
            result.push_back(part);
            cursor = to;
        }
        AppendFrom(range, cursor, range.end, result);
    }
    return deviceHeaps(narrowStores(std::move(result)));
}

namespace {

using FenceSpans = std::vector<std::pair<std::uint64_t, std::uint64_t>>;

FenceSpans MergedSpans(FenceSpans spans) {
    std::erase_if(spans, [](const auto& span) { return span.second <= span.first; });
    std::sort(spans.begin(), spans.end());
    FenceSpans merged;
    merged.reserve(spans.size());
    for (const auto& span : spans) {
        if (!merged.empty() && span.first <= merged.back().second) merged.back().second = std::max(merged.back().second, span.second);
        else merged.push_back(span);
    }
    return merged;
}

FenceSpans SubtractSpans(const FenceSpans& from, const FenceSpans& cut) {
    FenceSpans result;
    result.reserve(from.size());
    for (const auto& [begin, end] : from) {
        auto cursor = begin;
        auto piece = std::partition_point(cut.begin(), cut.end(), [&](const auto& candidate) { return candidate.second <= begin; });
        for (; piece != cut.end() && piece->first < end && cursor < end; ++piece) {
            if (piece->first > cursor) result.emplace_back(cursor, piece->first);
            cursor = std::max(cursor, piece->second);
        }
        if (cursor < end) result.emplace_back(cursor, end);
    }
    return result;
}

FenceSpans IntersectSpans(const FenceSpans& left, const FenceSpans& right) {
    FenceSpans result;
    auto other = right.begin();
    for (const auto& [begin, end] : left) {
        while (other != right.end() && other->second <= begin) ++other;
        for (auto at = other; at != right.end() && at->first < end; ++at) {
            const auto from = std::max(begin, at->first);
            const auto to = std::min(end, at->second);
            if (from < to) result.emplace_back(from, to);
        }
    }
    return result;
}

}

namespace {

enum class Backing : std::uint8_t { Import, ImportDeviceLocal, Staged, HostCopy, ResidentMirror, HostMirror, PageCopy, Other, Count };
constexpr std::size_t BackingCount = static_cast<std::size_t>(Backing::Count);
constexpr std::array<const char*, BackingCount> BackingNames{"import", "import-vram", "staged-vram", "host-copy", "mirror-vram", "mirror-host", "page-copy-vram", "other"};

struct BackingBytes {
    std::array<std::array<std::uint64_t, 2>, BackingCount> descriptor{};
    std::array<std::array<std::uint64_t, 2>, BackingCount> table{};
};

struct ProgramBacking {
    std::uint64_t dispatches = 0;
    std::uint64_t addressBased = 0;
    BackingBytes bytes;
};

struct BackingStats {
    AgcDriver::Mutex mutex;
    std::map<std::uint64_t, ProgramBacking> programs;
    std::int64_t lastReportMs = 0;
    std::uint64_t reports = 0;
};

BackingStats& Backings() {
    static BackingStats stats;
    return stats;
}

bool backingProfiled() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_PROFILE_BACKING");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    return enabled;
}

std::string backingCells(const std::array<std::array<std::uint64_t, 2>, BackingCount>& bytes, std::size_t written, std::uint64_t dispatches) {
    std::string text;
    char piece[64];
    for (std::size_t kind = 0; kind < BackingCount; ++kind) {
        std::snprintf(piece, sizeof(piece), "%s%s %.0f", kind == 0 ? "" : " ", BackingNames[kind], static_cast<double>(bytes[kind][written]) / 1024.0 / static_cast<double>(std::max<std::uint64_t>(dispatches, 1)));
        text += piece;
    }
    return text;
}

void reportBackings(BackingStats& stats) {
    ++stats.reports;
    std::vector<std::pair<std::uint64_t, const ProgramBacking*>> sorted;
    sorted.reserve(stats.programs.size());
    for (const auto& [program, totals] : stats.programs) sorted.emplace_back(program, &totals);
    std::sort(sorted.begin(), sorted.end(), [](const auto& left, const auto& right) { return left.second->dispatches > right.second->dispatches; });
    AgcDriver::ProfilePrint_nid_no_patch("[backing] report %llu: %zu programs, cumulative; per dispatch KiB of descriptor-bound ranges and BDA table ranges by backing, read-only (ro) and written (rw)\n", static_cast<unsigned long long>(stats.reports), sorted.size());
    for (const auto& [program, totals] : sorted) {
        const auto count = totals->dispatches;
        AgcDriver::ProfilePrint_nid_no_patch("[backing] report %llu program 0x%llx dispatches %llu address-based %llu | desc ro: %s | desc rw: %s | table ro: %s | table rw: %s\n", static_cast<unsigned long long>(stats.reports), static_cast<unsigned long long>(program), static_cast<unsigned long long>(count), static_cast<unsigned long long>(totals->addressBased), backingCells(totals->bytes.descriptor, 0, count).c_str(), backingCells(totals->bytes.descriptor, 1, count).c_str(), backingCells(totals->bytes.table, 0, count).c_str(), backingCells(totals->bytes.table, 1, count).c_str());
    }
}

}

namespace {

struct DeviceHeap {
    std::shared_ptr<Buffer> buffer;
    std::uint64_t generation = 0;
    std::uint64_t refreshedBatch = 0;
};

struct DeviceHeapStats {
    AgcDriver::Mutex mutex;
    VkDevice device = VK_NULL_HANDLE;
    std::map<std::pair<std::uint64_t, std::uint64_t>, DeviceHeap> heaps;
    std::set<std::pair<std::uint64_t, std::uint64_t>> refused;
    std::uint64_t bytes = 0;
    std::uint64_t refreshes = 0;
    std::uint64_t refreshedBytes = 0;
    std::uint64_t mapped = 0;
    std::uint64_t kept = 0;
    std::int64_t lastReportMs = 0;
};

DeviceHeapStats& DeviceHeaps() {
    static DeviceHeapStats stats;
    return stats;
}

std::uint64_t deviceHeapLimit() {
    static const std::uint64_t bytes = [] {
        const char* value = std::getenv("APS5_UNSAFE_DEVICE_HEAPS_MIB");
        return (value != nullptr ? std::strtoull(value, nullptr, 10) : 12288ull) << 20u;
    }();
    return bytes;
}

}

std::vector<ShaderRecompiler::BdaAbi::Range> GuestBufferMemory::deviceHeaps(std::vector<ShaderRecompiler::BdaAbi::Range> ranges) const {
    if (!unsafeDeviceHeaps()) return ranges;
    auto* recorder = Recorder::Active();
    if (recorder == nullptr || recorder->Device() != context.device) return ranges;
    auto& stats = DeviceHeaps();
    std::lock_guard lock(stats.mutex);
    if (stats.device != context.device) {
        stats.heaps.clear();
        stats.refused.clear();
        stats.bytes = 0;
        stats.device = context.device;
    }
    const auto batch = recorder->OpenSerial();
    VkCommandBuffer commands = VK_NULL_HANDLE;
    const auto open = [&] {
        if (commands != VK_NULL_HANDLE) return;
        if (recorder->RunOpen()) static_cast<void>(recorder->Commands());
        commands = recorder->Commands();
        RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    };
    for (auto& range : ranges) {
        if (range.end <= range.begin) continue;
        const auto* region = owner(range.begin, range.begin + 1);
        if (region == nullptr || region->direct == nullptr || region->begin > range.begin || region->end < range.end || HostImportDeviceLocal(context, *region->direct)) {
            ++stats.kept;
            continue;
        }
        const auto& import = *region->direct;
        if (range.deviceAddress - range.begin != import.address - import.base) {
            ++stats.kept;
            continue;
        }
        const auto start = HostImportBufferStart(import);
        const auto bytes = import.lead + import.bytes;
        const auto key = std::pair{start.guest, bytes};
        auto found = stats.heaps.find(key);
        if (found == stats.heaps.end()) {
            if (stats.refused.contains(key) || stats.bytes + bytes > deviceHeapLimit()) {
                stats.refused.insert(key);
                ++stats.kept;
                continue;
            }
            std::shared_ptr<Buffer> buffer;
            try {
                buffer = Buffer::WithinDeviceLocalHeadroom(context, static_cast<std::size_t>(bytes), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
            } catch (const std::exception& error) {
                std::fprintf(stderr, "[device-heaps] device copy of 0x%llx+0x%llx refused: %s\n", static_cast<unsigned long long>(start.guest), static_cast<unsigned long long>(bytes), error.what());
            }
            if (buffer == nullptr || buffer->DeviceAddress() == 0) {
                stats.refused.insert(key);
                ++stats.kept;
                continue;
            }
            open();
            const auto generation = GuestMemory::CollectWrites(import.base, static_cast<std::size_t>(import.bytes));
            CopyBuffer(context, commands, import.buffer, 0, buffer->Handle(), 0, bytes);
            stats.bytes += bytes;
            found = stats.heaps.emplace(key, DeviceHeap{std::move(buffer), generation, batch}).first;
            std::fprintf(stderr, "[device-heaps] device copy of 0x%llx+0x%llx made (%.0f MiB in device heaps)\n", static_cast<unsigned long long>(start.guest), static_cast<unsigned long long>(bytes), static_cast<double>(stats.bytes) / 1048576.0);
        } else if (found->second.refreshedBatch != batch && found->second.generation != 0) {
            found->second.refreshedBatch = batch;
            const auto generation = GuestMemory::CollectWrites(import.base, static_cast<std::size_t>(import.bytes));
            DirtyRanges dirty;
            std::uint64_t blocks = 0;
            if (!GuestMemory::UnchangedSince(import.base, static_cast<std::size_t>(import.bytes), found->second.generation) && cpuDirtyBlocks(import.base, import.base + import.bytes, found->second.generation, dirty, blocks) && !dirty.empty()) {
                open();
                for (const auto& [from, to] : dirty) {
                    CopyBuffer(context, commands, import.buffer, from - start.guest, found->second.buffer->Handle(), from - start.guest, to - from);
                    stats.refreshedBytes += to - from;
                }
                ++stats.refreshes;
            }
            found->second.generation = generation;
        }
        range.deviceAddress = found->second.buffer->DeviceAddress() + (range.begin - start.guest);
        ++stats.mapped;
    }
    if (commands != VK_NULL_HANDLE) RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    const auto nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    if (nowMs - stats.lastReportMs >= 10000) {
        stats.lastReportMs = nowMs;
        AgcDriver::ProfilePrint_nid_no_patch("[device-heaps] %zu device copies, %.0f MiB, %zu refused; ranges mapped %llu, kept %llu; refreshes %llu, %.0f MiB refreshed (cumulative)\n", stats.heaps.size(), static_cast<double>(stats.bytes) / 1048576.0, stats.refused.size(), static_cast<unsigned long long>(stats.mapped), static_cast<unsigned long long>(stats.kept), static_cast<unsigned long long>(stats.refreshes), static_cast<double>(stats.refreshedBytes) / 1048576.0);
    }
    return ranges;
}

void GuestBufferMemory::ProfileBacking(std::uint64_t program) const {
    if (!backingProfiled() || program == 0 || !uploaded || committed) return;
    const auto classify = [&](const Region& region) {
        if (region.mirror != nullptr) return region.mirror->resident != nullptr ? Backing::ResidentMirror : Backing::HostMirror;
        if (region.direct != nullptr) return HostImportDeviceLocal(context, *region.direct) ? Backing::ImportDeviceLocal : Backing::Import;
        if (region.buffer != nullptr) return region.gpuCopy && region.deviceLocal ? Backing::Staged : Backing::HostCopy;
        return Backing::Other;
    };
    BackingBytes use;
    const auto walk = [&](std::uint64_t begin, std::uint64_t end, const auto& add) {
        auto cursor = begin;
        while (cursor < end) {
            const auto* region = owner(cursor, cursor + 1);
            if (region == nullptr || region->end <= cursor || region->begin > cursor) {
                add(Backing::Other, end - cursor);
                return;
            }
            const auto piece = std::min(end, region->end);
            add(classify(*region), piece - cursor);
            cursor = piece;
        }
    };
    const auto writtenSpans = MergedSpans(writes);
    const auto readSpans = SubtractSpans(MergedSpans(reads), writtenSpans);
    for (const auto& [begin, end] : readSpans) walk(begin, end, [&](Backing kind, std::uint64_t bytes) { use.descriptor[static_cast<std::size_t>(kind)][0] += bytes; });
    for (const auto& [begin, end] : writtenSpans) walk(begin, end, [&](Backing kind, std::uint64_t bytes) { use.descriptor[static_cast<std::size_t>(kind)][1] += bytes; });
    const bool addressBased = HoldsLease();
    if (addressBased) {
        for (const auto& range : AddressRanges()) {
            if (range.end <= range.begin) continue;
            const std::size_t written = (range.permissions & ShaderRecompiler::BdaAbi::Write) != 0u ? 1u : 0u;
            const bool paged = std::any_of(coherentReads.begin(), coherentReads.end(), [&](const CoherentRead& read) { return range.begin >= read.begin && range.begin < read.end && range.deviceAddress - range.begin == read.mirror - read.begin; });
            if (paged) {
                use.table[static_cast<std::size_t>(Backing::PageCopy)][written] += range.end - range.begin;
                continue;
            }
            walk(range.begin, range.end, [&](Backing kind, std::uint64_t bytes) { use.table[static_cast<std::size_t>(kind)][written] += bytes; });
        }
    }
    auto& stats = Backings();
    std::lock_guard lock(stats.mutex);
    auto& totals = stats.programs[program];
    ++totals.dispatches;
    if (addressBased) ++totals.addressBased;
    for (std::size_t kind = 0; kind < BackingCount; ++kind) {
        for (std::size_t written = 0; written < 2; ++written) {
            totals.bytes.descriptor[kind][written] += use.descriptor[kind][written];
            totals.bytes.table[kind][written] += use.table[kind][written];
        }
    }
    const auto nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    if (stats.lastReportMs == 0) stats.lastReportMs = nowMs;
    if (nowMs - stats.lastReportMs >= 20000) {
        stats.lastReportMs = nowMs;
        reportBackings(stats);
    }
}

std::vector<ShaderRecompiler::BdaAbi::Range> GuestBufferMemory::narrowStores(std::vector<ShaderRecompiler::BdaAbi::Range> ranges) const {
    const bool windowed = storeWindow.has_value() && !storeBlocked.empty();
    if (!windowed && storeFence.empty()) return ranges;
    FenceSpans joined;
    if (windowed && !storeFence.empty()) {
        joined = storeBlocked;
        joined.insert(joined.end(), storeFence.begin(), storeFence.end());
        joined = MergedSpans(std::move(joined));
    }
    const auto& blockedSpans = storeFence.empty() ? storeBlocked : windowed ? joined : storeFence;
    std::vector<ShaderRecompiler::BdaAbi::Range> result;
    result.reserve(ranges.size() + blockedSpans.size() * 2u);
    for (const auto& range : ranges) {
        if ((range.permissions & ShaderRecompiler::BdaAbi::Write) == 0u) {
            result.push_back(range);
            continue;
        }
        auto cursor = range.begin;
        auto blocked = std::partition_point(blockedSpans.begin(), blockedSpans.end(), [&](const auto& candidate) { return candidate.second <= range.begin; });
        for (; blocked != blockedSpans.end() && blocked->first < range.end; ++blocked) {
            const auto from = std::max(cursor, blocked->first);
            const auto to = std::min(range.end, blocked->second);
            if (from >= to) continue;
            AppendFrom(range, cursor, from, result);
            auto part = range;
            part.begin = from;
            part.end = to;
            part.deviceAddress += from - range.begin;
            part.permissions &= ~ShaderRecompiler::BdaAbi::Write;
            result.push_back(part);
            cursor = to;
        }
        AppendFrom(range, cursor, range.end, result);
    }
    return result;
}

std::vector<ShaderRecompiler::BdaAbi::Range> GuestBufferMemory::inPlaceAddressRanges() const {
    Require(uploaded && !committed, "guest GPU address ranges are not available");
    std::vector<ShaderRecompiler::BdaAbi::Range> result;
    if (space != nullptr) {
        std::vector<ShaderRecompiler::BdaAbi::Range> own;
        std::vector<ShaderRecompiler::BdaAbi::Range> overlays;
        own.reserve(regions.size());
        for (const auto& region : regions) (region.overlay ? overlays : own).push_back(addressRange(region));
        std::vector<ShaderRecompiler::BdaAbi::Range> uncovered;
        uncovered.reserve(own.size());
        AppendUncovered(own, *space->ranges, uncovered);
        result = MergeByBegin(*space->ranges, uncovered);
        if (!overlays.empty()) {
            std::sort(overlays.begin(), overlays.end(), [](const auto& left, const auto& right) { return left.begin < right.begin; });
            std::vector<ShaderRecompiler::BdaAbi::Range> cut;
            cut.reserve(result.size() + overlays.size());
            AppendUncovered(result, overlays, cut);
            result = MergeByBegin(cut, overlays);
        }
    } else if (regionsOverlap) {
        std::vector<ShaderRecompiler::BdaAbi::Range> live;
        std::vector<ShaderRecompiler::BdaAbi::Range> copies;
        for (const auto& region : regions) (region.direct != nullptr || region.mirror != nullptr ? live : copies).push_back(addressRange(region));
        std::vector<ShaderRecompiler::BdaAbi::Range> liveParts;
        AppendDisjoint(live, liveParts);
        std::vector<ShaderRecompiler::BdaAbi::Range> copyParts;
        AppendDisjoint(copies, copyParts);
        std::vector<ShaderRecompiler::BdaAbi::Range> uncovered;
        AppendUncovered(copyParts, liveParts, uncovered);
        result = MergeByBegin(liveParts, uncovered);
    } else {
        result.reserve(regions.size());
        for (const auto& region : regions) result.push_back(addressRange(region));
    }
    if (writes.empty()) return result;
    auto sortedWrites = writes;
    std::sort(sortedWrites.begin(), sortedWrites.end());
    std::vector<std::pair<std::uint64_t, std::uint64_t>> intervals;
    for (const auto& interval : sortedWrites) {
        if (!intervals.empty() && interval.first <= intervals.back().second) intervals.back().second = std::max(intervals.back().second, interval.second);
        else intervals.push_back(interval);
    }
    std::vector<ShaderRecompiler::BdaAbi::Range> merged;
    merged.reserve(result.size() + intervals.size() * 2u);
    std::size_t firstWrite = 0;
    for (const auto& range : result) {
        if ((range.permissions & ShaderRecompiler::BdaAbi::Write) != 0u) {
            merged.push_back(range);
            continue;
        }
        while (firstWrite < intervals.size() && intervals[firstWrite].second <= range.begin) ++firstWrite;
        auto cursor = range.begin;
        const auto append = [&](std::uint64_t end, bool written) {
            if (cursor == end) return;
            auto part = range;
            part.begin = cursor;
            part.end = end;
            part.deviceAddress += cursor - range.begin;
            if (written) {
                const auto* region = owner(cursor, end);
                if (region == nullptr || !region->writable || (region->mirror != nullptr && !region->mirror->writable)) {
                    char text[256];
                    std::snprintf(text, sizeof(text), "AGC graphics: runtime buffer write at 0x%llx-0x%llx has no writable GPU owner (%s)", static_cast<unsigned long long>(cursor), static_cast<unsigned long long>(end), region == nullptr ? "no owner" : !region->writable ? "the owner is read-only" : "the owner's mirror is read-only");
                    throw std::runtime_error(text);
                }
                part.permissions |= ShaderRecompiler::BdaAbi::Write;
                if (addressStores && region->mirror != nullptr && region->mirror->heap && region->mirror->resident == nullptr) part.permissions |= ShaderRecompiler::BdaAbi::Masked;
                if (addressStores && region->mirror != nullptr && region->mirror->heap && region->mirror->resident != nullptr) {
                    const auto& resident = *region->mirror->resident;
                    constexpr auto block = ResidentBuffer::BlockBytes;
                    for (auto at = cursor; at < end;) {
                        const bool bound = resident.Block(at) != nullptr;
                        auto next = std::min(end, (at / block + 1) * block);
                        while (next < end && (resident.Block(next) != nullptr) == bound) next = std::min(end, next + block);
                        auto piece = part;
                        piece.begin = at;
                        piece.end = next;
                        piece.deviceAddress = range.deviceAddress + (at - range.begin);
                        if (!bound) piece.permissions |= ShaderRecompiler::BdaAbi::Spill | ShaderRecompiler::BdaAbi::Masked;
                        merged.push_back(piece);
                        at = next;
                    }
                    cursor = end;
                    return;
                }
            }
            merged.push_back(part);
            cursor = end;
        };
        for (auto index = firstWrite; index < intervals.size() && intervals[index].first < range.end; ++index) {
            append(std::max(cursor, intervals[index].first), false);
            append(std::min(range.end, intervals[index].second), true);
        }
        append(range.end, false);
    }
    return merged;
}

std::optional<std::pair<std::uint64_t, std::shared_ptr<const std::vector<ShaderRecompiler::BdaAbi::Range>>>> GuestBufferMemory::TrySnapshotAddressSpace() noexcept {
    try {
        const auto space = Spaces().current.load();
        if (space == nullptr) return std::nullopt;
        return std::make_pair(space->serial, space->ranges);
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<GuestBufferMemory::CachedTable> GuestBufferMemory::CachedAddressTable() const {
    if (space == nullptr || unsafeDeviceHeaps()) return std::nullopt;
    Require(uploaded && !committed, "guest GPU address ranges are not available");
    const bool substituted = !coherentReads.empty();
    const bool windowed = storeWindow.has_value() && !storeBlocked.empty();
    const bool fenced = !storeFence.empty();
    const bool narrowed = windowed || fenced;
    if (writes.empty() && regions.empty() && !substituted && !narrowed) return CachedTable{space->serial, space->ranges.get(), space->ranges};
    if (tableRanges != nullptr) return CachedTable{tableSerial, tableRanges.get(), tableRanges};
    const auto& spaceRanges = *space->ranges;
    const bool inWritable = regions.empty() && std::all_of(writes.begin(), writes.end(), [&](const auto& written) {
        auto at = std::partition_point(spaceRanges.begin(), spaceRanges.end(), [&](const auto& range) { return range.end <= written.first; });
        for (; at != spaceRanges.end() && at->begin < written.second; ++at) {
            if ((at->permissions & ShaderRecompiler::BdaAbi::Write) == 0u) return false;
        }
        return true;
    });
    if (inWritable && !substituted && !narrowed) return CachedTable{space->serial, space->ranges.get(), space->ranges};
    std::vector<ShaderRecompiler::BdaAbi::Range> own;
    own.reserve(regions.size());
    for (const auto& region : regions) own.push_back(addressRange(region));
    auto key = AddressTableKey(writes, own);
    for (auto at = writes.begin() + static_cast<std::ptrdiff_t>(addressStores ? declaredWrites : writes.size()); at != writes.end(); ++at) {
        const auto* region = owner(at->first, at->second);
        if (region != nullptr && region->mirror != nullptr && region->mirror->resident != nullptr) key.insert(key.end(), {at->first, region->mirror->resident->BoundBytes()});
    }
    if (substituted) {
        key.push_back(~std::uint64_t{0});
        for (const auto& read : coherentReads) key.insert(key.end(), {read.begin, read.end, read.mirror, read.importDelta});
    }
    if (windowed) {
        key.push_back(~std::uint64_t{1});
        for (const auto& [begin, end] : *storeWindow) key.insert(key.end(), {begin, end});
    }
    if (fenced) {
        key.push_back(~std::uint64_t{2});
        for (const auto& [begin, end] : storeFence) key.insert(key.end(), {begin, end});
    }
    static const bool verify = std::getenv("APS5_VERIFY_BDA_TABLES") != nullptr;
    const auto adopt = [&] {
        const auto found = space->tables.find(key);
        if (found == space->tables.end()) return false;
        space->tableRecency.splice(space->tableRecency.end(), space->tableRecency, found->second.recent);
        tableSerial = found->second.serial;
        tableRanges = found->second.ranges;
        return true;
    };
    const auto insert = [&](std::shared_ptr<const std::vector<ShaderRecompiler::BdaAbi::Range>> built) {
        tableRanges = std::move(built);
        tableSerial = Spaces().serials.fetch_add(1, std::memory_order_relaxed) + 1;
        if (space->tables.size() >= 64u) {
            space->tables.erase(*space->tableRecency.front());
            space->tableRecency.pop_front();
        }
        const auto inserted = space->tables.emplace(std::move(key), AddressSpace::Table{tableSerial, tableRanges, {}}).first;
        inserted->second.recent = space->tableRecency.insert(space->tableRecency.end(), &inserted->first);
    };
    bool reused = false;
    if (CheapComputePrepare()) {
        {
            std::lock_guard lock(space->tableMutex);
            reused = adopt();
        }
        if (!reused) {
            auto built = std::make_shared<const std::vector<ShaderRecompiler::BdaAbi::Range>>(AddressRanges());
            std::lock_guard lock(space->tableMutex);
            reused = adopt();
            if (!reused) insert(std::move(built));
        }
    } else {
        std::lock_guard lock(space->tableMutex);
        reused = adopt();
        if (!reused) insert(std::make_shared<const std::vector<ShaderRecompiler::BdaAbi::Range>>(AddressRanges()));
    }
    if (reused && verify) {
        const auto built = AddressRanges();
        Require(built.size() == tableRanges->size() && (built.empty() || std::memcmp(built.data(), tableRanges->data(), built.size() * sizeof(built.front())) == 0), "a cached BDA table differs from the ranges of the build that found it");
    }
    return CachedTable{tableSerial, tableRanges.get(), tableRanges};
}

bool GuestBufferMemory::HasCopiedWrites() const {
    for (const auto& [begin, end] : writes) {
        const auto* found = owner(begin, end);
        if (found == nullptr) continue;
        const auto& region = *found;
        if (region.direct != nullptr) continue;
        // A GPU copy whose written sub-ranges were copied back by the GPU lands like a direct
        // write; until RecordCopyBacks ran it still counts (a use without it stores in WriteBack).
        // A staged copy never counts: its use always records the copy-back (AllowDeviceStaging),
        // and nothing could be stored from it by the CPU.
        if (region.gpuCopy && (region.copiedBack || region.deviceLocal)) continue;
        // Writes into a read-only image mirror are never stored (its pages could not take them).
        if (region.mirror != nullptr && !region.mirror->writable) continue;
        return true;
    }
    return false;
}

bool GuestBufferMemory::CopiedWritesOverlap(std::uint64_t address, std::size_t bytes) const {
    if (bytes == 0) return false;
    for (const auto& [begin, end] : writes) {
        if (!(address < end && begin < address + bytes)) continue;
        const auto* found = owner(begin, end);
        if (found == nullptr) continue;
        const auto& region = *found;
        if (region.direct != nullptr) continue;
        if (region.gpuCopy && (region.copiedBack || region.deviceLocal)) continue;
        if (region.mirror != nullptr && !region.mirror->writable) continue;
        return true;
    }
    return false;
}

std::optional<GuestBufferMemory::WrittenCopy> GuestBufferMemory::CopiedWriteSource(std::uint64_t address, std::size_t bytes) const {
    if (!uploaded || committed || bytes == 0 || address > std::numeric_limits<std::uint64_t>::max() - bytes || !CopiedWritesOverlap(address, bytes)) return std::nullopt;
    const auto* found = owner(address, address + bytes);
    if (found == nullptr) return std::nullopt;
    const auto& region = *found;
    if (address < region.begin || address + bytes > servedEnd(region)) return std::nullopt;
    if (region.buffer == nullptr || region.direct != nullptr || region.mirror != nullptr || region.sparse || region.sharedShadow || region.passShadow != nullptr || region.overlay) return std::nullopt;
    if (region.gpuCopy && (region.copiedBack || region.deviceLocal)) return std::nullopt;
    return WrittenCopy{region.buffer, address - region.begin};
}

void GuestBufferMemory::RecordInputSnapshots(const Context& context, VkCommandBuffer commands, std::vector<InputSnapshot>& out, std::uint64_t maxBytes) const {
    static const std::pair<std::uint64_t, std::uint64_t> window = [] {
        const char* text = std::getenv("APS5_TRACE_INPUT_RACE_RANGE");
        if (text == nullptr) return std::pair<std::uint64_t, std::uint64_t>{0, std::numeric_limits<std::uint64_t>::max()};
        char* end = nullptr;
        const auto begin = std::strtoull(text, &end, 16);
        Require(end != text && *end == '-', "APS5_TRACE_INPUT_RACE_RANGE must be <hex begin>-<hex end>");
        char* last = nullptr;
        const auto finish = std::strtoull(end + 1, &last, 16);
        Require(last != end + 1 && *last == '\0' && finish > begin, "APS5_TRACE_INPUT_RACE_RANGE must be <hex begin>-<hex end>");
        return std::pair<std::uint64_t, std::uint64_t>{begin, finish};
    }();
    bool barrier = false;
    for (const auto& region : regions) {
        if (region.end <= window.first || region.begin >= window.second) continue;
        VkBuffer source = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
        if (region.gpuCopy && region.buffer != nullptr) {
            source = region.buffer->Handle();
        } else if (region.direct != nullptr) {
            source = region.direct->buffer;
            offset = HostImportOffset(*region.direct, region.begin);
        }
        if (source == VK_NULL_HANDLE || region.end <= region.begin) continue;
        const auto bytes = std::min<std::uint64_t>((region.end - region.begin) & ~std::uint64_t{3}, maxBytes);
        if (bytes == 0) continue;
        if (!barrier) {
            RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            barrier = true;
        }
        InputSnapshot snapshot;
        snapshot.begin = region.begin;
        snapshot.bytes = bytes;
        snapshot.copied = region.gpuCopy;
        if (GuestMemory::Accessible(reinterpret_cast<const void*>(region.begin), static_cast<std::size_t>(bytes))) {
            snapshot.recorded.resize(static_cast<std::size_t>(bytes));
            std::memcpy(snapshot.recorded.data(), reinterpret_cast<const void*>(region.begin), static_cast<std::size_t>(bytes));
        }
        snapshot.gpu = std::make_shared<Buffer>(context, static_cast<std::size_t>(bytes), VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        CopyBuffer(context, commands, source, offset, snapshot.gpu->Handle(), 0, bytes);
        out.push_back(std::move(snapshot));
    }
    if (barrier) RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

void GuestBufferMemory::RunAccesses(std::vector<std::array<std::uint64_t, 3>>& out) const {
    if (HoldsLease()) out.push_back({0, std::numeric_limits<std::uint64_t>::max(), Recorder::RunAccessWritten});
    for (const auto& region : regions) out.push_back({region.begin, region.end, 0});
    for (const auto& [begin, end] : writes) out.push_back({begin, end, Recorder::RunAccessWritten});
}

void GuestBufferMemory::MarkStagedWrites() const {
    for (const auto& [begin, end] : writes) {
        const auto* found = owner(begin, end);
        if (found != nullptr && found->gpuCopy && found->direct == nullptr) GuestMemory::MarkWritten(begin, static_cast<std::size_t>(end - begin));
    }
}

void GuestBufferMemory::MarkDirectWrites() const {
    for (const auto& [begin, end] : writes) {
        const auto* found = owner(begin, end);
        if (found == nullptr) continue;
        const auto& region = *found;
        if (region.direct != nullptr || (region.gpuCopy && region.copiedBack)) {
            std::uint64_t order = 0;
            static_cast<void>(GuestMemory::MarkPossiblyWritten(begin, static_cast<std::size_t>(end - begin), order));
            directWritesGeneration = std::max(directWritesGeneration, order);
        }
    }
}

namespace {

using ChangedStore = void (*)(std::uint64_t, std::span<const std::byte>, std::span<const std::byte>);

void writeChanged(std::uint64_t address, std::span<const std::byte> current, std::span<const std::byte> original, ChangedStore store, Pieces* stored) {
    if (stored != nullptr) GuestMemory::WriteChanged(address, current, original, *stored);
    else store(address, current, original);
}

Pieces outside(const Pieces& runs, const Pieces& covered) {
    Pieces result;
    auto cover = covered.begin();
    for (auto [begin, end] : runs) {
        while (cover != covered.end() && cover->second <= begin) ++cover;
        for (auto it = cover; it != covered.end() && it->first < end && begin < end; ++it) {
            if (begin < it->first) result.emplace_back(begin, it->first);
            begin = std::max(begin, it->second);
        }
        if (begin < end) result.emplace_back(begin, end);
    }
    return result;
}

void storeChanged(std::uint64_t address, std::span<const std::byte> current, std::span<const std::byte> original, ChangedStore store, Pieces* stored = nullptr) {
    const auto writable = GuestMemory::DescribeCommitted(address, current.size(), true);
    if (writable.whole) {
        writeChanged(address, current, original, store, stored);
        return;
    }
    const auto unchanged = [&](std::uint64_t from, std::uint64_t to) {
        const auto at = static_cast<std::size_t>(from - address);
        if (std::memcmp(current.data() + at, original.data() + at, static_cast<std::size_t>(to - from)) == 0) return;
        char message[192];
        std::snprintf(message, sizeof(message), "the GPU changed guest memory 0x%llx+0x%llx that is not writable (a direct memory page shared by several views; aliased writes are not implemented)", static_cast<unsigned long long>(from), static_cast<unsigned long long>(to - from));
        throw std::runtime_error(message);
    };
    auto cursor = address;
    for (const auto& [first, last] : writable.ranges) {
        if (cursor < first) unchanged(cursor, first);
        const auto at = static_cast<std::size_t>(first - address);
        const auto length = static_cast<std::size_t>(last - first);
        writeChanged(first, current.subspan(at, length), original.subspan(at, length), store, stored);
        cursor = last;
    }
    if (cursor < address + current.size()) unchanged(cursor, address + current.size());
}

void storeSparse(ImageMirror& mirror, std::uint64_t address, std::span<const std::byte> current, std::span<const std::byte> original, Pieces* stored = nullptr) {
    constexpr std::uint64_t block = 65536;
    const auto end = address + current.size();
    const auto forget = [&](std::uint64_t from, std::uint64_t to) {
        const auto at = static_cast<std::size_t>(from - address);
        if (from >= to || std::memcmp(current.data() + at, original.data() + at, static_cast<std::size_t>(to - from)) == 0) return;
        for (auto index = from / block - mirror.base / block; index <= (to - 1) / block - mirror.base / block; ++index) mirror.generations[static_cast<std::size_t>(index)] = 0;
    };
    auto cursor = address;
    for (const auto& [first, last] : GuestMemory::DescribeCommitted(address, current.size(), true).ranges) {
        forget(cursor, first);
        const auto at = static_cast<std::size_t>(first - address);
        const auto length = static_cast<std::size_t>(last - first);
        writeChanged(first, current.subspan(at, length), original.subspan(at, length), GuestMemory::WriteChanged, stored);
        cursor = last;
    }
    forget(cursor, end);
}

std::vector<std::pair<std::uint64_t, std::uint64_t>> mergeWrites(std::vector<std::pair<std::uint64_t, std::uint64_t>> writes) {
    std::sort(writes.begin(), writes.end());
    std::vector<std::pair<std::uint64_t, std::uint64_t>> merged;
    for (const auto& range : writes) {
        if (!merged.empty() && range.first < merged.back().second) merged.back().second = std::max(merged.back().second, range.second);
        else merged.push_back(range);
    }
    return merged;
}


}

AddressStoreStats AddressStoreCounters() {
    const auto& tally = AddressStoreTallies();
    return {tally.spanBytes.load(std::memory_order_relaxed), tally.comparedBytes.load(std::memory_order_relaxed), tally.copiedReferenceBytes.load(std::memory_order_relaxed), tally.readReferenceBytes.load(std::memory_order_relaxed), tally.gatheredBytes.load(std::memory_order_relaxed), tally.spilledBytes.load(std::memory_order_relaxed), tally.readbackBytes.load(std::memory_order_relaxed), tally.maskedBytes.load(std::memory_order_relaxed)};
}

void GuestBufferMemory::NoteAddressStores(std::vector<std::pair<std::uint64_t, std::uint64_t>> pages) {
    storedPages = mergeWrites(std::move(pages));
}

void GuestBufferMemory::NoteStorePages(std::vector<StorePage> pages) {
    std::sort(pages.begin(), pages.end(), [](const StorePage& left, const StorePage& right) { return left.address < right.address; });
    storePageEntries = std::move(pages);
}

std::vector<GuestBufferMemory::StoreSpan> GuestBufferMemory::AddressStoreSpans() const {
    std::vector<StoreSpan> spans;
    if (!addressStores) return spans;
    for (auto at = writes.begin() + static_cast<std::ptrdiff_t>(declaredWrites); at != writes.end(); ++at) {
        const auto* region = owner(at->first, at->second);
        if (region == nullptr || region->mirror == nullptr) continue;
        const auto& mirror = *region->mirror;
        spans.push_back({at->first, at->second, mirrorAddress(mirror) + (at->first - mirror.base), mirror.resident != nullptr});
    }
    std::sort(spans.begin(), spans.end(), [](const StoreSpan& left, const StoreSpan& right) { return left.begin < right.begin; });
    return spans;
}

void GuestBufferMemory::addAddressStoreSpans() {
    if (!addressStores) return;
    declaredWrites = writes.size();
    const auto add = [&](const Region& region) {
        if (region.mirror == nullptr || !region.mirror->heap || !region.mirror->writable || !region.writable) return;
        const auto served = servedEnd(region);
        if (region.begin >= served) return;
        if (!region.mirror->sparse) {
            writes.emplace_back(region.begin, served);
            return;
        }
        for (const auto& [first, last] : clipPieces(region.mirror->committed, region.begin, served)) writes.emplace_back(first, last);
    };
    if (space != nullptr) space->base.VisitMarked([&](std::size_t, const Region& region) { add(region); });
    for (const auto& region : regions) add(region);
}

void GuestBufferMemory::releaseHeapReferences() noexcept {
    for (auto& reference : heapReferences) ReferenceStorage::Shared().Return(std::move(reference.second));
    heapReferences.clear();
    heapReadbacks.clear();
}

namespace {

void refreshResidentRange(ImageMirror& mirror, std::uint64_t begin, std::uint64_t end) {
    constexpr std::uint64_t block = 65536;
    const auto from = std::max(mirror.base, begin / block * block);
    const auto to = std::min(mirror.base + mirror.bytes, (end + block - 1) / block * block);
    if (from >= to) return;
    std::vector<RefreshBlock> blocks;
    appendBlocks(blocks, mirror, from, to - from);
    const auto generation = GuestMemory::CollectWrites(from, static_cast<std::size_t>(to - from));
    for (auto& entry : blocks) entry.generation = generation;
    compareBlocks(blocks);
    StorageTexture::NoteMirrorPublishRefresh();
}

}

void GuestBufferMemory::publishIntoMirrors() {
    if (mirrorPublishes.empty()) return;
    GuestMemory::AssertGpuLockHeld("GuestBufferMemory::publishIntoMirrors");
    auto entries = std::move(mirrorPublishes);
    mirrorPublishes.clear();
    struct Work {
        StorageTexture* image;
        std::shared_ptr<ImageMirror> mirror;
        std::uint64_t begin;
        std::uint64_t end;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    };
    auto& state = Mirrors();
    const auto store = [](std::uint64_t begin, std::size_t bytes) {
        StorageTexture::NoteMirrorPublishFallback(StorageTexture::MirrorFallback::Copied, bytes);
        StorageTexture::FlushPending(begin, bytes, nullptr, "memory access");
    };
    std::vector<std::shared_ptr<ImageMirror>> held(entries.size());
    {
        std::lock_guard lock(state.mutex);
        for (std::size_t index = 0; index < entries.size(); ++index) {
            const auto found = state.entries.find(entries[index].base);
            if (found != state.entries.end() && found->second->serial == entries[index].serial && found->second->listed && found->second->resident != nullptr) held[index] = found->second;
        }
    }
    std::vector<Work> work;
    const auto* active = Recorder::Active();
    const bool recording = active != nullptr && active->Device() == context.device;
    for (std::size_t index = 0; index < entries.size(); ++index) {
        const auto& entry = entries[index];
        if (held[index] == nullptr) {
            store(entry.image->Descriptor().baseAddress, static_cast<std::size_t>(entry.image->GuestBytes()));
            continue;
        }
        auto& mirror = *held[index];
        const auto begin = std::max(entry.image->Descriptor().baseAddress, mirror.base);
        const auto end = std::min(entry.image->Descriptor().baseAddress + entry.image->GuestBytes(), mirror.base + mirror.bytes);
        if (begin >= end) continue;
        const auto bytes = static_cast<std::size_t>(end - begin);
        std::optional<std::vector<std::pair<std::uint64_t, std::uint64_t>>> ranges;
        const bool written = mirror.writable && WritesOverlap(begin, bytes);
        if (!recording) StorageTexture::NoteMirrorPublishFallback(StorageTexture::MirrorFallback::NoRecorder, bytes);
        else if (written) StorageTexture::NoteMirrorPublishFallback(StorageTexture::MirrorFallback::Written, bytes);
        else ranges = entry.image->MirrorPublishRanges(begin, end);
        if (!ranges.has_value() || ranges->empty()) {
            if (!ranges.has_value()) StorageTexture::FlushPending(begin, bytes, nullptr, "memory access");
            if (auto* recorder = Recorder::Active(); recorder != nullptr && recorder->PendingWriteOverlaps(begin, bytes)) {
                Recorder::CountSync(4);
                ++state.syncs;
                recorder->Sync();
            }
            refreshResidentRange(mirror, begin, end);
            continue;
        }
        if (!GuestMemory::UnchangedSince(begin, bytes, entry.since)) refreshResidentRange(mirror, begin, end);
        growResident(mirror, *ranges);
        work.push_back({entry.image.get(), held[index], begin, end, std::move(*ranges)});
    }
    ResidentBuffer::FlushChanged(context);
    for (auto& item : work) {
        std::shared_ptr<ResidentBuffer> resident;
        {
            std::lock_guard lock(state.mutex);
            if (item.mirror->listed) resident = item.mirror->resident;
        }
        if (resident == nullptr) {
            store(item.begin, static_cast<std::size_t>(item.end - item.begin));
            continue;
        }
        const StorageTexture::MirrorTarget target{resident->Handle(), resident->Origin(), item.mirror->serial, resident->UploadSerial(item.begin, item.end), resident};
        if (item.image->MirrorPublishCurrent(target, item.begin, item.end)) continue;
        static_cast<void>(item.image->PublishIntoMirror(target, item.ranges, item.begin, item.end));
    }
}

void GuestBufferMemory::takeHeapReferences() {
    releaseHeapReferences();
    heapReferenceCopies.clear();
    pendingReferenceCopies.clear();
    const bool copied = !Recorder::InCompletion() && Recorder::Active() != nullptr;
    std::uint64_t readBytes = 0;
    for (const auto& [begin, end] : mergeWrites(Pieces(writes.begin(), writes.begin() + static_cast<std::ptrdiff_t>(addressStores ? declaredWrites : writes.size())))) {
        const auto* found = owner(begin, end);
        if (found == nullptr || found->mirror == nullptr || !found->mirror->heap || !found->mirror->writable) continue;
        Require(end <= found->end, "written range exceeds its heap mirror");
        auto& mirror = *found->mirror;
        const auto served = std::min(end, servedEnd(*found));
        if (begin >= served) continue;
        growResident(mirror, {{begin, served}});
        if (mirror.resident != nullptr) continue;
        if (copied) {
            pendingReferenceCopies.emplace_back(begin, served);
            continue;
        }
        const auto size = static_cast<std::size_t>(served - begin);
        auto storage = ReferenceStorage::Shared().Take(size);
        const auto bytes = mirror.buffer->Bytes().subspan(static_cast<std::size_t>(begin - mirror.base), size);
        storage.assign(bytes.begin(), bytes.end());
        heapReferences.emplace_back(begin, std::move(storage));
        readBytes += served - begin;
    }
    if (addressStores) AddressStoreTallies().readReferenceBytes.fetch_add(readBytes, std::memory_order_relaxed);
}

void GuestBufferMemory::recordHeapReferences() {
    if (pendingReferenceCopies.empty()) return;
    auto* recorder = Recorder::Active();
    Require(recorder != nullptr && !Recorder::InCompletion(), "heap mirror reference copies need an active recorder");
    VkAccessFlags covered = 0;
    const auto commands = recorder->Commands(&covered);
    const auto timing = recorder->BeginGpuTiming(StagingCopyBackKey);
    RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    Recorder::CountBarriers(Recorder::CommandClass::StagingOut);
    std::uint64_t copiedBytes = 0;
    for (const auto& [begin, end] : pendingReferenceCopies) {
        const auto& mirror = *owner(begin, end)->mirror;
        const auto bytes = end - begin;
        std::shared_ptr<Buffer> reference;
        if (mirror.resident != nullptr) {
            reference = mirror.resident->RecordReadback(commands, begin, bytes);
        } else {
            reference = std::make_shared<Buffer>(context, static_cast<std::size_t>(bytes), VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            CopyBuffer(context, commands, mirror.buffer->Handle(), begin - mirror.base, reference->Handle(), 0, bytes);
        }
        recorder->Keep(reference, static_cast<std::size_t>(bytes));
        heapReferenceCopies.emplace_back(begin, std::move(reference));
        copiedBytes += bytes;
    }
    pendingReferenceCopies.clear();
    RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
    Recorder::CountBarriers(Recorder::CommandClass::StagingOut);
    recorder->MarkCovered(covered);
    recorder->EndGpuTiming(timing, copiedBytes);
    if (addressStores) AddressStoreTallies().copiedReferenceBytes.fetch_add(copiedBytes, std::memory_order_relaxed);
}

std::span<const std::byte> GuestBufferMemory::heapReference(std::uint64_t begin) {
    if (const auto copied = std::find_if(heapReferenceCopies.begin(), heapReferenceCopies.end(), [&](const auto& entry) { return entry.first == begin; }); copied != heapReferenceCopies.end()) return copied->second->Bytes();
    if (const auto read = std::find_if(heapReferences.begin(), heapReferences.end(), [&](const auto& entry) { return entry.first == begin; }); read != heapReferences.end()) return read->second;
    return {};
}

void GuestBufferMemory::WriteBack() {
    Require(uploaded && !committed, "guest memory cannot be committed twice or before upload");
    const auto merged = mergeWrites(writes);
    const auto declared = addressStores ? mergeWrites(Pieces(writes.begin(), writes.begin() + static_cast<std::ptrdiff_t>(declaredWrites))) : Pieces{};
    const void* lastProfiledRegion = nullptr;
    // The CPU keeps running while the GPU works, so storing whole ranges would roll back its writes to
    // bytes the shader never touched. Only runs that differ from the uploaded copy are stored, and a
    // host copy leaves the bytes the CPU changed since its upload as they are.
    for (const auto& [begin, end] : merged) {
        const auto* found = owner(begin, end);
        Require(found != nullptr, "write-back range has no GPU owner");
        const auto& region = *found;
        const bool storeRuns = addressStores && region.mirror != nullptr && region.mirror->heap && region.mirror->writable;
        Pieces stored;
        Pieces* runs = storeRuns ? &stored : nullptr;
        // Every branch below but the direct, copied-back and staged ones stores from the CPU.
        if (storeRuns) {
            for (const auto& [first, last] : clipPieces(declared, begin, end)) Recorder::NoteWrittenBack(first, static_cast<std::size_t>(last - first));
        } else if (region.direct == nullptr && !(region.gpuCopy && (region.copiedBack || region.deviceLocal)) && !(region.mirror != nullptr && !region.mirror->writable)) {
            Recorder::NoteWrittenBack(begin, static_cast<std::size_t>(end - begin));
        }
        if (region.direct != nullptr) {
            if (traceRefreshMinBytes() != 0 && end - begin >= traceRefreshMinBytes()) std::fprintf(stderr, "[refresh-trace] in-place write-back stamps 0x%llx+0x%llx (region 0x%llx+0x%llx, address-based %d)\n", static_cast<unsigned long long>(begin), static_cast<unsigned long long>(end - begin), static_cast<unsigned long long>(region.begin), static_cast<unsigned long long>(region.end - region.begin), addressStores ? 1 : 0);
            // The GPU wrote imported guest memory directly; page write watching did not see it.
            StorageTexture::StampKeepingNewerResults(begin, static_cast<std::size_t>(end - begin), directWritesGeneration, [&] { return GuestMemory::MarkPossiblyWritten(begin, static_cast<std::size_t>(end - begin)); });
            continue;
        }
        if (region.mirror != nullptr) {
            if (!region.mirror->writable) continue;
            Require(end <= region.end, "write-back range exceeds its GPU owner");
            // The shadow is what the GPU started from; it then takes the mirror's bytes so the next
            // refresh does not mistake the GPU's results for a guest change.
            auto& mirror = *region.mirror;
            const auto offset = static_cast<std::size_t>(begin - mirror.base);
            const auto served = std::min(end, servedEnd(region));
            if (mirror.heap && begin >= served) continue;
            const auto length = static_cast<std::size_t>((mirror.heap ? served : end) - begin);
            if (mirror.heap) {
                auto& tally = AddressStoreTallies();
                if (storeRuns) tally.spanBytes.fetch_add(length, std::memory_order_relaxed);
                const auto store = [&](std::uint64_t first, std::span<const std::byte> current, std::span<const std::byte> original) {
                    if (mirror.sparse) storeSparse(mirror, first, current, original, runs);
                    else storeChanged(first, current, original, GuestMemory::WriteChanged, runs);
                };
                const auto maskedOriginal = [](const StorePage& entry, std::uint64_t at, std::uint64_t first, std::span<const std::byte> current) {
                    std::vector<std::byte> original(current.begin(), current.end());
                    for (std::size_t index = 0; index < current.size(); ++index) {
                        const auto bit = static_cast<std::size_t>(first - at) + index;
                        if (((entry.mask[bit / 32u] >> (bit % 32u)) & 1u) != 0u) original[index] = ~current[index];
                    }
                    return original;
                };
                if (mirror.resident != nullptr) {
                    auto& resident = *mirror.resident;
                    const auto exact = [&](std::uint64_t first, std::span<const std::byte> current) {
                        std::vector<std::byte> original(current.size());
                        resident.Read(first, original);
                        store(first, current, original);
                        resident.Store(first, current);
                        if (storeRuns) tally.comparedBytes.fetch_add(current.size(), std::memory_order_relaxed);
                    };
                    for (const auto& [first, last] : addressStores ? clipPieces(declared, begin, served) : Pieces{{begin, served}}) {
                        const auto readback = std::find_if(heapReadbacks.begin(), heapReadbacks.end(), [&](const auto& entry) { return entry.first <= first && last - entry.first <= entry.second->Bytes().size(); });
                        std::vector<std::byte> current(static_cast<std::size_t>(last - first));
                        if (readback != heapReadbacks.end()) std::memcpy(current.data(), readback->second->Bytes().data() + (first - readback->first), current.size());
                        else resident.ReadDevice(first, current);
                        exact(first, current);
                    }
                    const auto pages = storeRuns && storedPages.has_value() ? clipPieces(*storedPages, begin, served) : Pieces{};
                    constexpr std::uint64_t page = ShaderRecompiler::BdaAbi::StorePageBytes;
                    for (const auto& [from, to] : pages) {
                        for (auto at = from / page * page; at < to; at += page) {
                            const auto first = std::max(at, from);
                            const auto last = std::min(at + page, to);
                            const auto entry = std::lower_bound(storePageEntries.begin(), storePageEntries.end(), at, [](const StorePage& candidate, std::uint64_t address) { return candidate.address < address; });
                            const bool found = entry != storePageEntries.end() && entry->address == at;
                            std::vector<std::byte> current(static_cast<std::size_t>(last - first));
                            if (found) std::memcpy(current.data(), entry->data.data() + (first - at), current.size());
                            if (resident.Block(first) == nullptr) {
                                Require(found, "a page stored through an address into an unbound heap mirror block has no store page");
                                store(first, current, maskedOriginal(*entry, at, first, current));
                                tally.spilledBytes.fetch_add(current.size(), std::memory_order_relaxed);
                                tally.comparedBytes.fetch_add(current.size(), std::memory_order_relaxed);
                                continue;
                            }
                            if (found) {
                                tally.gatheredBytes.fetch_add(current.size(), std::memory_order_relaxed);
                            } else {
                                Require(!Recorder::InCompletion(), "a page stored through an address into a resident heap mirror was not gathered");
                                resident.ReadDevice(first, current);
                                tally.readbackBytes.fetch_add(current.size(), std::memory_order_relaxed);
                            }
                            exact(first, current);
                        }
                    }
                } else {
                    const auto mapped = [&](std::uint64_t first, std::uint64_t last) { return mirror.buffer->Bytes().subspan(static_cast<std::size_t>(first - mirror.base), static_cast<std::size_t>(last - first)); };
                    for (const auto& [first, last] : addressStores ? clipPieces(declared, begin, served) : Pieces{{begin, served}}) {
                        const auto reference = heapReference(first);
                        Require(reference.size() == last - first, "heap mirror write-back has no reference");
                        if (storeRuns) tally.comparedBytes.fetch_add(last - first, std::memory_order_relaxed);
                        store(first, mapped(first, last), reference);
                    }
                    const auto pages = storeRuns && storedPages.has_value() ? clipPieces(*storedPages, begin, served) : Pieces{};
                    constexpr std::uint64_t page = ShaderRecompiler::BdaAbi::StorePageBytes;
                    for (const auto& [from, to] : pages) {
                        for (auto at = from / page * page; at < to; at += page) {
                            const auto first = std::max(at, from);
                            const auto last = std::min(at + page, to);
                            const auto entry = std::lower_bound(storePageEntries.begin(), storePageEntries.end(), at, [](const StorePage& candidate, std::uint64_t address) { return candidate.address < address; });
                            Require(entry != storePageEntries.end() && entry->address == at, "a page stored through an address into a copy-backed heap mirror has no store mask");
                            const auto current = mapped(first, last);
                            store(first, current, maskedOriginal(*entry, at, first, current));
                            tally.maskedBytes.fetch_add(current.size(), std::memory_order_relaxed);
                            tally.comparedBytes.fetch_add(current.size(), std::memory_order_relaxed);
                        }
                    }
                }
                if (runs != nullptr) Recorder::NoteWrittenBack(outside(stored, declared));
                continue;
            }
            const auto current = mirror.buffer->Bytes().subspan(offset, length);
            GuestMemory::WriteChanged(begin, current, std::span<const std::byte>(mirror.shadow).subspan(offset, length));
            std::memcpy(mirror.shadow.data() + offset, current.data(), length);
            continue;
        }
        if (region.gpuCopy) {
            Require(region.buffer != nullptr && end <= region.end, "write-back range exceeds its GPU owner");
            if (region.copiedBack) {
                if (stagingProfileEvery() != 0 && std::exchange(lastProfiledRegion, &region) != &region) noteStagingCompletion(region.begin, region.end);
                // The GPU copied the written sub-range back into the import; page write watching
                // did not see it.
                const auto restamp = StorageTexture::StampKeepingNewerResults(begin, static_cast<std::size_t>(end - begin), directWritesGeneration, [&] { return GuestMemory::MarkPossiblyWritten(begin, static_cast<std::size_t>(end - begin)); });
                if (persistentVramEnabled() && region.persistentVram && region.deviceLocal) notePersistentRestamp(region.begin, region.end, region.buffer.get(), begin, end, restamp);
                continue;
            }
            static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
            if (region.deviceLocal) {
                // A staged region's use recorded no copy-back (it threw before RecordCopyBacks):
                // the results stay in the shadow, which has no mapping to store from; counted
                // once, when the build is destroyed or reused.
                continue;
            }
            // No copy-back was recorded (a synchronous draw): the staging bytes of the written
            // sub-range are stored whole, which is what the copy-back would have done. There is no
            // reference copy to diff against (the copy in never passed through the CPU).
            GuestMemory::Write(begin, region.buffer->Bytes().subspan(static_cast<std::size_t>(begin - region.begin), static_cast<std::size_t>(end - begin)));
            if (profile) Copies().stagingStores.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        Require(region.buffer != nullptr && region.writable && end <= region.end, "write-back range exceeds its GPU owner");
        static const bool traceBig = std::getenv("APS5_TRACE_BIGBUF") != nullptr;
        if (traceBig && end - begin >= (1u << 20u)) std::fprintf(stderr, "[bigbuf] writeback 0x%llx+0x%llx sparse=%d\n", static_cast<unsigned long long>(begin), static_cast<unsigned long long>(end - begin), region.sparse ? 1 : 0);
        if (!region.sparse) {
            const auto first = static_cast<std::size_t>(begin - region.begin);
            const auto length = static_cast<std::size_t>(end - begin);
            storeChanged(begin, region.buffer->Bytes().subspan(first, length), std::span<const std::byte>(region.uploaded).subspan(first, length), GuestMemory::WriteChangedKeepingGuest);
            continue;
        }
        std::size_t packed = 0;
        for (const auto& [first, last] : region.backed) {
            const auto from = std::max(first, begin);
            const auto to = std::min(last, end);
            if (from < to) {
                const auto length = static_cast<std::size_t>(to - from);
                storeChanged(from, region.buffer->Bytes().subspan(static_cast<std::size_t>(from - region.begin), length), std::span<const std::byte>(region.uploaded).subspan(packed + static_cast<std::size_t>(from - first), length), GuestMemory::WriteChangedKeepingGuest);
            }
            packed += static_cast<std::size_t>(last - first);
        }
    }
    committed = true;
    lease.clear();
    leaseSource.reset();
    space.reset();
    releaseHeapReferences();
    heapReferenceCopies.clear();
    storedPages.reset();
    storePageEntries.clear();
}

std::optional<std::vector<std::pair<std::uint64_t, std::uint64_t>>> GuestBufferMemory::DirectRegions(bool own) const {
    if (!uploaded || committed) return std::nullopt;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> result;
    if (space != nullptr && !own) {
        for (const auto& region : space->base) {
            if (region.direct == nullptr && (region.mirror == nullptr || region.mirror->writable || region.mirror->heap)) return std::nullopt;
            result.emplace_back(region.begin, region.end);
        }
    }
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    const bool sameDevice = state.device == context.device;
    for (const auto& region : regions) {
        // A read-only mirror is as fixed as an import: its bytes and VkBuffer never change while its
        // A staged region is keyed by its import like one bound in place: the import is the source
        // of its copy-in and the destination of its copy-back, both recorded per use.
        const bool fixedMirror = region.mirror != nullptr && !region.mirror->writable && !region.mirror->heap;
        const bool staged = region.gpuCopy && region.deviceLocal;
        if (region.direct == nullptr && !fixedMirror && !staged) return std::nullopt;
        if (staged) {
            // A later use copies from `copySource` again, so it must still be the import serving
            // the range (the flush before the copy-in can retire and remake imports): the serial
            // the caller records names the current import, and its buffer must be that one.
            const auto* entry = sameDevice ? findImport(state, region.begin, region.end) : nullptr;
            if (entry == nullptr || entry->buffer != region.copySource) return std::nullopt;
        }
        if (region.direct != nullptr && (!sameDevice || findImport(state, region.begin, region.begin + 1) != region.direct)) return std::nullopt;
        result.emplace_back(region.begin, inPlaceEnd(region));
    }
    return result;
}

std::vector<GuestBufferMemory::CutRegion> GuestBufferMemory::CutRegions() const {
    std::vector<CutRegion> result;
    if (!uploaded || committed) return result;
    for (const auto& region : regions) {
        if (region.direct == nullptr || !region.runCut) continue;
        result.push_back({region.begin, region.end, inPlaceEnd(region)});
    }
    return result;
}

std::uint64_t GuestBufferMemory::inPlaceEnd(const Region& region) {
    return region.direct != nullptr && region.runCut ? std::min(region.end, region.direct->base + region.direct->bytes) : region.end;
}

bool GuestBufferMemory::addressWritable(const Region& region) {
    return region.direct != nullptr && region.writable;
}

void GuestBufferMemory::InPlaceReads(std::vector<std::pair<std::uint64_t, std::uint64_t>>& result) const {
    result.clear();
    if (!uploaded || committed) return;
    if (space != nullptr) {
        for (const auto& region : space->base) {
            if (region.direct != nullptr) result.emplace_back(region.begin, region.end);
        }
    }
    for (const auto& region : regions) {
        if (region.direct != nullptr) result.emplace_back(region.begin, inPlaceEnd(region));
    }
}

std::vector<std::pair<std::uint64_t, std::uint64_t>> GuestBufferMemory::InPlaceReads() const {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> result;
    InPlaceReads(result);
    return result;
}

std::optional<GuestBufferMemory::SplitReads> GuestBufferMemory::SplitInPlaceReads() const {
    if (!uploaded || committed || space == nullptr || space->directReads == nullptr) return std::nullopt;
    SplitReads split{space->directReads, {}};
    for (const auto& region : regions) {
        if (region.direct != nullptr) split.own.emplace_back(region.begin, region.end);
    }
    return split;
}

bool GuestBufferMemory::InPlaceReadsOverlap(std::uint64_t address, std::size_t bytes) const {
    if (!uploaded || committed) return false;
    const auto end = address + bytes;
    const auto overlaps = [&](const auto& region, std::uint64_t regionEnd) { return region.direct != nullptr && address < regionEnd && region.begin < end; };
    if (space != nullptr && std::any_of(space->base.begin(), space->base.end(), [&](const auto& region) { return overlaps(region, region.end); })) return true;
    return std::any_of(regions.begin(), regions.end(), [&](const auto& region) { return overlaps(region, inPlaceEnd(region)); });
}

void GuestBufferMemory::DeviceReads(std::vector<std::pair<std::uint64_t, std::uint64_t>>& result) const {
    result.clear();
    if (!uploaded || committed) return;
    if (space != nullptr) {
        for (const auto& region : space->base) {
            if (region.direct != nullptr || region.mirror != nullptr) result.emplace_back(region.begin, region.end);
        }
    }
    for (const auto& region : regions) {
        if (region.direct != nullptr || region.mirror != nullptr) result.emplace_back(region.begin, region.end);
    }
}

std::vector<std::pair<std::uint64_t, std::uint64_t>> GuestBufferMemory::DeviceReads() const {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> result;
    DeviceReads(result);
    return result;
}

void GuestBufferMemory::AddressStores(std::vector<std::pair<std::uint64_t, std::uint64_t>>& result) const {
    reachRanges(result);
    if (!storeWindow.has_value()) return;
    const auto& window = *storeWindow;
    std::erase_if(result, [&](const auto& range) {
        const auto run = std::partition_point(window.begin(), window.end(), [&](const auto& candidate) { return candidate.second < range.second; });
        return run == window.end() || run->first > range.first;
    });
}

bool GuestBufferMemory::NarrowAddressStores(std::span<const std::uint64_t> bases, std::string* outside) {
    Require(uploaded && !committed, "guest GPU address ranges are not available");
    std::vector<std::pair<std::uint64_t, std::uint64_t>> reach;
    reachRanges(reach);
    std::erase_if(reach, [](const auto& range) { return range.second <= range.first; });
    std::sort(reach.begin(), reach.end());
    std::vector<std::pair<std::uint64_t, std::uint64_t>> runs;
    for (const auto& range : reach) {
        if (!runs.empty() && range.first <= runs.back().second) runs.back().second = std::max(runs.back().second, range.second);
        else runs.push_back(range);
    }
    std::vector<bool> reached(runs.size(), false);
    for (const auto base : bases) {
        const auto run = std::partition_point(runs.begin(), runs.end(), [&](const auto& candidate) { return candidate.second < base; });
        if (run == runs.end() || run->first > base) {
            if (outside != nullptr) {
                const auto text = [](const auto& range) {
                    char span[48];
                    std::snprintf(span, sizeof(span), "0x%llx-0x%llx", static_cast<unsigned long long>(range.first), static_cast<unsigned long long>(range.second));
                    return std::string(span);
                };
                char head[64];
                std::snprintf(head, sizeof(head), "base 0x%llx in no run (", static_cast<unsigned long long>(base));
                *outside = head;
                *outside += "previous " + (run == runs.begin() ? std::string("none") : text(*std::prev(run)));
                *outside += ", next " + (run == runs.end() ? std::string("none") : text(*run));
                *outside += ", " + std::to_string(runs.size()) + " runs) of bases {";
                for (std::size_t index = 0; index < bases.size() && index < 8u; ++index) {
                    char item[24];
                    std::snprintf(item, sizeof(item), "%s0x%llx", index == 0 ? "" : ", ", static_cast<unsigned long long>(bases[index]));
                    *outside += item;
                }
                *outside += bases.size() > 8u ? ", ...}" : "}";
            }
            return false;
        }
        reached[static_cast<std::size_t>(run - runs.begin())] = true;
    }
    auto declared = writes;
    std::sort(declared.begin(), declared.end());
    std::vector<std::pair<std::uint64_t, std::uint64_t>> covered;
    for (const auto& interval : declared) {
        if (!covered.empty() && interval.first <= covered.back().second) covered.back().second = std::max(covered.back().second, interval.second);
        else covered.push_back(interval);
    }
    std::vector<std::pair<std::uint64_t, std::uint64_t>> window;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> blocked;
    for (std::size_t index = 0; index < runs.size(); ++index) {
        const auto& run = runs[index];
        if (reached[index]) {
            window.push_back(run);
            continue;
        }
        auto cursor = run.first;
        auto cover = std::partition_point(covered.begin(), covered.end(), [&](const auto& candidate) { return candidate.second <= run.first; });
        for (; cover != covered.end() && cover->first < run.second; ++cover) {
            if (cover->first > cursor) blocked.emplace_back(cursor, cover->first);
            cursor = std::max(cursor, cover->second);
        }
        if (cursor < run.second) blocked.emplace_back(cursor, run.second);
    }
    storeWindow = std::move(window);
    storeBlocked = std::move(blocked);
    tableRanges.reset();
    tableSerial = 0;
    return true;
}

void GuestBufferMemory::SplitByStoreWindow(std::span<const std::pair<std::uint64_t, std::uint64_t>> ranges, std::vector<std::pair<std::uint64_t, std::uint64_t>>& inside, std::vector<std::pair<std::uint64_t, std::uint64_t>>& outside) const {
    inside.clear();
    outside.clear();
    if (!storeWindow.has_value()) {
        inside.assign(ranges.begin(), ranges.end());
        return;
    }
    const auto& window = *storeWindow;
    for (const auto& [begin, end] : ranges) {
        auto cursor = begin;
        auto run = std::partition_point(window.begin(), window.end(), [&](const auto& candidate) { return candidate.second <= begin; });
        for (; run != window.end() && run->first < end && cursor < end; ++run) {
            const auto from = std::max(cursor, run->first);
            const auto to = std::min(end, run->second);
            if (from >= to) continue;
            if (cursor < from) outside.emplace_back(cursor, from);
            inside.emplace_back(from, to);
            cursor = to;
        }
        if (cursor < end) outside.emplace_back(cursor, end);
    }
}

void GuestBufferMemory::writableReach(std::vector<std::pair<std::uint64_t, std::uint64_t>>& result) const {
    result.clear();
    if (!uploaded || committed) return;
    if (space != nullptr) {
        for (const auto& region : space->base) {
            if (addressWritable(region)) result.emplace_back(region.begin, inPlaceEnd(region));
        }
    }
    for (const auto& region : regions) {
        if (addressWritable(region)) result.emplace_back(region.begin, inPlaceEnd(region));
    }
}

void GuestBufferMemory::reachRanges(std::vector<std::pair<std::uint64_t, std::uint64_t>>& result) const {
    writableReach(result);
    const auto shadowed = PersistentShadowRanges();
    if (!shadowed.empty()) result = SubtractSpans(result, shadowed);
    if (storeFence.empty()) return;
    result = SubtractSpans(result, storeFence);
}

std::vector<std::pair<std::uint64_t, std::uint64_t>> GuestBufferMemory::PersistentShadowRanges() const {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    if (!uploaded || committed || !persistentVramAddressedEnabled()) return ranges;
    for (const auto& region : regions) {
        if (region.overlay && region.persistentVram && region.gpuCopy && region.deviceLocal && region.direct == nullptr && region.mirror == nullptr) ranges.emplace_back(region.begin, servedEnd(region));
    }
    return MergedSpans(std::move(ranges));
}

std::vector<std::pair<std::uint64_t, std::uint64_t>> GuestBufferMemory::FenceRangesFor(std::vector<std::pair<std::uint64_t, std::uint64_t>> htiles) const {
    if (!uploaded || committed) return {};
    auto fence = MergedSpans(std::move(htiles));
    if (fence.empty()) return fence;
    const auto declaredEnd = writes.begin() + static_cast<std::ptrdiff_t>(addressStores ? declaredWrites : writes.size());
    FenceSpans writable;
    writableReach(writable);
    writable.insert(writable.end(), declaredEnd, writes.end());
    fence = IntersectSpans(fence, MergedSpans(std::move(writable)));
    if (fence.empty()) return fence;
    return MergedSpans(SubtractSpans(fence, MergedSpans(FenceSpans(writes.begin(), declaredEnd))));
}

void GuestBufferMemory::FenceStores(std::vector<std::pair<std::uint64_t, std::uint64_t>> fence) {
    Require(uploaded && !committed, "guest GPU address ranges are not available");
    storeFence = MergedSpans(std::move(fence));
    tableRanges.reset();
    tableSerial = 0;
}

std::optional<GuestBufferMemory::SplitReads> GuestBufferMemory::SplitAddressStores() const {
    if (!uploaded || committed || space == nullptr || storeWindow.has_value() || !storeFence.empty() || !PersistentShadowRanges().empty()) return std::nullopt;
    std::call_once(space->storesOnce, [&] {
        auto stores = std::make_shared<Recorder::ReadList>();
        for (const auto& region : space->base) {
            if (addressWritable(region) && inPlaceEnd(region) > region.begin) stores->emplace_back(region.begin, inPlaceEnd(region));
        }
        if (Recorder::ValidReadList(*stores)) space->addressStores = std::move(stores);
    });
    if (space->addressStores == nullptr) return std::nullopt;
    SplitReads split{space->addressStores, {}};
    for (const auto& region : regions) {
        if (addressWritable(region)) split.own.emplace_back(region.begin, inPlaceEnd(region));
    }
    return split;
}

void GuestBufferMemory::RecordStagingCopies(Recorder& recorder) {
    ResidentBuffer::FlushChanged(context);
    publishIntoMirrors();
    if (!uploaded || committed) return;
    countImpliedInPlace();
    if (!coherentReads.empty()) {
        const auto started = std::chrono::steady_clock::now();
        Coherence().reused.fetch_add(1, std::memory_order_relaxed);
        refreshCoherentReads(recorder, true);
        Coherence().microseconds.fetch_add(static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - started).count()), std::memory_order_relaxed);
    }
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    std::vector<Region*> copies;
    if (std::any_of(regions.begin(), regions.end(), [](const Region& region) { return region.gpuCopy && region.deviceLocal && !region.copiedBack; })) recorder.CloseRunOwing(this);
    for (auto& region : regions) {
        if (!region.gpuCopy || !region.deviceLocal) continue;
        // The previous use's copy-back was recorded by its MarkGpuWrites (or never, when that use
        // threw first: counted); this use records its own after its work, from the shadow this
        // copy-in refills. The import is the one the region was taken from (the caller checked its
        // serial), so the copy source still stands.
        if (!region.copiedBack && profile) Copies().stagedLost.fetch_add(1, std::memory_order_relaxed);
        region.copiedBack = false;
        region.passShadow.reset();
        copies.push_back(&region);
    }
    if (copies.empty()) return;
    Require(Recorder::Active() == &recorder, "staging copies recorded into a recorder that is not the device's");
    if (profile) Copies().stagedReused.fetch_add(copies.size(), std::memory_order_relaxed);
    recordGpuCopies(copies, false);
}

std::uint64_t ImageMirrorSerial(const Context& context, std::uint64_t address, std::size_t bytes) {
    if (bytes == 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address || !mirrorsEnabled()) return 0;
    // A replaced Range expires the mirror (findMirror), and a replacement mirror has a new serial.
    const auto mirror = findMirror(context, address, address + bytes);
    return mirror != nullptr && !mirror->writable ? mirror->serial : 0;
}

static std::uint64_t NextHostImportSerial() {
    static std::uint64_t serials = 0;
    return ++serials;
}

std::uint64_t HostImportSerial(const Context& context, std::uint64_t address, std::size_t bytes, bool reconcile) {
    if (context.hostImportAlignment == 0 || bytes == 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address) return 0;
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    // An import whose registered range changed must not be reused: reconcile first, as an upload
    // does (the walk only runs when the registry changed since the last one).
    if (reconcile && GuestAllocations::GuestAllocationsGeneration_nid_postfix() != state.refreshedGeneration && !reconciledFromLog(context, state)) static_cast<void>(refreshImports(context, state, GuestAllocations::GuestAllocationsAcquire_nid_postfix()));
    auto found = state.imports.upper_bound(address);
    if (found == state.imports.begin()) return 0;
    --found;
    auto& entry = found->second;
    if (address < entry.base || address + bytes > entry.base + entry.bytes) return 0;
    // Serials are handed out on first use: a fresh import starts at 0, so one made after an earlier
    // import of the same range was dropped can never repeat that import's serial.
    if (entry.serial == 0) entry.serial = NextHostImportSerial();
    return entry.serial;
}

bool HostImportView(const Context& context, std::uint64_t address, std::size_t bytes, VkDescriptorBufferInfo& view, std::uint64_t& serial) {
    if (context.hostImportAlignment == 0 || bytes == 0 || bytes > std::numeric_limits<std::uint64_t>::max() - address) return false;
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    auto found = state.imports.upper_bound(address);
    if (found == state.imports.begin()) return false;
    --found;
    auto& entry = found->second;
    if (entry.buffer == VK_NULL_HANDLE || address < entry.base || address + bytes > entry.base + entry.bytes) return false;
    const auto offset = address - (entry.base - entry.lead);
    const auto alignment = std::max<VkDeviceSize>(context.limits.minStorageBufferOffsetAlignment, 4);
    if (offset % alignment != 0) return false;
    if (entry.serial == 0) entry.serial = NextHostImportSerial();
    serial = entry.serial;
    view = {entry.buffer, static_cast<VkDeviceSize>(offset), static_cast<VkDeviceSize>(bytes)};
    return true;
}

bool HostImportsUnchanged(const Context& context, const HostImportsProof& proof) {
    if (proof.device == VK_NULL_HANDLE || proof.device != context.device) return false;
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    return state.device == proof.device && state.epoch == proof.epoch && state.refreshedGeneration == proof.refreshedGeneration && !importsStale(context, state);
}

bool TouchHostImportsIfUnchanged(const Context& context, const HostImportsProof& proof, std::span<const HostImport* const> imports) {
    if (proof.device == VK_NULL_HANDLE || proof.device != context.device) return false;
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    if (state.device != proof.device || state.epoch != proof.epoch || state.refreshedGeneration != proof.refreshedGeneration || importsStale(context, state)) return false;
    for (const auto* import : imports) import->lastUse = ++state.useCounter;
    return true;
}

bool HostImportsReconciledUnchanged(const Context& context, const HostImportsProof& proof) {
    if (proof.device == VK_NULL_HANDLE || proof.device != context.device) return false;
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    if (state.device != proof.device) return false;
    if (GuestAllocations::GuestAllocationsGeneration_nid_postfix() != state.refreshedGeneration && !reconciledFromLog(context, state)) refreshImports(context, state, GuestAllocations::GuestAllocationsAcquire_nid_postfix());
    return state.device == proof.device && state.epoch == proof.epoch && state.inserted == proof.inserted;
}

std::uint64_t RetiredImportSerial() {
    return retiredImports.load(std::memory_order_acquire);
}

void SetDeviceLocalFullForTests(bool full) {
    deviceLocalFullForTests.store(full, std::memory_order_relaxed);
}

std::uint64_t StagingShadowsRefused() {
    return Copies().stagingRefused.load(std::memory_order_relaxed);
}

std::uint64_t ChangedCopySnapshotBytes() {
    return changedCopySnapshotBytes.load(std::memory_order_relaxed);
}

std::uint64_t ChangedCopySnapshotsMade() {
    return changedCopySnapshotsMade.load(std::memory_order_relaxed);
}

PageCoherenceCounts PageCoherenceCounters() {
    const auto& stats = Coherence();
    const auto take = [](const std::atomic<std::uint64_t>& counter) { return counter.load(std::memory_order_relaxed); };
    PageCoherenceCounts counts;
    counts.builds = take(stats.builds);
    counts.servedBuilds = take(stats.servedBuilds);
    counts.ranges = take(stats.ranges);
    counts.fills = take(stats.fills);
    counts.fillBytes = take(stats.fillBytes);
    counts.refreshes = take(stats.refreshes);
    counts.cpuBlocks = take(stats.cpuBlocks);
    counts.gpuRanges = take(stats.gpuRanges);
    counts.copiedBytes = take(stats.copiedBytes);
    counts.keptStores = take(stats.keptStores);
    counts.keptWrites = take(stats.keptWrites);
    counts.keptReach = take(stats.keptReach);
    counts.keptUnwatched = take(stats.keptUnwatched);
    counts.keptSmall = take(stats.keptSmall);
    counts.keptDeviceLocal = take(stats.keptDeviceLocal);
    counts.keptMemory = take(stats.keptMemory);
    counts.evictions = take(stats.evictions);
    counts.reused = take(stats.reused);
    counts.verified = take(stats.verified);
    counts.raced = take(stats.raced);
    counts.mismatches = take(stats.mismatches);
    counts.microseconds = take(stats.microseconds);
    counts.admitted = take(stats.admitted);
    counts.readmitted = take(stats.readmitted);
    counts.declinedReuse = take(stats.declinedReuse);
    counts.declinedWrites = take(stats.declinedWrites);
    counts.reuseHits = take(stats.reuseHits);
    counts.evictedHits = take(stats.evictedHits);
    counts.capHits = take(stats.capHits);
    counts.capBytes = take(stats.capBytes);
    counts.keptAliased = take(stats.keptAliased);
    counts.fullChecks = take(stats.fullChecks);
    counts.fullRaced = take(stats.fullRaced);
    const auto& registry = CoherentPagesRegistry();
    counts.liveRanges = registry.live.load(std::memory_order_relaxed);
    counts.liveBytes = registry.liveBytes.load(std::memory_order_relaxed);
    return counts;
}

PageCoherenceLimits PageCoherenceLimitsInUse() {
    return {pageCoherenceBudget(), pageCoherenceFillCap(), pageCoherenceAdmitBatches()};
}

void SetPageCoherenceLimits(const PageCoherenceLimits& limits) {
    auto& overrides = CoherenceLimitOverrides();
    overrides.budget.store(limits.budgetBytes, std::memory_order_relaxed);
    overrides.fill.store(limits.fillBytesPerBatch, std::memory_order_relaxed);
    overrides.admit.store(limits.admitBatches, std::memory_order_relaxed);
}

void SetPageCoherence(bool enabled) {
    pageCoherenceSetting.store(enabled ? 1 : 0, std::memory_order_relaxed);
}

bool PageCoherence() {
    return pageCoherenceEnabled();
}

ResidentShadowCounts ResidentShadowCountsForTests() {
    auto& stats = Persistent();
    ResidentShadowCounts counts;
    counts.captures = stats.captures.load(std::memory_order_relaxed);
    counts.fromResident = stats.fromResident.count.load(std::memory_order_relaxed);
    counts.keptResident = stats.keptResident.count.load(std::memory_order_relaxed);
    counts.refreshed = stats.refreshed.count.load(std::memory_order_relaxed);
    counts.refreshedBytes = stats.refreshed.bytes.load(std::memory_order_relaxed);
    counts.refreshedPages = stats.refreshedPages.load(std::memory_order_relaxed);
    counts.adopted = stats.adopted.count.load(std::memory_order_relaxed);
    counts.adoptHeld = stats.adoptHeld.load(std::memory_order_relaxed);
    counts.trackerMisses = stats.misses[static_cast<std::size_t>(ResidentMiss::Tracker)].load(std::memory_order_relaxed);
    counts.absentMisses = stats.misses[static_cast<std::size_t>(ResidentMiss::Absent)].load(std::memory_order_relaxed);
    counts.importMisses = stats.misses[static_cast<std::size_t>(ResidentMiss::Import)].load(std::memory_order_relaxed);
    counts.captureRefusals = stats.captureRefusals.load(std::memory_order_relaxed);
    counts.refusedAliased = stats.refusedAliased.load(std::memory_order_relaxed);
    counts.aliasedMisses = stats.misses[static_cast<std::size_t>(ResidentMiss::Aliased)].load(std::memory_order_relaxed);
    counts.gpuDirtyNotes = stats.gpuDirtyNotes.load(std::memory_order_relaxed);
    counts.gpuWriteDrops = stats.gpuWriteDrops.load(std::memory_order_relaxed);
    counts.residentSnapshots = stats.residentSnapshots.count.load(std::memory_order_relaxed);
    counts.snapshotCopies = stats.snapshotCopies.count.load(std::memory_order_relaxed);
    counts.pairsCaptured = stats.pairsCaptured.count.load(std::memory_order_relaxed);
    counts.pairsUsed = stats.pairsUsed.count.load(std::memory_order_relaxed);
    counts.aliasStampMisses = stats.misses[static_cast<std::size_t>(ResidentMiss::AliasStamp)].load(std::memory_order_relaxed);
    counts.evictions = stats.evictions.load(std::memory_order_relaxed);
    counts.copiedBack = stats.copiedBack.count.load(std::memory_order_relaxed);
    counts.copiedBackBytes = stats.copiedBack.bytes.load(std::memory_order_relaxed);
    counts.fromImport = stats.fromImport.count.load(std::memory_order_relaxed);
    counts.vramMade = stats.vramMade.count.load(std::memory_order_relaxed);
    counts.vramShared = stats.vramShared.count.load(std::memory_order_relaxed);
    counts.vramRefused = stats.vramRefused.count.load(std::memory_order_relaxed);
    counts.vramLiveBytes = stats.vramLiveBytes.load(std::memory_order_relaxed);
    counts.captureWindow = stats.captureWindow.count.load(std::memory_order_relaxed);
    counts.mismatches = stats.mismatches.load(std::memory_order_relaxed);
    counts.verified = stats.verified.load(std::memory_order_relaxed);
    counts.peerBytes = stats.refreshPeer.bytes.load(std::memory_order_relaxed);
    return counts;
}

bool PersistentVramBuffers() {
    return persistentVramEnabled();
}

bool ResidentSnapshotPairs() {
    return residentSnapshotPairsEnabled();
}

bool ResidentCopyBackSnapshots() {
    return residentCopyBackSnapshotsEnabled();
}

HostImportsProof HostImportsIdentity(const Context& context) {
    auto& state = Imports();
    std::lock_guard lock(state.mutex);
    if (importsStale(context, state)) return {};
    return {state.device, state.epoch, state.refreshedGeneration, state.inserted};
}


void EmitAddressProfile(const LabProfile::Sink& sink) {
    auto& totals = AddressBuilds();
    std::lock_guard lock(totals.mutex);
    sink("address.builds", static_cast<double>(totals.lifetimeBuilds));
    sink("address.blocks_compared", static_cast<double>(totals.lifetimeSums.blocksCompared));
    sink("address.blocks_copied", static_cast<double>(totals.lifetimeSums.blocksCopied));
    sink("address.lease.ms", totals.lifetimeSums.leaseUs / 1000.0);
    sink("address.imports.ms", totals.lifetimeSums.importsUs / 1000.0);
    sink("address.mirrors.ms", totals.lifetimeSums.mirrorsUs / 1000.0);
    sink("address.compare.ms", totals.lifetimeSums.compareUs / 1000.0);
    sink("address.snapshots.ms", totals.lifetimeSnapshotsUs / 1000.0);
}

}
