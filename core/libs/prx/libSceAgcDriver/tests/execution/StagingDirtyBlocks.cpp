#include "prx/libkernel/include/Api.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestBufferMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Texture.hpp"
#include "prx/libSceAgcDriver/Submit/include/Acb.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "prx/libc/include/Shutdown.hpp"
#include "../WatchedBlock.hpp"
#include "VulkanTestDevice.hpp"
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::uint32_t Lanes = 64;
constexpr std::uint32_t ComputeQueue = 0x20;
constexpr std::size_t RegionBytes = 4u * 65536u;
constexpr std::size_t FarDword = 3u * 65536u / 4u + 5u;

alignas(256) constexpr std::array<std::uint32_t, 8> IncrementCode{0x34020082u, 0xe0301000u, 0x80000201u, 0xbf8c3f70u, 0x4a040481u, 0xe0701000u, 0x80000201u, 0xbf810000u};
alignas(256) constexpr std::array<std::uint32_t, 5> StoreCode{0x34020082u, 0x4a040087u, 0xe0701000u, 0x80000201u, 0xbf810000u};

void check(bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error("staging dirty blocks: " + what);
}

void setVariable(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

void Register(const std::uint32_t* code, std::size_t bytes) {
    Shader shader{};
    shader.file_header = 0x34333231;
    shader.version = 0x18;
    shader.header_size = sizeof(Shader);
    shader.shader_size = static_cast<std::uint32_t>(bytes);
    shader.code = code;
    AgcDriverRegisterShader_nid_postfix(&shader);
}

void Dispatch(const std::uint32_t* code, std::uint32_t* data, std::uint32_t bytes) {
    const auto codeAddress = reinterpret_cast<std::uintptr_t>(code);
    const auto address = reinterpret_cast<std::uintptr_t>(data);
    std::vector<std::uint32_t> words{
        0xc0027600u, 0x20cu, static_cast<std::uint32_t>(codeAddress >> 8u), static_cast<std::uint32_t>(codeAddress >> 40u),
        0xc0037600u, 0x207u, Lanes, 1u, 1u,
        0xc0017600u, 0x213u, 4u << 1u,
        0xc0047600u, 0x240u, static_cast<std::uint32_t>(address), static_cast<std::uint32_t>((address >> 32u) & 0xffffu), bytes, 0x31016facu,
        0xc0031500u, 1u, 1u, 1u, 0x8041u,
    };
    Packet packet{words.data(), static_cast<std::uint32_t>(words.size()), 0, {}};
    check(sceAgcDriverSubmitAcb(ComputeQueue, &packet) == 0, "submission failed");
    AgcDriverWaitIdle_nid_postfix();
}

std::uint32_t Read(std::uint32_t* data, std::size_t dword) {
    AgcDriver::GuestMemory::FlushGpuWrites(reinterpret_cast<std::uintptr_t>(data + dword), 4);
    return std::atomic_ref<std::uint32_t>(data[dword]).load(std::memory_order_acquire);
}

void Expect(std::uint32_t* data, std::uint32_t base, const std::string& what) {
    for (std::uint32_t lane = 0; lane < Lanes; ++lane) {
        const auto value = Read(data, lane);
        check(value == base + lane, what + ": lane " + std::to_string(lane) + " is " + std::to_string(value) + ", expected " + std::to_string(base + lane));
    }
}

std::uint64_t ResidentUses() {
    const auto counts = AgcDriver::Graphics::ResidentShadowCountsForTests();
    return counts.fromResident + counts.keptResident;
}

void StaleShadowTest(std::uint32_t* data) {
    const bool snapshots = AgcDriver::Graphics::ResidentCopyBackSnapshots();
    const auto before = AgcDriver::Graphics::ResidentShadowCountsForTests();
    Dispatch(IncrementCode.data(), data, RegionBytes);
    Expect(data, 10, "stale shadow: a use of the resident region");
    const auto served = AgcDriver::Graphics::ResidentShadowCountsForTests();
    check(served.fromResident + served.keptResident > before.fromResident + before.keptResident, "stale shadow: the use did not take its resident shadow");
    const bool copied = std::getenv("APS5_NO_RESOURCE_CACHE") != nullptr && std::getenv("APS5_ADOPT_RESIDENT_SHADOWS") == nullptr;
    if (snapshots && copied) check(served.fromResident > before.fromResident && served.residentSnapshots > before.residentSnapshots, "with APS5_RESIDENT_COPY_BACK_SNAPSHOT and new builds the use did not copy its resident shadow and compare against it (copied " + std::to_string(served.fromResident - before.fromResident) + ", snapshots from shadows " + std::to_string(served.residentSnapshots - before.residentSnapshots) + ")");
    for (std::uint32_t lane = 0; lane < Lanes; ++lane) std::atomic_ref<std::uint32_t>(data[lane]).store(9u + lane, std::memory_order_release);
    const auto refreshBefore = AgcDriver::Graphics::ResidentShadowCountsForTests();
    Dispatch(IncrementCode.data(), data, RegionBytes);
    const auto refreshAfter = AgcDriver::Graphics::ResidentShadowCountsForTests();
    check(refreshAfter.refreshed > refreshBefore.refreshed, "stale shadow: the use after CPU stores refreshed no resident shadow");
    if (snapshots && copied) check(refreshAfter.residentSnapshots > refreshBefore.residentSnapshots, "with APS5_RESIDENT_COPY_BACK_SNAPSHOT the refreshed use did not compare against its resident shadow");
    Expect(data, 10, "stale shadow: a shader result equal to the resident shadow's old bytes over CPU stores between uses");
    check(Read(data, FarDword) == 0xdefu, "stale shadow: a byte the shader never touched changed");
    std::printf("staging dirty blocks: a shader result equal to the resident shadow's old bytes reached guest memory over CPU stores%s\n", snapshots ? " (compare snapshots from resident shadows)" : "");
}

void AliasTest(bool later) {
    const std::string what = later ? "a view mapped after the capture" : "a view mapped before the capture";
    std::int64_t physical = 0;
    check(sceKernelAllocateDirectMemory(0, 0x7fffffffffll, RegionBytes, 65536, 0, &physical) == 0, "cannot allocate direct memory");
    void* first = nullptr;
    void* second = nullptr;
    check(sceKernelMapDirectMemory(&first, RegionBytes, 0x33, 0, physical, 65536) == 0, "cannot map direct memory");
    auto* data = static_cast<std::uint32_t*>(first);
    for (std::uint32_t lane = 0; lane < Lanes; ++lane) data[lane] = lane;
    const auto before = AgcDriver::Graphics::ResidentShadowCountsForTests();
    const auto mapSecond = [&] { check(sceKernelMapDirectMemory(&second, RegionBytes, 0x33, 0, physical, 65536) == 0 && second != first, "cannot map the second view of direct memory"); };
    if (!later) mapSecond();
    Dispatch(IncrementCode.data(), data, RegionBytes);
    Expect(data, 1, what + ": first use");
    if (later) mapSecond();
    const auto captured = AgcDriver::Graphics::ResidentShadowCountsForTests();
    check((captured.captures > before.captures) == later && (captured.refusedAliased > before.refusedAliased) == !later, what + ": a region with two views was captured, or one with a single view was not");
    auto* other = static_cast<std::uint32_t*>(second);
    for (std::uint32_t lane = 0; lane < Lanes; ++lane) std::atomic_ref<std::uint32_t>(other[lane]).store(500u + lane, std::memory_order_release);
    Dispatch(IncrementCode.data(), data, RegionBytes);
    Expect(data, 501, what + ": a use after CPU stores through the other view");
    const auto after = AgcDriver::Graphics::ResidentShadowCountsForTests();
    check(after.fromResident + after.keptResident == captured.fromResident + captured.keptResident, what + ": a resident shadow was used although the memory has another view");
    Dispatch(StoreCode.data(), other, Lanes * 4u);
    Dispatch(IncrementCode.data(), data, RegionBytes);
    Expect(data, 8, what + ": a use after a GPU store through the other view");
    AgcDriver::Graphics::StorageTexture::FlushPending(reinterpret_cast<std::uint64_t>(first), RegionBytes, nullptr, "test release");
    check(sceKernelMunmap(reinterpret_cast<std::uintptr_t>(second), RegionBytes) == 0 && sceKernelMunmap(reinterpret_cast<std::uintptr_t>(first), RegionBytes) == 0, "cannot unmap the views of direct memory");
    check(sceKernelReleaseDirectMemory(physical, RegionBytes) == 0, "cannot release direct memory");
    std::printf("staging dirty blocks: stores through %s reached the next use\n", what.c_str());
}

}

int main() {
    setVariable("APS5_WRITTEN_SHADOW_MIN_KIB", "0");
    setVariable("APS5_STAGING_DIRTY_BLOCKS", "1");
    setVariable("APS5_VERIFY_PERSISTENT_GUEST_MEMORY", "1");
    const char* pagesValue = std::getenv("APS5_STAGING_DIRTY_PAGES");
    const bool pages = pagesValue != nullptr && pagesValue[0] != '\0' && pagesValue[0] != '0';
    const char* adoptValue = std::getenv("APS5_ADOPT_RESIDENT_SHADOWS");
    const bool adopt = adoptValue != nullptr && adoptValue[0] != '\0' && adoptValue[0] != '0';
    void* block = nullptr;
    try {
        {
            const auto device = OpenVulkanTestDevice();
            if (!device) return VulkanTestSkipped;
        }
        block = AllocateWatched(RegionBytes, 65536);
        if (block == nullptr) {
            std::puts("skipped, guest memory is not write-watched here");
            LibcRunShutdown_nid_postfix();
            return VulkanTestSkipped;
        }
        std::memset(block, 0, RegionBytes);
        GuestAllocations::Mutation().Add(block, RegionBytes, true, true, true);
        auto* data = static_cast<std::uint32_t*>(block);
        Register(IncrementCode.data(), sizeof(IncrementCode));
        Register(StoreCode.data(), sizeof(StoreCode));
        for (std::uint32_t lane = 0; lane < Lanes; ++lane) data[lane] = lane;
        data[FarDword] = 0xabcu;

        Dispatch(IncrementCode.data(), data, RegionBytes);
        Expect(data, 1, "first use");
        const auto before = ResidentUses();
        const auto beforeCounts = AgcDriver::Graphics::ResidentShadowCountsForTests();
        const auto quietBefore = beforeCounts.refreshedBytes;
        Dispatch(IncrementCode.data(), data, RegionBytes);
        Expect(data, 2, "second use");
        const auto counts = AgcDriver::Graphics::ResidentShadowCountsForTests();
        if (adopt) {
            check(counts.adopted > beforeCounts.adopted, "with APS5_ADOPT_RESIDENT_SHADOWS a new build adopted no resident shadow (held elsewhere " + std::to_string(counts.adoptHeld - beforeCounts.adoptHeld) + ", copied from shadows " + std::to_string(counts.fromResident - beforeCounts.fromResident) + ")");
            check(counts.fromResident == beforeCounts.fromResident, "with APS5_ADOPT_RESIDENT_SHADOWS a new build still copied " + std::to_string(counts.fromResident - beforeCounts.fromResident) + " resident shadows into its own buffer");
            std::puts("staging dirty blocks: a new build bound the resident shadow without copying it");
        }
        if (AgcDriver::Graphics::ResidentSnapshotPairs() && counts.fromResident == beforeCounts.fromResident) {
            check(counts.pairsUsed > beforeCounts.pairsUsed, "with APS5_RESIDENT_SNAPSHOT_PAIRS a region used in place did not compare against its paired snapshot (pairs captured " + std::to_string(counts.pairsCaptured) + ", kept " + std::to_string(counts.keptResident - beforeCounts.keptResident) + ")");
            check(counts.snapshotCopies == beforeCounts.snapshotCopies, "with APS5_RESIDENT_SNAPSHOT_PAIRS a region used in place still copied " + std::to_string(counts.snapshotCopies - beforeCounts.snapshotCopies) + " compare snapshots");
            std::puts("staging dirty blocks: a region used in place compared against its paired snapshot instead of a snapshot copy");
        }
        if (AgcDriver::Graphics::ResidentCopyBackSnapshots() && counts.fromResident > beforeCounts.fromResident) {
            check(counts.residentSnapshots > beforeCounts.residentSnapshots, "with APS5_RESIDENT_COPY_BACK_SNAPSHOT a region copied from its resident shadow made its own compare snapshot");
            std::puts("staging dirty blocks: the copy-back compared against the resident shadow instead of a snapshot copy");
        }
        check(ResidentUses() > before, "the second use of an unchanged written region did not take its resident shadow (captures " + std::to_string(counts.captures) + ", refusals " + std::to_string(counts.captureRefusals) + ", absent " + std::to_string(counts.absentMisses) + ", import " + std::to_string(counts.importMisses) + ", tracker " + std::to_string(counts.trackerMisses) + ")");
        const auto quiet = AgcDriver::Graphics::ResidentShadowCountsForTests().refreshedBytes - quietBefore;
        check(quiet == 0, "the second use of an unchanged written region copied " + std::to_string(quiet) + " bytes from its import");
        std::puts("staging dirty blocks: an unchanged region was served from its resident shadow");

        const auto refreshBefore = AgcDriver::Graphics::ResidentShadowCountsForTests();
        for (std::uint32_t lane = 0; lane < Lanes; ++lane) data[lane] = 100u + lane;
        Dispatch(IncrementCode.data(), data, RegionBytes);
        Expect(data, 101, "a use after CPU stores into the first block");
        const auto refreshAfter = AgcDriver::Graphics::ResidentShadowCountsForTests();
        if (adopt) check(refreshAfter.adopted > refreshBefore.adopted && refreshAfter.fromResident == refreshBefore.fromResident, "with APS5_ADOPT_RESIDENT_SHADOWS an adopted shadow refreshed after a CPU store was copied instead");
        check(refreshAfter.refreshed > refreshBefore.refreshed, "the use after a CPU store refreshed no resident shadow");
        const auto copied = refreshAfter.refreshedBytes - refreshBefore.refreshedBytes;
        check(copied != 0 && copied < RegionBytes, "the refresh after a CPU store into one block copied " + std::to_string(copied) + " bytes of a " + std::to_string(RegionBytes) + "-byte region");
        check(Read(data, FarDword) == 0xabcu, "a byte the shader never touched changed");
        std::printf("staging dirty blocks: a CPU store into one block refreshed %llu of %zu bytes\n", static_cast<unsigned long long>(copied), RegionBytes);
        if (pages) {
            check(copied <= 4096u, "with APS5_STAGING_DIRTY_PAGES a CPU store of " + std::to_string(Lanes * 4u) + " bytes into one 4 KiB page refreshed " + std::to_string(copied) + " bytes");
            check(refreshAfter.refreshedPages > refreshBefore.refreshedPages, "with APS5_STAGING_DIRTY_PAGES the refresh counted no 4 KiB page");
            const auto pageBefore = AgcDriver::Graphics::ResidentShadowCountsForTests();
            data[1024u + 3u] = 0x5a5au;
            data[FarDword] = 0x1234u;
            Dispatch(IncrementCode.data(), data, RegionBytes);
            Expect(data, 102, "a use after CPU stores into two pages of two blocks");
            const auto pageAfter = AgcDriver::Graphics::ResidentShadowCountsForTests();
            const auto pageCopied = pageAfter.refreshedBytes - pageBefore.refreshedBytes;
            check(Read(data, 1024u + 3u) == 0x5a5au && Read(data, FarDword) == 0x1234u, "a CPU store into a page outside the shader's range was lost");
            check(pageCopied >= 2u * 4096u && pageCopied <= 3u * 4096u, "with APS5_STAGING_DIRTY_PAGES CPU stores into two pages and the shader's page refreshed " + std::to_string(pageCopied) + " bytes");
            for (std::uint32_t lane = 0; lane < Lanes; ++lane) data[lane] = 101u + lane;
            std::printf("staging dirty blocks: with 4 KiB pages two stored pages refreshed %llu bytes\n", static_cast<unsigned long long>(pageCopied));
        }

        data[FarDword] = 0xdefu;
        Dispatch(IncrementCode.data(), data, RegionBytes);
        Expect(data, 102, "a use after a CPU store into another block only");
        check(Read(data, FarDword) == 0xdefu, "a CPU store into an untouched block was lost");

        const auto notesBefore = AgcDriver::Graphics::ResidentShadowCountsForTests().gpuDirtyNotes;
        Dispatch(StoreCode.data(), data, Lanes * 4u);
        Expect(data, 7, "a store through a smaller written range");
        Dispatch(IncrementCode.data(), data, RegionBytes);
        Expect(data, 8, "a use after another build's GPU store into its range");
        check(AgcDriver::Graphics::ResidentShadowCountsForTests().gpuDirtyNotes > notesBefore, "another build's GPU store marked no resident shadow");
        std::puts("staging dirty blocks: another build's GPU store reached the next use through its write note");

        auto* const recorder = AgcDriver::Graphics::Recorder::Active();
        check(recorder != nullptr, "no active recorder");
        const auto reachedAt = reinterpret_cast<std::uint64_t>(data);
        const AgcDriver::Graphics::Recorder::ReadList reached{{reachedAt, reachedAt + 64u}, {reachedAt + 65536u, reachedAt + 65536u + 64u}};
        const auto marks = [&](bool shared) {
            std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
            const auto before = AgcDriver::Graphics::ResidentShadowCountsForTests().gpuDirtyNotes;
            if (shared) recorder->NotePendingReachList(std::make_shared<const AgcDriver::Graphics::Recorder::ReadList>(reached));
            else recorder->NotePendingReach(reached);
            return AgcDriver::Graphics::ResidentShadowCountsForTests().gpuDirtyNotes - before;
        };
        const auto single = marks(false);
        const auto listed = marks(true);
        check(single != 0 && listed == single, "a shared list marked " + std::to_string(listed) + " resident shadow ranges, the same ranges one by one " + std::to_string(single));
        Dispatch(IncrementCode.data(), data, RegionBytes);
        Expect(data, 9, "a use after a shared list of reached ranges");
        StaleShadowTest(data);
        AliasTest(false);
        AliasTest(true);

        AgcDriver::Graphics::StorageTexture::FlushPending(reinterpret_cast<std::uint64_t>(block), RegionBytes, nullptr, "test release");
        GuestAllocations::Mutation().Remove(block);
        ReleaseWatched(block, RegionBytes);
        LibcRunShutdown_nid_postfix();
        std::puts("staging dirty blocks tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        try { LibcRunShutdown_nid_postfix(); } catch (...) {}
        return 1;
    }
}
