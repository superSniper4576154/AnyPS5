#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestBufferMemory.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "VulkanTestDevice.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace AgcDriver {

struct VulkanDeviceTestAccess {
    static Graphics::Context ContextOf(const VulkanDevice& device) { return device.graphicsContext(); }
};

}

namespace {

using AgcDriver::Graphics::AddressSpaceCounters;
using AgcDriver::Graphics::GuestBufferMemory;
using AgcDriver::Graphics::Require;
using AgcDriver::Graphics::SplitFallback;

constexpr std::size_t Piece = 65536;
constexpr std::size_t Pieces = 16;

class GuestPieces {
public:
    GuestPieces() {
#ifdef _WIN32
        data = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, Piece * Pieces, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
        data = static_cast<std::uint8_t*>(std::aligned_alloc(Piece, Piece * Pieces));
#endif
        Require(data != nullptr, "stable address space: cannot allocate guest pieces");
        std::memset(data, 0x5a, Piece * Pieces);
    }
    ~GuestPieces() {
        for (std::size_t index = 0; index < Pieces; ++index) {
            if (registered[index]) GuestAllocations::Mutation().Remove(At(index));
        }
#ifdef _WIN32
        VirtualFree(data, 0, MEM_RELEASE);
#else
        std::free(data);
#endif
    }
    GuestPieces(const GuestPieces&) = delete;
    GuestPieces& operator=(const GuestPieces&) = delete;
    std::uint8_t* At(std::size_t index) const { return data + index * Piece; }
    std::uint64_t Address(std::size_t index) const { return reinterpret_cast<std::uint64_t>(At(index)); }
    void Add(std::size_t index, bool gpu, GuestAllocations::BumpSource tag = GuestAllocations::BumpSource::Count) {
        GuestAllocations::Mutation mutation;
        if (tag != GuestAllocations::BumpSource::Count) mutation.Tag(tag);
        mutation.Add(At(index), Piece, true, true, gpu);
        registered[index] = true;
    }
    void Remove(std::size_t index, GuestAllocations::BumpSource tag = GuestAllocations::BumpSource::Count) {
        GuestAllocations::Mutation mutation;
        if (tag != GuestAllocations::BumpSource::Count) mutation.Tag(tag);
        mutation.Remove(At(index));
        registered[index] = false;
    }
    void Protect(std::size_t index, bool gpu) {
        GuestAllocations::Mutation().Protect(At(index), Piece, true, true, gpu, [] {});
    }

private:
    std::uint8_t* data = nullptr;
    bool registered[Pieces]{};
};

struct Built {
    std::shared_ptr<const std::vector<std::pair<std::uint64_t, std::uint64_t>>> space;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> served;
};

bool Lists(const std::vector<std::pair<std::uint64_t, std::uint64_t>>& reads, std::uint64_t address) {
    return std::any_of(reads.begin(), reads.end(), [&](const auto& read) { return read.first <= address && address + Piece <= read.second; });
}

bool Touches(const std::vector<std::pair<std::uint64_t, std::uint64_t>>& reads, std::uint64_t address) {
    return std::any_of(reads.begin(), reads.end(), [&](const auto& read) { return read.first < address + Piece && address < read.second; });
}

Built Build(const AgcDriver::Graphics::Context& context) {
    std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
    GuestBufferMemory leased(context);
    leased.AcquireRegistered();
    leased.Upload(true);
    const auto split = leased.SplitInPlaceReads();
    Require(split.has_value() && split->space != nullptr, "stable address space: an address-based build took no cached space");
    Built built{split->space, {}};
    for (const auto& range : leased.AddressRanges()) built.served.emplace_back(range.begin, range.end);
    leased.WriteBack();
    return built;
}

void AddGpu(GuestPieces& pieces, std::initializer_list<std::size_t> gpu) {
    for (const auto index : gpu) pieces.Add(index, true);
}

void UnrelatedScenario(const AgcDriver::Graphics::Context& context, bool stable, bool verify) {
    AgcDriver::Graphics::SetStableAddressSpace(stable);
    AgcDriver::Graphics::SetVerifyStableAddressSpace(verify);
    GuestPieces pieces;
    AddGpu(pieces, {0, 2});
    const auto first = Build(context);
    Require(Lists(first.served, pieces.Address(0)) && Lists(first.served, pieces.Address(2)), "stable address space: the first space does not serve the registered GPU ranges");
    Require(Build(context).space == first.space, "stable address space: a build in an unchanged registry did not take the cached space");

    const auto bumpsBefore = [] {
        GuestAllocations::BumpCounts counts{};
        GuestAllocations::GuestAllocationsBumpCounts_nid_no_patch(&counts);
        return counts;
    }();
    auto before = AddressSpaceCounters();
    pieces.Add(5, false, GuestAllocations::BumpSource::HeapAllocate);
    pieces.Add(7, false);
    pieces.Remove(7, GuestAllocations::BumpSource::HeapFree);
    GuestAllocations::BumpCounts bumpsAfter{};
    GuestAllocations::GuestAllocationsBumpCounts_nid_no_patch(&bumpsAfter);
    const auto moved = [&](GuestAllocations::BumpSource source) { return bumpsAfter.bumps[static_cast<std::size_t>(source)] - bumpsBefore.bumps[static_cast<std::size_t>(source)]; };
    Require(moved(GuestAllocations::BumpSource::HeapAllocate) == 1 && moved(GuestAllocations::BumpSource::HeapFree) == 1 && moved(GuestAllocations::BumpSource::Map) == 1, "stable address space: the registry did not count its generation moves by source");
    const auto unrelated = Build(context);
    auto after = AddressSpaceCounters();
    Require(!Touches(unrelated.served, pieces.Address(5)) && Lists(unrelated.served, pieces.Address(0)) && Lists(unrelated.served, pieces.Address(2)), "stable address space: a CPU-only registration changed what the space serves");
    if (stable) {
        Require(unrelated.space == first.space, "stable address space: registrations outside the space rebuilt it");
        Require(after.stableKept == before.stableKept + 1 && after.changesOutside == before.changesOutside + 1 && after.rebuiltGeneration == before.rebuiltGeneration, "stable address space: the kept space was not counted as kept by the change log");
        if (verify) Require(after.stableVerified == before.stableVerified + 1, "stable address space: a kept space was not verified against the registry");
        Require(Build(context).space == first.space, "stable address space: the kept space did not stay cached");
    } else {
        Require(unrelated.space != first.space, "stable address space: with the switch off a registry change did not rebuild the space");
        Require(after.stableKept == before.stableKept && after.rebuiltGeneration == before.rebuiltGeneration + 1, "stable address space: with the switch off the space was kept or not rebuilt by generation");
    }
    pieces.Remove(5);
}

void RelatedScenario(const AgcDriver::Graphics::Context& context, bool stable) {
    AgcDriver::Graphics::SetStableAddressSpace(stable);
    AgcDriver::Graphics::SetVerifyStableAddressSpace(false);
    GuestPieces pieces;
    AddGpu(pieces, {0});
    const auto first = Build(context);
    Require(Build(context).space == first.space, "stable address space: a build in an unchanged registry did not take the cached space");

    auto before = AddressSpaceCounters();
    pieces.Add(3, true);
    const auto added = Build(context);
    auto after = AddressSpaceCounters();
    Require(added.space != first.space && Lists(added.served, pieces.Address(0)) && Lists(added.served, pieces.Address(3)), "stable address space: a GPU range added to the registry is not served");
    Require(after.stableKept == before.stableKept, "stable address space: a GPU range added to the registry kept the old space");
    if (stable) Require(after.changesOver == before.changesOver + 1, "stable address space: an added GPU range was not counted as a change over the space");

    before = AddressSpaceCounters();
    pieces.Protect(3, false);
    const auto protectedOut = Build(context);
    after = AddressSpaceCounters();
    Require(protectedOut.space != added.space && !Touches(protectedOut.served, pieces.Address(3)) && Lists(protectedOut.served, pieces.Address(0)), "stable address space: a range made CPU-only is still served");
    Require(after.stableKept == before.stableKept, "stable address space: a reprotected range kept the old space");

    pieces.Protect(3, true);
    const auto protectedIn = Build(context);
    Require(protectedIn.space != protectedOut.space && Lists(protectedIn.served, pieces.Address(3)), "stable address space: a range made GPU-visible again is not served");
}

void FreedScenario(const AgcDriver::Graphics::Context& context, bool stable) {
    AgcDriver::Graphics::SetStableAddressSpace(stable);
    AgcDriver::Graphics::SetVerifyStableAddressSpace(false);
    GuestPieces pieces;
    AddGpu(pieces, {0, 4});
    const auto first = Build(context);
    Require(Lists(first.served, pieces.Address(4)), "stable address space: the first space does not serve the range to be freed");

    auto before = AddressSpaceCounters();
    pieces.Remove(4, GuestAllocations::BumpSource::HeapFree);
    auto after = AddressSpaceCounters();
    Require(after.waiterDrops == before.waiterDrops + 1 && after.waiterDropsSkipped == before.waiterDropsSkipped, "stable address space: freeing a range the space leases did not drop the cached space");
    const auto freed = Build(context);
    Require(freed.space != first.space && !Touches(freed.served, pieces.Address(4)) && Lists(freed.served, pieces.Address(0)), "stable address space: a freed range is still served");

    pieces.Add(4, true);
    const auto remapped = Build(context);
    Require(remapped.space != freed.space && Lists(remapped.served, pieces.Address(4)), "stable address space: a range mapped again is not served");
    before = AddressSpaceCounters();
    {
        GuestAllocations::Mutation mutation;
        mutation.Unmap(pieces.At(4), Piece, [](const void*, std::size_t, const void*, bool) {});
    }
    {
        GuestAllocations::Mutation mutation;
        mutation.Add(pieces.At(4), Piece, true, true, true);
    }
    const auto again = Build(context);
    after = AddressSpaceCounters();
    Require(again.space != remapped.space && Lists(again.served, pieces.Address(4)), "stable address space: a range unmapped and mapped again kept the space built over the old mapping");
    Require(after.stableKept == before.stableKept, "stable address space: a remapped range was kept by the change log");
}

void PinnedElsewhereScenario(const AgcDriver::Graphics::Context& context, bool stable) {
    AgcDriver::Graphics::SetStableAddressSpace(stable);
    AgcDriver::Graphics::SetVerifyStableAddressSpace(false);
    GuestPieces pieces;
    AddGpu(pieces, {0});
    pieces.Add(6, false);
    const auto first = Build(context);
    Require(Build(context).space == first.space, "stable address space: a build in an unchanged registry did not take the cached space");
    std::atomic<bool> held{false};
    std::thread holder([&] {
        auto lease = GuestAllocations::GuestAllocationsAcquire_nid_postfix();
        held.store(true);
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        lease.clear();
    });
    while (!held.load()) std::this_thread::yield();
    const auto before = AddressSpaceCounters();
    pieces.Remove(6);
    holder.join();
    const auto after = AddressSpaceCounters();
    Require(after.waiterSpansUnpinned > before.waiterSpansUnpinned, "stable address space: a range pinned by another lease did not reach the pin waiter");
    const auto settled = Build(context);
    Require(Lists(settled.served, pieces.Address(0)) && !Touches(settled.served, pieces.Address(6)), "stable address space: the space lost its GPU range or serves a freed CPU range");
    if (stable) {
        Require(after.waiterDrops == before.waiterDrops && after.waiterDropsSkipped > before.waiterDropsSkipped, "stable address space: the pin waiter dropped a space whose lease does not pin the span");
        Require(settled.space == first.space, "stable address space: a space that never pinned the freed range was rebuilt");
    } else {
        Require(after.waiterDrops == before.waiterDrops + 1 && after.waiterDropsSkipped == before.waiterDropsSkipped, "stable address space: with the switch off the pin waiter did not drop the space");
        Require(settled.space != first.space, "stable address space: with the switch off the dropped space was served again");
    }
}

void SplitScenario(const AgcDriver::Graphics::Context& context, bool stable) {
    AgcDriver::Graphics::SetStableAddressSpace(stable);
    AgcDriver::Graphics::SetVerifyStableAddressSpace(false);
    GuestPieces pieces;
    AddGpu(pieces, {0});
    const auto first = Build(context);
    pieces.Add(9, false);
    {
        GuestBufferMemory unordered(context);
        const auto refused = unordered.AcquireRegisteredUnordered();
        if (!stable) {
            Require(refused == SplitFallback::Generation, "stable address space: with the switch off an unlocked stage A started over a moved registry generation");
        } else {
            Require(!refused.has_value(), "stable address space: an unlocked stage A refused a space kept across an unrelated registration");
            unordered.UploadPrepare(true);
            std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
            Require(!unordered.CommitUnordered().has_value(), "stable address space: an unlocked stage A over a kept space was refused at commit");
            unordered.UploadFinish(true);
            const auto split = unordered.SplitInPlaceReads();
            Require(split.has_value() && split->space == first.space, "stable address space: a committed stage A did not serve the kept space");
            unordered.WriteBack();
        }
    }
    if (!stable) return;
    const auto current = Build(context);
    Require(current.space == first.space, "stable address space: the space kept for stage A is no longer cached");
    {
        GuestBufferMemory unordered(context);
        Require(!unordered.AcquireRegisteredUnordered().has_value(), "stable address space: an unlocked stage A refused an unchanged space");
        unordered.UploadPrepare(true);
        pieces.Add(11, true);
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        Require(unordered.CommitUnordered() == SplitFallback::Generation, "stable address space: a GPU range added after stage A was not refused at commit");
    }
    {
        GuestBufferMemory unordered(context);
        const auto refused = unordered.AcquireRegisteredUnordered();
        Require(refused == SplitFallback::Generation, "stable address space: an unlocked stage A started over a space missing a new GPU range");
    }
    const auto added = Build(context);
    Require(Lists(added.served, pieces.Address(11)), "stable address space: the GPU range added after stage A is not served");
    {
        GuestBufferMemory unordered(context);
        Require(!unordered.AcquireRegisteredUnordered().has_value(), "stable address space: an unlocked stage A refused an unchanged space");
        unordered.UploadPrepare(true);
        pieces.Remove(11);
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        const auto refused = unordered.CommitUnordered();
        Require(refused.has_value(), "stable address space: a stage A over a space whose range was freed committed");
    }
    const auto freed = Build(context);
    Require(!Touches(freed.served, pieces.Address(11)), "stable address space: a range freed during stage A is still served");
}

}

int main() {
    try {
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        if (!AddressSpaceCounters().enabled) {
            std::puts("skipped, the address space cache is off (APS5_NO_ADDRESS_SPACE_CACHE)");
            return VulkanTestSkipped;
        }
        const auto context = AgcDriver::VulkanDeviceTestAccess::ContextOf(*device);
        if (context.hostImportAlignment == 0) {
            std::puts("skipped, the device does not import guest memory");
            return VulkanTestSkipped;
        }
        const bool stable = AgcDriver::Graphics::StableAddressSpace();
        const bool verify = std::getenv("APS5_VERIFY_STABLE_ADDRESS_SPACE") != nullptr;
        AgcDriver::Graphics::SetIncrementalAddressSpace(false);
        AgcDriver::Graphics::SetSpaceGenerationBump(false);
        AgcDriver::Graphics::SetSpaceTrimLease(true);
        for (const bool on : {false, true}) {
            UnrelatedScenario(context, on, on && verify);
            RelatedScenario(context, on);
            FreedScenario(context, on);
            PinnedElsewhereScenario(context, on);
            SplitScenario(context, on);
        }
        AgcDriver::Graphics::SetStableAddressSpace(stable);
        std::puts("stable address space tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
