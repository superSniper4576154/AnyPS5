#include "prx/libc/include/GuestAllocations.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

namespace {

using Spans = std::vector<std::pair<std::uint64_t, std::uint64_t>>;

constexpr std::size_t RegionBytes = 0x40000;
constexpr std::size_t Alignment = 0x10000;

void Require(bool condition, const char* message) {
    if (condition) return;
    std::fprintf(stderr, "guest allocation changes: %s\n", message);
    std::exit(1);
}

std::uint64_t Generation() {
    return GuestAllocations::GuestAllocationsGeneration_nid_postfix();
}

bool Since(std::uint64_t since, Spans& spans, std::uint64_t& current) {
    spans.clear();
    return GuestAllocations::GuestAllocationsChangesSince_nid_no_patch(since, spans, current);
}

bool Covers(Spans spans, std::uint64_t begin, std::uint64_t end) {
    std::sort(spans.begin(), spans.end());
    auto reached = begin;
    for (const auto& [first, last] : spans) {
        if (first > reached) break;
        reached = std::max(reached, last);
        if (reached >= end) return true;
    }
    return reached >= end;
}

struct Region {
    std::unique_ptr<unsigned char[]> storage{new unsigned char[RegionBytes + Alignment]};
    unsigned char* base = reinterpret_cast<unsigned char*>((reinterpret_cast<std::uintptr_t>(storage.get()) + Alignment - 1) & ~(Alignment - 1));
    std::uint64_t At(std::size_t offset) const { return reinterpret_cast<std::uintptr_t>(base) + offset; }
};

void Logged(const Region& region) {
    Spans spans;
    std::uint64_t current = 0;
    Require(!Since(0, spans, current), "a generation older than the log is answered");
    const auto start = Generation();
    Require(Since(start, spans, current) && spans.empty() && current == start, "the current generation reports changes");
    {
        GuestAllocations::Mutation mutation;
        mutation.Add(region.base, 0x10000, true, true, false);
    }
    Require(Since(start, spans, current) && current == start + 1 && Covers(spans, region.At(0), region.At(0x10000)), "an added range is not logged");
    const auto added = current;
    {
        GuestAllocations::Mutation mutation;
        mutation.Protect(region.base + 0x4000, 0x4000, true, false, false, [] {});
    }
    Require(Since(added, spans, current) && Covers(spans, region.At(0), region.At(0x10000)), "a protection does not log the pieces it re-creates");
    Require(!Covers(spans, region.At(0x10000), region.At(0x10001)), "a protection logs memory outside its ranges");
    const auto protectedAt = current;
    {
        GuestAllocations::Mutation mutation;
        mutation.RequireUnpinned(region.base + 0x9000, 0x1000);
    }
    Require(Since(protectedAt, spans, current) && current == protectedAt + 1 && Covers(spans, region.At(0x8000), region.At(0x10000)), "a renewed backing is not logged over its whole range");
    const auto renewed = current;
    {
        GuestAllocations::Mutation mutation;
        mutation.Remove(region.base);
    }
    Require(Since(renewed, spans, current) && Covers(spans, region.At(0), region.At(0x10000)), "a removed allocation is not logged");
    const auto removed = current;
    GuestAllocations::GuestAllocationsInvalidate_nid_postfix(region.At(0x20000), 0x1000);
    Require(Since(removed, spans, current) && current == removed + 1 && Covers(spans, region.At(0x20000), region.At(0x21000)), "an invalidation is not logged");
    Require(Since(start, spans, current) && Covers(spans, region.At(0), region.At(0x10000)) && Covers(spans, region.At(0x20000), region.At(0x21000)), "older changes are not reported with newer ones");
}

void Overflow(const Region& region) {
    Spans spans;
    std::uint64_t current = 0;
    const auto old = Generation();
    for (std::size_t index = 0; index < 20000; ++index) GuestAllocations::GuestAllocationsInvalidate_nid_postfix(region.At(0x30000), 0x10);
    Require(!Since(old, spans, current), "a generation whose changes were dropped is answered");
    const auto recent = Generation();
    GuestAllocations::GuestAllocationsInvalidate_nid_postfix(region.At(0x31000), 0x10);
    Require(Since(recent, spans, current) && spans.size() == 1 && Covers(spans, region.At(0x31000), region.At(0x31010)), "a recent generation is refused after an overflow");
}

void Retiring(const Region& region) {
    Spans spans;
    std::uint64_t current = 0;
    {
        GuestAllocations::Mutation mutation;
        mutation.Add(region.base, 0x10000, true, true, false);
    }
    const auto before = Generation();
    auto lease = GuestAllocations::GuestAllocationsAcquire_nid_postfix();
    Require(std::any_of(lease.begin(), lease.end(), [&](const auto& range) { return range->address == region.At(0); }), "the leased registry misses the range");
    std::atomic<bool> done{false};
    std::thread remover([&] {
        GuestAllocations::Mutation mutation;
        mutation.Remove(region.base);
        done.store(true);
    });
    bool refused = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!refused && std::chrono::steady_clock::now() < deadline) {
        refused = !Since(before, spans, current);
        if (!refused) std::this_thread::yield();
    }
    Require(refused, "changes are answered while a range waits for its lease");
    Require(!done.load(), "a leased range was removed");
    lease.clear();
    remover.join();
    Require(Since(before, spans, current) && Covers(spans, region.At(0), region.At(0x10000)), "the removal after the lease is not logged");
}

bool Holds(const GuestAllocations::Lease& lease, std::uint64_t address) {
    return std::any_of(lease.begin(), lease.end(), [&](const auto& range) { return range->address <= address && address < range->address + range->bytes; });
}

void Delta(const Region& region) {
    using GuestAllocations::DeltaStatus;
    GuestAllocations::RegistryDelta delta;
    {
        GuestAllocations::Mutation mutation;
        mutation.Add(region.base, 0x10000, true, true, true);
        mutation.Add(region.base + 0x10000, 0x8000, true, true, true);
        mutation.Add(region.base + 0x20000, 0x10000, true, true, true);
    }
    const auto before = Generation();
    Require(GuestAllocations::GuestAllocationsDelta_nid_no_patch(before, {}, 64, delta) == DeltaStatus::Complete && delta.generation == before && delta.changed.empty() && delta.retiring.empty() && delta.ranges.empty(), "an unchanged registry has a delta");
    Require(GuestAllocations::GuestAllocationsDelta_nid_no_patch(before, {{region.At(0xf000), region.At(0x10001)}}, 64, delta) == DeltaStatus::Complete && delta.ranges.size() == 2 && Holds(delta.ranges, region.At(0)) && Holds(delta.ranges, region.At(0x10000)), "a delta does not lease the ranges over the spans asked for");
    delta = {};
    {
        GuestAllocations::Mutation mutation;
        mutation.Remove(region.base + 0x10000);
    }
    {
        GuestAllocations::Mutation mutation;
        mutation.Add(region.base + 0x14000, 0x4000, true, true, true);
    }
    Require(GuestAllocations::GuestAllocationsDelta_nid_no_patch(before, {}, 64, delta) == DeltaStatus::Complete && delta.generation == before + 2 && delta.changed.size() == 1 && Covers(delta.changed, region.At(0x10000), region.At(0x18000)), "a delta does not merge the spans changed");
    Require(delta.ranges.size() == 1 && delta.ranges.front()->address == region.At(0x14000), "a delta leases other ranges than the changed ones");
    Require(GuestAllocations::GuestAllocationsDelta_nid_no_patch(before, {}, 1, delta) == DeltaStatus::TooManyChanges, "a delta ignores its limit");
    Require(GuestAllocations::GuestAllocationsDelta_nid_no_patch(0, {}, 64, delta) == DeltaStatus::Truncated, "a delta answers for a generation older than the log");
    auto over = GuestAllocations::GuestAllocationsAcquireOver_nid_no_patch({{region.At(0x18000), region.At(0x20001)}});
    Require(over.size() == 1 && over.front()->address == region.At(0x20000), "a lease over a span holds other ranges");
    over.clear();

    const auto settled = Generation();
    auto held = GuestAllocations::GuestAllocationsAcquireOver_nid_no_patch({{region.At(0), region.At(1)}});
    std::atomic<bool> done{false};
    std::thread remover([&] {
        GuestAllocations::Mutation mutation;
        mutation.Remove(region.base);
        done.store(true);
    });
    GuestAllocations::Spans retiring;
    GuestAllocations::Lease pin;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (retiring.empty() && std::chrono::steady_clock::now() < deadline) {
        GuestAllocations::GuestAllocationsRetiring_nid_no_patch(retiring, pin);
        if (retiring.empty()) std::this_thread::yield();
    }
    Require(Covers(retiring, region.At(0), region.At(0x10000)), "a range waiting for its lease is not reported as retiring");
    Require(GuestAllocations::GuestAllocationsDelta_nid_no_patch(settled, {{region.At(0x20000), region.At(0x20001)}}, 64, delta) == DeltaStatus::Complete && Covers(delta.changed, region.At(0), region.At(0x10000)) && Covers(delta.retiring, region.At(0), region.At(0x10000)), "a delta does not report a retiring range as changed");
    Require(!Holds(delta.ranges, region.At(0)) && Holds(delta.ranges, region.At(0x20000)), "a delta leases a retiring range");
    Require(!Holds(GuestAllocations::GuestAllocationsAcquireOver_nid_no_patch({{region.At(0), region.At(1)}}), region.At(0)), "a lease over a span holds a retiring range");
    Require(!done.load(), "a range held by a lease over its span was removed");
    held.clear();
    delta = {};
    pin.clear();
    remover.join();
    {
        GuestAllocations::Mutation mutation;
        mutation.Remove(region.base + 0x14000);
        mutation.Remove(region.base + 0x20000);
    }
}

void Untracked() {
    Spans spans;
    std::uint64_t current = 0;
    const auto before = Generation();
    {
        GuestAllocations::Mutation mutation;
        mutation.RegisterMainImage();
    }
    Require(!Since(before, spans, current), "changes are answered across an image registration");
    const auto after = Generation();
    Require(Since(after, spans, current) && spans.empty(), "generations after an image registration are refused");
}

}

int main() {
    const Region region;
    Logged(region);
    Overflow(region);
    Retiring(region);
    Delta(region);
    Untracked();
    return 0;
}
