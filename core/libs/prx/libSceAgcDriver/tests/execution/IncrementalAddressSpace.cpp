#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ChunkedList.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestBufferMemory.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "prx/libc/include/GuestArena.hpp"
#include "VulkanTestDevice.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace AgcDriver {

struct VulkanDeviceTestAccess {
    static Graphics::Context ContextOf(const VulkanDevice& device) { return device.graphicsContext(); }
};

}

namespace {

using AgcDriver::Graphics::GuestBufferMemory;
using AgcDriver::Graphics::IncrementalFallback;
using AgcDriver::Graphics::IncrementalSpaceCounters;
using AgcDriver::Graphics::IncrementalSpaceStats;
using AgcDriver::Graphics::Require;

constexpr std::size_t Piece = 65536;
constexpr std::size_t Window = 8u << 20u;
constexpr std::size_t Pieces = 4 * Window / Piece;

void Check(bool condition, const std::string& what) {
    Require(condition, ("incremental address space: " + what).c_str());
}

struct Odd {
    bool operator()(int value) const { return value % 2 != 0; }
};

void ListScenario() {
    using List = AgcDriver::Graphics::ChunkedList<int, 8, Odd>;
    std::mt19937 random(7);
    std::vector<int> plain;
    for (int index = 0; index < 500; ++index) plain.push_back(index);
    List list{std::vector<int>(plain)};
    for (int round = 0; round < 400; ++round) {
        std::vector<List::Edit> edits;
        std::vector<int> items;
        std::vector<int> expected;
        std::size_t at = 0;
        for (int edit = static_cast<int>(random() % 4); edit > 0 && at < plain.size(); --edit) {
            const auto first = at + random() % (plain.size() - at + 1);
            const auto last = std::min(plain.size(), first + random() % 12);
            const auto from = items.size();
            for (auto count = random() % 12; count > 0; --count) items.push_back(static_cast<int>(random() % 1000));
            edits.push_back({first, last, from, items.size()});
            expected.insert(expected.end(), plain.begin() + static_cast<std::ptrdiff_t>(at), plain.begin() + static_cast<std::ptrdiff_t>(first));
            expected.insert(expected.end(), items.begin() + static_cast<std::ptrdiff_t>(from), items.end());
            at = last;
        }
        expected.insert(expected.end(), plain.begin() + static_cast<std::ptrdiff_t>(at), plain.end());
        const auto edited = list.Edited(edits, items);
        Check(edited.size() == expected.size() && std::equal(edited.begin(), edited.end(), expected.begin()), "an edited list differs from the same edits of a plain vector");
        Check(std::equal(list.begin(), list.end(), plain.begin(), plain.end()), "an edit changed the list it was made from");
        for (std::size_t index = 0; index < edited.size(); index += 17) Check(edited[index] == expected[index] && *(edited.begin() + static_cast<std::ptrdiff_t>(index)) == expected[index], "an edited list is indexed wrongly");
        std::vector<int> marked;
        edited.VisitMarked([&](std::size_t index, int value) {
            Check(expected[index] == value, "a marked item is visited with a wrong index");
            marked.push_back(value);
        });
        Check(marked.size() == static_cast<std::size_t>(std::count_if(expected.begin(), expected.end(), Odd{})), "marked items were not all visited");
        if (edits.size() == 1 && plain.size() > 200) Check(edited.SharedChunks(list) + 8 >= list.Chunks(), "one small edit copied the whole list");
        plain = expected;
        list = edited;
        while (plain.size() < 100) {
            plain.push_back(1);
            list = List(std::vector<int>(plain));
        }
    }
}

class Arena {
public:
    Arena() {
#ifdef _WIN32
        memory = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, Pieces * Piece + Window, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
        memory = static_cast<std::uint8_t*>(std::aligned_alloc(Window, Pieces * Piece + Window));
#endif
        Check(memory != nullptr, "cannot allocate guest memory");
        const auto address = reinterpret_cast<std::uintptr_t>(memory);
        base = memory + (Window - address % Window) % Window;
        std::memset(base, 0x5a, Pieces * Piece);
    }
    ~Arena() {
        if (!held.empty()) GuestAllocations::Mutation().Unmap(base, Pieces * Piece, [](const void*, std::size_t, const void*, bool) {});
#ifdef _WIN32
        VirtualFree(memory, 0, MEM_RELEASE);
#else
        std::free(memory);
#endif
    }
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;
    std::uint8_t* At(std::size_t index) const { return base + index * Piece; }
    std::uint64_t Address(std::size_t index) const { return reinterpret_cast<std::uint64_t>(At(index)); }
    void Add(std::size_t index, std::size_t count = 1, bool gpu = true) {
        GuestAllocations::Mutation().Add(At(index), count * Piece, true, true, gpu);
        held.emplace_back(index, count);
    }
    void Remove(std::size_t index) {
        GuestAllocations::Mutation().Remove(At(index));
        std::erase_if(held, [&](const auto& entry) { return entry.first == index; });
    }
    void Resize(std::size_t index, std::size_t count) {
        GuestAllocations::Mutation mutation;
        mutation.Remove(At(index));
        mutation.Add(At(index), count * Piece, true, true, true);
        for (auto& entry : held) {
            if (entry.first == index) entry.second = count;
        }
    }
    void UnmapPart(std::size_t owner, std::size_t index, std::size_t count) {
        GuestAllocations::Mutation().Unmap(At(index), count * Piece, [](const void*, std::size_t, const void*, bool) {});
        const auto entry = std::find_if(held.begin(), held.end(), [&](const auto& item) { return item.first == owner; });
        const auto end = entry->first + entry->second;
        held.erase(entry);
        if (index > owner) held.emplace_back(owner, index - owner);
        if (index + count < end) held.emplace_back(index + count, end - index - count);
    }
    bool Holds(std::size_t index) const {
        return std::any_of(held.begin(), held.end(), [&](const auto& entry) { return entry.first <= index && index < entry.first + entry.second; });
    }
    std::size_t Ranges() const { return held.size(); }

private:
    std::uint8_t* memory = nullptr;
    std::uint8_t* base = nullptr;
    std::vector<std::pair<std::size_t, std::size_t>> held;
};

using Served = std::vector<ShaderRecompiler::BdaAbi::Range>;

Served Build(const AgcDriver::Graphics::Context& context) {
    std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
    GuestBufferMemory memory(context);
    memory.AcquireRegistered();
    memory.Upload(true);
    auto served = memory.AddressRanges();
    memory.WriteBack();
    return served;
}

bool Serves(const Served& served, std::uint64_t address, std::size_t bytes) {
    auto cursor = address;
    for (const auto& range : served) {
        if (range.end <= cursor || range.begin > cursor) continue;
        cursor = range.end;
        if (cursor >= address + bytes) return true;
    }
    return false;
}

bool Touches(const Served& served, std::uint64_t address, std::size_t bytes) {
    return std::any_of(served.begin(), served.end(), [&](const auto& range) { return range.begin < address + bytes && address < range.end; });
}

void RequireServed(const Served& served, const Arena& arena, const std::string& when) {
    for (std::size_t index = 0; index < Pieces; ++index) {
        if (arena.Holds(index)) Check(Serves(served, arena.Address(index), Piece), "a registered piece is not served " + when);
        else Check(!Touches(served, arena.Address(index), Piece), "an unregistered piece is still served " + when);
    }
}

std::uint64_t Fallbacks(const IncrementalSpaceStats& stats) {
    std::uint64_t total = 0;
    for (const auto count : stats.fallbacks) total += count;
    return total;
}

class Expectation {
public:
    explicit Expectation(bool incremental) : incremental(incremental), before(IncrementalSpaceCounters()) {}
    void Patched(const std::string& when, std::uint64_t mostWalked = 4096) const {
        const auto after = IncrementalSpaceCounters();
        Check(after.mismatched == before.mismatched, "a patched space differs from its full rebuild " + when);
        if (!incremental) {
            Check(after.patches == before.patches && Fallbacks(after) == Fallbacks(before) && after.resolutionHits == before.resolutionHits, "the switch is off but was used " + when);
            return;
        }
        Check(after.patches > before.patches, "the space was not patched " + when);
        Check(Fallbacks(after) == Fallbacks(before), "a patch fell back to a full build " + when);
        Check(after.rangesWalked - before.rangesWalked <= mostWalked, "a patch walked more than the changed blocks " + when);
    }

private:
    bool incremental;
    IncrementalSpaceStats before;
};

void FreeScenario(const AgcDriver::Graphics::Context& context, bool on) {
    Arena arena;
    for (std::size_t index = 0; index < Pieces; index += 2) arena.Add(index);
    RequireServed(Build(context), arena, "after the first build");
    for (const std::size_t index : {std::size_t{0}, std::size_t{40}, Window / Piece, Pieces - 2}) {
        const Expectation freed(on);
        arena.Remove(index);
        RequireServed(Build(context), arena, "after a free");
        freed.Patched("after a free", 8 * Window / Piece);
        const Expectation mapped(on);
        arena.Add(index);
        RequireServed(Build(context), arena, "after an allocation");
        mapped.Patched("after an allocation", 8 * Window / Piece);
    }
    const Expectation both(on);
    arena.Remove(10);
    arena.Remove(Pieces - 10);
    arena.Add(11);
    RequireServed(Build(context), arena, "after changes in two blocks");
    both.Patched("after changes in two blocks");
}

void ResizeScenario(const AgcDriver::Graphics::Context& context, bool on) {
    Arena arena;
    arena.Add(0, 4);
    arena.Add(8, 4);
    arena.Add(Window / Piece - 4, 2);
    arena.Add(3 * Window / Piece);
    RequireServed(Build(context), arena, "before a resize");
    for (const std::size_t count : {6, 2, 8, 1}) {
        const Expectation resized(on);
        arena.Resize(8, count);
        RequireServed(Build(context), arena, "after a resize");
        resized.Patched("after a resize");
    }
    const Expectation crossing(on);
    arena.Resize(Window / Piece - 4, 12);
    RequireServed(Build(context), arena, "after a range grew over a block's end");
    crossing.Patched("after a range grew over a block's end");
    const Expectation shrunk(on);
    arena.Resize(Window / Piece - 4, 2);
    RequireServed(Build(context), arena, "after a range shrank from a block's end");
    shrunk.Patched("after a range shrank from a block's end");
    const Expectation large(on);
    arena.Remove(3 * Window / Piece);
    arena.Add(Window / Piece, 2 * Window / Piece + 3);
    RequireServed(Build(context), arena, "after a range longer than a block was mapped");
    large.Patched("after a range longer than a block was mapped");
    const Expectation unmapped(on);
    arena.UnmapPart(Window / Piece, Window / Piece + 40, 8);
    RequireServed(Build(context), arena, "after part of a long range was unmapped");
    unmapped.Patched("after part of a long range was unmapped");
}

void RemapScenario(const AgcDriver::Graphics::Context& context, bool on) {
    Arena arena;
    arena.Add(0, 2);
    arena.Add(2, 2);
    arena.Add(64);
    RequireServed(Build(context), arena, "before a remap");
    const auto address = arena.Address(2);
    std::uint64_t serial = 0;
    if (on) {
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        serial = AgcDriver::Graphics::HostImportSerial(context, address, Piece, true);
        Check(serial != 0, "a registered range has no import before a remap");
    }
    const Expectation remapped(on);
    arena.UnmapPart(2, 2, 2);
    arena.Add(2, 2);
    RequireServed(Build(context), arena, "after a range was unmapped and mapped again");
    remapped.Patched("after a range was unmapped and mapped again");
    if (on) {
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        const auto renewed = AgcDriver::Graphics::HostImportSerial(context, address, Piece, true);
        Check(renewed != 0 && renewed != serial, "a remapped range is still served by the import of its old mapping");
    }
    const Expectation protectedOut(on);
    GuestAllocations::Mutation().Protect(arena.At(64), Piece, true, true, false, [] {});
    auto served = Build(context);
    Check(!Touches(served, arena.Address(64), Piece), "a range made CPU-only is still served");
    protectedOut.Patched("after a range was made CPU-only");
    const Expectation protectedIn(on);
    GuestAllocations::Mutation().Protect(arena.At(64), Piece, true, true, true, [] {});
    RequireServed(Build(context), arena, "after a range was made GPU-visible");
    protectedIn.Patched("after a range was made GPU-visible");
}

void UnrelatedScenario(const AgcDriver::Graphics::Context& context, bool on) {
    Arena arena;
    for (std::size_t index = 0; index < 32; index += 2) arena.Add(index);
    const auto first = Build(context);
    const auto before = IncrementalSpaceCounters();
    const auto space = AgcDriver::Graphics::AddressSpaceCounters();
    arena.Add(101, 1, false);
    const auto kept = Build(context);
    arena.Remove(101);
    static_cast<void>(Build(context));
    const auto after = IncrementalSpaceCounters();
    Check(kept.size() == first.size() && std::memcmp(kept.data(), first.data(), kept.size() * sizeof(kept.front())) == 0, "a CPU-only range changed the address table");
    if (on) {
        Check(after.keptInPlace == before.keptInPlace + 2 && after.patches == before.patches, "a CPU-only change did not keep the space in place");
        Check(AgcDriver::Graphics::AddressSpaceCounters().hits == space.hits + 2, "a space kept in place was not served from the cache");
    } else {
        Check(after.keptInPlace == before.keptInPlace, "the switch is off but kept a space in place");
    }
}

void TruncationScenario(const AgcDriver::Graphics::Context& context, bool on) {
    Arena arena;
    for (std::size_t index = 0; index < 16; index += 2) arena.Add(index);
    RequireServed(Build(context), arena, "before the change log overflows");
    const auto before = IncrementalSpaceCounters();
    for (int round = 0; round < 10000; ++round) {
        arena.Add(21);
        arena.Remove(21);
    }
    arena.Remove(4);
    RequireServed(Build(context), arena, "after the change log overflowed");
    auto after = IncrementalSpaceCounters();
    const auto moved = [&](IncrementalFallback reason) { return after.fallbacks[static_cast<std::size_t>(reason)] - before.fallbacks[static_cast<std::size_t>(reason)]; };
    if (on) Check(after.patches == before.patches && moved(IncrementalFallback::Reconcile) + moved(IncrementalFallback::LogTruncated) + moved(IncrementalFallback::SpanLimit) == 1, "an overflowed change log did not fall back to one full build");
    const Expectation again(on);
    arena.Add(4);
    RequireServed(Build(context), arena, "after the fallback");
    again.Patched("after the fallback");
}

void BurstScenario(const AgcDriver::Graphics::Context& context, bool on) {
    Arena arena;
    constexpr std::size_t small = 4096;
    constexpr std::size_t count = 4200;
    const auto at = [&](std::size_t index) { return arena.At(0) + index * small; };
    for (std::size_t index = 0; index < count; ++index) GuestAllocations::Mutation().Add(at(index), small, true, true, true);
    static_cast<void>(Build(context));
    const auto start = IncrementalSpaceCounters();
    for (std::size_t index = 0; index < 500; ++index) GuestAllocations::Mutation().Remove(at(index));
    auto served = Build(context);
    Check(!Touches(served, arena.Address(0), 500 * small) && Serves(served, arena.Address(0) + 500 * small, (count - 500) * small), "a build after many frees serves the wrong ranges");
    const auto patched = IncrementalSpaceCounters();
    if (on) Check(patched.patches == start.patches + 1 && Fallbacks(patched) == Fallbacks(start), "a burst of frees was not patched");
    for (std::size_t index = 0; index < 500; ++index) GuestAllocations::Mutation().Add(at(index), small, true, true, true);
    static_cast<void>(Build(context));
    const auto before = IncrementalSpaceCounters();
    for (std::size_t index = 0; index < count; ++index) GuestAllocations::Mutation().Remove(at(index));
    served = Build(context);
    const auto after = IncrementalSpaceCounters();
    Check(!Touches(served, arena.Address(0), count * small), "a build after a burst of frees serves a freed range");
    if (on) Check(after.waiterTrims <= before.waiterTrims + 4097 && Fallbacks(after) == Fallbacks(before) + 1, "a burst of frees over the limit did not fall back to one full build");
}

void PendingWritesScenario(AgcDriver::VulkanDevice& device, const AgcDriver::Graphics::Context& context, bool on) {
    Arena arena;
    for (std::size_t index = 0; index < 16; ++index) arena.Add(index);
    for (std::size_t index = Window / Piece; index < Window / Piece + 16; ++index) arena.Add(index);
    RequireServed(Build(context), arena, "before GPU writes");
    const std::array<std::uint32_t, 4> closePattern{0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u};
    const std::array<std::uint32_t, 4> distantPattern{0x55555555u, 0x66666666u, 0x77777777u, 0x88888888u};
    for (int round = 0; round < 4; ++round) {
        const auto beside = static_cast<std::size_t>(3 + round);
        const auto away = Window / Piece + 5;
        std::memset(arena.At(beside), 0, Piece);
        std::memset(arena.At(away), 0, Piece);
        const Expectation patched(on);
        {
            std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
            Check(device.FillBuffer(arena.Address(beside), Piece, closePattern) && device.FillBuffer(arena.Address(away), Piece, distantPattern), "the device did not fill an imported range");
        }
        arena.Remove(beside + 1);
        RequireServed(Build(context), arena, "with GPU writes pending");
        arena.Add(beside + 1);
        RequireServed(Build(context), arena, "with GPU writes pending and the range mapped again");
        {
            std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
            device.WaitIdle();
        }
        patched.Patched("with GPU writes pending");
        for (std::size_t offset = 0; offset < Piece; offset += sizeof(closePattern)) {
            Check(std::memcmp(arena.At(beside) + offset, closePattern.data(), sizeof(closePattern)) == 0, "a pending GPU write beside a freed range was lost");
            Check(std::memcmp(arena.At(away) + offset, distantPattern.data(), sizeof(distantPattern)) == 0, "a pending GPU write outside the patched blocks was lost");
        }
    }
}

void LookupScenario(const AgcDriver::Graphics::Context& context, bool on) {
    Arena arena;
    for (std::size_t index = 0; index < 64; index += 2) arena.Add(index);
    static_cast<void>(Build(context));
    const auto bound = [&](std::size_t index) {
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        GuestBufferMemory memory(context);
        memory.AddReadable(arena.Address(index), Piece);
        memory.Upload(false);
        std::uint32_t adjustment = 0;
        const auto view = memory.Descriptor(arena.Address(index), Piece, adjustment);
        const auto direct = memory.DirectRegions();
        memory.WriteBack();
        Check(view.buffer != VK_NULL_HANDLE, "a descriptor upload bound nothing");
        return direct.has_value();
    };
    Check(bound(8), "a registered range is not bound through its import");
    auto before = IncrementalSpaceCounters();
    for (int round = 0; round < 8; ++round) Check(bound(8), "a registered range lost its import");
    auto after = IncrementalSpaceCounters();
    if (on) Check(after.resolutionHits >= before.resolutionHits + 8, "repeated lookups of one range did not reuse its resolution");
    else Check(after.resolutionHits == before.resolutionHits, "the switch is off but lookups used the resolution cache");

    const auto importOf = [&](std::size_t index) {
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        const auto* entry = AgcDriver::Graphics::HostImportFor(context, arena.Address(index), Piece, AgcDriver::Graphics::ImportRequester::Access);
        Check(entry != nullptr && entry->base <= arena.Address(index) && arena.Address(index) + Piece <= entry->base + entry->bytes, "a lookup returned no import of the range");
        return AgcDriver::Graphics::HostImportSerial(context, arena.Address(index), Piece, false);
    };
    const auto serial = importOf(8);
    const auto other = importOf(30);
    before = IncrementalSpaceCounters();
    arena.Remove(8);
    {
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        Check(AgcDriver::Graphics::HostImportFor(context, arena.Address(8), Piece, AgcDriver::Graphics::ImportRequester::Access) == nullptr, "a lookup returned the retired import of a freed range");
    }
    Check(importOf(30) == other, "a free elsewhere replaced an unrelated import");
    arena.Add(8);
    Check(importOf(8) != serial, "a lookup returned the retired import of a range mapped again");
    Check(bound(8), "a range mapped again is not bound through its import");
    after = IncrementalSpaceCounters();
    if (on) Check(after.reconciledFromLog > before.reconciledFromLog && after.reconciledWhole == before.reconciledWhole, "lookups after a small change walked every import");
}

void JoinedScenario(const AgcDriver::Graphics::Context& context, bool on) {
    Arena arena;
    const auto edge = Window / Piece;
    arena.Add(edge - 2, 2);
    arena.Add(edge, 2);
    arena.Add(edge + 4);
    static_cast<void>(Build(context));
    const auto address = arena.Address(edge - 1);
    {
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        const auto* entry = AgcDriver::Graphics::HostImportJoinedFor(context, address, 2 * Piece);
        Check(entry != nullptr && entry->base <= address && entry->base + entry->bytes >= address + 2 * Piece, "two neighbours were not joined into one import");
    }
    const Expectation joined(on);
    RequireServed(Build(context), arena, "after two neighbours were joined across a block's end");
    joined.Patched("after two neighbours were joined across a block's end");
    const Expectation split(on);
    arena.Remove(edge);
    RequireServed(Build(context), arena, "after half of a joined import was freed");
    split.Patched("after half of a joined import was freed");
}

class AliasedViews {
public:
    AliasedViews() {
#ifdef _WIN32
        section = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_EXECUTE_READWRITE, 0, static_cast<DWORD>(Bytes), nullptr);
        Check(section != nullptr, "cannot create shared memory");
        for (auto& view : views) {
            view = static_cast<std::uint8_t*>(GuestArena::GuestArenaAllocate_nid_postfix(Bytes, Piece));
            Check(view != nullptr, "cannot reserve guest memory for a shared view");
            GuestArena::GuestArenaMap_nid_postfix(view, Bytes, section, 0, PAGE_READWRITE);
        }
#else
        const int file = memfd_create("incremental-address-space", 0);
        Check(file >= 0 && ftruncate(file, static_cast<off_t>(Bytes)) == 0, "cannot create shared memory");
        for (auto& view : views) {
            const auto mapped = mmap(nullptr, Bytes, PROT_READ | PROT_WRITE, MAP_SHARED, file, 0);
            Check(mapped != MAP_FAILED, "cannot map shared memory twice");
            view = static_cast<std::uint8_t*>(mapped);
        }
        close(file);
#endif
    }
    ~AliasedViews() {
        for (const std::size_t view : {0, 1}) {
            if (registered[view]) Remove(view);
#ifdef _WIN32
            GuestArena::GuestArenaReset_nid_postfix(views[view], Bytes);
            GuestArena::GuestArenaRelease_nid_postfix(views[view], Bytes);
#else
            munmap(views[view], Bytes);
#endif
        }
#ifdef _WIN32
        GuestArena::GuestArenaForgetSection_nid_postfix(section);
        CloseHandle(section);
#endif
    }
    AliasedViews(const AliasedViews&) = delete;
    AliasedViews& operator=(const AliasedViews&) = delete;
    void Add(std::size_t view) {
        GuestAllocations::Mutation().Add(views[view], Bytes, true, true, true);
        registered[view] = true;
    }
    void Remove(std::size_t view) {
        GuestAllocations::Mutation().Remove(views[view]);
        registered[view] = false;
    }
    std::uint8_t* At(std::size_t view) const { return views[view]; }
    std::uint64_t Address(std::size_t view) const { return reinterpret_cast<std::uint64_t>(views[view]); }
    static constexpr std::size_t Bytes = 4 * Piece;

private:
#ifdef _WIN32
    HANDLE section = nullptr;
#endif
    std::array<std::uint8_t*, 2> views{};
    std::array<bool, 2> registered{};
};

void AliasedScenario(AgcDriver::VulkanDevice& device, const AgcDriver::Graphics::Context& context, bool on) {
    AliasedViews views;
    views.Add(0);
    views.Add(1);
    auto served = Build(context);
    Check(Serves(served, views.Address(0), views.Bytes) && Serves(served, views.Address(1), views.Bytes), "two mappings of the same memory are not both served");
    const std::array<std::uint32_t, 4> pattern{0x12345678u, 0x9abcdef0u, 0x0fedcba9u, 0x87654321u};
    for (const std::size_t freed : {1, 0}) {
        const auto kept = 1 - freed;
        std::memset(views.At(kept), 0, views.Bytes);
        const Expectation patched(on);
        bool filled = false;
        {
            std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
            filled = device.FillBuffer(views.Address(kept), views.Bytes, pattern);
        }
        views.Remove(freed);
        served = Build(context);
        Check(!Touches(served, views.Address(freed), views.Bytes), "a freed alias is still served");
        Check(Serves(served, views.Address(kept), views.Bytes), "freeing an alias dropped the other mapping");
        {
            std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
            device.WaitIdle();
        }
        for (std::size_t offset = 0; filled && offset < views.Bytes; offset += sizeof(pattern)) Check(std::memcmp(views.At(freed) + offset, pattern.data(), sizeof(pattern)) == 0, "a pending GPU write through the remaining alias was lost");
        views.Add(freed);
        served = Build(context);
        Check(Serves(served, views.Address(0), views.Bytes) && Serves(served, views.Address(1), views.Bytes), "an alias mapped again is not served");
        patched.Patched("after an alias was freed and mapped again");
    }
}

void PartialOverlapScenario(const AgcDriver::Graphics::Context& context, bool on) {
    Arena arena;
    for (std::size_t index = 0; index < 16; index += 2) arena.Add(index);
    static_cast<void>(Build(context));
    const auto straddling = [&](std::size_t index) {
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        GuestBufferMemory memory(context);
        memory.AcquireRegistered();
        memory.AddReadable(arena.Address(index) + Piece / 2, Piece);
        memory.Upload(true);
        std::uint32_t adjustment = 0;
        Check(memory.Descriptor(arena.Address(index) + Piece / 2, Piece, adjustment).buffer != VK_NULL_HANDLE, "a descriptor over half a registered range bound nothing");
        Check(Serves(memory.AddressRanges(), arena.Address(index), Piece + Piece / 2), "a range half covered by a descriptor is not served");
        memory.WriteBack();
    };
    straddling(4);
    const Expectation patched(on);
    arena.Remove(8);
    straddling(4);
    RequireServed(Build(context), arena, "after a build with a descriptor over half a registered range");
    arena.Add(8);
    straddling(8);
    RequireServed(Build(context), arena, "after a descriptor over half a range mapped again");
    patched.Patched("around descriptors over half a registered range");
}

void SplitScenario(const AgcDriver::Graphics::Context& context, bool on) {
    if (!on) return;
    Arena arena;
    arena.Add(0, 2);
    arena.Add(8, 2);
    static_cast<void>(Build(context));
    arena.Add(101, 1, false);
    {
        GuestBufferMemory unordered(context);
        Check(!unordered.AcquireRegisteredUnordered().has_value(), "an unlocked stage A refused a space a CPU-only change left as it is");
        unordered.UploadPrepare(true);
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        Check(!unordered.CommitUnordered().has_value(), "an unlocked stage A was refused at commit");
        unordered.UploadFinish(true);
        Check(Serves(unordered.AddressRanges(), arena.Address(8), 2 * Piece), "a committed stage A does not serve a registered range");
        unordered.WriteBack();
    }
    {
        GuestBufferMemory unordered(context);
        Check(!unordered.AcquireRegisteredUnordered().has_value(), "an unlocked stage A refused an unchanged space");
        unordered.UploadPrepare(true);
        arena.Remove(8);
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        Check(unordered.CommitUnordered().has_value(), "a stage A over a space whose range was freed committed");
    }
    arena.Remove(101);
    RequireServed(Build(context), arena, "after a range was freed during stage A");
}

void HeldBuildScenario(const AgcDriver::Graphics::Context& context, bool on) {
    Arena arena;
    for (std::size_t index = 0; index < 8; index += 2) arena.Add(index);
    static_cast<void>(Build(context));
    auto memory = std::make_unique<GuestBufferMemory>(context);
    {
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        memory->AcquireRegistered();
        memory->Upload(true);
    }
    std::atomic<bool> freed{false};
    std::thread guest([&] {
        GuestAllocations::Mutation().Remove(arena.At(2));
        freed.store(true);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const bool early = freed.load();
    {
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        memory->WriteBack();
        memory.reset();
    }
    guest.join();
    Check(!early, "a range was freed under a build that still maps it");
    const auto served = Build(context);
    Check(!Touches(served, arena.Address(2), Piece) && Serves(served, arena.Address(0), Piece) && Serves(served, arena.Address(4), Piece), "a build after a delayed free serves the wrong ranges");
    GuestAllocations::Mutation().Add(arena.At(2), Piece, true, true, true);
    RequireServed(Build(context), arena, "after a delayed free and a new mapping");
}

void RandomScenario(const AgcDriver::Graphics::Context& context, bool on) {
    Arena arena;
    std::mt19937 random(11);
    for (std::size_t index = 0; index < Pieces; index += 8) arena.Add(index, 1 + random() % 8);
    static_cast<void>(Build(context));
    const auto before = IncrementalSpaceCounters();
    for (int round = 0; round < 150; ++round) {
        for (auto changes = 1 + random() % 4; changes > 0; --changes) {
            const auto index = random() % (Pieces / 8) * 8;
            if (arena.Holds(index)) {
                if (random() % 2 == 0) arena.Resize(index, 1 + random() % 8);
                else arena.Remove(index);
            } else {
                arena.Add(index, 1 + random() % 8);
            }
        }
        RequireServed(Build(context), arena, "after random changes");
    }
    const auto after = IncrementalSpaceCounters();
    Check(after.mismatched == before.mismatched, "a patched space differs from its full rebuild after random changes");
    if (on) Check(after.patches >= before.patches + 140 && Fallbacks(after) == Fallbacks(before), "random changes fell back to full builds");
}

}

int main() {
    try {
        ListScenario();
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        if (!AgcDriver::Graphics::AddressSpaceCounters().enabled) {
            std::puts("skipped, the address space cache is off (APS5_NO_ADDRESS_SPACE_CACHE)");
            return VulkanTestSkipped;
        }
        const auto context = AgcDriver::VulkanDeviceTestAccess::ContextOf(*device);
        if (context.hostImportAlignment == 0) {
            std::puts("skipped, the device does not import guest memory");
            return VulkanTestSkipped;
        }
        const bool configured = AgcDriver::Graphics::IncrementalAddressSpace();
        for (const bool on : {true, false, true}) {
            AgcDriver::Graphics::SetIncrementalAddressSpace(on);
            static_cast<void>(Build(context));
            FreeScenario(context, on);
            ResizeScenario(context, on);
            RemapScenario(context, on);
            UnrelatedScenario(context, on);
            TruncationScenario(context, on);
            BurstScenario(context, on);
            PendingWritesScenario(*device, context, on);
            LookupScenario(context, on);
            JoinedScenario(context, on);
            AliasedScenario(*device, context, on);
            PartialOverlapScenario(context, on);
            SplitScenario(context, on);
            HeldBuildScenario(context, on);
            RandomScenario(context, on);
        }
        AgcDriver::Graphics::SetIncrementalAddressSpace(configured);
        const auto stats = IncrementalSpaceCounters();
        if (std::getenv("APS5_VERIFY_INCREMENTAL_ADDRESS_SPACE") != nullptr) Check(stats.verified != 0, "no patched space was verified");
        std::printf("incremental address space tests passed: %llu patches, %llu verified, %llu verify skipped, %llu kept in place\n", static_cast<unsigned long long>(stats.patches), static_cast<unsigned long long>(stats.verified), static_cast<unsigned long long>(stats.verifySkipped), static_cast<unsigned long long>(stats.keptInPlace));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
