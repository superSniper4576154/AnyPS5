#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/BdaResources.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestBufferMemory.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "BdaAbi.hpp"
#include "Recompiler.hpp"
#include "VulkanTestDevice.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#else
#include <unistd.h>
#endif
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace Abi = ShaderRecompiler::BdaAbi;
using AgcDriver::Graphics::BdaResources;
using AgcDriver::Graphics::GuestBufferMemory;
using AgcDriver::Graphics::Require;
using Range = Abi::Range;

std::string Hex(std::uint64_t value) {
    char text[24];
    std::snprintf(text, sizeof(text), "0x%llx", static_cast<unsigned long long>(value));
    return text;
}

std::vector<std::uint32_t> TableWords(const std::vector<Range>& ranges, const std::vector<std::uint32_t>& index) {
    std::vector<std::uint32_t> words(Abi::RangeWords(ranges.size()) + index.size());
    const Abi::Header header{Abi::Version, static_cast<std::uint32_t>(ranges.size()), sizeof(Range), 0};
    std::memcpy(words.data(), &header, sizeof(header));
    if (!ranges.empty()) std::memcpy(words.data() + sizeof(header) / sizeof(std::uint32_t), ranges.data(), ranges.size() * sizeof(Range));
    std::copy(index.begin(), index.end(), words.begin() + static_cast<std::ptrdiff_t>(Abi::RangeWords(ranges.size())));
    return words;
}

std::uint64_t BeginAt(const std::vector<std::uint32_t>& words, std::uint32_t index) {
    const auto at = Abi::RangeWords(index);
    return static_cast<std::uint64_t>(words[at]) | static_cast<std::uint64_t>(words[at + 1u]) << 32u;
}

std::uint32_t IndexedSearch(const std::vector<std::uint32_t>& words, std::uint64_t address, std::uint32_t& window) {
    auto [lower, upper] = Abi::PageIndexBounds(words.data(), words.size(), address);
    Require(lower <= upper && upper <= words[1], "page index: bounds " + std::to_string(lower) + ".." + std::to_string(upper) + " for " + Hex(address) + " leave the table");
    window = upper - lower;
    while (lower < upper) {
        const auto middle = lower + (upper - lower) / 2u;
        if (address < BeginAt(words, middle)) upper = middle;
        else lower = middle + 1u;
    }
    return lower;
}

std::uint32_t WholeSearch(const std::vector<Range>& ranges, std::uint64_t address) {
    return static_cast<std::uint32_t>(std::upper_bound(ranges.begin(), ranges.end(), address, [](std::uint64_t value, const Range& range) { return value < range.begin; }) - ranges.begin());
}

struct IndexCheck {
    bool indexed = false;
    double meanWindow = 0.0;
    std::uint32_t widestWindow = 0;
};

constexpr std::uint64_t UnmappedBlock = 0x100000000000;

void AddFarProbes(std::vector<std::uint64_t>& probes, std::uint64_t low, std::uint64_t high) {
    for (std::uint32_t bit = 0; bit < 64u; ++bit) {
        const auto distance = std::uint64_t{1} << bit;
        if (low >= distance) probes.push_back(low - distance);
        if (high <= std::numeric_limits<std::uint64_t>::max() - distance) probes.push_back(high + distance);
    }
    for (std::uint64_t step = 0; step < 4u; ++step) probes.push_back(UnmappedBlock + step * 0x100000u);
    probes.insert(probes.end(), {low / 2u, high + (std::numeric_limits<std::uint64_t>::max() - high) / 2u});
}

IndexCheck CheckRanges(const std::string& name, std::vector<Range> ranges, std::mt19937_64& random) {
    std::stable_sort(ranges.begin(), ranges.end(), [](const Range& left, const Range& right) { return left.begin < right.begin; });
    std::vector<std::uint32_t> index;
    IndexCheck check;
    check.indexed = Abi::BuildPageIndex(ranges.data(), ranges.size(), index);
    Require(check.indexed != index.empty(), "page index: " + name + " returned words without an index or an index without words");
    const auto words = TableWords(ranges, index);
    if (check.indexed) {
        Require(Abi::PageIndexWords(words.data(), words.size()) == index.size(), "page index: " + name + " has a trailer that does not count its words");
        Require(index.size() % (sizeof(Range) / sizeof(std::uint32_t)) == 0u && index.size() <= Abi::PageIndexMaxWords, "page index: " + name + " is not padded to whole ranges or is past the cap");
        Require((words.size() - 4u - index.size()) / 8u == ranges.size(), "page index: " + name + " breaks the range count the shader checks");
    } else {
        Require(Abi::PageIndexWords(words.data(), words.size()) == 0u, "page index: " + name + " without an index reads as indexed");
    }
    std::vector<std::uint64_t> probes{0u, 1u, std::numeric_limits<std::uint64_t>::max(), std::numeric_limits<std::uint64_t>::max() - 1u};
    for (const auto& range : ranges) {
        for (const auto address : {range.begin - 1u, range.begin, range.begin + 1u, range.begin + (range.end - range.begin) / 2u, range.end - 1u, range.end, range.end + 1u}) probes.push_back(address);
    }
    const auto low = ranges.empty() ? 0u : ranges.front().begin;
    const auto high = ranges.empty() ? 0u : ranges.back().end;
    AddFarProbes(probes, low, high);
    std::uniform_int_distribution<std::uint64_t> anywhere;
    std::uniform_int_distribution<std::uint64_t> inside(low, std::max(low, high));
    for (std::size_t probe = 0; probe < 4096u; ++probe) probes.push_back(probe % 4u == 0u ? anywhere(random) : inside(random));
    std::uint64_t windows = 0;
    for (const auto address : probes) {
        std::uint32_t window = 0;
        const auto found = IndexedSearch(words, address, window);
        const auto expected = WholeSearch(ranges, address);
        Require(found == expected, "page index: " + name + " found range " + std::to_string(found) + " for " + Hex(address) + " where the binary search finds " + std::to_string(expected));
        windows += window;
        check.widestWindow = std::max(check.widestWindow, window);
    }
    check.meanWindow = static_cast<double>(windows) / static_cast<double>(probes.size());
    std::printf("page index: %s: %zu ranges, %s, mean search window %.2f, widest %u\n", name.c_str(), ranges.size(), check.indexed ? ("indexed in " + std::to_string(index.size()) + " words").c_str() : "searched whole", check.meanWindow, check.widestWindow);
    return check;
}

Range Make(std::uint64_t begin, std::uint64_t end, std::uint32_t permissions = Abi::Read | Abi::Write) {
    return {begin, end, 0x100000000ull + begin, permissions, 0u};
}

int RunCpu() {
    std::mt19937_64 random(0x5eed0bdaull);
    {
        std::vector<Range> ranges;
        std::uniform_int_distribution<std::uint64_t> where(0x100000000ull, 0x100000000ull + (std::uint64_t{1} << 40u));
        std::uniform_int_distribution<std::uint64_t> size(1u, 1u << 20u);
        for (std::size_t index = 0; index < 20000u; ++index) {
            const auto begin = where(random);
            ranges.push_back(Make(begin, begin + size(random), index % 3u == 0u ? Abi::Read : Abi::Read | Abi::Write));
        }
        const auto check = CheckRanges("random ranges over 1 TiB", ranges, random);
        Require(check.indexed && check.meanWindow <= 2.0, "page index: random ranges over 1 TiB are not narrowed to a short search");
    }
    {
        std::vector<Range> ranges;
        std::uint64_t at = 0x200000000ull;
        std::uniform_int_distribution<std::uint64_t> gap(0u, 1u << 16u);
        std::uniform_int_distribution<std::uint64_t> size(16u, 1u << 14u);
        for (std::size_t index = 0; index < 18700u; ++index) {
            at += gap(random);
            const auto bytes = size(random);
            ranges.push_back(Make(at, at + bytes));
            at += bytes;
        }
        const auto check = CheckRanges("packed ranges with gaps", ranges, random);
        Require(check.indexed && check.meanWindow <= 2.0, "page index: packed ranges are not narrowed to a short search");
    }
    {
        std::vector<Range> ranges;
        for (std::uint64_t index = 0; index < 5000u; ++index) ranges.push_back(Make(0x300000000ull + index * 16u, 0x300000000ull + index * 16u + 8u));
        ranges.push_back(Make(0x7f0000000000ull, 0x7f0000001000ull));
        ranges.push_back(Make(0x10000ull, 0x20000ull));
        CheckRanges("many tiny ranges in one page among far ones", ranges, random);
    }
    {
        std::vector<Range> ranges;
        ranges.push_back(Make(0u, std::uint64_t{1} << 40u));
        ranges.push_back(Make(std::uint64_t{1} << 41u, std::uint64_t{1} << 62u));
        ranges.push_back(Make(std::uint64_t{1} << 63u, std::numeric_limits<std::uint64_t>::max() - 0x10000u));
        ranges.push_back(Make(std::numeric_limits<std::uint64_t>::max() - 0x1000u, std::numeric_limits<std::uint64_t>::max(), Abi::Read));
        ranges.push_back(Make(std::numeric_limits<std::uint64_t>::max() - 0x10u, std::numeric_limits<std::uint64_t>::max()));
        CheckRanges("huge ranges up to the top of the address space", ranges, random);
    }
    {
        std::vector<Range> ranges;
        for (std::uint64_t index = 0; index < 64u; ++index) ranges.push_back(Make(std::numeric_limits<std::uint64_t>::max() - 0x100000u + index * 0x4000u, std::numeric_limits<std::uint64_t>::max() - 0x100000u + index * 0x4000u + 0x2000u));
        CheckRanges("ranges packed at the top of the address space", ranges, random);
    }
    {
        std::vector<Range> ranges;
        for (std::uint64_t index = 0; index < 600u; ++index) {
            const auto begin = 0x400000000ull + (index / 3u) * 0x1000u;
            ranges.push_back(Make(begin, begin + 0x100u * (index % 3u + 1u), index % 2u == 0u ? Abi::Read : Abi::Read | Abi::Write));
        }
        CheckRanges("ranges sharing begins", ranges, random);
    }
    {
        std::vector<Range> ranges;
        for (std::uint64_t index = 0; index < 4096u; ++index) {
            const auto begin = (index < 2048u ? 0x500000000ull : 0x900000000000ull) + (index % 2048u) * 0x10000u;
            ranges.push_back(Make(begin, begin + 0x8000u));
        }
        CheckRanges("two clusters far apart", ranges, random);
    }
    for (std::size_t count : {1u, 2u, 3u, 63u, 64u, 65u, 1000u}) {
        std::vector<Range> ranges;
        std::uniform_int_distribution<std::uint64_t> where(0u, std::numeric_limits<std::uint64_t>::max() - 0x10000u);
        for (std::size_t index = 0; index < count; ++index) {
            const auto begin = where(random);
            ranges.push_back(Make(begin, begin + 0x1000u));
        }
        CheckRanges(std::to_string(count) + " ranges anywhere", ranges, random);
    }
    {
        std::vector<Range> none;
        std::vector<std::uint32_t> index;
        Require(!Abi::BuildPageIndex(none.data(), none.size(), index) && index.empty(), "page index: an empty table got an index");
        std::vector<Range> unordered{Make(0x2000u, 0x3000u), Make(0x1000u, 0x1800u)};
        Require(!Abi::BuildPageIndex(unordered.data(), unordered.size(), index) && index.empty(), "page index: ranges out of order got an index");
        const auto words = TableWords(none, {});
        std::uint32_t window = 0;
        Require(IndexedSearch(words, 0x1234u, window) == 0u, "page index: an empty table found a range");
    }
    {
        std::vector<Range> ranges;
        constexpr std::size_t count = std::size_t{1} << 20u;
        ranges.reserve(count);
        for (std::size_t index = 0; index < count; ++index) {
            const auto begin = 0x1000000000ull + static_cast<std::uint64_t>(index / 3u) * 3u * 0x1000u + (index % 3u) * 0x10u;
            ranges.push_back(Make(begin, begin + 0x10u));
        }
        std::vector<std::uint32_t> index;
        Require(!Abi::BuildPageIndex(ranges.data(), ranges.size(), index) && index.empty(), "page index: a table whose index passes the cap was indexed");
        const auto words = TableWords(ranges, index);
        for (const auto address : {ranges[0].begin, ranges[count / 2u].begin + 4u, ranges.back().end + 0x1000u, std::uint64_t{0x10}}) {
            std::uint32_t window = 0;
            Require(IndexedSearch(words, address, window) == WholeSearch(ranges, address) && window == count, "page index: a table past the cap is not searched whole");
        }
        std::puts("page index: a table past the index cap is searched whole");
    }
    std::puts("BDA page index CPU tests passed");
    return 0;
}

constexpr std::uint32_t Threads = 64;
constexpr std::size_t Slots = 4096;
constexpr std::uint32_t OutputBase = 0x800;
constexpr std::uint32_t OutputDwords = 8;
constexpr std::uint32_t InputDwords = OutputBase / 4u;
constexpr std::uint32_t Fill = 0xcdcdcdcdu;

alignas(256) constexpr std::array<std::uint32_t, 33> Code{
    0x34040082, 0x34060085, 0x4a0606ff, OutputBase,
    0xdc308010, 0x04000002, 0xdc308014, 0x05000002, 0xdc308018, 0x06000002,
    0xdc308403, 0x07000002,
    0xf4000100, 0xfa000203, 0xf4000140, 0xfa0002f6,
    0xbf8c3f70, 0xbf8cc07f, 0x7e100204, 0x7e120205,
    0xdc708000, 0x00000403, 0xdc708004, 0x00000503, 0xdc708008, 0x00000603, 0xdc70800c, 0x00000703,
    0xdc708010, 0x00000803, 0xdc708014, 0x00000903, 0xbf810000};

struct Slot {
    std::size_t index;
    bool writable;
};

constexpr std::array<Slot, 12> Registered{{{0, true}, {1, true}, {3, true}, {4, false}, {5, true}, {9, true}, {10, true}, {11, true}, {20, true}, {40, true}, {41, false}, {Slots - 1u, true}}};

class GuestSlots {
public:
    explicit GuestSlots(std::size_t slotBytes) : slotBytes(slotBytes) {
#ifdef _WIN32
        data = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, slotBytes * Slots, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
        data = static_cast<std::uint8_t*>(std::aligned_alloc(slotBytes, slotBytes * Slots));
#endif
        Require(data != nullptr, "BDA page index: cannot allocate guest slots");
    }

    ~GuestSlots() {
        Unregister();
#ifdef _WIN32
        VirtualFree(data, 0, MEM_RELEASE);
#else
        std::free(data);
#endif
    }

    GuestSlots(const GuestSlots&) = delete;
    GuestSlots& operator=(const GuestSlots&) = delete;

    void Register() {
        if (registered) return;
        for (const auto& slot : Registered) GuestAllocations::Mutation().Add(At(slot.index), slotBytes, true, slot.writable, true);
        registered = true;
    }

    void Unregister() {
        if (!registered) return;
        for (const auto& slot : Registered) GuestAllocations::Mutation().Remove(At(slot.index));
        registered = false;
    }

    std::uint8_t* At(std::size_t index) const { return data + index * slotBytes; }
    std::uint64_t Address(std::size_t index) const { return reinterpret_cast<std::uintptr_t>(At(index)); }
    std::size_t Bytes() const { return slotBytes; }

private:
    std::size_t slotBytes;
    std::uint8_t* data = nullptr;
    bool registered = false;
};

void SetPageIndex(bool on) {
    Require(setenv("APS5_BDA_PAGE_INDEX", on ? "1" : "0", 1) == 0, "BDA page index: cannot set APS5_BDA_PAGE_INDEX");
    Require(Abi::PageIndexEnabled() == on, "BDA page index: APS5_BDA_PAGE_INDEX did not change");
}

std::vector<std::uint32_t> Initial(std::size_t bytes) {
    std::vector<std::uint32_t> memory(bytes / 4u, Fill);
    for (std::uint32_t dword = 0; dword < InputDwords; ++dword) memory[dword] = 0x61000000u + dword * 0x00010307u;
    return memory;
}

std::uint32_t LittleWord(const std::vector<std::uint32_t>& memory, std::uint32_t address) {
    std::uint32_t value = 0;
    for (std::uint32_t byte = 0; byte < 4u; ++byte) {
        const std::uint32_t at = address + byte;
        value |= ((memory[at / 4u] >> (at % 4u * 8u)) & 0xffu) << (byte * 8u);
    }
    return value;
}

std::vector<std::uint32_t> Expected(std::size_t bytes) {
    const auto initial = Initial(bytes);
    auto memory = initial;
    for (std::uint32_t tid = 0; tid < Threads; ++tid) {
        auto* out = &memory[OutputBase / 4u + tid * OutputDwords];
        out[0] = LittleWord(initial, tid * 4u + 0x10u);
        out[1] = LittleWord(initial, tid * 4u + 0x14u);
        out[2] = LittleWord(initial, tid * 4u + 0x18u);
        out[3] = LittleWord(initial, tid * 4u + 0x403u);
        out[4] = LittleWord(initial, 0x200u);
        out[5] = LittleWord(initial, 0x2f4u);
    }
    return memory;
}

ShaderRecompiler::RecompileResult Recompile(std::uint64_t address, std::span<const std::byte> guest, ShaderRecompiler::SpirvTarget target, std::uint32_t lean) {
    target.leanOverhead = lean;
    const std::vector<std::uint32_t> userData{static_cast<std::uint32_t>(address), static_cast<std::uint32_t>(address >> 32u)};
    const std::span<const std::uint32_t> code(Code);
    std::vector<ShaderRecompiler::MemoryRegion> regions{{reinterpret_cast<std::uintptr_t>(code.data()), std::as_bytes(code)}};
    regions.push_back({address, guest});
    const ShaderRecompiler::ShaderComputeStageInfo compute{{Threads, 1, 1}, 0, {false, false, false}, false, 1};
    ShaderRecompiler::RecompileRequest request{
        {ShaderRecompiler::ShaderStage::Compute, reinterpret_cast<std::uintptr_t>(code.data()), code, 0, {}},
        {32u, 0, userData, compute, std::nullopt, std::nullopt, regions},
        target,
        {0, 0, 0, 128}
    };
    request.useCache = false;
    auto result = ShaderRecompiler::Recompile(request);
    Require((result.leanOverhead & lean) == lean, "BDA page index: the recompile dropped the lean overhead " + std::to_string(lean));
    return result;
}

std::span<const std::byte> Readable(const GuestSlots& slots, std::uint64_t address) {
    for (const auto& slot : Registered) {
        if (slots.Address(slot.index) == address) return {reinterpret_cast<const std::byte*>(slots.At(slot.index)), InputDwords * sizeof(std::uint32_t)};
    }
    static const auto unbacked = Initial(InputDwords * sizeof(std::uint32_t));
    return std::as_bytes(std::span<const std::uint32_t>(unbacked));
}

void CheckTable(const AgcDriver::Graphics::Context& context, const GuestSlots& slots, bool on) {
    std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
    auto memory = std::make_unique<GuestBufferMemory>(context);
    memory->AcquireRegistered();
    memory->Upload(true);
    auto bda = std::make_unique<BdaResources>(context, *memory);
    const auto ranges = memory->AddressRanges();
    const auto bytes = bda->TableBytes();
    Require(bytes.size() % sizeof(std::uint32_t) == 0u && bda->Table().range == bytes.size(), "BDA page index: the bound table and its bytes differ in size");
    std::vector<std::uint32_t> words(bytes.size() / sizeof(std::uint32_t));
    std::memcpy(words.data(), bytes.data(), bytes.size());
    const auto indexWords = Abi::PageIndexWords(words.data(), words.size());
    Require(!ranges.empty() && words.size() == Abi::RangeWords(ranges.size()) + indexWords, "BDA page index: the table holds more than its ranges and index");
    Require(std::memcmp(words.data() + 4u, ranges.data(), ranges.size() * sizeof(Range)) == 0, "BDA page index: the table's ranges are not the build's ranges");
    Require((indexWords != 0u) == on, on ? "BDA page index: APS5_BDA_PAGE_INDEX=1 built a table without a page index" : "BDA page index: a table built without APS5_BDA_PAGE_INDEX carries a page index");
    for (const auto& slot : Registered) {
        const auto address = slots.Address(slot.index);
        const auto found = WholeSearch(ranges, address);
        Require(found != 0u && ranges[found - 1u].end >= address + slots.Bytes() && ((ranges[found - 1u].permissions & Abi::Write) != 0u) == slot.writable, "BDA page index: slot " + std::to_string(slot.index) + " is not served with its permissions");
    }
    std::vector<std::uint64_t> probes{slots.Address(0) - slots.Bytes(), slots.Address(Slots - 1u) + slots.Bytes(), slots.Address(2), slots.Address(7) + 0x123u};
    for (const auto& range : ranges) probes.insert(probes.end(), {range.begin - 1u, range.begin, range.end - 1u, range.end});
    AddFarProbes(probes, ranges.front().begin, ranges.back().end);
    for (const auto address : probes) {
        std::uint32_t window = 0;
        Require(IndexedSearch(words, address, window) == WholeSearch(ranges, address), "BDA page index: the built table's index disagrees with the binary search at " + Hex(address));
    }
    bda.reset();
    memory->WriteBack();
}

void RunValues(AgcDriver::VulkanDevice& device, const GuestSlots& slots, std::uint32_t lean, std::vector<std::vector<std::uint32_t>>& results) {
    const auto initial = Initial(slots.Bytes());
    const auto expected = Expected(slots.Bytes());
    for (const auto& slot : Registered) {
        if (!slot.writable) continue;
        std::memcpy(slots.At(slot.index), initial.data(), slots.Bytes());
        const auto address = slots.Address(slot.index);
        const auto result = Recompile(address, Readable(slots, address), device.Target(), lean);
        device.Dispatch(result, 1, 1, 1, {}, reinterpret_cast<std::uintptr_t>(Code.data()));
        device.WaitIdle();
        std::vector<std::uint32_t> memory(slots.Bytes() / 4u);
        std::memcpy(memory.data(), slots.At(slot.index), slots.Bytes());
        for (std::size_t dword = 0; dword < memory.size(); ++dword) {
            Require(memory[dword] == expected[dword], "BDA page index: slot " + std::to_string(slot.index) + " lean " + std::to_string(lean) + " (APS5_BDA_PAGE_INDEX=" + (Abi::PageIndexEnabled() ? "1" : "0") + ") left " + Hex(memory[dword]) + " at byte " + std::to_string(dword * 4u) + ", expected " + Hex(expected[dword]));
        }
        results.push_back(std::move(memory));
    }
}

constexpr std::uint32_t Stored = 0x22222222u;
constexpr std::uint32_t StoreLanes = 64;

alignas(256) constexpr std::array<std::uint32_t, 11> StoreCode{0x7e080300u, 0x7e000208u, 0x7e020209u, 0x7e0402ffu, Stored, 0x7e060302u, 0xbe9403ffu, 0x80000000u, 0xdc708000u, 0x007d0200u, 0xbf810000u};

ShaderRecompiler::RecompileResult RecompileStore(std::uint64_t address, ShaderRecompiler::SpirvTarget target, std::uint32_t lean) {
    target.leanOverhead = lean;
    std::vector<std::uint32_t> userData(10, 0u);
    userData[8] = static_cast<std::uint32_t>(address);
    userData[9] = static_cast<std::uint32_t>(address >> 32u);
    const std::span<const std::uint32_t> code(StoreCode);
    const std::array<ShaderRecompiler::MemoryRegion, 1> regions{{{reinterpret_cast<std::uintptr_t>(code.data()), std::as_bytes(code)}}};
    ShaderRecompiler::ShaderComputeStageInfo compute{{StoreLanes, 1u, 1u}, 256u, {false, false, false}, false, 1u};
    compute.scratchDwords = 4u;
    ShaderRecompiler::RecompileRequest request{
        {ShaderRecompiler::ShaderStage::Compute, reinterpret_cast<std::uintptr_t>(code.data()), code, 0, {}},
        {64u, 0, userData, compute, std::nullopt, std::nullopt, regions},
        target,
        {0, 0, 0, 128}
    };
    request.useCache = false;
    auto result = ShaderRecompiler::Recompile(request);
    Require((result.leanOverhead & lean) == lean, "BDA page index: the store recompile dropped the lean overhead " + std::to_string(lean));
    return result;
}

enum class Kernel { LoadStore, Store };

struct OutcomeCase {
    const char* name;
    Kernel kernel;
    std::uint64_t address;
    bool mustFault;
    std::int64_t step = 0;
};

struct Outcome {
    bool faulted = false;
    std::uint32_t reason = 0;
    std::uint64_t address = 0;
    std::string instruction;
    std::string stage;
    std::string text;
    std::vector<std::uint32_t> memory;
};

std::string Field(const std::string& text, std::string_view name) {
    const auto at = text.find(name);
    if (at == std::string::npos) return {};
    const auto begin = at + name.size();
    return text.substr(begin, text.find_first_of(" ;", begin) - begin);
}

constexpr std::size_t WatchedSlots = 64;

void ResetSlots(const GuestSlots& slots) {
    const auto initial = Initial(slots.Bytes());
    for (std::size_t index = 0; index < WatchedSlots; ++index) std::memcpy(slots.At(index), initial.data(), slots.Bytes());
    std::memcpy(slots.At(Slots - 1u), initial.data(), slots.Bytes());
}

std::vector<std::uint32_t> WatchedMemory(const GuestSlots& slots) {
    std::vector<std::uint32_t> memory((WatchedSlots + 1u) * slots.Bytes() / 4u);
    std::memcpy(memory.data(), slots.At(0), WatchedSlots * slots.Bytes());
    std::memcpy(memory.data() + WatchedSlots * slots.Bytes() / 4u, slots.At(Slots - 1u), slots.Bytes());
    return memory;
}

class StderrCapture {
public:
    StderrCapture() {
        std::fflush(stderr);
        file = std::tmpfile();
        Require(file != nullptr, "BDA page index: cannot open a temporary file for stderr");
#ifdef _WIN32
        saved = _dup(_fileno(stderr));
        _dup2(_fileno(file), _fileno(stderr));
#else
        saved = dup(fileno(stderr));
        dup2(fileno(file), fileno(stderr));
#endif
    }

    ~StderrCapture() { Finish(); }
    StderrCapture(const StderrCapture&) = delete;
    StderrCapture& operator=(const StderrCapture&) = delete;

    std::string Finish() {
        if (file == nullptr) return {};
        std::fflush(stderr);
#ifdef _WIN32
        _dup2(saved, _fileno(stderr));
        _close(saved);
#else
        dup2(saved, fileno(stderr));
        close(saved);
#endif
        std::rewind(file);
        std::string text;
        char buffer[4096];
        for (std::size_t read = 0; (read = std::fread(buffer, 1, sizeof(buffer), file)) != 0;) text.append(buffer, read);
        std::fclose(file);
        file = nullptr;
        std::fwrite(text.data(), 1, text.size(), stderr);
        std::fflush(stderr);
        return text;
    }

private:
    std::FILE* file = nullptr;
    int saved = -1;
};

Outcome RunOutcome(const GuestSlots& slots, const OutcomeCase& placed, std::uint32_t lean, std::uint64_t run) {
    OutcomeCase test = placed;
    test.address += static_cast<std::uint64_t>(placed.step) * run;
    const auto device = OpenVulkanTestDevice();
    Require(static_cast<bool>(device), std::string("BDA page index: cannot open a device for ") + test.name);
    ResetSlots(slots);
    const auto result = test.kernel == Kernel::Store ? RecompileStore(test.address, device->Target(), lean) : Recompile(test.address, Readable(slots, test.address), device->Target(), lean);
    const auto program = test.kernel == Kernel::Store ? reinterpret_cast<std::uintptr_t>(StoreCode.data()) : reinterpret_cast<std::uintptr_t>(Code.data());
    Outcome outcome;
    std::string reported;
    std::string thrown;
    {
        StderrCapture log;
        try {
            device->Dispatch(result, 1, 1, 1, {}, program);
            device->WaitIdle();
        } catch (const std::exception& error) {
            thrown = error.what();
            reported = thrown;
        }
        reported += '\n' + log.Finish();
    }
    if (const auto at = reported.find("BDA access failed"); at != std::string::npos) outcome.text = reported.substr(at, reported.find('\n', at) - at);
    const std::string where = std::string(test.name) + " lean " + std::to_string(lean) + " (APS5_BDA_PAGE_INDEX=" + (Abi::PageIndexEnabled() ? "1" : "0") + ")";
    Require(thrown.empty() || thrown.find("BDA access failed") != std::string::npos, "BDA page index: " + where + " failed without a BDA fault: " + thrown);
    outcome.faulted = !outcome.text.empty();
    if (outcome.faulted) {
        outcome.reason = static_cast<std::uint32_t>(std::strtoul(Field(outcome.text, "reason=").c_str(), nullptr, 10));
        outcome.address = std::strtoull(Field(outcome.text, "address=").c_str(), nullptr, 16);
        outcome.instruction = Field(outcome.text, "instruction=");
        outcome.stage = Field(outcome.text, "stage=");
        Require(outcome.address >= test.address && outcome.address < test.address + 0x1000u, "BDA page index: " + where + " recorded the fault address " + Hex(outcome.address) + " outside the accesses of the kernel at " + Hex(test.address));
    }
    if (test.mustFault) Require(outcome.faulted && outcome.reason == static_cast<std::uint32_t>(Abi::FaultReason::Unmapped), "BDA page index: " + where + " did not record the Unmapped fault of a store where no memory is: \"" + outcome.text + "\"");
    outcome.memory = WatchedMemory(slots);
    std::printf("BDA page index: %s: %s\n", where.c_str(), outcome.faulted ? outcome.text.c_str() : "no fault");
    return outcome;
}

int RunGpu() {
    const auto device = OpenVulkanTestDevice();
    if (!device) return VulkanTestSkipped;
    const auto context = device->graphicsContext();
    if (context.hostImportAlignment == 0) {
        std::puts("skipped, the device does not import guest memory");
        return VulkanTestSkipped;
    }
    const auto slotBytes = std::max<std::size_t>(0x1000u, static_cast<std::size_t>(context.hostImportAlignment));
    constexpr std::size_t Runs = 4;
    std::array<std::unique_ptr<GuestSlots>, Runs> blocks;
    for (auto& block : blocks) block = std::make_unique<GuestSlots>(slotBytes);
    const auto casesIn = [&](const GuestSlots& slots) { return std::array<OutcomeCase, 9>{{
        {"a load and store in a gap between ranges", Kernel::LoadStore, slots.Address(2), false},
        {"a load and store in a read-only range", Kernel::LoadStore, slots.Address(4), false},
        {"a load and store running past a range into a gap", Kernel::LoadStore, slots.Address(1) + slotBytes - 0x200u, false},
        {"a store to a writable range", Kernel::Store, slots.Address(3), false},
        {"a store to a read-only range", Kernel::Store, slots.Address(41), false},
        {"a store in a gap between ranges", Kernel::Store, slots.Address(7), false},
        {"a store below the slots", Kernel::Store, slots.Address(0) - slotBytes, false},
        {"a store past the slots", Kernel::Store, slots.Address(Slots - 1u) + slotBytes, false},
        {"a store where no memory is", Kernel::Store, UnmappedBlock, true, 0x100000},
    }}; };
    const auto cases = casesIn(*blocks[0]);
    auto& slots = *blocks[0];
    slots.Register();
    constexpr std::array<std::uint32_t, 3> leans{0u, Abi::LeanHeaderChecks, Abi::LeanAll};
    std::array<std::vector<std::vector<std::uint32_t>>, 2> values;
    std::array<std::vector<Outcome>, 2> outcomes;
    std::array<std::vector<std::uint32_t>, 2> spirv;
    for (const bool on : {false, true}) {
        SetPageIndex(on);
        CheckTable(context, slots, on);
        const auto address = slots.Address(0);
        const auto compiled = Recompile(address, Readable(slots, address), device->Target(), 0u);
        const auto words = compiled.spirv.Words();
        spirv[on].assign(words.begin(), words.end());
        for (const auto lean : leans) RunValues(*device, slots, lean, values[on]);
        device->WaitIdle();
    }
    slots.Unregister();
    for (const bool on : {false, true}) {
        SetPageIndex(on);
        for (std::size_t test = 0; test < cases.size(); ++test) {
            std::size_t run = on ? 2u : 0u;
            for (const auto lean : {0u, Abi::LeanHeaderChecks}) {
                auto& block = *blocks[run];
                block.Register();
                outcomes[on].push_back(RunOutcome(block, casesIn(block)[test], lean, run));
                block.Unregister();
                ++run;
            }
        }
    }
    Require(spirv[0] != spirv[1], "BDA page index: APS5_BDA_PAGE_INDEX=1 did not change the address lookup");
    Require(values[0] == values[1], "BDA page index: the stores of the page index differ from those of the binary search");
    for (std::size_t index = 0; index < outcomes[0].size(); ++index) {
        const auto& off = outcomes[0][index];
        const auto& on = outcomes[1][index];
        const auto name = std::string(cases[index / 2u].name) + (index % 2u == 0u ? "" : " (lean header checks)");
        Require(off.faulted == on.faulted && off.reason == on.reason && off.instruction == on.instruction && off.stage == on.stage, "BDA page index: " + name + " differs: \"" + off.text + "\" without the index, \"" + on.text + "\" with it");
        Require(off.memory == on.memory, "BDA page index: " + name + " left other memory with the index than without it");
    }
    SetPageIndex(false);
    std::printf("BDA page index GPU tests passed (%zu-byte slots)\n", slotBytes);
    return 0;
}

}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--cpu") return RunCpu();
        return RunGpu();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
