#ifndef CORE_SHADER_RECOMPILER_BDAABI_HPP
#define CORE_SHADER_RECOMPILER_BDAABI_HPP

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <utility>
#include <vector>

namespace ShaderRecompiler::BdaAbi {

inline constexpr std::uint32_t Version = 1;
inline constexpr std::uint32_t Read = 1;
inline constexpr std::uint32_t Write = 2;
inline constexpr std::uint32_t Spill = 4;
inline constexpr std::uint32_t Masked = 8;

struct Header {
    std::uint32_t version;
    std::uint32_t count;
    std::uint32_t entryBytes;
    std::uint32_t reserved;
};

struct Range {
    std::uint64_t begin;
    std::uint64_t end;
    std::uint64_t deviceAddress;
    std::uint32_t permissions;
    std::uint32_t reserved;
};

inline bool RangesOrdered(const Range* ranges, std::size_t count) {
    for (std::size_t index = 1; index < count; ++index) {
        if (ranges[index].begin < ranges[index - 1].begin) return false;
    }
    return true;
}

inline bool PageIndexEnabled() {
    const char* text = std::getenv("APS5_BDA_PAGE_INDEX");
    return text != nullptr && std::strtoul(text, nullptr, 0) != 0u;
}

inline constexpr std::uint32_t PageIndexMagic = 0x58444950u;
inline constexpr std::uint32_t PageIndexShiftBits = 6;
inline constexpr std::uint32_t PageIndexShiftMask = (1u << PageIndexShiftBits) - 1u;
inline constexpr std::uint32_t PageIndexMinShift = 4;
inline constexpr std::uint64_t PageIndexMinChunks = 64;
inline constexpr std::uint64_t PageIndexMaxChunks = std::uint64_t{1} << 20;
inline constexpr std::uint32_t PageIndexMaxPageBits = 20;
inline constexpr std::uint32_t PageIndexRefineBegins = 2;
inline constexpr std::size_t PageIndexMaxWords = std::size_t{1} << 22;
inline constexpr std::size_t PageIndexOffsetLimit = std::size_t{1} << (32u - PageIndexShiftBits);

struct PageIndexTrailer {
    std::uint32_t chunkShift;
    std::uint32_t chunks;
    std::uint32_t baseLow;
    std::uint32_t baseHigh;
    std::uint32_t top;
    std::uint32_t reserved;
    std::uint32_t words;
    std::uint32_t magic;
};

static_assert(std::is_standard_layout_v<PageIndexTrailer> && sizeof(PageIndexTrailer) == 32);

inline constexpr std::uint32_t PageIndexTrailerWords = sizeof(PageIndexTrailer) / sizeof(std::uint32_t);
inline constexpr std::uint32_t PageIndexMinTableWords = sizeof(Header) / sizeof(std::uint32_t) + PageIndexTrailerWords;

inline constexpr std::uint32_t PageIndexTrailerWord(std::size_t offset) {
    return static_cast<std::uint32_t>(offset / sizeof(std::uint32_t));
}

inline std::size_t RangeWords(std::size_t count) {
    return (sizeof(Header) + count * sizeof(Range)) / sizeof(std::uint32_t);
}

inline bool BuildPageIndex(const Range* ranges, std::size_t count, std::vector<std::uint32_t>& words) {
    words.clear();
    if (count == 0 || !RangesOrdered(ranges, count)) return false;
    const auto first = RangeWords(count);
    if (first + PageIndexMaxWords >= PageIndexOffsetLimit) return false;
    const auto base = ranges[0].begin;
    const auto span = ranges[count - 1].begin - base;
    const auto target = std::clamp<std::uint64_t>(std::bit_ceil(static_cast<std::uint64_t>(count)), PageIndexMinChunks, PageIndexMaxChunks);
    std::uint32_t chunkShift = PageIndexMinShift;
    while ((span >> chunkShift) >= target) ++chunkShift;
    const auto chunks = static_cast<std::size_t>(span >> chunkShift) + 1u;
    const auto relative = [&](std::size_t index) { return ranges[index].begin - base; };
    std::vector<std::uint32_t> coarse(chunks + 2u);
    std::size_t at = 0;
    for (std::size_t chunk = 0; chunk < coarse.size(); ++chunk) {
        while (at < count && (relative(at) >> chunkShift) < chunk) ++at;
        coarse[chunk] = static_cast<std::uint32_t>(at);
    }
    const auto coarseAt = first;
    const auto topAt = coarseAt + coarse.size();
    words.reserve(coarse.size() + chunks + 1u + PageIndexTrailerWords);
    words.insert(words.end(), coarse.begin(), coarse.end());
    words.resize(words.size() + chunks + 1u);
    const auto entry = [](std::size_t offset, std::uint32_t shift) { return static_cast<std::uint32_t>(offset << PageIndexShiftBits) | shift; };
    for (std::size_t chunk = 0; chunk <= chunks; ++chunk) {
        const auto begins = chunk < chunks ? coarse[chunk + 1u] - coarse[chunk] : 0u;
        auto bits = begins >= PageIndexRefineBegins ? static_cast<std::uint32_t>(std::countr_zero(std::bit_ceil(std::uint64_t{begins} * 2u))) : 0u;
        bits = std::min({bits, chunkShift - PageIndexMinShift, PageIndexMaxPageBits});
        if (bits == 0u) {
            words[topAt - first + chunk] = entry(coarseAt + chunk, chunkShift);
            continue;
        }
        const auto pageShift = chunkShift - bits;
        const auto pages = std::size_t{1} << bits;
        if (words.size() + pages + 1u + PageIndexTrailerWords > PageIndexMaxWords) {
            words.clear();
            return false;
        }
        words[topAt - first + chunk] = entry(first + words.size(), pageShift);
        auto index = static_cast<std::size_t>(coarse[chunk]);
        const auto end = static_cast<std::size_t>(coarse[chunk + 1u]);
        for (std::size_t page = 0; page < pages; ++page) {
            while (index < end && ((relative(index) >> pageShift) & (pages - 1u)) < page) ++index;
            words.push_back(static_cast<std::uint32_t>(index));
        }
        words.push_back(coarse[chunk + 1u]);
    }
    while ((words.size() + PageIndexTrailerWords) % (sizeof(Range) / sizeof(std::uint32_t)) != 0u) words.push_back(0u);
    const auto total = words.size() + PageIndexTrailerWords;
    if (total > PageIndexMaxWords) {
        words.clear();
        return false;
    }
    const PageIndexTrailer trailer{chunkShift, static_cast<std::uint32_t>(chunks), static_cast<std::uint32_t>(base), static_cast<std::uint32_t>(base >> 32u), static_cast<std::uint32_t>(topAt), 0u, static_cast<std::uint32_t>(total), PageIndexMagic};
    words.resize(total);
    std::memcpy(words.data() + total - PageIndexTrailerWords, &trailer, sizeof(trailer));
    return true;
}

inline std::size_t PageIndexWords(const std::uint32_t* table, std::size_t length) {
    if (length < PageIndexMinTableWords || table[length - 1u] != PageIndexMagic) return 0u;
    return table[length - PageIndexTrailerWords + PageIndexTrailerWord(offsetof(PageIndexTrailer, words))];
}

inline std::pair<std::uint32_t, std::uint32_t> PageIndexBounds(const std::uint32_t* table, std::size_t length, std::uint64_t address) {
    if (PageIndexWords(table, length) == 0u) return {0u, table[1]};
    PageIndexTrailer trailer{};
    std::memcpy(&trailer, table + length - PageIndexTrailerWords, sizeof(trailer));
    const auto chunkShift = trailer.chunkShift;
    const auto chunks = trailer.chunks;
    const auto base = static_cast<std::uint64_t>(trailer.baseLow) | static_cast<std::uint64_t>(trailer.baseHigh) << 32u;
    const auto relative = address - base;
    const auto chunk = static_cast<std::uint32_t>(std::min<std::uint64_t>(relative >> chunkShift, chunks));
    const auto entry = table[trailer.top + chunk];
    const auto pageShift = entry & PageIndexShiftMask;
    const auto page = static_cast<std::uint32_t>(relative >> pageShift) & ((1u << (chunkShift - pageShift)) - 1u);
    const auto word = (entry >> PageIndexShiftBits) + page;
    if (address < base) return {0u, 0u};
    return {table[word], table[word + 1u]};
}

enum class FaultState : std::uint32_t { Empty, Writing, Ready };

inline constexpr std::uint32_t LeanFaultRecords = 1u;
inline constexpr std::uint32_t LeanHeaderChecks = 2u;
inline constexpr std::uint32_t LeanLoopGuards = 4u;
inline constexpr std::uint32_t LeanAll = LeanFaultRecords | LeanHeaderChecks | LeanLoopGuards;
inline constexpr std::uint32_t CodegenDirectBda = 8u;
inline constexpr std::uint32_t CodegenNoOutline = 16u;
inline constexpr std::uint32_t CodegenAll = CodegenDirectBda | CodegenNoOutline;
inline constexpr std::uint32_t CodegenMergeShift = 5u;
inline constexpr std::uint32_t CodegenMergeMask = 3u << CodegenMergeShift;
inline constexpr std::uint32_t WorkgroupMergeFactor(std::uint32_t parts) {
    return 1u << ((parts & CodegenMergeMask) >> CodegenMergeShift);
}
inline constexpr std::uint32_t WorkgroupMergeParts(std::uint32_t factor) {
    return factor == 8u ? 3u << CodegenMergeShift : factor == 4u ? 2u << CodegenMergeShift : factor == 2u ? 1u << CodegenMergeShift : 0u;
}
enum class FaultReason : std::uint32_t { Unmapped = 1, Permission, Overflow, InvalidTable, InvalidRectangle, LoopLimit, Unaligned, InvalidDescriptor, ImageTable, UnlinkedCall, WindowLaneSpill, SplitState, StorePages, BindlessMiss, BindlessRefused };

struct Fault {
    FaultState state;
    FaultReason reason;
    std::uint64_t address;
    std::uint32_t bytes;
    std::uint32_t stage;
    std::uint32_t instruction;
    std::uint32_t claim;
    std::uint32_t discard;
    std::uint32_t reserved;
};

inline constexpr std::uint32_t FaultClaimed = 1u;
inline constexpr std::uint32_t FaultClaimOtherFaults = 2u;

inline constexpr std::uint32_t OtherFaults(const Fault& fault) {
    return (fault.claim & FaultClaimOtherFaults) != 0u ? 1u : 0u;
}

static_assert(std::is_standard_layout_v<Header> && std::is_trivially_copyable_v<Header> && sizeof(Header) == 16);
static_assert(std::is_standard_layout_v<Range> && std::is_trivially_copyable_v<Range> && sizeof(Range) == 32);
static_assert(offsetof(Range, deviceAddress) == 16 && offsetof(Range, permissions) == 24);
static_assert(std::is_standard_layout_v<Fault> && std::is_trivially_copyable_v<Fault> && sizeof(Fault) == 40);
static_assert(offsetof(Fault, address) == 8 && offsetof(Fault, instruction) == 24 && offsetof(Fault, claim) == 28 && offsetof(Fault, discard) == 32);

inline constexpr std::uint32_t WrittenPageShift = 12;
inline constexpr std::uint32_t WrittenChunkShift = 17;
inline constexpr std::uint32_t WrittenChunkPages = 1u << (WrittenChunkShift - WrittenPageShift);
inline constexpr std::uint32_t WrittenPageSlots = 2048;
inline constexpr std::uint32_t WrittenPageProbes = 8;
inline constexpr std::uint64_t WrittenAddressLimit = std::uint64_t{0xffffffffu} << WrittenChunkShift;
inline constexpr std::uint32_t WrittenOverflowWord = sizeof(Fault) / sizeof(std::uint32_t);
inline constexpr std::uint32_t WrittenCountWord = WrittenOverflowWord + 1;
inline constexpr std::uint32_t WrittenSlotsWord = WrittenCountWord + 1;
inline constexpr std::uint32_t WrittenListWord = WrittenSlotsWord + 2 * WrittenPageSlots;
inline constexpr std::uint32_t SrtGuardWord = WrittenListWord + WrittenPageSlots;
inline constexpr std::uint32_t SrtGuardStageShift = 24;
inline constexpr std::uint32_t StorePagesWord = SrtGuardWord + 1;
inline constexpr std::uint32_t StorePageBaseWord = StorePagesWord + 2;
inline constexpr std::uint32_t StorePageSlotsWord = StorePageBaseWord + 2;
inline constexpr std::uint32_t StorePageOverflowWord = StorePageSlotsWord + 1;
inline constexpr std::uint32_t ArenaInlineHitsWord = StorePageOverflowWord + 1;
inline constexpr std::uint32_t ArenaInlineMissesWord = ArenaInlineHitsWord + 1;
inline constexpr std::uint32_t ArenaLookupHitsWord = ArenaInlineMissesWord + 1;
inline constexpr std::uint32_t ArenaLookupMissesWord = ArenaLookupHitsWord + 1;
inline constexpr std::size_t FaultBufferBytes = (ArenaLookupMissesWord + 1) * sizeof(std::uint32_t);
static_assert((WrittenPageSlots & (WrittenPageSlots - 1)) == 0);
static_assert(WrittenChunkPages == 32);

inline constexpr std::uint32_t StorePageShift = 12;
inline constexpr std::uint32_t StorePageBytes = 1u << StorePageShift;
inline constexpr std::uint32_t StorePageWords = StorePageBytes / sizeof(std::uint32_t);
inline constexpr std::uint32_t StoreMaskWords = StorePageBytes / 32u;
inline constexpr std::uint32_t StorePageProbes = 16;
inline constexpr std::uint64_t StorePageSpan = std::uint64_t{0xfffffffeu} << StorePageShift;
inline constexpr std::uint32_t StorePageNone = 0xffffffffu;

inline constexpr std::uint32_t StorePageKey(std::uint64_t base, std::uint64_t address) {
    return static_cast<std::uint32_t>((address - base) >> StorePageShift) + 1u;
}

inline constexpr std::uint32_t StorePageHash(std::uint32_t key, std::uint32_t slots) {
    return (key * 0x9e3779b1u) >> (32u - static_cast<std::uint32_t>(std::countr_zero(slots)));
}

inline constexpr std::size_t StoreMaskWord(std::uint32_t slots, std::uint32_t slot) {
    return slots + static_cast<std::size_t>(slot) * StoreMaskWords;
}

inline constexpr std::size_t StorePageWord(std::uint32_t slots, std::uint32_t slot) {
    return static_cast<std::size_t>(slots) * (1u + StoreMaskWords) + static_cast<std::size_t>(slot) * StorePageWords;
}

inline constexpr std::size_t StorePagePoolBytes(std::uint32_t slots) {
    return StorePageWord(slots, slots) * sizeof(std::uint32_t);
}

inline constexpr std::uint32_t WrittenChunkKey(std::uint64_t address) {
    return static_cast<std::uint32_t>(address >> WrittenChunkShift) + 1u;
}

template<typename TMark>
bool ForEachWrittenRange(const std::uint32_t* words, TMark&& mark) {
    const auto count = words[WrittenCountWord];
    if (count > WrittenPageSlots) return false;
    for (std::uint32_t claim = 0; claim < count; ++claim) {
        const auto slot = words[WrittenListWord + claim];
        if (slot >= WrittenPageSlots || words[WrittenSlotsWord + 2 * slot] == 0) return false;
    }
    for (std::uint32_t claim = 0; claim < count; ++claim) {
        const auto slot = words[WrittenListWord + claim];
        const auto key = words[WrittenSlotsWord + 2 * slot];
        auto mask = words[WrittenSlotsWord + 2 * slot + 1];
        const auto base = static_cast<std::uint64_t>(key - 1u) << WrittenChunkShift;
        while (mask != 0) {
            const auto first = static_cast<std::uint32_t>(std::countr_zero(mask));
            const auto pages = static_cast<std::uint32_t>(std::countr_one(mask >> first));
            mark(base + (static_cast<std::uint64_t>(first) << WrittenPageShift), static_cast<std::size_t>(pages) << WrittenPageShift);
            mask = pages + first >= 32u ? 0u : mask & ~((1u << (first + pages)) - 1u);
        }
    }
    return true;
}

}

#endif
