#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_WRITEWATCHCOVERAGE_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_WRITEWATCHCOVERAGE_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <limits>
#include <optional>
#include <unordered_map>

namespace AgcDriver::GuestMemory {

enum class WatchLoss : std::uint8_t { Unwatched, Import, ImportWalk, StoreWalk };

class WriteWatchCoverage {
public:
    void Initialize(std::uint64_t address, std::size_t bytes, bool summarize = true) {
        base = address;
        size = bytes;
        excluded.assign(bytes / BlockBytes + (bytes % BlockBytes != 0), 0);
        excludedGenerations.clear();
        summary.clear();
        if (summarize) summary.assign((excluded.size() + BlocksPerWord - 1) / BlocksPerWord, 0);
    }

    bool Summarized() const { return !summary.empty(); }

    bool Covers(std::uint64_t address, std::size_t bytes) const {
        if (bytes == 0 || bytes > size || address < base || address - base > size - bytes) return false;
        const auto first = (address - base) / BlockBytes;
        const auto last = (address - base + bytes - 1) / BlockBytes;
        const auto firstPage = (address - base) % BlockBytes / PageBytes;
        const auto lastPage = (address - base + bytes - 1) % BlockBytes / PageBytes;
        if (first == last) return (excluded[first] & pageMask(firstPage, lastPage + 1)) == 0;
        if ((excluded[first] & pageMask(firstPage, PagesPerBlock)) != 0 || (excluded[last] & pageMask(0, lastPage + 1)) != 0) return false;
        if (!summary.empty()) return noneExcluded(first + 1, last);
        return std::none_of(excluded.begin() + first + 1, excluded.begin() + last, [](auto mask) { return mask != 0; });
    }

    bool ExcludedSpan(std::uint64_t address, std::size_t bytes, std::uint64_t* begin, std::uint64_t* end) const {
        std::size_t first = 0;
        std::size_t last = 0;
        if (!excludedBlocks(address, bytes, first, last)) return false;
        *begin = base + first * BlockBytes;
        *end = std::min<std::uint64_t>(base + (last + 1) * BlockBytes, base + size);
        return true;
    }
    bool Exclude(std::uint64_t address, std::size_t bytes, std::uint64_t generation = 1, WatchLoss loss = WatchLoss::Unwatched) {
        std::size_t first = 0;
        std::size_t last = 0;
        if (!excludedBlocks(address, bytes, first, last)) return false;
        const auto offset = std::max(address, base) - base;
        const auto firstPage = offset / PageBytes;
        const auto endPage = (std::min<std::uint64_t>(address + bytes - base, size) + PageBytes - 1) / PageBytes;
        bool changed = false;
        for (auto block = first; block <= last; ++block) {
            const auto from = block == first ? firstPage % PagesPerBlock : 0;
            const auto to = block == last ? (endPage - 1) % PagesPerBlock + 1 : PagesPerBlock;
            const auto mask = pageMask(from, to);
            auto& exclusion = excludedGenerations[block];
            if ((excluded[block] & mask) != mask) {
                changed = true;
                exclusion.loss = loss;
            }
            for (auto page = from; page < to; ++page) exclusion.stamps[page] = std::max(exclusion.stamps[page], std::max<std::uint64_t>(generation, 1));
            excluded[block] |= mask;
            updateSummary(block);
        }
        return changed;
    }

    bool Restore(std::uint64_t address, std::size_t bytes, std::uint64_t generation = std::numeric_limits<std::uint64_t>::max()) {
        if (bytes == 0 || size == 0) return false;
        if (address < base) {
            if (base - address >= bytes) return false;
            bytes -= base - address;
            address = base;
        }
        const auto offset = address - base;
        if (offset >= size) return false;
        bytes = static_cast<std::size_t>(std::min<std::uint64_t>(bytes, size - offset));
        const auto firstPage = offset / PageBytes + (offset % PageBytes != 0);
        const auto stop = offset + bytes;
        const auto endPage = stop / PageBytes + (stop == size && stop % PageBytes != 0);
        if (firstPage >= endPage) return false;
        const auto first = firstPage / PagesPerBlock;
        const auto last = (endPage - 1) / PagesPerBlock;
        bool changed = false;
        for (auto block = first; block <= last; ++block) {
            const auto from = block == first ? firstPage % PagesPerBlock : 0;
            const auto to = block == last ? (endPage - 1) % PagesPerBlock + 1 : PagesPerBlock;
            if ((excluded[block] & pageMask(from, to)) == 0) continue;
            const auto& stamps = excludedGenerations.at(block).stamps;
            for (auto page = from; page < to; ++page) {
                const auto bit = static_cast<std::uint16_t>(1u << page);
                if ((excluded[block] & bit) == 0 || stamps[page] >= generation) continue;
                excluded[block] &= static_cast<std::uint16_t>(~bit);
                changed = true;
            }
            if (excluded[block] == 0) excludedGenerations.erase(block);
            updateSummary(block);
        }
        return changed;
    }

    std::optional<WatchLoss> Loss(std::uint64_t address, std::size_t bytes) const {
        std::size_t first = 0;
        std::size_t last = 0;
        if (!excludedBlocks(address, bytes, first, last)) return std::nullopt;
        const auto offset = std::max(address, base) - base;
        const auto stop = std::min<std::uint64_t>(address + bytes - base, size);
        for (auto block = first; block <= last; ++block) {
            const auto from = block == first ? offset % BlockBytes / PageBytes : 0;
            const auto to = block == last ? (stop - 1) % BlockBytes / PageBytes + 1 : PagesPerBlock;
            if ((excluded[block] & pageMask(from, to)) != 0) return excludedGenerations.at(block).loss;
        }
        return std::nullopt;
    }

private:
    static std::uint16_t pageMask(std::size_t first, std::size_t end) {
        return static_cast<std::uint16_t>(((1u << end) - 1u) & ~((1u << first) - 1u));
    }
    void updateSummary(std::size_t block) {
        if (summary.empty()) return;
        const auto bit = std::uint64_t{1} << (block % BlocksPerWord);
        if (excluded[block] != 0) summary[block / BlocksPerWord] |= bit;
        else summary[block / BlocksPerWord] &= ~bit;
    }
    bool noneExcluded(std::size_t from, std::size_t to) const {
        if (from >= to) return true;
        const auto firstWord = from / BlocksPerWord;
        const auto lastWord = (to - 1) / BlocksPerWord;
        const auto lowMask = ~std::uint64_t{0} << (from % BlocksPerWord);
        const auto highMask = ~std::uint64_t{0} >> (BlocksPerWord - 1 - (to - 1) % BlocksPerWord);
        if (firstWord == lastWord) return (summary[firstWord] & lowMask & highMask) == 0;
        if ((summary[firstWord] & lowMask) != 0 || (summary[lastWord] & highMask) != 0) return false;
        return std::none_of(summary.begin() + firstWord + 1, summary.begin() + lastWord, [](auto word) { return word != 0; });
    }
    bool excludedBlocks(std::uint64_t address, std::size_t bytes, std::size_t& first, std::size_t& last) const {
        if (bytes == 0 || size == 0) return false;
        if (address < base) {
            if (base - address >= bytes) return false;
            bytes -= base - address;
            address = base;
        }
        const auto offset = address - base;
        if (offset >= size) return false;
        bytes = static_cast<std::size_t>(std::min<std::uint64_t>(bytes, size - offset));
        first = offset / BlockBytes;
        last = (offset + bytes - 1) / BlockBytes;
        return true;
    }
    static constexpr std::size_t BlockBytes = 65536;
    static constexpr std::size_t PageBytes = 4096;
    static constexpr std::size_t PagesPerBlock = BlockBytes / PageBytes;
    static constexpr std::size_t BlocksPerWord = 64;
    std::uint64_t base = 0;
    std::size_t size = 0;
    std::vector<std::uint16_t> excluded;
    std::vector<std::uint64_t> summary;
    struct Exclusion {
        std::array<std::uint64_t, PagesPerBlock> stamps{};
        WatchLoss loss = WatchLoss::Unwatched;
    };
    std::unordered_map<std::uint64_t, Exclusion> excludedGenerations;
};

class WriteWatchSpans {
public:
    void Initialize(std::uint64_t arena, std::size_t arenaBytes, std::uint64_t window, std::size_t windowBytes, bool summarize = true) {
        spans[0].Initialize(arena, arenaBytes, summarize);
        spans[1].Initialize(window, windowBytes, summarize);
    }

    bool Covers(std::uint64_t address, std::size_t bytes) const {
        return spans[0].Covers(address, bytes) || spans[1].Covers(address, bytes);
    }

    bool ExcludedSpan(std::uint64_t address, std::size_t bytes, std::uint64_t* begin, std::uint64_t* end) const {
        std::uint64_t windowBegin = 0;
        std::uint64_t windowEnd = 0;
        const bool arena = spans[0].ExcludedSpan(address, bytes, begin, end);
        if (!spans[1].ExcludedSpan(address, bytes, &windowBegin, &windowEnd)) return arena;
        if (!arena) *begin = windowBegin;
        *end = windowEnd;
        return true;
    }

    bool Exclude(std::uint64_t address, std::size_t bytes, std::uint64_t generation = 1, WatchLoss loss = WatchLoss::Unwatched) {
        const bool arena = spans[0].Exclude(address, bytes, generation, loss);
        return spans[1].Exclude(address, bytes, generation, loss) || arena;
    }

    bool Restore(std::uint64_t address, std::size_t bytes, std::uint64_t generation = std::numeric_limits<std::uint64_t>::max()) {
        const bool arena = spans[0].Restore(address, bytes, generation);
        return spans[1].Restore(address, bytes, generation) || arena;
    }

    std::optional<WatchLoss> Loss(std::uint64_t address, std::size_t bytes) const {
        const auto arena = spans[0].Loss(address, bytes);
        return arena.has_value() ? arena : spans[1].Loss(address, bytes);
    }

private:
    std::array<WriteWatchCoverage, 2> spans;
};

}

#endif
