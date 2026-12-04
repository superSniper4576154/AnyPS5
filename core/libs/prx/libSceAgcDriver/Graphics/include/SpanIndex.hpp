#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_SPANINDEX_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_SPANINDEX_HPP

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <set>
#include <unordered_map>
#include <utility>

namespace AgcDriver::Graphics {

class SpanIndex {
public:
    void Insert(std::uint64_t key, std::uint64_t begin, std::uint64_t end) {
        Erase(key);
        const auto sizeClass = static_cast<std::size_t>(std::bit_width(end > begin ? end - begin : 0));
        const auto placed = places.emplace(key, Place{sizeClass, begin}).first;
        try {
            classes[sizeClass].emplace(begin, key);
        } catch (...) {
            places.erase(placed);
            throw;
        }
    }

    void Erase(std::uint64_t key) noexcept {
        const auto found = places.find(key);
        if (found == places.end()) return;
        classes[found->second.sizeClass].erase({found->second.begin, key});
        places.erase(found);
    }

    void Clear() noexcept {
        for (auto& spans : classes) spans.clear();
        places.clear();
    }

    std::size_t Size() const { return places.size(); }

    template<typename Visit>
    void VisitCandidates(std::uint64_t begin, std::uint64_t end, Visit visit) const {
        for (std::size_t sizeClass = 0; sizeClass < classes.size(); ++sizeClass) {
            const auto& spans = classes[sizeClass];
            if (spans.empty()) continue;
            const auto from = sizeClass >= 64 || begin < (std::uint64_t{1} << sizeClass) ? 0 : begin - (std::uint64_t{1} << sizeClass);
            for (auto it = spans.lower_bound({from, 0}); it != spans.end() && it->first < end; ++it) visit(it->second);
        }
    }

private:
    struct Place {
        std::size_t sizeClass;
        std::uint64_t begin;
    };
    std::array<std::set<std::pair<std::uint64_t, std::uint64_t>>, 65> classes;
    std::unordered_map<std::uint64_t, Place> places;
};

}

#endif
