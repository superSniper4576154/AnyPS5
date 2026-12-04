#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_CHUNKEDLIST_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_CHUNKEDLIST_HPP

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace AgcDriver::Graphics {

template<typename T, std::size_t Target, typename Marked>
class ChunkedList {
    static_assert(Target >= 4);

    struct Chunk {
        std::vector<T> items;
        bool marked = false;
    };

public:
    struct Edit {
        std::size_t first;
        std::size_t last;
        std::size_t from;
        std::size_t to;
    };

    class const_iterator {
    public:
        using iterator_category = std::random_access_iterator_tag;
        using value_type = T;
        using difference_type = std::ptrdiff_t;
        using pointer = const T*;
        using reference = const T&;

        const_iterator() = default;
        reference operator*() const { return list->chunks[chunk]->items[offset]; }
        pointer operator->() const { return &**this; }
        reference operator[](difference_type by) const { return *(*this + by); }
        const_iterator& operator++() {
            ++index;
            if (++offset == list->chunks[chunk]->items.size()) {
                ++chunk;
                offset = 0;
            }
            return *this;
        }
        const_iterator operator++(int) {
            auto before = *this;
            ++*this;
            return before;
        }
        const_iterator& operator--() {
            --index;
            if (offset == 0) offset = list->chunks[--chunk]->items.size();
            --offset;
            return *this;
        }
        const_iterator operator--(int) {
            auto before = *this;
            --*this;
            return before;
        }
        const_iterator& operator+=(difference_type by) {
            *this = list->iterator(static_cast<std::size_t>(static_cast<difference_type>(index) + by));
            return *this;
        }
        const_iterator& operator-=(difference_type by) { return *this += -by; }
        friend const_iterator operator+(const_iterator at, difference_type by) { return at += by; }
        friend const_iterator operator+(difference_type by, const_iterator at) { return at += by; }
        friend const_iterator operator-(const_iterator at, difference_type by) { return at -= by; }
        friend difference_type operator-(const const_iterator& left, const const_iterator& right) { return static_cast<difference_type>(left.index) - static_cast<difference_type>(right.index); }
        friend bool operator==(const const_iterator& left, const const_iterator& right) { return left.index == right.index; }
        friend auto operator<=>(const const_iterator& left, const const_iterator& right) { return left.index <=> right.index; }

    private:
        friend class ChunkedList;
        const_iterator(const ChunkedList* list, std::size_t chunk, std::size_t offset, std::size_t index) : list(list), chunk(chunk), offset(offset), index(index) {}

        const ChunkedList* list = nullptr;
        std::size_t chunk = 0;
        std::size_t offset = 0;
        std::size_t index = 0;
    };
    using value_type = T;

    ChunkedList() = default;
    explicit ChunkedList(std::vector<T> items, bool flat = false) {
        if (flat) single(std::move(items));
        else append(items);
    }

    std::size_t size() const { return total; }
    bool empty() const { return total == 0; }
    const T& operator[](std::size_t index) const { return *iterator(index); }
    const T& front() const { return chunks.front()->items.front(); }
    const T& back() const { return chunks.back()->items.back(); }
    const_iterator begin() const { return const_iterator(this, 0, 0, 0); }
    const_iterator end() const { return const_iterator(this, chunks.size(), 0, total); }

    std::size_t Chunks() const { return chunks.size(); }

    std::size_t SharedChunks(const ChunkedList& other) const {
        std::vector<const Chunk*> held;
        held.reserve(other.chunks.size());
        for (const auto& chunk : other.chunks) held.push_back(chunk.get());
        std::sort(held.begin(), held.end());
        return static_cast<std::size_t>(std::count_if(chunks.begin(), chunks.end(), [&](const auto& chunk) { return std::binary_search(held.begin(), held.end(), chunk.get()); }));
    }

    template<typename Visit>
    void VisitMarked(Visit visit) const {
        for (std::size_t chunk = 0; chunk < chunks.size(); ++chunk) {
            if (!chunks[chunk]->marked) continue;
            const auto& items = chunks[chunk]->items;
            for (std::size_t offset = 0; offset < items.size(); ++offset) {
                if (Marked{}(items[offset])) visit(starts[chunk] + offset, items[offset]);
            }
        }
    }

    ChunkedList Edited(std::span<const Edit> edits, std::span<T> items, std::size_t* copied = nullptr) const {
        ChunkedList result;
        result.chunks.reserve(chunks.size() + 2 * edits.size());
        result.starts.reserve(chunks.size() + 2 * edits.size());
        std::vector<T> pending;
        std::size_t chunk = 0;
        std::size_t at = 0;
        std::size_t touched = 0;
        const auto keepTo = [&](std::size_t limit) {
            while (at < limit) {
                while (starts[chunk] + chunks[chunk]->items.size() <= at) ++chunk;
                const auto& source = chunks[chunk]->items;
                const auto first = at - starts[chunk];
                const auto last = std::min(limit - starts[chunk], source.size());
                if (first == 0 && last == source.size() && (pending.empty() || pending.size() >= Target / 4)) {
                    result.append(pending);
                    result.share(chunks[chunk]);
                } else {
                    pending.insert(pending.end(), source.begin() + static_cast<std::ptrdiff_t>(first), source.begin() + static_cast<std::ptrdiff_t>(last));
                    touched += last - first;
                }
                at = starts[chunk] + last;
            }
        };
        for (const auto& edit : edits) {
            keepTo(edit.first);
            for (auto index = edit.from; index < edit.to; ++index) pending.push_back(std::move(items[index]));
            touched += edit.to - edit.from;
            at = edit.last;
        }
        keepTo(total);
        result.append(pending);
        if (copied != nullptr) *copied += touched;
        return result;
    }

private:
    const_iterator iterator(std::size_t index) const {
        if (index >= total) return end();
        const auto found = static_cast<std::size_t>(std::upper_bound(starts.begin(), starts.end(), index) - starts.begin()) - 1;
        return const_iterator(this, found, index - starts[found], index);
    }

    void share(std::shared_ptr<const Chunk> chunk) {
        starts.push_back(total);
        total += chunk->items.size();
        chunks.push_back(std::move(chunk));
    }

    void single(std::vector<T> items) {
        if (items.empty()) return;
        auto chunk = std::make_shared<Chunk>();
        chunk->items = std::move(items);
        chunk->marked = std::any_of(chunk->items.begin(), chunk->items.end(), Marked{});
        share(std::move(chunk));
    }

    void append(std::vector<T>& items) {
        if (items.empty()) return;
        const auto pieces = items.size() <= 2 * Target ? std::size_t{1} : (items.size() + Target - 1) / Target;
        for (std::size_t piece = 0; piece < pieces; ++piece) {
            const auto first = items.size() * piece / pieces;
            const auto last = items.size() * (piece + 1) / pieces;
            auto chunk = std::make_shared<Chunk>();
            chunk->items.reserve(last - first);
            for (auto index = first; index < last; ++index) chunk->items.push_back(std::move(items[index]));
            chunk->marked = std::any_of(chunk->items.begin(), chunk->items.end(), Marked{});
            share(std::move(chunk));
        }
        items.clear();
    }

    std::vector<std::shared_ptr<const Chunk>> chunks;
    std::vector<std::size_t> starts;
    std::size_t total = 0;
};

}

#endif
