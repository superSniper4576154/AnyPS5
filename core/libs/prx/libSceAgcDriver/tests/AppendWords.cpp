#include "prx/libSceAgcDriver/Execution/include/Driver/Memory/AppendWords.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using AgcDriver::DriverDetail::AppendWords;
using AgcDriver::DriverDetail::WordCount;

static void expect(bool condition, const char* message) {
    if (!condition) {
        std::printf("FAIL: %s\n", message);
        std::exit(1);
    }
}

static std::vector<std::uint32_t> fill(std::size_t count, std::uint32_t seed) {
    std::vector<std::uint32_t> words(count);
    for (std::size_t i = 0; i < count; ++i) words[i] = seed + static_cast<std::uint32_t>(i) * 2654435761u;
    return words;
}

static void testBothPathsAppendTheSameWords() {
    const auto first = fill(1000, 1);
    const auto second = fill(37, 5000);
    for (const bool unzeroed : {true, false}) {
        std::vector<std::uint32_t> words;
        AppendWords(words, std::as_bytes(std::span(first)), unzeroed);
        AppendWords(words, std::as_bytes(std::span(second)), unzeroed);
        expect(words.size() == first.size() + second.size(), "the appended size is wrong");
        expect(std::equal(first.begin(), first.end(), words.begin()), "the first run changed");
        expect(std::equal(second.begin(), second.end(), words.begin() + static_cast<std::ptrdiff_t>(first.size())), "the second run changed");
    }
}

static void testUnalignedBytesAreCopied() {
    const auto source = fill(64, 9);
    std::vector<std::byte> shifted(source.size() * sizeof(std::uint32_t) + 3);
    std::memcpy(shifted.data() + 1, source.data(), source.size() * sizeof(std::uint32_t));
    std::vector<std::uint32_t> words;
    AppendWords(words, std::span<const std::byte>(shifted).subspan(1, source.size() * sizeof(std::uint32_t)));
    expect(words == source, "unaligned bytes were not copied word for word");
}

static void testPartialTrailingWordIsDropped() {
    const auto source = fill(8, 3);
    std::vector<std::uint32_t> words;
    AppendWords(words, std::as_bytes(std::span(source)).first(source.size() * sizeof(std::uint32_t) - 1));
    expect(words.size() == source.size() - 1, "a trailing partial word was kept");
    expect(WordCount(std::as_bytes(std::span(source)).first(7)) == 1, "the word count of seven bytes is not one");
}

static void testEmptyAppendsNothing() {
    std::vector<std::uint32_t> words{1, 2, 3};
    AppendWords(words, {});
    expect(words.size() == 3, "an empty span changed the vector");
}

static void testReservedCapacityIsKept() {
    const auto source = fill(4096, 11);
    std::vector<std::uint32_t> words;
    words.reserve(source.size() * 2);
    const auto* data = words.data();
    AppendWords(words, std::as_bytes(std::span(source)));
    AppendWords(words, std::as_bytes(std::span(source)));
    expect(words.data() == data, "appending inside the reserved capacity reallocated");
}

int main() {
    testBothPathsAppendTheSameWords();
    testUnalignedBytesAreCopied();
    testPartialTrailingWordIsDropped();
    testEmptyAppendsNothing();
    testReservedCapacityIsKept();
    std::printf("ok\n");
    return 0;
}
