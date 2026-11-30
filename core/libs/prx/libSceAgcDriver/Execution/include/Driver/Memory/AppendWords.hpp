#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_MEMORY_APPENDWORDS_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_MEMORY_APPENDWORDS_HPP

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <vector>

namespace AgcDriver::DriverDetail {

inline bool AppendWordsUnzeroed() {
    static const bool enabled = std::getenv("APS5_NO_UNZEROED_WORD_APPEND") == nullptr;
    return enabled;
}

inline void AppendWords(std::vector<std::uint32_t>& words, std::span<const std::byte> bytes, bool unzeroed = true) {
    const auto count = bytes.size() / sizeof(std::uint32_t);
    if (count == 0) return;
    if (unzeroed && reinterpret_cast<std::uintptr_t>(bytes.data()) % alignof(std::uint32_t) == 0) {
        const auto* first = reinterpret_cast<const std::uint32_t*>(bytes.data());
        words.insert(words.end(), first, first + count);
        return;
    }
    const auto offset = words.size();
    words.resize(offset + count);
    std::memcpy(words.data() + offset, bytes.data(), count * sizeof(std::uint32_t));
}

inline std::size_t WordCount(std::span<const std::byte> bytes) {
    return bytes.size() / sizeof(std::uint32_t);
}

}

#endif
