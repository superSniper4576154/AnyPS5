#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_SPIRVSTOREPROOF_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_SPIRVSTOREPROOF_HPP

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace AgcDriver::Graphics {

bool StoreProofEnabled();
bool SpirvStoresOutsideGuestMemory(std::span<const std::uint32_t> words);
bool SpirvStoresAt(std::span<const std::uint32_t> words, std::uint32_t instruction);
void SetStoresProvenForTest(bool proven);
bool StoresProvenForTest();

struct StoreBaseWord {
    enum class Source : std::uint8_t { Constant, Buffer, Push };
    Source source = Source::Constant;
    std::uint32_t set = 0;
    std::uint32_t binding = 0;
    std::uint32_t index = 0;
    bool specialized = false;
    std::uint32_t specId = 0;
    std::uint32_t specDefault = 0;

    bool operator==(const StoreBaseWord& other) const = default;
};

struct StoreBase {
    StoreBaseWord low;
    StoreBaseWord high;

    bool operator==(const StoreBase& other) const = default;
};

bool NarrowAddressStoresEnabled();
std::optional<std::vector<StoreBase>> SpirvStoreBases(std::span<const std::uint32_t> words);

}

#endif
