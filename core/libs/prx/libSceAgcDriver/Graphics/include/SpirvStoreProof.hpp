#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_SPIRVSTOREPROOF_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_SPIRVSTOREPROOF_HPP

#include <cstdint>
#include <optional>
#include <span>
#include <string>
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
    std::uint32_t mask = 0xffffffffu;
    bool arrayed = false;
    std::uint32_t element = 0;

    bool operator==(const StoreBaseWord& other) const = default;
};

struct StoreBase {
    StoreBaseWord low;
    StoreBaseWord high;

    bool operator==(const StoreBase& other) const = default;
};

enum class StoreBaseRefusal : std::uint8_t { None, NotRun, Off, NoAnalysis, LoadedHigh, Index, Source, Patched, PushRange, Specialization, PairShape, GaveUp, BaseOutside, Other, Count };

struct StoreBaseAnalysis {
    std::optional<std::vector<StoreBase>> bases;
    StoreBaseRefusal refusal = StoreBaseRefusal::None;
    std::uint32_t detail = 0;
    std::string text;
};

const char* StoreBaseRefusalName(StoreBaseRefusal refusal);
bool NarrowAddressStoresEnabled();
StoreBaseAnalysis AnalyzeStoreBases(std::span<const std::uint32_t> words);
std::optional<std::vector<StoreBase>> SpirvStoreBases(std::span<const std::uint32_t> words);

}

#endif
