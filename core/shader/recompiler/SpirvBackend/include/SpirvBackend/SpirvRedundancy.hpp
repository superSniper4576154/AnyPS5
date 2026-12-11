#ifndef CORE_SHADER_RECOMPILER_SPIRVREDUNDANCY_HPP
#define CORE_SHADER_RECOMPILER_SPIRVREDUNDANCY_HPP

#include <cstdint>
#include <span>
#include <vector>

namespace ShaderRecompiler {

struct SpirvHoistStats {
    std::size_t hoisted = 0;
    std::size_t merged = 0;
};

struct SpirvRedundancyStats {
    std::size_t merged = 0;
    std::size_t folded = 0;
    std::size_t removed = 0;
};

[[nodiscard]] bool SpirvRedundancyEnabled();

[[nodiscard]] std::size_t SpirvShrinkMinimumWords();

[[nodiscard]] std::vector<std::uint32_t> EliminateRedundantSpirv(std::span<const std::uint32_t> words, SpirvRedundancyStats* stats = nullptr);

[[nodiscard]] std::vector<std::uint32_t> HoistSelectionDuplicates(std::span<const std::uint32_t> words, SpirvHoistStats* stats = nullptr);

[[nodiscard]] bool SpirvDeadConstantsEnabled();

[[nodiscard]] std::vector<std::uint32_t> EliminateDeadConstants(std::span<const std::uint32_t> words, std::size_t* removed = nullptr);

}

#endif
