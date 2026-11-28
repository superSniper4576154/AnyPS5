#ifndef CORE_SHADER_RECOMPILER_SPIRVREDUNDANCY_HPP
#define CORE_SHADER_RECOMPILER_SPIRVREDUNDANCY_HPP

#include <cstdint>
#include <span>
#include <vector>

namespace ShaderRecompiler {

struct SpirvRedundancyStats {
    std::size_t merged = 0;
    std::size_t folded = 0;
    std::size_t removed = 0;
};

[[nodiscard]] bool SpirvRedundancyEnabled();

[[nodiscard]] std::size_t SpirvShrinkMinimumWords();

[[nodiscard]] std::vector<std::uint32_t> EliminateRedundantSpirv(std::span<const std::uint32_t> words, SpirvRedundancyStats* stats = nullptr);

[[nodiscard]] bool SpirvDeadConstantsEnabled();

[[nodiscard]] std::vector<std::uint32_t> EliminateDeadConstants(std::span<const std::uint32_t> words, std::size_t* removed = nullptr);

}

#endif
