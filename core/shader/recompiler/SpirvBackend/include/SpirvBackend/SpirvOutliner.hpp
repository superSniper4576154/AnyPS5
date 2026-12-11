#ifndef CORE_SHADER_RECOMPILER_SPIRVOUTLINER_HPP
#define CORE_SHADER_RECOMPILER_SPIRVOUTLINER_HPP

#include <cstdint>
#include <span>
#include <vector>

namespace ShaderRecompiler {

struct SpirvOutlineStats {
    std::size_t functions = 0;
    std::size_t calls = 0;
    std::size_t armFunctions = 0;
    std::size_t armCalls = 0;
};

[[nodiscard]] bool SpirvOutliningEnabled();

[[nodiscard]] bool SpirvSharedCalleesEnabled();

[[nodiscard]] std::vector<std::uint32_t> OutlineRepeatedSpirvRegions(std::span<const std::uint32_t> words, SpirvOutlineStats* stats = nullptr, bool arms = false, bool keepsImageReads = false);

}

#endif
