#ifndef CORE_SHADER_RECOMPILER_SPIRVSPANNEDUNIFORMITY_HPP
#define CORE_SHADER_RECOMPILER_SPIRVSPANNEDUNIFORMITY_HPP

#include <cstdint>
#include <optional>
#include <span>
#include <string>

namespace ShaderRecompiler {

[[nodiscard]] bool SpannedSnapshotLoadsEnabled(const char* optOut);

[[nodiscard]] bool SpannedStoreProofEnabled(const char* optOut);

[[nodiscard]] bool SpannedScalarLoadsEnabled(const char* optOut);

[[nodiscard]] std::optional<std::string> SpannedBarrierInDivergentFlow(std::span<const std::uint32_t> words, std::span<const std::uint32_t> snapshotVariables = {}, std::span<const std::uint32_t> scalarLoadResults = {}, bool barrierStores = true, bool unreachableExits = true);

[[nodiscard]] std::optional<std::string> SpannedUnreachableOutsideSpecializedSwitch(std::span<const std::uint32_t> words);

}

#endif
