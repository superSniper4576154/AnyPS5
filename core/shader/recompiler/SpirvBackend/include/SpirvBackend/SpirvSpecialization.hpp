#ifndef CORE_SHADER_RECOMPILER_SPIRVSPECIALIZATION_HPP
#define CORE_SHADER_RECOMPILER_SPIRVSPECIALIZATION_HPP

#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace ShaderRecompiler {

[[nodiscard]] std::vector<std::uint32_t> SpecializeSpirv(std::span<const std::uint32_t> words);
[[nodiscard]] std::vector<std::uint32_t> SpecializeSpirv(std::vector<std::uint32_t>&& words);

enum class SpecializationTableRefusal : std::uint8_t {
    OutsideFunction,
    ConstantOperand,
    Decorated,
    Type,
    Count
};

struct LoweredSpecializationTable {
    std::vector<std::uint32_t> words;
    std::vector<std::uint32_t> lowered;
    std::vector<std::pair<std::uint32_t, SpecializationTableRefusal>> refused;
};

[[nodiscard]] const char* SpecializationTableRefusalName(SpecializationTableRefusal refusal);
[[nodiscard]] LoweredSpecializationTable AnalyzeSpecializationTable(std::span<const std::uint32_t> words, std::span<const std::uint32_t> specIds);
[[nodiscard]] LoweredSpecializationTable LowerSpecializationToSelection(std::span<const std::uint32_t> words, std::span<const std::uint32_t> specIds, std::span<const std::uint32_t> configurations, std::uint32_t descriptorSet, std::uint32_t binding);
[[nodiscard]] LoweredSpecializationTable LowerSpecializationToRow(std::span<const std::uint32_t> words, std::span<const std::uint32_t> specIds, std::uint32_t descriptorSet, std::uint32_t binding);

}

#endif
