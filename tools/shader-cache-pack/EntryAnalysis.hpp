#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>

namespace ShaderCachePack {

struct EntrySplit {
    std::size_t moduleOffset = 0;
    std::size_t moduleBytes = 0;
};

[[nodiscard]] EntrySplit SplitEntry(std::span<const std::byte> file);

inline constexpr std::size_t SketchSize = 64;

struct ModuleSketch {
    std::array<std::uint64_t, SketchSize> minimums{};
    std::uint32_t instructions = 0;
};

[[nodiscard]] ModuleSketch SketchModule(std::span<const std::byte> module);
[[nodiscard]] double EstimateSimilarity(const ModuleSketch& left, const ModuleSketch& right);

class BaseSelector {
public:
    explicit BaseSelector(double minimumSimilarity = 0.5);
    ~BaseSelector();
    BaseSelector(const BaseSelector&) = delete;
    BaseSelector& operator=(const BaseSelector&) = delete;
    [[nodiscard]] std::optional<std::uint32_t> Choose(const ModuleSketch& sketch, std::uint64_t moduleBytes) const;
    void AddKeyframe(std::uint32_t id, const ModuleSketch& sketch, std::uint64_t moduleBytes);
    [[nodiscard]] std::size_t KeyframeCount() const;

private:
    struct State;
    std::unique_ptr<State> state;
};

}
