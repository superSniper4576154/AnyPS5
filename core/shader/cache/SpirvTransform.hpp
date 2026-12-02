#pragma once
#include <cstddef>
#include <span>
#include <vector>

namespace ShaderCachePack {

[[nodiscard]] bool EncodeSpirv(std::span<const std::byte> module, std::vector<std::byte>& encoded);
[[nodiscard]] bool DecodeSpirv(std::span<const std::byte> encoded, std::span<std::byte> module);
void TrimSpirvBuffers();

}
