#include "SpirvTransform.hpp"

namespace ShaderCachePack {

bool EncodeSpirv(std::span<const std::byte>, std::vector<std::byte>&) {
    return false;
}

bool DecodeSpirv(std::span<const std::byte>, std::span<std::byte>) {
    return false;
}

}
