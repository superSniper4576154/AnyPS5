#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_TRANSLATEAHEADINPUT_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_TRANSLATEAHEADINPUT_HPP

#include <cstddef>
#include <cstdint>
#include <istream>
#include <span>
#include <string>
#include <vector>

namespace AgcDriver::Tools::TranslateAhead {

inline constexpr std::uint64_t MaximumBlobBytes = 1ull << 27u;

struct ManifestShader {
    std::string hash;
    std::uint64_t size = 0;
    std::uint64_t occurrences = 0;
    std::uint8_t type = 0;
};

struct Manifest {
    std::vector<ManifestShader> shaders;
    std::uint64_t rows = 0;
    std::uint64_t otherTypes = 0;
};

struct RelocatedShader {
    std::uint64_t codeAddress = 0;
    std::uint64_t headerAddress = 0;
    std::uint8_t type = 0;
    std::vector<std::uint32_t> code;
    std::vector<std::byte> header;
};

Manifest ReadManifest(std::istream& in);
RelocatedShader Relocate(std::span<const std::uint8_t> blob, std::uint64_t index);

}

#endif
