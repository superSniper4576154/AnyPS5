#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_MERGEPASS_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_MERGEPASS_HPP

#include "prx/libSceAgcDriver/Graphics/include/State.hpp"
#include <cstdint>
#include <span>
#include <vector>

namespace AgcDriver::Graphics {

std::vector<std::uint32_t> MergePassFragment(std::span<const std::uint32_t> words, MergePass pass, std::uint32_t location);

}

#endif
