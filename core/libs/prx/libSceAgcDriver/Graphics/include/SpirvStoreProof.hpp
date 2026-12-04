#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_SPIRVSTOREPROOF_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_SPIRVSTOREPROOF_HPP

#include <cstdint>
#include <span>

namespace AgcDriver::Graphics {

bool StoreProofEnabled();
bool SpirvStoresOutsideGuestMemory(std::span<const std::uint32_t> words);
bool SpirvStoresAt(std::span<const std::uint32_t> words, std::uint32_t instruction);
void SetStoresProvenForTest(bool proven);
bool StoresProvenForTest();

}

#endif
