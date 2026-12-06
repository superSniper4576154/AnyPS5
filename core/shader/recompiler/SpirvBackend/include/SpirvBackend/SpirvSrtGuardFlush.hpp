#ifndef CORE_SHADER_RECOMPILER_SPIRVBACKEND_SPIRVSRTGUARDFLUSH_HPP
#define CORE_SHADER_RECOMPILER_SPIRVBACKEND_SPIRVSRTGUARDFLUSH_HPP

#include <cstdint>
#include <vector>

namespace ShaderRecompiler {

struct SpirvSrtGuardFlush {
    std::uint32_t variable = 0;
    std::uint32_t u32 = 0;
    std::uint32_t boolean = 0;
    std::uint32_t zero = 0;
    std::uint32_t pointerType = 0;
    std::uint32_t faultBuffer = 0;
    std::uint32_t word = 0;
    std::uint32_t scope = 0;
    std::uint32_t relaxed = 0;
};

void FlushSrtGuardRecordAtReturns(const SpirvSrtGuardFlush& flush, std::uint32_t entryFunction, std::vector<std::uint32_t>& words);

}

#endif
