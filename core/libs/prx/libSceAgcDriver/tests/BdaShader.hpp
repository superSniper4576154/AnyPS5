#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_TESTS_BDASHADER_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_TESTS_BDASHADER_HPP

#include "prx/libSceAgcDriver/Graphics/include/Context.hpp"
#include "BdaAbi.hpp"
#include <array>
#include <cstdint>
#include <initializer_list>
#include <vector>

std::vector<std::uint32_t> MakeBdaTestShader(std::uint64_t address, std::uint32_t bits, std::int64_t offset = 0, std::uint32_t lean = 0);
std::vector<std::uint32_t> MakeBdaDwordReadTestShader(std::uint64_t address, std::uint32_t dwords, bool coherent, bool stops);
std::vector<std::uint32_t> MakeBdaSpanReadTestShader(std::uint64_t address, std::uint32_t offset, std::uint32_t extracted, bool coherent, bool stops);
std::vector<std::uint32_t> MakeBdaFaultSequenceTestShader(std::initializer_list<ShaderRecompiler::BdaAbi::FaultReason> reasons, std::uint64_t address = 0);
std::vector<std::uint32_t> MakeBdaDwordWriteTestShader(std::uint64_t address, std::uint32_t dwords, const std::uint32_t* values);
std::vector<std::uint32_t> MakeBdaStoreTestShader(std::uint64_t address, std::uint32_t value, std::uint32_t bits, bool coherent);
std::vector<std::uint32_t> MakeBdaWriteTestShader(std::uint64_t address, std::uint32_t value, std::uint32_t bits, bool coherent);
std::vector<std::uint32_t> MakeBdaStoreLoadTestShader(std::uint64_t store, std::uint64_t load, std::uint32_t value, std::uint32_t bits);
inline constexpr std::uint32_t BdaAnchoredReadInputWord = 256;
struct BdaAnchoredRead {
    std::int32_t immediate = 0;
    std::uint32_t bits = 32;
    std::uint32_t dwords = 1;
    std::uint32_t used = 1;
};
struct BdaAnchoredReadProgram {
    std::vector<BdaAnchoredRead> reads;
    bool stops = true;
    bool elect = false;
    bool coherent = false;
    std::uint32_t lanes = 1;
    bool sentinel = false;
    std::uint32_t cacheEntries = 0;
    std::uint32_t repeats = 1;
};
inline constexpr std::uint32_t BdaAnchoredReadSentinel = 0xdeadbeefu;
inline constexpr std::uint32_t BdaSplitBasePointer = 0x100u;
inline constexpr std::uint32_t BdaSplitBaseOutput = 0x8000u;
inline constexpr std::array<std::uint32_t, 28> BdaSplitBaseCode{
    0x34040082u, 0x34060082u, 0x4a0606ffu, BdaSplitBaseOutput, 0xf4040100u, 0xfa000000u, 0xbe880380u, 0x7e020280u, 0xbf8cc07fu,
    0x80060804u, 0x82078005u, 0xdc308000u, 0x04060002u, 0xdc308100u, 0x05060002u, 0xf4000243u, 0xfa000008u, 0xbf8c0070u,
    0x4a020901u, 0x4a020305u, 0x4a020209u, 0x8008c008u, 0xbf0aff08u, 0x00000100u, 0xbf85fff0u,
    0xdc708000u, 0x00000103u, 0xbf810000u};
std::vector<std::uint32_t> MakeBdaAnchoredReadTestShader(const BdaAnchoredReadProgram& reads, bool anchored);
void RunBdaStoreExecutionTests(const AgcDriver::Graphics::Context& context);
void RunBdaFaultSlotExecutionTests(const AgcDriver::Graphics::Context& context);
void RunBdaExecutionTests(const AgcDriver::Graphics::Context& context);
void RunBdaContractTests();
void RunBdaLeanVariantTests(const AgcDriver::Graphics::Context& context);
void RunLeanVariantStaticTests();

#endif
