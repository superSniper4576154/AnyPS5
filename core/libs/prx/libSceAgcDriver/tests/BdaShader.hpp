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
inline constexpr std::array<std::uint32_t, 28> BdaFlatSplitBaseCode{
    0x34040082u, 0x34060082u, 0x4a0606ffu, BdaSplitBaseOutput, 0xf4040100u, 0xfa000000u, 0xbe880380u, 0x7e020280u, 0x7e100280u, 0xbf8cc07fu,
    0x4a120408u, 0xd70f6a06u, 0x00021204u, 0x500e1005u, 0xdc300000u, 0x047d0006u, 0xdc300100u, 0x057d0006u, 0xbf8c0070u,
    0x4a020901u, 0x4a020305u, 0x8008c008u, 0xbf0aff08u, 0x00000100u, 0xbf85fff1u,
    0xdc708000u, 0x00000103u, 0xbf810000u};
inline constexpr std::array<std::uint32_t, 19> BdaPairBaseCode{
    0x34040082u, 0x34060082u, 0x4a0606ffu, BdaSplitBaseOutput, 0xf4040100u, 0xfa000000u, 0xbf8cc07fu,
    0xdc308000u, 0x04040002u, 0xdc308040u, 0x05040002u, 0xdc308080u, 0x06040002u, 0xbf8c0070u,
    0x4a020b04u, 0x4a020306u, 0xdc708000u, 0x00000103u, 0xbf810000u};
inline constexpr std::uint32_t BvhRecordDwords = 16u;
inline constexpr std::uint32_t BvhLoopPasses = 2u;
template<bool Loop>
constexpr std::array<std::uint32_t, Loop ? 86u : 82u> MakeBvhCode() {
    std::array<std::uint32_t, Loop ? 86u : 82u> code{};
    std::size_t at = 0;
    code[at++] = 0x34020086u;
    for (std::uint32_t dword = 0; dword < BvhRecordDwords; ++dword) {
        code[at++] = 0xe0301000u | (dword * 4u);
        code[at++] = 0x80000001u | ((4u + dword) << 8u);
    }
    code[at++] = 0xbf8c3f70u;
    if (Loop) code[at++] = 0xbe940380u;
    for (const std::uint32_t word : {0xf19c9f01u, 0x00031405u, 0xf1989f07u, 0x00021804u, 0x0a090807u, 0x0e0d0c0bu, 0x0000100fu, 0xf19c9f05u, 0x40031c05u, 0x09080706u, 0x1312110au, 0xf1989f05u, 0x40022004u, 0x0a090807u, 0x00131211u}) code[at++] = word;
    if (Loop) {
        code[at++] = 0x80148114u;
        code[at++] = 0xbf0a8014u | (BvhLoopPasses << 8u);
        code[at++] = 0xbf85ffeeu;
    }
    for (std::uint32_t dword = 0; dword < BvhRecordDwords; ++dword) {
        code[at++] = 0xe0701000u | (dword * 4u);
        code[at++] = 0x80010001u | ((20u + dword) << 8u);
    }
    code[at++] = 0xbf810000u;
    return code;
}
std::vector<std::uint32_t> MakeBdaAnchoredReadTestShader(const BdaAnchoredReadProgram& reads, bool anchored);
void RunBdaStoreExecutionTests(const AgcDriver::Graphics::Context& context);
void RunBdaFaultSlotExecutionTests(const AgcDriver::Graphics::Context& context);
void RunBdaExecutionTests(const AgcDriver::Graphics::Context& context);
void RunBdaContractTests();
void RunBdaLeanVariantTests(const AgcDriver::Graphics::Context& context);
void RunLeanVariantStaticTests();

#endif
