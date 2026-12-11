#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Memory/DwordPatternFill.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/DepthSurface.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestBufferMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Resources.hpp"
#include "prx/libSceAgcDriver/Submit/include/Dcb.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "prx/libc/include/Shutdown.hpp"
#include "DepthFastClearHarness.hpp"
#include "VulkanTestDevice.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <mutex>
#include <span>
#include <optional>
#include <string>
#include <vector>

namespace {

using DepthFastClearHarness::Compile;
using DepthFastClearHarness::Covered;
using DepthFastClearHarness::Draw;
using DepthFastClearHarness::HtileBytes;
using DepthFastClearHarness::Require;
using DepthFastClearHarness::Shaders;
using DepthFastClearHarness::Surface;

constexpr auto HtileFillBytes = static_cast<std::uint32_t>(HtileBytes);

class GuestBlock {
public:
    GuestBlock() {
        constexpr std::size_t bytes = 65536;
#ifdef _WIN32
        block = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
        block = static_cast<std::uint8_t*>(std::aligned_alloc(bytes, bytes));
#endif
        Require(block != nullptr, "depth fast clear submit: cannot allocate a guest block");
        std::memset(block, 0, bytes);
        GuestAllocations::Mutation().Add(block, bytes, true, true, true);
    }

    GuestBlock(const GuestBlock&) = delete;
    GuestBlock& operator=(const GuestBlock&) = delete;

    std::uint8_t* Data() { return block; }

    std::uint64_t Address() const { return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(block)); }

private:
    std::uint8_t* block = nullptr;
};

GuestBlock& NewBlock() {
    static auto* blocks = new std::deque<GuestBlock>();
    return blocks->emplace_back();
}

std::uint32_t Low(std::uint64_t value) { return static_cast<std::uint32_t>(value); }

std::uint32_t High(std::uint64_t value) { return static_cast<std::uint32_t>(value >> 32u); }

std::vector<std::uint32_t> Pm4Packet(std::uint32_t opcode, std::initializer_list<std::uint32_t> body) {
    std::vector<std::uint32_t> words{0xc0000000u | (static_cast<std::uint32_t>(body.size() - 1) << 16u) | (opcode << 8u)};
    words.insert(words.end(), body);
    return words;
}

void Submit(std::initializer_list<std::vector<std::uint32_t>> packets) {
    std::vector<std::uint32_t> words;
    for (const auto& packet : packets) words.insert(words.end(), packet.begin(), packet.end());
    Packet dcb{words.data(), static_cast<std::uint32_t>(words.size()), 0, {}};
    Require(sceAgcDriverSubmitDcb(&dcb) == 0, "depth fast clear submit: DCB submission failed");
    AgcDriverWaitIdle_nid_postfix();
}

void DmaFill(const GuestBlock& htile, std::uint32_t bytes, std::uint32_t pattern) {
    Submit({Pm4Packet(0x50, {0x40000000u, pattern, 0, Low(htile.Address()), High(htile.Address()), bytes})});
}

constexpr std::array<std::uint32_t, 9> FillKernel{0xd7460004u, 0x04010c08u, 0x7e000204u, 0x7e020205u, 0x7e040206u, 0x7e060207u, 0xe01c2000u, 0x80000004u, 0xbf810000u};

constexpr std::array<std::uint32_t, 12> BufferPatternFillKernel{0xd7460004u, 0x04010c08u, 0xf4280302u, 0xfa000000u, 0xbf8cc07fu, 0x7e00020cu, 0x7e02020du, 0x7e04020eu, 0x7e06020fu, 0xe01c2000u, 0x80000004u, 0xbf810000u};

constexpr std::array<std::uint32_t, 12> BufferPatternFillKernelLowRegisters{0xd7460004u, 0x04010c08u, 0xf4280102u, 0xfa000000u, 0xbf8cc07fu, 0x7e000204u, 0x7e020205u, 0x7e040206u, 0x7e060207u, 0xe01c2000u, 0x80000004u, 0xbf810000u};

void BufferPatternFillMatches() {
    using AgcDriver::DriverDetail::MatchesBufferPatternFillKernel;
    Require(MatchesBufferPatternFillKernel(BufferPatternFillKernel), "the buffer pattern fill loading its pattern into s[12:15] was not recognized");
    Require(MatchesBufferPatternFillKernel(BufferPatternFillKernelLowRegisters), "the buffer pattern fill loading its pattern into s[4:7] was not recognized");
    for (const auto* kernel : {&BufferPatternFillKernel, &BufferPatternFillKernelLowRegisters}) {
        Require(!MatchesBufferPatternFillKernel(std::span(*kernel).first(kernel->size() - 1)), "a truncated buffer pattern fill matched");
        for (std::size_t word = 0; word < kernel->size(); ++word) {
            for (std::uint32_t bit = 0; bit < 32; ++bit) {
                auto altered = *kernel;
                altered[word] ^= 1u << bit;
                Require(!MatchesBufferPatternFillKernel(altered), "a buffer pattern fill with one bit changed matched");
            }
        }
    }
    auto overStore = BufferPatternFillKernelLowRegisters;
    overStore[2] = 0xf4280002u;
    for (std::uint32_t word = 0; word < 4; ++word) overStore[5 + word] = 0x7e000200u | (word << 17u) | word;
    Require(!MatchesBufferPatternFillKernel(overStore), "a buffer pattern fill loading its pattern over the store's V# in s[0:3] matched");
}

void DispatchFill(const GuestBlock& code, const GuestBlock& htile, std::uint32_t bytes, const GuestBlock* patternBuffer = nullptr) {
    const auto kernel = code.Address();
    const auto base = htile.Address();
    const auto source = patternBuffer != nullptr ? patternBuffer->Address() : 0;
    Submit({
        Pm4Packet(0x76, {0x20c, Low(kernel >> 8u)}),
        Pm4Packet(0x76, {0x20d, High(kernel >> 8u) & 0xffu}),
        Pm4Packet(0x76, {0x207, 64}),
        Pm4Packet(0x76, {0x208, 1}),
        Pm4Packet(0x76, {0x209, 1}),
        Pm4Packet(0x76, {0x213, (8u << 1u) | 0x80u}),
        Pm4Packet(0x76, {0x240, Low(base)}),
        Pm4Packet(0x76, {0x241, (High(base) & 0xffffu) | (16u << 16u)}),
        Pm4Packet(0x76, {0x242, bytes / 16u}),
        Pm4Packet(0x76, {0x243, 0x4bfacu}),
        Pm4Packet(0x76, {0x244, Low(source)}),
        Pm4Packet(0x76, {0x245, source != 0 ? (High(source) & 0xffffu) | (16u << 16u) : 0}),
        Pm4Packet(0x76, {0x246, source != 0 ? 1u : 0}),
        Pm4Packet(0x76, {0x247, source != 0 ? 0x4dfacu : 0}),
        Pm4Packet(0x15, {bytes / 1024u, 1, 1, 0x41}),
    });
}

constexpr std::array<std::uint32_t, 10> UnknownFillKernel{0xbf800000u, 0xd7460004u, 0x04010c08u, 0x7e000204u, 0x7e020205u, 0x7e040206u, 0x7e060207u, 0xe01c2000u, 0x80000004u, 0xbf810000u};

bool StoresFills(AgcDriver::VulkanDevice& device, const GuestBlock& probe) {
    std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
    std::array<std::uint32_t, 4> pattern{};
    const bool stored = device.FillBuffer(probe.Address(), 4096, pattern);
    device.WaitIdle();
    return stored;
}

void DmaFillClearsDepth(AgcDriver::VulkanDevice& device, const Shaders& shaders) {
    const auto& htile = NewBlock();
    const Surface surface{NewBlock().Address(), 0, htile.Address(), false, VK_FORMAT_D32_SFLOAT};
    Require(Draw(device, shaders, surface, {.depthWrite = true}) == Covered, "a new depth surface was not cleared to DB_DEPTH_CLEAR (1.0)");
    Require(Draw(device, shaders, surface, {}) == 0u, "a draw at depth 0.5 passed LESS against the 0.5 written before it");
    DmaFill(htile, HtileFillBytes - 4u, 0u);
    Require(Draw(device, shaders, surface, {}) == 0u, "a DMA_DATA fill shorter than the HTILE cleared the depth");
    DmaFill(htile, HtileFillBytes, 0xffffffffu);
    Require(Draw(device, shaders, surface, {}) == 0u, "a DMA_DATA fill expanded to ZMask 0xf cleared the depth");
    DmaFill(htile, HtileFillBytes, 0u);
    Require(Draw(device, shaders, surface, {.depthWrite = true}) == Covered, "a DMA_DATA fill of 0 over the HTILE did not clear the depth to DB_DEPTH_CLEAR (1.0)");
    Require(Draw(device, shaders, surface, {}) == 0u, "the depth written after the DMA_DATA clear was lost");
}

void DispatchFillClearsDepth(AgcDriver::VulkanDevice& device, const Shaders& shaders) {
    const auto& htile = NewBlock();
    auto& code = NewBlock();
    std::memcpy(code.Data(), FillKernel.data(), sizeof(FillKernel));
    const Surface surface{NewBlock().Address(), 0, htile.Address(), false, VK_FORMAT_D32_SFLOAT};
    Require(Draw(device, shaders, surface, {.depthWrite = true}) == Covered, "a new depth surface was not cleared to DB_DEPTH_CLEAR (1.0)");
    Require(Draw(device, shaders, surface, {}) == 0u, "a draw at depth 0.5 passed LESS against the 0.5 written before it");
    DispatchFill(code, htile, HtileFillBytes);
    Require(Draw(device, shaders, surface, {.depthWrite = true}) == Covered, "a compute fill of 0 over the HTILE did not clear the depth to DB_DEPTH_CLEAR (1.0)");
    Require(Draw(device, shaders, surface, {}) == 0u, "the depth written after the compute fill clear was lost");
}

void DispatchBufferPatternFillClearsDepth(AgcDriver::VulkanDevice& device, const Shaders& shaders) {
    for (const auto* kernel : {&BufferPatternFillKernel, &BufferPatternFillKernelLowRegisters}) {
        const auto& htile = NewBlock();
        auto& code = NewBlock();
        std::memcpy(code.Data(), kernel->data(), sizeof(*kernel));
        auto& pattern = NewBlock();
        const Surface surface{NewBlock().Address(), 0, htile.Address(), false, VK_FORMAT_D32_SFLOAT};
        Require(Draw(device, shaders, surface, {.depthWrite = true}) == Covered, "a new depth surface was not cleared to DB_DEPTH_CLEAR (1.0)");
        std::memset(pattern.Data(), 0xff, 16);
        DispatchFill(code, htile, HtileFillBytes, &pattern);
        Require(Draw(device, shaders, surface, {}) == 0u, "a compute fill with the buffer pattern 0xffffffff (ZMask 0xf) cleared the depth");
        std::memset(pattern.Data(), 0, 16);
        DispatchFill(code, htile, HtileFillBytes, &pattern);
        Require(Draw(device, shaders, surface, {.depthWrite = true}) == Covered, "a compute fill with the buffer pattern 0 over the HTILE did not clear the depth to DB_DEPTH_CLEAR (1.0)");
    }
}

void DrawAfterFastClearExpandsHtile(AgcDriver::VulkanDevice& device, const Shaders& shaders) {
    for (const bool stencil : {false, true}) {
        auto& htile = NewBlock();
        const Surface surface{NewBlock().Address(), stencil ? NewBlock().Address() : 0, htile.Address(), stencil, stencil ? VK_FORMAT_D32_SFLOAT_S8_UINT : VK_FORMAT_D32_SFLOAT};
        Require(Draw(device, shaders, surface, {.depthWrite = true}) == Covered, "a new depth surface was not cleared to DB_DEPTH_CLEAR (1.0)");
        DmaFill(htile, HtileFillBytes, stencil ? 0xf0u : 0u);
        Require(Draw(device, shaders, surface, {.depthWrite = true}) == Covered, "a fast clear through the HTILE did not clear the depth to DB_DEPTH_CLEAR (1.0)");
        std::vector<std::uint32_t> words(HtileFillBytes / 4u);
        AgcDriver::GuestMemory::Read(htile.Address(), std::as_writable_bytes(std::span(words)), 4);
        const auto expanded = stencil ? 0xfffff3ffu : 0xfffc000fu;
        for (const auto word : words) Require(word == expanded, stencil ? "a draw after a depth and stencil fast clear left HTILE words other than expanded (0xfffff3ff)" : "a draw after a depth fast clear left HTILE words other than expanded (0xfffc000f): a kernel decoding the depth through ZMask 0 reads the clear value, not the drawn depth");
        Require(Draw(device, shaders, surface, {}) == 0u, "the depth drawn after the fast clear was cleared again");
    }
}

void UnknownKernelClearsTwice(AgcDriver::VulkanDevice& device, const Shaders& shaders) {
    const auto& htile = NewBlock();
    auto& code = NewBlock();
    std::memcpy(code.Data(), UnknownFillKernel.data(), sizeof(UnknownFillKernel));
    const Surface surface{NewBlock().Address(), 0, htile.Address(), false, VK_FORMAT_D32_SFLOAT};
    Require(Draw(device, shaders, surface, {.depthWrite = true}) == Covered, "a new depth surface was not cleared to DB_DEPTH_CLEAR (1.0)");
    for (const char* frame : {"first", "second"}) {
        DispatchFill(code, htile, HtileFillBytes);
        Require(Draw(device, shaders, surface, {.depthWrite = true}) == Covered, std::string("the ") + frame + " clear an unrecognized kernel wrote into the HTILE was not taken");
        Require(Draw(device, shaders, surface, {}) == 0u, std::string("the depth written after the ") + frame + " kernel clear was lost");
    }
}

std::uint32_t* WordsAt(GuestBlock& block, std::size_t offset) { return reinterpret_cast<std::uint32_t*>(block.Data() + offset); }

bool AllWords(const std::uint32_t* words, std::uint32_t value) { return std::all_of(words, words + HtileFillBytes / 4u, [&](std::uint32_t word) { return word == value; }); }

void ExpandedTileKeepsSlice(AgcDriver::VulkanDevice& device, const Shaders& shaders) {
    auto& htile = NewBlock();
    const Surface first{NewBlock().Address(), 0, htile.Address(), false, VK_FORMAT_D32_SFLOAT, 0};
    const Surface second{NewBlock().Address(), 0, htile.Address() + HtileFillBytes, false, VK_FORMAT_D32_SFLOAT, 1};
    Require(Draw(device, shaders, first, {.depthWrite = true}) == Covered, "slice 0 was not cleared to DB_DEPTH_CLEAR (1.0)");
    Require(Draw(device, shaders, second, {.depthWrite = true}) == Covered, "slice 1 was not cleared to DB_DEPTH_CLEAR (1.0)");
    auto* sliceOne = WordsAt(htile, HtileFillBytes);
    std::fill(sliceOne, sliceOne + HtileFillBytes / 4u, 0u);
    sliceOne[0] = 0xffffffffu;
    AgcDriver::GuestMemory::MarkWritten(htile.Address() + HtileFillBytes, HtileFillBytes);
    Require(Draw(device, shaders, second, {}) == 0u, "slice 1 took a clear from HTILE words with one tile left expanded");
    Require(sliceOne[0] == 0xffffffffu && std::all_of(sliceOne + 1, sliceOne + HtileFillBytes / 4u, [](std::uint32_t word) { return word == 0u; }), "a bind of slice 1 stored back HTILE words with one tile left expanded");
    Require(AllWords(WordsAt(htile, 0), 0xfffc000fu), "a bind of slice 1 changed slice 0's HTILE");
}

void UniformSliceDecodes(AgcDriver::VulkanDevice& device, const Shaders& shaders) {
    auto& htile = NewBlock();
    const Surface first{NewBlock().Address(), 0, htile.Address(), false, VK_FORMAT_D32_SFLOAT, 0};
    const Surface second{NewBlock().Address(), 0, htile.Address() + HtileFillBytes, false, VK_FORMAT_D32_SFLOAT, 1};
    Require(Draw(device, shaders, first, {.depthWrite = true}) == Covered, "slice 0 was not cleared to DB_DEPTH_CLEAR (1.0)");
    Require(Draw(device, shaders, second, {.depthWrite = true}) == Covered, "slice 1 was not cleared to DB_DEPTH_CLEAR (1.0)");
    Require(Draw(device, shaders, second, {}) == 0u, "the depth drawn into slice 1 was lost");
    auto* sliceOne = WordsAt(htile, HtileFillBytes);
    std::fill(sliceOne, sliceOne + HtileFillBytes / 4u, 0u);
    AgcDriver::GuestMemory::MarkWritten(htile.Address() + HtileFillBytes, HtileFillBytes);
    Require(Draw(device, shaders, second, {.depthWrite = true}) == Covered, "slice 1 did not take the clear from HTILE words that are all equal");
    Require(AllWords(sliceOne, 0xfffc000fu), "slice 1's bind did not store its cleared HTILE back as expanded");
    Require(Draw(device, shaders, second, {}) == 0u, "the depth drawn into slice 1 after the clear was lost");
}

void MixedClearedSliceClears(AgcDriver::VulkanDevice& device, const Shaders& shaders) {
    auto& htile = NewBlock();
    const Surface first{NewBlock().Address(), 0, htile.Address(), false, VK_FORMAT_D32_SFLOAT, 0};
    const Surface second{NewBlock().Address(), 0, htile.Address() + HtileFillBytes, false, VK_FORMAT_D32_SFLOAT, 1};
    Require(Draw(device, shaders, first, {.depthWrite = true}) == Covered, "slice 0 was not cleared to DB_DEPTH_CLEAR (1.0)");
    Require(Draw(device, shaders, second, {.depthWrite = true}) == Covered, "slice 1 was not cleared to DB_DEPTH_CLEAR (1.0)");
    Require(Draw(device, shaders, second, {}) == 0u, "the depth drawn into slice 1 was lost");
    auto* sliceOne = WordsAt(htile, HtileFillBytes);
    for (std::uint32_t word = 0; word < HtileFillBytes / 4u; ++word) sliceOne[word] = (word / 7u) % 2u == 0u ? 0u : 0xfffffff0u;
    AgcDriver::GuestMemory::MarkWritten(htile.Address() + HtileFillBytes, HtileFillBytes);
    Require(Draw(device, shaders, second, {.depthWrite = true}) == Covered, "slice 1 did not take the clear from HTILE words that all have ZMask 0 but different Min/Max Z");
    Require(AllWords(sliceOne, 0xfffc000fu), "slice 1's bind did not store its cleared HTILE back as expanded");
    Require(AllWords(WordsAt(htile, 0), 0xfffc000fu), "a bind of slice 1 changed slice 0's HTILE");
    Require(Draw(device, shaders, second, {}) == 0u, "the depth drawn into slice 1 after the clear was lost");
}

void RecordedFillClearsWithoutWait(AgcDriver::VulkanDevice& device, const Shaders& shaders) {
    const VkStencilOpState writeFive{VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 0xffu, 0xffu, 5u};
    const VkStencilOpState equalZero{VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_EQUAL, 0xffu, 0u, 0u};
    for (const bool stencil : {false, true}) {
        auto& htile = NewBlock();
        const Surface surface{NewBlock().Address(), stencil ? NewBlock().Address() : 0, htile.Address(), stencil, stencil ? VK_FORMAT_D32_SFLOAT_S8_UINT : VK_FORMAT_D32_SFLOAT};
        Require(Draw(device, shaders, surface, {.depthWrite = true, .stencilTest = stencil, .stencil = writeFive}) == Covered, "a new depth surface was not cleared to DB_DEPTH_CLEAR (1.0)");
        Require(Draw(device, shaders, surface, {}) == 0u, "a draw at depth 0.5 passed LESS against the 0.5 written before it");
        {
            std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
            const auto word = stencil ? 0xf0u : 0u;
            const std::array<std::uint32_t, 4> pattern{word, word, word, word};
            Require(device.FillBuffer(htile.Address(), HtileFillBytes, pattern), stencil ? "the depth and stencil fast clear fill (SMem 0) over the HTILE was not recorded on the GPU" : "the fill of 0 over the HTILE was not recorded on the GPU");
        }
        const auto waits = AgcDriver::Graphics::Recorder::ThreadHookWaits();
        Require(Draw(device, shaders, surface, {.depthWrite = true}) == Covered, stencil ? "a depth and stencil fast clear fill recorded over the HTILE did not clear the depth to DB_DEPTH_CLEAR (1.0)" : "a fill of 0 recorded over the HTILE did not clear the depth to DB_DEPTH_CLEAR (1.0)");
        Require(AgcDriver::Graphics::Recorder::ThreadHookWaits() == waits, "the bind of the depth target waited for the GPU to run the fill recorded over its HTILE");
        const auto expanded = stencil ? 0xfffff3ffu : 0xfffc000fu;
        Require(AllWords(WordsAt(htile, 0), expanded), stencil ? "the bind after a depth and stencil fast clear fill recorded over the HTILE did not store it back as expanded (0xfffff3ff)" : "the bind after a fill recorded over the HTILE did not store it back as expanded (0xfffc000f)");
        if (stencil) Require(Draw(device, shaders, surface, {.depthTest = false, .stencilTest = true, .stencil = equalZero}) == Covered, "a depth and stencil fast clear fill recorded over the HTILE did not clear the stencil to 0");
        Require(Draw(device, shaders, surface, {}) == 0u, "the depth drawn after the clear from the recorded fill was cleared again");
    }
}

void RecordedMaskClearClearsWithoutWait(AgcDriver::VulkanDevice& device, const Shaders& shaders) {
    const VkStencilOpState writeFive{VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 0xffu, 0xffu, 5u};
    const VkStencilOpState equalZero{VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_EQUAL, 0xffu, 0u, 0u};
    for (const bool stencil : {false, true}) {
        auto& htile = NewBlock();
        const Surface surface{NewBlock().Address(), stencil ? NewBlock().Address() : 0, htile.Address(), stencil, stencil ? VK_FORMAT_D32_SFLOAT_S8_UINT : VK_FORMAT_D32_SFLOAT};
        Require(Draw(device, shaders, surface, {.depthWrite = true, .stencilTest = stencil, .stencil = writeFive}) == Covered, "a new depth surface was not cleared to DB_DEPTH_CLEAR (1.0)");
        Require(Draw(device, shaders, surface, {}) == 0u, "a draw at depth 0.5 passed LESS against the 0.5 written before it");
        const auto mask = stencil ? 0x0f0u : 0x3f0u;
        {
            std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
            const std::array<std::uint32_t, 4> words{0x010u & mask, 0x0a0u & mask, 0x150u & mask, 0x3f0u & mask};
            Require(device.FillBuffer(htile.Address(), HtileFillBytes, words), "the words of the HTILE mask clear were not recorded on the GPU");
            device.NoteHtileMask({htile.Address(), HtileFillBytes, mask, 0u});
        }
        const auto waits = AgcDriver::Graphics::Recorder::ThreadHookWaits();
        Require(Draw(device, shaders, surface, {.depthWrite = true}) == Covered, stencil ? "a depth and stencil clear by an HTILE mask clear did not clear the depth to DB_DEPTH_CLEAR (1.0)" : "a depth clear by an HTILE mask clear did not clear the depth to DB_DEPTH_CLEAR (1.0)");
        Require(AgcDriver::Graphics::Recorder::ThreadHookWaits() == waits, "the bind of the depth target waited for the GPU to run the HTILE mask clear recorded over its HTILE");
        const auto expanded = stencil ? 0xfffff3ffu : 0xfffc000fu;
        Require(AllWords(WordsAt(htile, 0), expanded), stencil ? "the bind after a depth and stencil HTILE mask clear did not store it back as expanded (0xfffff3ff)" : "the bind after a depth HTILE mask clear did not store it back as expanded (0xfffc000f)");
        if (stencil) Require(Draw(device, shaders, surface, {.depthTest = false, .stencilTest = true, .stencil = equalZero}) == Covered, "a depth and stencil HTILE mask clear did not clear the stencil to 0");
        Require(Draw(device, shaders, surface, {}) == 0u, "the depth drawn after the clear by the HTILE mask clear was cleared again");
    }
}

void RecordedMaskKeepingZMaskReadsBack(AgcDriver::VulkanDevice& device, const Shaders& shaders) {
    for (const bool stencil : {false, true}) {
        auto& htile = NewBlock();
        const Surface surface{NewBlock().Address(), stencil ? NewBlock().Address() : 0, htile.Address(), stencil, stencil ? VK_FORMAT_D32_SFLOAT_S8_UINT : VK_FORMAT_D32_SFLOAT};
        Require(Draw(device, shaders, surface, {.depthWrite = true}) == Covered, "a new depth surface was not cleared to DB_DEPTH_CLEAR (1.0)");
        Require(Draw(device, shaders, surface, {}) == 0u, "a draw at depth 0.5 passed LESS against the 0.5 written before it");
        const auto mask = stencil ? 0x0ffu : 0x3ffu;
        {
            std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
            const std::array<std::uint32_t, 4> words{0x015u & mask, 0x0a0u & mask, 0x15au & mask, 0x3ffu & mask};
            Require(device.FillBuffer(htile.Address(), HtileFillBytes, words), "the words of the HTILE mask clear were not recorded on the GPU");
            device.NoteHtileMask({htile.Address(), HtileFillBytes, mask, 0u});
        }
        const auto waits = AgcDriver::Graphics::Recorder::ThreadHookWaits();
        Require(Draw(device, shaders, surface, {.depthWrite = true}) == 0u, "an HTILE mask clear that keeps non-zero ZMask bits cleared the depth");
        Require(AgcDriver::Graphics::Recorder::ThreadHookWaits() != waits, "the bind after an HTILE mask clear that keeps the ZMask did not read the HTILE back");
    }
}

void RecordHtileWords(const AgcDriver::Graphics::Context& context, AgcDriver::Graphics::Recorder& recorder, const GuestBlock& htile, std::uint32_t word, bool markWritten = true) {
    using namespace AgcDriver::Graphics;
    recorder.Activate();
    const auto* import = HostImportFor(context, htile.Address(), HtileBytes);
    Require(import != nullptr, "the recorder lifetime fixture requires an imported HTILE");
    const auto commands = recorder.Commands();
    RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    context.Function<PFN_vkCmdFillBuffer>("vkCmdFillBuffer")(commands, import->buffer, htile.Address() - import->base, HtileBytes, word);
    RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
    if (Recorder::SharedReachNotes()) {
        const auto begin = htile.Address();
        const auto middle = begin + HtileBytes / 2u;
        recorder.NotePendingReachList(std::make_shared<const Recorder::ReadList>(Recorder::ReadList{{begin, middle}, {middle, begin + HtileBytes}}));
    } else {
        recorder.NotePendingWrite(htile.Address(), HtileBytes);
    }
    if (markWritten) AgcDriver::GuestMemory::MarkWritten(htile.Address(), HtileBytes);
}

void RecreatedRecorderReadsHtile(AgcDriver::VulkanDevice& device, bool clearSurfaces) {
    using namespace AgcDriver::Graphics;
    device.WaitIdle();
    std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
    const auto context = device.graphicsContext();
    auto* previous = Recorder::Active();
    auto& htile = NewBlock();
    const DepthTarget target{NewBlock().Address(), 0, {64, 32}, VK_FORMAT_D32_SFLOAT, 1.0f, 0, htile.Address(), false};
    std::optional<Recorder> recorder;
    recorder.emplace(context);
    const auto* address = &*recorder;
    RecordHtileWords(context, *recorder, htile, 0xf0u);
    const auto note = recorder->NewestWriteNote(htile.Address(), HtileBytes);
    NoteHtileMaskOnGpu(context, {htile.Address(), HtileBytes, 0x3f0u, 0u});
    recorder.reset();
    if (clearSurfaces) ClearDepthSurfaces(context.device);
    recorder.emplace(context);
    Require(&*recorder == address, "the replacement recorder did not reuse the original storage");
    RecordHtileWords(context, *recorder, htile, 0xfu);
    Require(recorder->NewestWriteNote(htile.Address(), HtileBytes) == note, "the replacement recorder did not reuse the original note");
    const auto waits = Recorder::ThreadHookWaits();
    Require(DepthSurfaceView(context, target) != VK_NULL_HANDLE, "the replacement recorder could not bind the depth surface");
    const auto waited = Recorder::ThreadHookWaits() != waits;
    recorder->Sync();
    const auto words = WordsAt(htile, 0);
    const auto preserved = AllWords(words, 0xfu);
    std::printf("HTILE recorder reuse: cleanup=%d note=%llu waited=%d preserved=%d first=0x%08x\n", clearSurfaces, static_cast<unsigned long long>(note), waited, preserved, words[0]);
    recorder.reset();
    ClearDepthSurfaces(context.device);
    if (previous != nullptr) previous->Activate();
    Require(waited && preserved, "a replacement recorder reused a stale mask proof instead of reading back its ordinary HTILE write");
}

void CheckRecordedHtile(const AgcDriver::Graphics::Context& context, AgcDriver::Graphics::Recorder& recorder, GuestBlock& htile, bool expectedWait, std::uint32_t expectedWord, const std::string& label) {
    using namespace AgcDriver::Graphics;
    RecordHtileWords(context, recorder, NewBlock(), 0u);
    const DepthTarget target{NewBlock().Address(), 0, {64, 32}, VK_FORMAT_D32_SFLOAT, 1.0f, 0, htile.Address(), false};
    const auto waits = Recorder::ThreadHookWaits();
    Require(DepthSurfaceView(context, target) != VK_NULL_HANDLE, label + ": could not bind the depth surface");
    const bool waited = Recorder::ThreadHookWaits() != waits;
    recorder.Sync();
    const auto* words = WordsAt(htile, 0);
    const bool correct = AllWords(words, expectedWord);
    std::printf("HTILE %s: waited=%d correct=%d first=0x%08x\n", label.c_str(), waited, correct, words[0]);
    Require(waited == expectedWait && correct, label + ": wrong HTILE readback or metadata bytes");
}

void LiveRecorderMaskIsolation(AgcDriver::VulkanDevice& device) {
    using namespace AgcDriver::Graphics;
    device.WaitIdle();
    std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
    const auto context = device.graphicsContext();
    auto* previous = Recorder::Active();
    {
        auto& htile = NewBlock();
        Recorder first(context);
        Recorder second(context);
        RecordHtileWords(context, first, htile, 0xf0u);
        NoteHtileMaskOnGpu(context, {htile.Address(), HtileBytes, 0x3f0u, 0u});
        RecordHtileWords(context, second, htile, 0xfu);
        Require(first.NewestWriteNote(htile.Address(), HtileBytes) == second.NewestWriteNote(htile.Address(), HtileBytes), "live recorders did not reuse the same note");
        CheckRecordedHtile(context, second, htile, true, 0xfu, "live owner isolation");
        CheckRecordedHtile(context, first, htile, false, 0xfffc000fu, "same owner mask");
    }
    ClearDepthSurfaces(context.device);
    if (previous != nullptr) previous->Activate();
}

void MaskCleanupIsolation(AgcDriver::VulkanDevice& device, AgcDriver::VulkanDevice& otherDevice) {
    using namespace AgcDriver::Graphics;
    device.WaitIdle();
    otherDevice.WaitIdle();
    std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
    const auto context = device.graphicsContext();
    const auto otherContext = otherDevice.graphicsContext();
    Require(context.device != otherContext.device, "the device cleanup fixture requires distinct Vulkan devices");
    auto* previous = Recorder::Active();
    {
        auto& firstHtile = NewBlock();
        auto& secondHtile = NewBlock();
        std::optional<Recorder> first;
        first.emplace(context);
        Recorder second(context);
        RecordHtileWords(context, *first, firstHtile, 0xf0u);
        NoteHtileMaskOnGpu(context, {firstHtile.Address(), HtileBytes, 0x3f0u, 0u});
        RecordHtileWords(context, second, secondHtile, 0xf0u);
        NoteHtileMaskOnGpu(context, {secondHtile.Address(), HtileBytes, 0x3f0u, 0u});
        first.reset();
        CheckRecordedHtile(context, second, secondHtile, false, 0xfffc000fu, "other owner survives recorder cleanup");
    }
    {
        auto& firstHtile = NewBlock();
        auto& secondHtile = NewBlock();
        auto& otherHtile = NewBlock();
        Recorder first(context);
        Recorder second(context);
        Recorder other(otherContext);
        RecordHtileWords(context, first, firstHtile, 0xf0u);
        NoteHtileMaskOnGpu(context, {firstHtile.Address(), HtileBytes, 0x3f0u, 0u});
        RecordHtileWords(context, second, secondHtile, 0xf0u);
        NoteHtileMaskOnGpu(context, {secondHtile.Address(), HtileBytes, 0x3f0u, 0u});
        RecordHtileWords(otherContext, other, otherHtile, 0xf0u);
        NoteHtileMaskOnGpu(otherContext, {otherHtile.Address(), HtileBytes, 0x3f0u, 0u});
        ClearDepthSurfaces(context.device);
        CheckRecordedHtile(otherContext, other, otherHtile, false, 0xfffc000fu, "other device survives cleanup");
        CheckRecordedHtile(context, first, firstHtile, true, 0xfffc000fu, "device cleanup first owner");
        CheckRecordedHtile(context, second, secondHtile, true, 0xfffc000fu, "device cleanup second owner");
    }
    ClearDepthSurfaces(context.device);
    ClearDepthSurfaces(otherContext.device);
    if (previous != nullptr) previous->Activate();
}

struct SettleOutcome {
    bool settled = false;
    bool pendingAfterSettle = false;
    bool waitedUnderMutex = false;
    std::uint32_t first = 0;
    bool uniform = false;
};

AgcDriver::Graphics::DepthTarget SettleTarget(GuestBlock& htile) {
    return {NewBlock().Address(), 0, {64, 32}, VK_FORMAT_D32_SFLOAT, 1.0f, 0, htile.Address(), false};
}

SettleOutcome BindAfterRecordedWord(AgcDriver::VulkanDevice& device, GuestBlock& htile, const AgcDriver::Graphics::DepthTarget& target, std::uint32_t word, bool settle, bool markWritten) {
    using namespace AgcDriver::Graphics;
    const auto context = device.graphicsContext();
    SettleOutcome outcome;
    {
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        RecordHtileWords(context, *Recorder::Active(), htile, word, markWritten);
    }
    if (settle) {
        outcome.settled = SettleClearedHtileUnlocked(context, target);
        Require(!AgcDriver::GuestMemory::GpuMutex().HeldByThisThread(), "the HTILE settle returned holding the GPU mutex");
    }
    std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
    outcome.pendingAfterSettle = Recorder::Active()->PendingWriteOverlaps(htile.Address(), HtileBytes);
    const auto waits = Recorder::ThreadHookWaits();
    Require(DepthSurfaceView(context, target) != VK_NULL_HANDLE, "the depth surface did not bind after the recorded HTILE write");
    outcome.waitedUnderMutex = Recorder::ThreadHookWaits() != waits;
    Recorder::Active()->Sync();
    const auto* words = WordsAt(htile, 0);
    outcome.first = words[0];
    outcome.uniform = AllWords(words, words[0]);
    return outcome;
}

void SettledBindMatchesLockedBind(AgcDriver::VulkanDevice& device) {
    for (const std::uint32_t word : {0xf0u, 0x5u}) {
        for (const bool markWritten : {true, false}) {
            auto& lockedHtile = NewBlock();
            auto& settledHtile = NewBlock();
            const auto lockedTarget = SettleTarget(lockedHtile);
            const auto settledTarget = SettleTarget(settledHtile);
            std::fill_n(WordsAt(lockedHtile, 0), HtileFillBytes / 4u, 0x5u);
            std::fill_n(WordsAt(settledHtile, 0), HtileFillBytes / 4u, 0x5u);
            AgcDriver::GuestMemory::MarkWritten(lockedHtile.Address(), HtileBytes);
            AgcDriver::GuestMemory::MarkWritten(settledHtile.Address(), HtileBytes);
            {
                std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
                Require(AgcDriver::Graphics::DepthSurfaceView(device.graphicsContext(), lockedTarget) != VK_NULL_HANDLE && AgcDriver::Graphics::DepthSurfaceView(device.graphicsContext(), settledTarget) != VK_NULL_HANDLE, "the depth surfaces did not bind before the recorded HTILE writes");
            }
            const auto before = AgcDriver::Graphics::HtileSettleCounts();
            const auto locked = BindAfterRecordedWord(device, lockedHtile, lockedTarget, word, false, markWritten);
            const auto settled = BindAfterRecordedWord(device, settledHtile, settledTarget, word, true, markWritten);
            const auto after = AgcDriver::Graphics::HtileSettleCounts();
            std::printf("HTILE settle word=0x%x marked=%d: locked first=0x%08x; settled=%d pending=%d waited=%d first=0x%08x\n", word, markWritten, locked.first, settled.settled, settled.pendingAfterSettle, settled.waitedUnderMutex, settled.first);
            Require(settled.settled, "the HTILE read behind an ordinary recorded write was not settled before the GPU mutex");
            Require(!settled.pendingAfterSettle, "the settle returned with the recorded HTILE write still pending");
            Require(!settled.waitedUnderMutex, "the bind after the settle still waited for the GPU under the GPU mutex");
            Require(after.settled == before.settled + 1u && after.taken == before.taken + 1u, "the store-back did not take the settle made for its HTILE");
            Require(locked.uniform && settled.uniform && locked.first == settled.first, "the bind after the settle stored back other HTILE words than the bind that waited under the GPU mutex");
            Require(locked.first == (word == 0xf0u ? 0xfffc000fu : word), "the bind that waited under the GPU mutex did not store back the expected HTILE words");
        }
    }
}

void SettleLeavesFillsToTheGpu(AgcDriver::VulkanDevice& device) {
    auto& htile = NewBlock();
    const auto target = SettleTarget(htile);
    {
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        const std::array<std::uint32_t, 4> pattern{0u, 0u, 0u, 0u};
        Require(device.FillBuffer(htile.Address(), HtileFillBytes, pattern), "the fill of 0 over the HTILE was not recorded on the GPU");
    }
    Require(!AgcDriver::Graphics::SettleClearedHtileUnlocked(device.graphicsContext(), target), "the settle waited for a fill the bind stores on the GPU without a wait");
    std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
    Require(AgcDriver::Graphics::Recorder::Active()->PendingWriteOverlaps(htile.Address(), HtileBytes), "the refused settle landed the recorded fill");
    const auto waits = AgcDriver::Graphics::Recorder::ThreadHookWaits();
    Require(AgcDriver::Graphics::DepthSurfaceView(device.graphicsContext(), target) != VK_NULL_HANDLE, "the depth surface did not bind over the recorded fill");
    Require(AgcDriver::Graphics::Recorder::ThreadHookWaits() == waits, "the bind over the recorded fill waited for the GPU");
    AgcDriver::Graphics::Recorder::Active()->Sync();
    Require(AllWords(WordsAt(htile, 0), 0xfffc000fu), "the bind over the recorded fill did not store it back as expanded");
}

void SettleRefusedUnderMutex(AgcDriver::VulkanDevice& device) {
    auto& htile = NewBlock();
    const auto target = SettleTarget(htile);
    std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
    RecordHtileWords(device.graphicsContext(), *AgcDriver::Graphics::Recorder::Active(), htile, 0xf0u);
    Require(!AgcDriver::Graphics::SettleClearedHtileUnlocked(device.graphicsContext(), target), "a settle under the GPU mutex released the caller's hold");
    Require(AgcDriver::Graphics::Recorder::Active()->PendingWriteOverlaps(htile.Address(), HtileBytes), "a refused settle landed the recorded HTILE write");
    AgcDriver::Graphics::Recorder::Active()->Sync();
}

void WriteAfterSettleIsObserved(AgcDriver::VulkanDevice& device) {
    using namespace AgcDriver::Graphics;
    const auto context = device.graphicsContext();
    auto& htile = NewBlock();
    auto& other = NewBlock();
    const auto target = SettleTarget(htile);
    const auto otherTarget = SettleTarget(other);
    {
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        RecordHtileWords(context, *Recorder::Active(), htile, 0xf0u);
    }
    Require(SettleClearedHtileUnlocked(context, target), "the HTILE read behind an ordinary recorded write was not settled");
    std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
    const auto before = HtileSettleCounts();
    Require(DepthSurfaceView(context, otherTarget) != VK_NULL_HANDLE, "another depth surface did not bind");
    Require(HtileSettleCounts().taken == before.taken, "the bind of another depth surface took the settle of this HTILE");
    RecordHtileWords(context, *Recorder::Active(), htile, 0x5u);
    const auto waits = Recorder::ThreadHookWaits();
    Require(DepthSurfaceView(context, target) != VK_NULL_HANDLE, "the depth surface did not bind after the later HTILE write");
    const bool waited = Recorder::ThreadHookWaits() != waits;
    Recorder::Active()->Sync();
    std::printf("HTILE write after the settle: waited=%d first=0x%08x\n", waited, WordsAt(htile, 0)[0]);
    Require(HtileSettleCounts().taken == before.taken + 1u, "the bind did not take the settle of its HTILE");
    Require(AllWords(WordsAt(htile, 0), 0x5u), "the bind stored back the settled HTILE over a write recorded after the settle");
}

void HeldSettleMatchesUnlockedSettle(AgcDriver::VulkanDevice& device) {
    using namespace AgcDriver::Graphics;
    const auto context = device.graphicsContext();
    for (const std::uint32_t word : {0xf0u, 0x5u}) {
        auto& unlockedHtile = NewBlock();
        auto& heldHtile = NewBlock();
        const auto unlockedTarget = SettleTarget(unlockedHtile);
        const auto heldTarget = SettleTarget(heldHtile);
        std::fill_n(WordsAt(unlockedHtile, 0), HtileFillBytes / 4u, 0x5u);
        std::fill_n(WordsAt(heldHtile, 0), HtileFillBytes / 4u, 0x5u);
        AgcDriver::GuestMemory::MarkWritten(unlockedHtile.Address(), HtileBytes);
        AgcDriver::GuestMemory::MarkWritten(heldHtile.Address(), HtileBytes);
        {
            std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
            Require(DepthSurfaceView(context, unlockedTarget) != VK_NULL_HANDLE && DepthSurfaceView(context, heldTarget) != VK_NULL_HANDLE, "the depth surfaces did not bind before the recorded HTILE writes");
        }
        const auto unlocked = BindAfterRecordedWord(device, unlockedHtile, unlockedTarget, word, true, true);
        {
            std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
            RecordHtileWords(context, *Recorder::Active(), heldHtile, word, true);
        }
        const auto before = HtileSettleCounts();
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        const bool settled = SettleClearedHtileHeld(context, heldTarget);
        Require(AgcDriver::GuestMemory::GpuMutex().DepthOnThisThread() == 1u, "the held HTILE settle returned without the caller's hold");
        const bool pending = Recorder::Active()->PendingWriteOverlaps(heldHtile.Address(), HtileBytes);
        const auto waits = Recorder::ThreadHookWaits();
        Require(DepthSurfaceView(context, heldTarget) != VK_NULL_HANDLE, "the depth surface did not bind after the held settle");
        const bool waited = Recorder::ThreadHookWaits() != waits;
        Recorder::Active()->Sync();
        const auto after = HtileSettleCounts();
        std::printf("HTILE held settle word=0x%x: unlocked first=0x%08x; held settled=%d pending=%d waited=%d first=0x%08x\n", word, unlocked.first, settled, pending, waited, WordsAt(heldHtile, 0)[0]);
        Require(settled, "the HTILE read behind an ordinary recorded write was not settled inside the caller's hold");
        Require(!pending, "the held settle returned with the recorded HTILE write still pending");
        Require(!waited, "the bind after the held settle still waited for the GPU under the GPU mutex");
        Require(after.settled == before.settled + 1u && after.taken == before.taken + 1u, "the store-back did not take the held settle made for its HTILE");
        Require(unlocked.uniform && AllWords(WordsAt(heldHtile, 0), unlocked.first), "the bind after the held settle stored back other HTILE words than the bind after the unlocked settle");
    }
}

void HeldSettleRefusedWhenNested(AgcDriver::VulkanDevice& device) {
    using namespace AgcDriver::Graphics;
    auto& htile = NewBlock();
    const auto target = SettleTarget(htile);
    std::lock_guard outer(AgcDriver::GuestMemory::GpuMutex());
    RecordHtileWords(device.graphicsContext(), *Recorder::Active(), htile, 0xf0u);
    {
        std::lock_guard inner(AgcDriver::GuestMemory::GpuMutex());
        Require(!SettleClearedHtileHeld(device.graphicsContext(), target), "a held settle inside a nested hold released the outer hold");
        Require(AgcDriver::GuestMemory::GpuMutex().DepthOnThisThread() == 2u, "a refused held settle changed the hold depth");
    }
    Require(Recorder::Active()->PendingWriteOverlaps(htile.Address(), HtileBytes), "a refused held settle landed the recorded HTILE write");
    Recorder::Active()->Sync();
}

void HeldSettleRefusedWithoutHold(AgcDriver::VulkanDevice& device) {
    using namespace AgcDriver::Graphics;
    auto& htile = NewBlock();
    const auto target = SettleTarget(htile);
    {
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        RecordHtileWords(device.graphicsContext(), *Recorder::Active(), htile, 0xf0u);
    }
    Require(!SettleClearedHtileHeld(device.graphicsContext(), target), "a held settle ran without the caller holding the GPU mutex");
    std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
    Require(Recorder::Active()->PendingWriteOverlaps(htile.Address(), HtileBytes), "a held settle without a hold landed the recorded HTILE write");
    Recorder::Active()->Sync();
}

constexpr std::uint32_t AddressStored = 0x22222222u;
alignas(256) constexpr std::array<std::uint32_t, 7> AddressStoreCode{0x7e000208u, 0x7e020209u, 0x7e0402ffu, AddressStored, 0xdc708100u, 0x007d0200u, 0xbf810000u};

ShaderRecompiler::RecompileResult CompileAddressStore(AgcDriver::VulkanDevice& device, std::uint64_t base) {
    std::vector<std::uint32_t> userData(10, 0u);
    userData[8] = Low(base);
    userData[9] = High(base);
    const std::array<ShaderRecompiler::MemoryRegion, 1> memory{{{reinterpret_cast<std::uintptr_t>(AddressStoreCode.data()), std::as_bytes(std::span(AddressStoreCode))}}};
    const ShaderRecompiler::ShaderComputeStageInfo compute{{64u, 1u, 1u}, 0u, {false, false, false}, false, 1u};
    ShaderRecompiler::RecompileRequest request{
        {ShaderRecompiler::ShaderStage::Compute, reinterpret_cast<std::uintptr_t>(AddressStoreCode.data()), AddressStoreCode, 0, {}},
        {64u, 0, userData, compute, std::nullopt, std::nullopt, memory},
        device.Target(),
        {0, 0, 0, 128}
    };
    request.useCache = false;
    return ShaderRecompiler::Recompile(request);
}

void AddressStoreBehindHtile(AgcDriver::VulkanDevice& device) {
    using namespace AgcDriver::Graphics;
    const bool fenced = HtileStoreFenceEnabled();
    const auto context = device.graphicsContext();
    auto& htile = NewBlock();
    auto& stored = NewBlock();
    const auto target = SettleTarget(htile);
    std::fill_n(WordsAt(htile, 0), HtileFillBytes / 4u, 0x5u);
    AgcDriver::GuestMemory::MarkWritten(htile.Address(), HtileBytes);
    {
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        Require(DepthSurfaceView(context, target) != VK_NULL_HANDLE, "the depth surface did not bind before the address-based store");
        Recorder::Active()->Sync();
    }
    const auto storer = CompileAddressStore(device, stored.Address());
    device.Dispatch(storer, 1u, 1u, 1u, {}, reinterpret_cast<std::uintptr_t>(AddressStoreCode.data()));
    bool ownReach = false;
    bool htilePending = false;
    {
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        ownReach = Recorder::Active()->PendingReachOverlaps(stored.Address(), 4096u);
        htilePending = Recorder::Active()->PendingWriteOverlaps(htile.Address(), HtileBytes);
    }
    Require(ownReach, "the address-based store noted no reach over the block it stores to");
    const auto before = HtileSettleCounts();
    const bool settled = SettleClearedHtileUnlocked(context, target);
    std::printf("HTILE behind an address-based store (fence %s): pending=%d settled=%d\n", fenced ? "on" : "off", htilePending, settled);
    if (fenced) {
        Require(!htilePending, "the reach note of an address-based store covers the fenced HTILE of a live depth surface");
        Require(!settled && HtileSettleCounts().settled == before.settled, "a draw reading a fenced HTILE waited behind an address-based store's reach note");
    } else {
        Require(htilePending && settled, "the HTILE read behind an address-based store's reach note was not settled");
    }
    std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
    Require(DepthSurfaceView(context, target) != VK_NULL_HANDLE, "the depth surface did not bind after the address-based store");
    Recorder::Active()->Sync();
    Require(WordsAt(stored, 0x100u)[0] == AddressStored, "the address-based store next to the HTILE did not reach guest memory");
    Require(AllWords(WordsAt(htile, 0), 0x5u), "the HTILE changed behind an address-based store that never touched it");
}

struct UnorderedOutcome {
    bool settled = false;
    bool waitedUnderMutex = false;
    AgcDriver::Graphics::HtileSettleStatistics before;
    AgcDriver::Graphics::HtileSettleStatistics after;
    bool uniform = false;
    std::uint32_t first = 0;
};

UnorderedOutcome BindBehindQueueWrite(AgcDriver::VulkanDevice& device, std::uint32_t before, std::uint32_t written, std::uint32_t writer, bool orderedAfterWrite = false, std::optional<std::uint32_t> lateWriter = std::nullopt) {
    using namespace AgcDriver::Graphics;
    constexpr std::uint32_t Reader = 0x20u;
    const auto context = device.graphicsContext();
    auto& htile = NewBlock();
    const auto target = SettleTarget(htile);
    std::fill_n(WordsAt(htile, 0), HtileFillBytes / 4u, 0x5u);
    AgcDriver::GuestMemory::MarkWritten(htile.Address(), HtileBytes);
    {
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        Require(DepthSurfaceView(context, target) != VK_NULL_HANDLE, "the depth surface did not bind before the queue's HTILE write");
    }
    std::fill_n(WordsAt(htile, 0), HtileFillBytes / 4u, before);
    AgcDriver::GuestMemory::MarkWritten(htile.Address(), HtileBytes);
    UnorderedOutcome outcome;
    const Recorder::ReadOrderScope order({Reader, Recorder::NotedWrites()});
    {
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        const Recorder::WriterScope scope(writer);
        RecordHtileWords(context, *Recorder::Active(), htile, written);
    }
    if (orderedAfterWrite) Recorder::SetReadOrder({Reader, Recorder::NotedWrites()});
    outcome.before = HtileSettleCounts();
    outcome.settled = SettleClearedHtileUnlocked(context, target);
    std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
    if (lateWriter) {
        const Recorder::WriterScope scope(*lateWriter);
        RecordHtileWords(context, *Recorder::Active(), htile, 0xf0u);
    }
    const auto waits = Recorder::ThreadHookWaits();
    Require(DepthSurfaceView(context, target) != VK_NULL_HANDLE, "the depth surface did not bind after the queue's HTILE write");
    outcome.waitedUnderMutex = Recorder::ThreadHookWaits() != waits;
    outcome.after = HtileSettleCounts();
    Recorder::Active()->Sync();
    const auto* words = WordsAt(htile, 0);
    outcome.first = words[0];
    outcome.uniform = AllWords(words, words[0]);
    return outcome;
}

void UnorderedWritesSkipTheSettle(AgcDriver::VulkanDevice& device) {
    using AgcDriver::Graphics::Recorder;
    constexpr std::uint32_t Reader = 0x20u;
    constexpr std::uint32_t Writer = 0x28u;
    Recorder::SetOrderedReadModeForTest(Recorder::OrderedReads::On);
    const auto other = BindBehindQueueWrite(device, 0x5u, 0x5u, Writer);
    std::printf("HTILE behind another queue's unordered write: settled=%d waited=%d first=0x%08x\n", other.settled, other.waitedUnderMutex, other.first);
    Require(!other.settled && other.after.settled == other.before.settled, "the settle waited for another queue's unordered HTILE write");
    Require(other.after.unordered == other.before.unordered + 1u && other.after.unorderedTaken == other.before.unorderedTaken + 1u, "the store-back did not read the HTILE behind another queue's unordered write without a wait");
    Require(!other.waitedUnderMutex, "the bind waited for another queue's unordered HTILE write under the GPU mutex");
    Require(other.uniform && other.first == 0x5u, "the HTILE behind another queue's unordered write changed");

    const auto cleared = BindBehindQueueWrite(device, 0xf0u, 0xf0u, Writer);
    std::printf("cleared HTILE behind another queue's unordered write: settled=%d waited=%d first=0x%08x\n", cleared.settled, cleared.waitedUnderMutex, cleared.first);
    Require(!cleared.settled && cleared.after.unorderedTaken == cleared.before.unorderedTaken + 1u, "the store-back of a cleared HTILE did not take the unordered settle");
    Require(cleared.uniform && cleared.first == 0xfffc000fu, "the cleared HTILE behind another queue's unordered write was not stored back as expanded");

    const auto own = BindBehindQueueWrite(device, 0x5u, 0xf0u, Reader);
    std::printf("HTILE behind the queue's own write: settled=%d waited=%d first=0x%08x\n", own.settled, own.waitedUnderMutex, own.first);
    Require(own.settled && own.after.unordered == own.before.unordered, "the settle skipped the queue's own HTILE write");
    Require(own.uniform && own.first == 0xfffc000fu, "the HTILE cleared by the queue's own write was not stored back as expanded");

    const auto unknown = BindBehindQueueWrite(device, 0x5u, 0xf0u, Recorder::UnknownWriter);
    std::printf("HTILE behind a write without a queue: settled=%d waited=%d first=0x%08x\n", unknown.settled, unknown.waitedUnderMutex, unknown.first);
    Require(unknown.settled && unknown.after.unordered == unknown.before.unordered, "the settle skipped an HTILE write without a known queue");
    Require(unknown.uniform && unknown.first == 0xfffc000fu, "the HTILE cleared by a write without a queue was not stored back as expanded");

    Recorder::SetOrderedReadModeForTest(Recorder::OrderedReads::Off);
    const auto off = BindBehindQueueWrite(device, 0x5u, 0xf0u, Writer);
    std::printf("HTILE behind another queue's write with ordered reads off: settled=%d waited=%d first=0x%08x\n", off.settled, off.waitedUnderMutex, off.first);
    Require(off.settled && off.after.unordered == off.before.unordered, "the settle skipped another queue's HTILE write with ordered reads off");
    Require(off.uniform && off.first == 0xfffc000fu, "the HTILE cleared by another queue's write was not stored back as expanded with ordered reads off");
    Recorder::SetOrderedReadModeForTest(std::nullopt);
}

void HtileSkipCases(AgcDriver::VulkanDevice& device) {
    using namespace AgcDriver::Graphics;
    constexpr std::uint32_t Reader = 0x20u;
    constexpr std::uint32_t Writer = 0x28u;
    Require(HtileUnorderedSkipMode() == HtileUnorderedSkip::On, "the HTILE skip cases require APS5_HTILE_UNORDERED_SKIP on");
    Require(Recorder::OrderedReadMode() == Recorder::OrderedReads::Off, "the HTILE skip cases require ordered reads off");
    const auto entries = Recorder::OrderedWriteEntriesForTest();

    const auto other = BindBehindQueueWrite(device, 0x5u, 0x5u, Writer);
    std::printf("skip: HTILE behind another queue's unordered write: settled=%d waited=%d first=0x%08x\n", other.settled, other.waitedUnderMutex, other.first);
    Require(!other.settled && other.after.settled == other.before.settled, "the skip waited for another queue's unordered HTILE write");
    Require(other.after.skipped == other.before.skipped + 1u && other.after.skipTaken == other.before.skipTaken + 1u, "the store-back did not read the HTILE behind another queue's unordered write without a wait");
    Require(!other.waitedUnderMutex, "the bind waited for another queue's unordered HTILE write under the GPU mutex");
    Require(other.uniform && other.first == 0x5u, "the HTILE behind another queue's unordered write changed");
    Require(other.after.unordered == other.before.unordered, "the skip counted on the APS5_ORDERED_READS rule");

    const auto cleared = BindBehindQueueWrite(device, 0xf0u, 0xf0u, Writer);
    std::printf("skip: cleared HTILE behind another queue's unordered write: settled=%d waited=%d first=0x%08x\n", cleared.settled, cleared.waitedUnderMutex, cleared.first);
    Require(!cleared.settled && cleared.after.skipTaken == cleared.before.skipTaken + 1u, "the store-back of a cleared HTILE did not take the skipped settle");
    Require(cleared.waitedUnderMutex, "the store-back of a cleared HTILE did not read it again after the wait");
    Require(cleared.uniform && cleared.first == 0xfffc000fu, "the cleared HTILE behind another queue's unordered write was not stored back as expanded");

    const auto own = BindBehindQueueWrite(device, 0x5u, 0xf0u, Reader);
    std::printf("skip: HTILE behind the queue's own write: settled=%d waited=%d first=0x%08x\n", own.settled, own.waitedUnderMutex, own.first);
    Require(own.settled && own.after.skipped == own.before.skipped, "the skip did not wait for the queue's own HTILE write");
    Require(own.uniform && own.first == 0xfffc000fu, "the HTILE cleared by the queue's own write was not stored back as expanded");

    const auto unknown = BindBehindQueueWrite(device, 0x5u, 0xf0u, Recorder::UnknownWriter);
    std::printf("skip: HTILE behind a write without a queue: settled=%d waited=%d first=0x%08x\n", unknown.settled, unknown.waitedUnderMutex, unknown.first);
    Require(unknown.settled && unknown.after.skipped == unknown.before.skipped, "the skip did not wait for an HTILE write without a known queue");
    Require(unknown.uniform && unknown.first == 0xfffc000fu, "the HTILE cleared by a write without a queue was not stored back as expanded");

    const auto ordered = BindBehindQueueWrite(device, 0x5u, 0xf0u, Writer, true);
    std::printf("skip: HTILE behind another queue's write ordered by a label: settled=%d waited=%d first=0x%08x\n", ordered.settled, ordered.waitedUnderMutex, ordered.first);
    Require(ordered.settled && ordered.after.skipped == ordered.before.skipped, "the skip did not wait for another queue's HTILE write ordered before the draw");
    Require(ordered.uniform && ordered.first == 0xfffc000fu, "the HTILE cleared by another queue's ordered write was not stored back as expanded");

    const auto late = BindBehindQueueWrite(device, 0x5u, 0x5u, Writer, false, Reader);
    std::printf("skip: HTILE behind the queue's own write recorded after the settle: settled=%d waited=%d first=0x%08x\n", late.settled, late.waitedUnderMutex, late.first);
    Require(late.after.skipped == late.before.skipped + 1u && late.after.skipRefused == late.before.skipRefused + 1u, "the store-back kept a skip over the queue's own HTILE write recorded after it");
    Require(late.waitedUnderMutex && late.uniform && late.first == 0xfffc000fu, "the HTILE cleared by the queue's own write after the skip was not stored back as expanded");

    const auto lateOther = BindBehindQueueWrite(device, 0x5u, 0x5u, Writer, false, 0x30u);
    Require(lateOther.after.skipTaken == lateOther.before.skipTaken + 1u && !lateOther.waitedUnderMutex && lateOther.first == 0xf0u, "the store-back waited for a third queue's unordered HTILE write recorded after the skip");

    Require(Recorder::OrderedWriteEntriesForTest() == entries && entries == 0u, "the HTILE skip created ordered-read index entries");
}

void HtileSkipSwitchModes(AgcDriver::VulkanDevice& device) {
    using namespace AgcDriver::Graphics;
    constexpr std::uint32_t Writer = 0x28u;
    Recorder::SetOrderedReadModeForTest(Recorder::OrderedReads::Off);
    SetHtileUnorderedSkipForTest(HtileUnorderedSkip::On);
    HtileSkipCases(device);

    SetHtileUnorderedSkipForTest(HtileUnorderedSkip::Verify);
    const auto verified = BindBehindQueueWrite(device, 0x5u, 0xf0u, Writer);
    std::printf("skip verify: HTILE behind another queue's unordered write: settled=%d waited=%d first=0x%08x\n", verified.settled, verified.waitedUnderMutex, verified.first);
    Require(verified.settled && verified.after.skipVerified == verified.before.skipVerified + 1u && verified.after.skipped == verified.before.skipped, "the skip in verify mode did not keep the wait and count it");
    Require(verified.uniform && verified.first == 0xfffc000fu, "the HTILE cleared by another queue's write was not stored back as expanded in verify mode");

    SetHtileUnorderedSkipForTest(HtileUnorderedSkip::Off);
    const auto off = BindBehindQueueWrite(device, 0x5u, 0xf0u, Writer);
    std::printf("skip off: HTILE behind another queue's unordered write: settled=%d waited=%d first=0x%08x\n", off.settled, off.waitedUnderMutex, off.first);
    Require(off.settled && off.after.skipped == off.before.skipped && off.after.skipVerified == off.before.skipVerified, "the switched-off skip did not wait as before");
    Require(off.uniform && off.first == 0xfffc000fu, "the HTILE cleared by another queue's write was not stored back as expanded with the skip off");
    Require(Recorder::OrderedWriteEntriesForTest() == 0u, "the HTILE skip modes created ordered-read index entries");
    SetHtileUnorderedSkipForTest(std::nullopt);
    Recorder::SetOrderedReadModeForTest(std::nullopt);
}

void SettleSwitchOff(AgcDriver::VulkanDevice& device) {
    auto& htile = NewBlock();
    const auto target = SettleTarget(htile);
    {
        std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
        RecordHtileWords(device.graphicsContext(), *AgcDriver::Graphics::Recorder::Active(), htile, 0xf0u);
    }
    Require(!AgcDriver::Graphics::SettleClearedHtileUnlocked(device.graphicsContext(), target), "APS5_LOCKED_HTILE_SETTLE=1 did not keep the HTILE wait under the GPU mutex");
    std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
    Require(AgcDriver::Graphics::Recorder::Active()->PendingWriteOverlaps(htile.Address(), HtileBytes), "the switched-off settle landed the recorded HTILE write");
    Require(AgcDriver::Graphics::DepthSurfaceView(device.graphicsContext(), target) != VK_NULL_HANDLE, "the depth surface did not bind with the settle off");
    AgcDriver::Graphics::Recorder::Active()->Sync();
    Require(AllWords(WordsAt(htile, 0), 0xfffc000fu), "the bind with the settle off did not store back the cleared HTILE as expanded");
}

void DepthOnlyFillKeepsStencil(AgcDriver::VulkanDevice& device, const Shaders& shaders) {
    const auto& htile = NewBlock();
    const Surface surface{NewBlock().Address(), NewBlock().Address(), htile.Address(), true, VK_FORMAT_D32_SFLOAT_S8_UINT};
    const VkStencilOpState writeFive{VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 0xffu, 0xffu, 5u};
    const VkStencilOpState equalFive{VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_EQUAL, 0xffu, 0u, 5u};
    const VkStencilOpState equalZero{VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_EQUAL, 0xffu, 0u, 0u};
    Require(Draw(device, shaders, surface, {.depthWrite = true, .stencilTest = true, .stencil = writeFive}) == Covered, "the stencil write over a new depth-stencil surface did not cover the target");
    DmaFill(htile, HtileFillBytes, 0x3f0u);
    Require(Draw(device, shaders, surface, {.depthTest = false, .stencilTest = true, .stencil = equalFive}) == Covered, "a depth-only fill (SMem 3) cleared the stencil");
    Require(Draw(device, shaders, surface, {}) == Covered, "a depth-only fill did not clear the depth to DB_DEPTH_CLEAR (1.0)");
    DmaFill(htile, HtileFillBytes, 0xf0u);
    Require(Draw(device, shaders, surface, {.depthTest = false, .stencilTest = true, .stencil = equalZero}) == Covered, "a depth and stencil fast clear (SMem 0) did not clear the stencil to 0");
}

alignas(256) constexpr std::array<std::uint32_t, 40> ClearedReplaceCode{
    0xbfa00002u, 0xd7460008u, 0x04010a05u, 0xe0382000u, 0x80000008u, 0xbf8c3f70u, 0x3608048fu, 0x360a068fu,
    0x360c028fu, 0x360e008fu, 0x7d8408f9u, 0x06868680u, 0x7d840af9u, 0x06868880u, 0x7d840cf9u, 0x06868a80u,
    0x7d840e80u, 0xd5010006u, 0x00180902u, 0xd5010007u, 0x00200903u, 0xd5010005u, 0x00280901u, 0x020808f9u,
    0x86060600u, 0x7d8a04f9u, 0x06068406u, 0x7d8a0707u, 0x7d8a02f9u, 0x06068605u, 0x7d8a00f9u, 0x06068804u,
    0x88ea6a04u, 0x88ea6a06u, 0x88ea6a08u, 0xbefe046au, 0xbf880002u, 0xe0782000u, 0x80000408u, 0xbf810000u};

constexpr std::uint32_t ReplaceRecords = HtileFillBytes / 16u;
constexpr std::uint32_t ReplaceGroups = ReplaceRecords / 32u;
const ShaderRecompiler::ShaderComputeStageInfo ReplaceCompute{{32u, 1u, 1u}, 0u, {true, false, false}, false, 1u};

std::uint32_t Replaced(std::uint32_t word, std::uint32_t value) { return (word & 15u) == 0u ? value : word; }

std::vector<std::uint32_t> ReplaceUserData(std::uint64_t address, std::uint32_t records, std::uint32_t value) {
    return {Low(address), (High(address) & 0xffffu) | (16u << 16u), records, 0x01016facu, value};
}

void ClearedReplaceMatches() {
    using AgcDriver::Graphics::MatchHtileClearedReplace;
    constexpr std::uint64_t address = 0x123450000ull;
    const auto userData = ReplaceUserData(address, ReplaceRecords, 0xfffc000fu);
    const std::array<std::uint32_t, 5> packet{0u, ReplaceGroups, 1u, 1u, 1u};
    const auto match = MatchHtileClearedReplace(ClearedReplaceCode, userData, ReplaceCompute, packet, 0u);
    Require(match && match->address == address && match->bytes == HtileFillBytes && match->value == 0xfffc000fu && match->kind == AgcDriver::Graphics::HtileMaskKind::ClearedReplace, "the cleared-tile replace kernel was not recognized");
    const std::array<std::uint32_t, 5> half{0u, ReplaceGroups / 2u, 1u, 1u, 1u};
    const auto halfMatch = MatchHtileClearedReplace(ClearedReplaceCode, userData, ReplaceCompute, half, 0u);
    Require(halfMatch && halfMatch->bytes == HtileFillBytes / 2u, "the cleared-tile replace kernel over half the groups did not cover only the records its threads reach");
    for (std::size_t word = 0; word < ClearedReplaceCode.size(); ++word) {
        auto altered = ClearedReplaceCode;
        altered[word] ^= 1u << (word % 32u);
        Require(!MatchHtileClearedReplace(altered, userData, ReplaceCompute, packet, 0u), "a cleared-tile replace kernel with one bit changed matched");
    }
    auto strided = userData;
    strided[1] = (strided[1] & 0xffffu) | (8u << 16u);
    Require(!MatchHtileClearedReplace(ClearedReplaceCode, strided, ReplaceCompute, packet, 0u), "an 8-byte record stride was recognized as the cleared-tile replace");
    auto tid = userData;
    tid[3] |= 1u << 23u;
    Require(!MatchHtileClearedReplace(ClearedReplaceCode, tid, ReplaceCompute, packet, 0u), "an add-thread-id buffer was recognized as the cleared-tile replace");
    Require(!MatchHtileClearedReplace(ClearedReplaceCode, userData, ReplaceCompute, packet, 0x1000u), "an indirect dispatch was recognized as the cleared-tile replace");
}

void SubmitClearedReplace(const GuestBlock& code, const GuestBlock& htile, std::uint32_t groups, std::uint32_t value) {
    const auto kernel = code.Address();
    const auto base = htile.Address();
    Submit({
        Pm4Packet(0x76, {0x20c, Low(kernel >> 8u)}),
        Pm4Packet(0x76, {0x20d, High(kernel >> 8u) & 0xffu}),
        Pm4Packet(0x76, {0x207, 32}),
        Pm4Packet(0x76, {0x208, 1}),
        Pm4Packet(0x76, {0x209, 1}),
        Pm4Packet(0x76, {0x213, (5u << 1u) | 0x80u}),
        Pm4Packet(0x76, {0x240, Low(base)}),
        Pm4Packet(0x76, {0x241, (High(base) & 0xffffu) | (16u << 16u)}),
        Pm4Packet(0x76, {0x242, ReplaceRecords}),
        Pm4Packet(0x76, {0x243, 0x01016facu}),
        Pm4Packet(0x76, {0x244, value}),
        Pm4Packet(0x15, {groups, 1, 1, 0x41}),
    });
}

void ClearedReplaceKernelRuns(AgcDriver::VulkanDevice& device, const Shaders& shaders) {
    auto& code = NewBlock();
    std::memcpy(code.Data(), ClearedReplaceCode.data(), sizeof(ClearedReplaceCode));
    {
        auto& buffer = NewBlock();
        constexpr std::uint32_t value = 0x12345678u;
        std::vector<std::uint32_t> original(HtileFillBytes / 4u);
        for (std::uint32_t index = 0; index < original.size(); ++index) {
            const auto kind = index % 5u;
            original[index] = kind == 0u ? 0xfffffff0u : kind == 1u ? 0x0000000fu | (index << 12u) : kind == 2u ? index << 4u : kind == 3u ? 0u : 0xabc00005u;
        }
        std::memcpy(buffer.Data(), original.data(), HtileFillBytes);
        AgcDriver::GuestMemory::MarkWritten(buffer.Address(), HtileFillBytes);
        SubmitClearedReplace(code, buffer, ReplaceGroups / 2u, value);
        const auto* words = WordsAt(buffer, 0);
        for (std::uint32_t index = 0; index < original.size(); ++index) {
            const auto expected = index < original.size() / 2u ? Replaced(original[index], value) : original[index];
            Require(words[index] == expected, "the cleared-tile replace kernel did not replace exactly the words with ZMask 0 in the records its threads reach, at word " + std::to_string(index));
        }
    }
    for (const bool clears : {false, true}) {
        auto& htile = NewBlock();
        const Surface surface{NewBlock().Address(), 0, htile.Address(), false, VK_FORMAT_D32_SFLOAT};
        Require(Draw(device, shaders, surface, {.depthWrite = true}) == Covered, "a new depth surface was not cleared to DB_DEPTH_CLEAR (1.0)");
        Require(Draw(device, shaders, surface, {}) == 0u, "a draw at depth 0.5 passed LESS against the 0.5 written before it");
        std::fill_n(WordsAt(htile, 0), HtileFillBytes / 4u, 0u);
        AgcDriver::GuestMemory::MarkWritten(htile.Address(), HtileFillBytes);
        SubmitClearedReplace(code, htile, ReplaceGroups, clears ? 0xfffc0000u : 0xfffc000fu);
        if (clears) Require(Draw(device, shaders, surface, {.depthWrite = true}) == Covered, "cleared tiles replaced by a word with ZMask 0 did not clear the depth");
        else Require(Draw(device, shaders, surface, {}) == 0u, "cleared tiles replaced by an expanded word cleared the depth");
    }
}

struct ReplaceCase {
    const char* label;
    bool stencil;
    std::uint32_t before;
    std::uint32_t value;
    bool olderFill;
    bool marked;
    bool proved;
};

void ClearedReplaceSettles(AgcDriver::VulkanDevice& device, const Shaders& shaders) {
    using namespace AgcDriver::Graphics;
    const auto context = device.graphicsContext();
    const std::array<ReplaceCase, 6> cases{{
        {"depth, expanded value", false, 0u, 0xfffc000fu, false, true, true},
        {"depth, expanded value behind an older fill", false, 0u, 0xfffc000fu, true, true, true},
        {"depth, clearing value", false, 0u, 0xfffc0000u, false, true, false},
        {"depth and stencil, expanded value", true, 0xf0u, 0xfffff3ffu, false, true, true},
        {"depth and stencil behind an older fill", true, 0xf0u, 0xfffff3ffu, true, true, false},
        {"depth, kernel write not noted after the mark", false, 0u, 0xfffc000fu, false, false, false},
    }};
    for (const auto& entry : cases) {
        auto& htile = NewBlock();
        const Surface surface{NewBlock().Address(), entry.stencil ? NewBlock().Address() : 0, htile.Address(), entry.stencil, entry.stencil ? VK_FORMAT_D32_SFLOAT_S8_UINT : VK_FORMAT_D32_SFLOAT};
        const DepthTarget target{surface.depth, surface.stencil, {DepthFastClearHarness::Width, DepthFastClearHarness::Height}, surface.format, 1.0f, 0, surface.htile, surface.htileStencil};
        Require(Draw(device, shaders, surface, {.depthWrite = true}) == Covered, std::string(entry.label) + ": a new depth surface was not cleared to DB_DEPTH_CLEAR (1.0)");
        Require(Draw(device, shaders, surface, {}) == 0u, std::string(entry.label) + ": a draw at depth 0.5 passed LESS against the 0.5 written before it");
        device.WaitIdle();
        std::fill_n(WordsAt(htile, 0), HtileFillBytes / 4u, entry.before);
        AgcDriver::GuestMemory::MarkWritten(htile.Address(), HtileFillBytes);
        const auto userData = ReplaceUserData(htile.Address(), ReplaceRecords, entry.value);
        const std::array<ShaderRecompiler::MemoryRegion, 1> memory{{{reinterpret_cast<std::uintptr_t>(ClearedReplaceCode.data()), std::as_bytes(std::span(ClearedReplaceCode))}}};
        ShaderRecompiler::RecompileRequest request{{ShaderRecompiler::ShaderStage::Compute, reinterpret_cast<std::uintptr_t>(ClearedReplaceCode.data()), ClearedReplaceCode, 0u, {}}, {32u, 0u, userData, ReplaceCompute, std::nullopt, std::nullopt, memory}, device.Target(), {0u, 0u, 0u, 128u}};
        request.useCache = false;
        const auto compiled = ShaderRecompiler::Recompile(request);
        const std::array<std::uint32_t, 5> packet{0u, ReplaceGroups, 1u, 1u, 1u};
        const auto match = MatchHtileClearedReplace(ClearedReplaceCode, userData, ReplaceCompute, packet, 0u);
        Require(match.has_value(), std::string(entry.label) + ": the cleared-tile replace kernel was not recognized");
        const auto before = HtileSettleCounts();
        {
            std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
            if (entry.olderFill) {
                const std::array<std::uint32_t, 4> words{entry.before, entry.before, entry.before, entry.before};
                Require(device.FillBuffer(htile.Address(), HtileFillBytes, words), std::string(entry.label) + ": the older fill was not recorded on the GPU");
            }
            auto mark = device.HtileWriteMarkNow();
            device.Dispatch(compiled, ReplaceGroups, 1u, 1u);
            if (!entry.marked) mark = device.HtileWriteMarkNow();
            device.NoteHtileMask(*match, &mark);
            Require(Recorder::Active()->PendingWriteOverlaps(htile.Address(), HtileFillBytes), std::string(entry.label) + ": the replace kernel's write is not pending");
        }
        const bool settled = SettleClearedHtileUnlocked(context, target);
        const auto waits = Recorder::ThreadHookWaits();
        const auto drawn = Draw(device, shaders, surface, {});
        const bool waited = Recorder::ThreadHookWaits() != waits;
        device.WaitIdle();
        const auto after = HtileSettleCounts();
        const bool noted = after.replaceNoted == before.replaceNoted + 1u;
        const bool proved = after.replaceNoClear == before.replaceNoClear + 1u && after.replaceTaken == before.replaceTaken + 1u;
        std::printf("HTILE cleared-tile replace (%s): noted=%d settled=%d proved=%d waited=%d drawn=%u first=0x%08x\n", entry.label, noted, settled, proved, waited, drawn, WordsAt(htile, 0)[0]);
        Require(noted == entry.marked, std::string(entry.label) + ": the replace kernel was noted against the wrong write");
        Require(proved == entry.proved, std::string(entry.label) + (entry.proved ? ": the settle did not prove that the replaced HTILE clears nothing" : ": the settle took a proof it cannot make"));
        if (entry.proved) Require(!settled && !waited, std::string(entry.label) + ": a proved HTILE read still waited for the GPU");
        const bool clears = (entry.value & 15u) == 0u;
        Require(drawn == (clears ? Covered : 0u), std::string(entry.label) + (clears ? ": cleared tiles replaced by a word with ZMask 0 did not clear the depth" : ": cleared tiles replaced by an expanded word cleared the depth"));
        if (!clears) Require(AllWords(WordsAt(htile, 0), entry.value), std::string(entry.label) + ": the HTILE does not hold the replaced words after the kernel ran");
    }
}

}

int main(int argc, char** argv) {
    try {
        BufferPatternFillMatches();
        ClearedReplaceMatches();
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        if (argc == 2 && std::string(argv[1]) == "--cleared-replace") {
            Require(AgcDriver::Graphics::HtileClearedReplaceEnabled(), "the cleared-tile replace cases require APS5_HTILE_CLEARED_REPLACE");
            if (!StoresFills(*device, NewBlock())) {
                std::puts("skipped HTILE cleared-tile replace: the Vulkan device cannot fill imported guest memory");
                return VulkanTestSkipped;
            }
            const auto shaders = Compile(*device);
            ClearedReplaceSettles(*device, shaders);
            ClearedReplaceKernelRuns(*device, shaders);
            LibcRunShutdown_nid_postfix();
            std::puts("HTILE cleared-tile replace tests passed");
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--mask-lifetime") {
            const auto otherDevice = OpenVulkanTestDevice();
            if (!otherDevice) return VulkanTestSkipped;
            if (!StoresFills(*device, NewBlock()) || !StoresFills(*otherDevice, NewBlock())) {
                std::puts("skipped HTILE mask lifetime: the Vulkan devices cannot fill imported guest memory");
                return VulkanTestSkipped;
            }
            RecreatedRecorderReadsHtile(*device, false);
            RecreatedRecorderReadsHtile(*device, true);
            LiveRecorderMaskIsolation(*device);
            MaskCleanupIsolation(*device, *otherDevice);
            LibcRunShutdown_nid_postfix();
            std::puts("HTILE mask recorder lifetime tests passed");
            return 0;
        }
        if (argc == 2 && (std::string(argv[1]) == "--settle" || std::string(argv[1]) == "--settle-off" || std::string(argv[1]) == "--settle-skip" || std::string(argv[1]) == "--settle-fence" || std::string(argv[1]) == "--settle-held")) {
            if (!StoresFills(*device, NewBlock())) {
                std::puts("skipped HTILE settle: the Vulkan device cannot fill imported guest memory");
                return VulkanTestSkipped;
            }
            {
                std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
                Require(AgcDriver::Graphics::Recorder::Active() != nullptr, "the HTILE settle tests require the device's recorder");
            }
            if (std::string(argv[1]) == "--settle-off") SettleSwitchOff(*device);
            else if (std::string(argv[1]) == "--settle-held") {
                Require(AgcDriver::Graphics::SettleInCommitHold(), "the held HTILE settle cases require APS5_SETTLE_IN_COMMIT_HOLD");
                HeldSettleMatchesUnlockedSettle(*device);
                HeldSettleRefusedWhenNested(*device);
                HeldSettleRefusedWithoutHold(*device);
                SettleLeavesFillsToTheGpu(*device);
            }
            else if (std::string(argv[1]) == "--settle-fence") {
                Require(AgcDriver::Graphics::HtileStoreFenceEnabled(), "the fenced HTILE settle cases require APS5_HTILE_STORE_FENCE");
                WriteAfterSettleIsObserved(*device);
                AddressStoreBehindHtile(*device);
            } else if (std::string(argv[1]) == "--settle-skip") {
                SettledBindMatchesLockedBind(*device);
                SettleLeavesFillsToTheGpu(*device);
                SettleRefusedUnderMutex(*device);
                WriteAfterSettleIsObserved(*device);
                HtileSkipCases(*device);
            } else {
                SettledBindMatchesLockedBind(*device);
                SettleLeavesFillsToTheGpu(*device);
                SettleRefusedUnderMutex(*device);
                WriteAfterSettleIsObserved(*device);
                AddressStoreBehindHtile(*device);
                HtileSkipSwitchModes(*device);
                UnorderedWritesSkipTheSettle(*device);
            }
            LibcRunShutdown_nid_postfix();
            std::puts("HTILE settle tests passed");
            return 0;
        }
        const auto shaders = Compile(*device);
        DmaFillClearsDepth(*device, shaders);
        DepthOnlyFillKeepsStencil(*device, shaders);
        DrawAfterFastClearExpandsHtile(*device, shaders);
        const bool computeRan = StoresFills(*device, NewBlock());
        ExpandedTileKeepsSlice(*device, shaders);
        UniformSliceDecodes(*device, shaders);
        MixedClearedSliceClears(*device, shaders);
        if (computeRan) {
            RecordedFillClearsWithoutWait(*device, shaders);
            RecordedMaskClearClearsWithoutWait(*device, shaders);
            RecordedMaskKeepingZMaskReadsBack(*device, shaders);
            DispatchFillClearsDepth(*device, shaders);
            DispatchBufferPatternFillClearsDepth(*device, shaders);
            UnknownKernelClearsTwice(*device, shaders);
        }
        else std::printf("compute fill not run: the device does not store fills into imported guest memory\n");
        LibcRunShutdown_nid_postfix();
        std::puts(computeRan ? "depth fast clear submit tests passed" : "depth fast clear submit tests passed without the compute fill");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        try { LibcRunShutdown_nid_postfix(); } catch (...) {}
        return 1;
    }
}
