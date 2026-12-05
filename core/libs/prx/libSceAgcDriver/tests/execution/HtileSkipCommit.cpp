#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Draw/DrawPipeline.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/DepthSurface.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestBufferMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Resources.hpp"
#include "prx/libSceAgcDriver/Submit/include/Dcb.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "VulkanTestDevice.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace AgcDriver::DriverDetail {

struct DriverTestAccess {
    static void UseDevice(std::shared_ptr<VulkanDevice> device) { Driver::Get().device = std::move(device); }
};

}

namespace {

using AgcDriver::Graphics::Recorder;
using AgcDriver::Graphics::Require;

constexpr std::uint32_t Width = 64;
constexpr std::uint32_t Height = 4;
constexpr std::size_t BlockBytes = 65536;
constexpr std::size_t HtileBytes = 32768;
constexpr std::uint32_t WriterQueue = 0x28;
constexpr std::uint32_t Expanded = 0x5;
constexpr std::uint32_t Cleared = 0xf0;
constexpr std::uint32_t StoredBack = 0xfffc000f;

alignas(256) constexpr std::array<std::uint32_t, 16> VertexCode{
    0x7e000d05u, 0x080200f4u, 0x10020300u, 0x100202f4u, 0x060202f3u, 0x060400f3u, 0x10040500u, 0x060404f3u,
    0x7e060280u, 0x7e0802f2u, 0xf80008cfu, 0x04030201u, 0xbf810000u, 0xbf810000u, 0xbf810000u, 0xbf810000u,
};
alignas(256) constexpr std::array<std::uint32_t, 4> WhitePixelCode{0x7e0e02f2u, 0xf800180fu, 0x07070707u, 0xbf810000u};
alignas(256) std::array<float, Width * Height> ColorTarget{};

struct Header {
    Shader shader{};
    ShaderUserData userData{};
    std::array<ShaderRegister, 4> registers{};
};

alignas(8) Header VertexHeader{};
alignas(8) Header PixelHeader{};

void Registered(Header& header, const std::uint32_t* code, std::size_t bytes, std::uint8_t type) {
    header.shader.file_header = 0x34333231u;
    header.shader.version = 0x18u;
    header.shader.header_size = sizeof(Header);
    header.shader.shader_size = static_cast<std::uint32_t>(bytes);
    header.shader.code = code;
    header.shader.type = type;
    header.shader.user_data = &header.userData;
    if (type == 1) {
        const auto address = reinterpret_cast<std::uintptr_t>(code);
        header.registers = {{{0x008, static_cast<std::uint32_t>(address >> 8u)}, {0x009, static_cast<std::uint32_t>(address >> 40u)}, {0x00b, 0}, {0x00a, 0}}};
        header.shader.sh_registers = header.registers.data();
        header.shader.num_sh_registers = header.registers.size();
    }
    AgcDriverRegisterShader_nid_postfix(&header.shader);
}

void Append(std::vector<std::uint32_t>& commands, std::uint32_t opcode, std::initializer_list<std::uint32_t> payload) {
    commands.push_back(0xc0000000u | (static_cast<std::uint32_t>(payload.size() - 1) << 16u) | (opcode << 8u));
    commands.insert(commands.end(), payload);
}

std::uint32_t* NewBlock(std::uint32_t word) {
#ifdef _WIN32
    auto* block = static_cast<std::uint32_t*>(VirtualAlloc(nullptr, BlockBytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
    auto* block = static_cast<std::uint32_t*>(std::aligned_alloc(BlockBytes, BlockBytes));
#endif
    Require(block != nullptr, "cannot allocate a guest block");
    std::fill_n(block, BlockBytes / 4u, word);
    GuestAllocations::Mutation().Add(block, BlockBytes, true, true, true);
    return block;
}

void AppendDepthDraw(std::vector<std::uint32_t>& commands, const std::uint32_t* depthBlock, const std::uint32_t* htileBlock) {
    const auto vertex = reinterpret_cast<std::uintptr_t>(VertexCode.data());
    const auto pixel = reinterpret_cast<std::uintptr_t>(WhitePixelCode.data());
    const auto color = reinterpret_cast<std::uintptr_t>(ColorTarget.data());
    const auto depth = reinterpret_cast<std::uintptr_t>(depthBlock);
    const auto htile = reinterpret_cast<std::uintptr_t>(htileBlock);
    const std::vector<std::pair<std::uint32_t, std::uint32_t>> context{
        {0x2d5, 0x2000},
        {0x1b3, 0x2}, {0x1b4, 0x2}, {0x1b6, 0}, {0x207, 0}, {0x200, 0x76}, {0x203, 0},
        {0x2dc, 0xaa00}, {0x2f8, 0}, {0x293, 0},
        {0x80, 0}, {0x8d, 0}, {0x83, 0xffff}, {0x8c, 0xa},
        {0x2f9, 0x2d}, {0x313, 0x6000}, {0x30e, 0xffffffff}, {0x30f, 0xffffffff},
        {0x206, 0x43f}, {0x204, 0x80000}, {0x205, 0x240},
        {0x8e, 0}, {0x8f, 0xf}, {0x202, 0xcc0010},
        {0x1c4, 0}, {0x1c5, 1}, {0x1c3, 4}, {0x31c, 0x8710},
        {0x31b, 0}, {0x31d, 0}, {0x3b0, ((Width - 1u) << 14u) | (Height - 1u)},
        {0x3b8, 0x9000000}, {0x1e0, 0},
        {0xc, 0}, {0xd, (Height << 16u) | Width},
        {0x81, 0x80000000}, {0x82, (Height << 16u) | Width},
        {0x90, 0x80000000}, {0x91, (Height << 16u) | Width},
        {0x94, 0x80000000}, {0x95, (Height << 16u) | Width},
        {0x10f, std::bit_cast<std::uint32_t>(Width / 2.0f)}, {0x110, std::bit_cast<std::uint32_t>(Width / 2.0f)},
        {0x111, std::bit_cast<std::uint32_t>(-(Height / 2.0f))}, {0x112, std::bit_cast<std::uint32_t>(Height / 2.0f)},
        {0x113, std::bit_cast<std::uint32_t>(1.0f)}, {0x114, std::bit_cast<std::uint32_t>(0.25f)},
        {0xb4, 0}, {0xb5, std::bit_cast<std::uint32_t>(1.0f)},
        {0x2fe, 0}, {0x302, 0}, {0x306, 0}, {0x30a, 0},
        {0x318, static_cast<std::uint32_t>(color >> 8u)}, {0x390, static_cast<std::uint32_t>(color >> 40u)}, {0x292, 2},
        {0x000, 0}, {0x002, 0}, {0x007, ((Height - 1u) << 16u) | (Width - 1u)},
        {0x008, 0}, {0x009, std::bit_cast<std::uint32_t>(1.0f)}, {0x00a, 0}, {0x00b, 0},
        {0x010, 3u | (1u << 29u)}, {0x011, 0},
        {0x005, static_cast<std::uint32_t>(htile >> 8u)}, {0x01e, static_cast<std::uint32_t>(htile >> 40u)},
        {0x012, static_cast<std::uint32_t>(depth >> 8u)}, {0x014, static_cast<std::uint32_t>(depth >> 8u)},
        {0x01a, static_cast<std::uint32_t>(depth >> 40u)}, {0x01c, static_cast<std::uint32_t>(depth >> 40u)},
    };
    const std::vector<std::pair<std::uint32_t, std::uint32_t>> shader{
        {0xc8, static_cast<std::uint32_t>(vertex >> 8u)}, {0xc9, static_cast<std::uint32_t>(vertex >> 40u)}, {0x8b, 1u << 1u}, {0x8c, 0},
        {0x008, static_cast<std::uint32_t>(pixel >> 8u)}, {0x009, static_cast<std::uint32_t>(pixel >> 40u)}, {0x00a, 0}, {0x00b, 0},
    };
    Append(commands, 0x79, {0x242, 4});
    for (const auto& [offset, value] : context) Append(commands, 0x69, {offset, value});
    for (const auto& [offset, value] : shader) Append(commands, 0x76, {offset, value});
    Append(commands, 0x2d, {3, 2});
}

void RecordForeignHtile(AgcDriver::VulkanDevice& device, const std::uint32_t* htileBlock, std::uint32_t word) {
    using namespace AgcDriver::Graphics;
    const auto context = device.graphicsContext();
    const auto address = reinterpret_cast<std::uintptr_t>(htileBlock);
    const Recorder::WriterScope writer(WriterQueue);
    auto& recorder = *Recorder::Active();
    const auto* import = HostImportFor(context, address, HtileBytes);
    Require(import != nullptr, "the HTILE block has no host import");
    const auto commands = recorder.Commands();
    RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    context.Function<PFN_vkCmdFillBuffer>("vkCmdFillBuffer")(commands, import->buffer, address - import->base, HtileBytes, word);
    RecordMemoryBarrier(context, commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
    if (Recorder::SharedReachNotes()) {
        const std::uint64_t middle = address + HtileBytes / 2u;
        recorder.NotePendingReachList(std::make_shared<const Recorder::ReadList>(Recorder::ReadList{{address, middle}, {middle, address + HtileBytes}}));
    } else {
        recorder.NotePendingWrite(address, HtileBytes);
    }
    AgcDriver::GuestMemory::MarkWritten(address, HtileBytes);
}

void Submit(std::vector<std::uint32_t>& commands) {
    Packet packet{commands.data(), static_cast<std::uint32_t>(commands.size()), 0, {}};
    Require(sceAgcDriverSubmitDcb(&packet) == 0, "the depth draw was not submitted");
}

struct Outcome {
    std::uint64_t settled = 0;
    std::uint64_t skipped = 0;
    std::uint64_t taken = 0;
    std::uint32_t word = 0;
};

Outcome DrawBehindForeignWrite(AgcDriver::VulkanDevice& device, std::uint32_t word, bool ordered) {
    for (unsigned attempt = 0; attempt < 50; ++attempt) {
        const auto* depth = NewBlock(0);
        const auto* htile = NewBlock(Expanded);
        std::vector<std::uint32_t> commands;
        if (ordered) Append(commands, 0x28, {0x80000000u, 0x80000000u});
        AppendDepthDraw(commands, depth, htile);
        const auto before = AgcDriver::Graphics::HtileSettleCounts();
        {
            std::lock_guard lock(AgcDriver::GuestMemory::GpuMutex());
            RecordForeignHtile(device, htile, word);
            Submit(commands);
        }
        AgcDriverWaitIdle_nid_postfix();
        const auto after = AgcDriver::Graphics::HtileSettleCounts();
        AgcDriver::GuestMemory::FlushGpuWrites(reinterpret_cast<std::uintptr_t>(htile), HtileBytes);
        const Outcome outcome{after.settled - before.settled, after.skipped - before.skipped, after.skipTaken - before.skipTaken, htile[0]};
        if (outcome.settled + outcome.skipped != 0) return outcome;
    }
    throw std::runtime_error("no committed depth draw found the recorded HTILE write pending");
}

void Expect(const Outcome& outcome, bool skipped, std::uint32_t word, const std::string& what) {
    std::printf("%s: settled=%llu skipped=%llu taken=%llu word=0x%08x\n", what.c_str(), static_cast<unsigned long long>(outcome.settled), static_cast<unsigned long long>(outcome.skipped), static_cast<unsigned long long>(outcome.taken), outcome.word);
    Require(outcome.settled == (skipped ? 0u : 1u) && outcome.skipped == (skipped ? 1u : 0u) && outcome.taken == outcome.skipped, skipped ? "the driver's draw waited for " + what : "the driver's draw did not wait for " + what);
    Require(outcome.word == word, "the HTILE holds the wrong word after " + what);
}

void Run(const std::shared_ptr<AgcDriver::VulkanDevice>& device) {
    using AgcDriver::Graphics::HtileUnorderedSkip;
    Require(Recorder::OrderedReadMode() == Recorder::OrderedReads::Off, "the test requires APS5_ORDERED_READS off");
    AgcDriver::DriverDetail::DriverTestAccess::UseDevice(device);
    Registered(VertexHeader, VertexCode.data(), sizeof(VertexCode), 2);
    Registered(PixelHeader, WhitePixelCode.data(), sizeof(WhitePixelCode), 1);
    std::vector<std::uint32_t> warm;
    AppendDepthDraw(warm, NewBlock(0), NewBlock(Expanded));
    Submit(warm);
    AgcDriverWaitIdle_nid_postfix();
    AgcDriver::Graphics::SetHtileUnorderedSkipForTest(HtileUnorderedSkip::On);
    Expect(DrawBehindForeignWrite(*device, Expanded, false), true, Expanded, "another queue's unordered write");
    Expect(DrawBehindForeignWrite(*device, Cleared, true), false, StoredBack, "another queue's write ordered before the draw");
    Expect(DrawBehindForeignWrite(*device, Expanded, false), true, Expanded, "another queue's unordered write after an ordering packet");
    AgcDriver::Graphics::SetHtileUnorderedSkipForTest(HtileUnorderedSkip::Off);
    Expect(DrawBehindForeignWrite(*device, Expanded, false), false, Expanded, "another queue's unordered write with the skip off");
    AgcDriver::Graphics::SetHtileUnorderedSkipForTest(std::nullopt);
    Require(Recorder::OrderedWriteEntriesForTest() == 0u, "the skip built an ordered-read index");
}

}

int main() {
    try {
        const std::shared_ptr<AgcDriver::VulkanDevice> device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        Run(device);
        AgcDriverShutdown_nid_postfix();
        std::puts(AgcDriver::DriverDetail::DrawFinisher::Enabled() ? "HTILE skip tests passed through the draw finisher" : "HTILE skip tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        AgcDriverShutdown_nid_postfix();
        return 1;
    }
}
