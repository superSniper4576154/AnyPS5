#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Dispatch/QueuedDispatches.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Draw/DrawPipeline.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Submit/include/Dcb.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "prx/libc/include/GuestArena.hpp"
#include "prx/libc/include/GuestWriteWatch.hpp"
#include "VulkanTestDevice.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using AgcDriver::DriverDetail::DrawPipeline;
using AgcDriver::DriverDetail::QueuedDispatchTotals;

constexpr std::uint32_t Lanes = 32;
constexpr std::uint32_t BufferBytes = Lanes * 4u;
constexpr std::size_t BlockBytes = 65536;
constexpr std::size_t ColorBytes = 1024;

alignas(256) constexpr std::array<std::uint32_t, 8> CopyCode{0x34020082u, 0xe0301000u, 0x80000201u, 0xbf8c3f70u, 0x4a060481u, 0xe0701000u, 0x80010301u, 0xbf810000u};
alignas(256) constexpr std::array<std::uint32_t, 9> ScalarCode{0xf4000200u, 0xfa000000u, 0xbf8cc07fu, 0x34020082u, 0x7e040208u, 0x4a040481u, 0xe0701000u, 0x80010201u, 0xbf810000u};
alignas(256) constexpr std::array<std::uint32_t, 11> TableCode{0xf4080200u, 0xfa000000u, 0xbf8cc07fu, 0x34020082u, 0xe0301000u, 0x80020201u, 0xbf8c3f70u, 0x4a060481u, 0xe0701000u, 0x80010301u, 0xbf810000u};
alignas(256) constexpr std::array<std::uint32_t, 9> WriterCode{0xf4080200u, 0xfa000000u, 0xbf8cc07fu, 0x7e000202u, 0x7e020203u, 0x7e040204u, 0xe07c0000u, 0x80020000u, 0xbf810000u};
alignas(256) constexpr std::array<std::uint32_t, 7> CounterCode{0xf4080200u, 0xfa000000u, 0xbf8cc07fu, 0x7e000281u, 0xe0c80000u, 0x80020000u, 0xbf810000u};
alignas(256) constexpr std::array<std::uint32_t, 5> ImageStoreCode{0x7e020280u, 0x7e040281u, 0xf0201108u, 0x00000200u, 0xbf810000u};
alignas(256) constexpr std::array<std::uint32_t, 16> TableStoreCode{
    0xf4080100u, 0xfa000000u, 0xf4080200u, 0xfa000010u, 0x8f108202u, 0xf4200444u, 0x20000000u, 0x9312b011u,
    0xf42c0802u, 0x24000000u, 0x360200bfu, 0x7e040280u, 0x7e080301u, 0xf0208f08u, 0x00090401u, 0xbf810000u,
};
alignas(256) constexpr std::array<std::uint32_t, 16> VertexCode{
    0x7e000d05u, 0x080200f4u, 0x10020300u, 0x100202f4u, 0x060202f3u, 0x060400f3u, 0x10040500u, 0x060404f3u,
    0x7e060280u, 0x7e0802f2u, 0xf80008cfu, 0x04030201u, 0xbf810000u,
};
alignas(256) constexpr std::array<std::uint32_t, 10> PixelCode{0xf4000100u, 0xfa000000u, 0xbf8cc07fu, 0x7e000204u, 0x06000002u, 0x7e020280u, 0xf800180fu, 0x00010100u, 0xbf810000u, 0xbf810000u};

struct Header {
    Shader shader{};
    ShaderUserData userData{};
};

std::array<Header, 9> Headers;
std::size_t HeadersUsed = 0;

void Require(bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error("queued dispatches: " + what);
}

void Register(const void* code, std::size_t bytes, std::uint8_t type) {
    auto& header = Headers.at(HeadersUsed++);
    header.shader.file_header = 0x34333231u;
    header.shader.version = 0x18u;
    header.shader.header_size = sizeof(Header);
    header.shader.shader_size = static_cast<std::uint32_t>(bytes);
    header.shader.code = code;
    header.shader.type = type;
    header.shader.user_data = type == 0 ? nullptr : &header.userData;
    AgcDriverRegisterShader_nid_postfix(&header.shader);
}

std::uint32_t* NewBlock() {
#ifdef _WIN32
    auto* block = static_cast<std::uint32_t*>(GuestArena::GuestArenaAllocate_nid_postfix(BlockBytes, BlockBytes));
    if (block != nullptr) GuestArena::GuestArenaCommit_nid_postfix(block, BlockBytes, PAGE_READWRITE, BlockBytes);
#else
    void* mapped = mmap(nullptr, BlockBytes * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    auto* block = mapped == MAP_FAILED ? nullptr : reinterpret_cast<std::uint32_t*>((reinterpret_cast<std::uintptr_t>(mapped) + BlockBytes - 1) & ~(BlockBytes - 1));
    if (block != nullptr) GuestWriteWatch::GuestWriteWatchRegister_nid_postfix(block, BlockBytes);
#endif
    Require(block != nullptr, "cannot allocate a guest block");
    std::memset(block, 0, BlockBytes);
    GuestAllocations::Mutation().Add(block, BlockBytes, true, true, true);
    return block;
}

std::uint32_t Low(const void* pointer) {
    return static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(pointer));
}

std::uint32_t High(const void* pointer) {
    return static_cast<std::uint32_t>(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(pointer)) >> 32u);
}

std::array<std::uint32_t, 4> Descriptor(const void* pointer, std::uint32_t bytes) {
    return {Low(pointer), High(pointer) & 0xffffu, bytes, 0x31016facu};
}

using Words = std::vector<std::uint32_t>;

void Append(Words& words, std::uint32_t opcode, std::initializer_list<std::uint32_t> payload) {
    words.push_back(0xc0000000u | (static_cast<std::uint32_t>(payload.size() - 1) << 16u) | (opcode << 8u));
    words.insert(words.end(), payload);
}

void Program(Words& words, const void* code, std::uint32_t threads, std::span<const std::uint32_t> userData) {
    const auto address = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(code));
    Append(words, 0x76, {0x20c, static_cast<std::uint32_t>(address >> 8u), static_cast<std::uint32_t>(address >> 40u)});
    Append(words, 0x76, {0x207, threads, 1u, 1u});
    Append(words, 0x76, {0x213, static_cast<std::uint32_t>(userData.size()) << 1u});
    std::uint32_t offset = 0x240;
    for (const auto word : userData) Append(words, 0x76, {offset++, word});
}

void Dispatch(Words& words) {
    Append(words, 0x15, {1u, 1u, 1u, 0x8041u});
}

void Copy(Words& words, const void* code, const void* source, const void* destination) {
    const auto input = Descriptor(source, BufferBytes);
    const auto output = Descriptor(destination, BufferBytes);
    const std::array<std::uint32_t, 8> data{input[0], input[1], input[2], input[3], output[0], output[1], output[2], output[3]};
    Program(words, code, Lanes, data);
    Dispatch(words);
}

void TableCopy(Words& words, const void* table, const void* destination) {
    const auto output = Descriptor(destination, BufferBytes);
    const std::array<std::uint32_t, 8> data{Low(table), High(table), 0u, 0u, output[0], output[1], output[2], output[3]};
    Program(words, TableCode.data(), Lanes, data);
    Dispatch(words);
}

void WriteData(Words& words, const void* destination, std::initializer_list<std::uint32_t> values) {
    words.push_back(0xc0000000u | (static_cast<std::uint32_t>(values.size() + 2) << 16u) | 0x3700u);
    words.insert(words.end(), {0x00100200u, Low(destination), High(destination)});
    words.insert(words.end(), values);
}

void Fill(Words& words, std::uint32_t value, const void* destination, std::uint32_t bytes) {
    words.insert(words.end(), {0xc0055000u, 2u << 29u, value, 0u, Low(destination), High(destination), bytes});
}

void Submit(Words& words) {
    Packet packet{words.data(), static_cast<std::uint32_t>(words.size()), 0, {}};
    Require(sceAgcDriverSubmitDcb(&packet) == 0, "a submission failed");
}

void Settle(Words& words) {
    Submit(words);
    AgcDriverWaitIdle_nid_postfix();
}

void Flush(const void* address, std::size_t bytes) {
    AgcDriver::GuestMemory::FlushGpuWrites(reinterpret_cast<std::uintptr_t>(address), bytes);
}

std::uint64_t Queued() {
    const auto totals = QueuedDispatchTotals();
    return totals.direct + totals.indirect;
}

std::uint64_t Drains() {
    std::uint64_t total = 0;
    for (const auto reason : {DrawPipeline::DrainReason::Packet, DrawPipeline::DrainReason::Flush, DrawPipeline::DrainReason::Labels, DrawPipeline::DrainReason::Capture, DrawPipeline::DrainReason::Indirect}) total += DrawPipeline::DrainRequestsByReason(reason);
    return total;
}

template <typename Ready>
void WaitUntil(Ready ready, const std::string& what) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!ready()) {
        if (std::chrono::steady_clock::now() >= deadline) throw std::runtime_error("queued dispatches: timed out waiting for " + what);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

class Gate {
public:
    Gate() : released(std::make_shared<std::atomic<bool>>(false)) {
        WaitUntil([] { return DrawPipeline::QueuedItems() == 0; }, "the pipeline to empty");
        DrawPipeline::Queue0().Enqueue([flag = released] {
            while (!flag->load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }, {});
    }
    Gate(const Gate&) = delete;
    Gate& operator=(const Gate&) = delete;
    ~Gate() { Release(); }
    void Release() { released->store(true, std::memory_order_release); }
    std::shared_ptr<std::atomic<bool>> Flag() const { return released; }

private:
    std::shared_ptr<std::atomic<bool>> released;
};

struct Outcome {
    std::uint64_t queued = 0;
    std::uint64_t drains = 0;
};

Outcome Behind(Words& words, std::uint64_t dispatches, const std::string& what, const std::function<void()>& held = {}) {
    Gate gate;
    const auto queuedBefore = Queued();
    const auto drainsBefore = Drains();
    Submit(words);
    Outcome outcome;
    WaitUntil([&] {
        outcome = {Queued() - queuedBefore, Drains() - drainsBefore};
        return outcome.drains != 0 || outcome.queued >= dispatches;
    }, what);
    if (held) held();
    gate.Release();
    AgcDriverWaitIdle_nid_postfix();
    const auto queued = Queued() - queuedBefore;
    std::printf("queued dispatches: %s: %llu queued, %llu drains while the committer was held\n", what.c_str(), static_cast<unsigned long long>(queued), static_cast<unsigned long long>(outcome.drains));
    return {queued, outcome.drains};
}

void RequireFilled(const std::uint32_t* words, std::uint32_t expected, const std::string& what) {
    Flush(words, BufferBytes);
    for (std::uint32_t lane = 0; lane < Lanes; ++lane) Require(words[lane] == expected, what + ": lane " + std::to_string(lane) + " is " + std::to_string(words[lane]) + ", expected " + std::to_string(expected));
}

void Draw(Words& words, const void* color, const void* constant) {
    const auto target = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(color));
    const auto vertex = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(VertexCode.data()));
    const auto pixel = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(PixelCode.data()));
    const std::vector<std::pair<std::uint32_t, std::uint32_t>> context{
        {0x2d5, 0x2000},
        {0x1b6, 0}, {0x207, 0}, {0x200, 0}, {0x203, 0x800},
        {0x2dc, 0xaa00}, {0x2f8, 0}, {0x292, 2}, {0x293, 0},
        {0x80, 0}, {0x8d, 0}, {0x83, 0xffff}, {0x8c, 0xa},
        {0x2f9, 0x2d}, {0x313, 0x6000}, {0x30e, 0xffffffff}, {0x30f, 0xffffffff},
        {0x206, 0x43f}, {0x204, 0x80000}, {0x205, 0x240},
        {0x8e, 0xf}, {0x8f, 0xf}, {0x202, 0xcc0010},
        {0x1c4, 0}, {0x1c5, 9}, {0x1c3, 4}, {0x31c, 0x28028},
        {0x31b, 0}, {0x31d, 0}, {0x3b0, (63u << 14u) | 3u},
        {0x3b8, 0x9000000}, {0x1e0, 0},
        {0xc, 0}, {0xd, 0x40040},
        {0x81, 0x80000000}, {0x82, 0x40040},
        {0x90, 0x80000000}, {0x91, 0x40040},
        {0x94, 0x80000000}, {0x95, 0x40040},
        {0x318, static_cast<std::uint32_t>(target >> 8u)}, {0x390, static_cast<std::uint32_t>(target >> 40u)},
        {0x10f, std::bit_cast<std::uint32_t>(32.0f)}, {0x110, std::bit_cast<std::uint32_t>(32.0f)},
        {0x111, std::bit_cast<std::uint32_t>(-2.0f)}, {0x112, std::bit_cast<std::uint32_t>(2.0f)},
        {0x113, std::bit_cast<std::uint32_t>(1.0f)}, {0x114, 0},
        {0xb4, 0}, {0xb5, std::bit_cast<std::uint32_t>(1.0f)},
        {0x2fe, 0}, {0x302, 0}, {0x306, 0}, {0x30a, 0},
    };
    const std::vector<std::pair<std::uint32_t, std::uint32_t>> shader{
        {0xc8, static_cast<std::uint32_t>(vertex >> 8u)}, {0xc9, static_cast<std::uint32_t>(vertex >> 40u)}, {0x8b, 0}, {0x8c, 0},
        {0x008, static_cast<std::uint32_t>(pixel >> 8u)}, {0x009, static_cast<std::uint32_t>(pixel >> 40u)}, {0x00b, 3u << 1u},
        {0x00c, Low(constant)}, {0x00d, High(constant)}, {0x00e, 0},
    };
    Append(words, 0x79, {0x242, 4});
    for (const auto& [offset, value] : context) Append(words, 0x69, {offset, value});
    for (const auto& [offset, value] : shader) Append(words, 0x76, {offset, value});
    Append(words, 0x2d, {3, 2});
}

unsigned Brightest(const std::uint32_t* color) {
    Flush(color, ColorBytes);
    unsigned brightest = 0;
    for (const auto value : std::as_bytes(std::span(color, ColorBytes / 4))) brightest = std::max(brightest, static_cast<unsigned>(std::to_integer<std::uint8_t>(value)));
    return brightest;
}

void ClearReads(bool direct) {
    auto* input = NewBlock();
    auto* output = NewBlock();
    auto* table = NewBlock();
    auto* scratch = NewBlock();
    const auto descriptor = Descriptor(input, BufferBytes);
    std::copy(descriptor.begin(), descriptor.end(), table);
    for (std::uint32_t round = 0; round < 4; ++round) {
        Words seed;
        Fill(seed, 0x1000u + round, input, BufferBytes);
        Settle(seed);
        Words words;
        Fill(words, round, scratch, BufferBytes);
        TableCopy(words, table, output);
        const auto outcome = Behind(words, 1, "a dispatch whose captured table is clear of the queued write");
        RequireFilled(output, 0x1001u + round, "a dispatch queued behind an unrelated write");
        Require(direct ? outcome.queued == 1 && outcome.drains == 0 : outcome.queued == 0 && outcome.drains != 0, direct ? "a dispatch whose reads are clear of the queued write drained the committer" : "a dispatch was queued while APS5_QUEUED_DISPATCHES is off");
    }
}

void QueuedTable() {
    auto* first = NewBlock();
    auto* second = NewBlock();
    auto* output = NewBlock();
    auto* table = NewBlock();
    const auto descriptor = Descriptor(first, BufferBytes);
    std::copy(descriptor.begin(), descriptor.end(), table);
    Words seed;
    Fill(seed, 0x2000u, first, BufferBytes);
    Fill(seed, 0x3000u, second, BufferBytes);
    TableCopy(seed, table, output);
    Settle(seed);
    for (std::uint32_t round = 0; round < 4; ++round) {
        const bool toSecond = round % 2 == 0;
        Words words;
        WriteData(words, table, {Low(toSecond ? second : first)});
        TableCopy(words, table, output);
        Behind(words, 1, "a dispatch whose table a queued packet rewrites");
        RequireFilled(output, toSecond ? 0x3001u : 0x2001u, "a dispatch whose table a queued packet rewrites");
    }
}

void StampHits(bool direct, bool stamps) {
    auto* input = NewBlock();
    auto* other = NewBlock();
    auto* output = NewBlock();
    auto* table = NewBlock();
    const auto descriptor = Descriptor(input, BufferBytes);
    std::copy(descriptor.begin(), descriptor.end(), table);
    Words seed;
    Fill(seed, 0x4000u, input, BufferBytes);
    Fill(seed, 0x5000u, other, BufferBytes);
    Settle(seed);
    for (std::uint32_t round = 0; round < 4; ++round) {
        Words words;
        TableCopy(words, table, output);
        Settle(words);
    }
    const auto before = QueuedDispatchTotals().stampHits;
    Words words;
    TableCopy(words, table, output);
    Behind(words, 1, "a repeated dispatch");
    const auto hits = QueuedDispatchTotals().stampHits - before;
    std::printf("queued dispatches: the repeated dispatch's capture was proven by stamps %llu times\n", static_cast<unsigned long long>(hits));
    Require(!direct || !stamps || hits == 1, "a repeated dispatch was not queued from a capture its stamps prove");
    Words moved;
    WriteData(moved, table, {Low(other)});
    TableCopy(moved, table, output);
    Behind(moved, 1, "a repeated dispatch after a queued write of its table");
    RequireFilled(output, 0x5001u, "a repeated dispatch whose stamps are current only because the write of its table is still queued");
}

void DrawThenDispatch() {
    auto* color = NewBlock();
    auto* constant = NewBlock();
    auto* scalar = NewBlock();
    auto* copied = NewBlock();
    for (std::uint32_t round = 0; round < 3; ++round) {
        Words seed;
        WriteData(seed, constant, {std::bit_cast<std::uint32_t>(0.25f * static_cast<float>(round + 1))});
        Settle(seed);
        Words words;
        Draw(words, color, constant);
        Copy(words, ScalarCode.data(), color, scalar);
        Copy(words, CopyCode.data(), color, copied);
        Behind(words, 2, "dispatches that read a queued draw's target");
        const auto brightest = Brightest(color);
        const auto expected = 64u * (round + 1);
        Require(brightest + 2 >= expected && brightest <= expected + 2, "the draw wrote " + std::to_string(brightest) + ", expected " + std::to_string(expected));
        RequireFilled(scalar, color[0] + 1u, "a dispatch that captures a word a queued draw writes");
        Flush(copied, BufferBytes);
        for (std::uint32_t lane = 0; lane < Lanes; ++lane) Require(copied[lane] == color[lane] + 1u, "a dispatch that loads a queued draw's target read " + std::to_string(copied[lane] - 1u) + " in lane " + std::to_string(lane) + ", expected " + std::to_string(color[lane]));
    }
}

void DispatchThenDraw() {
    auto* color = NewBlock();
    auto* constant = NewBlock();
    auto* source = NewBlock();
    for (std::uint32_t round = 0; round < 3; ++round) {
        Words seed;
        Fill(seed, std::bit_cast<std::uint32_t>(0.25f * static_cast<float>(round + 1)) - 1u, source, BufferBytes);
        Settle(seed);
        Words words;
        Copy(words, CopyCode.data(), source, constant);
        Draw(words, color, constant);
        Behind(words, 1, "a draw that reads a queued dispatch's output");
        const auto brightest = Brightest(color);
        const auto expected = 64u * (round + 1);
        Require(brightest + 2 >= expected && brightest <= expected + 2, "a draw whose constant a queued dispatch writes drew " + std::to_string(brightest) + ", expected " + std::to_string(expected));
    }
}

void DispatchChain(bool direct) {
    std::array<std::uint32_t*, 6> blocks{};
    for (auto& block : blocks) block = NewBlock();
    Words seed;
    Fill(seed, 0x6000u, blocks[0], BufferBytes);
    Settle(seed);
    Words words;
    for (std::size_t step = 0; step + 1 < blocks.size(); ++step) Copy(words, CopyCode.data(), blocks[step], blocks[step + 1]);
    const auto outcome = Behind(words, blocks.size() - 1, "dispatches that each read the one before");
    for (std::size_t step = 1; step < blocks.size(); ++step) RequireFilled(blocks[step], 0x6000u + static_cast<std::uint32_t>(step), "dispatch " + std::to_string(step) + " of a chain");
    Require(!direct || outcome.queued == blocks.size() - 1, "a chain of dispatches was not queued: " + std::to_string(outcome.queued));
}

void Labels(bool direct) {
    auto* input = NewBlock();
    auto* first = NewBlock();
    auto* second = NewBlock();
    auto* labels = NewBlock();
    for (std::uint32_t round = 0; round < 3; ++round) {
        const auto value = 0x100u * (round + 1);
        Words seed;
        Fill(seed, value, input, BufferBytes);
        WriteData(seed, labels, {0u, 0u});
        Settle(seed);
        Words words;
        Copy(words, CopyCode.data(), input, first);
        WriteData(words, labels, {value});
        Append(words, 0x3c, {0x13u, Low(labels), High(labels), value, 0xffffffffu, 0x19u});
        Fill(words, value + 0x50u, input, BufferBytes);
        Copy(words, CopyCode.data(), input, second);
        WriteData(words, labels + 1, {value + 1u});
        Behind(words, 2, "dispatches with labels between them", [&] {
            if (direct) Require(labels[0] == 0u && labels[1] == 0u, "a label became visible while the dispatch before it was still queued");
        });
        Flush(labels, 8);
        Require(labels[0] == value && labels[1] == value + 1u, "the labels are " + std::to_string(labels[0]) + " and " + std::to_string(labels[1]));
        RequireFilled(first, value + 1u, "a dispatch whose input is written after it");
        RequireFilled(second, value + 0x51u, "a dispatch whose input is written before it");
    }
}

void UnqueuedCopy() {
    auto* input = NewBlock();
    auto* source = NewBlock();
    auto* output = NewBlock();
    for (std::uint32_t round = 0; round < 3; ++round) {
        const auto value = 0x9000u + 0x100u * round;
        Words seed;
        Fill(seed, value, input, BufferBytes);
        Fill(seed, value + 0x50u, source, BufferBytes);
        Settle(seed);
        Flush(source, BufferBytes);
        Words words;
        Copy(words, CopyCode.data(), input, output);
        words.insert(words.end(), {0xc0055000u, 0u, Low(source), High(source), Low(input), High(input), BufferBytes - 2u});
        Behind(words, 1, "a dispatch before a copy the pipeline cannot queue", [] { std::this_thread::sleep_for(std::chrono::milliseconds(50)); });
        RequireFilled(output, value + 1u, "a dispatch whose input a copy the pipeline cannot queue overwrites after it");
        Flush(input, BufferBytes);
        Require(input[0] == value + 0x50u, "the copy after the dispatch left " + std::to_string(input[0]) + " in its destination");
    }
}

void StoredInsideRead(bool direct) {
    auto* block = NewBlock();
    const auto* const read = block;
    auto* const written = block + 1024;
    Words seed;
    Fill(seed, 0xa000u, read, BufferBytes);
    Settle(seed);
    const auto input = Descriptor(read, 16384);
    const auto output = Descriptor(written, BufferBytes);
    const std::array<std::uint32_t, 8> data{input[0], input[1], input[2], input[3], output[0], output[1], output[2], output[3]};
    Words words;
    Program(words, CopyCode.data(), Lanes, data);
    Dispatch(words);
    const auto outcome = Behind(words, 1, "a dispatch that stores inside a buffer it reads");
    Require(!direct || outcome.queued == 1, "a dispatch that stores inside a buffer it reads was not queued");
    RequireFilled(written, 0xa001u, "a dispatch that stores inside a buffer it reads");
}

void StoredImage(bool direct, bool verify) {
    auto* block = NewBlock();
    const auto address = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(block));
    constexpr std::uint32_t side = 64;
    const std::array<std::uint32_t, 8> image{
        static_cast<std::uint32_t>(address >> 8u),
        static_cast<std::uint32_t>((address >> 40u) & 0xffu) | (20u << 20u) | (((side - 1u) & 3u) << 30u),
        ((side - 1u) >> 2u) | ((side - 1u) << 14u),
        4u | (5u << 3u) | (6u << 6u) | (7u << 9u) | (9u << 28u),
        0u, 0u, 0u, 0u,
    };
    Words words;
    Program(words, ImageStoreCode.data(), Lanes, image);
    Dispatch(words);
    const auto logged = AgcDriver::Graphics::Recorder::LoggedShaderWrites();
    const auto outcome = Behind(words, 1, "a dispatch that stores to an image");
    Require(!direct || outcome.queued == 1, "a dispatch that stores to an image was not queued");
    Require(!verify || !direct || AgcDriver::Graphics::Recorder::LoggedShaderWrites() != logged, "the verification did not see the stored image");
    AgcDriverWaitIdle_nid_postfix();
    Flush(block, BlockBytes);
    Require(std::count(block, block + BlockBytes / 4, 1u) == Lanes, "the image store left " + std::to_string(std::count(block, block + BlockBytes / 4, 1u)) + " texels");
}

void StoredThroughTable(bool direct, bool verify) {
    constexpr std::uint32_t side = 64;
    constexpr std::size_t RecordWords = 12;
    auto* root = NewBlock();
    auto* records = NewBlock();
    auto* keys = NewBlock();
    const std::array<std::uint32_t*, 2> blocks{NewBlock(), NewBlock()};
    for (std::size_t index = 0; index < blocks.size(); ++index) {
        std::memset(blocks[index], 0xff, BlockBytes);
        const auto address = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(blocks[index]));
        const std::array<std::uint32_t, 8> image{
            static_cast<std::uint32_t>(address >> 8u),
            static_cast<std::uint32_t>((address >> 40u) & 0xffu) | (20u << 20u) | (((side - 1u) & 3u) << 30u),
            ((side - 1u) >> 2u) | ((side - 1u) << 14u),
            4u | (5u << 3u) | (6u << 6u) | (7u << 9u) | (9u << 28u),
            0u, 0u, 0u, 0u,
        };
        std::copy_n(image.begin(), 4, records + index * RecordWords + 4);
    }
    keys[0] = 1;
    const auto recordBuffer = Descriptor(records, static_cast<std::uint32_t>(blocks.size() * RecordWords * 4));
    const auto keyBuffer = Descriptor(keys, 16);
    std::copy(recordBuffer.begin(), recordBuffer.end(), root);
    std::copy(keyBuffer.begin(), keyBuffer.end(), root + 4);
    const std::array<std::uint32_t, 2> data{Low(root), High(root)};
    Words words;
    Program(words, TableStoreCode.data(), Lanes, data);
    Append(words, 0x76, {0x213, (2u << 1u) | 0x80u});
    Dispatch(words);
    const auto outcome = Behind(words, 1, "a dispatch that stores to an image through a table", [&] {
        const auto address = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(blocks[1]));
        Require(!direct || verify || DrawPipeline::Queue0().Overlaps(address, side * 4), "the queued store to an image through a table is not declared");
    });
    Require(!direct || outcome.queued == 1, "a dispatch that stores to an image through a table was not queued");
    Flush(blocks[1], BlockBytes);
    for (std::uint32_t x = 0; x < Lanes; ++x) Require(blocks[1][x] == x, "the store through a table left " + std::to_string(blocks[1][x]) + " in texel " + std::to_string(x));
    Require(blocks[0][0] == 0xffffffffu, "the store through a table reached the other image");
}

constexpr std::uint64_t UndeclaredAddress = 0x7000000000ull;

void LogUndeclaredWrite(std::span<const AgcDriver::Graphics::GuestMemorySnapshot>) {
    using AgcDriver::Graphics::Recorder;
    const Recorder::LoggedWrite write{UndeclaredAddress, UndeclaredAddress + 256, Recorder::LoggedKind::Keys, "the test's surface", std::chrono::steady_clock::now()};
    Recorder::LogShaderWrites({&write, 1});
}

void UndeclaredWrite() {
    auto* input = NewBlock();
    auto* output = NewBlock();
    Words seed;
    Fill(seed, 0xb000u, input, BufferBytes);
    Settle(seed);
    const auto before = QueuedDispatchTotals().writesUndeclared;
    AgcDriver::DriverDetail::Driver::SetDispatchItemHook(&LogUndeclaredWrite);
    Words words;
    Copy(words, CopyCode.data(), input, output);
    Behind(words, 1, "a dispatch that records a write it was not queued with");
    AgcDriver::DriverDetail::Driver::SetDispatchItemHook(nullptr);
    Require(QueuedDispatchTotals().writesUndeclared == before + 1, "the verification did not count the one undeclared write");
}

void StoredImageWithFollowedKeys(bool direct) {
    auto* block = NewBlock();
    auto* keys = NewBlock();
    std::memset(keys, 0xff, BlockBytes);
    const auto address = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(block));
    const auto keyAddress = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(keys));
    constexpr std::uint32_t side = 64;
    const std::array<std::uint32_t, 8> keyless{
        static_cast<std::uint32_t>(address >> 8u),
        static_cast<std::uint32_t>((address >> 40u) & 0xffu) | (20u << 20u) | (((side - 1u) & 3u) << 30u),
        ((side - 1u) >> 2u) | ((side - 1u) << 14u),
        4u | (5u << 3u) | (6u << 6u) | (7u << 9u) | (27u << 20u) | (9u << 28u),
        0u, 0u, 0u, 0u,
    };
    auto keyed = keyless;
    keyed[6] = (1u << 19u) | (1u << 21u) | (static_cast<std::uint32_t>((keyAddress >> 8u) & 0xffu) << 24u);
    keyed[7] = static_cast<std::uint32_t>(keyAddress >> 16u);
    for (const auto& image : {keyed, keyless}) {
        std::memset(block, 0, BlockBytes);
        Words words;
        Program(words, ImageStoreCode.data(), Lanes, image);
        Dispatch(words);
        const auto outcome = Behind(words, 1, image == keyed ? "a dispatch that stores to an image and names its keys" : "a dispatch that stores to an image without naming its keys");
        Require(!direct || outcome.queued == 1, "a dispatch that stores to an image with keys was not queued");
        Flush(block, BlockBytes);
        Require(std::count(block, block + BlockBytes / 4, 1u) == Lanes, "the store to an image with keys left " + std::to_string(std::count(block, block + BlockBytes / 4, 1u)) + " texels");
    }
}

void Indirect(bool indirect, bool verify) {
    auto* arguments = NewBlock();
    auto* counter = NewBlock();
    auto* tables = NewBlock();
    auto* scratch = NewBlock();
    const auto argumentsDescriptor = Descriptor(arguments, 16);
    const auto counterDescriptor = Descriptor(counter, 16);
    std::copy(argumentsDescriptor.begin(), argumentsDescriptor.end(), tables);
    std::copy(counterDescriptor.begin(), counterDescriptor.end(), tables + 64);
    const std::array<std::uint32_t, 2> counterData{Low(tables + 64), High(tables + 64)};
    const auto count = [&](Words& words) {
        Program(words, CounterCode.data(), 1, counterData);
        Append(words, 0x16, {Low(arguments), High(arguments), 0x8041u});
    };
    const auto store = [&](Words& words, std::uint32_t x, std::uint32_t y, std::uint32_t z) {
        const std::array<std::uint32_t, 5> data{Low(tables), High(tables), x, y, z};
        Program(words, WriterCode.data(), 1, data);
        Dispatch(words);
    };
    const auto counted = [&](std::uint32_t expected, const std::string& what) {
        Flush(counter, 4);
        Require(counter[0] == expected, what + " ran " + std::to_string(counter[0]) + " groups, expected " + std::to_string(expected));
    };
    for (std::uint32_t round = 0; round < 3; ++round) {
        Words seed;
        WriteData(seed, arguments, {2u, 1u, 1u});
        WriteData(seed, counter, {0u});
        Settle(seed);
        Words clear;
        Fill(clear, round, scratch, BufferBytes);
        count(clear);
        const auto outcome = Behind(clear, 1, "an indirect dispatch clear of the queued write");
        counted(2, "an indirect dispatch behind an unrelated write");
        Require(verify || (indirect ? outcome.queued == 1 && outcome.drains == 0 : outcome.queued == 0 && outcome.drains != 0), indirect ? "an indirect dispatch clear of the queued write drained the committer" : "an indirect dispatch was queued while APS5_QUEUED_INDIRECT_DISPATCHES is off");
        Words stored;
        WriteData(stored, arguments, {3u, 2u, 1u});
        count(stored);
        WriteData(stored, arguments, {9u, 9u, 9u});
        Behind(stored, 1, "an indirect dispatch between two queued writes of its arguments");
        counted(8, "an indirect dispatch between two writes of its arguments");
        Words stacked;
        store(stacked, 2u, 3u, 4u);
        count(stacked);
        store(stacked, 1u, 5u, 1u);
        count(stacked);
        Behind(stacked, 4, "indirect dispatches whose arguments queued dispatches write");
        counted(37, "indirect dispatches whose arguments the dispatches before them write");
    }
}

void ThrowInItem(std::span<const AgcDriver::Graphics::GuestMemorySnapshot>) {
    throw std::runtime_error("the test's dispatch item failed");
}

void FailedCommit(bool direct) {
    auto* input = NewBlock();
    auto* output = NewBlock();
    auto* labels = NewBlock();
    Words seed;
    Fill(seed, 0x7000u, input, BufferBytes);
    Settle(seed);
    AgcDriver::DriverDetail::Driver::SetDispatchItemHook(&ThrowInItem);
    Words words;
    Copy(words, CopyCode.data(), input, output);
    WriteData(words, labels, {1u});
    std::string failure;
    try {
        Behind(words, 1, "a dispatch whose commit fails");
    } catch (const std::exception& error) {
        failure = error.what();
    }
    AgcDriver::DriverDetail::Driver::SetDispatchItemHook(nullptr);
    if (!direct) {
        Require(failure.empty(), "an inline dispatch ran the item hook: " + failure);
        return;
    }
    Require(failure.find("the test's dispatch item failed") != std::string::npos, "the failed commit did not surface from the wait for idle: '" + failure + "'");
    Require(labels[0] == 0u, "a label after a dispatch whose commit failed was written");
    std::puts("queued dispatches: a failed commit surfaced and the label after it stayed unwritten");
}

void ShutdownWithItems(bool direct) {
    auto* input = NewBlock();
    std::array<std::uint32_t*, 8> outputs{};
    for (auto& output : outputs) output = NewBlock();
    Words seed;
    Fill(seed, 0x8000u, input, BufferBytes);
    Settle(seed);
    Gate gate;
    const auto before = Queued();
    Words words;
    for (auto* output : outputs) Copy(words, CopyCode.data(), input, output);
    Submit(words);
    if (direct) WaitUntil([&] { return Queued() - before == outputs.size(); }, "the dispatches to queue before the shutdown");
    std::jthread release([flag = gate.Flag()] {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        flag->store(true, std::memory_order_release);
    });
    AgcDriverShutdown_nid_postfix();
    for (auto* output : outputs) {
        for (std::uint32_t lane = 0; lane < Lanes; ++lane) Require(output[lane] == 0x8001u, "a dispatch queued before the shutdown left " + std::to_string(output[lane]) + " in its output");
    }
    std::puts("queued dispatches: the shutdown finished the queued dispatches");
}

}

int main(int argc, char** argv) {
#ifdef _WIN32
    _putenv_s("APS5_PIPELINED_DRAWS", "1");
#else
    setenv("APS5_PIPELINED_DRAWS", "1", 1);
#endif
    try {
        {
            const auto probe = OpenVulkanTestDevice();
            if (!probe) return VulkanTestSkipped;
        }
        const std::string_view mode = argc > 1 ? argv[1] : "order";
        const bool direct = AgcDriver::DriverDetail::QueuedDispatches();
        const bool indirect = AgcDriver::DriverDetail::QueuedIndirectDispatches();
        const bool stamps = std::getenv("APS5_DISPATCH_STAMP_VALIDATE") != nullptr;
        Register(CopyCode.data(), sizeof(CopyCode), 0);
        Register(ScalarCode.data(), sizeof(ScalarCode), 0);
        Register(TableCode.data(), sizeof(TableCode), 0);
        Register(WriterCode.data(), sizeof(WriterCode), 0);
        Register(CounterCode.data(), sizeof(CounterCode), 0);
        Register(VertexCode.data(), sizeof(VertexCode), 2);
        Register(ImageStoreCode.data(), sizeof(ImageStoreCode), 0);
        Register(TableStoreCode.data(), sizeof(TableStoreCode), 0);
        Register(PixelCode.data(), sizeof(PixelCode), 1);
        if (mode == "fail") {
            FailedCommit(direct);
            try {
                AgcDriverShutdown_nid_postfix();
            } catch (const std::exception& error) {
                std::printf("queued dispatches: the shutdown reported: %s\n", error.what());
            }
            return 0;
        }
        if (mode == "shutdown") {
            ShutdownWithItems(direct);
            return 0;
        }
        const bool verify = AgcDriver::DriverDetail::VerifyQueuedDispatchesEvery() != 0;
        if (!verify) {
            ClearReads(direct);
            StampHits(direct, stamps);
            DispatchChain(direct);
            Labels(direct);
            UnqueuedCopy();
        }
        StoredInsideRead(direct);
        StoredImage(direct, verify);
        StoredImageWithFollowedKeys(direct);
        StoredThroughTable(direct, verify);
        Indirect(indirect, verify);
        QueuedTable();
        DrawThenDispatch();
        DispatchThenDraw();
        const auto totals = QueuedDispatchTotals();
        Require(totals.capturesChanged == 0 && totals.writesUndeclared == 0, "the verification counted " + std::to_string(totals.capturesChanged) + " changed captures and " + std::to_string(totals.writesUndeclared) + " undeclared writes");
        Require(!verify || !direct || totals.verified != 0, "nothing was verified");
        if (verify && direct) UndeclaredWrite();
        AgcDriverShutdown_nid_postfix();
        std::printf("queued dispatches: passed (%llu direct, %llu indirect, %llu verified)\n", static_cast<unsigned long long>(totals.direct), static_cast<unsigned long long>(totals.indirect), static_cast<unsigned long long>(totals.verified));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        try { AgcDriverShutdown_nid_postfix(); } catch (...) {}
        return 1;
    }
}
