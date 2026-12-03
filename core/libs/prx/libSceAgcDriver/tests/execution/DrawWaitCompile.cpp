#include "prx/libSceAgcDriver/Execution/include/Driver/Diagnostics.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Submit/include/Dcb.hpp"
#include "VulkanTestDevice.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using AgcDriver::Graphics::Require;
using AgcDriver::DriverDetail::AsyncDrawCompile;
using AgcDriver::DriverDetail::AsyncDrawWait;
using AgcDriver::DriverDetail::AsyncDrawWaitLimit;
using AgcDriver::DriverDetail::AsyncDispatchShortWait;
using AgcDriver::DriverDetail::AsyncDispatchWait;
using AgcDriver::DriverDetail::AwaitBackgroundJob;
using AgcDriver::DriverDetail::BackgroundJobCost;
using AgcDriver::DriverDetail::BackgroundWaitKind;
using AgcDriver::DriverDetail::BackgroundWaitScope;
using AgcDriver::DriverDetail::BackgroundWaitState;
using AgcDriver::DriverDetail::BackgroundWaitTotals;
using AgcDriver::DriverDetail::NoteBackgroundJobFinished;

alignas(256) constexpr std::array<std::uint32_t, 16> VertexCode{
    0x7e000d05u, 0x080200f4u, 0x10020300u, 0x100202f4u, 0x060202f3u, 0x060400f3u, 0x10040500u, 0x060404f3u,
    0x7e060280u, 0x7e0802f2u, 0xf80008cfu, 0x04030201u, 0xbf810000u,
};
alignas(256) constexpr std::array<std::uint32_t, 10> PixelCode{0xf4000100u, 0xfa000000u, 0xbf8cc07fu, 0x7e000204u, 0x06000002u, 0x7e020280u, 0xf800180fu, 0x00010100u, 0xbf810000u, 0xbf810000u};
alignas(256) std::array<float, 4> PixelConstant{};
alignas(256) std::array<std::byte, 1024> ColorMemory{};

struct Header {
    Shader shader{};
    ShaderUserData userData{};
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
    AgcDriverRegisterShader_nid_postfix(&header.shader);
}

void Append(std::vector<std::uint32_t>& commands, std::uint32_t opcode, std::initializer_list<std::uint32_t> payload) {
    commands.push_back(0xc0000000u | (static_cast<std::uint32_t>(payload.size() - 1) << 16u) | (opcode << 8u));
    commands.insert(commands.end(), payload);
}

std::vector<std::uint32_t> DrawCommands() {
    const auto color = reinterpret_cast<std::uintptr_t>(ColorMemory.data());
    const auto vertex = reinterpret_cast<std::uintptr_t>(VertexCode.data());
    const auto pixel = reinterpret_cast<std::uintptr_t>(PixelCode.data());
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
        {0x318, static_cast<std::uint32_t>(color >> 8u)}, {0x390, static_cast<std::uint32_t>(color >> 40u)},
        {0x10f, std::bit_cast<std::uint32_t>(32.0f)}, {0x110, std::bit_cast<std::uint32_t>(32.0f)},
        {0x111, std::bit_cast<std::uint32_t>(-2.0f)}, {0x112, std::bit_cast<std::uint32_t>(2.0f)},
        {0x113, std::bit_cast<std::uint32_t>(1.0f)}, {0x114, 0},
        {0xb4, 0}, {0xb5, std::bit_cast<std::uint32_t>(1.0f)},
        {0x2fe, 0}, {0x302, 0}, {0x306, 0}, {0x30a, 0},
    };
    const std::vector<std::pair<std::uint32_t, std::uint32_t>> shader{
        {0xc8, static_cast<std::uint32_t>(vertex >> 8u)}, {0xc9, static_cast<std::uint32_t>(vertex >> 40u)}, {0x8b, 0}, {0x8c, 0},
        {0x008, static_cast<std::uint32_t>(pixel >> 8u)}, {0x009, static_cast<std::uint32_t>(pixel >> 40u)}, {0x00b, 3u << 1u},
    };
    std::vector<std::uint32_t> commands;
    Append(commands, 0x79, {0x242, 4});
    for (const auto& [offset, value] : context) Append(commands, 0x69, {offset, value});
    for (const auto& [offset, value] : shader) Append(commands, 0x76, {offset, value});
    const auto table = reinterpret_cast<std::uintptr_t>(PixelConstant.data());
    Append(commands, 0x76, {0x00c, static_cast<std::uint32_t>(table)});
    Append(commands, 0x76, {0x00d, static_cast<std::uint32_t>(table >> 32u)});
    Append(commands, 0x76, {0x00e, std::bit_cast<std::uint32_t>(0.25f)});
    Append(commands, 0x2d, {3, 2});
    return commands;
}

unsigned Brightest() {
    AgcDriver::GuestMemory::FlushGpuWrites(reinterpret_cast<std::uintptr_t>(ColorMemory.data()), ColorMemory.size());
    unsigned brightest = 0;
    for (const auto value : ColorMemory) brightest = std::max(brightest, static_cast<unsigned>(std::to_integer<std::uint8_t>(value)));
    return brightest;
}

bool Drawn() {
    const auto brightest = Brightest();
    return brightest + 2 >= 128 && brightest <= 130;
}

void SubmitDraw() {
    ColorMemory.fill(std::byte{0});
    auto commands = DrawCommands();
    Packet packet{commands.data(), static_cast<std::uint32_t>(commands.size()), 0, {}};
    Require(sceAgcDriverSubmitDcb(&packet) == 0, "the draw submission failed");
    AgcDriverWaitIdle_nid_postfix();
}

void CheckBoundedWait() {
    std::mutex mutex;
    bool finished = false;
    BackgroundWaitState state;
    const auto before = BackgroundWaitTotals();
    {
        const BackgroundWaitScope scope(BackgroundWaitKind::Draw);
        const auto started = std::chrono::steady_clock::now();
        const bool done = AwaitBackgroundJob(mutex, finished, state);
        const auto waited = std::chrono::steady_clock::now() - started;
        Require(!done, "a background job that never finishes was reported as finished");
        Require(waited < AsyncDrawWaitLimit() + std::chrono::seconds(2), "a draw waited for a job that never finishes longer than APS5_ASYNC_DRAW_WAIT_MS");
        const auto again = std::chrono::steady_clock::now();
        Require(!AwaitBackgroundJob(mutex, finished, state), "a job whose wait ran out was waited for again");
        Require(std::chrono::steady_clock::now() - again < std::chrono::milliseconds(500), "a job whose wait ran out blocked the next draw that needed it");
    }
    const auto after = BackgroundWaitTotals();
    Require(after.drawsWaited == before.drawsWaited + 1, "a draw that waited for a job until the limit was not counted once as waited");
    Require(after.drawWaitMs > before.drawWaitMs, "the milliseconds a draw waited were not counted");
}

void CheckWaitReturnsOnFinish() {
    std::mutex mutex;
    bool finished = false;
    BackgroundWaitState state;
    const auto before = BackgroundWaitTotals();
    std::thread finisher([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        {
            std::lock_guard lock(mutex);
            finished = true;
        }
        NoteBackgroundJobFinished();
    });
    bool done = false;
    {
        const BackgroundWaitScope scope(BackgroundWaitKind::Draw);
        done = AwaitBackgroundJob(mutex, finished, state);
    }
    finisher.join();
    Require(done, "a draw did not see the background job it waited for finish");
    const auto after = BackgroundWaitTotals();
    Require(after.drawsWaited == before.drawsWaited + 1 && after.drawsDropped == before.drawsDropped, "a draw that waited for a job that finished was not counted as waited and not dropped");
    Require(after.drawWaitMs - before.drawWaitMs >= 20.0, "the wait for a job that finished after 50 ms was counted as shorter than 20 ms");
}

struct BackgroundJob {
    std::mutex mutex;
    bool finished = false;
    BackgroundWaitState state;

    void Finish() {
        {
            std::lock_guard lock(mutex);
            finished = true;
        }
        NoteBackgroundJobFinished();
    }
};

std::chrono::milliseconds DispatchWaitFor(BackgroundJob& job, BackgroundJobCost cost, bool& done) {
    const BackgroundWaitScope scope(BackgroundWaitKind::Dispatch);
    const auto started = std::chrono::steady_clock::now();
    done = AwaitBackgroundJob(job.mutex, job.finished, job.state, cost);
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - started);
}

void CheckDispatchWaitBudget() {
    const auto cap = AsyncDispatchWait();
    const auto grace = AsyncDispatchShortWait();
    const auto slack = std::chrono::milliseconds(400);
    bool done = false;
    for (int i = 0; i < 2; ++i) {
        BackgroundJob slow;
        const auto waited = DispatchWaitFor(slow, BackgroundJobCost::Slow, done);
        Require(!done, "a slow job that never finishes was reported as finished");
        Require(waited < cap + slack, "a slow job was waited for longer than APS5_ASYNC_DISPATCH_WAIT_MS");
    }
    {
        BackgroundJob slow;
        const auto waited = DispatchWaitFor(slow, BackgroundJobCost::Slow, done);
        Require(!done && waited < std::chrono::milliseconds(100), "a slow job was waited for after the 10 s budget of APS5_ASYNC_DISPATCH_WAIT_MS was used up (" + std::to_string(waited.count()) + " ms)");
    }
    const auto before = BackgroundWaitTotals();
    {
        BackgroundJob quick;
        std::thread finisher([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            quick.Finish();
        });
        static_cast<void>(DispatchWaitFor(quick, BackgroundJobCost::Unknown, done));
        finisher.join();
        Require(done, "a job that finishes within APS5_ASYNC_DISPATCH_SHORT_MS was dropped after the budget was used up");
    }
    {
        BackgroundJob unfinished;
        const auto waited = DispatchWaitFor(unfinished, BackgroundJobCost::Unknown, done);
        Require(!done, "a job that never finishes was reported as finished");
        Require(waited + std::chrono::milliseconds(20) >= grace && waited < grace + slack, "a job of unknown cost was not waited for APS5_ASYNC_DISPATCH_SHORT_MS once the budget was used up (" + std::to_string(waited.count()) + " ms)");
    }
    {
        BackgroundJob shared;
        bool first = false;
        bool second = false;
        std::thread waiter([&] { static_cast<void>(DispatchWaitFor(shared, BackgroundJobCost::Short, first)); });
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        std::thread finisher([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(70));
            shared.Finish();
        });
        static_cast<void>(DispatchWaitFor(shared, BackgroundJobCost::Short, second));
        waiter.join();
        finisher.join();
        Require(first && second, "a dispatch that needed a job another dispatch was waiting for was dropped");
    }
    const auto after = BackgroundWaitTotals();
    Require(after.dispatchesShortWaited >= before.dispatchesShortWaited + 2, "jobs that finished within APS5_ASYNC_DISPATCH_SHORT_MS were not counted");
    Require(after.dispatchesSharedWaits == before.dispatchesSharedWaits + 1, "a wait shared with another dispatch was not counted once");
}

}

int main() {
    try {
        {
            const auto device = OpenVulkanTestDevice();
            if (!device) return VulkanTestSkipped;
        }
        const bool async = AsyncDrawCompile();
        const bool wait = AsyncDrawWait();
        if (async && wait) {
            CheckWaitReturnsOnFinish();
            CheckBoundedWait();
        }
        if (async && !wait && AsyncDispatchWait().count() > 0 && AsyncDispatchShortWait().count() > 0) CheckDispatchWaitBudget();
        Registered(VertexHeader, VertexCode.data(), sizeof(VertexCode), 2);
        Registered(PixelHeader, PixelCode.data(), sizeof(PixelCode), 1);
        PixelConstant[0] = 0.25f;
        const auto before = BackgroundWaitTotals();
        std::size_t attempts = 0;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        do {
            SubmitDraw();
            ++attempts;
            if (Drawn()) break;
            Require(async, "a draw without APS5_ASYNC_DRAW_COMPILE was not drawn");
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        } while (std::chrono::steady_clock::now() < deadline);
        const auto after = BackgroundWaitTotals();
        const auto waited = after.drawsWaited - before.drawsWaited;
        const auto dropped = after.drawsDropped - before.drawsDropped;
        Require(Drawn(), "the draw never drew after its shader was prepared and specialized in the background");
        Require(async || (attempts == 1 && waited == 0 && dropped == 0), "a draw without APS5_ASYNC_DRAW_COMPILE waited or was dropped");
        Require(!async || wait || waited == 0, "a draw waited for its shader without APS5_ASYNC_DRAW_WAIT");
        Require(!(async && wait) || (attempts == 1 && dropped == 0), "a draw whose shader was prepared in the background within APS5_ASYNC_DRAW_WAIT_MS was dropped (" + std::to_string(attempts) + " attempts, " + std::to_string(dropped) + " dropped)");
        Require(!(async && wait) || waited >= 1, "a draw whose shader was prepared in the background was not counted as waited");
        Require(!(async && !wait) || dropped + 1 >= attempts, "a draw dropped while its shader was prepared in the background was not counted as dropped");
        AgcDriverShutdown_nid_postfix();
        std::cout << "draw wait tests passed (" << (async ? (wait ? "wait" : "drop") : "synchronous") << ", " << attempts << " attempts, " << waited << " draws waited, " << dropped << " dropped)\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        try { AgcDriverShutdown_nid_postfix(); } catch (...) {}
        return 1;
    }
}
