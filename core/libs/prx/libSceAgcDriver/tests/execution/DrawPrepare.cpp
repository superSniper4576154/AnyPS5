#include "prx/libSceAgcDriver/Execution/include/Driver/Draw/DrawPreparer.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ColorTargetLayout.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Draw.hpp"
#include "prx/libSceAgcDriver/Graphics/include/DrawAhead.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestBufferMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ShaderResources.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Texture.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "prx/libc/include/GuestArena.hpp"
#include "prx/libc/include/GuestWriteWatch.hpp"
#include "Recompiler.hpp"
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
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace AgcDriver {

struct VulkanDeviceTestAccess {
    static Graphics::Context ContextOf(const VulkanDevice& device) { return device.graphicsContext(); }
};

}

namespace {

using AgcDriver::DriverDetail::DrawPreparer;
using AgcDriver::Graphics::ColorTargetLayout;
using AgcDriver::Graphics::ColorTileMode;
using AgcDriver::Graphics::DrawAhead;
using AgcDriver::Graphics::DrawAheadMiss;
using AgcDriver::Graphics::Require;
using AgcDriver::Graphics::ShaderResources;
using ShaderRecompiler::ShaderStage;

constexpr std::uint32_t Width = 64;
constexpr std::uint32_t Height = 64;
constexpr std::size_t BlockBytes = 65536;
constexpr std::uint32_t TexelSide = 64;
constexpr std::uint32_t Format8888Unorm = 56;
constexpr std::uint32_t Type2D = 9;

constexpr std::array<std::uint32_t, 6> VertexCode{
    0xe0382000u, 0x80000005u, 0xbf8c3f70u, 0xf80008cfu, 0x03020100u, 0xbf810000u,
};

constexpr std::array<std::uint32_t, 7> PixelCode{
    0x7e000280u,
    0xdc308000u, 0x01000000u,
    0xbf8c3f70u,
    0xf800180fu, 0x01010101u,
    0xbf810000u,
};

constexpr std::array<std::uint32_t, 12> StoringPixelCode{
    0x7e000280u,
    0xdc308000u, 0x01000000u,
    0xbf8c3f70u,
    0xdc708008u, 0x00000100u,
    0xbf8c3f70u,
    0xf800180fu, 0x01010101u,
    0xbf810000u,
    0xbf810000u,
    0xbf810000u,
};

constexpr std::array<std::uint32_t, 17> SampledPixelCode{
    0xbe94047eu, 0xbefe0a7eu,
    0x100000ffu, 0x3c800000u,
    0x100202ffu, 0x3c800000u,
    0xf0800f08u, 0x00610200u,
    0x7e0c0280u,
    0xdc308000u, 0x07000006u,
    0xbf8c3f70u,
    0x87fe147eu,
    0x100e0f02u,
    0xf800180fu, 0x07070707u,
    0xbf810000u,
};

constexpr std::array<std::uint32_t, 7> BufferPixelCode{
    0x7e000280u,
    0xe0302000u, 0x80010100u,
    0xbf8c3f70u,
    0xf800180fu, 0x01010101u,
    0xbf810000u,
};

constexpr std::array<std::uint32_t, 7> FarBufferPixelCode{
    0x7e0002c0u,
    0xe0302000u, 0x80010100u,
    0xbf8c3f70u,
    0xf800180fu, 0x01010101u,
    0xbf810000u,
};

constexpr std::array<std::array<float, 4>, 3> Triangle{{
    {-1.0f, -1.0f, 0.5f, 1.0f}, {3.0f, -1.0f, 0.5f, 1.0f}, {-1.0f, 3.0f, 0.5f, 1.0f}
}};

const ColorTargetLayout TargetLayout(Width, Height, ColorTileMode::RenderTarget, 4);

std::uint64_t AddressOf(const void* data) {
    return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(data));
}

std::array<std::uint32_t, 12> SampledResources(std::uint64_t texels) {
    return {
        static_cast<std::uint32_t>(texels >> 8u),
        static_cast<std::uint32_t>((texels >> 40u) & 0xffu) | (Format8888Unorm << 20u) | (((TexelSide - 1u) & 3u) << 30u),
        ((TexelSide - 1u) >> 2u) | ((TexelSide - 1u) << 14u),
        0xfacu | (Type2D << 28u),
        0u, 0u, 0u, 0u,
        0u, 0xfffu << 12u, 1u << 26u, 0u,
    };
}

class Pages {
public:
    explicit Pages(std::size_t bytes) : bytes(bytes) {
#ifdef _WIN32
        if (watched) {
            data = static_cast<std::uint8_t*>(GuestArena::GuestArenaAllocate_nid_postfix(bytes, BlockBytes));
            if (data != nullptr) GuestArena::GuestArenaCommit_nid_postfix(data, bytes, PAGE_READWRITE, bytes);
        } else {
            data = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
        }
#else
        if (watched) {
            void* mapped = mmap(nullptr, bytes + BlockBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            Require(mapped != MAP_FAILED, "draw prepare: cannot map guest pages");
            const auto begin = reinterpret_cast<std::uintptr_t>(mapped);
            const auto aligned = (begin + BlockBytes - 1) & ~(static_cast<std::uintptr_t>(BlockBytes) - 1);
            if (aligned != begin) munmap(mapped, aligned - begin);
            if (aligned + bytes != begin + bytes + BlockBytes) munmap(reinterpret_cast<void*>(aligned + bytes), begin + BlockBytes - aligned);
            data = reinterpret_cast<std::uint8_t*>(aligned);
            GuestWriteWatch::GuestWriteWatchRegister_nid_postfix(data, bytes);
        } else {
            data = static_cast<std::uint8_t*>(std::aligned_alloc(BlockBytes, bytes));
        }
#endif
        Require(data != nullptr, "draw prepare: cannot allocate guest pages");
        std::memset(data, 0, bytes);
    }

    ~Pages() {
        AgcDriver::Graphics::StorageTexture::FlushPending(Address(), bytes, nullptr, "test release");
        if (registered) GuestAllocations::Mutation().Remove(data);
#ifdef _WIN32
        if (watched) {
            GuestArena::GuestArenaReset_nid_postfix(data, bytes);
            GuestArena::GuestArenaRelease_nid_postfix(data, bytes);
        } else {
            VirtualFree(data, 0, MEM_RELEASE);
        }
#else
        if (watched) {
            munmap(data, bytes);
            GuestWriteWatch::GuestWriteWatchUnregister_nid_postfix(data, bytes);
        } else {
            std::free(data);
        }
#endif
    }

    Pages(const Pages&) = delete;
    Pages& operator=(const Pages&) = delete;

    void Register(bool writable) {
        Register(writable, bytes);
    }

    void Register(bool writable, std::size_t length) {
        GuestAllocations::Mutation().Add(data, length, true, writable, true);
        registered = true;
    }

    void Unregister() {
        GuestAllocations::Mutation().Remove(data);
        registered = false;
    }

    std::uint64_t Address(std::size_t offset = 0) const { return AddressOf(data + offset); }
    std::uint8_t* Data() { return data; }

private:
    std::size_t bytes;
    bool watched = AgcDriver::GuestMemory::WriteWatched();
    std::uint8_t* data = nullptr;
    bool registered = false;
};

std::vector<std::uint32_t> BufferResource(std::uint64_t address, std::uint32_t stride, std::uint32_t records) {
    return {static_cast<std::uint32_t>(address), static_cast<std::uint32_t>((address >> 32u) & 0xffffu) | (stride << 16u), records, 0x01016facu};
}

class Counted {
public:
    std::uint64_t Misses(DrawAheadMiss miss) const {
        return AgcDriver::Graphics::DrawAheadCounts().misses[static_cast<std::size_t>(miss)] - before.misses[static_cast<std::size_t>(miss)];
    }
    std::uint64_t Used() const { return AgcDriver::Graphics::DrawAheadCounts().used - before.used; }
    std::uint64_t Posted() const { return AgcDriver::Graphics::DrawAheadCounts().posted - before.posted; }
    std::uint64_t Verified() const { return AgcDriver::Graphics::DrawAheadCounts().verified - before.verified; }

    std::string Text() const {
        const auto now = AgcDriver::Graphics::DrawAheadCounts();
        std::string text = "used " + std::to_string(now.used - before.used);
        for (std::size_t index = 0; index < now.misses.size(); ++index) {
            if (now.misses[index] == before.misses[index]) continue;
            text += std::string(", ") + AgcDriver::Graphics::DrawAheadMissName(static_cast<DrawAheadMiss>(index)) + " " + std::to_string(now.misses[index] - before.misses[index]);
        }
        return text;
    }

private:
    AgcDriver::Graphics::DrawAheadTotals before = AgcDriver::Graphics::DrawAheadCounts();
};

struct Scene {
    AgcDriver::VulkanDevice& device;
    Pages pixels{TargetLayout.Bytes()};
    Pages vertices{BlockBytes};
    Pages code{BlockBytes};
    Pages constants{BlockBytes};
    std::size_t codeEnd = 0;
    std::deque<ShaderRecompiler::RecompileResult> results;
    AgcDriver::Graphics::CompiledShader vertexShader{};
    std::vector<AgcDriver::Graphics::GuestMemorySnapshot> codeSnapshots;

    struct Work {
        AgcDriver::Graphics::State state{};
        AgcDriver::Pm4::DrawParameters draw{0, static_cast<std::uint32_t>(Triangle.size()), 0, 1, 0, false};
        std::array<AgcDriver::Graphics::CompiledShader, 2> shaders{};
        std::vector<AgcDriver::Graphics::GuestMemorySnapshot> snapshots;
        bool addressBased = false;
    };

    explicit Scene(AgcDriver::VulkanDevice& device) : device(device) {
        pixels.Register(true);
        std::memcpy(vertices.Data(), Triangle.data(), sizeof(Triangle));
        vertices.Register(true);
        code.Register(false);
        constants.Register(true);
        const auto userData = BufferResource(vertices.Address(), 16u, static_cast<std::uint32_t>(BlockBytes / 16u));
        const auto address = Place(VertexCode);
        const std::array<ShaderRecompiler::MemoryRegion, 1> memory{{{address, std::as_bytes(std::span(VertexCode))}}};
        ShaderRecompiler::RecompileRequest vertex{
            {ShaderStage::Vertex, address, VertexCode, 0, {}},
            {64, 0, userData, std::nullopt, std::nullopt, ShaderRecompiler::ShaderVertexStageInfo{}, memory},
            device.Target(),
            {0, 0, 0, 64}
        };
        results.push_back(ShaderRecompiler::Recompile(vertex));
        vertexShader = {ShaderStage::Vertex, &results.back(), 0};
    }

    std::uint64_t Place(std::span<const std::uint32_t> program) {
        const auto at = codeEnd;
        Require(at + program.size_bytes() <= BlockBytes, "draw prepare: no room for another shader");
        std::memcpy(code.Data() + at, program.data(), program.size_bytes());
        codeEnd += (program.size_bytes() + 255u) & ~std::size_t{255};
        codeSnapshots.push_back({code.Address(at), std::as_bytes(std::span(reinterpret_cast<const std::uint32_t*>(code.Data() + at), program.size()))});
        return code.Address(at);
    }

    std::unique_ptr<Work> Make(std::span<const std::uint32_t> program, std::uint64_t slot, std::span<const std::uint32_t> resources = {}) {
        auto work = std::make_unique<Work>();
        const auto target = device.Target();
        ShaderRecompiler::ShaderPixelStageInfo pixel{};
        pixel.inputAddr = ShaderRecompiler::PixelInputBit(ShaderRecompiler::PixelInput::PositionX) | ShaderRecompiler::PixelInputBit(ShaderRecompiler::PixelInput::PositionY);
        pixel.posX = true;
        pixel.posY = true;
        pixel.targetOutputMode[0] = 9;
        pixel.targetExportMapping.fill(0xe4u);
        std::vector<std::uint32_t> userData{static_cast<std::uint32_t>(slot), static_cast<std::uint32_t>(slot >> 32u), 0u, 0u};
        userData.insert(userData.end(), resources.begin(), resources.end());
        const auto address = Place(program);
        const std::array<ShaderRecompiler::MemoryRegion, 1> memory{{{address, std::as_bytes(program)}}};
        const auto vertexPush = static_cast<std::uint32_t>(vertexShader.program->pushConstants.size());
        ShaderRecompiler::RecompileRequest fragment{
            {ShaderStage::Fragment, address, program, 0, {}},
            {64, 0, userData, std::nullopt, pixel, std::nullopt, memory},
            target,
            PixelPushLayout(vertexPush, target)
        };
        results.push_back(ShaderRecompiler::Recompile(fragment));
        const auto& result = results.back();
        work->addressBased = std::any_of(result.bindings.begin(), result.bindings.end(), [](const auto& binding) { return binding.role == ShaderRecompiler::DescriptorRole::BdaPagetable; });
        work->shaders = {vertexShader, {ShaderStage::Fragment, &result, PixelPushOffset(vertexPush, target)}};
        work->snapshots = {codeSnapshots.front(), codeSnapshots.back()};
        auto& state = work->state;
        state.stages = {AgcDriver::Graphics::ShaderPath::Vertex, 0u, 64u, 64u, std::nullopt, std::nullopt};
        state.color = {pixels.Address(), {Width, Height}, VK_FORMAT_R8G8B8A8_UNORM, TargetLayout.Bytes(), 0xe4u, ColorTileMode::RenderTarget};
        state.colors = {state.color};
        state.hasColorTarget = true;
        state.renderExtent = {Width, Height};
        state.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        state.viewport = {0, static_cast<float>(Height), static_cast<float>(Width), -static_cast<float>(Height), 0, 1};
        state.negativeOneToOne = false;
        state.scissor = {{0, 0}, {Width, Height}};
        state.cullMode = VK_CULL_MODE_NONE;
        state.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        state.blend.colorWriteMask = 15;
        state.blends = {state.blend};
        state.blendConstants = {};
        return work;
    }

    std::unique_ptr<Work> Address(std::size_t offset = 0) {
        auto work = Make(PixelCode, constants.Address(offset));
        Require(work->addressBased, "draw prepare: the global load does not read guest memory through the BDA table");
        return work;
    }

    std::unique_ptr<Work> Buffer(std::size_t offset = 0) {
        auto work = Make(BufferPixelCode, 0, BufferResource(constants.Address(offset), 4u, 4u));
        Require(!work->addressBased, "draw prepare: the buffer load reads guest memory through the BDA table");
        return work;
    }

    void Store(std::size_t offset, std::uint8_t value) {
        const auto level = static_cast<float>(value) / 255.0f;
        std::memcpy(constants.Data() + offset, &level, sizeof(level));
    }

    std::unique_ptr<DrawAhead> Prepare(const Work& work) {
        return device.PrepareDraw(work.state, work.draw, work.shaders, work.snapshots, std::nullopt);
    }

    std::unique_ptr<DrawAhead> Prepared(const Work& work, const char* what) {
        auto counts = std::make_unique<Counted>();
        auto made = std::async(std::launch::async, [&] { return Prepare(work); }).get();
        if (made == nullptr && counts->Misses(DrawAheadMiss::NoSpace) == 1) {
            Commit(work, nullptr);
            Wait();
            counts = std::make_unique<Counted>();
            made = std::async(std::launch::async, [&] { return Prepare(work); }).get();
        }
        Require(made != nullptr, std::string("draw prepare: ") + what + " was not prepared: " + counts->Text());
        return made;
    }

    void Commit(const Work& work, DrawAhead* ahead) {
        std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
        device.Draw(work.state, work.draw, work.shaders, work.snapshots, nullptr, nullptr, 0, nullptr, std::nullopt, ahead);
    }

    void Wait() {
        std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
        device.WaitIdle();
    }

    int Color() {
        AgcDriver::Graphics::StorageTexture::FlushPending(pixels.Address(), TargetLayout.Bytes(), nullptr, "test read-back");
        Wait();
        std::vector<std::uint8_t> texels(TargetLayout.Bytes());
        AgcDriver::GuestMemory::Read(pixels.Address(), std::as_writable_bytes(std::span(texels)), 1);
        const auto first = texels[TargetLayout.Offset(0, 0)];
        for (std::uint32_t y = 0; y < Height; ++y) {
            for (std::uint32_t x = 0; x < Width; ++x) {
                for (std::size_t channel = 0; channel < 4; ++channel) {
                    if (texels[TargetLayout.Offset(x, y) + channel] != first) return -1;
                }
            }
        }
        return first;
    }

    void Expect(int color, const std::string& what) {
        const auto drawn = Color();
        Require(drawn == color, "draw prepare: " + what + " drew " + std::to_string(drawn) + " instead of " + std::to_string(color));
    }

    void Refused(const Work& work, std::unique_ptr<DrawAhead> ahead, DrawAheadMiss miss, int color, const std::string& what) {
        const Counted counts;
        Commit(work, ahead.get());
        ahead.reset();
        Expect(color, what);
        Require(counts.Misses(miss) == 1 && counts.Used() == 0, "draw prepare: " + what + " counted " + counts.Text() + ", expected " + AgcDriver::Graphics::DrawAheadMissName(miss) + " 1");
    }

    void Used(const Work& work, std::unique_ptr<DrawAhead> ahead, int color, const std::string& what) {
        const Counted counts;
        Commit(work, ahead.get());
        ahead.reset();
        Expect(color, what);
        Require(counts.Used() == 1, "draw prepare: " + what + " was built under the GPU mutex: " + counts.Text());
        if (AgcDriver::Graphics::DrawAheadVerify()) Require(counts.Verified() == 1, "draw prepare: " + what + " was not compared with its locked build");
    }
};

std::unique_ptr<DrawAhead> Token(const std::shared_ptr<int>& token) {
    auto made = std::make_unique<DrawAhead>();
    made->resources = std::shared_ptr<ShaderResources>(token, reinterpret_cast<ShaderResources*>(token.get()));
    return made;
}

template<typename TCondition>
bool Eventually(TCondition condition) {
    const auto start = std::chrono::steady_clock::now();
    while (!condition()) {
        if (std::chrono::steady_clock::now() - start > std::chrono::seconds(20)) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

struct Gate {
    std::promise<void> opened;
    std::shared_future<void> open{opened.get_future()};
    std::atomic<bool> entered{false};
    void Pass() {
        entered = true;
        open.wait();
    }
};

void ClaimStates() {
    Gate gate;
    DrawPreparer preparer(1);
    auto slowToken = std::make_shared<int>(1);
    const std::weak_ptr<int> slow = slowToken;
    const auto running = preparer.Post([&gate, token = std::move(slowToken)]() mutable {
        gate.Pass();
        return Token(std::exchange(token, nullptr));
    });
    std::atomic<bool> lateRan{false};
    const auto late = preparer.Post([&] {
        lateRan = true;
        return std::unique_ptr<DrawAhead>{};
    });
    auto closure = std::make_shared<int>(2);
    const std::weak_ptr<int> closureAlive = closure;
    const auto ready = preparer.Post([closure = std::move(closure)] { return Token(std::make_shared<int>(*closure)); });
    Require(running != nullptr && late != nullptr && ready != nullptr, "draw prepare: the pool refused work");
    const bool entered = Eventually([&] { return gate.entered.load(); });
    const Counted counts;
    const bool lateTaken = entered && DrawPreparer::Claim(*late) == nullptr && counts.Misses(DrawAheadMiss::Late) == 1;
    const bool abandoned = entered && DrawPreparer::Claim(*running) == nullptr && counts.Misses(DrawAheadMiss::Slow) == 1;
    gate.opened.set_value();
    Require(entered, "draw prepare: the pool never ran its first job");
    Require(lateTaken, "draw prepare: a job claimed before it started was not taken from the pool: " + counts.Text());
    Require(abandoned, "draw prepare: a job still running was not abandoned: " + counts.Text());
    Require(Eventually([&] { return slow.expired(); }), "draw prepare: the result of an abandoned job was kept");
    Require(Eventually([&] { return closureAlive.expired(); }), "draw prepare: the pool kept the closure of a finished job");
    const auto made = DrawPreparer::Claim(*ready);
    Require(made != nullptr, "draw prepare: a finished job handed out nothing");
    made->settled = true;
    Require(DrawPreparer::Claim(*ready) == nullptr, "draw prepare: a finished job handed out its result twice");
    Require(!lateRan, "draw prepare: a job ran after it was claimed");
    Require(counts.Misses(DrawAheadMiss::Unused) == 0, "draw prepare: an abandoned result was counted as a draw that returned early");
}

void StopWithWork() {
    Gate gate;
    DrawPreparer preparer(1);
    std::atomic<bool> finished{false};
    static_cast<void>(preparer.Post([&] {
        gate.Pass();
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        finished = true;
        return std::unique_ptr<DrawAhead>{};
    }));
    auto token = std::make_shared<int>(3);
    const std::weak_ptr<int> queued = token;
    std::atomic<bool> queuedRan{false};
    const auto waiting = preparer.Post([&, token = std::move(token)] {
        queuedRan = true;
        return std::unique_ptr<DrawAhead>{};
    });
    const bool entered = Eventually([&] { return gate.entered.load(); });
    auto stopped = std::async(std::launch::async, [&] {
        preparer.Stop();
        return finished.load();
    });
    const bool refuses = Eventually([&] { return preparer.Post([] { return std::unique_ptr<DrawAhead>{}; }) == nullptr; });
    gate.opened.set_value();
    Require(entered, "draw prepare: the pool never ran the job to stop behind");
    Require(refuses, "draw prepare: a pool being stopped still took work");
    Require(stopped.get(), "draw prepare: Stop returned while a preparation was running");
    Require(!queuedRan && queued.expired(), "draw prepare: Stop kept or ran queued work");
    const Counted counts;
    Require(DrawPreparer::Claim(*waiting) == nullptr && counts.Misses(DrawAheadMiss::Late) == 1, "draw prepare: work dropped by Stop was not handed back to its commit");
}

void ConcurrentClaims() {
    std::atomic<int> alive{0};
    DrawPreparer preparer(4);
    const Counted counts;
    std::uint64_t posted = 0;
    std::uint64_t got = 0;
    std::uint64_t refused = 0;
    std::deque<std::pair<int, std::shared_ptr<DrawPreparer::Job>>> queue;
    const auto claim = [&] {
        const auto [value, job] = std::move(queue.front());
        queue.pop_front();
        const auto made = DrawPreparer::Claim(*job);
        if (made == nullptr) {
            ++refused;
            return;
        }
        ++got;
        made->settled = true;
        Require(made->prepareUs == value, "draw prepare: a job handed out another job's result");
    };
    for (int index = 0; index < 20000; ++index) {
        auto job = preparer.Post([&alive, index] {
            ++alive;
            auto made = Token(std::shared_ptr<int>(new int(index), [&alive](int* value) {
                --alive;
                delete value;
            }));
            made->prepareUs = index;
            if (index % 37 == 0) std::this_thread::sleep_for(std::chrono::microseconds(400));
            return made;
        });
        if (job != nullptr) {
            ++posted;
            queue.push_back({index, std::move(job)});
        }
        while (queue.size() > static_cast<std::size_t>(index % 64)) claim();
    }
    while (!queue.empty()) claim();
    preparer.Stop();
    Require(got + refused == posted && counts.Posted() == posted, "draw prepare: jobs were lost between the pool and its commits");
    Require(counts.Misses(DrawAheadMiss::Late) + counts.Misses(DrawAheadMiss::Slow) == refused, "draw prepare: the refused claims were not counted: " + counts.Text());
    Require(got != 0, "draw prepare: no concurrent claim took a result");
    Require(alive == 0, "draw prepare: " + std::to_string(alive.load()) + " results outlived their claims");
}

void PreparedWhileMutexHeld(Scene& scene) {
    for (const bool addressBased : {true, false}) {
        const std::string what = addressBased ? "an address-based draw" : "a draw with buffer descriptors";
        const auto work = addressBased ? scene.Address() : scene.Buffer();
        scene.Store(0, 90);
        scene.Used(*work, scene.Prepared(*work, what.c_str()), 90, what + " before the mutex is held");
        scene.Store(0, 200);
        std::unique_ptr<DrawAhead> made;
        {
            std::unique_lock gpu(AgcDriver::GuestMemory::GpuMutex());
            auto preparing = std::async(std::launch::async, [&] { return scene.Prepare(*work); });
            const bool free = preparing.wait_for(std::chrono::seconds(20)) == std::future_status::ready;
            gpu.unlock();
            made = preparing.get();
            Require(free, "draw prepare: the preparation of " + what + " waited for the GPU mutex");
        }
        Require(made != nullptr, "draw prepare: " + what + " was not prepared while another thread held the GPU mutex");
        scene.Used(*work, std::move(made), 200, what);
    }
}

void HostWrite(Scene& scene) {
    for (const bool addressBased : {true, false}) {
        const auto work = addressBased ? scene.Address() : scene.Buffer();
        const std::string what = std::string(addressBased ? "an address-based draw" : "a draw with buffer descriptors") + " whose constant was written after its preparation";
        for (const std::uint8_t value : {30, 60, 120, 240}) {
            scene.Store(0, 10);
            auto made = scene.Prepared(*work, what.c_str());
            scene.Store(0, value);
            scene.Used(*work, std::move(made), value, what);
        }
    }
}

void RegistryChange(Scene& scene) {
    for (const bool addressBased : {true, false}) {
        const auto work = addressBased ? scene.Address() : scene.Buffer();
        const std::string what = std::string(addressBased ? "an address-based draw" : "a draw with buffer descriptors") + " prepared before an allocation was mapped";
        scene.Store(0, 70);
        auto made = scene.Prepared(*work, what.c_str());
        Pages mapped{BlockBytes};
        mapped.Register(true);
        scene.Refused(*work, std::move(made), DrawAheadMiss::Registry, 70, what);
    }
}

void FreeWhilePrepared(Scene& scene) {
    auto extra = std::make_unique<Pages>(BlockBytes);
    extra->Register(true);
    scene.Store(0, 75);
    const auto work = scene.Address();
    auto made = scene.Prepared(*work, "a draw whose address space holds an allocation about to be freed");
    const auto start = std::chrono::steady_clock::now();
    extra->Unregister();
    const auto waited = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    Require(waited < 1000, "draw prepare: a free waited " + std::to_string(waited) + " ms for a draw that was only prepared");
    extra.reset();
    scene.Refused(*work, std::move(made), DrawAheadMiss::Registry, 75, "an address-based draw prepared before an allocation was freed");
}

void CommittedPages(Scene& scene) {
#ifdef _WIN32
    struct Reserved {
        std::uint8_t* data = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, 2 * BlockBytes, MEM_RESERVE, PAGE_READWRITE));
        ~Reserved() {
            GuestAllocations::Mutation().Remove(data);
            VirtualFree(data, 0, MEM_RELEASE);
        }
    } reserved;
    Require(reserved.data != nullptr && VirtualAlloc(reserved.data, BlockBytes, MEM_COMMIT, PAGE_READWRITE) != nullptr, "draw prepare: cannot reserve a sparse range");
    GuestAllocations::Mutation().Add(reserved.data, 2 * BlockBytes, true, true, true);
    const auto work = scene.Make(FarBufferPixelCode, 0, BufferResource(AddressOf(reserved.data), 1024u, static_cast<std::uint32_t>(2 * BlockBytes / 1024u)));
    Require(!work->addressBased, "draw prepare: the sparse buffer load reads guest memory through the BDA table");
    auto made = scene.Prepared(*work, "a draw over a partly committed buffer");
    Require(VirtualAlloc(reserved.data + BlockBytes, BlockBytes, MEM_COMMIT, PAGE_READWRITE) != nullptr, "draw prepare: cannot commit the rest of a sparse range");
    const auto level = 170.0f / 255.0f;
    std::memcpy(reserved.data + BlockBytes, &level, sizeof(level));
    scene.Refused(*work, std::move(made), DrawAheadMiss::Pages, 170, "a draw prepared before the guest committed the pages it reads");
    scene.Wait();
#else
    static_cast<void>(scene);
#endif
}

void ChangedInputs(Scene& scene) {
    scene.Store(0, 45);
    scene.Store(256, 145);
    const auto first = scene.Buffer(0);
    const auto second = scene.Buffer(256);
    scene.Refused(*second, scene.Prepared(*first, "the draw whose preparation goes to another draw"), DrawAheadMiss::Inputs, 145, "a draw handed the preparation of another draw");
}

void StoreBeforeRead(Scene& scene) {
    for (const bool addressBased : {true, false}) {
        const std::string what = std::string(addressBased ? "an address-based draw" : "a draw with buffer descriptors") + " prepared before the draw that stores its constant was committed";
        scene.Store(0, 190);
        scene.Store(8, 20);
        const auto storing = scene.Make(StoringPixelCode, scene.constants.Address());
        Require(storing->addressBased, "draw prepare: the storing shader does not use the BDA table");
        const auto reading = addressBased ? scene.Address(8) : scene.Buffer(8);
        auto store = scene.Prepared(*storing, "an address-based draw that stores");
        auto read = scene.Prepared(*reading, what.c_str());
        const Counted counts;
        scene.Commit(*storing, store.get());
        scene.Commit(*reading, read.get());
        scene.Expect(190, what);
        Require(counts.Used() == 2, "draw prepare: " + what + " or its writer was built under the GPU mutex: " + counts.Text());
    }
}

void SampledTexture(Scene& scene) {
    Pages texels{BlockBytes};
    texels.Register(true);
    std::memset(texels.Data(), 255, BlockBytes);
    scene.Store(0, 150);
    const auto resources = SampledResources(texels.Address());
    const auto work = scene.Make(SampledPixelCode, scene.constants.Address(), resources);
    scene.Used(*work, scene.Prepared(*work, "a draw that samples a texture"), 150, "a draw that samples a texture");
    auto made = scene.Prepared(*work, "a draw whose texture is about to be written");
    std::memset(texels.Data(), 128, BlockBytes);
    scene.Used(*work, std::move(made), 75, "a draw whose texture was written after its preparation");
    made = scene.Prepared(*work, "a draw whose texture is about to be dropped");
    {
        std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
        scene.device.WaitIdle();
        AgcDriver::Graphics::ClearCachedTextures(AgcDriver::VulkanDeviceTestAccess::ContextOf(scene.device).device);
    }
    scene.Used(*work, std::move(made), 75, "a draw whose cached texture was dropped after its preparation");
}

void ReturnedEarly(Scene& scene) {
    scene.Store(0, 55);
    const auto work = scene.Address();
    const Counted counts;
    static_cast<void>(scene.Prepared(*work, "a draw that is never committed"));
    Require(counts.Misses(DrawAheadMiss::Unused) == 1, "draw prepare: a preparation that no draw took was not counted: " + counts.Text());
    const auto made = scene.Prepared(*work, "a draw committed twice");
    scene.Commit(*work, made.get());
    scene.Store(0, 65);
    scene.Commit(*work, made.get());
    scene.Expect(65, "a second draw handed a used preparation");
    Require(counts.Used() == 1, "draw prepare: a preparation was used twice: " + counts.Text());
}

void ConcurrentDraws(Scene& scene) {
    std::vector<std::unique_ptr<Scene::Work>> works;
    for (std::size_t index = 0; index < 8; ++index) works.push_back(index % 2 == 0 ? scene.Address(index * 256) : scene.Buffer(index * 256));
    DrawPreparer preparer(4);
    std::atomic<bool> stop{false};
    struct Joined {
        std::atomic<bool>& stop;
        std::thread thread;
        ~Joined() {
            stop = true;
            thread.join();
        }
    } joined{stop, std::thread([&stop] {
        while (!stop) {
            Pages mapped{BlockBytes};
            mapped.Register(true);
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
            mapped.Unregister();
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
        }
    })};
    const Counted counts;
    for (int round = 0; round < 60; ++round) {
        std::array<std::shared_ptr<DrawPreparer::Job>, 8> jobs;
        for (std::size_t index = 0; index < works.size(); ++index) jobs[index] = preparer.Post([&scene, work = works[index].get()] { return scene.Prepare(*work); });
        for (std::size_t index = 0; index < works.size(); ++index) {
            const auto value = static_cast<std::uint8_t>(20 + (round * 8 + static_cast<int>(index)) % 200);
            scene.Store(index * 256, value);
            const auto made = jobs[index] != nullptr ? DrawPreparer::Claim(*jobs[index]) : nullptr;
            scene.Commit(*works[index], made.get());
            if (index == static_cast<std::size_t>(round) % works.size() || index + 1 == works.size()) scene.Expect(value, "draw " + std::to_string(index) + " of concurrent round " + std::to_string(round));
        }
    }
    Require(counts.Used() != 0, "draw prepare: no concurrently prepared draw was used: " + counts.Text());
    std::puts(("draw prepare: concurrent draws: " + counts.Text()).c_str());
}

void OtherRecorder(Scene& scene) {
    scene.Store(0, 85);
    const auto work = scene.Address();
    auto made = scene.Prepared(*work, "the draw before another recorder became active");
    scene.Wait();
    const auto other = OpenVulkanTestDevice();
    Require(other != nullptr, "draw prepare: no second device");
    std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
    const auto miss = made->resources->CommitDraw(work->shaders);
    made->settled = true;
    made.reset();
    Require(miss == DrawAheadMiss::Recorder, "draw prepare: a draw prepared for one recorder was committed to another");
}

void ReadLogged(Scene& scene) {
    scene.Store(0, 40);
    scene.Store(8, 50);
    scene.Store(16, 60);
    AgcDriver::GuestMemory::ReadLog log;
    {
        const AgcDriver::GuestMemory::ReadLogScope logged(log);
        std::array<std::byte, 4> word{};
        AgcDriver::GuestMemory::Read(scene.constants.Address(8), word);
        std::array<std::byte, 4> expected{};
        std::memcpy(expected.data(), scene.constants.Data() + 16, expected.size());
        Require(AgcDriver::GuestMemory::EqualsCommitted(scene.constants.Address(16), expected), "draw prepare: a comparison of unchanged guest memory failed");
        static_cast<void>(AgcDriver::GuestMemory::ReadLabel(scene.constants.Address(0), 4));
    }
    Require(log.reads.size() == 3 && !log.overflowed, "draw prepare: the read log kept " + std::to_string(log.reads.size()) + " of 3 reads");
    Require(AgcDriver::GuestMemory::ReadLogCurrent(log), "draw prepare: an unchanged read set was reported as written");
    scene.Store(16, 61);
    Require(!AgcDriver::GuestMemory::ReadLogCurrent(log), "draw prepare: a host write over a compared range was not seen");
    scene.Store(16, 60);
    Require(AgcDriver::GuestMemory::ReadLogCurrent(log), "draw prepare: a restored range was reported as written");
    const auto storing = scene.Make(StoringPixelCode, scene.constants.Address());
    {
        std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
        scene.device.Draw(storing->state, storing->draw, storing->shaders, storing->snapshots, nullptr, nullptr, 0, nullptr, std::nullopt, nullptr);
    }
    scene.Expect(40, "the draw that stores over a logged read");
    std::array<std::byte, 4> stored{};
    AgcDriver::GuestMemory::Read(scene.constants.Address(8), stored);
    Require(!AgcDriver::GuestMemory::ReadLogCurrent(log), "draw prepare: a GPU store over a logged read was not seen after it ran");
    AgcDriver::GuestMemory::ReadLog large;
    {
        const AgcDriver::GuestMemory::ReadLogScope logged(large);
        std::vector<std::byte> bytes(BlockBytes);
        for (int read = 0; read < 5; ++read) AgcDriver::GuestMemory::Read(scene.constants.Address(), bytes);
    }
    Require(large.overflowed && large.reads.empty(), "draw prepare: a read set over the limit was kept");
}

struct NamedCase {
    const char* name;
    void (*run)(Scene&);
};

constexpr std::array<NamedCase, 12> Cases{{
    {"mutex-held", PreparedWhileMutexHeld},
    {"host-write", HostWrite},
    {"registry", RegistryChange},
    {"free", FreeWhilePrepared},
    {"pages", CommittedPages},
    {"inputs", ChangedInputs},
    {"store-before-read", StoreBeforeRead},
    {"sampled-texture", SampledTexture},
    {"returned-early", ReturnedEarly},
    {"concurrent", ConcurrentDraws},
    {"recorder", OtherRecorder},
    {"read-log", ReadLogged},
}};

}

int main(int argc, char** argv) {
    try {
#ifdef _WIN32
        _putenv_s("APS5_NO_DRAW_RESOURCE_CACHE", "1");
#else
        setenv("APS5_NO_DRAW_RESOURCE_CACHE", "1", 1);
#endif
        const std::string only = argc > 1 ? argv[1] : "";
        if (only.empty() || only == "pool") {
            ClaimStates();
            StopWithWork();
            ConcurrentClaims();
        }
        if (only == "pool") return 0;
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        {
            Scene scene(*device);
            bool ran = false;
            for (const auto& entry : Cases) {
                if (!only.empty() && only != entry.name) continue;
                entry.run(scene);
                ran = true;
            }
            Require(ran, "draw prepare: no case is named " + only);
        }
        std::puts("draw prepare tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
