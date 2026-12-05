#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/BindlessTable.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Draw.hpp"
#include "prx/libSceAgcDriver/Graphics/include/PassHazards.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/RuntimeSwitches.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Texture.hpp"
#include "prx/libSceAgcDriver/Graphics/include/TextureService.hpp"
#include "DepthFastClearHarness.hpp"
#include "VulkanTestDevice.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace AgcDriver {

struct VulkanDeviceTestAccess {
    static Graphics::Context ContextOf(const VulkanDevice& device) { return device.graphicsContext(); }
};

}

namespace {

using namespace AgcDriver::Graphics;
using DepthFastClearHarness::Compile;
using DepthFastClearHarness::Height;
using DepthFastClearHarness::Shaders;
using DepthFastClearHarness::Triangles;
using DepthFastClearHarness::Width;
using ShaderRecompiler::ShaderStage;

constexpr std::size_t SurfaceBytes = 65536;
constexpr std::size_t ColorBytes = static_cast<std::size_t>(Width) * Height * 4u;

class Surface {
public:
    std::span<std::byte> Bytes() {
        void* pointer = storage.data();
        std::size_t space = storage.size();
        auto* aligned = static_cast<std::byte*>(std::align(SurfaceBytes, SurfaceBytes, pointer, space));
        Require(aligned != nullptr, "keep render pass heap: cannot align the surface backing");
        return {aligned, SurfaceBytes};
    }

    std::uint64_t Address() { return reinterpret_cast<std::uintptr_t>(Bytes().data()); }

private:
    std::array<std::byte, SurfaceBytes * 2> storage{};
};

Surface Target{};
Surface Other{};
Surface Depth{};

enum class Sample : std::uint32_t { Other = 0x101u, Target = 0x102u, TargetMip1 = 0x103u, Count = 3u };

struct alignas(4096) Tables {
    std::array<std::array<std::uint32_t, 8>, static_cast<std::size_t>(Sample::Count)> records{};
};

Tables GuestTables{};

void Expect(bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error("keep render pass heap: " + what);
}

class Memory final : public BindlessMemory {
public:
    bool Read(std::uint64_t address, std::span<std::uint32_t> words) override {
        std::memcpy(words.data(), reinterpret_cast<const void*>(address), words.size_bytes());
        return true;
    }
    std::uint64_t Collect(std::uint64_t, std::size_t) override { return 1u; }
    bool Unchanged(std::uint64_t, std::size_t, std::uint64_t) override { return true; }
    std::uint64_t MappingSerial() override { return 0u; }
    bool Mapped(std::uint64_t, std::size_t) override { return true; }
};

class Resolver final : public BindlessResolver {
public:
    BindlessPrepared Prepare(const DeviceImageKeys::Key& key) override {
        const auto sample = static_cast<Sample>(key[0]);
        Require(sample == Sample::Other || sample == Sample::Target || sample == Sample::TargetMip1, "keep render pass heap: the T# names no test surface");
        BindlessPrepared prepared;
        prepared.address = sample == Sample::Other ? Other.Address() : Target.Address();
        prepared.bytes = TextureService::PageBytes;
        prepared.generation = 1u;
        prepared.state = std::make_shared<Sample>(sample);
        return prepared;
    }
    BindlessResolution Commit(const BindlessPrepared& prepared) override {
        BindlessResolution resolution;
        resolution.value = DeviceImageValue{0u, 1u, 0u, 0u};
        resolution.owner = prepared.state;
        resolution.address = prepared.address;
        resolution.bytes = prepared.bytes;
        resolution.mapping = prepared.mapping;
        resolution.generation = prepared.generation;
        return resolution;
    }
    bool Current(const BindlessResolution&) override { return true; }
    std::optional<PassSampled> ViewedImage(const BindlessResolution& resolution) override {
        if (resolution.owner == nullptr) return PassSampled{};
        switch (*std::static_pointer_cast<Sample>(resolution.owner)) {
        case Sample::Other: return PassSampled{otherImage, 0u, 1u, 0u, 1u};
        case Sample::Target: return PassSampled{targetImage, 0u, 1u, 0u, 1u};
        case Sample::TargetMip1: return PassSampled{targetImage, 1u, 1u, 0u, 1u};
        case Sample::Count: break;
        }
        return std::nullopt;
    }

    VkImage targetImage = VK_NULL_HANDLE;
    VkImage otherImage = VK_NULL_HANDLE;
};

void Draw(const Context& context, AgcDriver::VulkanDevice& device, const Shaders& compiled, const ShaderRecompiler::RecompileResult& pixel, std::uint64_t color) {
    const std::array<CompiledShader, 2> shaders{{
        {ShaderStage::Vertex, &compiled.vertex, 0},
        {ShaderStage::Fragment, &pixel, PixelPushOffset(compiled.vertexPush, device.Target())}
    }};
    State state{};
    state.stages = {ShaderPath::Vertex, 0u, 32u, 32u, std::nullopt, std::nullopt};
    state.color = {color, {Width, Height}, VK_FORMAT_R8G8B8A8_UNORM, ColorBytes, 0xe4u};
    state.color.surfaceAddress = state.color.address;
    state.color.surfaceExtent = state.color.extent;
    state.color.tileMode = ColorTileMode::RenderTarget;
    state.colors = {state.color};
    state.hasColorTarget = true;
    state.depth = DepthTarget{Depth.Address(), 0, {Width, Height}, VK_FORMAT_D32_SFLOAT, 1.0f, 0, 0, false, 1};
    state.depthTest = true;
    state.depthWrite = true;
    state.depthCompare = VK_COMPARE_OP_LESS;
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
    const AgcDriver::Pm4::DrawParameters draw{0, static_cast<std::uint32_t>(Triangles().size()), 0, 1, 0, false};
    AgcDriver::Graphics::Draw(context, state, draw, shaders);
}

BindlessTableRegistration Registration(Sample sample) {
    auto& record = GuestTables.records[static_cast<std::size_t>(sample) - static_cast<std::size_t>(Sample::Other)];
    record.fill(0u);
    record[0] = static_cast<std::uint32_t>(sample);
    BindlessTableRegistration registration;
    registration.base = reinterpret_cast<std::uintptr_t>(record.data());
    registration.records = 1u;
    registration.stride = 32u;
    registration.dwords = 8u;
    registration.uses = {BindlessUse{1u, ShaderRecompiler::BindlessImageAbi::NoSamplerClass, {}}};
    return registration;
}

struct Outcome {
    bool continued = false;
    bool forced = false;
};

struct Fixture {
    const Context& context;
    AgcDriver::VulkanDevice& device;
    const Shaders& shaders;
    Recorder& recorder;
    TextureService& service;
    std::vector<std::uint64_t> ids;

    Outcome Measure(const ShaderRecompiler::RecompileResult& heapPixel) {
        Draw(context, device, shaders, shaders.pixel, Target.Address());
        Expect(recorder.RenderPassOpen(), "a draw left no render pass open");
        const auto before = DrawPassTotals()[0];
        const auto breaksBefore = DrawPassBreaks();
        Draw(context, device, shaders, heapPixel, Target.Address());
        const auto after = DrawPassTotals()[0];
        const auto breaksAfter = DrawPassBreaks();
        Outcome outcome;
        outcome.continued = after.passesContinued == before.passesContinued + 1 && after.passesBegun == before.passesBegun;
        outcome.forced = breaksAfter[static_cast<std::size_t>(PassBreak::Forced)] != breaksBefore[static_cast<std::size_t>(PassBreak::Forced)];
        return outcome;
    }

    void BeginBatch() {
        service.Serve(ids, recorder);
        Expect(!recorder.RenderPassOpen(), "serving the tables before the first draw left a render pass open");
    }

    void EndBatch() {
        recorder.Submit();
        recorder.Sync();
    }
};

ShaderRecompiler::RecompileResult HeapPixel(const Shaders& shaders, const BindlessTableRegistration& registration) {
    auto pixel = shaders.pixel;
    pixel.bindlessHeap = true;
    pixel.bindlessTables = {registration};
    return pixel;
}

}

int main() {
    try {
#ifdef _WIN32
        _putenv_s("APS5_BINDLESS_IMAGES", "1");
        _putenv_s("APS5_PROFILE_DRAW", "1");
#else
        setenv("APS5_BINDLESS_IMAGES", "1", 1);
        setenv("APS5_PROFILE_DRAW", "1", 1);
#endif
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        const auto base = AgcDriver::VulkanDeviceTestAccess::ContextOf(*device);
        if (base.bindlessTable == nullptr || !device->BindlessImagesEnabled()) {
            std::puts("skipped, the device has no bindless descriptor heap");
            return VulkanTestSkipped;
        }
        const auto shaders = Compile(*device);
        const auto otherTable = Registration(Sample::Other);
        const auto targetTable = Registration(Sample::Target);
        const auto mipTable = Registration(Sample::TargetMip1);
        const auto sampleOther = HeapPixel(shaders, otherTable);
        const auto sampleTarget = HeapPixel(shaders, targetTable);
        const auto sampleTargetMip1 = HeapPixel(shaders, mipTable);
        device->WaitIdle();
        auto resolver = std::make_shared<Resolver>();
        TextureService::Options options;
        options.worker = false;
        TextureService service(*base.bindlessTable, resolver, std::make_shared<Memory>(), options);
        auto context = base;
        context.textureService = &service;
        std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
        Recorder recorder(context);
        recorder.Activate();
        Draw(context, *device, shaders, shaders.pixel, Other.Address());
        Draw(context, *device, shaders, shaders.pixel, Target.Address());
        recorder.Submit();
        recorder.Sync();
        const auto otherImage = StorageTexture::FindLiveAt(Other.Address());
        const auto targetImage = StorageTexture::FindLiveAt(Target.Address());
        Expect(otherImage != nullptr && targetImage != nullptr && otherImage->Image() != targetImage->Image(), "the two color targets are not held by two live storage images");
        resolver->otherImage = otherImage->Image();
        resolver->targetImage = targetImage->Image();
        Fixture fixture{context, *device, shaders, recorder, service, {}};
        for (const auto* table : {&otherTable, &targetTable, &mipTable}) fixture.ids.push_back(service.Register(*table));
        for (int repeat = 0; repeat < 2; ++repeat) {
            const auto at = ", round " + std::to_string(repeat + 1);
            for (const bool keep : {false, true}) {
                RuntimeSwitches::Assign(RuntimeSwitch::KeepRenderPass, keep);
                fixture.BeginBatch();
                const auto other = fixture.Measure(sampleOther);
                const auto mip = fixture.Measure(sampleTargetMip1);
                const auto target = fixture.Measure(sampleTarget);
                fixture.EndBatch();
                const auto served = service.ServedImages(fixture.ids);
                Expect(served.has_value() && served->size() == 3u, "the served tables do not name the three viewed subresources" + at);
                if (!keep) {
                    Expect(!other.continued && !mip.continued && !target.continued, "with the switch off a bindless heap draw continued the open pass" + at);
                    continue;
                }
                Expect(other.continued, "with the switch on a heap draw whose slots view only a surface outside the pass did not continue the open pass" + at);
                Expect(mip.continued, "with the switch on a heap draw whose slots view only a mip of the target the pass does not render did not continue the open pass" + at);
                Expect(!target.continued && target.forced, "with the switch on a heap draw whose slots view the mip the pass renders continued the pass or broke it for another reason than forced" + at);
            }
        }
        std::uint64_t nextInterface = 1000u;
        const auto fresh = [&](Sample sample) {
            auto registration = Registration(sample);
            registration.uses = {BindlessUse{nextInterface++, ShaderRecompiler::BindlessImageAbi::NoSamplerClass, {}}};
            return HeapPixel(shaders, registration);
        };
        const auto heapDraw = [&](const ShaderRecompiler::RecompileResult& pixel) {
            const auto before = DrawPassTotals()[0];
            const auto breaksBefore = DrawPassBreaks();
            const auto slotsBefore = base.bindlessTable->Totals().slotPublications;
            Draw(context, *device, shaders, pixel, Target.Address());
            const auto after = DrawPassTotals()[0];
            const auto breaksAfter = DrawPassBreaks();
            struct Published {
                bool continued;
                bool forced;
                bool command;
                std::uint64_t slots;
            };
            return Published{after.passesContinued == before.passesContinued + 1 && after.passesBegun == before.passesBegun, breaksAfter[static_cast<std::size_t>(PassBreak::Forced)] != breaksBefore[static_cast<std::size_t>(PassBreak::Forced)], breaksAfter[static_cast<std::size_t>(PassBreak::Command)] != breaksBefore[static_cast<std::size_t>(PassBreak::Command)], base.bindlessTable->Totals().slotPublications - slotsBefore};
        };
        for (int repeat = 0; repeat < 2; ++repeat) {
            const auto at = ", publication round " + std::to_string(repeat + 1);
            for (const bool keep : {false, true}) {
                RuntimeSwitches::Assign(RuntimeSwitch::KeepRenderPass, keep);
                const auto newOther = fresh(Sample::Other);
                const auto newTarget = fresh(Sample::Target);
                const auto newLate = fresh(Sample::Other);
                fixture.BeginBatch();
                const auto opened = heapDraw(sampleOther);
                Expect(!opened.continued, "the first heap draw of a batch continued a pass" + at);
                const auto inserted = heapDraw(newOther);
                const auto refused = heapDraw(newTarget);
                fixture.EndBatch();
                fixture.BeginBatch();
                Draw(context, *device, shaders, shaders.pixel, Target.Address());
                const auto unslotted = heapDraw(newLate);
                fixture.EndBatch();
                if (!keep) {
                    Expect(!inserted.continued && inserted.command && inserted.slots == 0u, "with the switch off a heap draw whose publication inserted an entry continued the open pass or broke it for another reason than the command" + at);
                    Expect(refused.slots == 0u && unslotted.slots == 0u && !unslotted.continued, "with the switch off a publication went into a slot ahead of the pass" + at);
                    continue;
                }
                Expect(inserted.continued && inserted.slots == 1u, "with the switch on a publication that only inserts an entry viewing a surface outside the pass was not recorded ahead of the pass begun by a heap draw, or the draw did not continue it" + at);
                Expect(!refused.continued && refused.command && !refused.forced && refused.slots == 0u, "with the switch on a publication inserting an entry that views the mip the pass renders was recorded ahead of the pass or did not end it" + at);
                Expect(!unslotted.continued && unslotted.command && unslotted.slots == 0u, "with the switch on a publication during a pass begun by a draw that samples no heap went into a slot or kept the pass" + at);
            }
        }
        RuntimeSwitches::Assign(RuntimeSwitch::KeepRenderPass, false);
        std::puts("keep render pass heap: under APS5_KEEP_RENDER_PASS a heap draw sampling a surface or mip outside the pass continues it; sampling the rendered mip breaks it");
        std::puts("keep render pass heap: under APS5_KEEP_RENDER_PASS a publication that only inserts entries viewing surfaces outside the pass goes into the slot ahead of a pass begun by a heap draw and keeps it");
        std::puts("keep render pass heap tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        try { RuntimeSwitches::Assign(RuntimeSwitch::KeepRenderPass, false); } catch (...) {}
        return 1;
    }
}
