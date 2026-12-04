#include "prx/libSceAgcDriver/Execution/include/Driver/Memory/DrawWriteRanges.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Dispatch/QueuedDispatches.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ColorTargetLayout.hpp"
#include "prx/libSceAgcDriver/Graphics/include/DccMetadata.hpp"
#include "prx/libSceAgcDriver/Graphics/include/DepthSurface.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestTextureResource.hpp"
#include "prx/libSceAgcDriver/Graphics/include/SpirvStoreProof.hpp"
#include "prx/libSceAgcDriver/Graphics/include/TextureTiling.hpp"
#include "BdaAbi.hpp"
#include "Recompiler.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Range = std::pair<std::uint64_t, std::uint64_t>;
using Ranges = std::vector<Range>;

void Require(bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error("draw write ranges: " + what);
}

bool Contains(const Ranges& ranges, std::uint64_t begin, std::uint64_t end) {
    return std::any_of(ranges.begin(), ranges.end(), [&](const Range& range) { return range.first <= begin && end <= range.second; });
}

bool Touches(const Ranges& ranges, std::uint64_t begin, std::uint64_t end) {
    return std::any_of(ranges.begin(), ranges.end(), [&](const Range& range) { return range.first < end && begin < range.second; });
}

std::array<std::uint32_t, 8> ImageWords(std::uint64_t base, std::uint32_t width, std::uint32_t height) {
    std::array<std::uint32_t, 8> words{};
    const auto base40 = base >> 8u;
    words[0] = static_cast<std::uint32_t>(base40);
    words[1] = static_cast<std::uint32_t>((base40 >> 32u) & 0xffu) | (56u << 20u) | (((width - 1u) & 0x3u) << 30u);
    words[2] = ((width - 1u) >> 2u) | ((height - 1u) << 14u);
    words[3] = 4u | (5u << 3u) | (6u << 6u) | (7u << 9u) | (9u << 28u);
    return words;
}

}

int main() {
    try {
        using AgcDriver::DriverDetail::DrawWriteRanges;
        constexpr std::uint64_t written = 0x100000000ull;
        constexpr std::uint64_t readOnly = 0x200000000ull;
        ShaderRecompiler::RecompileResult program;
        ShaderRecompiler::DescriptorBinding images;
        images.kind = ShaderRecompiler::DescriptorKind::StorageImage;
        images.role = ShaderRecompiler::DescriptorRole::GuestImages;
        images.count = 2;
        for (const auto base : {written, readOnly}) {
            const auto words = ImageWords(base, 256, 128);
            images.guestDescriptor.insert(images.guestDescriptor.end(), words.begin(), words.end());
        }
        images.imageWritten = {true, false};
        program.bindings.push_back(images);
        const std::array<AgcDriver::Graphics::CompiledShader, 1> stages{{{ShaderRecompiler::ShaderStage::Fragment, &program, 0}}};
        AgcDriver::Graphics::State state{};
        const auto resource = AgcDriver::Graphics::DecodeTextureResource(std::span<const std::uint32_t>(images.guestDescriptor).subspan(0, 8));
        const auto surfaceBytes = AgcDriver::Graphics::DescribeSurface(resource).guestBytes;
        Require(resource.baseAddress == written && surfaceBytes >= 256u * 128u * 4u, "the test T# does not decode as meant");
        for (const bool exact : {false, true}) {
            const auto ranges = DrawWriteRanges(state, stages, exact);
            Require(Contains(ranges, written, written + surfaceBytes), "a storage image the draw stores to is not a write range");
            Require(!Touches(ranges, readOnly, readOnly + surfaceBytes), "a storage image the draw only reads is a write range");
        }
        program.bindings[0].imageWritten.clear();
        Require(Contains(DrawWriteRanges(state, stages, true), readOnly, readOnly + surfaceBytes), "an image without written flags is not a write range");
        auto nullImage = ImageWords(0, 256, 128);
        nullImage[0] = 0;
        nullImage[1] &= ~0xffu;
        std::copy(nullImage.begin(), nullImage.end(), program.bindings[0].guestDescriptor.begin() + 8);
        program.bindings[0].imageWritten = {true, true};
        for (const bool exact : {false, true}) {
            const auto ranges = DrawWriteRanges(state, stages, exact);
            Require(Contains(ranges, written, written + surfaceBytes), "a written image next to a null one is not a write range");
            Require(!Touches(ranges, 0, surfaceBytes), "a null storage image is a write range");
        }
        bool bounded = false;
        const auto dispatchRanges = AgcDriver::DriverDetail::DispatchWriteRanges(program, bounded);
        Require(bounded, "a dispatch whose written images are a real one and a null one is not bounded");
        Require(Contains(dispatchRanges, written, written + surfaceBytes), "a written image next to a null one is not a dispatch write range");
        Require(!Touches(dispatchRanges, 0, surfaceBytes), "a null storage image is a dispatch write range");
        auto typeZero = ImageWords(0x500000000ull, 256, 128);
        typeZero[3] &= 0x0fffffffu;
        auto typeOne = typeZero;
        typeOne[3] |= 1u << 28u;
        const std::array<std::uint32_t, 8> reported{0x04efd000u, 0x00040011u, 0x00017a00u, 0x00005204u, 0x0af00000u, 0u, 0x00000612u, 0x00fff000u};
        for (const auto& [words, base] : {std::pair{typeZero, 0x500000000ull}, std::pair{typeOne, 0x500000000ull}, std::pair{reported, 0x1104efd00000ull}}) {
            std::copy(words.begin(), words.end(), program.bindings[0].guestDescriptor.begin() + 8);
            for (const bool exact : {false, true}) {
                const auto ranges = DrawWriteRanges(state, stages, exact);
                Require(Contains(ranges, written, written + surfaceBytes), "a written image next to a TYPE 0 or 1 one is not a write range");
                Require(!Touches(ranges, base, base + surfaceBytes), "a TYPE 0 or 1 storage image is a write range");
            }
            bool typedBounded = false;
            const auto typedRanges = AgcDriver::DriverDetail::DispatchWriteRanges(program, typedBounded);
            Require(typedBounded && Contains(typedRanges, written, written + surfaceBytes), "a dispatch whose written images are a real one and a TYPE 0 or 1 one lost the real one");
            Require(!Touches(typedRanges, base, base + surfaceBytes), "a TYPE 0 or 1 storage image is a dispatch write range");
        }
        const auto withBinding = [&](ShaderRecompiler::DescriptorRole role) {
            auto result = program;
            result.bdaAbiVersion = ShaderRecompiler::BdaAbi::Version;
            ShaderRecompiler::DescriptorBinding binding;
            binding.kind = ShaderRecompiler::DescriptorKind::StorageBuffer;
            binding.role = role;
            binding.count = 1;
            result.bindings.push_back(binding);
            return result;
        };
        auto faultOnly = withBinding(ShaderRecompiler::DescriptorRole::FaultBuffer);
        const auto faultRanges = AgcDriver::DriverDetail::DispatchWriteRanges(faultOnly, bounded);
        Require(bounded, "a dispatch with a fault buffer and no address table is not bounded");
        Require(Contains(faultRanges, written, written + surfaceBytes), "a fault-buffer dispatch lost its written image");
        auto readingTable = withBinding(ShaderRecompiler::DescriptorRole::FaultBuffer);
        readingTable.bindings.push_back(withBinding(ShaderRecompiler::DescriptorRole::BdaPagetable).bindings.back());
        readingTable.bdaWrites = false;
        readingTable.spirv = std::vector<std::uint32_t>{0x07230203u, 0x00010300u, 0u, 1u, 0u};
        static_cast<void>(AgcDriver::DriverDetail::DispatchWriteRanges(readingTable, bounded));
        Require(bounded, "a dispatch that only reads through its address table is not bounded");
        auto storingTable = readingTable;
        storingTable.bdaWrites = true;
        static_cast<void>(AgcDriver::DriverDetail::DispatchWriteRanges(storingTable, bounded));
        Require(bounded == AgcDriver::Graphics::StoreProofEnabled(), "a dispatch that stores through its address table is bounded, or one whose module makes no store is not with the store proof");
        auto tables = program;
        auto& table = tables.bindings[0];
        table.role = ShaderRecompiler::DescriptorRole::ImageTable;
        table.kind = ShaderRecompiler::DescriptorKind::SampledImage;
        table.guestDescriptor.clear();
        for (const auto base : {written, readOnly}) {
            const auto words = ImageWords(base, 256, 128);
            table.guestDescriptor.insert(table.guestDescriptor.end(), words.begin(), words.end());
        }
        table.imageWritten = {true, false};
        const std::array<AgcDriver::Graphics::CompiledShader, 1> tableStages{{{ShaderRecompiler::ShaderStage::Fragment, &tables, 0}}};
        for (const auto& ranges : {AgcDriver::DriverDetail::DispatchWriteRanges(tables, bounded), DrawWriteRanges(state, tableStages, true)}) {
            Require(Contains(ranges, written, written + surfaceBytes), "an image stored through a descriptor table is not a write range");
            Require(!Touches(ranges, readOnly, readOnly + surfaceBytes), "an image a descriptor table only samples is a write range");
        }
        Require(bounded, "a dispatch that stores through a captured descriptor table is not bounded");
        table.imageWritten.clear();
        static_cast<void>(AgcDriver::DriverDetail::DispatchWriteRanges(tables, bounded));
        Require(bounded, "a dispatch that only samples its descriptor table is not bounded");
        table.imageWritten = {false, true};
        table.guestDescriptor.clear();
        static_cast<void>(AgcDriver::DriverDetail::DispatchWriteRanges(tables, bounded));
        Require(!bounded, "a dispatch that stores through a descriptor table read at run time is bounded");
        Require(Contains(DrawWriteRanges(state, tableStages, true), written, readOnly), "a draw that stores through a descriptor table read at run time has bounded write ranges");
        auto keyed = program;
        auto& keyedImage = keyed.bindings[0];
        keyedImage.count = 1;
        keyedImage.imageWritten = {true};
        auto keyedWords = ImageWords(written, 1000, 600);
        constexpr std::uint64_t keys = 0x700000000ull;
        keyedWords[3] |= 27u << 20u;
        keyedWords[6] |= (1u << 19u) | (1u << 21u) | (static_cast<std::uint32_t>((keys >> 8u) & 0xffu) << 24u);
        keyedWords[7] = static_cast<std::uint32_t>(keys >> 16u);
        keyedImage.guestDescriptor.assign(keyedWords.begin(), keyedWords.end());
        const auto keyedResource = AgcDriver::Graphics::DecodeTextureResource(keyedWords);
        const auto keyedBytes = AgcDriver::Graphics::SurfaceGuestBytes(keyedResource);
        const auto keyCount = AgcDriver::Graphics::DccKeyCount(keyedResource, keyedBytes);
        std::printf("draw write ranges: an image of %llu bytes has %zu keys at 0x%llx, pipe-aligned %d\n", static_cast<unsigned long long>(keyedBytes), keyCount, static_cast<unsigned long long>(keyedResource.dccAddress), keyedResource.dccPipeAligned ? 1 : 0);
        Require(keyedResource.dccAddress == keys && keyCount > keyedBytes / 256 + 1, "the test's keys do not decode as meant");
        Require(Contains(AgcDriver::DriverDetail::DispatchWriteRanges(keyed, bounded), keys, keys + keyCount), "the pipe-aligned keys of a stored image lie past its write range");
        auto keyless = keyed;
        auto keylessWords = ImageWords(written, 1000, 600);
        keylessWords[3] |= 27u << 20u;
        keyless.bindings[0].guestDescriptor.assign(keylessWords.begin(), keylessWords.end());
        Require(AgcDriver::Graphics::DecodeTextureResource(keylessWords).dccAddress == 0, "the test's keyless descriptor names keys");
        Require(Contains(AgcDriver::DriverDetail::DispatchWriteRanges(keyless, bounded), keys, keys + keyCount) && bounded, "a store through a descriptor without keys misses the keys the surface's image may follow");
        {
            using ShaderRecompiler::DescriptorRole;
            const auto stores = [&](DescriptorRole role, bool writes) {
                auto shader = keyed;
                auto& binding = shader.bindings[0];
                binding.role = role;
                binding.kind = role == DescriptorRole::ImageTable ? ShaderRecompiler::DescriptorKind::SampledImage : ShaderRecompiler::DescriptorKind::StorageImage;
                const auto other = ImageWords(readOnly, 1000, 600);
                binding.guestDescriptor.assign(other.begin(), other.end());
                binding.guestDescriptor.insert(binding.guestDescriptor.end(), keyedWords.begin(), keyedWords.end());
                binding.count = 2;
                binding.imageWritten.assign(2, false);
                binding.imageWritten[1] = writes;
                return shader;
            };
            for (const auto role : {DescriptorRole::ImageStorageTable, DescriptorRole::ImageTable}) {
                const auto ranges = AgcDriver::DriverDetail::DispatchWriteRanges(stores(role, true), bounded);
                Require(bounded && Contains(ranges, written, written + keyedBytes) && Contains(ranges, keys, keys + keyCount), "a store through an image table is not declared");
                Require(!Touches(ranges, readOnly, readOnly + 1), "an image table declares an element the shader does not store to");
                Require(AgcDriver::DriverDetail::DescribeStoredImages(stores(role, true)).find("1000x600") != std::string::npos, "an image stored through a table is not described");
                Require(AgcDriver::DriverDetail::DispatchWriteRanges(stores(role, false), bounded).empty() && bounded, "an image table without stores declares a write");
                Require(AgcDriver::DriverDetail::StoresToImages(stores(role, true).bindings[0]) && !AgcDriver::DriverDetail::StoresToImages(stores(role, false).bindings[0]), "the stores of an image table are not told from its reads");
                const auto order = AgcDriver::DriverDetail::DispatchStoreOrderRanges(stores(role, false), 0);
                Require(order.size() == 1 && order[0].first == 0 && order[0].second == std::numeric_limits<std::uint64_t>::max(), "a store packet may pass a dispatch that reads images through a table");
            }
            static_cast<void>(AgcDriver::DriverDetail::DispatchWriteRanges(stores(DescriptorRole::FlattenedSrt, true), bounded));
            Require(!bounded, "a store through a binding the declaration does not read is bounded");
            static_cast<void>(AgcDriver::DriverDetail::DispatchWriteRanges(stores(DescriptorRole::FlattenedSrt, false), bounded));
            Require(bounded, "a binding without stores is unbounded");
        }
        constexpr std::uint64_t laterKeys = 0x710000000ull;
        {
            using AgcDriver::Graphics::Recorder;
            const std::vector<std::pair<std::uint64_t, std::uint64_t>> queuedWith{{0x100, 0x200}, {laterKeys - 0x300, laterKeys - 0x200}, {laterKeys + 0x1000, laterKeys + 0x2000}, {laterKeys + 0x90000, laterKeys + 0x90100}};
            const auto queuedAt = std::chrono::steady_clock::now();
            const AgcDriver::DriverDetail::QueuedDispatchItem item{0x123400, 0x2, 0x15, 77, 4096, queuedAt};
            Recorder::LoggedWrite write{laterKeys, laterKeys + 4096, Recorder::LoggedKind::Keys, AgcDriver::Graphics::DescribeSurface(keyedResource, keyedBytes), queuedAt + std::chrono::milliseconds(5)};
            const auto describe = [&] { return AgcDriver::DriverDetail::DescribeUndeclaredWrite(item, keyed, queuedWith, write); };
            const auto has = [](const std::string& text, const std::string& part) { Require(text.find(part) != std::string::npos, "the description lacks '" + part + "': " + text); };
            const auto text = describe();
            std::printf("draw write ranges: %s\n", text.c_str());
            for (const auto* part : {"compute shader 0x123400", "0x710000000..0x710001000", "kind DCC keys of a storage image", "1000x600", "DCC 0x", "created 5.000 ms after the item was queued", "queue 0x2 opcode 0x15 submission 77 packet 4096",
                     "nearest of 4 queued ranges: 0x710001000..0x710002000 0x70ffffd00..0x70ffffe00 0x710090000..0x710090100;", "declared now it would be uncovered", "stored images: [image 0x"}) has(text, part);
            AgcDriver::Graphics::NoteSurfaceKeys(written, laterKeys, 4096);
            write.created = queuedAt - std::chrono::milliseconds(5);
            has(describe(), "created 5.000 ms before the item was queued");
            has(describe(), "declared now it would be covered");
            write.kind = Recorder::LoggedKind::Element;
            write.resource.clear();
            has(describe(), "kind buffer element; behind it no bound resource; queue");
        }
        AgcDriver::Graphics::NoteSurfaceKeys(written, laterKeys, 4096);
        for (const auto& stored : {keyless, keyed}) {
            const auto ranges = AgcDriver::DriverDetail::DispatchWriteRanges(stored, bounded);
            Require(Contains(ranges, laterKeys, laterKeys + 4096) && Contains(ranges, keys, keys + keyCount), "a store misses one of the two key ranges its surface was used with");
        }
        auto elsewhere = keyless;
        auto elsewhereWords = ImageWords(readOnly, 1000, 600);
        elsewhereWords[3] |= 27u << 20u;
        elsewhere.bindings[0].guestDescriptor.assign(elsewhereWords.begin(), elsewhereWords.end());
        Require(!Touches(AgcDriver::DriverDetail::DispatchWriteRanges(elsewhere, bounded), keys, laterKeys + 4096), "a store to another surface declares this surface's keys");
        AgcDriver::Graphics::State keyedTarget{};
        keyedTarget.hasColorTarget = true;
        keyedTarget.color.address = readOnly;
        keyedTarget.color.surfaceAddress = readOnly;
        keyedTarget.color.extent = {1000, 600};
        keyedTarget.color.surfaceExtent = {1000, 600};
        keyedTarget.color.tileMode = AgcDriver::Graphics::ColorTileMode::RenderTarget;
        keyedTarget.color.elementBytes = 4;
        constexpr std::uint64_t targetKeys = 0x720000000ull;
        keyedTarget.color.dccAddress = targetKeys;
        static_cast<void>(DrawWriteRanges(keyedTarget, {}, true));
        Require(Contains(AgcDriver::DriverDetail::DispatchWriteRanges(elsewhere, bounded), targetKeys, targetKeys + keyCount), "a store to a surface drawn with keys misses them");
        const auto buffers = [&](std::initializer_list<std::pair<Range, bool>> elements) {
            ShaderRecompiler::RecompileResult result;
            ShaderRecompiler::DescriptorBinding binding;
            binding.kind = ShaderRecompiler::DescriptorKind::StorageBuffer;
            binding.role = ShaderRecompiler::DescriptorRole::GuestBuffers;
            binding.count = static_cast<std::uint32_t>(elements.size());
            for (const auto& [range, stored] : elements) {
                binding.guestDescriptor.insert(binding.guestDescriptor.end(), {static_cast<std::uint32_t>(range.first), static_cast<std::uint32_t>(range.first >> 32u), static_cast<std::uint32_t>(range.second - range.first), 0x31016facu});
                binding.bufferWritten.push_back(stored);
            }
            result.bindings.push_back(binding);
            return result;
        };
        constexpr std::uint64_t pool = 0x800000000ull;
        const auto nested = buffers({{{pool, pool + 0x10000}, false}, {{pool + 0x1000, pool + 0x1100}, true}, {{pool + 0xf000, pool + 0x12000}, false}, {{pool + 0x12000, pool + 0x13000}, false}, {{pool + 0x20000, pool + 0x21000}, false}});
        const std::array<AgcDriver::Graphics::CompiledShader, 1> nestedStages{{{ShaderRecompiler::ShaderStage::Fragment, &nested, 0}}};
        for (const auto& ranges : {AgcDriver::DriverDetail::DispatchWriteRanges(nested, bounded), DrawWriteRanges(state, nestedStages, true)}) {
            Require(Contains(ranges, pool, pool + 0x12000), "the read elements merged with a stored one are not a write range");
            Require(!Touches(ranges, pool + 0x12000, pool + 0x21000), "a read element beside the merged ones is a write range");
        }
        const auto vertexRead = buffers({{{pool, pool + 0x4000}, false}});
        const auto fragmentStore = buffers({{{pool + 0x3000, pool + 0x5000}, true}});
        const std::array<AgcDriver::Graphics::CompiledShader, 2> mergedStages{{{ShaderRecompiler::ShaderStage::Vertex, &vertexRead, 0}, {ShaderRecompiler::ShaderStage::Fragment, &fragmentStore, 0}}};
        Require(Contains(DrawWriteRanges(state, mergedStages, true), pool, pool + 0x5000), "elements of two stages are not merged as the draw binds them");
        auto gds = program;
        ShaderRecompiler::DescriptorBinding gdsBinding;
        gdsBinding.kind = ShaderRecompiler::DescriptorKind::StorageBuffer;
        gdsBinding.role = ShaderRecompiler::DescriptorRole::Gds;
        gdsBinding.count = 1;
        gds.bindings.push_back(gdsBinding);
        const auto gdsRanges = AgcDriver::DriverDetail::DispatchWriteRanges(gds, bounded);
        Require(bounded && Contains(gdsRanges, AgcDriver::Pm4::GdsAddress(), AgcDriver::Pm4::GdsAddress() + AgcDriver::Pm4::GdsBytes), "a GDS dispatch is unbounded or misses the GDS range");
        AgcDriver::Graphics::State targets{};
        targets.hasColorTarget = true;
        auto& color = targets.color;
        color.address = 0x300000000ull;
        color.surfaceAddress = color.address;
        color.extent = {1920, 1080};
        color.tileMode = AgcDriver::Graphics::ColorTileMode::RenderTarget;
        color.elementBytes = 4;
        const AgcDriver::Graphics::ColorTargetLayout layout(1920, 1080, color.tileMode, 4);
        color.bytes = layout.Bytes();
        color.dccAddress = 0x380000000ull;
        color.cmaskAddress = 0x3c0000000ull;
        color.cmaskBytes = AgcDriver::Graphics::CmaskBytes(1920, 1080);
        AgcDriver::Graphics::DepthTarget depth{};
        depth.address = 0x400000000ull;
        depth.stencilAddress = 0x480000000ull;
        depth.extent = {1920, 1080};
        depth.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
        targets.depth = depth;
        const std::span<const AgcDriver::Graphics::CompiledShader> none;
        const auto exact = DrawWriteRanges(targets, none, true);
        const auto estimated = DrawWriteRanges(targets, none, false);
        std::size_t last = 0;
        for (std::uint32_t y = 0; y < 1080; y += 7) {
            for (std::uint32_t x = 0; x < 1920; x += 5) last = std::max(last, layout.Offset(x, y));
        }
        last = std::max(last, layout.Offset(1919, 1079));
        Require(last + 4 <= color.bytes, "the color layout addresses past its bytes");
        Require(Contains(exact, color.address, color.address + color.bytes), "the exact color range misses the layout");
        Require(!Touches(exact, color.address + color.bytes, color.address + color.bytes + 1), "the exact color range runs past the layout");
        Require(Contains(exact, color.dccAddress, color.dccAddress + color.bytes / 256) && !Touches(exact, color.dccAddress + (color.bytes + 255) / 256, color.dccAddress + (color.bytes + 255) / 256 + 1), "the exact DCC range is not one key byte per 256 surface bytes");
        for (const auto& ranges : {exact, estimated}) {
            Require(Contains(ranges, color.cmaskAddress, color.cmaskAddress + color.cmaskBytes), "the CMASK of the color target is not a write range");
        }
        Require(!Touches(exact, color.cmaskAddress + color.cmaskBytes, color.cmaskAddress + color.cmaskBytes + 1), "the exact CMASK range runs past CmaskBytes");
        const auto depthBytes = AgcDriver::Graphics::DepthSliceBytes(depth.extent, 4);
        const auto stencilBytes = AgcDriver::Graphics::DepthSliceBytes(depth.extent, 1);
        Require(Contains(exact, depth.address, depth.address + depthBytes) && !Touches(exact, depth.address + depthBytes, depth.address + depthBytes + 1), "the exact depth range is not DepthSliceBytes");
        Require(Contains(exact, depth.stencilAddress, depth.stencilAddress + stencilBytes) && !Touches(exact, depth.stencilAddress + stencilBytes, depth.stencilAddress + stencilBytes + 1), "the exact stencil range is not DepthSliceBytes");
        for (const auto& [begin, end] : exact) Require(Contains(estimated, begin, end), "an exact range is not inside the estimates");
        std::printf("draw write ranges: color %zu bytes (estimate %llu), depth %llu, stencil %llu\n", color.bytes, static_cast<unsigned long long>(2 * color.bytes + 65536), static_cast<unsigned long long>(depthBytes), static_cast<unsigned long long>(stencilBytes));
        for (std::uint64_t surface = 0; surface <= AgcDriver::Graphics::MaxNotedSurfaceKeys; ++surface) AgcDriver::Graphics::NoteSurfaceKeys(0x900000000ull + surface * 65536, 0x4000000000ull + surface * 256, 256);
        static_cast<void>(AgcDriver::DriverDetail::DispatchWriteRanges(keyless, bounded));
        Require(!bounded, "a store is bounded although not every surface's keys could be noted");
        std::puts("draw write ranges tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
