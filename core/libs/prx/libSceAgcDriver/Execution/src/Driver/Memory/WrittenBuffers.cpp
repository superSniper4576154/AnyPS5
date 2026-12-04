#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Memory/DrawWriteRanges.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ColorTargetLayout.hpp"
#include "prx/libSceAgcDriver/Graphics/include/DccMetadata.hpp"
#include "prx/libSceAgcDriver/Graphics/include/DepthSurface.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestBufferMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestTextureResource.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ShaderResources.hpp"
#include "prx/libSceAgcDriver/Graphics/include/SpirvStoreProof.hpp"
#include "prx/libSceAgcDriver/Graphics/include/TextureService.hpp"
#include "prx/libSceAgcDriver/Graphics/include/TextureTiling.hpp"
#include "prx/libSceAgcDriver/Graphics/include/VertexInput.hpp"
#include "Optimization/ShaderStageInputInfo.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace AgcDriver::DriverDetail {

namespace {

template<typename TVisit>
void visitWrittenBuffers(const ShaderRecompiler::RecompileResult& compiled, TVisit&& visit) {
    for (const auto& binding : compiled.bindings) {
        if (binding.role != ShaderRecompiler::DescriptorRole::GuestBuffers) continue;
        for (std::uint32_t element = 0; element < binding.count; ++element) {
            const bool written = element >= binding.bufferWritten.size() || binding.bufferWritten[element];
            if (!written || binding.guestDescriptor.size() < (static_cast<std::size_t>(element) + 1) * 4) continue;
            const auto words = std::span<const std::uint32_t>(binding.guestDescriptor).subspan(static_cast<std::size_t>(element) * 4, 4);
            const ShaderRecompiler::ShaderBufferResource descriptor{{words[0], words[1], words[2], words[3]}};
            const auto base = descriptor.Base48();
            const auto size = descriptor.GetSize();
            if (base == 0 || size == 0) continue;
            visit(element, base, base + size, element < binding.bufferAtomic.size() && binding.bufferAtomic[element]);
        }
    }
}

void appendBufferElements(const ShaderRecompiler::RecompileResult& compiled, std::vector<Graphics::BufferElementRange>& elements) {
    visitWrittenBuffers(compiled, [&](std::uint32_t, std::uint64_t begin, std::uint64_t end, bool) { elements.push_back({begin, end, true}); });
    for (const auto& binding : compiled.bindings) {
        if (binding.role != ShaderRecompiler::DescriptorRole::GuestBuffers) continue;
        for (std::uint32_t element = 0; element < binding.count; ++element) {
            if (element >= binding.bufferWritten.size() || binding.bufferWritten[element] || binding.guestDescriptor.size() < (static_cast<std::size_t>(element) + 1) * 4) continue;
            const auto* words = binding.guestDescriptor.data() + static_cast<std::size_t>(element) * 4u;
            const ShaderRecompiler::ShaderBufferResource descriptor{{words[0], words[1], words[2], words[3]}};
            const bool atomic = element < binding.bufferAtomic.size() && binding.bufferAtomic[element];
            const auto size = Graphics::ReadBoundBytes(descriptor.GetSize(), false, atomic, element < binding.bufferReadBound.size() ? binding.bufferReadBound[element] : 0u);
            if (descriptor.Base48() != 0 && size != 0) elements.push_back({descriptor.Base48(), descriptor.Base48() + size, false});
        }
    }
    for (const auto& [base, bytes] : Graphics::BindlessReadableRanges(compiled)) elements.push_back({base, base + bytes, false});
}

bool imageTable(const ShaderRecompiler::DescriptorBinding& binding) {
    return binding.role == ShaderRecompiler::DescriptorRole::ImageTable || binding.role == ShaderRecompiler::DescriptorRole::ImageStorageTable;
}

bool storageImages(const ShaderRecompiler::DescriptorBinding& binding) {
    return binding.role == ShaderRecompiler::DescriptorRole::GuestImages && binding.kind == ShaderRecompiler::DescriptorKind::StorageImage;
}

bool undeclaredStores(const ShaderRecompiler::DescriptorBinding& binding) {
    const auto any = [](const ShaderRecompiler::ElementFlags& written) { return std::find(written.begin(), written.end(), true) != written.end(); };
    return (binding.role != ShaderRecompiler::DescriptorRole::GuestBuffers && any(binding.bufferWritten)) || (!imageTable(binding) && !storageImages(binding) && any(binding.imageWritten));
}

[[nodiscard]] bool appendStoredImage(const Graphics::GuestTextureResource& resource, std::vector<std::pair<std::uint64_t, std::uint64_t>>& ranges) {
    constexpr std::uint64_t UnknownImageBytes = 64ull * 1024 * 1024;
    if (resource.baseAddress == 0) return true;
    const auto surfaceBytes = Graphics::SurfaceGuestBytes(resource);
    ranges.emplace_back(resource.baseAddress, resource.baseAddress + (surfaceBytes != 0 ? surfaceBytes : UnknownImageBytes));
    const auto keys = surfaceBytes != 0 ? std::max<std::uint64_t>(surfaceBytes / 256 + 1, Graphics::DccKeyCount(resource, surfaceBytes)) : UnknownImageBytes;
    Graphics::NoteSurfaceKeys(resource.baseAddress, resource.dccAddress, keys);
    const auto bases = resource.baseArray != 0 ? std::max<std::uint64_t>(surfaceBytes, 1) : 1;
    return Graphics::AppendNotedSurfaceKeys(resource.baseAddress, resource.baseAddress + bases, ranges);
}

bool appendStoredImages(const ShaderRecompiler::RecompileResult& compiled, std::vector<std::pair<std::uint64_t, std::uint64_t>>& ranges) {
    bool bounded = true;
    for (const auto& binding : compiled.bindings) {
        if (undeclaredStores(binding)) bounded = false;
        const bool table = imageTable(binding);
        if (!table && !storageImages(binding)) continue;
        const auto count = table ? static_cast<std::uint32_t>(binding.imageWritten.size()) : binding.count;
        for (std::uint32_t element = 0; element < count; ++element) {
            if (element < binding.imageWritten.size() && !binding.imageWritten[element]) continue;
            if (binding.guestDescriptor.size() < (static_cast<std::size_t>(element) + 1) * 8) {
                bounded = false;
                continue;
            }
            const auto words = std::span<const std::uint32_t>(binding.guestDescriptor).subspan(static_cast<std::size_t>(element) * 8, 8);
            if (Graphics::IsNullTextureResource(words)) continue;
            if (!table) {
                if (!appendStoredImage(Graphics::DecodeTextureResource(words), ranges)) bounded = false;
                continue;
            }
            const auto decoded = Graphics::TryDecodeTextureResource(words);
            if (decoded.rejection) continue;
            try {
                if (!appendStoredImage(decoded.resource, ranges)) bounded = false;
            } catch (const std::runtime_error&) {
                bounded = false;
            }
        }
    }
    return bounded;
}

void noteTargetKeys(const Graphics::ColorTarget& color) {
    const auto keys = color.chainDccAddress != 0 ? color.chainDccAddress : color.dccAddress;
    if (keys == 0 || color.samples > 1) return;
    constexpr std::uint64_t MetaBlockEdge = 512;
    constexpr std::uint64_t DepthBlock = 32;
    const auto aligned = [](std::uint64_t value, std::uint64_t alignment) { return (std::max<std::uint64_t>(value, 1) + alignment - 1) / alignment * alignment; };
    const auto width = aligned(std::max(color.surfaceExtent.width, color.extent.width), MetaBlockEdge);
    const auto height = aligned(std::max(color.surfaceExtent.height, color.extent.height), MetaBlockEdge);
    const auto slices = color.volume ? aligned(color.depth, DepthBlock) : std::max<std::uint64_t>(color.depth, color.arrayLastSlice + 1ull);
    const auto count = width * height * color.elementBytes * slices * (color.mipCount > 1 ? 2u : 1u) / 256;
    Graphics::NoteSurfaceKeys(color.arrayLastSlice != 0 ? color.arrayAddress : color.mipCount > 1 ? color.surfaceAddress : color.address, keys, count);
}

void appendStoredBuffers(std::vector<Graphics::BufferElementRange> elements, std::vector<std::pair<std::uint64_t, std::uint64_t>>& ranges) {
    const auto spans = Graphics::StoredBufferSpans(std::move(elements));
    ranges.insert(ranges.end(), spans.begin(), spans.end());
}

}

template<typename TVisit>
void Driver::forEachWrittenBuffer(const ShaderRecompiler::RecompileResult& compiled, TVisit&& visit) {
    visitWrittenBuffers(compiled, std::forward<TVisit>(visit));
}

void Driver::appendWrittenRanges(const ShaderRecompiler::RecompileResult& compiled, std::vector<std::pair<std::uint64_t, std::uint64_t>>& ranges) {
    forEachWrittenBuffer(compiled, [&](std::uint32_t, std::uint64_t begin, std::uint64_t end, bool) { ranges.emplace_back(begin, end); });
}

void Driver::noteWrittenBuffers(std::uint64_t program, std::uint32_t queue, const ShaderRecompiler::RecompileResult& compiled) {
    std::lock_guard lock(writtenBuffersMutex);
    const auto serial = ++writtenBufferSerial;
    forEachWrittenBuffer(compiled, [&](std::uint32_t, std::uint64_t begin, std::uint64_t end, bool atomic) {
        writtenBuffers.Push({program, begin, end, serial, queue, atomic});
    });
}

std::vector<std::pair<std::uint64_t, std::uint64_t>> DispatchWriteRanges(const ShaderRecompiler::RecompileResult& compiled, bool& bounded) {
    bounded = true;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    for (const auto& binding : compiled.bindings) {
        if (binding.role == ShaderRecompiler::DescriptorRole::BdaPagetable && ((compiled.bdaWrites && !Graphics::StoreProofEnabled()) || Graphics::ShaderStoresThroughAddresses(compiled.spirv))) bounded = false;
        if (binding.role == ShaderRecompiler::DescriptorRole::Gds) ranges.emplace_back(Pm4::GdsAddress(), Pm4::GdsAddress() + Pm4::GdsBytes);
    }
    if (!appendStoredImages(compiled, ranges)) bounded = false;
    std::vector<Graphics::BufferElementRange> elements;
    appendBufferElements(compiled, elements);
    appendStoredBuffers(std::move(elements), ranges);
    return ranges;
}

bool StoresToImages(const ShaderRecompiler::DescriptorBinding& binding) {
    if (!imageTable(binding) && !storageImages(binding)) return false;
    return (storageImages(binding) && binding.imageWritten.size() < binding.count) || std::find(binding.imageWritten.begin(), binding.imageWritten.end(), true) != binding.imageWritten.end();
}

std::string DescribeStoredImages(const ShaderRecompiler::RecompileResult& compiled) {
    std::string text;
    for (const auto& binding : compiled.bindings) {
        const bool table = imageTable(binding);
        if (!table && !storageImages(binding)) continue;
        const auto count = std::min<std::size_t>(table ? binding.imageWritten.size() : binding.count, binding.guestDescriptor.size() / 8);
        for (std::size_t element = 0; element < count; ++element) {
            if (element < binding.imageWritten.size() && !binding.imageWritten[element]) continue;
            const auto words = std::span<const std::uint32_t>(binding.guestDescriptor).subspan(element * 8, 8);
            if (Graphics::IsNullTextureResource(words)) continue;
            const auto decoded = Graphics::TryDecodeTextureResource(words);
            if (!decoded.rejection) text += " [" + Graphics::DescribeSurface(decoded.resource, Graphics::SurfaceGuestBytes(decoded.resource)) + "]";
        }
    }
    return text.empty() ? " none" : text;
}

std::vector<std::pair<std::uint64_t, std::uint64_t>> DispatchStoreOrderRanges(const ShaderRecompiler::RecompileResult& compiled, std::uint64_t indirectArguments) {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    const auto everything = [] { return std::vector<std::pair<std::uint64_t, std::uint64_t>>{{0, std::numeric_limits<std::uint64_t>::max()}}; };
    for (const auto& binding : compiled.bindings) {
        if (binding.role == ShaderRecompiler::DescriptorRole::BdaPagetable || binding.role == ShaderRecompiler::DescriptorRole::GuestImages || imageTable(binding)) return everything();
        if (binding.role != ShaderRecompiler::DescriptorRole::GuestBuffers) continue;
        if (binding.guestDescriptor.size() < static_cast<std::size_t>(binding.count) * 4u) return everything();
        for (std::uint32_t element = 0; element < binding.count; ++element) {
            const auto* words = binding.guestDescriptor.data() + static_cast<std::size_t>(element) * 4u;
            const ShaderRecompiler::ShaderBufferResource descriptor{{words[0], words[1], words[2], words[3]}};
            if (descriptor.Base48() != 0 && descriptor.GetSize() != 0) ranges.emplace_back(descriptor.Base48(), descriptor.Base48() + descriptor.GetSize());
        }
    }
    if (indirectArguments != 0) ranges.emplace_back(indirectArguments, indirectArguments + 12);
    return ranges;
}

void Driver::noteForeignWriter(std::uint64_t begin, std::uint64_t end, std::uint32_t queue) {
    if (!foreignWriters() || !(writeEvidenceEnabled() || traceCapSync()) || end <= begin) return;
    std::lock_guard lock(writtenBuffersMutex);
    writtenBuffers.Push({0, begin, end, ++writtenBufferSerial, queue, false});
}

void Driver::noteDrawWriters(std::span<const Graphics::CompiledShader> stages, std::uint32_t queue) {
    for (const auto& stage : stages) {
        forEachWrittenBuffer(*stage.program, [&](std::uint32_t, std::uint64_t begin, std::uint64_t end, bool) { noteForeignWriter(begin, end, queue); });
    }
}

bool ExactDrawWrites() {
    static const bool exact = [] { const char* text = std::getenv("APS5_EXACT_DRAW_WRITES"); return text == nullptr || std::strcmp(text, "0") != 0; }();
    return exact;
}

std::vector<std::pair<std::uint64_t, std::uint64_t>> DrawWriteRanges(const Graphics::State& graphics, std::span<const Graphics::CompiledShader> stages, bool exact) {
    constexpr std::uint64_t Slack = 64 * 1024;
    constexpr std::uint64_t UnknownBytes = 64ull * 1024 * 1024;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    const auto add = [&](std::uint64_t begin, std::uint64_t bytes) {
        if (begin != 0) ranges.emplace_back(begin, begin + bytes);
    };
    std::vector<Graphics::BufferElementRange> elements;
    for (const auto& stage : stages) {
        if (stage.program == nullptr) continue;
        appendBufferElements(*stage.program, elements);
        if (!appendStoredImages(*stage.program, ranges)) ranges.emplace_back(0, std::numeric_limits<std::uint64_t>::max());
    }
    appendStoredBuffers(std::move(elements), ranges);
    const auto addColor = [&](const Graphics::ColorTarget& color) {
        noteTargetKeys(color);
        if (exact && color.bytes != 0) {
            const auto slices = static_cast<std::uint64_t>(std::max<std::uint32_t>(color.depth, 1));
            const auto bytes = static_cast<std::uint64_t>(color.bytes) * slices;
            add(color.address, bytes);
            add(color.dccAddress, (bytes + 255) / 256);
            add(color.cmaskAddress, static_cast<std::uint64_t>(color.cmaskBytes) * slices);
            return;
        }
        const std::uint64_t bytes = color.bytes != 0 ? static_cast<std::uint64_t>(color.bytes) : UnknownBytes;
        const auto base = color.surfaceAddress != 0 ? std::min(color.surfaceAddress, color.address) : color.address;
        if (base != 0) ranges.emplace_back(base, color.address + 2 * bytes + Slack);
        add(color.dccAddress, bytes / 16 + Slack);
        add(color.cmaskAddress, static_cast<std::uint64_t>(color.cmaskBytes) * std::max<std::uint32_t>(color.depth, 1));
    };
    if (graphics.hasColorTarget) addColor(graphics.color);
    for (const auto& color : graphics.colors) addColor(color);
    if (graphics.depth) {
        const auto& depth = *graphics.depth;
        if (exact && depth.extent.width != 0 && depth.extent.height != 0) {
            const bool d16 = depth.format == VK_FORMAT_D16_UNORM || depth.format == VK_FORMAT_D16_UNORM_S8_UINT;
            add(depth.address, Graphics::DepthSliceBytes(depth.extent, d16 ? 2u : 4u));
            add(depth.stencilAddress, Graphics::DepthSliceBytes(depth.extent, 1u));
        } else {
            const auto align = [](std::uint64_t value) { return (value + 255) & ~255ull; };
            const auto pixels = align(depth.extent.width) * align(depth.extent.height);
            const auto bytes = pixels != 0 ? pixels * 8 + Slack : UnknownBytes;
            add(depth.address, bytes);
            add(depth.stencilAddress, bytes);
        }
    }
    return ranges;
}

std::vector<std::pair<std::uint64_t, std::uint64_t>> Driver::drawWriteRanges(const Graphics::State& graphics, std::span<const Graphics::CompiledShader> stages) {
    return DrawWriteRanges(graphics, stages, ExactDrawWrites());
}

std::vector<std::pair<std::uint64_t, std::uint64_t>> QueuedDrawReadRanges(const Pm4::DrawParameters& draw, std::span<const Graphics::CompiledShader> stages) {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    const auto add = [&](std::uint64_t begin, std::uint64_t bytes) {
        if (begin == 0 || bytes == 0 || bytes > std::numeric_limits<std::uint64_t>::max() - begin) return;
        ranges.emplace_back(begin, begin + bytes);
    };
    if (draw.indexed && draw.indexSize != 0 && draw.indexCount != 0) add(draw.indexAddress, static_cast<std::uint64_t>(draw.indexCount) * draw.indexSize);
    if (draw.indirect) {
        add(draw.indirect->arguments, std::max<std::uint64_t>(draw.indirect->RangeBytes(), draw.indirect->recordBytes));
        if (draw.indirect->countIndirect) add(draw.indirect->countAddress, 4);
    }
    if (stages.empty()) return ranges;
    for (const auto& stage : stages) {
        if (stage.program == nullptr) continue;
        for (const auto& binding : stage.program->bindings) {
            if (binding.role != ShaderRecompiler::DescriptorRole::GuestBuffers || binding.guestDescriptor.size() < static_cast<std::size_t>(binding.count) * 4u) continue;
            for (std::uint32_t element = 0; element < binding.count; ++element) {
                const auto* words = binding.guestDescriptor.data() + static_cast<std::size_t>(element) * 4u;
                const ShaderRecompiler::ShaderBufferResource descriptor{{words[0], words[1], words[2], words[3]}};
                add(descriptor.Base48(), descriptor.GetSize());
            }
        }
    }
    if (stages.empty() || stages.front().program == nullptr) return ranges;
    for (const auto& attribute : stages.front().program->vertexAttributes) {
        if (Graphics::NullVertexDescriptor(attribute)) continue;
        const auto address = attribute.resource.fields[0] | (static_cast<std::uint64_t>(attribute.resource.fields[1] & 0xffffu) << 32u);
        std::uint64_t bytes = 0;
        try {
            if (Graphics::VertexFetchOutOfRange(attribute)) continue;
            bytes = Graphics::VertexBufferExtent(attribute);
        } catch (const std::runtime_error&) {
            continue;
        }
        add(address, bytes);
    }
    return ranges;
}

std::optional<WrittenBuffer> Driver::newestWriterLocked(std::uint64_t begin, std::uint64_t end) const {
    return writtenBuffers.Newest(begin, end);
}

std::optional<WrittenBuffer> Driver::newestWriter(std::uint64_t begin, std::uint64_t end) {
    std::lock_guard lock(writtenBuffersMutex);
    return newestWriterLocked(begin, end);
}

std::string Driver::describeWriters(std::uint64_t begin, std::uint64_t end) {
    std::string text;
    std::lock_guard lock(writtenBuffersMutex);
    int shown = 0;
    for (auto it = writtenBuffers.Entries().rbegin(); it != writtenBuffers.Entries().rend() && shown < 3; ++it) {
        if (begin >= it->end || it->begin >= end) continue;
        char item[128];
        if (it->program == 0) std::snprintf(item, sizeof(item), " [foreign q0x%x 0x%llx+0x%llx age %llu]", it->queue, static_cast<unsigned long long>(it->begin), static_cast<unsigned long long>(it->end - it->begin), static_cast<unsigned long long>(writtenBufferSerial - it->serial));
        else std::snprintf(item, sizeof(item), " [0x%llx q0x%x 0x%llx+0x%llx%s%s age %llu]", static_cast<unsigned long long>(it->program), it->queue, static_cast<unsigned long long>(it->begin), static_cast<unsigned long long>(it->end - it->begin), it->atomic ? " atomic" : "", it->value ? " known" : "", static_cast<unsigned long long>(writtenBufferSerial - it->serial));
        text += item;
        ++shown;
    }
    if (shown == 0) return " none";
    std::uint32_t streakMin = 0xffffffffu, streakMax = 0, changed = 0, unseen = 0;
    for (std::uint64_t dword = begin & ~3ull; dword < end; dword += 4) {
        const auto found = dwordEvidence.find(dword);
        if (found == dwordEvidence.end()) {
            ++unseen;
            continue;
        }
        streakMin = std::min(streakMin, found->second.streak);
        streakMax = std::max(streakMax, found->second.streak);
        changed += found->second.changed;
    }
    char item[96];
    std::snprintf(item, sizeof(item), " dwords: streak %u..%u changed %u unseen %u", streakMin == 0xffffffffu ? 0u : streakMin, streakMax, changed, unseen);
    return text + item;
}

std::string Driver::describeSelf(const ShaderRecompiler::RecompileResult& compiled, std::uint64_t begin, std::uint64_t end) {
    std::string text;
    forEachWrittenBuffer(compiled, [&](std::uint32_t element, std::uint64_t base, std::uint64_t limit, bool atomic) {
        if (begin >= limit || base >= end) return;
        char item[96];
        std::snprintf(item, sizeof(item), " own element %u 0x%llx+0x%llx%s", element, static_cast<unsigned long long>(base), static_cast<unsigned long long>(limit - base), atomic ? " atomic" : "");
        text += item;
    });
    return text;
}

}
