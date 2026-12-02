#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Draw.hpp"
#include "prx/libSceAgcDriver/Graphics/include/PipelineBinaries.hpp"
#include "PipelineBinaryStore.hpp"
#include "Recompiler.hpp"
#include "ShaderCacheDirectory.hpp"
#include "VulkanTestDevice.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace AgcDriver {

struct VulkanDeviceTestAccess {
    static Graphics::Context ContextOf(const VulkanDevice& device) { return device.graphicsContext(); }
};

}

namespace {

using AgcDriver::Graphics::PipelineBinaries;
using AgcDriver::Graphics::PipelineBinaryCounters;
using AgcDriver::Graphics::Require;
using ShaderRecompiler::ShaderStage;

constexpr std::uint32_t Threads = 32;
constexpr std::uint32_t Stride = 4;
alignas(256) std::array<std::uint32_t, Threads * Stride> Input{};
alignas(256) std::array<std::uint32_t, Threads * Stride> Output{};

alignas(256) constexpr std::array<std::uint32_t, 21> ReadLaneCode{
    0x34020082, 0xe0302000, 0x80000401, 0xe0302004, 0x80000501, 0xbf8c3f70, 0xd7600008, 0x00014b04,
    0x7e280505, 0xd7600009, 0x00002904, 0x7e140208, 0x7e160209, 0x7e180214, 0xe0702000, 0x80010a01,
    0xe0702004, 0x80010b01, 0xe0702008, 0x80010c01, 0xbf810000,
};

constexpr std::array<std::uint32_t, 35> EmptyComputeSpirv{
    0x07230203, 0x00010300, 0, 6, 0,
    0x00020011, 1,
    0x0003000e, 0, 1,
    0x0005000f, 5, 4, 0x6e69616d, 0,
    0x00060010, 4, 17, 1, 1, 1,
    0x00020013, 2,
    0x00030021, 3, 2,
    0x00050036, 2, 4, 0, 3,
    0x000200f8, 5,
    0x000100fd,
    0x00010038,
};

std::array<std::uint32_t, 4> BufferDescriptor(const void* data, std::uint32_t count) {
    const auto address = reinterpret_cast<std::uintptr_t>(data);
    return {static_cast<std::uint32_t>(address), static_cast<std::uint32_t>((address >> 32u) & 0xffffu) | (4u << 16u), count, 0x11016facu};
}

void DispatchReadLane(AgcDriver::VulkanDevice& device) {
    for (std::uint32_t thread = 0; thread < Threads; ++thread) {
        Input[thread * Stride] = 0xa0000000u + thread * 0x01010101u;
        Input[thread * Stride + 1] = 69u + thread;
    }
    Output.fill(0xdeadbeefu);
    std::vector<std::uint32_t> userData(8, 0u);
    const auto input = BufferDescriptor(Input.data(), static_cast<std::uint32_t>(Input.size()));
    const auto output = BufferDescriptor(Output.data(), static_cast<std::uint32_t>(Output.size()));
    std::ranges::copy(input, userData.begin());
    std::ranges::copy(output, userData.begin() + 4);
    const std::span<const std::uint32_t> code(ReadLaneCode);
    const std::array<ShaderRecompiler::MemoryRegion, 1> memory{{{reinterpret_cast<std::uintptr_t>(code.data()), std::as_bytes(code)}}};
    const ShaderRecompiler::ShaderComputeStageInfo compute{{Threads, 1, 1}, 0, {false, false, false}, false, 1};
    ShaderRecompiler::RecompileRequest request{
        {ShaderStage::Compute, reinterpret_cast<std::uintptr_t>(code.data()), code, 0, {}},
        {32, 0, userData, compute, std::nullopt, std::nullopt, memory},
        device.Target(),
        {0, 0, 0, 128}
    };
    request.useCache = false;
    device.Dispatch(ShaderRecompiler::Recompile(request), 1, 1, 1, {}, reinterpret_cast<std::uintptr_t>(code.data()));
    device.WaitIdle();
    for (std::uint32_t thread = 0; thread < Threads; ++thread) {
        const std::array<std::uint32_t, 3> expected{Input[5u * Stride], Input[5u * Stride], 69u};
        for (std::uint32_t index = 0; index < expected.size(); ++index) Require(Output[thread * Stride + index] == expected[index], "the dispatch stored a wrong value in lane " + std::to_string(thread));
    }
}

PipelineBinaryCounters Added(const PipelineBinaryCounters& after, const PipelineBinaryCounters& before) {
    auto added = after;
    for (const auto member : {&PipelineBinaryCounters::hits, &PipelineBinaryCounters::misses, &PipelineBinaryCounters::compiled, &PipelineBinaryCounters::fromDriverCache, &PipelineBinaryCounters::fromOldFile, &PipelineBinaryCounters::stored, &PipelineBinaryCounters::storedBytes, &PipelineBinaryCounters::notStored, &PipelineBinaryCounters::rejected, &PipelineBinaryCounters::failures, &PipelineBinaryCounters::reused}) added.*member -= before.*member;
    return added;
}

std::string Describe(const PipelineBinaryCounters& counters) {
    return std::to_string(counters.hits) + " hits, " + std::to_string(counters.misses) + " misses, " + std::to_string(counters.compiled) + " compiled, " + std::to_string(counters.fromDriverCache) + " from the driver's cache, " + std::to_string(counters.fromOldFile) + " from the old file, " + std::to_string(counters.stored) + " stored, " + std::to_string(counters.rejected) + " rejected, " + std::to_string(counters.failures) + " failures, " + std::to_string(counters.reused) + " binary objects reused";
}

struct Run {
    bool opened = false;
    bool proprietaryNvidia = false;
    std::filesystem::path folder;
    PipelineBinaryCounters added;
    std::vector<std::byte> key;
};

VkPipeline CreateEmptyPipeline(const AgcDriver::Graphics::Context& context, std::vector<std::byte>& key) {
    const VkShaderModuleCreateInfo moduleInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, sizeof(EmptyComputeSpirv), EmptyComputeSpirv.data()};
    VkShaderModule module = VK_NULL_HANDLE;
    AgcDriver::Graphics::Check(context.Function<PFN_vkCreateShaderModule>("vkCreateShaderModule")(context.device, &moduleInfo, nullptr, &module), "vkCreateShaderModule");
    const VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VkPipelineLayout layout = VK_NULL_HANDLE;
    AgcDriver::Graphics::Check(context.Function<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout")(context.device, &layoutInfo, nullptr, &layout), "vkCreatePipelineLayout");
    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, module, "main", nullptr};
    info.layout = layout;
    const VkPipelineCreateInfoKHR keyInfo{VK_STRUCTURE_TYPE_PIPELINE_CREATE_INFO_KHR, &info};
    VkPipelineBinaryKeyKHR driverKey{VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
    AgcDriver::Graphics::Check(context.Function<PFN_vkGetPipelineKeyKHR>("vkGetPipelineKeyKHR")(context.device, &keyInfo, &driverKey), "vkGetPipelineKeyKHR");
    const auto keyBytes = std::as_bytes(std::span(driverKey.key, driverKey.keySize));
    key.assign(keyBytes.begin(), keyBytes.end());
    VkPipeline pipeline = VK_NULL_HANDLE;
    const auto result = AgcDriver::Graphics::CreatePipeline(context, context.pipelineCache, info, &pipeline);
    context.Function<PFN_vkDestroyShaderModule>("vkDestroyShaderModule")(context.device, module, nullptr);
    context.Function<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout")(context.device, layout, nullptr);
    AgcDriver::Graphics::Check(result, "vkCreateComputePipelines");
    return pipeline;
}

enum class Work { Dispatch, EmptyPipeline, Both };

constexpr int RepeatedPipelines = 3;

Run RunDevice(Work work) {
    Run run;
    const auto device = OpenVulkanTestDevice();
    Require(device != nullptr, "the device cannot be opened again");
    run.proprietaryNvidia = device->DriverId() == VK_DRIVER_ID_NVIDIA_PROPRIETARY;
    const auto context = AgcDriver::VulkanDeviceTestAccess::ContextOf(*device);
    const auto* binaries = context.pipelineBinaries;
    run.opened = binaries != nullptr;
    const auto before = binaries != nullptr ? binaries->Counters() : PipelineBinaryCounters{};
    if (work != Work::EmptyPipeline) DispatchReadLane(*device);
    const auto repeats = binaries == nullptr || work == Work::Dispatch ? 0 : (work == Work::Both ? RepeatedPipelines : 1);
    for (int repeat = 0; repeat < repeats; ++repeat) {
        const auto pipeline = CreateEmptyPipeline(context, run.key);
        Require(pipeline != VK_NULL_HANDLE, "no pipeline was created");
        context.Function<PFN_vkDestroyPipeline>("vkDestroyPipeline")(context.device, pipeline, nullptr);
    }
    if (binaries != nullptr) {
        run.folder = binaries->Folder();
        run.added = Added(binaries->Counters(), before);
        std::printf("%s: %s\n", work == Work::Both ? "dispatch and empty pipelines" : (work == Work::Dispatch ? "dispatch" : "empty pipeline"), Describe(run.added).c_str());
    }
    return run;
}

void SetCache(const std::filesystem::path& directory) {
    setenv("ANYPS5_SHADER_CACHE_DIR", directory.string().c_str(), 1);
}

std::vector<std::filesystem::path> OldCacheFiles(const std::filesystem::path& directory) {
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(directory)) {
        const auto name = entry.path().filename().string();
        if (name.starts_with("vk-pipelines-") && name.ends_with(".bin") && !name.starts_with("vk-pipelines-beside-")) files.push_back(entry.path());
    }
    return files;
}

std::filesystem::path StorePath(const std::filesystem::path& folder) {
#ifdef _WIN32
    std::error_code error;
    const auto native = ShaderRecompiler::NativeCachePath_nid_no_patch(folder, error);
    Require(!error, "the store folder has no native path");
    return native;
#else
    return folder;
#endif
}

void ReplaceBinaryKey(const Run& run) {
    std::string error;
    const auto store = ShaderCachePack::PipelineBinaryStore::Open(StorePath(run.folder), {}, error);
    Require(store != nullptr, "the store cannot be opened again: " + error);
    ShaderCachePack::StoredPipelineBinaries found;
    Require(store->Find(run.key, found) && !found.parts.empty(), "the stored pipeline cannot be found again");
    std::vector<std::vector<std::byte>> keys;
    std::vector<std::vector<std::byte>> data;
    std::vector<ShaderCachePack::PipelineBinaryPart> parts;
    for (const auto& part : found.parts) {
        keys.emplace_back(part.key.begin(), part.key.end());
        keys.back().front() ^= std::byte{1};
        data.emplace_back(part.data.begin(), part.data.end());
    }
    for (std::size_t index = 0; index < keys.size(); ++index) parts.push_back({keys[index], data[index]});
    store->Reject(run.key);
    Require(store->Store(run.key, parts), "the changed pipeline cannot be stored");
    store->Seal();
}

void CheckFolders(const std::filesystem::path& base) {
    const auto root = base / "folders";
    const auto folder = [&](const char* name) {
        std::filesystem::create_directories(root / name);
        return root / name;
    };
    const auto active = folder("10de-2204-00000001-0123456789abcdef");
    const auto recent = folder("10de-2204-00000002-0123456789abcdef");
    const auto unused = folder("10de-2204-00000003-0123456789abcdef");
    const std::array others{folder("10de-2204-00000003-0123456789abcdeg"), folder("10de-2204-0123456789abcdef"), folder("0123456789abcdef"), folder("10de-2204-00000003-0123456789abcdef-x"), folder("backup")};
    const auto stamp = [&](const std::filesystem::path& path, std::chrono::hours age) {
        auto used = path;
        used += ".used";
        Require(ShaderRecompiler::WriteFileAtomically(used, {}), "a stamp cannot be written");
        std::error_code error;
        std::filesystem::last_write_time(used, std::filesystem::file_time_type::clock::now() - age, error);
        return !error;
    };
    constexpr std::chrono::hours day{24};
    if (!stamp(active, 30 * day) || !stamp(recent, 13 * day) || !stamp(unused, 15 * day)) {
        std::puts("folder removal not checked: file times cannot be set here");
        return;
    }
    for (const auto& other : others) stamp(other, 30 * day);
    Require(PipelineBinaries::RemoveUnusedFolders(root, active) == 1, "not exactly one unused folder was removed");
    Require(!std::filesystem::exists(unused) && std::filesystem::exists(active) && std::filesystem::exists(recent), "the wrong folder was removed");
    for (const auto& other : others) Require(std::filesystem::exists(other), "a folder that is not a store was removed");
}

}

int main() {
    const auto base = std::filesystem::temp_directory_path() / ("aps5-pipeline-binaries-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const auto remove = [&] {
        std::error_code error;
        std::filesystem::remove_all(base, error);
    };
    try {
        std::filesystem::create_directories(base);
        setenv("ANYPS5_NO_SHADER_CACHE", "0", 1);
        setenv("APS5_HEADLESS_PIPELINE_CACHE", "1", 1);
        setenv("APS5_NO_PIPELINE_JOURNAL", "1", 1);
        unsetenv("APS5_PIPELINE_BINARIES");
        CheckFolders(base);
        const auto migrated = base / "migrated";
        SetCache(migrated);
        {
            const auto device = OpenVulkanTestDevice();
            if (!device) {
                remove();
                return VulkanTestSkipped;
            }
            if (device->Target().subgroupSize < Threads) {
                std::printf("skipped, subgroup size %u cannot hold a wave32\n", device->Target().subgroupSize);
                remove();
                return VulkanTestSkipped;
            }
        }
        Require(!RunDevice(Work::Dispatch).opened, "pipeline binaries are on without APS5_PIPELINE_BINARIES");
        Require(!std::filesystem::exists(migrated / "pipeline-binaries"), "a store folder was created without APS5_PIPELINE_BINARIES");
        const auto oldFiles = OldCacheFiles(migrated);
        Require(oldFiles.size() == 1, "the run without pipeline binaries did not save one pipeline cache file");
        const auto oldTime = std::filesystem::last_write_time(oldFiles.front());

        setenv("APS5_PIPELINE_BINARIES", "1", 1);
        const auto first = RunDevice(Work::Dispatch);
        if (!first.opened) {
            std::puts("skipped, the device does not offer pipeline binaries");
            remove();
            return VulkanTestSkipped;
        }
        Require(first.added.hits == 0 && first.added.misses == 1 && first.added.stored == 1 && first.added.failures == 0, "the first dispatch did not store its pipeline");
        Require(!first.proprietaryNvidia || first.added.compiled == 0, "the first dispatch did not take its pipeline from the old file");
        Require(OldCacheFiles(migrated) == oldFiles && std::filesystem::last_write_time(oldFiles.front()) == oldTime, "the old pipeline cache file was written");
        const auto second = RunDevice(Work::Dispatch);
        Require(second.opened && second.added.hits == 1 && second.added.misses == 0 && second.added.rejected == 0, "the second device did not create the dispatch's pipeline from the store");

        SetCache(base / "fresh");
        const auto compiled = RunDevice(Work::Dispatch);
        Require(compiled.opened && compiled.added.misses == 1 && compiled.added.fromOldFile == 0 && compiled.added.stored == 1, "a fresh store did not receive the dispatch's pipeline");
        const auto reused = RunDevice(Work::Dispatch);
        Require(reused.opened && reused.added.hits == 1 && reused.added.misses == 0, "the dispatch's pipeline was not created from the fresh store");

        const auto created = RunDevice(Work::EmptyPipeline);
        Require(created.added.misses == 1 && created.added.stored == 1, "the empty pipeline was not stored");
        ReplaceBinaryKey(created);
        const auto replaced = RunDevice(Work::EmptyPipeline);
        Require(replaced.added.hits + replaced.added.rejected == 1 && replaced.added.misses == replaced.added.rejected, "a changed entry neither created the pipeline nor was rejected");
        Require(!replaced.proprietaryNvidia || (replaced.added.rejected == 1 && replaced.added.stored == 1), "a changed entry was not rejected and stored again");
        const auto recovered = RunDevice(Work::EmptyPipeline);
        Require(recovered.added.hits == 1 && recovered.added.rejected == 0, "the pipeline was not created from the entry stored again");
        const auto both = RunDevice(Work::Both);
        Require(both.added.hits == 1 + RepeatedPipelines && both.added.misses == 0 && both.added.rejected == 0, "two pipelines of one store were not both created from it");
        Require(both.added.reused != 0, "no binary object was reused for a pipeline created again");
        remove();
        std::puts("pipeline binaries tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        remove();
        return 1;
    }
}
