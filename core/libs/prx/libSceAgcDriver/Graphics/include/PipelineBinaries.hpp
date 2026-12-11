#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_PIPELINEBINARIES_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_PIPELINEBINARIES_HPP

#include "prx/libSceAgcDriver/Graphics/include/Context.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>

namespace ShaderCachePack {
class PipelineBinaryStore;
}

namespace AgcDriver::Graphics {

class PipelineCache;

struct PipelineBinaryCounters {
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t compiled = 0;
    std::uint64_t fromDriverCache = 0;
    std::uint64_t fromOldFile = 0;
    std::uint64_t stored = 0;
    std::uint64_t storedBytes = 0;
    std::uint64_t notStored = 0;
    std::uint64_t rejected = 0;
    std::uint64_t failures = 0;
    std::uint64_t createNanoseconds = 0;
    std::uint64_t compileNanoseconds = 0;
    std::uint64_t readNanoseconds = 0;
    std::uint64_t reused = 0;
    std::uint64_t severalParts = 0;
    bool operator==(const PipelineBinaryCounters&) const = default;
};

class PipelineBinaries {
public:
    static constexpr std::chrono::seconds FlushInterval{10};
    static constexpr std::chrono::minutes OldFileIdleLimit{10};
    static constexpr std::chrono::hours UnusedFolderAge{24 * 14};

    [[nodiscard]] static bool Requested();
    [[nodiscard]] static std::unique_ptr<PipelineBinaries> Open(const Context& context, const VkPhysicalDeviceProperties& properties, bool driverCache, bool creationCacheControl);
    static std::size_t RemoveUnusedFolders(const std::filesystem::path& root, const std::filesystem::path& active);

    ~PipelineBinaries();
    PipelineBinaries(const PipelineBinaries&) = delete;
    PipelineBinaries& operator=(const PipelineBinaries&) = delete;

    [[nodiscard]] VkResult Create(VkPipelineCache cache, PipelineCacheSynchronization* synchronization, const VkComputePipelineCreateInfo& info, VkPipeline* pipeline, std::uint64_t moduleSalt = 0);
    [[nodiscard]] VkResult Create(VkPipelineCache cache, PipelineCacheSynchronization* synchronization, const VkGraphicsPipelineCreateInfo& info, VkPipeline* pipeline);
    [[nodiscard]] bool CreateFromStore(const VkComputePipelineCreateInfo& info, VkPipeline* pipeline, std::uint64_t moduleSalt = 0);
    void Flush();
    [[nodiscard]] PipelineBinaryCounters Counters() const;
    [[nodiscard]] const std::filesystem::path& Folder() const { return folder; }
    [[nodiscard]] std::uint64_t PipelinesAtOpen() const { return pipelinesAtOpen; }

private:
    class Handles;
    class SharedObjects;
    using Key = std::span<const std::byte>;

    PipelineBinaries(const Context& context, bool driverCache, bool creationCacheControl);
    VkResult createPipeline(VkPipelineCache cache, const VkComputePipelineCreateInfo& info, VkPipeline* pipeline) const;
    VkResult createPipeline(VkPipelineCache cache, const VkGraphicsPipelineCreateInfo& info, VkPipeline* pipeline) const;
    template<typename TInfo>
    bool readKey(const TInfo& info, VkPipelineBinaryKeyKHR& key) const;
    template<typename TInfo>
    VkResult create(VkPipelineCache cache, PipelineCacheSynchronization* synchronization, const TInfo& info, VkPipeline* pipeline, std::uint64_t moduleSalt);
    template<typename TInfo>
    VkResult createFrom(const TInfo& info, std::span<const VkPipelineBinaryKHR> binaries, VkPipeline* pipeline) const;
    template<typename TInfo>
    bool createFromStore(const TInfo& info, Key key, VkPipeline* pipeline);
    template<typename TInfo>
    bool createFromDriverCache(const TInfo& info, Key key, VkPipeline* pipeline);
    template<typename TInfo>
    bool createFromOldFile(const TInfo& info, Key key, VkPipeline* pipeline);
    template<typename TInfo>
    VkResult compile(const TInfo& info, Key key, VkPipeline* pipeline);
    VkResult acquire(const VkPipelineBinaryCreateInfoKHR& info, Handles& binaries) const;
    VkResult acquireFromDriverCache(const void* info, Handles& binaries) const;
    void keep(Key key, const Handles& binaries) noexcept;
    void openOldFile(const VkPhysicalDeviceProperties& properties);
    void closeOldFile();
    void report(bool final);
    void run();

    Context context;
    PFN_vkGetPipelineKeyKHR getKey = nullptr;
    PFN_vkCreatePipelineBinariesKHR createBinaries = nullptr;
    PFN_vkDestroyPipelineBinaryKHR destroyBinary = nullptr;
    PFN_vkGetPipelineBinaryDataKHR getData = nullptr;
    PFN_vkReleaseCapturedPipelineDataKHR releaseCaptured = nullptr;
    PFN_vkCreateComputePipelines createComputePipelines = nullptr;
    PFN_vkCreateGraphicsPipelines createGraphicsPipelines = nullptr;
    bool driverCache = false;
    bool creationCacheControl = false;
    std::filesystem::path folder;
    std::uint64_t pipelinesAtOpen = 0;
    std::unique_ptr<ShaderCachePack::PipelineBinaryStore> binaryStore;
    std::unique_ptr<SharedObjects> sharedObjects;
    std::mutex oldFileMutex;
    std::shared_ptr<PipelineCache> oldFile;
    std::atomic<bool> oldFileOpen{false};
    std::atomic<std::int64_t> oldFileUsed{0};
    std::atomic<std::uint64_t> hits{0}, misses{0}, compiled{0}, fromDriverCache{0}, fromOldFile{0}, stored{0}, storedBytes{0}, notStored{0}, rejected{0}, failures{0};
    std::atomic<std::uint64_t> createNanoseconds{0}, compileNanoseconds{0}, readNanoseconds{0}, reused{0}, severalParts{0};
    std::atomic<std::uint64_t> unflushed{0};
    PipelineBinaryCounters reported;
    std::mutex mutex;
    std::condition_variable wake;
    bool stopping = false;
    std::thread worker;
};

[[nodiscard]] VkResult CreatePipeline(const Context& context, VkPipelineCache cache, const VkComputePipelineCreateInfo& info, VkPipeline* pipeline, std::uint64_t moduleSalt = 0);
[[nodiscard]] VkResult CreatePipeline(const Context& context, VkPipelineCache cache, const VkGraphicsPipelineCreateInfo& info, VkPipeline* pipeline);

}

#endif
