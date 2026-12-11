#include "prx/libSceAgcDriver/Graphics/include/PipelineBinaries.hpp"
#include "prx/libSceAgcDriver/Graphics/include/PipelineCache.hpp"
#include "prx/libc/include/HostThread.hpp"
#include "prx/libc/include/RemoveTree.hpp"
#include "PipelineBinaryStore.hpp"
#include "ShaderCacheDirectory.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <optional>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

namespace AgcDriver::Graphics {

namespace {

using Clock = std::chrono::steady_clock;

constexpr VkPipelineCreateFlags ReturnEarlyFlags = VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT | VK_PIPELINE_CREATE_EARLY_RETURN_ON_FAILURE_BIT;
constexpr std::uint64_t DefaultLimitBytes = std::uint64_t{8192} << 20u;
constexpr const char* RootName = "pipeline-binaries";
constexpr const char* UsedSuffix = ".used";
constexpr const char* MigratingSuffix = ".migrating";

std::uint64_t NanosecondsSince(Clock::time_point start) {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
}

void SaltKey(VkPipelineBinaryKeyKHR& key, std::uint64_t salt) {
    if (salt == 0 || key.keySize == 0) return;
    std::array<std::byte, VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR + sizeof(salt)> text{};
    std::memcpy(text.data(), key.key, key.keySize);
    std::memcpy(text.data() + key.keySize, &salt, sizeof(salt));
    const auto mixed = ShaderRecompiler::HashBytes(std::span(text.data(), key.keySize + sizeof(salt)));
    for (std::uint32_t at = 0; at < key.keySize; ++at) key.key[at] ^= static_cast<std::uint8_t>(mixed >> (8u * (at % 8u)));
}

double Mebibytes(std::uint64_t bytes) {
    return static_cast<double>(bytes) / 1048576.0;
}

std::filesystem::path NativePath(const std::filesystem::path& path, std::error_code& error) {
#ifdef _WIN32
    return ShaderRecompiler::NativeCachePath_nid_no_patch(path, error);
#else
    (void)error;
    return path;
#endif
}

std::filesystem::path WithSuffix(std::filesystem::path path, const char* suffix) {
    path += suffix;
    return path;
}

bool IsStoreFolderName(std::string_view name) {
    constexpr std::array<std::pair<std::size_t, std::size_t>, 4> lengths{{{4, 8}, {4, 8}, {8, 8}, {16, 16}}};
    for (std::size_t field = 0; field < lengths.size(); ++field) {
        const auto end = field + 1 < lengths.size() ? name.find('-') : name.size();
        if (end == std::string_view::npos || end < lengths[field].first || end > lengths[field].second) return false;
        if (name.substr(0, end).find_first_not_of("0123456789abcdef") != std::string_view::npos) return false;
        name.remove_prefix(std::min(end + 1, name.size()));
    }
    return true;
}

bool IsPlainDirectory(const std::filesystem::path& path) {
#ifdef _WIN32
    const auto attributes = GetFileAttributesW(path.c_str());
    return attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_DIRECTORY) != 0 && (attributes & FILE_ATTRIBUTE_REPARSE_POINT) == 0;
#else
    std::error_code error;
    return std::filesystem::is_directory(std::filesystem::symlink_status(path, error));
#endif
}

std::optional<std::filesystem::file_time_type> WriteTime(const std::filesystem::path& path) {
    std::error_code error;
    const auto time = std::filesystem::last_write_time(path, error);
    if (error) return std::nullopt;
    return time;
}

std::optional<std::filesystem::file_time_type> LastUsed(const std::filesystem::path& folder) {
    if (const auto used = WriteTime(WithSuffix(folder, UsedSuffix))) return used;
    auto newest = WriteTime(folder);
    if (!newest) return std::nullopt;
    std::error_code error;
    File::ForEachDirectoryEntry(folder, error, [&](const auto& entry) {
        if (const auto time = WriteTime(entry)) newest = std::max(*newest, *time);
    });
    if (error) return std::nullopt;
    return newest;
}

bool HasOwnStages(const VkComputePipelineCreateInfo&) {
    return true;
}

bool HasOwnStages(const VkGraphicsPipelineCreateInfo& info) {
    return info.stageCount != 0;
}

bool SetsFlagsOrBinaries(const void* chain) {
    for (auto* next = static_cast<const VkBaseInStructure*>(chain); next != nullptr; next = next->pNext) {
        if (next->sType == VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR || next->sType == VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR) return true;
    }
    return false;
}

bool LacksResources(VkResult result) {
    return result == VK_ERROR_OUT_OF_HOST_MEMORY || result == VK_ERROR_OUT_OF_DEVICE_MEMORY || result == VK_ERROR_DEVICE_LOST;
}

#if defined(_WIN32) && defined(__x86_64__)
[[gnu::noinline]] VkResult GlobalPipelineKey(PFN_vkGetPipelineKeyKHR getKey, VkDevice device, VkPipelineBinaryKeyKHR* key) {
    const auto result = getKey(device, nullptr, key);
    __asm__ volatile("" : : : "rbx", "rsi", "rdi", "r12", "r13", "r14", "r15");
    return result;
}
#else
VkResult GlobalPipelineKey(PFN_vkGetPipelineKeyKHR getKey, VkDevice device, VkPipelineBinaryKeyKHR* key) {
    return getKey(device, nullptr, key);
}
#endif

std::uint64_t LimitBytes() {
    const char* text = std::getenv("APS5_PIPELINE_BINARIES_MIB");
    if (text == nullptr || *text == '\0') return DefaultLimitBytes;
    const auto value = PipelineCache::ParseSetting(text, 20u);
    if (value.has_value() && *value != 0) return *value;
    std::fprintf(stderr, "[pipeline-binaries] ignoring APS5_PIPELINE_BINARIES_MIB=%s: not a whole number above 0 in range; using the default\n", text);
    return DefaultLimitBytes;
}

}

class PipelineBinaries::Handles {
public:
    Handles(VkDevice device, PFN_vkDestroyPipelineBinaryKHR destroy) : device(device), destroy(destroy) {}
    ~Handles() { Clear(); }
    Handles(const Handles&) = delete;
    Handles& operator=(const Handles&) = delete;

    void Clear() {
        for (const auto binary : values) {
            if (binary != VK_NULL_HANDLE) destroy(device, binary, nullptr);
        }
        values.clear();
    }

    std::vector<VkPipelineBinaryKHR> values;

private:
    VkDevice device;
    PFN_vkDestroyPipelineBinaryKHR destroy;
};

class PipelineBinaries::SharedObjects {
public:
    using Identity = ShaderCachePack::Hash128;

    class Object {
    public:
        Object(VkDevice device, PFN_vkDestroyPipelineBinaryKHR destroy) : device(device), destroy(destroy) {}
        ~Object() {
            if (binary != VK_NULL_HANDLE) destroy(device, binary, nullptr);
        }
        Object(const Object&) = delete;
        Object& operator=(const Object&) = delete;
        VkPipelineBinaryKHR binary = VK_NULL_HANDLE;

    private:
        VkDevice device;
        PFN_vkDestroyPipelineBinaryKHR destroy;
    };

    [[nodiscard]] std::shared_ptr<const Object> Find(const Identity& identity) {
        std::lock_guard lock(mutex);
        const auto found = std::ranges::find(held, identity, &Held::identity);
        if (found == held.end()) return nullptr;
        std::rotate(held.begin(), found, found + 1);
        return held.front().object;
    }

    void Offer(const Identity& identity, std::size_t size, std::shared_ptr<const Object> object) noexcept try {
        if (size > MaximumBytes) return;
        std::vector<Held> dropped;
        std::lock_guard lock(mutex);
        auto& last = seen[identity[0] % seen.size()];
        if (std::exchange(last, identity) != identity || std::ranges::find(held, identity, &Held::identity) != held.end()) return;
        dropped.reserve(held.size());
        held.reserve(MaximumObjects);
        while (held.size() >= MaximumObjects || heldBytes + size > MaximumBytes) {
            heldBytes -= held.back().size;
            dropped.push_back(std::move(held.back()));
            held.pop_back();
        }
        held.insert(held.begin(), Held{identity, size, std::move(object)});
        heldBytes += size;
    } catch (const std::exception&) {
        return;
    }

    void Drop(std::span<const Identity> identities) {
        std::vector<Held> dropped;
        std::lock_guard lock(mutex);
        for (const auto& identity : identities) {
            const auto found = std::ranges::find(held, identity, &Held::identity);
            if (found == held.end()) continue;
            heldBytes -= found->size;
            dropped.push_back(std::move(*found));
            held.erase(found);
        }
    }

private:
    static constexpr std::size_t MaximumObjects = 32;
    static constexpr std::size_t MaximumBytes = std::size_t{64} << 20u;

    struct Held {
        Identity identity{};
        std::size_t size = 0;
        std::shared_ptr<const Object> object;
    };

    std::mutex mutex;
    std::vector<Held> held;
    std::size_t heldBytes = 0;
    std::array<Identity, 4096> seen{};
};

bool PipelineBinaries::Requested() {
    const char* text = std::getenv("APS5_PIPELINE_BINARIES");
    if (text == nullptr || *text == '\0' || std::string_view(text) == "0") return false;
    return !ShaderRecompiler::ShaderCacheDirectory().empty();
}

PipelineBinaries::PipelineBinaries(const Context& context, bool driverCache, bool creationCacheControl) : context(context), driverCache(driverCache), creationCacheControl(creationCacheControl) {
    getKey = context.Function<PFN_vkGetPipelineKeyKHR>("vkGetPipelineKeyKHR");
    createBinaries = context.Function<PFN_vkCreatePipelineBinariesKHR>("vkCreatePipelineBinariesKHR");
    destroyBinary = context.Function<PFN_vkDestroyPipelineBinaryKHR>("vkDestroyPipelineBinaryKHR");
    getData = context.Function<PFN_vkGetPipelineBinaryDataKHR>("vkGetPipelineBinaryDataKHR");
    releaseCaptured = context.Function<PFN_vkReleaseCapturedPipelineDataKHR>("vkReleaseCapturedPipelineDataKHR");
    createComputePipelines = context.Function<PFN_vkCreateComputePipelines>("vkCreateComputePipelines");
    createGraphicsPipelines = context.Function<PFN_vkCreateGraphicsPipelines>("vkCreateGraphicsPipelines");
    sharedObjects = std::make_unique<SharedObjects>();
}

std::unique_ptr<PipelineBinaries> PipelineBinaries::Open(const Context& context, const VkPhysicalDeviceProperties& properties, bool driverCache, bool creationCacheControl) try {
    const auto cacheRoot = ShaderRecompiler::ShaderCacheDirectory();
    if (cacheRoot.empty()) return nullptr;
    std::unique_ptr<PipelineBinaries> binaries(new PipelineBinaries(context, driverCache, creationCacheControl));
    VkPipelineBinaryKeyKHR globalKey{VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
    const auto result = GlobalPipelineKey(binaries->getKey, context.device, &globalKey);
    if (result != VK_SUCCESS || globalKey.keySize == 0 || globalKey.keySize > VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR) {
        std::fprintf(stderr, "[pipeline-binaries] off: the driver gives no global pipeline key (Vulkan result %d)\n", static_cast<int>(result));
        return nullptr;
    }
    std::vector<std::byte> identity(VK_UUID_SIZE + globalKey.keySize);
    std::memcpy(identity.data(), properties.pipelineCacheUUID, VK_UUID_SIZE);
    std::memcpy(identity.data() + VK_UUID_SIZE, globalKey.key, globalKey.keySize);
    char name[64];
    std::snprintf(name, sizeof(name), "%04x-%04x-%08x-%016llx", properties.vendorID, properties.deviceID, properties.driverVersion, static_cast<unsigned long long>(ShaderRecompiler::HashBytes(identity)));
    const auto folder = cacheRoot / RootName / name;
    std::error_code error;
    const auto native = NativePath(folder, error);
    if (!error) std::filesystem::create_directories(native, error);
    std::string reason = error ? error.message() : std::string();
    ShaderCachePack::PipelineBinaryStoreOptions options;
    options.maximumBytes = LimitBytes();
    if (!error) binaries->binaryStore = ShaderCachePack::PipelineBinaryStore::Open(native, options, reason);
    if (binaries->binaryStore == nullptr) {
        std::fprintf(stderr, "[pipeline-binaries] off: the store in %s cannot be opened (%s); pipelines stay in the Vulkan pipeline cache\n", folder.string().c_str(), reason.empty() ? "no reason given" : reason.c_str());
        return nullptr;
    }
    binaries->folder = folder;
    static_cast<void>(ShaderRecompiler::WriteFileAtomically(WithSuffix(folder, UsedSuffix), {}));
    const auto stats = binaries->binaryStore->Stats();
    binaries->pipelinesAtOpen = stats.pipelines;
    std::fprintf(stderr, "[pipeline-binaries] %s: %llu pipelines, %.1f MiB, %llu generations, limit %.0f MiB, %llu parts\n", folder.string().c_str(), static_cast<unsigned long long>(stats.pipelines), Mebibytes(stats.bytes), static_cast<unsigned long long>(stats.generations), Mebibytes(options.maximumBytes), static_cast<unsigned long long>(stats.parts));
    binaries->openOldFile(properties);
    binaries->worker = Libc::StartHostThread([self = binaries.get()] { self->run(); });
    return binaries;
} catch (const std::exception& failure) {
    std::fprintf(stderr, "[pipeline-binaries] off: %s\n", failure.what());
    return nullptr;
}

PipelineBinaries::~PipelineBinaries() {
    if (worker.joinable()) {
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        wake.notify_all();
        worker.join();
    }
    oldFile.reset();
    if (binaryStore == nullptr) return;
    try {
        report(true);
        binaryStore->Seal();
    } catch (const std::exception& failure) {
        std::fprintf(stderr, "[pipeline-binaries] cannot finish the store: %s\n", failure.what());
    }
}

std::size_t PipelineBinaries::RemoveUnusedFolders(const std::filesystem::path& root, const std::filesystem::path& active) {
    std::error_code error;
    const auto nativeRoot = NativePath(root, error);
    if (error) return 0;
    const auto now = std::filesystem::file_time_type::clock::now();
    std::vector<std::filesystem::path> unused;
    File::ForEachDirectoryEntry(nativeRoot, error, [&](const auto& entry) {
        const auto name = entry.filename().string();
        if (entry.filename() == active.filename() || !IsStoreFolderName(name) || !IsPlainDirectory(entry)) return;
        if (const auto used = LastUsed(entry); used && now - *used > UnusedFolderAge) unused.push_back(entry);
    });
    std::size_t removed = 0;
    for (const auto& folder : unused) {
        std::error_code removeError;
        RemoveTree(folder, removeError);
        if (removeError) {
            std::fprintf(stderr, "[pipeline-binaries] cannot remove the unused folder %s: %s\n", folder.filename().string().c_str(), removeError.message().c_str());
            continue;
        }
        for (const auto* suffix : {UsedSuffix, MigratingSuffix}) std::filesystem::remove(WithSuffix(folder, suffix), removeError);
        std::fprintf(stderr, "[pipeline-binaries] removed %s, unused for 14 days\n", folder.filename().string().c_str());
        ++removed;
    }
    return removed;
}

VkResult PipelineBinaries::createPipeline(VkPipelineCache cache, const VkComputePipelineCreateInfo& info, VkPipeline* pipeline) const {
    *pipeline = VK_NULL_HANDLE;
    return createComputePipelines(context.device, cache, 1, &info, nullptr, pipeline);
}

VkResult PipelineBinaries::createPipeline(VkPipelineCache cache, const VkGraphicsPipelineCreateInfo& info, VkPipeline* pipeline) const {
    *pipeline = VK_NULL_HANDLE;
    return createGraphicsPipelines(context.device, cache, 1, &info, nullptr, pipeline);
}

VkResult PipelineBinaries::Create(VkPipelineCache cache, PipelineCacheSynchronization* synchronization, const VkComputePipelineCreateInfo& info, VkPipeline* pipeline, std::uint64_t moduleSalt) {
    return create(cache, synchronization, info, pipeline, moduleSalt);
}

VkResult PipelineBinaries::Create(VkPipelineCache cache, PipelineCacheSynchronization* synchronization, const VkGraphicsPipelineCreateInfo& info, VkPipeline* pipeline) {
    return create(cache, synchronization, info, pipeline, 0);
}

template<typename TInfo>
bool PipelineBinaries::readKey(const TInfo& info, VkPipelineBinaryKeyKHR& key) const {
    auto described = info;
    const VkPipelineCreateInfoKHR keyInfo{VK_STRUCTURE_TYPE_PIPELINE_CREATE_INFO_KHR, &described};
    return getKey(context.device, &keyInfo, &key) == VK_SUCCESS && key.keySize != 0 && key.keySize <= VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR;
}

bool PipelineBinaries::CreateFromStore(const VkComputePipelineCreateInfo& info, VkPipeline* pipeline, std::uint64_t moduleSalt) {
    auto described = info;
    described.flags &= ~ReturnEarlyFlags;
    VkPipelineBinaryKeyKHR driverKey{VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
    if (!readKey(described, driverKey)) return false;
    SaltKey(driverKey, moduleSalt);
    return createFromStore(described, std::as_bytes(std::span(driverKey.key, driverKey.keySize)), pipeline);
}

template<typename TInfo>
VkResult PipelineBinaries::create(VkPipelineCache cache, PipelineCacheSynchronization* synchronization, const TInfo& info, VkPipeline* pipeline, std::uint64_t moduleSalt) {
    const auto createWithoutStore = [&] {
        const auto lock = synchronization != nullptr ? synchronization->LockForPipelineUse() : PipelineCacheSynchronization::PipelineUseLock{};
        return createPipeline(cache, info, pipeline);
    };
    if (cache == VK_NULL_HANDLE || !HasOwnStages(info) || SetsFlagsOrBinaries(info.pNext)) return createWithoutStore();
    auto described = info;
    described.flags &= ~ReturnEarlyFlags;
    VkPipelineBinaryKeyKHR driverKey{VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
    if (!readKey(described, driverKey)) {
        failures.fetch_add(1, std::memory_order_relaxed);
        return createWithoutStore();
    }
    const std::span keyBytes(driverKey.key, driverKey.keySize);
    if (std::ranges::all_of(keyBytes, [](std::uint8_t byte) { return byte == 0; })) return createWithoutStore();
    SaltKey(driverKey, moduleSalt);
    const auto key = std::as_bytes(keyBytes);
    if (createFromStore(described, key, pipeline)) return VK_SUCCESS;
    misses.fetch_add(1, std::memory_order_relaxed);
    if (createFromDriverCache(described, key, pipeline) || createFromOldFile(described, key, pipeline)) return VK_SUCCESS;
    const auto result = compile(info, key, pipeline);
    if (result == VK_SUCCESS || result == VK_PIPELINE_COMPILE_REQUIRED || LacksResources(result)) return result;
    failures.fetch_add(1, std::memory_order_relaxed);
    return createWithoutStore();
}

template<typename TInfo>
VkResult PipelineBinaries::createFrom(const TInfo& info, std::span<const VkPipelineBinaryKHR> binaries, VkPipeline* pipeline) const {
    const VkPipelineBinaryInfoKHR binaryInfo{VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR, info.pNext, static_cast<std::uint32_t>(binaries.size()), binaries.data()};
    auto create = info;
    create.pNext = &binaryInfo;
    return createPipeline(VK_NULL_HANDLE, create, pipeline);
}

template<typename TInfo>
bool PipelineBinaries::createFromStore(const TInfo& info, Key key, VkPipeline* pipeline) try {
    ShaderCachePack::StoredPipelineBinaries found;
    if (!binaryStore->Find(key, found)) return false;
    const auto started = Clock::now();
    VkResult result = VK_ERROR_UNKNOWN;
    const auto usable = [](const ShaderCachePack::PipelineBinaryPart& part) { return !part.key.empty() && part.key.size() <= VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR && !part.data.empty(); };
    if (!found.parts.empty() && std::ranges::all_of(found.parts, usable)) {
        std::vector<std::shared_ptr<const SharedObjects::Object>> objects(found.parts.size());
        std::vector<std::size_t> missing;
        std::vector<VkPipelineBinaryKeyKHR> keys;
        std::vector<VkPipelineBinaryDataKHR> data;
        for (std::size_t index = 0; index < found.parts.size(); ++index) {
            objects[index] = sharedObjects->Find(found.identities[index]);
            if (objects[index] != nullptr) continue;
            missing.push_back(index);
            const auto& part = found.parts[index];
            auto& partKey = keys.emplace_back(VkPipelineBinaryKeyKHR{VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR});
            partKey.keySize = static_cast<std::uint32_t>(part.key.size());
            std::memcpy(partKey.key, part.key.data(), part.key.size());
            data.push_back({part.data.size(), const_cast<std::byte*>(part.data.data())});
        }
        result = VK_SUCCESS;
        if (!missing.empty()) {
            const VkPipelineBinaryKeysAndDataKHR keysAndData{static_cast<std::uint32_t>(keys.size()), keys.data(), data.data()};
            VkPipelineBinaryCreateInfoKHR create{VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR};
            create.pKeysAndDataInfo = &keysAndData;
            Handles created(context.device, destroyBinary);
            result = acquire(create, created);
            for (std::size_t at = 0; at < created.values.size(); ++at) {
                auto object = std::make_shared<SharedObjects::Object>(context.device, destroyBinary);
                object->binary = std::exchange(created.values[at], VK_NULL_HANDLE);
                objects[missing[at]] = std::move(object);
            }
        }
        if (result == VK_SUCCESS) {
            std::vector<VkPipelineBinaryKHR> binaries;
            for (const auto& object : objects) binaries.push_back(object->binary);
            result = createFrom(info, binaries, pipeline);
        }
        if (result == VK_SUCCESS) {
            reused.fetch_add(objects.size() - missing.size(), std::memory_order_relaxed);
            for (const auto index : missing) sharedObjects->Offer(found.identities[index], found.parts[index].data.size(), objects[index]);
        } else sharedObjects->Drop(found.identities);
    }
    if (result == VK_SUCCESS) {
        hits.fetch_add(1, std::memory_order_relaxed);
        createNanoseconds.fetch_add(NanosecondsSince(started), std::memory_order_relaxed);
        return true;
    }
    if (LacksResources(result)) {
        failures.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    rejected.fetch_add(1, std::memory_order_relaxed);
    binaryStore->Reject(key);
    return false;
} catch (const std::exception&) {
    failures.fetch_add(1, std::memory_order_relaxed);
    return false;
}

template<typename TInfo>
bool PipelineBinaries::createFromDriverCache(const TInfo& info, Key key, VkPipeline* pipeline) try {
    if (!driverCache) return false;
    const auto started = Clock::now();
    Handles binaries(context.device, destroyBinary);
    if (acquireFromDriverCache(&info, binaries) != VK_SUCCESS || createFrom(info, binaries.values, pipeline) != VK_SUCCESS) return false;
    fromDriverCache.fetch_add(1, std::memory_order_relaxed);
    createNanoseconds.fetch_add(NanosecondsSince(started), std::memory_order_relaxed);
    keep(key, binaries);
    return true;
} catch (const std::exception&) {
    failures.fetch_add(1, std::memory_order_relaxed);
    return false;
}

template<typename TInfo>
bool PipelineBinaries::createFromOldFile(const TInfo& info, Key key, VkPipeline* pipeline) {
    if (!oldFileOpen.load(std::memory_order_acquire)) return false;
    std::shared_ptr<PipelineCache> file;
    {
        std::lock_guard lock(oldFileMutex);
        file = oldFile;
    }
    if (file == nullptr) return false;
    const auto started = Clock::now();
    auto strict = info;
    strict.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
    if (createPipeline(file->Handle(), strict, pipeline) != VK_SUCCESS) return false;
    fromOldFile.fetch_add(1, std::memory_order_relaxed);
    createNanoseconds.fetch_add(NanosecondsSince(started), std::memory_order_relaxed);
    oldFileUsed.store(Clock::now().time_since_epoch().count(), std::memory_order_relaxed);
    try {
        Handles binaries(context.device, destroyBinary);
        if (acquireFromDriverCache(&info, binaries) == VK_SUCCESS) keep(key, binaries);
        else notStored.fetch_add(1, std::memory_order_relaxed);
    } catch (const std::exception&) {
        failures.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}

template<typename TInfo>
VkResult PipelineBinaries::compile(const TInfo& info, Key key, VkPipeline* pipeline) {
    const auto started = Clock::now();
    VkPipelineCreateFlags2CreateInfoKHR flags{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR, info.pNext};
    flags.flags = static_cast<VkPipelineCreateFlags2KHR>(info.flags) | VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR;
    auto create = info;
    create.pNext = &flags;
    const auto result = createPipeline(VK_NULL_HANDLE, create, pipeline);
    if (result != VK_SUCCESS) return result;
    compiled.fetch_add(1, std::memory_order_relaxed);
    compileNanoseconds.fetch_add(NanosecondsSince(started), std::memory_order_relaxed);
    try {
        VkPipelineBinaryCreateInfoKHR captured{VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR};
        captured.pipeline = *pipeline;
        Handles binaries(context.device, destroyBinary);
        const auto acquired = acquire(captured, binaries);
        if (std::is_same_v<TInfo, VkComputePipelineCreateInfo> && binaries.values.size() > 1) severalParts.fetch_add(1, std::memory_order_relaxed);
        if (acquired == VK_SUCCESS) keep(key, binaries);
        else failures.fetch_add(1, std::memory_order_relaxed);
    } catch (const std::exception&) {
        failures.fetch_add(1, std::memory_order_relaxed);
    }
    const VkReleaseCapturedPipelineDataInfoKHR release{VK_STRUCTURE_TYPE_RELEASE_CAPTURED_PIPELINE_DATA_INFO_KHR, nullptr, *pipeline};
    static_cast<void>(releaseCaptured(context.device, &release, nullptr));
    return VK_SUCCESS;
}

VkResult PipelineBinaries::acquire(const VkPipelineBinaryCreateInfoKHR& info, Handles& binaries) const {
    VkPipelineBinaryHandlesInfoKHR list{VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR};
    if (info.pKeysAndDataInfo != nullptr) list.pipelineBinaryCount = info.pKeysAndDataInfo->binaryCount;
    else if (const auto counted = createBinaries(context.device, &info, nullptr, &list); counted != VK_SUCCESS) return counted;
    if (list.pipelineBinaryCount == 0) return VK_PIPELINE_BINARY_MISSING_KHR;
    binaries.values.assign(list.pipelineBinaryCount, VK_NULL_HANDLE);
    list.pPipelineBinaries = binaries.values.data();
    const auto expected = list.pipelineBinaryCount;
    const auto result = createBinaries(context.device, &info, nullptr, &list);
    if (result == VK_SUCCESS && list.pipelineBinaryCount == expected && std::ranges::find(binaries.values, VkPipelineBinaryKHR{VK_NULL_HANDLE}) == binaries.values.end()) return VK_SUCCESS;
    binaries.Clear();
    return result == VK_SUCCESS ? VK_PIPELINE_BINARY_MISSING_KHR : result;
}

VkResult PipelineBinaries::acquireFromDriverCache(const void* info, Handles& binaries) const {
    const VkPipelineCreateInfoKHR pipelineInfo{VK_STRUCTURE_TYPE_PIPELINE_CREATE_INFO_KHR, const_cast<void*>(info)};
    VkPipelineBinaryCreateInfoKHR create{VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR};
    create.pPipelineCreateInfo = &pipelineInfo;
    return acquire(create, binaries);
}

void PipelineBinaries::keep(Key key, const Handles& binaries) noexcept try {
    const auto started = Clock::now();
    struct Captured {
        VkPipelineBinaryKeyKHR key{VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
        std::unique_ptr<std::byte[]> data;
        std::size_t size = 0;
    };
    std::vector<Captured> captured(binaries.values.size());
    for (std::size_t index = 0; index < captured.size(); ++index) {
        auto& item = captured[index];
        const VkPipelineBinaryDataInfoKHR info{VK_STRUCTURE_TYPE_PIPELINE_BINARY_DATA_INFO_KHR, nullptr, binaries.values[index]};
        auto result = getData(context.device, &info, &item.key, &item.size, nullptr);
        if (result == VK_SUCCESS && item.size != 0) {
            item.data = std::make_unique_for_overwrite<std::byte[]>(item.size);
            result = getData(context.device, &info, &item.key, &item.size, item.data.get());
        }
        if (result != VK_SUCCESS || item.size == 0 || item.key.keySize == 0 || item.key.keySize > VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR) {
            failures.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
    readNanoseconds.fetch_add(NanosecondsSince(started), std::memory_order_relaxed);
    std::vector<ShaderCachePack::PipelineBinaryPart> parts;
    parts.reserve(captured.size());
    for (const auto& item : captured) parts.push_back({std::as_bytes(std::span(item.key.key, item.key.keySize)), {item.data.get(), item.size}});
    std::uint64_t written = 0;
    if (!binaryStore->Store(key, parts, &written)) {
        notStored.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    stored.fetch_add(1, std::memory_order_relaxed);
    storedBytes.fetch_add(written, std::memory_order_relaxed);
    unflushed.fetch_add(1, std::memory_order_relaxed);
} catch (const std::exception&) {
    failures.fetch_add(1, std::memory_order_relaxed);
}

void PipelineBinaries::openOldFile(const VkPhysicalDeviceProperties& properties) try {
    if (!driverCache || !creationCacheControl) return;
    std::error_code error;
    const auto marker = WithSuffix(folder, MigratingSuffix);
    const auto nativeMarker = NativePath(marker, error);
    if (error) return;
    if (binaryStore->Stats().pipelines != 0 && !std::filesystem::exists(nativeMarker, error)) return;
    auto file = std::make_shared<PipelineCache>(context, properties, true, PipelineCacheRole::ReadOnly);
    if (file->LoadedBytes() == 0) {
        std::filesystem::remove(nativeMarker, error);
        return;
    }
    static_cast<void>(ShaderRecompiler::WriteFileAtomically(marker, {}));
    std::fprintf(stderr, "[pipeline-binaries] pipelines missing here are taken from that pipeline cache file (%.1f MiB), until none was for %lld minutes; it is not written\n", Mebibytes(file->LoadedBytes()), static_cast<long long>(OldFileIdleLimit.count()));
    oldFile = std::move(file);
    oldFileUsed.store(Clock::now().time_since_epoch().count(), std::memory_order_relaxed);
    oldFileOpen.store(true, std::memory_order_release);
} catch (const std::exception& failure) {
    std::fprintf(stderr, "[pipeline-binaries] not reading the old pipeline cache file: %s\n", failure.what());
}

void PipelineBinaries::closeOldFile() {
    std::shared_ptr<PipelineCache> file;
    {
        std::lock_guard lock(oldFileMutex);
        oldFileOpen.store(false, std::memory_order_release);
        file = std::move(oldFile);
    }
    std::error_code error;
    const auto marker = NativePath(WithSuffix(folder, MigratingSuffix), error);
    if (!error) std::filesystem::remove(marker, error);
    std::fprintf(stderr, "[pipeline-binaries] done with the old pipeline cache file: %llu pipelines taken from it\n", static_cast<unsigned long long>(fromOldFile.load(std::memory_order_relaxed)));
}

void PipelineBinaries::Flush() {
    if (unflushed.exchange(0, std::memory_order_relaxed) != 0) binaryStore->Flush();
}

PipelineBinaryCounters PipelineBinaries::Counters() const {
    const auto read = [](const std::atomic<std::uint64_t>& value) { return value.load(std::memory_order_relaxed); };
    return {read(hits), read(misses), read(compiled), read(fromDriverCache), read(fromOldFile), read(stored), read(storedBytes), read(notStored), read(rejected), read(failures), read(createNanoseconds), read(compileNanoseconds), read(readNanoseconds), read(reused), read(severalParts)};
}

void PipelineBinaries::report(bool final) {
    const auto totals = Counters();
    const auto from = final ? PipelineBinaryCounters{} : reported;
    if (totals == from) return;
    const auto delta = [&](std::uint64_t PipelineBinaryCounters::*member) { return static_cast<unsigned long long>(totals.*member - from.*member); };
    const auto milliseconds = [&](std::uint64_t PipelineBinaryCounters::*member) { return static_cast<double>(totals.*member - from.*member) / 1e6; };
    using Counts = PipelineBinaryCounters;
    std::fprintf(stderr, "[pipeline-binaries] %s: %llu hits, %llu misses (%llu compiled in %.0f ms, %llu from the driver's cache, %llu from the old file), %llu stored (%.1f MiB, read in %.1f ms), %llu not stored, %llu rejected, %llu failures; created from binaries or a cache in %.1f ms (totals: %llu hits, %llu misses), %llu binary objects reused\n",
                 final ? "run" : "10 s", delta(&Counts::hits), delta(&Counts::misses), delta(&Counts::compiled), milliseconds(&Counts::compileNanoseconds), delta(&Counts::fromDriverCache), delta(&Counts::fromOldFile),
                 delta(&Counts::stored), Mebibytes(totals.storedBytes - from.storedBytes), milliseconds(&Counts::readNanoseconds), delta(&Counts::notStored), delta(&Counts::rejected), delta(&Counts::failures), milliseconds(&Counts::createNanoseconds),
                 static_cast<unsigned long long>(totals.hits), static_cast<unsigned long long>(totals.misses), delta(&Counts::reused));
    reported = totals;
}

void PipelineBinaries::run() {
    const auto guarded = [](auto&& work) {
        try {
            work();
        } catch (const std::exception& failure) {
            std::fprintf(stderr, "[pipeline-binaries] %s\n", failure.what());
        }
    };
    guarded([&] { RemoveUnusedFolders(folder.parent_path(), folder); });
    std::unique_lock lock(mutex);
    while (!wake.wait_for(lock, FlushInterval, [&] { return stopping; })) {
        lock.unlock();
        guarded([&] { Flush(); });
        guarded([&] {
            const Clock::time_point used{Clock::duration(oldFileUsed.load(std::memory_order_relaxed))};
            if (oldFileOpen.load(std::memory_order_acquire) && Clock::now() - used > OldFileIdleLimit) closeOldFile();
        });
        report(false);
        lock.lock();
    }
}

VkResult CreatePipeline(const Context& context, VkPipelineCache cache, const VkComputePipelineCreateInfo& info, VkPipeline* pipeline, std::uint64_t moduleSalt) {
    if (context.pipelineBinaries != nullptr) return context.pipelineBinaries->Create(cache, context.pipelineCacheSynchronization, info, pipeline, moduleSalt);
    const auto lock = context.LockPipelineCacheForUse();
    return context.Function<PFN_vkCreateComputePipelines>("vkCreateComputePipelines")(context.device, cache, 1, &info, nullptr, pipeline);
}

VkResult CreatePipeline(const Context& context, VkPipelineCache cache, const VkGraphicsPipelineCreateInfo& info, VkPipeline* pipeline) {
    if (context.pipelineBinaries != nullptr) return context.pipelineBinaries->Create(cache, context.pipelineCacheSynchronization, info, pipeline);
    const auto lock = context.LockPipelineCacheForUse();
    return context.Function<PFN_vkCreateGraphicsPipelines>("vkCreateGraphicsPipelines")(context.device, cache, 1, &info, nullptr, pipeline);
}

}
