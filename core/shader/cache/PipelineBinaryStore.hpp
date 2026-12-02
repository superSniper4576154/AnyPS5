#pragma once
#include "ShaderCacheStore.hpp"
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ShaderCachePack {

struct PipelineBinaryPart {
    std::span<const std::byte> key;
    std::span<const std::byte> data;
};

struct StoredPipelineBinaries {
    std::shared_ptr<const void> owner;
    std::vector<PipelineBinaryPart> parts;
    std::vector<Hash128> identities;
};

struct PipelineBinaryStoreOptions {
    std::uint64_t maximumBytes = 8ull << 30u;
    std::uint64_t segmentBytes = 64ull << 20u;
};

struct PipelineBinaryStoreStats {
    std::uint64_t pipelines = 0;
    std::uint64_t parts = 0;
    std::uint64_t bytes = 0;
    std::uint64_t generations = 0;
    std::uint64_t carriedForward = 0;
    std::uint64_t carriedParts = 0;
    std::uint64_t rejected = 0;
};

class PipelineBinaryStore {
public:
    [[nodiscard]] static std::unique_ptr<PipelineBinaryStore> Open(const std::filesystem::path& directory, const PipelineBinaryStoreOptions& options, std::string& error);
    ~PipelineBinaryStore();
    PipelineBinaryStore(const PipelineBinaryStore&) = delete;
    PipelineBinaryStore& operator=(const PipelineBinaryStore&) = delete;
    [[nodiscard]] bool Find(std::span<const std::byte> pipelineKey, StoredPipelineBinaries& binaries);
    [[nodiscard]] bool Store(std::span<const std::byte> pipelineKey, std::span<const PipelineBinaryPart> parts, std::uint64_t* writtenBytes = nullptr);
    void Reject(std::span<const std::byte> pipelineKey);
    void Flush();
    void Seal();
    [[nodiscard]] PipelineBinaryStoreStats Stats() const;

private:
    PipelineBinaryStore();
    struct State;
    std::unique_ptr<State> state;
};

}
