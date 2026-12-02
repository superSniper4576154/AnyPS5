#include "PipelineBinaryStore.hpp"

namespace ShaderCachePack {

struct PipelineBinaryStore::State {};

PipelineBinaryStore::PipelineBinaryStore() = default;
PipelineBinaryStore::~PipelineBinaryStore() = default;

std::unique_ptr<PipelineBinaryStore> PipelineBinaryStore::Open(const std::filesystem::path&, const PipelineBinaryStoreOptions&, std::string& error) {
    error = "not built";
    return nullptr;
}

bool PipelineBinaryStore::Find(std::span<const std::byte>, StoredPipelineBinaries&) {
    return false;
}

bool PipelineBinaryStore::Store(std::span<const std::byte>, std::span<const PipelineBinaryPart>) {
    return false;
}

void PipelineBinaryStore::Reject(std::span<const std::byte>) {}

void PipelineBinaryStore::Flush() {}

void PipelineBinaryStore::Seal() {}

PipelineBinaryStoreStats PipelineBinaryStore::Stats() const {
    return {};
}

}
