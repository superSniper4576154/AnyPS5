#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ShaderCachePack {

using Hash128 = std::array<std::uint64_t, 2>;
inline constexpr std::uint32_t NoBlob = 0xffffffffu;

[[nodiscard]] Hash128 ContentHash(std::span<const std::byte> bytes);
[[nodiscard]] std::optional<Hash128> EntryNameHash(std::string_view fileName);

enum class BlobKind : std::uint8_t { Meta = 1, Module = 2, Raw = 3 };

struct CompressOptions {
    int level = 12;
    bool longDistanceMatching = true;
};

struct BlobRequest {
    BlobKind kind = BlobKind::Raw;
    std::span<const std::byte> bytes;
    std::uint32_t baseBlob = NoBlob;
    std::span<const std::byte> baseBytes{};
    std::uint32_t dictionary = NoBlob;
    std::span<const std::byte> encoded{};
};

struct CompressedBlob {
    BlobKind kind = BlobKind::Raw;
    std::uint32_t baseBlob = NoBlob;
    std::uint32_t dictionary = NoBlob;
    std::uint64_t rawBytes = 0;
    std::uint64_t encodedBytes = 0;
    Hash128 rawHash{};
    std::vector<std::byte> data;
};

class Compressor {
public:
    Compressor(CompressOptions options, std::span<const std::vector<std::byte>> dictionaries);
    ~Compressor();
    Compressor(const Compressor&) = delete;
    Compressor& operator=(const Compressor&) = delete;
    [[nodiscard]] CompressedBlob Compress(const BlobRequest& request);

private:
    struct State;
    std::unique_ptr<State> state;
};

[[nodiscard]] std::vector<std::byte> TrainDictionary(std::span<const std::span<const std::byte>> samples, std::size_t capacityBytes);

struct EntryRecord {
    Hash128 name{};
    std::uint32_t metaBlob = NoBlob;
    std::uint32_t moduleBlob = NoBlob;
    std::uint64_t moduleOffset = 0;
};

struct BlobInfo {
    BlobKind kind = BlobKind::Raw;
    std::uint32_t baseBlob = NoBlob;
    std::uint32_t dictionary = NoBlob;
    std::uint64_t rawBytes = 0;
    std::uint64_t encodedBytes = 0;
    std::uint64_t storedBytes = 0;
    Hash128 rawHash{};
};

struct PackSummary {
    std::uint64_t entries = 0;
    std::uint64_t blobs = 0;
    std::uint64_t dictionaries = 0;
    std::uint64_t dictionaryBytes = 0;
    std::uint64_t indexBytes = 0;
    std::uint64_t fileBytes = 0;
};

class PackWriter {
public:
    explicit PackWriter(std::filesystem::path path);
    ~PackWriter();
    PackWriter(const PackWriter&) = delete;
    PackWriter& operator=(const PackWriter&) = delete;
    [[nodiscard]] bool Valid() const;
    [[nodiscard]] const std::string& Error() const;
    std::uint32_t AddDictionary(std::span<const std::byte> dictionary);
    std::uint32_t Append(const CompressedBlob& blob);
    void AddEntry(const EntryRecord& entry);
    [[nodiscard]] std::optional<PackSummary> Finish();

private:
    struct State;
    std::unique_ptr<State> state;
};

struct DecodedBase;

class Decompressor {
public:
    Decompressor();
    ~Decompressor();
    Decompressor(const Decompressor&) = delete;
    Decompressor& operator=(const Decompressor&) = delete;
    void UseBase(std::shared_ptr<const DecodedBase> base);
    void ReleaseBuffers();

private:
    friend class PackReader;
    struct State;
    std::unique_ptr<State> state;
};

class PackReader {
public:
    explicit PackReader(const std::filesystem::path& path);
    ~PackReader();
    PackReader(const PackReader&) = delete;
    PackReader& operator=(const PackReader&) = delete;
    [[nodiscard]] bool Valid() const;
    [[nodiscard]] const std::string& Error() const;
    [[nodiscard]] std::uint32_t Version() const;
    [[nodiscard]] std::span<const EntryRecord> Entries() const;
    [[nodiscard]] const EntryRecord* Find(const Hash128& name) const;
    [[nodiscard]] std::size_t BlobCount() const;
    [[nodiscard]] BlobInfo Blob(std::uint32_t id) const;
    [[nodiscard]] std::size_t DictionaryCount() const;
    [[nodiscard]] std::uint64_t DictionaryBytes() const;
    [[nodiscard]] std::uint64_t FileBytes() const;
    [[nodiscard]] bool ReadBlob(std::uint32_t id, std::vector<std::byte>& out, Decompressor& decompressor) const;
    [[nodiscard]] bool ReadBlob(std::uint32_t id, std::span<std::byte> out, Decompressor& decompressor) const;
    [[nodiscard]] std::shared_ptr<const DecodedBase> ReadBase(std::uint32_t id, Decompressor& decompressor) const;
    [[nodiscard]] bool Reconstruct(const EntryRecord& entry, std::vector<std::byte>& file, Decompressor& decompressor) const;

private:
    struct State;
    std::unique_ptr<State> state;
};

}
