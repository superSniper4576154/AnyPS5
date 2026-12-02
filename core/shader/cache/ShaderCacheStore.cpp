#if defined(_WIN32) && !defined(_WIN32_WINNT)
#define _WIN32_WINNT 0x0602
#endif
#include "ShaderCacheStore.hpp"
#include "SpirvTransform.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <limits>
#include <new>
#include <stdexcept>
#include <system_error>
#include <type_traits>
#include <utility>
#define ZSTD_STATIC_LINKING_ONLY
#include <zstd.h>
#include <zdict.h>
#define XXH_STATIC_LINKING_ONLY
#define XXH_INLINE_ALL
#include <xxhash.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ShaderCachePack {
namespace {

static_assert(std::endian::native == std::endian::little);

constexpr std::array<unsigned char, 8> Magic{'S', 'C', 'P', 'A', 'C', 'K', 0x1a, 0x0a};
constexpr std::uint32_t UntransformedVersion = 1;
constexpr std::uint32_t FormatVersion = 2;
constexpr std::uint64_t DataAlignment = 8;
constexpr std::uint8_t StoredUncompressed = 1;
constexpr std::uint8_t TransformedSpirv = 2;
constexpr int MaxWindowLog = 27;
constexpr std::uint64_t HashSeedLow = 0;
constexpr std::uint64_t HashSeedHigh = 0x9e3779b97f4a7c15ull;
constexpr std::size_t HashChunk = 64 * 1024;
constexpr std::size_t WriteBufferBytes = 4 * 1024 * 1024;
constexpr std::size_t MinDictionarySamples = 8;
constexpr std::size_t MinDictionaryBytes = 256;

struct FileHeader {
    std::array<unsigned char, 8> magic{};
    std::uint32_t version = 0;
    std::uint32_t headerBytes = 0;
    std::uint64_t fileBytes = 0;
    std::uint64_t blobTableOffset = 0;
    std::uint64_t blobCount = 0;
    std::uint64_t dictionaryTableOffset = 0;
    std::uint64_t dictionaryCount = 0;
    std::uint64_t entryTableOffset = 0;
    std::uint64_t entryCount = 0;
    std::uint32_t blobRecordBytes = 0;
    std::uint32_t dictionaryRecordBytes = 0;
    std::uint32_t entryRecordBytes = 0;
    std::uint32_t reserved0 = 0;
    std::array<std::uint64_t, 2> tableHash{};
    std::array<std::uint64_t, 3> reserved1{};
};

struct BlobRecord {
    std::uint64_t offset = 0;
    std::uint64_t storedBytes = 0;
    std::uint64_t rawBytes = 0;
    std::array<std::uint64_t, 2> rawHash{};
    std::uint32_t base = NoBlob;
    std::uint32_t dictionary = NoBlob;
    std::uint8_t kind = 0;
    std::uint8_t flags = 0;
    std::uint16_t reserved0 = 0;
    std::uint32_t reserved1 = 0;
    std::uint64_t encodedBytes = 0;
};

constexpr std::size_t UntransformedBlobRecordBytes = offsetof(BlobRecord, encodedBytes);

struct DictionaryRecord {
    std::uint64_t offset = 0;
    std::uint64_t bytes = 0;
    std::array<std::uint64_t, 2> hash{};
};

static_assert(sizeof(FileHeader) == 128 && std::is_trivially_copyable_v<FileHeader>);
static_assert(offsetof(FileHeader, tableHash) == 88);
static_assert(sizeof(BlobRecord) == 64 && UntransformedBlobRecordBytes == 56 && std::is_trivially_copyable_v<BlobRecord>);
static_assert(sizeof(DictionaryRecord) == 32 && std::is_trivially_copyable_v<DictionaryRecord>);
static_assert(sizeof(EntryRecord) == 32 && alignof(EntryRecord) <= DataAlignment && std::is_trivially_copyable_v<EntryRecord> && std::is_standard_layout_v<EntryRecord>);
static_assert(offsetof(EntryRecord, name) == 0 && offsetof(EntryRecord, metaBlob) == 16 && offsetof(EntryRecord, moduleBlob) == 20 && offsetof(EntryRecord, moduleOffset) == 24);

class Hasher {
public:
    Hasher() {
        XXH64_reset(&low, HashSeedLow);
        XXH64_reset(&high, HashSeedHigh);
    }
    void Update(const std::byte* data, std::size_t size) {
        while (size != 0) {
            const auto chunk = std::min(size, HashChunk);
            XXH64_update(&low, data, chunk);
            XXH64_update(&high, data, chunk);
            data += chunk;
            size -= chunk;
        }
    }
    [[nodiscard]] Hash128 Digest() const { return {XXH64_digest(&low), XXH64_digest(&high)}; }

private:
    XXH64_state_t low{};
    XXH64_state_t high{};
};

Hash128 HashBytes(const std::byte* data, std::size_t size) {
    Hasher hasher;
    hasher.Update(data, size);
    return hasher.Digest();
}

std::uint64_t AlignUp(std::uint64_t value) {
    return (value + DataAlignment - 1) & ~(DataAlignment - 1);
}

bool ValidKind(std::uint8_t kind) {
    return kind == static_cast<std::uint8_t>(BlobKind::Meta) || kind == static_cast<std::uint8_t>(BlobKind::Module) || kind == static_cast<std::uint8_t>(BlobKind::Raw);
}

bool NameLess(const EntryRecord& left, const EntryRecord& right) {
    return left.name < right.name;
}

void ReadAhead(const std::byte* data, std::size_t size) {
    if (size == 0) return;
#ifdef _WIN32
    WIN32_MEMORY_RANGE_ENTRY range{const_cast<std::byte*>(data), size};
    PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0);
#else
    static const auto page = static_cast<std::uintptr_t>(sysconf(_SC_PAGESIZE));
    const auto address = reinterpret_cast<std::uintptr_t>(data);
    const auto begin = address / page * page;
    madvise(reinterpret_cast<void*>(begin), address + size - begin, MADV_WILLNEED);
#endif
}

template <typename T>
T LoadRecord(const std::byte* table, std::size_t index) {
    T record;
    std::memcpy(&record, table + index * sizeof(T), sizeof(T));
    return record;
}

int HexDigit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

std::optional<std::uint64_t> ParseHex64(std::string_view text) {
    std::uint64_t value = 0;
    for (const char c : text) {
        const int digit = HexDigit(c);
        if (digit < 0) return std::nullopt;
        value = (value << 4) | static_cast<std::uint64_t>(digit);
    }
    return value;
}

std::atomic<std::uint64_t> nextReaderSerial{1};

struct PackView {
    const std::byte* file = nullptr;
    std::uint64_t fileBytes = 0;
    std::uint32_t version = 0;
    const std::byte* blobTable = nullptr;
    std::size_t blobRecordBytes = 0;
    std::uint64_t blobCount = 0;
    const std::byte* dictionaryTable = nullptr;
    std::uint64_t dictionaryCount = 0;
    std::vector<const ZSTD_DDict*> digestedDictionaries;
    std::uint64_t serial = 0;
};

BlobRecord LoadBlob(const PackView& view, std::uint64_t id) {
    BlobRecord record;
    std::memcpy(static_cast<void*>(&record), view.blobTable + static_cast<std::size_t>(id) * view.blobRecordBytes, view.blobRecordBytes);
    return record;
}

bool Transformed(const BlobRecord& record) {
    return (record.flags & TransformedSpirv) != 0;
}

std::uint64_t PayloadBytes(const BlobRecord& record) {
    return Transformed(record) ? record.encodedBytes : record.rawBytes;
}

}

struct DecodedBase {
    std::uint64_t pack = 0;
    std::uint32_t blob = NoBlob;
    std::size_t bytes = 0;
    std::unique_ptr<std::byte[]> data;
};

Hash128 ContentHash(std::span<const std::byte> bytes) {
    return HashBytes(bytes.data(), bytes.size());
}

std::optional<Hash128> EntryNameHash(std::string_view fileName) {
    if (fileName.size() != 36 || fileName.substr(32) != ".bin") return std::nullopt;
    const auto first = ParseHex64(fileName.substr(0, 16));
    const auto second = ParseHex64(fileName.substr(16, 16));
    if (!first || !second) return std::nullopt;
    return Hash128{*first, *second};
}

struct Compressor::State {
    CompressOptions options;
    std::span<const std::vector<std::byte>> dictionaries;
    ZSTD_CCtx* context = nullptr;
    std::vector<ZSTD_CDict*> cdicts;

    ~State() {
        for (auto* cdict : cdicts) ZSTD_freeCDict(cdict);
        ZSTD_freeCCtx(context);
    }

    void Check(std::size_t code) const {
        if (ZSTD_isError(code)) throw std::runtime_error(std::string("zstd compression: ") + ZSTD_getErrorName(code));
    }

    ZSTD_CDict* Dictionary(std::uint32_t id) {
        if (!cdicts[id]) {
            const auto& bytes = dictionaries[id];
            cdicts[id] = ZSTD_createCDict(bytes.data(), bytes.size(), options.level);
            if (!cdicts[id]) throw std::runtime_error("zstd compression: cannot create dictionary");
        }
        return cdicts[id];
    }
};

Compressor::Compressor(CompressOptions options, std::span<const std::vector<std::byte>> dictionaries) : state(std::make_unique<State>()) {
    state->options = options;
    state->dictionaries = dictionaries;
    state->cdicts.assign(dictionaries.size(), nullptr);
    state->context = ZSTD_createCCtx();
    if (!state->context) throw std::bad_alloc();
}

Compressor::~Compressor() = default;

CompressedBlob Compressor::Compress(const BlobRequest& request) {
    const bool delta = request.baseBlob != NoBlob;
    const bool dictionary = request.dictionary != NoBlob;
    if (delta && dictionary) throw std::invalid_argument("a blob cannot have both a base and a dictionary");
    if (!delta && !request.baseBytes.empty()) throw std::invalid_argument("base bytes given without a base blob");
    if (dictionary && request.dictionary >= state->dictionaries.size()) throw std::invalid_argument("unknown dictionary id");
    if (!ValidKind(static_cast<std::uint8_t>(request.kind))) throw std::invalid_argument("unknown blob kind");
    if (!request.encoded.empty() && request.kind != BlobKind::Module) throw std::invalid_argument("only a module can be transformed");

    const auto payload = request.encoded.empty() ? request.bytes : request.encoded;
    CompressedBlob result;
    result.kind = request.kind;
    result.rawBytes = request.bytes.size();
    result.encodedBytes = request.encoded.size();
    result.rawHash = ContentHash(request.bytes);

    auto* context = state->context;
    state->Check(ZSTD_CCtx_reset(context, ZSTD_reset_session_and_parameters));
    state->Check(ZSTD_CCtx_setParameter(context, ZSTD_c_compressionLevel, state->options.level));
    state->Check(ZSTD_CCtx_setParameter(context, ZSTD_c_enableLongDistanceMatching, state->options.longDistanceMatching ? ZSTD_ps_enable : ZSTD_ps_disable));
    if (delta) {
        const std::uint64_t span = static_cast<std::uint64_t>(request.baseBytes.size()) + payload.size();
        const int windowLog = std::clamp(static_cast<int>(std::bit_width(span > 1 ? span - 1 : 1)), ZSTD_WINDOWLOG_MIN, MaxWindowLog);
        state->Check(ZSTD_CCtx_setParameter(context, ZSTD_c_windowLog, windowLog));
        state->Check(ZSTD_CCtx_refPrefix(context, request.baseBytes.data(), request.baseBytes.size()));
    } else if (dictionary) {
        state->Check(ZSTD_CCtx_refCDict(context, state->Dictionary(request.dictionary)));
    }

    result.data.resize(ZSTD_compressBound(payload.size()));
    const auto written = ZSTD_compress2(context, result.data.data(), result.data.size(), payload.data(), payload.size());
    state->Check(written);
    if (written >= payload.size()) {
        result.data.assign(payload.begin(), payload.end());
        return result;
    }
    result.data.resize(written);
    result.data.shrink_to_fit();
    result.baseBlob = request.baseBlob;
    result.dictionary = request.dictionary;
    return result;
}

std::vector<std::byte> TrainDictionary(std::span<const std::span<const std::byte>> samples, std::size_t capacityBytes) {
    if (samples.size() < MinDictionarySamples || samples.size() > std::numeric_limits<unsigned>::max() || capacityBytes < MinDictionaryBytes) return {};
    std::vector<std::byte> concatenated;
    std::vector<std::size_t> sizes;
    sizes.reserve(samples.size());
    std::size_t total = 0;
    for (const auto& sample : samples) total += sample.size();
    concatenated.reserve(total);
    for (const auto& sample : samples) {
        concatenated.insert(concatenated.end(), sample.begin(), sample.end());
        sizes.push_back(sample.size());
    }
    std::vector<std::byte> dictionary(capacityBytes);
    const auto size = ZDICT_trainFromBuffer(dictionary.data(), dictionary.size(), concatenated.data(), sizes.data(), static_cast<unsigned>(sizes.size()));
    if (ZDICT_isError(size) || size == 0) return {};
    dictionary.resize(size);
    return dictionary;
}

struct PackWriter::State {
    std::filesystem::path path;
    std::filesystem::path tmpPath;
    std::ofstream out;
    bool valid = true;
    bool finished = false;
    std::string error;
    std::uint64_t offset = 0;
    std::vector<std::byte> buffer;
    std::vector<BlobRecord> blobs;
    std::vector<DictionaryRecord> dictionaries;
    std::vector<EntryRecord> entries;

    void Fail(std::string message) {
        if (valid) {
            valid = false;
            error = std::move(message);
        }
        buffer.clear();
        if (out.is_open()) out.close();
        std::error_code ignored;
        if (!tmpPath.empty()) std::filesystem::remove(tmpPath, ignored);
    }

    bool FlushBuffer() {
        if (buffer.empty()) return true;
        out.write(reinterpret_cast<const char*>(buffer.data()), static_cast<std::streamsize>(buffer.size()));
        buffer.clear();
        if (!out) {
            Fail("cannot write " + tmpPath.string());
            return false;
        }
        return true;
    }

    bool Write(const std::byte* data, std::size_t size) {
        if (buffer.size() + size > WriteBufferBytes) {
            if (!FlushBuffer()) return false;
        }
        if (size >= WriteBufferBytes) {
            out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
            if (!out) {
                Fail("cannot write " + tmpPath.string());
                return false;
            }
        } else {
            buffer.insert(buffer.end(), data, data + size);
        }
        offset += size;
        return true;
    }

    bool Pad() {
        static constexpr std::array<std::byte, DataAlignment> zeros{};
        const auto padding = AlignUp(offset) - offset;
        return padding == 0 || Write(zeros.data(), padding);
    }
};

PackWriter::PackWriter(std::filesystem::path path) : state(std::make_unique<State>()) {
    state->path = std::move(path);
    if (state->path.empty()) {
        state->Fail("empty pack path");
        return;
    }
    state->tmpPath = state->path;
    state->tmpPath += ".tmp";
    state->out.rdbuf()->pubsetbuf(nullptr, 0);
    state->out.open(state->tmpPath, std::ios::binary | std::ios::out | std::ios::trunc);
    if (!state->out.is_open()) {
        state->Fail("cannot create " + state->tmpPath.string());
        return;
    }
    state->buffer.reserve(WriteBufferBytes);
    const FileHeader placeholder{};
    state->Write(reinterpret_cast<const std::byte*>(&placeholder), sizeof(placeholder));
}

PackWriter::~PackWriter() {
    if (!state->finished) state->Fail("pack writer destroyed before Finish");
}

bool PackWriter::Valid() const {
    return state->valid;
}

const std::string& PackWriter::Error() const {
    return state->error;
}

std::uint32_t PackWriter::AddDictionary(std::span<const std::byte> dictionary) {
    if (!state->valid || state->finished) return NoBlob;
    if (state->dictionaries.size() >= NoBlob) {
        state->Fail("too many dictionaries");
        return NoBlob;
    }
    if (!state->Pad()) return NoBlob;
    DictionaryRecord record;
    record.offset = state->offset;
    record.bytes = dictionary.size();
    record.hash = ContentHash(dictionary);
    if (!state->Write(dictionary.data(), dictionary.size())) return NoBlob;
    state->dictionaries.push_back(record);
    return static_cast<std::uint32_t>(state->dictionaries.size() - 1);
}

std::uint32_t PackWriter::Append(const CompressedBlob& blob) {
    if (!state->valid || state->finished) return NoBlob;
    const auto count = state->blobs.size();
    if (count >= NoBlob) {
        state->Fail("too many blobs");
        return NoBlob;
    }
    if (!ValidKind(static_cast<std::uint8_t>(blob.kind))) {
        state->Fail("blob " + std::to_string(count) + " has an unknown kind");
        return NoBlob;
    }
    if (blob.baseBlob != NoBlob && blob.dictionary != NoBlob) {
        state->Fail("blob " + std::to_string(count) + " has both a base and a dictionary");
        return NoBlob;
    }
    const bool transformed = blob.encodedBytes != 0;
    if (transformed && blob.kind != BlobKind::Module) {
        state->Fail("blob " + std::to_string(count) + " is transformed, but is not a module");
        return NoBlob;
    }
    if (blob.baseBlob != NoBlob) {
        if (blob.baseBlob >= count) {
            state->Fail("blob " + std::to_string(count) + " has base " + std::to_string(blob.baseBlob) + ", which is not appended yet");
            return NoBlob;
        }
        const auto& base = state->blobs[blob.baseBlob];
        if (base.kind != static_cast<std::uint8_t>(BlobKind::Module)) {
            state->Fail("blob " + std::to_string(count) + " has base " + std::to_string(blob.baseBlob) + ", which is not a module");
            return NoBlob;
        }
        if (base.base != NoBlob) {
            state->Fail("blob " + std::to_string(count) + " has base " + std::to_string(blob.baseBlob) + ", which itself has a base");
            return NoBlob;
        }
        if (Transformed(base) != transformed) {
            state->Fail("blob " + std::to_string(count) + " and its base " + std::to_string(blob.baseBlob) + " are not both transformed");
            return NoBlob;
        }
    }
    if (blob.dictionary != NoBlob && blob.dictionary >= state->dictionaries.size()) {
        state->Fail("blob " + std::to_string(count) + " uses unknown dictionary " + std::to_string(blob.dictionary));
        return NoBlob;
    }
    if (blob.data.empty() && (blob.rawBytes != 0 || transformed)) {
        state->Fail("blob " + std::to_string(count) + " has no data");
        return NoBlob;
    }
    BlobRecord record;
    record.storedBytes = blob.data.size();
    record.rawBytes = blob.rawBytes;
    record.rawHash = blob.rawHash;
    record.base = blob.baseBlob;
    record.dictionary = blob.dictionary;
    record.kind = static_cast<std::uint8_t>(blob.kind);
    if (transformed) {
        record.encodedBytes = blob.encodedBytes;
        record.flags = TransformedSpirv;
        if (blob.data.size() == blob.encodedBytes) record.flags |= StoredUncompressed;
    } else if (blob.data.size() == blob.rawBytes && ContentHash(blob.data) == blob.rawHash) {
        record.flags = StoredUncompressed;
    }
    if (!state->Pad()) return NoBlob;
    record.offset = state->offset;
    if (!state->Write(blob.data.data(), blob.data.size())) return NoBlob;
    state->blobs.push_back(record);
    return static_cast<std::uint32_t>(count);
}

void PackWriter::AddEntry(const EntryRecord& entry) {
    if (!state->valid || state->finished) return;
    const auto count = state->blobs.size();
    if (entry.metaBlob >= count) {
        state->Fail("entry meta blob " + std::to_string(entry.metaBlob) + " is out of range");
        return;
    }
    if (entry.moduleBlob != NoBlob && entry.moduleBlob >= count) {
        state->Fail("entry module blob " + std::to_string(entry.moduleBlob) + " is out of range");
        return;
    }
    if (entry.moduleOffset > state->blobs[entry.metaBlob].rawBytes) {
        state->Fail("entry module offset " + std::to_string(entry.moduleOffset) + " is past the end of meta blob " + std::to_string(entry.metaBlob));
        return;
    }
    state->entries.push_back(entry);
}

std::optional<PackSummary> PackWriter::Finish() {
    if (state->finished) return std::nullopt;
    if (!state->valid) {
        state->finished = true;
        state->Fail(state->error);
        return std::nullopt;
    }
    state->finished = true;
    auto& entries = state->entries;
    std::sort(entries.begin(), entries.end(), NameLess);
    const auto duplicate = std::adjacent_find(entries.begin(), entries.end(), [](const EntryRecord& left, const EntryRecord& right) { return left.name == right.name; });
    if (duplicate != entries.end()) {
        state->Fail("duplicate entry name");
        return std::nullopt;
    }
    if (!state->Pad()) return std::nullopt;

    FileHeader header;
    header.magic = Magic;
    header.version = FormatVersion;
    header.headerBytes = sizeof(FileHeader);
    header.blobRecordBytes = sizeof(BlobRecord);
    header.dictionaryRecordBytes = sizeof(DictionaryRecord);
    header.entryRecordBytes = sizeof(EntryRecord);
    header.blobTableOffset = state->offset;
    header.blobCount = state->blobs.size();
    header.dictionaryTableOffset = header.blobTableOffset + header.blobCount * sizeof(BlobRecord);
    header.dictionaryCount = state->dictionaries.size();
    header.entryTableOffset = header.dictionaryTableOffset + header.dictionaryCount * sizeof(DictionaryRecord);
    header.entryCount = entries.size();
    header.fileBytes = header.entryTableOffset + header.entryCount * sizeof(EntryRecord);

    std::vector<std::byte> tables(header.fileBytes - header.blobTableOffset);
    auto* cursor = tables.data();
    if (!state->blobs.empty()) std::memcpy(cursor, state->blobs.data(), state->blobs.size() * sizeof(BlobRecord));
    cursor += state->blobs.size() * sizeof(BlobRecord);
    if (!state->dictionaries.empty()) std::memcpy(cursor, state->dictionaries.data(), state->dictionaries.size() * sizeof(DictionaryRecord));
    cursor += state->dictionaries.size() * sizeof(DictionaryRecord);
    if (!entries.empty()) std::memcpy(cursor, entries.data(), entries.size() * sizeof(EntryRecord));

    Hasher hasher;
    hasher.Update(reinterpret_cast<const std::byte*>(&header), offsetof(FileHeader, tableHash));
    hasher.Update(tables.data(), tables.size());
    header.tableHash = hasher.Digest();

    if (!state->Write(tables.data(), tables.size()) || !state->FlushBuffer()) return std::nullopt;
    state->out.seekp(0);
    state->out.write(reinterpret_cast<const char*>(&header), sizeof(header));
    state->out.flush();
    if (!state->out) {
        state->Fail("cannot write " + state->tmpPath.string());
        return std::nullopt;
    }
    state->out.close();
    if (state->out.fail()) {
        state->Fail("cannot close " + state->tmpPath.string());
        return std::nullopt;
    }
    std::error_code renameError;
    std::filesystem::rename(state->tmpPath, state->path, renameError);
    if (renameError) {
        std::error_code ignored;
        std::filesystem::remove(state->path, ignored);
        renameError.clear();
        std::filesystem::rename(state->tmpPath, state->path, renameError);
    }
    if (renameError) {
        state->Fail("cannot rename " + state->tmpPath.string() + " to " + state->path.string() + ": " + renameError.message());
        return std::nullopt;
    }

    PackSummary summary;
    summary.entries = header.entryCount;
    summary.blobs = header.blobCount;
    summary.dictionaries = header.dictionaryCount;
    for (const auto& dictionary : state->dictionaries) summary.dictionaryBytes += dictionary.bytes;
    summary.indexBytes = sizeof(FileHeader) + tables.size();
    summary.fileBytes = header.fileBytes;
    return summary;
}

struct Decompressor::State {
    ZSTD_DCtx* context = nullptr;
    std::shared_ptr<const DecodedBase> base;
    std::unique_ptr<std::byte[]> encoded;
    std::size_t encodedCapacity = 0;
    std::vector<std::byte> metaScratch;

    ~State() { ZSTD_freeDCtx(context); }

    [[nodiscard]] bool Holds(const PackView& view, std::uint32_t id) const { return base && base->pack == view.serial && base->blob == id; }

    bool Expand(const PackView& view, const BlobRecord& record, std::byte* dst) {
        const auto* src = view.file + record.offset;
        const auto stored = static_cast<std::size_t>(record.storedBytes);
        const auto size = static_cast<std::size_t>(PayloadBytes(record));
        ReadAhead(src, stored);
        if ((record.flags & StoredUncompressed) != 0) {
            if (size != 0) std::memcpy(dst, src, size);
            return true;
        }
        std::size_t produced = 0;
        if (record.base != NoBlob) {
            if (!Holds(view, record.base) && !LoadBase(view, record.base)) return false;
            if (ZSTD_isError(ZSTD_DCtx_refPrefix(context, base->data.get(), base->bytes))) return false;
            produced = ZSTD_decompressDCtx(context, dst, size, src, stored);
        } else if (record.dictionary != NoBlob) {
            const auto* dictionary = view.digestedDictionaries[record.dictionary];
            if (!dictionary) return false;
            produced = ZSTD_decompress_usingDDict(context, dst, size, src, stored, dictionary);
        } else {
            produced = ZSTD_decompress_usingDict(context, dst, size, src, stored, nullptr, 0);
        }
        return !ZSTD_isError(produced) && produced == size;
    }

    bool LoadBase(const PackView& view, std::uint32_t id) {
        base.reset();
        const auto record = LoadBlob(view, id);
        auto loaded = std::make_shared<DecodedBase>();
        loaded->pack = view.serial;
        loaded->blob = id;
        loaded->bytes = static_cast<std::size_t>(PayloadBytes(record));
        loaded->data.reset(new std::byte[loaded->bytes]);
        if (!Expand(view, record, loaded->data.get())) return false;
        base = std::move(loaded);
        return true;
    }

    bool DecodeTransformed(const PackView& view, std::uint32_t id, const BlobRecord& record, std::byte* dst) {
        const auto size = static_cast<std::size_t>(record.encodedBytes);
        const std::byte* source = nullptr;
        if (record.base == NoBlob) {
            if (!Holds(view, id) && !LoadBase(view, id)) return false;
            source = base->data.get();
        } else {
            if (encodedCapacity < size) {
                encodedCapacity = 0;
                encoded.reset();
                encoded.reset(new std::byte[size]);
                encodedCapacity = size;
            }
            if (!Expand(view, record, encoded.get())) return false;
            source = encoded.get();
        }
        return DecodeSpirv({source, size}, {dst, static_cast<std::size_t>(record.rawBytes)});
    }

    bool Decode(const PackView& view, std::uint32_t id, std::byte* dst) {
        const auto record = LoadBlob(view, id);
        const auto raw = static_cast<std::size_t>(record.rawBytes);
        if (Transformed(record)) {
            if (!DecodeTransformed(view, id, record, dst)) return false;
        } else if (Holds(view, id)) {
            if (raw != 0) std::memcpy(dst, base->data.get(), raw);
        } else if (!Expand(view, record, dst)) {
            return false;
        }
        return HashBytes(dst, raw) == record.rawHash;
    }
};

Decompressor::Decompressor() : state(std::make_unique<State>()) {
    state->context = ZSTD_createDCtx();
    if (!state->context) throw std::bad_alloc();
    ZSTD_DCtx_setParameter(state->context, ZSTD_d_windowLogMax, MaxWindowLog);
}

Decompressor::~Decompressor() = default;

void Decompressor::UseBase(std::shared_ptr<const DecodedBase> base) {
    state->base = std::move(base);
}

void Decompressor::ReleaseBuffers() {
    state->base.reset();
    state->encoded.reset();
    state->encodedCapacity = 0;
    std::vector<std::byte>().swap(state->metaScratch);
}

struct PackReader::State {
    std::string error;
    bool valid = false;
    const std::byte* data = nullptr;
    std::uint64_t size = 0;
#ifdef _WIN32
    const void* view = nullptr;
#else
    void* view = nullptr;
#endif
    PackView pack;
    std::span<const EntryRecord> entries;
    std::uint64_t dictionaryBytes = 0;

    ~State() {
        for (const auto* dictionary : pack.digestedDictionaries) ZSTD_freeDDict(const_cast<ZSTD_DDict*>(dictionary));
#ifdef _WIN32
        if (view) UnmapViewOfFile(view);
#else
        if (view) munmap(view, static_cast<std::size_t>(size));
#endif
    }

    void Map(const std::filesystem::path& path) {
#ifdef _WIN32
        const auto handle = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (handle == INVALID_HANDLE_VALUE) { error = "cannot open " + path.string(); return; }
        LARGE_INTEGER fileSize{};
        if (!GetFileSizeEx(handle, &fileSize) || fileSize.QuadPart < static_cast<LONGLONG>(sizeof(FileHeader)) || static_cast<std::uint64_t>(fileSize.QuadPart) > std::numeric_limits<std::size_t>::max()) {
            CloseHandle(handle);
            error = "invalid size";
            return;
        }
        const auto mapping = CreateFileMappingW(handle, nullptr, PAGE_READONLY, 0, 0, nullptr);
        CloseHandle(handle);
        if (!mapping) { error = "cannot map"; return; }
        view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
        CloseHandle(mapping);
        if (!view) { error = "cannot map view"; return; }
        size = static_cast<std::uint64_t>(fileSize.QuadPart);
#else
        const auto fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) { error = "cannot open " + path.string(); return; }
        struct stat fileSize{};
        if (fstat(fd, &fileSize) != 0 || fileSize.st_size < static_cast<off_t>(sizeof(FileHeader)) || static_cast<std::uint64_t>(fileSize.st_size) > std::numeric_limits<std::size_t>::max()) {
            close(fd);
            error = "invalid size";
            return;
        }
        auto* mapped = mmap(nullptr, static_cast<std::size_t>(fileSize.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (mapped == MAP_FAILED) { error = "cannot map"; return; }
        view = mapped;
        size = static_cast<std::uint64_t>(fileSize.st_size);
#endif
        data = static_cast<const std::byte*>(view);
    }

    bool Fail(std::string message) {
        error = std::move(message);
        return false;
    }

    bool Validate() {
        FileHeader header;
        std::memcpy(&header, data, sizeof(header));
        if (header.magic != Magic) return Fail("not a shader cache pack");
        if (header.version != FormatVersion && header.version != UntransformedVersion) return Fail("unsupported format version " + std::to_string(header.version));
        const std::uint64_t blobRecordBytes = header.version == UntransformedVersion ? UntransformedBlobRecordBytes : sizeof(BlobRecord);
        const int knownFlags = header.version == UntransformedVersion ? StoredUncompressed : StoredUncompressed | TransformedSpirv;
        if (header.headerBytes != sizeof(FileHeader) || header.blobRecordBytes != blobRecordBytes || header.dictionaryRecordBytes != sizeof(DictionaryRecord) || header.entryRecordBytes != sizeof(EntryRecord)) return Fail("unexpected record sizes");
        if (header.reserved0 != 0 || header.reserved1 != std::array<std::uint64_t, 3>{}) return Fail("reserved header fields are not zero");
        if (header.fileBytes != size) return Fail("file size " + std::to_string(size) + " does not match the header (" + std::to_string(header.fileBytes) + ")");
        if (header.blobTableOffset < sizeof(FileHeader) || header.blobTableOffset % DataAlignment != 0 || header.blobTableOffset > size) return Fail("blob table out of bounds");
        if (header.blobCount > (size - header.blobTableOffset) / blobRecordBytes || header.blobCount > NoBlob) return Fail("blob table out of bounds");
        if (header.dictionaryTableOffset != header.blobTableOffset + header.blobCount * blobRecordBytes) return Fail("dictionary table misplaced");
        if (header.dictionaryCount > (size - header.dictionaryTableOffset) / sizeof(DictionaryRecord) || header.dictionaryCount > NoBlob) return Fail("dictionary table out of bounds");
        if (header.entryTableOffset != header.dictionaryTableOffset + header.dictionaryCount * sizeof(DictionaryRecord)) return Fail("entry table misplaced");
        if (header.entryCount > (size - header.entryTableOffset) / sizeof(EntryRecord)) return Fail("entry table out of bounds");
        if (header.entryTableOffset + header.entryCount * sizeof(EntryRecord) != size) return Fail("trailing bytes after the entry table");

        Hasher hasher;
        hasher.Update(data, offsetof(FileHeader, tableHash));
        hasher.Update(data + header.blobTableOffset, static_cast<std::size_t>(size - header.blobTableOffset));
        if (hasher.Digest() != header.tableHash) return Fail("table hash mismatch");

        pack.file = data;
        pack.fileBytes = size;
        pack.version = header.version;
        pack.blobTable = data + header.blobTableOffset;
        pack.blobRecordBytes = static_cast<std::size_t>(blobRecordBytes);
        pack.blobCount = header.blobCount;
        pack.dictionaryTable = data + header.dictionaryTableOffset;
        pack.dictionaryCount = header.dictionaryCount;
        const std::uint64_t dataEnd = header.blobTableOffset;

        const auto inData = [&](std::uint64_t offset, std::uint64_t bytes) {
            return offset >= sizeof(FileHeader) && offset % DataAlignment == 0 && offset <= dataEnd && bytes <= dataEnd - offset;
        };

        for (std::uint64_t id = 0; id < header.dictionaryCount; ++id) {
            const auto record = LoadRecord<DictionaryRecord>(pack.dictionaryTable, static_cast<std::size_t>(id));
            if (!inData(record.offset, record.bytes)) return Fail("dictionary " + std::to_string(id) + " out of bounds");
            if (HashBytes(data + record.offset, static_cast<std::size_t>(record.bytes)) != record.hash) return Fail("dictionary " + std::to_string(id) + " hash mismatch");
            dictionaryBytes += record.bytes;
        }
        pack.digestedDictionaries.assign(static_cast<std::size_t>(header.dictionaryCount), nullptr);
        for (std::size_t id = 0; id < pack.digestedDictionaries.size(); ++id) {
            const auto record = LoadRecord<DictionaryRecord>(pack.dictionaryTable, id);
            pack.digestedDictionaries[id] = ZSTD_createDDict_byReference(data + record.offset, static_cast<std::size_t>(record.bytes));
        }

        for (std::uint64_t id = 0; id < header.blobCount; ++id) {
            const auto record = LoadBlob(pack, id);
            if (!inData(record.offset, record.storedBytes)) return Fail("blob " + std::to_string(id) + " out of bounds");
            if (!ValidKind(record.kind) || (record.flags & ~knownFlags) != 0 || record.reserved0 != 0 || record.reserved1 != 0) return Fail("blob " + std::to_string(id) + " has invalid fields");
            if (Transformed(record) != (record.encodedBytes != 0) || (Transformed(record) && record.kind != static_cast<std::uint8_t>(BlobKind::Module))) return Fail("blob " + std::to_string(id) + " has an invalid transform");
            if (record.rawBytes > std::numeric_limits<std::size_t>::max() || record.encodedBytes > std::numeric_limits<std::size_t>::max()) return Fail("blob " + std::to_string(id) + " is too large");
            if ((record.flags & StoredUncompressed) != 0 && record.storedBytes != PayloadBytes(record)) return Fail("blob " + std::to_string(id) + " stored size does not match its content size");
            if (record.base != NoBlob && record.dictionary != NoBlob) return Fail("blob " + std::to_string(id) + " has both a base and a dictionary");
            if (record.dictionary != NoBlob && record.dictionary >= header.dictionaryCount) return Fail("blob " + std::to_string(id) + " uses an unknown dictionary");
            if (record.base != NoBlob) {
                if (record.base >= id) return Fail("blob " + std::to_string(id) + " has a base that does not precede it");
                const auto base = LoadBlob(pack, record.base);
                if (base.kind != static_cast<std::uint8_t>(BlobKind::Module) || base.base != NoBlob) return Fail("blob " + std::to_string(id) + " has a base that is not a keyframe module");
                if (Transformed(base) != Transformed(record)) return Fail("blob " + std::to_string(id) + " and its base are not both transformed");
            }
        }

        if (header.entryCount != 0) {
            const auto* records = reinterpret_cast<const EntryRecord*>(data + header.entryTableOffset);
            entries = {records, static_cast<std::size_t>(header.entryCount)};
        }
        for (std::size_t index = 0; index < entries.size(); ++index) {
            const auto& entry = entries[index];
            if (index != 0 && !(entries[index - 1].name < entry.name)) return Fail("entry names are not strictly sorted at " + std::to_string(index));
            if (entry.metaBlob >= header.blobCount) return Fail("entry " + std::to_string(index) + " meta blob out of range");
            if (entry.moduleBlob != NoBlob && entry.moduleBlob >= header.blobCount) return Fail("entry " + std::to_string(index) + " module blob out of range");
        }
        return true;
    }
};

PackReader::PackReader(const std::filesystem::path& path) : state(std::make_unique<State>()) {
    state->pack.serial = nextReaderSerial.fetch_add(1, std::memory_order_relaxed);
    state->Map(path);
    if (!state->data) return;
    state->valid = state->Validate();
    if (!state->valid) state->entries = {};
}

PackReader::~PackReader() = default;

bool PackReader::Valid() const {
    return state->valid;
}

const std::string& PackReader::Error() const {
    return state->error;
}

std::uint32_t PackReader::Version() const {
    return state->valid ? state->pack.version : 0;
}

std::span<const EntryRecord> PackReader::Entries() const {
    return state->entries;
}

const EntryRecord* PackReader::Find(const Hash128& name) const {
    const auto entries = state->entries;
    const auto it = std::lower_bound(entries.begin(), entries.end(), name, [](const EntryRecord& entry, const Hash128& key) { return entry.name < key; });
    if (it == entries.end() || it->name != name) return nullptr;
    return &*it;
}

std::size_t PackReader::BlobCount() const {
    return state->valid ? static_cast<std::size_t>(state->pack.blobCount) : 0;
}

BlobInfo PackReader::Blob(std::uint32_t id) const {
    BlobInfo info;
    if (!state->valid || id >= state->pack.blobCount) return info;
    const auto record = LoadBlob(state->pack, id);
    info.kind = static_cast<BlobKind>(record.kind);
    info.baseBlob = record.base;
    info.dictionary = record.dictionary;
    info.rawBytes = record.rawBytes;
    info.encodedBytes = record.encodedBytes;
    info.storedBytes = record.storedBytes;
    info.rawHash = record.rawHash;
    return info;
}

std::size_t PackReader::DictionaryCount() const {
    return state->valid ? static_cast<std::size_t>(state->pack.dictionaryCount) : 0;
}

std::uint64_t PackReader::DictionaryBytes() const {
    return state->valid ? state->dictionaryBytes : 0;
}

std::uint64_t PackReader::FileBytes() const {
    return state->size;
}

bool PackReader::ReadBlob(std::uint32_t id, std::vector<std::byte>& out, Decompressor& decompressor) const {
    if (!state->valid || id >= state->pack.blobCount) return false;
    try {
        out.resize(static_cast<std::size_t>(LoadBlob(state->pack, id).rawBytes));
    } catch (const std::bad_alloc&) {
        return false;
    } catch (const std::length_error&) {
        return false;
    }
    return ReadBlob(id, std::span<std::byte>(out), decompressor);
}

bool PackReader::ReadBlob(std::uint32_t id, std::span<std::byte> out, Decompressor& decompressor) const {
    if (!state->valid || id >= state->pack.blobCount || out.size() != LoadBlob(state->pack, id).rawBytes) return false;
    try {
        return decompressor.state->Decode(state->pack, id, out.data());
    } catch (const std::bad_alloc&) {
        return false;
    }
}

std::shared_ptr<const DecodedBase> PackReader::ReadBase(std::uint32_t id, Decompressor& decompressor) const {
    if (!state->valid || id >= state->pack.blobCount) return nullptr;
    auto& decoder = *decompressor.state;
    try {
        if (!decoder.Holds(state->pack, id) && !decoder.LoadBase(state->pack, id)) return nullptr;
        return decoder.base;
    } catch (const std::bad_alloc&) {
        return nullptr;
    }
}

bool PackReader::Reconstruct(const EntryRecord& entry, std::vector<std::byte>& file, Decompressor& decompressor) const {
    if (!state->valid) return false;
    const auto count = state->pack.blobCount;
    if (entry.metaBlob >= count || (entry.moduleBlob != NoBlob && entry.moduleBlob >= count)) return false;
    const auto meta = LoadBlob(state->pack, entry.metaBlob);
    if (entry.moduleOffset > meta.rawBytes) return false;
    auto& decoder = *decompressor.state;
    auto& scratch = decoder.metaScratch;
    try {
        if (entry.moduleBlob == NoBlob) {
            file.resize(static_cast<std::size_t>(meta.rawBytes));
            return decoder.Decode(state->pack, entry.metaBlob, file.data());
        }
        const auto module = LoadBlob(state->pack, entry.moduleBlob);
        const auto head = static_cast<std::size_t>(entry.moduleOffset);
        const auto moduleBytes = static_cast<std::size_t>(module.rawBytes);
        const auto metaBytes = static_cast<std::size_t>(meta.rawBytes);
        file.resize(metaBytes + moduleBytes);
        if (!decoder.Decode(state->pack, entry.moduleBlob, file.data() + head)) return false;
        scratch.resize(metaBytes);
        if (!decoder.Decode(state->pack, entry.metaBlob, scratch.data())) return false;
        if (head != 0) std::memcpy(file.data(), scratch.data(), head);
        if (metaBytes != head) std::memcpy(file.data() + head + moduleBytes, scratch.data() + head, metaBytes - head);
        return true;
    } catch (const std::bad_alloc&) {
        return false;
    } catch (const std::length_error&) {
        return false;
    }
}

}
