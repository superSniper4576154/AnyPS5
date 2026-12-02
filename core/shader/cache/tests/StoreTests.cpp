#include "ShaderCacheStore.hpp"
#include "SpirvTransform.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace ShaderCachePack;

namespace {

int failures = 0;

void Check(bool condition, const char* what, int line) {
    if (!condition) {
        ++failures;
        std::printf("FAILED line %d: %s\n", line, what);
        std::fflush(stdout);
    }
}

#define CHECK(condition) Check(static_cast<bool>(condition), #condition, __LINE__)

using Bytes = std::vector<std::byte>;
using Clock = std::chrono::steady_clock;

double Milliseconds(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

class Random {
public:
    explicit Random(std::uint64_t seed) : state(seed) {}
    std::uint64_t Next() {
        state += 0x9e3779b97f4a7c15ull;
        std::uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    std::uint32_t Below(std::uint32_t bound) { return static_cast<std::uint32_t>(Next() % bound); }

private:
    std::uint64_t state;
};

void PushWord(Bytes& out, std::uint32_t word) {
    for (int shift = 0; shift < 32; shift += 8) out.push_back(static_cast<std::byte>((word >> shift) & 0xff));
}

Bytes SpirvLike(std::size_t size, std::uint64_t seed) {
    Random random(seed);
    Bytes out;
    out.reserve(size + 64);
    PushWord(out, 0x07230203u);
    PushWord(out, 0x00010300u);
    PushWord(out, 0);
    PushWord(out, 100000);
    PushWord(out, 0);
    static constexpr std::uint32_t opcodes[] = {61, 62, 65, 79, 81, 129, 133, 136, 142, 148, 186, 247, 248, 249, 250, 12};
    std::uint32_t id = 10;
    while (out.size() < size) {
        const auto opcode = opcodes[random.Below(16)];
        const auto operands = 1 + random.Below(5);
        PushWord(out, ((operands + 1) << 16) | opcode);
        for (std::uint32_t i = 0; i < operands; ++i) {
            const auto pick = random.Below(4);
            if (pick == 0) PushWord(out, ++id);
            else if (pick == 1) PushWord(out, id - random.Below(64));
            else if (pick == 2) PushWord(out, random.Below(16));
            else PushWord(out, 0x3f800000u + (random.Below(8) << 20));
        }
    }
    out.resize(size);
    return out;
}

Bytes ValidSpirv(std::uint64_t seed, std::uint32_t shift, std::uint32_t instructions) {
    Random random(seed);
    std::vector<std::uint32_t> words;
    words.insert(words.end(), {0x07230203u, 0x00010300u, 0u, 0u, 0u, (2u << 16u) | 17u, 1u, (3u << 16u) | 14u, 0u, 1u});
    words.insert(words.end(), {(5u << 16u) | 15u, 5u, 4u, 0x6e69616du, 0u, (6u << 16u) | 16u, 4u, 17u, 1u, 1u, 1u});
    words.insert(words.end(), {(2u << 16u) | 19u, 1u, (3u << 16u) | 33u, 2u, 1u, (4u << 16u) | 21u, 3u, 32u, 0u});
    std::uint32_t id = 6;
    for (std::uint32_t i = 0; i < 16 + shift; ++i) words.insert(words.end(), {(4u << 16u) | 43u, 3u, id++, i * 17u + 3u});
    words.insert(words.end(), {(5u << 16u) | 54u, 1u, 4u, 0u, 2u, (2u << 16u) | 248u, 5u});
    static constexpr std::uint32_t opcodes[] = {128, 130, 132, 197, 198, 199};
    for (std::uint32_t i = 0; i < instructions; ++i, ++id) words.insert(words.end(), {(5u << 16u) | opcodes[random.Below(6)], 3u, id, id - 1 - random.Below(8), id - 1 - random.Below(14)});
    words.insert(words.end(), {(1u << 16u) | 253u, (1u << 16u) | 56u});
    words[3] = id;
    Bytes out(words.size() * 4);
    std::memcpy(out.data(), words.data(), out.size());
    return out;
}

Bytes RandomBytes(std::size_t size, std::uint64_t seed) {
    Random random(seed);
    Bytes out(size);
    for (auto& byte : out) byte = static_cast<std::byte>(random.Next() & 0xff);
    return out;
}

Bytes Mutate(const Bytes& base, std::size_t edits, std::uint64_t seed) {
    Random random(seed);
    Bytes out = base;
    for (std::size_t i = 0; i < edits; ++i) {
        const auto at = random.Below(static_cast<std::uint32_t>(out.size()));
        out[at] = static_cast<std::byte>(random.Next() & 0xff);
    }
    const auto insertAt = random.Below(static_cast<std::uint32_t>(out.size()));
    const Bytes inserted = RandomBytes(96, seed + 1);
    out.insert(out.begin() + insertAt, inserted.begin(), inserted.end());
    return out;
}

Bytes Text(const std::string& text) {
    Bytes out(text.size());
    std::memcpy(out.data(), text.data(), text.size());
    return out;
}

Bytes Concat(const Bytes& meta, std::size_t offset, const Bytes& module) {
    Bytes out(meta.begin(), meta.begin() + static_cast<std::ptrdiff_t>(offset));
    out.insert(out.end(), module.begin(), module.end());
    out.insert(out.end(), meta.begin() + static_cast<std::ptrdiff_t>(offset), meta.end());
    return out;
}

Bytes LoadFile(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const auto size = static_cast<std::size_t>(in.tellg());
    in.seekg(0);
    Bytes out(size);
    in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(size));
    return out;
}

void SaveFile(const std::filesystem::path& path, const Bytes& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

std::uint64_t Load64(const Bytes& bytes, std::size_t offset) {
    std::uint64_t value = 0;
    std::memcpy(&value, bytes.data() + offset, sizeof(value));
    return value;
}

std::filesystem::path TmpOf(const std::filesystem::path& path) {
    auto tmp = path;
    tmp += ".tmp";
    return tmp;
}

CompressedBlob Stored(BlobKind kind, const Bytes& bytes) {
    CompressedBlob blob;
    blob.kind = kind;
    blob.rawBytes = bytes.size();
    blob.rawHash = ContentHash(bytes);
    blob.data = bytes;
    return blob;
}

BlobRequest Plain(BlobKind kind, std::span<const std::byte> bytes) {
    BlobRequest request;
    request.kind = kind;
    request.bytes = bytes;
    return request;
}

Hash128 Name(std::uint64_t value) {
    return {value * 0x9e3779b97f4a7c15ull, value};
}

struct TempDir {
    std::filesystem::path path;
    TempDir() {
        std::random_device device;
        path = std::filesystem::temp_directory_path() / ("shader_cache_pack_store_tests_" + std::to_string(device()) + std::to_string(device()));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
};

void TestEntryNameHash() {
    const auto hash = EntryNameHash("0123456789abcdef00112233445566ff.bin");
    CHECK(hash.has_value());
    if (hash) {
        CHECK((*hash)[0] == 0x0123456789abcdefull);
        CHECK((*hash)[1] == 0x00112233445566ffull);
    }
    CHECK(EntryNameHash("ffffffffffffffff0000000000000000.bin") == (Hash128{~0ull, 0}));
    CHECK(!EntryNameHash("0123456789ABCDEF00112233445566ff.bin"));
    CHECK(!EntryNameHash("0123456789abcdef00112233445566ff.BIN"));
    CHECK(!EntryNameHash("0123456789abcdef00112233445566ff"));
    CHECK(!EntryNameHash("0123456789abcdef00112233445566f.bin"));
    CHECK(!EntryNameHash("0123456789abcdef00112233445566fff.bin"));
    CHECK(!EntryNameHash("0123456789abcdeg00112233445566ff.bin"));
    CHECK(!EntryNameHash("dir/0123456789abcdef00112233445566.bin"));
    CHECK(!EntryNameHash("0123456789abcdef00112233445566ff.bin.tmp"));
    CHECK(!EntryNameHash(""));
}

void TestContentHash() {
    const auto a = SpirvLike(100000, 1);
    auto b = a;
    b[50000] ^= std::byte{1};
    CHECK(ContentHash(a) == ContentHash(a));
    CHECK(ContentHash(a) != ContentHash(b));
    CHECK(ContentHash(a)[0] != ContentHash(a)[1]);
    CHECK(ContentHash({}) == ContentHash(Bytes{}));
}

void TestRoundTrip(const std::filesystem::path& dir) {
    const auto path = dir / "roundtrip.pack";
    Compressor compressor({}, {});
    const auto meta = Text("meta header bytes / key / pipeline description / the rest of the cache entry, repeated repeated repeated repeated");
    const auto module = SpirvLike(200000, 7);
    const auto raw = Text("raw blob contents raw blob contents raw blob contents raw blob contents");
    const auto incompressible = RandomBytes(5000, 3);
    const Bytes empty;

    PackWriter writer(path);
    CHECK(writer.Valid());
    const auto metaBlob = compressor.Compress(Plain(BlobKind::Meta, meta));
    CHECK(metaBlob.kind == BlobKind::Meta && metaBlob.rawBytes == meta.size() && metaBlob.rawHash == ContentHash(meta) && metaBlob.data.size() < meta.size());
    const auto moduleBlob = compressor.Compress(Plain(BlobKind::Module, module));
    CHECK(moduleBlob.data.size() < module.size() / 2);
    const auto rawBlob = compressor.Compress(Plain(BlobKind::Raw, raw));
    const auto storedBlob = compressor.Compress(Plain(BlobKind::Raw, incompressible));
    CHECK(storedBlob.data == incompressible);
    const auto emptyBlob = compressor.Compress(Plain(BlobKind::Raw, empty));

    const auto idMeta = writer.Append(metaBlob);
    const auto idModule = writer.Append(moduleBlob);
    const auto idRaw = writer.Append(rawBlob);
    const auto idStored = writer.Append(storedBlob);
    const auto idEmpty = writer.Append(emptyBlob);
    CHECK(idMeta == 0 && idModule == 1 && idRaw == 2 && idStored == 3 && idEmpty == 4);
    writer.AddEntry({Name(2), idMeta, idModule, 10});
    writer.AddEntry({Name(1), idRaw, NoBlob, 0});
    writer.AddEntry({Name(3), idEmpty, NoBlob, 0});
    CHECK(writer.Valid());
    const auto summary = writer.Finish();
    CHECK(summary.has_value());
    CHECK(!std::filesystem::exists(TmpOf(path)));
    if (!summary) return;
    CHECK(summary->entries == 3 && summary->blobs == 5 && summary->dictionaries == 0);
    CHECK(summary->fileBytes == std::filesystem::file_size(path));

    PackReader reader(path);
    CHECK(reader.Valid());
    if (!reader.Valid()) {
        std::printf("reader error: %s\n", reader.Error().c_str());
        return;
    }
    CHECK(reader.FileBytes() == summary->fileBytes);
    CHECK(reader.BlobCount() == 5);
    CHECK(reader.DictionaryCount() == 0);
    CHECK(reader.Entries().size() == 3);
    CHECK(reader.Entries()[0].name < reader.Entries()[1].name && reader.Entries()[1].name < reader.Entries()[2].name);
    const auto info = reader.Blob(idModule);
    CHECK(info.kind == BlobKind::Module && info.rawBytes == module.size() && info.storedBytes == moduleBlob.data.size() && info.rawHash == ContentHash(module) && info.baseBlob == NoBlob && info.dictionary == NoBlob);
    CHECK(reader.Blob(idStored).storedBytes == incompressible.size());
    CHECK(reader.Blob(idMeta).kind == BlobKind::Meta);
    CHECK(reader.Blob(idRaw).kind == BlobKind::Raw);

    Decompressor decompressor;
    Bytes out;
    CHECK(reader.ReadBlob(idMeta, out, decompressor) && out == meta);
    CHECK(reader.ReadBlob(idModule, out, decompressor) && out == module);
    CHECK(reader.ReadBlob(idRaw, out, decompressor) && out == raw);
    CHECK(reader.ReadBlob(idStored, out, decompressor) && out == incompressible);
    CHECK(reader.ReadBlob(idEmpty, out, decompressor) && out.empty());
    CHECK(!reader.ReadBlob(5, out, decompressor));
    CHECK(!reader.ReadBlob(NoBlob, out, decompressor));

    const auto* hit = reader.Find(Name(2));
    CHECK(hit != nullptr);
    if (hit) {
        CHECK(hit->metaBlob == idMeta && hit->moduleBlob == idModule && hit->moduleOffset == 10);
        Bytes file;
        CHECK(reader.Reconstruct(*hit, file, decompressor) && file == Concat(meta, 10, module));
    }
    const auto* rawHit = reader.Find(Name(1));
    CHECK(rawHit != nullptr);
    if (rawHit) {
        Bytes file;
        CHECK(reader.Reconstruct(*rawHit, file, decompressor) && file == raw);
    }
    CHECK(reader.Find(Name(4)) == nullptr);
    CHECK(reader.Find(Hash128{0, 0}) == nullptr);
    CHECK(reader.Find(Hash128{~0ull, ~0ull}) == nullptr);
}

void TestReconstructOffsets(const std::filesystem::path& dir) {
    const auto path = dir / "reconstruct.pack";
    Compressor compressor({}, {});
    const auto meta = Text("0123456789abcdefghijklmnopqrstuvwxyz-meta-tail");
    const auto module = SpirvLike(4096, 11);
    PackWriter writer(path);
    const auto idMeta = writer.Append(compressor.Compress(Plain(BlobKind::Meta, meta)));
    const auto idModule = writer.Append(compressor.Compress(Plain(BlobKind::Module, module)));
    const std::uint64_t offsets[] = {0, 1, 17, meta.size() - 1, meta.size()};
    for (std::uint64_t i = 0; i < std::size(offsets); ++i) writer.AddEntry({Name(100 + i), idMeta, idModule, offsets[i]});
    writer.AddEntry({Name(200), idMeta, NoBlob, 0});
    CHECK(writer.Finish().has_value());
    PackReader reader(path);
    CHECK(reader.Valid());
    if (!reader.Valid()) return;
    Decompressor decompressor;
    for (std::uint64_t i = 0; i < std::size(offsets); ++i) {
        const auto* entry = reader.Find(Name(100 + i));
        CHECK(entry != nullptr);
        if (!entry) continue;
        Bytes file;
        CHECK(reader.Reconstruct(*entry, file, decompressor));
        CHECK(file == Concat(meta, offsets[i], module));
    }
    const auto* metaOnly = reader.Find(Name(200));
    CHECK(metaOnly != nullptr);
    if (metaOnly) {
        Bytes file;
        CHECK(reader.Reconstruct(*metaOnly, file, decompressor) && file == meta);
    }
    Bytes file;
    CHECK(!reader.Reconstruct(EntryRecord{Name(1), idMeta, idModule, meta.size() + 1}, file, decompressor));
    CHECK(!reader.Reconstruct(EntryRecord{Name(1), 7, NoBlob, 0}, file, decompressor));
}

void TestDelta(const std::filesystem::path& dir) {
    const auto path = dir / "delta.pack";
    Compressor compressor({}, {});
    const auto base = SpirvLike(3 * 1024 * 1024, 21);
    const auto target = Mutate(base, 40, 22);
    const auto target2 = Mutate(base, 80, 23);
    const auto keyframe = compressor.Compress(Plain(BlobKind::Module, base));
    const auto alone = compressor.Compress(Plain(BlobKind::Module, target));
    const auto delta = compressor.Compress({BlobKind::Module, target, 0, base});
    const auto delta2 = compressor.Compress({BlobKind::Module, target2, 0, base});
    CHECK(delta.baseBlob == 0 && delta.dictionary == NoBlob);
    std::printf("delta 3 MiB: raw %zu, standalone %zu, delta %zu\n", target.size(), alone.data.size(), delta.data.size());
    CHECK(delta.data.size() * 50 < alone.data.size());

    PackWriter writer(path);
    const auto idBase = writer.Append(keyframe);
    const auto idDelta = writer.Append(delta);
    const auto idDelta2 = writer.Append(delta2);
    writer.AddEntry({Name(1), idDelta, NoBlob, 0});
    CHECK(writer.Finish().has_value());
    PackReader reader(path);
    CHECK(reader.Valid());
    if (!reader.Valid()) return;
    CHECK(reader.Blob(idDelta).baseBlob == idBase);
    Decompressor decompressor;
    Bytes out;
    CHECK(reader.ReadBlob(idDelta, out, decompressor) && out == target);
    CHECK(reader.ReadBlob(idDelta2, out, decompressor) && out == target2);
    CHECK(reader.ReadBlob(idBase, out, decompressor) && out == base);
    CHECK(reader.ReadBlob(idDelta, out, decompressor) && out == target);
    std::vector<int> results(4, 0);
    std::vector<std::thread> threads;
    for (std::size_t t = 0; t < results.size(); ++t) {
        threads.emplace_back([&, t] {
            Decompressor local;
            Bytes bytes;
            bool ok = true;
            for (int round = 0; round < 3; ++round) {
                ok = ok && reader.ReadBlob((t + round) % 2 ? idDelta : idDelta2, bytes, local) && bytes == ((t + round) % 2 ? target : target2);
                ok = ok && reader.ReadBlob(idBase, bytes, local) && bytes == base;
            }
            results[t] = ok ? 1 : 0;
        });
    }
    for (auto& thread : threads) thread.join();
    CHECK(std::all_of(results.begin(), results.end(), [](int ok) { return ok == 1; }));
}

void TestLargeDelta(const std::filesystem::path& dir) {
    const auto path = dir / "large_delta.pack";
    CompressOptions options;
    options.level = 3;
    Compressor compressor(options, {});
    const auto base = RandomBytes(20 * 1024 * 1024, 31);
    const auto target = Mutate(base, 200, 32);
    const auto keyframe = compressor.Compress(Plain(BlobKind::Module, base));
    const auto delta = compressor.Compress({BlobKind::Module, target, 0, base});
    std::printf("delta 20 MiB: raw %zu, keyframe %zu, delta %zu\n", target.size(), keyframe.data.size(), delta.data.size());
    CHECK(delta.baseBlob == 0);
    CHECK(delta.data.size() < target.size() / 100);
    PackWriter writer(path);
    writer.Append(keyframe);
    writer.Append(delta);
    CHECK(writer.Finish().has_value());
    PackReader reader(path);
    CHECK(reader.Valid());
    if (!reader.Valid()) return;
    Decompressor decompressor;
    Bytes out;
    CHECK(reader.ReadBlob(1, out, decompressor) && out == target);
    CHECK(reader.ReadBlob(0, out, decompressor) && out == base);
}

Bytes MetaLike(Random& random, std::uint64_t index) {
    std::string text = "{\"stage\":\"" + std::string(random.Below(2) ? "pixel" : "vertex") + "\",\"key\":\"" + std::to_string(random.Next()) +
                       "\",\"resources\":[{\"set\":0,\"binding\":" + std::to_string(random.Below(8)) + ",\"type\":\"uniform_buffer\",\"size\":" + std::to_string(random.Below(4096)) +
                       "},{\"set\":1,\"binding\":" + std::to_string(random.Below(8)) + ",\"type\":\"sampled_image\",\"format\":\"r8g8b8a8_unorm\"}],\"index\":" + std::to_string(index) +
                       ",\"flags\":\"depth_write|blend_enable|cull_back\",\"version\":3}";
    return Text(text);
}

void TestDictionary(const std::filesystem::path& dir) {
    const auto path = dir / "dictionary.pack";
    Random random(41);
    std::vector<Bytes> metas;
    for (std::uint64_t i = 0; i < 600; ++i) metas.push_back(MetaLike(random, i));
    std::vector<std::span<const std::byte>> samples(metas.begin(), metas.begin() + 400);
    const auto dictionary = TrainDictionary(samples, 16 * 1024);
    CHECK(!dictionary.empty());
    CHECK(TrainDictionary(std::span<const std::span<const std::byte>>(samples.data(), 2), 16 * 1024).empty());
    if (dictionary.empty()) return;
    const std::vector<Bytes> dictionaries{dictionary};
    Compressor withDictionary({}, dictionaries);
    Compressor plain({}, {});
    std::size_t plainBytes = 0;
    std::size_t dictionaryBytes = 0;
    PackWriter writer(path);
    CHECK(writer.AddDictionary(dictionary) == 0);
    std::vector<std::uint32_t> ids;
    for (std::size_t i = 0; i < metas.size(); ++i) {
        plainBytes += plain.Compress(Plain(BlobKind::Meta, metas[i])).data.size();
        const auto blob = withDictionary.Compress({BlobKind::Meta, metas[i], NoBlob, {}, 0});
        dictionaryBytes += blob.data.size();
        ids.push_back(writer.Append(blob));
        writer.AddEntry({Name(1000 + i), ids.back(), NoBlob, 0});
    }
    std::printf("dictionary: %zu metas, raw-compressed %zu bytes, with dictionary %zu bytes\n", metas.size(), plainBytes, dictionaryBytes);
    CHECK(dictionaryBytes * 2 < plainBytes);
    const auto summary = writer.Finish();
    CHECK(summary.has_value() && summary->dictionaries == 1 && summary->dictionaryBytes == dictionary.size());
    PackReader reader(path);
    CHECK(reader.Valid());
    if (!reader.Valid()) return;
    CHECK(reader.DictionaryCount() == 1 && reader.DictionaryBytes() == dictionary.size());
    Decompressor decompressor;
    Bytes out;
    bool all = true;
    for (std::size_t i = 0; i < metas.size(); ++i) {
        all = all && reader.Blob(ids[i]).dictionary == 0;
        all = all && reader.ReadBlob(ids[i], out, decompressor) && out == metas[i];
    }
    CHECK(all);
}

void TestCompressorRejects() {
    const std::vector<Bytes> dictionaries{Bytes(512, std::byte{7})};
    Compressor compressor({}, dictionaries);
    const auto bytes = SpirvLike(4096, 51);
    bool threw = false;
    try {
        (void)compressor.Compress({BlobKind::Module, bytes, 0, bytes, 0});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
    threw = false;
    try {
        (void)compressor.Compress({BlobKind::Module, bytes, NoBlob, {}, 1});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
    threw = false;
    try {
        (void)compressor.Compress({BlobKind::Module, bytes, NoBlob, bytes, NoBlob});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}

template <typename Setup>
void ExpectWriterRejects(const std::filesystem::path& path, const char* what, Setup setup) {
    {
        PackWriter writer(path);
        setup(writer);
        const bool rejected = !writer.Valid() && !writer.Error().empty();
        if (!rejected) std::printf("writer did not reject: %s\n", what);
        CHECK(rejected);
        CHECK(writer.Append(Stored(BlobKind::Raw, Text("after failure"))) == NoBlob);
        CHECK(!writer.Finish().has_value());
    }
    CHECK(!std::filesystem::exists(path));
    CHECK(!std::filesystem::exists(TmpOf(path)));
}

void TestWriterRejects(const std::filesystem::path& dir) {
    const auto path = dir / "rejected.pack";
    const auto module = Stored(BlobKind::Module, SpirvLike(256, 61));
    const auto raw = Stored(BlobKind::Raw, Text("raw"));
    auto deltaOn = [](std::uint32_t base) {
        auto blob = Stored(BlobKind::Module, SpirvLike(256, 62));
        blob.baseBlob = base;
        return blob;
    };
    ExpectWriterRejects(path, "base not appended", [&](PackWriter& writer) {
        writer.Append(module);
        CHECK(writer.Append(deltaOn(1)) == NoBlob);
    });
    ExpectWriterRejects(path, "base not a module", [&](PackWriter& writer) {
        writer.Append(raw);
        CHECK(writer.Append(deltaOn(0)) == NoBlob);
    });
    ExpectWriterRejects(path, "base has a base", [&](PackWriter& writer) {
        writer.Append(module);
        CHECK(writer.Append(deltaOn(0)) == 1);
        CHECK(writer.Append(deltaOn(1)) == NoBlob);
    });
    ExpectWriterRejects(path, "unknown dictionary", [&](PackWriter& writer) {
        writer.AddDictionary(Bytes(300, std::byte{1}));
        auto blob = raw;
        blob.dictionary = 1;
        CHECK(writer.Append(blob) == NoBlob);
    });
    ExpectWriterRejects(path, "base and dictionary", [&](PackWriter& writer) {
        writer.AddDictionary(Bytes(300, std::byte{1}));
        writer.Append(module);
        auto blob = deltaOn(0);
        blob.dictionary = 0;
        CHECK(writer.Append(blob) == NoBlob);
    });
    ExpectWriterRejects(path, "meta blob out of range", [&](PackWriter& writer) {
        writer.Append(raw);
        writer.AddEntry({Name(1), 1, NoBlob, 0});
    });
    ExpectWriterRejects(path, "meta blob missing", [&](PackWriter& writer) {
        writer.Append(raw);
        writer.AddEntry({Name(1), NoBlob, NoBlob, 0});
    });
    ExpectWriterRejects(path, "module blob out of range", [&](PackWriter& writer) {
        writer.Append(raw);
        writer.AddEntry({Name(1), 0, 1, 0});
    });
    ExpectWriterRejects(path, "module offset past meta", [&](PackWriter& writer) {
        writer.Append(raw);
        writer.Append(module);
        writer.AddEntry({Name(1), 0, 1, 4});
    });
    auto transformed = module;
    transformed.encodedBytes = transformed.data.size();
    ExpectWriterRejects(path, "untransformed delta on a transformed base", [&](PackWriter& writer) {
        writer.Append(transformed);
        CHECK(writer.Append(deltaOn(0)) == NoBlob);
    });
    ExpectWriterRejects(path, "transformed delta on an untransformed base", [&](PackWriter& writer) {
        writer.Append(module);
        auto blob = transformed;
        blob.baseBlob = 0;
        CHECK(writer.Append(blob) == NoBlob);
    });
    ExpectWriterRejects(path, "transformed meta", [&](PackWriter& writer) {
        auto blob = transformed;
        blob.kind = BlobKind::Meta;
        CHECK(writer.Append(blob) == NoBlob);
    });
    {
        PackWriter writer(path);
        writer.Append(raw);
        writer.AddEntry({Name(1), 0, NoBlob, 3});
        writer.AddEntry({Name(2), 0, NoBlob, 0});
        writer.AddEntry({Name(1), 0, NoBlob, 0});
        CHECK(writer.Valid());
        CHECK(!writer.Finish().has_value());
        CHECK(!writer.Error().empty());
    }
    CHECK(!std::filesystem::exists(path));
    CHECK(!std::filesystem::exists(TmpOf(path)));
    {
        PackWriter writer(path);
        writer.Append(raw);
    }
    CHECK(!std::filesystem::exists(path));
    CHECK(!std::filesystem::exists(TmpOf(path)));
}

void TestEmptyAndOverwrite(const std::filesystem::path& dir) {
    const auto path = dir / "empty.pack";
    {
        PackWriter writer(path);
        const auto summary = writer.Finish();
        CHECK(summary.has_value() && summary->entries == 0 && summary->blobs == 0);
    }
    {
        PackReader reader(path);
        CHECK(reader.Valid());
        CHECK(reader.Entries().empty() && reader.BlobCount() == 0 && reader.DictionaryCount() == 0 && reader.DictionaryBytes() == 0);
        CHECK(reader.Find(Name(1)) == nullptr);
        Decompressor decompressor;
        Bytes out;
        CHECK(!reader.ReadBlob(0, out, decompressor));
    }
    {
        PackWriter writer(path);
        writer.Append(Stored(BlobKind::Raw, Text("second")));
        writer.AddEntry({Name(9), 0, NoBlob, 0});
        CHECK(writer.Finish().has_value());
    }
    PackReader reader(path);
    CHECK(reader.Valid() && reader.Entries().size() == 1 && reader.Find(Name(9)) != nullptr);
    PackReader missing(dir / "missing.pack");
    CHECK(!missing.Valid() && !missing.Error().empty());
}

void TestCorruption(const std::filesystem::path& dir) {
    const auto path = dir / "corrupt_source.pack";
    Compressor compressor({}, {});
    const auto module = SpirvLike(100000, 71);
    const auto stored = RandomBytes(4096, 72);
    {
        PackWriter writer(path);
        writer.Append(compressor.Compress(Plain(BlobKind::Module, module)));
        writer.Append(compressor.Compress(Plain(BlobKind::Raw, stored)));
        writer.Append(compressor.Compress({BlobKind::Module, Mutate(module, 5, 73), 0, module}));
        writer.AddEntry({Name(1), 1, 0, 100});
        writer.AddEntry({Name(2), 1, 2, 0});
        CHECK(writer.Finish().has_value());
    }
    const auto original = LoadFile(path);
    CHECK(original.size() > 128);
    if (original.size() <= 128) return;
    const auto blobTable = static_cast<std::size_t>(Load64(original, 24));
    const auto blob0Offset = static_cast<std::size_t>(Load64(original, blobTable));
    const auto blob0Stored = static_cast<std::size_t>(Load64(original, blobTable + 8));
    const auto blob1Offset = static_cast<std::size_t>(Load64(original, blobTable + 64));
    const auto corrupt = dir / "corrupt.pack";

    auto openFlipped = [&](std::size_t at) {
        auto bytes = original;
        bytes[at] ^= std::byte{0x40};
        SaveFile(corrupt, bytes);
        PackReader reader(corrupt);
        return reader.Valid();
    };
    CHECK(!openFlipped(0));
    CHECK(!openFlipped(30));
    CHECK(!openFlipped(blobTable + 3));
    CHECK(!openFlipped(blobTable + 64 + 16));
    CHECK(!openFlipped(original.size() - 30));
    CHECK(!openFlipped(original.size() - 1));
    bool everyTableByte = true;
    for (std::size_t at = blobTable; at < original.size(); ++at) everyTableByte = everyTableByte && !openFlipped(at);
    CHECK(everyTableByte);

    auto readFlipped = [&](std::size_t at, std::uint32_t id) {
        auto bytes = original;
        bytes[at] ^= std::byte{0x40};
        SaveFile(corrupt, bytes);
        PackReader reader(corrupt);
        CHECK(reader.Valid());
        Decompressor decompressor;
        Bytes out;
        return reader.ReadBlob(id, out, decompressor);
    };
    CHECK(!readFlipped(blob0Offset + blob0Stored / 2, 0));
    CHECK(!readFlipped(blob0Offset + blob0Stored - 1, 0));
    CHECK(!readFlipped(blob0Offset + 1, 0));
    CHECK(!readFlipped(blob0Offset + blob0Stored / 2, 2));
    CHECK(!readFlipped(blob1Offset + 100, 1));
    {
        auto bytes = original;
        bytes[blob0Offset + blob0Stored / 3] ^= std::byte{0x01};
        SaveFile(corrupt, bytes);
        PackReader reader(corrupt);
        Decompressor decompressor;
        Bytes file;
        const auto* entry = reader.Find(Name(1));
        CHECK(entry != nullptr && !reader.Reconstruct(*entry, file, decompressor));
        CHECK(reader.ReadBlob(1, file, decompressor) && file == stored);
    }
    {
        PackReader reader(path);
        Decompressor decompressor;
        Bytes out;
        CHECK(reader.ReadBlob(2, out, decompressor) && out == Mutate(module, 5, 73));
    }
    for (const std::size_t length : {std::size_t{0}, std::size_t{50}, std::size_t{128}, blobTable, original.size() - 32, original.size() - 1}) {
        SaveFile(corrupt, Bytes(original.begin(), original.begin() + static_cast<std::ptrdiff_t>(length)));
        PackReader reader(corrupt);
        CHECK(!reader.Valid());
        CHECK(reader.Entries().empty());
    }
    {
        auto bytes = original;
        bytes.push_back(std::byte{0});
        SaveFile(corrupt, bytes);
        PackReader reader(corrupt);
        CHECK(!reader.Valid());
    }
}

void WriteTwinPack(const std::filesystem::path& path, const Bytes& base, const Bytes& target, const Bytes& dictionary, const Bytes& meta) {
    const std::vector<Bytes> dictionaries{dictionary};
    Compressor compressor({}, dictionaries);
    PackWriter writer(path);
    writer.AddDictionary(dictionary);
    writer.Append(compressor.Compress(Plain(BlobKind::Module, base)));
    writer.Append(compressor.Compress({BlobKind::Module, target, 0, base}));
    writer.Append(compressor.Compress({BlobKind::Meta, meta, NoBlob, {}, 0}));
    CHECK(writer.Finish().has_value());
}

void TestDecompressorAcrossReaders(const std::filesystem::path& dir) {
    Random random(81);
    std::vector<Bytes> metasA;
    std::vector<Bytes> metasB;
    for (std::uint64_t i = 0; i < 200; ++i) metasA.push_back(MetaLike(random, i));
    for (std::uint64_t i = 0; i < 200; ++i) {
        auto text = MetaLike(random, i + 5000);
        std::reverse(text.begin(), text.end());
        metasB.push_back(text);
    }
    const std::vector<std::span<const std::byte>> samplesA(metasA.begin(), metasA.end());
    const std::vector<std::span<const std::byte>> samplesB(metasB.begin(), metasB.end());
    const auto dictionaryA = TrainDictionary(samplesA, 8192);
    const auto dictionaryB = TrainDictionary(samplesB, 8192);
    CHECK(!dictionaryA.empty() && !dictionaryB.empty());
    const auto baseA = SpirvLike(300000, 82);
    const auto baseB = SpirvLike(300000, 83);
    const auto targetA = Mutate(baseA, 10, 84);
    const auto targetB = Mutate(baseB, 10, 85);
    const auto pathA = dir / "twin_a.pack";
    const auto pathB = dir / "twin_b.pack";
    WriteTwinPack(pathA, baseA, targetA, dictionaryA, metasA[0]);
    WriteTwinPack(pathB, baseB, targetB, dictionaryB, metasB[0]);
    Decompressor decompressor;
    Bytes out;
    {
        PackReader a(pathA);
        PackReader b(pathB);
        CHECK(a.Valid() && b.Valid());
        CHECK(a.ReadBlob(1, out, decompressor) && out == targetA);
        CHECK(a.ReadBlob(2, out, decompressor) && out == metasA[0]);
        CHECK(b.ReadBlob(1, out, decompressor) && out == targetB);
        CHECK(b.ReadBlob(2, out, decompressor) && out == metasB[0]);
        CHECK(a.ReadBlob(1, out, decompressor) && out == targetA);
        CHECK(a.ReadBlob(2, out, decompressor) && out == metasA[0]);
    }
    {
        PackReader b(pathB);
        CHECK(b.ReadBlob(1, out, decompressor) && out == targetB);
        CHECK(b.ReadBlob(2, out, decompressor) && out == metasB[0]);
    }
    {
        PackReader a(pathA);
        CHECK(a.ReadBlob(1, out, decompressor) && out == targetA);
        CHECK(a.ReadBlob(2, out, decompressor) && out == metasA[0]);
    }
}

Bytes ToVersion1(const Bytes& pack) {
    const auto table = Load64(pack, 24), count = Load64(pack, 32), rest = Load64(pack, 40), entries = Load64(pack, 56);
    const auto at = [&](std::uint64_t offset) { return pack.begin() + static_cast<std::ptrdiff_t>(offset); };
    Bytes out(at(0), at(table));
    for (std::uint64_t i = 0; i < count; ++i) out.insert(out.end(), at(table + i * 64), at(table + i * 64 + 56));
    out.insert(out.end(), at(rest), pack.end());
    const std::uint32_t version = 1, recordBytes = 56;
    const std::uint64_t fields[][2] = {{16, out.size()}, {40, rest - count * 8}, {56, entries - count * 8}};
    std::memcpy(out.data() + 8, &version, 4);
    std::memcpy(out.data() + 72, &recordBytes, 4);
    for (const auto& field : fields) std::memcpy(out.data() + field[0], &field[1], 8);
    Bytes hashed(out.begin(), out.begin() + 88);
    hashed.insert(hashed.end(), out.begin() + static_cast<std::ptrdiff_t>(table), out.end());
    const auto hash = ContentHash(hashed);
    std::memcpy(out.data() + 88, hash.data(), 16);
    return out;
}

Bytes EncodedOf(const Bytes& module) {
    Bytes encoded;
    if (!EncodeSpirv(module, encoded)) encoded.clear();
    return encoded;
}

void TestTransformed(const std::filesystem::path& dir) {
    const auto path = dir / "transformed.pack";
    const std::vector<Bytes> modules{ValidSpirv(1, 0, 4000), ValidSpirv(1, 5, 4000), ValidSpirv(1, 9, 4000), RandomBytes(5000, 2), ValidSpirv(3, 0, 1000)};
    std::vector<Bytes> encoded;
    for (const auto& module : modules) encoded.push_back(EncodedOf(module));
    const bool transforms = !encoded[0].empty();
    CHECK(encoded[3].empty());
    CHECK(encoded[1].empty() != transforms && encoded[2].empty() != transforms && encoded[4].empty() != transforms);
    const auto meta = Text("the meta of a transformed module");
    Compressor compressor({}, {});
    std::size_t stored = 0;
    {
        PackWriter writer(path);
        for (std::size_t i = 0; i < modules.size(); ++i) {
            BlobRequest request{BlobKind::Module, modules[i]};
            request.encoded = encoded[i];
            if (i == 1 || i == 2) {
                request.baseBlob = 0;
                request.baseBytes = transforms ? encoded[0] : modules[0];
            }
            const auto blob = compressor.Compress(request);
            CHECK(blob.encodedBytes == encoded[i].size() && blob.rawBytes == modules[i].size() && blob.rawHash == ContentHash(modules[i]));
            if (i == 1 || i == 2) CHECK(blob.baseBlob == 0);
            stored += blob.data.size();
            CHECK(writer.Append(blob) == i);
        }
        writer.Append(compressor.Compress(Plain(BlobKind::Meta, meta)));
        for (std::uint32_t i = 0; i < modules.size(); ++i) writer.AddEntry({Name(i), 5, i, 7});
        CHECK(writer.Finish().has_value());
    }
    std::printf("transform %s, stored %zu bytes\n", transforms ? "on" : "off", stored);
    const PackReader reader(path);
    CHECK(reader.Valid() && reader.Version() == 2);
    if (!reader.Valid()) return;
    Bytes out;
    for (const auto& order : {std::vector<std::uint32_t>{0, 1, 2, 0, 3, 4, 1}, std::vector<std::uint32_t>{2, 0, 0, 4, 1, 3}}) {
        Decompressor decompressor;
        for (const auto id : order) {
            CHECK(reader.Blob(id).encodedBytes == encoded[id].size());
            CHECK(reader.ReadBlob(id, out, decompressor) && out == modules[id]);
        }
        for (std::uint32_t i = 0; i < modules.size(); ++i) CHECK(reader.Reconstruct(*reader.Find(Name(i)), out, decompressor) && out == Concat(meta, 7, modules[i]));
    }
    Decompressor first, second;
    const auto base = reader.ReadBase(0, first);
    CHECK(base != nullptr && reader.ReadBase(99, first) == nullptr);
    for (const std::uint32_t id : {1u, 0u, 3u}) {
        second.UseBase(base);
        CHECK(reader.ReadBlob(id, out, second) && out == modules[id]);
        second.ReleaseBuffers();
    }
    CHECK(!reader.ReadBlob(0, std::span<std::byte>(out).first(8), second));

    const auto damaged = dir / "damaged_transform.pack";
    const auto& sample = transforms ? encoded[4] : modules[4];
    {
        PackWriter writer(damaged);
        for (std::size_t at = 0; at < sample.size(); at += 97) {
            auto bytes = sample;
            bytes[at] ^= std::byte{0x41};
            BlobRequest request{BlobKind::Module, modules[4]};
            request.encoded = bytes;
            writer.Append(compressor.Compress(request));
        }
        BlobRequest shortened{BlobKind::Module, modules[4]};
        shortened.encoded = std::span<const std::byte>(sample).first(sample.size() / 2);
        writer.Append(compressor.Compress(shortened));
        auto garbage = Stored(BlobKind::Module, RandomBytes(300, 5));
        garbage.encodedBytes = garbage.data.size();
        writer.Append(garbage);
        CHECK(writer.Finish().has_value());
    }
    {
        const PackReader broken(damaged);
        CHECK(broken.Valid() && broken.BlobCount() > 10);
        Decompressor decompressor;
        for (std::uint32_t id = 0; id < broken.BlobCount(); ++id) CHECK(!broken.ReadBlob(id, out, decompressor) || out == modules[4]);
        CHECK(!broken.ReadBlob(static_cast<std::uint32_t>(broken.BlobCount() - 1), out, decompressor));
    }
    SaveFile(damaged, ToVersion1(LoadFile(damaged)));
    CHECK(!PackReader(damaged).Valid());
}

void TestVersion1(const std::filesystem::path& dir) {
    const auto path = dir / "version1.pack";
    Random random(111);
    std::vector<Bytes> metas;
    for (std::uint64_t i = 0; i < 200; ++i) metas.push_back(MetaLike(random, i));
    const std::vector<Bytes> dictionaries{TrainDictionary(std::vector<std::span<const std::byte>>(metas.begin(), metas.end()), 8192)};
    const auto base = SpirvLike(100000, 112), target = Mutate(base, 10, 113), noise = RandomBytes(3000, 114);
    Compressor compressor({}, dictionaries);
    {
        PackWriter writer(path);
        writer.AddDictionary(dictionaries[0]);
        writer.Append(compressor.Compress(Plain(BlobKind::Module, base)));
        writer.Append(compressor.Compress({BlobKind::Module, target, 0, base}));
        writer.Append(compressor.Compress({BlobKind::Meta, metas[3], NoBlob, {}, 0}));
        writer.Append(compressor.Compress(Plain(BlobKind::Raw, noise)));
        writer.AddEntry({Name(1), 2, 1, 20});
        writer.AddEntry({Name(2), 3, 0, 0});
        CHECK(writer.Finish().has_value());
    }
    const auto old = ToVersion1(LoadFile(path));
    SaveFile(path, old);
    {
        const PackReader reader(path);
        CHECK(reader.Valid() && reader.Version() == 1 && reader.BlobCount() == 4 && reader.Entries().size() == 2);
        if (!reader.Valid()) return;
        Decompressor decompressor;
        Bytes out;
        CHECK(reader.Reconstruct(*reader.Find(Name(1)), out, decompressor) && out == Concat(metas[3], 20, target));
        CHECK(reader.Reconstruct(*reader.Find(Name(2)), out, decompressor) && out == Concat(noise, 0, base));
        CHECK(reader.Blob(1).baseBlob == 0 && reader.Blob(1).encodedBytes == 0 && reader.Blob(2).dictionary == 0);
    }
    const auto table = static_cast<std::size_t>(Load64(old, 24));
    for (const std::size_t at : {std::size_t{8}, std::size_t{72}, table + 3, table + 56 + 45, old.size() - 1}) {
        auto bytes = old;
        bytes[at] ^= std::byte{0x02};
        SaveFile(path, bytes);
        CHECK(!PackReader(path).Valid());
    }
}

void TestDecodeSpeed(const std::filesystem::path& dir) {
    const auto path = dir / "speed.pack";
    const auto module = SpirvLike(32 * 1024 * 1024, 91);
    Compressor compressor({}, {});
    const auto blob = compressor.Compress(Plain(BlobKind::Module, module));
    {
        PackWriter writer(path);
        writer.Append(blob);
        CHECK(writer.Finish().has_value());
    }
    PackReader reader(path);
    CHECK(reader.Valid());
    Decompressor decompressor;
    Bytes out;
    double best = 1e30;
    for (int pass = 0; pass < 5; ++pass) {
        const auto start = Clock::now();
        const bool ok = reader.ReadBlob(0, out, decompressor);
        best = std::min(best, Milliseconds(Clock::now() - start));
        CHECK(ok);
    }
    CHECK(out == module);
    const auto start = Clock::now();
    const auto hash = ContentHash(module);
    const auto hashMs = Milliseconds(Clock::now() - start);
    CHECK(hash == blob.rawHash);
    const double megabytes = static_cast<double>(module.size()) / 1e6;
    std::printf("decode 32 MiB module: stored %zu bytes (ratio %.2f), %.1f ms, %.0f MB/s; ContentHash %.0f MB/s\n", blob.data.size(),
                static_cast<double>(module.size()) / static_cast<double>(blob.data.size()), best, megabytes / (best / 1000.0), megabytes / (hashMs / 1000.0));
}

void TestOpenTime(const std::filesystem::path& dir) {
    const auto path = dir / "many.pack";
    constexpr std::uint64_t count = 300000;
    {
        PackWriter writer(path);
        Bytes bytes(24);
        for (std::uint64_t i = 0; i < count; ++i) {
            std::memcpy(bytes.data(), &i, sizeof(i));
            writer.Append(Stored(i % 2 ? BlobKind::Meta : BlobKind::Module, bytes));
        }
        Random random(101);
        for (std::uint64_t i = 0; i < count; ++i) writer.AddEntry({Hash128{random.Next(), i}, static_cast<std::uint32_t>(i), static_cast<std::uint32_t>((i + 1) % count), 8});
        const auto summary = writer.Finish();
        CHECK(summary.has_value());
        if (summary) std::printf("300k pack: %llu bytes, index %llu bytes\n", static_cast<unsigned long long>(summary->fileBytes), static_cast<unsigned long long>(summary->indexBytes));
    }
    double first = 0;
    double best = 1e30;
    for (int pass = 0; pass < 3; ++pass) {
        const auto start = Clock::now();
        PackReader reader(path);
        const auto elapsed = Milliseconds(Clock::now() - start);
        CHECK(reader.Valid());
        if (pass == 0) first = elapsed;
        best = std::min(best, elapsed);
        if (pass == 0) {
            CHECK(reader.Entries().size() == count && reader.BlobCount() == count);
            Random random(101);
            bool found = true;
            const auto lookupStart = Clock::now();
            for (std::uint64_t i = 0; i < count; ++i) {
                const auto* entry = reader.Find(Hash128{random.Next(), i});
                found = found && entry != nullptr && entry->metaBlob == i;
            }
            const auto lookupMs = Milliseconds(Clock::now() - lookupStart);
            CHECK(found);
            CHECK(reader.Find(Hash128{1, count + 1}) == nullptr);
            Decompressor decompressor;
            Bytes file;
            const auto* entry = reader.Find(Hash128{Random(101).Next(), 0});
            CHECK(entry && reader.Reconstruct(*entry, file, decompressor) && file.size() == 48);
            std::printf("300k lookups: %.1f ms\n", lookupMs);
        }
    }
    std::printf("open 300k entries / 300k blobs: first %.2f ms, best %.2f ms\n", first, best);
    CHECK(best < 100.0);
}

}

int main() {
    try {
        TempDir temp;
        TestEntryNameHash();
        TestContentHash();
        TestRoundTrip(temp.path);
        TestReconstructOffsets(temp.path);
        TestDelta(temp.path);
        TestLargeDelta(temp.path);
        TestDictionary(temp.path);
        TestCompressorRejects();
        TestWriterRejects(temp.path);
        TestEmptyAndOverwrite(temp.path);
        TestCorruption(temp.path);
        TestDecompressorAcrossReaders(temp.path);
        TestTransformed(temp.path);
        TestVersion1(temp.path);
        TestDecodeSpeed(temp.path);
        TestOpenTime(temp.path);
    } catch (const std::exception& error) {
        std::printf("FAILED with exception: %s\n", error.what());
        return 1;
    }
    if (failures != 0) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("all store tests passed\n");
    return 0;
}
