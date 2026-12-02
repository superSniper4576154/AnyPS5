#include "EntryAnalysis.hpp"
#include "PackBuild.hpp"
#include "ShaderCacheStore.hpp"
#include "SpirvTransform.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <span>
#include <string>
#include <system_error>
#include <vector>

namespace {

using namespace ShaderCachePack;
namespace fs = std::filesystem;

int failures = 0;

void Require(bool condition, const std::string& what) {
    if (condition) return;
    ++failures;
    std::fprintf(stderr, "FAILED: %s\n", what.c_str());
    std::fflush(stderr);
}

class Random {
public:
    explicit Random(std::uint64_t seed) : state(seed) {}
    std::uint64_t Next() {
        state += 0x9e3779b97f4a7c15ull;
        auto value = state;
        value = (value ^ (value >> 30u)) * 0xbf58476d1ce4e5b9ull;
        value = (value ^ (value >> 27u)) * 0x94d049bb133111ebull;
        return value ^ (value >> 31u);
    }
    std::uint32_t Below(std::uint32_t limit) { return static_cast<std::uint32_t>(Next() % limit); }

private:
    std::uint64_t state;
};

using Words = std::vector<std::uint32_t>;
using Bytes = std::vector<std::byte>;

void AppendInstruction(Words& words, Random& random, std::uint32_t minimumWords) {
    const auto count = minimumWords + random.Below(6);
    words.push_back((count << 16u) | (1u + random.Below(400)));
    for (std::uint32_t i = 1; i < count; ++i) words.push_back(random.Below(4096));
}

Words Preamble() {
    Words words{0x07230203u, 0x00010500u, 0x000d000bu, 5000u, 0u};
    Random random(0x5eedull);
    words.push_back((2u << 16u) | 17u);
    words.push_back(1u);
    for (int i = 0; i < 40; ++i) AppendInstruction(words, random, 2);
    return words;
}

Words MakeModule(std::uint64_t seed, std::size_t instructions) {
    Words words = Preamble();
    Random random(seed);
    for (std::size_t i = 0; i < instructions; ++i) AppendInstruction(words, random, 2);
    return words;
}

Words ValidModule(std::uint64_t seed, std::uint32_t shift, std::uint32_t instructions) {
    Random random(seed);
    Words words;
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
    return words;
}

Words EditModule(const Words& module, std::uint64_t seed, int edits) {
    Words words = module;
    Random random(seed);
    const auto preamble = Preamble().size();
    for (int e = 0; e < edits; ++e) {
        auto index = preamble + random.Below(static_cast<std::uint32_t>(words.size() - preamble));
        while (index < words.size() && (words[index] >> 16u) != 0u) ++index;
        if (index < words.size()) words[index] ^= 0x55u;
    }
    return words;
}

Words ExtendModule(const Words& module, std::uint64_t seed, std::size_t instructions) {
    Words words = module;
    Random random(seed);
    for (std::size_t i = 0; i < instructions; ++i) AppendInstruction(words, random, 2);
    return words;
}

Bytes AsBytes(const Words& words) {
    Bytes bytes(words.size() * 4);
    for (std::size_t i = 0; i < words.size(); ++i) {
        for (int b = 0; b < 4; ++b) bytes[i * 4 + b] = static_cast<std::byte>((words[i] >> (8 * b)) & 0xffu);
    }
    return bytes;
}

void PutU32(Bytes& out, std::uint32_t value) {
    for (int b = 0; b < 4; ++b) out.push_back(static_cast<std::byte>((value >> (8 * b)) & 0xffu));
}

void PutU64(Bytes& out, std::uint64_t value) {
    for (int b = 0; b < 8; ++b) out.push_back(static_cast<std::byte>((value >> (8 * b)) & 0xffu));
}

std::size_t PayloadOffset(std::size_t keyBytes) {
    return (48 + keyBytes + 7) / 8 * 8;
}

Bytes Wrap(const Bytes& key, const Bytes& payload) {
    Bytes file;
    PutU32(file, 0x43535041u);
    PutU32(file, 99u);
    PutU64(file, 0x5496ab76b2017592ull);
    PutU64(file, key.size());
    PutU64(file, payload.size());
    PutU64(file, 0x1111222233334444ull);
    PutU64(file, 0x5555666677778888ull);
    file.insert(file.end(), key.begin(), key.end());
    file.resize(PayloadOffset(key.size()), std::byte{0});
    file.insert(file.end(), payload.begin(), payload.end());
    return file;
}

Bytes MakeKey(std::uint64_t seed, std::size_t bytes) {
    Bytes key;
    PutU32(key, 0x43535041u);
    PutU32(key, 99u);
    PutU64(key, 0x5496ab76b2017592ull);
    Random random(seed);
    while (key.size() < bytes) key.push_back(static_cast<std::byte>(random.Below(256)));
    key.resize(bytes);
    return key;
}

Bytes VariantPayload(const Words& module, std::uint64_t seed) {
    Bytes payload;
    PutU32(payload, 14u);
    PutU64(payload, module.size());
    const auto moduleBytes = AsBytes(module);
    payload.insert(payload.end(), moduleBytes.begin(), moduleBytes.end());
    PutU32(payload, 1u);
    Random random(seed);
    for (int i = 0; i < 300; ++i) payload.push_back(static_cast<std::byte>(random.Below(256)));
    return payload;
}

Bytes PlanPayload(std::uint64_t seed) {
    Bytes payload;
    Random random(seed);
    PutU32(payload, 2u);
    PutU64(payload, 7u);
    for (int i = 0; i < 64; ++i) PutU32(payload, random.Below(1u << 20u));
    const auto fake = AsBytes(MakeModule(seed, 4));
    payload.insert(payload.end(), fake.begin(), fake.end());
    for (int i = 0; i < 64; ++i) PutU32(payload, random.Below(1u << 20u));
    return payload;
}

Bytes TemplatePayload(std::uint64_t seed) {
    Random shared(0x7e3a1a7eull);
    Bytes payload;
    PutU32(payload, 2u);
    PutU64(payload, 9u);
    for (int i = 0; i < 3000; ++i) payload.push_back(static_cast<std::byte>(shared.Below(256)));
    Random random(seed);
    for (int i = 0; i < 16; ++i) payload[12 + random.Below(3000)] = static_cast<std::byte>(random.Below(256));
    return payload;
}

std::string HexName(Random& random) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string name;
    for (int i = 0; i < 32; ++i) name += digits[random.Below(16)];
    return name + ".bin";
}

bool WriteFile(const fs::path& path, const Bytes& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return static_cast<bool>(out);
}

Bytes ReadFile(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    const std::vector<char> chars((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    Bytes bytes(chars.size());
    if (!chars.empty()) std::memcpy(bytes.data(), chars.data(), chars.size());
    return bytes;
}

class TempDir {
public:
    explicit TempDir(const std::string& label) {
        const auto stamp = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        path = fs::temp_directory_path() / ("scp_build_tests_" + label + "_" + std::to_string(stamp));
        fs::create_directories(path / "cache");
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    [[nodiscard]] fs::path Cache() const { return path / "cache"; }
    [[nodiscard]] fs::path Pack(const std::string& name) const { return path / name; }
    fs::path path;
};

class Folder {
public:
    Folder(const fs::path& path, std::uint64_t seed) : folder(path), names(seed) {}
    std::string Add(const Bytes& file) {
        const auto name = HexName(names);
        WriteFile(folder / name, file);
        entries.push_back(name);
        return name;
    }
    fs::path folder;
    Random names;
    std::vector<std::string> entries;
};

struct RichCache {
    std::size_t entries = 0;
    std::size_t distinctModules = 0;
    std::size_t entriesWithModule = 0;
    std::size_t skipped = 0;
};

RichCache FillRich(const fs::path& folder, bool templates) {
    Folder cache(folder, 0x1234);
    RichCache rich;
    for (std::uint64_t i = 0; i < 6; ++i) cache.Add(Wrap(MakeKey(100 + i, 120), VariantPayload(MakeModule(1000 + i, 600), i)));
    const auto shared = MakeModule(2000, 500);
    for (std::uint64_t i = 0; i < 5; ++i) cache.Add(Wrap(MakeKey(200 + i, 130), VariantPayload(shared, 50 + i)));
    const auto base = MakeModule(3000, 700);
    for (std::uint64_t i = 0; i < 6; ++i) cache.Add(Wrap(MakeKey(300 + i, 140), VariantPayload(i == 0 ? base : EditModule(base, 3100 + i, 8), 60 + i)));
    for (std::uint64_t i = 0; i < 4; ++i) cache.Add(Wrap(MakeKey(400 + i, 91), AsBytes(MakeModule(4000 + i, 300))));
    for (std::uint64_t i = 0; i < 6; ++i) cache.Add(Wrap(MakeKey(500 + i, 150), PlanPayload(500 + i)));
    cache.Add(Wrap(MakeKey(600, 64), {}));
    rich.distinctModules = 6 + 1 + 6 + 4;
    rich.entriesWithModule = 6 + 5 + 6 + 4;
    if (templates) {
        for (std::uint64_t i = 0; i < 400; ++i) cache.Add(Wrap(MakeKey(700 + i, 100), TemplatePayload(700 + i)));
    }
    rich.entries = cache.entries.size();
    Bytes junk(1000, std::byte{0x5a});
    WriteFile(folder / "vk-pipelines-0123456789abcdef.bin", junk);
    WriteFile(folder / "marker", Bytes{std::byte{1}});
    WriteFile(folder / "0123456789ABCDEF0123456789ABCDEF.bin", junk);
    fs::create_directories(folder / "nested");
    WriteFile(folder / "nested" / "0123456789abcdef0123456789abcdef.bin", Wrap(MakeKey(1, 64), {}));
    rich.skipped = 4;
    return rich;
}

void TestRoundTrip() {
    TempDir dir("roundtrip");
    const auto rich = FillRich(dir.Cache(), true);
    BuildOptions options;
    options.threads = 4;
    const auto report = BuildPack(dir.Cache(), dir.Pack("a.pack"), options);
    Require(report.ok, "round trip build succeeds: " + report.error);
    Require(report.entryFiles == rich.entries, "every entry file is selected");
    Require(report.entriesWritten == rich.entries, "every entry is written");
    Require(report.skipped.size() == rich.skipped, "non-entry files and directories are skipped, got " + std::to_string(report.skipped.size()));
    bool sawPipelines = false;
    for (const auto& skipped : report.skipped) sawPipelines = sawPipelines || (skipped.name == "vk-pipelines-0123456789abcdef.bin" && skipped.bytes == 1000);
    Require(sawPipelines, "the pipeline cache file is listed as skipped with its size");
    Require(report.entriesWithModule == rich.entriesWithModule, "entries with a module are counted");
    Require(report.distinctModules == rich.distinctModules, "duplicate modules are deduplicated, got " + std::to_string(report.distinctModules));
    Require(report.deltas >= 4, "near variants become deltas, got " + std::to_string(report.deltas));
    Require(report.keyframes + report.deltas == report.distinctModules, "every distinct module is a keyframe or a delta");
    Require(report.metaDictionary.kept, "the meta dictionary is kept for templated metas");
    Require(report.metasDictionary.blobs > 0, "metas use the dictionary");
    Require(report.droppedChanged == 0 && report.droppedMissingBlob == 0, "nothing is dropped");
    Require(report.packBytes > 0 && report.packBytes < report.entryBytes, "the pack is smaller than the entries");
    Require(!FormatBuildReport(report).empty(), "the build report formats");

    VerifyOptions verifyOptions;
    verifyOptions.threads = 4;
    const auto verify = VerifyPack(dir.Cache(), dir.Pack("a.pack"), verifyOptions);
    Require(verify.ok, "round trip verify succeeds: " + verify.error);
    Require(verify.matched == rich.entries && verify.missing == 0 && verify.mismatched == 0, "every entry matches");
    Require(verify.packEntriesNotInFolder == 0, "every pack entry is in the folder");
    Require(verify.decoded && verify.decodeFailures == 0 && verify.decodeRawBytes > 0, "the decode pass reads every blob");
    Require(!FormatVerifyReport(verify).empty(), "the verify report formats");

    const auto stats = ReadPackStats(dir.Pack("a.pack"));
    Require(stats.ok, "stats read the pack: " + stats.error);
    Require(stats.entries == rich.entries, "stats count the entries");
    Require(stats.entryBytes == report.entryBytes, "stats count the entry bytes");
    Require(stats.keyframeModules.blobs + stats.keyframeModulesDictionary.blobs + stats.deltaModules.blobs == rich.distinctModules, "stats count one module blob per distinct module");
    Require(stats.deltaModules.blobs >= 4, "stats see the deltas");
    Require(stats.dictionaries >= 1, "stats see the dictionary");
    Require(stats.fileBytes == report.packBytes, "stats see the pack size");
    Require(!FormatPackStats(stats).empty(), "the stats report formats");
}

void TestDuplicates() {
    TempDir dir("duplicates");
    Folder cache(dir.Cache(), 77);
    const auto module = MakeModule(9000, 800);
    for (std::uint64_t i = 0; i < 10; ++i) cache.Add(Wrap(MakeKey(i, 100 + i), VariantPayload(module, i)));
    const auto report = BuildPack(dir.Cache(), dir.Pack("d.pack"), BuildOptions{});
    Require(report.ok, "duplicate build succeeds: " + report.error);
    Require(report.distinctModules == 1, "ten copies of a module are one distinct module");
    Require(report.moduleBytes == 10 * module.size() * 4, "module bytes count every copy");
    const auto stats = ReadPackStats(dir.Pack("d.pack"));
    Require(stats.keyframeModules.blobs + stats.keyframeModulesDictionary.blobs + stats.deltaModules.blobs == 1, "the module is stored once");
    Require(stats.metas.blobs + stats.metasDictionary.blobs == 10, "each distinct meta is stored");
    Require(VerifyPack(dir.Cache(), dir.Pack("d.pack"), VerifyOptions{}).ok, "duplicate pack verifies");
}

void TestDeltas() {
    TempDir dir("deltas");
    Folder cache(dir.Cache(), 88);
    const auto base = MakeModule(5000, 1500);
    cache.Add(Wrap(MakeKey(1, 100), VariantPayload(ExtendModule(base, 5001, 10), 1)));
    for (std::uint64_t i = 0; i < 7; ++i) cache.Add(Wrap(MakeKey(10 + i, 100), VariantPayload(EditModule(base, 5100 + i, 6), 10 + i)));
    BuildOptions options;
    options.dictionary = false;
    const auto withDelta = BuildPack(dir.Cache(), dir.Pack("delta.pack"), options);
    Require(withDelta.ok, "delta build succeeds: " + withDelta.error);
    Require(withDelta.keyframes == 1 && withDelta.deltas == 7, "near variants are deltas of one keyframe, got " + std::to_string(withDelta.keyframes) + " keyframes");
    Require(withDelta.deltaModules.stored * 10 < withDelta.deltaModules.raw, "deltas compress far below their raw size");
    options.delta = false;
    const auto noDelta = BuildPack(dir.Cache(), dir.Pack("nodelta.pack"), options);
    Require(noDelta.ok && noDelta.deltas == 0 && noDelta.keyframes == 8, "--no-delta makes every module a keyframe");
    Require(withDelta.packBytes < noDelta.packBytes, "deltas make the pack smaller");
    Require(VerifyPack(dir.Cache(), dir.Pack("delta.pack"), VerifyOptions{}).ok, "delta pack verifies");
    Require(VerifyPack(dir.Cache(), dir.Pack("nodelta.pack"), VerifyOptions{}).ok, "no-delta pack verifies");
    options.delta = true;
    options.minimumSimilarity = 1.0;
    const auto strict = BuildPack(dir.Cache(), dir.Pack("strict.pack"), options);
    Require(strict.ok && strict.deltas < withDelta.deltas, "a stricter similarity threshold finds fewer deltas");
}

void TestNoModules() {
    TempDir dir("nomodules");
    Folder cache(dir.Cache(), 99);
    for (std::uint64_t i = 0; i < 12; ++i) cache.Add(Wrap(MakeKey(i, 120), PlanPayload(i)));
    cache.Add(Wrap(MakeKey(50, 64), {}));
    const auto report = BuildPack(dir.Cache(), dir.Pack("n.pack"), BuildOptions{});
    Require(report.ok, "module-less build succeeds: " + report.error);
    Require(report.entriesWithModule == 0 && report.distinctModules == 0, "plan entries have no module");
    Require(report.entriesWritten == 13, "every module-less entry is written");
    const auto verify = VerifyPack(dir.Cache(), dir.Pack("n.pack"), VerifyOptions{});
    Require(verify.ok && verify.matched == 13, "module-less pack verifies");
}

void TestEmptyFolder() {
    TempDir dir("empty");
    WriteFile(dir.Cache() / "marker", Bytes{std::byte{1}});
    const auto report = BuildPack(dir.Cache(), dir.Pack("e.pack"), BuildOptions{});
    Require(report.ok && report.entriesWritten == 0 && report.skipped.size() == 1, "an empty folder builds an empty pack");
    Require(VerifyPack(dir.Cache(), dir.Pack("e.pack"), VerifyOptions{}).ok, "an empty pack verifies");
    Require(!BuildPack(dir.path / "absent", dir.Pack("x.pack"), BuildOptions{}).ok, "a missing folder fails the build");
}

void TestLimit() {
    TempDir dir("limit");
    Folder cache(dir.Cache(), 1111);
    for (std::uint64_t i = 0; i < 30; ++i) cache.Add(Wrap(MakeKey(i, 100), VariantPayload(MakeModule(6000 + i, 200), i)));
    auto sorted = cache.entries;
    std::sort(sorted.begin(), sorted.end());
    BuildOptions options;
    options.limit = 10;
    const auto report = BuildPack(dir.Cache(), dir.Pack("l.pack"), options);
    Require(report.ok && report.entryFiles == 10 && report.entriesWritten == 10 && report.folderEntryFiles == 30, "--limit keeps the first entries");
    PackReader reader(dir.Pack("l.pack"));
    Require(reader.Valid() && reader.Entries().size() == 10, "the limited pack has ten entries");
    for (std::size_t i = 0; i < sorted.size(); ++i) {
        const auto name = EntryNameHash(sorted[i]);
        Require(name && ((reader.Find(*name) != nullptr) == (i < 10)), "the limited pack holds exactly the first ten names, index " + std::to_string(i));
    }
    VerifyOptions verifyOptions;
    verifyOptions.limit = 10;
    const auto limited = VerifyPack(dir.Cache(), dir.Pack("l.pack"), verifyOptions);
    Require(limited.ok && limited.matched == 10, "verify --limit checks the same entries");
    const auto full = VerifyPack(dir.Cache(), dir.Pack("l.pack"), VerifyOptions{});
    Require(!full.ok && full.missing == 20 && full.matched == 10, "a full verify of a limited pack reports the rest missing");
}

void TestDeterminism() {
    TempDir dir("determinism");
    FillRich(dir.Cache(), true);
    BuildOptions one;
    one.threads = 1;
    BuildOptions eight;
    eight.threads = 8;
    BuildOptions tight;
    tight.threads = 8;
    tight.memoryMiB = 1;
    const auto first = BuildPack(dir.Cache(), dir.Pack("one.pack"), one);
    const auto second = BuildPack(dir.Cache(), dir.Pack("eight.pack"), eight);
    const auto third = BuildPack(dir.Cache(), dir.Pack("tight.pack"), tight);
    Require(first.ok && second.ok && third.ok, "determinism builds succeed");
    const auto a = ReadFile(dir.Pack("one.pack"));
    const auto b = ReadFile(dir.Pack("eight.pack"));
    const auto c = ReadFile(dir.Pack("tight.pack"));
    Require(!a.empty() && a == b, "one and eight threads give identical packs");
    Require(a == c, "a tight memory budget gives an identical pack");
}

void TestCorruption() {
    TempDir dir("corruption");
    FillRich(dir.Cache(), false);
    BuildOptions options;
    options.dictionary = false;
    const auto report = BuildPack(dir.Cache(), dir.Pack("good.pack"), options);
    Require(report.ok, "corruption baseline builds");
    auto bytes = ReadFile(dir.Pack("good.pack"));
    std::uint64_t blobTable = 0;
    std::memcpy(&blobTable, bytes.data() + 24, sizeof(blobTable));
    Require(blobTable > 128 && blobTable < bytes.size(), "the blob table offset is in the file");
    for (std::uint64_t offset = 128 + 13; offset < blobTable; offset += 997) bytes[offset] ^= std::byte{0x5a};
    WriteFile(dir.Pack("bad.pack"), bytes);
    const auto verify = VerifyPack(dir.Cache(), dir.Pack("bad.pack"), VerifyOptions{});
    Require(!verify.ok, "a corrupted pack fails verification");
    Require(verify.mismatched > 0 || verify.decodeFailures > 0, "corruption shows as mismatches or decode failures");
    auto table = ReadFile(dir.Pack("good.pack"));
    table[blobTable + 3] ^= std::byte{1};
    WriteFile(dir.Pack("table.pack"), table);
    Require(!VerifyPack(dir.Cache(), dir.Pack("table.pack"), VerifyOptions{}).ok, "a corrupted table fails verification");
    Require(!ReadPackStats(dir.Pack("table.pack")).ok, "stats reject a corrupted table");
}

void TestChangedDuringBuild() {
    TempDir dir("changed");
    Folder cache(dir.Cache(), 2222);
    std::vector<std::string> stable;
    for (std::uint64_t i = 0; i < 5; ++i) stable.push_back(cache.Add(Wrap(MakeKey(i, 100), VariantPayload(MakeModule(7000 + i, 300), i))));
    const auto unique = cache.Add(Wrap(MakeKey(20, 100), VariantPayload(MakeModule(7100, 300), 20)));
    const auto shared = MakeModule(7200, 400);
    std::vector<std::string> sharers;
    for (std::uint64_t i = 0; i < 3; ++i) sharers.push_back(cache.Add(Wrap(MakeKey(30 + i, 100), VariantPayload(shared, 30 + i))));
    std::sort(sharers.begin(), sharers.end());
    const auto base = MakeModule(7300, 900);
    const auto keyframe = cache.Add(Wrap(MakeKey(40, 100), VariantPayload(ExtendModule(base, 7301, 10), 40)));
    std::vector<std::string> variants;
    for (std::uint64_t i = 0; i < 4; ++i) variants.push_back(cache.Add(Wrap(MakeKey(50 + i, 100), VariantPayload(EditModule(base, 7400 + i, 5), 50 + i))));
    const auto removed = cache.Add(Wrap(MakeKey(60, 100), PlanPayload(60)));
    const auto plan = cache.Add(Wrap(MakeKey(61, 100), PlanPayload(61)));
    const auto folder = dir.Cache();
    BuildOptions options;
    options.threads = 3;
    options.afterPlan = [&] {
        WriteFile(folder / unique, Wrap(MakeKey(20, 100), VariantPayload(MakeModule(7999, 300), 20)));
        WriteFile(folder / sharers[0], Wrap(MakeKey(99, 100), VariantPayload(shared, 99)));
        WriteFile(folder / keyframe, Wrap(MakeKey(40, 100), VariantPayload(MakeModule(7998, 300), 40)));
        std::error_code ignored;
        fs::remove(folder / removed, ignored);
    };
    const auto report = BuildPack(folder, dir.Pack("c.pack"), options);
    Require(report.ok, "a build with changing files succeeds: " + report.error);
    Require(report.deltas == 4, "the variants were planned as deltas, got " + std::to_string(report.deltas));
    Require(report.droppedChanged == 4, "four changed or removed entries are dropped, got " + std::to_string(report.droppedChanged));
    Require(report.droppedMissingBlob == 0, "no entry loses a blob");
    Require(report.deltasWithoutBase == 4, "deltas whose keyframe changed are stored without a base, got " + std::to_string(report.deltasWithoutBase));
    PackReader reader(dir.Pack("c.pack"));
    Require(reader.Valid(), "the changed-file pack opens");
    const auto present = [&](const std::string& name) { return reader.Find(*EntryNameHash(name)) != nullptr; };
    Require(!present(unique) && !present(sharers[0]) && !present(keyframe) && !present(removed), "changed entries are not in the pack");
    Require(present(sharers[1]) && present(sharers[2]), "entries sharing a module with a changed entry stay");
    for (const auto& name : variants) Require(present(name), "a delta whose keyframe changed stays");
    for (const auto& name : stable) Require(present(name), "an unchanged entry stays");
    Require(present(plan), "an unchanged plan entry stays");
    const auto verify = VerifyPack(folder, dir.Pack("c.pack"), VerifyOptions{});
    Require(!verify.ok && verify.missing == 3 && verify.mismatched == 0, "verify reports the changed entries missing and nothing mismatched, got " + std::to_string(verify.missing) + " missing");
    Require(verify.matched == cache.entries.size() - 4, "every unchanged entry verifies");
}

void TestVerifyMissing() {
    TempDir dir("missing");
    Folder cache(dir.Cache(), 3333);
    std::vector<std::string> names;
    for (std::uint64_t i = 0; i < 8; ++i) names.push_back(cache.Add(Wrap(MakeKey(i, 100), VariantPayload(MakeModule(8000 + i, 200), i))));
    const auto report = BuildPack(dir.Cache(), dir.Pack("m.pack"), BuildOptions{});
    Require(report.ok, "missing-test build succeeds");
    cache.Add(Wrap(MakeKey(100, 100), PlanPayload(100)));
    fs::remove(dir.Cache() / names[3]);
    const auto verify = VerifyPack(dir.Cache(), dir.Pack("m.pack"), VerifyOptions{});
    Require(!verify.ok, "verify fails when an entry is missing");
    Require(verify.missing == 1 && verify.matched == 7 && verify.packEntriesNotInFolder == 1, "verify reports one missing entry and one pack entry not in the folder");
    Require(!VerifyPack(dir.Cache(), dir.Pack("absent.pack"), VerifyOptions{}).ok, "verify fails without a pack");
}


void TestVanishingFiles() {
    TempDir dir("vanishing");
    Folder cache(dir.Cache(), 4444);
    std::vector<std::string> names;
    for (std::uint64_t i = 0; i < 6; ++i) names.push_back(cache.Add(Wrap(MakeKey(i, 100), VariantPayload(MakeModule(8500 + i, 200), i))));
    const auto folder = dir.Cache();
    BuildOptions options;
    options.afterList = [&] { fs::remove(folder / names[2]); };
    const auto report = BuildPack(folder, dir.Pack("v.pack"), options);
    Require(report.ok, "a build survives a file vanishing after the listing: " + report.error);
    Require(report.unreadableAtScan == 1 && report.entriesWritten == 5, "the vanished file is counted as unreadable at scan");
    VerifyOptions verifyOptions;
    verifyOptions.afterList = [&] { fs::remove(folder / names[4]); };
    const auto verify = VerifyPack(folder, dir.Pack("v.pack"), verifyOptions);
    Require(!verify.ok && verify.unreadable == 1 && verify.matched == 4 && verify.missing == 0, "verify counts a file vanishing after the listing as unreadable");
}

struct Parts {
    struct Owned {
        Bytes meta;
        Bytes module;
    };
    std::deque<Owned> owned;
    std::vector<EntryParts> entries;

    void Add(const Hash128& name, const Bytes& file) {
        const auto split = SplitEntry(file);
        const auto begin = file.begin() + static_cast<std::ptrdiff_t>(split.moduleOffset);
        const auto end = begin + static_cast<std::ptrdiff_t>(split.moduleBytes);
        auto& entry = owned.emplace_back();
        entry.meta.assign(file.begin(), begin);
        entry.meta.insert(entry.meta.end(), end, file.end());
        entry.module.assign(begin, end);
        entries.push_back({name, entry.meta, entry.module, split.moduleOffset});
    }

    explicit Parts(const fs::path& folder) {
        for (const auto& item : fs::directory_iterator(folder)) {
            const auto name = EntryNameHash(item.path().filename().string());
            if (name) Add(*name, ReadFile(item.path()));
        }
        std::sort(entries.begin(), entries.end(), [](const EntryParts& left, const EntryParts& right) { return left.meta.size() != right.meta.size() ? left.meta.size() < right.meta.size() : right.name < left.name; });
    }
};

void TestParts() {
    TempDir dir("parts");
    const auto rich = FillRich(dir.Cache(), true);
    const Parts parts(dir.Cache());
    Require(parts.entries.size() == rich.entries, "every entry file becomes parts");
    BuildOptions options;
    options.threads = 1;
    const auto one = BuildPackFromParts(parts.entries, dir.Pack("one.pack"), options);
    options.threads = 8;
    const auto eight = BuildPackFromParts(parts.entries, dir.Pack("eight.pack"), options);
    const auto folder = BuildPack(dir.Cache(), dir.Pack("folder.pack"), options);
    Require(one.ok && eight.ok && folder.ok && one.entriesWritten == rich.entries, "building from parts succeeds: " + one.error + eight.error);
    Require(one.entriesWithModule == rich.entriesWithModule && one.distinctModules == rich.distinctModules, "modules shared by several names are deduplicated");
    const auto bytes = ReadFile(dir.Pack("one.pack"));
    Require(!bytes.empty() && bytes == ReadFile(dir.Pack("eight.pack")), "parts give the same pack on one and eight threads");
    Require(bytes == ReadFile(dir.Pack("folder.pack")), "parts in any order give the same pack as the folder of files");
    const auto verify = VerifyPackAgainstParts(parts.entries, dir.Pack("one.pack"), VerifyOptions{});
    Require(verify.ok && verify.matched == rich.entries && verify.bytesChecked == one.entryBytes, "every entry equals its parts: " + verify.error);
    Require(VerifyPack(dir.Cache(), dir.Pack("one.pack"), VerifyOptions{}).ok, "the pack rebuilds the original files");

    auto altered = parts.entries;
    altered.front().meta = altered.front().meta.first(altered.front().meta.size() - 1);
    altered.back().name = {1, 2};
    const auto mismatch = VerifyPackAgainstParts(altered, dir.Pack("one.pack"), VerifyOptions{});
    Require(!mismatch.ok && mismatch.mismatched == 1 && mismatch.missing == 1 && mismatch.packEntriesNotInFolder == 1, "altered, missing and unexpected entries are found");
    altered.back().name = altered.front().name;
    Require(!BuildPackFromParts(altered, dir.Pack("twice.pack"), options).ok && !fs::exists(dir.Pack("twice.pack")), "a name listed twice fails the build");
}

void TestCompact() {
    TempDir dir("compact");
    const auto rich = FillRich(dir.Cache(), false);
    Parts parts(dir.Cache());
    const auto pack = [&](int number) { return dir.path / ("entries-000000000000000" + std::to_string(number) + ".pack"); };
    int removals = 0;
    Journal journal;
    journal.bytes = 12345;
    journal.remove = [&](std::string&) { return ++removals > 0; };
    PublishOptions options;
    options.build.threads = 4;
    options.build.level = CompactLevel;
    const auto compact = [&](std::size_t entries, int number, bool keep) {
        journal.entries = std::span<const EntryParts>(parts.entries).first(entries);
        journal.packPath = pack(number);
        options.build.existingPacks = ListPacks(dir.path);
        return CompactJournal(journal, keep, options);
    };

    options.afterBuild = [](const fs::path& path) {
        auto bytes = ReadFile(path);
        bytes[bytes.size() / 3] ^= std::byte{0x5a};
        bytes[bytes.size() / 2] ^= std::byte{0x5a};
        WriteFile(path, bytes);
    };
    const auto failed = compact(rich.entries, 1, false);
    Require(!failed.ok && !failed.journalRemoved && removals == 0, "a verification failure keeps the journal");
    Require(failed.pack.build.packWritten && !failed.pack.packKept && !fs::exists(pack(1)), "a verification failure removes the new pack");
    options.afterBuild = nullptr;

    const auto half = rich.entries / 2;
    const auto kept = compact(half, 1, true);
    Require(kept.ok && kept.pack.packKept && !kept.journalRemoved && removals == 0, "a kept journal is not removed: " + kept.error);
    Require(!compact(half, 1, false).ok && fs::exists(pack(1)) && removals == 0, "an existing pack is never overwritten or removed");

    const auto changed = parts.entries[0].name;
    parts.entries.erase(parts.entries.begin());
    parts.Add(changed, Wrap(MakeKey(9000, 80), PlanPayload(9000)));
    const auto rest = compact(rich.entries, 2, false);
    Require(rest.ok && rest.journalRemoved && removals == 1, "the journal is removed after the pack is verified: " + rest.error);
    Require(rest.pack.build.alreadyPacked.size() == half - 1, "unchanged entries of an older pack are skipped, got " + std::to_string(rest.pack.build.alreadyPacked.size()));
    Require(rest.pack.verify.matched == rich.entries - half + 1, "new and changed entries are written and verified");
    Require(FormatCompactReport(rest).find("12,345 B") != std::string::npos, "the report gives the journal bytes freed");

    const auto first = ListPacks(dir.path);
    parts.entries.pop_back();
    const auto again = compact(parts.entries.size(), 3, false);
    Require(again.ok && again.journalRemoved && !again.pack.build.packWritten && !fs::exists(pack(3)), "a journal that is already packed is removed without a new pack");
    Require(first.size() == 2 && ListPacks(dir.path) == first, "older packs are left alone");
}

void TestImport() {
    TempDir dir("import");
    const auto rich = FillRich(dir.Cache(), false);
    PublishOptions options;
    const auto target = dir.path / "entries-0000000000000001.pack";
    const auto report = ImportFolder(dir.Cache(), target, options);
    Require(report.ok && report.packKept && report.verify.matched == rich.entries, "a folder of entry files is imported and verified: " + report.error);
    Require(Parts(dir.Cache()).entries.size() == rich.entries, "importing leaves the source files alone");
    Require(FormatImportReport(dir.Cache(), report).find("can be deleted") != std::string::npos, "the import report says what can be deleted");
    options.build.existingPacks = ListPacks(dir.path);
    const auto again = ImportFolder(dir.Cache(), dir.path / "entries-0000000000000002.pack", options);
    Require(again.ok && !again.build.packWritten && again.build.alreadyPacked.size() == rich.entries, "importing twice writes nothing new");
}

void TestTransform() {
    TempDir dir("transform");
    Folder cache(dir.Cache(), 5555);
    for (std::uint64_t group = 0; group < 3; ++group) {
        for (std::uint32_t i = 0; i < 4; ++i) cache.Add(Wrap(MakeKey(group * 10 + i, 100), VariantPayload(ValidModule(9100 + group, i * 3, 3000), i)));
    }
    for (std::uint64_t i = 0; i < 4; ++i) cache.Add(Wrap(MakeKey(100 + i, 100), VariantPayload(MakeModule(9200 + i, 300), i)));
    const auto large = ValidModule(9300, 0, 100000);
    constexpr std::size_t firstConstant = 33;
    for (std::uint32_t i = 0; i < 20; ++i) {
        auto variant = large;
        variant[firstConstant] = 1000 + i;
        cache.Add(Wrap(MakeKey(200 + i, 100), VariantPayload(variant, i)));
    }
    Bytes encoded;
    const bool transforms = EncodeSpirv(AsBytes(large), encoded);
    BuildOptions options;
    options.level = 1;
    options.threads = 1;
    const auto one = BuildPack(dir.Cache(), dir.Pack("one.pack"), options);
    options.threads = 8;
    const auto eight = BuildPack(dir.Cache(), dir.Pack("eight.pack"), options);
    options.transform = false;
    const auto plain = BuildPack(dir.Cache(), dir.Pack("plain.pack"), options);
    Require(one.ok && eight.ok && plain.ok, "transform builds succeed: " + one.error + eight.error + plain.error);
    Require(ReadFile(dir.Pack("one.pack")) == ReadFile(dir.Pack("eight.pack")), "one and eight threads give the same transformed pack");
    Require(one.units > one.keyframes && one.deltas >= 19, "a keyframe is shared by the deltas of several units");
    Require(one.transformedModules.blobs + one.untransformedModules.blobs == one.distinctModules, "every module is counted as transformed or not");
    Require((one.transformedModules.blobs >= 32) == transforms, "representable modules are transformed, got " + std::to_string(one.transformedModules.blobs));
    Require(one.transformMismatched == 0 && (one.encodedModuleBytes != 0) == transforms, "every encoded module decodes back");
    Require(plain.transformedModules.blobs == 0 && plain.transformRefused == 0, "--no-transform leaves every module as it is");
    for (const auto* name : {"one.pack", "plain.pack"}) {
        const auto verify = VerifyPack(dir.Cache(), dir.Pack(name), VerifyOptions{});
        Require(verify.ok && verify.matched == cache.entries.size(), std::string(name) + " verifies: " + verify.error);
    }
    const auto stats = ReadPackStats(dir.Pack("one.pack"));
    Require(stats.ok && stats.version == 2 && stats.transformedModules.blobs == one.transformedModules.blobs && stats.encodedModuleBytes == one.encodedModuleBytes, "stats see the transformed modules");
}

void TestRepack() {
    TempDir dir("repack");
    FillRich(dir.Cache(), false);
    Folder cache(dir.Cache(), 6666);
    for (std::uint32_t i = 0; i < 8; ++i) cache.Add(Wrap(MakeKey(800 + i, 100), VariantPayload(ValidModule(9400 + i / 4, i * 3, 2000), i)));
    const auto store = dir.path / "store";
    fs::create_directories(store);
    const auto pack = [&](int number) { return store / ("entries-000000000000000" + std::to_string(number) + ".pack"); };
    Parts parts(dir.Cache());
    std::map<Hash128, EntryParts> expected;
    const auto add = [&](std::span<const EntryParts> entries) {
        for (const auto& entry : entries) expected[entry.name] = entry;
    };
    const auto third = parts.entries.size() / 3;
    const std::vector<EntryParts> older(parts.entries.begin(), parts.entries.begin() + static_cast<std::ptrdiff_t>(2 * third));
    const std::vector<Hash128> replaced{parts.entries[third].name, parts.entries[third + 1].name, parts.entries[0].name};
    std::vector<EntryParts> newer(parts.entries.begin() + static_cast<std::ptrdiff_t>(third + 2), parts.entries.end());
    Parts changes(dir.path);
    for (std::uint64_t i = 0; i < 5; ++i) changes.Add(i < 3 ? replaced[i] : i == 3 ? replaced[0] : Hash128{7, 7}, Wrap(MakeKey(900 + i, 80), i % 2 ? PlanPayload(900 + i) : VariantPayload(ValidModule(9500, static_cast<std::uint32_t>(i), 500), i)));
    newer.insert(newer.end(), changes.entries.begin(), changes.entries.begin() + 2);
    const auto journaled = std::span<const EntryParts>(changes.entries).subspan(2);
    BuildOptions build;
    build.transform = false;
    build.level = 1;
    Require(BuildPackFromParts(older, pack(1), build).ok && BuildPackFromParts(newer, pack(2), build).ok, "the old packs build");
    std::string error;
    {
        const auto journal = EntryStore::Open(store, {}, error);
        Require(journal != nullptr, "the journal opens: " + error);
        StoredEntry stored;
        for (const auto& entry : journaled) Require(journal->Append(entry, stored), "a journal entry is appended");
    }
    add(older);
    add(newer);
    add(journaled);

    const auto files = [&] {
        std::vector<fs::path> names;
        for (const auto& item : fs::directory_iterator(store)) {
            if (item.path().extension() == ".pack" || item.path().extension() == ".data" || item.path().extension() == ".index") names.push_back(item.path());
        }
        std::sort(names.begin(), names.end());
        return names;
    };
    const auto before = files();
    const auto repack = [&](const std::function<void(const fs::path&)>& afterBuild) {
        const auto snapshot = JournalSnapshot::OpenExclusive(store, error);
        Require(snapshot != nullptr, "the folder opens exclusively: " + error);
        Journal journal;
        journal.entries = snapshot->Entries();
        journal.bytes = snapshot->Bytes();
        journal.packPath = snapshot->NextPackPath();
        journal.remove = [&](std::string& removeError) {
            Require(!fs::exists(pack(1)) && !fs::exists(pack(2)) && fs::exists(pack(3)), "the old packs are removed before the journal");
            return snapshot->RemoveJournal(removeError);
        };
        PublishOptions options;
        options.build.threads = 4;
        options.build.level = CompactLevel;
        options.afterBuild = afterBuild;
        return RepackFolder(ListPacks(store), journal, false, options);
    };
    const auto damage = [](const fs::path& path) {
        auto bytes = ReadFile(path);
        for (std::size_t at = bytes.size() / 8; at < bytes.size() / 2; at += 5000) bytes[at] ^= std::byte{0x5a};
        WriteFile(path, bytes);
    };
    const auto failed = repack(damage);
    Require(!failed.ok && failed.pack.build.packWritten && failed.packsRemoved == 0 && !failed.journalRemoved && files() == before, "a failed verification removes only the new pack");
    const auto intact = ReadFile(pack(1));
    damage(pack(1));
    const auto unreadable = repack(nullptr);
    Require(!unreadable.ok && unreadable.packsRemoved == 0 && files() == before, "a damaged old pack keeps every old file");
    WriteFile(pack(1), intact);

    const auto done = repack(nullptr);
    Require(done.ok && done.packsRemoved == 2 && done.journalRemoved, "the folder is repacked: " + done.error);
    Require(done.pack.verify.matched == expected.size() && done.pack.build.entriesWritten == expected.size(), "every entry is written and verified once");
    Require(done.supersededEntries == older.size() + newer.size() + journaled.size() - expected.size(), "older entries of the same name are counted");
    Require(files() == std::vector<fs::path>{pack(3)}, "only the new pack is left");
    Require(FormatRepackReport(done).find("old packs removed") != std::string::npos, "the repack report formats");
    const auto result = EntryStore::Open(store, {}, error);
    Require(result != nullptr && result->Stats().packs == 1 && result->Stats().journalEntries == 0, "the repacked folder opens");
    for (int pass = 0; result && pass < 2; ++pass) {
        for (const auto& [name, entry] : expected) {
            StoredEntry found;
            const bool present = result->Find(name, found) && std::ranges::equal(found.meta, entry.meta) && found.moduleOffset == entry.moduleOffset;
            Require(present && (found.module != nullptr) == !entry.module.empty(), "the newest entry of each name is found");
            if (present && found.module) Require(std::ranges::equal(found.module->Load().bytes, entry.module), "the newest module of each name is found");
        }
    }
}

}

int main() {
    TestRoundTrip();
    TestDuplicates();
    TestDeltas();
    TestNoModules();
    TestEmptyFolder();
    TestLimit();
    TestDeterminism();
    TestCorruption();
    TestChangedDuringBuild();
    TestVerifyMissing();
    TestVanishingFiles();
    TestParts();
    TestCompact();
    TestImport();
    TestTransform();
    TestRepack();
    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("all pack build tests passed\n");
    return 0;
}
