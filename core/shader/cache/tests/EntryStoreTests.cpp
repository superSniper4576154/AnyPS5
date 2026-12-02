#include "EntryStore.hpp"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace ShaderCachePack;

namespace {

int failures = 0;

void Check(bool condition, const char* what, int line) {
    if (condition) return;
    ++failures;
    std::printf("FAILED line %d: %s\n", line, what);
    std::fflush(stdout);
}

#define CHECK(condition) Check(static_cast<bool>(condition), #condition, __LINE__)

using Bytes = std::vector<std::byte>;

constexpr std::uint64_t IndexHeaderBytes = 128;
constexpr std::uint64_t IndexRecordBytes = 128;
constexpr std::uint64_t HeaderBootAt = 40;
constexpr std::uint64_t HeaderSealedAt = 64;
constexpr std::uint64_t RecordMetaAt = 16;
constexpr std::uint64_t RecordModuleAt = 32;
constexpr std::uint64_t RecordCommitAt = 120;

Bytes Pattern(std::size_t size, std::uint64_t seed) {
    std::mt19937_64 random(seed);
    Bytes out(size);
    for (std::size_t at = 0; at < size; at += 8) {
        const auto value = random() & 0x0f0f0f0f0f0f0f0full;
        std::memcpy(out.data() + at, &value, std::min<std::size_t>(8, size - at));
    }
    return out;
}

Hash128 Name(std::uint64_t value) {
    return {value * 0x9e3779b97f4a7c15ull, value};
}

struct TempDir {
    std::filesystem::path path;
    TempDir() {
        std::random_device device;
        path = std::filesystem::temp_directory_path() / ("shader_cache_entry_store_tests_" + std::to_string(device()) + std::to_string(device()));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
};

std::unique_ptr<EntryStore> Open(const std::filesystem::path& path, std::uint64_t segmentBytes = 1ull << 20u) {
    std::string error;
    auto store = EntryStore::Open(path, {segmentBytes}, error);
    if (!store) throw std::runtime_error("cannot open the store: " + error);
    return store;
}

std::unique_ptr<JournalSnapshot> Snapshot(const std::filesystem::path& path) {
    std::string error;
    auto snapshot = JournalSnapshot::OpenExclusive(path, error);
    if (!snapshot) throw std::runtime_error("cannot open the snapshot: " + error);
    return snapshot;
}

bool Put(EntryStore& store, std::uint64_t name, const Bytes& meta, const Bytes& module, std::uint64_t moduleOffset = 0) {
    StoredEntry entry;
    return store.Append({Name(name), meta, module, moduleOffset}, entry) && std::ranges::equal(entry.meta, meta) && entry.moduleOffset == moduleOffset;
}

bool Same(const StoredEntry& entry, const Bytes& meta, const Bytes& module, std::uint64_t moduleOffset = 0) {
    if (!std::ranges::equal(entry.meta, meta) || entry.moduleOffset != moduleOffset) return false;
    if (module.empty()) return entry.module == nullptr;
    if (!entry.module || entry.module->Bytes() != module.size()) return false;
    const auto view = entry.module->Load();
    return view.owner && std::ranges::equal(view.bytes, module);
}

bool Has(const EntryStore& store, std::uint64_t name, const Bytes& meta, const Bytes& module, std::uint64_t moduleOffset = 0) {
    StoredEntry entry;
    return store.Find(Name(name), entry) && Same(entry, meta, module, moduleOffset);
}

std::vector<std::filesystem::path> Files(const std::filesystem::path& directory, const char* extension) {
    std::vector<std::filesystem::path> files;
    for (const auto& item : std::filesystem::directory_iterator(directory))
        if (item.path().extension() == extension) files.push_back(item.path());
    std::sort(files.begin(), files.end());
    return files;
}

std::uint64_t Peek(const std::filesystem::path& path, std::uint64_t at) {
    std::ifstream file(path, std::ios::binary);
    std::uint64_t value = 0;
    file.seekg(static_cast<std::streamoff>(at)).read(reinterpret_cast<char*>(&value), sizeof(value));
    CHECK(file.good());
    return value;
}

void Poke(const std::filesystem::path& path, std::uint64_t at, std::uint64_t value) {
    std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
    file.seekp(static_cast<std::streamoff>(at)).write(reinterpret_cast<const char*>(&value), sizeof(value));
    CHECK(file.good());
}

std::uint64_t RecordField(std::uint64_t record, std::uint64_t field) {
    return IndexHeaderBytes + record * IndexRecordBytes + field;
}

void WritePack(const std::filesystem::path& path, std::span<const EntryParts> entries) {
    Compressor compressor({3, false}, {});
    PackWriter writer(path);
    for (const auto& entry : entries) {
        EntryRecord record;
        record.name = entry.name;
        record.moduleOffset = entry.moduleOffset;
        BlobRequest meta;
        meta.kind = BlobKind::Meta;
        meta.bytes = entry.meta;
        record.metaBlob = writer.Append(compressor.Compress(meta));
        if (!entry.module.empty()) {
            BlobRequest module;
            module.kind = BlobKind::Module;
            module.bytes = entry.module;
            record.moduleBlob = writer.Append(compressor.Compress(module));
        }
        writer.AddEntry(record);
    }
    CHECK(writer.Finish().has_value());
}

void TestRoundTrip() {
    const TempDir directory;
    const auto meta = Pattern(1003, 1), other = Pattern(77, 2), module = Pattern(300001, 3), large = Pattern(3 << 20, 4);
    StoredEntry kept;
    ModuleView keptModule;
    {
        auto store = Open(directory.path);
        StoredEntry entry;
        CHECK(!store->Find(Name(1), entry));
        CHECK(store->Append({Name(1), meta, module, 40}, entry));
        CHECK(Same(entry, meta, module, 40) && entry.module->Mapped());
        CHECK(reinterpret_cast<std::uintptr_t>(entry.module->Load().bytes.data()) % 64 == 0);
        CHECK(reinterpret_cast<std::uintptr_t>(entry.meta.data()) % 8 == 0);
        CHECK(Put(*store, 2, other, {}, 9));
        CHECK(Put(*store, 3, meta, large));
        CHECK(Put(*store, 4, {}, module));
        CHECK(Put(*store, 5, meta, other));
        const auto before = store->Stats();
        CHECK(Put(*store, 1, meta, module, 40));
        CHECK(store->Stats().journalBytes == before.journalBytes);
        CHECK(Put(*store, 5, other, module));
        CHECK(Has(*store, 5, other, module));
        CHECK(store->Stats().journalEntries == 5 && store->Stats().journalSegments == 2);
        CHECK(store->Find(Name(1), kept));
        keptModule = kept.module->Load();
    }
    CHECK(Same(kept, meta, module, 40));
    CHECK(std::ranges::equal(keptModule.bytes, module));
    kept = {};
    CHECK(std::ranges::equal(keptModule.bytes, module));
    keptModule = {};
    for (int pass = 0; pass < 3; ++pass) {
        auto store = Open(directory.path);
        CHECK(Has(*store, 1, meta, module, 40));
        CHECK(Has(*store, 2, other, {}, 9));
        CHECK(Has(*store, 3, meta, large));
        CHECK(Has(*store, 4, {}, module));
        CHECK(Has(*store, 5, pass < 2 ? other : meta, pass < 2 ? module : Bytes{}));
        CHECK(store->Stats().journalEntries == (pass < 2 ? 5u : 6u) && store->Stats().rejectedFiles == 0);
        if (pass == 1) {
            CHECK(Put(*store, 5, meta, {}));
            store->Seal();
            CHECK(Put(*store, 6, meta, {}));
            CHECK(Has(*store, 5, meta, {}));
        }
    }
}

void TestThreads() {
    const TempDir directory;
    constexpr std::uint64_t threads = 8, perThread = 60;
    const auto metaOf = [](std::uint64_t name) { return Pattern(200 + name % 900, name); };
    const auto moduleOf = [](std::uint64_t name) { return name % 7 == 0 ? Bytes{} : Pattern(5000 + name * 97 % 40000, name + 1000000); };
    {
        auto store = Open(directory.path);
        std::atomic<std::uint64_t> wrong{0}, running{threads};
        std::vector<std::thread> workers;
        for (std::uint64_t thread = 0; thread < threads; ++thread)
            workers.emplace_back([&, thread] {
                for (std::uint64_t at = 0; at < perThread; ++at) {
                    const auto name = thread * perThread + at;
                    if (!Put(*store, name, metaOf(name), moduleOf(name), name)) ++wrong;
                    const auto probe = (name * 31 + 7) % (threads * perThread);
                    StoredEntry entry;
                    if (store->Find(Name(probe), entry) && !Same(entry, metaOf(probe), moduleOf(probe), probe)) ++wrong;
                }
                --running;
            });
        while (running.load() != 0) store->FlushFilledSegments();
        for (auto& worker : workers) worker.join();
        store->FlushFilledSegments();
        CHECK(wrong.load() == 0);
        CHECK(store->Stats().journalEntries == threads * perThread);
        CHECK(store->Stats().journalSegments > 2);
    }
    const auto indexes = Files(directory.path, ".index");
    CHECK(std::count_if(indexes.begin(), indexes.end(), [](const auto& index) { return Peek(index, HeaderSealedAt) == 0; }) == 1);
    const auto store = Open(directory.path);
    std::uint64_t wrong = 0;
    for (std::uint64_t name = 0; name < threads * perThread; ++name) wrong += !Has(*store, name, metaOf(name), moduleOf(name), name);
    CHECK(wrong == 0);
}

void TestDamage() {
    const TempDir directory;
    const auto meta = Pattern(500, 1), module = Pattern(70000, 2);
    constexpr std::uint64_t segmentBytes = 8ull << 20u;
    {
        auto store = Open(directory.path, segmentBytes);
        for (std::uint64_t name = 0; name < 4; ++name) CHECK(Put(*store, name, meta, module, name));
        CHECK(Has(*Open(directory.path), 3, meta, module, 3));
        CHECK(std::filesystem::file_size(Files(directory.path, ".data").at(0)) == segmentBytes);
        CHECK(Put(*store, 4, meta, module, 4));
    }
    const auto index = Files(directory.path, ".index").at(0), data = Files(directory.path, ".data").at(0);
    Poke(index, RecordField(0, RecordCommitAt), 0);
    Poke(data, Peek(index, RecordField(1, RecordModuleAt)) + 4096, 0x1234567812345678ull);
    Poke(data, Peek(index, RecordField(2, RecordMetaAt)) + 8, 0x1234567812345678ull);
    StoredEntry entry;
    {
        const auto store = Open(directory.path);
        CHECK(!store->Find(Name(0), entry));
        CHECK(store->Find(Name(1), entry));
        CHECK(!store->Find(Name(2), entry));
        CHECK(Has(*store, 3, meta, module, 3) && Has(*store, 4, meta, module, 4));
        CHECK(std::filesystem::file_size(data) < segmentBytes / 8);
    }
    entry = {};
    Poke(index, HeaderBootAt, Peek(index, HeaderBootAt) ^ (1ull << 50u));
    {
        const auto store = Open(directory.path);
        CHECK(!store->Find(Name(1), entry));
        CHECK(Has(*store, 3, meta, module, 3));
        CHECK(Put(*store, 1, meta, module, 1));
        CHECK(Has(*store, 1, meta, module, 1));
    }
    {
        const auto snapshot = Snapshot(directory.path);
        CHECK(snapshot->Entries().size() == 3 && snapshot->Dropped() == 1);
    }
    std::ofstream(directory.path / "entries-0000000000000001.pack") << "not a pack";
    std::ofstream(directory.path / "journal-0000000000000001.index") << "not an index";
    const auto store = Open(directory.path);
    CHECK(store->Stats().rejectedFiles == 2);
    CHECK(Has(*store, 1, meta, module, 1));
}

void TestLocks() {
    const TempDir directory;
    std::string error;
    {
        const auto first = Open(directory.path);
        const auto second = Open(directory.path);
        CHECK(!JournalSnapshot::OpenExclusive(directory.path, error) && !error.empty());
    }
    error.clear();
    {
        const auto snapshot = Snapshot(directory.path);
        CHECK(snapshot->Entries().empty());
        CHECK(!EntryStore::Open(directory.path, {}, error) && !error.empty());
    }
    CHECK(Open(directory.path) != nullptr);
}

void TestCompaction() {
    const TempDir directory;
    const auto meta = Pattern(900, 1), module = Pattern(200000, 2), newer = Pattern(150000, 3);
    {
        auto store = Open(directory.path);
        for (std::uint64_t name = 0; name < 12; ++name) CHECK(Put(*store, name, meta, module, name));
        CHECK(Put(*store, 2, meta, newer));
        CHECK(Put(*store, 3, meta, {}));
        store->Seal();
    }
    const auto compact = [&](std::size_t expected) {
        const auto snapshot = Snapshot(directory.path);
        const auto entries = snapshot->Entries();
        CHECK(entries.size() == expected && snapshot->Dropped() == 0 && snapshot->Bytes() != 0);
        CHECK(std::is_sorted(entries.begin(), entries.end(), [](const EntryParts& left, const EntryParts& right) { return left.name < right.name; }));
        const auto path = snapshot->NextPackPath();
        const auto packs = Files(directory.path, ".pack");
        CHECK(packs.empty() || packs.back() < path);
        WritePack(path, entries);
        std::string error;
        CHECK(snapshot->RemoveJournal(error));
        CHECK(snapshot->Entries().empty());
        CHECK(Files(directory.path, ".index").empty() && Files(directory.path, ".data").empty());
    };
    compact(12);
    {
        auto store = Open(directory.path);
        for (std::uint64_t name = 4; name < 12; ++name) CHECK(Has(*store, name, meta, module, name));
        CHECK(Has(*store, 2, meta, newer) && Has(*store, 3, meta, {}));
        const auto decoded = store->Stats().modulesDecoded;
        StoredEntry first, second;
        CHECK(store->Find(Name(2), first) && store->Find(Name(2), second) && !first.module->Mapped());
        const auto left = first.module->Load(), right = second.module->Load();
        CHECK(left.bytes.data() == right.bytes.data() && store->Stats().modulesDecoded == decoded + 1);
        CHECK(Put(*store, 5, meta, module, 5));
        CHECK(store->Stats().journalEntries == 0 && store->Stats().packs == 1 && store->Stats().packEntries == 12);
        CHECK(Put(*store, 5, meta, newer, 1));
        CHECK(Has(*store, 5, meta, newer, 1));
        store.reset();
        CHECK(std::ranges::equal(left.bytes, newer) && Same(second, meta, newer));
    }
    CHECK(Has(*Open(directory.path), 5, meta, newer, 1));
    compact(1);
    const auto store = Open(directory.path);
    CHECK(store->Stats().packs == 2 && store->Stats().journalSegments == 0);
    CHECK(Has(*store, 5, meta, newer, 1) && Has(*store, 6, meta, module, 6));
}

void TestSharedBases() {
    const TempDir directory;
    constexpr std::uint64_t groups = 12, variants = 5, threads = 8;
    const auto metaOf = [](std::uint64_t name) { return Pattern(100 + name, name); };
    const auto moduleOf = [](std::uint64_t name) {
        auto module = Pattern(60000 + name / variants * 1000, name / variants + 500);
        std::memcpy(module.data() + 4096, &name, sizeof(name));
        return module;
    };
    {
        Compressor compressor({3, false}, {});
        PackWriter writer(directory.path / "entries-0000000000000001.pack");
        for (std::uint64_t group = 0; group < groups; ++group) {
            const auto base = moduleOf(group * variants);
            std::uint32_t baseBlob = NoBlob;
            for (auto name = group * variants; name < (group + 1) * variants; ++name) {
                const auto meta = metaOf(name), module = moduleOf(name);
                BlobRequest request{BlobKind::Module, module, baseBlob};
                if (baseBlob != NoBlob) request.baseBytes = base;
                const auto compressed = compressor.Compress(request);
                CHECK(compressed.baseBlob == baseBlob);
                const auto blob = writer.Append(compressed);
                if (baseBlob == NoBlob) baseBlob = blob;
                writer.AddEntry({Name(name), writer.Append(compressor.Compress({BlobKind::Meta, meta})), blob, 0});
            }
        }
        CHECK(writer.Finish().has_value());
    }
    const auto store = Open(directory.path);
    std::atomic<std::uint64_t> wrong{0};
    std::vector<std::thread> workers;
    for (std::uint64_t thread = 0; thread < threads; ++thread)
        workers.emplace_back([&, thread] {
            for (std::uint64_t at = 0; at < groups * variants; ++at) {
                const auto name = (at * (2 * thread + 1) * 7 + thread) % (groups * variants);
                if (!Has(*store, name, metaOf(name), moduleOf(name))) ++wrong;
            }
        });
    std::atomic<bool> reading{true};
    std::thread trimmer([&] {
        while (reading.load()) store->FlushFilledSegments();
    });
    for (auto& worker : workers) worker.join();
    reading.store(false);
    trimmer.join();
    CHECK(wrong.load() == 0);
    StoredEntry held;
    CHECK(store->Find(Name(1), held) && held.module);
    const auto view = held.module->Load();
    for (int pass = 0; pass < 3; ++pass) store->FlushFilledSegments();
    const auto module = moduleOf(1);
    CHECK(std::ranges::equal(view.bytes, module));
    for (std::uint64_t name = 0; name < groups * variants; ++name) CHECK(Has(*store, name, metaOf(name), moduleOf(name)));
}

}

int main() {
    try {
        TestRoundTrip();
        TestThreads();
        TestDamage();
        TestLocks();
        TestCompaction();
        TestSharedBases();
    } catch (const std::exception& exception) {
        ++failures;
        std::printf("FAILED: %s\n", exception.what());
    }
    if (failures != 0) return 1;
    std::printf("all entry store tests passed\n");
    return 0;
}
