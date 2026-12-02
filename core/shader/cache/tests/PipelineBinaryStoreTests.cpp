#include "EntryStore.hpp"
#include "PipelineBinaryStore.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <latch>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace ShaderCachePack;

namespace {

std::atomic<int> failures{0};

void Check(bool condition, const char* what, int line) {
    if (condition) return;
    ++failures;
    std::printf("FAILED line %d: %s\n", line, what);
    std::fflush(stdout);
}

#define CHECK(condition) Check(static_cast<bool>(condition), #condition, __LINE__)

using Bytes = std::vector<std::byte>;
using Path = std::filesystem::path;

constexpr std::uint64_t Limit = 2ull << 20u;
constexpr std::size_t Large = 100000;

Bytes Pattern(std::size_t size, std::uint64_t seed) {
    std::mt19937_64 random(seed);
    Bytes out(size);
    for (std::size_t at = 0; at < size; at += 8) {
        const auto value = random();
        std::memcpy(out.data() + at, &value, std::min<std::size_t>(8, size - at));
    }
    return out;
}

Bytes Key(std::uint64_t value, std::size_t size = 32) {
    return Pattern(size, value ^ 0x5bd1e995u);
}

struct Part {
    Bytes key;
    Bytes data;
};

struct TempDir {
    Path path;
    TempDir() {
        std::random_device device;
        path = std::filesystem::temp_directory_path() / ("shader_cache_binary_store_tests_" + std::to_string(device()) + std::to_string(device()));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
};

std::unique_ptr<PipelineBinaryStore> Open(const Path& path, std::uint64_t maximumBytes = 0) {
    std::string error;
    auto store = PipelineBinaryStore::Open(path, {maximumBytes, 1ull << 20u}, error);
    if (!store) throw std::runtime_error("cannot open the store: " + error);
    return store;
}

bool Put(PipelineBinaryStore& store, const Bytes& key, const std::vector<Part>& parts, std::uint64_t* writtenBytes = nullptr) {
    std::vector<PipelineBinaryPart> views;
    for (const auto& part : parts) views.push_back({part.key, part.data});
    return store.Store(key, views, writtenBytes);
}

bool Same(const StoredPipelineBinaries& found, const std::vector<Part>& parts) {
    return found.owner && std::ranges::equal(found.parts, parts, [](const PipelineBinaryPart& left, const Part& right) {
        return std::ranges::equal(left.key, right.key) && std::ranges::equal(left.data, right.data);
    });
}

bool Has(PipelineBinaryStore& store, const Bytes& key, const std::vector<Part>& parts) {
    StoredPipelineBinaries found;
    return store.Find(key, found) && Same(found, parts);
}

bool Misses(PipelineBinaryStore& store, const Bytes& key) {
    StoredPipelineBinaries found;
    return !store.Find(key, found) && !found.owner && found.parts.empty();
}

std::vector<Part> Single(std::uint64_t seed, std::size_t size = Large) {
    return {{Key(seed + 1000), Pattern(size, seed)}};
}

void Fill(PipelineBinaryStore& store, std::uint64_t first, std::uint64_t count) {
    for (auto at = first; at < first + count; ++at) CHECK(Put(store, Key(at), Single(at)));
}

Path Generation(const Path& root, int id) {
    char name[40];
    std::snprintf(name, sizeof(name), "generation-v2-%016x", static_cast<unsigned>(id));
    return root / name;
}

bool Exists(const Path& path) {
    return std::filesystem::exists(std::filesystem::symlink_status(path));
}

void WriteText(const Path& path) {
    std::ofstream(path, std::ios::binary) << "kept";
}

Path DataFile(const Path& folder) {
    for (const auto& item : std::filesystem::directory_iterator(folder))
        if (item.path().extension() == ".data") return item.path();
    throw std::runtime_error("no data file");
}

void FlipByte(const Path& path, const Bytes& inside) {
    std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
    std::vector<char> bytes{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    const auto* wanted = reinterpret_cast<const char*>(inside.data());
    const auto at = std::search(bytes.begin(), bytes.end(), wanted, wanted + 64);
    CHECK(at != bytes.end());
    if (at == bytes.end()) return;
    file.clear();
    file.seekp(at - bytes.begin() + 70);
    file.put(static_cast<char>(at[70] ^ 1));
    CHECK(file.good());
}

Part SharedPart(std::uint64_t seed = 500, std::size_t size = Large) {
    return {Key(500), Pattern(size, seed)};
}

std::vector<Part> Sharing(std::uint64_t key, const Part& shared) {
    const Part own{Key(key + 1000), Pattern(300, key)};
    if (key % 2 == 0) return {own, shared};
    return {shared, own};
}

void CheckSharing(PipelineBinaryStore& store, std::uint64_t first, std::uint64_t last, const Part& shared) {
    for (auto key = first; key < last; ++key) CHECK(Has(store, Key(key), Sharing(key, shared)));
}

void TestRoundTrip() {
    TempDir dir;
    const std::vector<Part> several{{Key(1, 32), Pattern(5, 1)}, {Key(2, 1), {}}, {Key(3, 20), Pattern(70001, 2)}, {{}, {}}};
    const std::vector<Part> empty{{Key(4), {}}};
    const std::vector<Part> longKey{{Key(1, 33), {}}};
    StoredPipelineBinaries kept;
    {
        const auto store = Open(dir.path / "new" / "folder");
        CHECK(Misses(*store, Key(1)));
        CHECK(Put(*store, Key(1), several) && Has(*store, Key(1), several));
        CHECK(Put(*store, Key(2, 1), Single(2)) && Put(*store, Key(3, 31), empty));
        CHECK(!Put(*store, Key(5), {}) && !Put(*store, {}, empty) && !Put(*store, Key(5, 33), empty) && !Put(*store, Key(5), longKey));
        CHECK(Misses(*store, Key(5)) && Misses(*store, {}) && Misses(*store, Key(5, 33)));
        CHECK(store->Find(Key(1), kept) && store->Stats().pipelines == 3 && store->Stats().bytes > 170000);
        store->Flush();
    }
    CHECK(Same(kept, several));
    for (int run = 0; run < 2; ++run) {
        const auto store = Open(dir.path / "new" / "folder");
        CHECK(Has(*store, Key(1), several) && Has(*store, Key(2, 1), Single(2)) && Has(*store, Key(3, 31), empty));
        CHECK(store->Find(Key(2, 1), kept));
        store->Seal();
        CHECK(Put(*store, Key(6), Single(6)));
    }
    CHECK(Same(kept, Single(2)));
    std::string error;
    WriteText(dir.path / "file");
    CHECK(!PipelineBinaryStore::Open(dir.path / "file", {}, error) && !error.empty());
}

void TestReject() {
    TempDir dir;
    {
        const auto store = Open(dir.path);
        CHECK(Put(*store, Key(1), Single(1)) && Put(*store, Key(2), Single(2)));
        store->Reject(Key(1));
        store->Reject(Key(1));
        CHECK(Misses(*store, Key(1)) && Has(*store, Key(2), Single(2)) && store->Stats().rejected == 1);
        CHECK(Put(*store, Key(1), Single(3)) && Has(*store, Key(1), Single(3)));
        store->Reject(Key(2));
        const auto bytes = store->Stats().bytes;
        CHECK(Put(*store, Key(2), Single(2)) && Has(*store, Key(2), Single(2)) && store->Stats().bytes < bytes + 1000);
    }
    const auto store = Open(dir.path);
    CHECK(Has(*store, Key(1), Single(3)) && Has(*store, Key(2), Single(2)));
}

void TestDamage() {
    TempDir dir;
    const auto folder = Generation(dir.path, 1);
    {
        const auto store = Open(dir.path);
        Fill(*store, 1, 3);
        store->Seal();
    }
    FlipByte(DataFile(folder), Single(1)[0].data);
    {
        const auto store = Open(dir.path);
        CHECK(Misses(*store, Key(1)) && Misses(*store, Key(1)) && store->Stats().rejected == 1 && Has(*store, Key(2), Single(2)));
        CHECK(Put(*store, Key(1), Single(1)) && Has(*store, Key(1), Single(1)));
        store->Seal();
    }
    CHECK(Has(*Open(dir.path), Key(1), Single(1)));

    {
        std::string error;
        const auto snapshot = JournalSnapshot::OpenExclusive(folder, error);
        CHECK(snapshot && snapshot->Entries().size() == 6);
        if (!snapshot) return;
        const auto entries = EntryStore::Open(dir.path / "copy", {1ull << 20u}, error);
        CHECK(entries);
        if (!entries) return;
        for (const auto& entry : snapshot->Entries()) {
            Bytes meta(entry.meta.begin(), entry.meta.end());
            for (std::uint64_t at = 0; at < 3; ++at) {
                const auto key = Key(at + 1);
                const auto found = std::search(meta.begin(), meta.end(), key.begin(), key.end());
                if (found == meta.end()) continue;
                if (at == 0) *found ^= std::byte{1};
                if (at == 1) meta.resize(meta.size() - 1);
                if (at == 2) std::memset(meta.data() + 56 + 24, 0xff, 4);
                break;
            }
            StoredEntry stored;
            CHECK(entries->Append({entry.name, meta, entry.module, 0}, stored));
        }
        entries->Seal();
    }
    std::filesystem::remove_all(folder);
    std::filesystem::rename(dir.path / "copy", folder);
    {
        const auto store = Open(dir.path);
        CHECK(Misses(*store, Key(1)) && store->Stats().rejected == 0);
        CHECK(Misses(*store, Key(2)) && Misses(*store, Key(3)) && store->Stats().rejected == 2);
        Fill(*store, 1, 3);
        for (std::uint64_t at = 1; at <= 3; ++at) CHECK(Has(*store, Key(at), Single(at)));
    }

    const auto cut = dir.path / "cut";
    {
        const auto store = Open(cut);
        Fill(*store, 1, 3);
        store->Seal();
    }
    std::filesystem::resize_file(DataFile(Generation(cut, 1)), 150000);
    const auto store = Open(cut);
    CHECK(Has(*store, Key(1), Single(1)) && Misses(*store, Key(2)) && Misses(*store, Key(3)));
    Fill(*store, 1, 3);
    CHECK(Has(*store, Key(2), Single(2)) && Has(*store, Key(3), Single(3)));
}

void TestSharedParts() {
    TempDir dir;
    constexpr std::uint64_t pipelines = 20;
    const auto shared = SharedPart();
    {
        const auto store = Open(dir.path);
        for (std::uint64_t key = 0; key < pipelines; ++key) {
            std::uint64_t written = 0;
            CHECK(Put(*store, Key(key), Sharing(key, shared), &written) && written == (key == 0 ? Large + 300 : 300));
        }
        const auto stats = store->Stats();
        CHECK(stats.pipelines == pipelines && stats.parts == pipelines + 1 && stats.bytes < 2 * Large);
        CheckSharing(*store, 0, pipelines, shared);
        store->Seal();
    }
    FlipByte(DataFile(Generation(dir.path, 1)), shared.data);
    {
        const auto store = Open(dir.path);
        CHECK(store->Stats().pipelines == pipelines && store->Stats().parts == pipelines + 1);
        for (std::uint64_t key = 0; key < pipelines; ++key) CHECK(Misses(*store, Key(key)));
        CHECK(store->Stats().rejected == 1);
        const auto bytes = store->Stats().bytes;
        CHECK(Put(*store, Key(0), Sharing(0, shared)));
        CheckSharing(*store, 0, pipelines, shared);
        store->Reject(Key(3));
        CHECK(Misses(*store, Key(3)) && store->Stats().rejected == 2);
        CheckSharing(*store, 4, pipelines, shared);
        CHECK(Put(*store, Key(3), Sharing(3, shared)));
        CHECK(store->Stats().bytes > bytes + Large && store->Stats().bytes < bytes + 2 * Large);
    }
    const auto store = Open(dir.path);
    const auto other = SharedPart(501);
    CHECK(Put(*store, Key(40), Sharing(40, other)) && Has(*store, Key(40), Sharing(40, other)));
    CheckSharing(*store, 0, pipelines, shared);
    CHECK(store->Stats().rejected == 0);
}

void TestSharedRotations() {
    TempDir dir;
    const auto shared = SharedPart();
    {
        const auto store = Open(dir.path, Limit);
        for (std::uint64_t key = 0; key < 4; ++key) CHECK(Put(*store, Key(key), Sharing(key, shared)));
        Fill(*store, 100, 12);
    }
    for (int rotation = 1; rotation <= 2; ++rotation) {
        const auto store = Open(dir.path, Limit);
        CHECK(Exists(Generation(dir.path, rotation)) && Exists(Generation(dir.path, rotation + 1)) && !Exists(Generation(dir.path, rotation - 1)));
        CheckSharing(*store, 0, 2, shared);
        CheckSharing(*store, 0, 2, shared);
        CHECK(store->Stats().carriedForward == 2 && store->Stats().carriedParts == 3);
        if (rotation == 2) CHECK(Misses(*store, Key(2)));
        Fill(*store, 100u + 100u * static_cast<unsigned>(rotation), 12);
    }
    const auto store = Open(dir.path, Limit);
    std::uint64_t written = 0;
    CHECK(Misses(*store, Key(3)) && Put(*store, Key(3), Sharing(3, shared), &written) && written == Large + 300);
    CheckSharing(*store, 0, 2, shared);
    CHECK(Has(*store, Key(3), Sharing(3, shared)) && store->Stats().carriedParts == 2);
}

void TestOldVersion() {
    TempDir dir;
    const auto key = Key(1);
    const std::string domain = "pipeline-binaries-by-key";
    Bytes name(domain.size() + key.size());
    std::memcpy(name.data(), domain.data(), domain.size());
    std::ranges::copy(key, name.begin() + static_cast<std::ptrdiff_t>(domain.size()));
    Bytes meta(56 + 64);
    const std::uint32_t header[]{0x45504950u, 0x1a4e4942u, 1, 1, 32};
    std::memcpy(meta.data(), header, sizeof(header));
    std::ranges::copy(key, meta.begin() + 24);
    const auto old = dir.path / "generation-0000000000000001";
    for (const auto& folder : {old, Generation(dir.path, 1)}) {
        std::string error;
        const auto entries = EntryStore::Open(folder, {1ull << 20u}, error);
        StoredEntry stored;
        CHECK(entries && entries->Append({ContentHash(name), meta, Pattern(Large, 1), 0}, stored));
    }
    const auto store = Open(dir.path);
    CHECK(!Exists(old) && store->Stats().generations == 1);
    CHECK(Misses(*store, key) && store->Stats().rejected == 1);
    CHECK(Put(*store, key, Single(1)) && Has(*store, key, Single(1)));
}

void TestSharedThreads() {
    TempDir dir;
    constexpr std::uint64_t threadCount = 8;
    constexpr std::uint64_t perThread = 8;
    const auto shared = SharedPart(500, 3000000);
    std::atomic<std::uint64_t> total{0};
    {
        const std::array stores{Open(dir.path), Open(dir.path)};
        std::latch start(threadCount);
        std::vector<std::thread> threads;
        for (std::uint64_t thread = 0; thread < threadCount; ++thread)
            threads.emplace_back([&, thread] {
                auto& store = *stores[thread % stores.size()];
                start.arrive_and_wait();
                for (auto key = thread * perThread; key < (thread + 1) * perThread; ++key) {
                    std::uint64_t written = 0;
                    CHECK(Put(store, Key(key), Sharing(key, shared), &written) && Has(store, Key(key), Sharing(key, shared)));
                    total += written;
                }
            });
        for (auto& thread : threads) thread.join();
    }
    CHECK(total == 2 * shared.data.size() + 300 * threadCount * perThread);
    CheckSharing(*Open(dir.path), 0, threadCount * perThread, shared);
}

void TestGenerations() {
    TempDir dir;
    TempDir outside;
    WriteText(dir.path / "notes.txt");
    std::filesystem::create_directories(dir.path / "generation-v2-000000000000000x");
    WriteText(dir.path / "generation-v2-000000000000000x" / "journal-0000000000000001.data");
    WriteText(Generation(dir.path, 1));
    WriteText(outside.path / "journal-0000000000000001.data");
#ifdef _WIN32
    const auto command = "mklink /J \"" + Generation(dir.path, 2).string() + "\" \"" + outside.path.string() + "\" >nul";
    CHECK(std::system(command.c_str()) == 0);
#else
    std::filesystem::create_directory_symlink(outside.path, Generation(dir.path, 2));
#endif
    Fill(*Open(dir.path, Limit), 1, 12);
    CHECK(Exists(Generation(dir.path, 3)));

    auto holder = Open(dir.path, Limit);
    CHECK(holder->Stats().generations == 2 && Exists(Generation(dir.path, 4)));
    CHECK(Has(*holder, Key(1), Single(1)) && holder->Stats().carriedForward == 1);
    CHECK(Has(*holder, Key(1), Single(1)) && holder->Stats().carriedForward == 1);
    holder->Reject(Key(2));
    CHECK(Misses(*holder, Key(2)) && Put(*holder, Key(2), Single(50)) && Has(*holder, Key(2), Single(50)));
    Fill(*holder, 20, 11);
    WriteText(Generation(dir.path, 3) / "foreign.txt");
    {
        const auto store = Open(dir.path, Limit);
        CHECK(store->Stats().generations == 3 && store->Stats().bytes > 24 * Large && Exists(Generation(dir.path, 5)));
        CHECK(Has(*holder, Key(5), Single(5)) && Misses(*store, Key(6)));
        CHECK(Has(*store, Key(1), Single(1)) && Has(*store, Key(2), Single(50)) && Has(*store, Key(20), Single(20)) && store->Stats().carriedForward == 3);
    }
    holder.reset();
    {
        const auto store = Open(dir.path, Limit);
        CHECK(Exists(Generation(dir.path, 3) / "foreign.txt"));
        CHECK(std::distance(std::filesystem::directory_iterator(Generation(dir.path, 3)), std::filesystem::directory_iterator()) == 1);
        CHECK(Has(*store, Key(1), Single(1)) && Misses(*store, Key(3)) && Has(*store, Key(21), Single(21)) && store->Stats().carriedForward == 1);
        Fill(*store, 40, 12);
    }
    std::filesystem::remove(Generation(dir.path, 3) / "foreign.txt");
    {
        const auto store = Open(dir.path, Limit);
        CHECK(store->Stats().generations == 2 && !Exists(Generation(dir.path, 3)) && !Exists(Generation(dir.path, 4)) && Exists(Generation(dir.path, 6)));
        CHECK(Has(*store, Key(1), Single(1)) && Has(*store, Key(2), Single(50)) && Misses(*store, Key(22)));
    }
    CHECK(Exists(dir.path / "notes.txt") && Exists(dir.path / "generation-v2-000000000000000x" / "journal-0000000000000001.data"));
    CHECK(Exists(Generation(dir.path, 1)) && Exists(Generation(dir.path, 2)) && Exists(outside.path / "journal-0000000000000001.data"));
}

void TestTinyLimit() {
    TempDir dir;
    for (int run = 0; run < 4; ++run) {
        const auto store = Open(dir.path, 1);
        if (run == 0) CHECK(Put(*store, Key(1), Single(1, 3000000)) && Put(*store, Key(2), Single(2)));
        CHECK(Has(*store, Key(1), Single(1, 3000000)) && store->Stats().generations == (run == 0 ? 1u : 2u));
        if (run >= 2) CHECK(Misses(*store, Key(2)));
    }
}

void TestThreads() {
    TempDir dir;
    constexpr std::uint64_t keys = 48;
    const auto parts = [](std::uint64_t key, std::uint64_t version) { return std::vector<Part>{{Key(key), Pattern(30000, key * 2 + version)}, {Key(key + 1), Pattern(17, key)}}; };
    {
        const auto store = Open(dir.path, Limit);
        for (std::uint64_t key = 0; key < keys; ++key) CHECK(Put(*store, Key(key), parts(key, 0)));
    }
    std::vector<std::unique_ptr<PipelineBinaryStore>> stores(4);
    {
        std::vector<std::thread> openers;
        for (auto& store : stores) openers.emplace_back([&] { store = Open(dir.path, Limit); });
        for (auto& opener : openers) opener.join();
    }
    auto& store = *stores.front();
    for (const auto& opened : stores) CHECK(opened->Stats().generations == 2);
    std::vector<std::thread> threads;
    for (std::uint64_t thread = 0; thread < 8; ++thread)
        threads.emplace_back([&, thread] {
            std::mt19937_64 random(thread);
            for (int step = 0; step < 400; ++step) {
                const auto key = random() % keys;
                StoredPipelineBinaries found;
                if (store.Find(Key(key), found)) CHECK(Same(found, parts(key, 0)) || Same(found, parts(key, 1)));
                else CHECK(Put(store, Key(key), parts(key, random() % 2)));
                if (step % 16 == 0) store.Reject(Key(key));
                if (thread == 0 && step % 20 == 0) store.Flush();
                (void)store.Stats();
            }
        });
    for (auto& thread : threads) thread.join();
    CHECK(store.Stats().carriedForward != 0 && store.Stats().carriedForward <= keys && store.Stats().rejected != 0);
    std::vector<std::vector<Part>> last(keys);
    for (std::uint64_t key = 0; key < keys; ++key) {
        last[key] = parts(key, key % 2);
        store.Reject(Key(key));
        CHECK(Misses(store, Key(key)) && Put(store, Key(key), last[key]));
    }
    stores.clear();
    const auto reopened = Open(dir.path);
    for (std::uint64_t key = 0; key < keys; ++key) CHECK(Has(*reopened, Key(key), last[key]));
}

}

int main() {
    try {
        TestRoundTrip();
        TestReject();
        TestDamage();
        TestGenerations();
        TestTinyLimit();
        TestThreads();
        TestSharedParts();
        TestSharedRotations();
        TestOldVersion();
        TestSharedThreads();
    } catch (const std::exception& exception) {
        std::printf("FAILED: %s\n", exception.what());
        return 1;
    }
    if (failures == 0) std::printf("all pipeline binary store tests passed\n");
    return failures == 0 ? 0 : 1;
}
