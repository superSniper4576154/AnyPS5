#include "EntryStore.hpp"
#include "PipelineBinaryStore.hpp"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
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

bool Put(PipelineBinaryStore& store, const Bytes& key, const std::vector<Part>& parts) {
    std::vector<PipelineBinaryPart> views;
    for (const auto& part : parts) views.push_back({part.key, part.data});
    return store.Store(key, views);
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
    char name[32];
    std::snprintf(name, sizeof(name), "generation-%016x", static_cast<unsigned>(id));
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
        CHECK(Put(*store, Key(2), Single(2)) && Has(*store, Key(2), Single(2)) && store->Stats().bytes > bytes + Large);
        CHECK(Put(*store, Key(2), Single(2)) && store->Stats().bytes < bytes + 2 * Large);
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

    std::vector<Hash128> names(3);
    {
        std::string error;
        const auto snapshot = JournalSnapshot::OpenExclusive(folder, error);
        CHECK(snapshot && snapshot->Entries().size() == 3);
        if (!snapshot) return;
        const auto entries = EntryStore::Open(dir.path / "copy", {1ull << 20u}, error);
        CHECK(entries);
        if (!entries) return;
        for (const auto& entry : snapshot->Entries()) {
            Bytes meta(entry.meta.begin(), entry.meta.end());
            for (std::uint64_t at = 0; at < names.size(); ++at) {
                const auto key = Key(at + 1);
                const auto found = std::search(meta.begin(), meta.end(), key.begin(), key.end());
                if (found == meta.end()) continue;
                names[at] = entry.name;
                if (at == 0) *found ^= std::byte{1};
                if (at == 1) meta.resize(meta.size() - 1);
                if (at == 2) std::memset(meta.data() + 88 + 8, 0xff, 8);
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
        store->Seal();
    }
    for (const auto& item : std::filesystem::directory_iterator(folder))
        if (item.path().extension() == ".data") std::filesystem::resize_file(item.path(), 150000);
    const auto store = Open(dir.path);
    CHECK(Has(*store, Key(1), Single(1)) && Misses(*store, Key(2)) && Misses(*store, Key(3)));
}

void TestGenerations() {
    TempDir dir;
    TempDir outside;
    WriteText(dir.path / "notes.txt");
    std::filesystem::create_directories(dir.path / "generation-000000000000000x");
    WriteText(dir.path / "generation-000000000000000x" / "journal-0000000000000001.data");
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
    CHECK(Exists(dir.path / "notes.txt") && Exists(dir.path / "generation-000000000000000x" / "journal-0000000000000001.data"));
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
    } catch (const std::exception& exception) {
        std::printf("FAILED: %s\n", exception.what());
        return 1;
    }
    if (failures == 0) std::printf("all pipeline binary store tests passed\n");
    return failures == 0 ? 0 : 1;
}
