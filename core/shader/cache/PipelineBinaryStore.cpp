#include "PipelineBinaryStore.hpp"
#include "EntryStore.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ShaderCachePack {
namespace {

static_assert(std::endian::native == std::endian::little);

constexpr std::string_view PipelineDomain = "pipeline-binaries-by-key";
constexpr std::string_view PartDomain = "pipeline-binary-part";
constexpr std::array<unsigned char, 8> RecordMagic{'P', 'I', 'P', 'E', 'B', 'I', 'N', 0x1a};
constexpr std::array<unsigned char, 8> PartMagic{'P', 'I', 'P', 'E', 'P', 'R', 'T', 0x1a};
constexpr std::uint32_t RecordVersion = 2;
constexpr std::size_t MaxKeyBytes = 32;
constexpr std::uint64_t SegmentsPerLimit = 16;
constexpr std::uint64_t SmallestSegmentBytes = 64ull << 10u;
constexpr std::size_t StripeCount = 64;
constexpr int OpenAttempts = 8;
constexpr std::chrono::milliseconds OpenDelay{25};
constexpr std::string_view GenerationPrefix = "generation-v2-";
constexpr std::string_view UnsharedGenerationPrefix = "generation-";
constexpr const char* LockName = "store.lock";
constexpr auto LastGeneration = std::numeric_limits<std::uint64_t>::max();

struct RecordHeader {
    std::array<unsigned char, 8> magic{};
    std::uint32_t version = 0;
    std::uint32_t partCount = 0;
    std::uint32_t keyBytes = 0;
    std::uint32_t unused = 0;
    std::array<std::byte, MaxKeyBytes> key{};
};

struct PartRecord {
    std::uint64_t bytes = 0;
    Hash128 hash{};
    std::uint32_t keyBytes = 0;
    std::uint32_t unused = 0;
    std::array<std::byte, MaxKeyBytes> key{};
};

struct PartHeader {
    std::array<unsigned char, 8> magic{};
    std::uint32_t version = 0;
    std::uint32_t unused = 0;
    std::uint64_t revision = 0;
};

static_assert(sizeof(RecordHeader) == 56 && std::is_trivially_copyable_v<RecordHeader>);
static_assert(sizeof(PartRecord) == 64 && std::is_trivially_copyable_v<PartRecord>);
static_assert(sizeof(PartHeader) == 24 && std::is_trivially_copyable_v<PartHeader>);

bool ValidPipelineKey(std::span<const std::byte> key) {
    return !key.empty() && key.size() <= MaxKeyBytes;
}

Hash128 PipelineName(std::span<const std::byte> key) {
    std::array<std::byte, PipelineDomain.size() + MaxKeyBytes> text{};
    std::memcpy(text.data(), PipelineDomain.data(), PipelineDomain.size());
    std::memcpy(text.data() + PipelineDomain.size(), key.data(), key.size());
    return ContentHash({text.data(), PipelineDomain.size() + key.size()});
}

Hash128 PartName(const PartRecord& part) {
    std::array<std::byte, PartDomain.size() + sizeof(PartRecord)> text{};
    std::memcpy(text.data(), PartDomain.data(), PartDomain.size());
    std::memcpy(text.data() + PartDomain.size(), &part, sizeof(part));
    return ContentHash(text);
}

enum class Verdict { Good, OtherKey, Damaged };

Verdict ReadRecord(std::span<const std::byte> meta, std::span<const std::byte> key, std::vector<PartRecord>& parts) {
    RecordHeader header;
    if (meta.size() < sizeof(header)) return Verdict::Damaged;
    std::memcpy(&header, meta.data(), sizeof(header));
    if (header.magic != RecordMagic || header.version != RecordVersion || header.keyBytes > MaxKeyBytes || header.partCount == 0) return Verdict::Damaged;
    if (meta.size() - sizeof(header) != std::uint64_t{header.partCount} * sizeof(PartRecord)) return Verdict::Damaged;
    if (!std::ranges::equal(std::span(header.key).first(header.keyBytes), key)) return Verdict::OtherKey;
    parts.resize(header.partCount);
    std::memcpy(parts.data(), meta.data() + sizeof(header), parts.size() * sizeof(PartRecord));
    return std::ranges::all_of(parts, [](const PartRecord& part) { return part.keyBytes <= MaxKeyBytes; }) ? Verdict::Good : Verdict::Damaged;
}

struct Owners {
    std::shared_ptr<const void> meta;
    std::vector<std::shared_ptr<const void>> parts;
};

struct HeldPart {
    std::shared_ptr<const void> owner;
    std::span<const std::byte> data;
    std::uint64_t revision = 0;
    bool mapped = false;
    bool newest = false;
};

HeldPart ReadPart(const EntryStore& store, const Hash128& name, const PartRecord& record) {
    HeldPart part;
    StoredEntry entry;
    if (!store.Find(name, entry)) return part;
    PartHeader header;
    if (entry.meta.size() == sizeof(header)) std::memcpy(&header, entry.meta.data(), sizeof(header));
    part.revision = header.revision + 1;
    if (!entry.module || entry.module->Bytes() != record.bytes) return part;
    try {
        auto module = entry.module->Load();
        if (ContentHash(module.bytes) != record.hash) return part;
        part.mapped = entry.module->Mapped();
        part.data = module.bytes;
        part.owner = std::move(module.owner);
    } catch (const std::runtime_error&) {
        return part;
    }
    return part;
}

std::optional<std::uint64_t> ParseName(std::string_view name, std::string_view prefix, std::string_view suffix) {
    if (name.size() != prefix.size() + 16 + suffix.size() || !name.starts_with(prefix) || !name.ends_with(suffix)) return std::nullopt;
    const auto digits = name.substr(prefix.size(), 16);
    if (digits.find_first_not_of("0123456789abcdef") != std::string_view::npos) return std::nullopt;
    std::uint64_t value = 0;
    std::from_chars(digits.data(), digits.data() + digits.size(), value, 16);
    return value;
}

std::string GenerationName(std::uint64_t id) {
    std::string digits(16, '0');
    for (auto it = digits.rbegin(); it != digits.rend(); ++it, id >>= 4u) *it = "0123456789abcdef"[id & 15u];
    return std::string(GenerationPrefix) + digits;
}

bool IsEntryFile(std::string_view name) {
    return ParseName(name, "journal-", ".index") || ParseName(name, "journal-", ".data") || ParseName(name, "entries-", ".pack");
}

struct FolderItem {
    std::string name;
    bool file = false;
    bool folder = false;
    std::uint64_t bytes = 0;
};

std::string Display(const std::filesystem::path& path) {
    const auto text = path.u8string();
    std::string_view shown(reinterpret_cast<const char*>(text.data()), text.size());
    if (shown.starts_with("\\\\?\\")) shown.remove_prefix(4);
    return std::string(shown);
}

#ifdef _WIN32

class NativeHandle {
public:
    explicit NativeHandle(HANDLE opened) : handle(opened) {}
    ~NativeHandle() { Close(); }
    NativeHandle(const NativeHandle&) = delete;
    NativeHandle& operator=(const NativeHandle&) = delete;
    [[nodiscard]] bool IsPlain(bool folder) const {
        BY_HANDLE_FILE_INFORMATION info{};
        if (handle == INVALID_HANDLE_VALUE || !GetFileInformationByHandle(handle, &info)) return false;
        if ((info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0) return false;
        return ((info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) == folder;
    }
    [[nodiscard]] bool DeleteAndClose() {
        FILE_DISPOSITION_INFO disposition{TRUE};
        const bool marked = SetFileInformationByHandle(handle, FileDispositionInfo, &disposition, sizeof(disposition)) != 0;
        Close();
        return marked;
    }

private:
    void Close() {
        if (handle != INVALID_HANDLE_VALUE) CloseHandle(std::exchange(handle, INVALID_HANDLE_VALUE));
    }
    HANDLE handle;
};

std::filesystem::path NativePath(const std::filesystem::path& path) {
    auto native = path;
    native.make_preferred();
    if (native.native().starts_with(L"\\\\?\\")) return native;
    const auto capacity = GetFullPathNameW(native.c_str(), 0, nullptr, nullptr);
    if (capacity == 0) return {};
    std::wstring absolute(capacity, L'\0');
    const auto size = GetFullPathNameW(native.c_str(), capacity, absolute.data(), nullptr);
    if (size == 0 || size >= capacity) return {};
    absolute.resize(size);
    if (absolute.starts_with(L"\\\\.\\")) return absolute;
    if (absolute.starts_with(L"\\\\")) return L"\\\\?\\UNC\\" + absolute.substr(2);
    return L"\\\\?\\" + absolute;
}

bool ListFolder(const std::filesystem::path& folder, std::vector<FolderItem>& items, std::string& error) {
    const auto fail = [&](DWORD code) {
        error = "cannot list " + Display(folder) + ": " + std::system_category().message(static_cast<int>(code));
        return false;
    };
    WIN32_FIND_DATAW found{};
    const auto search = FindFirstFileW((folder / L"*").c_str(), &found);
    if (search == INVALID_HANDLE_VALUE) {
        const auto code = GetLastError();
        return code == ERROR_FILE_NOT_FOUND || code == ERROR_PATH_NOT_FOUND || fail(code);
    }
    struct Close {
        HANDLE search;
        ~Close() { FindClose(search); }
    } close{search};
    do {
        FolderItem item;
        for (const auto* c = found.cFileName; *c != 0; ++c) item.name.push_back(*c < 128 ? static_cast<char>(*c) : '?');
        const bool plain = (found.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) == 0;
        const bool directory = (found.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
        item.file = plain && !directory;
        item.folder = plain && directory;
        item.bytes = (static_cast<std::uint64_t>(found.nFileSizeHigh) << 32u) | found.nFileSizeLow;
        items.push_back(std::move(item));
    } while (FindNextFileW(search, &found));
    const auto code = GetLastError();
    return code == ERROR_NO_MORE_FILES || fail(code);
}

bool RemoveGeneration(const std::filesystem::path& folder) {
    NativeHandle directory(CreateFileW(folder.c_str(), FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES | DELETE | SYNCHRONIZE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr));
    if (!directory.IsPlain(true)) return false;
    NativeHandle lock(CreateFileW((folder / LockName).c_str(), GENERIC_READ | GENERIC_WRITE | DELETE, 0, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr));
    if (!lock.IsPlain(false)) return false;
    std::vector<FolderItem> items;
    std::string ignored;
    if (!ListFolder(folder, items, ignored)) return false;
    bool removed = true;
    for (const auto& item : items)
        if (item.file && IsEntryFile(item.name) && !DeleteFileW((folder / item.name).c_str())) removed = false;
    return removed && lock.DeleteAndClose() && directory.DeleteAndClose();
}

#else

class NativeHandle {
public:
    explicit NativeHandle(int opened) : handle(opened) {}
    ~NativeHandle() {
        if (handle >= 0) close(handle);
    }
    NativeHandle(const NativeHandle&) = delete;
    NativeHandle& operator=(const NativeHandle&) = delete;
    [[nodiscard]] int Get() const { return handle; }

private:
    int handle;
};

std::filesystem::path NativePath(const std::filesystem::path& path) {
    std::error_code code;
    auto absolute = std::filesystem::absolute(path, code);
    return code ? std::filesystem::path() : absolute;
}

int ListOpenFolder(int folder, std::vector<FolderItem>& items) {
    const int copy = openat(folder, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (copy < 0) return errno;
    auto* stream = fdopendir(copy);
    if (!stream) {
        const int code = errno;
        close(copy);
        return code;
    }
    struct Close {
        DIR* stream;
        ~Close() { closedir(stream); }
    } closing{stream};
    for (;;) {
        errno = 0;
        const auto* found = readdir(stream);
        if (!found) return errno;
        struct stat info{};
        if (fstatat(folder, found->d_name, &info, AT_SYMLINK_NOFOLLOW) != 0) continue;
        items.push_back({found->d_name, S_ISREG(info.st_mode), S_ISDIR(info.st_mode), static_cast<std::uint64_t>(std::max<off_t>(info.st_size, 0))});
    }
}

bool ListFolder(const std::filesystem::path& folder, std::vector<FolderItem>& items, std::string& error) {
    const NativeHandle directory(open(folder.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    int code = directory.Get() < 0 ? errno : 0;
    if (code == ENOENT) return true;
    if (code == 0) code = ListOpenFolder(directory.Get(), items);
    if (code == 0) return true;
    error = "cannot list " + Display(folder) + ": " + std::generic_category().message(code);
    return false;
}

bool RemoveGeneration(const std::filesystem::path& folder) {
    const NativeHandle directory(open(folder.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
    if (directory.Get() < 0) return false;
    const NativeHandle lock(openat(directory.Get(), LockName, O_RDWR | O_CREAT | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0644));
    if (lock.Get() < 0) return false;
    int locked = 0;
    do locked = flock(lock.Get(), LOCK_EX | LOCK_NB);
    while (locked != 0 && errno == EINTR);
    struct stat held{};
    struct stat named{};
    if (locked != 0 || fstat(lock.Get(), &held) != 0 || !S_ISREG(held.st_mode)) return false;
    if (fstatat(directory.Get(), LockName, &named, AT_SYMLINK_NOFOLLOW) != 0 || held.st_dev != named.st_dev || held.st_ino != named.st_ino) return false;
    std::vector<FolderItem> items;
    if (ListOpenFolder(directory.Get(), items) != 0) return false;
    bool removed = true;
    for (const auto& item : items)
        if (item.file && IsEntryFile(item.name) && unlinkat(directory.Get(), item.name.c_str(), 0) != 0) removed = false;
    return removed && unlinkat(directory.Get(), LockName, 0) == 0 && rmdir(folder.c_str()) == 0;
}

#endif

struct Generations {
    std::vector<std::uint64_t> ids;
    std::uint64_t highest = 0;
};

bool ListGenerations(const std::filesystem::path& root, Generations& generations, std::string& error) {
    generations = {};
    std::vector<FolderItem> items;
    if (!ListFolder(root, items, error)) return false;
    for (auto& item : items) {
        if (const auto id = ParseName(item.name, GenerationPrefix, ""); id && item.folder) generations.ids.push_back(*id);
        for (auto& c : item.name)
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if (const auto taken = ParseName(item.name, GenerationPrefix, "")) generations.highest = std::max(generations.highest, *taken);
    }
    std::sort(generations.ids.begin(), generations.ids.end());
    return true;
}

std::uint64_t GenerationBytes(const std::filesystem::path& folder) {
    std::vector<FolderItem> items;
    std::string ignored;
    (void)ListFolder(folder, items, ignored);
    std::uint64_t bytes = 0;
    for (const auto& item : items)
        if (item.file && IsEntryFile(item.name)) bytes += item.bytes;
    return bytes;
}

struct NameHash {
    std::size_t operator()(const Hash128& name) const noexcept { return static_cast<std::size_t>(name[0] ^ std::rotl(name[1], 32)); }
};

class alignas(64) Stripe {
public:
    std::mutex writing;

    [[nodiscard]] bool Rejected(const Hash128& name) {
        std::lock_guard lock(mutex);
        return rejected.contains(name);
    }
    [[nodiscard]] bool Reject(const Hash128& name) {
        std::lock_guard lock(mutex);
        return rejected.insert(name).second;
    }
    void Accept(const Hash128& name) {
        std::lock_guard lock(mutex);
        rejected.erase(name);
    }

private:
    std::mutex mutex;
    std::unordered_set<Hash128, NameHash> rejected;
};

class alignas(64) PartStripe {
public:
    std::mutex writing;

    [[nodiscard]] std::optional<HeldPart> Known(const Hash128& name) {
        std::lock_guard lock(mutex);
        const auto found = parts.find(name);
        return found == parts.end() ? std::nullopt : std::optional(found->second);
    }
    void Remember(const Hash128& name, const HeldPart& part) {
        std::lock_guard lock(mutex);
        if (part.owner && !part.mapped) parts.erase(name);
        else parts.insert_or_assign(name, part);
    }

private:
    std::mutex mutex;
    std::unordered_map<Hash128, HeldPart, NameHash> parts;
};

}

struct PipelineBinaryStore::State {
    std::filesystem::path root;
    EntryStoreOptions entryOptions;
    std::unique_ptr<EntryStore> newest;
    std::unique_ptr<EntryStore> previous;
    std::uint64_t newestId = 0;
    std::uint64_t generationCount = 0;
    std::uint64_t bytesAtOpen = 0;
    std::uint64_t journalBytesAtOpen = 0;
    std::atomic<std::uint64_t> carriedForward{0};
    std::atomic<std::uint64_t> carriedParts{0};
    std::atomic<std::uint64_t> rejections{0};
    std::array<Stripe, StripeCount> stripes;
    std::array<PartStripe, StripeCount> partStripes;

    [[nodiscard]] std::unique_ptr<EntryStore> OpenGeneration(std::uint64_t id, std::string& error) const {
        return EntryStore::Open(root / GenerationName(id), entryOptions, error);
    }

    [[nodiscard]] bool OpenGenerations(const Generations& found, std::uint64_t maximumBytes, std::string& error) {
        if (found.ids.empty() && found.highest == LastGeneration) {
            error = "no generation name is left in " + Display(root);
            return false;
        }
        newestId = found.ids.empty() ? found.highest + 1 : found.ids.back();
        newest = OpenGeneration(newestId, error);
        if (!newest) return false;
        std::string ignored;
        if (maximumBytes != 0 && found.highest != LastGeneration && GenerationBytes(root / GenerationName(newestId)) > maximumBytes / 2) {
            if (auto next = OpenGeneration(found.highest + 1, ignored)) {
                previous = std::exchange(newest, std::move(next));
                newestId = found.highest + 1;
                return true;
            }
        }
        if (found.ids.size() >= 2) previous = OpenGeneration(found.ids[found.ids.size() - 2], ignored);
        return true;
    }

    void RemoveUnsharedGenerations() const {
        std::vector<FolderItem> items;
        std::string ignored;
        (void)ListFolder(root, items, ignored);
        for (const auto& item : items)
            if (item.folder && ParseName(item.name, UnsharedGenerationPrefix, "")) (void)RemoveGeneration(root / item.name);
    }

    [[nodiscard]] bool Open(const std::filesystem::path& directory, const PipelineBinaryStoreOptions& options, std::string& error) {
        root = NativePath(directory);
        if (root.empty()) {
            error = "cannot resolve " + Display(directory);
            return false;
        }
        entryOptions.segmentBytes = options.segmentBytes;
        if (options.maximumBytes != 0) entryOptions.segmentBytes = std::min(options.segmentBytes, std::max(options.maximumBytes / SegmentsPerLimit, SmallestSegmentBytes));
        RemoveUnsharedGenerations();
        Generations found;
        for (int attempt = 1;; ++attempt) {
            newest.reset();
            previous.reset();
            if (!ListGenerations(root, found, error)) return false;
            const bool opened = OpenGenerations(found, options.maximumBytes, error);
            if (!opened && attempt == OpenAttempts) return false;
            if (opened) {
                if (!ListGenerations(root, found, error)) return false;
                if (attempt == OpenAttempts || (!found.ids.empty() && found.ids.back() == newestId)) break;
            }
            std::this_thread::sleep_for(OpenDelay);
        }
        for (std::size_t at = 0; at < found.ids.size(); ++at) {
            const auto folder = root / GenerationName(found.ids[at]);
            if (at + 2 < found.ids.size() && RemoveGeneration(folder)) continue;
            ++generationCount;
            bytesAtOpen += GenerationBytes(folder);
        }
        journalBytesAtOpen = newest->Stats().journalBytes;
        return true;
    }

    [[nodiscard]] Stripe& StripeOf(const Hash128& name) { return stripes[NameHash{}(name) % StripeCount]; }
    [[nodiscard]] PartStripe& PartStripeOf(const Hash128& name) { return partStripes[NameHash{}(name) % StripeCount]; }

    [[nodiscard]] bool FindEntry(const Hash128& name, StoredEntry& entry, bool& older) const {
        older = false;
        if (newest->Find(name, entry)) return true;
        older = previous && previous->Find(name, entry);
        return older;
    }

    void Reject(const Hash128& name) {
        auto& stripe = StripeOf(name);
        std::lock_guard writing(stripe.writing);
        if (stripe.Reject(name)) rejections.fetch_add(1, std::memory_order_relaxed);
    }

    void RejectDamaged(const Hash128& name, const StoredEntry& damaged) {
        auto& stripe = StripeOf(name);
        std::lock_guard writing(stripe.writing);
        StoredEntry current;
        bool older = false;
        if (!FindEntry(name, current, older) || current.meta.data() != damaged.meta.data()) return;
        if (stripe.Reject(name)) rejections.fetch_add(1, std::memory_order_relaxed);
    }

    [[nodiscard]] bool CarryForward(const Hash128& name, const StoredEntry& entry) {
        auto& stripe = StripeOf(name);
        std::lock_guard writing(stripe.writing);
        if (stripe.Rejected(name)) return false;
        StoredEntry carried;
        if (newest->Find(name, carried)) return true;
        if (newest->Append({name, entry.meta, {}, 0}, carried)) carriedForward.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    [[nodiscard]] HeldPart ReadNewestPart(const Hash128& name, const PartRecord& record) {
        auto part = ReadPart(*newest, name, record);
        part.newest = part.owner != nullptr;
        if (!part.owner && part.revision != 0) rejections.fetch_add(1, std::memory_order_relaxed);
        return part;
    }

    [[nodiscard]] HeldPart ReadAnyPart(const Hash128& name, const PartRecord& record) {
        auto part = ReadNewestPart(name, record);
        if (part.owner || !previous) return part;
        auto older = ReadPart(*previous, name, record);
        if (older.owner) {
            older.revision = part.revision;
            return older;
        }
        if (part.revision != 0 || older.revision == 0) return part;
        rejections.fetch_add(1, std::memory_order_relaxed);
        return older;
    }

    [[nodiscard]] HeldPart WritePart(const Hash128& name, std::uint64_t revision, std::span<const std::byte> data) {
        const PartHeader header{PartMagic, RecordVersion, 0, revision};
        StoredEntry entry;
        if (!newest->Append({name, std::as_bytes(std::span(&header, 1)), data, 0}, entry) || !entry.module) return {};
        auto module = entry.module->Load();
        return {std::move(module.owner), module.bytes, revision, entry.module->Mapped(), true};
    }

    [[nodiscard]] HeldPart FindPart(const Hash128& name, const PartRecord& record) {
        auto& stripe = PartStripeOf(name);
        const auto settled = [](const std::optional<HeldPart>& part) { return part && (part->newest || !part->owner); };
        auto known = stripe.Known(name);
        if (settled(known)) return *known;
        std::lock_guard writing(stripe.writing);
        known = stripe.Known(name);
        if (settled(known)) return *known;
        auto part = known ? *known : ReadAnyPart(name, record);
        if (!part.owner && part.revision == 0) return part;
        if (part.owner && !part.newest) {
            if (auto carried = WritePart(name, part.revision, part.data); carried.owner) {
                part = std::move(carried);
                carriedParts.fetch_add(1, std::memory_order_relaxed);
            }
        }
        stripe.Remember(name, part);
        return part;
    }

    [[nodiscard]] bool StorePart(const PartRecord& record, std::span<const std::byte> data, std::uint64_t& writtenBytes) {
        const auto name = PartName(record);
        auto& stripe = PartStripeOf(name);
        if (const auto known = stripe.Known(name); known && known->newest) return true;
        std::lock_guard writing(stripe.writing);
        const auto known = stripe.Known(name);
        auto part = known ? *known : ReadNewestPart(name, record);
        if (!part.newest) {
            auto written = WritePart(name, part.revision, data);
            if (!written.owner) {
                if (!known && part.revision != 0) stripe.Remember(name, part);
                return false;
            }
            part = std::move(written);
            writtenBytes += data.size();
        }
        stripe.Remember(name, part);
        return true;
    }

    [[nodiscard]] bool Find(std::span<const std::byte> key, StoredPipelineBinaries& binaries) {
        if (!ValidPipelineKey(key)) return false;
        const auto name = PipelineName(key);
        StoredEntry entry;
        bool older = false;
        if (StripeOf(name).Rejected(name) || !FindEntry(name, entry, older)) return false;
        std::vector<PartRecord> records;
        const auto verdict = ReadRecord(entry.meta, key, records);
        if (verdict == Verdict::Damaged) RejectDamaged(name, entry);
        if (verdict != Verdict::Good) return false;
        auto owners = std::make_shared<Owners>();
        owners->meta = entry.metaOwner;
        StoredPipelineBinaries read;
        bool allNewest = true;
        for (std::size_t at = 0; at < records.size(); ++at) {
            const auto& record = records[at];
            const auto identity = PartName(record);
            HeldPart part;
            if (record.bytes != 0) {
                part = FindPart(identity, record);
                if (!part.owner) return false;
                allNewest = allNewest && part.newest;
                owners->parts.push_back(std::move(part.owner));
            }
            read.parts.push_back({entry.meta.subspan(sizeof(RecordHeader) + at * sizeof(PartRecord) + offsetof(PartRecord, key), record.keyBytes), part.data});
            read.identities.push_back(identity);
        }
        if (older && allNewest && !CarryForward(name, entry)) return false;
        read.owner = std::move(owners);
        binaries = std::move(read);
        return true;
    }

    [[nodiscard]] bool Store(std::span<const std::byte> key, std::span<const PipelineBinaryPart> parts, std::uint64_t& writtenBytes) {
        if (!ValidPipelineKey(key) || parts.empty() || parts.size() > std::numeric_limits<std::uint32_t>::max()) return false;
        if (std::ranges::any_of(parts, [](const PipelineBinaryPart& part) { return part.key.size() > MaxKeyBytes; })) return false;
        RecordHeader header;
        header.magic = RecordMagic;
        header.version = RecordVersion;
        header.partCount = static_cast<std::uint32_t>(parts.size());
        header.keyBytes = static_cast<std::uint32_t>(key.size());
        std::ranges::copy(key, header.key.begin());
        std::vector<std::byte> meta(sizeof(RecordHeader) + parts.size() * sizeof(PartRecord));
        std::memcpy(meta.data(), &header, sizeof(header));
        auto* out = meta.data() + sizeof(RecordHeader);
        for (const auto& part : parts) {
            PartRecord record;
            record.bytes = part.data.size();
            if (!part.data.empty()) record.hash = ContentHash(part.data);
            record.keyBytes = static_cast<std::uint32_t>(part.key.size());
            std::ranges::copy(part.key, record.key.begin());
            std::memcpy(out, &record, sizeof(record));
            out += sizeof(record);
            if (!part.data.empty() && !StorePart(record, part.data, writtenBytes)) return false;
        }

        const auto name = PipelineName(key);
        auto& stripe = StripeOf(name);
        std::lock_guard writing(stripe.writing);
        StoredEntry entry;
        if (!newest->Append({name, meta, {}, 0}, entry)) return false;
        stripe.Accept(name);
        return true;
    }
};

PipelineBinaryStore::PipelineBinaryStore() : state(std::make_unique<State>()) {}

PipelineBinaryStore::~PipelineBinaryStore() = default;

std::unique_ptr<PipelineBinaryStore> PipelineBinaryStore::Open(const std::filesystem::path& directory, const PipelineBinaryStoreOptions& options, std::string& error) {
    try {
        std::unique_ptr<PipelineBinaryStore> store(new PipelineBinaryStore());
        std::string failure;
        if (store->state->Open(directory, options, failure)) return store;
        error = std::move(failure);
    } catch (const std::exception& exception) {
        error = exception.what();
    }
    return nullptr;
}

bool PipelineBinaryStore::Find(std::span<const std::byte> pipelineKey, StoredPipelineBinaries& binaries) {
    binaries = {};
    try {
        return state->Find(pipelineKey, binaries);
    } catch (const std::exception&) {
        return false;
    }
}

bool PipelineBinaryStore::Store(std::span<const std::byte> pipelineKey, std::span<const PipelineBinaryPart> parts, std::uint64_t* writtenBytes) {
    std::uint64_t written = 0;
    bool stored = false;
    try {
        stored = state->Store(pipelineKey, parts, written);
    } catch (const std::exception&) {
        stored = false;
    }
    if (writtenBytes) *writtenBytes = written;
    return stored;
}

void PipelineBinaryStore::Reject(std::span<const std::byte> pipelineKey) {
    if (ValidPipelineKey(pipelineKey)) state->Reject(PipelineName(pipelineKey));
}

void PipelineBinaryStore::Flush() {
    state->newest->FlushFilledSegments();
    if (state->previous) state->previous->FlushFilledSegments();
}

void PipelineBinaryStore::Seal() {
    state->newest->Seal();
}

PipelineBinaryStoreStats PipelineBinaryStore::Stats() const {
    PipelineBinaryStoreStats stats;
    const auto newest = state->newest->Stats();
    stats.carriedForward = state->carriedForward.load(std::memory_order_relaxed);
    stats.rejected = state->rejections.load(std::memory_order_relaxed);
    stats.generations = state->generationCount;
    stats.bytes = state->bytesAtOpen + (newest.journalBytes - state->journalBytesAtOpen);
    const auto modules = [](const EntryStoreStats& entries) { return entries.journalModules + entries.packModules; };
    const auto records = [&](const EntryStoreStats& entries) {
        const auto all = entries.journalEntries + entries.packEntries;
        return all - std::min(all, modules(entries));
    };
    stats.carriedParts = state->carriedParts.load(std::memory_order_relaxed);
    stats.pipelines = records(newest);
    stats.parts = modules(newest);
    if (state->previous) {
        const auto previous = state->previous->Stats();
        stats.pipelines += records(previous) - std::min(records(previous), stats.carriedForward);
        stats.parts += modules(previous) - std::min(modules(previous), stats.carriedParts);
    }
    return stats;
}

}
