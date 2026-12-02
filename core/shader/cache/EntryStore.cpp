#include "EntryStore.hpp"
#include "SpirvTransform.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <limits>
#include <mutex>
#include <new>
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
#include <fstream>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ShaderCachePack {
namespace {

static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(std::size_t) == 8);

constexpr std::array<unsigned char, 8> IndexMagic{'S', 'C', 'J', 'R', 'N', 'L', 0x1a, 0x0a};
constexpr std::uint32_t IndexVersion = 1;
constexpr std::uint64_t SealedMark = 0x5345414c45443031ull;
constexpr std::uint64_t MetaAlignment = 8;
constexpr std::uint64_t ModuleAlignment = 64;
constexpr std::uint64_t MinSegmentBytes = 64ull << 10u;
constexpr std::uint64_t MaxSegmentBytes = 1ull << 40u;
constexpr std::uint64_t BytesPerIndexRecord = 16ull << 10u;
constexpr std::uint64_t MinIndexRecords = 64;
constexpr std::uint64_t MaxIndexRecords = 1ull << 24u;
constexpr std::uint64_t TrimSlackBytes = 1ull << 20u;
constexpr std::size_t ShardCount = 128;
constexpr std::size_t RetainedBases = 8;
constexpr int CreateAttempts = 4096;
constexpr std::chrono::seconds FirstCreateDelay{1};
constexpr std::chrono::seconds LongestCreateDelay{60};

using Boot = std::array<std::uint64_t, 2>;

struct IndexHeader {
    std::array<unsigned char, 8> magic{};
    std::uint32_t version = 0;
    std::uint32_t headerBytes = 0;
    std::uint32_t recordBytes = 0;
    std::uint32_t recordCapacity = 0;
    std::uint64_t dataBytes = 0;
    std::uint64_t segment = 0;
    Boot boot{};
    std::uint64_t reservedRecords = 0;
    std::uint64_t sealed = 0;
    std::array<std::uint64_t, 7> unused{};
};

struct IndexRecord {
    Hash128 name{};
    std::uint64_t metaAt = 0;
    std::uint64_t metaBytes = 0;
    std::uint64_t moduleAt = 0;
    std::uint64_t moduleBytes = 0;
    std::uint64_t moduleOffset = 0;
    Hash128 metaHash{};
    Hash128 moduleHash{};
    std::uint64_t order = 0;
    std::uint64_t segment = 0;
    std::array<std::uint64_t, 2> unused{};
    std::uint64_t commit = 0;
};

static_assert(sizeof(IndexHeader) == 128 && std::is_trivially_copyable_v<IndexHeader>);
static_assert(offsetof(IndexHeader, boot) == 40 && offsetof(IndexHeader, reservedRecords) == 56 && offsetof(IndexHeader, sealed) == 64);
static_assert(sizeof(IndexRecord) == 128 && std::is_trivially_copyable_v<IndexRecord>);
static_assert(offsetof(IndexRecord, commit) == 120);
static_assert(std::atomic_ref<std::uint64_t>::is_always_lock_free);

std::uint64_t AlignUp(std::uint64_t value, std::uint64_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

std::uint64_t CommitWord(const IndexRecord& record) {
    const auto hash = ContentHash({reinterpret_cast<const std::byte*>(&record), offsetof(IndexRecord, commit)});
    return hash[0] != 0 ? hash[0] : 1;
}

bool InFile(std::uint64_t at, std::uint64_t bytes, std::uint64_t fileBytes) {
    return at <= fileBytes && bytes <= fileBytes - at;
}

std::uint64_t WallClockMicroseconds() {
    const auto now = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    return now > 0 ? static_cast<std::uint64_t>(now) : 0;
}

std::string Hex16(std::uint64_t value) {
    std::string text(16, '0');
    for (auto it = text.rbegin(); it != text.rend(); ++it, value >>= 4u) *it = "0123456789abcdef"[value & 15u];
    return text;
}

int HexDigit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

std::optional<std::uint64_t> ParseName(std::string_view name, std::string_view prefix, std::string_view suffix) {
    if (name.size() != prefix.size() + 16 + suffix.size() || !name.starts_with(prefix) || !name.ends_with(suffix)) return std::nullopt;
    std::uint64_t value = 0;
    for (const char c : name.substr(prefix.size(), 16)) {
        const int digit = HexDigit(c);
        if (digit < 0) return std::nullopt;
        value = (value << 4u) | static_cast<std::uint64_t>(digit);
    }
    return value;
}

std::string PackName(std::uint64_t id) {
    return "entries-" + Hex16(id) + ".pack";
}

std::filesystem::path DataPath(const std::filesystem::path& directory, std::uint64_t id) {
    return directory / ("journal-" + Hex16(id) + ".data");
}

std::filesystem::path IndexPath(const std::filesystem::path& directory, std::uint64_t id) {
    return directory / ("journal-" + Hex16(id) + ".index");
}

std::string Display(const std::filesystem::path& path) {
    const auto text = path.u8string();
    std::string_view shown(reinterpret_cast<const char*>(text.data()), text.size());
    if (shown.starts_with("\\\\?\\")) shown.remove_prefix(4);
    return std::string(shown);
}

#ifdef _WIN32

using NativeFile = HANDLE;
using NativeError = DWORD;
const NativeFile NoFile = INVALID_HANDLE_VALUE;
constexpr int SharingAttempts = 20;
constexpr DWORD SharingDelayMilliseconds = 25;

NativeError LastError() {
    return GetLastError();
}

std::string ErrorText(NativeError error) {
    return std::system_category().message(static_cast<int>(error));
}

void CloseNative(NativeFile file) {
    CloseHandle(file);
}

std::filesystem::path NativePath(const std::filesystem::path& path, std::string& error) {
    auto native = path;
    native.make_preferred();
    if (native.native().starts_with(L"\\\\?\\")) return native;
    const auto fail = [&] {
        const auto code = LastError();
        error = "cannot resolve " + Display(path) + ": " + ErrorText(code);
        return std::filesystem::path();
    };
    const auto capacity = GetFullPathNameW(native.c_str(), 0, nullptr, nullptr);
    if (capacity == 0) return fail();
    std::wstring absolute(capacity, L'\0');
    const auto size = GetFullPathNameW(native.c_str(), capacity, absolute.data(), nullptr);
    if (size == 0 || size >= capacity) return fail();
    absolute.resize(size);
    if (absolute.starts_with(L"\\\\.\\")) {
        if (absolute.size() >= 6 && absolute[5] == L':') return std::filesystem::path(L"\\\\?\\" + absolute.substr(4));
        return std::filesystem::path(absolute);
    }
    if (absolute.starts_with(L"\\\\")) return std::filesystem::path(L"\\\\?\\UNC\\" + absolute.substr(2));
    return std::filesystem::path(L"\\\\?\\" + absolute);
}

bool IsMissing(NativeError error) {
    return error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND;
}

NativeFile OpenNativeRead(const std::filesystem::path& path) {
    return CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
}

NativeFile OpenNativeWithoutWriters(const std::filesystem::path& path) {
    return CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
}

bool NativeSize(NativeFile file, std::uint64_t& bytes) {
    LARGE_INTEGER size{};
    if (!GetFileSizeEx(file, &size) || size.QuadPart < 0) return false;
    bytes = static_cast<std::uint64_t>(size.QuadPart);
    return true;
}

bool SetNativeSize(NativeFile file, std::uint64_t bytes) {
    FILE_END_OF_FILE_INFO end{};
    end.EndOfFile.QuadPart = static_cast<LONGLONG>(bytes);
    return SetFileInformationByHandle(file, FileEndOfFileInfo, &end, sizeof(end)) != 0;
}

bool ReadNative(NativeFile file, std::uint64_t offset, void* destination, std::size_t bytes) {
    auto* out = static_cast<std::byte*>(destination);
    while (bytes != 0) {
        OVERLAPPED position{};
        position.Offset = static_cast<DWORD>(offset);
        position.OffsetHigh = static_cast<DWORD>(offset >> 32u);
        const auto chunk = static_cast<DWORD>(std::min<std::size_t>(bytes, std::size_t{1} << 30u));
        DWORD count = 0;
        if (!ReadFile(file, out, chunk, &count, &position) || count == 0) return false;
        out += count;
        offset += count;
        bytes -= count;
    }
    return true;
}

NativeFile CreateNativeAllocated(const std::filesystem::path& path, std::uint64_t bytes, bool& exists) {
    const auto file = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == NoFile) {
        const auto code = LastError();
        exists = code == ERROR_FILE_EXISTS || code == ERROR_ALREADY_EXISTS;
        return NoFile;
    }
    FILE_ALLOCATION_INFO allocation{};
    allocation.AllocationSize.QuadPart = static_cast<LONGLONG>(bytes);
    if (SetFileInformationByHandle(file, FileAllocationInfo, &allocation, sizeof(allocation)) && SetNativeSize(file, bytes)) return file;
    CloseHandle(file);
    DeleteFileW(path.c_str());
    return NoFile;
}

std::byte* MapNative(NativeFile file, std::uint64_t, bool writable) {
    const auto mapping = CreateFileMappingW(file, nullptr, writable ? PAGE_READWRITE : PAGE_READONLY, 0, 0, nullptr);
    if (!mapping) return nullptr;
    auto* view = MapViewOfFile(mapping, writable ? FILE_MAP_READ | FILE_MAP_WRITE : FILE_MAP_READ, 0, 0, 0);
    CloseHandle(mapping);
    return static_cast<std::byte*>(view);
}

void UnmapNative(std::byte* data, std::uint64_t) {
    UnmapViewOfFile(data);
}

bool FlushNative(NativeFile file, std::byte* data, std::uint64_t bytes) {
    return (bytes == 0 || FlushViewOfFile(data, static_cast<std::size_t>(bytes))) && FlushFileBuffers(file);
}

void ReleaseRead(std::span<const std::byte> bytes) {
    if (!bytes.empty()) VirtualUnlock(const_cast<std::byte*>(bytes.data()), bytes.size());
}

void ReleaseWritten(std::span<const std::byte> bytes) {
    ReleaseRead(bytes);
}

bool RemoveNative(const std::filesystem::path& path, NativeError& error) {
    for (int attempt = 0;; ++attempt) {
        if (DeleteFileW(path.c_str())) return true;
        error = LastError();
        if (IsMissing(error)) return true;
        if ((error != ERROR_SHARING_VIOLATION && error != ERROR_ACCESS_DENIED) || attempt >= SharingAttempts) return false;
        Sleep(SharingDelayMilliseconds);
    }
}

NativeFile OpenNativeLock(const std::filesystem::path& path, bool exclusive, bool& busy, NativeError& error) {
    const DWORD access = exclusive ? GENERIC_READ | GENERIC_WRITE : GENERIC_READ;
    const DWORD share = exclusive ? 0 : FILE_SHARE_READ;
    for (int attempt = 0;; ++attempt) {
        const auto file = CreateFileW(path.c_str(), access, share, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file != NoFile) return file;
        error = LastError();
        busy = error == ERROR_SHARING_VIOLATION;
        if (!busy || !exclusive || attempt >= SharingAttempts) return NoFile;
        Sleep(SharingDelayMilliseconds);
    }
}

Boot CurrentBoot() {
    FILETIME now{};
    GetSystemTimeAsFileTime(&now);
    const auto time = (static_cast<std::uint64_t>(now.dwHighDateTime) << 32u) | now.dwLowDateTime;
    return {time - GetTickCount64() * 10000ull, 1};
}

bool SameBoot(const Boot& left, const Boot& right) {
    constexpr std::uint64_t tolerance = 20ull * 10000000ull;
    const auto distance = left[0] > right[0] ? left[0] - right[0] : right[0] - left[0];
    return left[1] == 1 && right[1] == 1 && distance <= tolerance;
}

std::uint64_t ProcessNumber() {
    return GetCurrentProcessId() / 4;
}

template <typename Visit>
bool ListNames(const std::filesystem::path& directory, NativeError& error, Visit&& visit) {
    WIN32_FIND_DATAW found{};
    const auto search = FindFirstFileW((directory / L"*").c_str(), &found);
    if (search == INVALID_HANDLE_VALUE) {
        error = LastError();
        return error == ERROR_FILE_NOT_FOUND;
    }
    struct Close {
        HANDLE search;
        ~Close() { FindClose(search); }
    } close{search};
    do {
        std::string name;
        for (const auto* c = found.cFileName; *c != 0; ++c) name.push_back(*c < 128 ? static_cast<char>(*c) : '?');
        visit(std::string_view(name));
    } while (FindNextFileW(search, &found));
    error = LastError();
    return error == ERROR_NO_MORE_FILES;
}

#else

using NativeFile = int;
using NativeError = int;
constexpr NativeFile NoFile = -1;

NativeError LastError() {
    return errno;
}

std::string ErrorText(NativeError error) {
    return std::generic_category().message(error);
}

void CloseNative(NativeFile file) {
    close(file);
}

std::filesystem::path NativePath(const std::filesystem::path& path, std::string& error) {
    std::error_code code;
    auto absolute = std::filesystem::absolute(path, code);
    if (!code) return absolute;
    error = "cannot resolve " + Display(path) + ": " + code.message();
    return {};
}

bool IsMissing(NativeError error) {
    return error == ENOENT;
}

bool LockNative(NativeFile file, int operation) {
    int result = 0;
    do result = flock(file, operation | LOCK_NB);
    while (result != 0 && errno == EINTR);
    return result == 0;
}

NativeFile OpenNativeRead(const std::filesystem::path& path) {
    return open(path.c_str(), O_RDONLY | O_CLOEXEC);
}

NativeFile OpenNativeWithoutWriters(const std::filesystem::path& path) {
    const auto file = open(path.c_str(), O_RDWR | O_CLOEXEC);
    if (file < 0) return NoFile;
    if (LockNative(file, LOCK_EX)) return file;
    close(file);
    return NoFile;
}

bool NativeSize(NativeFile file, std::uint64_t& bytes) {
    struct stat info{};
    if (fstat(file, &info) != 0 || info.st_size < 0) return false;
    bytes = static_cast<std::uint64_t>(info.st_size);
    return true;
}

bool SetNativeSize(NativeFile file, std::uint64_t bytes) {
    return ftruncate(file, static_cast<off_t>(bytes)) == 0;
}

bool ReadNative(NativeFile file, std::uint64_t offset, void* destination, std::size_t bytes) {
    auto* out = static_cast<std::byte*>(destination);
    while (bytes != 0) {
        const auto count = pread(file, out, bytes, static_cast<off_t>(offset));
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) return false;
        out += count;
        offset += static_cast<std::uint64_t>(count);
        bytes -= static_cast<std::size_t>(count);
    }
    return true;
}

NativeFile CreateNativeAllocated(const std::filesystem::path& path, std::uint64_t bytes, bool& exists) {
    const auto file = open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (file < 0) {
        exists = errno == EEXIST;
        return NoFile;
    }
    int result = 0;
    do result = posix_fallocate(file, 0, static_cast<off_t>(bytes));
    while (result == EINTR);
    if (result == 0 && LockNative(file, LOCK_EX)) return file;
    close(file);
    unlink(path.c_str());
    return NoFile;
}

std::byte* MapNative(NativeFile file, std::uint64_t bytes, bool writable) {
    auto* view = mmap(nullptr, static_cast<std::size_t>(bytes), writable ? PROT_READ | PROT_WRITE : PROT_READ, MAP_SHARED, file, 0);
    return view == MAP_FAILED ? nullptr : static_cast<std::byte*>(view);
}

void UnmapNative(std::byte* data, std::uint64_t bytes) {
    munmap(data, static_cast<std::size_t>(bytes));
}

bool FlushNative(NativeFile file, std::byte* data, std::uint64_t bytes) {
    return (bytes == 0 || msync(data, static_cast<std::size_t>(bytes), MS_SYNC) == 0) && fsync(file) == 0;
}

void ReleaseRead(std::span<const std::byte> bytes) {
    if (bytes.empty()) return;
    const auto page = static_cast<std::uintptr_t>(sysconf(_SC_PAGESIZE));
    const auto first = reinterpret_cast<std::uintptr_t>(bytes.data());
    const auto begin = first / page * page;
    madvise(reinterpret_cast<void*>(begin), first + bytes.size() - begin, MADV_DONTNEED);
}

void ReleaseWritten(std::span<const std::byte>) {}

bool RemoveNative(const std::filesystem::path& path, NativeError& error) {
    if (unlink(path.c_str()) == 0) return true;
    error = LastError();
    return IsMissing(error);
}

NativeFile OpenNativeLock(const std::filesystem::path& path, bool exclusive, bool& busy, NativeError& error) {
    auto file = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (file < 0 && !exclusive) file = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (file < 0) {
        error = LastError();
        return NoFile;
    }
    if (LockNative(file, exclusive ? LOCK_EX : LOCK_SH)) return file;
    error = LastError();
    busy = error == EWOULDBLOCK;
    close(file);
    return NoFile;
}

Boot CurrentBoot() {
    std::ifstream file("/proc/sys/kernel/random/boot_id");
    std::string text;
    if (!std::getline(file, text)) return {};
    Boot boot{};
    std::size_t digits = 0;
    for (const char c : text) {
        if (c == '-') continue;
        const int digit = HexDigit(c);
        if (digit < 0 || digits >= 32) return {};
        auto& word = boot[digits / 16];
        word = (word << 4u) | static_cast<std::uint64_t>(digit);
        ++digits;
    }
    return digits == 32 ? boot : Boot{};
}

bool SameBoot(const Boot& left, const Boot& right) {
    return left != Boot{} && left == right;
}

std::uint64_t ProcessNumber() {
    return static_cast<std::uint64_t>(getpid());
}

template <typename Visit>
bool ListNames(const std::filesystem::path& directory, NativeError& error, Visit&& visit) {
    auto* stream = opendir(directory.c_str());
    if (!stream) {
        error = LastError();
        return false;
    }
    struct Close {
        DIR* stream;
        ~Close() { closedir(stream); }
    } close{stream};
    for (;;) {
        errno = 0;
        const auto* item = readdir(stream);
        if (!item) break;
        visit(std::string_view(item->d_name));
    }
    error = LastError();
    return error == 0;
}

#endif

class FileHandle {
public:
    explicit FileHandle(NativeFile opened) : file(opened) {}
    ~FileHandle() { Close(); }
    FileHandle(const FileHandle&) = delete;
    FileHandle& operator=(const FileHandle&) = delete;
    [[nodiscard]] bool Valid() const { return file != NoFile; }
    [[nodiscard]] NativeFile Get() const { return file; }
    void Close() {
        if (file != NoFile) CloseNative(std::exchange(file, NoFile));
    }

private:
    NativeFile file;
};

bool RemoveFile(const std::filesystem::path& path, std::string& error) {
    NativeError code{};
    if (RemoveNative(path, code)) return true;
    error = "cannot delete " + Display(path) + ": " + ErrorText(code);
    return false;
}

std::unique_ptr<FileHandle> AcquireLock(const std::filesystem::path& directory, bool exclusive, std::string& error) {
    const auto path = directory / "store.lock";
    bool busy = false;
    NativeError code{};
    auto lock = std::make_unique<FileHandle>(OpenNativeLock(path, exclusive, busy, code));
    if (lock->Valid()) return lock;
    if (!busy) error = "cannot lock " + Display(path) + ": " + ErrorText(code);
    else if (exclusive) error = "the shader cache in " + Display(directory) + " is in use by a running program";
    else error = "the shader cache in " + Display(directory) + " is being compacted";
    return nullptr;
}

struct Listing {
    std::vector<std::uint64_t> indexes;
    std::vector<std::uint64_t> datas;
    std::vector<std::uint64_t> packs;
};

bool List(const std::filesystem::path& directory, Listing& listing, std::string& error) {
    NativeError code{};
    const bool listed = ListNames(directory, code, [&](std::string_view name) {
        if (const auto index = ParseName(name, "journal-", ".index")) listing.indexes.push_back(*index);
        else if (const auto data = ParseName(name, "journal-", ".data")) listing.datas.push_back(*data);
        else if (const auto pack = ParseName(name, "entries-", ".pack")) listing.packs.push_back(*pack);
    });
    if (!listed) {
        error = "cannot list " + Display(directory) + ": " + ErrorText(code);
        return false;
    }
    for (auto* ids : {&listing.indexes, &listing.datas, &listing.packs}) std::sort(ids->begin(), ids->end());
    return true;
}

class MappedFile {
public:
    [[nodiscard]] static std::unique_ptr<MappedFile> Create(const std::filesystem::path& path, std::uint64_t bytes, bool& exists) {
        auto mapped = std::make_unique<MappedFile>(CreateNativeAllocated(path, bytes, exists));
        if (!mapped->file.Valid()) return nullptr;
        mapped->view = MapNative(mapped->file.Get(), bytes, true);
        if (mapped->view) {
            mapped->size = bytes;
            return mapped;
        }
        mapped->file.Close();
        NativeError ignored{};
        (void)RemoveNative(path, ignored);
        return nullptr;
    }

    [[nodiscard]] static std::unique_ptr<MappedFile> OpenRead(const std::filesystem::path& path, bool& missing) {
        auto mapped = std::make_unique<MappedFile>(OpenNativeRead(path));
        if (!mapped->file.Valid()) {
            missing = IsMissing(LastError());
            return nullptr;
        }
        std::uint64_t bytes = 0;
        if (!NativeSize(mapped->file.Get(), bytes) || bytes == 0) return nullptr;
        mapped->view = MapNative(mapped->file.Get(), bytes, false);
        if (!mapped->view) return nullptr;
        mapped->size = bytes;
        mapped->file.Close();
        return mapped;
    }

    explicit MappedFile(NativeFile opened) : file(opened) {}
    ~MappedFile() {
        if (view) UnmapNative(view, size);
    }
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    [[nodiscard]] std::byte* Data() const { return view; }
    [[nodiscard]] std::uint64_t Bytes() const { return size; }
    [[nodiscard]] bool Flush(std::uint64_t bytes) const { return file.Valid() && FlushNative(file.Get(), view, bytes); }
    void Finish([[maybe_unused]] std::uint64_t usedBytes) {
#ifndef _WIN32
        if (usedBytes < size) (void)SetNativeSize(file.Get(), usedBytes);
#endif
        file.Close();
    }

private:
    FileHandle file;
    std::byte* view = nullptr;
    std::uint64_t size = 0;
};

struct Segment {
    std::uint64_t id = 0;
    std::unique_ptr<MappedFile> data;
    std::unique_ptr<MappedFile> index;
    std::uint64_t usedBytes = 0;
    std::uint64_t usedRecords = 0;
    std::uint64_t recordCapacity = 0;
    std::atomic<std::uint64_t> pending{0};
    bool verifyModules = false;

    [[nodiscard]] IndexHeader& Header() const { return *reinterpret_cast<IndexHeader*>(index->Data()); }
    [[nodiscard]] IndexRecord& Record(std::uint64_t at) const { return reinterpret_cast<IndexRecord*>(index->Data() + sizeof(IndexHeader))[at]; }
    [[nodiscard]] std::span<const std::byte> View(std::uint64_t at, std::uint64_t bytes) const {
        if (bytes == 0) return {};
        return {data->Data() + at, static_cast<std::size_t>(bytes)};
    }

    [[nodiscard]] bool Seal() {
        if (!data->Flush(usedBytes) || !index->Flush(index->Bytes())) return false;
        std::atomic_ref(Header().sealed).store(SealedMark, std::memory_order_release);
        (void)index->Flush(sizeof(IndexHeader));
        data->Finish(usedBytes);
        index->Finish(index->Bytes());
        return true;
    }
};

struct Placement {
    std::uint64_t metaAt = 0;
    std::uint64_t moduleAt = 0;
    std::uint64_t end = 0;
};

Placement Place(std::uint64_t used, std::uint64_t metaBytes, std::uint64_t moduleBytes) {
    Placement placement;
    placement.metaAt = AlignUp(used, MetaAlignment);
    placement.end = placement.metaAt + metaBytes;
    if (moduleBytes == 0) return placement;
    placement.moduleAt = AlignUp(placement.end, ModuleAlignment);
    placement.end = placement.moduleAt + moduleBytes;
    return placement;
}

class JournalEntry final : public ModuleSource {
public:
    JournalEntry() = default;
    JournalEntry(std::shared_ptr<const Segment> owner, const IndexRecord& source) : segment(std::move(owner)), record(source) {}

    void Commit(std::shared_ptr<const Segment> owner, const IndexRecord& source) {
        segment = std::move(owner);
        record = source;
        verdict.store(Verdict::Good, std::memory_order_relaxed);
    }

    [[nodiscard]] std::size_t Bytes() const override { return static_cast<std::size_t>(record.moduleBytes); }
    [[nodiscard]] bool Mapped() const override { return true; }
    [[nodiscard]] ModuleView Load() const override { return {segment, Module()}; }
    [[nodiscard]] std::span<const std::byte> Meta() const { return segment->View(record.metaAt, record.metaBytes); }
    [[nodiscard]] std::span<const std::byte> Module() const { return segment->View(record.moduleAt, record.moduleBytes); }
    [[nodiscard]] const IndexRecord& Record() const { return record; }
    [[nodiscard]] const std::shared_ptr<const Segment>& Owner() const { return segment; }

    [[nodiscard]] bool Verify(bool withModule) const {
        if (ContentHash(Meta()) != record.metaHash) return false;
        if (!withModule || record.moduleBytes == 0) return true;
        const auto module = Module();
        const bool good = ContentHash(module) == record.moduleHash;
        ReleaseRead(module);
        return good;
    }

    [[nodiscard]] bool Usable() const {
        const auto known = verdict.load(std::memory_order_acquire);
        if (known != Verdict::Unknown) return known == Verdict::Good;
        const bool good = Verify(segment->verifyModules);
        verdict.store(good ? Verdict::Good : Verdict::Bad, std::memory_order_release);
        return good;
    }

private:
    enum class Verdict : std::uint8_t { Unknown, Good, Bad };
    std::shared_ptr<const Segment> segment;
    IndexRecord record;
    mutable std::atomic<Verdict> verdict{Verdict::Unknown};
};

struct IndexContents {
    std::vector<IndexRecord> records;
    std::uint64_t usedBytes = 0;
    bool trusted = false;
};

std::optional<IndexContents> ReadIndex(const std::filesystem::path& path, std::uint64_t id, const Boot& boot) {
    const FileHandle file(OpenNativeRead(path));
    std::uint64_t bytes = 0;
    IndexHeader header;
    if (!file.Valid() || !NativeSize(file.Get(), bytes) || bytes < sizeof(header) || !ReadNative(file.Get(), 0, &header, sizeof(header))) return std::nullopt;
    if (header.magic != IndexMagic || header.version != IndexVersion || header.headerBytes != sizeof(IndexHeader) || header.recordBytes != sizeof(IndexRecord) || header.segment != id) return std::nullopt;
    if (header.recordCapacity > (bytes - sizeof(IndexHeader)) / sizeof(IndexRecord)) return std::nullopt;
    IndexContents contents;
    contents.trusted = header.sealed == SealedMark || SameBoot(header.boot, boot);
    const auto count = contents.trusted ? std::min<std::uint64_t>(header.reservedRecords, header.recordCapacity) : header.recordCapacity;
    contents.records.resize(static_cast<std::size_t>(count));
    if (count != 0 && !ReadNative(file.Get(), sizeof(IndexHeader), contents.records.data(), contents.records.size() * sizeof(IndexRecord))) return std::nullopt;
    std::erase_if(contents.records, [id](const IndexRecord& record) { return record.commit == 0 || record.segment != id || record.commit != CommitWord(record); });
    for (const auto& record : contents.records) contents.usedBytes = std::max({contents.usedBytes, record.metaAt + record.metaBytes, record.moduleAt + record.moduleBytes});
    return contents;
}

void TrimAbandonedTail(const std::filesystem::path& directory, std::uint64_t id, const Boot& boot, IndexContents& contents) {
    const auto path = DataPath(directory, id);
    std::uint64_t bytes = 0;
    {
        const FileHandle reader(OpenNativeRead(path));
        if (!reader.Valid() || !NativeSize(reader.Get(), bytes)) return;
    }
    if (bytes < contents.usedBytes + TrimSlackBytes) return;
    const FileHandle file(OpenNativeWithoutWriters(path));
    if (!file.Valid()) return;
    auto current = ReadIndex(IndexPath(directory, id), id, boot);
    if (!current) return;
    contents = std::move(*current);
    if (contents.usedBytes < bytes) (void)SetNativeSize(file.Get(), contents.usedBytes);
}

enum class SegmentStatus { Loaded, Empty, WithoutData, Unreadable };

struct LoadedSegment {
    SegmentStatus status = SegmentStatus::Unreadable;
    std::shared_ptr<Segment> segment;
    std::vector<IndexRecord> records;
    std::uint64_t lost = 0;
};

LoadedSegment LoadSegment(const std::filesystem::path& directory, std::uint64_t id, const Boot& boot, bool trim) {
    LoadedSegment loaded;
    auto contents = ReadIndex(IndexPath(directory, id), id, boot);
    if (!contents) return loaded;
    if (trim) TrimAbandonedTail(directory, id, boot, *contents);
    loaded.records = std::move(contents->records);
    if (loaded.records.empty()) {
        loaded.status = SegmentStatus::Empty;
        return loaded;
    }
    auto segment = std::make_shared<Segment>();
    segment->id = id;
    segment->usedBytes = contents->usedBytes;
    segment->verifyModules = !contents->trusted;
    if (segment->usedBytes != 0) {
        bool missing = false;
        segment->data = MappedFile::OpenRead(DataPath(directory, id), missing);
        if (!segment->data) {
            loaded.status = missing ? SegmentStatus::WithoutData : SegmentStatus::Unreadable;
            loaded.lost = loaded.records.size();
            loaded.records.clear();
            return loaded;
        }
        loaded.lost = std::erase_if(loaded.records, [bytes = segment->data->Bytes()](const IndexRecord& record) {
            return !InFile(record.metaAt, record.metaBytes, bytes) || !InFile(record.moduleAt, record.moduleBytes, bytes);
        });
    }
    loaded.segment = std::move(segment);
    loaded.status = SegmentStatus::Loaded;
    return loaded;
}

struct HeldModules {
    std::atomic<std::uint64_t> count{0};
    std::atomic<std::uint64_t> bytes{0};
};

struct DecodedBuffer {
    explicit DecodedBuffer(std::uint64_t size, std::shared_ptr<HeldModules> counted = nullptr) : bytes(static_cast<std::size_t>(size)), data(new std::byte[bytes]), held(std::move(counted)) {
        if (!held) return;
        held->count.fetch_add(1, std::memory_order_relaxed);
        held->bytes.fetch_add(bytes, std::memory_order_relaxed);
    }
    ~DecodedBuffer() {
        if (!held) return;
        held->count.fetch_sub(1, std::memory_order_relaxed);
        held->bytes.fetch_sub(bytes, std::memory_order_relaxed);
    }
    DecodedBuffer(const DecodedBuffer&) = delete;
    DecodedBuffer& operator=(const DecodedBuffer&) = delete;
    [[nodiscard]] std::span<std::byte> Span() const { return {data.get(), bytes}; }
    std::size_t bytes;
    std::unique_ptr<std::byte[]> data;
    std::shared_ptr<HeldModules> held;
};

class BaseCache {
public:
    [[nodiscard]] std::shared_ptr<const DecodedBase> Get(const PackReader& reader, std::uint32_t blob, Decompressor& decompressor) {
        const auto slot = SlotOf(reader, blob, true);
        std::lock_guard decoding(slot->mutex);
        if (!slot->base) slot->base = reader.ReadBase(blob, decompressor);
        return slot->base;
    }

    [[nodiscard]] std::shared_ptr<const DecodedBase> Peek(const PackReader& reader, std::uint32_t blob) {
        const auto slot = SlotOf(reader, blob, false);
        if (!slot) return nullptr;
        std::lock_guard decoding(slot->mutex);
        return slot->base;
    }

    void Trim() {
        std::vector<std::shared_ptr<Slot>> dropped;
        std::lock_guard lock(mutex);
        const auto idle = std::stable_partition(recent.begin(), recent.end(), [](const auto& slot) { return slot->used; });
        dropped.assign(std::make_move_iterator(idle), std::make_move_iterator(recent.end()));
        recent.erase(idle, recent.end());
        for (const auto& slot : recent) slot->used = false;
    }

private:
    struct Slot {
        const PackReader* pack = nullptr;
        bool used = true;
        std::uint32_t blob = NoBlob;
        std::mutex mutex;
        std::shared_ptr<const DecodedBase> base;
    };

    std::shared_ptr<Slot> SlotOf(const PackReader& pack, std::uint32_t blob, bool create) {
        std::shared_ptr<Slot> dropped;
        std::lock_guard lock(mutex);
        const auto found = std::find_if(recent.begin(), recent.end(), [&](const auto& slot) { return slot->pack == &pack && slot->blob == blob; });
        if (found != recent.end()) {
            std::rotate(recent.begin(), found, found + 1);
            recent.front()->used = true;
            return recent.front();
        }
        if (!create) return nullptr;
        auto slot = std::make_shared<Slot>();
        slot->pack = &pack;
        slot->blob = blob;
        if (recent.size() >= RetainedBases) {
            dropped = std::move(recent.back());
            recent.pop_back();
        }
        recent.insert(recent.begin(), slot);
        return slot;
    }

    std::mutex mutex;
    std::vector<std::shared_ptr<Slot>> recent;
};

class DecoderPool {
public:
    [[nodiscard]] bool Read(const PackReader& reader, std::uint32_t blob, std::span<std::byte> out) {
        const auto info = reader.Blob(blob);
        const bool module = info.kind == BlobKind::Module;
        auto decoder = Take();
        if (module) decoder->UseBase(info.baseBlob != NoBlob ? bases.Get(reader, info.baseBlob, *decoder) : bases.Peek(reader, blob));
        const bool read = reader.ReadBlob(blob, out, *decoder);
        if (module) decoder->ReleaseBuffers();
        Return(std::move(decoder));
        return read;
    }

    void Trim() {
        {
            std::vector<std::unique_ptr<Decompressor>> dropped;
            std::lock_guard lock(mutex);
            const auto end = idle.begin() + static_cast<std::ptrdiff_t>(untouched);
            dropped.assign(std::make_move_iterator(idle.begin()), std::make_move_iterator(end));
            idle.erase(idle.begin(), end);
            untouched = idle.size();
        }
        bases.Trim();
        TrimSpirvBuffers();
    }

    void Report() {
        const auto bytes = held->bytes.load(std::memory_order_relaxed);
        auto last = reported.load(std::memory_order_relaxed);
        if ((bytes > last ? bytes - last : last - bytes) < ReportStep || !reported.compare_exchange_strong(last, bytes, std::memory_order_relaxed)) return;
        std::fprintf(stderr, "[shader-disk-cache] modules decoded from packs: %llu held (%.1f MiB), %llu decoded in total (%.1f MiB)\n",
                     static_cast<unsigned long long>(held->count.load(std::memory_order_relaxed)), static_cast<double>(bytes) / (1024.0 * 1024.0),
                     static_cast<unsigned long long>(modulesDecoded.load(std::memory_order_relaxed)), static_cast<double>(modulesDecodedBytes.load(std::memory_order_relaxed)) / (1024.0 * 1024.0));
    }

    const std::shared_ptr<HeldModules> held = std::make_shared<HeldModules>();
    std::atomic<std::uint64_t> modulesDecoded{0};
    std::atomic<std::uint64_t> modulesDecodedBytes{0};

private:
    static constexpr std::uint64_t ReportStep = 16ull << 20u;

    std::unique_ptr<Decompressor> Take() {
        {
            std::lock_guard lock(mutex);
            if (!idle.empty()) {
                auto decoder = std::move(idle.back());
                idle.pop_back();
                untouched = std::min(untouched, idle.size());
                return decoder;
            }
        }
        return std::make_unique<Decompressor>();
    }

    void Return(std::unique_ptr<Decompressor> decoder) {
        std::lock_guard lock(mutex);
        idle.push_back(std::move(decoder));
    }

    BaseCache bases;
    std::mutex mutex;
    std::vector<std::unique_ptr<Decompressor>> idle;
    std::size_t untouched = 0;
    std::atomic<std::uint64_t> reported{0};
};

class PackFile : public std::enable_shared_from_this<PackFile> {
public:
    PackFile(const std::filesystem::path& file, std::shared_ptr<DecoderPool> pool) : path(file), reader(file), decoders(std::move(pool)) {}

    [[nodiscard]] const PackReader& Reader() const { return reader; }

    [[nodiscard]] const EntryRecord* Find(const Hash128& name) const {
        const auto* record = reader.Find(name);
        if (!record || record->moduleBlob == NoBlob || !anyDamaged.load(std::memory_order_acquire)) return record;
        std::lock_guard lock(mutex);
        return damaged.contains(record->moduleBlob) ? nullptr : record;
    }

    [[nodiscard]] bool Holds(const EntryRecord& record, const IndexRecord& wanted) const {
        const auto meta = reader.Blob(record.metaBlob);
        if (record.moduleOffset != wanted.moduleOffset || meta.rawBytes != wanted.metaBytes || meta.rawHash != wanted.metaHash) return false;
        if (record.moduleBlob == NoBlob) return wanted.moduleBytes == 0;
        const auto module = reader.Blob(record.moduleBlob);
        return module.rawBytes == wanted.moduleBytes && (wanted.moduleBytes == 0 || module.rawHash == wanted.moduleHash);
    }

    [[nodiscard]] bool Fill(const EntryRecord& record, StoredEntry& entry);

    [[nodiscard]] std::shared_ptr<const DecodedBuffer> LoadModule(std::uint32_t blob) {
        const auto slot = SlotOf(blob);
        std::lock_guard decoding(slot->mutex);
        if (auto alive = slot->buffer.lock()) return alive;
        auto buffer = std::make_shared<DecodedBuffer>(reader.Blob(blob).rawBytes, decoders->held);
        if (!decoders->Read(reader, blob, buffer->Span())) {
            MarkDamaged(blob);
            throw std::runtime_error("cannot decode module " + std::to_string(blob) + " of " + Display(path));
        }
        decoders->modulesDecoded.fetch_add(1, std::memory_order_relaxed);
        decoders->modulesDecodedBytes.fetch_add(buffer->bytes, std::memory_order_relaxed);
        slot->buffer = buffer;
        return buffer;
    }

private:
    struct Slot {
        std::mutex mutex;
        std::weak_ptr<const DecodedBuffer> buffer;
    };

    std::shared_ptr<Slot> SlotOf(std::uint32_t blob) {
        std::lock_guard lock(mutex);
        auto& slot = slots[blob];
        if (!slot) slot = std::make_shared<Slot>();
        return slot;
    }

    void MarkDamaged(std::uint32_t blob) {
        std::lock_guard lock(mutex);
        damaged.insert(blob);
        anyDamaged.store(true, std::memory_order_release);
    }

    std::filesystem::path path;
    PackReader reader;
    std::shared_ptr<DecoderPool> decoders;
    mutable std::mutex mutex;
    std::unordered_map<std::uint32_t, std::shared_ptr<Slot>> slots;
    std::unordered_set<std::uint32_t> damaged;
    std::atomic<bool> anyDamaged{false};
};

class PackModule final : public ModuleSource {
public:
    PackModule(std::shared_ptr<PackFile> owner, std::uint32_t id, std::uint64_t size) : pack(std::move(owner)), blob(id), bytes(static_cast<std::size_t>(size)) {}
    [[nodiscard]] std::size_t Bytes() const override { return bytes; }
    [[nodiscard]] bool Mapped() const override { return false; }
    [[nodiscard]] ModuleView Load() const override {
        auto buffer = pack->LoadModule(blob);
        const std::span<const std::byte> view = buffer->Span();
        return {std::move(buffer), view};
    }

private:
    std::shared_ptr<PackFile> pack;
    std::uint32_t blob;
    std::size_t bytes;
};

bool PackFile::Fill(const EntryRecord& record, StoredEntry& entry) {
    auto meta = std::make_shared<DecodedBuffer>(reader.Blob(record.metaBlob).rawBytes);
    if (!decoders->Read(reader, record.metaBlob, meta->Span())) return false;
    std::shared_ptr<const ModuleSource> module;
    const auto moduleBytes = record.moduleBlob != NoBlob ? reader.Blob(record.moduleBlob).rawBytes : 0;
    if (moduleBytes != 0) module = std::make_shared<PackModule>(shared_from_this(), record.moduleBlob, moduleBytes);
    entry.meta = meta->Span();
    entry.metaOwner = std::move(meta);
    entry.moduleOffset = record.moduleOffset;
    entry.module = std::move(module);
    return true;
}

void FillFromJournal(const std::shared_ptr<const JournalEntry>& found, StoredEntry& entry) {
    entry.metaOwner = found->Owner();
    entry.meta = found->Meta();
    entry.moduleOffset = found->Record().moduleOffset;
    if (found->Bytes() != 0) entry.module = found;
    else entry.module.reset();
}

struct NameHash {
    std::size_t operator()(const Hash128& name) const noexcept { return static_cast<std::size_t>((name[0] ^ std::rotl(name[1], 32)) * 0x9e3779b97f4a7c15ull); }
};

class JournalMap {
public:
    [[nodiscard]] std::shared_ptr<const JournalEntry> Find(const Hash128& name) const {
        const auto& shard = shards[ShardOf(name)];
        std::lock_guard lock(shard.mutex);
        const auto it = shard.entries.find(name);
        return it == shard.entries.end() ? nullptr : it->second;
    }

    void Insert(std::shared_ptr<const JournalEntry> entry) {
        auto& shard = shards[ShardOf(entry->Record().name)];
        std::lock_guard lock(shard.mutex);
        auto& stored = shard.entries[entry->Record().name];
        if (!stored) count.fetch_add(1, std::memory_order_relaxed);
        else if (stored->Record().order > entry->Record().order) return;
        const bool hadModule = stored && stored->Bytes() != 0;
        const bool hasModule = entry->Bytes() != 0;
        if (hasModule && !hadModule) modules.fetch_add(1, std::memory_order_relaxed);
        if (hadModule && !hasModule) modules.fetch_sub(1, std::memory_order_relaxed);
        stored.swap(entry);
    }

    [[nodiscard]] std::uint64_t Count() const { return count.load(std::memory_order_relaxed); }
    [[nodiscard]] std::uint64_t Modules() const { return modules.load(std::memory_order_relaxed); }

private:
    struct alignas(64) Shard {
        mutable std::mutex mutex;
        std::unordered_map<Hash128, std::shared_ptr<const JournalEntry>, NameHash> entries;
    };
    static std::size_t ShardOf(const Hash128& name) { return NameHash{}(name) >> 32u & (ShardCount - 1); }
    static_assert(std::has_single_bit(ShardCount));
    std::array<Shard, ShardCount> shards;
    std::atomic<std::uint64_t> count{0};
    std::atomic<std::uint64_t> modules{0};
};

struct Reservation {
    std::shared_ptr<Segment> segment;
    std::uint64_t record = 0;
    std::uint64_t order = 0;
    Placement placement;
    Reservation() = default;
    Reservation(const Reservation&) = delete;
    Reservation& operator=(const Reservation&) = delete;
    ~Reservation() {
        if (segment) segment->pending.fetch_sub(1, std::memory_order_release);
    }
};

class JournalWriter {
public:
    void Open(const std::filesystem::path& folder, const Boot& currentBoot, std::uint64_t bytes, std::uint64_t newestSegment, std::uint64_t newestOrder) {
        directory = folder;
        boot = currentBoot;
        segmentBytes = AlignUp(std::clamp(bytes, MinSegmentBytes, MaxSegmentBytes), MinSegmentBytes);
        lastSegment = newestSegment;
        lastOrder = newestOrder;
    }

    [[nodiscard]] bool Reserve(std::uint64_t metaBytes, std::uint64_t moduleBytes, Reservation& reservation) {
        std::lock_guard lock(mutex);
        filled.reserve(filled.size() + 1);
        const auto alone = Place(0, metaBytes, moduleBytes).end;
        std::shared_ptr<Segment> segment;
        if (alone > segmentBytes) {
            segment = CreateSegment(alone, 1);
            if (!segment) return false;
            filled.push_back(segment);
        } else {
            if (!active || active->usedRecords >= active->recordCapacity || Place(active->usedBytes, metaBytes, moduleBytes).end > active->data->Bytes()) {
                auto next = CreateSegment(segmentBytes, std::clamp(segmentBytes / BytesPerIndexRecord, MinIndexRecords, MaxIndexRecords));
                if (!next) return false;
                if (active) filled.push_back(std::move(active));
                active = std::move(next);
            }
            segment = active;
        }
        reservation.placement = Place(segment->usedBytes, metaBytes, moduleBytes);
        reservation.record = segment->usedRecords++;
        reservation.order = lastOrder = std::max(lastOrder + 1, WallClockMicroseconds());
        journalBytes.fetch_add(reservation.placement.end - segment->usedBytes, std::memory_order_relaxed);
        segment->usedBytes = reservation.placement.end;
        std::atomic_ref(segment->Header().reservedRecords).store(segment->usedRecords, std::memory_order_release);
        segment->pending.fetch_add(1, std::memory_order_relaxed);
        reservation.segment = std::move(segment);
        return true;
    }

    void Retire() {
        std::lock_guard lock(mutex);
        if (!active) return;
        filled.push_back(active);
        active.reset();
    }

    void SealFilled() {
        std::lock_guard sealing(sealMutex);
        std::vector<std::shared_ptr<Segment>> ready;
        {
            std::lock_guard lock(mutex);
            for (const auto& segment : filled)
                if (segment->pending.load(std::memory_order_acquire) == 0) ready.push_back(segment);
        }
        for (const auto& segment : ready) {
            if (!segment->Seal()) continue;
            std::lock_guard lock(mutex);
            std::erase(filled, segment);
        }
    }

    std::atomic<std::uint64_t> segments{0};
    std::atomic<std::uint64_t> journalBytes{0};

private:
    std::shared_ptr<Segment> CreateSegment(std::uint64_t bytes, std::uint64_t records) {
        const auto now = std::chrono::steady_clock::now();
        if (createDelay.count() != 0 && now < nextCreate) return nullptr;
        auto segment = TryCreate(bytes, records);
        if (segment) {
            createDelay = std::chrono::seconds{0};
            segments.fetch_add(1, std::memory_order_relaxed);
        } else {
            createDelay = createDelay.count() == 0 ? FirstCreateDelay : std::min(createDelay * 2, LongestCreateDelay);
            nextCreate = now + createDelay;
        }
        return segment;
    }

    std::shared_ptr<Segment> TryCreate(std::uint64_t bytes, std::uint64_t records) {
        const auto milliseconds = WallClockMicroseconds() / 1000;
        const auto wanted = (milliseconds << 20u) | ((ProcessNumber() & 0x3fffu) << 6u) | (++serial & 0x3fu);
        auto segment = std::make_shared<Segment>();
        segment->id = std::max(wanted, lastSegment + 1);
        segment->recordCapacity = records;
        for (int attempt = 0; attempt < CreateAttempts; ++attempt, ++segment->id) {
            bool exists = false;
            segment->data = MappedFile::Create(DataPath(directory, segment->id), bytes, exists);
            if (segment->data) break;
            if (!exists) return nullptr;
        }
        if (!segment->data) return nullptr;
        lastSegment = segment->id;
        bool exists = false;
        segment->index = MappedFile::Create(IndexPath(directory, segment->id), sizeof(IndexHeader) + records * sizeof(IndexRecord), exists);
        if (!segment->index) {
            segment->data.reset();
            NativeError ignored{};
            (void)RemoveNative(DataPath(directory, segment->id), ignored);
            return nullptr;
        }
        IndexHeader header;
        header.version = IndexVersion;
        header.headerBytes = sizeof(IndexHeader);
        header.recordBytes = sizeof(IndexRecord);
        header.recordCapacity = static_cast<std::uint32_t>(records);
        header.dataBytes = bytes;
        header.segment = segment->id;
        header.boot = boot;
        std::memcpy(segment->index->Data(), &header, sizeof(header));
        std::atomic_ref(*reinterpret_cast<std::uint64_t*>(segment->index->Data())).store(std::bit_cast<std::uint64_t>(IndexMagic), std::memory_order_release);
        return segment;
    }

    std::filesystem::path directory;
    Boot boot{};
    std::uint64_t segmentBytes = 0;
    std::mutex mutex;
    std::mutex sealMutex;
    std::shared_ptr<Segment> active;
    std::vector<std::shared_ptr<Segment>> filled;
    std::uint64_t lastSegment = 0;
    std::uint64_t lastOrder = 0;
    std::uint64_t serial = 0;
    std::chrono::seconds createDelay{0};
    std::chrono::steady_clock::time_point nextCreate{};
};

}

struct EntryStore::State {
    std::filesystem::path directory;
    std::unique_ptr<FileHandle> lock;
    std::shared_ptr<DecoderPool> decoders = std::make_shared<DecoderPool>();
    std::vector<std::shared_ptr<PackFile>> packs;
    JournalMap journal;
    JournalWriter writer;
    std::uint64_t packEntries = 0;
    std::uint64_t packModules = 0;
    std::uint64_t packBytes = 0;
    std::uint64_t rejectedFiles = 0;

    bool Open(const std::filesystem::path& folder, const EntryStoreOptions& options, std::string& error) {
        directory = NativePath(folder, error);
        if (directory.empty()) return false;
        std::error_code created;
        std::filesystem::create_directories(directory, created);
        if (created) {
            error = "cannot create " + Display(directory) + ": " + created.message();
            return false;
        }
        lock = AcquireLock(directory, false, error);
        Listing listing;
        if (!lock || !List(directory, listing, error)) return false;
        for (auto id = listing.packs.rbegin(); id != listing.packs.rend(); ++id) OpenPack(*id);
        const auto boot = CurrentBoot();
        std::uint64_t newestOrder = 0;
        for (const auto id : listing.indexes) OpenSegment(id, boot, newestOrder);
        std::uint64_t newestSegment = 0;
        for (const auto* ids : {&listing.indexes, &listing.datas})
            if (!ids->empty()) newestSegment = std::max(newestSegment, ids->back());
        writer.Open(directory, boot, options.segmentBytes, newestSegment, newestOrder);
        return true;
    }

    void OpenPack(std::uint64_t id) {
        auto pack = std::make_shared<PackFile>(directory / PackName(id), decoders);
        if (!pack->Reader().Valid()) {
            ++rejectedFiles;
            return;
        }
        packEntries += pack->Reader().Entries().size();
        packModules += static_cast<std::uint64_t>(std::ranges::count_if(pack->Reader().Entries(), [](const EntryRecord& record) { return record.moduleBlob != NoBlob; }));
        packBytes += pack->Reader().FileBytes();
        packs.push_back(std::move(pack));
    }

    void OpenSegment(std::uint64_t id, const Boot& boot, std::uint64_t& newestOrder) {
        const auto loaded = LoadSegment(directory, id, boot, true);
        if (loaded.status == SegmentStatus::Unreadable || loaded.status == SegmentStatus::WithoutData) ++rejectedFiles;
        if (loaded.status != SegmentStatus::Loaded) return;
        for (const auto& record : loaded.records) {
            newestOrder = std::max(newestOrder, record.order);
            journal.Insert(std::make_shared<JournalEntry>(loaded.segment, record));
        }
        writer.segments.fetch_add(1, std::memory_order_relaxed);
        writer.journalBytes.fetch_add(loaded.segment->usedBytes, std::memory_order_relaxed);
    }

    [[nodiscard]] bool Find(const Hash128& name, StoredEntry& entry) const {
        if (const auto found = journal.Find(name); found && found->Usable()) {
            FillFromJournal(found, entry);
            return true;
        }
        for (const auto& pack : packs)
            if (const auto* record = pack->Find(name); record && pack->Fill(*record, entry)) return true;
        return false;
    }

    [[nodiscard]] bool FindIdentical(const IndexRecord& wanted, StoredEntry& entry) const {
        if (const auto found = journal.Find(wanted.name); found && found->Usable()) {
            const auto& record = found->Record();
            if (record.moduleOffset != wanted.moduleOffset || record.metaBytes != wanted.metaBytes || record.moduleBytes != wanted.moduleBytes || record.metaHash != wanted.metaHash || record.moduleHash != wanted.moduleHash) return false;
            FillFromJournal(found, entry);
            return true;
        }
        for (const auto& pack : packs)
            if (const auto* record = pack->Find(wanted.name)) return pack->Holds(*record, wanted) && pack->Fill(*record, entry);
        return false;
    }

    [[nodiscard]] bool Append(const EntryParts& parts, StoredEntry& entry) {
        IndexRecord record;
        record.name = parts.name;
        record.metaBytes = parts.meta.size();
        record.moduleBytes = parts.module.size();
        record.moduleOffset = parts.moduleOffset;
        record.metaHash = ContentHash(parts.meta);
        if (!parts.module.empty()) record.moduleHash = ContentHash(parts.module);
        if (FindIdentical(record, entry)) return true;

        auto appended = std::make_shared<JournalEntry>();
        Reservation reservation;
        if (!writer.Reserve(record.metaBytes, record.moduleBytes, reservation)) return false;
        const auto& segment = *reservation.segment;
        record.metaAt = reservation.placement.metaAt;
        record.moduleAt = reservation.placement.moduleAt;
        record.order = reservation.order;
        record.segment = segment.id;
        auto* data = segment.data->Data();
        if (!parts.meta.empty()) std::memcpy(data + record.metaAt, parts.meta.data(), parts.meta.size());
        if (!parts.module.empty()) std::memcpy(data + record.moduleAt, parts.module.data(), parts.module.size());
        ReleaseWritten({data + record.metaAt, static_cast<std::size_t>(reservation.placement.end - record.metaAt)});

        const auto commit = CommitWord(record);
        auto& stored = segment.Record(reservation.record);
        std::memcpy(static_cast<void*>(&stored), &record, offsetof(IndexRecord, commit));
        std::atomic_ref(stored.commit).store(commit, std::memory_order_release);
        record.commit = commit;

        appended->Commit(reservation.segment, record);
        FillFromJournal(appended, entry);
        journal.Insert(std::move(appended));
        return true;
    }
};

EntryStore::EntryStore() : state(std::make_unique<State>()) {}

EntryStore::~EntryStore() = default;

std::unique_ptr<EntryStore> EntryStore::Open(const std::filesystem::path& directory, const EntryStoreOptions& options, std::string& error) {
    try {
        std::unique_ptr<EntryStore> store(new EntryStore());
        if (store->state->Open(directory, options, error)) return store;
    } catch (const std::exception& exception) {
        error = exception.what();
    }
    return nullptr;
}

bool EntryStore::Find(const Hash128& name, StoredEntry& entry) const {
    return state->Find(name, entry);
}

bool EntryStore::Append(const EntryParts& parts, StoredEntry& entry) {
    try {
        return state->Append(parts, entry);
    } catch (const std::bad_alloc&) {
        return false;
    }
}

void EntryStore::FlushFilledSegments() {
    state->writer.SealFilled();
    state->decoders->Trim();
    state->decoders->Report();
}

void EntryStore::Seal() {
    state->writer.Retire();
    state->writer.SealFilled();
}

EntryStoreStats EntryStore::Stats() const {
    EntryStoreStats stats;
    stats.journalEntries = state->journal.Count();
    stats.journalModules = state->journal.Modules();
    stats.journalSegments = state->writer.segments.load(std::memory_order_relaxed);
    stats.journalBytes = state->writer.journalBytes.load(std::memory_order_relaxed);
    stats.packs = state->packs.size();
    stats.packEntries = state->packEntries;
    stats.packModules = state->packModules;
    stats.packBytes = state->packBytes;
    stats.rejectedFiles = state->rejectedFiles;
    stats.modulesDecoded = state->decoders->modulesDecoded.load(std::memory_order_relaxed);
    stats.modulesDecodedBytes = state->decoders->modulesDecodedBytes.load(std::memory_order_relaxed);
    return stats;
}

struct JournalSnapshot::State {
    std::filesystem::path given;
    std::filesystem::path directory;
    std::unique_ptr<FileHandle> lock;
    std::vector<std::uint64_t> removable;
    std::vector<std::shared_ptr<const Segment>> segments;
    std::vector<EntryParts> entries;
    std::uint64_t bytes = 0;
    std::uint64_t dropped = 0;

    bool Open(const std::filesystem::path& folder, std::string& error) {
        given = folder;
        directory = NativePath(folder, error);
        if (directory.empty()) return false;
        lock = AcquireLock(directory, true, error);
        Listing listing;
        if (!lock || !List(directory, listing, error)) return false;

        const auto boot = CurrentBoot();
        std::unordered_map<Hash128, std::shared_ptr<const JournalEntry>, NameHash> newest;
        for (const auto id : listing.indexes) {
            auto loaded = LoadSegment(directory, id, boot, false);
            dropped += loaded.lost;
            if (loaded.status == SegmentStatus::Unreadable) continue;
            removable.push_back(id);
            if (loaded.status != SegmentStatus::Loaded) continue;
            for (const auto& record : loaded.records) {
                auto& stored = newest[record.name];
                if (!stored || stored->Record().order <= record.order) stored = std::make_shared<JournalEntry>(loaded.segment, record);
            }
            segments.push_back(std::move(loaded.segment));
        }
        for (const auto id : listing.datas)
            if (!std::binary_search(listing.indexes.begin(), listing.indexes.end(), id)) removable.push_back(id);
        std::sort(removable.begin(), removable.end());

        std::vector<std::shared_ptr<const JournalEntry>> ordered;
        ordered.reserve(newest.size());
        for (const auto& [name, entry] : newest) ordered.push_back(entry);
        std::sort(ordered.begin(), ordered.end(), [](const auto& left, const auto& right) {
            return std::pair(left->Record().segment, left->Record().metaAt) < std::pair(right->Record().segment, right->Record().metaAt);
        });
        entries.reserve(ordered.size());
        for (const auto& entry : ordered) {
            const bool good = entry->Verify(true);
            ReleaseRead(entry->Meta());
            if (!good) {
                ++dropped;
                continue;
            }
            const auto& record = entry->Record();
            entries.push_back({record.name, entry->Meta(), entry->Module(), record.moduleOffset});
            bytes += record.metaBytes + record.moduleBytes;
        }
        std::sort(entries.begin(), entries.end(), [](const EntryParts& left, const EntryParts& right) { return left.name < right.name; });
        return true;
    }

    std::filesystem::path NextPackPath() const {
        Listing listing;
        std::string error;
        if (!List(directory, listing, error)) throw std::runtime_error(error);
        const auto newest = listing.packs.empty() ? 0 : listing.packs.back();
        if (newest == std::numeric_limits<std::uint64_t>::max()) throw std::runtime_error("no pack name sorts after " + PackName(newest));
        const auto name = PackName(newest + 1);
        constexpr std::size_t longestPlainPath = 240;
        return (directory / name).native().size() < longestPlainPath ? given / name : directory / name;
    }

    bool Remove(std::string& error) {
        entries.clear();
        segments.clear();
        bytes = 0;
        while (!removable.empty()) {
            const auto id = removable.front();
            if (!RemoveFile(IndexPath(directory, id), error) || !RemoveFile(DataPath(directory, id), error)) return false;
            removable.erase(removable.begin());
        }
        return true;
    }
};

JournalSnapshot::JournalSnapshot() : state(std::make_unique<State>()) {}

JournalSnapshot::~JournalSnapshot() = default;

std::unique_ptr<JournalSnapshot> JournalSnapshot::OpenExclusive(const std::filesystem::path& directory, std::string& error) {
    try {
        std::unique_ptr<JournalSnapshot> snapshot(new JournalSnapshot());
        if (snapshot->state->Open(directory, error)) return snapshot;
    } catch (const std::exception& exception) {
        error = exception.what();
    }
    return nullptr;
}

std::span<const EntryParts> JournalSnapshot::Entries() const {
    return state->entries;
}

std::uint64_t JournalSnapshot::Bytes() const {
    return state->bytes;
}

std::uint64_t JournalSnapshot::Dropped() const {
    return state->dropped;
}

std::filesystem::path JournalSnapshot::NextPackPath() const {
    return state->NextPackPath();
}

bool JournalSnapshot::RemoveJournal(std::string& error) {
    return state->Remove(error);
}

}
