#include "prx/libSceAgcDriver/Execution/include/WorkerSampler.hpp"
#include "prx/libSceAgcDriver/Execution/include/Mutex.hpp"
#include "prx/libc/include/HostThread.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef _WIN32
#include "prx/libSceAgcDriver/Execution/include/StackWalk.hpp"
#include <windows.h>
#include <tlhelp32.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <stop_token>
#include <system_error>
#include <thread>
#include <vector>
#endif

namespace AgcDriver {

#ifdef _WIN32
bool ReadableStackRegion(std::uint64_t address, std::uint64_t& low, std::uint64_t& high) {
    constexpr DWORD readable = PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
    MEMORY_BASIC_INFORMATION memory{};
    if (VirtualQuery(reinterpret_cast<LPCVOID>(address), &memory, sizeof(memory)) == 0 || memory.State != MEM_COMMIT) return false;
    if ((memory.Protect & (PAGE_GUARD | PAGE_NOACCESS)) != 0 || (memory.Protect & readable) == 0) return false;
    low = reinterpret_cast<std::uint64_t>(memory.BaseAddress);
    high = low + memory.RegionSize;
    return true;
}

namespace {

struct Rotation {
    std::mutex serial;
    std::mutex mutex;
    std::string current;
    std::string ended;
    std::atomic<std::uint64_t> generation{0};
    std::atomic<unsigned> registered{0};
    std::atomic<unsigned> acknowledged{0};
    std::atomic<bool> marked{false};
};

Rotation& RotationState() {
    static Rotation* const state = new Rotation;
    return *state;
}

std::string SegmentPath(const std::string& path, const std::string& name) {
    if (name.empty()) return path;
    const auto dot = path.rfind('.');
    const auto slash = path.find_last_of("\\/");
    if (dot == std::string::npos || (slash != std::string::npos && dot < slash)) return path + "." + name;
    return path.substr(0, dot) + "." + name + path.substr(dot);
}

std::string CurrentSegment() {
    auto& state = RotationState();
    std::lock_guard lock(state.mutex);
    return state.current;
}

bool WaitingForMark() {
    static const bool afterMark = std::getenv("APS5_SAMPLE_AFTER_MARK") != nullptr;
    return afterMark && !RotationState().marked.load(std::memory_order_acquire);
}

std::chrono::microseconds SampleInterval(std::chrono::microseconds fallback) {
    static const auto configured = [] {
        const char* value = std::getenv("APS5_SAMPLE_INTERVAL_US");
        return value != nullptr ? std::strtoull(value, nullptr, 0) : 0ull;
    }();
    return configured != 0 ? std::chrono::microseconds(configured) : fallback;
}

constexpr DWORD HighResolutionTimer = 0x2;

class SampleTimer {
public:
    SampleTimer() : handle(CreateWaitableTimerExW(nullptr, nullptr, HighResolutionTimer, TIMER_ALL_ACCESS)) {}
    ~SampleTimer() {
        if (handle != nullptr) CloseHandle(handle);
    }
    SampleTimer(const SampleTimer&) = delete;
    SampleTimer& operator=(const SampleTimer&) = delete;

    void Wait(std::chrono::microseconds duration) const {
        LARGE_INTEGER due{};
        due.QuadPart = -static_cast<LONGLONG>(duration.count()) * 10;
        if (handle != nullptr && SetWaitableTimer(handle, &due, 0, nullptr, nullptr, FALSE) != 0 && WaitForSingleObject(handle, INFINITE) == WAIT_OBJECT_0) return;
        std::this_thread::sleep_for(duration);
    }

private:
    HANDLE handle;
};

template<typename TFlush>
void RotateIfMarked(std::uint64_t& seen, TFlush&& flush) {
    auto& state = RotationState();
    const auto generation = state.generation.load(std::memory_order_acquire);
    if (generation == seen) return;
    seen = generation;
    std::string name;
    {
        std::lock_guard lock(state.mutex);
        name = state.ended;
    }
    flush(name.empty() ? std::string("init") : name);
    state.acknowledged.fetch_add(1, std::memory_order_release);
}

struct Registration {
    Registration() : seen(RotationState().generation.load(std::memory_order_acquire)) {
        RotationState().registered.fetch_add(1, std::memory_order_acq_rel);
    }
    ~Registration() {
        RotationState().registered.fetch_sub(1, std::memory_order_acq_rel);
    }
    Registration(const Registration&) = delete;
    Registration& operator=(const Registration&) = delete;
    std::uint64_t seen;
};

std::jthread processSamplerThread;
std::jthread workerSamplerThread;
std::jthread committerSamplerThread;

std::optional<std::string> ConfiguredPath(const wchar_t* value) {
    if (value == nullptr) return std::nullopt;
    const auto text = std::filesystem::path(value).u8string();
    return std::string(reinterpret_cast<const char*>(text.data()), text.size());
}

std::filesystem::path NativePath(const std::string& path) {
    return std::filesystem::path(reinterpret_cast<const char8_t*>(path.c_str()));
}

std::FILE* OpenForWriting(const std::string& path) {
    return _wfopen(NativePath(path).c_str(), L"w");
}

// Debug aid: APS5_SAMPLE_WORKER=<file> samples the calling thread every millisecond and, every 20 s,
// writes "module+offset self inclusive" lines to <file> for offline symbolization with nm.
struct Sampler {
    static constexpr int ProcessDepth = 12;
    static constexpr int WorkerDepth = 64;

    HANDLE target = nullptr;
    std::string path;
    int depth = ProcessDepth;
    bool keepStacks = false;
    std::uint64_t stackLow = 0;
    std::uint64_t stackHigh = 0;
    std::vector<DwarfFrames> modules;
    std::uint64_t pendingModule = 0;
    AgcDriver::Mutex mutex;
    std::map<std::uint64_t, std::pair<std::uint64_t, std::uint64_t>> counts;
    CollapsedStacks stacks;
    std::uint64_t samples = 0;
    std::int64_t suspendedTicks = 0;
    std::int64_t longestSuspendedTicks = 0;

    ~Sampler() noexcept(false) {
        if (target != nullptr && !CloseHandle(target)) throw std::system_error(GetLastError(), std::system_category(), "Closing sampler thread handle");
    }

    bool readStack(std::uint64_t address, std::uint64_t& value) const {
        if (stackHigh < stackLow + sizeof(value) || address < stackLow || address > stackHigh - sizeof(value)) return false;
        std::memcpy(&value, reinterpret_cast<const void*>(address), sizeof(value));
        return true;
    }

    const DwarfFrames* moduleOf(std::uint64_t pc) const {
        const auto found = std::upper_bound(modules.begin(), modules.end(), pc, [](std::uint64_t value, const DwarfFrames& module) { return value < module.Base(); });
        return found != modules.begin() && std::prev(found)->Contains(pc) ? &*std::prev(found) : nullptr;
    }

    bool hasUnwindData(std::uint64_t pc) const {
        DWORD64 imageBase = 0;
        const auto* module = moduleOf(pc - 1);
        return RtlLookupFunctionEntry(pc, &imageBase, nullptr) != nullptr || (module != nullptr && module->Covers(pc - 1));
    }

    DwarfFrames::Step stepDwarf(CONTEXT& context, bool leaf) {
        const auto* module = moduleOf(context.Rip - (leaf ? 0 : 1));
        if (module == nullptr) {
            MEMORY_BASIC_INFORMATION memory{};
            if (VirtualQuery(reinterpret_cast<LPCVOID>(context.Rip), &memory, sizeof(memory)) != 0 && memory.Type == MEM_IMAGE) pendingModule = reinterpret_cast<std::uint64_t>(memory.AllocationBase);
            return DwarfFrames::Step::Failed;
        }
        DwarfFrames::Registers registers{context.Rax, context.Rdx, context.Rcx, context.Rbx, context.Rsi, context.Rdi, context.Rbp, context.Rsp, context.R8, context.R9, context.R10, context.R11, context.R12, context.R13, context.R14, context.R15, context.Rip};
        const auto step = module->Unwind(registers, leaf, [&](std::uint64_t address, std::uint64_t& value) { return readStack(address, value); });
        if (step != DwarfFrames::Step::Stepped) return step;
        DWORD64* columns[] = {&context.Rax, &context.Rdx, &context.Rcx, &context.Rbx, &context.Rsi, &context.Rdi, &context.Rbp, &context.Rsp, &context.R8, &context.R9, &context.R10, &context.R11, &context.R12, &context.R13, &context.R14, &context.R15, &context.Rip};
        for (std::size_t column = 0; column < registers.size(); ++column) *columns[column] = registers[column];
        return step;
    }

    int walk(CONTEXT& context, std::array<std::uint64_t, WorkerDepth>& frames) {
        if (context.Rsp < stackLow || context.Rsp >= stackHigh) {
            stackLow = 0;
            stackHigh = 0;
            ReadableStackRegion(context.Rsp, stackLow, stackHigh);
        }
        const bool dwarf = stackHigh != 0 && context.Rsp >= stackLow && context.Rsp < stackHigh;
        int count = 0;
        while (count < depth && context.Rip != 0) {
            frames[count++] = context.Rip;
            DWORD64 imageBase = 0;
            if (auto* entry = RtlLookupFunctionEntry(context.Rip, &imageBase, nullptr)) {
                PVOID handler = nullptr;
                DWORD64 establisher = 0;
                RtlVirtualUnwind(UNW_FLAG_NHANDLER, imageBase, context.Rip, entry, &context, &handler, &establisher, nullptr);
                continue;
            }
            if (!dwarf) break;
            const auto step = stepDwarf(context, count == 1);
            if (step == DwarfFrames::Step::Stepped) continue;
            std::uint64_t returnAddress = 0;
            if (step == DwarfFrames::Step::Failed || count != 1 || !readStack(context.Rsp, returnAddress) || !hasUnwindData(returnAddress)) break;
            context.Rip = returnAddress;
            context.Rsp += sizeof(returnAddress);
        }
        return count;
    }

    void indexModule() {
        const auto base = std::exchange(pendingModule, 0);
        if (moduleOf(base) != nullptr) return;
        const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
        const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
        const auto* sections = IMAGE_FIRST_SECTION(nt);
        const DwarfFrames::Byte* frames = nullptr;
        const DwarfFrames::Byte* framesEnd = nullptr;
        for (unsigned index = 0; index < nt->FileHeader.NumberOfSections; ++index) {
            if (std::memcmp(sections[index].Name, ".ehfram", 8) != 0) continue;
            frames = reinterpret_cast<const DwarfFrames::Byte*>(base + sections[index].VirtualAddress);
            framesEnd = frames + sections[index].Misc.VirtualSize;
        }
        const auto at = std::upper_bound(modules.begin(), modules.end(), base, [](std::uint64_t value, const DwarfFrames& module) { return value < module.Base(); });
        modules.emplace(at, base, base + nt->OptionalHeader.SizeOfImage, frames, framesEnd);
    }

    void sample() {
        CONTEXT context{};
        context.ContextFlags = CONTEXT_FULL;
        std::array<std::uint64_t, WorkerDepth> frames;
        int count = 0;
        LARGE_INTEGER suspended{};
        LARGE_INTEGER resumed{};
        QueryPerformanceCounter(&suspended);
        if (SuspendThread(target) == static_cast<DWORD>(-1)) return;
        if (GetThreadContext(target, &context) != 0) count = walk(context, frames);
        ResumeThread(target);
        QueryPerformanceCounter(&resumed);
        if (pendingModule != 0) indexModule();
        std::lock_guard lock(mutex);
        ++samples;
        suspendedTicks += resumed.QuadPart - suspended.QuadPart;
        longestSuspendedTicks = std::max(longestSuspendedTicks, resumed.QuadPart - suspended.QuadPart);
        for (int i = 0; i < count; ++i) {
            auto& entry = counts[frames[i]];
            if (i == 0) ++entry.first;
            ++entry.second;
        }
        if (keepStacks && count != 0) stacks.Add({frames.data(), static_cast<std::size_t>(count)}, context.Rip != 0);
    }

    static std::string frameName(std::uint64_t address, std::map<std::uint64_t, std::string>& loaded) {
        HMODULE module = nullptr;
        char name[MAX_PATH] = "?";
        if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, reinterpret_cast<LPCSTR>(address), &module)) GetModuleFileNameA(module, name, sizeof(name));
        const char* base = std::strrchr(name, '\\');
        if (module != nullptr) loaded.emplace(reinterpret_cast<std::uint64_t>(module), base ? base + 1 : name);
        char frame[MAX_PATH + 32];
        std::snprintf(frame, sizeof(frame), "%s+0x%llx", base ? base + 1 : name, static_cast<unsigned long long>(address - reinterpret_cast<std::uint64_t>(module)));
        return frame;
    }

    static void writeModules(std::FILE* file, const std::map<std::uint64_t, std::string>& loaded) {
        for (const auto& [base, name] : loaded) {
            const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
            const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
            std::fprintf(file, "# module %s 0x%lx 0x%lx\n", name.c_str(), static_cast<unsigned long>(nt->OptionalHeader.SizeOfImage), static_cast<unsigned long>(nt->FileHeader.TimeDateStamp));
        }
    }

    void reset() {
        std::lock_guard lock(mutex);
        counts.clear();
        stacks = CollapsedStacks{};
        samples = 0;
        suspendedTicks = 0;
        longestSuspendedTicks = 0;
    }

    void write(const std::string& segment = {}) {
        std::lock_guard lock(mutex);
        const auto target = SegmentPath(path, segment);
        std::FILE* file = OpenForWriting(target);
        if (file == nullptr) return;
        std::fprintf(file, "# %llu samples\n", static_cast<unsigned long long>(samples));
        std::map<std::uint64_t, std::string> loaded;
        for (const auto& [address, count] : counts) {
            HMODULE module = nullptr;
            char name[MAX_PATH] = "?";
            if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, reinterpret_cast<LPCSTR>(address), &module)) GetModuleFileNameA(module, name, sizeof(name));
            const char* base = std::strrchr(name, '\\');
            if (module != nullptr) loaded.emplace(reinterpret_cast<std::uint64_t>(module), base ? base + 1 : name);
            std::fprintf(file, "%s 0x%llx %llu %llu\n", base ? base + 1 : name, static_cast<unsigned long long>(address - reinterpret_cast<std::uint64_t>(module)), static_cast<unsigned long long>(count.first), static_cast<unsigned long long>(count.second));
        }
        writeModules(file, loaded);
        std::fclose(file);
        if (keepStacks) writeStacks(target);
    }

    void writeStacks(const std::string& target) {
        const auto dot = target.rfind('.');
        const auto slash = target.find_last_of("\\/");
        const auto stem = dot != std::string::npos && (slash == std::string::npos || dot > slash) ? target.substr(0, dot) : target;
        const auto collapsed = stem + ".collapsed.txt";
        const auto temporary = collapsed + ".tmp";
        std::map<std::uint64_t, std::string> names;
        std::map<std::uint64_t, std::string> loaded;
        for (const auto& [address, count] : counts) names.emplace(address, frameName(address, loaded));
        std::FILE* file = OpenForWriting(temporary);
        if (file == nullptr) return;
        LARGE_INTEGER frequency{};
        QueryPerformanceFrequency(&frequency);
        const double tickUs = 1e6 / static_cast<double>(frequency.QuadPart);
        std::fprintf(file, "# samples=%llu depth=%d truncated=%llu suspended_us_mean=%.1f suspended_us_max=%.1f\n", static_cast<unsigned long long>(samples), depth, static_cast<unsigned long long>(stacks.Truncated()),
            samples != 0 ? static_cast<double>(suspendedTicks) * tickUs / static_cast<double>(samples) : 0.0, static_cast<double>(longestSuspendedTicks) * tickUs);
        writeModules(file, loaded);
        const auto text = stacks.Format([&](std::uint64_t address) { return names.at(address); });
        const bool written = std::fwrite(text.data(), 1, text.size(), file) == text.size();
        if (std::fclose(file) != 0 || !written) return;
        MoveFileExW(NativePath(temporary).c_str(), NativePath(collapsed).c_str(), MOVEFILE_REPLACE_EXISTING);
    }
};

// Debug aid: APS5_SAMPLE_THREADS=<file> samples every thread in the process every 2 ms and, every
// 20 s, writes each busy thread's hottest frames ("module+offset self inclusive") to <file>.
struct ProcessSampler {
    std::string path;
    DWORD self = 0;
    std::map<DWORD, Sampler> threads;
    std::uint64_t rounds = 0;

    std::chrono::steady_clock::time_point enumerated{};

    // The system-wide thread snapshot is slow (tens of ms); the thread list is refreshed every 5 s and
    // the rounds in between only sample the known threads.
    void enumerate() {
        const HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if (snapshot == INVALID_HANDLE_VALUE) return;
        THREADENTRY32 entry{};
        entry.dwSize = sizeof(entry);
        const DWORD process = GetCurrentProcessId();
        for (BOOL more = Thread32First(snapshot, &entry); more; more = Thread32Next(snapshot, &entry)) {
            if (entry.th32OwnerProcessID != process || entry.th32ThreadID == self) continue;
            auto& thread = threads[entry.th32ThreadID];
            thread.depth = Sampler::WorkerDepth;
            thread.keepStacks = true;
            if (thread.target == nullptr) thread.target = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE, entry.th32ThreadID);
        }
        CloseHandle(snapshot);
        enumerated = std::chrono::steady_clock::now();
    }

    void sample() {
        if (threads.empty() || std::chrono::steady_clock::now() - enumerated > std::chrono::seconds(5)) enumerate();
        for (auto& [id, thread] : threads) {
            if (thread.target != nullptr) thread.sample();
        }
        ++rounds;
    }

    static std::string threadLabel(HANDLE target, DWORD id) {
        using GetThreadDescriptionFunction = HRESULT(WINAPI*)(HANDLE, PWSTR*);
        static const auto getDescription = [] {
            GetThreadDescriptionFunction function = nullptr;
            if (const auto kernel = GetModuleHandleW(L"kernelbase.dll")) {
                const FARPROC address = GetProcAddress(kernel, "GetThreadDescription");
                static_assert(sizeof(function) == sizeof(address));
                std::memcpy(&function, &address, sizeof(function));
            }
            return function;
        }();
        std::string label;
        PWSTR description = nullptr;
        if (getDescription != nullptr && SUCCEEDED(getDescription(target, &description)) && description != nullptr) {
            for (const wchar_t* unit = description; *unit != 0; ++unit) {
                const auto character = static_cast<unsigned>(*unit);
                if (character < 0x80 && character > 0x20 && character != ';') label.push_back(static_cast<char>(character));
                else if (character == 0x20) label.push_back('_');
            }
        }
        if (description != nullptr) LocalFree(description);
        if (label.empty()) label = "thread";
        return label + "-" + std::to_string(static_cast<unsigned long>(id));
    }

    void write(const std::string& segment = {}) {
        const auto target = SegmentPath(path, segment);
        std::FILE* file = OpenForWriting(target);
        if (file == nullptr) return;
        std::fprintf(file, "# %llu rounds\n", static_cast<unsigned long long>(rounds));
        std::map<std::uint64_t, std::string> loaded;
        for (auto& [id, thread] : threads) {
            std::lock_guard lock(thread.mutex);
            std::vector<std::pair<std::uint64_t, std::pair<std::uint64_t, std::uint64_t>>> hot(thread.counts.begin(), thread.counts.end());
            std::sort(hot.begin(), hot.end(), [](const auto& a, const auto& b) { return a.second.second > b.second.second; });
            std::uint64_t leaves = 0;
            for (const auto& [address, count] : hot) leaves += count.first;
            if (leaves == 0) continue;
            std::fprintf(file, "thread %lu samples %llu\n", static_cast<unsigned long>(id), static_cast<unsigned long long>(thread.samples));
            for (std::size_t i = 0; i < hot.size() && i < 40; ++i) {
                const auto address = hot[i].first;
                HMODULE module = nullptr;
                char name[MAX_PATH] = "?";
                if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, reinterpret_cast<LPCSTR>(address), &module)) GetModuleFileNameA(module, name, sizeof(name));
                const char* base = std::strrchr(name, '\\');
                if (module != nullptr) loaded.emplace(reinterpret_cast<std::uint64_t>(module), base ? base + 1 : name);
                std::fprintf(file, "  %s 0x%llx %llu %llu\n", base ? base + 1 : name, static_cast<unsigned long long>(address - reinterpret_cast<std::uint64_t>(module)), static_cast<unsigned long long>(hot[i].second.first), static_cast<unsigned long long>(hot[i].second.second));
            }
        }
        Sampler::writeModules(file, loaded);
        std::fclose(file);
        writeStacks(target);
    }

    void writeStacks(const std::string& target) {
        const auto dot = target.rfind('.');
        const auto slash = target.find_last_of("\\/");
        const auto stem = dot != std::string::npos && (slash == std::string::npos || dot > slash) ? target.substr(0, dot) : target;
        const auto collapsed = stem + ".collapsed.txt";
        const auto temporary = collapsed + ".tmp";
        std::map<std::uint64_t, std::string> names;
        std::map<std::uint64_t, std::string> loaded;
        std::string text;
        std::string header;
        LARGE_INTEGER frequency{};
        QueryPerformanceFrequency(&frequency);
        const double tickUs = 1e6 / static_cast<double>(frequency.QuadPart);
        for (auto& [id, thread] : threads) {
            std::lock_guard lock(thread.mutex);
            if (thread.samples == 0) continue;
            for (const auto& [address, count] : thread.counts) names.emplace(address, Sampler::frameName(address, loaded));
            const auto label = threadLabel(thread.target, id);
            char line[256];
            std::snprintf(line, sizeof(line), "# thread %s samples=%llu truncated=%llu suspended_us_mean=%.1f suspended_us_max=%.1f\n", label.c_str(), static_cast<unsigned long long>(thread.samples), static_cast<unsigned long long>(thread.stacks.Truncated()),
                static_cast<double>(thread.suspendedTicks) * tickUs / static_cast<double>(thread.samples), static_cast<double>(thread.longestSuspendedTicks) * tickUs);
            header += line;
            const auto body = thread.stacks.Format([&](std::uint64_t address) { return names.at(address); });
            for (std::size_t begin = 0; begin < body.size();) {
                const auto end = body.find('\n', begin);
                text += label + ";" + body.substr(begin, end - begin) + "\n";
                begin = end == std::string::npos ? body.size() : end + 1;
            }
        }
        std::FILE* file = OpenForWriting(temporary);
        if (file == nullptr) return;
        std::fprintf(file, "# rounds=%llu\n", static_cast<unsigned long long>(rounds));
        std::fputs(header.c_str(), file);
        Sampler::writeModules(file, loaded);
        const bool written = std::fwrite(text.data(), 1, text.size(), file) == text.size();
        if (std::fclose(file) != 0 || !written) return;
        MoveFileExW(NativePath(temporary).c_str(), NativePath(collapsed).c_str(), MOVEFILE_REPLACE_EXISTING);
    }

    void reset() {
        for (auto& [id, thread] : threads) thread.reset();
        rounds = 0;
    }
};

void StartProcessSampler() {
    const auto path = ConfiguredPath(_wgetenv(L"APS5_SAMPLE_THREADS"));
    if (!path) return;
    processSamplerThread = Libc::StartHostJThread([path = *path](std::stop_token token) {
        auto sampler = std::make_unique<ProcessSampler>();
        sampler->path = path;
        sampler->self = GetCurrentThreadId();
        Registration registration;
        const SampleTimer timer;
        auto flushed = std::chrono::steady_clock::now();
        while (!token.stop_requested()) {
            timer.Wait(SampleInterval(std::chrono::milliseconds(2)));
            if (!WaitingForMark()) sampler->sample();
            RotateIfMarked(registration.seen, [&](const std::string& name) {
                sampler->write(name);
                sampler->reset();
            });
            if (std::chrono::steady_clock::now() - flushed > std::chrono::seconds(20)) {
                sampler->write(CurrentSegment());
                flushed = std::chrono::steady_clock::now();
            }
        }
        sampler->write(CurrentSegment());
    });
}

void StartCallingThreadSampler(const std::optional<std::string>& path, std::jthread& slot) {
    if (!path) return;
    auto sampler = std::make_unique<Sampler>();
    sampler->path = *path;
    sampler->depth = Sampler::WorkerDepth;
    sampler->keepStacks = true;
    const auto* block = reinterpret_cast<const NT_TIB*>(NtCurrentTeb());
    MEMORY_BASIC_INFORMATION stack{};
    if (VirtualQuery(block->StackLimit, &stack, sizeof(stack)) != 0) {
        sampler->stackLow = reinterpret_cast<std::uint64_t>(stack.AllocationBase);
        sampler->stackHigh = reinterpret_cast<std::uint64_t>(block->StackBase);
    }
    if (!DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &sampler->target, THREAD_ALL_ACCESS, FALSE, 0)) throw std::system_error(GetLastError(), std::system_category(), "Duplicating sampler thread handle");
    slot = Libc::StartHostJThread([sampler = std::move(sampler)](std::stop_token token) {
        Registration registration;
        const SampleTimer timer;
        auto flushed = std::chrono::steady_clock::now();
        while (!token.stop_requested()) {
            timer.Wait(SampleInterval(std::chrono::milliseconds(1)));
            if (!WaitingForMark()) sampler->sample();
            RotateIfMarked(registration.seen, [&](const std::string& name) {
                sampler->write(name);
                sampler->reset();
            });
            if (std::chrono::steady_clock::now() - flushed > std::chrono::seconds(20)) {
                sampler->write(CurrentSegment());
                flushed = std::chrono::steady_clock::now();
            }
        }
        sampler->write(CurrentSegment());
    });
}

}

void StartWorkerSampler(std::uint32_t queue) {
    if (queue == 0) StartProcessSampler();
    static const auto sampledQueue = [] {
        const char* value = std::getenv("APS5_SAMPLE_WORKER_QUEUE");
        return value != nullptr ? static_cast<std::uint32_t>(std::strtoul(value, nullptr, 0)) : 0u;
    }();
    if (queue == sampledQueue) StartCallingThreadSampler(ConfiguredPath(_wgetenv(L"APS5_SAMPLE_WORKER")), workerSamplerThread);
}

void StartCommitterSampler() {
    StartCallingThreadSampler(ConfiguredPath(_wgetenv(L"APS5_SAMPLE_COMMITTER")), committerSamplerThread);
}

void MarkSamplerSegment(const char* name) {
    auto& state = RotationState();
    std::lock_guard serial(state.serial);
    state.marked.store(true, std::memory_order_release);
    std::string next;
    for (const char* character = name != nullptr ? name : ""; *character != '\0'; ++character) next.push_back(std::isalnum(static_cast<unsigned char>(*character)) != 0 || *character == '-' || *character == '_' ? *character : '_');
    const auto expected = state.registered.load(std::memory_order_acquire);
    if (expected != 0) {
        {
            std::lock_guard lock(state.mutex);
            state.ended = state.current;
        }
        state.acknowledged.store(0, std::memory_order_release);
        state.generation.fetch_add(1, std::memory_order_acq_rel);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (state.acknowledged.load(std::memory_order_acquire) < expected && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    std::lock_guard lock(state.mutex);
    state.current = next;
}

void StopWorkerSampler() {
    processSamplerThread.request_stop();
    workerSamplerThread.request_stop();
    committerSamplerThread.request_stop();
    if (processSamplerThread.joinable()) processSamplerThread.join();
    if (workerSamplerThread.joinable()) workerSamplerThread.join();
    if (committerSamplerThread.joinable()) committerSamplerThread.join();
}
#else
bool ReadableStackRegion(std::uint64_t, std::uint64_t&, std::uint64_t&) { return false; }
void StartWorkerSampler(std::uint32_t) {}
void StartCommitterSampler() {}
void MarkSamplerSegment(const char*) {}
void StopWorkerSampler() {}
#endif

}
