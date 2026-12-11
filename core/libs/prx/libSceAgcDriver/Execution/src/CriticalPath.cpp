#include "prx/libSceAgcDriver/Execution/include/CriticalPath.hpp"
#include "prx/libSceAgcDriver/Execution/include/PerformanceTrace.hpp"
#include "prx/libc/include/HostThread.hpp"
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#include <tlhelp32.h>
#endif

namespace AgcDriver::CriticalPath {

namespace {

using Clock = std::chrono::steady_clock;

constexpr std::array<const char*, static_cast<std::size_t>(Kind::Count)> KindNames{
    "origin", "present", "submit_begin", "submit", "submit_end", "batch", "gpu_wait", "room_wait", "label_write", "wait_begin", "wait_change", "wait_end", "write", "state", "watch", "lost", "idle", "mutex_release"};

constexpr std::uint64_t RingSize = 1ull << 20;
constexpr std::size_t WatchSlots = 3;

std::int64_t nanosecondsOf(Clock::time_point at) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(at.time_since_epoch()).count();
}

struct Event {
    std::atomic<std::uint64_t> sequence{0};
    std::int64_t ns = 0;
    std::uint32_t thread = 0;
    Kind kind = Kind::Origin;
    std::array<std::uint64_t, 4> values{};
};

struct Log {
    std::unique_ptr<Event[]> ring = std::make_unique<Event[]>(RingSize);
    std::atomic<std::uint64_t> head{0};
    std::uint64_t tail = 0;
    std::atomic<std::uint64_t> lost{0};
    std::mutex namesMutex;
    std::vector<std::pair<std::uint32_t, std::string>> pendingNames;
    std::unordered_map<std::uint32_t, std::string> tracks;
    std::array<std::atomic<std::uint64_t>, WatchSlots> watches{};
    std::array<std::atomic<std::uint64_t>, WatchSlots> hits{};
    std::FILE* file = nullptr;
    std::jthread flusher;
    std::jthread sampler;

    Log() {
        for (std::uint64_t index = 0; index < RingSize; ++index) ring[index].sequence.store(index, std::memory_order_relaxed);
    }
};

Log* log() {
    static Log* const instance = Enabled() ? new Log() : nullptr;
    return instance;
}

std::uint32_t currentThread() {
#ifdef _WIN32
    return GetCurrentThreadId();
#else
    return 0;
#endif
}

void push(Log& state, Kind kind, std::uint32_t thread, std::int64_t ns, const std::array<std::uint64_t, 4>& values) {
    auto position = state.head.load(std::memory_order_relaxed);
    for (;;) {
        auto& slot = state.ring[position & (RingSize - 1)];
        const auto sequence = slot.sequence.load(std::memory_order_acquire);
        if (sequence == position) {
            if (state.head.compare_exchange_weak(position, position + 1, std::memory_order_relaxed)) {
                slot.ns = ns;
                slot.thread = thread;
                slot.kind = kind;
                slot.values = values;
                slot.sequence.store(position + 1, std::memory_order_release);
                return;
            }
        } else if (sequence < position) {
            state.lost.fetch_add(1, std::memory_order_relaxed);
            return;
        } else {
            position = state.head.load(std::memory_order_relaxed);
        }
    }
}

void drain(Log& state) {
    std::vector<std::pair<std::uint32_t, std::string>> names;
    {
        std::lock_guard lock(state.namesMutex);
        names.swap(state.pendingNames);
    }
    for (const auto& [thread, name] : names) std::fprintf(state.file, "N %lu %s\n", static_cast<unsigned long>(thread), name.c_str());
    for (;;) {
        auto& slot = state.ring[state.tail & (RingSize - 1)];
        if (slot.sequence.load(std::memory_order_acquire) != state.tail + 1) break;
        std::fprintf(state.file, "E %lld %lu %s %llx %llx %llx %llx\n", static_cast<long long>(slot.ns), static_cast<unsigned long>(slot.thread), KindNames[static_cast<std::size_t>(slot.kind)],
            static_cast<unsigned long long>(slot.values[0]), static_cast<unsigned long long>(slot.values[1]), static_cast<unsigned long long>(slot.values[2]), static_cast<unsigned long long>(slot.values[3]));
        slot.sequence.store(state.tail + RingSize, std::memory_order_release);
        ++state.tail;
    }
    if (const auto lost = state.lost.exchange(0, std::memory_order_relaxed); lost != 0) std::fprintf(state.file, "L %llu\n", static_cast<unsigned long long>(lost));
    std::fflush(state.file);
}

void addName(Log& state, std::uint32_t thread, std::string name) {
    std::lock_guard lock(state.namesMutex);
    state.pendingNames.emplace_back(thread, std::move(name));
}

#ifdef _WIN32

constexpr int RipBase = 16;

enum ThreadState : std::uint64_t { StateOff = 0, StateGame = 1, StateDriver = 2, StateOther = 3, StateWait = 4 };

struct Shape {
    int base = -1;
    std::int64_t displacement = 0;
    int expected = -1;
    int mask = -1;
    std::uint64_t maskImmediate = ~0ull;
    unsigned width = 8;
};

struct Loop {
    std::uint64_t resume = 0;
    std::uint64_t low = 0;
    std::uint64_t high = 0;
    std::uint64_t moduleLow = 0;
    std::uint64_t moduleHigh = 0;
    Shape shape;
};

struct Tracked {
    HANDLE handle = nullptr;
    std::uint64_t cycles = 0;
    std::uint64_t state = ~0ull;
    bool sampled = true;
    bool waiting = false;
    std::size_t loop = 0;
    std::uint64_t address = 0;
    std::uint64_t expected = 0;
    std::uint64_t mask = 0;
    std::uint64_t startValue = 0;
    std::uint64_t lastValue = 0;
    std::uint32_t watchGeneration = 0;
    bool present = true;
    bool named = false;
};

bool moduleRange(std::uint64_t address, std::uint64_t& low, std::uint64_t& high) {
    MEMORY_BASIC_INFORMATION memory{};
    if (VirtualQuery(reinterpret_cast<LPCVOID>(address), &memory, sizeof(memory)) == 0 || memory.Type != MEM_IMAGE) return false;
    const auto base = reinterpret_cast<std::uint64_t>(memory.AllocationBase);
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
    low = base;
    high = base + nt->OptionalHeader.SizeOfImage;
    return true;
}

std::uint64_t readGuest(std::uint64_t address, unsigned width) {
    std::uint64_t value = 0;
    SIZE_T read = 0;
    if (ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<LPCVOID>(address), &value, width, &read) == 0 || read != width) return 0;
    return value;
}

DWORD64 registerOf(const CONTEXT& context, int index) {
    const std::array<DWORD64, 16> registers{context.Rax, context.Rcx, context.Rdx, context.Rbx, context.Rsp, context.Rbp, context.Rsi, context.Rdi,
        context.R8, context.R9, context.R10, context.R11, context.R12, context.R13, context.R14, context.R15};
    return registers[static_cast<std::size_t>(index)];
}

bool decodeShape(std::span<const std::uint8_t> code, std::uint64_t at, Shape& shape) {
    std::size_t i = 0;
    const auto byte = [&](std::size_t index) -> int { return index < code.size() ? code[index] : -1; };
    const auto immediate = [&](std::size_t bytes, std::uint64_t& value) {
        if (i + bytes > code.size()) return false;
        if (bytes == 1) value = static_cast<std::uint64_t>(static_cast<std::int64_t>(static_cast<std::int8_t>(code[i])));
        else {
            std::int32_t word = 0;
            std::memcpy(&word, code.data() + i, sizeof(word));
            value = static_cast<std::uint64_t>(static_cast<std::int64_t>(word));
        }
        i += bytes;
        return true;
    };
    int rex = 0;
    if ((byte(i) & 0xf0) == 0x40) rex = byte(i++);
    if (byte(i) != 0x8b) return false;
    ++i;
    const int modrm = byte(i++);
    if (modrm < 0) return false;
    const int mod = modrm >> 6;
    int rm = modrm & 7;
    const int destination = ((modrm >> 3) & 7) | ((rex & 4) != 0 ? 8 : 0);
    if (mod == 3) return false;
    bool ripRelative = false;
    if (rm == 4) {
        const int sib = byte(i++);
        if (sib < 0 || ((sib >> 3) & 7) != 4 || (rex & 2) != 0) return false;
        rm = sib & 7;
        if (rm == 5 && mod == 0) return false;
    } else if (rm == 5 && mod == 0) {
        ripRelative = true;
    }
    std::uint64_t displacement = 0;
    if (mod == 1 && !immediate(1, displacement)) return false;
    if ((mod == 2 || ripRelative) && !immediate(4, displacement)) return false;
    shape.base = ripRelative ? RipBase : rm | ((rex & 1) != 0 ? 8 : 0);
    shape.displacement = ripRelative ? static_cast<std::int64_t>(at + i + displacement) : static_cast<std::int64_t>(displacement);
    shape.width = (rex & 8) != 0 ? 8 : 4;
    for (int instruction = 0; instruction < 4; ++instruction) {
        int prefix = 0;
        if ((byte(i) & 0xf0) == 0x40) prefix = byte(i++);
        const int opcode = byte(i++);
        if (opcode < 0 || (opcode >= 0x70 && opcode <= 0x7f) || opcode == 0x0f) break;
        if (opcode == 0xa9 || opcode == 0x25) {
            if (destination != 0 || !immediate(4, shape.maskImmediate)) break;
            shape.mask = -1;
            continue;
        }
        const int operand = byte(i++);
        if (operand < 0) break;
        const int reg = ((operand >> 3) & 7) | ((prefix & 4) != 0 ? 8 : 0);
        const int other = (operand & 7) | ((prefix & 1) != 0 ? 8 : 0);
        if ((operand >> 6) != 3) break;
        if (opcode == 0x81 || opcode == 0x83 || opcode == 0xf7) {
            const int extension = (operand >> 3) & 7;
            if (other != destination || (opcode == 0xf7 ? extension != 0 : extension != 4)) break;
            if (!immediate(opcode == 0x83 ? 1 : 4, shape.maskImmediate)) break;
            shape.mask = -1;
            continue;
        }
        const int source = other == destination ? reg : reg == destination ? other : -1;
        if (source < 0) break;
        if (opcode == 0x29 || opcode == 0x2b || opcode == 0x31 || opcode == 0x33) {
            shape.expected = source;
            continue;
        }
        if (opcode == 0x39 || opcode == 0x3b) {
            shape.expected = source;
            break;
        }
        if (opcode == 0x85 || opcode == 0x21 || opcode == 0x23) {
            if (source != destination) shape.mask = source;
            continue;
        }
        break;
    }
    return true;
}

std::optional<Loop> findLoop(std::uint64_t rip) {
    constexpr std::uint64_t Window = 64;
    std::array<std::uint8_t, Window * 2 + 16> code{};
    const auto start = rip - Window;
    SIZE_T read = 0;
    ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<LPCVOID>(start), code.data(), code.size(), &read);
    if (read < Window + 3) return std::nullopt;
    std::optional<Loop> best;
    for (std::size_t offset = 0; offset + 3 <= read; ++offset) {
        if (code[offset] != 0x0f || code[offset + 1] != 0x01 || (code[offset + 2] != 0xfb && code[offset + 2] != 0xc9)) continue;
        Shape shape;
        const auto resume = start + offset + 3;
        if (!decodeShape(std::span<const std::uint8_t>(code.data() + offset + 3, read - offset - 3), resume, shape)) continue;
        const auto distance = resume > rip ? resume - rip : rip - resume;
        if (best && (best->resume > rip ? best->resume - rip : rip - best->resume) <= distance) continue;
        Loop loop;
        loop.resume = resume;
        loop.low = resume - 3 - 48;
        loop.high = resume + 48;
        loop.shape = shape;
        if (!moduleRange(resume, loop.moduleLow, loop.moduleHigh)) continue;
        best = loop;
    }
    return best;
}

LONG CALLBACK watchHit(EXCEPTION_POINTERS* info) {
    if (info->ExceptionRecord->ExceptionCode != EXCEPTION_SINGLE_STEP) return EXCEPTION_CONTINUE_SEARCH;
    auto* context = info->ContextRecord;
    if ((context->ContextFlags & CONTEXT_DEBUG_REGISTERS) != CONTEXT_DEBUG_REGISTERS) return EXCEPTION_CONTINUE_SEARCH;
    const auto hits = (context->Dr6 >> 1) & 7u;
    if (hits == 0) return EXCEPTION_CONTINUE_SEARCH;
    auto* state = log();
    const std::array<DWORD64, WatchSlots> registers{context->Dr1, context->Dr2, context->Dr3};
    for (std::size_t slot = 0; slot < WatchSlots; ++slot) {
        if ((hits & (1u << slot)) == 0 || state == nullptr) continue;
        state->hits[slot].fetch_add(1, std::memory_order_relaxed);
        if (!Recording()) continue;
        const auto address = registers[slot];
        push(*state, Kind::Write, GetCurrentThreadId(), nanosecondsOf(Clock::now()), {address, readGuest(address, 8), context->Rip, slot + 1});
    }
    context->Dr6 &= ~0xeull;
    return (context->Dr6 & 0x400full) != 0 ? EXCEPTION_CONTINUE_SEARCH : EXCEPTION_CONTINUE_EXECUTION;
}

class Sampler {
public:
    explicit Sampler(Log& state) : state(state), self(GetCurrentThreadId()) {
        const auto period = std::getenv("APS5_PROFILE_CRITICAL_PATH_PERIOD_US");
        if (period != nullptr) interval = std::chrono::microseconds(std::strtoul(period, nullptr, 0));
        if (interval.count() <= 0) throw std::invalid_argument("APS5_PROFILE_CRITICAL_PATH_PERIOD_US must be a positive number of microseconds");
        moduleRange(reinterpret_cast<std::uint64_t>(GetModuleHandleW(nullptr)), gameLow, gameHigh);
        moduleRange(reinterpret_cast<std::uint64_t>(&watchHit), driverLow, driverHigh);
        describe = reinterpret_cast<Describe>(reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "GetThreadDescription")));
        timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    }

    ~Sampler() {
        clearWatches();
        for (auto& [id, thread] : threads) CloseHandle(thread.handle);
        if (timer != nullptr) CloseHandle(timer);
    }

    void Run(std::stop_token token) {
        while (!token.stop_requested()) {
            LARGE_INTEGER due{};
            due.QuadPart = -static_cast<LONGLONG>(interval.count()) * 10;
            if (timer == nullptr || SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE) == 0 || WaitForSingleObject(timer, INFINITE) != WAIT_OBJECT_0) std::this_thread::sleep_for(interval);
            const auto now = Clock::now();
            if (threads.empty() || now - enumerated > std::chrono::seconds(1)) enumerate(now);
            const bool recording = Recording();
            if (recording && !wasRecording) {
                for (auto& [id, thread] : threads) {
                    if (thread.state != ~0ull) push(state, Kind::State, id, nanosecondsOf(now), {thread.state, 0, 0, 0});
                    if (thread.waiting) push(state, Kind::WaitBegin, id, nanosecondsOf(now), {thread.address, thread.expected, thread.mask, thread.lastValue});
                }
            }
            wasRecording = recording;
            for (auto& [id, thread] : threads) {
                if (thread.sampled) sample(id, thread, now);
            }
            poll(now);
            if (now - checkedHits > std::chrono::seconds(1)) checkHits(now);
        }
    }

private:
    using Describe = HRESULT(WINAPI*)(HANDLE, PWSTR*);

    void enumerate(Clock::time_point now) {
        enumerated = now;
        const HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if (snapshot == INVALID_HANDLE_VALUE) return;
        std::unordered_map<std::uint32_t, std::string> tracks;
        {
            std::lock_guard lock(state.namesMutex);
            tracks = state.tracks;
        }
        for (auto& [id, thread] : threads) thread.present = false;
        THREADENTRY32 entry{};
        entry.dwSize = sizeof(entry);
        const DWORD process = GetCurrentProcessId();
        for (BOOL more = Thread32First(snapshot, &entry); more; more = Thread32Next(snapshot, &entry)) {
            if (entry.th32OwnerProcessID != process || entry.th32ThreadID == self || entry.th32ThreadID == flusher) continue;
            auto found = threads.find(entry.th32ThreadID);
            if (found == threads.end()) {
                Tracked thread;
                thread.handle = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_SET_CONTEXT | THREAD_QUERY_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION, FALSE, entry.th32ThreadID);
                if (thread.handle == nullptr) continue;
                found = threads.emplace(entry.th32ThreadID, thread).first;
            }
            if (!found->second.named) found->second.named = nameThread(entry.th32ThreadID, found->second.handle);
            found->second.present = true;
            const auto track = tracks.find(entry.th32ThreadID);
            found->second.sampled = track == tracks.end() || track->second == "title";
            if (found->second.watchGeneration != watchGeneration) applyWatches(entry.th32ThreadID, found->second);
        }
        CloseHandle(snapshot);
        for (auto it = threads.begin(); it != threads.end();) {
            if (it->second.present) {
                ++it;
                continue;
            }
            if (it->second.waiting) endWait(it->first, it->second, now, 2);
            CloseHandle(it->second.handle);
            it = threads.erase(it);
        }
    }

    bool nameThread(std::uint32_t id, HANDLE handle) {
        if (describe == nullptr) return true;
        PWSTR text = nullptr;
        if (FAILED(describe(handle, &text)) || text == nullptr) return false;
        std::string name;
        for (const auto* c = text; *c != 0; ++c) name.push_back(*c < 0x80 && *c >= 0x20 ? static_cast<char>(*c) : '?');
        LocalFree(text);
        if (name.empty()) return false;
        addName(state, id, "os " + name);
        return true;
    }

    void emitState(std::uint32_t id, Tracked& thread, std::uint64_t value, std::uint64_t rip, Clock::time_point now) {
        if (thread.state == value) return;
        thread.state = value;
        if (Recording()) push(state, Kind::State, id, nanosecondsOf(now), {value, rip, 0, 0});
    }

    std::optional<std::size_t> loopAt(std::uint64_t rip) {
        for (std::size_t index = 0; index < loops.size(); ++index) {
            if (rip >= loops[index].low && rip < loops[index].high) return index;
        }
        if (notLoops.contains(rip)) return std::nullopt;
        if (auto loop = findLoop(rip)) {
            loops.push_back(*loop);
            addName(state, 0, "loop " + std::to_string(loops.size() - 1) + " resume 0x" + hex(loop->resume) + " module 0x" + hex(loop->moduleLow));
            return loops.size() - 1;
        }
        if (notLoops.size() > 200000) notLoops.clear();
        notLoops.insert(rip);
        return std::nullopt;
    }

    static std::string hex(std::uint64_t value) {
        char text[24];
        std::snprintf(text, sizeof text, "%llx", static_cast<unsigned long long>(value));
        return text;
    }

    void sample(std::uint32_t id, Tracked& thread, Clock::time_point now) {
        ULONG64 cycles = 0;
        if (QueryThreadCycleTime(thread.handle, &cycles) == 0) return;
        const bool ran = cycles != thread.cycles;
        thread.cycles = cycles;
        if (!ran) {
            emitState(id, thread, StateOff, 0, now);
            return;
        }
        CONTEXT context{};
        context.ContextFlags = CONTEXT_CONTROL | CONTEXT_INTEGER;
        if (SuspendThread(thread.handle) == static_cast<DWORD>(-1)) return;
        const bool captured = GetThreadContext(thread.handle, &context) != 0;
        ResumeThread(thread.handle);
        if (!captured) return;
        const auto rip = context.Rip;
        if (const auto index = loopAt(rip)) {
            const auto& loop = loops[*index];
            if (rip == loop.resume) {
                const auto& shape = loop.shape;
                const auto address = static_cast<std::uint64_t>(shape.base == RipBase ? shape.displacement : static_cast<std::int64_t>(registerOf(context, shape.base)) + shape.displacement);
                const auto expected = shape.expected >= 0 ? registerOf(context, shape.expected) : 0;
                const auto mask = shape.mask >= 0 ? registerOf(context, shape.mask) : shape.maskImmediate;
                if (!thread.waiting || thread.address != address || thread.expected != expected) {
                    if (thread.waiting) endWait(id, thread, now, 1);
                    beginWait(id, thread, *index, address, expected, mask, now);
                }
            }
            emitState(id, thread, StateWait, rip, now);
            return;
        }
        if (thread.waiting) {
            const auto& loop = loops[thread.loop];
            const bool sameModule = rip >= loop.moduleLow && rip < loop.moduleHigh;
            if (sameModule || readGuest(thread.address, loop.shape.width) != thread.startValue) endWait(id, thread, now, 0);
        }
        const auto kind = rip >= gameLow && rip < gameHigh ? StateGame : rip >= driverLow && rip < driverHigh ? StateDriver : StateOther;
        emitState(id, thread, kind, rip, now);
    }

    void beginWait(std::uint32_t id, Tracked& thread, std::size_t loop, std::uint64_t address, std::uint64_t expected, std::uint64_t mask, Clock::time_point now) {
        thread.waiting = true;
        thread.loop = loop;
        thread.address = address;
        thread.expected = expected;
        thread.mask = mask;
        thread.startValue = readGuest(address, loops[loop].shape.width);
        thread.lastValue = thread.startValue;
        if (Recording()) push(state, Kind::WaitBegin, id, nanosecondsOf(now), {address, expected, mask, thread.startValue});
        watch(address, now);
    }

    void endWait(std::uint32_t id, Tracked& thread, Clock::time_point now, std::uint64_t reason) {
        thread.waiting = false;
        if (Recording()) push(state, Kind::WaitEnd, id, nanosecondsOf(now), {thread.address, readGuest(thread.address, loops[thread.loop].shape.width), reason, thread.expected});
    }

    void poll(Clock::time_point now) {
        for (auto& [id, thread] : threads) {
            if (!thread.waiting) continue;
            const auto value = readGuest(thread.address, loops[thread.loop].shape.width);
            if (value != thread.lastValue) {
                if (Recording()) push(state, Kind::WaitChange, id, nanosecondsOf(now), {thread.address, value, thread.lastValue, 0});
                thread.lastValue = value;
            }
            watch(thread.address, now);
        }
    }

    void watch(std::uint64_t address, Clock::time_point now) {
        const auto aligned = address & ~7ull;
        for (std::size_t slot = 0; slot < WatchSlots; ++slot) {
            if (state.watches[slot].load(std::memory_order_relaxed) == aligned) {
                used[slot] = now;
                return;
            }
        }
        if (now - retargeted < std::chrono::milliseconds(5) || blocked.contains(aligned)) return;
        const auto awaited = [&](std::uint64_t watched) {
            for (const auto& [id, thread] : threads) {
                if (thread.waiting && (thread.address & ~7ull) == watched) return true;
            }
            return false;
        };
        std::size_t victim = WatchSlots;
        for (std::size_t slot = 0; slot < WatchSlots; ++slot) {
            const auto current = state.watches[slot].load(std::memory_order_relaxed);
            if (current != 0 && awaited(current)) continue;
            if (victim == WatchSlots || used[slot] < used[victim]) victim = slot;
        }
        if (victim == WatchSlots) return;
        state.watches[victim].store(aligned, std::memory_order_relaxed);
        state.hits[victim].store(0, std::memory_order_relaxed);
        used[victim] = now;
        retargeted = now;
        ++watchGeneration;
        push(state, Kind::Watch, 0, nanosecondsOf(now), {aligned, victim + 1, 0, 0});
        for (auto& [id, thread] : threads) applyWatches(id, thread);
    }

    void applyWatches(std::uint32_t id, Tracked& thread) {
        thread.watchGeneration = watchGeneration;
        if (SuspendThread(thread.handle) == static_cast<DWORD>(-1)) return;
        CONTEXT context{};
        context.ContextFlags = CONTEXT_DEBUG_REGISTERS;
        if (GetThreadContext(thread.handle, &context) != 0) {
            DWORD64* const registers[WatchSlots] = {&context.Dr1, &context.Dr2, &context.Dr3};
            auto control = context.Dr7;
            for (std::size_t slot = 0; slot < WatchSlots; ++slot) {
                const unsigned index = static_cast<unsigned>(slot) + 1;
                const auto address = state.watches[slot].load(std::memory_order_relaxed);
                control &= ~(3ull << (2 * index));
                control &= ~(0xfull << (16 + 4 * index));
                *registers[slot] = address;
                if (address != 0) control |= (1ull << (2 * index)) | (1ull << (16 + 4 * index)) | (2ull << (18 + 4 * index));
            }
            context.Dr7 = control;
            context.ContextFlags = CONTEXT_DEBUG_REGISTERS;
            if (SetThreadContext(thread.handle, &context) == 0) ++failedApplies;
        }
        ResumeThread(thread.handle);
        static_cast<void>(id);
    }

    void clearWatches() {
        for (auto& watch : state.watches) watch.store(0, std::memory_order_relaxed);
        ++watchGeneration;
        for (auto& [id, thread] : threads) applyWatches(id, thread);
    }

    void checkHits(Clock::time_point now) {
        const double seconds = std::chrono::duration<double>(now - checkedHits).count();
        checkedHits = now;
        bool changed = false;
        for (std::size_t slot = 0; slot < WatchSlots; ++slot) {
            const auto count = state.hits[slot].exchange(0, std::memory_order_relaxed);
            if (static_cast<double>(count) / seconds < 50000.0) continue;
            const auto address = state.watches[slot].exchange(0, std::memory_order_relaxed);
            blocked.insert(address);
            push(state, Kind::Watch, 0, nanosecondsOf(now), {address, slot + 1, count, 1});
            changed = true;
        }
        if (!changed) return;
        ++watchGeneration;
        for (auto& [id, thread] : threads) applyWatches(id, thread);
    }

public:
    DWORD flusher = 0;

private:
    Log& state;
    DWORD self;
    std::chrono::microseconds interval{2000};
    std::uint64_t gameLow = 0;
    std::uint64_t gameHigh = 0;
    std::uint64_t driverLow = 0;
    std::uint64_t driverHigh = 0;
    Describe describe = nullptr;
    HANDLE timer = nullptr;
    std::unordered_map<std::uint32_t, Tracked> threads;
    std::vector<Loop> loops;
    std::unordered_set<std::uint64_t> notLoops;
    std::unordered_set<std::uint64_t> blocked;
    std::array<Clock::time_point, WatchSlots> used{};
    Clock::time_point retargeted{};
    Clock::time_point enumerated{};
    Clock::time_point checkedHits = Clock::now();
    std::uint32_t watchGeneration = 0;
    std::uint64_t failedApplies = 0;
    bool wasRecording = false;
};

#endif

}

bool Enabled() {
    static const bool enabled = [] {
        const char* path = std::getenv("APS5_PROFILE_CRITICAL_PATH");
        if (path == nullptr || path[0] == 0) return false;
#ifndef _WIN32
        throw std::runtime_error("APS5_PROFILE_CRITICAL_PATH is implemented only on Windows");
#else
        return true;
#endif
    }();
    return enabled;
}

bool Recording() {
    static const bool windowed = std::getenv("APS5_TRACE_FRAMES") != nullptr || std::getenv("APS5_TRACE_SECONDS") != nullptr;
    return Enabled() && (!windowed || PerformanceTrace::Buffering());
}

void Record(Kind kind, std::uint64_t a, std::uint64_t b, std::uint64_t c, std::uint64_t d) {
    if (!Recording()) return;
    push(*log(), kind, currentThread(), nanosecondsOf(Clock::now()), {a, b, c, d});
}

void RecordSpan(Kind kind, Clock::time_point begin, std::uint64_t a, std::uint64_t b, std::uint64_t c) {
    if (!Recording()) return;
    push(*log(), kind, currentThread(), nanosecondsOf(Clock::now()), {a, b, c, static_cast<std::uint64_t>(nanosecondsOf(begin))});
}

void NameThread(const char* role) {
    auto* state = log();
    if (state == nullptr) return;
    const auto thread = currentThread();
    {
        std::lock_guard lock(state->namesMutex);
        state->tracks[thread] = role;
    }
    addName(*state, thread, std::string("track ") + role);
}

bool Watched(std::uint64_t address, std::size_t bytes) {
    auto* state = log();
    if (state == nullptr) return false;
    for (const auto& watch : state->watches) {
        const auto watched = watch.load(std::memory_order_relaxed);
        if (watched != 0 && address < watched + 8 && watched < address + bytes) return true;
    }
    return false;
}

void NotePresent(Clock::time_point at, std::uint64_t present, bool opened) {
    auto* state = log();
    if (state == nullptr) return;
    if (opened) push(*state, Kind::Origin, currentThread(), nanosecondsOf(at), {present, 0, 0, 0});
    if (opened || Recording()) push(*state, Kind::Present, currentThread(), nanosecondsOf(at), {present, 0, 0, 0});
}

void Start() {
#ifdef _WIN32
    static std::once_flag started;
    std::call_once(started, [] {
        auto* state = log();
        if (state == nullptr) return;
        const auto* path = _wgetenv(L"APS5_PROFILE_CRITICAL_PATH");
        if (const auto parent = std::filesystem::path(path).parent_path(); !parent.empty()) std::filesystem::create_directories(parent);
        state->file = _wfopen(path, L"w");
        if (state->file == nullptr) throw std::runtime_error("APS5_PROFILE_CRITICAL_PATH: the output file cannot be opened");
        std::setvbuf(state->file, nullptr, _IOFBF, 1 << 20);
        LARGE_INTEGER frequency{};
        QueryPerformanceFrequency(&frequency);
        std::fprintf(state->file, "# aps5 critical path 1 steady_clock_ns qpc_hz %lld\n", static_cast<long long>(frequency.QuadPart));
        if (AddVectoredExceptionHandler(1, &watchHit) == nullptr) throw std::runtime_error("APS5_PROFILE_CRITICAL_PATH: the watch handler cannot be installed");
        auto flusherId = std::make_shared<std::atomic<DWORD>>(0);
        state->flusher = Libc::StartHostJThread([state, flusherId](std::stop_token token) {
            flusherId->store(GetCurrentThreadId(), std::memory_order_release);
            while (!token.stop_requested()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                drain(*state);
            }
            drain(*state);
        });
        while (flusherId->load(std::memory_order_acquire) == 0) std::this_thread::yield();
        const DWORD flusher = flusherId->load(std::memory_order_acquire);
        state->sampler = Libc::StartHostJThread([state, flusher](std::stop_token token) {
            Sampler sampler(*state);
            sampler.flusher = flusher;
            sampler.Run(token);
        });
    });
#endif
}

void Stop() {
    auto* state = log();
    if (state == nullptr) return;
    state->sampler.request_stop();
    if (state->sampler.joinable()) state->sampler.join();
    state->flusher.request_stop();
    if (state->flusher.joinable()) state->flusher.join();
    if (state->file != nullptr) {
        std::fclose(state->file);
        state->file = nullptr;
    }
}

}
