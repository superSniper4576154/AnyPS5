#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Diagnostics.hpp"
#include "prx/libc/include/HostThreadSlot.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <fstream>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <thread>

namespace AgcDriver::DriverDetail {

double TraceMs() {
    static const auto origin = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - origin).count();
}

namespace {

constexpr std::size_t MaxSkippedShaders = 256;
std::array<std::atomic<std::uint64_t>, MaxSkippedShaders> skippedShaders{};
std::atomic<std::size_t> skippedShaderCount{0};

std::optional<std::uint64_t> programAddress(std::string_view word) {
    if (word.starts_with("0x") || word.starts_with("0X")) word.remove_prefix(2);
    std::uint64_t address = 0;
    const auto [end, error] = std::from_chars(word.data(), word.data() + word.size(), address, 16);
    if (word.empty() || error != std::errc{} || end != word.data() + word.size()) return std::nullopt;
    return address;
}

void ReloadSkippedShaders(const std::filesystem::path& path) {
    static std::mutex reload;
    static std::filesystem::file_time_type seen{};
    const std::unique_lock lock(reload, std::try_to_lock);
    if (!lock.owns_lock()) return;
    std::error_code error;
    const auto stamp = std::filesystem::last_write_time(path, error);
    if (error || stamp == seen) return;
    seen = stamp;
    std::ifstream file(path);
    std::size_t count = 0;
    skippedShaderCount.store(0, std::memory_order_release);
    for (std::string word; count < MaxSkippedShaders && file >> word;) {
        if (word.starts_with('#')) {
            std::getline(file, word);
            continue;
        }
        const auto address = programAddress(word);
        if (!address) {
            std::fprintf(stderr, "[skip-shader] ignoring '%s' in %s: not a hexadecimal program address\n", word.c_str(), path.string().c_str());
            continue;
        }
        if (*address != 0) skippedShaders[count++].store(*address, std::memory_order_relaxed);
    }
    skippedShaderCount.store(count, std::memory_order_release);
    std::fprintf(stderr, "[skip-shader] %zu programs listed in %s\n", count, path.string().c_str());
}

}

bool SkippedShader(std::uint64_t address) {
    static const std::uint64_t single = [] { const char* text = std::getenv("APS5_SKIP_SHADER"); return text ? std::strtoull(text, nullptr, 16) : 0ull; }();
    static const std::optional<std::filesystem::path> file = [] {
#ifdef _WIN32
        const wchar_t* configured = _wgetenv(L"APS5_SKIP_SHADER_FILE");
#else
        const char* configured = std::getenv("APS5_SKIP_SHADER_FILE");
#endif
        return configured != nullptr ? std::optional<std::filesystem::path>(configured) : std::nullopt;
    }();
    if (address == 0) return false;
    if (address == single) return true;
    if (!file) return false;
    static std::atomic<std::chrono::steady_clock::rep> nextCheck{0};
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    auto due = nextCheck.load(std::memory_order_relaxed);
    if (now.count() >= due && nextCheck.compare_exchange_strong(due, std::chrono::duration_cast<std::chrono::steady_clock::duration>(now + std::chrono::milliseconds(500)).count(), std::memory_order_relaxed)) ReloadSkippedShaders(*file);
    const auto count = skippedShaderCount.load(std::memory_order_acquire);
    for (std::size_t index = 0; index < count; ++index) {
        if (skippedShaders[index].load(std::memory_order_relaxed) == address) return true;
    }
    return false;
}

bool SkipRefusedDraws() {
    static const bool skip = std::getenv("APS5_SKIP_REFUSED_DRAWS") != nullptr;
    return skip;
}

bool AsyncDrawCompile() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_ASYNC_DRAW_COMPILE");
        return text != nullptr && std::strcmp(text, "0") != 0;
    }();
    return enabled;
}

std::size_t AsyncComputePipelineWords() {
    static const std::size_t words = [] {
        const char* text = std::getenv("APS5_ASYNC_COMPUTE_WORDS");
        return text != nullptr ? static_cast<std::size_t>(std::strtoull(text, nullptr, 10)) : std::size_t{32768};
    }();
    return words;
}

std::chrono::milliseconds AsyncDispatchWait() {
    static const std::chrono::milliseconds wait = [] {
        const char* text = std::getenv("APS5_ASYNC_DISPATCH_WAIT_MS");
        return std::chrono::milliseconds(text != nullptr ? std::strtoll(text, nullptr, 10) : 1000);
    }();
    return wait;
}

std::chrono::milliseconds AsyncDispatchShortWait() {
    static const std::chrono::milliseconds wait = [] {
        const char* text = std::getenv("APS5_ASYNC_DISPATCH_SHORT_MS");
        return std::chrono::milliseconds(text != nullptr ? std::strtoll(text, nullptr, 10) : 250);
    }();
    return wait;
}

bool AsyncDrawWait() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_ASYNC_DRAW_WAIT");
        return text != nullptr && std::strcmp(text, "0") != 0;
    }();
    return enabled;
}

bool DispatchPipelineWait() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_DISPATCH_PIPELINE_WAIT");
        return text != nullptr && std::strcmp(text, "0") != 0;
    }();
    return enabled;
}

std::chrono::milliseconds AsyncDrawWaitLimit() {
    static const std::chrono::milliseconds limit = [] {
        const char* text = std::getenv("APS5_ASYNC_DRAW_WAIT_MS");
        return std::chrono::milliseconds(text != nullptr ? std::strtoll(text, nullptr, 10) : 5000);
    }();
    return limit;
}

namespace {

struct BackgroundWaitTag;

struct BackgroundWaitTotalsStorage {
    std::atomic<std::uint64_t> drawsWaited{0};
    std::atomic<std::uint64_t> drawWaitMicroseconds{0};
    std::atomic<std::uint64_t> drawsDropped{0};
    std::atomic<std::uint64_t> dispatchesWaited{0};
    std::atomic<std::uint64_t> dispatchWaitMicroseconds{0};
    std::atomic<std::uint64_t> dispatchesDropped{0};
    std::atomic<std::uint64_t> dispatchesShortWaited{0};
    std::atomic<std::uint64_t> dispatchShortWaitMicroseconds{0};
    std::atomic<std::uint64_t> dispatchesSharedWaits{0};
    std::atomic<std::uint64_t> pipelinesWaited{0};
    std::atomic<std::uint64_t> pipelineWaitMicroseconds{0};
    std::atomic<std::uint64_t> pipelineSkips{0};
    std::atomic<std::uint64_t> pipelineSkipsLocked{0};
};

BackgroundWaitTotalsStorage& backgroundWaitTotals() {
    static auto* totals = new BackgroundWaitTotalsStorage();
    return *totals;
}

struct BackgroundJobSignal {
    std::mutex mutex;
    std::condition_variable changed;
};

BackgroundJobSignal& backgroundJobSignal() {
    static auto* signal = new BackgroundJobSignal();
    return *signal;
}

struct BackgroundWaitBudget {
    std::mutex mutex;
    std::chrono::steady_clock::time_point windowStart{};
    std::chrono::steady_clock::duration spent{};
    std::chrono::steady_clock::duration shortSpent{};
};

BackgroundWaitBudget& backgroundWaitBudget() {
    static auto* budget = new BackgroundWaitBudget();
    return *budget;
}

constexpr auto BackgroundWaitWindow = std::chrono::seconds(10);

struct BackgroundWaitGrant {
    std::chrono::steady_clock::time_point window{};
    std::chrono::steady_clock::duration shortPart{};
    std::chrono::steady_clock::duration budgetPart{};
};

std::chrono::steady_clock::duration Remaining(std::chrono::steady_clock::duration allowance, std::chrono::steady_clock::duration spent) {
    return spent < allowance ? allowance - spent : std::chrono::steady_clock::duration{};
}

BackgroundWaitGrant takeBackgroundWait(bool shortWanted, std::chrono::steady_clock::time_point now) {
    auto& budget = backgroundWaitBudget();
    std::lock_guard lock(budget.mutex);
    if (now - budget.windowStart >= BackgroundWaitWindow) {
        budget.windowStart = now;
        budget.spent = {};
        budget.shortSpent = {};
    }
    const std::chrono::steady_clock::duration cap = AsyncDispatchWait();
    BackgroundWaitGrant grant;
    grant.window = budget.windowStart;
    if (shortWanted && AsyncDispatchShortWait().count() > 0) {
        const std::chrono::steady_clock::duration shortWait = AsyncDispatchShortWait();
        grant.shortPart = std::min({shortWait, cap, Remaining(4 * cap, budget.shortSpent)});
        budget.shortSpent += grant.shortPart;
    }
    grant.budgetPart = std::min(cap - grant.shortPart, Remaining(2 * cap, budget.spent));
    budget.spent += grant.budgetPart;
    return grant;
}

void returnBackgroundWait(const BackgroundWaitGrant& grant, std::chrono::steady_clock::duration waited) {
    auto& budget = backgroundWaitBudget();
    std::lock_guard lock(budget.mutex);
    if (budget.windowStart != grant.window) return;
    const auto usedShort = std::min(waited, grant.shortPart);
    const auto usedBudget = std::min(waited - usedShort, grant.budgetPart);
    budget.shortSpent -= std::min(budget.shortSpent, grant.shortPart - usedShort);
    budget.spent -= std::min(budget.spent, grant.budgetPart - usedBudget);
}

struct DroppedDispatches {
    std::mutex mutex;
    std::map<std::uint64_t, std::uint64_t> dropped;
};

DroppedDispatches& droppedDispatches() {
    static auto* dropped = new DroppedDispatches();
    return *dropped;
}

}

BackgroundWaitScope::BackgroundWaitScope(BackgroundWaitKind kind) : kind(kind) {
    if (kind == BackgroundWaitKind::Draw && !AsyncDrawWait()) return;
    previous = HostThreadSlot<BackgroundWaitScope*, BackgroundWaitTag>::Get();
    HostThreadSlot<BackgroundWaitScope*, BackgroundWaitTag>::Set(this);
    installed = true;
}

BackgroundWaitScope::~BackgroundWaitScope() {
    if (!installed) return;
    HostThreadSlot<BackgroundWaitScope*, BackgroundWaitTag>::Set(previous);
    if (!blocked) return;
    const auto microseconds = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(blockedFor).count());
    auto& totals = backgroundWaitTotals();
    if (kind == BackgroundWaitKind::Draw) {
        totals.drawsWaited.fetch_add(1, std::memory_order_relaxed);
        totals.drawWaitMicroseconds.fetch_add(microseconds, std::memory_order_relaxed);
    } else {
        totals.dispatchesWaited.fetch_add(1, std::memory_order_relaxed);
        totals.dispatchWaitMicroseconds.fetch_add(microseconds, std::memory_order_relaxed);
    }
}

bool BackgroundWaitDemanded() {
    return AsyncDrawWait() && HostThreadSlot<BackgroundWaitScope*, BackgroundWaitTag>::Get() != nullptr;
}

void NoteBackgroundJobFinished() {
    auto& signal = backgroundJobSignal();
    {
        std::lock_guard lock(signal.mutex);
    }
    signal.changed.notify_all();
}

bool AwaitBackgroundJob(std::mutex& mutex, const bool& finished, BackgroundWaitState& state, BackgroundJobCost cost) {
    auto* const scope = HostThreadSlot<BackgroundWaitScope*, BackgroundWaitTag>::Get();
    const bool limited = AsyncDrawWait();
    std::chrono::steady_clock::time_point deadline;
    bool budgeted = false;
    bool shared = false;
    BackgroundWaitGrant grant;
    const auto start = std::chrono::steady_clock::now();
    {
        std::lock_guard lock(mutex);
        if (finished) return true;
        if (scope == nullptr) return false;
        if (limited) {
            const auto limit = AsyncDrawWaitLimit();
            if (limit.count() <= 0) return false;
            if (!state.waited) {
                state.waited = true;
                state.deadline = start + limit;
            }
            deadline = state.deadline;
        } else if (state.waited) {
            if (start >= state.deadline) return false;
            deadline = state.deadline;
            shared = true;
        } else {
            if (AsyncDispatchWait().count() <= 0) return false;
            state.waited = true;
            grant = takeBackgroundWait(cost != BackgroundJobCost::Slow, start);
            state.deadline = start + grant.shortPart + grant.budgetPart;
            deadline = state.deadline;
            budgeted = true;
        }
    }
    if (start >= deadline) {
        if (budgeted) returnBackgroundWait(grant, {});
        return false;
    }
    auto& signal = backgroundJobSignal();
    bool done = false;
    while (true) {
        {
            std::lock_guard lock(mutex);
            done = finished;
        }
        const auto now = std::chrono::steady_clock::now();
        if (done || now >= deadline) break;
        std::unique_lock lock(signal.mutex);
        signal.changed.wait_for(lock, std::min<std::chrono::steady_clock::duration>(deadline - now, std::chrono::milliseconds(2)));
    }
    const auto waited = std::chrono::steady_clock::now() - start;
    auto& totals = backgroundWaitTotals();
    if (budgeted) {
        returnBackgroundWait(grant, waited);
        if (done && grant.shortPart.count() > 0 && waited <= grant.shortPart) {
            totals.dispatchesShortWaited.fetch_add(1, std::memory_order_relaxed);
            totals.dispatchShortWaitMicroseconds.fetch_add(static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(waited).count()), std::memory_order_relaxed);
        }
    }
    if (shared) totals.dispatchesSharedWaits.fetch_add(1, std::memory_order_relaxed);
    scope->blocked = true;
    scope->blockedFor += waited;
    return done;
}

BackgroundWaitCounts BackgroundWaitTotals() {
    const auto& totals = backgroundWaitTotals();
    BackgroundWaitCounts counts;
    counts.drawsWaited = totals.drawsWaited.load(std::memory_order_relaxed);
    counts.drawWaitMs = static_cast<double>(totals.drawWaitMicroseconds.load(std::memory_order_relaxed)) / 1000.0;
    counts.drawsDropped = totals.drawsDropped.load(std::memory_order_relaxed);
    counts.dispatchesWaited = totals.dispatchesWaited.load(std::memory_order_relaxed);
    counts.dispatchWaitMs = static_cast<double>(totals.dispatchWaitMicroseconds.load(std::memory_order_relaxed)) / 1000.0;
    counts.dispatchesDropped = totals.dispatchesDropped.load(std::memory_order_relaxed);
    counts.dispatchesShortWaited = totals.dispatchesShortWaited.load(std::memory_order_relaxed);
    counts.dispatchShortWaitMs = static_cast<double>(totals.dispatchShortWaitMicroseconds.load(std::memory_order_relaxed)) / 1000.0;
    counts.dispatchesSharedWaits = totals.dispatchesSharedWaits.load(std::memory_order_relaxed);
    counts.pipelinesWaited = totals.pipelinesWaited.load(std::memory_order_relaxed);
    counts.pipelineWaitMs = static_cast<double>(totals.pipelineWaitMicroseconds.load(std::memory_order_relaxed)) / 1000.0;
    counts.pipelineSkips = totals.pipelineSkips.load(std::memory_order_relaxed);
    counts.pipelineSkipsLocked = totals.pipelineSkipsLocked.load(std::memory_order_relaxed);
    return counts;
}

void NotePipelineWaited(std::chrono::microseconds waited) {
    auto& totals = backgroundWaitTotals();
    totals.pipelinesWaited.fetch_add(1, std::memory_order_relaxed);
    totals.pipelineWaitMicroseconds.fetch_add(static_cast<std::uint64_t>(waited.count()), std::memory_order_relaxed);
}

void NotePipelineSkipped(bool locked) {
    auto& totals = backgroundWaitTotals();
    totals.pipelineSkips.fetch_add(1, std::memory_order_relaxed);
    if (locked) totals.pipelineSkipsLocked.fetch_add(1, std::memory_order_relaxed);
}

void NoteDrawDropped() {
    backgroundWaitTotals().drawsDropped.fetch_add(1, std::memory_order_relaxed);
}

void NoteDispatchDropped(std::uint64_t address) {
    backgroundWaitTotals().dispatchesDropped.fetch_add(1, std::memory_order_relaxed);
    auto& dropped = droppedDispatches();
    std::lock_guard lock(dropped.mutex);
    if (dropped.dropped[address]++ == 0) std::fprintf(stderr, "[dispatch] dropping the dispatches of compute shader 0x%llx while its shader is prepared in the background (APS5_ASYNC_DRAW_COMPILE)\n", static_cast<unsigned long long>(address));
}

void NoteDispatchRecorded(std::uint64_t address) {
    auto& dropped = droppedDispatches();
    std::lock_guard lock(dropped.mutex);
    if (dropped.dropped.empty()) return;
    const auto found = dropped.dropped.find(address);
    if (found == dropped.dropped.end()) return;
    std::fprintf(stderr, "[dispatch] compute shader 0x%llx: its shader is prepared after %llu dropped dispatches\n", static_cast<unsigned long long>(address), static_cast<unsigned long long>(found->second));
    dropped.dropped.erase(found);
}

namespace {

struct RefusedShaders {
    std::mutex mutex;
    std::set<std::uint64_t> reported;
};

RefusedShaders& refusedShaders() {
    static RefusedShaders shaders;
    return shaders;
}

}

void ReportRefusedDraw(const RefusedDraw& refused) {
    auto& shaders = refusedShaders();
    {
        std::lock_guard lock(shaders.mutex);
        if (!shaders.reported.insert(refused.address).second) return;
    }
    const std::string_view what = refused.what();
    const auto line = what.substr(0, what.find('\n'));
    std::fprintf(stderr, "[gpu] APS5_SKIP_REFUSED_DRAWS: skipping the draws that use shader 0x%llx: %.*s\n", static_cast<unsigned long long>(refused.address), static_cast<int>(line.size()), line.data());
}

bool SkipRefusedDispatches() {
    static const bool skip = std::getenv("APS5_SKIP_REFUSED_DISPATCHES") != nullptr;
    return skip;
}

void ReportRefusedDispatch(std::uint64_t address, std::string_view reason) {
    auto& shaders = refusedShaders();
    {
        std::lock_guard lock(shaders.mutex);
        if (!shaders.reported.insert(address).second) return;
    }
    const auto line = reason.substr(0, reason.find('\n'));
    std::fprintf(stderr, "[gpu] APS5_SKIP_REFUSED_DISPATCHES: skipping the dispatches that use shader 0x%llx: %.*s\n", static_cast<unsigned long long>(address), static_cast<int>(line.size()), line.data());
}

bool RefusedDispatch(std::uint64_t address) {
    if (!SkipRefusedDispatches()) return false;
    auto& shaders = refusedShaders();
    std::lock_guard lock(shaders.mutex);
    return shaders.reported.contains(address);
}

std::size_t MaxComputeSpirvWords() {
    static const std::size_t words = [] {
        const char* text = std::getenv("APS5_MAX_COMPUTE_SPIRV_WORDS");
        return text != nullptr ? static_cast<std::size_t>(std::strtoull(text, nullptr, 10)) : std::size_t{0};
    }();
    return words;
}

std::optional<std::size_t> RefusedShaderCount() {
    if (!SkipRefusedDraws() && !SkipRefusedDispatches()) return std::nullopt;
    auto& shaders = refusedShaders();
    std::lock_guard lock(shaders.mutex);
    return shaders.reported.size();
}

void require(bool condition, const char* reason) {
    if (!condition) {
        throw std::runtime_error(std::string("AGC driver: ") + reason);
    }
}

std::uint32_t readRegister(const Registers& registers, std::uint32_t offset) {
    const auto it = registers.find(offset);
    require(it != registers.end(), "required shader register has not been written");
    return it->second;
}

std::uint32_t readUserData(const Registers& shader, std::uint32_t offset) {
    const auto it = shader.find(offset);
    return it == shader.end() ? 0u : it->second;
}

}
