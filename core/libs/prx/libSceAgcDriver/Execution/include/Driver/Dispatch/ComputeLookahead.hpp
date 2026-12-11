#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_DISPATCH_COMPUTELOOKAHEAD_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_DISPATCH_COMPUTELOOKAHEAD_HPP

#include "Recompiler.hpp"
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <set>

namespace AgcDriver::DriverDetail::ComputeLookahead {

struct SubmissionState {
    std::uint64_t serial = 0;
    std::uint32_t queue = 0;
    bool started = false;
    unsigned scans = 0;
    std::chrono::steady_clock::time_point retryAt{};
    std::set<std::size_t> attempted;
};

struct Progress {
    std::mutex mutex;
    std::atomic<std::uint64_t> serial{0};
    std::atomic<std::size_t> executing{0};
};

enum class ScanOutcome { Done, More, Pending };

constexpr unsigned ScansPerSubmission = 8;

struct Totals {
    std::atomic<std::uint64_t> scans{0};
    std::atomic<std::uint64_t> resolved{0};
    std::atomic<std::uint64_t> started{0};
    std::atomic<std::uint64_t> small{0};
    std::atomic<std::uint64_t> pending{0};
    std::atomic<std::uint64_t> failed{0};
    std::atomic<std::uint64_t> hits{0};
    std::atomic<std::uint64_t> misses{0};
};

struct WaitTotals {
    std::atomic<std::uint64_t> waits{0};
    std::atomic<std::uint64_t> notRunning{0};
    std::atomic<std::uint64_t> handedToPool{0};
};

[[nodiscard]] Totals& Counters();
[[nodiscard]] WaitTotals& Waits();
[[nodiscard]] std::atomic<unsigned>& DemandWaiters();
[[nodiscard]] bool PrebuildDuringDemand();
[[nodiscard]] std::chrono::milliseconds PoolStartGrace();
[[nodiscard]] std::uint64_t BuildKey(const ShaderRecompiler::SpirvContentHash& hash);
void HoldSpeculativeBuild();
[[nodiscard]] bool Enabled();
[[nodiscard]] bool Blocking();
[[nodiscard]] unsigned AsyncThreads();
[[nodiscard]] unsigned AsyncGroupThreads();
[[nodiscard]] std::uint64_t MinimumWords();
[[nodiscard]] std::size_t MaximumResolved();
[[nodiscard]] std::chrono::milliseconds MaximumWait();
[[nodiscard]] std::size_t RescanLimit();
[[nodiscard]] std::uint64_t FruitlessLimit();
[[nodiscard]] std::chrono::steady_clock::time_point ScanDeadline(std::chrono::steady_clock::time_point now);
[[nodiscard]] bool ReadyToScan(const SubmissionState& state, std::chrono::steady_clock::time_point now);
void SettleScan(SubmissionState& state, ScanOutcome outcome, std::chrono::steady_clock::time_point now);
[[nodiscard]] bool WorthResolving(std::uint64_t address);
void NoteResolvedAhead(std::uint64_t address, bool startedPipeline);
void LogReason(unsigned reason, std::uint32_t queue, std::uint64_t serial, std::size_t from);
void NoteProgram(std::uint64_t address, std::size_t words);
void NoteStarted(const ShaderRecompiler::SpirvContentHash& hash, std::uint64_t address, std::size_t words);
void NoteDispatched(const ShaderRecompiler::SpirvContentHash& hash, std::uint64_t address, std::size_t words, bool pipelinePresent);

}

#endif
