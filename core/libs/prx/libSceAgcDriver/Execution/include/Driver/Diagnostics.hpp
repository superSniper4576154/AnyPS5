#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_DIAGNOSTICS_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_DIAGNOSTICS_HPP

#include "prx/libSceAgcDriver/Execution/include/QueueState.hpp"
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace AgcDriver::DriverDetail {

double TraceMs();

bool SkippedShader(std::uint64_t address);

class RefusedDraw final : public std::runtime_error {
public:
    RefusedDraw(std::uint64_t address, const std::string& what) : std::runtime_error(what), address(address) {}
    std::uint64_t address;
};

class DrawCompilePending final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

bool SkipRefusedDraws();
bool AsyncDrawCompile();
std::size_t AsyncComputePipelineWords();
std::chrono::milliseconds AsyncDispatchWait();
std::chrono::milliseconds AsyncDispatchShortWait();
bool AsyncDrawWait();
std::chrono::milliseconds AsyncDrawWaitLimit();
bool DispatchPipelineWait();
bool GenericDispatch();

enum class BackgroundWaitKind : std::uint8_t { Dispatch, Draw, Program };

enum class BackgroundJobCost : std::uint8_t { Unknown, Short, Slow };

struct BackgroundWaitState {
    bool waited = false;
    std::chrono::steady_clock::time_point deadline{};
};

struct BackgroundWaitCounts {
    std::uint64_t drawsWaited = 0;
    double drawWaitMs = 0;
    std::uint64_t drawsDropped = 0;
    std::uint64_t dispatchesWaited = 0;
    double dispatchWaitMs = 0;
    std::uint64_t dispatchesDropped = 0;
    std::uint64_t dispatchesShortWaited = 0;
    double dispatchShortWaitMs = 0;
    std::uint64_t dispatchesSharedWaits = 0;
    std::uint64_t pipelinesWaited = 0;
    double pipelineWaitMs = 0;
    std::uint64_t pipelineSkips = 0;
    std::uint64_t pipelineSkipsLocked = 0;
};

class BackgroundWaitScope {
public:
    explicit BackgroundWaitScope(BackgroundWaitKind kind = BackgroundWaitKind::Dispatch);
    ~BackgroundWaitScope();
    BackgroundWaitScope(const BackgroundWaitScope&) = delete;
    BackgroundWaitScope& operator=(const BackgroundWaitScope&) = delete;

private:
    friend bool AwaitBackgroundJob(std::mutex& mutex, const bool& finished, BackgroundWaitState& state, BackgroundJobCost cost);
    friend bool BackgroundWaitDemanded();
    BackgroundWaitKind kind;
    BackgroundWaitScope* previous = nullptr;
    bool installed = false;
    bool blocked = false;
    std::chrono::steady_clock::duration blockedFor{};
};

bool AwaitBackgroundJob(std::mutex& mutex, const bool& finished, BackgroundWaitState& state, BackgroundJobCost cost = BackgroundJobCost::Unknown);
void NoteBackgroundJobFinished();
bool BackgroundWaitDemanded();
BackgroundWaitCounts BackgroundWaitTotals();
void NoteDrawDropped();
void NotePipelineWaited(std::chrono::microseconds waited);
void NotePipelineSkipped(bool locked);
void NoteDispatchDropped(std::uint64_t address);
void NoteDispatchRecorded(std::uint64_t address);

struct PipelineGateCounts {
    std::uint64_t ready = 0;
    std::uint64_t blocked = 0;
    std::uint64_t blockedNew = 0;
    std::uint64_t blockedBuilding = 0;
    double blockedMs = 0;
    std::uint64_t newPrograms = 0;
    std::uint64_t preparationWaits = 0;
    double preparationWaitMs = 0;
};

PipelineGateCounts PipelineGateTotals();
void NotePipelineGateReady();
void NotePipelineGateBlocked(std::uint64_t address, std::size_t words, bool newProgram, std::chrono::microseconds blocked);

void ReportRefusedDraw(const RefusedDraw& refused);
std::optional<std::size_t> RefusedShaderCount();

bool SkipRefusedDispatches();
void ReportRefusedDispatch(std::uint64_t address, std::string_view reason);
bool RefusedDispatch(std::uint64_t address);
std::size_t MaxComputeSpirvWords();

void require(bool condition, const char* reason);

std::uint32_t readRegister(const Registers& registers, std::uint32_t offset);

std::uint32_t readUserData(const Registers& shader, std::uint32_t offset);

}

#endif
