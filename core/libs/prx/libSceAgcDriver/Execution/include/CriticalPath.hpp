#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_CRITICALPATH_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_CRITICALPATH_HPP

#include <chrono>
#include <cstddef>
#include <cstdint>

namespace AgcDriver::CriticalPath {

enum class Kind : std::uint32_t {
    Origin,
    Present,
    SubmitBegin,
    Submit,
    SubmitEnd,
    Batch,
    GpuWait,
    RoomWait,
    LabelWrite,
    WaitBegin,
    WaitChange,
    WaitEnd,
    Write,
    State,
    Watch,
    Lost,
    Idle,
    MutexRelease,
    Count
};

bool Enabled();
bool Recording();
void Record(Kind kind, std::uint64_t a = 0, std::uint64_t b = 0, std::uint64_t c = 0, std::uint64_t d = 0);
void RecordSpan(Kind kind, std::chrono::steady_clock::time_point begin, std::uint64_t a = 0, std::uint64_t b = 0, std::uint64_t c = 0);
void NameThread(const char* role);
bool Watched(std::uint64_t address, std::size_t bytes);
void NotePresent(std::chrono::steady_clock::time_point at, std::uint64_t present, bool opened);
void Start();
void Stop();

}

#endif
