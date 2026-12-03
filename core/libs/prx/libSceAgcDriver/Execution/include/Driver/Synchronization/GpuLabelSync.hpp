#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_SYNCHRONIZATION_GPULABELSYNC_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_SYNCHRONIZATION_GPULABELSYNC_HPP

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>

namespace AgcDriver::DriverDetail::GpuLabelSync {

enum class Taken : std::uint8_t { InQueue, Timeline, Count };

enum class Fallback : std::uint8_t { Compare, NoProducer, ProducerBlocked, Refused, NoTimeline, Polled, Count };

inline constexpr std::array<const char*, static_cast<std::size_t>(Taken::Count)> TakenNames{"in-queue", "timeline"};

inline constexpr std::array<const char*, static_cast<std::size_t>(Fallback::Count)> FallbackNames{"compare", "no-producer", "producer-blocked", "refused", "no-timeline", "polled"};

struct Counters {
    std::array<std::uint64_t, static_cast<std::size_t>(Taken::Count)> taken{};
    std::array<std::uint64_t, static_cast<std::size_t>(Fallback::Count)> fallbacks{};
    std::uint64_t parkedWaits = 0;
    std::uint64_t parks = 0;
    std::uint64_t parkNs = 0;
    std::uint64_t timelineWaits = 0;
    std::uint64_t timelineNs = 0;
    std::uint64_t fallbackNs = 0;
    std::uint64_t labelChecks = 0;
    std::uint64_t labelCheckNs = 0;
};

bool Enabled();

bool MonotonicCompare(std::span<const std::uint32_t> packet);

void CountTaken(Taken taken);

void CountFallback(Fallback reason, std::uint64_t waitedNs);

void CountPark(std::uint64_t parkedNs, bool firstOfWait);

void CountTimelineWait(std::uint64_t waitedNs);

void CountLabelCheck(std::uint64_t checkNs);

Counters Snapshot();

std::uint64_t Sequence();

void NoteProgress();

void Park(std::uint64_t seen, std::chrono::microseconds limit);

void Report();

class WaitRecord {
public:
    WaitRecord() = default;
    WaitRecord(const WaitRecord&) = delete;
    WaitRecord& operator=(const WaitRecord&) = delete;
    ~WaitRecord();

    void Begin();
    void Take(Taken taken);
    void Fall(Fallback reason);
    void Parked(std::uint64_t parkedNs);

private:
    bool active = false;
    bool parked = false;
    bool taken = false;
    bool fell = false;
    Taken takenKind = Taken::InQueue;
    Fallback reason = Fallback::Polled;
    std::chrono::steady_clock::time_point begin{};
};

}

#endif
