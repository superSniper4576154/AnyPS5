#include "prx/libSceAgcDriver/Execution/include/Driver/Synchronization/GpuLabelSync.hpp"
#include "prx/libSceAgcDriver/Execution/include/Pm4.hpp"
#include "prx/libSceAgcDriver/Execution/include/ProfileOutput.hpp"
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace AgcDriver::DriverDetail::GpuLabelSync {

namespace {

struct AtomicCounters {
    std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(Taken::Count)> taken{};
    std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(Fallback::Count)> fallbacks{};
    std::atomic<std::uint64_t> parkedWaits{0}, parks{0}, parkNs{0}, timelineWaits{0}, timelineNs{0}, fallbackNs{0}, labelChecks{0}, labelCheckNs{0};
};

AtomicCounters& counters() {
    static AtomicCounters values;
    return values;
}

struct ProgressEvent {
    std::mutex mutex;
    std::condition_variable changed;
    std::atomic<std::uint64_t> sequence{0};
    std::atomic<std::uint32_t> parked{0};
};

ProgressEvent& progress() {
    static ProgressEvent event;
    return event;
}

std::uint64_t nanosecondsSince(std::chrono::steady_clock::time_point begin) {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - begin).count());
}

}

bool Enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_GPU_LABEL_SYNC");
        return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

bool MonotonicCompare(std::span<const std::uint32_t> packet) {
    const auto opcode = packet.empty() ? 0u : (packet[0] >> 8u) & 0xffu;
    if (!((opcode == 0x3cu && packet.size() == 7) || (opcode == 0x93u && packet.size() == 9))) return false;
    if (((packet[1] >> 4u) & 3u) != 1u) return false;
    const auto wait = Pm4::DecodeWait(packet);
    const std::uint64_t fullMask = wait.bytes == 8 ? ~std::uint64_t{0} : 0xffffffffull;
    if ((wait.mask & fullMask) != fullMask) return false;
    return wait.function == 3 || wait.function == 5 || wait.function == 6;
}

void CountTaken(Taken taken) {
    counters().taken[static_cast<std::size_t>(taken)].fetch_add(1, std::memory_order_relaxed);
}

void CountFallback(Fallback reason, std::uint64_t waitedNs) {
    counters().fallbacks[static_cast<std::size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
    counters().fallbackNs.fetch_add(waitedNs, std::memory_order_relaxed);
}

void CountPark(std::uint64_t parkedNs, bool firstOfWait) {
    auto& values = counters();
    values.parks.fetch_add(1, std::memory_order_relaxed);
    values.parkNs.fetch_add(parkedNs, std::memory_order_relaxed);
    if (firstOfWait) values.parkedWaits.fetch_add(1, std::memory_order_relaxed);
}

void CountTimelineWait(std::uint64_t waitedNs) {
    counters().timelineWaits.fetch_add(1, std::memory_order_relaxed);
    counters().timelineNs.fetch_add(waitedNs, std::memory_order_relaxed);
}

void CountLabelCheck(std::uint64_t checkNs) {
    counters().labelChecks.fetch_add(1, std::memory_order_relaxed);
    counters().labelCheckNs.fetch_add(checkNs, std::memory_order_relaxed);
}

Counters Snapshot() {
    auto& values = counters();
    Counters snapshot;
    for (std::size_t index = 0; index < snapshot.taken.size(); ++index) snapshot.taken[index] = values.taken[index].load(std::memory_order_relaxed);
    for (std::size_t index = 0; index < snapshot.fallbacks.size(); ++index) snapshot.fallbacks[index] = values.fallbacks[index].load(std::memory_order_relaxed);
    snapshot.parkedWaits = values.parkedWaits.load(std::memory_order_relaxed);
    snapshot.parks = values.parks.load(std::memory_order_relaxed);
    snapshot.parkNs = values.parkNs.load(std::memory_order_relaxed);
    snapshot.timelineWaits = values.timelineWaits.load(std::memory_order_relaxed);
    snapshot.timelineNs = values.timelineNs.load(std::memory_order_relaxed);
    snapshot.fallbackNs = values.fallbackNs.load(std::memory_order_relaxed);
    snapshot.labelChecks = values.labelChecks.load(std::memory_order_relaxed);
    snapshot.labelCheckNs = values.labelCheckNs.load(std::memory_order_relaxed);
    return snapshot;
}

std::uint64_t Sequence() {
    return progress().sequence.load(std::memory_order_acquire);
}

void NoteProgress() {
    auto& event = progress();
    event.sequence.fetch_add(1, std::memory_order_acq_rel);
    if (event.parked.load(std::memory_order_acquire) == 0) return;
    {
        std::lock_guard lock(event.mutex);
    }
    event.changed.notify_all();
}

void Park(std::uint64_t seen, std::chrono::microseconds limit) {
    auto& event = progress();
    std::unique_lock lock(event.mutex);
    event.parked.fetch_add(1, std::memory_order_acq_rel);
    event.changed.wait_for(lock, limit, [&] { return event.sequence.load(std::memory_order_acquire) != seen; });
    event.parked.fetch_sub(1, std::memory_order_acq_rel);
}

void Report() {
    static std::atomic<std::int64_t> lastReport{0};
    static Counters reported;
    static std::mutex reportMutex;
    if (!Enabled()) return;
    const auto now = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    auto last = lastReport.load(std::memory_order_relaxed);
    if (now - last < 10 || !lastReport.compare_exchange_strong(last, now, std::memory_order_relaxed)) return;
    std::lock_guard lock(reportMutex);
    const auto current = Snapshot();
    const auto delta = [](std::uint64_t now, std::uint64_t before) { return static_cast<unsigned long long>(now - before); };
    const auto ms = [](std::uint64_t now, std::uint64_t before) { return static_cast<double>(now - before) / 1e6; };
    AgcDriver::ProfilePrint_nid_no_patch("[gpu-label-sync] (10 s): GPU-side waits: %s %llu, %s %llu (%llu timeline waits, %.1f ms); %llu waits parked behind a known GPU producer (%llu parks, %.1f ms); CPU fallbacks: %s %llu, %s %llu, %s %llu, %s %llu, %s %llu, %s %llu (%.1f ms waiting); queued-label checks %llu, %.1f ms\n",
                                         TakenNames[0], delta(current.taken[0], reported.taken[0]), TakenNames[1], delta(current.taken[1], reported.taken[1]), delta(current.timelineWaits, reported.timelineWaits), ms(current.timelineNs, reported.timelineNs),
                                         delta(current.parkedWaits, reported.parkedWaits), delta(current.parks, reported.parks), ms(current.parkNs, reported.parkNs), FallbackNames[0], delta(current.fallbacks[0], reported.fallbacks[0]), FallbackNames[1], delta(current.fallbacks[1], reported.fallbacks[1]),
                                         FallbackNames[2], delta(current.fallbacks[2], reported.fallbacks[2]), FallbackNames[3], delta(current.fallbacks[3], reported.fallbacks[3]), FallbackNames[4], delta(current.fallbacks[4], reported.fallbacks[4]), FallbackNames[5], delta(current.fallbacks[5], reported.fallbacks[5]), ms(current.fallbackNs, reported.fallbackNs),
                                         delta(current.labelChecks, reported.labelChecks), ms(current.labelCheckNs, reported.labelCheckNs));
    reported = current;
}

WaitRecord::~WaitRecord() {
    if (!active) return;
    if (taken) {
        CountTaken(takenKind);
        return;
    }
    if (fell) {
        CountFallback(reason, nanosecondsSince(begin));
        return;
    }
    if (!parked) CountFallback(Fallback::Polled, nanosecondsSince(begin));
}

void WaitRecord::Begin() {
    if (active) return;
    active = true;
    begin = std::chrono::steady_clock::now();
}

void WaitRecord::Take(Taken kind) {
    if (!active || taken) return;
    taken = true;
    takenKind = kind;
}

void WaitRecord::Fall(Fallback why) {
    if (!active || fell || taken) return;
    fell = true;
    reason = why;
}

void WaitRecord::Parked(std::uint64_t parkedNs) {
    if (!active) return;
    CountPark(parkedNs, !parked);
    parked = true;
}

}
