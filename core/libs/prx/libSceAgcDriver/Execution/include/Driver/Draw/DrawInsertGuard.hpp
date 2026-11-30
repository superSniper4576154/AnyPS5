#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_DRAW_DRAWINSERTGUARD_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_DRAW_DRAWINSERTGUARD_HPP

#include <cstdint>
#include <mutex>

namespace AgcDriver::DriverDetail {

class DrawInsertGuard {
public:
    static constexpr std::uint64_t Window = 4096;
    static constexpr std::uint64_t ProbeEvery = 16;
    static constexpr std::uint64_t HitShare = 32;
    static constexpr std::uint64_t MinimumInserts = 64;

    void NoteLookup() {
        std::lock_guard lock(mutex);
        if (++lookups < Window) return;
        const bool thrashing = inserts >= MinimumInserts && evictions * 2 >= inserts && hits * HitShare < lookups;
        suppressing = thrashing;
        lookups = inserts = evictions = hits = 0;
    }

    void NoteHit() {
        std::lock_guard lock(mutex);
        ++hits;
    }

    void NoteInsert() {
        std::lock_guard lock(mutex);
        ++inserts;
    }

    void NoteEviction() {
        std::lock_guard lock(mutex);
        ++evictions;
    }

    bool AllowInsert() {
        std::lock_guard lock(mutex);
        if (!suppressing) return true;
        return ++suppressed % ProbeEvery == 0;
    }

    bool Suppressing() {
        std::lock_guard lock(mutex);
        return suppressing;
    }

private:
    std::mutex mutex;
    std::uint64_t lookups = 0;
    std::uint64_t inserts = 0;
    std::uint64_t evictions = 0;
    std::uint64_t hits = 0;
    std::uint64_t suppressed = 0;
    bool suppressing = false;
};

}

#endif
