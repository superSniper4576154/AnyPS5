#include "prx/libSceAgcDriver/Execution/include/Driver/Draw/DrawInsertGuard.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>

using AgcDriver::DriverDetail::DrawInsertGuard;

static void expect(bool condition, const char* message) {
    if (!condition) {
        std::printf("FAIL: %s\n", message);
        std::exit(1);
    }
}

static void window(DrawInsertGuard& guard, std::uint64_t inserts, std::uint64_t evictions, std::uint64_t hits) {
    for (std::uint64_t i = 0; i < inserts; ++i) guard.NoteInsert();
    for (std::uint64_t i = 0; i < evictions; ++i) guard.NoteEviction();
    for (std::uint64_t i = 0; i < hits; ++i) guard.NoteHit();
    for (std::uint64_t i = 0; i < DrawInsertGuard::Window; ++i) guard.NoteLookup();
}

static void testAllowsEverythingUntilAWindowEnds() {
    DrawInsertGuard guard;
    for (std::uint64_t i = 0; i < DrawInsertGuard::Window - 1; ++i) guard.NoteLookup();
    for (int i = 0; i < 100; ++i) expect(guard.AllowInsert(), "an unfinished window suppresses inserts");
    expect(!guard.Suppressing(), "an unfinished window turned the guard on");
}

static void testThrashingWithoutHitsSuppressesAllButProbes() {
    DrawInsertGuard guard;
    window(guard, 4096, 4096, 0);
    expect(guard.Suppressing(), "a window of evicted inserts without hits did not suppress");
    std::uint64_t allowed = 0;
    for (std::uint64_t i = 0; i < DrawInsertGuard::ProbeEvery * 10; ++i) allowed += guard.AllowInsert() ? 1 : 0;
    expect(allowed == 10, "suppression did not allow exactly one insert in every probe interval");
}

static void testHitsKeepInsertsOn() {
    DrawInsertGuard guard;
    window(guard, 4096, 4096, DrawInsertGuard::Window / DrawInsertGuard::HitShare);
    expect(!guard.Suppressing(), "a window with enough hits suppressed");
    for (int i = 0; i < 64; ++i) expect(guard.AllowInsert(), "inserts were refused while hits pay for them");
}

static void testNoEvictionsKeepInsertsOn() {
    DrawInsertGuard guard;
    window(guard, 4096, 0, 0);
    expect(!guard.Suppressing(), "a cache that is not evicting suppressed inserts");
}

static void testTooFewInsertsKeepInsertsOn() {
    DrawInsertGuard guard;
    window(guard, DrawInsertGuard::MinimumInserts - 1, DrawInsertGuard::MinimumInserts - 1, 0);
    expect(!guard.Suppressing(), "too few inserts to judge still suppressed");
}

static void testRecoversWhenTheCacheStopsThrashing() {
    DrawInsertGuard guard;
    window(guard, 4096, 4096, 0);
    expect(guard.Suppressing(), "the guard did not turn on");
    window(guard, 256, 0, 0);
    expect(!guard.Suppressing(), "the guard stayed on after the evictions stopped");
    window(guard, 4096, 4096, 0);
    expect(guard.Suppressing(), "the guard did not turn on again");
    window(guard, 256, 256, 400);
    expect(!guard.Suppressing(), "the guard stayed on after hits appeared");
}

static void testWindowsDoNotCarryCounts() {
    DrawInsertGuard guard;
    window(guard, 4096, 4096, 0);
    expect(guard.Suppressing(), "the guard did not turn on");
    window(guard, 0, 0, 0);
    expect(!guard.Suppressing(), "a window without inserts kept the guard on");
}

int main() {
    testAllowsEverythingUntilAWindowEnds();
    testThrashingWithoutHitsSuppressesAllButProbes();
    testHitsKeepInsertsOn();
    testNoEvictionsKeepInsertsOn();
    testTooFewInsertsKeepInsertsOn();
    testRecoversWhenTheCacheStopsThrashing();
    testWindowsDoNotCarryCounts();
    std::printf("ok\n");
    return 0;
}
