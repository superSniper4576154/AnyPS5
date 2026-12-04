#include "prx/libSceAgcDriver/Execution/include/Driver/Dispatch/DispatchInsertGuard.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>

using AgcDriver::DriverDetail::DispatchInsertGuard;

static void expect(bool condition, const char* message) {
    if (!condition) {
        std::puts(message);
        std::exit(1);
    }
}

static std::uint32_t allowed(DispatchInsertGuard& guard, std::uint64_t program, std::uint32_t attempts) {
    std::uint32_t count = 0;
    for (std::uint32_t i = 0; i < attempts; ++i) count += guard.AllowInsert(program) ? 1u : 0u;
    return count;
}

static void testBarrenProgramOnlyProbes() {
    DispatchInsertGuard guard;
    expect(allowed(guard, 1, DispatchInsertGuard::FreeInserts) == DispatchInsertGuard::FreeInserts, "the first inserts of a program were refused");
    expect(allowed(guard, 1, DispatchInsertGuard::ProbeEvery * 10) == 10, "a program without hits did not store exactly one capture in every probe interval");
    expect(guard.Skipped() == (DispatchInsertGuard::ProbeEvery - 1) * 10, "the refused inserts were not counted");
}

static void testProgramsAreJudgedApart() {
    DispatchInsertGuard guard;
    allowed(guard, 1, DispatchInsertGuard::FreeInserts * 2);
    expect(allowed(guard, 2, DispatchInsertGuard::FreeInserts) == DispatchInsertGuard::FreeInserts, "one program's misses refused another program's inserts");
}

static void testHitRestoresInserts() {
    DispatchInsertGuard guard;
    allowed(guard, 1, DispatchInsertGuard::FreeInserts);
    guard.NoteHit(2);
    expect(!guard.AllowInsert(1), "another program's hit restored the inserts");
    guard.NoteHit(1);
    expect(allowed(guard, 1, DispatchInsertGuard::FreeInserts) == DispatchInsertGuard::FreeInserts, "a hit did not restore the program's inserts");
}

static void testHitsKeepInsertsOn() {
    DispatchInsertGuard guard;
    for (int frame = 0; frame < 64; ++frame) {
        guard.NoteHit(1);
        expect(allowed(guard, 1, DispatchInsertGuard::FreeInserts / 2) == DispatchInsertGuard::FreeInserts / 2, "inserts were refused while the program's captures hit");
    }
}

static void testProgramRecoversInANewScene() {
    DispatchInsertGuard guard;
    std::set<std::uint64_t> stored;
    std::uint64_t unique = 1000;
    const auto dispatch = [&](std::uint64_t capture) {
        if (stored.contains(capture)) {
            guard.NoteHit(1);
            return true;
        }
        if (guard.AllowInsert(1)) stored.insert(capture);
        return false;
    };
    for (int i = 0; i < 100000; ++i) expect(!dispatch(unique++), "a capture that never recurs hit");
    constexpr std::uint64_t PerFrame = 7;
    std::uint32_t frames = 0;
    for (bool all = false; !all; ++frames) {
        expect(frames < DispatchInsertGuard::ProbeEvery, "a program whose captures recur again was not stored again");
        all = true;
        for (std::uint64_t capture = 0; capture < PerFrame; ++capture) all = dispatch(capture) && all;
    }
    for (int frame = 0; frame < 64; ++frame) {
        for (std::uint64_t capture = 0; capture < PerFrame; ++capture) expect(dispatch(capture), "a recovered program missed");
    }
}

int main() {
    testBarrenProgramOnlyProbes();
    testProgramsAreJudgedApart();
    testHitRestoresInserts();
    testHitsKeepInsertsOn();
    testProgramRecoversInANewScene();
    std::puts("ok");
    return 0;
}
