#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_DISPATCH_DISPATCHINSERTGUARD_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_DISPATCH_DISPATCHINSERTGUARD_HPP

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace AgcDriver::DriverDetail {

class DispatchInsertGuard {
public:
    static constexpr std::uint32_t FreeInserts = 16;
    static constexpr std::uint32_t ProbeEvery = 16;
    static constexpr std::size_t TrackedPrograms = 16384;

    bool AllowInsert(std::uint64_t program) {
        std::lock_guard lock(mutex);
        if (programs.size() >= TrackedPrograms && !programs.contains(program)) programs.clear();
        auto& state = programs[program];
        if (state.insertsWithoutHit < FreeInserts) {
            ++state.insertsWithoutHit;
            return true;
        }
        if (++state.refused % ProbeEvery == 0) return true;
        ++skipped;
        return false;
    }

    void NoteHit(std::uint64_t program) {
        std::lock_guard lock(mutex);
        if (const auto found = programs.find(program); found != programs.end()) found->second.insertsWithoutHit = 0;
    }

    std::uint64_t Skipped() {
        std::lock_guard lock(mutex);
        return skipped;
    }

private:
    struct Program {
        std::uint32_t insertsWithoutHit = 0;
        std::uint32_t refused = 0;
    };
    std::mutex mutex;
    std::unordered_map<std::uint64_t, Program> programs;
    std::uint64_t skipped = 0;
};

bool DispatchInsertGuardEnabled();
DispatchInsertGuard& GlobalDispatchInsertGuard();

}

#endif
