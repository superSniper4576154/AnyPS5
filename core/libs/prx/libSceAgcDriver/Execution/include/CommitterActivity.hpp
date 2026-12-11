#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_COMMITTERACTIVITY_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_COMMITTERACTIVITY_HPP

#include <array>
#include <cstddef>
#include <cstdint>

namespace AgcDriver::CommitterActivity {

enum class Activity : std::uint8_t { Idle, Cpu, MutexWait, GpuWait, GpuWaitHeld, Count };
inline constexpr std::size_t ActivityCount = static_cast<std::size_t>(Activity::Count);
inline constexpr std::size_t KindCount = 32;

using Table = std::array<std::array<std::uint64_t, KindCount>, ActivityCount>;

struct Totals {
    Table committerNs{};
    Table roomWaitNs{};
    std::uint64_t roomWaits = 0;
};

bool Profiled();
void SetProfiledForTest(bool profiled);
void MarkCommitterThread();
void UnmarkCommitterThread();
bool OnCommitterThread();
void SetKind(std::uint8_t kind);
void Enter(Activity activity);
Activity Current();
std::uint8_t CurrentKind();
void NoteRoomWait(Activity activity, std::uint8_t kind, std::uint64_t ns);
void NoteRoomWaitDone();
Totals Take();
const char* ActivityName(Activity activity);

class Scope {
public:
    explicit Scope(Activity activity);
    ~Scope();
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    Activity previous = Activity::Idle;
    bool active = false;
};

class GpuWaitScope {
public:
    GpuWaitScope();
    ~GpuWaitScope();
    GpuWaitScope(const GpuWaitScope&) = delete;
    GpuWaitScope& operator=(const GpuWaitScope&) = delete;

private:
    Activity previous = Activity::Idle;
    bool active = false;
};

}

#endif
