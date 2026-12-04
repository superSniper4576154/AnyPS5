#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_DISPATCH_QUEUEDDISPATCHES_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_DISPATCH_QUEUEDDISPATCHES_HPP

#include "prx/libSceAgcDriver/Execution/include/ShaderMemory.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace AgcDriver::DriverDetail {

bool QueuedDispatches();
bool QueuedIndirectDispatches();
std::size_t VerifyQueuedDispatchesEvery();

enum class QueuedDispatchDrain : std::size_t { NotCandidate, HeadMatch, QueuedReads, NotPlain, UnboundedWrites, Count };

struct QueuedDispatchCounts {
    std::uint64_t direct = 0;
    std::uint64_t indirect = 0;
    std::uint64_t stampHits = 0;
    std::array<std::uint64_t, static_cast<std::size_t>(QueuedDispatchDrain::Count)> drained{};
    std::uint64_t verified = 0;
    std::uint64_t capturesChanged = 0;
    std::uint64_t writesUndeclared = 0;
};

QueuedDispatchCounts QueuedDispatchTotals();
void NoteQueuedDispatch(bool indirect, bool stampHit);
void NoteQueuedDispatchDrain(QueuedDispatchDrain reason);
void ReportQueuedDispatches();

void VerifyQueuedCapture(std::uint64_t program, std::span<const ShaderRecompiler::MemoryRegion> captured);
void VerifyQueuedWrites(std::uint64_t program, std::span<const std::pair<std::uint64_t, std::uint64_t>> declared, std::span<const std::pair<std::uint64_t, std::uint64_t>> written);

}

#endif
