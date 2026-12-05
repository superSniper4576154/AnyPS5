#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_PARALLELCOMPARE_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_PARALLELCOMPARE_HPP

#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace AgcDriver::Graphics {

struct CompareSpan {
    const void* first;
    const void* second;
    std::size_t bytes;
};

void CompareSpans(std::span<const CompareSpan> spans, std::span<std::uint8_t> equal);
void CompareSpansFrom(std::span<const CompareSpan> spans, std::span<std::uint8_t> equal, std::size_t parallelBytes);
unsigned CompareHelpers();
inline constexpr unsigned MaxDigestThreads = 16;
struct DigestHelperCounts {
    std::uint64_t compares = 0;
    std::uint64_t chunks = 0;
    std::uint64_t helperChunks = 0;
};
class DigestHelperScope {
public:
    explicit DigestHelperScope(unsigned threads);
    ~DigestHelperScope();
    DigestHelperScope(const DigestHelperScope&) = delete;
    DigestHelperScope& operator=(const DigestHelperScope&) = delete;
    bool Open() const { return runner.has_value(); }

private:
    std::optional<GuestMemory::DigestRunnerScope> runner;
};
bool RunOnDigestHelpers(std::size_t chunks, void (*run)(void* context, std::size_t chunk), void* context);
DigestHelperCounts DigestHelperTotals();
void StopCompareHelpers();
unsigned CompareHelpersRunning();
bool CompareHelperServesGpuHolder();

}

#endif
