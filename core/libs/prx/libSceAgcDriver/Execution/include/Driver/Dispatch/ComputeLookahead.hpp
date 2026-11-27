#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_DISPATCH_COMPUTELOOKAHEAD_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_DISPATCH_COMPUTELOOKAHEAD_HPP

#include "Recompiler.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace AgcDriver::DriverDetail::ComputeLookahead {

struct Totals {
    std::atomic<std::uint64_t> scans{0};
    std::atomic<std::uint64_t> resolved{0};
    std::atomic<std::uint64_t> started{0};
    std::atomic<std::uint64_t> small{0};
    std::atomic<std::uint64_t> pending{0};
    std::atomic<std::uint64_t> failed{0};
    std::atomic<std::uint64_t> hits{0};
    std::atomic<std::uint64_t> misses{0};
};

[[nodiscard]] Totals& Counters();
[[nodiscard]] bool Enabled();
[[nodiscard]] std::uint64_t MinimumWords();
[[nodiscard]] std::size_t MaximumResolved();
[[nodiscard]] bool WorthResolving(std::uint64_t address);
void NoteProgram(std::uint64_t address, std::size_t words);
void NoteStarted(const ShaderRecompiler::SpirvContentHash& hash, std::uint64_t address, std::size_t words);
void NoteDispatched(const ShaderRecompiler::SpirvContentHash& hash, std::uint64_t address, std::size_t words, bool pipelinePresent);

}

#endif
