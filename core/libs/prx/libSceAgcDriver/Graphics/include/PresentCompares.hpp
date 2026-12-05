#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_PRESENTCOMPARES_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_PRESENTCOMPARES_HPP

#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace AgcDriver::Graphics {

class Recorder;

enum class PresentCompareMode : std::uint8_t { Locked, Unlocked, Verify };

class PresentCompares final : public GuestMemory::DigestCompareSource {
public:
    struct Counts {
        std::uint64_t locked = 0;
        std::uint64_t lockedBytes = 0;
        std::uint64_t lockedNanoseconds = 0;
        std::uint64_t made = 0;
        std::uint64_t used = 0;
        std::uint64_t different = 0;
        std::uint64_t written = 0;
        std::uint64_t verified = 0;
        std::uint64_t mismatched = 0;
    };

    struct Job {
        struct Compare {
            std::uint64_t address = 0;
            std::size_t bytes = 0;
            std::shared_ptr<const std::vector<std::uint64_t>> digests;
            std::uint64_t mapping = 0;
            std::uint64_t stamp = 0;
        };
        struct Chunk {
            std::uint32_t compare = 0;
            std::size_t offset = 0;
            std::size_t bytes = 0;
        };
        std::vector<Compare> compares;
        std::vector<Chunk> chunks;
        std::vector<std::uint8_t> differs;
        std::uint64_t recorder = 0;
        std::uint64_t note = 0;
        std::atomic<std::size_t> next{0};
        std::atomic<std::size_t> done{0};

        void Drain();
        void Run(unsigned threads);
        void Wait();
        bool Done() const { return done.load(std::memory_order_acquire) == chunks.size(); }
    };

    explicit PresentCompares(PresentCompareMode mode) : mode(mode) {}

    PresentCompareMode Mode() const { return mode; }
    std::shared_ptr<Job> Begin(Recorder& recorder, std::span<const std::uint64_t> addresses);
    void Use(std::shared_ptr<Job> finished);
    void End(Recorder& recorder);
    bool Equal(std::uint64_t address, std::size_t bytes, std::span<const std::uint64_t> digests) override;
    const Counts& Totals() const { return counts; }

private:
    using Range = std::pair<std::uint64_t, std::size_t>;
    using Digests = std::shared_ptr<const std::vector<std::uint64_t>>;
    bool compare(std::uint64_t address, std::size_t bytes, std::span<const std::uint64_t> digests);
    Digests proof(std::uint64_t address, std::size_t bytes, std::span<const std::uint64_t> digests);

    PresentCompareMode mode;
    std::map<Range, Digests> known;
    std::map<Range, Digests> equal;
    std::map<Range, std::size_t> proofs;
    std::shared_ptr<Job> job;
    Counts counts;
};

}

#endif
