#include "prx/libSceAgcDriver/Graphics/include/PresentCompares.hpp"
#include "prx/libSceAgcDriver/Execution/include/PageDigest.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ParallelCompare.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libc/include/HostThreadLocal.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <thread>

namespace AgcDriver::Graphics {

namespace {

constexpr std::size_t ChunkBytes = 64u * GuestMemory::DigestPageBytes;
constexpr std::size_t CopyBytes = 16u * GuestMemory::DigestPageBytes;

bool ChunkEqual(const PresentCompares::Job::Compare& compare, std::size_t offset, std::size_t bytes) {
    struct CopyStorage {};
    auto& copy = HostThreadLocal<std::vector<std::byte>, CopyStorage>();
    if (copy.size() < CopyBytes) copy.resize(CopyBytes);
    const auto firstPage = compare.address / GuestMemory::DigestPageBytes;
    for (const auto end = offset + bytes; offset < end;) {
        const auto cursor = compare.address + offset;
        const auto count = std::min<std::size_t>(end - offset, CopyBytes - static_cast<std::size_t>(cursor % GuestMemory::DigestPageBytes));
        if (GuestMemory::CopyMapped(cursor, std::span(copy).first(count)) != GuestMemory::Compare::Equal) return false;
        for (std::size_t at = 0; at < count;) {
            const auto page = cursor + at;
            const auto length = std::min<std::size_t>(count - at, GuestMemory::DigestPageBytes - static_cast<std::size_t>(page % GuestMemory::DigestPageBytes));
            if (GuestMemory::PageDigest(copy.data() + at, length) != (*compare.digests)[static_cast<std::size_t>(page / GuestMemory::DigestPageBytes - firstPage)]) return false;
            at += length;
        }
        offset += count;
    }
    return true;
}

}

void PresentCompares::Job::Drain() {
    for (auto index = next.fetch_add(1, std::memory_order_relaxed); index < chunks.size(); index = next.fetch_add(1, std::memory_order_relaxed)) {
        const auto& chunk = chunks[index];
        std::atomic_ref<std::uint8_t> differing(differs[chunk.compare]);
        if (differing.load(std::memory_order_relaxed) == 0) {
            bool same = false;
            try {
                same = ChunkEqual(compares[chunk.compare], chunk.offset, chunk.bytes);
            } catch (const std::exception& error) {
                std::fprintf(stderr, "[bindless] an unlocked compare of 0x%llx failed: %s\n", static_cast<unsigned long long>(compares[chunk.compare].address), error.what());
            }
            if (!same) differing.store(1, std::memory_order_relaxed);
        }
        done.fetch_add(1, std::memory_order_acq_rel);
    }
}

void PresentCompares::Job::Run(unsigned threads) {
    const DigestHelperScope helpers(threads);
    if (!helpers.Open() || !RunOnDigestHelpers(threads, [](void* job, std::size_t) { static_cast<Job*>(job)->Drain(); }, this)) Drain();
}

void PresentCompares::Job::Wait() {
    Drain();
    while (!Done()) std::this_thread::yield();
}

std::shared_ptr<PresentCompares::Job> PresentCompares::Begin(Recorder& recorder, std::span<const std::uint64_t> addresses) {
    if (mode == PresentCompareMode::Locked || known.empty() || (GuestMemory::ForgetSerial() & 1u) != 0) return nullptr;
    auto started = std::make_shared<Job>();
    started->recorder = recorder.Id();
    started->note = recorder.WriteNoteCount();
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    for (const auto& [range, digests] : known) {
        const auto& [address, bytes] = range;
        if (!std::binary_search(addresses.begin(), addresses.end(), address) || recorder.PendingWriteOverlaps(address, bytes)) continue;
        started->compares.push_back({address, bytes, digests, GuestMemory::ForgetStamp(address, bytes), 0});
        ranges.emplace_back(address, address + bytes);
    }
    if (ranges.empty()) return nullptr;
    std::vector<std::uint64_t> stamps(ranges.size());
    GuestMemory::NewestStamps(ranges, stamps);
    for (std::size_t index = 0; index < stamps.size(); ++index) {
        auto& compare = started->compares[index];
        compare.stamp = stamps[index];
        const auto skew = static_cast<std::size_t>(compare.address % GuestMemory::DigestPageBytes);
        for (std::size_t offset = 0; offset < compare.bytes;) {
            const auto count = std::min(compare.bytes - offset, ChunkBytes - (offset == 0 ? skew : 0u));
            started->chunks.push_back({static_cast<std::uint32_t>(index), offset, count});
            offset += count;
        }
    }
    started->differs.assign(started->compares.size(), 0);
    recorder.KeepNotesOfFinishedBatches();
    counts.made += started->compares.size();
    return started;
}

void PresentCompares::Use(std::shared_ptr<Job> finished) {
    equal.clear();
    proofs.clear();
    job = std::move(finished);
    if (job == nullptr) return;
    for (std::size_t index = 0; index < job->compares.size(); ++index) proofs.emplace(Range{job->compares[index].address, job->compares[index].bytes}, index);
}

void PresentCompares::End(Recorder& recorder) {
    if (job != nullptr) recorder.DropNotesOfFinishedBatches();
    known = std::move(equal);
    equal.clear();
    proofs.clear();
    job.reset();
}

PresentCompares::Digests PresentCompares::proof(std::uint64_t address, std::size_t bytes, std::span<const std::uint64_t> digests) {
    const auto found = proofs.find({address, bytes});
    if (found == proofs.end()) return nullptr;
    const auto& made = job->compares[found->second];
    if (job->differs[found->second] != 0 || !std::ranges::equal(*made.digests, digests)) {
        ++counts.different;
        return nullptr;
    }
    const auto* recorder = Recorder::Active();
    const bool untouched = recorder != nullptr && recorder->Id() == job->recorder && recorder->UnwrittenSinceKept(address, bytes, job->note) && GuestMemory::NewestStamp(address, bytes) == made.stamp && (GuestMemory::ForgetSerial() & 1u) == 0 && GuestMemory::ForgetStamp(address, bytes) == made.mapping;
    if (untouched) return made.digests;
    ++counts.written;
    return nullptr;
}

bool PresentCompares::compare(std::uint64_t address, std::size_t bytes, std::span<const std::uint64_t> digests) {
    const auto started = std::chrono::steady_clock::now();
    const bool same = GuestMemory::EqualsCommittedDigestsUnsynced(address, bytes, digests);
    ++counts.locked;
    counts.lockedBytes += bytes;
    counts.lockedNanoseconds += static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count());
    return same;
}

bool PresentCompares::Equal(std::uint64_t address, std::size_t bytes, std::span<const std::uint64_t> digests) {
    if (mode == PresentCompareMode::Locked) return compare(address, bytes, digests);
    auto proved = proof(address, bytes, digests);
    if (proved != nullptr) {
        ++counts.used;
        if (mode == PresentCompareMode::Verify) {
            ++counts.verified;
            if (!compare(address, bytes, digests)) {
                ++counts.mismatched;
                std::fprintf(stderr, "[bindless] present compare MISMATCH: 0x%llx (0x%llx bytes) was equal off the GPU lock and differs under it, without a driver write in between (a guest store since, or a wrong proof); the surface is read again\n", static_cast<unsigned long long>(address), static_cast<unsigned long long>(bytes));
                return false;
            }
        }
    } else {
        if (!compare(address, bytes, digests)) return false;
        proved = std::make_shared<const std::vector<std::uint64_t>>(digests.begin(), digests.end());
    }
    equal.insert_or_assign({address, bytes}, std::move(proved));
    return true;
}

}
