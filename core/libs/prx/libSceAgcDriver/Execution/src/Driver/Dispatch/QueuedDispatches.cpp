#include "prx/libSceAgcDriver/Execution/include/Driver/Dispatch/QueuedDispatches.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Draw/DrawPipeline.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/ProfileOutput.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>

namespace AgcDriver::DriverDetail {

namespace {

constexpr std::size_t DrainReasons = static_cast<std::size_t>(QueuedDispatchDrain::Count);
constexpr std::array<const char*, DrainReasons> DrainNames{"not a candidate", "clear or split call matched", "capture over a queued write", "not plain", "unbounded writes"};
constexpr std::uint64_t MismatchReports = 32;

struct Totals {
    std::atomic<std::uint64_t> direct{0}, indirect{0}, stampHits{0}, verified{0}, capturesChanged{0}, writesUndeclared{0};
    std::array<std::atomic<std::uint64_t>, DrainReasons> drained{};
};

Totals& totals() {
    static Totals counts;
    return counts;
}

bool enabledByValue(const char* text) {
    return text != nullptr && text[0] != '\0' && text[0] != '0';
}

}

bool QueuedDispatches() {
    static const bool enabled = enabledByValue(std::getenv("APS5_QUEUED_DISPATCHES"));
    return enabled;
}

bool QueuedIndirectDispatches() {
    static const bool enabled = enabledByValue(std::getenv("APS5_QUEUED_INDIRECT_DISPATCHES"));
    return enabled;
}

std::size_t VerifyQueuedDispatchesEvery() {
    static const std::size_t every = [] {
        const char* text = std::getenv("APS5_VERIFY_QUEUED_DISPATCHES");
        return text != nullptr ? static_cast<std::size_t>(std::strtoull(text, nullptr, 10)) : std::size_t{0};
    }();
    return every;
}

QueuedDispatchCounts QueuedDispatchTotals() {
    auto& counts = totals();
    QueuedDispatchCounts taken;
    taken.direct = counts.direct.load(std::memory_order_relaxed);
    taken.indirect = counts.indirect.load(std::memory_order_relaxed);
    taken.stampHits = counts.stampHits.load(std::memory_order_relaxed);
    taken.verified = counts.verified.load(std::memory_order_relaxed);
    taken.capturesChanged = counts.capturesChanged.load(std::memory_order_relaxed);
    taken.writesUndeclared = counts.writesUndeclared.load(std::memory_order_relaxed);
    for (std::size_t reason = 0; reason < DrainReasons; ++reason) taken.drained[reason] = counts.drained[reason].load(std::memory_order_relaxed);
    return taken;
}

void NoteQueuedDispatch(bool indirect, bool stampHit) {
    auto& counts = totals();
    (indirect ? counts.indirect : counts.direct).fetch_add(1, std::memory_order_relaxed);
    if (stampHit) counts.stampHits.fetch_add(1, std::memory_order_relaxed);
}

void NoteQueuedDispatchDrain(QueuedDispatchDrain reason) {
    totals().drained[static_cast<std::size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
}

void ReportQueuedDispatches() {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    if ((!profile && VerifyQueuedDispatchesEvery() == 0) || (!QueuedDispatches() && !QueuedIndirectDispatches())) return;
    static std::mutex mutex;
    static auto lastReport = std::chrono::steady_clock::now();
    static QueuedDispatchCounts reported;
    std::lock_guard lock(mutex);
    const auto now = std::chrono::steady_clock::now();
    if (now - lastReport < std::chrono::seconds(10)) return;
    lastReport = now;
    const auto counts = QueuedDispatchTotals();
    std::string drained;
    for (std::size_t reason = 0; reason < DrainReasons; ++reason) drained += std::string(reason == 0 ? " " : ", ") + DrainNames[reason] + " " + std::to_string(counts.drained[reason] - reported.drained[reason]);
    AgcDriver::ProfilePrint_nid_no_patch("[queued-dispatch] (10 s) queued %llu direct and %llu indirect dispatches for the committer (%llu captures proven by stamps); drained first:%s; cumulative: verified %llu, captures changed by queued work %llu, writes outside the queued ranges %llu\n", static_cast<unsigned long long>(counts.direct - reported.direct), static_cast<unsigned long long>(counts.indirect - reported.indirect), static_cast<unsigned long long>(counts.stampHits - reported.stampHits), drained.c_str(), static_cast<unsigned long long>(counts.verified), static_cast<unsigned long long>(counts.capturesChanged), static_cast<unsigned long long>(counts.writesUndeclared));
    reported = counts;
}

void VerifyQueuedCapture(std::uint64_t program, std::span<const ShaderRecompiler::MemoryRegion> captured) {
    const auto differs = [](const ShaderRecompiler::MemoryRegion& region) {
        GuestMemory::FlushGpuWrites(region.guestAddress, region.bytes.size());
        return GuestMemory::CompareMapped(region.guestAddress, region.bytes) == GuestMemory::Compare::Differs;
    };
    std::vector<const ShaderRecompiler::MemoryRegion*> current;
    for (const auto& region : captured) {
        if (!region.bytes.empty() && !differs(region)) current.push_back(&region);
    }
    DrawPipeline::Queue0().Drain(DrawPipeline::DrainReason::Packet, 0x15, "verify_queued");
    auto& counts = totals();
    counts.verified.fetch_add(1, std::memory_order_relaxed);
    for (const auto* region : current) {
        if (!differs(*region)) continue;
        const auto seen = counts.capturesChanged.fetch_add(1, std::memory_order_relaxed);
        if (seen < MismatchReports) std::fprintf(stderr, "[queued-dispatch] MISMATCH compute shader 0x%llx: the work queued before it changed 0x%llx+0x%zx after its capture\n", static_cast<unsigned long long>(program), static_cast<unsigned long long>(region->guestAddress), region->bytes.size());
        break;
    }
}

void VerifyQueuedWrites(std::uint64_t program, std::span<const std::pair<std::uint64_t, std::uint64_t>> declared, std::span<const std::pair<std::uint64_t, std::uint64_t>> written) {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> merged(declared.begin(), declared.end());
    std::sort(merged.begin(), merged.end());
    for (const auto& [begin, end] : written) {
        auto covered = begin;
        for (const auto& range : merged) {
            if (range.first > covered) break;
            covered = std::max(covered, range.second);
        }
        if (covered >= end) continue;
        const auto seen = totals().writesUndeclared.fetch_add(1, std::memory_order_relaxed);
        if (seen < MismatchReports) std::fprintf(stderr, "[queued-dispatch] MISMATCH compute shader 0x%llx: it recorded a write of 0x%llx..0x%llx, outside the ranges it was queued with\n", static_cast<unsigned long long>(program), static_cast<unsigned long long>(begin), static_cast<unsigned long long>(end));
    }
}

}
