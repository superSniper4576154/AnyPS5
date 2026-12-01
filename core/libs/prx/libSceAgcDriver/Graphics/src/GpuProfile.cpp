#include "prx/libSceAgcDriver/Graphics/include/GpuProfile.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Execution/include/Mutex.hpp"
#include "prx/libSceAgcDriver/Execution/include/ProfileOutput.hpp"
#include "prx/libSceAgcDriver/Execution/include/TraceFile.hpp"
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <ios>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace AgcDriver::Graphics::GpuProfile {

namespace {

constexpr std::size_t TopPrograms = 20;
constexpr std::size_t TopPassVariants = 10;

struct Totals {
    std::uint64_t count = 0;
    double ns = 0;
    double maxNs = 0;
    std::uint64_t bytes = 0;
    std::uint32_t queues = 0;
};

struct State {
    AgcDriver::Mutex mutex;
    std::unordered_map<std::uint64_t, Totals> byKey;
    std::unordered_map<std::uint64_t, Totals> passByVariant;
    double spanNs = 0;
    double coveredNs = 0;
    std::uint64_t batches = 0;
    std::uint64_t unread = 0;
    std::uint64_t ranges = 0;
    std::uint64_t reportedFrames = 0;
    double reportedBusyMs = 0;
    std::chrono::steady_clock::time_point since = std::chrono::steady_clock::now();
    std::unique_ptr<std::ofstream> csv;
    bool csvFailed = false;
};

State& state() {
    static auto* shared = new State;
    return *shared;
}

std::uint32_t queueBit(std::uint32_t queue) {
    return queue < 31u ? 1u << queue : 1u << 31u;
}

std::string queueList(std::uint32_t mask) {
    std::string text;
    for (std::uint32_t queue = 0; queue < 32u; ++queue) {
        if ((mask & (1u << queue)) == 0) continue;
        text += text.empty() ? "q" : "+";
        text += queue == 31u ? std::string("other") : std::to_string(queue);
    }
    return text.empty() ? std::string("none") : text;
}

void add(Totals& totals, double ns, const Range& range) {
    ++totals.count;
    totals.ns += ns;
    totals.maxNs = std::max(totals.maxNs, ns);
    totals.bytes += range.bytes;
    totals.queues |= queueBit(range.queue);
}

const char* kindOf(std::uint64_t key) {
    if (Recorder::TimingClassName(key) != nullptr) return "class";
    if ((key & (Recorder::DrawTimingFlag | Recorder::DrawStageTimingFlag)) == (Recorder::DrawTimingFlag | Recorder::DrawStageTimingFlag)) return "drawset";
    if ((key & Recorder::DrawTimingFlag) != 0) return "draw";
    return "program";
}

std::string labelOf(std::uint64_t key) {
    if (const char* name = Recorder::TimingClassName(key)) return name;
    return Recorder::TimingKeyLabel(key);
}

std::ofstream* csvStream(State& shared) {
    if (shared.csv != nullptr || shared.csvFailed) return shared.csv.get();
    const auto path = AgcDriver::TraceFile::Directory() / "aps5-gputime.csv";
    auto stream = std::make_unique<std::ofstream>(path, std::ios::out | std::ios::trunc);
    if (!*stream) {
        shared.csvFailed = true;
        AgcDriver::ProfilePrint_nid_no_patch("[gputop] cannot open %s for writing; the per-range CSV is off\n", path.string().c_str());
        return nullptr;
    }
    *stream << "present,serial,batch_queue,range,queue,kind,label,pass_variant,start_us,duration_us,bytes\n";
    AgcDriver::ProfilePrint_nid_no_patch("[gputop] per-range GPU timings go to %s\n", path.string().c_str());
    shared.csv = std::move(stream);
    return shared.csv.get();
}

void writeRows(State& shared, const Batch& batch, std::span<const Range> ranges) {
    auto* stream = csvStream(shared);
    if (stream == nullptr || ranges.empty()) return;
    const auto present = static_cast<unsigned long long>(Recorder::Presents());
    std::uint64_t base = batch.spanned ? batch.beginTicks : ranges.front().beginTicks;
    if (!batch.spanned) {
        for (const auto& range : ranges) base = std::min(base, range.beginTicks);
    }
    const auto batchQueue = static_cast<long long>(batch.queue == 0xffffffffu ? -1 : static_cast<long long>(batch.queue));
    char line[320];
    for (std::size_t i = 0; i < ranges.size(); ++i) {
        const auto& range = ranges[i];
        const auto start = static_cast<double>(static_cast<std::int64_t>(range.beginTicks - base)) * batch.period / 1e3;
        const auto duration = static_cast<double>(range.ticks) * batch.period / 1e3;
        const auto queue = static_cast<long long>(range.queue == 0xffffffffu ? -1 : static_cast<long long>(range.queue));
        char variant[24] = "";
        if (range.tag != 0) std::snprintf(variant, sizeof(variant), "0x%llx", static_cast<unsigned long long>(range.tag));
        const int size = std::snprintf(line, sizeof(line), "%llu,%llu,%lld,%zu,%lld,%s,%s,%s,%.3f,%.3f,%llu\n", present, static_cast<unsigned long long>(batch.serial), batchQueue, i, queue, kindOf(range.key), labelOf(range.key).c_str(), variant, start, duration, static_cast<unsigned long long>(range.bytes));
        if (size > 0) stream->write(line, std::min<std::streamsize>(size, static_cast<std::streamsize>(sizeof(line) - 1)));
    }
    if (!*stream) {
        AgcDriver::ProfilePrint_nid_no_patch("[gputop] writing the per-range CSV failed; it stops here\n");
        shared.csv.reset();
        shared.csvFailed = true;
    }
}

std::string percent(double part, double whole) {
    if (whole <= 0) return "n/a";
    char text[32];
    std::snprintf(text, sizeof(text), "%.1f%%", part * 100.0 / whole);
    return text;
}

enum class Keys { Classes, Programs, All };

std::vector<std::pair<std::uint64_t, Totals>> hottest(const std::unordered_map<std::uint64_t, Totals>& totals, std::size_t limit, Keys keys) {
    std::vector<std::pair<std::uint64_t, Totals>> hot;
    for (const auto& [key, value] : totals) {
        const bool isClass = Recorder::TimingClassName(key) != nullptr;
        if (keys == Keys::All || isClass == (keys == Keys::Classes)) hot.emplace_back(key, value);
    }
    const auto count = std::min(limit, hot.size());
    std::partial_sort(hot.begin(), hot.begin() + static_cast<std::ptrdiff_t>(count), hot.end(), [](const auto& a, const auto& b) { return a.second.ns > b.second.ns; });
    hot.resize(count);
    return hot;
}

}

void AddBatch(const Batch& batch, std::span<const Range> ranges) {
    auto& shared = state();
    std::lock_guard lock(shared.mutex);
    ++shared.batches;
    shared.ranges += ranges.size();
    if (batch.spanned) shared.spanNs += static_cast<double>(batch.spanTicks) * batch.period;
    shared.coveredNs += static_cast<double>(batch.coveredTicks) * batch.period;
    for (const auto& range : ranges) {
        const auto ns = static_cast<double>(range.ticks) * batch.period;
        add(shared.byKey[range.key], ns, range);
        if (range.tag != 0) add(shared.passByVariant[range.tag], ns, range);
    }
    if (Recorder::GpuTimingLevel() >= 2 && !shared.csvFailed) writeRows(shared, batch, ranges);
}

void NoteUnreadBatch() {
    auto& shared = state();
    std::lock_guard lock(shared.mutex);
    ++shared.unread;
}

void Report() {
    auto& shared = state();
    std::lock_guard lock(shared.mutex);
    const auto now = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(now - shared.since).count();
    shared.since = now;
    const auto [frames, busyMs] = Recorder::FrameGpuBusy();
    const auto windowFrames = frames - shared.reportedFrames;
    const double windowBusyMs = busyMs - shared.reportedBusyMs;
    shared.reportedFrames = frames;
    shared.reportedBusyMs = busyMs;
    const double spanMs = shared.spanNs / 1e6;
    const double coveredMs = shared.coveredNs / 1e6;
    AgcDriver::ProfilePrint_nid_no_patch("[gputop] %.1f s: %llu batches read, %llu without readable stamps, %llu ranges; batch spans %.1f ms, timed (union of ranges) %.1f ms = %s of batch spans; %llu frames settled with GPU busy %.1f ms (%.1f ms per frame), timed = %s of it\n", seconds, static_cast<unsigned long long>(shared.batches), static_cast<unsigned long long>(shared.unread), static_cast<unsigned long long>(shared.ranges), spanMs, coveredMs, percent(coveredMs, spanMs).c_str(), static_cast<unsigned long long>(windowFrames), windowBusyMs, windowFrames != 0 ? windowBusyMs / static_cast<double>(windowFrames) : 0.0, percent(coveredMs, windowBusyMs).c_str());
    std::string classes;
    for (const auto& [key, totals] : hottest(shared.byKey, shared.byKey.size(), Keys::Classes)) {
        char text[192];
        std::snprintf(text, sizeof(text), " %s x%llu %.1fms (avg %.1fus, max %.1fus, %.1fMiB, %s)", Recorder::TimingClassName(key), static_cast<unsigned long long>(totals.count), totals.ns / 1e6, totals.ns / 1e3 / static_cast<double>(totals.count), totals.maxNs / 1e3, static_cast<double>(totals.bytes) / 1048576.0, percent(totals.ns / 1e6, spanMs).c_str());
        classes += text;
    }
    double programMs = 0;
    std::uint64_t programKeys = 0;
    for (const auto& [key, totals] : shared.byKey) {
        if (Recorder::TimingClassName(key) != nullptr) continue;
        programMs += totals.ns / 1e6;
        ++programKeys;
    }
    AgcDriver::ProfilePrint_nid_no_patch("[gputop] by class (share of batch spans):%s; programs and draw keys %.1f ms over %llu keys\n", classes.empty() ? " none" : classes.c_str(), programMs, static_cast<unsigned long long>(programKeys));
    double topMs = 0;
    const auto top = hottest(shared.byKey, TopPrograms, Keys::Programs);
    for (std::size_t i = 0; i < top.size(); ++i) {
        const auto& [key, totals] = top[i];
        const double ms = totals.ns / 1e6;
        topMs += ms;
        AgcDriver::ProfilePrint_nid_no_patch("[gputop] #%zu %s%s x%llu total %.2f ms avg %.1f us max %.1f us %.1fMiB %s; %s of batch spans, %s of GPU busy\n", i + 1, std::string_view(kindOf(key)) == "program" ? "program " : "", labelOf(key).c_str(), static_cast<unsigned long long>(totals.count), ms, totals.ns / 1e3 / static_cast<double>(totals.count), totals.maxNs / 1e3, static_cast<double>(totals.bytes) / 1048576.0, queueList(totals.queues).c_str(), percent(ms, spanMs).c_str(), percent(ms, windowBusyMs).c_str());
    }
    AgcDriver::ProfilePrint_nid_no_patch("[gputop] top %zu programs and draw keys: %.1f ms = %s of batch spans, %s of GPU busy, %s of all program and draw-key time\n", top.size(), topMs, percent(topMs, spanMs).c_str(), percent(topMs, windowBusyMs).c_str(), percent(topMs, programMs).c_str());
    for (const auto& [variant, totals] : hottest(shared.passByVariant, TopPassVariants, Keys::All)) {
        AgcDriver::ProfilePrint_nid_no_patch("[gputop] draw ranges opened by variant 0x%llx: x%llu total %.2f ms avg %.1f us max %.1f us %s; %s of batch spans\n", static_cast<unsigned long long>(variant), static_cast<unsigned long long>(totals.count), totals.ns / 1e6, totals.ns / 1e3 / static_cast<double>(totals.count), totals.maxNs / 1e3, queueList(totals.queues).c_str(), percent(totals.ns / 1e6, spanMs).c_str());
    }
    shared.byKey.clear();
    shared.passByVariant.clear();
    shared.spanNs = shared.coveredNs = 0;
    shared.batches = shared.unread = shared.ranges = 0;
    if (shared.csv != nullptr) shared.csv->flush();
}

}
