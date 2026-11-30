#include "FrameLab.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <set>
#include <unordered_map>
#ifdef _WIN32
#include <windows.h>
#include <tlhelp32.h>
#else
#include <dlfcn.h>
#include <sys/resource.h>
#include <time.h>
#endif

namespace FrameLab {

namespace {

using Emit = void (*)(void* context, const char* name, double value);
using SnapshotFunction = void (*)(Emit, void*);
using IdentityFunction = const char* (*)();
using PendingFunction = std::uint64_t (*)();
using MarkFunction = void (*)(const char*);

struct DriverSymbols {
    SnapshotFunction snapshot = nullptr;
    IdentityFunction identity = nullptr;
    PendingFunction pending = nullptr;
    MarkFunction mark = nullptr;
    std::string module;
};

#ifdef _WIN32
std::string narrow(const std::wstring& text) {
    std::string result;
    for (const auto unit : text) result.push_back(static_cast<unsigned>(unit) < 0x80 ? static_cast<char>(unit) : '?');
    return result;
}

DriverSymbols findDriver() {
    DriverSymbols symbols;
    const HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, GetCurrentProcessId());
    if (snapshot == INVALID_HANDLE_VALUE) return symbols;
    MODULEENTRY32W entry{};
    entry.dwSize = sizeof(entry);
    for (bool more = Module32FirstW(snapshot, &entry); more; more = Module32NextW(snapshot, &entry)) {
        const auto module = entry.hModule;
        if (GetProcAddress(module, "AgcDriverWaitIdle_nid_postfix") == nullptr) continue;
        symbols.snapshot = reinterpret_cast<SnapshotFunction>(reinterpret_cast<void*>(GetProcAddress(module, "AgcDriverLabProfileSnapshot_nid_no_patch")));
        symbols.identity = reinterpret_cast<IdentityFunction>(reinterpret_cast<void*>(GetProcAddress(module, "AgcDriverLabIdentity_nid_no_patch")));
        symbols.pending = reinterpret_cast<PendingFunction>(reinterpret_cast<void*>(GetProcAddress(module, "AgcDriverLabPipelinesPending_nid_no_patch")));
        symbols.mark = reinterpret_cast<MarkFunction>(reinterpret_cast<void*>(GetProcAddress(module, "AgcDriverLabSampleMark_nid_no_patch")));
        symbols.module = narrow(entry.szExePath);
        break;
    }
    CloseHandle(snapshot);
    return symbols;
}
#else
DriverSymbols findDriver() {
    DriverSymbols symbols;
    void* const anchor = dlsym(RTLD_DEFAULT, "AgcDriverWaitIdle_nid_postfix");
    if (anchor == nullptr) return symbols;
    symbols.snapshot = reinterpret_cast<SnapshotFunction>(dlsym(RTLD_DEFAULT, "AgcDriverLabProfileSnapshot_nid_no_patch"));
    symbols.identity = reinterpret_cast<IdentityFunction>(dlsym(RTLD_DEFAULT, "AgcDriverLabIdentity_nid_no_patch"));
    symbols.pending = reinterpret_cast<PendingFunction>(dlsym(RTLD_DEFAULT, "AgcDriverLabPipelinesPending_nid_no_patch"));
    symbols.mark = reinterpret_cast<MarkFunction>(dlsym(RTLD_DEFAULT, "AgcDriverLabSampleMark_nid_no_patch"));
    Dl_info info{};
    if (dladdr(anchor, &info) != 0 && info.dli_fname != nullptr) symbols.module = info.dli_fname;
    return symbols;
}
#endif

const DriverSymbols& driver() {
    static const DriverSymbols symbols = findDriver();
    return symbols;
}

void collect(void* context, const char* name, double value) {
    auto& counters = *static_cast<Counters*>(context);
    counters.names.emplace_back(name);
    counters.values.push_back(value);
}

std::string quoted(const std::string& text) {
    std::string result = "\"";
    for (const char character : text) {
        if (character == '"' || character == '\\') {
            result.push_back('\\');
            result.push_back(character);
        } else if (static_cast<unsigned char>(character) < 0x20) {
            char escape[8];
            std::snprintf(escape, sizeof(escape), "\\u%04x", static_cast<unsigned>(character));
            result += escape;
        } else {
            result.push_back(character);
        }
    }
    return result + "\"";
}

std::string number(double value) {
    if (!std::isfinite(value)) return "0";
    char text[48];
    if (value == std::floor(value) && std::fabs(value) < 9e15) std::snprintf(text, sizeof(text), "%.0f", value);
    else std::snprintf(text, sizeof(text), "%.4f", value);
    return text;
}

double medianOf(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const auto middle = values.size() / 2;
    return values.size() % 2 == 1 ? values[middle] : (values[middle - 1] + values[middle]) / 2.0;
}

Spread spreadOf(const std::vector<double>& values) {
    Spread spread;
    if (values.empty()) return spread;
    spread.median = medianOf(values);
    spread.min = *std::min_element(values.begin(), values.end());
    spread.max = *std::max_element(values.begin(), values.end());
    return spread;
}

std::string valueText(const std::string& name, double value) {
    char text[48];
    if (IsTime(name)) std::snprintf(text, sizeof(text), "%.2f", value);
    else std::snprintf(text, sizeof(text), "%.0f", value);
    return text;
}

bool endsWith(const std::string& text, const char* suffix) {
    const std::size_t size = std::strlen(suffix);
    return text.size() >= size && text.compare(text.size() - size, size, suffix) == 0;
}

bool startsWith(const std::string& text, const std::string& prefix) {
    return text.compare(0, prefix.size(), prefix) == 0;
}

struct Group {
    const char* prefix;
    const char* label;
};

constexpr Group Groups[] = {
    {"dispatch.q0direct", "queue 0 direct dispatches"},
    {"dispatch.q0indirect", "queue 0 indirect dispatches"},
    {"dispatch.other", "other queues' dispatches"},
    {"draw.finisher", "draw finisher"},
    {"draw", "draw packets"},
    {"device.dispatch", "dispatch phases inside the device call"},
};

const Group* groupOf(const std::string& name) {
    const Group* found = nullptr;
    for (const auto& group : Groups) {
        const std::string prefix = std::string(group.prefix) + ".";
        if (startsWith(name, prefix) && (found == nullptr || std::strlen(group.prefix) > std::strlen(found->prefix))) found = &group;
    }
    return found;
}

std::string groupLine(const Counters& counters, const Group& group, std::size_t topPhases) {
    const std::string prefix = std::string(group.prefix) + ".";
    const std::string phasePrefix = prefix + "phase.";
    std::string counts;
    std::vector<std::pair<double, std::string>> phases;
    double total = 0.0;
    bool any = false;
    for (std::size_t index = 0; index < counters.names.size(); ++index) {
        const auto& name = counters.names[index];
        const double value = counters.values[index];
        if (!startsWith(name, prefix) || groupOf(name) != &group) continue;
        if (startsWith(name, phasePrefix)) {
            if (value != 0.0) any = true;
            if (value > 0.0) phases.emplace_back(value, name.substr(phasePrefix.size(), name.size() - phasePrefix.size() - 3));
            continue;
        }
        if (endsWith(name, "phases_total.ms")) {
            total = value;
            continue;
        }
        if (IsTime(name) || name.find('.', prefix.size()) != std::string::npos) continue;
        if (value != 0.0) any = true;
        counts += " " + name.substr(prefix.size()) + " " + valueText(name, value) + ",";
    }
    if (!any) return {};
    std::sort(phases.begin(), phases.end(), [](const auto& left, const auto& right) { return left.first > right.first; });
    std::string line = std::string(group.label) + ":" + counts;
    char head[64];
    std::snprintf(head, sizeof(head), " phases %.2f ms", total);
    line += head;
    std::string tops;
    for (std::size_t rank = 0; rank < phases.size() && rank < topPhases; ++rank) {
        char entry[160];
        std::snprintf(entry, sizeof(entry), "%s%s %.2f", rank == 0 ? " (" : ", ", phases[rank].second.c_str(), phases[rank].first);
        tops += entry;
    }
    if (!tops.empty()) line += tops + ")";
    return line;
}

std::string miscLine(const Counters& counters) {
    std::string line;
    for (std::size_t index = 0; index < counters.names.size(); ++index) {
        const auto& name = counters.names[index];
        if (groupOf(name) != nullptr || startsWith(name, "device.") || startsWith(name, "dispatch.") || startsWith(name, "draw.") || counters.values[index] == 0.0) continue;
        if (startsWith(name, "process.")) continue;
        line += " " + name + " " + valueText(name, counters.values[index]) + ",";
    }
    if (!line.empty()) line.pop_back();
    return line;
}

void printSample(std::FILE* out, const char* indent, const Sample& sample, std::size_t topPhases) {
    for (const auto& group : Groups) {
        const auto line = groupLine(sample.counters, group, topPhases);
        if (!line.empty()) std::fprintf(out, "[lab] %s%s\n", indent, line.c_str());
    }
    const auto misc = miscLine(sample.counters);
    if (!misc.empty()) std::fprintf(out, "[lab] %sother counters:%s\n", indent, misc.c_str());
}

void printSpreadRow(std::FILE* out, const std::string& name, const Spread& spread) {
    char row[320];
    std::snprintf(row, sizeof(row), "[lab]   %-58s %14s %14s %14s\n", name.c_str(), valueText(name, spread.median).c_str(), valueText(name, spread.min).c_str(), valueText(name, spread.max).c_str());
    std::fputs(row, out);
}

}

double Counters::Get(const std::string& name) const {
    const auto found = std::find(names.begin(), names.end(), name);
    return found == names.end() ? 0.0 : values[static_cast<std::size_t>(found - names.begin())];
}

Identity DriverIdentity() {
    const auto& symbols = driver();
    Identity identity;
    identity.module = symbols.module;
    identity.counters = symbols.snapshot != nullptr;
    if (symbols.identity != nullptr) identity.revision = symbols.identity();
    std::error_code error;
    if (!identity.module.empty()) identity.bytes = std::filesystem::file_size(std::filesystem::path(identity.module), error);
    if (error) identity.bytes = 0;
    return identity;
}

bool IsTime(const std::string& name) {
    return endsWith(name, ".ms");
}

bool IsDeterministic(const std::string& name) {
    return !IsTime(name) && !startsWith(name, "ahead.") && !startsWith(name, "process.") && name.find(".capture.") == std::string::npos;
}

double ProcessCpuMs() {
#ifdef _WIN32
    FILETIME created{}, exited{}, kernel{}, user{};
    if (!GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user)) return 0.0;
    const auto ticks = [](const FILETIME& time) { return static_cast<double>((static_cast<std::uint64_t>(time.dwHighDateTime) << 32u) | time.dwLowDateTime); };
    return (ticks(kernel) + ticks(user)) / 1e4;
#else
    timespec time{};
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &time) != 0) return 0.0;
    return static_cast<double>(time.tv_sec) * 1e3 + static_cast<double>(time.tv_nsec) / 1e6;
#endif
}

Counters Snapshot() {
    Counters counters;
    if (const auto function = driver().snapshot) function(&collect, &counters);
    counters.names.emplace_back("process.cpu.ms");
    counters.values.push_back(ProcessCpuMs());
    return counters;
}

long long PipelinesPending() {
    const auto function = driver().pending;
    return function == nullptr ? -1 : static_cast<long long>(function());
}

void SampleMark(const char* name) {
    if (const auto function = driver().mark) function(name);
}

Counters Difference(const Counters& later, const Counters& earlier) {
    Counters difference;
    difference.names = later.names;
    difference.values.resize(later.values.size());
    const bool aligned = earlier.names == later.names;
    std::unordered_map<std::string, double> before;
    if (!aligned) {
        for (std::size_t index = 0; index < earlier.names.size(); ++index) before[earlier.names[index]] = earlier.values[index];
    }
    for (std::size_t index = 0; index < later.values.size(); ++index) {
        double base = 0.0;
        if (aligned) base = earlier.values[index];
        else if (const auto found = before.find(later.names[index]); found != before.end()) base = found->second;
        difference.values[index] = later.values[index] - base;
    }
    return difference;
}

Summary Summarize(const std::vector<PassProfile>& passes) {
    Summary summary;
    std::vector<const PassProfile*> measured;
    for (const auto& pass : passes) {
        if (!pass.measured) continue;
        measured.push_back(&pass);
        summary.passes.push_back(pass.pass);
        summary.frameCounts.push_back(pass.frames.size());
    }
    std::vector<double> walls;
    std::vector<double> frameWalls;
    for (const auto* pass : measured) {
        walls.push_back(pass->total.wallMs);
        for (const auto& frame : pass->frames) frameWalls.push_back(frame.wallMs);
    }
    summary.wall = spreadOf(walls);
    summary.frameWall = spreadOf(frameWalls);
    std::vector<std::string> order;
    std::set<std::string> seen;
    for (const auto* pass : measured) {
        for (const auto& name : pass->total.counters.names) {
            if (seen.insert(name).second) order.push_back(name);
        }
    }
    for (const auto& name : order) {
        std::vector<double> values;
        for (const auto* pass : measured) values.push_back(pass->total.counters.Get(name));
        const auto spread = spreadOf(values);
        summary.names.push_back(name);
        summary.spreads.push_back(spread);
        if (IsTime(name) || spread.min == spread.max) continue;
        (IsDeterministic(name) ? summary.unstable : summary.timingDependent).push_back(name);
    }
    if (!summary.frameCounts.empty() && std::adjacent_find(summary.frameCounts.begin(), summary.frameCounts.end(), std::not_equal_to<>{}) != summary.frameCounts.end()) summary.unstable.emplace_back("frames");
    return summary;
}

void PrintFrames(std::FILE* out, const std::vector<PassProfile>& passes) {
    for (const auto& pass : passes) {
        std::fprintf(out, "[lab] pass %zu (%s): %zu frames, wall %.2f ms, process cpu %.2f ms\n", pass.pass, pass.measured ? "measured" : "warm-up", pass.frames.size(), pass.total.wallMs, pass.total.counters.Get("process.cpu.ms"));
        for (std::size_t index = 0; index < pass.frames.size(); ++index) {
            const auto& frame = pass.frames[index];
            std::fprintf(out, "[lab]   frame %zu: wall %.2f ms, process cpu %.2f ms\n", index, frame.wallMs, frame.counters.Get("process.cpu.ms"));
            printSample(out, "    ", frame, 5);
        }
        if (pass.tail.wallMs > 0.0 || !pass.tail.counters.Empty()) {
            std::fprintf(out, "[lab]   after the last frame: wall %.2f ms, process cpu %.2f ms\n", pass.tail.wallMs, pass.tail.counters.Get("process.cpu.ms"));
            printSample(out, "    ", pass.tail, 5);
        }
        std::fprintf(out, "[lab]   pass total:\n");
        printSample(out, "    ", pass.total, 8);
    }
}

void PrintSummary(std::FILE* out, const Summary& summary, const Identity& identity) {
    std::fprintf(out, "[lab] driver %s (%llu bytes), revision %s, profile counters %s\n", identity.module.empty() ? "unknown" : identity.module.c_str(), static_cast<unsigned long long>(identity.bytes), identity.revision.empty() ? "unknown" : identity.revision.c_str(), identity.counters ? "available" : "not exported by this driver build");
    if (summary.passes.empty()) {
        std::fprintf(out, "[lab] no measured passes\n");
        return;
    }
    std::string list;
    for (const auto pass : summary.passes) list += (list.empty() ? "" : ",") + std::to_string(pass);
    std::fprintf(out, "[lab] summary over measured passes %s (median, min, max per pass)\n", list.c_str());
    std::fprintf(out, "[lab]   %-58s %14s %14s %14s\n", "counter", "median", "min", "max");
    printSpreadRow(out, "pass wall ms", summary.wall);
    printSpreadRow(out, "frame wall ms", summary.frameWall);
    for (std::size_t index = 0; index < summary.names.size(); ++index) {
        const auto& name = summary.names[index];
        const auto& spread = summary.spreads[index];
        if (spread.max == 0.0 && spread.min == 0.0) continue;
        printSpreadRow(out, name, spread);
    }
    if (summary.unstable.empty()) {
        std::fprintf(out, "[lab] determinism: ok, the dispatch, draw and cache counts are identical in every measured pass\n");
    } else {
        std::string names;
        for (const auto& name : summary.unstable) names += (names.empty() ? "" : ", ") + name;
        std::fprintf(out, "[lab] determinism: NOT stable, these counts differ between measured passes: %s\n", names.c_str());
    }
    if (!summary.timingDependent.empty()) {
        std::string names;
        for (const auto& name : summary.timingDependent) names += (names.empty() ? "" : ", ") + name;
        std::fprintf(out, "[lab] timing-dependent counts that differ between measured passes (speculation races the queue): %s\n", names.c_str());
    }
}

std::string ProfileJson(const std::vector<PassProfile>& passes, const Summary& summary, const Identity& identity, const std::filesystem::path& capture) {
    const auto counters = [](const Counters& values) {
        std::string text = "{";
        for (std::size_t index = 0; index < values.names.size(); ++index) text += (index == 0 ? "" : ",") + quoted(values.names[index]) + ":" + number(values.values[index]);
        return text + "}";
    };
    const auto sample = [&](const Sample& value) { return "{\"wall_ms\":" + number(value.wallMs) + ",\"counters\":" + counters(value.counters) + "}"; };
    std::string json = "{\"format\":\"aps5-frame-lab/1\",\"capture\":" + quoted(capture.generic_string()) + ",\"driver\":{\"module\":" + quoted(identity.module) + ",\"bytes\":" + std::to_string(identity.bytes) + ",\"revision\":" + quoted(identity.revision) + ",\"profile_counters\":" + (identity.counters ? "true" : "false") + "},\"passes\":[";
    for (std::size_t index = 0; index < passes.size(); ++index) {
        const auto& pass = passes[index];
        json += std::string(index == 0 ? "" : ",") + "{\"pass\":" + std::to_string(pass.pass) + ",\"measured\":" + (pass.measured ? "true" : "false") + ",\"total\":" + sample(pass.total) + ",\"tail\":" + sample(pass.tail) + ",\"frames\":[";
        for (std::size_t frame = 0; frame < pass.frames.size(); ++frame) json += (frame == 0 ? "" : ",") + sample(pass.frames[frame]);
        json += "]}";
    }
    json += "],\"summary\":{\"measured_passes\":[";
    for (std::size_t index = 0; index < summary.passes.size(); ++index) json += (index == 0 ? "" : ",") + std::to_string(summary.passes[index]);
    const auto spread = [](const Spread& value) { return "{\"median\":" + number(value.median) + ",\"min\":" + number(value.min) + ",\"max\":" + number(value.max) + "}"; };
    json += "],\"pass_wall_ms\":" + spread(summary.wall) + ",\"frame_wall_ms\":" + spread(summary.frameWall) + ",\"counters\":{";
    for (std::size_t index = 0; index < summary.names.size(); ++index) json += (index == 0 ? "" : ",") + quoted(summary.names[index]) + ":" + spread(summary.spreads[index]);
    json += std::string("},\"deterministic\":") + (summary.unstable.empty() ? "true" : "false") + ",\"unstable\":[";
    for (std::size_t index = 0; index < summary.unstable.size(); ++index) json += (index == 0 ? "" : ",") + quoted(summary.unstable[index]);
    json += "],\"timing_dependent\":[";
    for (std::size_t index = 0; index < summary.timingDependent.size(); ++index) json += (index == 0 ? "" : ",") + quoted(summary.timingDependent[index]);
    return json + "]}}";
}

std::uint64_t HashBytes(const std::byte* bytes, std::size_t size) {
    std::uint64_t hash = 0xcbf29ce484222325ull;
    std::size_t index = 0;
    for (; index + sizeof(std::uint64_t) <= size; index += sizeof(std::uint64_t)) {
        std::uint64_t word = 0;
        std::memcpy(&word, bytes + index, sizeof(word));
        hash = (hash ^ word) * 0x100000001b3ull;
        hash ^= hash >> 29u;
    }
    for (; index < size; ++index) hash = (hash ^ std::to_integer<std::uint64_t>(bytes[index])) * 0x100000001b3ull;
    return hash;
}

std::string ImagesJson(const std::vector<ImageResult>& results, const ImageSummary& summary, const std::vector<std::string>& missingOutput) {
    std::string json = "{\"written\":" + std::to_string(summary.written) + ",\"compared\":" + std::to_string(summary.compared) + ",\"identical\":" + std::to_string(summary.identical) + ",\"differing\":" + std::to_string(summary.differing) + ",\"missing_reference\":" + std::to_string(summary.missingReference) + ",\"missing_output\":" + std::to_string(summary.missingOutput) + ",\"errors\":" + std::to_string(summary.errors) + ",\"max_channel_diff\":" + number(summary.maxDifference) + ",\"mean_channel_diff\":" + number(summary.meanDifference) + ",\"pass\":" + (summary.pass ? "true" : "false") + ",\"images\":[";
    for (std::size_t index = 0; index < results.size(); ++index) {
        const auto& result = results[index];
        json += std::string(index == 0 ? "" : ",") + "{\"name\":" + quoted(result.name) + ",\"width\":" + std::to_string(result.width) + ",\"height\":" + std::to_string(result.height) + ",\"max_channel_diff\":" + number(result.maxDifference) + ",\"mean_channel_diff\":" + number(result.meanDifference) + ",\"differing_pixels\":" + std::to_string(result.differingPixels) + ",\"pixels\":" + std::to_string(result.pixels) + ",\"compared\":" + (result.compared ? "true" : "false") + ",\"error\":" + quoted(result.error) + "}";
    }
    json += "],\"missing_output_names\":[";
    for (std::size_t index = 0; index < missingOutput.size(); ++index) json += (index == 0 ? "" : ",") + quoted(missingOutput[index]);
    return json + "]}";
}

}
