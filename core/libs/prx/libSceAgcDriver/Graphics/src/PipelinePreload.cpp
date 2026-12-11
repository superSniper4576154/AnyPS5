#include "prx/libSceAgcDriver/Graphics/include/PipelinePreload.hpp"
#include "prx/libSceAgcDriver/Graphics/include/PipelineJournal.hpp"
#include "prx/libc/include/HostThread.hpp"
#include "ShaderCacheDirectory.hpp"
#include "ShaderDiskCache.hpp"
#include <algorithm>
#include <map>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <thread>

namespace AgcDriver::Graphics {

namespace {

std::vector<std::string> Fields(std::string_view line) {
    std::vector<std::string> fields;
    for (;;) {
        const auto end = line.find('\t');
        fields.emplace_back(line.substr(0, end));
        if (end == std::string_view::npos) return fields;
        line.remove_prefix(end + 1);
    }
}

std::vector<std::string> ReadLines(const std::filesystem::path& path) {
    std::vector<std::string> lines;
    std::ifstream stream(path);
    for (std::string line; std::getline(stream, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        lines.push_back(std::move(line));
    }
    return lines;
}

std::optional<std::string> ReadText(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) return std::nullopt;
    std::ostringstream text;
    text << stream.rdbuf();
    return text.str();
}

bool WriteText(const std::filesystem::path& path, const std::string& text) {
    return ShaderRecompiler::WriteFileAtomically(path, std::as_bytes(std::span(text.data(), text.size())));
}

std::optional<std::uint64_t> ParseHex(const std::string& text) {
    if (text.empty() || text.size() > 16 || text.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos) return std::nullopt;
    return std::strtoull(text.c_str(), nullptr, 16);
}

std::optional<std::uint64_t> ParseDecimal(const std::string& text) {
    if (text.empty() || text.size() > 19 || text.find_first_not_of("0123456789") != std::string::npos) return std::nullopt;
    return std::strtoull(text.c_str(), nullptr, 10);
}

std::uint64_t DirectoryBytes(const std::filesystem::path& path) {
    std::error_code error;
    if (std::filesystem::is_regular_file(path, error)) {
        const auto size = std::filesystem::file_size(path, error);
        return error ? 0 : size;
    }
    std::uint64_t bytes = 0;
    for (std::filesystem::recursive_directory_iterator it(path, error), end; !error && it != end; it.increment(error)) {
        std::error_code entryError;
        if (it->is_regular_file(entryError)) {
            const auto size = it->file_size(entryError);
            if (!entryError) bytes += size;
        }
    }
    return bytes;
}

std::uint64_t ProcessRun() {
    static const std::uint64_t run = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count());
    return run;
}

}

std::string PreloadHex(std::uint64_t value) {
    char text[17];
    std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(value));
    return text;
}

std::string PreloadOneLine(std::string text) {
    for (auto& character : text) {
        if (static_cast<unsigned char>(character) < 0x20u) character = ' ';
    }
    if (text.size() > 1000) text.resize(1000);
    return text;
}

PreloadRateMeter::PreloadRateMeter(Clock::time_point started, Clock::duration window) : started(started), window(window) {
    if (window <= Clock::duration::zero()) throw std::invalid_argument("the preload rate window must be positive");
}

void PreloadRateMeter::trim(Clock::time_point now) {
    while (!finished.empty() && finished.front().first < now - window) finished.pop_front();
}

void PreloadRateMeter::Add(Clock::time_point at, std::uint64_t words) {
    finished.emplace_back(at, words);
    total += words;
    trim(at);
}

std::optional<double> PreloadRateMeter::WordsPerSecond(Clock::time_point now) const {
    std::uint64_t words = 0;
    bool any = false;
    for (const auto& [at, count] : finished) {
        if (at < now - window || at > now) continue;
        words += count;
        any = true;
    }
    if (!any) {
        const auto since = std::chrono::duration<double>(now - started).count();
        if (total == 0 || since <= 0.0) return std::nullopt;
        return static_cast<double>(total) / since;
    }
    const auto from = std::max(started, now - window);
    const auto seconds = std::chrono::duration<double>(now - from).count();
    if (seconds <= 0.0) return std::nullopt;
    return static_cast<double>(words) / seconds;
}

PreloadCountdown::PreloadCountdown(Clock::duration settle) : settle(settle) {
    if (settle <= Clock::duration::zero()) throw std::invalid_argument("the preload countdown needs a positive settling time");
}

std::optional<double> PreloadCountdown::Update(Clock::time_point now, std::optional<double> estimate) {
    if (estimate && (!std::isfinite(*estimate) || *estimate < 0.0)) throw std::invalid_argument("a preload time left must be a finite number of seconds");
    if (!anchor) {
        if (!estimate) return std::nullopt;
        anchor.emplace(now, *estimate);
        return *estimate;
    }
    const auto elapsed = std::max(0.0, std::chrono::duration<double>(now - anchor->first).count());
    auto shown = std::max(0.0, anchor->second - elapsed);
    if (estimate && *estimate == 0.0) shown = 0.0;
    else if (estimate) shown += (*estimate - shown) * (1.0 - std::exp(-elapsed / std::chrono::duration<double>(settle).count()));
    anchor.emplace(std::max(now, anchor->first), shown);
    return shown;
}

PreloadEnding::PreloadEnding(Clock::time_point start, PreloadEndReason reason, double fraction) : start(start), reason(reason), from(std::isfinite(fraction) ? std::clamp(fraction, 0.0, 1.0) : 0.0) {}

PreloadEndStep PreloadEnding::At(Clock::time_point now) const {
    const auto t = std::max(0.0, std::chrono::duration<double>(now - start).count());
    PreloadEndStep step;
    if (reason == PreloadEndReason::PlayNow) {
        step.fraction = from;
        step.release = t >= QuickFadeSeconds - 1e-6;
        step.fade = step.release ? 1.0 : std::min(1.0, t / QuickFadeSeconds);
        return step;
    }
    if (t < FillSeconds) {
        const auto rest = 1.0 - t / FillSeconds;
        step.fraction = from + (1.0 - from) * (1.0 - rest * rest * rest);
        return step;
    }
    step.fraction = 1.0;
    step.ready = true;
    const auto fading = t - FillSeconds - HoldSeconds;
    step.release = fading >= FadeSeconds - 1e-6;
    step.fade = step.release ? 1.0 : std::clamp(fading / FadeSeconds, 0.0, 1.0);
    return step;
}

std::optional<double> PreloadSecondsLeft(std::optional<double> wordsPerSecond, std::uint64_t wordsLeft) {
    if (wordsLeft == 0) return 0.0;
    if (!wordsPerSecond || !std::isfinite(*wordsPerSecond) || *wordsPerSecond <= 0.0) return std::nullopt;
    return static_cast<double>(wordsLeft) / *wordsPerSecond;
}

std::string PreloadDurationText(double seconds) {
    if (!std::isfinite(seconds) || seconds < 0.0) throw std::invalid_argument("a preload duration must be a finite number of seconds");
    const auto whole = static_cast<std::uint64_t>(std::ceil(seconds));
    if (whole < 90) return std::to_string(whole) + " S";
    const auto minutes = (whole + 59) / 60;
    if (minutes < 90) return std::to_string(minutes) + " MIN";
    return std::to_string(minutes / 60) + " H " + std::to_string(minutes % 60) + " MIN";
}

std::string PreloadCountText(std::uint64_t count) {
    const auto digits = std::to_string(count);
    std::string shown;
    for (std::size_t at = 0; at < digits.size(); ++at) {
        if (at != 0 && (digits.size() - at) % 3 == 0) shown += ',';
        shown += digits[at];
    }
    return shown;
}

std::string PreloadTimeLeftText(std::optional<double> seconds) {
    if (!seconds) return std::string("estimating time left") + PreloadEllipsis;
    if (!std::isfinite(*seconds) || *seconds < 0.0) throw std::invalid_argument("a preload time left must be a finite number of seconds");
    if (*seconds < 10.0) return "almost done";
    if (*seconds < 60.0) return "about " + std::to_string(std::max<std::uint64_t>(10, static_cast<std::uint64_t>(std::ceil(*seconds / 5.0)) * 5)) + " seconds left";
    const auto minutes = static_cast<std::uint64_t>(std::ceil(*seconds / 60.0));
    if (minutes < 90) return "about " + std::to_string(minutes) + " min left";
    const auto hours = minutes / 60;
    const auto rest = minutes % 60;
    return "about " + std::to_string(hours) + " h" + (rest != 0 ? " " + std::to_string(rest) + " min" : std::string()) + " left";
}

std::string PreloadStatusText(std::uint64_t done, std::uint64_t planned, std::optional<double> secondsLeft, bool listed) {
    if (!listed || planned == 0) return std::string("Reading the shader list") + PreloadEllipsis;
    const auto shown = std::min(done, planned);
    const auto ready = PreloadCountText(shown) + " of " + PreloadCountText(planned) + " ready " + PreloadMiddleDot + " ";
    if (shown >= planned) return ready + "finishing up";
    return ready + PreloadTimeLeftText(secondsLeft);
}

std::string PreloadActivityText(unsigned building, bool listed, bool finishing) {
    if (!listed) return "Getting ready";
    if (finishing) return "Finishing up";
    if (building == 0) return "Loading saved shaders";
    return "Building " + PreloadCountText(building) + (building == 1 ? " shader" : " shaders");
}

std::string PreloadFailureText(std::uint64_t count) {
    if (count == 0) return {};
    return PreloadCountText(count) + (count == 1 ? " shader" : " shaders") + " could not be prepared (see log)";
}

std::string PreloadTitleText(bool fresh) {
    return fresh ? "Preparing shaders" : "Loading shaders";
}

std::string PreloadReasonText(bool driverChanged, bool compilerChanged) {
    if (driverChanged) return std::string("Graphics driver updated ") + PreloadEmDash + " rebuilding once";
    if (compilerChanged) return std::string("Shader compiler updated ") + PreloadEmDash + " rebuilding once";
    return {};
}

std::string PreloadConcurrencyText(unsigned effective, unsigned workers) {
    return "Compiles at once: " + std::to_string(effective) + " of " + std::to_string(workers) + "   " + PreloadMiddleDot + "   - fewer   + more";
}

std::vector<PreloadShot> PreloadShotPlan::Due(const PreloadShotFrame& frame) {
    const std::pair<PreloadShot, bool> reached[] = {
        {PreloadShot::First, true},
        {PreloadShot::Estimate, frame.known && frame.estimate},
        {PreloadShot::Quarter, frame.known && frame.fraction >= 0.25},
        {PreloadShot::Half, frame.known && frame.fraction >= 0.5},
        {PreloadShot::ThreeQuarters, frame.known && frame.fraction >= 0.75},
        {PreloadShot::Notice, frame.known && frame.notice},
        {PreloadShot::Last, frame.last},
    };
    std::vector<PreloadShot> due;
    for (const auto& [shot, now] : reached) {
        const auto bit = std::uint32_t{1} << static_cast<unsigned>(shot);
        if (!now || (taken & bit) != 0) continue;
        taken |= bit;
        due.push_back(shot);
    }
    return due;
}

std::string PreloadShotFileName(std::string_view stamp, unsigned sequence, std::span<const PreloadShot> shots) {
    if (shots.empty()) throw std::invalid_argument("a preload screenshot needs a milestone");
    if (sequence > 99) throw std::invalid_argument("a run takes at most 99 preload screenshots");
    std::string name(stamp);
    name += sequence < 10 ? "-0" : "-";
    name += std::to_string(sequence);
    for (const auto shot : shots) {
        switch (shot) {
            case PreloadShot::First: name += "-first"; break;
            case PreloadShot::Estimate: name += "-estimate"; break;
            case PreloadShot::Quarter: name += "-25-percent"; break;
            case PreloadShot::Half: name += "-50-percent"; break;
            case PreloadShot::ThreeQuarters: name += "-75-percent"; break;
            case PreloadShot::Notice: name += "-notice"; break;
            case PreloadShot::Last: name += "-last"; break;
        }
    }
    return name + ".png";
}

std::vector<std::size_t> PreloadOrder(std::span<const PreloadOrderItem> items) {
    std::vector<std::size_t> order(items.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::ranges::stable_sort(order, [&](std::size_t left, std::size_t right) {
        const auto& a = items[left];
        const auto& b = items[right];
        if (a.firstUse.has_value() != b.firstUse.has_value()) return a.firstUse.has_value();
        if (a.firstUse) return *a.firstUse < *b.firstUse;
        return a.words > b.words;
    });
    return order;
}

PipelineFirstUse::PipelineFirstUse(std::filesystem::path file) : path(std::move(file)) {
    if (!path.empty()) read(graphics, compute);
}

void PipelineFirstUse::read(std::map<std::uint64_t, std::uint64_t>& graphicsRanks, std::map<ComputeKey, std::uint64_t>& computeRanks) const {
    const auto lines = ReadLines(path);
    if (lines.empty() || lines.front() != "first-use 1") return;
    for (std::size_t at = 1; at < lines.size(); ++at) {
        std::istringstream line(lines[at]);
        std::string kind;
        line >> kind;
        if (kind == "g") {
            std::string key, rank;
            line >> key >> rank;
            const auto parsedKey = ParseHex(key);
            const auto parsedRank = ParseDecimal(rank);
            if (parsedKey && parsedRank) graphicsRanks[*parsedKey] = *parsedRank;
        } else if (kind == "c") {
            std::string low, high, rank;
            line >> low >> high >> rank;
            const auto parsedLow = ParseHex(low);
            const auto parsedHigh = ParseHex(high);
            const auto parsedRank = ParseDecimal(rank);
            if (parsedLow && parsedHigh && parsedRank) computeRanks[{*parsedLow, *parsedHigh}] = *parsedRank;
        }
    }
}

std::optional<std::uint64_t> PipelineFirstUse::Graphics(std::uint64_t key) const {
    std::lock_guard lock(mutex);
    const auto found = graphics.find(key);
    if (found == graphics.end()) return std::nullopt;
    return found->second;
}

std::optional<std::uint64_t> PipelineFirstUse::Compute(std::uint64_t low, std::uint64_t high) const {
    std::lock_guard lock(mutex);
    const auto found = compute.find({low, high});
    if (found == compute.end()) return std::nullopt;
    return found->second;
}

bool PipelineFirstUse::NoteGraphics(std::uint64_t key) {
    std::lock_guard lock(mutex);
    if (!runGraphics.try_emplace(key, sequence).second) return false;
    ++sequence;
    dirty = true;
    return true;
}

bool PipelineFirstUse::NoteCompute(std::uint64_t low, std::uint64_t high) {
    std::lock_guard lock(mutex);
    if (!runCompute.try_emplace(ComputeKey{low, high}, sequence).second) return false;
    ++sequence;
    dirty = true;
    return true;
}

bool PipelineFirstUse::Dirty() const {
    std::lock_guard lock(mutex);
    return dirty;
}

bool PipelineFirstUse::Save() {
    std::lock_guard lock(mutex);
    if (path.empty()) return false;
    std::map<std::uint64_t, std::uint64_t> graphicsRanks;
    std::map<ComputeKey, std::uint64_t> computeRanks;
    read(graphicsRanks, computeRanks);
    for (const auto& [key, rank] : runGraphics) {
        const auto [it, added] = graphicsRanks.try_emplace(key, rank);
        if (!added) it->second = std::min(it->second, rank);
    }
    for (const auto& [key, rank] : runCompute) {
        const auto [it, added] = computeRanks.try_emplace(key, rank);
        if (!added) it->second = std::min(it->second, rank);
    }
    std::string text = "first-use 1\n";
    for (const auto& [key, rank] : graphicsRanks) text += "g " + PreloadHex(key) + " " + std::to_string(rank) + "\n";
    for (const auto& [key, rank] : computeRanks) text += "c " + PreloadHex(key.first) + " " + PreloadHex(key.second) + " " + std::to_string(rank) + "\n";
    if (!WriteText(path, text)) return false;
    dirty = false;
    return true;
}

std::size_t PipelineFirstUse::Known() const {
    std::lock_guard lock(mutex);
    return graphics.size() + compute.size();
}

std::uint64_t PipelineFirstUse::NotedThisRun() const {
    std::lock_guard lock(mutex);
    return sequence;
}

std::string FormatPreloadDriver(const PreloadDriver& driver) {
    char head[96];
    std::snprintf(head, sizeof(head), "vendor %08x device %08x driver %08x uuid ", driver.vendor, driver.device, driver.driverVersion);
    return std::string(head) + (driver.cacheUuid.empty() ? std::string("-") : driver.cacheUuid) + " name " + PreloadOneLine(driver.name) + "\n";
}

std::optional<PreloadDriver> ParsePreloadDriver(std::string_view text) {
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.remove_suffix(1);
    std::istringstream line{std::string(text)};
    std::string vendorTag, vendor, deviceTag, device, driverTag, driver, uuidTag, uuid, nameTag;
    line >> vendorTag >> vendor >> deviceTag >> device >> driverTag >> driver >> uuidTag >> uuid >> nameTag;
    if (!line || vendorTag != "vendor" || deviceTag != "device" || driverTag != "driver" || uuidTag != "uuid" || nameTag != "name") return std::nullopt;
    const auto vendorValue = ParseHex(vendor);
    const auto deviceValue = ParseHex(device);
    const auto driverValue = ParseHex(driver);
    if (!vendorValue || !deviceValue || !driverValue || *vendorValue > 0xffffffffu || *deviceValue > 0xffffffffu || *driverValue > 0xffffffffu) return std::nullopt;
    PreloadDriver parsed;
    parsed.vendor = static_cast<std::uint32_t>(*vendorValue);
    parsed.device = static_cast<std::uint32_t>(*deviceValue);
    parsed.driverVersion = static_cast<std::uint32_t>(*driverValue);
    parsed.cacheUuid = uuid == "-" ? std::string() : uuid;
    std::string name;
    std::getline(line, name);
    if (!name.empty() && name.front() == ' ') name.erase(0, 1);
    parsed.name = name;
    return parsed;
}

std::string PreloadDriverVersionText(std::uint32_t vendor, std::uint32_t version) {
    char text[48];
    if (vendor == 0x10deu) {
        std::snprintf(text, sizeof(text), "%u.%02u", (version >> 22u) & 0x3ffu, (version >> 14u) & 0xffu);
    } else {
#ifdef _WIN32
        if (vendor == 0x8086u) {
            std::snprintf(text, sizeof(text), "%u.%u", version >> 14u, version & 0x3fffu);
            return text;
        }
#endif
        std::snprintf(text, sizeof(text), "%u.%u.%u", version >> 22u, (version >> 12u) & 0x3ffu, version & 0xfffu);
    }
    return text;
}

std::optional<PreloadDriverChange> DescribePreloadDriverChange(const std::optional<PreloadDriver>& previous, const PreloadDriver& current) {
    if (!previous || *previous == current) return std::nullopt;
    const auto describe = [](const PreloadDriver& driver) {
        char gpu[24];
        std::snprintf(gpu, sizeof(gpu), "%04x:%04x", driver.vendor, driver.device);
        return (driver.name.empty() ? std::string(gpu) : driver.name) + " " + PreloadDriverVersionText(driver.vendor, driver.driverVersion);
    };
    PreloadDriverChange change{describe(*previous), describe(current)};
    if (previous->vendor != current.vendor || previous->device != current.device) {
        char from[24];
        char to[24];
        std::snprintf(from, sizeof(from), " %04x:%04x", previous->vendor, previous->device);
        std::snprintf(to, sizeof(to), " %04x:%04x", current.vendor, current.device);
        change.from += from;
        change.to += to;
    } else if (change.from == change.to) {
        change.from += " cache " + previous->cacheUuid.substr(0, 8);
        change.to += " cache " + current.cacheUuid.substr(0, 8);
    }
    if (change.from == change.to) return std::nullopt;
    return change;
}

void PipelineSkipList::Open(const std::filesystem::path& file) {
    path = file;
    entries.clear();
    for (const auto& line : ReadLines(path)) {
        const auto fields = Fields(line);
        if (fields.size() >= 4) entries.push_back({fields[0], fields[1], fields[2], fields[3]});
    }
}

const PipelineSkipEntry* PipelineSkipList::Find(const std::string& version, const std::string& device, const std::string& name) const {
    const auto found = std::ranges::find_if(entries, [&](const PipelineSkipEntry& entry) { return entry.version == version && entry.device == device && entry.name == name; });
    return found == entries.end() ? nullptr : &*found;
}

void PipelineSkipList::Add(PipelineSkipEntry entry) {
    std::erase_if(entries, [&](const PipelineSkipEntry& existing) { return existing.version == entry.version && existing.device == entry.device && existing.name == entry.name; });
    entries.push_back(std::move(entry));
    write();
}

void PipelineSkipList::Remove(const std::string& version, const std::string& device, const std::string& name) {
    if (std::erase_if(entries, [&](const PipelineSkipEntry& entry) { return entry.version == version && entry.device == device && entry.name == name; }) != 0) write();
}

void PipelineSkipList::write() const {
    if (path.empty()) throw std::logic_error("the pipeline skip list was not opened");
    std::string text;
    for (const auto& entry : entries) text += entry.version + "\t" + entry.device + "\t" + entry.name + "\t" + PreloadOneLine(entry.reason) + "\n";
    if (!WriteText(path, text)) std::fprintf(stderr, "cannot write %s\n", path.string().c_str());
}

PreloadBuildingVerdict JudgePreloadBuildingLog(std::span<const std::string> lines, unsigned endingsToSkip) {
    if (endingsToSkip == 0) throw std::invalid_argument("a building log needs at least one ending to skip a pipeline");
    struct Run {
        std::set<std::string> started;
        std::set<std::string> ended;
        bool quit = false;
    };
    PreloadBuildingVerdict verdict;
    std::vector<std::string> runs;
    std::map<std::string, Run> byRun;
    const auto run = [&](const std::string& id) -> Run& {
        const auto [it, added] = byRun.try_emplace(id);
        if (added) runs.push_back(id);
        return it->second;
    };
    for (const auto& line : lines) {
        const auto fields = Fields(line);
        if (fields.size() == 3 && fields[0] == "suspect") {
            if (const auto count = ParseDecimal(fields[2]); count && *count != 0) verdict.suspects[fields[1]] = static_cast<unsigned>(std::min<std::uint64_t>(*count, std::numeric_limits<unsigned>::max()));
        } else if (fields.size() == 3 && fields[0] == "start") {
            run(fields[1]).started.insert(fields[2]);
        } else if (fields.size() == 3 && fields[0] == "end") {
            run(fields[1]).ended.insert(fields[2]);
        } else if (fields.size() == 2 && fields[0] == "quit") {
            run(fields[1]).quit = true;
        }
    }
    for (const auto& id : runs) {
        const auto& entry = byRun.at(id);
        for (const auto& name : entry.ended) verdict.suspects.erase(name);
        if (entry.quit) continue;
        for (const auto& name : entry.started) {
            if (!entry.ended.contains(name)) ++verdict.suspects[name];
        }
    }
    for (auto it = verdict.suspects.begin(); it != verdict.suspects.end();) {
        if (it->second >= endingsToSkip) {
            verdict.crashed.push_back(it->first);
            it = verdict.suspects.erase(it);
        } else {
            ++it;
        }
    }
    return verdict;
}

PreloadBuildingVerdict PreloadBuildingLog::Open(const std::filesystem::path& file, std::uint64_t id, unsigned endingsToSkip) {
    std::lock_guard lock(mutex);
    const auto lines = ReadLines(file);
    auto verdict = JudgePreloadBuildingLog(lines, endingsToSkip);
    std::string text;
    for (const auto& [name, count] : verdict.suspects) text += "suspect\t" + name + "\t" + std::to_string(count) + "\n";
    if (!WriteText(file, text)) std::fprintf(stderr, "[preload] cannot write %s; pipelines that end the run are not remembered\n", file.string().c_str());
    path = file;
    run = id;
    open = true;
    return verdict;
}

void PreloadBuildingLog::append(const std::string& line) {
    std::lock_guard lock(mutex);
    if (!open) return;
    std::ofstream stream(path, std::ios::app | std::ios::binary);
    stream << line << '\n';
}

void PreloadBuildingLog::Begin(const std::string& name) {
    append("start\t" + std::to_string(run) + "\t" + name);
}

void PreloadBuildingLog::End(const std::string& name) {
    append("end\t" + std::to_string(run) + "\t" + name);
}

void PreloadBuildingLog::Quit() {
    append("quit\t" + std::to_string(run));
}

void PreloadGate::AddWorkers(unsigned count) {
    {
        std::lock_guard lock(mutex);
        workers += count;
    }
    changed.notify_all();
}

void PreloadGate::RemoveWorker() {
    {
        std::lock_guard lock(mutex);
        if (workers == 0) throw std::logic_error("the preload gate lost a worker it did not have");
        --workers;
    }
    changed.notify_all();
}

void PreloadGate::SetLimit(unsigned value) {
    {
        std::lock_guard lock(mutex);
        limit = value;
    }
    changed.notify_all();
}

unsigned PreloadGate::Limit() const {
    std::lock_guard lock(mutex);
    return limit;
}

unsigned PreloadGate::Workers() const {
    std::lock_guard lock(mutex);
    return workers;
}

unsigned PreloadGate::effectiveLocked() const {
    if (limit == 0) return workers;
    return std::max(1u, std::min(limit, workers == 0 ? limit : workers));
}

unsigned PreloadGate::Effective() const {
    std::lock_guard lock(mutex);
    return effectiveLocked();
}

unsigned PreloadGate::Running() const {
    std::lock_guard lock(mutex);
    return running;
}

unsigned PreloadGate::Lower() {
    unsigned now = 0;
    {
        std::lock_guard lock(mutex);
        const auto current = effectiveLocked();
        limit = std::max(1u, current > 1 ? current - 1 : 1u);
        now = effectiveLocked();
    }
    changed.notify_all();
    return now;
}

unsigned PreloadGate::Raise() {
    unsigned now = 0;
    {
        std::lock_guard lock(mutex);
        const auto current = effectiveLocked();
        limit = workers == 0 ? current + 1 : std::min(current + 1, workers);
        now = effectiveLocked();
    }
    changed.notify_all();
    return now;
}

void PreloadGate::Acquire(const std::atomic<bool>& cancelled) {
    std::unique_lock lock(mutex);
    while (limit != 0 && running >= effectiveLocked() && !cancelled.load(std::memory_order_relaxed)) changed.wait_for(lock, std::chrono::milliseconds(100));
    ++running;
}

void PreloadGate::Release() {
    {
        std::lock_guard lock(mutex);
        if (running == 0) throw std::logic_error("the preload gate was released more often than taken");
        --running;
    }
    changed.notify_all();
}

PreloadGate::Hold::Hold(PreloadGate* given, const std::atomic<bool>& cancelled) : gate(given) {
    if (gate != nullptr) gate->Acquire(cancelled);
}

PreloadGate::Hold::~Hold() {
    if (gate != nullptr) gate->Release();
}

PreloadProgress::PreloadProgress(PreloadRateMeter::Clock::time_point started) : rate(started, PreloadRateWindow) {}

void PreloadProgress::Plan(std::uint64_t items, std::uint64_t giants, std::uint64_t words) {
    std::lock_guard lock(mutex);
    tally.planned += items;
    tally.giants += giants;
    tally.plannedWords += words;
}

void PreloadProgress::Remembered(std::uint64_t items) {
    std::lock_guard lock(mutex);
    tally.remembered += items;
}

void PreloadProgress::Finish(std::uint64_t words, PreloadOutcome outcome, PreloadRateMeter::Clock::time_point now) {
    std::lock_guard lock(mutex);
    ++tally.done;
    tally.wordsDone += words;
    if (words >= PreloadGiantWords) ++tally.giantsDone;
    switch (outcome) {
        case PreloadOutcome::Stored: ++tally.stored; break;
        case PreloadOutcome::Compiled: ++tally.compiled; break;
        case PreloadOutcome::Failed: ++tally.failed; break;
        case PreloadOutcome::Refused: ++tally.refused; break;
    }
    rate.Add(now, words);
}

void PreloadProgress::Problem(PreloadProblem problem) {
    std::lock_guard lock(mutex);
    problems.push_back(std::move(problem));
    if (problems.size() > 16) problems.erase(problems.begin());
}

PreloadTally PreloadProgress::Tally() const {
    std::lock_guard lock(mutex);
    return tally;
}

std::optional<double> PreloadProgress::WordsPerSecond(PreloadRateMeter::Clock::time_point now) const {
    std::lock_guard lock(mutex);
    return rate.WordsPerSecond(now);
}

std::vector<PreloadProblem> PreloadProgress::Problems() const {
    std::lock_guard lock(mutex);
    return problems;
}

std::string FormatPreloadRunCounts(const PreloadRunCounts& counts) {
    return "version " + (counts.version.empty() ? std::string("-") : counts.version) + "\njournal " + std::to_string(counts.journal) + "\nrecipes " + std::to_string(counts.recipes) + "\n";
}

std::optional<PreloadRunCounts> ParsePreloadRunCounts(std::string_view text) {
    std::istringstream stream{std::string(text)};
    PreloadRunCounts counts;
    bool version = false, journal = false, recipes = false;
    for (std::string name, value; stream >> name >> value;) {
        if (name == "version") {
            counts.version = value == "-" ? std::string() : value;
            version = true;
        } else if (name == "journal" || name == "recipes") {
            const auto parsed = ParseDecimal(value);
            if (!parsed) return std::nullopt;
            (name == "journal" ? counts.journal : counts.recipes) = *parsed;
            (name == "journal" ? journal : recipes) = true;
        }
    }
    if (!version || !journal || !recipes) return std::nullopt;
    return counts;
}

namespace {

class PreloadState {
public:
    static PreloadState& Instance() {
        static auto* state = new PreloadState();
        return *state;
    }

    void Prepare(const PreloadSetup& setup) {
        std::call_once(prepared, [&] { prepare(setup); });
    }

    const PreloadStart& Start() const { return start; }
    PreloadGate& Gate() { return gate; }
    PreloadProgress& Progress() { return progress; }

    bool Skipped(const std::string& name) {
        std::lock_guard lock(skipMutex);
        return skipOpen && skip.Find(version, device, name) != nullptr;
    }

    void Failed(const std::string& name, std::optional<std::uint64_t> address, const std::string& reason) {
        progress.Problem({name, address, reason});
        std::lock_guard lock(skipMutex);
        if (skipOpen) skip.Add({version, device, name, reason});
        std::fprintf(stderr, "[preload] %s%s failed: %s; %s\n", name.c_str(), address ? (" (program 0x" + PreloadHex(*address) + ")").c_str() : "", reason.c_str(), skipOpen ? ("later launches skip it (listed in " + skip.Path().string() + ")").c_str() : "it is tried again next launch");
        std::fflush(stderr);
    }

    PreloadBuildingLog& Building() { return building; }

    PipelineFirstUse* FirstUse() {
        std::call_once(firstUseOnce, [&] {
            const auto journal = PipelineJournalPath();
            if (journal.empty()) return;
            firstUse = std::make_unique<PipelineFirstUse>(journal.parent_path() / "pipelines.first-use");
        });
        return firstUse.get();
    }

    void Noted() {
        if (flushing.exchange(true)) return;
        Libc::StartHostThread([this] {
            for (;;) {
                std::this_thread::sleep_for(std::chrono::seconds(10));
                auto* record = FirstUse();
                if (record != nullptr && record->Dirty() && !record->Save()) std::fprintf(stderr, "[preload] cannot write the first-use record next to the pipeline journal\n");
            }
        }).detach();
    }

    void WriteRunCounts(const PreloadRunCounts& counts) {
        if (root.empty()) return;
        if (!WriteText(root / "preload-last-run.txt", FormatPreloadRunCounts(counts))) std::fprintf(stderr, "[preload] cannot write %s\n", (root / "preload-last-run.txt").string().c_str());
    }

private:
    PreloadState() : progress(std::chrono::steady_clock::now()) { gate.SetLimit(PreloadThreads()); }

    void prepare(const PreloadSetup& setup) {
        start.binaries = setup.binaries;
        start.storedPipelines = setup.storedPipelines;
        static_cast<void>(FirstUse());
        root = ShaderRecompiler::ShaderCacheDirectory();
        if (root.empty()) return;
        version = PreloadHex(ShaderRecompiler::ShaderDiskCache::SourceVersion());
        device = setup.device;
        const auto driverFile = root / "pipeline-driver.txt";
        std::optional<PreloadDriver> previous;
        if (const auto text = ReadText(driverFile)) previous = ParsePreloadDriver(*text);
        start.driverChange = DescribePreloadDriverChange(previous, setup.driver);
        if (!WriteText(driverFile, FormatPreloadDriver(setup.driver))) std::fprintf(stderr, "[preload] cannot write %s\n", driverFile.string().c_str());
        if (start.driverChange) {
            std::fprintf(stderr, "[preload] Graphics driver changed (%s -> %s): rebuilding pipelines\n", start.driverChange->from.c_str(), start.driverChange->to.c_str());
            std::fflush(stderr);
        }
        if (const auto text = ReadText(root / "preload-last-run.txt")) start.previousRun = ParsePreloadRunCounts(*text);
        const auto folder = root / "pipeline-binaries";
        std::error_code error;
        std::filesystem::create_directories(folder, error);
        {
            std::lock_guard lock(skipMutex);
            skip.Open(folder / PipelineSkipFileName);
            skipOpen = true;
            start.skipList = skip.Path();
            const auto verdict = building.Open(folder / "preload-building.txt", ProcessRun(), 2);
            for (const auto& name : verdict.crashed) {
                skip.Add({version, device, name, "the run ended twice while it was being built: the driver may have crashed on it"});
                start.crashed.push_back(name);
                std::fprintf(stderr, "[preload] %s was being built when two runs ended without quitting; later launches skip it (listed in %s)\n", name.c_str(), skip.Path().string().c_str());
            }
        }
        start.cacheBytes = (setup.binaries ? DirectoryBytes(folder / setup.device) : 0) + DirectoryBytes(PipelineJournalPath()) + DirectoryBytes(root / "compute-ahead");
    }

    std::once_flag prepared;
    PreloadStart start;
    PreloadGate gate;
    PreloadProgress progress;
    std::filesystem::path root;
    std::string version;
    std::string device;
    std::mutex skipMutex;
    PipelineSkipList skip;
    bool skipOpen = false;
    PreloadBuildingLog building;
    std::once_flag firstUseOnce;
    std::unique_ptr<PipelineFirstUse> firstUse;
    std::atomic<bool> flushing{false};
};

}

bool PreloadRequested() {
    static const bool requested = [] {
        const char* text = std::getenv("APS5_PRELOAD_PIPELINES");
        return text != nullptr && *text != '\0';
    }();
    return requested;
}

bool PreloadActive() {
    return PreloadRequested();
}

void PreparePreload(const PreloadSetup& setup) {
    if (!PreloadRequested()) return;
    PreloadState::Instance().Prepare(setup);
}

const PreloadStart& PreloadStartState() {
    return PreloadState::Instance().Start();
}

PreloadGate* PreloadConcurrency() {
    return PreloadRequested() ? &PreloadState::Instance().Gate() : nullptr;
}

PreloadProgress& PreloadProgressState() {
    return PreloadState::Instance().Progress();
}

unsigned PreloadThreads() {
    static const unsigned threads = static_cast<unsigned>(std::min<std::uint64_t>(PipelineSwitch("APS5_PRELOAD_THREADS", 0), std::numeric_limits<unsigned>::max()));
    return threads;
}

bool PreloadSkipped(const std::string& name) {
    return PreloadRequested() && PreloadState::Instance().Skipped(name);
}

void PreloadBegin(const std::string& name) {
    if (PreloadRequested()) PreloadState::Instance().Building().Begin(name);
}

void PreloadEnd(const std::string& name) {
    if (PreloadRequested()) PreloadState::Instance().Building().End(name);
}

void PreloadFailed(const std::string& name, std::optional<std::uint64_t> address, const std::string& reason) {
    if (PreloadRequested()) PreloadState::Instance().Failed(name, address, reason);
}

void PreloadRunEnded() {
    if (!PreloadRequested()) return;
    auto& state = PreloadState::Instance();
    state.Building().Quit();
    if (auto* record = state.FirstUse(); record != nullptr && record->Dirty()) static_cast<void>(record->Save());
}

void NotePreloadRunCounts(const PreloadRunCounts& counts) {
    if (PreloadRequested()) PreloadState::Instance().WriteRunCounts(counts);
}

std::optional<std::uint64_t> PreloadGraphicsFirstUse(std::uint64_t key) {
    if (!PreloadRequested()) return std::nullopt;
    const auto* record = PreloadState::Instance().FirstUse();
    return record != nullptr ? record->Graphics(key) : std::nullopt;
}

std::optional<std::uint64_t> PreloadComputeFirstUse(std::uint64_t low, std::uint64_t high) {
    if (!PreloadRequested()) return std::nullopt;
    const auto* record = PreloadState::Instance().FirstUse();
    return record != nullptr ? record->Compute(low, high) : std::nullopt;
}

void NoteGraphicsFirstUse(std::uint64_t key) {
    if (!PreloadRequested()) return;
    auto& state = PreloadState::Instance();
    auto* record = state.FirstUse();
    if (record != nullptr && record->NoteGraphics(key)) state.Noted();
}

void NoteComputeFirstUse(std::uint64_t low, std::uint64_t high) {
    if (!PreloadRequested()) return;
    auto& state = PreloadState::Instance();
    auto* record = state.FirstUse();
    if (record != nullptr && record->NoteCompute(low, high)) state.Noted();
}

std::filesystem::path PreloadLogPath() {
    const char* text = std::getenv("ANYPS5_LOG_FILE");
    if (text == nullptr || *text == '\0') return {};
    std::error_code error;
    auto absolute = std::filesystem::absolute(text, error);
    return error ? std::filesystem::path(text) : absolute;
}

}
