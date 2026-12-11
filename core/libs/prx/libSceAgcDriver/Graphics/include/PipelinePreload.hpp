#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_PIPELINEPRELOAD_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_PIPELINEPRELOAD_HPP

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace AgcDriver::Graphics {

inline constexpr std::uint64_t PreloadGiantWords = 300000;
inline constexpr const char* PipelineSkipFileName = "precompile-skipped.txt";

[[nodiscard]] std::string PreloadHex(std::uint64_t value);
[[nodiscard]] std::string PreloadOneLine(std::string text);

class PreloadRateMeter {
public:
    using Clock = std::chrono::steady_clock;
    PreloadRateMeter(Clock::time_point started, Clock::duration window);
    void Add(Clock::time_point at, std::uint64_t words);
    [[nodiscard]] std::optional<double> WordsPerSecond(Clock::time_point now) const;

private:
    void trim(Clock::time_point now);
    Clock::time_point started;
    Clock::duration window;
    std::deque<std::pair<Clock::time_point, std::uint64_t>> finished;
    std::uint64_t total = 0;
};

class PreloadCountdown {
public:
    using Clock = std::chrono::steady_clock;
    explicit PreloadCountdown(Clock::duration settle);
    [[nodiscard]] std::optional<double> Update(Clock::time_point now, std::optional<double> estimate);

private:
    Clock::duration settle;
    std::optional<std::pair<Clock::time_point, double>> anchor;
};

inline constexpr std::chrono::minutes PreloadRateWindow{10};

enum class PreloadEndReason : std::uint8_t { Done, PlayNow };

struct PreloadEndStep {
    double fraction = 0;
    double fade = 0;
    bool ready = false;
    bool release = false;
};

class PreloadEnding {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr double FillSeconds = 0.3;
    static constexpr double HoldSeconds = 0.6;
    static constexpr double FadeSeconds = 0.4;
    static constexpr double QuickFadeSeconds = 0.2;
    PreloadEnding(Clock::time_point start, PreloadEndReason reason, double fraction);
    [[nodiscard]] PreloadEndStep At(Clock::time_point now) const;

private:
    Clock::time_point start;
    PreloadEndReason reason;
    double from;
};

[[nodiscard]] std::optional<double> PreloadSecondsLeft(std::optional<double> wordsPerSecond, std::uint64_t wordsLeft);
[[nodiscard]] std::string PreloadDurationText(double seconds);
inline constexpr const char* PreloadEllipsis = "\xE2\x80\xA6";
inline constexpr const char* PreloadMiddleDot = "\xC2\xB7";
inline constexpr const char* PreloadEmDash = "\xE2\x80\x94";
[[nodiscard]] std::string PreloadCountText(std::uint64_t count);
[[nodiscard]] std::string PreloadTimeLeftText(std::optional<double> seconds);
[[nodiscard]] std::string PreloadStatusText(std::uint64_t done, std::uint64_t planned, std::optional<double> secondsLeft, bool listed);
[[nodiscard]] std::string PreloadActivityText(unsigned building, bool listed, bool finishing);
[[nodiscard]] std::string PreloadFailureText(std::uint64_t count);
[[nodiscard]] std::string PreloadTitleText(bool fresh);
[[nodiscard]] std::string PreloadReasonText(bool driverChanged, bool compilerChanged);
[[nodiscard]] std::string PreloadConcurrencyText(unsigned effective, unsigned workers);

enum class PreloadShot : std::uint8_t { First, Estimate, Quarter, Half, ThreeQuarters, Notice, Last };

struct PreloadShotFrame {
    double fraction = 0;
    bool estimate = false;
    bool notice = false;
    bool last = false;
    bool known = false;
};

class PreloadShotPlan {
public:
    [[nodiscard]] std::vector<PreloadShot> Due(const PreloadShotFrame& frame);

private:
    std::uint32_t taken = 0;
};

[[nodiscard]] std::string PreloadShotFileName(std::string_view stamp, unsigned sequence, std::span<const PreloadShot> shots);

struct PreloadOrderItem {
    std::optional<std::uint64_t> firstUse;
    std::uint64_t words = 0;
};

[[nodiscard]] std::vector<std::size_t> PreloadOrder(std::span<const PreloadOrderItem> items);

class PipelineFirstUse {
public:
    explicit PipelineFirstUse(std::filesystem::path path);
    [[nodiscard]] std::optional<std::uint64_t> Graphics(std::uint64_t key) const;
    [[nodiscard]] std::optional<std::uint64_t> Compute(std::uint64_t low, std::uint64_t high) const;
    bool NoteGraphics(std::uint64_t key);
    bool NoteCompute(std::uint64_t low, std::uint64_t high);
    [[nodiscard]] bool Dirty() const;
    bool Save();
    [[nodiscard]] std::size_t Known() const;
    [[nodiscard]] std::uint64_t NotedThisRun() const;

private:
    using ComputeKey = std::pair<std::uint64_t, std::uint64_t>;
    void read(std::map<std::uint64_t, std::uint64_t>& graphicsRanks, std::map<ComputeKey, std::uint64_t>& computeRanks) const;
    std::filesystem::path path;
    mutable std::mutex mutex;
    std::map<std::uint64_t, std::uint64_t> graphics;
    std::map<ComputeKey, std::uint64_t> compute;
    std::map<std::uint64_t, std::uint64_t> runGraphics;
    std::map<ComputeKey, std::uint64_t> runCompute;
    std::uint64_t sequence = 0;
    bool dirty = false;
};

struct PreloadDriver {
    std::uint32_t vendor = 0;
    std::uint32_t device = 0;
    std::uint32_t driverVersion = 0;
    std::string cacheUuid;
    std::string name;
    bool operator==(const PreloadDriver&) const = default;
};

[[nodiscard]] std::string FormatPreloadDriver(const PreloadDriver& driver);
[[nodiscard]] std::optional<PreloadDriver> ParsePreloadDriver(std::string_view text);
[[nodiscard]] std::string PreloadDriverVersionText(std::uint32_t vendor, std::uint32_t version);

struct PreloadDriverChange {
    std::string from;
    std::string to;
};

[[nodiscard]] std::optional<PreloadDriverChange> DescribePreloadDriverChange(const std::optional<PreloadDriver>& previous, const PreloadDriver& current);

struct PipelineSkipEntry {
    std::string version;
    std::string device;
    std::string name;
    std::string reason;
};

class PipelineSkipList {
public:
    void Open(const std::filesystem::path& file);
    [[nodiscard]] const PipelineSkipEntry* Find(const std::string& version, const std::string& device, const std::string& name) const;
    void Add(PipelineSkipEntry entry);
    void Remove(const std::string& version, const std::string& device, const std::string& name);
    [[nodiscard]] const std::filesystem::path& Path() const { return path; }
    [[nodiscard]] const std::vector<PipelineSkipEntry>& Entries() const { return entries; }

private:
    void write() const;
    std::filesystem::path path;
    std::vector<PipelineSkipEntry> entries;
};

struct PreloadBuildingVerdict {
    std::map<std::string, unsigned> suspects;
    std::vector<std::string> crashed;
};

[[nodiscard]] PreloadBuildingVerdict JudgePreloadBuildingLog(std::span<const std::string> lines, unsigned endingsToSkip);

class PreloadBuildingLog {
public:
    PreloadBuildingVerdict Open(const std::filesystem::path& file, std::uint64_t run, unsigned endingsToSkip);
    void Begin(const std::string& name);
    void End(const std::string& name);
    void Quit();

private:
    void append(const std::string& line);
    std::mutex mutex;
    std::filesystem::path path;
    std::uint64_t run = 0;
    bool open = false;
};

class PreloadGate {
public:
    void AddWorkers(unsigned count);
    void RemoveWorker();
    void SetLimit(unsigned limit);
    [[nodiscard]] unsigned Limit() const;
    [[nodiscard]] unsigned Workers() const;
    [[nodiscard]] unsigned Effective() const;
    [[nodiscard]] unsigned Running() const;
    unsigned Lower();
    unsigned Raise();
    void Acquire(const std::atomic<bool>& cancelled);
    void Release();

    class Hold {
    public:
        Hold(PreloadGate* gate, const std::atomic<bool>& cancelled);
        ~Hold();
        Hold(const Hold&) = delete;
        Hold& operator=(const Hold&) = delete;

    private:
        PreloadGate* gate;
    };

private:
    [[nodiscard]] unsigned effectiveLocked() const;
    mutable std::mutex mutex;
    std::condition_variable changed;
    unsigned workers = 0;
    unsigned limit = 0;
    unsigned running = 0;
};

enum class PreloadOutcome { Stored, Compiled, Failed, Refused };

struct PreloadTally {
    std::uint64_t planned = 0;
    std::uint64_t giants = 0;
    std::uint64_t plannedWords = 0;
    std::uint64_t done = 0;
    std::uint64_t giantsDone = 0;
    std::uint64_t wordsDone = 0;
    std::uint64_t stored = 0;
    std::uint64_t compiled = 0;
    std::uint64_t failed = 0;
    std::uint64_t refused = 0;
    std::uint64_t remembered = 0;
    [[nodiscard]] std::uint64_t Left() const { return planned > done ? planned - done : 0; }
    [[nodiscard]] std::uint64_t WordsLeft() const { return plannedWords > wordsDone ? plannedWords - wordsDone : 0; }
};

struct PreloadProblem {
    std::string name;
    std::optional<std::uint64_t> address;
    std::string reason;
};

class PreloadProgress {
public:
    explicit PreloadProgress(PreloadRateMeter::Clock::time_point started);
    void Plan(std::uint64_t items, std::uint64_t giants, std::uint64_t words);
    void Remembered(std::uint64_t items);
    void Finish(std::uint64_t words, PreloadOutcome outcome, PreloadRateMeter::Clock::time_point now);
    void Problem(PreloadProblem problem);
    [[nodiscard]] PreloadTally Tally() const;
    [[nodiscard]] std::optional<double> WordsPerSecond(PreloadRateMeter::Clock::time_point now) const;
    [[nodiscard]] std::vector<PreloadProblem> Problems() const;

private:
    mutable std::mutex mutex;
    PreloadTally tally;
    PreloadRateMeter rate;
    std::vector<PreloadProblem> problems;
};

struct PreloadRunCounts {
    std::string version;
    std::uint64_t journal = 0;
    std::uint64_t recipes = 0;
};

[[nodiscard]] std::string FormatPreloadRunCounts(const PreloadRunCounts& counts);
[[nodiscard]] std::optional<PreloadRunCounts> ParsePreloadRunCounts(std::string_view text);

struct PreloadSetup {
    std::string device;
    PreloadDriver driver;
    std::uint64_t storedPipelines = 0;
    bool binaries = false;
};

struct PreloadStart {
    std::optional<PreloadDriverChange> driverChange;
    std::optional<PreloadRunCounts> previousRun;
    std::vector<std::string> crashed;
    std::uint64_t storedPipelines = 0;
    bool binaries = false;
    std::uint64_t cacheBytes = 0;
    std::filesystem::path skipList;
};

[[nodiscard]] bool PreloadRequested();
[[nodiscard]] bool PreloadActive();
void PreparePreload(const PreloadSetup& setup);
[[nodiscard]] const PreloadStart& PreloadStartState();
[[nodiscard]] PreloadGate* PreloadConcurrency();
[[nodiscard]] PreloadProgress& PreloadProgressState();
[[nodiscard]] unsigned PreloadThreads();
[[nodiscard]] bool PreloadSkipped(const std::string& name);
void PreloadBegin(const std::string& name);
void PreloadEnd(const std::string& name);
void PreloadFailed(const std::string& name, std::optional<std::uint64_t> address, const std::string& reason);
void PreloadRunEnded();
void NotePreloadRunCounts(const PreloadRunCounts& counts);
[[nodiscard]] std::optional<std::uint64_t> PreloadGraphicsFirstUse(std::uint64_t key);
[[nodiscard]] std::optional<std::uint64_t> PreloadComputeFirstUse(std::uint64_t low, std::uint64_t high);
void NoteGraphicsFirstUse(std::uint64_t key);
void NoteComputeFirstUse(std::uint64_t low, std::uint64_t high);
[[nodiscard]] std::filesystem::path PreloadLogPath();

}

#endif
