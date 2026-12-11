#include "prx/libSceAgcDriver/Graphics/include/PipelinePreload.hpp"
#include "prx/libSceAgcDriver/Execution/include/PerformanceOverlay.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace AgcDriver::Graphics;
using Clock = std::chrono::steady_clock;

void Require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

bool Near(double value, double expected) {
    return std::fabs(value - expected) < 1e-6;
}

class TemporaryFolder {
public:
    explicit TemporaryFolder(const std::string& name) {
        path = std::filesystem::temp_directory_path() / ("anyps5-preload-" + name + "-" + std::to_string(Clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(path);
    }
    ~TemporaryFolder() {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }
    std::filesystem::path path;
};

std::string ReadAll(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    std::ostringstream text;
    text << stream.rdbuf();
    return text.str();
}

void TestTimeLeft() {
    const auto start = Clock::time_point{} + std::chrono::hours(1);
    PreloadRateMeter meter(start, std::chrono::seconds(30));
    Require(!meter.WordsPerSecond(start + std::chrono::seconds(5)), "a meter without finished work has no rate");
    meter.Add(start + std::chrono::seconds(10), 1000);
    meter.Add(start + std::chrono::seconds(20), 3000);
    const auto early = meter.WordsPerSecond(start + std::chrono::seconds(20));
    Require(early && Near(*early, 200.0), "the rate before the window fills counts from the start");
    const auto late = meter.WordsPerSecond(start + std::chrono::seconds(50));
    Require(late && Near(*late, 100.0), "the rate counts only the work finished in the last window");
    const auto quiet = meter.WordsPerSecond(start + std::chrono::seconds(100));
    Require(quiet && Near(*quiet, 40.0), "a window without finished work falls back to the words since the start");
    PreloadRateMeter giants(start, PreloadRateWindow);
    giants.Add(start + std::chrono::seconds(60), 600000);
    for (int minute = 2; minute <= 30; ++minute) {
        const auto rate = giants.WordsPerSecond(start + std::chrono::minutes(minute));
        Require(rate && *rate > 0.0, "minutes without a finished giant keep a rate");
    }
    const auto windowed = giants.WordsPerSecond(start + std::chrono::minutes(5));
    Require(windowed && Near(*windowed, 2000.0), "a giant finished within the window counts over the time since the start");
    PreloadCountdown countdown(std::chrono::seconds(20));
    Require(!countdown.Update(start, std::nullopt), "the countdown waits for a first estimate");
    const auto first = countdown.Update(start + std::chrono::seconds(1), 300.0);
    Require(first && Near(*first, 300.0), "the first estimate shows as it is");
    const auto ticking = countdown.Update(start + std::chrono::seconds(61), std::nullopt);
    Require(ticking && Near(*ticking, 240.0), "without a new estimate the countdown keeps counting down");
    double last = *ticking;
    for (int step = 1; step <= 4 * 60 * 4; ++step) {
        const auto shown = countdown.Update(start + std::chrono::seconds(61) + std::chrono::milliseconds(250) * step, std::nullopt);
        Require(shown.has_value(), "an estimate that existed never goes back to estimating");
        Require(*shown <= last + 1e-9, "the countdown never rises without a new estimate");
        last = *shown;
    }
    Require(Near(last, 0.0), "four minutes without completions count down to zero, not to estimating");
    PreloadCountdown steady(std::chrono::seconds(20));
    static_cast<void>(steady.Update(start, 600.0));
    const auto jump = steady.Update(start + std::chrono::milliseconds(250), 1200.0);
    Require(jump && *jump < 610.0, "a jump in the estimate moves the countdown gently");
    double settled = *jump;
    for (int step = 2; step <= 4 * 120; ++step) settled = *steady.Update(start + std::chrono::milliseconds(250) * step, 1200.0 - 0.25 * step);
    Require(std::fabs(settled - (1200.0 - 0.25 * 480)) < 5.0, "the countdown settles on a steady estimate within two minutes");
    const auto done = steady.Update(start + std::chrono::minutes(3), 0.0);
    Require(done && Near(*done, 0.0), "nothing left shows no time left at once");
    const auto left = PreloadSecondsLeft(200.0, 1000);
    Require(left && Near(*left, 5.0), "the time left divides the words left by the rate");
    Require(!PreloadSecondsLeft(std::nullopt, 1000), "no rate gives no time left");
    Require(!PreloadSecondsLeft(0.0, 1000), "a zero rate gives no time left");
    const auto none = PreloadSecondsLeft(std::nullopt, 0);
    Require(none && Near(*none, 0.0), "nothing left takes no time");
    Require(PreloadDurationText(4.2) == "5 S", "short times are whole seconds rounded up");
    Require(PreloadDurationText(125.0) == "3 MIN", "longer times are minutes rounded up");
    Require(PreloadDurationText(5400.0) == "1 H 30 MIN", "long times are hours and minutes");
    bool threw = false;
    try {
        static_cast<void>(PreloadDurationText(-1.0));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    Require(threw, "a negative duration throws");
    PreloadProgress progress(start);
    progress.Plan(3, 1, 400000);
    progress.Finish(350000, PreloadOutcome::Compiled, start + std::chrono::seconds(10));
    progress.Finish(30000, PreloadOutcome::Stored, start + std::chrono::seconds(10));
    const auto tally = progress.Tally();
    Require(tally.done == 2 && tally.giantsDone == 1 && tally.Left() == 1 && tally.WordsLeft() == 20000 && tally.compiled == 1 && tally.stored == 1, "the tally counts finished work, giants and words left");
}

void TestOrder() {
    const std::vector<PreloadOrderItem> items{{std::nullopt, 10}, {5, 1}, {std::nullopt, 500}, {2, 7}, {std::nullopt, 500}};
    const auto order = PreloadOrder(items);
    Require(order == std::vector<std::size_t>{3, 1, 2, 4, 0}, "first-use records go first in their order, then the rest largest first, ties in recorded order");
    Require(PreloadOrder({}).empty(), "nothing to order gives an empty order");
}

void TestFirstUse() {
    TemporaryFolder folder("first-use");
    const auto path = folder.path / "pipelines.first-use";
    {
        PipelineFirstUse record(path);
        Require(record.Known() == 0, "a missing file has no records");
        Require(record.NoteGraphics(7), "the first note of a pipeline counts");
        Require(record.NoteCompute(1, 2), "the first note of a compute pipeline counts");
        Require(!record.NoteGraphics(7), "a second note of a pipeline does not count");
        Require(!record.Graphics(7), "this run's notes do not change the order of this run");
        Require(record.Dirty() && record.Save() && !record.Dirty(), "the record saves");
    }
    {
        PipelineFirstUse record(path);
        Require(record.Graphics(7) == 0u && record.Compute(1, 2) == 1u && !record.Compute(2, 1), "a saved record reads back");
        Require(record.NoteCompute(9, 9) && record.NoteGraphics(7) && record.NoteCompute(1, 2), "a later run notes its own order");
        Require(record.Save(), "the later run saves");
    }
    PipelineFirstUse merged(path);
    Require(merged.Graphics(7) == 0u, "a pipeline keeps the earliest position it had in any run");
    Require(merged.Compute(9, 9) == 0u && merged.Compute(1, 2) == 1u, "new pipelines join with their own position");
    std::ofstream(path, std::ios::trunc) << "something else\ng 0000000000000007 3\n";
    Require(PipelineFirstUse(path).Known() == 0, "a file of another format is not read");
}

void TestDriverChange() {
    PreloadDriver old{0x10de, 0x2204, (591u << 22u) | (44u << 14u), "00112233445566778899aabbccddeeff", "NVIDIA GeForce RTX 3090"};
    Require(!DescribePreloadDriverChange(std::nullopt, old), "without a record there is no change");
    Require(!DescribePreloadDriverChange(old, old), "the same driver is no change");
    auto updated = old;
    updated.driverVersion = (595u << 22u) | (2u << 14u);
    const auto change = DescribePreloadDriverChange(old, updated);
    Require(change && change->from == "NVIDIA GeForce RTX 3090 591.44" && change->to == "NVIDIA GeForce RTX 3090 595.02", "a driver update names both versions");
    auto recached = old;
    recached.cacheUuid = "ffeeddccbbaa99887766554433221100";
    const auto cache = DescribePreloadDriverChange(old, recached);
    Require(cache && cache->from.find("cache 00112233") != std::string::npos && cache->to.find("cache ffeeddcc") != std::string::npos, "a pipeline cache identity change is named");
    auto other = old;
    other.device = 0x2684;
    const auto gpu = DescribePreloadDriverChange(old, other);
    Require(gpu && gpu->from.find("10de:2204") != std::string::npos && gpu->to.find("10de:2684") != std::string::npos, "another GPU names both devices");
    const auto parsed = ParsePreloadDriver(FormatPreloadDriver(old));
    Require(parsed && *parsed == old, "a driver record reads back, the name with its spaces");
    Require(!ParsePreloadDriver("vendor zz device 1 driver 1 uuid - name x"), "a damaged record is not read");
    Require(PreloadDriverVersionText(0x1002, (2u << 22u) | (0u << 12u) | 302u) == "2.0.302", "other vendors use the Vulkan version layout");
}

void TestSkipList() {
    TemporaryFolder folder("skip");
    const auto path = folder.path / PipelineSkipFileName;
    {
        PipelineSkipList list;
        list.Open(path);
        Require(list.Entries().empty(), "a missing skip list is empty");
        list.Add({"0123456789abcdef", "10de-2204-9b4a0000-0011223344556677", "journal-00000000000000aa", "the driver\nfailed"});
        list.Add({"0123456789abcdef", "10de-2204-9b4a0000-0011223344556677", "recipe", "first"});
        list.Add({"0123456789abcdef", "10de-2204-9b4a0000-0011223344556677", "recipe", "second"});
    }
    Require(ReadAll(path) == "0123456789abcdef\t10de-2204-9b4a0000-0011223344556677\tjournal-00000000000000aa\tthe driver failed\n0123456789abcdef\t10de-2204-9b4a0000-0011223344556677\trecipe\tsecond\n", "the skip list keeps agc_precompile's tab-separated format, one entry per name");
    PipelineSkipList list;
    list.Open(path);
    const auto* found = list.Find("0123456789abcdef", "10de-2204-9b4a0000-0011223344556677", "recipe");
    Require(found != nullptr && found->reason == "second", "an entry reads back");
    Require(list.Find("0123456789abcdef", "other-device", "recipe") == nullptr, "an entry belongs to its device");
    list.Remove("0123456789abcdef", "10de-2204-9b4a0000-0011223344556677", "recipe");
    PipelineSkipList reread;
    reread.Open(path);
    Require(reread.Entries().size() == 1, "a removed entry is gone from the file");
}

void TestBuildingLog() {
    const std::vector<std::string> lines{
        "suspect\tc\t1",
        "start\t1\ta", "start\t1\tb", "end\t1\tb",
        "start\t2\ta", "quit\t2",
        "start\t3\tc", "end\t3\tc", "start\t3\ta", "start\t3\td",
    };
    const auto verdict = JudgePreloadBuildingLog(lines, 2);
    Require(verdict.crashed == std::vector<std::string>{"a"}, "a pipeline building at two endings without quitting is skipped");
    Require(verdict.suspects.size() == 1 && verdict.suspects.at("d") == 1, "one ending makes a suspect; a finished build clears it; a quit run counts nothing");
    TemporaryFolder folder("building");
    const auto path = folder.path / "preload-building.txt";
    std::ofstream(path) << "start\t5\tx\n";
    PreloadBuildingLog log;
    const auto opened = log.Open(path, 6, 2);
    Require(opened.crashed.empty() && opened.suspects.at("x") == 1, "opening judges the earlier runs");
    Require(ReadAll(path) == "suspect\tx\t1\n", "opening keeps only the suspects");
    log.Begin("y");
    log.End("y");
    log.Quit();
    Require(ReadAll(path) == "suspect\tx\t1\nstart\t6\ty\nend\t6\ty\nquit\t6\n", "builds and the quit are appended");
}

void TestGate() {
    PreloadGate gate;
    gate.AddWorkers(8);
    Require(gate.Effective() == 8, "without a limit every worker compiles");
    Require(gate.Lower() == 7 && gate.Raise() == 8 && gate.Raise() == 8, "the keys move the limit within the workers");
    gate.SetLimit(3);
    Require(gate.Effective() == 3, "a set limit applies");
    for (int at = 0; at < 5; ++at) gate.Lower();
    Require(gate.Effective() == 1, "the limit stays at least one");
    gate.SetLimit(6);
    gate.RemoveWorker();
    gate.RemoveWorker();
    gate.RemoveWorker();
    Require(gate.Effective() == 5 && gate.Workers() == 5, "the limit is capped by the workers left");
    gate.SetLimit(2);
    std::atomic<bool> cancelled{false};
    std::atomic<int> running{0};
    std::atomic<int> peak{0};
    std::vector<std::thread> threads;
    for (int at = 0; at < 6; ++at) {
        threads.emplace_back([&] {
            const PreloadGate::Hold hold(&gate, cancelled);
            const auto now = running.fetch_add(1) + 1;
            auto seen = peak.load();
            while (seen < now && !peak.compare_exchange_weak(seen, now)) {}
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            running.fetch_sub(1);
        });
    }
    for (auto& thread : threads) thread.join();
    Require(peak.load() <= 2 && peak.load() >= 1, "no more compiles run at once than the limit");
    Require(gate.Running() == 0, "no compile runs once every hold is gone");
    {
        const PreloadGate::Hold first(&gate, cancelled);
        const PreloadGate::Hold second(&gate, cancelled);
        Require(gate.Running() == 2, "the gate counts the compiles running");
    }
    Require(gate.Running() == 0, "released holds stop counting");
}

void TestRunCounts() {
    const PreloadRunCounts counts{"0123456789abcdef", 120, 7};
    const auto parsed = ParsePreloadRunCounts(FormatPreloadRunCounts(counts));
    Require(parsed && parsed->version == counts.version && parsed->journal == 120 && parsed->recipes == 7, "run counts read back");
    Require(!ParsePreloadRunCounts("version x\njournal 1\n"), "incomplete run counts are not read");
    Require(!ParsePreloadRunCounts("version x\njournal -1\nrecipes 2\n"), "damaged run counts are not read");
}

void TestScreenText() {
    Require(PreloadCountText(0) == "0" && PreloadCountText(999) == "999" && PreloadCountText(1204) == "1,204" && PreloadCountText(1234567) == "1,234,567", "counts group their thousands");
    Require(PreloadTimeLeftText(std::nullopt) == std::string("estimating time left") + PreloadEllipsis, "no rate is still estimating");
    Require(PreloadTimeLeftText(0.0) == "almost done" && PreloadTimeLeftText(9.9) == "almost done", "under ten seconds is almost done");
    Require(PreloadTimeLeftText(10.0) == "about 10 seconds left" && PreloadTimeLeftText(41.0) == "about 45 seconds left", "under a minute rounds up to five seconds");
    Require(PreloadTimeLeftText(60.0) == "about 1 min left" && PreloadTimeLeftText(125.0) == "about 3 min left", "minutes round up");
    Require(PreloadTimeLeftText(5400.0) == "about 1 h 30 min left" && PreloadTimeLeftText(7200.0) == "about 2 h left", "long waits are hours and minutes");
    bool threw = false;
    try {
        static_cast<void>(PreloadTimeLeftText(-1.0));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    Require(threw, "a negative time left throws");
    const std::string dot = std::string(" ") + PreloadMiddleDot + " ";
    Require(PreloadStatusText(1204, 3310, 300.0, true) == "1,204 of 3,310 ready" + dot + "about 5 min left", "the status counts what is ready and the time left");
    Require(PreloadStatusText(5, 10, std::nullopt, true) == "5 of 10 ready" + dot + "estimating time left" + PreloadEllipsis, "the status estimates until a rate exists");
    Require(PreloadStatusText(12, 10, std::nullopt, true) == "10 of 10 ready" + dot + "finishing up", "a finished plan is finishing up");
    Require(PreloadStatusText(0, 0, std::nullopt, false) == std::string("Reading the shader list") + PreloadEllipsis, "the status waits for the list");
    Require(PreloadStatusText(0, 0, std::nullopt, true) == std::string("Reading the shader list") + PreloadEllipsis, "a zero total is still reading the list, never finishing up");
    Require(PreloadActivityText(29, true, false) == "Building 29 shaders" && PreloadActivityText(1, true, false) == "Building 1 shader", "the activity counts the shaders building");
    Require(PreloadActivityText(0, true, false) == "Loading saved shaders" && PreloadActivityText(3, false, false) == "Getting ready", "the activity without builds loads or gets ready");
    Require(PreloadActivityText(2, true, true) == "Finishing up" && PreloadActivityText(0, true, true) == "Finishing up", "the tail after the last pipeline says it is finishing up");
    Require(PreloadFailureText(0).empty(), "no failures show nothing");
    Require(PreloadFailureText(1) == "1 shader could not be prepared (see log)" && PreloadFailureText(1500) == "1,500 shaders could not be prepared (see log)", "failures are one line pointing to the log");
    Require(PreloadTitleText(true) == "Preparing shaders" && PreloadTitleText(false) == "Loading shaders", "the title tells a first build from a warm load");
    Require(PreloadReasonText(true, true) == std::string("Graphics driver updated ") + PreloadEmDash + " rebuilding once", "a driver change explains the rebuild");
    Require(PreloadReasonText(false, true) == std::string("Shader compiler updated ") + PreloadEmDash + " rebuilding once" && PreloadReasonText(false, false).empty(), "a compiler change explains the rebuild, nothing else does");
    Require(PreloadConcurrencyText(12, 24).starts_with("Compiles at once: 12 of 24"), "the toast names the compiles at once");
    Require(AgcDriver::ProgressPercentText(0.0) == "0%" && AgcDriver::ProgressPercentText(0.996) == "99%" && AgcDriver::ProgressPercentText(1.0) == "100%" && AgcDriver::ProgressPercentText(-3.0) == "0%", "the percentage reaches 100 only when done");
}

void TestScreenshotMilestones() {
    using Shots = std::vector<PreloadShot>;
    PreloadShotPlan plan;
    Require(plan.Due({0.0, false, false, false, true}) == Shots{PreloadShot::First}, "the first frame is a milestone");
    Require(plan.Due({0.01, false, false, false, true}).empty(), "a frame without a new milestone takes nothing");
    Require(plan.Due({0.1, true, false, false, true}) == Shots{PreloadShot::Estimate}, "the first time-left estimate is a milestone");
    Require(plan.Due({0.2, true, false, false, true}).empty(), "the estimate is taken once");
    Require(plan.Due({0.26, true, false, false, true}) == Shots{PreloadShot::Quarter}, "a quarter done is a milestone");
    Require(plan.Due({0.8, true, true, false, true}) == (Shots{PreloadShot::Half, PreloadShot::ThreeQuarters, PreloadShot::Notice}), "milestones passed between frames share one frame");
    Require(plan.Due({0.9, true, true, false, true}).empty(), "the notice is taken once");
    Require(plan.Due({0.95, true, true, true, true}) == Shots{PreloadShot::Last}, "the last frame is a milestone");
    Require(plan.Due({1.0, true, true, true, true}).empty(), "the last frame is taken once");
    PreloadShotPlan early;
    Require(early.Due({1.0, true, true, false, false}) == Shots{PreloadShot::First}, "before the totals are known only the first frame is taken");
    Require(early.Due({0.0, true, true, false, false}).empty(), "unknown totals take no percentage, estimate or notice milestone");
    Require(early.Due({0.3, true, true, false, true}) == (Shots{PreloadShot::Estimate, PreloadShot::Quarter, PreloadShot::Notice}), "the milestones wait for known totals");
    PreloadShotPlan warm;
    Require(warm.Due({0.6, false, false, false, true}) == (Shots{PreloadShot::First, PreloadShot::Quarter, PreloadShot::Half}), "a warm start passes several milestones in its first frame");
    Require(warm.Due({0.6, false, false, true, true}) == Shots{PreloadShot::Last}, "play now takes the last frame");
    const Shots first{PreloadShot::First};
    const Shots several{PreloadShot::Half, PreloadShot::Notice};
    Require(PreloadShotFileName("20261207-153012", 1, first) == "20261207-153012-01-first.png", "screenshot names start with the run's time and a two-digit sequence");
    Require(PreloadShotFileName("20261207-153012", 12, several) == "20261207-153012-12-50-percent-notice.png", "a shared frame names every milestone");
    bool threw = false;
    try {
        static_cast<void>(PreloadShotFileName("x", 1, Shots{}));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    Require(threw, "a screenshot without a milestone throws");
}

void TestEnding() {
    const auto start = Clock::time_point{} + std::chrono::hours(2);
    const auto at = [&](double seconds) { return start + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds)); };
    const PreloadEnding done(start, PreloadEndReason::Done, 0.9);
    const auto begin = done.At(at(0.0));
    Require(Near(begin.fraction, 0.9) && !begin.ready && begin.fade == 0.0 && !begin.release, "the ending starts where the bar was");
    const auto filling = done.At(at(0.15));
    Require(filling.fraction > 0.95 && filling.fraction < 1.0 && !filling.ready, "the bar eases to full over the fill time");
    const auto full = done.At(at(PreloadEnding::FillSeconds));
    Require(Near(full.fraction, 1.0) && full.ready && full.fade == 0.0 && !full.release, "a full bar shows ready");
    const auto holding = done.At(at(PreloadEnding::FillSeconds + PreloadEnding::HoldSeconds - 0.01));
    Require(holding.ready && holding.fade == 0.0 && !holding.release, "ready holds before the fade");
    const auto fading = done.At(at(PreloadEnding::FillSeconds + PreloadEnding::HoldSeconds + PreloadEnding::FadeSeconds / 2.0));
    Require(Near(fading.fade, 0.5) && fading.ready && !fading.release, "the screen fades to black");
    const auto released = done.At(at(PreloadEnding::FillSeconds + PreloadEnding::HoldSeconds + PreloadEnding::FadeSeconds));
    Require(released.release && Near(released.fade, 1.0), "the title is let go once the fade ends");
    Require(done.At(start - std::chrono::seconds(1)).fraction == begin.fraction, "a time before the start is the start");
    const PreloadEnding now(start, PreloadEndReason::PlayNow, 0.4);
    const auto quick = now.At(at(PreloadEnding::QuickFadeSeconds / 2.0));
    Require(Near(quick.fraction, 0.4) && !quick.ready && Near(quick.fade, 0.5) && !quick.release, "play now fades quickly without filling the bar");
    Require(now.At(at(PreloadEnding::QuickFadeSeconds)).release, "play now lets go after its quick fade");
    Require(PreloadEnding::QuickFadeSeconds < PreloadEnding::FillSeconds + PreloadEnding::HoldSeconds + PreloadEnding::FadeSeconds, "play now skips the hold");
}

void TestScreenLayout() {
    for (char32_t code = 0x20; code < 0x7F; ++code) {
        const bool optional = code == U'$' || code == U'&' || code == U'@' || code == U'^' || code == U'`' || code == U'{' || code == U'}' || code == U'~';
        Require(optional || AgcDriver::ProgressFontHas(code), "the progress font draws printable character " + std::to_string(static_cast<unsigned>(code)));
    }
    Require(AgcDriver::ProgressFontHas(U'·') && AgcDriver::ProgressFontHas(U'—') && AgcDriver::ProgressFontHas(U'…'), "the progress font draws the middle dot, em dash and ellipsis");
    Require(AgcDriver::ProgressTextWidth("ab", 20.0) > AgcDriver::ProgressTextWidth("a", 20.0) && AgcDriver::ProgressTextWidth("a", 40.0) > AgcDriver::ProgressTextWidth("a", 20.0), "text widths grow with text and size");
    Require(AgcDriver::ProgressTextWidth("\xFF", 10.0) > 0.0, "an invalid byte still takes room");
    AgcDriver::ProgressScreen screen;
    screen.title = PreloadTitleText(true);
    screen.subtitle = PreloadReasonText(true, false);
    screen.fraction = 0.42;
    screen.status = PreloadStatusText(1204, 3310, 300.0, true);
    screen.activity = PreloadActivityText(29, true, false);
    screen.notice = PreloadFailureText(3);
    screen.toast = PreloadConcurrencyText(12, 24);
    screen.toastOpacity = 1.0;
    screen.hint = "Press Enter or A to play now";
    screen.seconds = 1.3;
    for (const VkExtent2D extent : {VkExtent2D{1920, 1080}, VkExtent2D{3840, 2160}, VkExtent2D{1280, 720}, VkExtent2D{800, 1280}, VkExtent2D{320, 200}}) {
        const auto layout = AgcDriver::LayOutProgressScreen(screen, extent);
        Require(layout.palette.has_value(), "the progress screen brings its own colours");
        Require(layout.bounds.x == 0 && layout.bounds.y == 0 && layout.bounds.width == static_cast<std::int32_t>(extent.width) && layout.bounds.height == static_cast<std::int32_t>(extent.height), "the progress screen covers the window");
        Require(layout.rects.size() > 200, "the progress screen draws its text");
        for (const auto& rect : layout.rects) {
            if (rect.shape == AgcDriver::OverlayShape::Rect || rect.shape == AgcDriver::OverlayShape::FadeDown) continue;
            Require(rect.x >= -2 && rect.y >= -2 && rect.x + rect.width <= static_cast<std::int32_t>(extent.width) + 2 && rect.y + rect.height <= static_cast<std::int32_t>(extent.height) + 2, "progress screen shapes stay inside the window");
        }
    }
    const auto count = [](const AgcDriver::OverlayLayout& layout, AgcDriver::OverlayShape shape) {
        std::size_t found = 0;
        for (const auto& rect : layout.rects) found += rect.shape == shape ? 1 : 0;
        return found;
    };
    auto empty = screen;
    empty.fraction = 0.0;
    auto half = screen;
    half.fraction = 0.5;
    Require(count(AgcDriver::LayOutProgressScreen(half, {1920, 1080}), AgcDriver::OverlayShape::RoundedBox) > count(AgcDriver::LayOutProgressScreen(empty, {1920, 1080}), AgcDriver::OverlayShape::RoundedBox), "a started bar draws its fill");
    auto later = half;
    later.seconds = half.seconds + 0.4;
    const auto before = AgcDriver::LayOutProgressScreen(half, {1920, 1080});
    const auto after = AgcDriver::LayOutProgressScreen(later, {1920, 1080});
    bool moved = before.rects.size() != after.rects.size();
    for (std::size_t at = 0; !moved && at < before.rects.size(); ++at) moved = before.rects[at].color != after.rects[at].color || before.rects[at].ax != after.rects[at].ax;
    Require(moved, "the screen animates with time when nothing finished");
    auto veiled = half;
    veiled.fade = 0.5;
    const auto veil = AgcDriver::LayOutProgressScreen(veiled, {1920, 1080}).rects.back();
    Require(veil.x == 0 && veil.y == 0 && veil.width == 1920 && veil.height == 1080 && veil.shape == AgcDriver::OverlayShape::Rect, "a fading screen ends with a veil over the whole window");
    auto readyScreen = half;
    readyScreen.ready = true;
    readyScreen.fraction = 1.0;
    readyScreen.seconds = 0.0;
    auto readyLater = readyScreen;
    readyLater.seconds = 0.4;
    const auto readyBefore = AgcDriver::LayOutProgressScreen(readyScreen, {1920, 1080});
    const auto readyAfter = AgcDriver::LayOutProgressScreen(readyLater, {1920, 1080});
    bool readyMoved = readyBefore.rects.size() != readyAfter.rects.size();
    for (std::size_t at = 0; !readyMoved && at < readyBefore.rects.size(); ++at) readyMoved = readyBefore.rects[at].color != readyAfter.rects[at].color || readyBefore.rects[at].ax != readyAfter.rects[at].ax;
    Require(!readyMoved, "a ready screen shows a still check mark, not the spinner");
    const VkExtent2D small{640, 360};
    const auto rgb = AgcDriver::RasterizeOverlayLayout(AgcDriver::LayOutProgressScreen(half, small), small);
    Require(rgb.size() == 640u * 360u * 3u, "the raster holds every pixel");
    Require(rgb[0] < 24 && rgb[1] < 24 && rgb[2] < 32, "the raster's corner is the near-black background");
    const auto unit = 360.0 / 1080.0;
    const auto barLeft = 320.0 - std::min(860.0 * unit, 640.0 * 0.86) / 2.0;
    const auto filled = (180u * 640u + static_cast<std::size_t>(barLeft + 8.0)) * 3u;
    Require(rgb[filled + 2] > 180 && rgb[filled + 2] > rgb[filled] + 60, "the raster draws the filled bar in the accent colour");
}

}

int main() {
    try {
        TestTimeLeft();
        TestOrder();
        TestFirstUse();
        TestDriverChange();
        TestSkipList();
        TestBuildingLog();
        TestGate();
        TestRunCounts();
        TestScreenText();
        TestScreenLayout();
        TestScreenshotMilestones();
        TestEnding();
    } catch (const std::exception& error) {
        std::cerr << "agc_pipeline_preload: " << error.what() << '\n';
        return 1;
    }
    std::cout << "agc_pipeline_preload: ok\n";
    return 0;
}
