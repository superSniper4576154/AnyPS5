#define SDL_MAIN_HANDLED
#include "prx/libSceAgcDriver/Execution/include/ComputeAhead.hpp"
#include "prx/libSceAgcDriver/Execution/include/PerformanceOverlay.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/PipelineBinaries.hpp"
#include "prx/libSceAgcDriver/Graphics/include/PipelineJournal.hpp"
#include "ShaderCacheDirectory.hpp"
#include "ShaderDiskCache.hpp"
#include <SDL.h>
#include <SDL_vulkan.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <spawn.h>
#include <sys/resource.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/prctl.h>
#endif
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
extern char** environ;
#endif

namespace {

namespace Ahead = AgcDriver::ComputeAhead;
using Clock = std::chrono::steady_clock;

constexpr std::uint64_t GiantWords = 300000;
constexpr std::uint64_t DriverBytesPerSpirvByte = 256;
constexpr std::uint64_t ProcessWords = 10000000;
constexpr std::uint64_t MinimumProcessWords = 2000000;
constexpr std::uint64_t PipelineWords = 300000;
constexpr std::size_t MaximumStarting = 4;
constexpr std::size_t MaximumIsolated = 4;
constexpr unsigned MaximumFruitlessDeaths = 3;
constexpr unsigned MaximumUnkept = 3;
constexpr unsigned MaximumChecks = 4;
constexpr std::chrono::milliseconds PollInterval{250};
constexpr std::chrono::seconds ProgressInterval{5};
constexpr std::chrono::minutes MaximumSilence{5};
constexpr const char* JournalPrefix = "journal-";
constexpr const char* JournalFileName = "pipelines.journal";
constexpr const char* RecipeFolderName = "compute-ahead";
constexpr const char* RecipeExtension = ".ahead";
constexpr const char* SkippedFileName = "precompile-skipped.txt";
constexpr const char* LogFileName = "precompile.log";
constexpr int DeviceLostExitCode = 70;

enum ExitCode { AllStored = 0, Error = 1, SomeFailed = 2, Stopped = 3 };

#ifdef _WIN32
using NativeStream = HANDLE;
const NativeStream NoStream = INVALID_HANDLE_VALUE;
#else
using NativeStream = int;
constexpr NativeStream NoStream = -1;
#endif

struct Options {
    std::filesystem::path cache;
    std::filesystem::path summary;
    std::filesystem::path log;
    unsigned threads = 0;
    std::uint64_t memoryMib = 0;
    std::uint64_t spirvMib = 0;
    std::uint64_t limit = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t maxWords = std::numeric_limits<std::uint64_t>::max();
    bool dryRun = false;
    bool lowPriority = false;
    bool headless = false;
    bool retryFailed = false;
    bool journal = true;
    bool worker = false;
    bool journalWorker = false;
    std::string crashRecipes;
    NativeStream input = NoStream;
    NativeStream output = NoStream;
    std::uint64_t parent = 0;
};

std::filesystem::path ArgumentPath(const std::string& text) {
#ifdef _WIN32
    const auto size = MultiByteToWideChar(CP_ACP, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
    std::wstring wide(static_cast<std::size_t>(std::max(size, 0)), L'\0');
    if (size > 0) MultiByteToWideChar(CP_ACP, 0, text.data(), static_cast<int>(text.size()), wide.data(), size);
    return wide;
#else
    return text;
#endif
}

std::string Display(const std::filesystem::path& path) {
    const auto text = path.u8string();
    std::string shown(reinterpret_cast<const char*>(text.data()), text.size());
    if (shown.starts_with("\\\\?\\")) shown.erase(0, 4);
    return shown;
}

void SetVariable(const char* name, const std::filesystem::path& value) {
#ifdef _WIN32
    const std::wstring wide(name, name + std::strlen(name));
    if (_wputenv_s(wide.c_str(), value.c_str()) != 0) throw std::runtime_error(std::string("cannot set ") + name);
#else
    if (setenv(name, value.c_str(), 1) != 0) throw std::runtime_error(std::string("cannot set ") + name);
#endif
}

void ClearVariable(const char* name) {
#ifdef _WIN32
    static_cast<void>(_putenv_s(name, ""));
#else
    static_cast<void>(unsetenv(name));
#endif
}

bool IsSet(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && *value != '\0';
}

std::uint64_t Number(std::string_view option, std::string_view text, std::uint64_t minimum) {
    std::uint64_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || value < minimum) throw std::runtime_error("invalid value for " + std::string(option) + ": " + std::string(text));
    return value;
}

Options Parse(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string argument(argv[index]);
        const auto value = [&]() -> std::string {
            if (++index == argc || *argv[index] == '\0') throw std::runtime_error("missing value: " + argument);
            return argv[index];
        };
        const auto stream = [&] {
#ifdef _WIN32
            return reinterpret_cast<HANDLE>(static_cast<std::uintptr_t>(Number(argument, value(), 1)));
#else
            return static_cast<int>(Number(argument, value(), 0));
#endif
        };
        if (argument == "--cache") options.cache = ArgumentPath(value());
        else if (argument == "--threads") options.threads = static_cast<unsigned>(std::min<std::uint64_t>(Number(argument, value(), 1), 1024));
        else if (argument == "--memory-gb") options.memoryMib = std::min<std::uint64_t>(Number(argument, value(), 1), 1u << 20u) << 10u;
        else if (argument == "--spirv-mib") options.spirvMib = std::min<std::uint64_t>(Number(argument, value(), 1), 1u << 30u);
        else if (argument == "--limit") options.limit = Number(argument, value(), 0);
        else if (argument == "--max-words") options.maxWords = Number(argument, value(), 1);
        else if (argument == "--summary") options.summary = ArgumentPath(value());
        else if (argument == "--log") options.log = ArgumentPath(value());
        else if (argument == "--dry-run") options.dryRun = true;
        else if (argument == "--low-priority") options.lowPriority = true;
        else if (argument == "--headless") options.headless = true;
        else if (argument == "--retry-failed") options.retryFailed = true;
        else if (argument == "--no-journal") options.journal = false;
        else if (argument == "--crash-recipe") options.crashRecipes = value();
        else if (argument == "--worker") options.worker = true;
        else if (argument == "--worker-journal") options.journalWorker = true;
        else if (argument == "--worker-input") options.input = stream();
        else if (argument == "--worker-output") options.output = stream();
        else if (argument == "--worker-parent") options.parent = Number(argument, value(), 1);
        else throw std::runtime_error("unknown argument: " + argument + " (--help lists them)");
    }
    return options;
}

std::string HexText(std::uint64_t value) {
    char text[17];
    std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(value));
    return text;
}

std::string OneLine(std::string text) {
    for (auto& character : text) {
        if (static_cast<unsigned char>(character) < 0x20u) character = ' ';
    }
    if (text.size() > 1000) text.resize(1000);
    return text;
}

std::vector<std::string> Fields(std::string_view line) {
    std::vector<std::string> fields;
    for (;;) {
        const auto end = line.find('\t');
        fields.emplace_back(line.substr(0, end));
        if (end == std::string_view::npos) return fields;
        line.remove_prefix(end + 1);
    }
}

template<typename... TValues>
std::string Line(const TValues&... values) {
    std::ostringstream text;
    std::size_t index = 0;
    ((text << (index++ != 0 ? "\t" : "") << values), ...);
    return text.str();
}

std::uint64_t Whole(const std::vector<std::string>& fields, std::size_t index) {
    return index < fields.size() ? std::strtoull(fields[index].c_str(), nullptr, 10) : 0;
}

const std::string& Text(const std::vector<std::string>& fields, std::size_t index) {
    static const std::string none;
    return index < fields.size() ? fields[index] : none;
}

bool WriteAll(NativeStream stream, std::string_view bytes) {
    while (!bytes.empty()) {
#ifdef _WIN32
        DWORD written = 0;
        if (!WriteFile(stream, bytes.data(), static_cast<DWORD>(std::min<std::size_t>(bytes.size(), 1u << 20u)), &written, nullptr) || written == 0) return false;
#else
        const auto written = ::write(stream, bytes.data(), bytes.size());
        if (written < 0 && errno == EINTR) continue;
        if (written <= 0) return false;
#endif
        bytes.remove_prefix(static_cast<std::size_t>(written));
    }
    return true;
}

std::size_t ReadSome(NativeStream stream, std::span<char> bytes) {
#ifdef _WIN32
    DWORD read = 0;
    if (!ReadFile(stream, bytes.data(), static_cast<DWORD>(bytes.size()), &read, nullptr)) return 0;
    return read;
#else
    for (;;) {
        const auto read = ::read(stream, bytes.data(), bytes.size());
        if (read < 0 && errno == EINTR) continue;
        return read <= 0 ? 0 : static_cast<std::size_t>(read);
    }
#endif
}

void CloseStream(NativeStream& stream) {
    if (stream == NoStream) return;
#ifdef _WIN32
    CloseHandle(stream);
#else
    ::close(stream);
#endif
    stream = NoStream;
}

template<typename TReceive>
void ReadLines(NativeStream stream, TReceive&& receive) {
    std::array<char, 4096> buffer;
    std::string pending;
    while (const auto size = ReadSome(stream, buffer)) {
        pending.append(buffer.data(), size);
        std::size_t begin = 0;
        for (auto end = pending.find('\n'); end != std::string::npos; end = pending.find('\n', begin)) {
            receive(pending.substr(begin, end - begin));
            begin = end + 1;
        }
        pending.erase(0, begin);
    }
}

[[noreturn]] void EndProcess(int code) {
    std::fflush(nullptr);
#ifdef _WIN32
    TerminateProcess(GetCurrentProcess(), static_cast<UINT>(code));
#endif
    std::_Exit(code);
}

class Outbox {
public:
    explicit Outbox(NativeStream stream) : stream(stream) {}

    void Send(std::string line) {
        line.push_back('\n');
        std::lock_guard lock(mutex);
        if (!WriteAll(stream, line)) EndProcess(Error);
    }

private:
    NativeStream stream;
    std::mutex mutex;
};

class Inbox {
public:
    explicit Inbox(NativeStream stream) {
        std::thread([this, stream] {
            ReadLines(stream, [this](const std::string& line) { receive(line); });
            EndProcess(Error);
        }).detach();
    }

    std::optional<std::string> Next() {
        std::unique_lock lock(mutex);
        arrived.wait(lock, [&] { return !names.empty() || ended; });
        if (names.empty()) return std::nullopt;
        auto name = std::move(names.front());
        names.pop_front();
        return name;
    }

    bool MayCompile(const std::string& name) {
        std::unique_lock lock(mutex);
        arrived.wait(lock, [&] { return answers.contains(name); });
        const bool yes = answers.at(name);
        answers.erase(name);
        return yes;
    }

private:
    void receive(const std::string& line) {
        const auto fields = Fields(line);
        {
            std::lock_guard lock(mutex);
            if (fields[0] == "do") names.push_back(Text(fields, 1));
            else if (fields[0] == "end") ended = true;
            else if (fields[0] == "yes" || fields[0] == "no") answers[Text(fields, 1)] = fields[0] == "yes";
        }
        arrived.notify_all();
    }

    std::mutex mutex;
    std::condition_variable arrived;
    std::deque<std::string> names;
    std::map<std::string, bool> answers;
    bool ended = false;
};

class HiddenWindow {
public:
    static constexpr std::uint32_t Width = 1920;
    static constexpr std::uint32_t Height = 1080;

    HiddenWindow() {
        SDL_SetMainReady();
        if (SDL_Init(SDL_INIT_VIDEO) != 0) throw std::runtime_error(SDL_GetError());
        window = SDL_CreateWindow("AnyPS5 pipeline precompile", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, static_cast<int>(Width), static_cast<int>(Height), SDL_WINDOW_HIDDEN | SDL_WINDOW_VULKAN);
        unsigned count = 0;
        if (window != nullptr && SDL_Vulkan_GetInstanceExtensions(window, &count, nullptr)) {
            extensions.resize(count);
            if (SDL_Vulkan_GetInstanceExtensions(window, &count, extensions.data())) return;
        }
        const std::string reason = SDL_GetError();
        if (window != nullptr) SDL_DestroyWindow(window);
        SDL_Quit();
        throw std::runtime_error(reason);
    }

    ~HiddenWindow() {
        SDL_DestroyWindow(window);
        SDL_Quit();
    }

    HiddenWindow(const HiddenWindow&) = delete;
    HiddenWindow& operator=(const HiddenWindow&) = delete;

    [[nodiscard]] AgcDriver::PresentationWindow Describe() const {
        const auto createSurface = +[](void* context, VkInstance instance) {
            VkSurfaceKHR surface = VK_NULL_HANDLE;
            if (!SDL_Vulkan_CreateSurface(static_cast<SDL_Window*>(context), instance, &surface)) throw std::runtime_error(std::string("SDL_Vulkan_CreateSurface failed: ") + SDL_GetError());
            return surface;
        };
        const auto drawableSize = +[](void* context, std::uint32_t* width, std::uint32_t* height) {
            int drawableWidth = 0;
            int drawableHeight = 0;
            SDL_Vulkan_GetDrawableSize(static_cast<SDL_Window*>(context), &drawableWidth, &drawableHeight);
            *width = static_cast<std::uint32_t>(std::max(drawableWidth, 0));
            *height = static_cast<std::uint32_t>(std::max(drawableHeight, 0));
        };
        return {window, extensions, createSurface, drawableSize, Width, Height, nullptr};
    }

private:
    SDL_Window* window = nullptr;
    std::vector<const char*> extensions;
};

std::optional<int> VulkanResultOf(const std::string& error) {
    constexpr std::string_view marker = "Vulkan result ";
    const auto at = error.find(marker);
    if (at == std::string::npos) return std::nullopt;
    return std::atoi(error.c_str() + at + marker.size());
}

std::string IdentityText(const ShaderRecompiler::PipelineIdentity& identity) {
    return identity.Empty() ? std::string() : HexText(identity.high) + HexText(identity.low);
}

struct JournalStored {
    Ahead::StoredPipelines pipelines;
    ShaderRecompiler::PipelineIdentity identity;
    std::uint64_t words = 0;
    double compileMs = 0;
    bool avoided = false;
};

thread_local JournalStored journalStored;
thread_local std::uint64_t journalKey = 0;

class Worker {
public:
    explicit Worker(const Options& options) : options(options), out(options.output), in(options.input) {}

    int Run() {
        std::unique_ptr<HiddenWindow> window;
        std::string headlessReason = options.headless ? "--headless" : "";
        if (!options.headless) {
            try {
                window = std::make_unique<HiddenWindow>();
            } catch (const std::exception& error) {
                headlessReason = std::string("no window could be created: ") + error.what();
            }
        }
        SetVariable("APS5_HEADLESS_PIPELINE_CACHE", "1");
        std::unique_ptr<AgcDriver::VulkanDevice> device;
        try {
            using Recorded = AgcDriver::VulkanDevice::RecordedPipelines;
            if (window != nullptr) {
                const auto described = window->Describe();
                device = std::make_unique<AgcDriver::VulkanDevice>(&described, Recorded::Leave);
            } else {
                device = std::make_unique<AgcDriver::VulkanDevice>(nullptr, Recorded::Leave);
            }
        } catch (const std::exception& error) {
            out.Send(Line("refuse", OneLine(std::string("no Vulkan device: ") + error.what())));
            return Error;
        }
        store = device->PipelineBinaryStore();
        if (store == nullptr) {
            out.Send(Line("refuse", "pipeline binaries are not active on this device"));
            return Error;
        }
        out.Send(Line("ready", Display(store->Folder().filename()), HexText(ShaderRecompiler::ShaderDiskCache::SourceVersion()), Display(store->Folder()), OneLine(device->DeviceName()), OneLine(device->DriverInfo()), OneLine(headlessReason)));
        std::atomic<bool> ended{false};
        std::thread heartbeat([&] {
            while (!ended.load(std::memory_order_relaxed)) {
                out.Send(Line("memory", AgcDriver::ReadProcessPrivateBytes().value_or(0)));
                for (unsigned step = 0; step < 10 && !ended.load(std::memory_order_relaxed); ++step) std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        });
        std::string failure;
        try {
            if (options.journalWorker) runJournal(*device, window != nullptr);
            else runRecipes(*device, window != nullptr);
        } catch (const std::exception& error) {
            failure = error.what();
        }
        device->SavePipelineCache();
        sendCounts();
        ended.store(true, std::memory_order_relaxed);
        heartbeat.join();
        if (!failure.empty()) {
            out.Send(Line("refuse", OneLine(failure)));
            EndProcess(Error);
        }
        out.Send("finished");
        device.reset();
        window.reset();
        EndProcess(AllStored);
    }

private:
    template<typename TReplay>
    static void waitFor(const TReplay& replay, bool windowed) {
        while (!replay.Done()) {
            if (windowed) SDL_PumpEvents();
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }

    void crashOn(const std::string& name) const {
        if (options.crashRecipes.empty()) return;
        std::stringstream names(options.crashRecipes);
        for (std::string crash; std::getline(names, crash, ',');) {
            if (crash != name) continue;
            std::this_thread::sleep_for(std::chrono::seconds(2));
            volatile std::uintptr_t address = 8;
            *reinterpret_cast<volatile int*>(address) = 1;
        }
    }

    void end(const std::string& name, const Ahead::WorkResult& result, bool refused, bool graphics) {
        const auto& pipelines = result.pipelines;
        const char* outcome = "stored";
        if (refused) outcome = "refused";
        else if (result.avoided) outcome = "avoided";
        else if (!result.error.empty()) {
            const auto code = VulkanResultOf(result.error);
            if (code == VK_ERROR_DEVICE_LOST) {
                out.Send(Line("lost", name, OneLine(result.error)));
                EndProcess(DeviceLostExitCode);
            }
            outcome = code == VK_ERROR_OUT_OF_HOST_MEMORY || code == VK_ERROR_OUT_OF_DEVICE_MEMORY || result.error.find("bad_alloc") != std::string::npos ? "memory" : "failed";
        } else if (graphics || pipelines.present == pipelines.wanted) outcome = "present";
        else if (options.dryRun) outcome = "missing";
        else if (pipelines.present + pipelines.stored != pipelines.wanted) outcome = "unkept";
        sendCounts();
        out.Send(Line("done", name, outcome, result.words, pipelines.wanted, pipelines.present, pipelines.stored, pipelines.deviceAddress ? 1 : 0, static_cast<std::uint64_t>(result.rebuildMs), static_cast<std::uint64_t>(result.compileMs), IdentityText(result.identity), OneLine(result.error)));
    }

    void sendCounts() {
        const auto counts = store->Counters();
        out.Send(Line("counts", counts.compiled, counts.fromDriverCache, counts.fromOldFile, counts.storedBytes, counts.compileNanoseconds / 1000000u, counts.severalParts));
    }

    bool mayCompile(const std::string& name, const ShaderRecompiler::PipelineIdentity& identity) {
        out.Send(Line("claim", name, IdentityText(identity)));
        if (!in.MayCompile(name)) return false;
        crashOn(name);
        return true;
    }

    void runRecipes(AgcDriver::VulkanDevice& device, bool windowed) {
        const auto directory = Ahead::Directory();
        Ahead::Work work;
        work.threads = options.threads;
        work.compile = !options.dryRun;
        work.next = [this, directory]() -> std::optional<Ahead::RecipeFile> {
            const auto name = in.Next();
            if (!name) return std::nullopt;
            Ahead::RecipeFile file;
            file.path = directory / (*name + RecipeExtension);
            return file;
        };
        work.mayCompile = [this](const Ahead::RecipeFile& file, const ShaderRecompiler::PipelineIdentity& identity) { return mayCompile(Display(file.path.stem()), identity); };
        work.finished = [this](const Ahead::RecipeFile& file, const Ahead::WorkResult& result) { end(Display(file.path.stem()), result, false, false); };
        const auto replay = Ahead::StartWork(device, std::move(work));
        waitFor(*replay, windowed);
        replay->Wait();
    }

    void runJournal(AgcDriver::VulkanDevice& device, bool windowed) {
        const auto nameOf = [](const AgcDriver::Graphics::PipelineJournalItem& item) { return JournalPrefix + HexText(item.key); };
        std::unordered_map<std::string, std::size_t> indices;
        AgcDriver::Graphics::PipelineJournalHooks hooks;
        hooks.compute = [&](const ShaderRecompiler::RecompileResult& shader, bool) {
            journalStored.words = shader.spirv.size();
            journalStored.identity = AgcDriver::Graphics::DescribedPipelineIdentity(shader);
            journalStored.pipelines = device.StoreComputePipelines(shader, false);
            if (options.dryRun || journalStored.pipelines.present == journalStored.pipelines.wanted) return false;
            journalStored.avoided = !mayCompile(JournalPrefix + HexText(journalKey), journalStored.identity);
            if (journalStored.avoided) return false;
            const auto started = Clock::now();
            journalStored.pipelines = device.StoreComputePipelines(shader, true);
            journalStored.compileMs = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
            return true;
        };
        AgcDriver::Graphics::PipelineJournalWork work;
        work.threads = options.threads;
        work.listed = [&](std::span<const AgcDriver::Graphics::PipelineJournalItem> items) {
            for (std::size_t index = 0; index < items.size(); ++index) {
                const auto name = nameOf(items[index]);
                if (indices.emplace(name, index).second) out.Send(Line("item", name, items[index].moduleBytes / sizeof(std::uint32_t), items[index].compute ? 0 : 1));
            }
            out.Send("items");
        };
        work.next = [&]() -> std::optional<std::size_t> {
            for (;;) {
                const auto name = in.Next();
                if (!name) return std::nullopt;
                journalStored = {};
                journalKey = std::strtoull(name->c_str() + std::strlen(JournalPrefix), nullptr, 16);
                if (const auto found = indices.find(*name); found != indices.end()) return found->second;
                Ahead::WorkResult gone;
                gone.error = "the journal no longer holds it";
                end(*name, gone, true, false);
            }
        };
        work.finished = [&](const AgcDriver::Graphics::PipelineJournalItem& item, const std::string& error, bool refused) {
            Ahead::WorkResult result;
            result.pipelines = journalStored.pipelines;
            result.identity = journalStored.identity;
            result.words = journalStored.words;
            result.compileMs = journalStored.compileMs;
            result.avoided = journalStored.avoided;
            result.error = error;
            end(nameOf(item), result, refused, !item.compute);
        };
        const auto replay = device.StartJournalWork(std::move(hooks), std::move(work));
        if (replay == nullptr) return;
        waitFor(*replay, windowed);
        replay->Wait();
    }

    const Options& options;
    Outbox out;
    Inbox in;
    const AgcDriver::Graphics::PipelineBinaries* store = nullptr;
};

int RunWorker(const Options& options) {
#ifdef _WIN32
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
    if (options.lowPriority) SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
#else
#ifdef __linux__
    prctl(PR_SET_PDEATHSIG, SIGKILL);
#endif
    if (static_cast<std::uint64_t>(getppid()) != options.parent) return Error;
    std::signal(SIGPIPE, SIG_IGN);
    if (options.lowPriority) static_cast<void>(setpriority(PRIO_PROCESS, 0, 10));
#endif
    if (options.input == NoStream || options.output == NoStream) throw std::runtime_error("--worker is started by this program itself");
    static auto* worker = new Worker(options);
    return worker->Run();
}

struct Event {
    unsigned worker = 0;
    bool closed = false;
    std::string line;
};

class EventQueue {
public:
    void Push(Event event) {
        std::lock_guard lock(mutex);
        events.push_back(std::move(event));
        arrived.notify_all();
    }

    std::deque<Event> Take(std::chrono::milliseconds patience) {
        std::unique_lock lock(mutex);
        arrived.wait_for(lock, patience, [&] { return !events.empty(); });
        return std::exchange(events, {});
    }

private:
    std::mutex mutex;
    std::condition_variable arrived;
    std::deque<Event> events;
};

std::filesystem::path ExecutablePath() {
#ifdef _WIN32
    std::wstring path(MAX_PATH, L'\0');
    for (;;) {
        const auto length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
        if (length == 0) throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), "GetModuleFileNameW");
        if (length < path.size()) {
            path.resize(length);
            return path;
        }
        path.resize(path.size() * 2);
    }
#elif defined(__APPLE__)
    std::uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::vector<char> path(size);
    if (_NSGetExecutablePath(path.data(), &size) != 0) throw std::runtime_error("the program's path is not known");
    return path.data();
#else
    return std::filesystem::read_symlink("/proc/self/exe");
#endif
}

class ChildProcess {
public:
    ChildProcess(std::vector<std::string> arguments, const std::filesystem::path& log, EventQueue& events, unsigned id) {
        NativeStream childInput = NoStream;
        NativeStream childOutput = NoStream;
        NativeStream logStream = NoStream;
        const auto closeChildEnds = [&] {
            CloseStream(childInput);
            CloseStream(childOutput);
            CloseStream(logStream);
        };
        try {
            openPipe(childInput, input, true);
            openPipe(output, childOutput, false);
            logStream = openLog(log);
            start(std::move(arguments), childInput, childOutput, logStream);
        } catch (...) {
            closeChildEnds();
            CloseStream(input);
            CloseStream(output);
            throw;
        }
        closeChildEnds();
        reader = std::thread([this, &events, id] {
            ReadLines(output, [&](std::string line) { events.Push({id, false, std::move(line)}); });
            events.Push({id, true, {}});
        });
    }

    ~ChildProcess() {
        Kill();
        static_cast<void>(Wait());
        CloseStream(input);
        if (reader.joinable()) reader.join();
        CloseStream(output);
#ifdef _WIN32
        CloseHandle(process);
#endif
    }

    ChildProcess(const ChildProcess&) = delete;
    ChildProcess& operator=(const ChildProcess&) = delete;

    void Send(const std::string& text) { static_cast<void>(WriteAll(input, text)); }

    void Kill() {
        if (ended) return;
#ifdef _WIN32
        TerminateProcess(process, Stopped);
#else
        ::kill(process, SIGKILL);
#endif
    }

    std::string Wait() {
        if (ended) return how;
        ended = true;
#ifdef _WIN32
        WaitForSingleObject(process, INFINITE);
        DWORD code = 0;
        GetExitCodeProcess(process, &code);
        char text[64];
        std::snprintf(text, sizeof(text), code >= 0x80000000u ? "exception 0x%08lx" : "exit code %lu", code);
        how = text;
#else
        int status = 0;
        pid_t waited = 0;
        do waited = ::waitpid(process, &status, 0);
        while (waited < 0 && errno == EINTR);
        if (waited < 0) how = "unknown end";
        else if (WIFSIGNALED(status)) how = "signal " + std::to_string(WTERMSIG(status));
        else how = "exit code " + std::to_string(WEXITSTATUS(status));
#endif
        return how;
    }

private:
#ifdef _WIN32
    static void openPipe(NativeStream& readEnd, NativeStream& writeEnd, bool childReads) {
        SECURITY_ATTRIBUTES inherited{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
        if (!CreatePipe(&readEnd, &writeEnd, &inherited, 1u << 16u)) throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), "CreatePipe");
        SetHandleInformation(childReads ? writeEnd : readEnd, HANDLE_FLAG_INHERIT, 0);
    }

    static NativeStream openLog(const std::filesystem::path& path) {
        SECURITY_ATTRIBUTES inherited{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
        const auto handle = CreateFileW(path.c_str(), FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, &inherited, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (handle == INVALID_HANDLE_VALUE) throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), "cannot open " + Display(path));
        return handle;
    }

    static HANDLE job() {
        static const HANDLE created = [] {
            const auto handle = CreateJobObjectW(nullptr, nullptr);
            if (handle == nullptr) throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), "CreateJobObjectW");
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
            limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION;
            if (!SetInformationJobObject(handle, JobObjectExtendedLimitInformation, &limits, sizeof(limits))) throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), "SetInformationJobObject");
            return handle;
        }();
        return created;
    }

    void start(std::vector<std::string> arguments, NativeStream childInput, NativeStream childOutput, NativeStream log) {
        const auto number = [](HANDLE handle) { return std::to_string(reinterpret_cast<std::uintptr_t>(handle)); };
        arguments.insert(arguments.end(), {"--worker-input", number(childInput), "--worker-output", number(childOutput), "--worker-parent", std::to_string(GetCurrentProcessId())});
        const auto executable = ExecutablePath();
        auto command = L"\"" + executable.native() + L"\"";
        for (const auto& argument : arguments) command += L" " + std::wstring(argument.begin(), argument.end());
        STARTUPINFOW startup{};
        startup.cb = sizeof(startup);
        startup.dwFlags = STARTF_USESTDHANDLES;
        startup.hStdOutput = log;
        startup.hStdError = log;
        PROCESS_INFORMATION created{};
        if (!CreateProcessW(executable.c_str(), command.data(), nullptr, nullptr, TRUE, CREATE_SUSPENDED | CREATE_NO_WINDOW, nullptr, nullptr, &startup, &created)) throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), "CreateProcessW");
        process = created.hProcess;
        const bool assigned = AssignProcessToJobObject(job(), process) != 0;
        const auto code = GetLastError();
        if (assigned) ResumeThread(created.hThread);
        else TerminateProcess(process, Error);
        CloseHandle(created.hThread);
        if (assigned) return;
        CloseHandle(process);
        throw std::system_error(static_cast<int>(code), std::system_category(), "AssignProcessToJobObject");
    }

    HANDLE process = nullptr;
#else
    static void openPipe(NativeStream& readEnd, NativeStream& writeEnd, bool) {
        int ends[2];
        if (::pipe(ends) != 0) throw std::system_error(errno, std::generic_category(), "pipe");
        readEnd = raised(ends[0]);
        writeEnd = raised(ends[1]);
    }

    static int raised(int descriptor) {
        const int moved = ::fcntl(descriptor, F_DUPFD_CLOEXEC, 16);
        const int code = errno;
        ::close(descriptor);
        if (moved < 0) throw std::system_error(code, std::generic_category(), "fcntl");
        return moved;
    }

    static NativeStream openLog(const std::filesystem::path& path) {
        const int opened = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
        if (opened < 0) throw std::system_error(errno, std::generic_category(), "cannot open " + Display(path));
        return raised(opened);
    }

    void start(std::vector<std::string> arguments, NativeStream childInput, NativeStream childOutput, NativeStream log) {
        arguments.insert(arguments.end(), {"--worker-input", "0", "--worker-output", "3", "--worker-parent", std::to_string(::getpid())});
        auto executable = ExecutablePath().string();
        std::vector<char*> pointers{executable.data()};
        for (auto& argument : arguments) pointers.push_back(argument.data());
        pointers.push_back(nullptr);
        posix_spawn_file_actions_t actions;
        posix_spawnattr_t attributes;
        posix_spawn_file_actions_init(&actions);
        posix_spawnattr_init(&attributes);
        posix_spawn_file_actions_adddup2(&actions, childInput, 0);
        posix_spawn_file_actions_adddup2(&actions, log, 1);
        posix_spawn_file_actions_adddup2(&actions, log, 2);
        posix_spawn_file_actions_adddup2(&actions, childOutput, 3);
        posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETPGROUP);
        posix_spawnattr_setpgroup(&attributes, 0);
        const int code = ::posix_spawn(&process, executable.c_str(), &actions, &attributes, pointers.data(), environ);
        posix_spawnattr_destroy(&attributes);
        posix_spawn_file_actions_destroy(&actions);
        if (code != 0) throw std::system_error(code, std::generic_category(), "posix_spawn");
    }

    pid_t process = -1;
#endif

    NativeStream input = NoStream;
    NativeStream output = NoStream;
    std::thread reader;
    bool ended = false;
    std::string how;
};

std::atomic<bool> stopRequested{false};

#ifdef _WIN32
HANDLE parentEnded = nullptr;

BOOL WINAPI StopOnConsoleEvent(DWORD event) {
    stopRequested.store(true);
    if (event != CTRL_C_EVENT && event != CTRL_BREAK_EVENT) WaitForSingleObject(parentEnded, 4500);
    return TRUE;
}

void WatchForStop() {
    parentEnded = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    SetConsoleCtrlHandler(nullptr, FALSE);
    SetConsoleCtrlHandler(StopOnConsoleEvent, TRUE);
}

void ReportEnded() {
    std::fflush(nullptr);
    SetEvent(parentEnded);
}
#else
extern "C" void StopOnSignal(int) {
    stopRequested.store(true);
}

void WatchForStop() {
    struct sigaction action{};
    action.sa_handler = StopOnSignal;
    sigemptyset(&action.sa_mask);
    for (const int number : {SIGINT, SIGTERM, SIGHUP}) sigaction(number, &action, nullptr);
    std::signal(SIGPIPE, SIG_IGN);
}

void ReportEnded() {
    std::fflush(nullptr);
}
#endif

struct SkippedEntry {
    std::string version;
    std::string device;
    std::string name;
    std::string reason;
};

class SkippedList {
public:
    void Open(const std::filesystem::path& file) {
        path = file;
        entries.clear();
        std::ifstream stream(path);
        for (std::string line; std::getline(stream, line);) {
            const auto fields = Fields(line);
            if (fields.size() >= 4) entries.push_back({fields[0], fields[1], fields[2], fields[3]});
        }
    }

    [[nodiscard]] const SkippedEntry* Find(const std::string& version, const std::string& device, const std::string& name) const {
        const auto found = std::ranges::find_if(entries, [&](const SkippedEntry& entry) { return entry.version == version && entry.device == device && entry.name == name; });
        return found == entries.end() ? nullptr : &*found;
    }

    void Add(SkippedEntry entry) {
        Remove(entry.version, entry.device, entry.name);
        entries.push_back(std::move(entry));
        write();
    }

    void Remove(const std::string& version, const std::string& device, const std::string& name) {
        if (std::erase_if(entries, [&](const SkippedEntry& entry) { return entry.version == version && entry.device == device && entry.name == name; }) != 0) write();
    }

    [[nodiscard]] const std::filesystem::path& Path() const { return path; }

private:
    void write() const {
        std::string text;
        for (const auto& entry : entries) text += Line(entry.version, entry.device, entry.name, OneLine(entry.reason)) + "\n";
        if (!ShaderRecompiler::WriteFileAtomically(path, std::as_bytes(std::span(text)))) std::fprintf(stderr, "cannot write %s\n", Display(path).c_str());
    }

    std::filesystem::path path;
    std::vector<SkippedEntry> entries;
};

enum class State { Waiting, Running, Blocked, Suspect, Present, Compiled, Missing, Failed, Refused, Crashed, Skipped };

const char* StateName(State state) {
    switch (state) {
        case State::Waiting: return "waiting";
        case State::Running: return "running";
        case State::Blocked: return "waiting for the same pipeline";
        case State::Suspect: return "suspect";
        case State::Present: return "already stored";
        case State::Compiled: return "compiled";
        case State::Missing: return "missing";
        case State::Failed: return "failed";
        case State::Refused: return "refused";
        case State::Crashed: return "crashed the driver";
        case State::Skipped: return "skipped";
    }
    return "unknown";
}

struct Item {
    std::string name;
    std::uint64_t words = 0;
    bool graphics = false;
    bool giant = false;
    State state = State::Waiting;
    unsigned pipelines = 0;
    unsigned compiled = 0;
    unsigned present = 0;
    bool deviceAddress = false;
    bool checkedBefore = false;
    std::string identity;
    Clock::time_point started{};
    std::uint64_t rebuildMs = 0;
    std::uint64_t compileMs = 0;
    std::string note;
};

std::uint64_t ProcessShare(const Item& item) {
    return item.words + PipelineWords;
}

struct StoreCounts {
    std::uint64_t compiled = 0;
    std::uint64_t fromDriverCache = 0;
    std::uint64_t fromOldFile = 0;
    std::uint64_t storedBytes = 0;
    std::uint64_t compileMs = 0;
    std::uint64_t severalParts = 0;

    void Add(const StoreCounts& other) {
        compiled += other.compiled;
        fromDriverCache += other.fromDriverCache;
        fromOldFile += other.fromOldFile;
        storedBytes += other.storedBytes;
        compileMs += other.compileMs;
    }
};

struct RunningWorker {
    std::unique_ptr<ChildProcess> process;
    bool isolated = false;
    bool available = false;
    bool ending = false;
    bool finished = false;
    bool lost = false;
    std::string refusal;
    std::set<std::size_t> running;
    std::uint64_t share = 0;
    std::uint64_t pending = 0;
    std::uint64_t memory = 0;
    Clock::time_point lastHeard = Clock::now();
    StoreCounts counts;
};

struct Fatal : std::runtime_error {
    using std::runtime_error::runtime_error;
};

std::string Duration(double seconds) {
    const auto whole = static_cast<std::uint64_t>(std::max(seconds, 0.0));
    char text[48];
    if (whole >= 3600) std::snprintf(text, sizeof(text), "%llu:%02llu:%02llu", static_cast<unsigned long long>(whole / 3600), static_cast<unsigned long long>(whole / 60 % 60), static_cast<unsigned long long>(whole % 60));
    else std::snprintf(text, sizeof(text), "%llu:%02llu", static_cast<unsigned long long>(whole / 60), static_cast<unsigned long long>(whole % 60));
    return text;
}

std::string Remaining(double seconds, bool atMost) {
    const auto minutes = static_cast<std::uint64_t>(seconds / 60.0 + 0.5);
    if (minutes == 0) return "under a minute left";
    const std::string prefix = atMost ? "at most " : "about ";
    if (minutes < 60) return prefix + std::to_string(minutes) + " min left";
    return prefix + std::to_string(minutes / 60) + " h " + std::to_string(minutes % 60) + " min left";
}

double Gibibytes(std::uint64_t bytes) {
    return static_cast<double>(bytes) / 1073741824.0;
}

double Millions(std::uint64_t words) {
    return static_cast<double>(words) / 1e6;
}

std::string Quote(std::string_view text) {
    std::string result = "\"";
    for (const unsigned char character : text) {
        if (character == '\\' || character == '"') result.push_back('\\');
        if (character < 0x20u) {
            char escaped[8];
            std::snprintf(escaped, sizeof(escaped), "\\u%04x", static_cast<unsigned>(character));
            result += escaped;
        } else result.push_back(static_cast<char>(character));
    }
    return result + "\"";
}

struct Tally {
    std::uint64_t total = 0;
    std::uint64_t giants = 0;
    std::uint64_t done = 0;
    std::uint64_t giantsDone = 0;
    std::uint64_t compiled = 0;
    std::uint64_t present = 0;
    std::uint64_t missing = 0;
    std::uint64_t missingGiants = 0;
    std::uint64_t missingPipelines = 0;
    std::uint64_t missingWords = 0;
    std::uint64_t failed = 0;
    std::uint64_t refused = 0;
    std::uint64_t crashed = 0;
    std::uint64_t skipped = 0;
    std::uint64_t pipelines = 0;
    std::uint64_t deviceAddress = 0;
    std::uint64_t waitingWords = 0;
    std::uint64_t builtWords = 0;
    std::uint64_t builtMs = 0;
    std::uint64_t running = 0;
    double runningMs = 0;
    double oldestSeconds = 0;

    [[nodiscard]] std::uint64_t Lacking() const { return failed + crashed + skipped; }
};

class Parent {
public:
    explicit Parent(Options given) : options(std::move(given)), started(Clock::now()) {}

    int Run() {
        prepare();
        int result = Error;
        std::string reason;
        try {
            runChecked(recipes, false);
            if (options.journal && !stopRequested.load()) runChecked(journal, true);
        } catch (const Fatal& error) {
            reason = error.what();
        }
        workers.clear();
        const auto first = count(recipes);
        const auto second = count(journal);
        if (!reason.empty()) std::fprintf(stderr, "error: %s\nThe log of the compile process is %s\n", reason.c_str(), Display(options.log).c_str());
        else if (stopRequested.load()) result = Stopped;
        else result = first.Lacking() + second.Lacking() != 0 ? SomeFailed : AllStored;
        report(first, second, result);
        if (!options.summary.empty()) writeSummary(first, second, result, reason);
        return result;
    }

private:
    void prepare() {
        if (!options.cache.empty()) SetVariable("ANYPS5_SHADER_CACHE_DIR", std::filesystem::absolute(options.cache));
        else if (!IsSet("ANYPS5_SHADER_CACHE_DIR")) throw std::runtime_error("name the game's shader cache: --cache DIR (the shader_cache folder beside its executable) or ANYPS5_SHADER_CACHE_DIR");
        const auto root = ShaderRecompiler::ShaderCacheDirectory();
        if (root.empty()) throw std::runtime_error("the shader cache is turned off (ANYPS5_NO_SHADER_CACHE), so nothing compiled here could be kept");
        if (!std::filesystem::is_directory(root)) throw std::runtime_error("there is no shader cache in " + Display(root));
        if (std::getenv("APS5_PIPELINE_BINARIES") == nullptr) throw std::runtime_error("APS5_PIPELINE_BINARIES is not set, so compiled pipelines are not stored one by one and the game would not find them: set it here and for the game, with the rest of the game's environment");
        const auto threads = std::thread::hardware_concurrency();
        if (options.threads == 0) options.threads = threads > 3 ? threads - 2 : 1;
        const auto physical = AgcDriver::ReadPhysicalMemoryBytes();
        if (options.memoryMib == 0) options.memoryMib = std::max<std::uint64_t>((physical.value_or(std::uint64_t{16} << 30u) / 2) >> 20u, 1024);
        if (options.spirvMib == 0) options.spirvMib = std::max<std::uint64_t>(options.memoryMib / DriverBytesPerSpirvByte, 8);
        if (options.log.empty()) options.log = root / LogFileName;
        options.log = std::filesystem::absolute(options.log);
        std::ofstream(options.log, std::ios::trunc).close();
        skipped.Open(root / "pipeline-binaries" / SkippedFileName);
        for (const char* name : {"ANYPS5_LOG_FILE", "APS5_HANG_DUMP_SECS"}) ClearVariable(name);
        sourceVersion = HexText(ShaderRecompiler::ShaderDiskCache::SourceVersion());

        const auto files = Ahead::ListRecipes(root / RecipeFolderName);
        options.journal = options.journal && std::filesystem::exists(root / sourceVersion / JournalFileName);
        if (files.empty() && !options.journal) throw std::runtime_error("there are no recorded pipelines in " + Display(root) + ": the game records them while it runs");
        for (const auto index : Ahead::ReplayOrder(files, 0)) {
            if (files[index].header.words > options.maxWords || recipes.size() >= options.limit) continue;
            Item item;
            item.name = Display(files[index].path.stem());
            item.words = files[index].header.words;
            item.giant = item.words >= GiantWords;
            recipes.push_back(std::move(item));
        }
        if (recipes.empty() && !options.journal) throw std::runtime_error("none of the " + std::to_string(files.size()) + " recorded shaders is within --limit and --max-words");
        std::printf("Shader cache %s, recompiler source version %s\n", Display(root).c_str(), sourceVersion.c_str());
        const auto tally = count(recipes);
        std::printf("%s %llu of %zu recorded compute shaders (%llu giants of %llu or more SPIR-V words, %.0f million words in all), largest first\n", options.dryRun ? "Checking" : "Compiling", static_cast<unsigned long long>(tally.total), files.size(), static_cast<unsigned long long>(tally.giants), static_cast<unsigned long long>(GiantWords), Millions(tally.waitingWords));
        std::printf("%u at once, waiting above %.0f GiB of memory or %llu MiB of SPIR-V; log %s\n", options.threads, static_cast<double>(options.memoryMib) / 1024.0, static_cast<unsigned long long>(options.spirvMib), Display(options.log).c_str());
        std::fflush(stdout);
    }

    void runChecked(std::vector<Item>& phaseItems, bool journalPhase) {
        runPhase(phaseItems, journalPhase);
        for (unsigned pass = 0; pass < MaximumChecks && compiledInPass != 0 && !options.dryRun && !stopRequested.load(); ++pass) {
            for (auto& item : phaseItems) {
                if (item.graphics || (item.state != State::Present && item.state != State::Compiled)) continue;
                item.checkedBefore = true;
                item.state = State::Waiting;
            }
            std::printf("Loading all of them in new processes, as the game will\n");
            std::fflush(stdout);
            runPhase(phaseItems, journalPhase);
        }
    }

    void runPhase(std::vector<Item>& phaseItems, bool journalPhase) {
        compiledInPass = 0;
        items = &phaseItems;
        index.clear();
        for (std::size_t at = 0; at < items->size(); ++at) index.emplace((*items)[at].name, at);
        holders.clear();
        storedIdentities.clear();
        inJournal = journalPhase;
        listed = !journalPhase || !phaseItems.empty();
        phaseStarted = Clock::now();
        if (listed && items->empty()) return;
        auto nextProgress = Clock::now() + ProgressInterval;
        for (;;) {
            if (stopRequested.load()) {
                stop();
                return;
            }
            dispatch();
            if (workers.empty()) return;
            for (const auto& event : events.Take(PollInterval)) handle(event);
            for (auto& [id, worker] : workers) {
                if (Clock::now() - worker.lastHeard <= MaximumSilence) continue;
                std::printf("A compile process has not answered for minutes; ending it\n");
                worker.process->Kill();
                worker.lastHeard = Clock::now();
            }
            peakMemory = std::max(peakMemory, memoryInUse());
            if (Clock::now() < nextProgress) continue;
            nextProgress = Clock::now() + ProgressInterval;
            progress(memoryInUse());
        }
    }

    void stop() {
        for (auto& [id, worker] : workers) worker.process->Kill();
        for (auto& [id, worker] : workers) retire(worker);
        workers.clear();
        for (auto& item : *items) {
            if (item.state != State::Running && item.state != State::Blocked && item.state != State::Suspect && item.state != State::Waiting) continue;
            item.state = !item.checkedBefore ? State::Waiting : item.compiled != 0 ? State::Compiled : State::Present;
        }
    }

    [[nodiscard]] std::uint64_t memoryInUse() const {
        return std::accumulate(workers.begin(), workers.end(), std::uint64_t{0}, [](std::uint64_t sum, const auto& entry) { return sum + entry.second.memory; });
    }

    [[nodiscard]] bool fits(const RunningWorker& worker, const Item& item) const {
        return options.dryRun || worker.share + worker.pending == 0 || worker.share + worker.pending + ProcessShare(item) <= processWords;
    }

    [[nodiscard]] bool full(const RunningWorker& worker, const Item& item) const {
        return worker.share != 0 && worker.share + ProcessShare(item) > processWords;
    }

    void give(RunningWorker& worker, std::size_t at) {
        auto& item = (*items)[at];
        item.state = State::Running;
        item.started = Clock::now();
        worker.running.insert(at);
        worker.pending += ProcessShare(item);
        worker.process->Send(Line("do", item.name) + "\n");
    }

    void endWork(RunningWorker& worker) {
        if (!worker.available || worker.ending) return;
        worker.ending = true;
        worker.process->Send("end\n");
    }

    void dispatch() {
        std::deque<std::size_t> waiting;
        std::deque<std::size_t> suspects;
        std::size_t inWork = 0;
        std::uint64_t wordsInWork = 0;
        bool blocked = false;
        for (std::size_t at = 0; at < items->size(); ++at) {
            const auto& item = (*items)[at];
            if (item.state == State::Waiting) waiting.push_back(at);
            else if (item.state == State::Suspect) suspects.push_back(at);
            else if (item.state == State::Blocked) blocked = true;
            else if (item.state == State::Running) {
                ++inWork;
                wordsInWork += item.words;
            }
        }
        const bool overMemory = memoryInUse() > options.memoryMib << 20u;
        const auto mayStart = [&](const Item& item) {
            if (inWork >= options.threads) return false;
            return inWork == 0 || (!overMemory && (wordsInWork + item.words) * sizeof(std::uint32_t) <= options.spirvMib << 20u);
        };
        const auto assign = [&](RunningWorker& worker, std::size_t at) {
            give(worker, at);
            ++inWork;
            wordsInWork += (*items)[at].words;
        };
        std::size_t isolated = 0;
        for (auto& [id, worker] : workers) {
            if (!worker.isolated || worker.ending) continue;
            ++isolated;
            if (!worker.available || !worker.running.empty()) continue;
            if (suspects.empty() || full(worker, (*items)[suspects.front()])) endWork(worker);
            else if (mayStart((*items)[suspects.front()])) {
                assign(worker, suspects.front());
                suspects.pop_front();
            }
        }
        if (!suspects.empty() && isolated < std::min<std::size_t>({MaximumIsolated, options.threads, isolated + suspects.size()}) && mayStart((*items)[suspects.front()]) && startingWorkers(true) == 0) startWorker(true);
        for (auto& [id, worker] : workers) {
            if (worker.isolated || !worker.available || worker.ending) continue;
            while (!waiting.empty() && mayStart((*items)[waiting.front()]) && fits(worker, (*items)[waiting.front()])) {
                assign(worker, waiting.front());
                waiting.pop_front();
            }
            if (!waiting.empty() && full(worker, (*items)[waiting.front()])) endWork(worker);
        }
        if (listed && waiting.empty() && suspects.empty() && !blocked && inWork == 0) {
            for (auto& [id, worker] : workers) endWork(worker);
        }
        const auto starting = startingWorkers(false);
        if (!listed) {
            if (workers.empty()) startWorker(false);
            return;
        }
        std::uint64_t wantedWords = 0;
        for (std::size_t at = 0; at < waiting.size() && inWork + at < options.threads; ++at) wantedWords += ProcessShare((*items)[waiting[at]]);
        if (waiting.empty() || !mayStart((*items)[waiting.front()])) return;
        for (auto expected = starting; expected == 0 || (expected < MaximumStarting && expected * processWords < wantedWords); ++expected) startWorker(false);
    }

    [[nodiscard]] std::size_t startingWorkers(bool isolated) const {
        return static_cast<std::size_t>(std::ranges::count_if(workers, [&](const auto& entry) { return entry.second.isolated == isolated && !entry.second.available; }));
    }

    void startWorker(bool isolated) {
        if (workers.size() >= maximumWorkers) return;
        std::vector<std::string> arguments{"--worker", "--threads", std::to_string(isolated ? 1u : options.threads)};
        if (inJournal) arguments.push_back("--worker-journal");
        if (options.dryRun) arguments.push_back("--dry-run");
        if (options.headless) arguments.push_back("--headless");
        if (options.lowPriority) arguments.push_back("--low-priority");
        if (!options.crashRecipes.empty()) arguments.insert(arguments.end(), {"--crash-recipe", options.crashRecipes});
        RunningWorker worker;
        worker.isolated = isolated;
        const auto id = nextWorker++;
        worker.process = std::make_unique<ChildProcess>(std::move(arguments), options.log, events, id);
        workers.emplace(id, std::move(worker));
    }

    void becomeReady(RunningWorker& worker, const std::vector<std::string>& fields) {
        if (Text(fields, 2) != sourceVersion) throw Fatal("the compile process has another recompiler source version");
        if (deviceId.empty()) {
            deviceId = Text(fields, 1);
            storeFolder = Text(fields, 3);
            deviceName = Text(fields, 4);
            driverInfo = Text(fields, 5);
            std::printf("Pipeline store %s (%s, %s)\n", storeFolder.c_str(), deviceName.c_str(), driverInfo.c_str());
            if (!Text(fields, 6).empty()) std::printf("The device has no window (%s); the game's device has one. Compare the store folder with the one the game's log names: another folder means the game will not find these pipelines\n", Text(fields, 6).c_str());
            std::fflush(stdout);
        } else if (deviceId != Text(fields, 1)) throw Fatal("the pipeline store changed from " + deviceId + " to " + Text(fields, 1) + " between two compile processes");
        if (inJournal) return;
        skipRemembered();
        worker.available = true;
    }

    void skipRemembered() {
        for (auto& item : *items) {
            if (item.state != State::Waiting) continue;
            const auto* remembered = skipped.Find(sourceVersion, deviceId, item.name);
            if (remembered == nullptr) continue;
            if (options.retryFailed) {
                skipped.Remove(sourceVersion, deviceId, item.name);
                continue;
            }
            item.state = State::Skipped;
            item.note = remembered->reason;
        }
    }

    void list(const std::vector<std::string>& fields) {
        if (listed) return;
        Item item;
        item.name = Text(fields, 1);
        item.words = Whole(fields, 2);
        item.graphics = Whole(fields, 3) != 0;
        item.giant = item.words >= GiantWords;
        if (item.words > options.maxWords || (item.graphics && options.dryRun)) return;
        items->push_back(std::move(item));
    }

    void listingEnds(RunningWorker& worker) {
        worker.available = true;
        if (listed) return;
        listed = true;
        std::ranges::stable_sort(*items, [](const Item& left, const Item& right) { return left.words > right.words; });
        if (options.limit != std::numeric_limits<std::uint64_t>::max()) items->resize(std::min<std::size_t>(items->size(), static_cast<std::size_t>(options.limit - std::min<std::uint64_t>(options.limit, recipes.size()))));
        for (std::size_t at = 0; at < items->size(); ++at) index.emplace((*items)[at].name, at);
        skipRemembered();
        const auto tally = count(*items);
        if (tally.total != 0) std::printf("%s %llu pipelines of the journal of earlier runs\n", options.dryRun ? "Checking" : "Loading or compiling", static_cast<unsigned long long>(tally.total));
        std::fflush(stdout);
    }

    void handle(const Event& event) {
        const auto found = workers.find(event.worker);
        if (found == workers.end()) return;
        auto& worker = found->second;
        worker.lastHeard = Clock::now();
        if (event.closed) {
            close(found->first);
            return;
        }
        const auto fields = Fields(event.line);
        const auto& kind = fields[0];
        if (kind == "ready") becomeReady(worker, fields);
        else if (kind == "refuse") worker.refusal = Text(fields, 1);
        else if (kind == "item") list(fields);
        else if (kind == "items") listingEnds(worker);
        else if (kind == "memory") worker.memory = Whole(fields, 1);
        else if (kind == "counts") noteCounts(worker, {Whole(fields, 1), Whole(fields, 2), Whole(fields, 3), Whole(fields, 4), Whole(fields, 5), Whole(fields, 6)});
        else if (kind == "lost") worker.lost = true;
        else if (kind == "finished") worker.finished = true;
        else if (kind == "claim" || kind == "done") {
            const auto known = index.find(Text(fields, 1));
            if (known == index.end()) return;
            if (kind == "claim") answer(worker, known->second, Text(fields, 2));
            else finish(worker, known->second, fields);
        }
    }

    void noteCounts(RunningWorker& worker, const StoreCounts& counts) {
        const bool incomplete = counts.severalParts != 0 && counts.severalParts != counts.compiled;
        if (incomplete && worker.counts.severalParts == 0) {
            processWords = std::max(std::min(processWords, (worker.share + worker.pending) / 4 * 3), MinimumProcessWords);
            endWork(worker);
        }
        worker.counts = counts;
    }

    void answer(RunningWorker& worker, std::size_t at, const std::string& identity) {
        auto& item = (*items)[at];
        item.identity = identity;
        bool yes = true;
        if (!identity.empty()) yes = !storedIdentities.contains(identity) && !crashedIdentities.contains(identity) && holders.try_emplace(identity, at).first->second == at;
        worker.process->Send(Line(yes ? "yes" : "no", item.name) + "\n");
    }

    void release(const Item& item, std::size_t at) {
        const auto held = holders.find(item.identity);
        if (held == holders.end() || held->second != at) return;
        holders.erase(held);
        for (auto& other : *items) {
            if (other.state == State::Blocked && other.identity == item.identity) other.state = State::Waiting;
        }
    }

    void finish(RunningWorker& worker, std::size_t at, const std::vector<std::string>& fields) {
        auto& item = (*items)[at];
        worker.running.erase(at);
        const auto& outcome = Text(fields, 2);
        worker.pending -= std::min(worker.pending, ProcessShare(item));
        if (const auto words = Whole(fields, 3); words != 0) item.words = words;
        worker.share += Whole(fields, 6) * ProcessShare(item);
        item.pipelines = static_cast<unsigned>(Whole(fields, 4));
        item.present = static_cast<unsigned>(Whole(fields, 5));
        item.compiled += static_cast<unsigned>(Whole(fields, 6));
        item.deviceAddress = Whole(fields, 7) != 0;
        if (!item.checkedBefore) item.rebuildMs = Whole(fields, 8);
        item.compileMs += Whole(fields, 9);
        if (!Text(fields, 10).empty()) item.identity = Text(fields, 10);
        item.note = Text(fields, 11);
        fruitlessDeaths = 0;
        unkept = outcome == "unkept" ? unkept + 1 : outcome == "stored" ? 0 : unkept;
        const auto loaded = item.compiled != 0 ? State::Compiled : State::Present;
        if (outcome == "present") item.state = loaded;
        else if (outcome == "missing") item.state = State::Missing;
        else if (outcome == "stored") {
            item.state = State::Compiled;
            ++compiledInPass;
            if (!item.identity.empty()) storedIdentities.insert(item.identity);
        } else if (outcome == "refused") item.state = State::Refused;
        else if (outcome == "avoided") {
            if (storedIdentities.contains(item.identity)) item.state = loaded;
            else if (crashedIdentities.contains(item.identity)) {
                item.note = "its pipeline is one that crashed the compile process twice";
                remember(item);
            } else item.state = holders.contains(item.identity) ? State::Blocked : State::Waiting;
        } else if (outcome == "memory" && !worker.isolated) {
            item.state = State::Suspect;
            std::printf("%s ran out of memory beside the others (%s); it is tried again alone\n", item.name.c_str(), item.note.c_str());
        } else {
            item.state = State::Failed;
            if (outcome == "unkept") item.note = "it was compiled, but the store did not keep it";
            std::printf("%s (%llu words) failed: %s\n", item.name.c_str(), static_cast<unsigned long long>(item.words), item.note.c_str());
        }
        if (item.state != State::Suspect) release(item, at);
        std::fflush(stdout);
        if (unkept >= MaximumUnkept) throw Fatal("the store keeps none of the compiled pipelines (is the disk of " + storeFolder + " full?)");
    }

    void retire(RunningWorker& worker) {
        finishedCounts.Add(std::exchange(worker.counts, {}));
    }

    void close(unsigned id) {
        auto worker = std::move(workers.at(id));
        workers.erase(id);
        const auto how = worker.process->Wait();
        retire(worker);
        if (worker.finished) {
            listed = true;
            if (!worker.running.empty()) throw Fatal("a compile process ended with work unfinished");
            return;
        }
        if (!worker.refusal.empty() && (deviceId.empty() || workers.empty() || worker.available)) throw Fatal(worker.refusal + offReason());
        if (!worker.available) {
            if (!workers.empty()) {
                maximumWorkers = workers.size();
                std::printf("No further compile process starts (%s); going on with %zu\n", worker.refusal.empty() ? how.c_str() : worker.refusal.c_str(), maximumWorkers);
            } else if (++fruitlessDeaths >= MaximumFruitlessDeaths) throw Fatal("the compile process does not start (" + how + ")");
            return;
        }
        if (worker.ending && worker.running.empty()) return;
        ++crashes;
        if (worker.lost || worker.running.empty()) {
            for (const auto at : worker.running) {
                (*items)[at].state = worker.isolated ? State::Suspect : State::Waiting;
                release((*items)[at], at);
            }
            std::printf("The compile process ended (%s); starting another one\n", worker.lost ? "the device was lost" : how.c_str());
            std::fflush(stdout);
            if (++fruitlessDeaths >= MaximumFruitlessDeaths) throw Fatal(worker.lost ? "the device is lost again and again" : "the compile process ends again and again (" + how + ")");
            return;
        }
        if (!worker.isolated) {
            std::printf("A compile process crashed (%s) with %zu shaders in work; each is tried again in a process of its own\n", how.c_str(), worker.running.size());
            for (const auto at : worker.running) (*items)[at].state = State::Suspect;
        } else {
            for (const auto at : worker.running) {
                auto& item = (*items)[at];
                item.note = "the compile process crashed twice (" + how + ")";
                std::printf("%s (%llu words) crashed the compile process again (%s); it is skipped, in later runs too, until the recompiler or the driver changes or --retry-failed is given\n", item.name.c_str(), static_cast<unsigned long long>(item.words), how.c_str());
                remember(item);
                release(item, at);
            }
        }
        std::fflush(stdout);
    }

    void remember(Item& item) {
        item.state = State::Crashed;
        if (!item.identity.empty()) crashedIdentities.insert(item.identity);
        skipped.Add({sourceVersion, deviceId, item.name, item.note});
    }

    [[nodiscard]] std::string offReason() const {
        std::ifstream stream(options.log);
        std::string reason;
        for (std::string line; std::getline(stream, line);) {
            if (line.starts_with("[pipeline-binaries] off")) reason = ": " + OneLine(line);
        }
        return reason;
    }

    [[nodiscard]] static Tally count(const std::vector<Item>& counted) {
        Tally tally;
        std::set<std::string_view> identities;
        const auto now = Clock::now();
        for (const auto& item : counted) {
            ++tally.total;
            tally.giants += item.giant ? 1 : 0;
            tally.pipelines += item.compiled;
            tally.deviceAddress += item.deviceAddress ? 1 : 0;
            bool done = true;
            switch (item.state) {
                case State::Waiting:
                case State::Blocked:
                case State::Suspect:
                    done = false;
                    tally.waitingWords += item.words;
                    break;
                case State::Running: {
                    done = false;
                    tally.waitingWords += item.words;
                    if (item.started == Clock::time_point{}) break;
                    const auto age = std::chrono::duration<double>(now - item.started).count();
                    ++tally.running;
                    tally.runningMs += age * 1000.0;
                    tally.oldestSeconds = std::max(tally.oldestSeconds, age);
                    break;
                }
                case State::Present: ++tally.present; break;
                case State::Compiled:
                    ++tally.compiled;
                    tally.builtWords += item.words;
                    tally.builtMs += item.rebuildMs + item.compileMs;
                    break;
                case State::Missing:
                    ++tally.missing;
                    if (!item.identity.empty() && !identities.insert(item.identity).second) break;
                    tally.missingGiants += item.giant ? 1 : 0;
                    tally.missingPipelines += item.pipelines - item.present;
                    tally.missingWords += item.words * (item.pipelines - item.present);
                    break;
                case State::Failed: ++tally.failed; break;
                case State::Refused: ++tally.refused; break;
                case State::Crashed: ++tally.crashed; break;
                case State::Skipped: ++tally.skipped; break;
            }
            if (!done) continue;
            ++tally.done;
            tally.giantsDone += item.giant ? 1 : 0;
        }
        return tally;
    }

    [[nodiscard]] std::string estimate(const Tally& tally) const {
        if (options.dryRun) {
            const auto elapsed = std::chrono::duration<double>(Clock::now() - phaseStarted).count();
            if (tally.done < options.threads) return "estimating what is left";
            return Remaining(elapsed * static_cast<double>(tally.total - tally.done) / static_cast<double>(tally.done), false);
        }
        if (tally.builtWords == 0) return "estimating what is left";
        const auto perWord = static_cast<double>(tally.builtMs) / static_cast<double>(tally.builtWords);
        const auto work = std::max(perWord * static_cast<double>(tally.waitingWords) - tally.runningMs, 0.0);
        double longest = 0;
        for (const auto& item : *items) {
            if (item.state != State::Waiting && item.state != State::Blocked && item.state != State::Suspect && item.state != State::Running) continue;
            const auto age = item.started == Clock::time_point{} ? 0.0 : std::chrono::duration<double, std::milli>(Clock::now() - item.started).count();
            longest = std::max(longest, perWord * static_cast<double>(item.words) - age);
        }
        return Remaining(std::max(work / options.threads, longest) / 1000.0, tally.present != 0);
    }

    void progress(std::uint64_t memory) {
        const auto tally = count(*items);
        const auto elapsed = std::chrono::duration<double>(Clock::now() - started).count();
        if (!listed || std::ranges::none_of(workers, [](const auto& entry) { return entry.second.available; })) {
            std::printf("[%s] starting the device\n", Duration(elapsed).c_str());
            std::fflush(stdout);
            return;
        }
        if (tally.total == 0) return;
        std::string outcome;
        if (options.dryRun) outcome = std::to_string(tally.present) + " stored, " + std::to_string(tally.missing) + " to compile";
        else outcome = std::to_string(tally.compiled) + " compiled, " + std::to_string(tally.present) + " already stored";
        if (tally.refused != 0) outcome += ", " + std::to_string(tally.refused) + " not usable";
        std::printf("[%s] %llu of %llu %s (%llu of %llu giants): %s, %llu failed; %llu in work, the oldest for %s; %.1f GiB; %s\n", Duration(elapsed).c_str(), static_cast<unsigned long long>(tally.done), static_cast<unsigned long long>(tally.total), inJournal ? "journal pipelines" : "recipes", static_cast<unsigned long long>(tally.giantsDone), static_cast<unsigned long long>(tally.giants), outcome.c_str(),
                    static_cast<unsigned long long>(tally.Lacking()), static_cast<unsigned long long>(tally.running), Duration(tally.oldestSeconds).c_str(), Gibibytes(memory), estimate(tally).c_str());
        std::fflush(stdout);
    }

    void reportPart(const char* what, const Tally& tally) const {
        if (tally.total == 0) return;
        std::printf("%s: %llu of %llu done (%llu of %llu giants)", what, static_cast<unsigned long long>(tally.done), static_cast<unsigned long long>(tally.total), static_cast<unsigned long long>(tally.giantsDone), static_cast<unsigned long long>(tally.giants));
        if (options.dryRun) std::printf(", %llu stored, %llu to compile (%llu giants; %llu different pipelines of %.1f million words)", static_cast<unsigned long long>(tally.present), static_cast<unsigned long long>(tally.missing), static_cast<unsigned long long>(tally.missingGiants), static_cast<unsigned long long>(tally.missingPipelines), Millions(tally.missingWords));
        else std::printf(", %llu compiled (%llu pipelines), %llu already stored", static_cast<unsigned long long>(tally.compiled), static_cast<unsigned long long>(tally.pipelines), static_cast<unsigned long long>(tally.present));
        std::printf(", %llu failed, %llu crashed the driver, %llu skipped as crashing earlier", static_cast<unsigned long long>(tally.failed), static_cast<unsigned long long>(tally.crashed), static_cast<unsigned long long>(tally.skipped));
        if (tally.refused != 0) std::printf(", %llu not usable on this device", static_cast<unsigned long long>(tally.refused));
        std::printf("\n");
    }

    void report(const Tally& first, const Tally& second, int result) const {
        const auto elapsed = std::chrono::duration<double>(Clock::now() - started).count();
        std::printf("\n%s after %s\n", result == AllStored ? (options.dryRun ? "Checked" : "Everything is stored") : result == SomeFailed ? "Finished, but some pipelines are not stored" : result == Stopped ? "Stopped; what was compiled is stored, the next start continues from here" : "Ended by an error", Duration(elapsed).c_str());
        reportPart("Recipes", first);
        reportPart("Journal", second);
        if (!options.dryRun) std::printf("Pipelines: %llu compiled in %s of compiler time, %llu taken from the driver's own cache, %llu from the old cache file, %.0f MiB stored; at most %.1f GiB of memory\n", static_cast<unsigned long long>(finishedCounts.compiled), Duration(static_cast<double>(finishedCounts.compileMs) / 1000.0).c_str(), static_cast<unsigned long long>(finishedCounts.fromDriverCache), static_cast<unsigned long long>(finishedCounts.fromOldFile), static_cast<double>(finishedCounts.storedBytes) / 1048576.0, Gibibytes(peakMemory));
        if (first.deviceAddress + second.deviceAddress != 0) std::printf("%llu shaders contain an address of the device's memory; the game finds their pipelines only if its device gets the same address\n", static_cast<unsigned long long>(first.deviceAddress + second.deviceAddress));
        if (first.skipped + second.skipped + first.crashed + second.crashed != 0) std::printf("The shaders to skip are listed in %s; --retry-failed tries them again\n", Display(skipped.Path()).c_str());
        std::fflush(stdout);
    }

    static void writePart(std::ostream& json, const char* name, const Tally& tally) {
        json << Quote(name) << ":{\"total\":" << tally.total << ",\"done\":" << tally.done << ",\"giants\":" << tally.giants << ",\"giants_done\":" << tally.giantsDone << ",\"compiled\":" << tally.compiled << ",\"pipelines_compiled\":" << tally.pipelines << ",\"already_stored\":" << tally.present
             << ",\"to_compile\":" << tally.missing << ",\"giants_to_compile\":" << tally.missingGiants << ",\"pipelines_to_compile\":" << tally.missingPipelines << ",\"words_to_compile\":" << tally.missingWords << ",\"failed\":" << tally.failed << ",\"crashed\":" << tally.crashed << ",\"skipped\":" << tally.skipped << ",\"refused\":" << tally.refused << ",\"device_address\":" << tally.deviceAddress << "}";
    }

    void writeSummary(const Tally& first, const Tally& second, int result, const std::string& reason) const {
        std::ostringstream json;
        json << "{\"exit_code\":" << result << ",\"error\":" << Quote(reason) << ",\"dry_run\":" << (options.dryRun ? "true" : "false") << ",\"seconds\":" << std::chrono::duration<double>(Clock::now() - started).count() << ",\"source_version\":" << Quote(sourceVersion) << ",\"store\":" << Quote(storeFolder) << ",\"device\":" << Quote(deviceName) << ",\"driver\":" << Quote(driverInfo)
             << ",\"threads\":" << options.threads << ",\"peak_memory_bytes\":" << peakMemory << ",\"worker_crashes\":" << crashes << ",\"pipelines\":{\"compiled\":" << finishedCounts.compiled << ",\"compile_ms\":" << finishedCounts.compileMs << ",\"from_driver_cache\":" << finishedCounts.fromDriverCache << ",\"from_old_file\":" << finishedCounts.fromOldFile << ",\"stored_bytes\":" << finishedCounts.storedBytes << "},";
        writePart(json, "recipes", first);
        json << ",";
        writePart(json, "journal", second);
        json << ",\"items\":[";
        bool any = false;
        for (const auto* part : {&recipes, &journal}) {
            for (const auto& item : *part) {
                if (item.state == State::Waiting) continue;
                json << (std::exchange(any, true) ? "," : "") << "\n{\"name\":" << Quote(item.name) << ",\"words\":" << item.words << ",\"state\":" << Quote(StateName(item.state)) << ",\"pipelines\":" << item.pipelines << ",\"compiled\":" << item.compiled << ",\"rebuild_ms\":" << item.rebuildMs << ",\"compile_ms\":" << item.compileMs;
                if (!item.note.empty()) json << ",\"note\":" << Quote(item.note);
                json << "}";
            }
        }
        json << "]}\n";
        const auto text = json.str();
        if (!ShaderRecompiler::WriteFileAtomically(std::filesystem::absolute(options.summary), std::as_bytes(std::span(text)))) std::fprintf(stderr, "cannot write %s\n", Display(options.summary).c_str());
    }

    Options options;
    Clock::time_point started;
    Clock::time_point phaseStarted{};
    std::vector<Item> recipes;
    std::vector<Item> journal;
    std::vector<Item>* items = &recipes;
    std::unordered_map<std::string, std::size_t> index;
    bool inJournal = false;
    bool listed = false;
    EventQueue events;
    std::map<unsigned, RunningWorker> workers;
    unsigned nextWorker = 1;
    std::size_t maximumWorkers = std::numeric_limits<std::size_t>::max();
    std::uint64_t processWords = ProcessWords;
    std::unordered_map<std::string, std::size_t> holders;
    std::set<std::string> storedIdentities;
    unsigned fruitlessDeaths = 0;
    unsigned unkept = 0;
    unsigned crashes = 0;
    unsigned compiledInPass = 0;
    std::uint64_t peakMemory = 0;
    StoreCounts finishedCounts;
    SkippedList skipped;
    std::set<std::string> crashedIdentities;
    std::string sourceVersion;
    std::string deviceId;
    std::string storeFolder;
    std::string deviceName;
    std::string driverInfo;
};

constexpr const char* Help =
    "agc_precompile --cache DIR [options]\n"
    "Compiles the GPU pipelines a game recorded in earlier runs and stores them, so the game loads them\n"
    "instead of compiling them while it runs. Start it with the game closed and with the game's environment\n"
    "(the same APS5_* and ANYPS5_* variables, among them APS5_PIPELINE_BINARIES; leave out ANYPS5_LOG_FILE).\n"
    "It can be stopped at any time with Ctrl+C: what is compiled is stored and the next start continues.\n"
    "  --cache DIR       the game's shader_cache folder (or ANYPS5_SHADER_CACHE_DIR)\n"
    "  --dry-run         only count what is stored and what is left to compile\n"
    "  --threads N       compiles at once (default: the hardware threads minus two)\n"
    "  --memory-gb N     start no further compile above this much memory (default: half of the physical memory)\n"
    "  --spirv-mib N     SPIR-V compiled at once (default: the memory limit divided by 256)\n"
    "  --low-priority    run below normal priority, to use the computer meanwhile\n"
    "  --retry-failed    also try the shaders that crashed the driver in an earlier run\n"
    "  --no-journal      only the recorded recipes, not the pipeline journal\n"
    "  --limit N         only the N largest recipes\n"
    "  --max-words N     only shaders of at most N SPIR-V words\n"
    "  --headless        use a device without a hidden window\n"
    "  --log FILE        output of the compile processes (default: precompile.log in the cache folder)\n"
    "  --summary FILE    write the result as JSON\n"
    "Exit code: 0 everything is stored (or checked), 1 an error, 2 some pipelines failed, 3 stopped early.\n";

}

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::fputs(Help, stdout);
        return AllStored;
    }
    int result = Error;
    bool watching = false;
    try {
        const auto options = Parse(argc, argv);
        if (options.worker) return RunWorker(options);
#ifdef _WIN32
        SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
#endif
        WatchForStop();
        watching = true;
        result = Parent(options).Run();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        result = Error;
    }
    if (watching) ReportEnded();
    return result;
}
