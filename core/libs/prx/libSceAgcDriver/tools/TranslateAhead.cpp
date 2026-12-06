#define SDL_MAIN_HANDLED
#include "prx/libSceAgcDriver/Execution/include/Driver/Shaders/ShaderRegistry.hpp"
#include "prx/libSceAgcDriver/Execution/include/PerformanceOverlay.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgc/Shader/include/ShaderUtils.hpp"
#include "HiddenWindow.hpp"
#include "RdnaDecoder/DiagnosticSink.hpp"
#include "SceShaders.hpp"
#include "ShaderCacheDirectory.hpp"
#include "ShaderDiskCache.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

constexpr std::string_view ShaderType = "ps5-shader";
constexpr std::uint32_t HeaderMagic = 0x34333231u;
constexpr std::uint32_t HeaderVersion = 0x18u;
constexpr std::uint64_t AddressBase = 0x100ull;
constexpr unsigned AddressShift = 28;
constexpr std::uint64_t HeaderAddressOffset = 1ull << 27u;
constexpr std::uint64_t MaximumBlobBytes = 1ull << 27u;
constexpr std::array<std::size_t, 6> PointerFields{offsetof(Shader, user_data), offsetof(Shader, cx_registers), offsetof(Shader, sh_registers), offsetof(Shader, specials), offsetof(Shader, input_semantics), offsetof(Shader, output_semantics)};
constexpr std::array<std::size_t, 5> UserDataPointerFields{offsetof(ShaderUserData, direct_resource_offset), offsetof(ShaderUserData, sharp_resource_offset), offsetof(ShaderUserData, sharp_resource_offset) + 8, offsetof(ShaderUserData, sharp_resource_offset) + 16, offsetof(ShaderUserData, sharp_resource_offset) + 24};
constexpr std::chrono::seconds ProgressInterval{5};

struct Options {
    std::filesystem::path input;
    std::filesystem::path cache;
    std::filesystem::path report;
    unsigned threads = 0;
    std::uint64_t memoryBytes = 0;
    std::uint64_t limit = std::numeric_limits<std::uint64_t>::max();
    bool dryRun = false;
    bool headless = false;
};

struct Entry {
    std::string hash;
    std::uint64_t size = 0;
    std::uint64_t occurrences = 0;
    std::uint8_t type = 0;
};

struct Outcome {
    std::string stage;
    std::string result;
    std::string reason;
    std::uint64_t entries = 0;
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
    return std::string(reinterpret_cast<const char*>(text.data()), text.size());
}

void SetVariable(const char* name, const std::filesystem::path& value) {
#ifdef _WIN32
    const std::wstring wide(name, name + std::strlen(name));
    if (_wputenv_s(wide.c_str(), value.c_str()) != 0) throw std::runtime_error(std::string("cannot set ") + name);
#else
    if (setenv(name, value.c_str(), 1) != 0) throw std::runtime_error(std::string("cannot set ") + name);
#endif
}

std::uint64_t Number(std::string_view option, std::string_view text, std::uint64_t minimum) {
    std::uint64_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || value < minimum) throw std::runtime_error("invalid value for " + std::string(option) + ": " + std::string(text));
    return value;
}

constexpr const char* Usage = R"(agc_translate_ahead: translate the shaders an extractor found in a title's files into the shader cache, without running the title

usage: agc_translate_ahead --input DIR [--cache-dir DIR] [options]

  --input DIR       the extractor's output: manifest.tsv and blobs/<sha256>.bin
  --cache-dir DIR   the title's shader cache folder (or set ANYPS5_SHADER_CACHE_DIR)
  --threads N       translations at once (default: hardware threads)
  --memory-gb N     start no translation while the process uses more private memory
  --limit N         translate at most N shaders
  --report FILE     write one TSV line per shader: sha256, type, stage, outcome, entries, reason
  --dry-run         read and check the blobs, start no device and translate nothing
  --headless        create the device without a window

Run it with the title's environment: the cache keys include the recompiler switches.
)";

Options Parse(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string argument(argv[index]);
        const auto value = [&]() -> std::string {
            if (++index == argc || *argv[index] == '\0') throw std::runtime_error("missing value: " + argument);
            return argv[index];
        };
        if (argument == "--help") {
            std::fputs(Usage, stdout);
            std::exit(0);
        }
        if (argument == "--input") options.input = ArgumentPath(value());
        else if (argument == "--cache-dir") options.cache = ArgumentPath(value());
        else if (argument == "--report") options.report = ArgumentPath(value());
        else if (argument == "--threads") options.threads = static_cast<unsigned>(std::min<std::uint64_t>(Number(argument, value(), 1), 1024));
        else if (argument == "--memory-gb") options.memoryBytes = std::min<std::uint64_t>(Number(argument, value(), 1), 1u << 20u) << 30u;
        else if (argument == "--limit") options.limit = Number(argument, value(), 0);
        else if (argument == "--dry-run") options.dryRun = true;
        else if (argument == "--headless") options.headless = true;
        else throw std::runtime_error("unknown argument: " + argument + " (--help lists them)");
    }
    if (options.input.empty()) throw std::runtime_error("name the extractor's output: --input DIR");
    if (options.threads == 0) options.threads = std::max(1u, std::thread::hardware_concurrency());
    return options;
}

std::string Unescape(std::string_view text) {
    std::string out;
    for (std::size_t index = 0; index < text.size(); ++index) {
        if (text[index] != '\\' || index + 1 == text.size()) {
            out.push_back(text[index]);
            continue;
        }
        switch (text[++index]) {
        case 't': out.push_back('\t'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case '\\': out.push_back('\\'); break;
        default: throw std::runtime_error("manifest: unknown escape \\" + std::string(1, text[index]));
        }
    }
    return out;
}

std::vector<std::string_view> Columns(std::string_view line) {
    std::vector<std::string_view> columns;
    for (;;) {
        const auto tab = line.find('\t');
        columns.push_back(line.substr(0, tab));
        if (tab == std::string_view::npos) return columns;
        line.remove_prefix(tab + 1);
    }
}

std::map<std::string, std::string> FieldsOf(std::string_view text) {
    std::map<std::string, std::string> fields;
    while (!text.empty()) {
        const auto end = text.find(';');
        const auto pair = text.substr(0, end);
        const auto equals = pair.find('=');
        if (equals == std::string_view::npos) throw std::runtime_error("manifest: a field has no '=': " + std::string(pair));
        fields[Unescape(pair.substr(0, equals))] = Unescape(pair.substr(equals + 1));
        if (end == std::string_view::npos) break;
        text.remove_prefix(end + 1);
    }
    return fields;
}

std::vector<Entry> ReadManifest(const std::filesystem::path& path, std::uint64_t& rows, std::uint64_t& otherTypes) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + Display(path));
    std::string line;
    if (!std::getline(in, line)) throw std::runtime_error(Display(path) + " is empty");
    if (!line.empty() && line.back() == '\r') line.pop_back();
    std::unordered_map<std::string, std::size_t> column;
    const auto names = Columns(line);
    for (std::size_t index = 0; index < names.size(); ++index) column.emplace(std::string(names[index]), index);
    for (const char* name : {"sha256", "type", "size", "first", "fields"}) {
        if (!column.contains(name)) throw std::runtime_error(Display(path) + " has no " + name + " column");
    }
    std::vector<Entry> entries;
    std::unordered_map<std::string, std::size_t> indices;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const auto fields = Columns(line);
        if (fields.size() < names.size()) throw std::runtime_error(Display(path) + ": a row has " + std::to_string(fields.size()) + " columns, the header " + std::to_string(names.size()));
        ++rows;
        if (Unescape(fields[column["type"]]) != ShaderType) {
            ++otherTypes;
            continue;
        }
        const auto hash = std::string(fields[column["sha256"]]);
        if (hash.size() != 64 || hash.find_first_not_of("0123456789abcdef") != std::string::npos) throw std::runtime_error("manifest: invalid sha256 " + hash);
        const auto [found, added] = indices.emplace(hash, entries.size());
        if (added) {
            const auto described = FieldsOf(fields[column["fields"]]);
            const auto type = described.find("type");
            if (type == described.end()) throw std::runtime_error("manifest: shader " + hash + " has no type field");
            entries.push_back({hash, Number("size", fields[column["size"]], 1), 0, static_cast<std::uint8_t>(Number("type", type->second, 0))});
        }
        ++entries[found->second].occurrences;
    }
    return entries;
}

std::vector<std::uint8_t> ReadBlob(const std::filesystem::path& path, std::uint64_t size) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("blob missing");
    if (size > MaximumBlobBytes) throw std::runtime_error("blob larger than a shader can be");
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (in.gcount() != static_cast<std::streamsize>(bytes.size()) || in.peek() != std::char_traits<char>::eof()) throw std::runtime_error("blob size differs from the manifest");
    return bytes;
}

template<typename TValue>
TValue Load(const std::vector<std::uint8_t>& bytes, std::size_t at) {
    TValue value;
    std::memcpy(&value, bytes.data() + at, sizeof(TValue));
    return value;
}

template<typename TValue>
void Store(std::vector<std::uint8_t>& bytes, std::size_t at, TValue value) {
    std::memcpy(bytes.data() + at, &value, sizeof(TValue));
}

AgcDriver::DriverDetail::ShaderSnapshot Relocate(const std::vector<std::uint8_t>& blob, std::uint64_t index) {
    if (blob.size() < sizeof(Shader)) throw std::runtime_error("blob shorter than a shader header");
    if (Load<std::uint32_t>(blob, offsetof(Shader, file_header)) != HeaderMagic || Load<std::uint32_t>(blob, offsetof(Shader, version)) != HeaderVersion) throw std::runtime_error("blob is not a version 0x18 shader header");
    const std::uint64_t headerBytes = Load<std::uint32_t>(blob, offsetof(Shader, header_size));
    const std::uint64_t codeBytes = Load<std::uint32_t>(blob, offsetof(Shader, shader_size));
    if (headerBytes < sizeof(Shader) || codeBytes == 0 || codeBytes % 4u != 0 || headerBytes + codeBytes != blob.size()) throw std::runtime_error("blob size disagrees with its header");
    if (Load<std::uint64_t>(blob, offsetof(Shader, code)) != 0) throw std::runtime_error("blob has its code pointer set");
    if (codeBytes > HeaderAddressOffset || headerBytes > HeaderAddressOffset) throw std::runtime_error("shader larger than its address slot");
    const auto codeAddress = (AddressBase + index) << AddressShift;
    const auto headerAddress = codeAddress + HeaderAddressOffset;
    std::vector<std::uint8_t> header(blob.begin(), blob.begin() + static_cast<std::ptrdiff_t>(headerBytes));
    const auto resolve = [&](std::size_t field) -> std::uint64_t {
        const auto value = Load<std::uint64_t>(header, field);
        if (value == 0) return 0;
        const auto target = field + value;
        if (target < sizeof(Shader) || target > headerBytes) throw std::runtime_error("header pointer outside the header");
        Store<std::uint64_t>(header, field, headerAddress + target);
        return target;
    };
    std::uint64_t registers = 0;
    for (const auto field : PointerFields) {
        const auto target = resolve(field);
        if (field == offsetof(Shader, sh_registers)) registers = target;
        if (field != offsetof(Shader, user_data) || target == 0) continue;
        if (target + sizeof(ShaderUserData) > headerBytes) throw std::runtime_error("user data past the header");
        for (const auto nested : UserDataPointerFields) resolve(target + nested);
    }
    Store<std::uint64_t>(header, offsetof(Shader, code), codeAddress);
    const std::uint32_t count = Load<std::uint8_t>(header, offsetof(Shader, num_sh_registers));
    const auto type = Load<std::uint8_t>(header, offsetof(Shader, type));
    if (registers + std::uint64_t{count} * sizeof(ShaderRegister) > headerBytes) throw std::runtime_error("shader registers past the header");
    std::vector<ShaderRegister> shaderRegisters(count);
    if (count != 0) std::memcpy(shaderRegisters.data(), header.data() + registers, count * sizeof(ShaderRegister));
    if (PatchProgramAddressRegister(registers != 0 ? shaderRegisters.data() : nullptr, count, type, codeAddress, 0) != 0) throw std::runtime_error("program address register not patched");
    if (count != 0) std::memcpy(header.data() + registers, shaderRegisters.data(), count * sizeof(ShaderRegister));
    AgcDriver::DriverDetail::ShaderSnapshot snapshot{codeAddress, headerAddress, type, {}, {}};
    std::vector<std::uint32_t> code(static_cast<std::size_t>(codeBytes / 4u));
    std::memcpy(code.data(), blob.data() + headerBytes, static_cast<std::size_t>(codeBytes));
    snapshot.code = AgcDriver::DriverDetail::SharedCode(std::move(code));
    snapshot.header.resize(static_cast<std::size_t>(headerBytes));
    std::memcpy(snapshot.header.data(), header.data(), header.size());
    return snapshot;
}

const char* StageName(ShaderRecompiler::ShaderStage stage) {
    switch (stage) {
    case ShaderRecompiler::ShaderStage::Compute: return "compute";
    case ShaderRecompiler::ShaderStage::Vertex: return "vertex";
    case ShaderRecompiler::ShaderStage::TessellationControl: return "tessellation-control";
    case ShaderRecompiler::ShaderStage::TessellationEvaluation: return "tessellation-evaluation";
    case ShaderRecompiler::ShaderStage::Geometry: return "geometry";
    case ShaderRecompiler::ShaderStage::Fragment: return "fragment";
    case ShaderRecompiler::ShaderStage::Local: return "local";
    case ShaderRecompiler::ShaderStage::Mesh: return "mesh";
    }
    throw std::runtime_error("unknown shader stage " + std::to_string(static_cast<int>(stage)));
}

const char* TypeName(std::uint8_t type) {
    static constexpr std::array<const char*, 9> names{"cs", "ps", "gs", "hs", "gs-front", "hs-front", "gs-back", "hs-back", "fs"};
    return type < names.size() ? names[type] : "unknown";
}

struct ShaderCounts {
    std::uint64_t compiled = 0;
    std::uint64_t failed = 0;
    std::uint64_t reused = 0;
};

thread_local ShaderCounts shaderCounts;
ShaderRecompiler::DiagnosticSink forwardingSink;
const ShaderRecompiler::DiagnosticSink* previousSink = nullptr;

void CountShader(int what) {
    if (what == 0) ++shaderCounts.compiled;
    else if (what == 1) ++shaderCounts.failed;
    else ++shaderCounts.reused;
    if (previousSink != nullptr && previousSink->shader != nullptr) previousSink->shader(what);
}

void InstallCountingSink() {
    previousSink = ShaderRecompiler::Diagnostics();
    if (previousSink != nullptr) forwardingSink = *previousSink;
    forwardingSink.shader = CountShader;
    ShaderRecompiler::SetDiagnosticSink(&forwardingSink);
}

std::string FirstLine(std::string text) {
    const auto end = text.find_first_of("\r\n");
    if (end != std::string::npos) text.resize(end);
    if (text.size() > 160) text.resize(160);
    return text;
}

std::string Duration(double seconds) {
    char text[32];
    const auto whole = static_cast<unsigned long long>(seconds);
    std::snprintf(text, sizeof(text), "%llu:%02llu:%02llu", whole / 3600u, whole / 60u % 60u, whole % 60u);
    return text;
}

class Translation {
public:
    Translation(const Options& options, std::vector<Entry> entries) : options(options), entries(std::move(entries)) {
        outcomes.resize(this->entries.size());
        order.resize(this->entries.size());
        for (std::size_t index = 0; index < order.size(); ++index) order[index] = index;
        std::stable_sort(order.begin(), order.end(), [&](std::size_t left, std::size_t right) { return this->entries[left].size > this->entries[right].size; });
        if (order.size() > options.limit) order.resize(static_cast<std::size_t>(options.limit));
    }

    void Run(const AgcDriver::VulkanDevice* device) {
        started = Clock::now();
        std::vector<std::thread> workers;
        for (unsigned index = 0; index < options.threads; ++index) workers.emplace_back([this, device] { work(device); });
        {
            std::unique_lock lock(mutex);
            while (!changed.wait_for(lock, ProgressInterval, [&] { return finished == order.size(); })) progress(lock);
        }
        for (auto& worker : workers) worker.join();
    }

    void Summarize() const {
        std::map<std::string, std::map<std::string, std::uint64_t>> byStage;
        std::map<std::string, std::uint64_t> refused;
        std::map<std::string, std::uint64_t> failed;
        std::uint64_t entriesPrepared = 0;
        for (const auto index : order) {
            const auto& outcome = outcomes[index];
            ++byStage[outcome.stage][outcome.result];
            entriesPrepared += outcome.entries;
            if (outcome.result == "refused" || outcome.result == "deferred") ++refused[outcome.result + ": " + outcome.reason];
            if (outcome.result == "failed") ++failed[outcome.reason];
        }
        std::printf("\nBy stage (unique shaders):\n");
        for (const auto& [stage, results] : byStage) {
            std::printf("  %s:", stage.c_str());
            for (const auto& [result, count] : results) std::printf(" %s %llu", result.c_str(), static_cast<unsigned long long>(count));
            std::printf("\n");
        }
        if (!refused.empty()) {
            std::printf("Not prepared at registration, by reason (the title translates these when it first draws or dispatches them):\n");
            for (const auto& [reason, count] : refused) std::printf("  %llu %s\n", static_cast<unsigned long long>(count), reason.c_str());
        }
        if (!failed.empty()) {
            std::printf("Failed, by message:\n");
            for (const auto& [reason, count] : failed) std::printf("  %llu %s\n", static_cast<unsigned long long>(count), reason.c_str());
        }
        std::printf("%llu registration translations requested\n", static_cast<unsigned long long>(entriesPrepared));
    }

    void Report(const std::filesystem::path& path) const {
        std::ostringstream text;
        text << "sha256\ttype\tstage\toutcome\tentries\treason\n";
        for (const auto index : order) {
            const auto& outcome = outcomes[index];
            text << entries[index].hash << '\t' << TypeName(entries[index].type) << '\t' << outcome.stage << '\t' << outcome.result << '\t' << outcome.entries << '\t' << outcome.reason << '\n';
        }
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out << text.str();
        if (!out) throw std::runtime_error("cannot write " + Display(path));
    }

private:
    void work(const AgcDriver::VulkanDevice* device) {
        for (;;) {
            if (options.memoryBytes != 0) {
                while (AgcDriver::ReadProcessPrivateBytes().value_or(0) > options.memoryBytes && running.load() != 0) std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            const auto at = next.fetch_add(1);
            if (at >= order.size()) return;
            const auto index = order[at];
            running.fetch_add(1);
            auto outcome = translate(index, device);
            running.fetch_sub(1);
            std::lock_guard lock(mutex);
            ++counts[outcome.result];
            outcomes[index] = std::move(outcome);
            ++finished;
            changed.notify_all();
        }
    }

    Outcome translate(std::size_t index, const AgcDriver::VulkanDevice* device) {
        const auto& entry = entries[index];
        Outcome outcome;
        outcome.stage = TypeName(entry.type);
        AgcDriver::DriverDetail::ShaderSnapshot snapshot;
        try {
            snapshot = Relocate(ReadBlob(options.input / "blobs" / (entry.hash + ".bin"), entry.size), index);
        } catch (const std::exception& error) {
            outcome.result = "unusable";
            outcome.reason = FirstLine(error.what());
            return outcome;
        }
        if (device == nullptr) {
            outcome.result = "checked";
            return outcome;
        }
        shaderCounts = {};
        try {
            const auto ahead = AgcDriver::DriverDetail::PrepareRegistrationAhead(snapshot, *device);
            if (ahead.prepared == 0) {
                outcome.result = ahead.deferred ? "deferred" : "refused";
                outcome.reason = FirstLine(ahead.skipped);
                return outcome;
            }
            outcome.stage = StageName(ahead.stage);
            outcome.entries = ahead.prepared;
            outcome.result = shaderCounts.compiled != 0 ? "translated" : "cached";
        } catch (const std::exception& error) {
            outcome.result = "failed";
            outcome.reason = FirstLine(error.what());
        }
        return outcome;
    }

    void progress(std::unique_lock<std::mutex>&) {
        const auto elapsed = std::chrono::duration<double>(Clock::now() - started).count();
        std::printf("[%s] %llu of %zu shaders:", Duration(elapsed).c_str(), static_cast<unsigned long long>(finished), order.size());
        for (const auto& [result, count] : counts) std::printf(" %llu %s,", static_cast<unsigned long long>(count), result.c_str());
        std::printf(" %u in work; %.1f GiB\n", running.load(), static_cast<double>(AgcDriver::ReadProcessPrivateBytes().value_or(0)) / static_cast<double>(1ull << 30u));
        std::fflush(stdout);
    }

    const Options& options;
    std::vector<Entry> entries;
    std::vector<std::size_t> order;
    std::vector<Outcome> outcomes;
    std::atomic<std::size_t> next{0};
    std::atomic<unsigned> running{0};
    std::mutex mutex;
    std::condition_variable changed;
    std::size_t finished = 0;
    std::map<std::string, std::uint64_t> counts;
    Clock::time_point started;
};

int Run(const Options& options) {
    const auto started = Clock::now();
    std::uint64_t rows = 0;
    std::uint64_t otherTypes = 0;
    auto entries = ReadManifest(options.input / "manifest.tsv", rows, otherTypes);
    std::map<std::string, std::pair<std::uint64_t, std::uint64_t>> types;
    for (const auto& entry : entries) {
        auto& [found, unique] = types[TypeName(entry.type)];
        found += entry.occurrences;
        ++unique;
    }
    std::printf("Manifest %s: %llu rows, %zu unique shaders", Display(options.input / "manifest.tsv").c_str(), static_cast<unsigned long long>(rows), entries.size());
    if (otherTypes != 0) std::printf(" (%llu rows of other types skipped)", static_cast<unsigned long long>(otherTypes));
    std::printf("\n");
    for (const auto& [type, counts] : types) std::printf("  %s: %llu found, %llu unique\n", type.c_str(), static_cast<unsigned long long>(counts.first), static_cast<unsigned long long>(counts.second));
    Translation translation(options, std::move(entries));
    std::unique_ptr<AgcDriver::Tools::HiddenWindow> window;
    std::unique_ptr<AgcDriver::VulkanDevice> device;
    if (!options.dryRun) {
        if (!options.cache.empty()) SetVariable("ANYPS5_SHADER_CACHE_DIR", std::filesystem::absolute(options.cache));
        else if (std::getenv("ANYPS5_SHADER_CACHE_DIR") == nullptr) throw std::runtime_error("name the title's shader cache: --cache-dir DIR or ANYPS5_SHADER_CACHE_DIR");
        if (!ShaderRecompiler::ShaderDiskCache::Enabled()) throw std::runtime_error("the shader disk cache is off (ANYPS5_NO_SHADER_CACHE?)");
        if (!options.headless) {
            try {
                window = std::make_unique<AgcDriver::Tools::HiddenWindow>("AnyPS5 translate ahead");
            } catch (const std::exception& error) {
                std::printf("No window (%s); creating the device without one\n", error.what());
            }
        }
        using Recorded = AgcDriver::VulkanDevice::RecordedPipelines;
        if (window != nullptr) {
            const auto described = window->Describe();
            device = std::make_unique<AgcDriver::VulkanDevice>(&described, Recorded::Leave);
        } else {
            device = std::make_unique<AgcDriver::VulkanDevice>(nullptr, Recorded::Leave);
        }
        char version[17];
        std::snprintf(version, sizeof(version), "%016llx", static_cast<unsigned long long>(ShaderRecompiler::ShaderDiskCache::SourceVersion()));
        std::printf("Shader cache %s (source version %s); device %s, %s\n", Display(ShaderRecompiler::ShaderDiskCache::EntryDirectory()).c_str(), version, device->DeviceName().c_str(), device->DriverInfo().c_str());
        InstallCountingSink();
        AgcDriver::DriverDetail::PrepareNullPixelAhead(*device);
    }
    std::printf("%s on %u threads, largest first\n", options.dryRun ? "Checking" : "Translating", options.threads);
    translation.Run(device.get());
    translation.Summarize();
    if (device != nullptr) {
        ShaderRecompiler::ShaderDiskCache::Flush();
        const auto totals = ShaderRecompiler::ShaderDiskCache::Totals();
        std::printf("Shader cache: %llu entries written (%.1f MiB), %llu loaded; plans %llu written, %llu loaded; %llu write failures\n", static_cast<unsigned long long>(totals.writes), static_cast<double>(totals.bytesWritten) / 1048576.0, static_cast<unsigned long long>(totals.hits),
            static_cast<unsigned long long>(totals.planWrites), static_cast<unsigned long long>(totals.planHits), static_cast<unsigned long long>(totals.writeFailures));
    }
    if (!options.report.empty()) translation.Report(options.report);
    std::printf("Finished after %s\n", Duration(std::chrono::duration<double>(Clock::now() - started).count()).c_str());
    std::fflush(stdout);
    if (device != nullptr) ShaderRecompiler::ShaderDiskCache::Shutdown();
    return 0;
}

}

int main(int argc, char** argv) {
    try {
        const auto options = Parse(argc, argv);
        const int code = Run(options);
        std::fflush(nullptr);
        std::_Exit(code);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "agc_translate_ahead: %s\n", error.what());
        std::fflush(nullptr);
        std::_Exit(1);
    }
}
