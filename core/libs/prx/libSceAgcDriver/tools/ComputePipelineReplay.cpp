#include "ComputePipelineFixture.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace {

struct Options {
    std::filesystem::path source;
    std::filesystem::path cacheIn;
    std::filesystem::path cacheOut;
    std::filesystem::path output;
    std::filesystem::path fixtureDirectory;
    std::vector<std::filesystem::path> extraSources;
    unsigned threads = 0;
    unsigned jobs = 0;
    unsigned seed = 0;
    bool shared = false;
    bool fixture = false;
    bool inspect = false;
};

Options Parse(int argc, char** argv) {
    Options result;
    for (int index = 1; index < argc; ++index) {
        const std::string_view argument(argv[index]);
        const auto value = [&](std::filesystem::path& destination) {
            if (!destination.empty() || ++index == argc || *argv[index] == '\0') throw std::runtime_error("missing or repeated option: " + std::string(argument));
            destination = argv[index];
        };
        if (argument == "--cache-in") value(result.cacheIn);
        else if (argument == "--cache-out") value(result.cacheOut);
        else if (argument == "--output") value(result.output);
        else if (argument == "--write-fixture") value(result.fixtureDirectory);
        else if (argument == "--threads" || argument == "--jobs" || argument == "--seed") {
            if (++index == argc || *argv[index] == '\0') throw std::runtime_error("missing value: " + std::string(argument));
            const auto count = std::strtoul(argv[index], nullptr, 10);
            if ((count == 0 && argument != "--seed") || count > 100000000) throw std::runtime_error("invalid value for " + std::string(argument));
            (argument == "--threads" ? result.threads : argument == "--jobs" ? result.jobs : result.seed) = static_cast<unsigned>(count);
        }
        else if (argument == "--shared-modules" && !result.shared) result.shared = true;
        else if (argument == "--fixture" && !result.fixture) result.fixture = true;
        else if (argument == "--inspect" && !result.inspect) result.inspect = true;
        else if (argument.starts_with("--")) throw std::runtime_error("unknown or repeated argument: " + std::string(argument));
        else if (result.source.empty()) result.source = argument;
        else result.extraSources.push_back(argument);
    }
    if (!result.extraSources.empty() && result.threads == 0) throw std::runtime_error("unknown or repeated argument: " + result.extraSources.front().string());
    if ((result.threads != 0 || result.jobs != 0 || result.seed != 0 || result.shared) && (result.threads == 0 || result.fixture || result.inspect || !result.cacheIn.empty() || !result.cacheOut.empty() || !result.fixtureDirectory.empty())) throw std::runtime_error("--threads N [--jobs J] [--seed S] [--shared-modules] replays capture files concurrently and takes no other replay option");
    const auto sources = static_cast<int>(!result.source.empty()) + static_cast<int>(result.fixture) + static_cast<int>(!result.fixtureDirectory.empty());
    if (sources != 1) throw std::runtime_error("select a capture file, --fixture, or --write-fixture DIRECTORY");
    if (!result.fixtureDirectory.empty() && (!result.cacheIn.empty() || !result.cacheOut.empty() || !result.output.empty() || result.inspect)) throw std::runtime_error("--write-fixture cannot be combined with replay options");
    for (const auto& path : {result.cacheOut, result.output}) {
        if (!path.empty() && std::filesystem::exists(path)) throw std::runtime_error("output already exists: " + path.string());
    }
    if (!result.cacheOut.empty() && !result.output.empty() && std::filesystem::absolute(result.cacheOut).lexically_normal() == std::filesystem::absolute(result.output).lexically_normal()) throw std::runtime_error("cache and report must use different paths");
    return result;
}

std::vector<std::byte> ReadCache(const std::filesystem::path& path) {
    if (path.empty()) return {};
    const auto bytes = std::filesystem::file_size(path);
    if (bytes == 0 || bytes > 64u * 1024u * 1024u) throw std::runtime_error("imported pipeline cache must contain 1 byte to 64 MiB");
    std::vector<std::byte> result(static_cast<std::size_t>(bytes));
    std::ifstream input(path, std::ios::binary);
    input.read(reinterpret_cast<char*>(result.data()), static_cast<std::streamsize>(result.size()));
    if (!input || input.peek() != std::char_traits<char>::eof()) throw std::runtime_error("could not read complete pipeline cache: " + path.string());
    return result;
}

void WriteBytes(const std::filesystem::path& path, std::span<const std::byte> bytes) {
    if (std::filesystem::exists(path)) throw std::runtime_error("output already exists: " + path.string());
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    output.close();
    if (!output) throw std::runtime_error("could not write complete output: " + path.string());
}

std::string Quote(std::string_view text) {
    std::ostringstream result;
    result << '"';
    for (const unsigned char character : text) {
        if (character == '\\' || character == '"') result << '\\' << character;
        else if (character < 0x20u) result << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<unsigned>(character);
        else result << character;
    }
    result << '"';
    return result.str();
}

std::string Uuid(std::span<const std::uint8_t> bytes) {
    std::ostringstream result;
    for (const auto byte : bytes) result << std::hex << std::setw(2) << std::setfill('0') << static_cast<unsigned>(byte);
    return result.str();
}

template<typename TDevice>
void WriteDevice(std::ostream& output, const TDevice& device) {
    output << "{\"name\":" << Quote(device.deviceName)
           << ",\"vendor_id\":" << device.vendorId << ",\"device_id\":" << device.deviceId
           << ",\"driver_version_raw\":" << device.driverVersion << ",\"api_version_raw\":" << device.apiVersion
           << ",\"pipeline_cache_uuid\":" << Quote(Uuid(device.pipelineCacheUuid)) << '}';
}

std::string Report(const Options& options, const AgcDriver::ComputePipelineCapture& capture, const AgcDriver::ComputePipelineReplayResult& replay) {
    std::ostringstream output;
    output << std::setprecision(12)
           << "{\n  \"schema_version\":1,\n  \"source\":" << Quote(options.fixture ? "synthetic-no-op-compute" : options.source.string())
           << ",\n  \"capture_identity\":" << Quote(capture.Identity())
           << ",\n  \"capture_identity_algorithm\":\"fnv1a64\""
           << ",\n  \"spirv_words\":" << capture.spirv.size()
           << ",\n  \"descriptor_sets\":" << capture.sets.size()
           << ",\n  \"push_constant_ranges\":" << capture.pushConstants.size()
           << ",\n  \"specialization_constants\":" << capture.specialization.size()
           << ",\n  \"required_subgroup_size\":" << capture.requiredSubgroupSize
           << ",\n  \"pipeline_flags\":" << capture.flags
           << ",\n  \"replay_pipeline_flags\":" << (capture.flags | (options.inspect ? static_cast<VkPipelineCreateFlags>(VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR) : 0u))
           << ",\n  \"stage_flags\":" << capture.stageFlags
           << ",\n  \"captured_device\":";
    WriteDevice(output, capture);
    output << ",\n  \"replay_device\":";
    WriteDevice(output, replay);
    output << ",\n  \"application_cache_policy\":" << Quote(options.cacheIn.empty() ? "fresh" : "imported")
           << ",\n  \"cache_import_path\":" << Quote(options.cacheIn.string())
           << ",\n  \"cache_import_bytes\":" << replay.initialCacheBytes
           << ",\n  \"cache_export_path\":" << Quote(options.cacheOut.string())
           << ",\n  \"cache_export_bytes\":" << (options.cacheOut.empty() ? 0u : replay.cache.size())
           << ",\n  \"driver_cache_state\":\"uncontrolled\""
           << ",\n  \"dispatch_count\":0,\n  \"pipeline_statistics\":" << (options.inspect ? "true" : "false")
           << ",\n  \"mode\":" << Quote(options.inspect ? "inspection" : "benchmark");
    if (options.inspect) {
        output << ",\n  \"milliseconds\":null\n}\n";
    } else {
        output << ",\n  \"milliseconds\":{\"shader_module\":" << replay.moduleMilliseconds
               << ",\"layout\":" << replay.layoutMilliseconds << ",\"pipeline_create\":" << replay.pipelineMilliseconds
               << ",\"cache\":" << replay.cacheMilliseconds << ",\"replay_total\":" << replay.totalMilliseconds << "}\n}\n";
    }
    return output.str();
}

std::uint64_t PeakWorkingSetBytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS counters{};
    counters.cb = sizeof(counters);
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters))) return counters.PeakWorkingSetSize;
#endif
    return 0;
}

std::uint64_t PrivateBytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX counters{};
    counters.cb = sizeof(counters);
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters), sizeof(counters))) return counters.PrivateUsage;
#endif
    return 0;
}

void MakeUnique(std::vector<std::uint32_t>& spirv, std::uint32_t tag) {
    std::size_t cursor = 5;
    while (cursor < spirv.size()) {
        const auto op = spirv[cursor] & 0xffffu;
        if (op != 17u && op != 10u && op != 11u && op != 14u && op != 15u && op != 16u && op != 331u) break;
        cursor += spirv[cursor] >> 16u;
    }
    char text[16] = {};
    std::snprintf(text, sizeof(text), "scale%08x", tag);
    std::vector<std::uint32_t> instruction{(5u << 16u) | 4u, 0u, 0u, 0u, 0u};
    std::memcpy(&instruction[1], text, 16);
    spirv.insert(spirv.begin() + static_cast<std::ptrdiff_t>(cursor), instruction.begin(), instruction.end());
}

int RunScale(const Options& options) {
    std::vector<std::filesystem::path> paths{options.source};
    paths.insert(paths.end(), options.extraSources.begin(), options.extraSources.end());
    std::vector<AgcDriver::ComputePipelineCapture> captures;
    for (const auto& path : paths) captures.push_back(AgcDriver::ComputePipelineCapture::Read(path));
    const unsigned jobs = options.jobs != 0 ? options.jobs : static_cast<unsigned>(captures.size());
    AgcDriver::VulkanDevice device(AgcDriver::VulkanDevice::CompileOnly{});
    struct Job {
        double pipelineMs = 0;
        double totalMs = 0;
        std::size_t words = 0;
        std::string error;
    };
    std::vector<Job> results(jobs);
    std::atomic<unsigned> next{0};
    std::atomic<std::uint64_t> privatePeak{0};
    const auto started = std::chrono::steady_clock::now();
    std::vector<std::thread> workers;
    for (unsigned index = 0; index < options.threads; ++index) {
        workers.emplace_back([&] {
            for (;;) {
                const auto job = next.fetch_add(1);
                if (job >= jobs) return;
                auto capture = captures[job % captures.size()];
                if (!options.shared) MakeUnique(capture.spirv, options.seed + job + 1u);
                results[job].words = capture.spirv.size();
                try {
                    const auto replay = device.ReplayComputePipeline(capture, {});
                    results[job].pipelineMs = replay.pipelineMilliseconds;
                    results[job].totalMs = replay.totalMilliseconds;
                } catch (const std::exception& error) {
                    results[job].error = error.what();
                }
                const auto bytes = PrivateBytes();
                auto peak = privatePeak.load();
                while (peak < bytes && !privatePeak.compare_exchange_weak(peak, bytes)) {}
            }
        });
    }
    for (auto& worker : workers) worker.join();
    const auto wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    double sum = 0;
    double sumTotal = 0;
    double longest = 0;
    for (const auto& job : results) {
        sum += job.pipelineMs;
        sumTotal += job.totalMs;
        longest = std::max(longest, job.pipelineMs);
    }
    std::cout << "{\"threads\":" << options.threads << ",\"jobs\":" << jobs << ",\"unique_modules\":" << (options.shared ? "false" : "true") << ",\"wall_ms\":" << wall << ",\"sum_pipeline_ms\":" << sum << ",\"sum_total_ms\":" << sumTotal << ",\"longest_pipeline_ms\":" << longest
              << ",\"peak_working_set_mib\":" << static_cast<double>(PeakWorkingSetBytes()) / (1024.0 * 1024.0) << ",\"peak_private_mib\":" << static_cast<double>(privatePeak.load()) / (1024.0 * 1024.0) << ",\"results\":[";
    for (std::size_t index = 0; index < results.size(); ++index) {
        std::cout << (index != 0 ? "," : "") << "{\"words\":" << results[index].words << ",\"pipeline_ms\":" << results[index].pipelineMs << ",\"total_ms\":" << results[index].totalMs;
        if (!results[index].error.empty()) std::cout << ",\"error\":" << Quote(results[index].error);
        std::cout << "}";
    }
    std::cout << "]}\n";
    return std::any_of(results.begin(), results.end(), [](const Job& job) { return !job.error.empty(); }) ? 1 : 0;
}

}

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << "agc_compute_pipeline_replay CAPTURE|--fixture [--cache-in FILE] [--cache-out FILE] [--output FILE] [--inspect]\n"
                     "agc_compute_pipeline_replay --write-fixture DIRECTORY\n"
                     "--inspect requires APS5_PIPELINE_STATS=1, prints executable counters to stderr and omits benchmark timings.\n"
                     "Compiles one compute pipeline without dispatch. Fresh application cache does not clear driver caches.\n";
        return 0;
    }
    try {
        const auto options = Parse(argc, argv);
        if (options.threads != 0) return RunScale(options);
        if (!options.fixtureDirectory.empty()) {
            std::cout << AgcDriver::ComputePipelineFixture().Write(options.fixtureDirectory).string() << '\n';
            return 0;
        }
        const auto* statistics = std::getenv("APS5_PIPELINE_STATS");
        const bool statisticsEnabled = statistics != nullptr && std::string_view(statistics) != "0" && *statistics != '\0';
        if (options.inspect && !statisticsEnabled) throw std::runtime_error("--inspect requires APS5_PIPELINE_STATS=1");
        if (!options.inspect && statisticsEnabled) throw std::runtime_error("unset APS5_PIPELINE_STATS before benchmarking");
        const auto capture = options.fixture ? AgcDriver::ComputePipelineFixture() : AgcDriver::ComputePipelineCapture::Read(options.source);
        if (!options.inspect && (capture.flags & VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR) != 0) throw std::runtime_error("capture requests pipeline statistics; capture again with APS5_PIPELINE_STATS disabled");
        const auto cache = ReadCache(options.cacheIn);
        AgcDriver::VulkanDevice device(AgcDriver::VulkanDevice::CompileOnly{});
        const auto replay = [&] {
            if (!options.inspect) return device.ReplayComputePipeline(capture, cache);
            auto inspection = capture;
            inspection.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
            return device.ReplayComputePipeline(inspection, cache);
        }();
        if (!options.cacheOut.empty()) WriteBytes(options.cacheOut, replay.cache);
        const auto report = Report(options, capture, replay);
        if (!options.output.empty()) WriteBytes(options.output, std::as_bytes(std::span(report.data(), report.size())));
        std::cout << report;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "compute pipeline replay: " << error.what() << '\n';
        return 1;
    }
}
