#include "PackBuild.hpp"
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr const char* UsageText =
    "usage:\n"
    "  shader_cache_pack build  <cache-folder> <out.pack> [--threads N] [--level L] [--limit N] [--no-delta] [--no-dictionary] [--min-similarity X] [--memory-mib M]\n"
    "  shader_cache_pack verify <cache-folder> <pack> [--threads N] [--limit N]\n"
    "  shader_cache_pack stats  <pack>\n";

int Usage(const std::string& problem) {
    if (!problem.empty()) std::fprintf(stderr, "shader_cache_pack: %s\n", problem.c_str());
    std::fputs(UsageText, stderr);
    return 2;
}

bool ParseUnsigned(const std::string& text, std::uint64_t& value) {
    if (text.empty() || text[0] < '0' || text[0] > '9') return false;
    errno = 0;
    char* end = nullptr;
    const auto parsed = std::strtoull(text.c_str(), &end, 10);
    if (errno != 0 || end != text.c_str() + text.size()) return false;
    value = parsed;
    return true;
}

bool ParseInteger(const std::string& text, long long& value) {
    if (text.empty()) return false;
    errno = 0;
    char* end = nullptr;
    const auto parsed = std::strtoll(text.c_str(), &end, 10);
    if (errno != 0 || end != text.c_str() + text.size()) return false;
    value = parsed;
    return true;
}

bool ParseFraction(const std::string& text, double& value) {
    if (text.empty()) return false;
    errno = 0;
    char* end = nullptr;
    const auto parsed = std::strtod(text.c_str(), &end);
    if (errno != 0 || end != text.c_str() + text.size()) return false;
    value = parsed;
    return true;
}

struct Arguments {
    std::vector<std::string> positional;
    std::vector<std::pair<std::string, std::string>> values;
    std::vector<std::string> flags;
};

bool Split(int argc, char** argv, const std::vector<std::string>& valueOptions, const std::vector<std::string>& flagOptions, Arguments& arguments, std::string& problem) {
    for (int i = 2; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument.rfind("--", 0) != 0) {
            arguments.positional.push_back(argument);
            continue;
        }
        bool known = false;
        for (const auto& option : valueOptions) {
            if (argument != option) continue;
            if (i + 1 >= argc) {
                problem = argument + " needs a value";
                return false;
            }
            arguments.values.emplace_back(argument, argv[++i]);
            known = true;
        }
        for (const auto& option : flagOptions) {
            if (argument != option) continue;
            arguments.flags.push_back(argument);
            known = true;
        }
        if (!known) {
            problem = "unknown option " + argument;
            return false;
        }
    }
    return true;
}

bool ThreadsOption(const std::string& value, unsigned& threads, std::string& problem) {
    std::uint64_t parsed = 0;
    if (!ParseUnsigned(value, parsed) || parsed > 4096) {
        problem = "--threads takes a count from 0 (all cores) to 4096";
        return false;
    }
    threads = static_cast<unsigned>(parsed);
    return true;
}

int Build(int argc, char** argv) {
    Arguments arguments;
    std::string problem;
    if (!Split(argc, argv, {"--threads", "--level", "--limit", "--min-similarity", "--memory-mib"}, {"--no-delta", "--no-dictionary"}, arguments, problem)) return Usage(problem);
    if (arguments.positional.size() != 2) return Usage("build takes a cache folder and an output pack");
    ShaderCachePack::BuildOptions options;
    options.progress = stderr;
    for (const auto& [name, value] : arguments.values) {
        if (name == "--threads") {
            if (!ThreadsOption(value, options.threads, problem)) return Usage(problem);
        } else if (name == "--level") {
            long long level = 0;
            if (!ParseInteger(value, level) || level < -7 || level > 22) return Usage("--level takes a zstd level from -7 to 22");
            options.level = static_cast<int>(level);
        } else if (name == "--limit") {
            if (!ParseUnsigned(value, options.limit)) return Usage("--limit takes an entry count");
        } else if (name == "--min-similarity") {
            if (!ParseFraction(value, options.minimumSimilarity) || !(options.minimumSimilarity > 0.0 && options.minimumSimilarity <= 1.0)) return Usage("--min-similarity takes a fraction above 0 and at most 1");
        } else if (name == "--memory-mib") {
            if (!ParseUnsigned(value, options.memoryMiB) || options.memoryMiB == 0) return Usage("--memory-mib takes a positive size in MiB");
        }
    }
    for (const auto& flag : arguments.flags) {
        if (flag == "--no-delta") options.delta = false;
        if (flag == "--no-dictionary") options.dictionary = false;
    }
    const auto report = ShaderCachePack::BuildPack(arguments.positional[0], arguments.positional[1], options);
    std::fputs(ShaderCachePack::FormatBuildReport(report).c_str(), stdout);
    std::fflush(stdout);
    if (!report.ok) std::fprintf(stderr, "shader_cache_pack: build failed: %s\n", report.error.c_str());
    return report.ok ? 0 : 1;
}

int Verify(int argc, char** argv) {
    Arguments arguments;
    std::string problem;
    if (!Split(argc, argv, {"--threads", "--limit"}, {}, arguments, problem)) return Usage(problem);
    if (arguments.positional.size() != 2) return Usage("verify takes a cache folder and a pack");
    ShaderCachePack::VerifyOptions options;
    options.progress = stderr;
    for (const auto& [name, value] : arguments.values) {
        if (name == "--threads") {
            if (!ThreadsOption(value, options.threads, problem)) return Usage(problem);
        } else if (name == "--limit") {
            if (!ParseUnsigned(value, options.limit)) return Usage("--limit takes an entry count");
        }
    }
    const auto report = ShaderCachePack::VerifyPack(arguments.positional[0], arguments.positional[1], options);
    std::fputs(ShaderCachePack::FormatVerifyReport(report).c_str(), stdout);
    std::fflush(stdout);
    if (!report.ok) std::fprintf(stderr, "shader_cache_pack: verify failed: %s\n", report.error.c_str());
    return report.ok ? 0 : 1;
}

int Stats(int argc, char** argv) {
    Arguments arguments;
    std::string problem;
    if (!Split(argc, argv, {}, {}, arguments, problem)) return Usage(problem);
    if (arguments.positional.size() != 1) return Usage("stats takes a pack");
    const auto stats = ShaderCachePack::ReadPackStats(arguments.positional[0]);
    std::fputs(ShaderCachePack::FormatPackStats(stats).c_str(), stdout);
    std::fflush(stdout);
    if (!stats.ok) std::fprintf(stderr, "shader_cache_pack: stats failed: %s\n", stats.error.c_str());
    return stats.ok ? 0 : 1;
}

}

int main(int argc, char** argv) {
    if (argc < 2) return Usage("");
    const std::string command = argv[1];
    if (command == "build") return Build(argc, argv);
    if (command == "verify") return Verify(argc, argv);
    if (command == "stats") return Stats(argc, argv);
    if (command == "--help" || command == "-h" || command == "help") {
        std::fputs(UsageText, stdout);
        return 0;
    }
    return Usage("unknown command " + command);
}
