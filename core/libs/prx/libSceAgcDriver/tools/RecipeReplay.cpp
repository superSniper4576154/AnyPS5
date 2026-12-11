#include "prx/libSceAgcDriver/Execution/include/ComputeAhead.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Pipeline.hpp"
#include "ControlFlow/RequestSerializer.hpp"
#include "ShaderDiskCache.hpp"
#include "RuntimeBufferDescriptors.hpp"
#include <spirv/unified1/spirv.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#if ANYPS5_RECIPE_REPLAY_VALIDATOR
#include <spirv-tools/libspirv.hpp>
#endif

namespace {

struct Options {
    std::vector<std::filesystem::path> sources;
    std::filesystem::path output;
    std::filesystem::path spirvDirectory;
    std::set<std::uint64_t> programs;
    unsigned perProgram = 0;
    unsigned deadlineSeconds = 0;
    unsigned threads = 0;
    unsigned seed = 0;
    bool pipelines = true;
    bool validate = true;
    bool probedTarget = true;
    bool disableOptimization = false;
    bool generic = false;
};

Options Parse(int argc, char** argv) {
    Options result;
    result.seed = static_cast<unsigned>(std::chrono::steady_clock::now().time_since_epoch().count());
    for (int index = 1; index < argc; ++index) {
        const std::string_view argument(argv[index]);
        const auto value = [&]() -> std::string_view {
            if (++index == argc || *argv[index] == '\0') throw std::runtime_error("missing value: " + std::string(argument));
            return argv[index];
        };
        const auto count = [&](unsigned minimum) {
            const auto text = std::string(value());
            char* end = nullptr;
            const auto parsed = std::strtoul(text.c_str(), &end, 10);
            if (end == text.c_str() || *end != '\0' || parsed < minimum || parsed > 100000000ul) throw std::runtime_error("invalid value for " + std::string(argument));
            return static_cast<unsigned>(parsed);
        };
        if (argument == "--threads") result.threads = count(1);
        else if (argument == "--per-program") result.perProgram = count(1);
        else if (argument == "--deadline-s") result.deadlineSeconds = count(1);
        else if (argument == "--seed") result.seed = count(0);
        else if (argument == "--output") result.output = std::string(value());
        else if (argument == "--write-spirv") result.spirvDirectory = std::string(value());
        else if (argument == "--program") {
            const auto text = std::string(value());
            char* end = nullptr;
            const auto parsed = std::strtoull(text.c_str(), &end, 0);
            if (end == text.c_str() || *end != '\0' || parsed == 0) throw std::runtime_error("invalid program address: " + text);
            result.programs.insert(parsed);
        }
        else if (argument == "--no-pipeline") result.pipelines = false;
        else if (argument == "--no-validate") result.validate = false;
        else if (argument == "--compile-only-target") result.probedTarget = false;
        else if (argument == "--disable-optimization") result.disableOptimization = true;
        else if (argument == "--generic") result.generic = true;
        else if (argument.starts_with("--")) throw std::runtime_error("unknown argument: " + std::string(argument));
        else result.sources.emplace_back(std::string(argument));
    }
    if (result.sources.empty()) throw std::runtime_error("select at least one .ahead recipe or a directory of them");
    if (!result.output.empty() && std::filesystem::exists(result.output)) throw std::runtime_error("output already exists: " + result.output.string());
    return result;
}

std::vector<std::filesystem::path> Recipes(const std::vector<std::filesystem::path>& sources) {
    std::vector<std::filesystem::path> result;
    for (const auto& source : sources) {
        if (std::filesystem::is_directory(source)) {
            std::vector<std::filesystem::path> found;
            for (const auto& entry : std::filesystem::directory_iterator(source)) {
                if (entry.is_regular_file() && entry.path().extension() == ".ahead") found.push_back(entry.path());
            }
            std::ranges::sort(found);
            result.insert(result.end(), found.begin(), found.end());
        } else {
            result.push_back(source);
        }
    }
    return result;
}

std::vector<std::byte> ReadFile(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("cannot open " + path.string());
    const auto size = file.tellg();
    std::vector<std::byte> bytes(static_cast<std::size_t>(size));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!file) throw std::runtime_error("cannot read " + path.string());
    return bytes;
}

std::vector<std::filesystem::path> SelectPrograms(const std::vector<std::filesystem::path>& recipes, const std::set<std::uint64_t>& programs, unsigned perProgram, std::set<std::uint64_t>& missing) {
    missing = programs;
    if (programs.empty() && perProgram == 0) return recipes;
    std::map<std::uint64_t, unsigned> kept;
    std::vector<std::filesystem::path> result;
    for (const auto& path : recipes) {
        AgcDriver::ComputeAhead::RecipeHeader header;
        if (!AgcDriver::ComputeAhead::DecodeRecipeHeader(ReadFile(path), header)) continue;
        if (!programs.empty() && !programs.contains(header.address)) continue;
        missing.erase(header.address);
        if (perProgram != 0 && kept[header.address]++ >= perProgram) continue;
        result.push_back(path);
    }
    return result;
}

std::string Quote(std::string_view text) {
    std::ostringstream result;
    result << '"';
    for (const unsigned char character : text) {
        if (character == '\\' || character == '"') result << '\\' << character;
        else if (character < 0x20u) result << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<unsigned>(character) << std::dec;
        else result << character;
    }
    result << '"';
    return result.str();
}

std::string Hex(std::uint64_t high, std::uint64_t low) {
    char text[40];
    std::snprintf(text, sizeof(text), "%016llx%016llx", static_cast<unsigned long long>(high), static_cast<unsigned long long>(low));
    return text;
}

struct Shape {
    std::size_t functions = 0;
    std::size_t blocks = 0;
    std::size_t entryBlocks = 0;
    std::size_t calls = 0;
    std::size_t dontInline = 0;
    std::vector<std::string> bdaDontInline;
};

std::string Literal(std::span<const std::uint32_t> words) {
    std::string text;
    for (const auto word : words) {
        for (unsigned shift = 0; shift < 32; shift += 8) {
            const auto character = static_cast<char>((word >> shift) & 0xffu);
            if (character == '\0') return text;
            text.push_back(character);
        }
    }
    return text;
}

Shape Measure(std::span<const std::uint32_t> words) {
    Shape shape;
    if (words.size() < 5) return shape;
    std::uint32_t entry = 0;
    std::map<std::uint32_t, std::string> names;
    std::set<std::uint32_t> dontInline;
    std::uint32_t current = 0;
    for (std::size_t cursor = 5; cursor < words.size();) {
        const auto count = words[cursor] >> 16u;
        const auto op = words[cursor] & 0xffffu;
        if (count == 0 || cursor + count > words.size()) throw std::runtime_error("malformed SPIR-V instruction at word " + std::to_string(cursor));
        const auto operands = words.subspan(cursor + 1, count - 1);
        if (op == spv::OpEntryPoint && operands.size() >= 2 && entry == 0) entry = operands[1];
        else if (op == spv::OpName && operands.size() >= 2) names[operands[0]] = Literal(operands.subspan(1));
        else if (op == spv::OpFunction && operands.size() >= 3) {
            ++shape.functions;
            current = operands[1];
            if ((operands[2] & spv::FunctionControlDontInlineMask) != 0) {
                ++shape.dontInline;
                dontInline.insert(current);
            }
        } else if (op == spv::OpLabel) {
            ++shape.blocks;
            if (current == entry) ++shape.entryBlocks;
        } else if (op == spv::OpFunctionCall) {
            ++shape.calls;
        } else if (op == spv::OpFunctionEnd) {
            current = 0;
        }
        cursor += count;
    }
    for (const auto id : dontInline) {
        const auto found = names.find(id);
        if (found != names.end() && found->second.find("bda") != std::string::npos) shape.bdaDontInline.push_back(found->second);
    }
    std::ranges::sort(shape.bdaDontInline);
    shape.bdaDontInline.erase(std::unique(shape.bdaDontInline.begin(), shape.bdaDontInline.end()), shape.bdaDontInline.end());
    return shape;
}

std::string Validate(std::span<const std::uint32_t> words, const ShaderRecompiler::SpirvTarget& target) {
#if ANYPS5_RECIPE_REPLAY_VALIDATOR
    spv_target_env environment;
    switch (target.vulkanVersion & ~0xfffu) {
    case 0x00400000u: environment = SPV_ENV_VULKAN_1_0; break;
    case 0x00401000u: environment = target.spirvVersion == 0x00010400u ? SPV_ENV_VULKAN_1_1_SPIRV_1_4 : SPV_ENV_VULKAN_1_1; break;
    case 0x00402000u: environment = SPV_ENV_VULKAN_1_2; break;
    case 0x00403000u: environment = SPV_ENV_VULKAN_1_3; break;
    case 0x00404000u: environment = SPV_ENV_VULKAN_1_4; break;
    default: return "unsupported Vulkan target";
    }
    std::string diagnostics;
    spvtools::SpirvTools tools(environment);
    if (!tools.IsValid()) return "cannot create the validator";
    tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t& position, const char* message) {
        if (diagnostics.size() > 2000) return;
        if (!diagnostics.empty()) diagnostics += " | ";
        diagnostics += "word " + std::to_string(position.index) + ": " + (message != nullptr ? message : "");
    });
    spvtools::ValidatorOptions options;
    options.SetAllowOffsetTextureOperand(target.nonConstantImageOffsets);
    options.SetFriendlyNames(false);
    if (tools.Validate(words.data(), words.size(), options)) return {};
    return diagnostics.empty() ? std::string("validation failed") : diagnostics;
#else
    static_cast<void>(words);
    static_cast<void>(target);
    return "skipped";
#endif
}

void MakeUnique(std::vector<std::uint32_t>& spirv, std::uint32_t tag) {
    std::size_t cursor = 5;
    while (cursor < spirv.size()) {
        const auto op = spirv[cursor] & 0xffffu;
        if (op != spv::OpCapability && op != spv::OpExtension && op != spv::OpExtInstImport && op != spv::OpMemoryModel && op != spv::OpEntryPoint && op != spv::OpExecutionMode && op != spv::OpExecutionModeId) break;
        cursor += spirv[cursor] >> 16u;
    }
    char text[16] = {};
    std::snprintf(text, sizeof(text), "replay%08x", tag);
    std::vector<std::uint32_t> instruction{(5u << 16u) | spv::OpSourceExtension, 0u, 0u, 0u, 0u};
    std::memcpy(&instruction[1], text, 16);
    spirv.insert(spirv.begin() + static_cast<std::ptrdiff_t>(cursor), instruction.begin(), instruction.end());
}

std::string JsonValue(const std::string& value) {
    if (value == "true" || value == "false") return value;
    char* end = nullptr;
    static_cast<void>(std::strtod(value.c_str(), &end));
    const bool finite = !value.empty() && end != value.c_str() && *end == '\0' && value.find_first_of("nN") == std::string::npos;
    return finite ? value : Quote(value);
}

std::string StatisticsJson(const std::vector<AgcDriver::PipelineExecutableStatistics>& executables) {
    std::ostringstream text;
    text << '[';
    for (std::size_t index = 0; index < executables.size(); ++index) {
        const auto& executable = executables[index];
        text << (index != 0 ? "," : "") << "{\"name\":" << Quote(executable.name) << ",\"stages\":" << executable.stages << ",\"subgroup\":" << executable.subgroupSize << ",\"values\":{";
        for (std::size_t value = 0; value < executable.statistics.size(); ++value) text << (value != 0 ? "," : "") << Quote(executable.statistics[value].name) << ':' << JsonValue(executable.statistics[value].value);
        text << "}}";
    }
    text << ']';
    return text.str();
}

struct Row {
    std::string text;
    bool failed = false;
    std::uint64_t address = 0;
    std::string spirv;
    std::string identity;
};

struct ProgramIdentities {
    std::size_t recipes = 0;
    std::size_t failed = 0;
    std::set<std::string> spirv;
    std::set<std::string> identities;
};

void RequestGenericCompute() {
#ifdef _WIN32
    if (_putenv_s("APS5_GENERIC_COMPUTE", "1") != 0) throw std::runtime_error("cannot set APS5_GENERIC_COMPUTE");
#else
    if (setenv("APS5_GENERIC_COMPUTE", "1", 1) != 0) throw std::runtime_error("cannot set APS5_GENERIC_COMPUTE");
#endif
    if (!ShaderRecompiler::GenericComputeRequested()) throw std::runtime_error("--generic: the recompiler did not take APS5_GENERIC_COMPUTE=1");
}

std::string ProgramText(std::uint64_t address) {
    char text[24];
    std::snprintf(text, sizeof(text), "0x%llx", static_cast<unsigned long long>(address));
    return text;
}

std::string JsonList(const std::set<std::string>& values) {
    std::string text = "[";
    for (const auto& value : values) text += (text.size() > 1 ? "," : "") + Quote(value);
    return text + "]";
}

Row ReplayOne(const AgcDriver::VulkanDevice& targetDevice, AgcDriver::VulkanDevice& device, const Options& options, const std::filesystem::path& path, std::uint32_t tag) {
    std::ostringstream row;
    row << std::fixed << std::setprecision(1) << "{\"recipe\":" << Quote(path.filename().string());
    bool failed = false;
    std::uint64_t address = 0;
    std::string spirvText;
    std::string identityText;
    std::string phase = "read";
    try {
        const auto bytes = ReadFile(path);
        AgcDriver::ComputeAhead::Recipe recipe;
        if (!AgcDriver::ComputeAhead::DecodeRecipe(bytes, recipe)) throw std::runtime_error("undecodable recipe");
        address = recipe.header.address;
        row << ",\"recorded_words\":" << recipe.header.words << ",\"address\":" << recipe.header.address;
        phase = "deserialize";
        const auto deserialized = ShaderRecompiler::RequestSerializer{}.Deserialize(recipe.text);
        auto request = deserialized.request;
        const auto wave = request.context.waveSize;
        request.target = targetDevice.ComputeTarget(wave, 0, request.shader.code);
        const auto target = request.target;
        phase = "recompile";
        const auto started = std::chrono::steady_clock::now();
        const auto result = AgcDriver::ComputeAhead::MaterializeRequest(request);
        const auto recompileMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        if (result == nullptr) throw std::runtime_error("the recompiler returned no result");
        const auto words = result->spirv.Words();
        const auto identity = AgcDriver::Graphics::DescribedPipelineIdentity(*result);
        const auto content = result->spirv.ContentHash();
        spirvText = Hex(content.high, content.low);
        identityText = Hex(identity.high, identity.low);
        const auto shape = Measure(words);
        const bool twoLane = wave == 64u && result->hostSubgroupSize == 32u && !result->fullSubgroups;
        row << ",\"code_hash\":\"" << Hex(0, AgcDriver::VulkanDevice::GenericProgramHash(request.shader.code)) << "\"";
        row << ",\"wave\":" << wave << ",\"host_subgroup\":" << result->hostSubgroupSize << ",\"two_lane\":" << (twoLane ? "true" : "false")
            << ",\"words\":" << words.size() << ",\"functions\":" << shape.functions << ",\"blocks\":" << shape.blocks << ",\"main_blocks\":" << shape.entryBlocks
            << ",\"calls\":" << shape.calls << ",\"dont_inline\":" << shape.dontInline << ",\"bda_dont_inline\":[";
        for (std::size_t index = 0; index < shape.bdaDontInline.size(); ++index) row << (index != 0 ? "," : "") << Quote(shape.bdaDontInline[index]);
        row << "],\"hazard_27811\":" << (twoLane && !shape.bdaDontInline.empty() ? "true" : "false")
            << ",\"identity\":" << Quote(identityText) << ",\"spirv_hash\":" << Quote(spirvText) << ",\"generic\":" << (target.genericCompute ? "true" : "false");
        if (recipe.header.sourceVersion == ShaderRecompiler::ShaderDiskCache::SourceVersion()) row << ",\"identity_matches_recording\":" << (identity.low == recipe.header.identityLow && identity.high == recipe.header.identityHigh ? "true" : "false");
        else row << ",\"identity_matches_recording\":null";
        row << ",\"recompile_ms\":" << recompileMs;
        if (!options.spirvDirectory.empty()) {
            std::ofstream file(options.spirvDirectory / (path.stem().string() + ".spv"), std::ios::binary | std::ios::trunc);
            file.write(reinterpret_cast<const char*>(words.data()), static_cast<std::streamsize>(words.size_bytes()));
        }
        if (options.validate) {
            phase = "validate";
            const auto validationStarted = std::chrono::steady_clock::now();
            const auto diagnostics = Validate(words, target);
            const auto validateMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - validationStarted).count();
            if (diagnostics == "skipped") row << ",\"spirv_val\":\"skipped\"";
            else if (diagnostics.empty()) row << ",\"spirv_val\":\"pass\",\"validate_ms\":" << validateMs;
            else {
                failed = true;
                row << ",\"spirv_val\":\"fail\",\"validate_ms\":" << validateMs << ",\"spirv_val_error\":" << Quote(diagnostics);
            }
        } else {
            row << ",\"spirv_val\":\"skipped\"";
        }
        if (options.pipelines) {
            phase = "pipeline";
            auto capture = device.DescribeComputePipeline(*result);
            if (options.disableOptimization) capture.flags |= VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT;
            MakeUnique(capture.spirv, tag);
            const auto replay = device.ReplayComputePipeline(capture, {}, false);
            row << ",\"pipeline_flags\":" << capture.flags << ",\"optimization_disabled\":" << ((capture.flags & VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT) != 0 ? "true" : "false");
            row << ",\"module_ms\":" << replay.moduleMilliseconds << ",\"pipeline_ms\":" << replay.pipelineMilliseconds;
            if (!replay.statistics.empty()) row << ",\"pipeline_stats\":" << StatisticsJson(replay.statistics);
        }
    } catch (const std::exception& error) {
        failed = true;
        row << ",\"failed_phase\":" << Quote(phase) << ",\"error\":" << Quote(std::string(error.what()).substr(0, 2000));
    }
    row << "}";
    return {row.str(), failed, address, std::move(spirvText), std::move(identityText)};
}

}

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << "agc_recipe_replay [--threads N] [--seed S] [--output FILE.jsonl] [--write-spirv DIR] [--program ADDRESS]... [--per-program N] [--deadline-s S] [--no-pipeline] [--no-validate] [--compile-only-target] [--disable-optimization] [--generic] RECIPE.ahead|DIRECTORY...\n"
                     "Recompiles compute-ahead recipes with this build's recompiler (no game), measures the SPIR-V\n"
                     "(words, functions, blocks of the entry point, DontInline BDA helpers), validates it with spirv-val\n"
                     "when the tool was built with SPIRV-Tools, and times vkCreateComputePipelines on a module made\n"
                     "unique per run so no driver cache serves it. Prints one JSON object per recipe, then a summary.\n"
                     "The recompile targets a headless device that ran the float-control probes, as the game's device\n"
                     "does; --compile-only-target uses the unprobed compile-only device instead.\n"
                     "Set ANYPS5_NO_SHADER_CACHE=1 so the recompiler's disk cache does not serve the recompile.\n"
                     "--program keeps only the recipes recorded for that program address (0x prefix for hex; repeatable);\n"
                     "the summary lists requested programs that have no recipe. With APS5_PIPELINE_STATS=1 each row\n"
                     "carries the driver's pipeline executable statistics (VK_KHR_pipeline_executable_properties), such\n"
                     "as register counts, spills and occupancy, as pipeline_stats. The summary echoes APS5_DIRECT_BDA,\n"
                     "which the recompiler reads once per process, so compare its settings in separate runs.\n"
                     "--per-program keeps at most N recipes of each program address (in file name order); a program's\n"
                     "variants can be dozens of recipes whose driver compiles take tens of seconds each. --deadline-s\n"
                     "starts no recipe after S seconds; the summary counts the recipes it skipped. A line on stderr\n"
                     "names each recipe as it starts. --disable-optimization creates every pipeline with\n"
                     "VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT, as APS5_UNOPTIMIZED_COMPUTE_WORDS does for programs at\n"
                     "least that many words long; each row prints the pipeline_flags it was created with.\n"
                     "--generic sets APS5_GENERIC_COMPUTE=1 before the recompiler starts, so every recipe is built in the\n"
                     "generic compute mode; each row carries spirv_hash next to identity, and after the recipes one\n"
                     "{\"program\":...} line per program address lists the distinct SPIR-V hashes and pipeline identities\n"
                     "its recipes built. The summary counts the programs with more than one SPIR-V hash as\n"
                     "generic_multiple_spirv, and the exit code is 2 when it is not 0.\n";
        return 0;
    }
    try {
        const auto options = Parse(argc, argv);
        if (options.generic) RequestGenericCompute();
        std::set<std::uint64_t> missing;
        const auto recipes = SelectPrograms(Recipes(options.sources), options.programs, options.perProgram, missing);
        if (recipes.empty() && missing.empty()) throw std::runtime_error("no .ahead recipes found");
        const unsigned threads = options.threads != 0 ? options.threads : std::max(1u, std::min<unsigned>(static_cast<unsigned>(recipes.size()), std::max(1u, std::thread::hardware_concurrency() / 2u)));
        if (!options.spirvDirectory.empty()) std::filesystem::create_directories(options.spirvDirectory);
        std::ofstream output;
        if (!options.output.empty()) {
            output.open(options.output, std::ios::binary);
            if (!output) throw std::runtime_error("cannot write " + options.output.string());
        }
        AgcDriver::VulkanDevice device(AgcDriver::VulkanDevice::CompileOnly{});
        std::unique_ptr<AgcDriver::VulkanDevice> probed;
        if (options.probedTarget) probed = std::make_unique<AgcDriver::VulkanDevice>();
        const auto& targetDevice = probed != nullptr ? *probed : device;
        std::mutex mutex;
        std::atomic<std::size_t> next{0};
        std::atomic<unsigned> failures{0};
        std::atomic<std::size_t> skipped{0};
        std::map<std::uint64_t, ProgramIdentities> programs;
        if (ShaderRecompiler::RuntimeBufferDescriptors::LearnedRequested()) {
            const auto learning = std::chrono::steady_clock::now();
            std::atomic<std::size_t> learnedNext{0};
            std::atomic<std::size_t> learnedFailures{0};
            std::vector<std::thread> learners;
            for (unsigned index = 0; index < threads; ++index) {
                learners.emplace_back([&] {
                    for (;;) {
                        const auto job = learnedNext.fetch_add(1);
                        if (job >= recipes.size()) return;
                        try {
                            AgcDriver::ComputeAhead::Recipe recipe;
                            if (!AgcDriver::ComputeAhead::DecodeRecipe(ReadFile(recipes[job]), recipe)) throw std::runtime_error("undecodable recipe");
                            AgcDriver::ComputeAhead::LearnRecipe(targetDevice, recipe);
                        } catch (const std::exception&) {
                            learnedFailures.fetch_add(1);
                        }
                    }
                });
            }
            for (auto& learner : learners) learner.join();
            std::cerr << "[recipe-replay] learned run-time buffer fields from " << recipes.size() << " recipes (" << learnedFailures.load() << " could not be captured) in " << std::chrono::duration<double>(std::chrono::steady_clock::now() - learning).count() << " s\n" << std::flush;
        }
        const auto started = std::chrono::steady_clock::now();
        std::vector<std::thread> workers;
        for (unsigned index = 0; index < threads; ++index) {
            workers.emplace_back([&] {
                for (;;) {
                    const auto job = next.fetch_add(1);
                    if (job >= recipes.size()) return;
                    if (options.deadlineSeconds != 0 && std::chrono::steady_clock::now() - started >= std::chrono::seconds(options.deadlineSeconds)) {
                        skipped.fetch_add(1);
                        continue;
                    }
                    {
                        std::lock_guard lock(mutex);
                        std::cerr << "[recipe-replay] " << (job + 1u) << '/' << recipes.size() << ' ' << recipes[job].filename().string() << " at " << std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - started).count() << " s\n" << std::flush;
                    }
                    const auto row = ReplayOne(targetDevice, device, options, recipes[job], options.seed * 2654435761u + static_cast<std::uint32_t>(job) + 1u);
                    if (row.failed) failures.fetch_add(1);
                    std::lock_guard lock(mutex);
                    auto& program = programs[row.address];
                    ++program.recipes;
                    if (row.failed) ++program.failed;
                    if (!row.spirv.empty()) program.spirv.insert(row.spirv);
                    if (!row.identity.empty()) program.identities.insert(row.identity);
                    std::cout << row.text << '\n' << std::flush;
                    if (output) output << row.text << '\n' << std::flush;
                }
            });
        }
        for (auto& worker : workers) worker.join();
        const auto wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        std::size_t multipleSpirv = 0;
        if (options.generic) {
            for (const auto& [address, program] : programs) {
                if (program.spirv.size() > 1u) ++multipleSpirv;
                const auto line = "{\"program\":" + Quote(ProgramText(address)) + ",\"recipes\":" + std::to_string(program.recipes) + ",\"failed\":" + std::to_string(program.failed) + ",\"spirv_count\":" + std::to_string(program.spirv.size()) + ",\"identity_count\":" + std::to_string(program.identities.size()) + ",\"spirv\":" + JsonList(program.spirv) + ",\"identities\":" + JsonList(program.identities) + "}";
                std::cout << line << '\n';
                if (output) output << line << '\n';
            }
        }
        std::ostringstream summary;
        summary << std::fixed << std::setprecision(1) << "{\"summary\":true,\"recipes\":" << recipes.size() << ",\"skipped\":" << skipped.load() << ",\"failed\":" << failures.load() << ",\"threads\":" << threads << ",\"wall_s\":" << wall
                << ",\"target\":" << (options.probedTarget ? "\"probed\"" : "\"compile-only\"") << ",\"validator\":" << (ANYPS5_RECIPE_REPLAY_VALIDATOR ? "true" : "false") << ",\"source_version\":" << ShaderRecompiler::ShaderDiskCache::SourceVersion();
        const char* directBda = std::getenv("APS5_DIRECT_BDA");
        summary << ",\"direct_bda\":" << (directBda != nullptr ? Quote(directBda) : std::string("null")) << ",\"generic\":" << (options.generic ? "true" : "false");
        if (options.generic) summary << ",\"generic_programs\":" << programs.size() << ",\"generic_multiple_spirv\":" << multipleSpirv;
        summary << ",\"missing_programs\":[";
        std::size_t listed = 0;
        for (const auto program : missing) {
            char text[24];
            std::snprintf(text, sizeof(text), "\"0x%llx\"", static_cast<unsigned long long>(program));
            summary << (listed++ != 0 ? "," : "") << text;
        }
        summary << "]}";
        std::cout << summary.str() << '\n';
        if (output) output << summary.str() << '\n';
        return failures.load() == 0 && missing.empty() && skipped.load() == 0 && multipleSpirv == 0u ? 0 : 2;
    } catch (const std::exception& error) {
        std::cerr << "recipe replay: " << error.what() << '\n';
        return 1;
    }
}
