#include "prx/libSceAgcDriver/Execution/include/ComputeAhead.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Draw.hpp"
#include "prx/libSceAgcDriver/Graphics/include/PipelineJournal.hpp"
#include "ShaderDiskCache.hpp"
#include "ControlFlow/RequestSerializer.hpp"
#include "RdnaDecoder/RdnaInstructionDecoder.hpp"
#include "Optimization/ResourceProgram.hpp"
#include "ShaderCacheDirectory.hpp"
#include "VulkanTestDevice.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using AgcDriver::Graphics::Require;
namespace Ahead = AgcDriver::ComputeAhead;

alignas(256) constexpr std::array<std::uint32_t, 7> Store{0xd7460000u, 0x04010c04u, 0x7e0202ffu, 0x12345678u, 0xe0702000u, 0x80000100u, 0xbf810000u};
constexpr std::uint32_t StoredFormat = 0x00014204u;
constexpr std::uint32_t Untouched = 0xcafebabeu;
alignas(256) std::array<std::uint32_t, 64> FirstOutput{};
alignas(256) std::array<std::uint32_t, 128> SecondOutput{};

alignas(256) constexpr std::array<std::uint32_t, 64> Caller{
    0x7e020280u, 0xbe940383u, 0xbe8e0300u, 0xbe8f0301u, 0xbe8e210eu, 0xbe8e0302u, 0xbe8f0303u, 0xbe8e210eu,
    0x80948114u, 0xbf078014u, 0xbf85fff7u, 0x34040082u, 0xe0701000u, 0x80010102u, 0xbf810000u, 0xbf9f0000u,
    0x30306c73u, 0x00000040u, 0x00000008u};
alignas(256) constexpr std::array<std::uint32_t, 2> AddFive{0x4a020285u, 0xbe80200eu};
alignas(256) constexpr std::array<std::uint32_t, 2> AddSixtyFour{0x4a0202c0u, 0xbe80200eu};
alignas(256) std::array<std::uint32_t, 64> LinkedOutput{};

void Submit(std::vector<std::uint32_t> words, std::uintptr_t output, std::size_t bytes) {
    Packet packet{words.data(), static_cast<std::uint32_t>(words.size()), 0, {}};
    AgcDriver::Submit(&packet, 0);
    AgcDriverWaitIdle_nid_postfix();
    AgcDriver::GuestMemory::FlushGpuWrites(output, bytes);
}

template<std::size_t Count>
void DispatchStore(std::array<std::uint32_t, Count>& output) {
    output.fill(Untouched);
    const auto address = reinterpret_cast<std::uintptr_t>(output.data());
    const std::array<std::uint32_t, 4> data{static_cast<std::uint32_t>(address), static_cast<std::uint32_t>((address >> 32u) & 0xffffu) | (4u << 16u), static_cast<std::uint32_t>(output.size()), StoredFormat};
    const auto program = reinterpret_cast<std::uintptr_t>(Store.data());
    Submit({0xc0037600u, 0x207, 64, 1, 1,
            0xc0027600u, 0x20c, static_cast<std::uint32_t>(program >> 8u), static_cast<std::uint32_t>(program >> 40u),
            0xc0017600u, 0x213, (4u << 1u) | (1u << 7u),
            0xc0047600u, 0x240, data[0], data[1], data[2], data[3],
            0xc0031500u, static_cast<std::uint32_t>(Count / 64u), 1, 1, 0x41u},
           address, sizeof(output));
    for (const auto word : output) Require(word == 0x12345678u, "the generic store dispatch did not run");
}

void DispatchLinked() {
    LinkedOutput.fill(Untouched);
    const auto first = reinterpret_cast<std::uintptr_t>(AddFive.data());
    const auto second = reinterpret_cast<std::uintptr_t>(AddSixtyFour.data());
    const auto output = reinterpret_cast<std::uintptr_t>(LinkedOutput.data());
    const std::array<std::uint32_t, 8> data{static_cast<std::uint32_t>(first), static_cast<std::uint32_t>(first >> 32u), static_cast<std::uint32_t>(second), static_cast<std::uint32_t>(second >> 32u),
        static_cast<std::uint32_t>(output), static_cast<std::uint32_t>((output >> 32u) & 0xffffu), static_cast<std::uint32_t>(sizeof(LinkedOutput)), 0x31016facu};
    const auto program = reinterpret_cast<std::uintptr_t>(Caller.data());
    std::vector<std::uint32_t> words{0xc0037600u, 0x207, 64, 1, 1,
                                     0xc0027600u, 0x20c, static_cast<std::uint32_t>(program >> 8u), static_cast<std::uint32_t>(program >> 40u),
                                     0xc0017600u, 0x213, static_cast<std::uint32_t>(data.size()) << 1u,
                                     0xc0087600u, 0x240};
    words.insert(words.end(), data.begin(), data.end());
    words.insert(words.end(), {0xc0031500u, 1, 1, 1, 0x41u});
    Submit(std::move(words), output, sizeof(LinkedOutput));
    for (const auto word : LinkedOutput) Require(word == 3u * (5u + 64u), "the generic linked dispatch computed " + std::to_string(word));
}

Ahead::RecipeHeader Header(std::uint64_t version, std::uint64_t runId, std::uint64_t address, std::uint64_t words, ShaderRecompiler::PipelineIdentity identity) {
    Ahead::RecipeHeader header;
    header.sourceVersion = version;
    header.runId = runId;
    header.address = address;
    header.words = words;
    header.identityLow = identity.low;
    header.identityHigh = identity.high;
    return header;
}

void WriteRecipe(const std::filesystem::path& directory, const std::string& name, const Ahead::RecipeHeader& header, const std::string& text) {
    std::filesystem::create_directories(directory);
    const auto bytes = Ahead::EncodeRecipe(header, text);
    std::ofstream file(directory / (name + ".ahead"), std::ios::binary);
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

Ahead::Recipe ReadRecipe(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    std::vector<std::byte> bytes(static_cast<std::size_t>(file.tellg()));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    Ahead::Recipe recipe;
    Require(Ahead::DecodeRecipe(bytes, recipe), "the recipe " + path.string() + " did not decode");
    return recipe;
}

std::string Names(const Ahead::ProgramPlan& plan) {
    std::vector<std::string> names;
    for (const auto& source : plan.sources) names.push_back(source.name);
    std::ranges::sort(names);
    std::string text;
    for (const auto& name : names) text += name + " ";
    return text;
}

void CheckPlan(const std::filesystem::path& base) {
    const auto directory = base / "plan";
    const auto programs = Ahead::ProgramDirectory(directory);
    constexpr std::uint64_t Current = 0x77;
    constexpr std::uint64_t Older = 0x66;
    constexpr std::uint64_t Oldest = 0x55;
    WriteRecipe(directory, "s1", Header(Older, 1, 0xa000, 100, {101, 1}), "s1");
    WriteRecipe(directory, "s2", Header(Older, 2, 0xa000, 120, {102, 1}), "s2");
    WriteRecipe(directory, "s3", Header(Older, 2, 0xb000, 130, {103, 1}), "s3");
    WriteRecipe(directory, "s4", Header(Older, 3, 0xc000, 140, {104, 1}), "s4");
    const auto stem = [](std::uint64_t code, ShaderRecompiler::PipelineIdentity identity) { return Ahead::ProgramStem(code, identity); };
    const auto current = stem(0x11, {5, 6});
    const auto replaced = stem(0x11, {7, 8});
    const auto keptFirst = stem(0x22, {9, 10});
    const auto keptSecond = stem(0x22, {11, 12});
    const auto replacedOldest = stem(0x22, {13, 14});
    WriteRecipe(programs, current, Header(Current, 4, 0xc000, 200, {5, 6}), "p1");
    WriteRecipe(programs, replaced, Header(Older, 9, 0xc000, 210, {7, 8}), "p2");
    WriteRecipe(programs, keptFirst, Header(Older, 8, 0xd000, 220, {9, 10}), "p3");
    WriteRecipe(programs, keptSecond, Header(Older, 8, 0xd000, 230, {11, 12}), "p4");
    WriteRecipe(programs, replacedOldest, Header(Oldest, 2, 0xd000, 240, {13, 14}), "p5");
    WriteRecipe(programs, "not-a-program", Header(Current, 4, 0xe000, 250, {15, 16}), "p6");
    Require(Ahead::ProgramStemCodeKey(current) == 0x11u, "a program stem did not give back its code key");
    Require(!Ahead::ProgramStemCodeKey("not-a-program") && !Ahead::ProgramStemCodeKey(current.substr(1)), "a name that is not a program stem gave a code key");
    Require(Ahead::IsProgramRecipe(programs / (current + ".ahead")) && !Ahead::IsProgramRecipe(directory / "s1.ahead") && !Ahead::IsProgramRecipe(programs / "not-a-program.ahead"), "program recipes were not told from snapshot recipes");
    const auto plan = Ahead::PlanPrograms(directory, Current);
    std::vector<std::string> wanted{"programs/" + current, "programs/" + keptFirst, "programs/" + keptSecond, "s2", "s3"};
    std::ranges::sort(wanted);
    std::string expected;
    for (const auto& name : wanted) expected += name + " ";
    Require(Names(plan) == expected, "the plan holds " + Names(plan) + "instead of " + expected);
    Require(plan.programRecipes == 3 && plan.derived == 2 && plan.snapshotRecipes == 3 && plan.coveredSnapshots == 1, "the plan counted " + std::to_string(plan.programRecipes) + " program recipes, " + std::to_string(plan.derived) + " derived of " + std::to_string(plan.snapshotRecipes) + " snapshot recipes and " + std::to_string(plan.coveredSnapshots) + " covered ones");
    std::set<std::string> superseded;
    for (const auto& path : plan.superseded) superseded.insert(path.stem().string());
    Require(superseded == std::set<std::string>{replaced, replacedOldest}, "the plan did not supersede exactly the program recipes of older recompilers whose code another recipe covers");
    const auto two = std::ranges::count_if(plan.sources, [](const Ahead::ProgramSource& source) { return source.file.header.address == 0xa000; });
    Require(two == 1, "two snapshot recipes of one program address gave " + std::to_string(two) + " program sources");
    const auto keep = Ahead::ProgramJournalFilter(directory, Current);
    Require(keep({5, 6}) && !keep({9, 10}) && !keep({101, 1}), "the journal filter does not keep exactly the generic pipelines of this recompiler's program recipes");
}

std::uint64_t RelocatedHeaderKey(std::uint64_t headerAddress) {
    static const std::array<std::uint32_t, 2> code{0xbf810000u, 0xbf810000u};
    std::array<std::uint64_t, 4> header{0x18343332ull, headerAddress + 0x10u, reinterpret_cast<std::uintptr_t>(code.data()), headerAddress + 0x20u};
    static const std::array<std::uint32_t, 2> userData{};
    const ShaderRecompiler::ShaderComputeStageInfo compute{{32, 1, 1}, 0u, {false, false, false}, false, 1};
    const ShaderRecompiler::RecompileRequest request{
        {ShaderRecompiler::ShaderStage::Compute, reinterpret_cast<std::uintptr_t>(code.data()), code, headerAddress, std::as_bytes(std::span(header))},
        {32, 0, userData, compute, std::nullopt, std::nullopt, {}},
        {},
        {0, 0, 0, 128}
    };
    return Ahead::ProgramCodeKey(request);
}

void CheckStableKeys(const std::filesystem::path& base) {
    const bool stable = Ahead::StableProgramKeys();
    const bool same = RelocatedHeaderKey(0x1015e758a0ull) == RelocatedHeaderKey(0x1015e80410ull);
    Require(same == stable, stable ? "with APS5_COMPUTE_AHEAD_STABLE_KEYS a header moved to another address changed the program code key" : "without APS5_COMPUTE_AHEAD_STABLE_KEYS a moved header kept the program code key");
    const auto directory = base / "duplicates";
    const auto programs = Ahead::ProgramDirectory(directory);
    constexpr std::uint64_t Current = 0x77;
    const auto first = Ahead::ProgramStem(0x31, {21, 22});
    const auto second = Ahead::ProgramStem(0x32, {21, 22});
    const auto third = Ahead::ProgramStem(0x33, {23, 24});
    WriteRecipe(programs, first, Header(Current, 5, 0xf000, 300, {21, 22}), "d1");
    WriteRecipe(programs, second, Header(Current, 6, 0xf000, 300, {21, 22}), "d2");
    WriteRecipe(programs, third, Header(Current, 6, 0xf000, 310, {23, 24}), "d3");
    const auto plan = Ahead::PlanPrograms(directory, Current);
    if (!stable) {
        Require(plan.sources.size() == 3 && plan.duplicates.empty(), "without APS5_COMPUTE_AHEAD_STABLE_KEYS the plan dropped program recipes of one address and pipeline");
        return;
    }
    Require(plan.sources.size() == 2 && plan.programRecipes == 2, "the plan kept " + std::to_string(plan.sources.size()) + " program sources, not one per program address and generic pipeline");
    Require(plan.duplicates.size() == 1 && plan.duplicates.front().stem().string() == first, "the plan did not leave out exactly the older recipe of a duplicated program and pipeline");
    Require(std::filesystem::exists(programs / (first + ".ahead")), "the plan deleted a duplicate program recipe");
    const auto kept = std::ranges::count_if(plan.sources, [&](const Ahead::ProgramSource& source) { return source.name == "programs/" + second; });
    Require(kept == 1, "the plan did not keep the newest recipe of a duplicated program and pipeline");
}

std::vector<Ahead::RecipeFile> ProgramFiles(const std::filesystem::path& recipes) {
    auto files = Ahead::ListRecipes(Ahead::ProgramDirectory(recipes));
    std::erase_if(files, [](const Ahead::RecipeFile& file) { return !Ahead::IsProgramRecipe(file.path); });
    return files;
}

Ahead::Settings ReplaySettings() {
    Ahead::Settings settings;
    settings.threads = 2;
    settings.budgetBytes = 1ull << 30u;
    settings.carryover = false;
    return settings;
}

void CheckRecordedPrograms(const std::filesystem::path& recipes) {
    const auto programs = ProgramFiles(recipes);
    Require(programs.size() == 2, "two dispatches of one program with different data and a second program recorded " + std::to_string(programs.size()) + " program recipes, not 2");
    Require(Ahead::ListRecipes(recipes).empty(), "APS5_GENERIC_COMPUTE still recorded snapshot recipes");
    std::set<std::uint64_t> addresses;
    for (const auto& file : programs) {
        Require(file.header.sourceVersion == ShaderRecompiler::ShaderDiskCache::SourceVersion() && file.header.identityLow != 0, "a program recipe lacks the source version or identity");
        addresses.insert(file.header.address);
    }
    Require(addresses.size() == 2, "the program recipes do not name two program addresses");
}

void CheckReplays(const std::filesystem::path& base, const std::filesystem::path& recipes) {
    const auto programs = ProgramFiles(recipes);
    {
        const auto device = OpenVulkanTestDevice();
        if (!device) return;
        const auto replay = Ahead::StartReplay(*device, ReplaySettings(), recipes, false);
        Require(replay != nullptr, "no replay started over the program recipes");
        replay->Wait();
        const auto counters = replay->Counters();
        Require(counters.programs == 2 && counters.built == 2 && counters.duplicates == 0 && counters.failed == 0, "the replay of 2 program recipes planned " + std::to_string(counters.programs) + " programs and built " + std::to_string(counters.built) + ", " + std::to_string(counters.duplicates) + " duplicates, " + std::to_string(counters.failed) + " failed");
        Require(counters.identityMatched == 2 && counters.identityDiffered == 0, "a program recipe did not rebuild the generic pipeline the dispatch recorded");
        Require(device->ComputePipelinesCreated() == 2, "the replay created " + std::to_string(device->ComputePipelinesCreated()) + " pipelines for 2 programs");
    }
    const auto derived = base / "derived";
    const auto store = std::ranges::find_if(programs, [](const Ahead::RecipeFile& file) { return file.header.address == reinterpret_cast<std::uintptr_t>(Store.data()); });
    const auto linked = std::ranges::find_if(programs, [](const Ahead::RecipeFile& file) { return file.header.address == reinterpret_cast<std::uintptr_t>(Caller.data()); });
    Require(store != programs.end() && linked != programs.end(), "the program recipes do not name the dispatched programs");
    const auto storeRecipe = ReadRecipe(store->path);
    const auto linkedRecipe = ReadRecipe(linked->path);
    WriteRecipe(derived, "x1", Header(storeRecipe.header.sourceVersion ^ 1u, 1, 0x111000, 10, {1, 2}), storeRecipe.text);
    WriteRecipe(derived, "x2", Header(storeRecipe.header.sourceVersion ^ 1u, 2, 0x222000, 10, {3, 4}), storeRecipe.text);
    WriteRecipe(derived, "x3", Header(storeRecipe.header.sourceVersion ^ 1u, 3, linkedRecipe.header.address, 10, {5, 6}), linkedRecipe.text);
    const auto plan = Ahead::PlanPrograms(derived, ShaderRecompiler::ShaderDiskCache::SourceVersion());
    Require(plan.derived == 3 && plan.programRecipes == 0, "three snapshot recipes at three addresses did not plan three derived sources");
    for (unsigned pass = 0; pass < 2; ++pass) {
        const auto device = OpenVulkanTestDevice();
        if (!device) return;
        const auto replay = Ahead::StartReplay(*device, ReplaySettings(), derived, false);
        replay->Wait();
        const auto counters = replay->Counters();
        Require(counters.programs == 3 && counters.built == 2 && counters.duplicates == 1 && counters.failed == 0, "pass " + std::to_string(pass) + ": two snapshot recipes of one program and one of another built " + std::to_string(counters.built) + " pipelines with " + std::to_string(counters.duplicates) + " duplicates");
        Require(device->ComputePipelinesCreated() == 2, "pass " + std::to_string(pass) + ": the replay created " + std::to_string(device->ComputePipelinesCreated()) + " pipelines for 2 programs");
        const auto written = ProgramFiles(derived);
        Require(written.size() == 2, "pass " + std::to_string(pass) + ": the derived builds wrote " + std::to_string(written.size()) + " program recipes, not one per program");
        if (pass == 1) Require(counters.programRecipes == 2 && counters.derived == 1, "the second replay did not take the program recipes the first one wrote");
    }
}

}

int PrintRecipeKeys(int argc, char** argv) {
    for (int index = 2; index < argc; ++index) {
        const auto recipe = ReadRecipe(argv[index]);
        const auto deserialized = ShaderRecompiler::RequestSerializer{}.Deserialize(recipe.text);
        std::vector<std::uint64_t> interface;
        ShaderRecompiler::BuildPreparedShaderKey(deserialized.request, interface);
        std::printf("%016llx %s: interface %zu words hash %016llx, code %016llx, header at 0x%llx (%zu bytes) raw %016llx\n", static_cast<unsigned long long>(Ahead::ProgramCodeKey(deserialized.request)), argv[index], interface.size(), static_cast<unsigned long long>(ShaderRecompiler::HashBytes(std::as_bytes(std::span(interface)))), static_cast<unsigned long long>(ShaderRecompiler::HashBytes(std::as_bytes(deserialized.request.shader.code))), static_cast<unsigned long long>(deserialized.request.shader.headerAddress), deserialized.request.shader.header.size(), static_cast<unsigned long long>(ShaderRecompiler::HashBytes(deserialized.request.shader.header)));
        if (argc == 4) {
            for (std::size_t word = 0; word < interface.size(); ++word) std::printf("  interface[%zu] %016llx\n", word, static_cast<unsigned long long>(interface[word]));
        }
    }
    return 0;
}

int DisassembleProgram(char** argv) {
    const auto address = std::stoull(argv[3], nullptr, 16);
    std::optional<Ahead::RecipeFile> newest;
    for (auto& file : Ahead::ListRecipes(argv[2])) {
        if (file.header.address != address) continue;
        if (!newest || file.header.runId > newest->header.runId) newest = std::move(file);
    }
    Require(newest.has_value(), std::string("no recipe in ") + argv[2] + " names the program " + argv[3]);
    const auto recipe = ReadRecipe(newest->path);
    const auto deserialized = ShaderRecompiler::RequestSerializer{}.Deserialize(recipe.text);
    const auto& request = deserialized.request;
    std::printf("recipe %s: code 0x%llx, %zu words, user data base register %u\n", newest->path.string().c_str(), static_cast<unsigned long long>(request.shader.codeAddress), request.shader.code.size(), request.context.userDataBaseRegister);
    for (std::size_t index = 0; index < request.context.userData.size(); ++index) std::printf("user data s%zu = 0x%08x\n", request.context.userDataBaseRegister + index, request.context.userData[index]);
    for (const auto& memory : request.context.memory) std::printf("memory 0x%llx+0x%zx\n", static_cast<unsigned long long>(memory.guestAddress), memory.bytes.size());
    std::fputs(ShaderRecompiler::RdnaProgramToString(ShaderRecompiler::RdnaInstructionDecoder{}.Decode(request.shader.code)).c_str(), stdout);
    return 0;
}

int TrimJournal(char** argv) {
    const std::filesystem::path source(argv[2]);
    const std::filesystem::path target(argv[3]);
    const auto root = target.parent_path() / ("trim-check-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    unsetenv("ANYPS5_NO_SHADER_CACHE");
    unsetenv("APS5_NO_PIPELINE_JOURNAL");
    setenv("ANYPS5_SHADER_CACHE_DIR", root.string().c_str(), 1);
    const auto trim = AgcDriver::Graphics::TrimPipelineJournal(source, target, std::stoull(argv[4]), std::stoull(argv[5]));
    std::printf("source %s: %zu pipeline records, %zu module records, %llu bytes\n", source.string().c_str(), trim.pipelines, trim.modules, static_cast<unsigned long long>(trim.sourceBytes));
    std::printf("target %s: dropped pipeline records %s-%s (%zu) and %zu module records only they needed; kept %zu pipeline and %zu module records, %llu bytes; header and every kept record byte-identical to the source\n", target.string().c_str(), argv[4], argv[5], trim.droppedPipelines, trim.droppedModules, trim.pipelines - trim.droppedPipelines, trim.modules - trim.droppedModules, static_cast<unsigned long long>(trim.targetBytes));
    const auto directory = ShaderRecompiler::ShaderDiskCache::EntryDirectory();
    Require(!directory.empty() && directory.string().starts_with(root.string()), "journal trim check: the cache directory is not the check directory");
    std::filesystem::create_directories(directory);
    std::filesystem::create_hard_link(target, directory / "pipelines.journal");
    const auto loaded = AgcDriver::Graphics::LoadPipelineJournalCounts(trim.device);
    std::error_code removed;
    std::filesystem::remove_all(root, removed);
    std::printf("driver load of the target: %zu pipelines, %zu modules, %llu of %llu bytes valid, header %s, %llu records dropped\n", loaded.pipelines, loaded.modules, static_cast<unsigned long long>(loaded.validBytes), static_cast<unsigned long long>(loaded.bytes), loaded.headerValid ? "valid" : "INVALID", static_cast<unsigned long long>(loaded.dropped));
    Require(loaded.headerValid && loaded.dropped == 0 && loaded.validBytes == trim.targetBytes && loaded.bytes == trim.targetBytes, "journal trim check: the driver does not load the whole target");
    return 0;
}

int main(int argc, char** argv) {
    try {
        if (argc > 2 && std::string_view(argv[1]) == "--keys") return PrintRecipeKeys(argc, argv);
        if (argc == 6 && std::string_view(argv[1]) == "--trim-journal") return TrimJournal(argv);
        if (argc == 4 && std::string_view(argv[1]) == "--disasm") return DisassembleProgram(argv);
        const auto base = std::filesystem::temp_directory_path() / ("aps5-generic-programs-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(base);
        unsetenv("ANYPS5_NO_SHADER_CACHE");
        setenv("ANYPS5_SHADER_CACHE_DIR", (base / "cache").string().c_str(), 1);
        CheckPlan(base);
        CheckStableKeys(base);
        if (!Ahead::GenericPrograms()) {
            std::error_code removed;
            std::filesystem::remove_all(base, removed);
            std::puts("generic program plan tests passed; recording and replay need APS5_GENERIC_COMPUTE=1");
            return 0;
        }
        {
            const auto device = OpenVulkanTestDevice();
            if (!device) return VulkanTestSkipped;
        }
        setenv("APS5_COMPUTE_AHEAD_THREADS", "2", 1);
        const auto recipes = Ahead::Directory();
        Require(!recipes.empty(), "the shader cache is not enabled for the recipe directory");
        DispatchStore(FirstOutput);
        DispatchStore(SecondOutput);
        DispatchLinked();
        Ahead::Flush();
        CheckRecordedPrograms(recipes);
        AgcDriverShutdown_nid_postfix();
        CheckReplays(base, recipes);
        std::error_code removed;
        std::filesystem::remove_all(base, removed);
        std::puts("generic program tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        try {
            AgcDriverShutdown_nid_postfix();
        } catch (const std::exception&) {
        }
        return 1;
    }
}
