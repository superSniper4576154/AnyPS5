#include "prx/libSceAgcDriver/Execution/include/ComputeAhead.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Draw.hpp"
#include "ShaderDiskCache.hpp"
#include "VulkanTestDevice.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <string>
#include <vector>

namespace {

using AgcDriver::Graphics::Require;
namespace Ahead = AgcDriver::ComputeAhead;

alignas(256) constexpr std::array<std::uint32_t, 7> Store{0xd7460000u, 0x04010c04u, 0x7e0202ffu, 0x12345678u, 0xe0702000u, 0x80000100u, 0xbf810000u};
constexpr std::uint32_t StoredFormat = 0x00014204u;
constexpr std::uint32_t Untouched = 0xcafebabeu;
alignas(256) std::array<std::uint32_t, 64> Output{};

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

void DispatchStore() {
    Output.fill(Untouched);
    const auto address = reinterpret_cast<std::uintptr_t>(Output.data());
    const std::array<std::uint32_t, 4> data{static_cast<std::uint32_t>(address), static_cast<std::uint32_t>((address >> 32u) & 0xffffu) | (4u << 16u), static_cast<std::uint32_t>(Output.size()), StoredFormat};
    const auto program = reinterpret_cast<std::uintptr_t>(Store.data());
    Submit({0xc0037600u, 0x207, 64, 1, 1,
            0xc0027600u, 0x20c, static_cast<std::uint32_t>(program >> 8u), static_cast<std::uint32_t>(program >> 40u),
            0xc0017600u, 0x213, (4u << 1u) | (1u << 7u),
            0xc0047600u, 0x240, data[0], data[1], data[2], data[3],
            0xc0031500u, 1, 1, 1, 0x41u},
           address, sizeof(Output));
    for (const auto word : Output) Require(word == 0x12345678u, "the stored dispatch did not run");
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
    for (const auto word : LinkedOutput) Require(word == 3u * (5u + 64u), "the linked dispatch computed " + std::to_string(word));
}

AgcDriver::ComputeAhead::RecipeHeader Header(std::uint64_t runId, std::uint64_t sequence, std::uint64_t words) {
    Ahead::RecipeHeader header;
    header.runId = runId;
    header.sequence = sequence;
    header.words = words;
    header.address = 0x1000 + sequence;
    header.sourceVersion = 7;
    header.identityLow = runId * 1000u + sequence + 1u;
    header.identityHigh = 1;
    return header;
}

void WriteRecipe(const std::filesystem::path& directory, const std::string& name, const Ahead::RecipeHeader& header, const std::string& text) {
    const auto bytes = Ahead::EncodeRecipe(header, text);
    std::ofstream file(directory / (name + ".ahead"), std::ios::binary);
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

void CheckCodec() {
    const std::string text(100000, 'x');
    auto header = Header(5, 6, 123456);
    header.identityLow = 11;
    header.identityHigh = 12;
    const auto bytes = Ahead::EncodeRecipe(header, text);
    Ahead::Recipe recipe;
    Require(Ahead::DecodeRecipe(bytes, recipe), "a recipe did not decode");
    Require(recipe.text == text && recipe.header.runId == 5 && recipe.header.sequence == 6 && recipe.header.words == 123456 && recipe.header.identityLow == 11 && recipe.header.identityHigh == 12 && recipe.header.sourceVersion == 7, "a recipe did not round-trip");
    Require(bytes.size() < text.size() / 10, "a recipe is not compressed");
    auto corrupt = bytes;
    corrupt[corrupt.size() - 3] ^= std::byte{0x5a};
    Require(!Ahead::DecodeRecipe(corrupt, recipe), "a recipe with a damaged payload decoded");
    auto truncated = bytes;
    truncated.resize(truncated.size() - 1);
    Require(!Ahead::DecodeRecipe(truncated, recipe), "a truncated recipe decoded");
    auto wrongMagic = bytes;
    wrongMagic[0] ^= std::byte{1};
    Require(!Ahead::DecodeRecipe(wrongMagic, recipe), "a recipe with another magic decoded");
    Require(!Ahead::DecodeRecipe(std::span<const std::byte>(bytes).first(10), recipe), "a recipe shorter than its header decoded");
}

void CheckOrderAndPruning(const std::filesystem::path& base) {
    const auto directory = base / "order";
    std::filesystem::create_directories(directory);
    WriteRecipe(directory, "a", Header(10, 0, 500000), "a");
    WriteRecipe(directory, "b", Header(10, 1, 120000), "b");
    WriteRecipe(directory, "c", Header(10, 2, 900000), "c");
    WriteRecipe(directory, "d", Header(20, 0, 150000), "d");
    WriteRecipe(directory, "e", Header(20, 1, 130000), "e");
    WriteRecipe(directory, "f", Header(5, 0, 400000), "f");
    std::ofstream(directory / "junk.ahead", std::ios::binary) << "not a recipe";
    std::ofstream(directory / "other.txt") << "ignored";
    const auto files = Ahead::ListRecipes(directory);
    Require(files.size() == 6, "the listing found " + std::to_string(files.size()) + " recipes, not 6");
    const auto name = [&](std::size_t index) { return files[index].path.stem().string(); };
    std::string order;
    for (const auto index : Ahead::ReplayOrder(files, 300000)) order += name(index);
    Require(order == "cafdeb", "the slow recipes did not start first, largest first, followed by the rest newest run first and in recorded order: " + order);
    std::string kept;
    const auto excess = Ahead::ExcessRecipes(files, 4, std::uint64_t{1} << 40u);
    for (std::size_t index = 0; index < files.size(); ++index) {
        if (!std::ranges::binary_search(excess, index)) kept += name(index);
    }
    std::ranges::sort(kept);
    Require(kept == "abde", "the count cap kept " + kept + ", not the newest runs' recipes");
    Require(Ahead::ExcessRecipes(files, 100, 1).size() == files.size(), "a byte cap below one recipe left recipes");
    Require(Ahead::ExcessRecipes(files, 100, std::uint64_t{1} << 40u).empty(), "recipes within both caps were pruned");
    Require(Ahead::ExcessRecipes(files, 0, std::uint64_t{1} << 40u).size() == files.size(), "a count cap of 0 left recipes");
}

void CheckDuplicatePruning(const std::filesystem::path& base) {
    const auto directory = base / "duplicates";
    std::filesystem::create_directories(directory);
    const auto copy = [](std::uint64_t runId, std::uint64_t sequence, std::uint64_t identity, std::uint64_t version) {
        auto header = Header(runId, sequence, 200000);
        header.identityLow = identity;
        header.sourceVersion = version;
        return header;
    };
    WriteRecipe(directory, "p1", copy(1, 0, 100, 7), "p1");
    WriteRecipe(directory, "q1", copy(1, 1, 200, 7), "q1");
    WriteRecipe(directory, "p2", copy(2, 0, 100, 7), "p2");
    WriteRecipe(directory, "p3", copy(3, 0, 100, 7), "p3");
    WriteRecipe(directory, "p4", copy(4, 0, 100, 8), "p4");
    WriteRecipe(directory, "r4", copy(4, 1, 300, 7), "r4");
    const auto files = Ahead::ListRecipes(directory);
    Require(files.size() == 6, "the duplicate listing found " + std::to_string(files.size()) + " recipes, not 6");
    const auto keptNames = [&](std::uint64_t maxRecipes) {
        const auto excess = Ahead::ExcessRecipes(files, maxRecipes, std::uint64_t{1} << 40u);
        std::vector<std::string> names;
        for (std::size_t index = 0; index < files.size(); ++index) {
            if (!std::ranges::binary_search(excess, index)) names.push_back(files[index].path.stem().string());
        }
        std::ranges::sort(names);
        std::string kept;
        for (const auto& name : names) kept += name + " ";
        return kept;
    };
    const auto all = keptNames(100);
    Require(all == "p3 p4 q1 r4 ", "older copies of a pipeline were not pruned to the newest per source version: " + all);
    const auto capped = keptNames(3);
    Require(capped == "p3 p4 r4 ", "duplicates counted against the cap and pushed out a pipeline's only recipe, or the cap kept the wrong ones: " + capped);
}

void CheckCarryover(const std::filesystem::path& base) {
    const auto directory = base / "carryover";
    std::filesystem::create_directories(directory);
    const auto header = [](std::uint64_t version, std::uint64_t runId, std::uint64_t sequence, std::uint64_t words) {
        auto made = Header(runId, sequence, words);
        made.sourceVersion = version;
        return made;
    };
    WriteRecipe(directory, "a", header(5, 10, 0, 900000), "a");
    WriteRecipe(directory, "b", header(6, 20, 2, 120000), "b");
    WriteRecipe(directory, "c", header(6, 20, 0, 150000), "c");
    WriteRecipe(directory, "d", header(6, 15, 0, 800000), "d");
    WriteRecipe(directory, "e", header(6, 20, 1, 400000), "e");
    WriteRecipe(directory, "f", header(4, 30, 0, 130000), "f");
    const auto files = Ahead::ListRecipes(directory);
    Require(files.size() == 6, "the carryover listing found " + std::to_string(files.size()) + " recipes, not 6");
    const auto names = [&](const Ahead::ReplayPlan& plan) {
        std::string text;
        for (const auto index : plan.order) text += files[index].path.stem().string();
        return text;
    };
    Ahead::Settings settings;
    settings.carryoverRecipes = 3;
    auto plan = Ahead::PlanReplay(files, 99, settings);
    Require(plan.fromVersion == 4 && plan.carryover == 1 && names(plan) == "fadecb", "a new version did not put the newest run's version first: from " + std::to_string(plan.fromVersion) + ", order " + names(plan));
    WriteRecipe(directory, "f", header(4, 3, 0, 130000), "f");
    const auto again = Ahead::ListRecipes(directory);
    Require(again.size() == 6, "rewriting a recipe changed the listing");
    const auto namesOf = [&](const Ahead::ReplayPlan& made) {
        std::string text;
        for (const auto index : made.order) text += again[index].path.stem().string();
        return text;
    };
    plan = Ahead::PlanReplay(again, 99, settings);
    Require(plan.fromVersion == 6 && plan.carryover == 3 && namesOf(plan) == "cebadf", "the previous version's recipes did not go first, newest run first and in recorded order, within the cap: from " + std::to_string(plan.fromVersion) + ", order " + namesOf(plan));
    plan = Ahead::PlanReplay(again, 6, settings);
    Require(plan.carryover == 0 && namesOf(plan) == "adecbf", "a version that already recorded recipes was planned as a new one: " + namesOf(plan));
    auto off = settings;
    off.carryover = false;
    plan = Ahead::PlanReplay(again, 99, off);
    Require(plan.carryover == 0 && namesOf(plan) == "adecbf", "APS5_COMPUTE_AHEAD_CARRYOVER=0 still put the previous version first: " + namesOf(plan));
    auto none = settings;
    none.carryoverRecipes = 0;
    Require(Ahead::PlanReplay(again, 99, none).carryover == 0, "a carryover cap of 0 still carried recipes over");
    Require(Ahead::PlanReplay({}, 99, settings).order.empty(), "an empty directory planned recipes");
    unsetenv("APS5_COMPUTE_AHEAD_CARRYOVER");
    unsetenv("APS5_COMPUTE_AHEAD_CARRYOVER_MAX");
    unsetenv("APS5_COMPUTE_AHEAD_CARRYOVER_THREADS");
    auto read = Ahead::ReadSettings();
    Require(read.carryover && read.carryoverRecipes == 512 && read.carryoverThreads >= read.threads, "the carryover defaults changed");
    setenv("APS5_COMPUTE_AHEAD_CARRYOVER", "0", 1);
    setenv("APS5_COMPUTE_AHEAD_CARRYOVER_MAX", "17", 1);
    setenv("APS5_COMPUTE_AHEAD_CARRYOVER_THREADS", "9", 1);
    read = Ahead::ReadSettings();
    Require(!read.carryover && read.carryoverRecipes == 17 && read.carryoverThreads == 9, "the carryover settings were not read from the environment");
    setenv("APS5_COMPUTE_AHEAD_CARRYOVER", "2", 1);
    bool threw = false;
    try {
        static_cast<void>(Ahead::ReadSettings());
    } catch (const std::exception&) {
        threw = true;
    }
    Require(threw, "APS5_COMPUTE_AHEAD_CARRYOVER=2 was accepted");
    unsetenv("APS5_COMPUTE_AHEAD_CARRYOVER");
    unsetenv("APS5_COMPUTE_AHEAD_CARRYOVER_MAX");
    unsetenv("APS5_COMPUTE_AHEAD_CARRYOVER_THREADS");
}

void CheckSettings() {
    const auto set = [](const char* name, const char* value) { setenv(name, value, 1); };
    set("APS5_COMPUTE_AHEAD_THREADS", "3");
    set("APS5_COMPUTE_AHEAD_MIB", "5");
    set("APS5_COMPUTE_AHEAD_WORDS", "77");
    set("APS5_COMPUTE_AHEAD_SLOW_WORDS", "88");
    set("APS5_COMPUTE_AHEAD_MAX_RECIPES", "9");
    set("APS5_COMPUTE_AHEAD_MAX_MIB", "10");
    set("APS5_COMPUTE_AHEAD_SAME_VERSION", "1");
    set("APS5_COMPUTE_AHEAD_COMMIT_GB", "12");
    set("APS5_NO_COMPUTE_AHEAD", "1");
    auto settings = Ahead::ReadSettings();
    Require(settings.threads == 3 && settings.budgetBytes == (5ull << 20u) && settings.minimumWords == 77 && settings.slowWords == 88 && settings.maxRecipes == 9 && settings.maxBytes == (10ull << 20u) && settings.sameVersion && !settings.enabled && settings.commitBytes == (12ull << 30u), "the settings were not read from the environment");
    set("APS5_NO_COMPUTE_AHEAD", "0");
    Require(Ahead::ReadSettings().enabled, "APS5_NO_COMPUTE_AHEAD=0 turned the feature off");
    set("APS5_COMPUTE_AHEAD_THREADS", "many");
    bool threw = false;
    try {
        static_cast<void>(Ahead::ReadSettings());
    } catch (const std::exception&) {
        threw = true;
    }
    Require(threw, "a threads setting that is not a number was accepted");
    for (const char* name : {"APS5_COMPUTE_AHEAD_THREADS", "APS5_COMPUTE_AHEAD_MIB", "APS5_COMPUTE_AHEAD_WORDS", "APS5_COMPUTE_AHEAD_SLOW_WORDS", "APS5_COMPUTE_AHEAD_MAX_RECIPES", "APS5_COMPUTE_AHEAD_MAX_MIB", "APS5_COMPUTE_AHEAD_SAME_VERSION", "APS5_COMPUTE_AHEAD_COMMIT_GB", "APS5_NO_COMPUTE_AHEAD"}) unsetenv(name);
    settings = Ahead::ReadSettings();
    Require(settings.enabled && settings.threads >= 1 && settings.minimumWords == 100000 && !settings.sameVersion, "the defaults changed");
}

Ahead::Recipe ReadRecipe(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    std::vector<std::byte> bytes(static_cast<std::size_t>(file.tellg()));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    Ahead::Recipe recipe;
    Require(Ahead::DecodeRecipe(bytes, recipe), "the recorded recipe " + path.string() + " did not decode");
    return recipe;
}

void WaitRecorded(std::size_t count, const std::filesystem::path& directory) {
    Ahead::Flush();
    Require(Ahead::ListRecipes(directory).size() >= count, "the dispatches recorded " + std::to_string(Ahead::ListRecipes(directory).size()) + " recipes, not " + std::to_string(count));
}

void CheckReplayOn(const std::filesystem::path& directory, const std::vector<Ahead::RecipeFile>& files) {
    for (const auto& file : files) {
        const auto recipe = ReadRecipe(file.path);
        Require(recipe.header.words != 0 && recipe.header.identityLow != 0, "a recorded recipe has no size or identity");
        const auto device = OpenVulkanTestDevice();
        if (!device) return;
        const auto rebuilt = Ahead::Rebuild(*device, recipe);
        Require(rebuilt.result != nullptr, "a recorded recipe did not rebuild");
        Require(rebuilt.identityKnown && rebuilt.identityMatches, "a recipe rebuilt in the process that recorded it did not reproduce the pipeline identity the dispatch built");
        Require(rebuilt.result->spirv.size() == recipe.header.words, "a rebuilt recipe has " + std::to_string(rebuilt.result->spirv.size()) + " SPIR-V words, the dispatch had " + std::to_string(recipe.header.words));
        Require(!device->HasComputePipeline(*rebuilt.result), "a fresh device already holds the pipeline");
        const auto before = device->ComputePipelinesCreated();
        device->PrebuildComputePipeline(*rebuilt.result, recipe.header.address);
        Require(device->HasComputePipeline(*rebuilt.result) && device->ComputePipelinesCreated() == before + 1, "the rebuilt recipe did not build its pipeline");
    }
    const auto settings = [&](bool sameVersion, unsigned threads) {
        Ahead::Settings value;
        value.threads = threads;
        value.sameVersion = sameVersion;
        value.budgetBytes = 1ull << 30u;
        return value;
    };
    {
        const auto device = OpenVulkanTestDevice();
        if (!device) return;
        const auto replay = Ahead::StartReplay(*device, settings(true, 4), directory, false);
        Require(replay != nullptr, "a replay did not start over a directory with recipes");
        replay->Wait();
        const auto counters = replay->Counters();
        Require(replay->Done() && counters.recipes == files.size() && counters.built == files.size() && counters.failed == 0 && counters.undecodable == 0, "the replay built " + std::to_string(counters.built) + " of " + std::to_string(files.size()) + " recipes, " + std::to_string(counters.failed) + " failed");
        Require(counters.identityMatched == files.size() && counters.identityDiffered == 0, "the replay did not reproduce every recorded identity");
        Require(device->ComputePipelinesCreated() == files.size(), "the replay created " + std::to_string(device->ComputePipelinesCreated()) + " pipelines");
        const auto again = Ahead::StartReplay(*device, settings(true, 2), directory, false);
        again->Wait();
        Require(again->Counters().present == files.size() && again->Counters().built == 0, "a second replay on the same device built pipelines the first one made");
    }
    {
        const auto device = OpenVulkanTestDevice();
        if (!device) return;
        const auto replay = Ahead::StartReplay(*device, settings(false, 2), directory, true);
        replay->Wait();
        const auto counters = replay->Counters();
        Require(counters.sameVersion == files.size() && counters.built == 0, "a replay beside the journal did not leave this recompiler's recipes to it");
        Require(Ahead::StartReplay(*device, settings(false, 0), directory, true) == nullptr, "a replay with no threads started");
        Ahead::Settings off = settings(false, 2);
        off.enabled = false;
        Require(Ahead::StartReplay(*device, off, directory, true) == nullptr, "a disabled replay started");
    }
    {
        const auto old = directory.parent_path() / "old-recompiler";
        std::filesystem::remove_all(old);
        std::filesystem::create_directories(old);
        for (const auto& file : files) {
            auto recipe = ReadRecipe(file.path);
            recipe.header.sourceVersion ^= 0x5bd1e995u;
            WriteRecipe(old, file.path.stem().string(), recipe.header, recipe.text);
        }
        const auto device = OpenVulkanTestDevice();
        if (!device) return;
        const auto replay = Ahead::StartReplay(*device, settings(false, 3), old, true);
        replay->Wait();
        const auto counters = replay->Counters();
        Require(counters.built == files.size() && counters.sameVersion == 0 && counters.failed == 0, "recipes recorded by another recompiler built " + std::to_string(counters.built) + " of " + std::to_string(files.size()) + " pipelines");
        Require(counters.identityMatched == 0 && counters.identityDiffered == 0, "an identity recorded by another recompiler was compared");
    }
    {
        const auto broken = directory.parent_path() / "broken";
        std::filesystem::remove_all(broken);
        std::filesystem::create_directories(broken);
        auto recipe = ReadRecipe(files.front().path);
        recipe.text = "RecompileRequest: not a request";
        WriteRecipe(broken, "broken", recipe.header, recipe.text);
        const auto device = OpenVulkanTestDevice();
        if (!device) return;
        const auto replay = Ahead::StartReplay(*device, settings(true, 1), broken, false);
        replay->Wait();
        const auto counters = replay->Counters();
        Require(counters.recipes == 1 && counters.built == 0 && counters.failed == 1, "a recipe that is not a request was not counted as failed");
    }
}

}

int main() {
    try {
        const auto base = std::filesystem::temp_directory_path() / ("aps5-compute-ahead-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(base);
        unsetenv("ANYPS5_NO_SHADER_CACHE");
        setenv("ANYPS5_SHADER_CACHE_DIR", (base / "cache").string().c_str(), 1);
        CheckCodec();
        CheckOrderAndPruning(base);
        CheckDuplicatePruning(base);
        CheckCarryover(base);
        CheckSettings();
        {
            const auto device = OpenVulkanTestDevice();
            if (!device) return VulkanTestSkipped;
        }
        setenv("APS5_COMPUTE_AHEAD_WORDS", "1", 1);
        setenv("APS5_COMPUTE_AHEAD_THREADS", "2", 1);
        const auto directory = Ahead::Directory();
        Require(!directory.empty(), "the shader cache is not enabled for the recipe directory");
        DispatchStore();
        DispatchLinked();
        DispatchStore();
        WaitRecorded(2, directory);
        const auto files = Ahead::ListRecipes(directory);
        Require(files.size() == 2, "two distinct dispatches recorded " + std::to_string(files.size()) + " recipes");
        AgcDriverShutdown_nid_postfix();
        CheckReplayOn(directory, files);
        std::error_code removed;
        std::filesystem::remove_all(base, removed);
        std::puts("compute ahead tests passed");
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
