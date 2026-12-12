#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_COMPUTEAHEAD_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_COMPUTEAHEAD_HPP

#include "prx/libSceAgcDriver/Execution/include/CompileBudget.hpp"
#include "Recompiler.hpp"
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace AgcDriver {
class VulkanDevice;
}

namespace AgcDriver::DriverDetail {
struct OwnedRecompileRequest;
}

namespace AgcDriver::ComputeAhead {

struct Settings {
    bool enabled = true;
    std::uint64_t minimumWords = 100000;
    unsigned threads = 1;
    std::uint64_t budgetBytes = 64ull << 20u;
    std::uint64_t slowWords = 300000;
    std::uint64_t maxRecipes = 8192;
    std::uint64_t maxBytes = 2048ull << 20u;
    bool sameVersion = false;
    std::uint64_t commitBytes = 0;
    bool carryover = true;
    std::uint64_t carryoverRecipes = 512;
    unsigned carryoverThreads = 1;
};

[[nodiscard]] Settings ReadSettings();
[[nodiscard]] const Settings& CurrentSettings();

struct RecipeHeader {
    std::uint32_t magic = 0;
    std::uint32_t format = 0;
    std::uint64_t sourceVersion = 0;
    std::uint64_t runId = 0;
    std::uint64_t sequence = 0;
    std::uint64_t address = 0;
    std::uint64_t words = 0;
    std::uint64_t identityLow = 0;
    std::uint64_t identityHigh = 0;
    std::uint64_t textBytes = 0;
    std::uint64_t payloadBytes = 0;
    std::uint64_t payloadHash = 0;
};

struct Recipe {
    RecipeHeader header;
    std::string text;
};

[[nodiscard]] std::vector<std::byte> EncodeRecipe(const RecipeHeader& header, std::string_view text);
[[nodiscard]] bool DecodeRecipeHeader(std::span<const std::byte> bytes, RecipeHeader& header);
[[nodiscard]] bool DecodeRecipe(std::span<const std::byte> bytes, Recipe& recipe);

struct RecipeFile {
    std::filesystem::path path;
    RecipeHeader header;
    std::uint64_t bytes = 0;
};

[[nodiscard]] std::vector<RecipeFile> ListRecipes(const std::filesystem::path& directory);
[[nodiscard]] std::vector<std::size_t> ReplayOrder(std::span<const RecipeFile> files, std::uint64_t slowWords);
[[nodiscard]] std::vector<std::size_t> ExcessRecipes(std::span<const RecipeFile> files, std::uint64_t maxRecipes, std::uint64_t maxBytes);

struct ReplayPlan {
    std::vector<std::size_t> order;
    std::size_t carryover = 0;
    std::uint64_t fromVersion = 0;
};

[[nodiscard]] ReplayPlan PlanReplay(std::span<const RecipeFile> files, std::uint64_t version, const Settings& settings);

[[nodiscard]] std::filesystem::path Directory();
[[nodiscard]] std::filesystem::path ProgramDirectory(const std::filesystem::path& recipes);
[[nodiscard]] bool GenericPrograms();
[[nodiscard]] bool IsProgramRecipe(const std::filesystem::path& path);
[[nodiscard]] std::uint64_t ProgramCodeKey(const ShaderRecompiler::RecompileRequest& request);
[[nodiscard]] bool StableProgramKeys();
[[nodiscard]] std::string ProgramStem(std::uint64_t codeKey, const ShaderRecompiler::PipelineIdentity& identity);
[[nodiscard]] std::optional<std::uint64_t> ProgramStemCodeKey(std::string_view stem);

struct ProgramSource {
    RecipeFile file;
    std::string name;
    bool program = false;
};

struct ProgramPlan {
    std::vector<ProgramSource> sources;
    std::vector<std::filesystem::path> superseded;
    std::vector<std::filesystem::path> duplicates;
    std::uint64_t programRecipes = 0;
    std::uint64_t snapshotRecipes = 0;
    std::uint64_t derived = 0;
    std::uint64_t coveredSnapshots = 0;
};

[[nodiscard]] ProgramPlan PlanPrograms(const std::filesystem::path& recipes, std::uint64_t version);
void OrderPrograms(std::vector<ProgramSource>& sources);
[[nodiscard]] std::function<bool(const ShaderRecompiler::PipelineIdentity&)> ProgramJournalFilter(const std::filesystem::path& recipes, std::uint64_t version);
bool WriteProgramRecipe(const std::filesystem::path& recipes, const Recipe& recipe, const ShaderRecompiler::RecompileResult& generic);

[[nodiscard]] bool ShouldRecord(std::uint64_t key, const ShaderRecompiler::RecompileResult& result, bool generic);
void Record(std::shared_ptr<const DriverDetail::OwnedRecompileRequest> request, std::uint64_t address, const ShaderRecompiler::RecompileResult& result, bool generic);
void Flush();

struct Rebuilt {
    std::shared_ptr<const ShaderRecompiler::RecompileResult> result;
    bool identityKnown = false;
    bool identityMatches = false;
    bool generic = false;
};

[[nodiscard]] std::shared_ptr<const ShaderRecompiler::RecompileResult> MaterializeRequest(ShaderRecompiler::RecompileRequest request);
[[nodiscard]] Rebuilt Rebuild(const VulkanDevice& device, const Recipe& recipe);
void LearnRequest(ShaderRecompiler::RecompileRequest request);
void LearnRecipe(const VulkanDevice& device, const Recipe& recipe);
void LearnSiblings(const VulkanDevice& device, const RecipeFile& file);

struct ReplayCounters {
    std::uint64_t recipes = 0;
    std::uint64_t sameVersion = 0;
    std::uint64_t undecodable = 0;
    std::uint64_t failed = 0;
    std::uint64_t present = 0;
    std::uint64_t built = 0;
    std::uint64_t identityMatched = 0;
    std::uint64_t identityDiffered = 0;
    std::uint64_t pruned = 0;
    std::uint64_t programs = 0;
    std::uint64_t programRecipes = 0;
    std::uint64_t derived = 0;
    std::uint64_t duplicates = 0;
    std::uint64_t heldPeakBytes = 0;
    double ms = 0;
};

class Replay {
public:
    virtual ~Replay() = default;
    virtual void Cancel() = 0;
    virtual void Wait() = 0;
    [[nodiscard]] virtual bool Done() const = 0;
    [[nodiscard]] virtual ReplayCounters Counters() const = 0;
};

struct StoredPipelines {
    unsigned wanted = 0;
    unsigned present = 0;
    unsigned stored = 0;
    bool deviceAddress = false;
};

struct WorkResult {
    StoredPipelines pipelines;
    ShaderRecompiler::PipelineIdentity identity;
    std::uint64_t words = 0;
    double rebuildMs = 0;
    double compileMs = 0;
    bool avoided = false;
    std::string error;
};

struct Work {
    unsigned threads = 1;
    bool compile = true;
    std::function<std::optional<RecipeFile>()> next;
    std::function<bool(const RecipeFile& file, const ShaderRecompiler::PipelineIdentity& identity)> mayCompile;
    std::function<void(const RecipeFile& file, const WorkResult& result)> finished;
};

[[nodiscard]] std::shared_ptr<Replay> StartReplay(VulkanDevice& device, const Settings& settings, const std::filesystem::path& directory, bool journalCovers);
[[nodiscard]] std::shared_ptr<Replay> StartWork(VulkanDevice& device, Work work);

}

#endif
