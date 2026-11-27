#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_COMPUTEAHEAD_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_COMPUTEAHEAD_HPP

#include "prx/libSceAgcDriver/Execution/include/CompileBudget.hpp"
#include "Recompiler.hpp"
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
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
    std::uint64_t maxRecipes = 1024;
    std::uint64_t maxBytes = 2048ull << 20u;
    bool sameVersion = false;
    std::uint64_t commitBytes = 0;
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

[[nodiscard]] std::filesystem::path Directory();

[[nodiscard]] bool ShouldRecord(std::uint64_t key, std::size_t words);
void Record(std::shared_ptr<const DriverDetail::OwnedRecompileRequest> request, std::uint64_t address, const ShaderRecompiler::RecompileResult& result);
void Flush();

struct Rebuilt {
    std::shared_ptr<const ShaderRecompiler::RecompileResult> result;
    bool identityKnown = false;
    bool identityMatches = false;
};

[[nodiscard]] std::shared_ptr<const ShaderRecompiler::RecompileResult> MaterializeRequest(ShaderRecompiler::RecompileRequest request);
[[nodiscard]] Rebuilt Rebuild(const VulkanDevice& device, const Recipe& recipe);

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

[[nodiscard]] std::shared_ptr<Replay> StartReplay(VulkanDevice& device, const Settings& settings, const std::filesystem::path& directory, bool journalCovers);

}

#endif
