#pragma once
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace ShaderCachePack {

struct BuildOptions {
    unsigned threads = 0;
    int level = 12;
    std::uint64_t limit = 0;
    bool delta = true;
    bool dictionary = true;
    double minimumSimilarity = 0.5;
    std::uint64_t memoryMiB = 4096;
    std::FILE* progress = nullptr;
    std::function<void()> afterList;
    std::function<void()> afterPlan;
};

struct SkippedFile {
    std::string name;
    std::uint64_t bytes = 0;
    bool directory = false;
};

struct ByteFigure {
    std::uint64_t blobs = 0;
    std::uint64_t raw = 0;
    std::uint64_t stored = 0;
};

struct DictionaryFigure {
    bool trained = false;
    bool kept = false;
    std::uint64_t bytes = 0;
    std::uint64_t trainSamples = 0;
    std::uint64_t trainBytes = 0;
    std::uint64_t holdoutSamples = 0;
    std::uint64_t holdoutRaw = 0;
    std::uint64_t holdoutPlain = 0;
    std::uint64_t holdoutWithDictionary = 0;
    std::uint64_t eligibleBlobs = 0;
    std::uint64_t eligibleBytes = 0;
    std::int64_t projectedSaving = 0;
};

struct BuildReport {
    bool ok = false;
    std::string error;
    unsigned threads = 0;
    int level = 0;
    bool delta = true;
    bool dictionary = true;
    double minimumSimilarity = 0.0;
    std::uint64_t memoryMiB = 0;
    std::uint64_t limit = 0;
    std::uint64_t folderEntryFiles = 0;
    std::uint64_t entryFiles = 0;
    std::uint64_t entryBytes = 0;
    std::vector<SkippedFile> skipped;
    std::uint64_t skippedBytes = 0;
    std::uint64_t unreadableAtScan = 0;
    std::uint64_t entriesWithModule = 0;
    std::uint64_t moduleBytes = 0;
    std::uint64_t distinctModules = 0;
    std::uint64_t distinctModuleBytes = 0;
    std::uint64_t metaBytes = 0;
    std::uint64_t distinctMetas = 0;
    std::uint64_t distinctMetaBytes = 0;
    std::uint64_t keyframes = 0;
    std::uint64_t deltas = 0;
    std::uint64_t keyframeBytes = 0;
    std::uint64_t deltaBytes = 0;
    std::uint64_t units = 0;
    ByteFigure keyframeModules;
    ByteFigure keyframeModulesDictionary;
    ByteFigure deltaModules;
    ByteFigure metasPlain;
    ByteFigure metasDictionary;
    std::uint64_t storedUncompressed = 0;
    std::uint64_t deltasWithoutBase = 0;
    DictionaryFigure metaDictionary;
    DictionaryFigure moduleDictionary;
    std::uint64_t dictionaries = 0;
    std::uint64_t dictionaryBytes = 0;
    std::uint64_t indexBytes = 0;
    std::uint64_t packBytes = 0;
    std::uint64_t entriesWritten = 0;
    std::uint64_t entriesWrittenBytes = 0;
    std::uint64_t droppedChanged = 0;
    std::uint64_t droppedMissingBlob = 0;
    std::uint64_t scanReadBytes = 0;
    std::uint64_t dictionaryReadBytes = 0;
    std::uint64_t writeReadBytes = 0;
    double listSeconds = 0.0;
    double scanSeconds = 0.0;
    double planSeconds = 0.0;
    double dictionarySeconds = 0.0;
    double writeSeconds = 0.0;
    double finishSeconds = 0.0;
    double totalSeconds = 0.0;
    std::uint64_t peakWorkingSetBytes = 0;
    std::uint64_t peakCommitBytes = 0;
};

[[nodiscard]] BuildReport BuildPack(const std::filesystem::path& cacheFolder, const std::filesystem::path& packPath, const BuildOptions& options);
[[nodiscard]] std::string FormatBuildReport(const BuildReport& report);

struct VerifyOptions {
    unsigned threads = 0;
    std::uint64_t limit = 0;
    bool decodePass = true;
    std::FILE* progress = nullptr;
    std::function<void()> afterList;
};

struct VerifyReport {
    bool ok = false;
    std::string error;
    unsigned threads = 0;
    std::uint64_t limit = 0;
    std::uint64_t folderEntryFiles = 0;
    std::uint64_t entryFiles = 0;
    std::uint64_t matched = 0;
    std::uint64_t missing = 0;
    std::uint64_t mismatched = 0;
    std::uint64_t unreadable = 0;
    std::uint64_t packEntries = 0;
    std::uint64_t packEntriesNotInFolder = 0;
    std::uint64_t bytesChecked = 0;
    double listSeconds = 0.0;
    double verifySeconds = 0.0;
    bool decoded = false;
    std::uint64_t decodeBlobs = 0;
    std::uint64_t decodeRawBytes = 0;
    std::uint64_t decodeFailures = 0;
    double decodeSeconds = 0.0;
    std::vector<std::string> failures;
};

[[nodiscard]] VerifyReport VerifyPack(const std::filesystem::path& cacheFolder, const std::filesystem::path& packPath, const VerifyOptions& options);
[[nodiscard]] std::string FormatVerifyReport(const VerifyReport& report);

struct PackStats {
    bool ok = false;
    std::string error;
    std::uint64_t entries = 0;
    std::uint64_t entriesWithModule = 0;
    std::uint64_t entryBytes = 0;
    std::uint64_t blobs = 0;
    ByteFigure metas;
    ByteFigure metasDictionary;
    ByteFigure keyframeModules;
    ByteFigure keyframeModulesDictionary;
    ByteFigure deltaModules;
    ByteFigure rawBlobs;
    std::uint64_t storedUncompressed = 0;
    std::uint64_t dictionaries = 0;
    std::uint64_t dictionaryBytes = 0;
    std::uint64_t fileBytes = 0;
};

[[nodiscard]] PackStats ReadPackStats(const std::filesystem::path& packPath);
[[nodiscard]] std::string FormatPackStats(const PackStats& stats);

}
