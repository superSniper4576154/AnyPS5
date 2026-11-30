#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_FRAMELAB_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_FRAMELAB_HPP

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace FrameLab {

struct Counters {
    std::vector<std::string> names;
    std::vector<double> values;

    double Get(const std::string& name) const;
    bool Empty() const { return names.empty(); }
};

struct Identity {
    std::string module;
    std::string revision;
    std::uint64_t bytes = 0;
    bool counters = false;
};

Identity DriverIdentity();
bool IsTime(const std::string& name);
bool IsDeterministic(const std::string& name);
double ProcessCpuMs();
Counters Snapshot();
long long PipelinesPending();
void SampleMark(const char* name);
Counters Difference(const Counters& later, const Counters& earlier);

struct Sample {
    double wallMs = 0.0;
    Counters counters;
};

struct PassProfile {
    std::size_t pass = 0;
    bool measured = false;
    std::vector<Sample> frames;
    Sample tail;
    Sample total;
};

struct Spread {
    double median = 0.0;
    double min = 0.0;
    double max = 0.0;
};

struct Summary {
    std::vector<std::size_t> passes;
    Spread wall;
    Spread frameWall;
    std::vector<std::string> names;
    std::vector<Spread> spreads;
    std::vector<std::string> unstable;
    std::vector<std::string> timingDependent;
    std::vector<std::size_t> frameCounts;
};

Summary Summarize(const std::vector<PassProfile>& passes);
void PrintFrames(std::FILE* out, const std::vector<PassProfile>& passes);
void PrintSummary(std::FILE* out, const Summary& summary, const Identity& identity);
std::string ProfileJson(const std::vector<PassProfile>& passes, const Summary& summary, const Identity& identity, const std::filesystem::path& capture);

struct ImageResult {
    std::string name;
    bool written = false;
    bool compared = false;
    bool missingReference = false;
    std::uint64_t width = 0;
    std::uint64_t height = 0;
    double maxDifference = 0.0;
    double meanDifference = 0.0;
    std::uint64_t differingPixels = 0;
    std::uint64_t pixels = 0;
    std::string error;
};

struct ImageRequest {
    std::filesystem::path write;
    std::filesystem::path compare;
    double tolerance = 0.0;
};

class ImageSink {
public:
    explicit ImageSink(ImageRequest request);
    ~ImageSink();
    ImageSink(const ImageSink&) = delete;
    ImageSink& operator=(const ImageSink&) = delete;
    void Submit(std::string name, std::uint32_t width, std::uint32_t height, std::vector<std::byte> bgra);
    std::vector<ImageResult> Finish();
    const ImageRequest& Request() const { return request; }

private:
    struct State;
    ImageRequest request;
    State* state;
};

struct ImageSummary {
    std::size_t written = 0;
    std::size_t compared = 0;
    std::size_t identical = 0;
    std::size_t differing = 0;
    std::size_t missingReference = 0;
    std::size_t missingOutput = 0;
    std::size_t errors = 0;
    double maxDifference = 0.0;
    double meanDifference = 0.0;
    bool pass = true;
};

ImageSummary SummarizeImages(const std::vector<ImageResult>& results, const ImageRequest& request, std::vector<std::string>& missingOutput);
void PrintImages(std::FILE* out, const std::vector<ImageResult>& results, const ImageSummary& summary, const ImageRequest& request, const std::vector<std::string>& missingOutput);
std::string ImagesJson(const std::vector<ImageResult>& results, const ImageSummary& summary, const std::vector<std::string>& missingOutput);

std::uint64_t HashBytes(const std::byte* bytes, std::size_t size);

}

#endif
