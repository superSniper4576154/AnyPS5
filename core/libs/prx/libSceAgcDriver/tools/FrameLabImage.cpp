#include "FrameLab.hpp"
#include <algorithm>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <utility>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STBI_WRITE_NO_STDIO
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#define STBI_ONLY_PNG
#include "stb_image.h"
#include "stb_image_write.h"

namespace FrameLab {

namespace {

struct Job {
    std::string name;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<std::byte> rgb;
};

std::vector<std::byte> toRgb(const std::vector<std::byte>& bgra) {
    std::vector<std::byte> rgb(bgra.size() / 4 * 3);
    for (std::size_t pixel = 0; pixel < bgra.size() / 4; ++pixel) {
        rgb[pixel * 3] = bgra[pixel * 4 + 2];
        rgb[pixel * 3 + 1] = bgra[pixel * 4 + 1];
        rgb[pixel * 3 + 2] = bgra[pixel * 4];
    }
    return rgb;
}

void appendBytes(void* context, void* data, int size) {
    auto& bytes = *static_cast<std::vector<unsigned char>*>(context);
    const auto* const begin = static_cast<const unsigned char*>(data);
    bytes.insert(bytes.end(), begin, begin + size);
}

std::string writePng(const std::filesystem::path& path, const Job& job) {
    std::vector<unsigned char> encoded;
    if (stbi_write_png_to_func(&appendBytes, &encoded, static_cast<int>(job.width), static_cast<int>(job.height), 3, job.rgb.data(), static_cast<int>(job.width) * 3) == 0) return "PNG encoding failed";
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file.is_open()) return "cannot open " + path.string();
    file.write(reinterpret_cast<const char*>(encoded.data()), static_cast<std::streamsize>(encoded.size()));
    file.flush();
    if (!file) return "cannot write " + path.string();
    return {};
}

void compare(const std::filesystem::path& path, const Job& job, ImageResult& result) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        result.missingReference = true;
        return;
    }
    const std::vector<unsigned char> encoded((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    int width = 0, height = 0, channels = 0;
    std::unique_ptr<unsigned char, decltype(&stbi_image_free)> reference(stbi_load_from_memory(encoded.data(), static_cast<int>(encoded.size()), &width, &height, &channels, 3), &stbi_image_free);
    if (!reference) {
        result.error = "cannot decode " + path.string();
        return;
    }
    result.compared = true;
    if (static_cast<std::uint32_t>(width) != job.width || static_cast<std::uint32_t>(height) != job.height) {
        result.error = "size " + std::to_string(job.width) + "x" + std::to_string(job.height) + " differs from the reference " + std::to_string(width) + "x" + std::to_string(height);
        result.maxDifference = 255.0;
        result.meanDifference = 255.0;
        return;
    }
    std::uint64_t sum = 0;
    int maximum = 0;
    std::uint64_t differing = 0;
    for (std::size_t pixel = 0; pixel < result.pixels; ++pixel) {
        bool differs = false;
        for (std::size_t channel = 0; channel < 3; ++channel) {
            const int left = std::to_integer<int>(job.rgb[pixel * 3 + channel]);
            const int right = reference.get()[pixel * 3 + channel];
            const int difference = left > right ? left - right : right - left;
            sum += static_cast<std::uint64_t>(difference);
            maximum = std::max(maximum, difference);
            differs = differs || difference != 0;
        }
        differing += differs ? 1 : 0;
    }
    result.maxDifference = maximum;
    result.meanDifference = result.pixels == 0 ? 0.0 : static_cast<double>(sum) / (static_cast<double>(result.pixels) * 3.0);
    result.differingPixels = differing;
}

}

struct ImageSink::State {
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<Job> jobs;
    std::vector<ImageResult> results;
    bool closing = false;
    std::thread worker;
};

ImageSink::ImageSink(ImageRequest requested) : request(std::move(requested)), state(new State) {
    if (!request.write.empty()) std::filesystem::create_directories(request.write);
    state->worker = std::thread([this] {
        auto* const shared = state;
        while (true) {
            Job job;
            {
                std::unique_lock lock(shared->mutex);
                shared->changed.wait(lock, [&] { return shared->closing || !shared->jobs.empty(); });
                if (shared->jobs.empty()) return;
                job = std::move(shared->jobs.front());
                shared->jobs.pop_front();
            }
            ImageResult result;
            result.name = job.name;
            result.width = job.width;
            result.height = job.height;
            result.pixels = static_cast<std::uint64_t>(job.width) * job.height;
            if (!request.compare.empty()) compare(request.compare / job.name, job, result);
            if (!request.write.empty()) {
                const auto failure = writePng(request.write / job.name, job);
                result.written = failure.empty();
                if (!failure.empty()) result.error += (result.error.empty() ? "" : "; ") + failure;
            }
            std::lock_guard lock(shared->mutex);
            shared->results.push_back(std::move(result));
        }
    });
}

ImageSink::~ImageSink() {
    if (state->worker.joinable()) {
        {
            std::lock_guard lock(state->mutex);
            state->closing = true;
        }
        state->changed.notify_all();
        state->worker.join();
    }
    delete state;
}

void ImageSink::Submit(std::string name, std::uint32_t width, std::uint32_t height, std::vector<std::byte> bgra) {
    Job job{std::move(name), width, height, toRgb(bgra)};
    {
        std::lock_guard lock(state->mutex);
        state->jobs.push_back(std::move(job));
    }
    state->changed.notify_one();
}

std::vector<ImageResult> ImageSink::Finish() {
    {
        std::lock_guard lock(state->mutex);
        state->closing = true;
    }
    state->changed.notify_all();
    if (state->worker.joinable()) state->worker.join();
    auto results = std::move(state->results);
    std::sort(results.begin(), results.end(), [](const ImageResult& left, const ImageResult& right) { return left.name < right.name; });
    return results;
}

ImageSummary SummarizeImages(const std::vector<ImageResult>& results, const ImageRequest& request, std::vector<std::string>& missingOutput) {
    ImageSummary summary;
    double meanSum = 0.0;
    std::set<std::string> produced;
    for (const auto& result : results) {
        produced.insert(result.name);
        summary.written += result.written ? 1 : 0;
        if (!result.error.empty()) ++summary.errors;
        if (result.missingReference) ++summary.missingReference;
        if (!result.compared) continue;
        ++summary.compared;
        summary.maxDifference = std::max(summary.maxDifference, result.maxDifference);
        meanSum += result.meanDifference;
        if (result.maxDifference == 0.0 && result.error.empty()) ++summary.identical;
        else if (result.maxDifference > request.tolerance || !result.error.empty()) ++summary.differing;
    }
    summary.meanDifference = summary.compared == 0 ? 0.0 : meanSum / static_cast<double>(summary.compared);
    if (!request.compare.empty()) {
        std::error_code error;
        for (const auto& entry : std::filesystem::directory_iterator(request.compare, error)) {
            const auto name = entry.path().filename().string();
            if (entry.path().extension() == ".png" && name.rfind("frame-", 0) == 0 && !produced.contains(name)) missingOutput.push_back(name);
        }
        std::sort(missingOutput.begin(), missingOutput.end());
        if (error) ++summary.errors;
    }
    summary.missingOutput = missingOutput.size();
    summary.pass = summary.errors == 0 && summary.differing == 0 && summary.missingReference == 0 && summary.missingOutput == 0;
    return summary;
}

void PrintImages(std::FILE* out, const std::vector<ImageResult>& results, const ImageSummary& summary, const ImageRequest& request, const std::vector<std::string>& missingOutput) {
    for (const auto& result : results) {
        if (result.missingReference) {
            std::fprintf(out, "[lab] image %s: no reference image in %s\n", result.name.c_str(), request.compare.string().c_str());
        } else if (result.compared) {
            std::fprintf(out, "[lab] image %s: %llux%llu, max channel difference %.0f, mean %.6f, %llu of %llu pixels differ%s%s\n", result.name.c_str(), static_cast<unsigned long long>(result.width), static_cast<unsigned long long>(result.height), result.maxDifference, result.meanDifference,
                         static_cast<unsigned long long>(result.differingPixels), static_cast<unsigned long long>(result.pixels), result.error.empty() ? "" : "; ", result.error.c_str());
        } else {
            std::fprintf(out, "[lab] image %s: %llux%llu%s%s\n", result.name.c_str(), static_cast<unsigned long long>(result.width), static_cast<unsigned long long>(result.height), result.error.empty() ? "" : "; ", result.error.c_str());
        }
    }
    for (const auto& name : missingOutput) std::fprintf(out, "[lab] image %s: in the reference directory but not produced by this run\n", name.c_str());
    if (!request.write.empty()) std::fprintf(out, "[lab] images: %zu written to %s\n", summary.written, request.write.string().c_str());
    if (!request.compare.empty()) {
        std::fprintf(out, "[lab] images: %zu compared with %s, %zu identical, %zu differ (tolerance %.0f), %zu without a reference, %zu not produced, max channel difference %.0f, mean %.6f: %s\n", summary.compared, request.compare.string().c_str(), summary.identical, summary.differing,
                     request.tolerance, summary.missingReference, summary.missingOutput, summary.maxDifference, summary.meanDifference, summary.pass ? "UNCHANGED" : "DIFFERENT");
    }
}

}
