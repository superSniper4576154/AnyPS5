#include "prx/libSceAgcDriver/Graphics/include/PublishRanges.hpp"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace AgcDriver::Graphics {

namespace {

struct InProgress {
    std::atomic<std::uint64_t> count{0};
    std::mutex mutex;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
};

InProgress& Ranges() {
    static InProgress state;
    return state;
}

}

PublishRangeScope::PublishRangeScope(std::uint64_t begin, std::uint64_t end) : begin(begin), end(end) {
    auto& state = Ranges();
    {
        std::lock_guard lock(state.mutex);
        state.ranges.emplace_back(begin, end);
    }
    state.count.fetch_add(1, std::memory_order_seq_cst);
}

PublishRangeScope::~PublishRangeScope() {
    auto& state = Ranges();
    state.count.fetch_sub(1, std::memory_order_seq_cst);
    std::lock_guard lock(state.mutex);
    const auto found = std::find(state.ranges.begin(), state.ranges.end(), std::make_pair(begin, end));
    if (found != state.ranges.end()) state.ranges.erase(found);
}

bool ParseHostWritePublishOverlap(const char* text) {
    if (text == nullptr || *text == '\0' || std::strcmp(text, "0") == 0) return false;
    if (std::strcmp(text, "1") == 0) return true;
    throw std::invalid_argument(std::string("APS5_HOST_WRITE_PUBLISH_OVERLAP=") + text + " is not 0 or 1");
}

bool HostWritePublishOverlapOnly() {
    static const bool enabled = ParseHostWritePublishOverlap(std::getenv("APS5_HOST_WRITE_PUBLISH_OVERLAP"));
    return enabled;
}

bool AnyPublishRangeInProgress() {
    return Ranges().count.load(std::memory_order_seq_cst) != 0;
}

bool PublishRangeInProgressOver(std::uint64_t address, std::size_t bytes) {
    auto& state = Ranges();
    if (bytes == 0 || state.count.load(std::memory_order_seq_cst) == 0) return false;
    const auto end = bytes > std::numeric_limits<std::uint64_t>::max() - address ? std::numeric_limits<std::uint64_t>::max() : address + bytes;
    std::lock_guard lock(state.mutex);
    return std::any_of(state.ranges.begin(), state.ranges.end(), [&](const auto& range) { return range.first < end && address < range.second; });
}

bool HostWriteWaitsForPublish(std::uint64_t address, std::size_t bytes, bool overlapOnly) {
    return overlapOnly ? PublishRangeInProgressOver(address, bytes) : AnyPublishRangeInProgress();
}

}
