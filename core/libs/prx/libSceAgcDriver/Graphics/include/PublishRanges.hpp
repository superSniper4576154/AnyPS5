#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_PUBLISHRANGES_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_PUBLISHRANGES_HPP

#include <cstddef>
#include <cstdint>

namespace AgcDriver::Graphics {

class PublishRangeScope {
public:
    PublishRangeScope(std::uint64_t begin, std::uint64_t end);
    ~PublishRangeScope();
    PublishRangeScope(const PublishRangeScope&) = delete;
    PublishRangeScope& operator=(const PublishRangeScope&) = delete;

private:
    std::uint64_t begin;
    std::uint64_t end;
};

bool ParseHostWritePublishOverlap(const char* text);
bool HostWritePublishOverlapOnly();
bool AnyPublishRangeInProgress();
bool PublishRangeInProgressOver(std::uint64_t address, std::size_t bytes);
bool HostWriteWaitsForPublish(std::uint64_t address, std::size_t bytes, bool overlapOnly);

}

#endif
