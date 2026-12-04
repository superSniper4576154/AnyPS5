#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_STAGEDMERGE_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_STAGEDMERGE_HPP

#include "prx/libSceAgcDriver/Graphics/include/Context.hpp"
#include <cstdint>
#include <memory>

namespace AgcDriver::Graphics {

struct StagedTemporary {
    virtual ~StagedTemporary() = default;
    virtual VkImage Image() const = 0;
    virtual VkImageView View() const = 0;
    virtual VkClearColorValue Unwritten() const = 0;
    virtual std::uint32_t Layers() const = 0;
};

class StagedMergeView {
public:
    StagedMergeView(const Context& context, VkImage image, VkFormat format, std::uint32_t mip, std::uint32_t firstLayer, std::uint32_t layers);
    ~StagedMergeView();
    StagedMergeView(const StagedMergeView&) = delete;
    StagedMergeView& operator=(const StagedMergeView&) = delete;
    VkImageView View() const { return view; }
    VkFormat Format() const { return format; }

private:
    Context context;
    VkFormat format;
    VkImageView view = VK_NULL_HANDLE;
};

std::shared_ptr<StagedTemporary> AcquireStagedTemporary(const Context& context, VkExtent2D extent, std::uint32_t samples);
std::shared_ptr<StagedTemporary> AcquireStagedWords(const Context& context, VkExtent2D extent, std::uint32_t layers);
void RecordStagedClear(const Context& context, VkCommandBuffer commands, StagedTemporary& temporary);
void RecordStagedMerge(const Context& context, VkCommandBuffer commands, StagedTemporary& temporary, VkImageView target, std::uint32_t mask, std::uint32_t samples, VkRect2D area, VkFormat format = VK_FORMAT_R16_UINT);
void ClearStagedMerges(VkDevice device);

}

#endif
