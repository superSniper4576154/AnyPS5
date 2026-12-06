#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_HIDDENWINDOW_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_TOOLS_HIDDENWINDOW_HPP

#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include <SDL.h>
#include <SDL_vulkan.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace AgcDriver::Tools {

class HiddenWindow {
public:
    static constexpr std::uint32_t Width = 1920;
    static constexpr std::uint32_t Height = 1080;

    explicit HiddenWindow(const char* title) {
        SDL_SetMainReady();
        if (SDL_Init(SDL_INIT_VIDEO) != 0) throw std::runtime_error(SDL_GetError());
        window = SDL_CreateWindow(title, SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, static_cast<int>(Width), static_cast<int>(Height), SDL_WINDOW_HIDDEN | SDL_WINDOW_VULKAN);
        unsigned count = 0;
        if (window != nullptr && SDL_Vulkan_GetInstanceExtensions(window, &count, nullptr)) {
            extensions.resize(count);
            if (SDL_Vulkan_GetInstanceExtensions(window, &count, extensions.data())) return;
        }
        const std::string reason = SDL_GetError();
        if (window != nullptr) SDL_DestroyWindow(window);
        SDL_Quit();
        throw std::runtime_error(reason);
    }

    ~HiddenWindow() {
        SDL_DestroyWindow(window);
        SDL_Quit();
    }

    HiddenWindow(const HiddenWindow&) = delete;
    HiddenWindow& operator=(const HiddenWindow&) = delete;

    [[nodiscard]] AgcDriver::PresentationWindow Describe() const {
        const auto createSurface = +[](void* context, VkInstance instance) {
            VkSurfaceKHR surface = VK_NULL_HANDLE;
            if (!SDL_Vulkan_CreateSurface(static_cast<SDL_Window*>(context), instance, &surface)) throw std::runtime_error(std::string("SDL_Vulkan_CreateSurface failed: ") + SDL_GetError());
            return surface;
        };
        const auto drawableSize = +[](void* context, std::uint32_t* width, std::uint32_t* height) {
            int drawableWidth = 0;
            int drawableHeight = 0;
            SDL_Vulkan_GetDrawableSize(static_cast<SDL_Window*>(context), &drawableWidth, &drawableHeight);
            *width = static_cast<std::uint32_t>(std::max(drawableWidth, 0));
            *height = static_cast<std::uint32_t>(std::max(drawableHeight, 0));
        };
        return {window, extensions, createSurface, drawableSize, Width, Height, nullptr};
    }

private:
    SDL_Window* window = nullptr;
    std::vector<const char*> extensions;
};

}

#endif
