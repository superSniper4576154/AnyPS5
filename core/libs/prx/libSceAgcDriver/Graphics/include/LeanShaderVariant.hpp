#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_LEANSHADERVARIANT_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_LEANSHADERVARIANT_HPP

#include <chrono>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>

namespace AgcDriver::Graphics::LeanShaderVariant {

enum class Mode { Off, On, Alternate };

struct Settings {
    Mode mode = Mode::Off;
    bool allPrograms = false;
    std::set<std::uint64_t> programs;
    std::set<std::uint64_t> keepGuards;
    std::uint32_t parts = 0;
    std::chrono::milliseconds window{10000};
};

Settings Parse(const char* mode, const char* programs, const char* parts, const char* keepGuards, const char* windowSeconds, bool storeProofs);

class Selector {
public:
    explicit Selector(Settings settings, std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now());
    [[nodiscard]] bool Enabled() const { return settings.mode != Mode::Off; }
    [[nodiscard]] bool Selected(std::uint64_t program) const;
    [[nodiscard]] bool LeanWindow(std::chrono::steady_clock::time_point now) const;
    [[nodiscard]] std::uint32_t Overhead(std::uint64_t program, std::chrono::steady_clock::time_point now) const;
    void NoteLoopGuardTrip(std::uint64_t program);
    void AddTiming(std::uint64_t program, bool lean, double ms);
    [[nodiscard]] std::string Report() const;

private:
    Settings settings;
    std::chrono::steady_clock::time_point start;
    mutable std::mutex mutex;
    std::set<std::uint64_t> tripped;
    struct Totals {
        std::uint64_t count = 0;
        double ms = 0;
    };
    std::map<std::uint64_t, std::pair<Totals, Totals>> timings;
};

Selector& Global();
std::uint32_t Overhead(std::uint64_t program);
std::uint32_t CodegenParts(std::uint64_t program);
std::uint32_t WorkgroupMergeParts(std::uint64_t program);

}

#endif
