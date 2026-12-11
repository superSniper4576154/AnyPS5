#include "prx/libSceAgcDriver/Graphics/include/LeanShaderVariant.hpp"
#include "BdaAbi.hpp"
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace AgcDriver::Graphics::LeanShaderVariant {

namespace {

std::set<std::uint64_t> ParseAddresses(const char* text, const char* name, bool& all) {
    std::set<std::uint64_t> addresses;
    all = false;
    if (text == nullptr) return addresses;
    std::string_view rest(text);
    while (!rest.empty()) {
        const auto comma = rest.find(',');
        const auto token = rest.substr(0, comma);
        rest = comma == std::string_view::npos ? std::string_view() : rest.substr(comma + 1);
        if (token.empty()) continue;
        if (token == "all") {
            all = true;
            continue;
        }
        const std::string copy(token);
        char* end = nullptr;
        const auto value = std::strtoull(copy.c_str(), &end, 16);
        if (end == copy.c_str() || *end != '\0' || value == 0) throw std::runtime_error(std::string(name) + ": '" + copy + "' is not a hex program address");
        addresses.insert(value);
    }
    return addresses;
}

}

Settings Parse(const char* mode, const char* programs, const char* parts, const char* keepGuards, const char* windowSeconds, bool storeProofs) {
    Settings settings;
    const std::string_view text = mode != nullptr ? std::string_view(mode) : std::string_view();
    if (text.empty() || text == "0" || text == "off") return settings;
    if (text == "1" || text == "on") settings.mode = Mode::On;
    else if (text == "alternate") settings.mode = Mode::Alternate;
    else throw std::runtime_error("APS5_LEAN_SHADER_VARIANT: '" + std::string(text) + "' is not off, on or alternate");
    settings.programs = ParseAddresses(programs, "APS5_LEAN_SHADER_PROGRAMS", settings.allPrograms);
    if (!settings.allPrograms && settings.programs.empty()) throw std::runtime_error("APS5_LEAN_SHADER_VARIANT needs APS5_LEAN_SHADER_PROGRAMS: hex program addresses or all");
    bool ignored = false;
    settings.keepGuards = ParseAddresses(keepGuards, "APS5_LEAN_SHADER_KEEP_GUARDS", ignored);
    if (ignored) throw std::runtime_error("APS5_LEAN_SHADER_KEEP_GUARDS takes hex program addresses, not all");
    settings.parts = ShaderRecompiler::BdaAbi::LeanAll;
    if (parts != nullptr && *parts != '\0') {
        char* end = nullptr;
        const auto value = std::strtoul(parts, &end, 0);
        if (end == parts || *end != '\0' || value == 0 || (value & ~ShaderRecompiler::BdaAbi::LeanAll) != 0) throw std::runtime_error("APS5_LEAN_SHADER_PARTS: '" + std::string(parts) + "' is not a mask from 1 through 7");
        settings.parts = static_cast<std::uint32_t>(value);
    }
    if (storeProofs) settings.parts &= ~ShaderRecompiler::BdaAbi::LeanFaultRecords;
    if (windowSeconds != nullptr && *windowSeconds != '\0') {
        char* end = nullptr;
        const auto value = std::strtoul(windowSeconds, &end, 10);
        if (end == windowSeconds || *end != '\0' || value == 0 || value > 3600) throw std::runtime_error("APS5_LEAN_SHADER_WINDOW_S: '" + std::string(windowSeconds) + "' is not 1 through 3600 seconds");
        settings.window = std::chrono::seconds(value);
    }
    return settings;
}

Selector::Selector(Settings settings, std::chrono::steady_clock::time_point start) : settings(std::move(settings)), start(start) {}

bool Selector::Selected(std::uint64_t program) const {
    return Enabled() && settings.parts != 0 && (settings.allPrograms || settings.programs.contains(program));
}

bool Selector::LeanWindow(std::chrono::steady_clock::time_point now) const {
    if (settings.mode != Mode::Alternate) return settings.mode == Mode::On;
    if (now < start) return false;
    return ((now - start) / settings.window) % 2 == 1;
}

std::uint32_t Selector::Overhead(std::uint64_t program, std::chrono::steady_clock::time_point now) const {
    if (!Selected(program) || !LeanWindow(now)) return 0;
    auto parts = settings.parts;
    if ((parts & ShaderRecompiler::BdaAbi::LeanLoopGuards) != 0u) {
        std::lock_guard lock(mutex);
        if (settings.keepGuards.contains(program) || tripped.contains(program)) parts &= ~ShaderRecompiler::BdaAbi::LeanLoopGuards;
    }
    return parts;
}

void Selector::NoteLoopGuardTrip(std::uint64_t program) {
    std::lock_guard lock(mutex);
    tripped.insert(program);
}

void Selector::AddTiming(std::uint64_t program, bool lean, double ms) {
    std::lock_guard lock(mutex);
    auto& totals = timings[program];
    auto& side = lean ? totals.second : totals.first;
    ++side.count;
    side.ms += ms;
}

std::string Selector::Report() const {
    std::lock_guard lock(mutex);
    char text[256];
    std::snprintf(text, sizeof(text), "[lean-variant] %s, parts 0x%x, %zu programs tripped a loop guard; since start, by program: normal / lean dispatches, avg us, lean saves:", settings.mode == Mode::Alternate ? "alternate" : "on", settings.parts, tripped.size());
    std::string line = text;
    for (const auto& [program, totals] : timings) {
        const auto& [normal, lean] = totals;
        const double normalUs = normal.count != 0 ? normal.ms * 1000.0 / static_cast<double>(normal.count) : 0.0;
        const double leanUs = lean.count != 0 ? lean.ms * 1000.0 / static_cast<double>(lean.count) : 0.0;
        if (normal.count != 0 && lean.count != 0) std::snprintf(text, sizeof(text), " 0x%llx x%llu %.1fus / x%llu %.1fus %.1f%%", static_cast<unsigned long long>(program), static_cast<unsigned long long>(normal.count), normalUs, static_cast<unsigned long long>(lean.count), leanUs, normalUs > 0 ? 100.0 * (normalUs - leanUs) / normalUs : 0.0);
        else std::snprintf(text, sizeof(text), " 0x%llx x%llu %.1fus / x%llu %.1fus", static_cast<unsigned long long>(program), static_cast<unsigned long long>(normal.count), normalUs, static_cast<unsigned long long>(lean.count), leanUs);
        line += text;
    }
    line += '\n';
    return line;
}

Selector& Global() {
    static Selector selector(Parse(std::getenv("APS5_LEAN_SHADER_VARIANT"), std::getenv("APS5_LEAN_SHADER_PROGRAMS"), std::getenv("APS5_LEAN_SHADER_PARTS"), std::getenv("APS5_LEAN_SHADER_KEEP_GUARDS"), std::getenv("APS5_LEAN_SHADER_WINDOW_S"), std::getenv("APS5_PROVE_STORES") != nullptr));
    return selector;
}

std::uint32_t WorkgroupMergeParts(std::uint64_t program) {
    struct Merge {
        bool all = false;
        std::set<std::uint64_t> programs;
        std::uint32_t parts = 0;
    };
    static const Merge merge = [] {
        Merge result;
        const char* factor = std::getenv("APS5_MERGE_WORKGROUPS");
        if (factor == nullptr || *factor == '\0' || std::string_view(factor) == "0" || std::string_view(factor) == "1") return result;
        char* end = nullptr;
        const auto value = std::strtoul(factor, &end, 10);
        result.parts = ShaderRecompiler::BdaAbi::WorkgroupMergeParts(static_cast<std::uint32_t>(value));
        if (end == factor || *end != '\0' || result.parts == 0u) throw std::runtime_error("APS5_MERGE_WORKGROUPS: '" + std::string(factor) + "' is not 2, 4 or 8");
        const char* programs = std::getenv("APS5_MERGE_WORKGROUP_PROGRAMS");
        if (programs == nullptr || *programs == '\0') {
            result.all = true;
            return result;
        }
        std::string list(programs);
        for (auto& character : list) {
            if (character == ';') character = ',';
        }
        result.programs = ParseAddresses(list.c_str(), "APS5_MERGE_WORKGROUP_PROGRAMS", result.all);
        if (!result.all && result.programs.empty()) throw std::runtime_error("APS5_MERGE_WORKGROUP_PROGRAMS names no program");
        return result;
    }();
    if (merge.parts == 0u || !(merge.all || merge.programs.contains(program))) return 0;
    return merge.parts;
}

std::uint32_t CodegenParts(std::uint64_t program) {
    struct Codegen {
        bool all = false;
        std::set<std::uint64_t> programs;
        std::uint32_t parts = 0;
    };
    static const Codegen codegen = [] {
        Codegen result;
        const char* parts = std::getenv("APS5_CODEGEN_VARIANT_PARTS");
        if (parts == nullptr || *parts == '\0') return result;
        char* end = nullptr;
        const auto value = std::strtoul(parts, &end, 0);
        if (end == parts || *end != '\0' || (value & ~ShaderRecompiler::BdaAbi::CodegenAll) != 0) throw std::runtime_error("APS5_CODEGEN_VARIANT_PARTS: '" + std::string(parts) + "' is not a mask of 8 (direct BDA) and 16 (outlining off)");
        result.programs = ParseAddresses(std::getenv("APS5_CODEGEN_VARIANT_PROGRAMS"), "APS5_CODEGEN_VARIANT_PROGRAMS", result.all);
        if (value != 0 && !result.all && result.programs.empty()) throw std::runtime_error("APS5_CODEGEN_VARIANT_PARTS needs APS5_CODEGEN_VARIANT_PROGRAMS: hex program addresses or all");
        result.parts = static_cast<std::uint32_t>(value);
        return result;
    }();
    if (codegen.parts == 0 || !(codegen.all || codegen.programs.contains(program))) return 0;
    return codegen.parts;
}

std::uint32_t Overhead(std::uint64_t program) {
    auto& selector = Global();
    if (!selector.Enabled()) return 0;
    return selector.Overhead(program, std::chrono::steady_clock::now());
}

}
