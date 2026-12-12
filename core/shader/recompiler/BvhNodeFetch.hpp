#ifndef CORE_SHADER_RECOMPILER_BVHNODEFETCH_HPP
#define CORE_SHADER_RECOMPILER_BVHNODEFETCH_HPP

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ShaderRecompiler::BvhNodeFetch {

inline std::vector<std::uint64_t> ParsePrograms(const char* name) {
    std::vector<std::uint64_t> list;
    const char* text = std::getenv(name);
    if (text == nullptr || *text == '\0') return list;
    std::string_view rest(text);
    while (true) {
        const auto separator = rest.find_first_of(",;");
        const std::string item(rest.substr(0, separator));
        char* end = nullptr;
        const auto value = std::strtoull(item.c_str(), &end, 16);
        if (item.empty() || end != item.c_str() + item.size() || value == 0) throw std::runtime_error(std::string(name) + " must be hex program addresses separated by ';' or ','");
        list.push_back(value);
        if (separator == std::string_view::npos) break;
        rest = rest.substr(separator + 1);
    }
    return list;
}

inline bool Listed(const std::vector<std::uint64_t>& programs, std::uint64_t codeAddress) {
    return !programs.empty() && std::find(programs.begin(), programs.end(), codeAddress) != programs.end();
}

inline bool Selected(std::uint64_t codeAddress) {
    static const auto programs = ParsePrograms("APS5_BVH_NODE_FETCH_PROGRAMS");
    return Listed(programs, codeAddress);
}

inline bool ProbeTwiceSelected(std::uint64_t codeAddress) {
    static const auto programs = ParsePrograms("APS5_BVH_PROBE_TWICE_PROGRAMS");
    return Listed(programs, codeAddress);
}

inline bool& EmissionFlag() {
    thread_local bool emitting = false;
    return emitting;
}

inline bool& ProbeTwiceFlag() {
    thread_local bool emitting = false;
    return emitting;
}

class EmissionScope {
public:
    explicit EmissionScope(std::uint64_t codeAddress) : previous(EmissionFlag()), previousTwice(ProbeTwiceFlag()) {
        EmissionFlag() = Selected(codeAddress);
        ProbeTwiceFlag() = ProbeTwiceSelected(codeAddress);
    }
    ~EmissionScope() {
        EmissionFlag() = previous;
        ProbeTwiceFlag() = previousTwice;
    }
    EmissionScope(const EmissionScope&) = delete;
    EmissionScope& operator=(const EmissionScope&) = delete;

private:
    bool previous;
    bool previousTwice;
};

inline bool Emitting() {
    return EmissionFlag();
}

inline bool ProbingTwice() {
    return ProbeTwiceFlag();
}

}

#endif
