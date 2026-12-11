#ifndef SPV_ENABLE_UTILITY_CODE
#define SPV_ENABLE_UTILITY_CODE
#endif
#include "prx/libSceAgcDriver/Graphics/include/SpirvStoreProof.hpp"
#include "SpirvStoredPointers.hpp"
#include "BdaAbi.hpp"
#include <spirv/unified1/GLSL.std.450.h>
#include <spirv/unified1/spirv.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <limits>
#include <optional>
#include <cstdio>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace AgcDriver::Graphics {

namespace {

using Instruction = std::span<const std::uint32_t>;

constexpr std::uint32_t None = std::numeric_limits<std::uint32_t>::max();
constexpr std::uint32_t MaxIds = 0x3fffffu;
constexpr std::uint32_t MaxDepth = 96;
constexpr std::uint32_t MaxEvaluations = 1u << 16u;
constexpr std::uint64_t MaxPointerOffset = 16;
constexpr std::array<std::string_view, 3> WriteLookups{"get_bda_write_pointer", "probe_bda_write_pointer", "get_bda_atomic_pointer"};
constexpr std::array<std::string_view, 2> ReadLookups{"get_bda_pointer", "probe_bda_pointer"};
constexpr std::string_view StorePageLookup = "bda_store_page_pointer";

struct Interval {
    std::uint64_t low = 0;
    std::uint64_t high = std::numeric_limits<std::uint64_t>::max();
};

struct SignedInterval {
    std::int64_t low = 0;
    std::int64_t high = 0;
};

struct Block {
    std::uint32_t label = 0;
    std::uint32_t function = None;
    std::uint32_t condition = 0;
    std::uint32_t whenTrue = 0;
    std::uint32_t whenFalse = 0;
    std::vector<std::uint32_t> successors;
    std::vector<std::uint32_t> predecessors;
    std::uint32_t dominator = None;
    std::uint32_t order = None;
};

struct Function {
    std::uint32_t id = 0;
    std::uint32_t firstBlock = None;
    std::uint32_t blockEnd = None;
    std::vector<std::uint32_t> parameters;
    std::vector<std::uint32_t> callees;
    bool reachable = false;
    bool ordered = false;
};

struct Site {
    Instruction instruction;
    std::uint32_t block = None;
};

enum class Extremum : std::uint8_t { UnsignedMin, UnsignedMax, SignedMin, SignedMax };

struct Choice {
    Extremum kind;
    std::uint32_t left;
    std::uint32_t right;
};

struct Bound {
    std::uint32_t value = 0;
    std::optional<std::uint64_t> limit;
};

std::uint32_t opcodeOf(Instruction instruction) {
    return instruction[0] & 0xffffu;
}

std::string_view textOf(Instruction literal) {
    const std::string_view text(reinterpret_cast<const char*>(literal.data()), literal.size_bytes());
    return text.substr(0, text.find('\0'));
}

std::uint64_t widthMask(std::uint32_t width) {
    return width >= 64u ? std::numeric_limits<std::uint64_t>::max() : (std::uint64_t{1} << width) - 1u;
}

Interval whole(std::uint32_t width) {
    return {0, widthMask(width)};
}

Interval joined(const Interval& left, const Interval& right) {
    return {std::min(left.low, right.low), std::max(left.high, right.high)};
}

std::uint64_t onesThrough(std::uint64_t value) {
    return value == 0 ? 0 : std::numeric_limits<std::uint64_t>::max() >> std::countl_zero(value);
}

SignedInterval signedOf(const Interval& value, std::uint32_t width) {
    const auto sign = std::uint64_t{1} << (width - 1u);
    const auto extend = [&](std::uint64_t bits) { return static_cast<std::int64_t>((bits ^ sign) - sign); };
    if (value.high < sign || value.low >= sign) return {extend(value.low), extend(value.high)};
    return {extend(sign), extend(sign - 1u)};
}

Interval unsignedOf(const SignedInterval& value, std::uint32_t width) {
    if (value.low < 0 && value.high >= 0) return whole(width);
    return {static_cast<std::uint64_t>(value.low) & widthMask(width), static_cast<std::uint64_t>(value.high) & widthMask(width)};
}

Extremum opposite(Extremum kind) {
    switch (kind) {
    case Extremum::UnsignedMin: return Extremum::UnsignedMax;
    case Extremum::UnsignedMax: return Extremum::UnsignedMin;
    case Extremum::SignedMin: return Extremum::SignedMax;
    case Extremum::SignedMax: return Extremum::SignedMin;
    }
    return kind;
}

Interval extremumOfIntervals(Extremum kind, const Interval& left, const Interval& right, std::uint32_t width) {
    if (kind == Extremum::UnsignedMin) return {std::min(left.low, right.low), std::min(left.high, right.high)};
    if (kind == Extremum::UnsignedMax) return {std::max(left.low, right.low), std::max(left.high, right.high)};
    const auto first = signedOf(left, width);
    const auto second = signedOf(right, width);
    if (kind == Extremum::SignedMin) return unsignedOf({std::min(first.low, second.low), std::min(first.high, second.high)}, width);
    return unsignedOf({std::max(first.low, second.low), std::max(first.high, second.high)}, width);
}

Interval binaryOfIntervals(spv::Op opcode, std::uint32_t width, const Interval& left, const Interval& right) {
    const auto limit = widthMask(width);
    const bool fixed = right.low == right.high;
    switch (opcode) {
    case spv::OpIAdd:
        return right.high <= limit && left.high <= limit - right.high ? Interval{left.low + right.low, left.high + right.high} : whole(width);
    case spv::OpISub:
        return left.low >= right.high ? Interval{left.low - right.high, left.high - right.low} : whole(width);
    case spv::OpShiftLeftLogical:
        return fixed && right.low < width && left.high <= limit >> right.low ? Interval{left.low << right.low, left.high << right.low} : whole(width);
    case spv::OpShiftRightLogical:
        return fixed && right.low < width ? Interval{left.low >> right.low, left.high >> right.low} : whole(width);
    case spv::OpBitwiseOr:
        return {std::max(left.low, right.low), left.high <= limit - right.high ? std::min(left.high + right.high, onesThrough(left.high | right.high)) : onesThrough(left.high | right.high)};
    case spv::OpBitwiseAnd: {
        const auto cleared = ~right.low & limit;
        if (fixed && cleared == onesThrough(cleared)) return {left.low & right.low, left.high & right.low};
        return {0, std::min(left.high, right.high)};
    }
    default:
        return whole(width);
    }
}

constexpr std::uint32_t MaxCounterDepth = 8;
constexpr std::uint32_t MaxBaseDepth = 256;
constexpr std::uint32_t MaxBaseRounds = 32;
constexpr std::size_t MaxBaseVisits = std::size_t{1} << 20u;
constexpr std::size_t MaxBaseWords = 64;
constexpr std::size_t MaxKeptConstants = 8;
constexpr std::uint32_t MaxIndexDepth = 8;

std::atomic<bool> provenForTest{false};

enum class BaseKind : std::uint8_t { Pending, Low, Offset, High, Bases, Unknown };

struct BaseValue {
    BaseKind kind = BaseKind::Pending;
    std::vector<StoreBaseWord> halves;
    std::vector<StoreBase> bases;
    StoreBaseRefusal reason = StoreBaseRefusal::None;
    std::uint32_t detail = 0;
    std::vector<StoreBaseWord> lows;
    std::vector<StoreBaseWord> highs;
    bool zero = false;

    bool operator==(const BaseValue& other) const = default;
};

struct NarrowMemo {
    BaseValue value;
    std::uint32_t pass = 0;
    bool settled = false;
};

struct WordIndex {
    bool specialized = false;
    std::uint32_t specId = 0;
    std::uint32_t specDefault = 0;
    std::uint32_t offset = 0;
};

template<typename T>
void addUnique(std::vector<T>& into, const T& value) {
    if (std::ranges::find(into, value) == into.end()) into.push_back(value);
}

template<typename T>
void addAll(std::vector<T>& into, const std::vector<T>& values) {
    for (const auto& value : values) addUnique(into, value);
}

StoreBaseWord constantWord(std::uint64_t value) {
    StoreBaseWord word;
    word.index = static_cast<std::uint32_t>(value);
    return word;
}

bool offsetLike(BaseKind kind) {
    return kind == BaseKind::Offset || kind == BaseKind::Low;
}

BaseValue unknownValue(StoreBaseRefusal reason = StoreBaseRefusal::Other, std::uint32_t detail = 0) {
    return {BaseKind::Unknown, {}, {}, reason, detail};
}

BaseValue offsetValue() {
    return {BaseKind::Offset, {}, {}};
}

BaseValue hinted(BaseValue value, const BaseValue& from) {
    if (value.reason == StoreBaseRefusal::None) {
        value.reason = from.reason;
        value.detail = from.detail;
    }
    return value;
}

BaseValue refusedBy(const BaseValue& left, const BaseValue& right, StoreBaseRefusal reason, std::uint32_t detail) {
    if (left.kind == BaseKind::Unknown) return left;
    if (right.kind == BaseKind::Unknown) return right;
    return unknownValue(reason, detail);
}

BaseValue joinBases(const BaseValue& left, const BaseValue& right) {
    if (left.kind == BaseKind::Pending) return right;
    if (right.kind == BaseKind::Pending) return left;
    if (left.kind == BaseKind::Unknown) return left;
    if (right.kind == BaseKind::Unknown) return right;
    if (left.kind == BaseKind::Bases && right.kind == BaseKind::Offset && right.zero) return left;
    if (right.kind == BaseKind::Bases && left.kind == BaseKind::Offset && left.zero) return right;
    if (offsetLike(left.kind) && offsetLike(right.kind) && left.kind != right.kind) return hinted(hinted(offsetValue(), left), right);
    if (left.kind != right.kind) return unknownValue(StoreBaseRefusal::PairShape, 2u | static_cast<std::uint32_t>(left.kind) << 8u | static_cast<std::uint32_t>(right.kind) << 12u);
    auto result = left;
    addAll(result.halves, right.halves);
    addAll(result.bases, right.bases);
    result.zero = left.zero && right.zero;
    return hinted(result, right);
}

bool pairsWith(const StoreBaseWord& low, const StoreBaseWord& high) {
    return low.source != StoreBaseWord::Source::Constant && high.source == low.source && high.set == low.set && high.binding == low.binding && high.specialized == low.specialized && high.specId == low.specId && high.specDefault == low.specDefault && high.arrayed == low.arrayed && high.element == low.element && high.index == low.index + 1u;
}

BaseValue composeBases(const std::vector<StoreBaseWord>& lows, const std::vector<StoreBaseWord>& highs) {
    BaseValue result{BaseKind::Bases, {}, {}};
    for (const auto& low : lows) {
        for (const auto& high : highs) {
            if (pairsWith(low, high)) addUnique(result.bases, StoreBase{low, high});
        }
    }
    if (result.bases.empty() && highs.size() == 1u && highs.front().source == StoreBaseWord::Source::Constant) {
        for (const auto& low : lows) {
            if (low.source != StoreBaseWord::Source::Constant) addUnique(result.bases, StoreBase{low, highs.front()});
        }
        if (result.bases.empty() && lows.size() == 1u) result.bases.push_back({lows.front(), highs.front()});
    }
    if (!result.bases.empty()) return result;
    const bool smallHighs = std::ranges::all_of(highs, [](const StoreBaseWord& high) { return high.source == StoreBaseWord::Source::Constant || (high.mask & ~0xfu) == 0u; });
    const bool absoluteHigh = highs.size() == 1u && highs.front().source == StoreBaseWord::Source::Constant && highs.front().index != 0u;
    if (!highs.empty() && smallHighs && !absoluteHigh) return offsetValue();
    auto refused = unknownValue(StoreBaseRefusal::PairShape, 1u);
    const auto shown = [](std::vector<StoreBaseWord> words) {
        std::ranges::stable_partition(words, [](const StoreBaseWord& word) { return word.source != StoreBaseWord::Source::Constant; });
        words.resize(std::min<std::size_t>(words.size(), 4u));
        return words;
    };
    refused.lows = shown(lows);
    refused.highs = shown(highs);
    return refused;
}

BaseValue maskedBy(BaseValue value, std::uint32_t mask) {
    if (value.kind != BaseKind::Low) return value;
    std::vector<StoreBaseWord> halves;
    for (auto half : value.halves) {
        if (half.source == StoreBaseWord::Source::Constant) half.index &= mask;
        else half.mask &= mask;
        addUnique(halves, half);
    }
    value.halves = std::move(halves);
    return value;
}

std::string describeWord(const StoreBaseWord& word) {
    char text[96];
    const auto spec = word.specialized ? "spec" + std::to_string(word.specId) + "+" : std::string();
    if (word.source == StoreBaseWord::Source::Constant) std::snprintf(text, sizeof(text), "0x%x", word.index);
    else if (word.source == StoreBaseWord::Source::Push) std::snprintf(text, sizeof(text), "push[%s%u]", spec.c_str(), word.index);
    else if (word.arrayed) std::snprintf(text, sizeof(text), "set%u.binding%u[%u][%s%u]", word.set, word.binding, word.element, spec.c_str(), word.index);
    else std::snprintf(text, sizeof(text), "set%u.binding%u[%s%u]", word.set, word.binding, spec.c_str(), word.index);
    std::string result = text;
    if (word.mask != 0xffffffffu) {
        std::snprintf(text, sizeof(text), "&0x%x", word.mask);
        result += text;
    }
    return result;
}

std::string describeHalves(const std::vector<StoreBaseWord>& lows, const std::vector<StoreBaseWord>& highs) {
    if (lows.empty() && highs.empty()) return {};
    std::string text = "low {";
    for (std::size_t index = 0; index < lows.size(); ++index) text += (index == 0 ? "" : ", ") + describeWord(lows[index]);
    text += "} high {";
    for (std::size_t index = 0; index < highs.size(); ++index) text += (index == 0 ? "" : ", ") + describeWord(highs[index]);
    return text + "}";
}

BaseValue sumBases(const BaseValue& left, const BaseValue& right) {
    if (left.kind == BaseKind::Unknown) return left;
    if (right.kind == BaseKind::Unknown) return right;
    if (left.kind == BaseKind::Pending || right.kind == BaseKind::Pending) return {};
    if (left.kind == BaseKind::Low && right.kind == BaseKind::High) return composeBases(left.halves, right.halves);
    if (left.kind == BaseKind::High && right.kind == BaseKind::Low) return composeBases(right.halves, left.halves);
    if (left.kind == BaseKind::Bases && right.kind == BaseKind::Bases) {
        auto result = left;
        addAll(result.bases, right.bases);
        return result;
    }
    if (left.kind == BaseKind::Bases && offsetLike(right.kind)) return left;
    if (right.kind == BaseKind::Bases && offsetLike(left.kind)) return right;
    if (left.kind == BaseKind::High && right.kind == BaseKind::Offset) return left;
    if (right.kind == BaseKind::High && left.kind == BaseKind::Offset) return right;
    if (left.kind == BaseKind::Low && right.kind == BaseKind::Low) {
        auto result = left;
        addAll(result.halves, right.halves);
        return result;
    }
    if (left.kind == BaseKind::Low && right.kind == BaseKind::Offset) return left;
    if (right.kind == BaseKind::Low && left.kind == BaseKind::Offset) return right;
    if (left.kind == BaseKind::Offset && right.kind == BaseKind::Offset) return hinted(hinted(offsetValue(), left), right);
    return unknownValue(StoreBaseRefusal::PairShape, 3u);
}

class StoreProof {
public:
    explicit StoreProof(Instruction words) : words(words) {}

    bool Holds() {
        if (!readable()) return false;
        markReachable();
        return storesComeFromLookups() && lookupsMissGuestMemory();
    }

    StoreBaseAnalysis Bases() {
        const auto refuse = [](StoreBaseRefusal reason, std::uint32_t detail) { return StoreBaseAnalysis{std::nullopt, reason, detail}; };
        if (!readable()) return refuse(StoreBaseRefusal::NoAnalysis, 1u);
        markReachable();
        if (!storesComeFromLookups()) return refuse(StoreBaseRefusal::NoAnalysis, 2u);
        std::vector<std::uint32_t> roots;
        for (const auto lookup : writeLookups) {
            const auto found = calls.find(lookup);
            if (found == calls.end()) continue;
            for (const auto& call : found->second) {
                if (!functionAt(call.block).reachable) continue;
                if (call.instruction.size() != 7u) return refuse(StoreBaseRefusal::Other, 5u);
                roots.push_back(call.instruction[4]);
            }
        }
        for (round = 1;; ++round) {
            if (round > MaxBaseRounds) return refuse(StoreBaseRefusal::GaveUp, 3u);
            grew = false;
            visits = 0;
            for (const auto root : roots) static_cast<void>(wideOf(root, 0u));
            if (gaveUp) return refuse(StoreBaseRefusal::GaveUp, gaveUpDetail);
            if (!grew) break;
        }
        std::vector<StoreBase> result;
        for (const auto root : roots) {
            const auto found = wideValues.find(root);
            if (found == wideValues.end()) return refuse(StoreBaseRefusal::Other, 6u);
            const auto& value = found->second.first;
            switch (value.kind) {
            case BaseKind::Bases: addAll(result, value.bases); continue;
            case BaseKind::Unknown: {
                auto refused = refuse(value.reason, value.detail);
                refused.text = "root %" + std::to_string(root);
                if (joinRefusedAt != 0u) refused.text += " join %" + std::to_string(joinRefusedAt);
                if (indexRefusedAt != 0u) refused.text += " index %" + std::to_string(indexRefusedAt);
                if (const auto halves = describeHalves(value.lows, value.highs); !halves.empty()) refused.text += " " + halves;
                return refused;
            }
            case BaseKind::Offset: return refuse(value.reason != StoreBaseRefusal::None ? value.reason : StoreBaseRefusal::PairShape, value.reason != StoreBaseRefusal::None ? value.detail : 7u);
            case BaseKind::High: return refuse(StoreBaseRefusal::PairShape, 8u);
            case BaseKind::Low: return refuse(StoreBaseRefusal::PairShape, 9u);
            case BaseKind::Pending: return refuse(StoreBaseRefusal::Other, 7u);
            }
        }
        return {std::move(result), StoreBaseRefusal::None, 0u};
    }

    bool StoresAt(std::uint32_t counter) {
        if (!readable()) return false;
        markReachable();
        return std::ranges::any_of(writeLookups, [&](std::uint32_t lookup) {
            const auto found = calls.find(lookup);
            return found != calls.end() && std::ranges::any_of(found->second, [&](const Site& call) {
                return functionAt(call.block).reachable && call.instruction.size() == 7u && passes(call.instruction[6], counter, MaxCounterDepth);
            });
        });
    }

private:
    bool readable() {
        return words.size() >= 5 && words[0] == spv::MagicNumber && words[3] <= MaxIds && parse();
    }

    bool passes(std::uint32_t id, std::uint32_t value, std::uint32_t depth) const {
        const auto instruction = definition(id);
        if (instruction.empty()) return false;
        if (const auto constant = constantOf(instruction); constant.has_value()) return *constant == value;
        if (depth == 0u || opcodeOf(instruction) != spv::OpFunctionParameter) return false;
        const auto [index, position] = parameterOf.at(id);
        const auto found = calls.find(functions[index].id);
        return found != calls.end() && std::ranges::any_of(found->second, [&](const Site& call) {
            return functionAt(call.block).reachable && call.instruction.size() == 4u + functions[index].parameters.size() && passes(call.instruction[4 + position], value, depth - 1u);
        });
    }

    bool parse() {
        definitions.assign(words[3], 0u);
        widths.assign(words[3], 0u);
        for (std::size_t at = 5; at < words.size();) {
            const auto count = words[at] >> 16u;
            if (count == 0 || at + count > words.size() || !parseInstruction(words.subspan(at, count), static_cast<std::uint32_t>(at))) return false;
            at += count;
        }
        return true;
    }

    bool define(std::uint32_t id, std::uint32_t at) {
        if (id == 0 || id >= definitions.size() || definitions[id] != 0u) return false;
        definitions[id] = at;
        return true;
    }

    bool parseInstruction(Instruction instruction, std::uint32_t at) {
        const auto opcode = static_cast<spv::Op>(opcodeOf(instruction));
        const auto size = instruction.size();
        if (opcode == spv::OpDecorate && size == 4u) noteDecoration(instruction);
        switch (opcode) {
        case spv::OpName:
            if (size > 2) noteName(instruction[1], textOf(instruction.subspan(2)));
            return true;
        case spv::OpExtInstImport:
            if (size > 2 && textOf(instruction.subspan(2)) == "GLSL.std.450") extendedSet = instruction[1];
            return true;
        case spv::OpEntryPoint:
            if (size > 2) entries.push_back(instruction[2]);
            return true;
        case spv::OpTypeInt:
            if (size != 4 || instruction[1] >= widths.size()) return false;
            if (instruction[2] <= 64u && std::has_single_bit(instruction[2])) widths[instruction[1]] = instruction[2];
            return true;
        case spv::OpTypePointer:
        case spv::OpTypeUntypedPointerKHR:
            if (size > 2 && instruction[2] == spv::StorageClassPhysicalStorageBuffer) physicalTypes.insert(instruction[1]);
            if (size == 4) pointees[instruction[1]] = instruction[3];
            return true;
        case spv::OpTypeArray:
        case spv::OpTypeRuntimeArray:
            if (size > 2) arrayTypes.insert(instruction[1]);
            return true;
        case spv::OpFunction:
            return size == 5 && beginFunction(instruction[2]);
        case spv::OpFunctionParameter:
            return size == 3 && !functions.empty() && addParameter(instruction[2]) && define(instruction[2], at);
        case spv::OpLabel:
            return size == 2 && !functions.empty() && beginBlock(instruction[1]);
        default:
            break;
        }
        if (current != None && !parseBody(opcode, instruction)) return false;
        bool result = false;
        bool typed = false;
        spv::HasResultAndType(opcode, &result, &typed);
        return !result || !typed || (size > 2 && define(instruction[2], at));
    }

    bool parseBody(spv::Op opcode, Instruction instruction) {
        auto& block = blocks[current];
        switch (opcode) {
        case spv::OpBranch:
            if (instruction.size() != 2) return false;
            block.successors = {instruction[1]};
            return true;
        case spv::OpBranchConditional:
            if (instruction.size() < 4) return false;
            block.condition = instruction[1];
            block.whenTrue = instruction[2];
            block.whenFalse = instruction[3];
            block.successors = {instruction[2], instruction[3]};
            return true;
        case spv::OpSwitch:
            return instruction.size() > 2 && parseSwitch(block, instruction);
        case spv::OpFunctionCall:
            if (instruction.size() < 4) return false;
            functions.back().callees.push_back(instruction[3]);
            calls[instruction[3]].push_back({instruction, current});
            return true;
        case spv::OpExtInst:
            extensions.push_back({instruction, current});
            return true;
        default:
            if (PointerOperandStored(static_cast<std::uint32_t>(opcode), instruction) != 0u) stores.push_back({instruction, current});
            return true;
        }
    }

    bool parseSwitch(Block& block, Instruction instruction) const {
        const auto selector = definition(instruction[1]);
        const auto width = selector.size() > 2 ? widthOf(selector[1]) : 0u;
        if (width == 0u) return false;
        block.successors = {instruction[2]};
        const std::size_t literal = width > 32u ? 2u : 1u;
        for (std::size_t at = 3 + literal; at < instruction.size(); at += literal + 1u) block.successors.push_back(instruction[at]);
        return true;
    }

    void noteName(std::uint32_t id, std::string_view name) {
        if (std::ranges::find(WriteLookups, name) != WriteLookups.end()) writeLookups.insert(id);
        if (std::ranges::find(ReadLookups, name) != ReadLookups.end()) readLookups.insert(id);
        if (name == StorePageLookup) storePageLookups.insert(id);
    }

    bool beginFunction(std::uint32_t id) {
        const auto block = static_cast<std::uint32_t>(blocks.size());
        current = None;
        if (!functionOf.emplace(id, static_cast<std::uint32_t>(functions.size())).second) return false;
        functions.push_back({id, block, block, {}, {}});
        return true;
    }

    bool addParameter(std::uint32_t id) {
        auto& parameters = functions.back().parameters;
        parameterOf.emplace(id, std::pair{static_cast<std::uint32_t>(functions.size() - 1u), static_cast<std::uint32_t>(parameters.size())});
        parameters.push_back(id);
        return true;
    }

    bool beginBlock(std::uint32_t label) {
        current = static_cast<std::uint32_t>(blocks.size());
        if (!blockOf.emplace(label, current).second) return false;
        blocks.emplace_back();
        blocks.back().label = label;
        blocks.back().function = static_cast<std::uint32_t>(functions.size() - 1u);
        functions.back().blockEnd = current + 1u;
        return true;
    }

    void markReachable() {
        auto pending = entries;
        while (!pending.empty()) {
            const auto found = functionOf.find(pending.back());
            pending.pop_back();
            if (found == functionOf.end() || functions[found->second].reachable) continue;
            auto& function = functions[found->second];
            function.reachable = true;
            pending.insert(pending.end(), function.callees.begin(), function.callees.end());
        }
    }

    const Function& functionAt(std::uint32_t block) const {
        return functions[blocks[block].function];
    }

    Instruction definition(std::uint32_t id) const {
        if (id >= definitions.size() || definitions[id] == 0u) return {};
        const auto at = definitions[id];
        return words.subspan(at, words[at] >> 16u);
    }

    Instruction definition(std::uint32_t id, spv::Op opcode, std::size_t size) const {
        const auto instruction = definition(id);
        return instruction.size() == size && opcodeOf(instruction) == static_cast<std::uint32_t>(opcode) ? instruction : Instruction{};
    }

    std::uint32_t widthOf(std::uint32_t type) const {
        return type < widths.size() ? widths[type] : 0u;
    }

    std::optional<std::uint64_t> constantOf(Instruction instruction) const {
        const auto width = widthOf(instruction[1]);
        if (width == 0u) return std::nullopt;
        if (opcodeOf(instruction) == spv::OpConstantNull) return 0u;
        if (opcodeOf(instruction) != spv::OpConstant || instruction.size() != (width > 32u ? 5u : 4u)) return std::nullopt;
        const auto high = width > 32u ? std::uint64_t{instruction[4]} << 32u : 0u;
        return (high | instruction[3]) & widthMask(width);
    }

    bool lookedUp(std::uint32_t pointer) const {
        const auto converted = definition(pointer, spv::OpConvertUToPtr, 4u);
        if (converted.empty()) return false;
        auto address = converted[3];
        if (const auto sum = definition(address, spv::OpIAdd, 5u); !sum.empty()) {
            const auto offset = definition(sum[4]);
            if (offset.empty() || constantOf(offset).value_or(None) > MaxPointerOffset) return false;
            address = sum[3];
        }
        const auto call = definition(address, spv::OpFunctionCall, 7u);
        return !call.empty() && writeLookups.contains(call[3]);
    }

    bool inStorePageLookup(std::uint32_t block) const {
        const auto id = functionAt(block).id;
        const auto callers = calls.find(id);
        return storePageLookups.contains(id) && callers != calls.end() && std::ranges::all_of(callers->second, [&](const Site& call) {
            const auto caller = functionAt(call.block).id;
            return writeLookups.contains(caller) || readLookups.contains(caller);
        });
    }

    bool storesComeFromLookups() const {
        std::optional<std::unordered_set<std::uint32_t>> header;
        for (const auto& [instruction, block] : stores) {
            if (!functionAt(block).reachable) continue;
            const auto pointer = PointerOperandStored(opcodeOf(instruction), instruction);
            const auto defined = definition(pointer);
            if (defined.empty()) return false;
            if (!physicalTypes.contains(defined[1]) || lookedUp(pointer) || inStorePageLookup(block)) continue;
            if (!header.has_value()) header = HeapHeaderPointers(words);
            if (!header->contains(pointer)) return false;
        }
        return std::ranges::none_of(extensions, [&](const Site& site) {
            return functionAt(site.block).reachable && std::ranges::any_of(site.instruction.subspan(std::min<std::size_t>(5u, site.instruction.size())), [&](std::uint32_t operand) {
                const auto defined = definition(operand);
                return !defined.empty() && physicalTypes.contains(defined[1]);
            });
        });
    }

    bool lookupsMissGuestMemory() {
        return std::ranges::all_of(writeLookups, [&](std::uint32_t lookup) {
            const auto found = calls.find(lookup);
            return found == calls.end() || std::ranges::all_of(found->second, [&](const Site& call) {
                return !functionAt(call.block).reachable || (call.instruction.size() == 7u && evaluate(call.instruction[4], call.block, 0u).low >= ShaderRecompiler::BdaAbi::WrittenAddressLimit);
            });
        });
    }

    void orderBlocks(Function& function) {
        function.ordered = true;
        std::vector<std::uint32_t> postorder;
        std::vector<std::pair<std::uint32_t, std::size_t>> walk{{function.firstBlock, 0u}};
        std::vector<bool> seen(function.blockEnd - function.firstBlock, false);
        seen[0] = true;
        while (!walk.empty()) {
            const auto at = walk.back().first;
            const auto next = walk.back().second++;
            if (next == blocks[at].successors.size()) {
                blocks[at].order = static_cast<std::uint32_t>(postorder.size());
                postorder.push_back(at);
                walk.pop_back();
                continue;
            }
            const auto successor = blockOf.find(blocks[at].successors[next]);
            if (successor == blockOf.end() || blocks[successor->second].function != blocks[at].function) continue;
            blocks[successor->second].predecessors.push_back(at);
            if (seen[successor->second - function.firstBlock]) continue;
            seen[successor->second - function.firstBlock] = true;
            walk.emplace_back(successor->second, 0u);
        }
        blocks[function.firstBlock].dominator = function.firstBlock;
        for (bool changed = true; changed;) {
            changed = false;
            for (auto at = postorder.rbegin(); at != postorder.rend(); ++at) {
                if (*at == function.firstBlock) continue;
                auto dominator = None;
                for (const auto predecessor : blocks[*at].predecessors) {
                    if (blocks[predecessor].dominator != None) dominator = dominator == None ? predecessor : commonDominator(dominator, predecessor);
                }
                changed = changed || dominator != blocks[*at].dominator;
                blocks[*at].dominator = dominator;
            }
        }
    }

    std::uint32_t commonDominator(std::uint32_t left, std::uint32_t right) const {
        while (left != right) {
            while (blocks[left].order < blocks[right].order) left = blocks[left].dominator;
            while (blocks[right].order < blocks[left].order) right = blocks[right].dominator;
        }
        return left;
    }

    const std::unordered_map<std::uint32_t, bool>& factsAt(std::uint32_t block) {
        const auto [found, added] = facts.try_emplace(block);
        auto& result = found->second;
        if (!added) return result;
        auto& function = functions[blocks[block].function];
        if (!function.ordered) orderBlocks(function);
        std::vector<std::pair<std::uint32_t, bool>> known;
        for (auto at = block; blocks[at].dominator != None && blocks[at].dominator != at; at = blocks[at].dominator) {
            if (blocks[at].predecessors.size() != 1u) continue;
            const auto& branch = blocks[blocks[at].predecessors[0]];
            if (branch.condition != 0u) known.emplace_back(branch.condition, branch.whenTrue == blocks[at].label);
        }
        while (!known.empty()) {
            const auto [id, holds] = known.back();
            known.pop_back();
            if (!result.emplace(id, holds).second) continue;
            if (const auto inverted = definition(id, spv::OpLogicalNot, 4u); !inverted.empty()) known.emplace_back(inverted[3], !holds);
            if (const auto both = definition(id, holds ? spv::OpLogicalAnd : spv::OpLogicalOr, 5u); !both.empty()) {
                known.emplace_back(both[3], holds);
                known.emplace_back(both[4], holds);
            }
        }
        return result;
    }

    Interval evaluate(std::uint32_t id, std::uint32_t block, std::uint32_t depth) {
        const auto instruction = definition(id);
        if (instruction.empty()) return {};
        if (const auto value = constantOf(instruction); value.has_value()) return {*value, *value};
        const auto width = widthOf(instruction[1]);
        if (width == 0u) return {};
        const auto key = std::uint64_t{block} << 32u | id;
        if (const auto found = values.find(key); found != values.end()) return found->second;
        if (depth >= MaxDepth || values.size() >= MaxEvaluations) return whole(width);
        values.emplace(key, whole(width));
        const auto result = compute(instruction, width, block, depth + 1u);
        values[key] = result;
        return result;
    }

    Interval compute(Instruction instruction, std::uint32_t width, std::uint32_t block, std::uint32_t depth) {
        const auto opcode = static_cast<spv::Op>(opcodeOf(instruction));
        switch (opcode) {
        case spv::OpFunctionParameter:
            return ofParameter(instruction[2], width, depth);
        case spv::OpPhi:
            return ofPhi(instruction, width, depth);
        case spv::OpSelect:
            return instruction.size() == 6u ? ofSelect(instruction, width, block, depth) : whole(width);
        case spv::OpExtInst:
            return ofChoice(instruction[2], width, block, depth);
        case spv::OpCopyObject:
        case spv::OpUConvert:
        case spv::OpSConvert:
        case spv::OpBitcast:
            return instruction.size() == 4u ? ofConversion(opcode, instruction[3], width, block, depth) : whole(width);
        case spv::OpISub:
            if (const auto clamped = ofClamp(instruction, width, block, depth); clamped.has_value()) return *clamped;
            [[fallthrough]];
        case spv::OpIAdd:
        case spv::OpShiftLeftLogical:
        case spv::OpShiftRightLogical:
        case spv::OpBitwiseOr:
        case spv::OpBitwiseAnd:
            return instruction.size() == 5u ? binaryOfIntervals(opcode, width, evaluate(instruction[3], block, depth), evaluate(instruction[4], block, depth)) : whole(width);
        default:
            return whole(width);
        }
    }

    Interval ofConversion(spv::Op opcode, std::uint32_t id, std::uint32_t width, std::uint32_t block, std::uint32_t depth) {
        const auto source = definition(id);
        const auto from = source.empty() ? 0u : widthOf(source[1]);
        if (from == 0u || (opcode == spv::OpBitcast && from != width)) return whole(width);
        const auto value = evaluate(id, block, depth);
        const auto limit = opcode == spv::OpSConvert ? std::min(widthMask(from) >> 1u, widthMask(width)) : widthMask(width);
        return value.high <= limit ? value : whole(width);
    }

    Interval ofParameter(std::uint32_t id, std::uint32_t width, std::uint32_t depth) {
        const auto [index, position] = parameterOf.at(id);
        const auto& function = functions[index];
        const auto found = calls.find(function.id);
        if (found == calls.end() || std::ranges::find(entries, function.id) != entries.end()) return whole(width);
        std::optional<Interval> result;
        for (const auto& [instruction, block] : found->second) {
            if (!functionAt(block).reachable) continue;
            if (instruction.size() != 4u + function.parameters.size()) return whole(width);
            const auto value = evaluate(instruction[4 + position], block, depth);
            result = result.has_value() ? joined(*result, value) : value;
        }
        return result.value_or(whole(width));
    }

    Interval ofPhi(Instruction instruction, std::uint32_t width, std::uint32_t depth) {
        std::optional<Interval> result;
        for (std::size_t at = 3; at + 1 < instruction.size(); at += 2) {
            const auto from = blockOf.find(instruction[at + 1]);
            if (from == blockOf.end()) return whole(width);
            const auto value = evaluate(instruction[at], from->second, depth);
            result = result.has_value() ? joined(*result, value) : value;
        }
        return result.value_or(whole(width));
    }

    Interval ofSelect(Instruction instruction, std::uint32_t width, std::uint32_t block, std::uint32_t depth) {
        const auto& known = factsAt(block);
        if (const auto fact = known.find(instruction[3]); fact != known.end()) return evaluate(instruction[fact->second ? 4 : 5], block, depth);
        if (choiceOf(instruction[2]).has_value()) return ofChoice(instruction[2], width, block, depth);
        return joined(evaluate(instruction[4], block, depth), evaluate(instruction[5], block, depth));
    }

    Interval ofChoice(std::uint32_t id, std::uint32_t width, std::uint32_t block, std::uint32_t depth) {
        const auto choice = choiceOf(id);
        return choice.has_value() ? extremumOfIntervals(choice->kind, evaluate(choice->left, block, depth), evaluate(choice->right, block, depth), width) : whole(width);
    }

    std::optional<Choice> choiceOf(std::uint32_t id) const {
        if (const auto select = definition(id, spv::OpSelect, 6u); !select.empty()) return choiceOfSelect(select);
        const auto extended = definition(id, spv::OpExtInst, 7u);
        if (extended.empty() || extended[3] != extendedSet) return std::nullopt;
        switch (extended[4]) {
        case GLSLstd450UMin: return Choice{Extremum::UnsignedMin, extended[5], extended[6]};
        case GLSLstd450UMax: return Choice{Extremum::UnsignedMax, extended[5], extended[6]};
        case GLSLstd450SMin: return Choice{Extremum::SignedMin, extended[5], extended[6]};
        case GLSLstd450SMax: return Choice{Extremum::SignedMax, extended[5], extended[6]};
        default: return std::nullopt;
        }
    }

    std::optional<Choice> choiceOfSelect(Instruction select) const {
        const auto compared = definition(select[3]);
        if (compared.size() != 5u) return std::nullopt;
        auto kind = Extremum::UnsignedMin;
        switch (static_cast<spv::Op>(opcodeOf(compared))) {
        case spv::OpULessThan:
        case spv::OpULessThanEqual:
            break;
        case spv::OpUGreaterThan:
        case spv::OpUGreaterThanEqual:
            kind = Extremum::UnsignedMax;
            break;
        case spv::OpSLessThan:
        case spv::OpSLessThanEqual:
            kind = Extremum::SignedMin;
            break;
        case spv::OpSGreaterThan:
        case spv::OpSGreaterThanEqual:
            kind = Extremum::SignedMax;
            break;
        default:
            return std::nullopt;
        }
        if (compared[3] == select[4] && compared[4] == select[5]) return Choice{kind, select[4], select[5]};
        if (compared[3] == select[5] && compared[4] == select[4]) return Choice{opposite(kind), select[4], select[5]};
        return std::nullopt;
    }

    bool addBound(Bound& bound, std::uint32_t id, Extremum kind, std::uint32_t width, std::uint32_t depth) const {
        const auto instruction = definition(id);
        if (instruction.empty()) return false;
        if (const auto value = constantOf(instruction); value.has_value()) {
            bound.limit = bound.limit.has_value() ? extremumOfIntervals(kind, {*bound.limit, *bound.limit}, {*value, *value}, width).low : *value;
            return true;
        }
        const auto choice = choiceOf(id);
        if (depth != 0u && choice.has_value() && choice->kind == kind) return addBound(bound, choice->left, kind, width, depth - 1u) && addBound(bound, choice->right, kind, width, depth - 1u);
        if (bound.value != 0u && bound.value != id) return false;
        bound.value = id;
        return true;
    }

    bool addTerms(Bound& sum, std::uint32_t id, std::uint32_t width, std::uint32_t depth) const {
        const auto instruction = definition(id);
        if (instruction.empty()) return false;
        if (const auto value = constantOf(instruction); value.has_value()) {
            sum.limit = (sum.limit.value_or(0u) + *value) & widthMask(width);
            return true;
        }
        if (const auto parts = definition(id, spv::OpIAdd, 5u); depth != 0u && !parts.empty()) return addTerms(sum, parts[3], width, depth - 1u) && addTerms(sum, parts[4], width, depth - 1u);
        if (sum.value != 0u) return false;
        sum.value = id;
        return true;
    }

    std::optional<Interval> ofClamp(Instruction instruction, std::uint32_t width, std::uint32_t block, std::uint32_t depth) {
        const auto inner = instruction.size() == 5u ? definition(instruction[3], spv::OpISub, 5u) : Instruction{};
        const auto first = inner.empty() ? std::nullopt : choiceOf(inner[4]);
        if (!first.has_value()) return std::nullopt;
        Bound sum;
        std::array<Bound, 2> bounds;
        if (!addTerms(sum, inner[3], width, 2u) || !addBound(bounds[0], inner[4], first->kind, width, 2u) || !addBound(bounds[1], instruction[4], opposite(first->kind), width, 2u)) return std::nullopt;
        if (sum.value == 0u || bounds[0].value != sum.value || bounds[1].value != sum.value || !bounds[0].limit.has_value() || !bounds[1].limit.has_value()) return std::nullopt;
        if (first->kind == Extremum::UnsignedMax || first->kind == Extremum::SignedMax) std::swap(bounds[0], bounds[1]);
        const Interval low{*bounds[0].limit, *bounds[0].limit};
        const Interval high{*bounds[1].limit, *bounds[1].limit};
        const bool signedValue = first->kind == Extremum::SignedMin || first->kind == Extremum::SignedMax;
        const auto minimum = signedValue ? Extremum::SignedMin : Extremum::UnsignedMin;
        if (extremumOfIntervals(minimum, low, high, width).low != low.low || sum.limit != ((low.low + high.low) & widthMask(width))) return std::nullopt;
        return extremumOfIntervals(minimum, extremumOfIntervals(opposite(minimum), evaluate(sum.value, block, depth), low, width), high, width);
    }

    void noteDecoration(Instruction instruction) {
        if (instruction[2] == spv::DecorationDescriptorSet) descriptorSets[instruction[1]] = instruction[3];
        if (instruction[2] == spv::DecorationBinding) descriptorBindings[instruction[1]] = instruction[3];
        if (instruction[2] == spv::DecorationSpecId) specIds[instruction[1]] = instruction[3];
    }

    std::uint32_t widthOfValue(std::uint32_t id) const {
        const auto instruction = definition(id);
        return instruction.size() > 2u ? widthOf(instruction[1]) : 0u;
    }

    void rootsOf(std::uint32_t pointer, std::unordered_set<std::uint32_t>& into, std::unordered_set<std::uint32_t>& seen) const {
        std::vector<std::uint32_t> pending{pointer};
        while (!pending.empty()) {
            const auto id = pending.back();
            pending.pop_back();
            if (!seen.insert(id).second) continue;
            const auto instruction = definition(id);
            const auto opcode = instruction.size() > 2u ? opcodeOf(instruction) : 0u;
            switch (opcode) {
            case spv::OpAccessChain:
            case spv::OpInBoundsAccessChain:
            case spv::OpPtrAccessChain:
            case spv::OpInBoundsPtrAccessChain:
            case spv::OpCopyObject:
            case spv::OpBitcast:
                if (instruction.size() >= 4u) pending.push_back(instruction[3]);
                else into.insert(id);
                break;
            case spv::OpSelect:
                if (instruction.size() == 6u) pending.insert(pending.end(), {instruction[4], instruction[5]});
                else into.insert(id);
                break;
            case spv::OpPhi:
                for (std::size_t at = 3; at + 1u < instruction.size(); at += 2u) pending.push_back(instruction[at]);
                break;
            case spv::OpFunctionParameter: {
                into.insert(id);
                const auto [index, position] = parameterOf.at(id);
                const auto found = calls.find(functions[index].id);
                if (found == calls.end()) break;
                for (const auto& call : found->second) {
                    if (4u + position < call.instruction.size()) pending.push_back(call.instruction[4 + position]);
                }
                break;
            }
            default:
                into.insert(id);
                break;
            }
        }
    }

    bool written(std::uint32_t variable) {
        if (!writtenVariables.has_value()) {
            writtenVariables.emplace();
            std::unordered_set<std::uint32_t> seen;
            for (const auto& site : stores) rootsOf(PointerOperandStored(opcodeOf(site.instruction), site.instruction), *writtenVariables, seen);
            for (const auto& [callee, sites] : calls) {
                for (const auto& site : sites) {
                    for (std::size_t at = 4; at < site.instruction.size(); ++at) rootsOf(site.instruction[at], *writtenVariables, seen);
                }
            }
        }
        return writtenVariables->contains(variable);
    }

    std::optional<WordIndex> indexOf(std::uint32_t id, std::uint32_t depth) const {
        const auto instruction = definition(id);
        if (instruction.size() < 4u || widthOf(instruction[1]) != 32u) return std::nullopt;
        if (const auto constant = constantOf(instruction); constant.has_value()) return WordIndex{false, 0u, 0u, static_cast<std::uint32_t>(*constant)};
        const auto opcode = opcodeOf(instruction);
        if (opcode == spv::OpSpecConstant) {
            const auto found = specIds.find(id);
            if (instruction.size() != 4u || found == specIds.end()) return std::nullopt;
            return WordIndex{true, found->second, instruction[3], 0u};
        }
        if (depth >= MaxIndexDepth) return std::nullopt;
        if ((opcode == spv::OpCopyObject || opcode == spv::OpBitcast) && instruction.size() == 4u) return indexOf(instruction[3], depth + 1u);
        auto operation = opcode;
        std::size_t first = 3;
        if (opcode == spv::OpSpecConstantOp) {
            if (instruction.size() != 6u) return std::nullopt;
            operation = instruction[3];
            first = 4;
        } else if (instruction.size() != 5u) {
            return std::nullopt;
        }
        if (operation != spv::OpIAdd && operation != spv::OpISub) return std::nullopt;
        const auto left = indexOf(instruction[first], depth + 1u);
        const auto right = indexOf(instruction[first + 1u], depth + 1u);
        if (!left.has_value() || !right.has_value() || (right->specialized && (left->specialized || operation == spv::OpISub))) return std::nullopt;
        if (right->specialized) {
            auto result = *right;
            result.offset = left->offset + right->offset;
            return result;
        }
        auto result = *left;
        result.offset = operation == spv::OpIAdd ? left->offset + right->offset : left->offset - right->offset;
        return result;
    }

    struct ChainPath {
        std::uint32_t variable = 0;
        std::vector<WordIndex> indices;
    };

    bool chainPaths(std::uint32_t pointer, const std::vector<WordIndex>& suffix, std::vector<ChainPath>& paths, std::uint32_t depth, StoreBaseRefusal& reason, std::uint32_t& detail) const {
        const auto fail = [&](StoreBaseRefusal why, std::uint32_t code) {
            reason = why;
            detail = code;
            return false;
        };
        if (depth >= MaxBaseDepth || paths.size() >= MaxBaseWords) return fail(StoreBaseRefusal::GaveUp, 7u);
        const auto instruction = definition(pointer);
        if (instruction.size() < 3u) return fail(StoreBaseRefusal::Source, 0xffffu);
        const auto opcode = static_cast<spv::Op>(opcodeOf(instruction));
        switch (opcode) {
        case spv::OpVariable:
            paths.push_back({pointer, suffix});
            return true;
        case spv::OpAccessChain:
        case spv::OpInBoundsAccessChain: {
            if (instruction.size() < 4u) return fail(StoreBaseRefusal::Source, 0x10000u | opcode);
            std::vector<WordIndex> indices;
            for (std::size_t at = 4; at < instruction.size(); ++at) {
                const auto index = indexOf(instruction[at], 0u);
                if (!index.has_value()) {
                    if (indexRefusedAt == 0u) indexRefusedAt = instruction[at];
                    return fail(StoreBaseRefusal::Index, 0xfffbu);
                }
                indices.push_back(*index);
            }
            indices.insert(indices.end(), suffix.begin(), suffix.end());
            return chainPaths(instruction[3], indices, paths, depth + 1u, reason, detail);
        }
        case spv::OpCopyObject:
            if (instruction.size() != 4u) return fail(StoreBaseRefusal::Source, 0x10000u | opcode);
            return chainPaths(instruction[3], suffix, paths, depth + 1u, reason, detail);
        case spv::OpBitcast: {
            const auto source = instruction.size() == 4u ? definition(instruction[3]) : Instruction{};
            if (source.size() < 3u || source[1] != instruction[1]) return fail(StoreBaseRefusal::Source, 0x10000u | opcode);
            return chainPaths(instruction[3], suffix, paths, depth + 1u, reason, detail);
        }
        case spv::OpSelect:
            if (instruction.size() != 6u) return fail(StoreBaseRefusal::Source, 0x10000u | opcode);
            return chainPaths(instruction[4], suffix, paths, depth + 1u, reason, detail) && chainPaths(instruction[5], suffix, paths, depth + 1u, reason, detail);
        case spv::OpPhi:
            for (std::size_t at = 3; at + 1u < instruction.size(); at += 2u) {
                if (!chainPaths(instruction[at], suffix, paths, depth + 1u, reason, detail)) return false;
            }
            return true;
        case spv::OpFunctionParameter: {
            const auto [index, position] = parameterOf.at(pointer);
            const auto found = calls.find(functions[index].id);
            bool called = false;
            if (found != calls.end()) {
                for (const auto& call : found->second) {
                    if (!functionAt(call.block).reachable) continue;
                    if (call.instruction.size() != 4u + functions[index].parameters.size()) return fail(StoreBaseRefusal::Other, 1u);
                    called = true;
                    if (!chainPaths(call.instruction[4 + position], suffix, paths, depth + 1u, reason, detail)) return false;
                }
            }
            return called || fail(StoreBaseRefusal::Other, 2u);
        }
        default:
            return fail(StoreBaseRefusal::Source, 0x10000u | opcode);
        }
    }

    std::optional<StoreBaseWord> wordAt(const ChainPath& path, BaseValue& why) {
        const auto refuse = [&](StoreBaseRefusal reason, std::uint32_t detail) {
            why.reason = reason;
            why.detail = detail;
            return std::nullopt;
        };
        const auto variable = definition(path.variable);
        if (variable.size() < 4u) return refuse(StoreBaseRefusal::Source, 0xfffeu);
        const auto pointee = pointees.find(variable[1]);
        const bool arrayed = pointee != pointees.end() && arrayTypes.contains(pointee->second);
        const auto& indices = path.indices;
        if (indices.size() != (arrayed ? 3u : 2u)) return refuse(StoreBaseRefusal::Source, (arrayed ? 0x30000u : 0x20000u) | static_cast<std::uint32_t>(std::min<std::size_t>(indices.size(), 0xffffu)));
        if (arrayed && indices.front().specialized) return refuse(StoreBaseRefusal::Index, 0xfffau);
        const auto& member = indices[indices.size() - 2u];
        if (member.specialized || member.offset != 0u) return refuse(StoreBaseRefusal::Source, 0xfffdu);
        if (written(path.variable)) return refuse(StoreBaseRefusal::Source, 0xfffcu);
        const auto& index = indices.back();
        StoreBaseWord word;
        word.index = index.offset;
        word.specialized = index.specialized;
        word.specId = index.specId;
        word.specDefault = index.specDefault;
        word.arrayed = arrayed;
        word.element = arrayed ? indices.front().offset : 0u;
        const auto storage = variable[3];
        if (storage == spv::StorageClassPushConstant) {
            if (arrayed) return refuse(StoreBaseRefusal::Source, storage);
            word.source = StoreBaseWord::Source::Push;
            return word;
        }
        const auto set = descriptorSets.find(path.variable);
        const auto binding = descriptorBindings.find(path.variable);
        if ((storage != spv::StorageClassStorageBuffer && storage != spv::StorageClassUniform) || set == descriptorSets.end() || binding == descriptorBindings.end()) return refuse(StoreBaseRefusal::Source, storage);
        const bool aliasWritten = std::ranges::any_of(*writtenVariables, [&](std::uint32_t other) {
            const auto otherSet = descriptorSets.find(other);
            const auto otherBinding = descriptorBindings.find(other);
            return otherSet != descriptorSets.end() && otherBinding != descriptorBindings.end() && otherSet->second == set->second && otherBinding->second == binding->second;
        });
        if (aliasWritten) return refuse(StoreBaseRefusal::Source, 0xfffcu);
        word.source = StoreBaseWord::Source::Buffer;
        word.set = set->second;
        word.binding = binding->second;
        return word;
    }

    std::optional<std::vector<StoreBaseWord>> wordsOf(Instruction load, BaseValue& why) {
        if (load.size() < 4u || widthOf(load[1]) != 32u) {
            why.reason = StoreBaseRefusal::Other;
            why.detail = 8u;
            return std::nullopt;
        }
        const auto pointer = definition(load[3]);
        if (pointer.size() > 2u && physicalTypes.contains(pointer[1])) {
            why.reason = StoreBaseRefusal::LoadedHigh;
            why.detail = 2u;
            return std::nullopt;
        }
        std::vector<ChainPath> paths;
        StoreBaseRefusal reason = StoreBaseRefusal::Other;
        std::uint32_t detail = 0;
        if (!chainPaths(load[3], {}, paths, 0u, reason, detail)) {
            why.reason = reason;
            why.detail = detail;
            return std::nullopt;
        }
        std::vector<StoreBaseWord> result;
        for (const auto& path : paths) {
            const auto word = wordAt(path, why);
            if (!word.has_value()) return std::nullopt;
            addUnique(result, *word);
        }
        return result;
    }

    static BaseValue capped(BaseValue value) {
        const auto constant = [](const StoreBaseWord& word) { return word.source == StoreBaseWord::Source::Constant; };
        if (static_cast<std::size_t>(std::ranges::count_if(value.halves, constant)) > MaxKeptConstants) {
            std::vector<StoreBaseWord> constants;
            std::vector<StoreBaseWord> kept;
            for (const auto& half : value.halves) (constant(half) ? constants : kept).push_back(half);
            std::ranges::sort(constants, {}, &StoreBaseWord::index);
            constants.resize(MaxKeptConstants);
            kept.insert(kept.end(), constants.begin(), constants.end());
            value.halves = std::move(kept);
        }
        return value.halves.size() > MaxBaseWords || value.bases.size() > MaxBaseWords ? unknownValue(StoreBaseRefusal::GaveUp, 1u) : value;
    }

    static BaseValue lowValue(StoreBaseRefusal reason, std::uint32_t detail) {
        return {BaseKind::Low, {}, {}, reason, detail};
    }

    BaseValue giveUp(std::uint32_t detail) {
        if (!gaveUp) gaveUpDetail = detail;
        gaveUp = true;
        return unknownValue(StoreBaseRefusal::GaveUp, detail);
    }

    BaseValue settledNarrow(std::uint32_t id) {
        if (const auto found = narrowValues.find(id); found != narrowValues.end() && found->second.settled) return found->second.value;
        for (std::uint32_t pass = 0; pass < MaxBaseRounds; ++pass) {
            ++narrowPass;
            narrowGrew = false;
            narrowTouched.clear();
            const auto value = narrowOf(id, 0u);
            if (gaveUp) return unknownValue(StoreBaseRefusal::GaveUp, gaveUpDetail);
            if (narrowGrew) continue;
            for (const auto touched : narrowTouched) narrowValues[touched].settled = true;
            return value;
        }
        return giveUp(4u);
    }

    BaseValue narrowOf(std::uint32_t id, std::uint32_t depth) {
        if (const auto found = narrowValues.find(id); found != narrowValues.end() && (found->second.settled || found->second.pass == narrowPass)) return found->second.value;
        if (depth >= MaxBaseDepth || ++visits > MaxBaseVisits) return giveUp(depth >= MaxBaseDepth ? 5u : 6u);
        auto old = [&] {
            auto& entry = narrowValues[id];
            entry.pass = narrowPass;
            return entry.value;
        }();
        narrowTouched.push_back(id);
        const auto value = capped(joinBases(old, computeNarrow(id, depth + 1u)));
        auto& entry = narrowValues[id];
        if (entry.value != value) {
            entry.value = value;
            narrowGrew = true;
        }
        return value;
    }

    BaseValue narrowParameter(std::uint32_t id, std::uint32_t depth) {
        const auto [index, position] = parameterOf.at(id);
        const auto found = calls.find(functions[index].id);
        BaseValue result;
        bool called = false;
        if (found != calls.end()) {
            for (const auto& call : found->second) {
                if (!functionAt(call.block).reachable) continue;
                if (call.instruction.size() != 4u + functions[index].parameters.size()) return unknownValue(StoreBaseRefusal::Other, 1u);
                called = true;
                result = joinBases(result, narrowOf(call.instruction[4 + position], depth));
            }
        }
        return called ? result : unknownValue(StoreBaseRefusal::Other, 2u);
    }

    BaseValue computeNarrow(std::uint32_t id, std::uint32_t depth) {
        const auto instruction = definition(id);
        if (instruction.size() < 3u) return unknownValue(StoreBaseRefusal::Other, 3u);
        const auto opcode = static_cast<spv::Op>(opcodeOf(instruction));
        if (opcode == spv::OpFunctionParameter) return narrowParameter(id, depth);
        const auto width = widthOf(instruction[1]);
        if (width == 0u || width > 32u) return unknownValue(StoreBaseRefusal::Other, 4u);
        if (const auto constant = constantOf(instruction); constant.has_value()) return {BaseKind::Low, {constantWord(*constant)}, {}};
        const auto either = [&](std::uint32_t left, std::uint32_t right) { return joinBases(narrowOf(left, depth), narrowOf(right, depth)); };
        switch (opcode) {
        case spv::OpLoad: {
            BaseValue why = lowValue(StoreBaseRefusal::None, 0u);
            if (const auto words = wordsOf(instruction, why); words.has_value()) return {BaseKind::Low, *words, {}};
            return why;
        }
        case spv::OpBitwiseAnd:
            if (instruction.size() != 5u) return unknownValue();
            for (std::size_t side = 3; side < 5u; ++side) {
                const auto mask = definition(instruction[side == 3u ? 4u : 3u]);
                const auto bits = mask.empty() ? std::nullopt : constantOf(mask);
                if (bits.has_value()) return maskedBy(narrowOf(instruction[side], depth), static_cast<std::uint32_t>(*bits));
            }
            return either(instruction[3], instruction[4]);
        case spv::OpBitFieldUExtract: {
            const auto offset = instruction.size() == 6u ? definition(instruction[4]) : Instruction{};
            const auto count = instruction.size() == 6u ? definition(instruction[5]) : Instruction{};
            const auto first = offset.empty() ? std::nullopt : constantOf(offset);
            const auto bits = count.empty() ? std::nullopt : constantOf(count);
            if (first != std::optional<std::uint64_t>{0u} || !bits.has_value() || *bits == 0u || *bits > 32u) return lowValue(StoreBaseRefusal::PairShape, opcode);
            return maskedBy(narrowOf(instruction[3], depth), *bits == 32u ? 0xffffffffu : (std::uint32_t{1} << *bits) - 1u);
        }
        case spv::OpIAdd:
        case spv::OpISub:
        case spv::OpBitwiseOr:
        case spv::OpBitwiseXor:
            return instruction.size() == 5u ? either(instruction[3], instruction[4]) : unknownValue();
        case spv::OpCompositeExtract: {
            const auto pair = definition(instruction[3]);
            if (instruction.size() != 5u || instruction[4] != 0u || pair.size() != 5u || (opcodeOf(pair) != spv::OpIAddCarry && opcodeOf(pair) != spv::OpISubBorrow)) return lowValue(StoreBaseRefusal::PairShape, pair.empty() ? spv::OpCompositeExtract : 0x10000u | opcodeOf(pair));
            return either(pair[3], pair[4]);
        }
        case spv::OpSelect:
            return instruction.size() == 6u ? either(instruction[4], instruction[5]) : unknownValue();
        case spv::OpPhi: {
            BaseValue result;
            for (std::size_t at = 3; at + 1u < instruction.size(); at += 2u) result = joinBases(result, narrowOf(instruction[at], depth));
            return result;
        }
        case spv::OpCopyObject:
        case spv::OpBitcast:
            if (instruction.size() != 4u) return unknownValue();
            return widthOfValue(instruction[3]) == 32u ? narrowOf(instruction[3], depth) : lowValue(StoreBaseRefusal::PairShape, opcode);
        case spv::OpGroupNonUniformBroadcastFirst:
            return instruction.size() == 5u ? narrowOf(instruction[4], depth) : unknownValue();
        case spv::OpGroupNonUniformBroadcast:
            return instruction.size() == 6u ? narrowOf(instruction[4], depth) : unknownValue();
        default:
            return lowValue(opcode == spv::OpFunctionCall ? StoreBaseRefusal::LoadedHigh : StoreBaseRefusal::PairShape, opcode);
        }
    }

    BaseValue wideOf(std::uint32_t id, std::uint32_t depth) {
        if (const auto found = wideValues.find(id); found != wideValues.end() && found->second.second == round) return found->second.first;
        if (depth >= MaxBaseDepth || ++visits > MaxBaseVisits) return giveUp(depth >= MaxBaseDepth ? 5u : 6u);
        auto old = [&] {
            auto& entry = wideValues[id];
            entry.second = round;
            return entry.first;
        }();
        const auto value = capped(joinBases(old, computeWide(id, depth + 1u)));
        auto& entry = wideValues[id];
        if (entry.first != value) {
            entry.first = value;
            grew = true;
        }
        return value;
    }

    BaseValue wideParameter(std::uint32_t id, std::uint32_t depth) {
        const auto [index, position] = parameterOf.at(id);
        const auto found = calls.find(functions[index].id);
        BaseValue result;
        bool called = false;
        if (found != calls.end()) {
            for (const auto& call : found->second) {
                if (!functionAt(call.block).reachable) continue;
                if (call.instruction.size() != 4u + functions[index].parameters.size()) return unknownValue(StoreBaseRefusal::Other, 1u);
                called = true;
                result = joinBases(result, wideOf(call.instruction[4 + position], depth));
            }
        }
        return called ? joinedAt(id, result) : unknownValue(StoreBaseRefusal::Other, 2u);
    }

    BaseValue widened(std::uint32_t id) {
        const auto narrow = settledNarrow(id);
        if (narrow.kind == BaseKind::Unknown) return narrow;
        if (narrow.kind == BaseKind::Low && !narrow.halves.empty()) return narrow;
        return hinted(offsetValue(), narrow);
    }

    BaseValue composed(std::uint32_t low, std::uint32_t high) {
        const auto lows = settledNarrow(low);
        const auto highs = settledNarrow(high);
        if (lows.kind == BaseKind::Unknown) return lows;
        if (highs.kind == BaseKind::Unknown) return highs;
        if (highs.kind != BaseKind::Low || highs.halves.empty()) return highs.reason != StoreBaseRefusal::None ? unknownValue(highs.reason, highs.detail) : unknownValue(StoreBaseRefusal::PairShape, 4u);
        if (lows.kind != BaseKind::Low || lows.halves.empty()) return lows.reason != StoreBaseRefusal::None ? unknownValue(lows.reason, lows.detail) : unknownValue(StoreBaseRefusal::PairShape, 5u);
        return composeBases(lows.halves, highs.halves);
    }

    BaseValue joinedAt(std::uint32_t id, BaseValue value) {
        if (joinRefusedAt == 0u && value.kind == BaseKind::Unknown && value.reason == StoreBaseRefusal::PairShape && (value.detail & 0xffu) == 2u) joinRefusedAt = id;
        return value;
    }

    BaseValue computeWide(std::uint32_t id, std::uint32_t depth) {
        const auto instruction = definition(id);
        if (instruction.size() < 3u) return unknownValue(StoreBaseRefusal::Other, 3u);
        const auto opcode = static_cast<spv::Op>(opcodeOf(instruction));
        if (opcode == spv::OpFunctionParameter) return wideParameter(id, depth);
        if (const auto constant = constantOf(instruction); constant.has_value()) {
            if (*constant == 0u) {
                auto value = offsetValue();
                value.zero = true;
                return value;
            }
            if (*constant <= std::numeric_limits<std::uint32_t>::max()) return offsetValue();
            return {BaseKind::Bases, {}, {StoreBase{constantWord(*constant), constantWord(*constant >> 32u)}}};
        }
        const auto width = widthOf(instruction[1]);
        if (width == 0u) return unknownValue(StoreBaseRefusal::Other, 9u);
        if (width != 64u) return offsetValue();
        const auto pending = [](const BaseValue& left, const BaseValue& right) { return left.kind == BaseKind::Pending || right.kind == BaseKind::Pending; };
        switch (opcode) {
        case spv::OpUConvert: {
            if (instruction.size() != 4u) return unknownValue();
            const auto from = widthOfValue(instruction[3]);
            if (from == 64u) return wideOf(instruction[3], depth);
            return from == 32u ? widened(instruction[3]) : offsetValue();
        }
        case spv::OpSConvert:
            if (instruction.size() != 4u) return unknownValue();
            return widthOfValue(instruction[3]) == 64u ? wideOf(instruction[3], depth) : offsetValue();
        case spv::OpCopyObject:
            return instruction.size() == 4u ? wideOf(instruction[3], depth) : unknownValue();
        case spv::OpBitcast: {
            if (instruction.size() != 4u) return unknownValue();
            if (widthOfValue(instruction[3]) == 64u) return wideOf(instruction[3], depth);
            const auto pair = definition(instruction[3], spv::OpCompositeConstruct, 5u);
            const auto source = definition(instruction[3]);
            return pair.empty() ? unknownValue(source.size() > 2u && opcodeOf(source) == spv::OpLoad ? StoreBaseRefusal::LoadedHigh : StoreBaseRefusal::PairShape, source.empty() ? 0u : 0x10000u | opcodeOf(source)) : composed(pair[3], pair[4]);
        }
        case spv::OpShiftLeftLogical: {
            if (instruction.size() != 5u) return unknownValue();
            const auto amount = definition(instruction[4]);
            const auto shift = amount.empty() ? std::nullopt : constantOf(amount);
            if (!shift.has_value()) return unknownValue(StoreBaseRefusal::PairShape, 6u);
            const auto value = wideOf(instruction[3], depth);
            if (value.kind == BaseKind::Pending) return {};
            if (value.kind == BaseKind::Unknown) return value;
            if (*shift == 32u && value.kind == BaseKind::Low) return {BaseKind::High, value.halves, {}};
            if (*shift < 32u && offsetLike(value.kind)) return hinted(offsetValue(), value);
            if (value.kind == BaseKind::Offset && value.reason != StoreBaseRefusal::None) return unknownValue(value.reason, value.detail);
            return unknownValue(value.kind == BaseKind::Offset ? StoreBaseRefusal::LoadedHigh : StoreBaseRefusal::PairShape, value.kind == BaseKind::Offset ? 1u : 10u);
        }
        case spv::OpIAdd:
        case spv::OpBitwiseOr:
        case spv::OpBitwiseXor:
            return instruction.size() == 5u ? sumBases(wideOf(instruction[3], depth), wideOf(instruction[4], depth)) : unknownValue();
        case spv::OpISub: {
            if (instruction.size() != 5u) return unknownValue();
            const auto left = wideOf(instruction[3], depth);
            const auto right = wideOf(instruction[4], depth);
            if (pending(left, right)) return {};
            if (left.kind == BaseKind::Bases && offsetLike(right.kind)) return left;
            if ((offsetLike(left.kind) && offsetLike(right.kind)) || (left.kind == BaseKind::Bases && right.kind == BaseKind::Bases)) return offsetValue();
            return refusedBy(left, right, StoreBaseRefusal::PairShape, spv::OpISub);
        }
        case spv::OpBitwiseAnd: {
            if (instruction.size() != 5u) return unknownValue();
            for (std::size_t side = 3; side < 5u; ++side) {
                const auto mask = definition(instruction[side == 3u ? 4u : 3u]);
                const auto bits = mask.empty() ? std::nullopt : constantOf(mask);
                if (!bits.has_value()) continue;
                const auto value = wideOf(instruction[side], depth);
                if (value.kind == BaseKind::Pending) return {};
                if (value.kind == BaseKind::Bases) return *bits >> 32u == std::numeric_limits<std::uint32_t>::max() ? value : offsetValue();
                return offsetLike(value.kind) ? offsetValue() : refusedBy(value, value, StoreBaseRefusal::PairShape, spv::OpBitwiseAnd);
            }
            const auto left = wideOf(instruction[3], depth);
            const auto right = wideOf(instruction[4], depth);
            if (pending(left, right)) return {};
            return offsetLike(left.kind) && offsetLike(right.kind) ? offsetValue() : refusedBy(left, right, StoreBaseRefusal::PairShape, spv::OpBitwiseAnd);
        }
        case spv::OpIMul:
        case spv::OpUDiv:
        case spv::OpSDiv:
        case spv::OpUMod:
        case spv::OpSRem:
        case spv::OpSMod:
        case spv::OpShiftRightLogical:
        case spv::OpShiftRightArithmetic:
        case spv::OpNot:
        case spv::OpSNegate: {
            bool waiting = false;
            for (std::size_t at = 3; at < instruction.size(); ++at) {
                const auto value = wideOf(instruction[at], depth);
                if (value.kind == BaseKind::Pending) waiting = true;
                else if (!offsetLike(value.kind)) return refusedBy(value, value, StoreBaseRefusal::PairShape, opcode);
            }
            return waiting ? BaseValue{} : offsetValue();
        }
        case spv::OpGroupNonUniformBroadcastFirst:
            return instruction.size() == 5u ? wideOf(instruction[4], depth) : unknownValue();
        case spv::OpGroupNonUniformBroadcast:
            return instruction.size() == 6u ? wideOf(instruction[4], depth) : unknownValue();
        case spv::OpSelect:
            return instruction.size() == 6u ? joinedAt(id, joinBases(wideOf(instruction[4], depth), wideOf(instruction[5], depth))) : unknownValue();
        case spv::OpPhi: {
            BaseValue result;
            for (std::size_t at = 3; at + 1u < instruction.size(); at += 2u) result = joinBases(result, wideOf(instruction[at], depth));
            return joinedAt(id, result);
        }
        case spv::OpLoad:
            return unknownValue(StoreBaseRefusal::LoadedHigh, 3u);
        default:
            return unknownValue(opcode == spv::OpFunctionCall ? StoreBaseRefusal::LoadedHigh : StoreBaseRefusal::PairShape, 0x20000u | opcode);
        }
    }

    Instruction words;
    std::uint32_t current = None;
    std::uint32_t extendedSet = 0;
    std::vector<std::uint32_t> definitions;
    std::vector<std::uint32_t> widths;
    std::vector<std::uint32_t> entries;
    std::vector<Block> blocks;
    std::vector<Function> functions;
    std::vector<Site> stores;
    std::vector<Site> extensions;
    std::unordered_set<std::uint32_t> physicalTypes;
    std::unordered_map<std::uint32_t, std::uint32_t> pointees;
    std::unordered_set<std::uint32_t> arrayTypes;
    std::unordered_set<std::uint32_t> writeLookups;
    std::unordered_set<std::uint32_t> readLookups;
    std::unordered_set<std::uint32_t> storePageLookups;
    std::unordered_map<std::uint32_t, std::uint32_t> blockOf;
    std::unordered_map<std::uint32_t, std::uint32_t> functionOf;
    std::unordered_map<std::uint32_t, std::pair<std::uint32_t, std::uint32_t>> parameterOf;
    std::unordered_map<std::uint32_t, std::vector<Site>> calls;
    std::unordered_map<std::uint32_t, std::unordered_map<std::uint32_t, bool>> facts;
    std::unordered_map<std::uint64_t, Interval> values;
    std::unordered_map<std::uint32_t, std::uint32_t> descriptorSets;
    std::unordered_map<std::uint32_t, std::uint32_t> descriptorBindings;
    std::unordered_map<std::uint32_t, std::uint32_t> specIds;
    std::unordered_map<std::uint32_t, std::pair<BaseValue, std::uint32_t>> wideValues;
    std::unordered_map<std::uint32_t, NarrowMemo> narrowValues;
    std::vector<std::uint32_t> narrowTouched;
    std::optional<std::unordered_set<std::uint32_t>> writtenVariables;
    std::uint32_t round = 0;
    std::uint32_t narrowPass = 0;
    std::size_t visits = 0;
    bool grew = false;
    bool narrowGrew = false;
    bool gaveUp = false;
    std::uint32_t gaveUpDetail = 0;
    std::uint32_t joinRefusedAt = 0;
    mutable std::uint32_t indexRefusedAt = 0;
};

}

bool StoreProofEnabled() {
    static const bool enabled = std::getenv("APS5_PROVE_STORES") != nullptr;
    return enabled;
}

bool NarrowAddressStoresEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_NARROW_ADDRESS_STORES");
        return value != nullptr && std::string_view(value) != "0";
    }();
    return enabled;
}

const char* StoreBaseRefusalName(StoreBaseRefusal refusal) {
    switch (refusal) {
    case StoreBaseRefusal::None: return "none";
    case StoreBaseRefusal::NotRun: return "not run";
    case StoreBaseRefusal::Off: return "switch off";
    case StoreBaseRefusal::NoAnalysis: return "no analysis";
    case StoreBaseRefusal::LoadedHigh: return "loaded high half";
    case StoreBaseRefusal::Index: return "index";
    case StoreBaseRefusal::Source: return "source";
    case StoreBaseRefusal::Patched: return "patched word";
    case StoreBaseRefusal::PushRange: return "push range";
    case StoreBaseRefusal::Specialization: return "specialization";
    case StoreBaseRefusal::PairShape: return "pair shape";
    case StoreBaseRefusal::GaveUp: return "gave up";
    case StoreBaseRefusal::BaseOutside: return "base outside";
    case StoreBaseRefusal::Other: return "other";
    case StoreBaseRefusal::Count: break;
    }
    return "?";
}

StoreBaseAnalysis AnalyzeStoreBases(std::span<const std::uint32_t> words) {
    return StoreProof(words).Bases();
}

std::optional<std::vector<StoreBase>> SpirvStoreBases(std::span<const std::uint32_t> words) {
    return AnalyzeStoreBases(words).bases;
}

bool SpirvStoresOutsideGuestMemory(std::span<const std::uint32_t> words) {
    return StoreProof(words).Holds();
}

bool SpirvStoresAt(std::span<const std::uint32_t> words, std::uint32_t instruction) {
    return StoreProof(words).StoresAt(instruction);
}

void SetStoresProvenForTest(bool proven) {
    provenForTest.store(proven, std::memory_order_relaxed);
}

bool StoresProvenForTest() {
    return provenForTest.load(std::memory_order_relaxed);
}

}
