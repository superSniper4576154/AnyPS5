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

std::atomic<bool> provenForTest{false};

class StoreProof {
public:
    explicit StoreProof(Instruction words) : words(words) {}

    bool Holds() {
        if (!readable()) return false;
        markReachable();
        return storesComeFromLookups() && lookupsMissGuestMemory();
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
    std::unordered_set<std::uint32_t> writeLookups;
    std::unordered_set<std::uint32_t> readLookups;
    std::unordered_set<std::uint32_t> storePageLookups;
    std::unordered_map<std::uint32_t, std::uint32_t> blockOf;
    std::unordered_map<std::uint32_t, std::uint32_t> functionOf;
    std::unordered_map<std::uint32_t, std::pair<std::uint32_t, std::uint32_t>> parameterOf;
    std::unordered_map<std::uint32_t, std::vector<Site>> calls;
    std::unordered_map<std::uint32_t, std::unordered_map<std::uint32_t, bool>> facts;
    std::unordered_map<std::uint64_t, Interval> values;
};

}

bool StoreProofEnabled() {
    static const bool enabled = std::getenv("APS5_PROVE_STORES") != nullptr;
    return enabled;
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
