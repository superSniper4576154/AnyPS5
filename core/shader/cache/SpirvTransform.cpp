#include "SpirvTransform.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <mutex>
#include <string_view>
#include <utility>
#include <vector>

namespace ShaderCachePack {
namespace {

constexpr std::byte StreamVersion{1};
constexpr std::uint32_t SpirvMagic = 0x07230203u;
constexpr std::size_t HeaderWords = 5;
constexpr std::size_t BoundWord = 3;
constexpr std::size_t MaximumWords = std::size_t{1} << 28;
constexpr std::uint32_t MaximumBound = 0x400000;

constexpr std::uint32_t OpEntryPoint = 15;
constexpr std::uint32_t OpFunction = 54;
constexpr std::uint32_t OpLabel = 248;
constexpr std::uint32_t OpSwitch = 251;

constexpr std::uint32_t MemoryAligned = 0x2;
constexpr std::uint32_t MemoryMakeAvailable = 0x8;
constexpr std::uint32_t MemoryMakeVisible = 0x10;

constexpr std::uint32_t ShortNames = 48;
constexpr std::uint32_t LongNamePages = 64;
constexpr std::uint32_t LongNames = LongNamePages * 256;
constexpr std::uint32_t NameSlots = ShortNames + LongNames;
constexpr std::uint32_t MaximumNames = LongNames / 4 * 3;
constexpr std::uint32_t LocalCodes = ShortNames + LongNamePages;
constexpr std::uint32_t FarCode = 254;
constexpr std::uint32_t FreshCode = 255;
constexpr std::uint32_t DistancePages = 96;
constexpr std::uint32_t ShortDistances = FarCode - DistancePages - LocalCodes;
constexpr std::uint32_t UnloggedDistance = 4;

constexpr std::uint32_t ShortTokens = 224;
constexpr std::uint32_t TokenPages = 31;
constexpr std::uint32_t LongTokens = TokenPages * 256;
constexpr std::uint32_t TokenSlots = ShortTokens + LongTokens;
constexpr std::uint32_t MaximumTokens = LongTokens / 4 * 3;
constexpr std::uint32_t NewTokenCode = 255;
constexpr std::uint32_t TokenIndexSlots = 16384;

constexpr std::uint32_t PendingWindow = 64;
constexpr std::uint32_t FreeScanLimit = 256;
constexpr std::uint32_t CursorResetDistance = 1000;

enum StreamId : std::size_t {
    Tokens,
    TokenDefinitions,
    Results,
    Operands,
    DistanceLows,
    Labels,
    Fresh,
    Literals,
    Words,
    GlobalGaps,
    AnnotationTargets,
    AnnotationLiterals,
    Strings,
    StreamCount
};

enum class Operand : std::uint8_t { Id, Label, Literal, Word, Memory, Target, Text };

enum class IdKind : std::uint8_t { Unknown, Local, Global, Label };

struct Layout {
    bool hasType = false;
    bool hasResult = false;
    bool annotation = false;
    std::uint8_t fixed = 0;
    std::uint8_t total = 0;
    std::array<Operand, 10> operands{};
};

struct LayoutRow {
    std::string_view pattern;
    std::initializer_list<std::uint16_t> opcodes;
};

constexpr std::size_t KnownOpcodes = 8192;

struct LayoutTable {
    std::vector<Layout> layouts;
    std::array<std::uint8_t, KnownOpcodes> index{};

    static Layout Parse(std::string_view pattern) {
        Layout layout;
        bool tail = false;
        for (const char symbol : pattern) {
            switch (symbol) {
            case 'T': layout.hasType = true; break;
            case 'R': layout.hasResult = true; break;
            case '@': layout.annotation = true; break;
            case '|': tail = true; break;
            case 'i': layout.operands[layout.total++] = Operand::Id; break;
            case 'b': layout.operands[layout.total++] = Operand::Label; break;
            case 'l': layout.operands[layout.total++] = Operand::Literal; break;
            case 'w': layout.operands[layout.total++] = Operand::Word; break;
            case 'm': layout.operands[layout.total++] = Operand::Memory; break;
            case 't': layout.operands[layout.total++] = Operand::Target; break;
            case 's': layout.operands[layout.total++] = Operand::Text; break;
            default: break;
            }
            if (!tail) layout.fixed = layout.total;
        }
        return layout;
    }

    LayoutTable() {
        static const LayoutRow rows[]{
            {"|w", {}},
            {"", {0, 56, 218, 219, 252, 253, 255, 317, 4416, 5364, 5365, 5380}},
            {"|l", {14, 17}},
            {"|s", {2, 4, 10, 330}},
            {"ll|w", {3}},
            {"i|l", {8}},
            {"@t|s", {5}},
            {"@tl|s", {6}},
            {"@lts|t", {15}},
            {"@tl|l", {16, 71, 5632}},
            {"@tl|t", {331, 332}},
            {"@tll|l", {72, 5633}},
            {"@t|t", {74}},
            {"@t|tl", {75}},
            {"R", {19, 20, 26, 34, 35, 36, 37, 73, 248, 322, 327, 4472, 5341}},
            {"R|s", {7, 11, 31}},
            {"R|l", {21, 22, 38, 4417}},
            {"Ri|l", {23, 24, 25}},
            {"R|i", {27, 28, 29, 30, 33, 4456}},
            {"Rl|i", {32}},
            {"i|l", {39, 256, 257}},
            {"TR", {1, 41, 42, 46, 48, 49, 55, 5381}},
            {"TR|w", {43, 50}},
            {"TR|i", {44, 51, 57, 65, 66, 67, 70, 77, 78, 80, 83, 84, 86, 100, 101, 102, 103, 104, 105, 106, 107,
                      109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 124, 126, 127, 128, 129,
                      130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148,
                      149, 150, 151, 152, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168,
                      169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187,
                      188, 189, 190, 191, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 207, 208, 209,
                      210, 211, 212, 213, 214, 215, 60, 227, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239,
                      240, 241, 242, 261, 262, 263, 316, 318, 333, 334, 335, 336, 337, 338, 339, 340, 341, 343, 344, 345, 346, 347,
                      348, 365, 366, 400, 4419, 4420, 4421, 4422, 4423, 4424, 4427, 4428, 4429, 4430, 4431, 4432,
                      4447, 4460, 5056, 5614, 5615, 6035}},
            {"TRl|i", {52, 59, 4418}},
            {"TRli", {54}},
            {"TRi|l", {68, 81, 123}},
            {"TRii|l", {79, 82, 4425, 4450, 4451, 4452}},
            {"TRiii|l", {4453, 4454, 4455}},
            {"TRil|i", {12, 4433, 264, 265, 266, 267, 268, 269, 270, 271, 342, 349, 350, 351, 352, 353, 354, 355, 356, 357, 358,
                        359, 360, 361, 362, 363, 364}},
            {"TRiil|i", {87, 88, 91, 92, 95, 98, 305, 306, 309, 310, 313, 320}},
            {"TRiiil|i", {89, 90, 93, 94, 96, 97, 307, 308, 311, 312, 314, 315}},
            {"TRi|m", {61}},
            {"TRiii|m", {4457}},
            {"ii|m", {62, 63}},
            {"iii|m", {64}},
            {"iiii|m", {4458}},
            {"iiil|i", {99}},
            {"|i", {220, 221, 224, 225, 228, 254, 319, 5295, 5630, 4445, 4446, 4473, 4474, 4475, 4476, 5294}},
            {"TR|ib", {245}},
            {"bb|l", {246}},
            {"b|l", {247}},
            {"b", {249}},
            {"ibb|l", {250}},
            {"ib", {251}}};
        layouts.reserve(std::size(rows));
        for (const auto& row : rows) {
            const auto position = static_cast<std::uint8_t>(layouts.size());
            layouts.push_back(Parse(row.pattern));
            for (const auto opcode : row.opcodes) index[opcode] = position;
        }
    }

    const Layout& Of(std::uint32_t opcode) const { return layouts[opcode < KnownOpcodes ? index[opcode] : 0]; }
};

const LayoutTable& Layouts() {
    static const LayoutTable table;
    return table;
}

std::uint32_t SwapOnBigEndian(std::uint32_t value) {
    if constexpr (std::endian::native == std::endian::big) {
        value = ((value & 0xffu) << 24u) | ((value & 0xff00u) << 8u) | ((value >> 8u) & 0xff00u) | (value >> 24u);
    }
    return value;
}

std::uint32_t LoadWord(const std::byte* data) {
    std::uint32_t value;
    std::memcpy(&value, data, sizeof(value));
    return SwapOnBigEndian(value);
}

void StoreWord(std::byte* data, std::uint32_t value) {
    value = SwapOnBigEndian(value);
    std::memcpy(data, &value, sizeof(value));
}

std::uint64_t Mix(std::uint64_t value) {
    value ^= value >> 30u;
    value *= 0xbf58476d1ce4e5b9ull;
    value ^= value >> 27u;
    value *= 0x94d049bb133111ebull;
    return value ^ (value >> 31u);
}

std::uint64_t ZigZag(std::int64_t value) {
    return (static_cast<std::uint64_t>(value) << 1u) ^ static_cast<std::uint64_t>(value >> 63);
}

std::int64_t UnZigZag(std::uint64_t value) {
    return static_cast<std::int64_t>(value >> 1u) ^ -static_cast<std::int64_t>(value & 1u);
}

bool PlausibleBound(std::uint32_t bound) {
    return bound != 0 && bound <= MaximumBound;
}

bool EndsText(std::uint32_t word) {
    return (word >> 24u) == 0;
}

struct Token {
    std::uint32_t head = 0;
    std::uint32_t type = 0;
};

struct Model {
    std::uint32_t bound = 0;
    std::uint32_t cursor = 0;
    std::uint32_t globalCursor = 0;
    std::uint32_t names = 0;
    std::uint32_t tokenCount = 0;
    std::vector<IdKind> kinds;
    std::vector<std::uint32_t> contents;
    std::vector<std::uint32_t> touched;
    std::vector<std::uint32_t> labels;
    std::vector<std::uint32_t> pending;
    std::vector<std::uint32_t> defined;
    std::vector<std::uint32_t> annotations;
    std::vector<std::uint32_t> nameSlots;
    std::vector<Token> tokens;

    void Begin(std::uint32_t idBound) {
        bound = idBound;
        cursor = 0;
        globalCursor = 0;
        names = 0;
        tokenCount = 0;
        kinds.assign(bound, IdKind::Unknown);
        if (contents.size() < bound) contents.resize(bound);
        touched.clear();
        labels.clear();
        pending.clear();
        defined.clear();
        annotations.clear();
        nameSlots.assign(NameSlots, 0);
        tokens.assign(TokenSlots, Token{});
    }

    bool IsGlobal(std::uint32_t id) const { return id < bound && kinds[id] == IdKind::Global; }
    bool Definable(std::uint32_t id) const { return id < bound && (kinds[id] == IdKind::Unknown || kinds[id] == IdKind::Label); }
    std::uint32_t Content(std::uint32_t id) const { return IsGlobal(id) ? contents[id] : 0u; }

    std::uint32_t NextFree() const {
        auto id = cursor + 1;
        const auto limit = std::min(bound, id + FreeScanLimit);
        while (id < limit && (kinds[id] == IdKind::Global || kinds[id] == IdKind::Label)) ++id;
        return id;
    }

    std::uint32_t ClaimName(std::uint32_t id, std::uint32_t content, bool brief) {
        auto slot = content % ShortNames;
        if (!brief) {
            if (names == MaximumNames) return NameSlots;
            ++names;
            auto offset = (content >> 8u) % LongNames;
            while (nameSlots[ShortNames + offset] != 0) offset = (offset + 1) % LongNames;
            slot = ShortNames + offset;
        }
        nameSlots[slot] = id + 1;
        return slot;
    }

    std::uint32_t TokenHash(const Token& token) const {
        return static_cast<std::uint32_t>(Mix(token.head * 0x9e3779b97f4a7c15ull + Content(token.type)));
    }

    std::uint32_t ClaimToken(const Token& token, bool brief) {
        const auto hash = TokenHash(token);
        auto slot = hash % ShortTokens;
        if (!brief) {
            if (tokenCount == MaximumTokens) return TokenSlots;
            ++tokenCount;
            auto offset = (hash >> 8u) % LongTokens;
            while (tokens[ShortTokens + offset].head != 0) offset = (offset + 1) % LongTokens;
            slot = ShortTokens + offset;
        }
        tokens[slot] = token;
        return slot;
    }

    bool StartLabel(std::uint32_t id) {
        if (id >= bound || kinds[id] != IdKind::Unknown) return false;
        kinds[id] = IdKind::Label;
        pending.push_back(id);
        cursor = std::max(cursor, id);
        return true;
    }

    void MoveCursor(std::uint32_t id, bool function) {
        if (id > cursor || function || cursor - id > CursorResetDistance) cursor = id;
    }
};

class Encoder {
public:
    Model model;

    void Survey(std::span<const std::byte> bytes) {
        module = bytes.data();
        model.bound = LoadWord(module + BoundWord * 4);
        uses.assign(model.bound, 0);
        briefNames.fill(0);
        briefTokens.fill(Token{});
        briefTokenUses.fill(0);
        Begin();
    }

    void Choose() {
        std::array<std::uint32_t, ShortNames> most{};
        for (const auto id : model.defined) {
            if (!model.IsGlobal(id)) continue;
            const auto slot = model.contents[id] % ShortNames;
            if (uses[id] <= most[slot]) continue;
            most[slot] = uses[id];
            briefNames[slot] = id + 1;
        }
        for (const auto& entry : tokenIndex) {
            if (entry.token.head == 0) continue;
            const auto slot = model.TokenHash(entry.token) % ShortTokens;
            const auto order = std::pair{entry.uses, entry.token.head};
            if (order <= std::pair{briefTokenUses[slot], briefTokens[slot].head}) continue;
            briefTokenUses[slot] = entry.uses;
            briefTokens[slot] = entry.token;
        }
        Begin();
    }

    void Begin() {
        model.Begin(model.bound);
        lastTouch.resize(std::max<std::size_t>(lastTouch.size(), model.bound));
        lastLabel.resize(std::max<std::size_t>(lastLabel.size(), model.bound));
        names.resize(std::max<std::size_t>(names.size(), model.bound));
        ranks.assign(model.bound, NoRank);
        tokenIndex.assign(TokenIndexSlots, IndexedToken{});
        for (auto& stream : streams) stream.clear();
    }

    std::uint32_t Word(std::size_t position) const { return LoadWord(module + position * 4); }
    std::uint32_t Known(std::size_t position) const { return Word(position); }

    bool Head(std::size_t position, std::size_t remaining, Token& token) {
        token.head = Word(position);
        const auto count = token.head >> 16u;
        if (count == 0 || count > remaining) return false;
        const auto& layout = Layouts().Of(token.head & 0xffffu);
        if (count < 1u + layout.hasType + layout.hasResult) return false;
        token.type = layout.hasType ? Word(position + 1) : 0u;
        auto slot = static_cast<std::uint32_t>(Mix((static_cast<std::uint64_t>(token.head) << 32u) | token.type)) % TokenIndexSlots;
        while (tokenIndex[slot].token.head != 0 && (tokenIndex[slot].token.head != token.head || tokenIndex[slot].token.type != token.type)) slot = (slot + 1) % TokenIndexSlots;
        if (tokenIndex[slot].token.head != 0) {
            ++tokenIndex[slot].uses;
            const auto code = tokenIndex[slot].code;
            if (code < ShortTokens) {
                Put(Tokens, code);
            } else {
                Put(Tokens, ShortTokens + (code - ShortTokens) / 256u);
                Put(Tokens, (code - ShortTokens) % 256u);
            }
            return true;
        }
        const auto& chosen = briefTokens[model.TokenHash(token) % ShortTokens];
        const bool brief = chosen.head == token.head && chosen.type == token.type;
        Put(Tokens, NewTokenCode);
        PutNumber(TokenDefinitions, (token.head & 0xffffu) * 2u + brief);
        PutNumber(TokenDefinitions, count);
        if (layout.hasType) Id(token.type);
        const auto code = model.ClaimToken(token, brief);
        if (code < TokenSlots) tokenIndex[slot] = {token, code, 1};
        return true;
    }

    std::uint32_t Number(StreamId stream, std::uint32_t value) {
        PutNumber(stream, value);
        return value;
    }

    std::uint32_t Raw(StreamId stream, std::uint32_t value) {
        for (unsigned shift = 0; shift < 32; shift += 8) Put(stream, (value >> shift) & 0xffu);
        return value;
    }

    std::uint32_t Relative(StreamId stream, std::uint32_t value, std::uint32_t reference) {
        PutNumber(stream, ZigZag(static_cast<std::int64_t>(value) - static_cast<std::int64_t>(reference)));
        return value;
    }

    std::uint32_t Gap(std::uint32_t id, bool& brief) {
        brief = id < model.bound && std::find(briefNames.begin(), briefNames.end(), id + 1) != briefNames.end();
        PutNumber(GlobalGaps, ZigZag(static_cast<std::int64_t>(id) - static_cast<std::int64_t>(model.globalCursor) - 1) * 2u + brief);
        return id;
    }

    std::uint32_t Id(std::uint32_t id) {
        const auto kind = id < model.bound ? model.kinds[id] : IdKind::Unknown;
        if (kind == IdKind::Local) {
            const auto distance = static_cast<std::uint32_t>(model.touched.size()) - lastTouch[id];
            if (distance <= ShortDistances) {
                Put(Operands, LocalCodes + distance - 1);
            } else if (distance <= ShortDistances + DistancePages * 256u) {
                const auto rest = distance - ShortDistances - 1;
                Put(Operands, LocalCodes + ShortDistances + rest / 256u);
                Put(DistanceLows, rest % 256u);
            } else {
                Put(Operands, FarCode);
                PutNumber(DistanceLows, distance);
            }
            if (distance > UnloggedDistance) Touch(id);
            return id;
        }
        if (kind == IdKind::Global && names[id] < NameSlots) {
            ++uses[id];
            const auto name = names[id];
            if (name < ShortNames) {
                Put(Operands, name);
            } else {
                Put(Operands, ShortNames + (name - ShortNames) / 256u);
                Put(Operands, (name - ShortNames) % 256u);
            }
            return id;
        }
        Put(Operands, FreshCode);
        return Relative(Fresh, id, model.NextFree());
    }

    std::uint32_t Label(std::uint32_t id) {
        if (id < model.bound && model.kinds[id] == IdKind::Label) {
            PutNumber(Labels, model.labels.size() - lastLabel[id]);
            TouchLabel(id);
            return id;
        }
        PutNumber(Labels, 0);
        Relative(Fresh, id, model.NextFree());
        if (model.StartLabel(id)) TouchLabel(id);
        return id;
    }

    bool LabelResult(std::uint32_t& id) {
        const auto window = std::min<std::size_t>(model.pending.size(), PendingWindow);
        for (std::size_t depth = 0; depth < window; ++depth) {
            const auto position = model.pending.size() - 1 - depth;
            if (model.pending[position] != id) continue;
            PutNumber(Results, depth);
            model.pending.erase(model.pending.begin() + static_cast<std::ptrdiff_t>(position));
            return true;
        }
        PutNumber(Results, PendingWindow);
        Relative(Fresh, id, model.NextFree());
        return true;
    }

    std::uint32_t Target(std::uint32_t id, std::uint32_t& previous) {
        if (id >= model.bound || ranks[id] == NoRank) {
            PutNumber(AnnotationTargets, 0);
            PutNumber(AnnotationTargets, id);
            return id;
        }
        PutNumber(AnnotationTargets, 1 + ZigZag(static_cast<std::int64_t>(ranks[id]) - static_cast<std::int64_t>(previous)));
        previous = ranks[id];
        return id;
    }

    std::uint32_t SwitchStride(std::size_t position, std::uint32_t operands) const {
        const bool narrow = operands % 2 == 0;
        const bool wide = operands % 3 == 0;
        if (narrow != wide) return narrow ? 2 : 3;
        for (std::uint32_t i = 1; i < operands; i += 2) {
            const auto label = Word(position + i);
            if (label == 0 || label >= model.bound) return 3;
            if (model.kinds[label] == IdKind::Global || model.kinds[label] == IdKind::Local) return 3;
        }
        return 2;
    }

    void Touch(std::uint32_t id) {
        lastTouch[id] = static_cast<std::uint32_t>(model.touched.size());
        model.touched.push_back(id);
    }

    void TouchLabel(std::uint32_t id) {
        lastLabel[id] = static_cast<std::uint32_t>(model.labels.size());
        model.labels.push_back(id);
    }

    void Name(std::uint32_t id, std::uint32_t name) { names[id] = name; }

    void BeginAnnotations() {
        for (std::size_t i = 0; i < model.defined.size(); ++i) ranks[model.defined[i]] = static_cast<std::uint32_t>(i);
    }

    void Store(std::size_t, std::uint32_t) {}
    bool Failed() const { return false; }

    void Finish(std::vector<std::byte>& encoded) {
        std::size_t total = 1 + (HeaderWords - 1) * 4 + StreamCount * 10;
        for (const auto& stream : streams) total += stream.size();
        encoded.clear();
        encoded.reserve(total);
        encoded.push_back(StreamVersion);
        encoded.insert(encoded.end(), module + 4, module + HeaderWords * 4);
        for (const auto& stream : streams) AppendNumber(encoded, stream.size());
        for (const auto& stream : streams) encoded.insert(encoded.end(), stream.begin(), stream.end());
    }

private:
    static constexpr std::uint32_t NoRank = 0xffffffffu;

    struct IndexedToken {
        Token token;
        std::uint32_t code = 0;
        std::uint32_t uses = 0;
    };

    static void AppendNumber(std::vector<std::byte>& out, std::uint64_t value) {
        while (value >= 128) {
            out.push_back(static_cast<std::byte>((value & 127u) | 128u));
            value >>= 7u;
        }
        out.push_back(static_cast<std::byte>(value));
    }

    void Put(StreamId stream, std::uint32_t value) { streams[stream].push_back(static_cast<std::byte>(value)); }
    void PutNumber(StreamId stream, std::uint64_t value) { AppendNumber(streams[stream], value); }

    const std::byte* module = nullptr;
    std::array<std::vector<std::byte>, StreamCount> streams;
    std::vector<std::uint32_t> lastTouch;
    std::vector<std::uint32_t> lastLabel;
    std::vector<std::uint32_t> names;
    std::vector<std::uint32_t> ranks;
    std::vector<std::uint32_t> uses;
    std::array<std::uint32_t, ShortNames> briefNames{};
    std::array<Token, ShortTokens> briefTokens{};
    std::array<std::uint32_t, ShortTokens> briefTokenUses{};
    std::vector<IndexedToken> tokenIndex;
};

class Decoder {
public:
    Model model;

    bool Begin(std::span<const std::byte> encoded, std::span<std::byte> bytes) {
        failed = false;
        module = bytes.data();
        constexpr auto fixed = 1 + (HeaderWords - 1) * 4;
        if (encoded.size() < fixed || encoded[0] != StreamVersion) return false;
        StoreWord(module, SpirvMagic);
        std::memcpy(module + 4, encoded.data() + 1, (HeaderWords - 1) * 4);
        if (!PlausibleBound(LoadWord(module + BoundWord * 4))) return false;
        Cursor sizes{encoded.data() + fixed, encoded.data() + encoded.size()};
        std::array<std::uint64_t, StreamCount> lengths{};
        for (auto& length : lengths) length = GetNumber(sizes);
        if (failed) return false;
        const auto* next = sizes.next;
        for (std::size_t i = 0; i < StreamCount; ++i) {
            if (lengths[i] > static_cast<std::uint64_t>(sizes.end - next)) return false;
            streams[i] = {next, next + static_cast<std::ptrdiff_t>(lengths[i])};
            next = streams[i].end;
        }
        if (next != sizes.end) return false;
        model.Begin(LoadWord(module + BoundWord * 4));
        return true;
    }

    std::uint32_t Word(std::size_t) const { return 0; }
    std::uint32_t Known(std::size_t position) const { return LoadWord(module + position * 4); }

    bool Head(std::size_t position, std::size_t remaining, Token& token) {
        auto code = Get(Tokens);
        if (code == NewTokenCode) {
            const auto choice = GetNumber(streams[TokenDefinitions]);
            const auto opcode = choice / 2u;
            const auto count = GetNumber(streams[TokenDefinitions]);
            if (opcode > 0xffffu || count == 0 || count > 0xffffu) return false;
            token.head = static_cast<std::uint32_t>(opcode | (count << 16u));
            const auto& layout = Layouts().Of(token.head & 0xffffu);
            if (count < 1u + layout.hasType + layout.hasResult) return false;
            token.type = layout.hasType ? Id(0) : 0u;
            model.ClaimToken(token, choice % 2u != 0);
        } else {
            if (code >= ShortTokens) code = ShortTokens + (code - ShortTokens) * 256u + Get(Tokens);
            token = model.tokens[code];
        }
        const auto count = token.head >> 16u;
        if (count == 0 || count > remaining) return false;
        Store(position, token.head);
        if (Layouts().Of(token.head & 0xffffu).hasType) Store(position + 1, token.type);
        return true;
    }

    std::uint32_t Number(StreamId stream, std::uint32_t) {
        const auto value = GetNumber(streams[stream]);
        if (value > 0xffffffffu) failed = true;
        return static_cast<std::uint32_t>(value);
    }

    std::uint32_t Raw(StreamId stream, std::uint32_t) {
        auto& source = streams[stream];
        if (source.end - source.next < 4) {
            failed = true;
            return 0;
        }
        const auto value = LoadWord(source.next);
        source.next += 4;
        return value;
    }

    std::uint32_t Relative(StreamId stream, std::uint32_t, std::uint32_t reference) {
        const auto value = static_cast<std::uint64_t>(UnZigZag(GetNumber(streams[stream]))) + reference;
        if (value > 0xffffffffu) failed = true;
        return static_cast<std::uint32_t>(value);
    }

    std::uint32_t Gap(std::uint32_t, bool& brief) {
        const auto value = GetNumber(streams[GlobalGaps]);
        brief = value % 2u != 0;
        const auto id = static_cast<std::uint64_t>(UnZigZag(value / 2u)) + model.globalCursor + 1;
        if (id > 0xffffffffu) failed = true;
        return static_cast<std::uint32_t>(id);
    }

    std::uint32_t Id(std::uint32_t) {
        const auto code = Get(Operands);
        if (code >= LocalCodes) {
            std::uint64_t distance = code - LocalCodes + 1;
            if (distance > ShortDistances) {
                if (code == FreshCode) return Relative(Fresh, 0, model.NextFree());
                if (code == FarCode) {
                    distance = GetNumber(streams[DistanceLows]);
                } else {
                    distance = ShortDistances + 1 + (distance - ShortDistances - 1) * 256u + Get(DistanceLows);
                }
            }
            if (distance == 0 || distance > model.touched.size()) {
                failed = true;
                return 0;
            }
            const auto id = model.touched[model.touched.size() - static_cast<std::size_t>(distance)];
            if (distance > UnloggedDistance) model.touched.push_back(id);
            return id;
        }
        const auto name = code < ShortNames ? code : ShortNames + (code - ShortNames) * 256u + Get(Operands);
        const auto id = model.nameSlots[name];
        if (id == 0) {
            failed = true;
            return 0;
        }
        return id - 1;
    }

    std::uint32_t Label(std::uint32_t) {
        const auto distance = GetNumber(streams[Labels]);
        if (distance != 0) {
            if (distance > model.labels.size()) {
                failed = true;
                return 0;
            }
            const auto id = model.labels[model.labels.size() - static_cast<std::size_t>(distance)];
            model.labels.push_back(id);
            return id;
        }
        const auto id = Relative(Fresh, 0, model.NextFree());
        if (model.StartLabel(id)) TouchLabel(id);
        return id;
    }

    bool LabelResult(std::uint32_t& id) {
        const auto depth = GetNumber(streams[Results]);
        if (depth < PendingWindow) {
            if (depth >= model.pending.size()) return false;
            const auto position = model.pending.size() - 1 - static_cast<std::size_t>(depth);
            id = model.pending[position];
            model.pending.erase(model.pending.begin() + static_cast<std::ptrdiff_t>(position));
            return true;
        }
        id = Relative(Fresh, 0, model.NextFree());
        return depth == PendingWindow;
    }

    std::uint32_t Target(std::uint32_t, std::uint32_t& previous) {
        const auto code = GetNumber(streams[AnnotationTargets]);
        if (code == 0) return Number(AnnotationTargets, 0);
        const auto rank = static_cast<std::uint64_t>(UnZigZag(code - 1)) + previous;
        if (rank >= model.defined.size()) {
            failed = true;
            return 0;
        }
        previous = static_cast<std::uint32_t>(rank);
        return model.defined[static_cast<std::size_t>(rank)];
    }

    std::uint32_t SwitchStride(std::size_t, std::uint32_t) const { return 0; }

    void Touch(std::uint32_t id) { model.touched.push_back(id); }
    void TouchLabel(std::uint32_t id) { model.labels.push_back(id); }

    void Name(std::uint32_t, std::uint32_t) {}
    void BeginAnnotations() {}
    void Store(std::size_t position, std::uint32_t value) { StoreWord(module + position * 4, value); }
    bool Failed() const { return failed; }

    bool Finish() const {
        return !failed && std::all_of(streams.begin(), streams.end(), [](const Cursor& stream) { return stream.next == stream.end; });
    }

private:
    struct Cursor {
        const std::byte* next = nullptr;
        const std::byte* end = nullptr;
    };

    std::uint32_t Get(StreamId stream) {
        auto& source = streams[stream];
        if (source.next == source.end) {
            failed = true;
            return 0;
        }
        return static_cast<std::uint32_t>(*source.next++);
    }

    std::uint64_t GetNumber(Cursor& source) {
        std::uint64_t value = 0;
        for (unsigned shift = 0; shift < 63; shift += 7) {
            if (source.next == source.end) break;
            const auto byte = static_cast<std::uint64_t>(*source.next++);
            value |= (byte & 127u) << shift;
            if (byte < 128) return value;
        }
        failed = true;
        return 0;
    }

    std::byte* module = nullptr;
    bool failed = false;
    std::array<Cursor, StreamCount> streams{};
};

template<class Coder>
class Walker {
public:
    Walker(Coder& target, std::size_t total) : coder(target), model(target.model), words(total) {}

    bool Run() {
        std::size_t position = HeaderWords;
        bool inFunctions = false;
        while (position < words) {
            Token token;
            if (!coder.Head(position, words - position, token)) return false;
            const auto opcode = token.head & 0xffffu;
            const auto count = token.head >> 16u;
            const auto& layout = Layouts().Of(opcode);
            inFunctions = inFunctions || opcode == OpFunction;
            const auto next = position + count;
            auto operand = position + 1 + (layout.hasType ? 1 : 0);
            std::uint32_t result = 0;
            if (layout.hasResult) {
                result = coder.Word(operand);
                if (!Result(opcode, inFunctions, result)) return false;
                coder.Store(operand++, result);
            }
            if (layout.annotation) {
                model.annotations.push_back(static_cast<std::uint32_t>(position));
            } else if (inFunctions) {
                if (opcode == OpSwitch) {
                    Switch(operand, next);
                } else {
                    Operands<false>(layout, operand, next);
                }
                if (layout.hasResult) DefineLocal(opcode, result);
            } else {
                content = Mix(opcode * 0x9e3779b97f4a7c15ull + model.Content(token.type));
                Operands<true>(layout, operand, next);
                if (layout.hasResult) DefineGlobal(result);
            }
            if (coder.Failed()) return false;
            position = next;
        }
        coder.BeginAnnotations();
        std::uint32_t target = 0;
        for (const auto annotation : model.annotations) {
            if (!Annotation(annotation, target)) return false;
        }
        return true;
    }

private:
    bool Result(std::uint32_t opcode, bool inFunctions, std::uint32_t& id) {
        if (!inFunctions) {
            id = coder.Gap(id, briefName);
            if (!model.Definable(id)) return false;
            model.globalCursor = id;
            return true;
        }
        if (opcode == OpLabel) return coder.LabelResult(id) && model.Definable(id);
        id = coder.Relative(Results, id, model.NextFree());
        if (!model.Definable(id)) return false;
        model.MoveCursor(id, opcode == OpFunction);
        return true;
    }

    void DefineLocal(std::uint32_t opcode, std::uint32_t id) {
        model.defined.push_back(id);
        if (opcode != OpLabel) {
            model.kinds[id] = IdKind::Local;
            coder.Touch(id);
        } else if (model.kinds[id] != IdKind::Label) {
            model.kinds[id] = IdKind::Label;
            coder.TouchLabel(id);
            model.cursor = std::max(model.cursor, id);
        }
    }

    void DefineGlobal(std::uint32_t id) {
        model.defined.push_back(id);
        model.kinds[id] = IdKind::Global;
        model.contents[id] = static_cast<std::uint32_t>(content >> 16u);
        coder.Name(id, model.ClaimName(id, model.contents[id], briefName));
    }

    template<bool Global>
    void Operands(const Layout& layout, std::size_t position, std::size_t end) {
        std::uint32_t index = 0;
        std::uint32_t memoryLiterals = 0;
        std::uint32_t memoryIds = 0;
        for (; position < end; ++position) {
            auto kind = Operand::Literal;
            if (index < layout.total) kind = layout.operands[index++];
            if (index == layout.total && layout.fixed < layout.total) index = layout.fixed;
            auto word = coder.Word(position);
            switch (kind) {
            case Operand::Id: word = coder.Id(word); break;
            case Operand::Label: word = coder.Label(word); break;
            case Operand::Word: word = coder.Number(StreamId::Words, word); break;
            case Operand::Text: word = coder.Raw(StreamId::Strings, word); break;
            case Operand::Memory:
                if (memoryLiterals != 0) {
                    --memoryLiterals;
                    word = coder.Number(StreamId::Literals, word);
                } else if (memoryIds != 0) {
                    --memoryIds;
                    word = coder.Id(word);
                } else {
                    word = coder.Number(StreamId::Literals, word);
                    memoryLiterals = (word & MemoryAligned) != 0 ? 1 : 0;
                    memoryIds = ((word & MemoryMakeAvailable) != 0 ? 1u : 0u) + ((word & MemoryMakeVisible) != 0 ? 1u : 0u);
                }
                break;
            default: word = coder.Number(StreamId::Literals, word); break;
            }
            coder.Store(position, word);
            if constexpr (Global) content = Mix(content * 31u + (kind == Operand::Id && model.IsGlobal(word) ? model.contents[word] : word));
        }
    }

    void Switch(std::size_t position, std::size_t end) {
        if (position < end) coder.Store(position, coder.Id(coder.Word(position)));
        if (++position < end) coder.Store(position, coder.Label(coder.Word(position)));
        if (++position >= end) return;
        const auto stride = coder.Number(StreamId::Literals, coder.SwitchStride(position, static_cast<std::uint32_t>(end - position)));
        std::uint32_t index = 0;
        for (; position < end; ++position) {
            const auto word = coder.Word(position);
            if (++index == stride) {
                coder.Store(position, coder.Label(word));
                index = 0;
            } else {
                coder.Store(position, coder.Number(StreamId::Literals, word));
            }
        }
    }

    bool Annotation(std::size_t position, std::uint32_t& target) {
        const auto head = coder.Known(position);
        const auto end = position + (head >> 16u);
        const auto opcode = head & 0xffffu;
        const auto& layout = Layouts().Of(opcode);
        std::uint32_t chain = 0;
        std::uint32_t index = 0;
        bool first = true;
        for (++position; position < end; ++position) {
            const auto kind = layout.operands[index++];
            if (index == layout.total) index = layout.fixed;
            auto word = coder.Word(position);
            switch (kind) {
            case Operand::Target:
                word = coder.Target(word, first ? target : chain);
                first = false;
                break;
            case Operand::Text:
                word = coder.Raw(StreamId::Strings, word);
                if (opcode == OpEntryPoint && !EndsText(word)) --index;
                break;
            default: word = coder.Number(StreamId::AnnotationLiterals, word); break;
            }
            coder.Store(position, word);
        }
        return !coder.Failed();
    }

    Coder& coder;
    Model& model;
    std::size_t words;
    std::uint64_t content = 0;
    bool briefName = false;
};

template<typename TCoder>
class CoderPool {
public:
    [[nodiscard]] std::unique_ptr<TCoder> Take() {
        {
            std::lock_guard lock(mutex);
            if (!idle.empty()) {
                auto coder = std::move(idle.back());
                idle.pop_back();
                untouched = std::min(untouched, idle.size());
                return coder;
            }
        }
        return std::make_unique<TCoder>();
    }

    void Return(std::unique_ptr<TCoder> coder) {
        std::lock_guard lock(mutex);
        if (idle.size() < MaximumIdle) idle.push_back(std::move(coder));
    }

    void Trim() {
        std::vector<std::unique_ptr<TCoder>> dropped;
        std::lock_guard lock(mutex);
        const auto end = idle.begin() + static_cast<std::ptrdiff_t>(untouched);
        dropped.assign(std::make_move_iterator(idle.begin()), std::make_move_iterator(end));
        idle.erase(idle.begin(), end);
        untouched = idle.size();
    }

private:
    static constexpr std::size_t MaximumIdle = 48;
    std::mutex mutex;
    std::vector<std::unique_ptr<TCoder>> idle;
    std::size_t untouched = 0;
};

template<typename TCoder>
CoderPool<TCoder>& Coders() {
    static auto* pool = new CoderPool<TCoder>();
    return *pool;
}

}

bool EncodeSpirv(std::span<const std::byte> module, std::vector<std::byte>& encoded) {
    encoded.clear();
    const auto words = module.size() / 4;
    if (module.size() % 4 != 0 || words < HeaderWords || words > MaximumWords) return false;
    if (LoadWord(module.data()) != SpirvMagic) return false;
    if (!PlausibleBound(LoadWord(module.data() + BoundWord * 4))) return false;
    auto encoder = Coders<Encoder>().Take();
    encoder->Survey(module);
    bool done = Walker<Encoder>(*encoder, words).Run();
    if (done) {
        encoder->Choose();
        done = Walker<Encoder>(*encoder, words).Run();
    }
    if (done) encoder->Finish(encoded);
    Coders<Encoder>().Return(std::move(encoder));
    return done;
}

void TrimSpirvBuffers() {
    Coders<Encoder>().Trim();
    Coders<Decoder>().Trim();
}

bool DecodeSpirv(std::span<const std::byte> encoded, std::span<std::byte> module) {
    const auto words = module.size() / 4;
    if (module.size() % 4 != 0 || words < HeaderWords || words > MaximumWords) return false;
    auto decoder = Coders<Decoder>().Take();
    const bool done = decoder->Begin(encoded, module) && Walker<Decoder>(*decoder, words).Run() && decoder->Finish();
    Coders<Decoder>().Return(std::move(decoder));
    return done;
}

}
