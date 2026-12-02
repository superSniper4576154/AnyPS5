#include "SpirvTransform.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <random>
#include <string_view>
#include <unordered_set>
#include <vector>

using namespace ShaderCachePack;

namespace {

int failures = 0;

void Check(bool condition, const char* what, int line) {
    if (condition) return;
    ++failures;
    std::printf("FAILED line %d: %s\n", line, what);
    std::fflush(stdout);
}

#define CHECK(condition) Check(static_cast<bool>(condition), #condition, __LINE__)

using Bytes = std::vector<std::byte>;
using Words = std::vector<std::uint32_t>;

constexpr std::size_t GuardBytes = 64;
constexpr std::byte GuardValue{0xa5};

struct Builder {
    Words words{0x07230203u, 0x00010600u, 0u, 1u, 0u};

    explicit Builder(std::uint32_t bound) { words[3] = bound; }

    void Op(std::uint32_t opcode, const Words& operands) {
        words.push_back(static_cast<std::uint32_t>(operands.size() + 1) << 16u | opcode);
        words.insert(words.end(), operands.begin(), operands.end());
    }

    void Text(std::uint32_t opcode, Words operands, std::string_view text, std::initializer_list<std::uint32_t> after = {}) {
        for (std::size_t at = 0; at <= text.size(); at += 4) {
            std::uint32_t word = 0;
            for (std::size_t i = 0; i < 4 && at + i < text.size(); ++i) word |= static_cast<std::uint32_t>(static_cast<unsigned char>(text[at + i])) << (8 * i);
            operands.push_back(word);
        }
        operands.insert(operands.end(), after);
        Op(opcode, operands);
    }
};

Bytes ToBytes(const Words& words) {
    Bytes bytes(words.size() * 4);
    if (!bytes.empty()) std::memcpy(bytes.data(), words.data(), bytes.size());
    return bytes;
}

bool DecodeGuarded(std::span<const std::byte> encoded, std::size_t size, Bytes& module) {
    Bytes buffer(size + 2 * GuardBytes, GuardValue);
    const Bytes source(encoded.begin(), encoded.end());
    const bool decoded = DecodeSpirv(source, std::span(buffer).subspan(GuardBytes, size));
    const auto guarded = [](std::byte value) { return value == GuardValue; };
    CHECK(std::all_of(buffer.begin(), buffer.begin() + GuardBytes, guarded));
    CHECK(std::all_of(buffer.end() - GuardBytes, buffer.end(), guarded));
    module.assign(buffer.begin() + GuardBytes, buffer.end() - GuardBytes);
    return decoded;
}

bool RoundTrips(const Bytes& module) {
    Bytes encoded;
    Bytes decoded;
    return EncodeSpirv(module, encoded) && DecodeGuarded(encoded, module.size(), decoded) && decoded == module;
}

bool Rejected(const Words& words) {
    Bytes encoded;
    return !EncodeSpirv(ToBytes(words), encoded);
}

Words SpecialOperands() {
    Builder b(90);
    b.Op(17, {1});
    b.Text(10, {}, "SPV_KHR_shader_ballot");
    b.Text(11, {80}, "GLSL.std.450");
    b.Op(14, {0, 1});
    b.Text(15, {5, 30}, "main", {20, 21, 88});
    b.Op(16, {30, 17, 8, 8, 1});
    b.Op(331, {30, 38, 8, 9, 10});
    b.Text(7, {81}, "file.comp");
    b.Op(3, {2, 450, 81});
    b.Text(5, {20}, "");
    b.Text(5, {30}, "a name");
    b.Text(6, {40, 1}, "member");
    b.Op(71, {20, 34, 0});
    b.Op(71, {50, 42});
    b.Op(71, {89, 5300});
    b.Op(332, {21, 27, 9});
    b.Op(72, {40, 0, 35, 0xffffffffu});
    b.Op(73, {82});
    b.Op(74, {82, 20, 21});
    b.Op(75, {82, 40, 0, 40, 1});
    b.Text(5632, {20, 5635}, "semantic");
    b.Op(19, {1});
    b.Op(20, {2});
    b.Op(21, {3, 32, 0});
    b.Op(21, {4, 64, 0});
    b.Op(22, {5, 32});
    b.Op(22, {6, 64});
    b.Op(21, {7, 16, 1});
    b.Op(43, {3, 8, 8});
    b.Op(43, {3, 9, 0xdeadbeefu});
    b.Op(43, {3, 10, 1});
    b.Op(43, {4, 11, 0x89abcdefu, 0x01234567u});
    b.Op(43, {5, 12, 0x3f800000u});
    b.Op(43, {6, 13, 0, 0x3ff00000u});
    b.Op(43, {7, 14, 0xffffffffu});
    b.Op(43, {3, 15, 8});
    b.Op(50, {3, 16, 8});
    b.Op(52, {3, 17, 128, 16, 8});
    b.Op(23, {18, 5, 4});
    b.Op(44, {18, 19, 12, 12, 12, 12});
    b.Op(39, {41, 5349});
    b.Op(30, {40, 3, 41});
    b.Op(32, {41, 5349, 40});
    b.Op(32, {42, 12, 3});
    b.Op(59, {42, 20, 12});
    b.Op(59, {42, 21, 12, 8});
    b.Op(33, {22, 1});
    b.Op(25, {23, 5, 1, 0, 0, 0, 1, 0});
    b.Op(27, {24, 23});
    b.Op(1, {24, 25});
    b.Op(54, {1, 30, 0, 22});
    b.Op(248, {31});
    b.Op(61, {3, 50, 20});
    b.Op(61, {3, 51, 20, 2, 4});
    b.Op(61, {3, 52, 20, 0x32, 4, 8});
    b.Op(62, {20, 51, 0x2a, 4, 8});
    b.Op(63, {20, 21, 2, 4, 0x10, 8});
    b.Op(12, {5, 53, 80, 31, 12});
    b.Op(87, {18, 54, 25, 53});
    b.Op(88, {18, 55, 25, 53, 0x2, 12});
    b.Op(88, {18, 56, 25, 53, 0xc, 12, 13, 9});
    b.Op(99, {25, 53, 54, 0x40, 8});
    b.Op(79, {18, 57, 54, 55, 0, 5, 0xffffffffu, 7});
    b.Op(81, {5, 58, 57, 3});
    b.Op(230, {3, 59, 20, 8, 9, 9, 50, 51});
    b.Op(246, {36, 35, 0x9, 4});
    b.Op(249, {32});
    b.Op(248, {32});
    b.Op(245, {3, 60, 50, 31, 61, 35});
    b.Op(247, {34, 0});
    b.Op(251, {60, 33, 0, 34, 7, 33});
    b.Op(248, {33});
    b.Op(8, {81, 12, 1});
    b.Op(251, {11, 34, 1, 0, 34, 0xffffffffu, 0xffffffffu, 34});
    b.Op(248, {34});
    b.Op(251, {60, 35, 1, 34, 2, 35, 3, 35});
    b.Op(248, {35});
    b.Op(61, {3, 61, 20});
    b.Op(250, {2, 32, 36, 10, 1});
    b.Op(248, {36});
    b.Op(251, {60, 37});
    b.Op(248, {37});
    b.Op(6999, {3, 70, 0xffffffffu});
    b.Op(60000, {});
    b.Op(128, {3, 71, 70, 0x12345678u});
    b.Op(128, {3, 89, 71, 89});
    b.Op(128, {3, 72, 89, 88});
    b.Op(253, {});
    b.Op(56, {});
    return b.words;
}

Words RepeatedBody(std::uint32_t instructions, std::uint32_t extraConstants, std::uint32_t extraInstructionAt) {
    constexpr std::uint32_t Types = 3;
    std::vector<std::uint32_t> constantIds;
    Words body;
    std::uint32_t next = 10;
    const auto emit = [&](std::uint32_t opcode, std::initializer_list<std::uint32_t> operands) {
        body.push_back(static_cast<std::uint32_t>(operands.size() + 1) << 16u | opcode);
        body.insert(body.end(), operands);
    };
    for (std::uint32_t i = 0; i < extraConstants; ++i) constantIds.push_back(next++);
    std::vector<std::uint32_t> values{next++};
    emit(1, {Types, values.back()});
    std::mt19937 random(7);
    std::vector<std::uint32_t> shared(64, 0);
    Words decorated;
    for (std::uint32_t i = 0; i < instructions; ++i) {
        if (i == extraInstructionAt) emit(200, {Types, next++, values.back()});
        const auto slot = random() % 4 == 0 ? random() % 64 : random() % 8;
        if (shared[slot] == 0) {
            shared[slot] = next++;
            constantIds.push_back(shared[slot]);
        }
        const auto back = std::min<std::size_t>(values.size(), 1 + random() % 40);
        const auto id = next++;
        emit(128 + random() % 5, {Types, id, values[values.size() - back], shared[slot]});
        if (random() % 16 == 0) decorated.push_back(id);
        values.push_back(id);
    }
    Builder b(next);
    for (const auto id : decorated) b.Op(71, {id, 42});
    b.Op(19, {1});
    b.Op(33, {2, 1});
    b.Op(21, {Types, 32, 0});
    std::uint32_t extra = 0;
    for (const auto id : constantIds) {
        const auto position = static_cast<std::uint32_t>(std::find(shared.begin(), shared.end(), id) - shared.begin());
        b.Op(43, {Types, id, position < shared.size() ? position : 0x10000u + extra++});
    }
    b.Op(54, {1, 4, 0, 2});
    b.Op(248, {5});
    b.words.insert(b.words.end(), body.begin(), body.end());
    b.Op(253, {});
    b.Op(56, {});
    return b.words;
}

double SharedRuns(const Bytes& base, const Bytes& sibling) {
    constexpr std::size_t Run = 16;
    std::unordered_set<std::string_view> runs;
    const std::string_view from(reinterpret_cast<const char*>(base.data()), base.size());
    const std::string_view to(reinterpret_cast<const char*>(sibling.data()), sibling.size());
    for (std::size_t at = 0; at + Run <= from.size(); ++at) runs.insert(from.substr(at, Run));
    std::size_t covered = 0;
    std::size_t end = 0;
    for (std::size_t at = 0; at + Run <= to.size(); ++at) {
        if (!runs.contains(to.substr(at, Run))) continue;
        covered += at + Run - std::max(at, end);
        end = at + Run;
    }
    return static_cast<double>(covered) / static_cast<double>(to.size());
}

void TestRoundTrips() {
    const auto special = SpecialOperands();
    CHECK(RoundTrips(ToBytes(special)));
    for (std::size_t position = 5; position < special.size(); position += special[position] >> 16u) {
        CHECK(RoundTrips(ToBytes(Words(special.begin(), special.begin() + static_cast<std::ptrdiff_t>(position)))));
    }
    CHECK(RoundTrips(ToBytes(RepeatedBody(3000, 0, 0xffffffffu))));
    Builder sparse(0x400000);
    sparse.Op(19, {0x3fffff});
    sparse.Op(20, {0});
    sparse.Op(54, {0x3fffff, 0x3ffffe, 0, 0});
    sparse.Op(249, {0xffffffffu});
    sparse.Op(248, {0x200000});
    CHECK(RoundTrips(ToBytes(sparse.words)));
    Builder crowded(40000);
    crowded.Op(21, {1, 32, 0});
    for (std::uint32_t i = 0; i < 20000; ++i) crowded.Op(43, {1, i + 2, i / 2});
    for (std::uint32_t i = 0; i < 9000; ++i) crowded.Op(1, {i + 2, i + 20002});
    crowded.Op(54, {1, 30000, 0, 1});
    for (std::uint32_t i = 0; i < 8000; ++i) crowded.Op(128, {1, i + 30001, i + 2, 20001 - i});
    for (std::uint32_t i = 0; i < 200; ++i) crowded.Op(249, {i + 39000});
    for (std::uint32_t i = 0; i < 200; ++i) crowded.Op(248, {i + 39000});
    CHECK(RoundTrips(ToBytes(crowded.words)));
}

void TestRandomOperands() {
    const auto special = SpecialOperands();
    std::mt19937 random(11);
    int accepted = 0;
    for (int round = 0; round < 3000; ++round) {
        auto words = special;
        for (int change = 0; change < 3; ++change) {
            auto& word = words[5 + random() % (words.size() - 5)];
            word = random() % 3 == 0 ? static_cast<std::uint32_t>(random()) : random() % 95;
        }
        Bytes encoded;
        const auto module = ToBytes(words);
        if (!EncodeSpirv(module, encoded)) continue;
        ++accepted;
        Bytes decoded;
        CHECK(DecodeGuarded(encoded, module.size(), decoded) && decoded == module);
    }
    CHECK(accepted > 500);
}

void TestRejected() {
    const auto special = SpecialOperands();
    Bytes encoded;
    auto odd = ToBytes(special);
    odd.push_back(std::byte{0});
    CHECK(!EncodeSpirv(odd, encoded));
    CHECK(!EncodeSpirv({}, encoded));
    CHECK(Rejected({0x07230203u, 0x00010600u, 0u, 1u}));
    auto words = special;
    words[0] = 0x03022307u;
    CHECK(Rejected(words));
    for (const std::uint32_t bound : {0u, 0x400001u, 0xffffffffu, 60u}) {
        words = special;
        words[3] = bound;
        CHECK(Rejected(words));
    }
    words = special;
    words.push_back(0u);
    CHECK(Rejected(words));
    words.back() = 2u << 16u | 253u;
    CHECK(Rejected(words));
    words.back() = 1u << 16u | 128u;
    CHECK(Rejected(words));
    Builder twice(10);
    twice.Op(19, {1});
    twice.Op(20, {1});
    CHECK(Rejected(twice.words));
}

void TestCorruptStreams() {
    const auto module = ToBytes(SpecialOperands());
    Bytes encoded;
    CHECK(EncodeSpirv(module, encoded));
    Bytes decoded;
    for (std::size_t size = 0; size < encoded.size(); ++size) CHECK(!DecodeGuarded(std::span(encoded).first(size), module.size(), decoded));
    auto longer = encoded;
    longer.push_back(std::byte{0});
    CHECK(!DecodeGuarded(longer, module.size(), decoded));
    for (const auto size : {std::size_t{0}, std::size_t{4}, std::size_t{20}, module.size() - 4, module.size() - 1, module.size() + 1, module.size() + 4}) {
        CHECK(!DecodeGuarded(encoded, size, decoded));
    }
    auto version = encoded;
    version[0] = std::byte{2};
    CHECK(!DecodeGuarded(version, module.size(), decoded));
    Bytes larger;
    const auto body = ToBytes(RepeatedBody(400, 0, 0xffffffffu));
    CHECK(EncodeSpirv(body, larger));
    std::mt19937 random(3);
    for (int round = 0; round < 8000; ++round) {
        const bool special = round % 2 == 0;
        auto corrupt = special ? encoded : larger;
        const auto changes = 1 + random() % 4;
        for (std::uint32_t i = 0; i < changes; ++i) corrupt[random() % corrupt.size()] = static_cast<std::byte>(random());
        (void)DecodeGuarded(corrupt, special ? module.size() : body.size(), decoded);
    }
    CHECK(DecodeGuarded(encoded, module.size(), decoded) && decoded == module);
}

void TestSiblings() {
    const auto base = ToBytes(RepeatedBody(6000, 0, 0xffffffffu));
    const auto shifted = ToBytes(RepeatedBody(6000, 37, 0xffffffffu));
    const auto inserted = ToBytes(RepeatedBody(6000, 5, 3000));
    Bytes encodedBase;
    Bytes encodedShifted;
    Bytes encodedInserted;
    CHECK(EncodeSpirv(base, encodedBase) && EncodeSpirv(shifted, encodedShifted) && EncodeSpirv(inserted, encodedInserted));
    CHECK(RoundTrips(shifted) && RoundTrips(inserted));
    CHECK(SharedRuns(base, shifted) < 0.5);
    CHECK(SharedRuns(encodedBase, encodedShifted) > 0.97);
    CHECK(SharedRuns(encodedBase, encodedInserted) > 0.97);
    CHECK(encodedBase.size() * 3 < base.size());
}

std::span<const std::byte> EntryModule(const Bytes& file) {
    constexpr std::size_t HeaderBytes = 48;
    constexpr std::size_t ArtifactHeaderBytes = 12;
    if (file.size() < HeaderBytes) return {};
    std::uint64_t keyBytes = 0;
    std::memcpy(&keyBytes, file.data() + 16, sizeof(keyBytes));
    if (keyBytes > file.size() - HeaderBytes) return {};
    const auto payload = (HeaderBytes + static_cast<std::size_t>(keyBytes) + 7) / 8 * 8;
    const auto isModule = [&](std::size_t offset) {
        std::uint32_t magic = 0;
        if (offset + 20 > file.size()) return false;
        std::memcpy(&magic, file.data() + offset, sizeof(magic));
        return magic == 0x07230203u;
    };
    if (isModule(payload)) return std::span(file).subspan(payload);
    if (!isModule(payload + ArtifactHeaderBytes)) return {};
    std::uint64_t words = 0;
    std::memcpy(&words, file.data() + payload + 4, sizeof(words));
    if (words > (file.size() - payload - ArtifactHeaderBytes) / 4) return {};
    return std::span(file).subspan(payload + ArtifactHeaderBytes, static_cast<std::size_t>(words) * 4);
}

void TestRealEntries() {
    const char* folder = std::getenv("SHADER_CACHE_TEST_ENTRIES");
    if (folder == nullptr || *folder == '\0') return;
    constexpr int Sample = 200;
    int modules = 0;
    int encoded = 0;
    for (const auto& entry : std::filesystem::directory_iterator(folder)) {
        if (modules == Sample) break;
        if (!entry.is_regular_file()) continue;
        std::ifstream stream(entry.path(), std::ios::binary);
        Bytes file(static_cast<std::size_t>(entry.file_size()));
        stream.read(reinterpret_cast<char*>(file.data()), static_cast<std::streamsize>(file.size()));
        const auto module = EntryModule(file);
        if (!stream || module.empty()) continue;
        ++modules;
        Bytes compact;
        if (!EncodeSpirv(module, compact)) continue;
        ++encoded;
        Bytes decoded(module.size());
        CHECK(DecodeSpirv(compact, decoded) && std::equal(decoded.begin(), decoded.end(), module.begin(), module.end()));
    }
    std::printf("real entries: %d of %d modules encoded\n", encoded, modules);
    CHECK(modules == 0 || encoded != 0);
}

}

int main() {
    TestRoundTrips();
    TestRandomOperands();
    TestRejected();
    TestCorruptStreams();
    TestSiblings();
    TestRealEntries();
    if (failures == 0) std::printf("all SPIR-V transform tests passed\n");
    return failures == 0 ? 0 : 1;
}
