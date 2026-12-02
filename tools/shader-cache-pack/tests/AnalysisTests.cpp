#include "EntryAnalysis.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace ShaderCachePack;

int failures = 0;

void Require(bool condition, const std::string& what) {
    if (condition) return;
    ++failures;
    std::fprintf(stderr, "FAILED: %s\n", what.c_str());
}

class Random {
public:
    explicit Random(std::uint64_t seed) : state(seed) {}
    std::uint64_t Next() {
        state += 0x9e3779b97f4a7c15ull;
        auto value = state;
        value = (value ^ (value >> 30u)) * 0xbf58476d1ce4e5b9ull;
        value = (value ^ (value >> 27u)) * 0x94d049bb133111ebull;
        return value ^ (value >> 31u);
    }
    std::uint32_t Below(std::uint32_t limit) { return static_cast<std::uint32_t>(Next() % limit); }

private:
    std::uint64_t state;
};

using Words = std::vector<std::uint32_t>;
using Bytes = std::vector<std::byte>;

void AppendInstruction(Words& words, Random& random, std::uint32_t minimumWords) {
    const auto count = minimumWords + random.Below(6);
    words.push_back((count << 16u) | (1u + random.Below(400)));
    for (std::uint32_t i = 1; i < count; ++i) words.push_back(random.Below(4096));
}

Words Preamble() {
    Words words{0x07230203u, 0x00010500u, 0x000d000bu, 5000u, 0u};
    Random random(0x5eedull);
    words.push_back((2u << 16u) | 17u);
    words.push_back(1u);
    for (int i = 0; i < 40; ++i) AppendInstruction(words, random, 2);
    return words;
}

Words MakeModule(std::uint64_t seed, std::size_t instructions) {
    Words words = Preamble();
    Random random(seed);
    for (std::size_t i = 0; i < instructions; ++i) AppendInstruction(words, random, 2);
    return words;
}

Words Renumber(const Words& module, std::uint32_t shift) {
    Words words = module;
    const auto bound = words[3];
    words[3] += shift;
    std::size_t position = 5;
    while (position < words.size()) {
        const auto count = words[position] >> 16u;
        for (std::size_t i = position + 1; i < position + count; ++i) {
            if (words[i] >= 16u && words[i] < bound) words[i] += shift;
        }
        position += count;
    }
    return words;
}

Bytes AsBytes(const Words& words) {
    Bytes bytes(words.size() * 4);
    for (std::size_t i = 0; i < words.size(); ++i) {
        for (int b = 0; b < 4; ++b) bytes[i * 4 + b] = static_cast<std::byte>((words[i] >> (8 * b)) & 0xffu);
    }
    return bytes;
}

void PutU32(Bytes& out, std::uint32_t value) {
    for (int b = 0; b < 4; ++b) out.push_back(static_cast<std::byte>((value >> (8 * b)) & 0xffu));
}

void PutU64(Bytes& out, std::uint64_t value) {
    for (int b = 0; b < 8; ++b) out.push_back(static_cast<std::byte>((value >> (8 * b)) & 0xffu));
}

void SetU64(Bytes& out, std::size_t offset, std::uint64_t value) {
    for (int b = 0; b < 8; ++b) out[offset + b] = static_cast<std::byte>((value >> (8 * b)) & 0xffu);
}

std::size_t PayloadOffset(std::size_t keyBytes) {
    return (48 + keyBytes + 7) / 8 * 8;
}

Bytes Wrap(const Bytes& key, const Bytes& payload) {
    Bytes file;
    PutU32(file, 0x43535041u);
    PutU32(file, 99u);
    PutU64(file, 0x5496ab76b2017592ull);
    PutU64(file, key.size());
    PutU64(file, payload.size());
    PutU64(file, 0x1111222233334444ull);
    PutU64(file, 0x5555666677778888ull);
    file.insert(file.end(), key.begin(), key.end());
    file.resize(PayloadOffset(key.size()), std::byte{0});
    file.insert(file.end(), payload.begin(), payload.end());
    return file;
}

Bytes MakeKey(std::uint64_t seed, std::size_t bytes) {
    Bytes key;
    PutU32(key, 0x43535041u);
    PutU32(key, 99u);
    PutU64(key, 0x5496ab76b2017592ull);
    Random random(seed);
    while (key.size() < bytes) key.push_back(static_cast<std::byte>(random.Below(256)));
    key.resize(bytes);
    return key;
}

Bytes VariantPayload(const Words& module, std::uint64_t seed) {
    Bytes payload;
    PutU32(payload, 14u);
    PutU64(payload, module.size());
    const auto moduleBytes = AsBytes(module);
    payload.insert(payload.end(), moduleBytes.begin(), moduleBytes.end());
    PutU32(payload, 1u);
    Random random(seed);
    for (int i = 0; i < 300; ++i) payload.push_back(static_cast<std::byte>(random.Below(256)));
    return payload;
}

Bytes PlanPayload(std::uint64_t seed) {
    Bytes payload;
    Random random(seed);
    PutU32(payload, 2u);
    PutU64(payload, 7u);
    for (int i = 0; i < 64; ++i) PutU32(payload, random.Below(1u << 20u));
    const auto fake = AsBytes(MakeModule(seed, 4));
    payload.insert(payload.end(), fake.begin(), fake.end());
    for (int i = 0; i < 64; ++i) PutU32(payload, random.Below(1u << 20u));
    return payload;
}

bool SameRange(const EntrySplit& split, std::size_t offset, std::size_t bytes) {
    return split.moduleOffset == offset && split.moduleBytes == bytes;
}

bool InRange(const EntrySplit& split, std::size_t size) {
    return split.moduleOffset <= size && split.moduleBytes <= size - split.moduleOffset;
}

void TestVariantEntries() {
    for (std::size_t keyBytes = 0; keyBytes < 40; ++keyBytes) {
        const auto module = MakeModule(100 + keyBytes, 50 + keyBytes);
        const auto file = Wrap(MakeKey(keyBytes, keyBytes), VariantPayload(module, keyBytes));
        const auto split = SplitEntry(file);
        const auto offset = PayloadOffset(keyBytes) + 12;
        Require(SameRange(split, offset, module.size() * 4), "variant module located exactly with key of " + std::to_string(keyBytes) + " bytes");
        const auto expected = AsBytes(module);
        Require(split.moduleBytes == expected.size() && std::memcmp(file.data() + split.moduleOffset, expected.data(), expected.size()) == 0, "variant module bytes equal the module with key of " + std::to_string(keyBytes) + " bytes");
    }
}

void TestSpecializedEntries() {
    const auto module = MakeModule(7, 300);
    const auto key = MakeKey(3, 91);
    const auto file = Wrap(key, AsBytes(module));
    Require(SameRange(SplitEntry(file), PayloadOffset(key.size()), module.size() * 4), "specialized module spans the whole payload");
    Words table{3u, 0x00020001u, 17u, 0u, 9u, 1u, 2u, 3u};
    Require(SameRange(SplitEntry(Wrap(key, AsBytes(table))), 0, 0), "specialized buffer substitute table has no module");
}

void TestEntriesWithoutModule() {
    for (std::uint64_t seed = 0; seed < 20; ++seed) {
        const auto file = Wrap(MakeKey(seed, 120 + seed), PlanPayload(seed));
        Require(SameRange(SplitEntry(file), 0, 0), "plan entry has no module, seed " + std::to_string(seed));
    }
    Require(SameRange(SplitEntry(Wrap(MakeKey(1, 64), {})), 0, 0), "empty payload has no module");
    Require(SameRange(SplitEntry({}), 0, 0), "empty file has no module");
}

void TestCorruptHeaders() {
    const auto module = MakeModule(11, 80);
    const auto key = MakeKey(5, 77);
    const auto good = Wrap(key, VariantPayload(module, 2));
    Require(SplitEntry(good).moduleBytes == module.size() * 4, "baseline corrupt-header entry is found");
    auto badMagic = good;
    badMagic[0] = std::byte{0x42};
    Require(SameRange(SplitEntry(badMagic), 0, 0), "wrong entry magic is rejected");
    auto badPadding = good;
    badPadding[48 + key.size()] = std::byte{1};
    Require(SameRange(SplitEntry(badPadding), 0, 0), "nonzero key padding is rejected");
    auto hugeKey = good;
    SetU64(hugeKey, 16, ~0ull);
    Require(SameRange(SplitEntry(hugeKey), 0, 0), "oversized key length is rejected");
    auto hugePayload = good;
    SetU64(hugePayload, 24, ~0ull);
    Require(SameRange(SplitEntry(hugePayload), 0, 0), "oversized payload length is rejected");
    const auto countOffset = PayloadOffset(key.size()) + 4;
    for (const std::uint64_t count : {module.size() + 1, module.size() - 1, std::uint64_t{0}, std::uint64_t{4}, ~0ull, ~0ull / 4}) {
        auto badCount = good;
        SetU64(badCount, countOffset, count);
        Require(SameRange(SplitEntry(badCount), 0, 0), "word count " + std::to_string(count) + " that disagrees with the instruction stream is rejected");
    }
    auto badInstruction = good;
    const auto firstInstruction = PayloadOffset(key.size()) + 12 + 5 * 4 + 2;
    badInstruction[firstInstruction] = std::byte{0};
    badInstruction[firstInstruction + 1] = std::byte{0};
    Require(SameRange(SplitEntry(badInstruction), 0, 0), "zero-length instruction is rejected");
}

void TestTruncation() {
    const auto module = MakeModule(21, 120);
    const auto key = MakeKey(9, 133);
    const auto file = Wrap(key, VariantPayload(module, 4));
    const auto special = Wrap(key, AsBytes(module));
    for (const auto* source : {&file, &special}) {
        for (std::size_t length = 0; length < source->size(); ++length) {
            const Bytes truncated(source->begin(), source->begin() + static_cast<std::ptrdiff_t>(length));
            Require(SameRange(SplitEntry(truncated), 0, 0), "entry truncated to " + std::to_string(length) + " bytes is rejected");
            if (length < PayloadOffset(key.size())) continue;
            auto patched = truncated;
            SetU64(patched, 24, length - PayloadOffset(key.size()));
            const auto split = SplitEntry(patched);
            Require(InRange(split, patched.size()), "header-consistent truncation to " + std::to_string(length) + " bytes stays in range");
            if (split.moduleBytes == 0) continue;
            if (source == &file) {
                Require(SameRange(split, PayloadOffset(key.size()) + 12, module.size() * 4), "header-consistent truncation of trailing fields keeps the exact module");
            } else {
                Require(split.moduleOffset == PayloadOffset(key.size()) && split.moduleBytes % 4 == 0, "header-consistent truncation of a specialized module ends on an instruction");
            }
        }
    }
}

void TestGarbage() {
    Random random(77);
    for (int i = 0; i < 20000; ++i) {
        const auto size = random.Below(i < 10000 ? 128 : 4096);
        Bytes garbage(size);
        for (auto& value : garbage) value = static_cast<std::byte>(random.Below(256));
        if (i % 2 == 0 && size >= 48) {
            garbage[0] = std::byte{0x41};
            garbage[1] = std::byte{0x50};
            garbage[2] = std::byte{0x53};
            garbage[3] = std::byte{0x43};
            const auto keyBytes = random.Below(static_cast<std::uint32_t>(size - 48 + 1));
            SetU64(garbage, 16, keyBytes);
            const auto offset = PayloadOffset(keyBytes);
            if (offset <= size) {
                SetU64(garbage, 24, size - offset);
                for (std::size_t p = 48 + keyBytes; p < offset; ++p) garbage[p] = std::byte{0};
                if (i % 4 == 0 && size - offset >= 16) {
                    SetU64(garbage, offset + 4, random.Below(static_cast<std::uint32_t>((size - offset) / 4)));
                    garbage[offset + 12] = std::byte{0x03};
                    garbage[offset + 13] = std::byte{0x02};
                    garbage[offset + 14] = std::byte{0x23};
                    garbage[offset + 15] = std::byte{0x07};
                }
            }
        }
        const auto split = SplitEntry(garbage);
        Require(InRange(split, garbage.size()), "garbage of " + std::to_string(size) + " bytes stays in range");
        const auto sketch = SketchModule(garbage);
        Require(sketch.instructions <= garbage.size() / 4, "garbage sketch instruction count is bounded");
    }
}

void TestMagicInKey() {
    const auto planted = AsBytes(MakeModule(31, 20));
    Bytes key = MakeKey(13, 16);
    key.insert(key.end(), planted.begin(), planted.end());
    Require(SameRange(SplitEntry(Wrap(key, PlanPayload(3))), 0, 0), "module planted in the key of a plan entry is ignored");
    const auto module = MakeModule(32, 60);
    const auto file = Wrap(key, VariantPayload(module, 5));
    Require(SameRange(SplitEntry(file), PayloadOffset(key.size()) + 12, module.size() * 4), "module planted in the key does not displace the payload module");
}

void TestSketches() {
    const auto base = MakeModule(1000, 20000);
    const auto baseSketch = SketchModule(AsBytes(base));
    Require(baseSketch.instructions == 20000 + 41, "sketch counts every instruction");
    Require(EstimateSimilarity(baseSketch, SketchModule(AsBytes(base))) == 1.0, "identical modules have similarity 1");
    auto edited = base;
    Random random(5);
    for (int i = 0; i < 40; ++i) {
        auto index = 5 + random.Below(static_cast<std::uint32_t>(edited.size() - 5));
        while ((edited[index] >> 16u) != 0u) ++index;
        edited[index] ^= 0x55u;
    }
    const auto editedSimilarity = EstimateSimilarity(baseSketch, SketchModule(AsBytes(edited)));
    Require(editedSimilarity >= 0.85, "a 40-word edit keeps high similarity, got " + std::to_string(editedSimilarity));
    auto inserted = base;
    const Words extra{(3u << 16u) | 62u, 9u, 10u, (4u << 16u) | 65u, 1u, 2u, 3u};
    std::size_t boundary = 5;
    while (boundary < base.size() / 2) boundary += base[boundary] >> 16u;
    inserted.insert(inserted.begin() + static_cast<std::ptrdiff_t>(boundary), extra.begin(), extra.end());
    const auto insertedSimilarity = EstimateSimilarity(baseSketch, SketchModule(AsBytes(inserted)));
    Require(insertedSimilarity >= 0.85, "inserted instructions keep high similarity, got " + std::to_string(insertedSimilarity));
    const auto renumbered = Renumber(edited, 7);
    const auto renumberedSimilarity = EstimateSimilarity(baseSketch, SketchModule(AsBytes(renumbered)));
    Require(renumberedSimilarity >= 0.6, "a renumbered variant keeps similarity, got " + std::to_string(renumberedSimilarity));
    Require(renumberedSimilarity < editedSimilarity, "a renumbered variant is less similar than a variant with the same ids");
    const auto unrelated = EstimateSimilarity(baseSketch, SketchModule(AsBytes(MakeModule(2000, 20000))));
    Require(unrelated <= 0.15, "unrelated modules have low similarity, got " + std::to_string(unrelated));
    const auto small = MakeModule(3000, 3);
    const auto smallSketch = SketchModule(AsBytes(small));
    Require(EstimateSimilarity(smallSketch, SketchModule(AsBytes(small))) == 1.0, "identical small modules have similarity 1");
    const auto empty = SketchModule({});
    Require(empty.instructions == 0 && EstimateSimilarity(empty, empty) == 0.0 && EstimateSimilarity(empty, baseSketch) == 0.0, "empty input sketches to nothing");
    const Bytes text{std::byte{'h'}, std::byte{'e'}, std::byte{'l'}, std::byte{'l'}, std::byte{'o'}, std::byte{'!'}, std::byte{'!'}, std::byte{'!'}};
    Require(SketchModule(text).instructions == 0, "non-SPIR-V input sketches to nothing");
    const Words headerOnly{0x07230203u, 0x00010500u, 0u, 1u, 0u};
    Require(SketchModule(AsBytes(headerOnly)).instructions == 0, "a header-only module has no instructions");
    std::uint64_t digest = 0xcbf29ce484222325ull;
    for (const auto value : SketchModule(AsBytes(MakeModule(42, 500))).minimums) digest = (digest ^ value) * 0x100000001b3ull;
    Require(digest == 0x7eb6279570219b5cull, "sketch digest is stable across platforms, got " + std::to_string(digest));
}

void TestSketchSpeed() {
    const auto module = AsBytes(MakeModule(4242, 4000000));
    const auto start = std::chrono::steady_clock::now();
    std::uint64_t sink = 0;
    constexpr int rounds = 4;
    for (int i = 0; i < rounds; ++i) sink += SketchModule(module).minimums[i];
    const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const auto megabytes = static_cast<double>(module.size()) * rounds / 1e6;
    std::printf("sketch throughput: %.0f MB/s (%llu)\n", megabytes / seconds, static_cast<unsigned long long>(sink & 1u));
    Require(megabytes / seconds > 300.0, "sketch throughput is at least 300 MB/s");
}

void TestSelectorChoices() {
    const auto base = MakeModule(500, 5000);
    auto variant = base;
    for (std::size_t i = 100; i < variant.size(); i += 997) {
        if ((variant[i] >> 16u) == 0u) variant[i] ^= 1u;
    }
    const auto unrelated = MakeModule(501, 5000);
    const auto baseBytes = base.size() * 4;
    const auto baseSketch = SketchModule(AsBytes(base));
    const auto variantSketch = SketchModule(AsBytes(variant));
    const auto unrelatedSketch = SketchModule(AsBytes(unrelated));
    BaseSelector selector;
    Require(!selector.Choose(baseSketch, baseBytes), "an empty selector chooses nothing");
    selector.AddKeyframe(1, unrelatedSketch, unrelated.size() * 4);
    selector.AddKeyframe(2, variantSketch, variant.size() * 4);
    Require(selector.KeyframeCount() == 2, "two keyframes are counted");
    const auto chosen = selector.Choose(baseSketch, baseBytes);
    Require(chosen && *chosen == 2, "the near variant is chosen over an unrelated module");
    Require(!selector.Choose(baseSketch, baseBytes * 5), "a keyframe below half the size is not chosen");
    Require(!selector.Choose(baseSketch, baseBytes / 3), "a keyframe above twice the size is not chosen");
    Require(selector.Choose(baseSketch, baseBytes * 2) == std::optional<std::uint32_t>(2), "a keyframe at exactly half the size is chosen");
    Require(selector.Choose(baseSketch, baseBytes / 2 + 1) == std::optional<std::uint32_t>(2), "a keyframe just under twice the size is chosen");
    const auto similarity = EstimateSimilarity(baseSketch, variantSketch);
    BaseSelector strict(similarity + 0.01);
    strict.AddKeyframe(2, variantSketch, variant.size() * 4);
    Require(!strict.Choose(baseSketch, baseBytes), "a keyframe below the similarity threshold is not chosen");
    BaseSelector exact(similarity);
    exact.AddKeyframe(2, variantSketch, variant.size() * 4);
    Require(exact.Choose(baseSketch, baseBytes) == std::optional<std::uint32_t>(2), "a keyframe at the similarity threshold is chosen");
    BaseSelector numbering;
    const auto renumbered = Renumber(variant, 3);
    numbering.AddKeyframe(1, SketchModule(AsBytes(renumbered)), renumbered.size() * 4);
    Require(numbering.Choose(baseSketch, baseBytes) == std::optional<std::uint32_t>(1), "a renumbered variant is chosen over nothing");
    numbering.AddKeyframe(5, variantSketch, variant.size() * 4);
    numbering.AddKeyframe(6, unrelatedSketch, unrelated.size() * 4);
    Require(numbering.Choose(baseSketch, baseBytes) == std::optional<std::uint32_t>(5), "a variant with the same ids is preferred over a renumbered one");
    BaseSelector ties;
    ties.AddKeyframe(9, variantSketch, baseBytes);
    ties.AddKeyframe(4, variantSketch, baseBytes);
    ties.AddKeyframe(7, variantSketch, baseBytes);
    Require(ties.Choose(baseSketch, baseBytes) == std::optional<std::uint32_t>(4), "ties go to the lowest id");
    Require(ties.Choose(baseSketch, baseBytes) == ties.Choose(baseSketch, baseBytes), "choices repeat");
    BaseSelector unrelatedOnly;
    unrelatedOnly.AddKeyframe(1, unrelatedSketch, unrelated.size() * 4);
    Require(!unrelatedOnly.Choose(baseSketch, baseBytes), "an unrelated keyframe is not chosen");
    unrelatedOnly.AddKeyframe(3, ModuleSketch{}, baseBytes);
    Require(unrelatedOnly.KeyframeCount() == 2 && !unrelatedOnly.Choose(ModuleSketch{}, baseBytes), "empty sketches are counted but never chosen");
}

void TestSelectorScale() {
    constexpr std::uint32_t families = 12500;
    constexpr std::uint32_t perFamily = 8;
    BaseSelector selector;
    std::vector<ModuleSketch> queries;
    std::vector<std::uint64_t> queryBytes;
    Random sizes(99);
    const auto preambleWords = static_cast<std::uint32_t>(Preamble().size());
    for (std::uint32_t family = 0; family < families; ++family) {
        const auto instructions = 100 + sizes.Below(400);
        const auto base = MakeModule(0x10000000ull + family, instructions);
        for (std::uint32_t member = 0; member <= perFamily; ++member) {
            auto words = base;
            Random edits(family * 31ull + member);
            for (int e = 0; e < 3; ++e) {
                auto index = preambleWords + edits.Below(static_cast<std::uint32_t>(words.size() - preambleWords));
                while ((words[index] >> 16u) != 0u) ++index;
                words[index] += 1u + member;
            }
            const auto sketch = SketchModule(AsBytes(words));
            if (member == perFamily) {
                queries.push_back(sketch);
                queryBytes.push_back(words.size() * 4);
            } else {
                selector.AddKeyframe(family * perFamily + member, sketch, words.size() * 4);
            }
        }
    }
    Require(selector.KeyframeCount() == families * perFamily, "every synthetic keyframe is counted");
    const auto start = std::chrono::steady_clock::now();
    std::uint32_t correct = 0;
    std::uint32_t found = 0;
    for (std::size_t q = 0; q < queries.size(); ++q) {
        const auto chosen = selector.Choose(queries[q], queryBytes[q]);
        if (!chosen) continue;
        ++found;
        if (*chosen / perFamily == q) ++correct;
    }
    const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const auto microseconds = seconds * 1e6 / static_cast<double>(queries.size());
    std::printf("choose over %u keyframes: %.1f us average, %u/%zu found, %u correct\n", families * perFamily, microseconds, found, queries.size(), correct);
    Require(microseconds < 1000.0, "average Choose stays under 1 ms");
    Require(correct * 100 >= static_cast<std::uint32_t>(queries.size()) * 95, "at least 95% of queries pick their own family");
}

}

int main() {
    TestVariantEntries();
    TestSpecializedEntries();
    TestEntriesWithoutModule();
    TestCorruptHeaders();
    TestTruncation();
    TestGarbage();
    TestMagicInKey();
    TestSketches();
    TestSketchSpeed();
    TestSelectorChoices();
    TestSelectorScale();
    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("all analysis tests passed\n");
    return 0;
}
