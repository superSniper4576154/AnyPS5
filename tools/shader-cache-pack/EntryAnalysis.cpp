#include "EntryAnalysis.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <vector>

namespace ShaderCachePack {
namespace {

constexpr std::uint32_t EntryMagic = 0x43535041u;
constexpr std::size_t EntryHeaderBytes = 48;
constexpr std::size_t EntryPayloadAlignment = 8;
constexpr std::size_t EntryKeyBytesField = 16;
constexpr std::size_t EntryPayloadBytesField = 24;
constexpr std::size_t ArtifactSpirvCountField = 4;
constexpr std::size_t ArtifactSpirvWords = 12;

constexpr std::uint32_t SpirvMagic = 0x07230203u;
constexpr std::size_t SpirvHeaderWords = 5;
constexpr std::uint32_t SpirvOpCapability = 17u;

constexpr std::size_t ExactShingle = 4;
constexpr std::size_t ShapeShingle = 6;
constexpr std::size_t ShapeRing = 8;
constexpr std::size_t ExactBinBits = 4;
constexpr std::size_t ShapeBins = SketchSize - (std::size_t{1} << ExactBinBits);
constexpr std::uint32_t ShapeLiteralLimit = 16u;
constexpr std::uint32_t ShapeIdMarker = 0xffffffffu;
constexpr std::uint64_t EmptyMinimum = std::numeric_limits<std::uint64_t>::max();

std::uint32_t ByteSwap32(std::uint32_t value) {
    return ((value & 0xffu) << 24u) | ((value & 0xff00u) << 8u) | ((value >> 8u) & 0xff00u) | (value >> 24u);
}

std::uint64_t ByteSwap64(std::uint64_t value) {
    return (static_cast<std::uint64_t>(ByteSwap32(static_cast<std::uint32_t>(value))) << 32u) | ByteSwap32(static_cast<std::uint32_t>(value >> 32u));
}

std::uint32_t LoadU32(const std::byte* data) {
    std::uint32_t value;
    std::memcpy(&value, data, sizeof(value));
    if constexpr (std::endian::native == std::endian::big) value = ByteSwap32(value);
    return value;
}

std::uint64_t LoadU64(const std::byte* data) {
    std::uint64_t value;
    std::memcpy(&value, data, sizeof(value));
    if constexpr (std::endian::native == std::endian::big) value = ByteSwap64(value);
    return value;
}

std::uint64_t Mix64(std::uint64_t value) {
    value ^= value >> 30u;
    value *= 0xbf58476d1ce4e5b9ull;
    value ^= value >> 27u;
    value *= 0x94d049bb133111ebull;
    value ^= value >> 31u;
    return value;
}

bool IsSpirvModule(std::span<const std::byte> bytes) {
    if (bytes.size() % sizeof(std::uint32_t) != 0) return false;
    const auto words = bytes.size() / sizeof(std::uint32_t);
    if (words <= SpirvHeaderWords) return false;
    const auto* data = bytes.data();
    if (LoadU32(data) != SpirvMagic) return false;
    const auto version = LoadU32(data + 4);
    if ((version & 0xff0000ffu) != 0u || ((version >> 16u) & 0xffu) != 1u) return false;
    if (LoadU32(data + 12) == 0u || LoadU32(data + 16) != 0u) return false;
    if ((LoadU32(data + SpirvHeaderWords * 4) & 0xffffu) != SpirvOpCapability) return false;
    std::size_t position = SpirvHeaderWords;
    while (position < words) {
        const auto count = LoadU32(data + position * 4) >> 16u;
        if (count == 0u || count > words - position) return false;
        position += count;
    }
    return true;
}

struct ParsedEntry {
    std::size_t payloadOffset = 0;
    std::span<const std::byte> payload;
};

bool ParseEntry(std::span<const std::byte> file, ParsedEntry& parsed) {
    if (file.size() < EntryHeaderBytes) return false;
    if (LoadU32(file.data()) != EntryMagic) return false;
    const auto keyBytes = LoadU64(file.data() + EntryKeyBytesField);
    const auto payloadBytes = LoadU64(file.data() + EntryPayloadBytesField);
    if (keyBytes > file.size() - EntryHeaderBytes) return false;
    const auto keyEnd = EntryHeaderBytes + static_cast<std::size_t>(keyBytes);
    const auto payloadOffset = (keyEnd + EntryPayloadAlignment - 1) / EntryPayloadAlignment * EntryPayloadAlignment;
    if (payloadOffset > file.size() || payloadBytes != file.size() - payloadOffset) return false;
    for (std::size_t i = keyEnd; i < payloadOffset; ++i) {
        if (file[i] != std::byte{0}) return false;
    }
    parsed.payloadOffset = payloadOffset;
    parsed.payload = file.subspan(payloadOffset);
    return true;
}

constexpr std::array<std::uint64_t, 16> ExactWordKeys{
    0x9e3779b97f4a7c15ull, 0xc2b2ae3d27d4eb4full, 0x165667b19e3779f9ull, 0x27d4eb2f165667c5ull,
    0x9fb21c651e98df25ull, 0xd6e8feb86659fd93ull, 0xff51afd7ed558ccdull, 0xc4ceb9fe1a85ec53ull,
    0x87c37b91114253d5ull, 0x4cf5ad432745937full, 0xbf58476d1ce4e5b9ull, 0x94d049bb133111ebull,
    0xa0761d6478bd642full, 0xe7037ed1a0b428dbull, 0x8ebc6af09c88c6e3ull, 0x589965cc75374cc3ull};
constexpr std::array<std::uint64_t, 16> ShapeWordKeys{
    0x1d8e4e27c47d124full, 0xd3a2646c3a3a1b7bull, 0xb492b66fbe98f273ull, 0x9ae16a3b2f90404full,
    0xcbf29ce484222325ull, 0x5bd1e9955bd1e995ull, 0x6c62272e07bb0143ull, 0xe6546b64cc9e2d51ull,
    0x85ebca6b1b873593ull, 0xc2b2ae35d6e8feb9ull, 0x27bb2ee687b0b0fdull, 0x165667919e3779f9ull,
    0xd6e8feb86659fd95ull, 0xa0761d6478bd6431ull, 0x8ebc6af09c88c6e5ull, 0x589965cc75374cc5ull};
constexpr std::uint64_t WordKeyStride = 0x9e3779b97f4a7c16ull;
constexpr std::uint64_t ShingleBase = 0x2545f4914f6cdd1dull;

std::uint64_t FinishInstruction(std::uint64_t hash) {
    hash ^= hash >> 32u;
    hash *= 0xd6e8feb86659fd93ull;
    return hash ^ (hash >> 29u);
}

constexpr std::uint64_t Power(std::uint64_t base, std::size_t exponent) {
    std::uint64_t result = 1;
    for (std::size_t i = 0; i < exponent; ++i) result *= base;
    return result;
}

template<std::size_t First, std::size_t Count>
void Densify(std::array<std::uint64_t, SketchSize>& minimums) {
    std::array<std::uint64_t, Count> part{};
    std::copy_n(minimums.begin() + First, Count, part.begin());
    for (std::size_t bin = 0; bin < Count; ++bin) {
        if (part[bin] != EmptyMinimum) continue;
        for (std::size_t step = 1; step < Count; ++step) {
            const auto source = part[(bin + step) % Count];
            if (source == EmptyMinimum) continue;
            minimums[First + bin] = Mix64(source + step * 0x9e3779b97f4a7c15ull);
            break;
        }
    }
}

}

EntrySplit SplitEntry(std::span<const std::byte> file) {
    ParsedEntry parsed;
    if (!ParseEntry(file, parsed)) return {};
    const auto payload = parsed.payload;
    if (payload.size() >= sizeof(std::uint32_t) && LoadU32(payload.data()) == SpirvMagic && IsSpirvModule(payload)) {
        return {parsed.payloadOffset, payload.size()};
    }
    if (payload.size() < ArtifactSpirvWords) return {};
    const auto count = LoadU64(payload.data() + ArtifactSpirvCountField);
    const auto available = (payload.size() - ArtifactSpirvWords) / sizeof(std::uint32_t);
    if (count > available) return {};
    const auto moduleBytes = static_cast<std::size_t>(count) * sizeof(std::uint32_t);
    if (!IsSpirvModule(payload.subspan(ArtifactSpirvWords, moduleBytes))) return {};
    return {parsed.payloadOffset + ArtifactSpirvWords, moduleBytes};
}

ModuleSketch SketchModule(std::span<const std::byte> module) {
    ModuleSketch sketch;
    sketch.minimums.fill(EmptyMinimum);
    const auto words = module.size() / sizeof(std::uint32_t);
    if (words <= SpirvHeaderWords || LoadU32(module.data()) != SpirvMagic) return sketch;
    const auto* data = module.data();
    const auto idBound = LoadU32(data + 12);
    constexpr std::uint64_t exactDrop = Power(ShingleBase, ExactShingle);
    constexpr std::uint64_t shapeDrop = Power(ShingleBase, ShapeShingle);
    std::array<std::uint64_t, ExactShingle> exactRing{};
    std::array<std::uint64_t, ShapeRing> shapeRing{};
    std::uint64_t exactSum = 0;
    std::uint64_t shapeSum = 0;
    std::uint32_t instructions = 0;
    std::size_t position = SpirvHeaderWords;
    while (position < words) {
        const auto* instruction = data + position * 4;
        const auto count = LoadU32(instruction) >> 16u;
        if (count == 0u || count > words - position) break;
        std::uint64_t exact = count * 0x9e3779b97f4a7c15ull;
        std::uint64_t shape = count * 0xc2b2ae3d27d4eb4full;
        for (std::size_t i = 0; i < count; ++i) {
            const auto word = LoadU32(instruction + i * 4);
            const auto abstracted = i != 0 && word >= ShapeLiteralLimit && word < idBound ? ShapeIdMarker : word;
            const auto stride = (i >> 4u) * WordKeyStride;
            exact += word * (ExactWordKeys[i & 15u] + stride);
            shape += abstracted * (ShapeWordKeys[i & 15u] + stride);
        }
        exact = FinishInstruction(exact);
        shape = FinishInstruction(shape);
        auto& exactOld = exactRing[instructions % ExactShingle];
        exactSum = exactSum * ShingleBase + exact - exactOld * exactDrop;
        exactOld = exact;
        shapeSum = shapeSum * ShingleBase + shape - shapeRing[(instructions + ShapeRing - ShapeShingle) % ShapeRing] * shapeDrop;
        shapeRing[instructions % ShapeRing] = shape;
        const auto exactShingle = Mix64(exactSum ^ 0x13198a2e03707344ull);
        const auto shapeShingle = Mix64(shapeSum ^ 0xa4093822299f31d0ull);
        auto& exactSlot = sketch.minimums[ShapeBins + static_cast<std::size_t>(exactShingle >> (64u - ExactBinBits))];
        exactSlot = std::min(exactSlot, exactShingle);
        auto& shapeSlot = sketch.minimums[static_cast<std::size_t>(((shapeShingle >> 32u) * ShapeBins) >> 32u)];
        shapeSlot = std::min(shapeSlot, shapeShingle);
        position += count;
        ++instructions;
    }
    sketch.instructions = instructions;
    if (instructions == 0) return sketch;
    Densify<0, ShapeBins>(sketch.minimums);
    Densify<ShapeBins, SketchSize - ShapeBins>(sketch.minimums);
    return sketch;
}

namespace {

std::size_t EqualMinimums(const ModuleSketch& left, const ModuleSketch& right) {
    std::size_t equal = 0;
    for (std::size_t i = 0; i < SketchSize; ++i) equal += left.minimums[i] == right.minimums[i] ? 1u : 0u;
    return equal;
}

}

double EstimateSimilarity(const ModuleSketch& left, const ModuleSketch& right) {
    if (left.instructions == 0 || right.instructions == 0) return 0.0;
    return static_cast<double>(EqualMinimums(left, right)) / static_cast<double>(SketchSize);
}

namespace {

constexpr std::size_t BandRows = 4;
constexpr std::size_t Bands = SketchSize / BandRows;
constexpr std::uint32_t NoEntry = 0xffffffffu;
static_assert(ShapeBins % BandRows == 0 && SketchSize % BandRows == 0);

std::uint64_t BandKey(const ModuleSketch& sketch, std::size_t band) {
    std::uint64_t key = 0x3c6ef372fe94f82bull + band * 0x9e3779b97f4a7c15ull;
    for (std::size_t row = 0; row < BandRows; ++row) key = Mix64(key ^ sketch.minimums[band * BandRows + row]);
    return key;
}

using Fingerprint = std::array<std::uint32_t, SketchSize>;

Fingerprint MakeFingerprint(const ModuleSketch& sketch) {
    Fingerprint fingerprint{};
    for (std::size_t i = 0; i < SketchSize; ++i) fingerprint[i] = static_cast<std::uint32_t>(sketch.minimums[i]);
    return fingerprint;
}

std::size_t EqualFingerprints(const Fingerprint& left, const Fingerprint& right) {
    std::size_t equal = 0;
    for (std::size_t i = 0; i < SketchSize; ++i) equal += left[i] == right[i] ? 1u : 0u;
    return equal;
}

bool WithinSizeWindow(std::uint64_t candidate, std::uint64_t target) {
    if (candidate < target - target / 2) return false;
    return candidate <= target || candidate - target <= target;
}

}

struct BaseSelector::State {
    double minimumSimilarity = 0.5;
    std::size_t minimumEqual = 0;
    std::size_t keyframes = 0;
    std::vector<std::uint32_t> ids;
    std::vector<std::uint64_t> bytes;
    std::vector<Fingerprint> fingerprints;
    std::vector<std::uint32_t> next;
    std::vector<std::uint64_t> slotKeys;
    std::vector<std::uint32_t> slotHeads;
    std::size_t usedSlots = 0;
    mutable std::vector<std::uint32_t> visited;
    mutable std::uint32_t generation = 0;

    std::size_t Probe(std::uint64_t key) const {
        const auto mask = slotKeys.size() - 1;
        auto slot = static_cast<std::size_t>(key) & mask;
        while (slotHeads[slot] != NoEntry && slotKeys[slot] != key) slot = (slot + 1) & mask;
        return slot;
    }

    void Grow() {
        const auto capacity = slotKeys.empty() ? std::size_t{1024} : slotKeys.size() * 2;
        std::vector<std::uint64_t> oldKeys(capacity, 0);
        std::vector<std::uint32_t> oldHeads(capacity, NoEntry);
        oldKeys.swap(slotKeys);
        oldHeads.swap(slotHeads);
        for (std::size_t i = 0; i < oldKeys.size(); ++i) {
            if (oldHeads[i] == NoEntry) continue;
            const auto slot = Probe(oldKeys[i]);
            slotKeys[slot] = oldKeys[i];
            slotHeads[slot] = oldHeads[i];
        }
    }
};

BaseSelector::BaseSelector(double minimumSimilarity) : state(std::make_unique<State>()) {
    state->minimumSimilarity = minimumSimilarity;
    std::size_t equal = 0;
    while (equal < SketchSize && static_cast<double>(equal) / static_cast<double>(SketchSize) < minimumSimilarity) ++equal;
    if (static_cast<double>(equal) / static_cast<double>(SketchSize) < minimumSimilarity) equal = SketchSize + 1;
    state->minimumEqual = std::max<std::size_t>(equal, 1);
}

BaseSelector::~BaseSelector() = default;

void BaseSelector::AddKeyframe(std::uint32_t id, const ModuleSketch& sketch, std::uint64_t moduleBytes) {
    auto& self = *state;
    ++self.keyframes;
    if (sketch.instructions == 0) return;
    const auto index = static_cast<std::uint32_t>(self.ids.size());
    self.ids.push_back(id);
    self.bytes.push_back(moduleBytes);
    self.fingerprints.push_back(MakeFingerprint(sketch));
    self.visited.push_back(0);
    self.next.resize(self.next.size() + Bands, NoEntry);
    for (std::size_t band = 0; band < Bands; ++band) {
        if ((self.usedSlots + 1) * 2 > self.slotKeys.size()) self.Grow();
        const auto key = BandKey(sketch, band);
        const auto slot = self.Probe(key);
        if (self.slotHeads[slot] == NoEntry) {
            self.slotKeys[slot] = key;
            ++self.usedSlots;
        } else {
            self.next[static_cast<std::size_t>(index) * Bands + band] = self.slotHeads[slot];
        }
        self.slotHeads[slot] = index;
    }
}

std::optional<std::uint32_t> BaseSelector::Choose(const ModuleSketch& sketch, std::uint64_t moduleBytes) const {
    const auto& self = *state;
    if (sketch.instructions == 0 || self.slotKeys.empty() || self.minimumEqual > SketchSize) return std::nullopt;
    if (++self.generation == 0) {
        std::fill(self.visited.begin(), self.visited.end(), 0u);
        self.generation = 1;
    }
    const auto query = MakeFingerprint(sketch);
    std::optional<std::uint32_t> best;
    std::size_t bestEqual = 0;
    for (std::size_t band = 0; band < Bands; ++band) {
        const auto slot = self.Probe(BandKey(sketch, band));
        for (auto index = self.slotHeads[slot]; index != NoEntry; index = self.next[static_cast<std::size_t>(index) * Bands + band]) {
            if (self.visited[index] == self.generation) continue;
            self.visited[index] = self.generation;
            if (!WithinSizeWindow(self.bytes[index], moduleBytes)) continue;
            const auto equal = EqualFingerprints(query, self.fingerprints[index]);
            if (equal < self.minimumEqual) continue;
            const auto id = self.ids[index];
            if (!best || equal > bestEqual || (equal == bestEqual && id < *best)) {
                best = id;
                bestEqual = equal;
            }
        }
    }
    return best;
}

std::size_t BaseSelector::KeyframeCount() const {
    return state->keyframes;
}

}
