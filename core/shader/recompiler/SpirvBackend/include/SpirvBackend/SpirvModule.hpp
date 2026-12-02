#ifndef CORE_SHADER_RECOMPILIER_SPIRVBACKEND_INCLUDE_SPIRVBACKEND_SPIRVMODULE_HPP
#define CORE_SHADER_RECOMPILIER_SPIRVBACKEND_INCLUDE_SPIRVBACKEND_SPIRVMODULE_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <span>
#include <spirv/unified1/spirv.hpp>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace ShaderRecompiler {

struct SpirvTypeAnnotation {
    std::uint32_t opcode = 0;
    std::vector<std::uint32_t> operands;
};

struct SpirvDeferredPhi {
    std::size_t wordOffset = 0;
};

class SpirvWordChunks {
public:
    [[nodiscard]] std::size_t Size() const {
        return size;
    }

    void Expect(std::size_t words) {
        expected = words;
    }

    [[nodiscard]] std::uint32_t* Extend(std::size_t count) {
        if (chunks.empty() || chunks.back().capacity - chunks.back().used < count) {
            const std::size_t capacity = std::max({count, expected, std::min(size, MaxGrowth), MinChunk});
            chunks.push_back({std::make_unique_for_overwrite<std::uint32_t[]>(capacity), size, 0u, capacity});
            expected = 0u;
        }
        Chunk& chunk = chunks.back();
        std::uint32_t* words = chunk.words.get() + chunk.used;
        chunk.used += count;
        size += count;
        return words;
    }

    [[nodiscard]] std::uint32_t& At(std::size_t offset) {
        const auto after = std::upper_bound(chunks.begin(), chunks.end(), offset, [](std::size_t wanted, const Chunk& chunk) { return wanted < chunk.start; });
        if (after == chunks.begin() || offset - std::prev(after)->start >= std::prev(after)->used) throw std::out_of_range("SpirvWordChunks::At offset is outside the stored words");
        return std::prev(after)->words[offset - std::prev(after)->start];
    }

    template<typename TVisit>
    void ForEachFrom(std::size_t offset, TVisit&& visit) const {
        for (const Chunk& chunk : chunks) {
            if (offset >= chunk.start + chunk.used) continue;
            const std::size_t first = offset > chunk.start ? offset - chunk.start : 0u;
            visit(std::span<const std::uint32_t>(chunk.words.get() + first, chunk.used - first));
        }
    }

    void AppendTo(std::vector<std::uint32_t>& target) const {
        for (const Chunk& chunk : chunks) target.insert(target.end(), chunk.words.get(), chunk.words.get() + chunk.used);
    }

private:
    static constexpr std::size_t MinChunk = 4096;
    static constexpr std::size_t MaxGrowth = std::size_t{1} << 20u;

    struct Chunk {
        std::unique_ptr<std::uint32_t[]> words;
        std::size_t start = 0;
        std::size_t used = 0;
        std::size_t capacity = 0;
    };

    std::vector<Chunk> chunks;
    std::size_t size = 0;
    std::size_t expected = 0;
};

class SpirvModule {
private:
    template<typename TOperand>
    static constexpr bool wordSized = (std::is_integral_v<TOperand> || std::is_enum_v<TOperand>) && sizeof(TOperand) <= sizeof(std::uint32_t);

    template<typename TOperand>
    static std::uint32_t narrowWord(TOperand operand) {
        return static_cast<std::uint32_t>(operand);
    }

public:
    explicit SpirvModule(std::uint32_t version = 0x00010300u);
    [[nodiscard]] std::uint32_t AllocateId();
    [[nodiscard]] std::uint32_t SpecializationConstant(std::uint32_t type, std::uint32_t constantId, std::uint32_t defaultValue);
    void EmitCapability(std::uint32_t capability);
    void EmitExtension(const std::string& extensionName);
    void EmitEntryPoint(std::uint32_t executionModel, std::uint32_t entryPointId, const std::string& entryPointName, const std::vector<std::uint32_t>& interfaceIds);
    void EmitTypeDeclaration(std::vector<std::uint32_t> words);
    void EmitGlobalVariable(std::vector<std::uint32_t> words);
    void EmitFunctionInstruction(std::vector<std::uint32_t> words);
    [[nodiscard]] std::vector<std::uint32_t> Finalize() const;
    [[nodiscard]] std::size_t FinalizedWords() const;

    void RequireVersion(std::uint32_t version);
    void ExpectFunctionWords(std::size_t words);
    [[nodiscard]] std::uint32_t Import(const std::string& name);
    [[nodiscard]] std::uint32_t DefineGlobalVariable(std::uint32_t pointerType, std::uint32_t storageClass);
    void DefineGlobalVariable(std::uint32_t id, std::uint32_t pointerType, std::uint32_t storageClass);
    [[nodiscard]] std::uint32_t DefineInitializedGlobalVariable(std::uint32_t pointerType, std::uint32_t storageClass, std::uint32_t initializer);
    void AddMemoryModel(std::uint32_t addressingModel, std::uint32_t memoryModel);
    void AddName(std::uint32_t target, const std::string& name);
    void AddFunction(std::span<const std::uint32_t> words);
    void AddSubgroupBallot(std::uint32_t type, std::uint32_t result, std::uint32_t scope, std::uint32_t predicate);
    void BeginHelperFunction();
    void EndHelperFunction();
    [[nodiscard]] bool InHelperFunction() const { return inHelperFunction; }
    void InlineFunctions();
    [[nodiscard]] SpirvDeferredPhi AddDeferredPhi(std::uint32_t type, std::uint32_t result, std::size_t incomingCount);
    void PatchDeferredPhi(SpirvDeferredPhi phi, std::size_t incoming, std::uint32_t value, std::uint32_t parent);

    template<typename... TOperands>
    std::uint32_t Type(std::uint32_t opcode, const TOperands&... operands) {
        const auto operandCount = static_cast<std::uint32_t>((0u + ... + operandWordCount(operands)));
        auto& key = declarationKey;
        key.clear();
        appendOperands(key, opcode, operandCount, operands...);
        return interned(key.data(), static_cast<std::uint32_t>(key.size()), [this, opcode, &key]() { return declareType(opcode, key); });
    }

    std::uint32_t Type(std::uint32_t opcode) {
        const std::uint32_t key[2] = {opcode, 0u};
        return interned(key, 2u, [this, opcode, &key]() { return declareType(opcode, key); });
    }

    template<typename TWord>
    requires wordSized<TWord>
    std::uint32_t Type(std::uint32_t opcode, TWord width) {
        const auto narrowed = narrowWord(width);
        const std::uint32_t key[3] = {opcode, 1u, narrowed};
        return interned(key, 3u, [this, opcode, &key]() { return declareType(opcode, key); });
    }

    template<typename TWord, typename TSign>
    requires (wordSized<TWord> && wordSized<TSign>)
    std::uint32_t Type(std::uint32_t opcode, TWord width, TSign signness) {
        const auto narrowedWidth = narrowWord(width);
        const auto narrowedSignness = narrowWord(signness);
        const std::uint32_t key[4] = {opcode, 2u, narrowedWidth, narrowedSignness};
        return interned(key, 4u, [this, opcode, &key]() { return declareType(opcode, key); });
    }

    template<typename... TOperands>
    std::uint32_t DecoratedType(std::uint32_t opcode, std::initializer_list<SpirvTypeAnnotation> annotations, const TOperands&... operands) {
        if (annotations.size() == 0u) return Type(opcode, operands...);
        return declareDecoratedType(opcode, makeTypeKey(opcode, operands...), annotations);
    }

    template<typename... TOperands>
    std::uint32_t Constant(std::uint32_t opcode, std::uint32_t type, const TOperands&... operands) {
        auto& key = declarationKey;
        key.clear();
        appendOperands(key, opcode, type, operands...);
        return interned(key.data(), static_cast<std::uint32_t>(key.size()), [this, opcode, &key]() { return declareConstant(opcode, key); });
    }

    std::uint32_t Constant(std::uint32_t opcode, std::uint32_t type) {
        const std::uint32_t key[2] = {opcode, type};
        return interned(key, 2u, [this, opcode, &key]() { return declareConstant(opcode, key); });
    }

    template<typename TValue>
    requires wordSized<TValue>
    std::uint32_t Constant(std::uint32_t opcode, std::uint32_t type, TValue value) {
        const auto narrowed = narrowWord(value);
        const std::uint32_t key[3] = {opcode, type, narrowed};
        return interned(key, 3u, [this, opcode, &key]() { return declareConstant(opcode, key); });
    }

    template<typename... TOperands>
    void AddExecutionMode(std::uint32_t entryPoint, std::uint32_t mode, const TOperands&... operands) {
        appendInstruction(executionModes, spv::OpExecutionMode, entryPoint, mode, operands...);
    }

    template<typename... TOperands>
    void AddAnnotation(std::uint32_t opcode, const TOperands&... operands) {
        appendInstruction(annotations, opcode, operands...);
    }

    template<typename... TOperands>
    void AddFunction(std::uint32_t opcode, const TOperands&... operands) {
        const std::size_t wordCount = (std::size_t{1} + ... + operandWordCount(operands));
        if (wordCount > 0xffffu) {
            throw std::runtime_error("SpirvModule instruction length exceeds maximum SPIR-V word count");
        }
        std::uint32_t* words = functionInstructions.Extend(wordCount);
        *words++ = opcode | (static_cast<std::uint32_t>(wordCount) << spv::WordCountShift);
        (writeOperand(words, operands), ...);
    }

private:
    static constexpr std::size_t InitialDeclarationCacheSize = 512;

    struct DeclarationSlot {
        std::uint32_t offset = 0;
        std::uint32_t length = 0;
        std::uint32_t id = 0;
    };

    static std::size_t declarationCacheHash(const std::uint32_t* words, std::uint32_t length) {
        std::uint64_t hash = 14695981039346656037ull;
        for (std::uint32_t index = 0; index < length; index++) {
            hash ^= words[index];
            hash *= 1099511628211ull;
        }
        return static_cast<std::size_t>(hash ^ (hash >> 29u));
    }

    void growDeclarationCache() {
        std::vector<DeclarationSlot> previous(declarationCache.size() * 2u);
        previous.swap(declarationCache);
        const auto mask = declarationCache.size() - 1u;
        for (const DeclarationSlot& slot : previous) {
            if (slot.id == 0) continue;
            auto index = declarationCacheHash(declarationKeys.data() + slot.offset, slot.length) & mask;
            while (declarationCache[index].id != 0) index = (index + 1u) & mask;
            declarationCache[index] = slot;
        }
    }

    template<typename TDeclare>
    std::uint32_t interned(const std::uint32_t* words, std::uint32_t length, TDeclare&& declare) {
        if ((declarationCacheCount + 1u) * 2u > declarationCache.size()) growDeclarationCache();
        const auto mask = declarationCache.size() - 1u;
        auto index = declarationCacheHash(words, length) & mask;
        for (;; index = (index + 1u) & mask) {
            const auto& slot = declarationCache[index];
            if (slot.id == 0) break;
            if (slot.length == length && std::equal(words, words + length, declarationKeys.begin() + slot.offset)) {
                return slot.id;
            }
        }
        const auto id = declare();
        auto& slot = declarationCache[index];
        slot.offset = static_cast<std::uint32_t>(declarationKeys.size());
        declarationKeys.insert(declarationKeys.end(), words, words + length);
        slot.length = length;
        slot.id = id;
        ++declarationCacheCount;
        return id;
    }

    std::map<std::uint32_t, std::uint32_t> specializationIds;
    static void appendOperand(std::vector<std::uint32_t>& words, std::uint32_t value) {
        words.push_back(value);
    }

    static void appendOperand(std::vector<std::uint32_t>& words, std::int32_t value) {
        words.push_back(static_cast<std::uint32_t>(value));
    }

    template<typename TEnum>
    requires std::is_enum_v<TEnum>
    static void appendOperand(std::vector<std::uint32_t>& words, TEnum value) {
        static_assert(sizeof(TEnum) == sizeof(std::uint32_t));
        words.push_back(static_cast<std::uint32_t>(value));
    }

    static void appendOperand(std::vector<std::uint32_t>& words, std::span<const std::uint32_t> values) {
        words.insert(words.end(), values.begin(), values.end());
    }

    template<typename... TOperands>
    static void appendOperands(std::vector<std::uint32_t>& words, const TOperands&... operands) {
        (appendOperand(words, operands), ...);
    }

    static void writeOperand(std::uint32_t*& words, std::uint32_t value) {
        *words++ = value;
    }

    static void writeOperand(std::uint32_t*& words, std::int32_t value) {
        *words++ = static_cast<std::uint32_t>(value);
    }

    template<typename TEnum>
    requires std::is_enum_v<TEnum>
    static void writeOperand(std::uint32_t*& words, TEnum value) {
        static_assert(sizeof(TEnum) == sizeof(std::uint32_t));
        *words++ = static_cast<std::uint32_t>(value);
    }

    static void writeOperand(std::uint32_t*& words, std::span<const std::uint32_t> values) {
        words = std::copy(values.begin(), values.end(), words);
    }

    template<typename T>
    static std::size_t operandWordCount(const T& operand) {
        if constexpr (std::is_integral_v<T> || std::is_enum_v<T>) {
            return 1;
        } else {
            return std::size(operand);
        }
    }

    template<typename... TOperands>
    static std::vector<std::uint32_t> makeTypeKey(std::uint32_t opcode, const TOperands&... operands) {
        const auto operandCount = static_cast<std::uint32_t>((0u + ... + operandWordCount(operands)));
        std::vector<std::uint32_t> key;
        key.reserve(2u + operandCount);
        appendOperands(key, opcode, operandCount, operands...);
        return key;
    }

    template<typename... TOperands>
    static void appendInstruction(std::vector<std::uint32_t>& section, std::uint32_t opcode, const TOperands&... operands) {
        const auto offset = section.size();
        appendOperands(section, opcode, operands...);
        const auto wordCount = static_cast<std::uint32_t>(section.size() - offset);
        if (wordCount > 0xffffu) {
            throw std::runtime_error("SpirvModule instruction length exceeds maximum SPIR-V word count");
        }
        section[offset] |= wordCount << spv::WordCountShift;
    }

    std::uint32_t declareType(std::uint32_t opcode, std::span<const std::uint32_t> key);
    std::uint32_t declareDecoratedType(std::uint32_t opcode, std::vector<std::uint32_t> key, std::initializer_list<SpirvTypeAnnotation> annotationList);
    std::uint32_t declareConstant(std::uint32_t opcode, std::span<const std::uint32_t> key);
    static void appendString(std::vector<std::uint32_t>& words, const std::string& text);

    std::uint32_t nextId = 1;
    std::uint32_t version = 0x00010300u;
    std::vector<std::uint32_t> extInstImports;
    std::vector<std::uint32_t> memoryModel;
    std::vector<std::uint32_t> executionModes;
    std::vector<std::uint32_t> debug;
    std::vector<std::uint32_t> annotations;
    std::vector<std::uint32_t> declarations;
    std::set<std::uint32_t> requiredCapabilities;
    std::set<std::string> requiredExtensions;
    std::map<std::string, std::uint32_t> importIds;
    std::map<std::vector<std::uint32_t>, std::uint32_t> decoratedTypeIds;
    std::vector<DeclarationSlot> declarationCache = std::vector<DeclarationSlot>(InitialDeclarationCacheSize);
    std::size_t declarationCacheCount = 0;
    std::vector<std::uint32_t> declarationKeys;
    std::vector<std::uint32_t> declarationKey;
    std::size_t unpatchedPhiIncomings = 0;
    struct PendingPhi {
        std::size_t wordOffset = 0;
        std::size_t incomings = 0;
        std::size_t remaining = 0;
    };
    std::vector<PendingPhi> pendingDeferredPhis;
    std::vector<std::uint32_t> capabilities;
    std::vector<std::uint32_t> extensions;
    std::vector<std::uint32_t> entryPoints;
    std::vector<std::uint32_t> typeDeclarations;
    std::vector<std::uint32_t> globalVariables;
    SpirvWordChunks functionInstructions;
    SpirvWordChunks helperFunctionInstructions;
    struct BlockBallots {
        std::map<std::array<std::uint32_t, 3>, std::uint32_t> results;
        std::size_t scanned = 0;
    };
    BlockBallots ballots;
    BlockBallots helperBallots;
    bool inHelperFunction = false;
    bool inlineFunctions = false;
};

}

#endif
