#include "SpirvBackend/SpirvModule.hpp"

#include <algorithm>
#include <spirv/unified1/spirv.hpp>
#include <stdexcept>

namespace ShaderRecompiler {
namespace {

constexpr std::size_t InitialSpirvSectionReserve = 4096;
constexpr std::size_t InitialSpirvFunctionSectionReserve = 32768;
constexpr std::size_t MaxExpectedFunctionWords = std::size_t{1} << 24u;

void AppendInstructionWords(std::vector<std::uint32_t>& section, std::span<const std::uint32_t> words) {
    if (words.empty()) {
        return;
    }
    if (words.size() > 0xffffu) {
        throw std::runtime_error("SpirvModule instruction length exceeds maximum SPIR-V word count");
    }
    const auto opcode = words[0];
    const auto wordCount = static_cast<std::uint32_t>(words.size());
    section.push_back((wordCount << spv::WordCountShift) | opcode);
    section.insert(section.end(), words.begin() + 1, words.end());
}

}

SpirvModule::SpirvModule(std::uint32_t version) : version(version) {
    debug.reserve(InitialSpirvSectionReserve);
    annotations.reserve(InitialSpirvSectionReserve);
    declarations.reserve(InitialSpirvSectionReserve);
    functionInstructions.Expect(InitialSpirvFunctionSectionReserve);
}

std::uint32_t SpirvModule::AllocateId() {
    return nextId++;
}

void SpirvModule::EmitCapability(std::uint32_t capability) {
    if (requiredCapabilities.insert(capability).second) {
        appendInstruction(capabilities, spv::OpCapability, capability);
    }
}

void SpirvModule::EmitExtension(const std::string& extensionName) {
    if (requiredExtensions.insert(extensionName).second) {
        std::vector<std::uint32_t> operands;
        appendString(operands, extensionName);
        appendInstruction(extensions, spv::OpExtension, operands);
    }
}

void SpirvModule::EmitEntryPoint(std::uint32_t executionModel, std::uint32_t entryPointId, const std::string& entryPointName, const std::vector<std::uint32_t>& interfaceIds) {
    std::vector<std::uint32_t> operands;
    appendOperands(operands, executionModel, entryPointId);
    appendString(operands, entryPointName);
    operands.insert(operands.end(), interfaceIds.begin(), interfaceIds.end());
    if (version >= 0x00010400u) {
        const auto scanForVariables = [&](const std::vector<std::uint32_t>& section) {
            for (std::size_t offset = 0; offset < section.size();) {
                const auto count = section[offset] >> spv::WordCountShift;
                if ((section[offset] & spv::OpCodeMask) == spv::OpVariable) {
                    const auto id = section[offset + 2u];
                    if (std::find(interfaceIds.begin(), interfaceIds.end(), id) == interfaceIds.end()) {
                        operands.push_back(id);
                    }
                }
                offset += count;
            }
        };
        scanForVariables(declarations);
        scanForVariables(globalVariables);
    }
    appendInstruction(entryPoints, spv::OpEntryPoint, operands);
}

void SpirvModule::EmitTypeDeclaration(std::vector<std::uint32_t> words) {
    AppendInstructionWords(typeDeclarations, words);
}

void SpirvModule::EmitGlobalVariable(std::vector<std::uint32_t> words) {
    AppendInstructionWords(globalVariables, words);
}

void SpirvModule::EmitFunctionInstruction(std::vector<std::uint32_t> words) {
    AddFunction(std::span<const std::uint32_t>(words));
}

std::size_t SpirvModule::FinalizedWords() const {
    if (unpatchedPhiIncomings != 0) {
        throw std::runtime_error("SpirvModule::Finalize called with unpatched OpPhi incoming pairs");
    }
    if (inHelperFunction) throw std::runtime_error("SpirvModule::Finalize called inside a helper function");
    return 5u + capabilities.size() + extensions.size() + extInstImports.size() + memoryModel.size() + entryPoints.size() + executionModes.size() + debug.size() + annotations.size() + typeDeclarations.size() + declarations.size() + globalVariables.size() + functionInstructions.Size() + helperFunctionInstructions.Size();
}

std::vector<std::uint32_t> SpirvModule::Finalize() const {
    std::vector<std::uint32_t> module;
    module.reserve(FinalizedWords());
    module.push_back(spv::MagicNumber);
    module.push_back(version);
    module.push_back(0u);
    module.push_back(nextId);
    module.push_back(0u);
    module.insert(module.end(), capabilities.begin(), capabilities.end());
    module.insert(module.end(), extensions.begin(), extensions.end());
    module.insert(module.end(), extInstImports.begin(), extInstImports.end());
    module.insert(module.end(), memoryModel.begin(), memoryModel.end());
    module.insert(module.end(), entryPoints.begin(), entryPoints.end());
    module.insert(module.end(), executionModes.begin(), executionModes.end());
    module.insert(module.end(), debug.begin(), debug.end());
    module.insert(module.end(), annotations.begin(), annotations.end());
    module.insert(module.end(), typeDeclarations.begin(), typeDeclarations.end());
    module.insert(module.end(), declarations.begin(), declarations.end());
    module.insert(module.end(), globalVariables.begin(), globalVariables.end());
    const auto functionsStart = module.size();
    functionInstructions.AppendTo(module);
    helperFunctionInstructions.AppendTo(module);
    if (inlineFunctions) {
        std::vector<std::uint32_t> entryIds;
        for (std::size_t offset = 0; offset < entryPoints.size(); offset += entryPoints[offset] >> spv::WordCountShift) entryIds.push_back(entryPoints[offset + 2u]);
        for (std::size_t offset = functionsStart; offset < module.size(); offset += module[offset] >> spv::WordCountShift) {
            if ((module[offset] & spv::OpCodeMask) != spv::OpFunction || std::ranges::find(entryIds, module[offset + 2u]) != entryIds.end()) continue;
            module[offset + 3u] = (module[offset + 3u] & ~static_cast<std::uint32_t>(spv::FunctionControlDontInlineMask)) | static_cast<std::uint32_t>(spv::FunctionControlInlineMask);
        }
    }
    return module;
}

void SpirvModule::BeginHelperFunction() {
    if (inHelperFunction) throw std::runtime_error("SpirvModule helper functions cannot nest");
    std::swap(functionInstructions, helperFunctionInstructions);
    std::swap(ballots, helperBallots);
    inHelperFunction = true;
}

void SpirvModule::EndHelperFunction() {
    if (!inHelperFunction) throw std::runtime_error("SpirvModule::EndHelperFunction without a helper function");
    std::swap(functionInstructions, helperFunctionInstructions);
    std::swap(ballots, helperBallots);
    inHelperFunction = false;
}

void SpirvModule::InlineFunctions() {
    inlineFunctions = true;
}

void SpirvModule::ExpectFunctionWords(std::size_t words) {
    functionInstructions.Expect(std::max(InitialSpirvFunctionSectionReserve, std::min(words, MaxExpectedFunctionWords)));
}

void SpirvModule::RequireVersion(std::uint32_t version) {
    this->version = std::max(this->version, version);
}

std::uint32_t SpirvModule::Import(const std::string& name) {
    if (const auto it = importIds.find(name); it != importIds.end()) {
        return it->second;
    }
    const auto id = AllocateId();
    importIds.emplace(name, id);
    std::vector<std::uint32_t> operands = {id};
    appendString(operands, name);
    appendInstruction(extInstImports, spv::OpExtInstImport, operands);
    return id;
}

std::uint32_t SpirvModule::declareType(std::uint32_t opcode, std::span<const std::uint32_t> key) {
    const auto id = AllocateId();
    appendInstruction(declarations, opcode, id, key.subspan(2));
    return id;
}

std::uint32_t SpirvModule::declareDecoratedType(std::uint32_t opcode, std::vector<std::uint32_t> key, std::initializer_list<SpirvTypeAnnotation> annotationList) {
    const auto operandCount = key[1];
    key.push_back(static_cast<std::uint32_t>(annotationList.size()));
    for (const auto& annotation : annotationList) {
        appendOperand(key, annotation.opcode);
        key.push_back(static_cast<std::uint32_t>(annotation.operands.size()));
        key.insert(key.end(), annotation.operands.begin(), annotation.operands.end());
    }
    if (const auto it = decoratedTypeIds.find(key); it != decoratedTypeIds.end()) {
        return it->second;
    }
    const auto id = AllocateId();
    appendInstruction(declarations, opcode, id, std::span<const std::uint32_t>(key).subspan(2, operandCount));
    decoratedTypeIds.emplace(std::move(key), id);
    for (const auto& annotation : annotationList) {
        appendInstruction(annotations, annotation.opcode, id, annotation.operands);
    }
    return id;
}

std::uint32_t SpirvModule::SpecializationConstant(std::uint32_t type, std::uint32_t constantId, std::uint32_t defaultValue) {
    if (const auto found = specializationIds.find(constantId); found != specializationIds.end()) return found->second;
    const auto id = AllocateId();
    appendInstruction(declarations, spv::OpSpecConstant, type, id, defaultValue);
    AddAnnotation(spv::OpDecorate, id, spv::DecorationSpecId, constantId);
    specializationIds.emplace(constantId, id);
    return id;
}

std::uint32_t SpirvModule::declareConstant(std::uint32_t opcode, std::span<const std::uint32_t> key) {
    const auto id = AllocateId();
    appendInstruction(declarations, opcode, key[1], id, key.subspan(2));
    return id;
}

std::uint32_t SpirvModule::DefineGlobalVariable(std::uint32_t pointerType, std::uint32_t storageClass) {
    const auto id = AllocateId();
    DefineGlobalVariable(id, pointerType, storageClass);
    return id;
}

void SpirvModule::DefineGlobalVariable(std::uint32_t id, std::uint32_t pointerType, std::uint32_t storageClass) {
    appendInstruction(declarations, spv::OpVariable, pointerType, id, storageClass);
}

std::uint32_t SpirvModule::DefineInitializedGlobalVariable(std::uint32_t pointerType, std::uint32_t storageClass, std::uint32_t initializer) {
    const auto id = AllocateId();
    appendInstruction(declarations, spv::OpVariable, pointerType, id, storageClass, initializer);
    return id;
}

void SpirvModule::AddMemoryModel(std::uint32_t addressingModel, std::uint32_t memoryModel) {
    appendInstruction(this->memoryModel, spv::OpMemoryModel, addressingModel, memoryModel);
}

void SpirvModule::AddName(std::uint32_t target, const std::string& name) {
    std::vector<std::uint32_t> operands = {target};
    appendString(operands, name);
    appendInstruction(debug, spv::OpName, operands);
}

void SpirvModule::AddFunction(std::span<const std::uint32_t> words) {
    if (words.empty()) {
        return;
    }
    if (words.size() > 0xffffu) {
        throw std::runtime_error("SpirvModule instruction length exceeds maximum SPIR-V word count");
    }
    std::uint32_t* target = functionInstructions.Extend(words.size());
    target[0] = (static_cast<std::uint32_t>(words.size()) << spv::WordCountShift) | words[0];
    std::copy(words.begin() + 1, words.end(), target + 1);
}

void SpirvModule::AddSubgroupBallot(std::uint32_t type, std::uint32_t result, std::uint32_t scope, std::uint32_t predicate) {
    if (ballots.scanned > functionInstructions.Size()) throw std::runtime_error("SpirvModule function instructions shrank under a subgroup ballot");
    functionInstructions.ForEachFrom(ballots.scanned, [&](std::span<const std::uint32_t> words) {
        for (std::size_t offset = 0; offset < words.size();) {
            const auto wordCount = words[offset] >> spv::WordCountShift;
            if (wordCount == 0u || wordCount > words.size() - offset) throw std::runtime_error("SpirvModule malformed function instruction before a subgroup ballot");
            switch (words[offset] & spv::OpCodeMask) {
            case spv::OpLabel:
            case spv::OpFunction:
            case spv::OpFunctionEnd:
            case spv::OpFunctionCall:
            case spv::OpDemoteToHelperInvocation:
                ballots.results.clear();
                break;
            default:
                break;
            }
            offset += wordCount;
        }
    });
    const auto [found, inserted] = ballots.results.try_emplace({type, scope, predicate}, result);
    if (inserted) {
        AddFunction(spv::OpGroupNonUniformBallot, type, result, scope, predicate);
    } else {
        AddFunction(spv::OpCopyObject, type, result, found->second);
    }
    ballots.scanned = functionInstructions.Size();
}

void SpirvModule::appendString(std::vector<std::uint32_t>& words, const std::string& text) {
    const auto length = text.size();
    const auto wordCount = (length + 1u + 3u) / 4u;
    for (std::size_t i = 0; i < wordCount; i++) {
        std::uint32_t word = 0;
        for (std::size_t byte = 0; byte < 4; byte++) {
            const auto index = i * 4u + byte;
            if (index < length) {
                word |= static_cast<std::uint32_t>(static_cast<unsigned char>(text[index])) << (byte * 8u);
            }
        }
        words.push_back(word);
    }
}

SpirvDeferredPhi SpirvModule::AddDeferredPhi(std::uint32_t type, std::uint32_t result, std::size_t incomingCount) {
    const std::size_t wordCount = 3u + incomingCount * 2u;
    if (wordCount > 0xffffu) {
        throw std::runtime_error("SpirvModule instruction length exceeds maximum SPIR-V word count");
    }
    const SpirvDeferredPhi phi {functionInstructions.Size()};
    std::uint32_t* words = functionInstructions.Extend(wordCount);
    words[0] = (static_cast<std::uint32_t>(wordCount) << spv::WordCountShift) | spv::OpPhi;
    words[1] = type;
    words[2] = result;
    std::fill(words + 3, words + wordCount, 0u);
    unpatchedPhiIncomings += incomingCount;
    const auto pending = std::lower_bound(pendingDeferredPhis.begin(), pendingDeferredPhis.end(), phi.wordOffset, [](const PendingPhi& entry, std::size_t offset) { return entry.wordOffset < offset; });
    if (pending != pendingDeferredPhis.end() && pending->wordOffset == phi.wordOffset) *pending = {phi.wordOffset, incomingCount, incomingCount};
    else pendingDeferredPhis.insert(pending, {phi.wordOffset, incomingCount, incomingCount});
    return phi;
}

void SpirvModule::PatchDeferredPhi(SpirvDeferredPhi phi, std::size_t incoming, std::uint32_t value, std::uint32_t parent) {
    const auto it = std::lower_bound(pendingDeferredPhis.begin(), pendingDeferredPhis.end(), phi.wordOffset, [](const PendingPhi& entry, std::size_t offset) { return entry.wordOffset < offset; });
    if (it == pendingDeferredPhis.end() || it->wordOffset != phi.wordOffset || (it->remaining == 0u && it->incomings != 0u)) {
        throw std::runtime_error("SpirvModule::PatchDeferredPhi target offset is not a pending deferred phi");
    }
    if (incoming >= it->incomings || value == 0u || parent == 0u) {
        throw std::runtime_error("SpirvModule::PatchDeferredPhi received an invalid incoming index or a zero id");
    }
    const auto valueWord = phi.wordOffset + 3u + incoming * 2u;
    std::uint32_t& valueSlot = functionInstructions.At(valueWord);
    std::uint32_t& parentSlot = functionInstructions.At(valueWord + 1u);
    if (valueSlot != 0u || parentSlot != 0u) {
        throw std::runtime_error("SpirvModule::PatchDeferredPhi target incoming pair is already patched");
    }
    valueSlot = value;
    parentSlot = parent;
    unpatchedPhiIncomings--;
    --it->remaining;
}

}
