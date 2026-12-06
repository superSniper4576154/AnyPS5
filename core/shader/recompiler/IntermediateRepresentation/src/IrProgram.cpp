#include "IntermediateRepresentation/IrProgram.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <iomanip>
#include <limits>
#include <map>
#include <memory_resource>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace ShaderRecompiler {

namespace {

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

template<typename TNode>
class IdIndex {
public:
    bool emplace(const TNode* node, std::size_t index) {
        const auto id = static_cast<std::size_t>(node->Id());
        if (id >= nodes.size()) {
            nodes.resize(id + 1u, nullptr);
            indices.resize(id + 1u, 0u);
        }
        if (nodes[id] == nullptr) {
            nodes[id] = node;
            indices[id] = index;
            return true;
        }
        if (nodes[id] == node) {
            return false;
        }
        return others.emplace(node, index).second;
    }

    [[nodiscard]] bool contains(const TNode* node) const {
        return owns(node) || others.contains(node);
    }

    [[nodiscard]] std::size_t at(const TNode* node) const {
        return owns(node) ? indices[node->Id()] : others.at(node);
    }

private:
    [[nodiscard]] bool owns(const TNode* node) const {
        const auto id = static_cast<std::size_t>(node->Id());
        return id < nodes.size() && nodes[id] == node;
    }

    std::vector<const TNode*> nodes;
    std::vector<std::size_t> indices;
    std::unordered_map<const TNode*, std::size_t> others;
};

bool isRegisterStatePseudo(IrOpcode opcode) {
    switch (opcode) {
        case IrOpcode::GetThreadBitScalarRegister:
        case IrOpcode::SetThreadBitScalarRegister:
        case IrOpcode::GetScalarMaskTag:
        case IrOpcode::SetScalarMaskTag:
        case IrOpcode::GetScalarRegister:
        case IrOpcode::SetScalarRegister:
        case IrOpcode::GetVectorRegister:
        case IrOpcode::SetVectorRegister:
        case IrOpcode::GetGotoVariable:
        case IrOpcode::SetGotoVariable:
        case IrOpcode::GetScc:
        case IrOpcode::SetScc:
        case IrOpcode::GetExec:
        case IrOpcode::SetExec:
        case IrOpcode::GetExecLo:
        case IrOpcode::SetExecLo:
        case IrOpcode::GetExecHi:
        case IrOpcode::SetExecHi:
        case IrOpcode::GetVcc:
        case IrOpcode::SetVcc:
        case IrOpcode::GetVccLo:
        case IrOpcode::SetVccLo:
        case IrOpcode::GetVccHi:
        case IrOpcode::SetVccHi:
        case IrOpcode::GetM0:
        case IrOpcode::SetM0:
            return true;
        default:
            return false;
    }
}

bool isRuntimeRead(IrOpcode opcode) {
    return opcode == IrOpcode::ReadConstBuffer || AddressOpcodeInfoOf(opcode).access == AddressAccess::Read;
}

bool sameValue(const IrValue* left, const IrValue* right) {
    if (left == right) {
        return true;
    }
    if (left == nullptr || right == nullptr) {
        return false;
    }
    if (left->HasImmediate() && right->HasImmediate()) {
        return left->Type() == right->Type() && left->ImmediateU64() == right->ImmediateU64();
    }
    return false;
}

class VisitedPairs {
public:
    struct Pair {
        const IrValue* left;
        const IrValue* right;

        bool operator==(const Pair&) const = default;
    };

    [[nodiscard]] bool Contains(const Pair& entry) const {
        const std::size_t inlined = std::min(count, Inline);
        if (std::find(items.begin(), items.begin() + inlined, entry) != items.begin() + inlined) return true;
        return std::find(spill.begin(), spill.end(), entry) != spill.end();
    }

    void Add(const Pair& entry) {
        if (count < Inline) {
            items[count++] = entry;
            return;
        }
        spill.push_back(entry);
        ++count;
    }

private:
    static constexpr std::size_t Inline = 16;

    std::array<Pair, Inline> items;
    std::vector<Pair> spill;
    std::size_t count = 0;
};

bool equivalentValueImpl(const IrResourcePlan& program, const IrValue* left, const IrValue* right, VisitedPairs& visited) {
    if (left != nullptr) {
        left = left->Resolve();
    }
    if (right != nullptr) {
        right = right->Resolve();
    }
    if (sameValue(left, right)) {
        return true;
    }
    if (left == nullptr || right == nullptr) {
        return false;
    }
    if (left->HasImmediate() || right->HasImmediate() || left->Type() != right->Type()) {
        return false;
    }
    if (left->Type() == IrType::ScalarReg || left->Type() == IrType::VectorReg) {
        return left->Register() == right->Register();
    }
    if (left->Opcode() != right->Opcode() || left->ArgumentCount() != right->ArgumentCount()) {
        return false;
    }
    const VisitedPairs::Pair entry{left, right};
    if (visited.Contains(entry)) {
        return true;
    }
    visited.Add(entry);
    if (isRuntimeRead(left->Opcode())) {
        const auto leftIndex = left->Flags<MemoryFlags>().index;
        const auto rightIndex = right->Flags<MemoryFlags>().index;
        if (leftIndex >= program.memoryInfo.size() || rightIndex >= program.memoryInfo.size() || !(program.memoryInfo[leftIndex] == program.memoryInfo[rightIndex])) {
            return false;
        }
    } else if (left->Flags<std::uint64_t>() != right->Flags<std::uint64_t>()) {
        return false;
    }
    for (std::size_t index = 0; index < left->ArgumentCount(); index++) {
        if (left->Opcode() == IrOpcode::Phi && left->PhiBlock(index) != right->PhiBlock(index)) {
            return false;
        }
        if (!equivalentValueImpl(program, left->Argument(index), right->Argument(index), visited)) {
            return false;
        }
    }
    return true;
}

std::string formatHex32(std::uint32_t value) {
    std::ostringstream stream;
    stream << "0x" << std::hex << std::setw(8) << std::setfill('0') << value;
    return stream.str();
}

std::string formatHex16(std::uint16_t value) {
    std::ostringstream stream;
    stream << "0x" << std::hex << std::setw(4) << std::setfill('0') << value;
    return stream.str();
}

std::string formatHex64(std::uint64_t value) {
    std::ostringstream stream;
    stream << "0x" << std::hex << std::setw(16) << std::setfill('0') << value;
    return stream.str();
}

bool carriesMemoryInfo(IrOpcode opcode) {
    return opcode == IrOpcode::ReadConstBuffer || AddressOpcodeInfoOf(opcode).access != AddressAccess::None || BufferComponentCount(opcode) != 0u || SharedComponentCount(opcode) != 0u || ImageOpcodeInfoOf(opcode).access != ImageAccess::None;
}

std::string memoryToString(const IrProgram& program, const IrValue& inst) {
    const auto flags = inst.Flags<MemoryFlags>();
    const auto& memoryInfo = program.Resources().memoryInfo;
    if (flags.index >= memoryInfo.size()) {
        return " [pc=" + formatHex32(flags.pc) + " mem=?]";
    }
    std::ostringstream stream;
    stream << " [pc=" << formatHex32(flags.pc) << " off=0x" << std::hex << memoryInfo[flags.index].offset << "]";
    return stream.str();
}

std::string valueToString(const std::map<const IrValue*, std::size_t>& ids, const IrValue* value) {
    if (value == nullptr) {
        return "<null>";
    }
    const auto found = ids.find(value);
    if (found != ids.end()) {
        return "%" + std::to_string(found->second);
    }
    switch (value->Type()) {
        case IrType::ScalarReg:
            return "s" + std::to_string(value->Register().index);
        case IrType::VectorReg:
            return "v" + std::to_string(value->Register().index);
        case IrType::Bool:
            return value->ImmediateBool() ? "true" : "false";
        case IrType::U8:
            return std::to_string(value->ImmediateU8()) + "u8";
        case IrType::U16:
            return std::to_string(value->ImmediateU16()) + "u16";
        case IrType::U32:
            return formatHex32(value->ImmediateU32());
        case IrType::U64:
            return formatHex64(value->ImmediateU64());
        case IrType::F16:
            return "f16(" + formatHex16(value->ImmediateF16Bits()) + ")";
        case IrType::F32:
            return std::to_string(value->ImmediateF32()) + "f";
        default:
            return "<" + TypeToString(value->Type()) + ">";
    }
}

}

std::size_t IrProgram::ReclaimUnusedValues() {
    std::vector<IrValue*> owned(nextValueId, nullptr);
    for (IrValue* value : values) owned[value->Id()] = value;
    std::vector<bool> live(nextValueId, false);
    std::unordered_set<IrValue*> liveElsewhere;
    std::vector<IrValue*> pending;
    const auto keep = [&](IrValue* value) {
        if (value == nullptr) return;
        if (const auto id = value->Id(); id < owned.size() && owned[id] == value) {
            if (live[id]) return;
            live[id] = true;
        } else if (!liveElsewhere.insert(value).second) {
            return;
        }
        pending.push_back(value);
    };
    const auto isLive = [&](const IrValue& value) { return live[value.Id()]; };
    const auto keepBlocks = [&](const auto& storage) {
        for (const auto& block : storage) {
            for (IrValue* instruction : block->Instructions()) keep(instruction);
            for (IrValue* value : block->ssaScalarValues) keep(value);
            for (IrValue* value : block->ssaVectorValues) keep(value);
            for (IrValue* value : block->ssaThreadBitScalarValues) keep(value);
            for (IrValue* value : block->ssaScalarMaskTags) keep(value);
        }
    };
    keepBlocks(blocks);
    keepBlocks(resourcePlan.blockStorage);
    for (auto& value : resourcePlan.valueStorage) keep(&value);
    for (const auto& source : resourcePlan.descriptorSources) for (IrValue* word : source.dwords) keep(word);
    for (const auto& read : resourcePlan.srtReads) keep(read.value);
    for (const auto& block : resourcePlan.controlFlow) keep(block.condition);
    for (IrValue* value : resourcePlan.uniformFill.values) keep(value);
    for (const auto& block : metadata.blockInfo) { keep(block.condition); keep(block.indirectTarget); }
    for (IrValue* value : metadata.dynamicReads) keep(value);
    while (!pending.empty()) {
        IrValue* value = pending.back();
        pending.pop_back();
        for (std::size_t index = 0; index < value->ArgumentCount(); ++index) keep(value->Argument(index));
    }
    for (IrValue* value : values) {
        if (isLive(*value)) continue;
        for (std::size_t index = 0; index < value->ArgumentCount(); ++index) value->ReplaceArgument(index, nullptr);
    }
    for (const IrValue* value : values) {
        if (!isLive(*value) && value->HasUses()) throw std::runtime_error("an unused IR value has an external user");
    }
    return values.EraseIf([&](const IrValue& value) { return !isLive(value); });
}

void IrProgram::ReleaseUseArena() {
    if (useArena.Empty()) return;
    values.NoteHeapValues();
    for (const auto& value : values) value->MoveUsesToHeap();
    useArena = IrUseArena{};
}

std::vector<std::unique_ptr<IrBlock>>& IrProgram::Blocks() {
    return blocks;
}

const std::vector<std::unique_ptr<IrBlock>>& IrProgram::Blocks() const {
    return blocks;
}

IrBlock& IrProgram::EntryBlock() const {
    if (entryBlock == nullptr) {
        throw std::runtime_error("IrProgram::EntryBlock has not been set");
    }
    return *entryBlock;
}

ShaderInfo& IrProgram::Info() {
    return resourcePlan.info;
}

const ShaderInfo& IrProgram::Info() const {
    return resourcePlan.info;
}

std::uint32_t IrProgram::WaveSize() const {
    return waveSize;
}

void IrProgram::SetWaveSize(std::uint32_t waveSize) {
    this->waveSize = waveSize;
}

IrBlock& IrProgram::CreateBlock() {
    if (instructionNodes == nullptr) instructionNodes = std::make_shared<IrNodeResource>();
    auto block = std::make_unique<IrBlock>(nextBlockId, instructionNodes);
    nextBlockId++;
    IrBlock& created = *block;
    blocks.push_back(std::move(block));
    return created;
}

IrValue& IrProgram::CreateValue(IrOpcode opcode, IrType type) {
    IrValue& created = values.Create(opcode, type, nextValueId, useArena.Resource());
    nextValueId++;
    return created;
}

IrResourcePlan& IrProgram::Resources() {
    return resourcePlan;
}

const IrResourcePlan& IrProgram::Resources() const {
    return resourcePlan;
}

IrProgramMetadata& IrProgram::Metadata() {
    return metadata;
}

const IrProgramMetadata& IrProgram::Metadata() const {
    return metadata;
}

namespace {

CompiledShaderInfo compiledInfo(const IrResourcePlan& resourcePlan, std::uint32_t waveSize, ShaderInfo info, IrBindingLayout bindings) {
    CompiledShaderInfo result;
    result.stage = resourcePlan.stage;
    result.shaderHash = resourcePlan.shaderHash;
    result.waveSize = waveSize;
    result.userDataBase = resourcePlan.userDataBase;
    result.userDataCount = resourcePlan.userDataCount;
    result.scratchDwords = info.scratchDwords;
    result.info = std::move(info);
    result.bindings = std::move(bindings);
    for (const auto& output : result.info.outputs) {
        if (output.kind == StageOutputKind::Parameter && output.index < 32u) {
            result.paramExportMask |= 1u << output.index;
        }
    }
    return result;
}

}

CompiledShaderInfo IrProgram::CompiledInfo() const& {
    return compiledInfo(resourcePlan, waveSize, resourcePlan.info, metadata.bindings);
}

CompiledShaderInfo IrProgram::TakeCompiledInfo() && {
    return compiledInfo(resourcePlan, waveSize, std::move(resourcePlan.info), std::move(metadata.bindings));
}

IrValue& IrProgram::CreateValue(IrOpcode opcode, IrType type, std::uint64_t flags) {
    IrValue& created = CreateValue(opcode, type);
    created.SetFlags(flags);
    return created;
}

void IrProgram::SetEntryBlock(IrBlock& block) {
    const auto found = std::find_if(blocks.begin(), blocks.end(), [&block](const std::unique_ptr<IrBlock>& candidate) {
        return candidate.get() == &block;
    });
    if (found == blocks.end()) {
        throw std::runtime_error("IrProgram::SetEntryBlock block does not belong to this program");
    }
    entryBlock = &block;
}

std::vector<IrBlock*>& IrProgram::BlockOrder() {
    return blockOrder;
}

const std::vector<IrBlock*>& IrProgram::BlockOrder() const {
    return blockOrder;
}

std::string ProgramToString(const IrProgram& program) {
    std::map<const IrValue*, std::size_t> ids;
    std::size_t nextId = 1;
    for (const auto* block : program.BlockOrder()) {
        for (const auto* inst : block->Instructions()) {
            ids.emplace(inst, nextId++);
        }
    }
    std::string text;
    const auto& blockOrder = program.BlockOrder();
    const auto& blockInfo = program.Metadata().blockInfo;
    for (std::size_t blockIndex = 0; blockIndex < blockOrder.size(); blockIndex++) {
        text += "Block $" + std::to_string(blockIndex) + " pc=" + formatHex32(blockInfo[blockIndex].startPc) + ".." + formatHex32(blockInfo[blockIndex].endPc) + "\n";
        for (const auto* inst : blockOrder[blockIndex]->Instructions()) {
            if (inst->Type() != IrType::Void) {
                text += "  %" + std::to_string(ids.at(inst)) + " = " + std::string(IrOpcodeName(inst->Opcode()));
            } else {
                text += "          " + std::string(IrOpcodeName(inst->Opcode()));
            }
            for (std::size_t index = 0; index < inst->ArgumentCount(); index++) {
                text += index == 0 ? " " : ", ";
                if (inst->Opcode() == IrOpcode::Phi) {
                    const auto predecessor = std::find(blockOrder.begin(), blockOrder.end(), inst->PhiBlock(index));
                    text += "[" + valueToString(ids, inst->Argument(index)) + ", $" + std::to_string(std::distance(blockOrder.begin(), predecessor)) + "]";
                } else {
                    text += valueToString(ids, inst->Argument(index));
                }
            }
            text += " (" + TypeToString(inst->Type()) + "; uses=" + std::to_string(inst->UseCount()) + ")";
            if (carriesMemoryInfo(inst->Opcode())) {
                text += memoryToString(program, *inst);
            }
            text += "\n";
        }
    }
    return text;
}

namespace {

struct OpcodeChecks {
    std::array<IrType, 6> arguments{};
    std::uint8_t argumentCount = 0;
    bool plain = false;
};

using OpcodeCheckTable = std::array<OpcodeChecks, static_cast<std::size_t>(IrOpcode::Count)>;

const OpcodeCheckTable& opcodeChecks() {
    static const OpcodeCheckTable table = [] {
        OpcodeCheckTable built{};
        for (std::size_t index = 0; index < built.size(); ++index) {
            const auto opcode = static_cast<IrOpcode>(index);
            OpcodeChecks& entry = built[index];
            const std::size_t count = IrOpcodeOperandCount(opcode);
            if (count > entry.arguments.size()) {
                continue;
            }
            entry.argumentCount = static_cast<std::uint8_t>(count);
            for (std::size_t argument = 0; argument < count; ++argument) {
                entry.arguments[argument] = IrOpcodeArgumentType(opcode, argument);
            }
            const bool composite = opcode == IrOpcode::CompositeExtractU64 || opcode == IrOpcode::CompositeExtractU32x2 || opcode == IrOpcode::CompositeExtractU32x3 || opcode == IrOpcode::CompositeExtractU32x4;
            entry.plain = opcode != IrOpcode::Phi && opcode != IrOpcode::Identity && opcode != IrOpcode::ReadConstBuffer && opcode != IrOpcode::SetAttribute && !composite && !isRegisterStatePseudo(opcode) && !carriesMemoryInfo(opcode) && AddressOpcodeInfoOf(opcode).access == AddressAccess::None && BufferComponentCount(opcode) == 0u && SharedComponentCount(opcode) == 0u && ImageOpcodeInfoOf(opcode).access == ImageAccess::None;
        }
        return built;
    }();
    return table;
}

class InstructionSlots {
public:
    static constexpr std::uint32_t Missing = 0xffffffffu;

    InstructionSlots(std::vector<const IrValue*>& flat, std::size_t ids) : flat(flat), positions(ids, 0u) {}

    bool emplace(const IrValue* node, std::uint32_t block) {
        const auto id = static_cast<std::size_t>(node->Id());
        if (id >= positions.size()) {
            positions.resize(id + 1u, 0u);
        }
        std::uint32_t& slot = positions[id];
        const auto position = static_cast<std::uint32_t>(flat.size());
        if (slot == 0u) {
            slot = position + 1u;
        } else if (flat[slot - 1u] == node) {
            return false;
        } else if (!others.emplace(node, position).second) {
            return false;
        }
        flat.push_back(node);
        blocks.push_back(block);
        return true;
    }

    [[nodiscard]] std::uint32_t find(const IrValue* node) const {
        const auto id = static_cast<std::size_t>(node->Id());
        if (id < positions.size()) {
            const std::uint32_t slot = positions[id];
            if (slot != 0u && flat[slot - 1u] == node) {
                return slot - 1u;
            }
        }
        if (others.empty()) {
            return Missing;
        }
        const auto found = others.find(node);
        return found == others.end() ? Missing : found->second;
    }

    [[nodiscard]] std::uint32_t blockOf(std::uint32_t position) const {
        return blocks[position];
    }

    void reserve(std::size_t instructions) {
        flat.reserve(instructions);
        blocks.reserve(instructions);
    }

private:
    std::vector<const IrValue*>& flat;
    std::vector<std::uint32_t> positions;
    std::vector<std::uint32_t> blocks;
    std::unordered_map<const IrValue*, std::uint32_t> others;
};

class ControlFlowIds {
public:
    static constexpr std::size_t Missing = std::numeric_limits<std::size_t>::max();

    bool emplace(std::uint32_t id, std::size_t index) {
        if (id >= DenseLimit) {
            return sparse.emplace(id, index).second;
        }
        if (id >= dense.size()) {
            dense.resize(std::size_t{id} + 1u, Missing);
        }
        if (dense[id] != Missing) {
            return false;
        }
        dense[id] = index;
        return true;
    }

    [[nodiscard]] std::size_t find(std::uint32_t id) const {
        if (id >= DenseLimit) {
            const auto found = sparse.find(id);
            return found == sparse.end() ? Missing : found->second;
        }
        return id < dense.size() ? dense[id] : Missing;
    }

private:
    static constexpr std::uint32_t DenseLimit = 1u << 16u;

    std::vector<std::size_t> dense;
    std::unordered_map<std::uint32_t, std::size_t> sparse;
};

class ReverseUseIndex {
public:
    [[nodiscard]] bool Covers(const IrValue* value, const IrValue* user, std::size_t operand) {
        const IrUseList& uses = value->OperandUses();
        if (uses.size() <= ScanLimit) {
            for (const IrUse& use : uses) {
                if (use.user == user && use.operand == operand) {
                    return true;
                }
            }
            return false;
        }
        if (!contains(value, nullptr, 0u)) {
            reserve(uses.size() + 1u);
            insert(value, nullptr, 0u);
            for (const IrUse& use : uses) {
                insert(value, use.user, use.operand);
            }
        }
        return contains(value, user, operand);
    }

private:
    struct Entry {
        const IrValue* value = nullptr;
        const IrValue* user = nullptr;
        std::size_t operand = 0;
    };

    static constexpr std::size_t ScanLimit = 64;

    [[nodiscard]] static std::size_t hash(const IrValue* value, const IrValue* user, std::size_t operand) {
        std::uint64_t mixed = reinterpret_cast<std::uintptr_t>(value) * 0x9e3779b97f4a7c15ull;
        mixed ^= (reinterpret_cast<std::uintptr_t>(user) + operand * 0x100000001b3ull) * 0xc2b2ae3d27d4eb4full;
        mixed ^= mixed >> 29u;
        mixed *= 0xbf58476d1ce4e5b9ull;
        mixed ^= mixed >> 32u;
        return static_cast<std::size_t>(mixed);
    }

    [[nodiscard]] bool contains(const IrValue* value, const IrValue* user, std::size_t operand) const {
        if (entries.empty()) {
            return false;
        }
        const std::size_t mask = entries.size() - 1u;
        for (std::size_t at = hash(value, user, operand) & mask;; at = (at + 1u) & mask) {
            const Entry& entry = entries[at];
            if (entry.value == nullptr) {
                return false;
            }
            if (entry.value == value && entry.user == user && entry.operand == operand) {
                return true;
            }
        }
    }

    void place(std::vector<Entry>& into, const Entry& added) {
        const std::size_t mask = into.size() - 1u;
        for (std::size_t at = hash(added.value, added.user, added.operand) & mask;; at = (at + 1u) & mask) {
            Entry& entry = into[at];
            if (entry.value == nullptr) {
                entry = added;
                ++count;
                return;
            }
            if (entry.value == added.value && entry.user == added.user && entry.operand == added.operand) {
                return;
            }
        }
    }

    void reserve(std::size_t added) {
        const std::size_t wanted = (count + added) * 2u;
        if (wanted <= entries.size()) {
            return;
        }
        std::size_t capacity = std::max<std::size_t>(entries.size(), 256u);
        while (capacity < wanted) {
            capacity *= 2u;
        }
        std::vector<Entry> grown(capacity);
        count = 0;
        for (const Entry& entry : entries) {
            if (entry.value != nullptr) {
                place(grown, entry);
            }
        }
        entries = std::move(grown);
    }

    void insert(const IrValue* value, const IrValue* user, std::size_t operand) {
        place(entries, Entry{value, user, operand});
    }

    std::vector<Entry> entries;
    std::size_t count = 0;
};

enum class DominanceCheck : std::uint32_t {
    PhiEdge,
    SameBlockOrder,
    CrossBlock,
    BlockControl,
    Pending,
};

struct DominanceRecord {
    DominanceCheck check;
    std::uint32_t definition;
    std::uint32_t use;
};

struct DeferredLookup {
    const IrValue* value;
    const char* message;
};

struct PendingUse {
    const IrValue* value;
    std::uint32_t position;
    std::uint32_t predecessor;
    bool phi;
};

}

void ValidateProgram(const IrProgram& program, bool requireSsa) {
    IrInstructionSequence sequence;
    ValidateProgram(program, requireSsa, sequence);
}

void ValidateProgram(const IrProgram& program, bool requireSsa, IrInstructionSequence& sequence) {
    const auto& blockOrder = program.BlockOrder();
    const auto& blockStorage = program.Blocks();
    const auto& blockInfo = program.Metadata().blockInfo;
    if (blockOrder.size() != blockInfo.size() || blockOrder.size() != blockStorage.size()) {
        fail("value IR block storage is inconsistent");
    }
    const std::size_t blockCount = blockOrder.size();
    IdIndex<IrBlock> blockIndices;
    ControlFlowIds blocksById;
    std::vector<const IrValue*>& flat = sequence.values;
    std::vector<IrOpcode>& flatOpcodes = sequence.opcodes;
    flat.clear();
    flatOpcodes.clear();
    sequence.valueIds = 0;
    std::vector<std::size_t>& blockEnds = sequence.blockEnds;
    blockEnds.assign(blockCount, 0u);
    const char* blockFailure = nullptr;
    std::size_t registeredBlocks = blockCount;
    std::size_t expectedInstructions = 0;
    for (std::size_t blockIndex = 0; blockIndex < blockCount; blockIndex++) {
        const auto* block = blockOrder[blockIndex];
        if (block == nullptr || blockStorage[blockIndex] == nullptr || block != blockStorage[blockIndex].get()) {
            blockFailure = "value IR block pointer is inconsistent";
        } else if (!blockIndices.emplace(block, blockIndex)) {
            blockFailure = "value IR block pointer is duplicated";
        } else if (blockInfo[blockIndex].id == InvalidControlFlowId) {
            blockFailure = "value IR block uses the reserved exit id";
        } else if (!blocksById.emplace(blockInfo[blockIndex].id, blockIndex)) {
            blockFailure = "value IR block id is duplicated";
        }
        if (blockFailure != nullptr) {
            registeredBlocks = blockIndex;
            break;
        }
        expectedInstructions += block->Instructions().size();
    }

    InstructionSlots instructionPositions(flat, program.ValueIdBound());
    instructionPositions.reserve(expectedInstructions);
    flatOpcodes.reserve(expectedInstructions);
    const OpcodeCheckTable& checkTable = opcodeChecks();
    const auto& memoryInfo = program.Resources().memoryInfo;
    std::vector<std::uint32_t> predecessorMark(blockCount, 0u);
    std::vector<std::uint32_t> successorMark(blockCount, 0u);
    std::vector<std::uint32_t> expectedMark(blockCount, 0u);
    std::vector<std::uint32_t> incomingMark(blockCount, 0u);
    std::vector<std::uint32_t> incomingIndices;
    std::uint32_t phiMark = 0;
    ReverseUseIndex reverseUses;
    std::vector<DominanceRecord> dominanceRecords;
    dominanceRecords.reserve(blockCount + expectedInstructions / 4u);
    std::vector<DeferredLookup> deferred;
    std::vector<PendingUse> pendingUses;

    const auto checkControlFlow = [&](std::size_t blockIndex) {
        const auto* block = blockOrder[blockIndex];
        const std::uint32_t blockMark = static_cast<std::uint32_t>(blockIndex) + 1u;
        for (const auto* predecessor : block->Predecessors()) {
            if (predecessor == nullptr || !blockIndices.contains(predecessor)) {
                fail("value IR block has a foreign predecessor");
            }
            std::uint32_t& seen = predecessorMark[blockIndices.at(predecessor)];
            if (seen == blockMark) {
                fail("value IR block predecessor is duplicated");
            }
            seen = blockMark;
            if (std::find(predecessor->Successors().begin(), predecessor->Successors().end(), block) == predecessor->Successors().end()) {
                fail("value IR predecessor edge is not reciprocal");
            }
        }

        for (const auto* successor : block->Successors()) {
            if (successor == nullptr || !blockIndices.contains(successor)) {
                fail("value IR block has a foreign successor");
            }
            std::uint32_t& seen = successorMark[blockIndices.at(successor)];
            if (seen == blockMark) {
                fail("value IR block successor is duplicated");
            }
            seen = blockMark;
            if (std::find(successor->Predecessors().begin(), successor->Predecessors().end(), block) == successor->Predecessors().end()) {
                fail("value IR successor edge is not reciprocal");
            }
        }

        std::size_t expectedSuccessors = 0;
        const auto addTarget = [&](std::uint32_t id) {
            const std::size_t found = blocksById.find(id);
            if (found == ControlFlowIds::Missing) {
                return false;
            }
            if (expectedMark[found] != blockMark) {
                expectedMark[found] = blockMark;
                ++expectedSuccessors;
            }
            return true;
        };
        const auto& terminator = blockInfo[blockIndex].terminator;
        const auto validateControlValue = [&](IrValue* value, IrType type) {
            if (value == nullptr || value->Type() != type) {
                return false;
            }
            if (value->Parent() != nullptr && instructionPositions.find(value) == InstructionSlots::Missing) {
                deferred.push_back({value, type == IrType::Bool ? "value IR conditional branch condition is invalid" : "value IR indirect branch selector is invalid"});
            }
            return true;
        };
        switch (terminator.kind) {
            case TerminatorKind::Branch:
                if (!addTarget(terminator.trueBlock)) {
                    fail("value IR branch target is missing");
                }
                break;
            case TerminatorKind::ConditionalBranch:
                if (!addTarget(terminator.trueBlock) || !addTarget(terminator.falseBlock)) {
                    fail("value IR conditional branch target is missing");
                }
                if (!validateControlValue(blockInfo[blockIndex].condition, IrType::Bool)) {
                    fail("value IR conditional branch condition is invalid");
                }
                break;
            case TerminatorKind::IndirectBranch: {
                if (!validateControlValue(blockInfo[blockIndex].indirectTarget, IrType::U32)) {
                    fail("value IR indirect branch selector is invalid");
                }
                std::unordered_set<std::uint32_t> indirectTargets;
                for (const auto target : terminator.indirectTargets) {
                    if (!indirectTargets.insert(target).second) {
                        fail("value IR indirect branch target is duplicated");
                    }
                    if (!addTarget(target)) {
                        fail("value IR indirect branch target is missing");
                    }
                }
                if (terminator.indirectSelectorValues.size() != terminator.indirectSelectorTargets.size()) {
                    fail("value IR indirect selector table is inconsistent");
                }
                for (const auto target : terminator.indirectSelectorTargets) {
                    const std::size_t found = blocksById.find(target);
                    if (found == ControlFlowIds::Missing || expectedMark[found] != blockMark) {
                        fail("value IR indirect selector target is not a CFG successor");
                    }
                }
                break;
            }
            case TerminatorKind::Return:
            case TerminatorKind::Unsupported:
                break;
        }
        if ((terminator.mergeBlock != InvalidControlFlowId && blocksById.find(terminator.mergeBlock) == ControlFlowIds::Missing) || (terminator.continueBlock != InvalidControlFlowId && blocksById.find(terminator.continueBlock) == ControlFlowIds::Missing)) {
            fail("value IR structured control target is missing");
        }
        bool successorsExpected = expectedSuccessors == block->Successors().size();
        for (const auto* successor : block->Successors()) {
            successorsExpected = successorsExpected && expectedMark[blockIndices.at(successor)] == blockMark;
        }
        if (!successorsExpected) {
            fail("value IR terminator and successor graph disagree");
        }
    };

    const auto checkInstructions = [&](std::size_t blockIndex, std::size_t position, std::size_t end, bool& sawNonPhi) {
        const auto* block = blockOrder[blockIndex];
        const auto blockNumber = static_cast<std::uint32_t>(blockIndex);
        const std::uint32_t blockMark = blockNumber + 1u;
        const std::size_t predecessorCount = block->Predecessors().size();
        for (; position < end; ++position) {
            const IrValue* inst = flat[position];
            if (inst->Parent() != block) {
                fail("value IR instruction has the wrong parent block");
            }
            const IrOpcode opcode = inst->Opcode();
            const auto opcodeIndex = static_cast<std::size_t>(opcode);
            const OpcodeChecks* plain = opcodeIndex < checkTable.size() && checkTable[opcodeIndex].plain ? &checkTable[opcodeIndex] : nullptr;
            const IrOperands& arguments = inst->Arguments();
            const std::size_t argumentCount = arguments.size();
            const bool phi = opcode == IrOpcode::Phi;
            bool fixedSignature = true;
            if (plain != nullptr) {
                sawNonPhi = true;
                if (inst->Type() == IrType::Opaque) {
                    fail("untyped opcode " + std::string(IrOpcodeName(opcode)) + " survived translation");
                }
                if (argumentCount != plain->argumentCount) {
                    fail(std::string(IrOpcodeName(opcode)) + " has " + std::to_string(argumentCount) + " arguments, expected " + std::to_string(IrOpcodeOperandCount(opcode)));
                }
            } else {
                if (phi) {
                    if (sawNonPhi) {
                        fail("value IR Phi appears after a non-Phi instruction");
                    }
                    const IrPhiBlocks& phiBlocks = inst->PhiBlocks();
                    if (phiBlocks.size() != argumentCount) {
                        fail("value IR Phi parent table is inconsistent");
                    }
                    if (argumentCount == 0) {
                        fail("value IR Phi has no incoming values");
                    }
                    ++phiMark;
                    incomingIndices.clear();
                    for (std::size_t argIndex = 0; argIndex < argumentCount; argIndex++) {
                        const IrBlock* predecessor = phiBlocks[argIndex];
                        if (predecessor == nullptr || !blockIndices.contains(predecessor)) {
                            fail("value IR Phi has a foreign or non-predecessor parent");
                        }
                        const std::size_t predecessorIndex = blockIndices.at(predecessor);
                        if (predecessorMark[predecessorIndex] != blockMark) {
                            fail("value IR Phi has a foreign or non-predecessor parent");
                        }
                        if (incomingMark[predecessorIndex] == phiMark) {
                            fail("value IR Phi parent is duplicated");
                        }
                        incomingMark[predecessorIndex] = phiMark;
                        incomingIndices.push_back(static_cast<std::uint32_t>(predecessorIndex));
                        const auto* argument = arguments[argIndex];
                        if (argument == nullptr) {
                            fail("value IR Phi has an empty argument");
                        }
                        if (argument->Type() != inst->Type()) {
                            fail("value IR Phi incoming type does not match its result");
                        }
                    }
                    if (argumentCount != predecessorCount) {
                        fail("value IR Phi does not cover every predecessor");
                    }
                } else {
                    sawNonPhi = true;
                }
                if (requireSsa && isRegisterStatePseudo(opcode)) {
                    fail("register-state pseudo " + std::string(IrOpcodeName(opcode)) + " survived SSA rewrite");
                }
                if (opcode != IrOpcode::Phi && opcode != IrOpcode::Identity && inst->Type() == IrType::Opaque) {
                    fail("untyped opcode " + std::string(IrOpcodeName(opcode)) + " survived translation");
                }
                fixedSignature = opcode != IrOpcode::Phi && opcode != IrOpcode::Identity;
                if (fixedSignature && argumentCount != IrOpcodeOperandCount(opcode)) {
                    fail(std::string(IrOpcodeName(opcode)) + " has " + std::to_string(argumentCount) + " arguments, expected " + std::to_string(IrOpcodeOperandCount(opcode)));
                }
                if (carriesMemoryInfo(opcode) && inst->Flags<MemoryFlags>().index >= memoryInfo.size()) {
                    fail(std::string(IrOpcodeName(opcode)) + " has an invalid memory-info index");
                }
                if (opcode == IrOpcode::ReadConstBuffer) {
                    const auto memoryIndex = inst->Flags<MemoryFlags>().index;
                    const auto& memory = memoryInfo[memoryIndex];
                    if (memory.kind != ResourceKind::ScalarBuffer) {
                        fail(std::string(IrOpcodeName(opcode)) + " has an invalid scalar-memory resource kind");
                    }
                    const bool validGroupWidth = memory.componentCount == 1u || memory.componentCount == 2u || memory.componentCount == 4u || memory.componentCount == 8u || memory.componentCount == 16u;
                    if (memory.dataBits != 32u || memory.dataDwords != 1u || !validGroupWidth || memory.componentIndex >= memory.componentCount) {
                        fail(std::string(IrOpcodeName(opcode)) + " has inconsistent scalar-memory metadata");
                    }
                }
                const auto addressInfo = AddressOpcodeInfoOf(opcode);
                if (addressInfo.access != AddressAccess::None) {
                    const auto memoryIndex = inst->Flags<MemoryFlags>().index;
                    const auto& memory = memoryInfo[memoryIndex];
                    if (!IsAddressResourceKind(memory.kind) || (memory.kind == ResourceKind::ScalarAddress && opcode != IrOpcode::LoadAddressU32)) {
                        fail(std::string(IrOpcodeName(opcode)) + " has an invalid address resource kind");
                    }
                    const bool scalarAddress = memory.kind == ResourceKind::ScalarAddress;
                    const bool validGroupWidth = scalarAddress ? (memory.componentCount == 1u || memory.componentCount == 2u || memory.componentCount == 4u || memory.componentCount == 8u || memory.componentCount == 16u) : (memory.componentCount >= 1u && memory.componentCount <= 4u);
                    const bool validWideLayout = addressInfo.components == 1u || (memory.componentIndex == 0u && memory.componentCount == addressInfo.components);
                    if (memory.dataBits != addressInfo.dataBits || memory.dataDwords != addressInfo.components || !validGroupWidth || !validWideLayout || memory.componentIndex >= memory.componentCount || memory.sampler != 0u) {
                        fail(std::string(IrOpcodeName(opcode)) + " has inconsistent address-memory metadata");
                    }
                }
                const auto bufferComponents = BufferComponentCount(opcode);
                if (bufferComponents != 0u) {
                    const auto memoryIndex = inst->Flags<MemoryFlags>().index;
                    const auto& memory = memoryInfo[memoryIndex];
                    if (memory.kind != ResourceKind::Buffer && memory.kind != ResourceKind::ScalarBuffer) {
                        fail(std::string(IrOpcodeName(opcode)) + " has a non-buffer resource kind");
                    }
                    if (bufferComponents > 1u && (memory.kind != ResourceKind::Buffer || memory.dataBits != 32u || memory.dataDwords != bufferComponents || memory.componentIndex != 0u)) {
                        fail(std::string(IrOpcodeName(opcode)) + " has inconsistent native-wide metadata");
                    }
                    if (bufferComponents == 1u && (opcode == IrOpcode::LoadBufferU32 || opcode == IrOpcode::StoreBufferU32) && memory.dataDwords != 1u) {
                        fail(std::string(IrOpcodeName(opcode)) + " retains scalar-sibling width metadata");
                    }
                }
                const auto sharedComponents = SharedComponentCount(opcode);
                if (sharedComponents != 0u) {
                    const auto memoryIndex = inst->Flags<MemoryFlags>().index;
                    const auto& memory = memoryInfo[memoryIndex];
                    if ((memory.kind != ResourceKind::Lds && memory.kind != ResourceKind::Gds) || memory.resource != 0u || memory.sampler != 0u || memory.componentCount == 0u || memory.componentIndex >= memory.componentCount) {
                        fail(std::string(IrOpcodeName(opcode)) + " has invalid shared-memory metadata");
                    }
                    std::uint32_t expectedBits = 32u;
                    if (opcode == IrOpcode::LoadSharedU8 || opcode == IrOpcode::WriteSharedU8) {
                        expectedBits = 8u;
                    } else if (opcode == IrOpcode::LoadSharedU16 || opcode == IrOpcode::WriteSharedU16) {
                        expectedBits = 16u;
                    }
                    if (memory.dataBits != expectedBits || memory.dataDwords != sharedComponents || (sharedComponents > 1u && memory.componentIndex != 0u)) {
                        fail(std::string(IrOpcodeName(opcode)) + " has inconsistent shared-memory width");
                    }
                }
                const auto imageInfo = ImageOpcodeInfoOf(opcode);
                if (imageInfo.access != ImageAccess::None) {
                    const auto memoryIndex = inst->Flags<MemoryFlags>().index;
                    const auto& memory = memoryInfo[memoryIndex];
                    if (memory.kind != ResourceKind::Image || imageInfo.resourceClass == ImageResourceClass::None) {
                        fail(std::string(IrOpcodeName(opcode)) + " has invalid image-memory metadata");
                    }
                }
                if (opcode == IrOpcode::SetAttribute && inst->Flags<ExportFlags>().index >= program.Metadata().exportInfo.size()) {
                    fail("SetAttribute has an invalid export-info index");
                }
                std::uint32_t compositeComponents = 0u;
                switch (opcode) {
                    case IrOpcode::CompositeExtractU64:
                        compositeComponents = 2u;
                        break;
                    case IrOpcode::CompositeExtractU32x2:
                        compositeComponents = 2u;
                        break;
                    case IrOpcode::CompositeExtractU32x3:
                        compositeComponents = 3u;
                        break;
                    case IrOpcode::CompositeExtractU32x4:
                        compositeComponents = 4u;
                        break;
                    default:
                        break;
                }
                if (compositeComponents != 0u) {
                    const auto* index = inst->Argument(1);
                    if (index == nullptr || !index->HasImmediate() || index->Type() != IrType::U32 || index->ImmediateU32() >= compositeComponents) {
                        fail(std::string(IrOpcodeName(opcode)) + " has an invalid component index");
                    }
                }
            }
            for (std::size_t argIndex = 0; argIndex < argumentCount; argIndex++) {
                const IrValue* arg = arguments[argIndex];
                if (arg == nullptr) {
                    fail(std::string(IrOpcodeName(opcode)) + " has an empty argument");
                }
                if (fixedSignature && arg->Type() != (plain != nullptr ? plain->arguments[argIndex] : IrOpcodeArgumentType(opcode, argIndex))) {
                    fail(std::string(IrOpcodeName(opcode)) + " argument " + std::to_string(argIndex) + " has type " + TypeToString(arg->Type()) + ", expected " + TypeToString(IrOpcodeArgumentType(opcode, argIndex)));
                }
                const bool defined = arg->Parent() != nullptr;
                const std::uint32_t definition = defined ? instructionPositions.find(arg) : InstructionSlots::Missing;
                if (defined && definition == InstructionSlots::Missing) {
                    deferred.push_back({arg, "value IR argument has a foreign definition"});
                }
                if (!reverseUses.Covers(arg, inst, argIndex)) {
                    fail(std::string(IrOpcodeName(opcode)) + " argument " + std::to_string(argIndex) + " is absent from " + std::string(IrOpcodeName(arg->Opcode())) + " reverse uses");
                }
                if (!defined) {
                    continue;
                }
                if (definition == InstructionSlots::Missing) {
                    dominanceRecords.push_back({DominanceCheck::Pending, static_cast<std::uint32_t>(pendingUses.size()), blockNumber});
                    pendingUses.push_back({arg, static_cast<std::uint32_t>(position), phi ? incomingIndices[argIndex] : 0u, phi});
                    continue;
                }
                const std::uint32_t definitionBlock = instructionPositions.blockOf(definition);
                if (phi) {
                    if (definitionBlock != incomingIndices[argIndex]) {
                        dominanceRecords.push_back({DominanceCheck::PhiEdge, definitionBlock, incomingIndices[argIndex]});
                    }
                } else if (definitionBlock == blockNumber) {
                    if (definition >= position) {
                        dominanceRecords.push_back({DominanceCheck::SameBlockOrder, definitionBlock, blockNumber});
                    }
                } else if (dominanceRecords.empty() || dominanceRecords.back().check != DominanceCheck::CrossBlock || dominanceRecords.back().definition != definitionBlock || dominanceRecords.back().use != blockNumber) {
                    dominanceRecords.push_back({DominanceCheck::CrossBlock, definitionBlock, blockNumber});
                }
            }
        }
    };

    constexpr std::size_t checkedTogether = 128;
    std::exception_ptr detailFailure;
    for (std::size_t blockIndex = 0; blockIndex < registeredBlocks; blockIndex++) {
        const auto* block = blockOrder[blockIndex];
        const auto& instructions = block->Instructions();
        if (detailFailure == nullptr) {
            try {
                checkControlFlow(blockIndex);
            } catch (...) {
                detailFailure = std::current_exception();
            }
        }
        bool sawNonPhi = false;
        IrInstructionLookahead lookahead(instructions);
        for (auto next = instructions.begin(); next != instructions.end();) {
            const std::size_t first = flat.size();
            for (std::size_t taken = 0; taken < checkedTogether && next != instructions.end(); ++taken, ++next) {
                lookahead.Advance();
                const IrValue* inst = *next;
                if (!instructionPositions.emplace(inst, static_cast<std::uint32_t>(blockIndex))) {
                    fail("value IR instruction is duplicated");
                }
                flatOpcodes.push_back(inst->Opcode());
                sequence.valueIds = std::max(sequence.valueIds, std::size_t{inst->Id()} + 1u);
            }
            if (detailFailure == nullptr) {
                try {
                    checkInstructions(blockIndex, first, flat.size(), sawNonPhi);
                } catch (...) {
                    detailFailure = std::current_exception();
                }
            }
        }
        blockEnds[blockIndex] = flat.size();
        dominanceRecords.push_back({DominanceCheck::BlockControl, static_cast<std::uint32_t>(blockIndex), static_cast<std::uint32_t>(blockIndex)});
    }
    if (blockFailure != nullptr) {
        fail(blockFailure);
    }
    if (!blockOrder.empty() && !blockOrder.front()->Predecessors().empty()) {
        fail("value IR entry block has a predecessor");
    }
    for (const DeferredLookup& lookup : deferred) {
        if (instructionPositions.find(lookup.value) == InstructionSlots::Missing) {
            fail(lookup.message);
        }
    }
    if (detailFailure != nullptr) {
        std::rethrow_exception(detailFailure);
    }

    if (blockOrder.empty()) {
        return;
    }

    std::vector<bool> reachable(blockOrder.size(), false);
    std::vector<std::size_t> pending{0u};
    while (!pending.empty()) {
        const auto blockIndex = pending.back();
        pending.pop_back();
        if (reachable[blockIndex]) {
            continue;
        }
        reachable[blockIndex] = true;
        for (const auto* successor : blockOrder[blockIndex]->Successors()) {
            pending.push_back(blockIndices.at(successor));
        }
    }
    if (!std::all_of(reachable.begin(), reachable.end(), [](bool value) { return value; })) {
        fail("value IR contains an unreachable block");
    }

    std::vector<std::size_t> postNumber(blockCount, 0);
    std::vector<std::size_t> reversePostOrder;
    reversePostOrder.reserve(blockCount);
    {
        std::vector<bool> visited(blockCount, false);
        std::vector<std::pair<std::size_t, std::size_t>> walk{{0u, 0u}};
        visited.front() = true;
        while (!walk.empty()) {
            const auto [blockIndex, next] = walk.back();
            const auto& successors = blockOrder[blockIndex]->Successors();
            if (next < successors.size()) {
                ++walk.back().second;
                const auto successor = blockIndices.at(successors[next]);
                if (!visited[successor]) {
                    visited[successor] = true;
                    walk.push_back({successor, 0u});
                }
                continue;
            }
            postNumber[blockIndex] = reversePostOrder.size();
            reversePostOrder.push_back(blockIndex);
            walk.pop_back();
        }
        std::reverse(reversePostOrder.begin(), reversePostOrder.end());
    }
    constexpr std::size_t noDominator = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> immediateDominator(blockCount, noDominator);
    immediateDominator.front() = 0u;
    const auto intersect = [&](std::size_t left, std::size_t right) {
        while (left != right) {
            while (postNumber[left] < postNumber[right]) left = immediateDominator[left];
            while (postNumber[right] < postNumber[left]) right = immediateDominator[right];
        }
        return left;
    };
    for (bool changed = true; changed;) {
        changed = false;
        for (const auto blockIndex : reversePostOrder) {
            if (blockIndex == 0u) {
                continue;
            }
            std::size_t candidate = noDominator;
            for (const auto* predecessor : blockOrder[blockIndex]->Predecessors()) {
                const auto predecessorIndex = blockIndices.at(predecessor);
                if (immediateDominator[predecessorIndex] == noDominator) {
                    continue;
                }
                candidate = candidate == noDominator ? predecessorIndex : intersect(predecessorIndex, candidate);
            }
            if (candidate != immediateDominator[blockIndex]) {
                immediateDominator[blockIndex] = candidate;
                changed = true;
            }
        }
    }

    std::vector<std::vector<std::size_t>> dominatedChildren(blockCount);
    for (std::size_t blockIndex = 1; blockIndex < blockCount; blockIndex++) {
        dominatedChildren[immediateDominator[blockIndex]].push_back(blockIndex);
    }
    std::vector<std::size_t> enterNumber(blockCount, 0);
    std::vector<std::size_t> leaveNumber(blockCount, 0);
    {
        std::size_t clock = 0;
        std::vector<std::pair<std::size_t, std::size_t>> walk{{0u, 0u}};
        enterNumber.front() = clock++;
        while (!walk.empty()) {
            const auto [blockIndex, next] = walk.back();
            if (next < dominatedChildren[blockIndex].size()) {
                ++walk.back().second;
                const auto child = dominatedChildren[blockIndex][next];
                enterNumber[child] = clock++;
                walk.push_back({child, 0u});
                continue;
            }
            leaveNumber[blockIndex] = clock++;
            walk.pop_back();
        }
    }

    const auto dominatesIndex = [&](std::size_t definitionIndex, std::size_t useIndex) {
        return enterNumber[definitionIndex] <= enterNumber[useIndex] && leaveNumber[useIndex] <= leaveNumber[definitionIndex];
    };
    const auto dominates = [&](const IrBlock* definition, const IrBlock* use) {
        return dominatesIndex(blockIndices.at(definition), blockIndices.at(use));
    };
    const auto controlDominates = [&](IrValue* value, const IrBlock* use) {
        return value == nullptr || value->Parent() == nullptr || value->Parent() == use || dominates(value->Parent(), use);
    };

    for (const DominanceRecord& record : dominanceRecords) {
        switch (record.check) {
            case DominanceCheck::PhiEdge:
                if (!dominatesIndex(record.definition, record.use)) {
                    fail("value IR Phi incoming definition does not dominate its edge");
                }
                break;
            case DominanceCheck::SameBlockOrder:
                fail("value IR instruction uses a same-block definition before it");
            case DominanceCheck::CrossBlock:
                if (!dominatesIndex(record.definition, record.use)) {
                    fail("value IR instruction definition does not dominate its use");
                }
                break;
            case DominanceCheck::Pending: {
                const PendingUse& pending = pendingUses[record.definition];
                const std::uint32_t definition = instructionPositions.find(pending.value);
                const std::uint32_t definitionBlock = instructionPositions.blockOf(definition);
                if (pending.phi) {
                    if (definitionBlock != pending.predecessor && !dominatesIndex(definitionBlock, pending.predecessor)) {
                        fail("value IR Phi incoming definition does not dominate its edge");
                    }
                } else if (definitionBlock == record.use) {
                    if (definition >= pending.position) {
                        fail("value IR instruction uses a same-block definition before it");
                    }
                } else if (!dominatesIndex(definitionBlock, record.use)) {
                    fail("value IR instruction definition does not dominate its use");
                }
                break;
            }
            case DominanceCheck::BlockControl: {
                const auto* block = blockOrder[record.use];
                const auto& info = blockInfo[record.use];
                if (info.condition != nullptr && !controlDominates(info.condition, block)) {
                    fail("value IR branch condition definition does not dominate its use");
                }
                if (info.indirectTarget != nullptr && !controlDominates(info.indirectTarget, block)) {
                    fail("value IR indirect selector definition does not dominate its use");
                }
                break;
            }
        }
    }
}

void ResolveControlFlowIdentities(IrProgram& program) {
    for (auto& info : program.Metadata().blockInfo) {
        if (info.condition != nullptr) {
            info.condition = info.condition->Resolve();
        }
        if (info.indirectTarget != nullptr) {
            info.indirectTarget = info.indirectTarget->Resolve();
        }
    }
}

bool EquivalentValue(const IrResourcePlan& program, const IrValue* left, const IrValue* right) {
    VisitedPairs visited;
    return equivalentValueImpl(program, left, right, visited);
}

IrValue* ResolveInvariantPhi(const IrResourcePlan& program, IrValue* value) {
    if (value == nullptr) {
        throw std::runtime_error("ResolveInvariantPhi value cannot be null");
    }
    value = value->Resolve();
    if (!value->IsPhi()) {
        return value;
    }
    IrValue* invariant = nullptr;
    std::array<std::byte, 1024> inlined;
    std::pmr::monotonic_buffer_resource storage(inlined.data(), inlined.size());
    std::pmr::vector<IrValue*> pending(&storage);
    pending.reserve(16);
    pending.push_back(value);
    std::pmr::unordered_set<const IrValue*> visited(&storage);
    while (!pending.empty()) {
        auto* raw = pending.back();
        pending.pop_back();
        if (raw == nullptr) {
            throw std::runtime_error("ResolveInvariantPhi encountered a null phi operand");
        }
        auto* current = raw->Resolve();
        if (current->IsPhi()) {
            if (!visited.insert(current).second) {
                continue;
            }
            for (std::size_t index = 0; index < current->ArgumentCount(); index++) {
                pending.push_back(current->Argument(index));
            }
            continue;
        }
        if (invariant == nullptr) {
            invariant = current;
        } else if (!EquivalentValue(program, invariant, current)) {
            return nullptr;
        }
    }
    return invariant;
}

bool IsAddressResourceKind(ResourceKind kind) {
    return kind == ResourceKind::ScalarAddress || kind == ResourceKind::Flat || kind == ResourceKind::Global || kind == ResourceKind::Scratch;
}

PositionExportComponent DecodePositionExportComponent(std::uint32_t control, std::uint32_t positionIndex, std::uint32_t component) {
    PositionExportComponent result;
    if (positionIndex == 0u || component >= 4u) {
        return result;
    }
    std::uint32_t slot = positionIndex - 1u;
    std::uint32_t vector = 3u;
    for (std::uint32_t index = 0; index < 3u; index++) {
        if ((control & (1u << (21u + index))) != 0u) {
            if (slot == 0u) {
                vector = index;
                break;
            }
            slot--;
        }
    }
    if (vector == 3u) {
        return result;
    }
    if (vector == 0u) {
        result.pointSize = component == 0u && (control & (1u << 16u)) != 0u;
        result.layer = component == 2u && (control & (1u << 18u)) != 0u;
        result.viewport = component == 2u && (control & (1u << 19u)) != 0u;
        return result;
    }
    const auto scalar = (vector - 1u) * 4u + component;
    const auto lower = (1u << scalar) - 1u;
    const auto clip = control & 0xffu;
    const auto cull = (control >> 8u) & 0xffu;
    if ((clip & (1u << scalar)) != 0u) {
        result.clipDistance = static_cast<std::uint32_t>(std::popcount(clip & lower));
    }
    if ((cull & (1u << scalar)) != 0u) {
        result.cullDistance = static_cast<std::uint32_t>(std::popcount(cull & lower));
    }
    return result;
}

std::uint32_t NativeBinding(IrShaderStage stage, DescriptorBindingKind kind) {
    const std::uint32_t group = stage == IrShaderStage::Pixel ? 1u : stage == IrShaderStage::TessellationControl ? 2u : stage == IrShaderStage::TessellationEvaluation ? 3u : 0u;
    return RuntimeAbi::BindingNumber(static_cast<RuntimeAbi::Stage>(group), kind);
}

ImageResourceClass ImageBindingResourceClass(DescriptorBindingKind kind) {
    const auto value = static_cast<std::uint32_t>(kind);
    if (value >= FirstImageBinding && value < FirstStorageImageBinding) {
        return ImageResourceClass::Sampled;
    }
    if (value >= FirstStorageImageBinding && value < static_cast<std::uint32_t>(DescriptorBindingKind::Samplers)) {
        return ImageResourceClass::Storage;
    }
    return ImageResourceClass::None;
}

std::uint32_t ImageBindingIndex(DescriptorBindingKind kind) {
    return static_cast<std::uint32_t>(kind) - FirstImageBinding;
}

DescriptorBindingKind DescriptorBindingForImage(const ImageResource& image) {
    constexpr std::uint32_t sampledFloatBinding = 1u;
    constexpr std::uint32_t sampledUintBinding = 8u;
    constexpr std::uint32_t sampledSintBinding = 15u;
    constexpr std::uint32_t storageFloatBinding = FirstStorageImageBinding;
    constexpr std::uint32_t storageUintBinding = storageFloatBinding + 7u;
    constexpr std::uint32_t atomicUintBinding = storageUintBinding + 7u;
    constexpr std::uint32_t atomic64UintBinding = atomicUintBinding + 7u;

    std::uint32_t base = 0u;
    if (image.resourceClass == ImageResourceClass::Sampled) {
        if (image.atomic) {
            fail("DescriptorBindingForImage sampled image cannot be atomic");
        }
        switch (image.numericClass) {
            case IrTextureNumericClass::Float:
                base = image.depthCompare ? FirstComparisonImageBinding : sampledFloatBinding;
                break;
            case IrTextureNumericClass::Uint:
                base = sampledUintBinding;
                break;
            case IrTextureNumericClass::Sint:
                base = sampledSintBinding;
                break;
            case IrTextureNumericClass::Unsupported:
            default:
                fail("DescriptorBindingForImage sampled image has an unsupported numeric class");
        }
        if (image.depthCompare && image.numericClass != IrTextureNumericClass::Float) {
            fail("DescriptorBindingForImage depth-compare image must be float");
        }
    } else if (image.resourceClass == ImageResourceClass::Storage) {
        if (image.atomic) {
            if (image.numericClass != IrTextureNumericClass::Uint) {
                fail("DescriptorBindingForImage atomic image must be uint");
            }
            base = image.atomic64 ? atomic64UintBinding : NarrowImageAtomicBits(image) != 0u ? storageUintBinding : atomicUintBinding;
        } else {
            switch (image.numericClass) {
                case IrTextureNumericClass::Float:
                    base = storageFloatBinding;
                    break;
                case IrTextureNumericClass::Uint:
                    base = storageUintBinding;
                    break;
                case IrTextureNumericClass::Sint:
                case IrTextureNumericClass::Unsupported:
                default:
                    fail("DescriptorBindingForImage storage image has an unsupported numeric class");
            }
        }
    } else {
        fail("DescriptorBindingForImage image has no resource class");
    }

    std::uint32_t dimension = 0u;
    switch (image.dimension) {
        case RdnaImageDimension::Dim1D:
            break;
        case RdnaImageDimension::Dim1DArray:
            dimension = 1u;
            break;
        case RdnaImageDimension::Dim2D:
            dimension = 2u;
            break;
        case RdnaImageDimension::Dim2DArray:
            dimension = 3u;
            break;
        case RdnaImageDimension::Dim2DMsaa:
            dimension = 4u;
            break;
        case RdnaImageDimension::Dim2DMsaaArray:
            dimension = 5u;
            break;
        case RdnaImageDimension::Dim3D:
            dimension = 6u;
            break;
        case RdnaImageDimension::Unknown:
        default:
            fail("DescriptorBindingForImage image has an unknown dimension");
    }
    return static_cast<DescriptorBindingKind>(base + dimension);
}

}
