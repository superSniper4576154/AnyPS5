#include "SpirvInstructionOperands.hpp"
#include "SpirvBackend/SpirvSpannedUniformity.hpp"
#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ShaderRecompiler {
namespace {

using SpirvInstructions::Opcode;
using SpirvInstructions::Result;
using SpirvInstructions::VisitIdOperands;

constexpr std::uint32_t NoLabel = 0xffffffffu;

class Instruction {
public:
    Instruction() = default;
    Instruction(const std::uint32_t* words, std::size_t count) : words(words), count(count) {}

    [[nodiscard]] bool empty() const {
        return count == 0u;
    }

    [[nodiscard]] std::size_t size() const {
        return count;
    }

    [[nodiscard]] std::uint32_t operator[](std::size_t index) const {
        return words[index];
    }

    [[nodiscard]] std::uint32_t at(std::size_t index) const {
        if (index >= count) throw std::out_of_range("SPIR-V instruction operand is out of range");
        return words[index];
    }

private:
    const std::uint32_t* words = nullptr;
    std::size_t count = 0u;
};

template<typename TValue>
class IdMap {
public:
    explicit IdMap(std::size_t limit) : limit(limit) {}

    [[nodiscard]] const TValue* Find(std::uint32_t id) const {
        if (id < present.size()) return present[id] != 0u ? &values[id] : nullptr;
        if (id < limit || sparse.empty()) return nullptr;
        const auto found = sparse.find(id);
        return found == sparse.end() ? nullptr : &found->second;
    }

    [[nodiscard]] bool Contains(std::uint32_t id) const {
        return Find(id) != nullptr;
    }

    TValue& operator[](std::uint32_t id) {
        if (id >= limit) return sparse[id];
        if (id >= present.size()) {
            const auto size = std::min(limit, std::max<std::size_t>(std::size_t{id} + 1u, present.size() * 2u));
            present.resize(size);
            values.resize(size);
        }
        present[id] = 1u;
        return values[id];
    }

    bool Insert(std::uint32_t id, const TValue& value) {
        if (Contains(id)) return false;
        (*this)[id] = value;
        return true;
    }

private:
    std::size_t limit;
    std::vector<TValue> values;
    std::vector<std::uint8_t> present;
    std::unordered_map<std::uint32_t, TValue> sparse;
};

class IdSet {
public:
    explicit IdSet(std::size_t limit) : members(limit) {}

    [[nodiscard]] bool Contains(std::uint32_t id) const {
        return members.Contains(id);
    }

    bool Insert(std::uint32_t id) {
        if (!members.Insert(id, 1u)) return false;
        ++count;
        return true;
    }

    [[nodiscard]] std::size_t Size() const {
        return count;
    }

private:
    IdMap<std::uint8_t> members;
    std::size_t count = 0u;
};

struct Block {
    std::uint32_t label = 0u;
    std::vector<Instruction> body;
};

struct Function {
    std::uint32_t id = 0u;
    std::vector<std::uint32_t> parameters;
    std::vector<Block> blocks;
};

struct Module {
    explicit Module(std::size_t idLimit) : idLimit(idLimit), builtins(idLimit), storageClasses(idLimit), pointerClasses(idLimit), constants(idLimit), nonWritable(idLimit), specConstants(idLimit) {}

    std::size_t idLimit;
    IdMap<std::uint32_t> builtins;
    IdMap<std::uint32_t> storageClasses;
    IdMap<std::uint32_t> pointerClasses;
    IdMap<std::uint32_t> constants;
    IdSet nonWritable;
    IdSet specConstants;
    std::vector<Function> functions;
};

Module Parse(std::span<const std::uint32_t> words) {
    if (words.size() < 5u) throw std::runtime_error("SPIR-V module has no header");
    Module module(std::min<std::size_t>(words[3], words.size()));
    Function* function = nullptr;
    Block* block = nullptr;
    for (std::size_t cursor = 5u; cursor < words.size();) {
        const auto count = words[cursor] >> 16u;
        if (count == 0u || cursor + count > words.size()) throw std::runtime_error("SPIR-V instruction runs past the module");
        const Instruction instruction(words.data() + cursor, count);
        cursor += count;
        switch (Opcode(instruction)) {
        case spv::OpDecorate:
            if (instruction.size() >= 4u && instruction[2] == spv::DecorationBuiltIn) module.builtins[instruction[1]] = instruction[3];
            if (instruction.size() >= 3u && instruction[2] == spv::DecorationNonWritable) module.nonWritable.Insert(instruction[1]);
            break;
        case spv::OpTypePointer:
            if (instruction.size() >= 4u) module.pointerClasses[instruction[1]] = instruction[2];
            break;
        case spv::OpConstant:
            if (instruction.size() >= 4u) module.constants[instruction[2]] = instruction[3];
            break;
        case spv::OpSpecConstant:
            if (instruction.size() >= 3u) module.specConstants.Insert(instruction[2]);
            break;
        case spv::OpVariable:
            if (instruction.size() >= 4u) module.storageClasses[instruction[2]] = instruction[3];
            if (block != nullptr) block->body.push_back(instruction);
            break;
        case spv::OpFunction:
            function = &module.functions.emplace_back();
            function->id = instruction.at(2);
            break;
        case spv::OpFunctionParameter:
            if (function != nullptr) function->parameters.push_back(instruction.at(2));
            break;
        case spv::OpLabel:
            if (function == nullptr) throw std::runtime_error("SPIR-V label outside a function");
            block = &function->blocks.emplace_back();
            block->label = instruction.at(1);
            break;
        case spv::OpFunctionEnd:
            function = nullptr;
            block = nullptr;
            break;
        default:
            if (block != nullptr) block->body.push_back(instruction);
            break;
        }
    }
    return module;
}

bool VaryingBuiltin(std::uint32_t builtin) {
    switch (builtin) {
    case spv::BuiltInLocalInvocationId:
    case spv::BuiltInGlobalInvocationId:
    case spv::BuiltInLocalInvocationIndex:
    case spv::BuiltInSubgroupId:
    case spv::BuiltInSubgroupLocalInvocationId:
    case spv::BuiltInSubgroupEqMask:
    case spv::BuiltInSubgroupGeMask:
    case spv::BuiltInSubgroupGtMask:
    case spv::BuiltInSubgroupLeMask:
    case spv::BuiltInSubgroupLtMask:
        return true;
    default:
        return false;
    }
}

std::string BuiltinName(std::uint32_t builtin) {
    switch (builtin) {
    case spv::BuiltInLocalInvocationId: return "LocalInvocationId";
    case spv::BuiltInGlobalInvocationId: return "GlobalInvocationId";
    case spv::BuiltInLocalInvocationIndex: return "LocalInvocationIndex";
    case spv::BuiltInSubgroupId: return "SubgroupId";
    case spv::BuiltInSubgroupLocalInvocationId: return "SubgroupLocalInvocationId";
    case spv::BuiltInSubgroupEqMask: return "SubgroupEqMask";
    case spv::BuiltInSubgroupGeMask: return "SubgroupGeMask";
    case spv::BuiltInSubgroupGtMask: return "SubgroupGtMask";
    case spv::BuiltInSubgroupLeMask: return "SubgroupLeMask";
    case spv::BuiltInSubgroupLtMask: return "SubgroupLtMask";
    default: return std::to_string(builtin);
    }
}

bool PerInvocationResult(spv::Op op) {
    const auto raw = static_cast<std::uint32_t>(op);
    if (raw >= spv::OpAtomicExchange && raw <= spv::OpAtomicXor) return true;
    if (raw >= spv::OpGroupAll && raw <= spv::OpGroupSMax) return true;
    if (raw >= spv::OpGroupNonUniformElect && raw <= spv::OpGroupNonUniformQuadSwap) return true;
    switch (op) {
    case spv::OpAtomicFlagTestAndSet:
    case spv::OpAtomicFMinEXT:
    case spv::OpAtomicFMaxEXT:
    case spv::OpAtomicFAddEXT:
    case spv::OpSubgroupBallotKHR:
    case spv::OpSubgroupFirstInvocationKHR:
    case spv::OpSubgroupAllKHR:
    case spv::OpSubgroupAnyKHR:
    case spv::OpSubgroupAllEqualKHR:
    case spv::OpSubgroupReadInvocationKHR:
    case spv::OpGroupNonUniformRotateKHR:
        return true;
    default:
        return false;
    }
}

bool PrivateStorage(std::uint32_t storageClass) {
    return storageClass == spv::StorageClassFunction || storageClass == spv::StorageClassPrivate;
}

std::uint32_t MemoryClass(std::uint32_t storageClass) {
    switch (storageClass) {
    case spv::StorageClassUniform:
    case spv::StorageClassPhysicalStorageBuffer:
        return spv::StorageClassStorageBuffer;
    default:
        return storageClass;
    }
}

bool AtomicWrite(spv::Op op) {
    const auto raw = static_cast<std::uint32_t>(op);
    return (raw >= spv::OpAtomicExchange && raw <= spv::OpAtomicXor) || op == spv::OpAtomicFlagTestAndSet || op == spv::OpAtomicFMinEXT || op == spv::OpAtomicFMaxEXT ||
        op == spv::OpAtomicFAddEXT;
}

bool ImageRead(spv::Op op) {
    return op == spv::OpImageRead || op == spv::OpImageFetch || op == spv::OpImageSparseRead || op == spv::OpImageSparseFetch;
}

class Analysis {
public:
    Analysis(const Module& module, std::span<const std::uint32_t> snapshotVariables, std::span<const std::uint32_t> scalarLoadResults, bool barrierStores, bool unreachableExits) : module(module), barrierStores(barrierStores), unreachableExits(unreachableExits), types(module.idLimit), barriers(module.idLimit), nonUniform(module.idLimit), storedNonUniform(module.idLimit), snapshots(module.idLimit), scalarLoads(module.idLimit), varyingFunctions(module.idLimit), roots(module.idLimit), storedWhy(module.idLimit), decidedBy(module.idLimit), labelSlots(module.idLimit), chainSlots(module.idLimit) {
        rootTable.push_back({});
        for (const auto variable : snapshotVariables) {
            if (module.nonWritable.Contains(variable)) snapshots.Insert(variable);
        }
        for (const auto result : scalarLoadResults) scalarLoads.Insert(result);
        for (const auto& function : module.functions) {
            for (const auto& block : function.blocks) {
                for (const auto& instruction : block.body) {
                    const auto op = Opcode(instruction);
                    if (op == spv::OpControlBarrier) barriers.Insert(function.id);
                    bool hasResult = false;
                    bool hasType = false;
                    spv::HasResultAndType(op, &hasResult, &hasType);
                    if (hasResult && hasType && instruction.size() > 2u) types[instruction[2]] = instruction[1];
                }
            }
        }
        for (const auto& function : module.functions) {
            for (const auto& block : function.blocks) {
                for (const auto& instruction : block.body) {
                    const auto pointer = WrittenPointer(instruction);
                    if (pointer != 0u) written.insert(ClassOf(pointer));
                    if (Opcode(instruction) == spv::OpImageWrite) written.insert(spv::StorageClassImage);
                }
            }
        }
        writtenUnknown = written.contains(UnknownClass);
        for (bool changed = true; changed;) {
            changed = false;
            for (const auto& function : module.functions) {
                if (barriers.Contains(function.id)) continue;
                for (const auto& block : function.blocks) {
                    for (const auto& instruction : block.body) {
                        if (Opcode(instruction) == spv::OpFunctionCall && instruction.size() > 3u && barriers.Contains(instruction[3]) && barriers.Insert(function.id)) changed = true;
                    }
                }
            }
        }
    }

    std::optional<std::string> Run() {
        if (barriers.Size() == 0u) return std::nullopt;
        std::vector<Flow> flows;
        flows.reserve(module.functions.size());
        for (std::size_t index = 0u; index < module.functions.size(); ++index) flows.push_back(BuildFlow(module.functions[index], index));
        for (;;) {
            const auto before = Size();
            report.reset();
            for (std::size_t index = 0u; index < module.functions.size(); ++index) Visit(module.functions[index], flows[index], index);
            if (Size() == before) return report;
        }
    }

private:
    enum class RootKind : std::uint8_t {
        Unknown,
        Parameter,
        Builtin,
        Stored,
        Input,
        Unfenced,
        AtomicLoad,
        Phi,
        Call,
        PerInvocation,
        ImageRead,
    };

    enum class WhyKind : std::uint8_t {
        None,
        Value,
        Pointer,
        Divergent,
    };

    struct Why {
        WhyKind kind = WhyKind::None;
        std::uint32_t id = 0u;
        std::uint32_t root = 0u;
    };

    struct Root {
        RootKind kind = RootKind::Unknown;
        std::uint32_t id = 0u;
        Why why;
    };

    struct LabelSlot {
        std::size_t function = 0u;
        std::uint32_t local = 0u;
    };

    struct ChainSlot {
        std::uint64_t visit = 0u;
        std::uint32_t base = 0u;
    };

    struct Flow {
        std::vector<std::uint32_t> labels;
        std::vector<const Block*> blocks;
        std::vector<std::vector<std::uint32_t>> successors;
        std::vector<std::uint8_t> hasSuccessors;
        std::vector<std::uint32_t> order;
        std::vector<std::size_t> index;
        std::vector<std::uint32_t> idom;
        std::vector<std::vector<std::uint32_t>> children;
        std::vector<std::uint8_t> fencedEntry;
        std::vector<std::pair<std::uint32_t, std::uint32_t>> chains;
    };

    static std::uint32_t WrittenPointer(const Instruction& instruction) {
        const auto op = Opcode(instruction);
        if ((op == spv::OpStore || op == spv::OpAtomicStore || op == spv::OpAtomicFlagClear || op == spv::OpCopyMemory) && instruction.size() > 1u) return instruction[1];
        if (AtomicWrite(op) && instruction.size() > 3u) return instruction[3];
        return 0u;
    }

    std::uint32_t ClassOf(std::uint32_t pointer) const {
        if (const auto* variable = module.storageClasses.Find(pointer)) return MemoryClass(*variable);
        const auto* type = types.Find(pointer);
        if (type == nullptr) return UnknownClass;
        const auto* storage = module.pointerClasses.Find(*type);
        return storage == nullptr ? UnknownClass : MemoryClass(*storage);
    }

    bool Written(std::uint32_t storageClass) const {
        return writtenUnknown || written.contains(storageClass);
    }

    bool Fence(const Instruction& instruction) const {
        if (Opcode(instruction) != spv::OpControlBarrier || instruction.size() < 4u) return false;
        const auto* scope = module.constants.Find(instruction[1]);
        const auto* semantics = module.constants.Find(instruction[3]);
        return scope != nullptr && semantics != nullptr && *scope <= spv::ScopeWorkgroup && (*semantics & spv::MemorySemanticsWorkgroupMemoryMask) != 0u;
    }

    bool WorkgroupBarrier(const Instruction& instruction) const {
        if (Opcode(instruction) != spv::OpControlBarrier || instruction.size() < 4u) return false;
        const auto* scope = module.constants.Find(instruction[1]);
        return scope != nullptr && *scope <= spv::ScopeWorkgroup;
    }

    bool Fenced(bool fenced, const Instruction& instruction) const {
        if (Fence(instruction)) return true;
        if (Opcode(instruction) == spv::OpFunctionCall) return false;
        const auto pointer = WrittenPointer(instruction);
        if (pointer == 0u) return fenced;
        const auto storageClass = ClassOf(pointer);
        return fenced && storageClass != spv::StorageClassWorkgroup && storageClass != UnknownClass;
    }

    bool Racy(std::uint32_t pointer, bool fenced) const {
        const auto storageClass = ClassOf(pointer);
        if (storageClass != UnknownClass && (PrivateStorage(storageClass) || storageClass == spv::StorageClassInput)) return false;
        if (!Written(storageClass)) return false;
        return !fenced || storageClass != spv::StorageClassWorkgroup;
    }

    void FenceEntries(const Function& function, Flow& flow) const {
        const auto count = flow.labels.size();
        std::vector<std::vector<std::uint32_t>> predecessors(count);
        for (const auto node : flow.order) {
            for (const auto successor : flow.successors[node]) predecessors[successor].push_back(node);
        }
        std::vector<std::uint8_t> exits(count, 1u);
        std::vector<std::array<std::uint8_t, 2>> leaves(count);
        for (const auto node : flow.order) {
            if (flow.blocks[node] == nullptr) throw std::out_of_range("SPIR-V branch target is not a block of its function");
            for (std::uint8_t entered = 0u; entered < 2u; ++entered) {
                bool fenced = entered != 0u;
                for (const auto& instruction : flow.blocks[node]->body) fenced = Fenced(fenced, instruction);
                leaves[node][entered] = fenced ? 1u : 0u;
            }
        }
        flow.fencedEntry.assign(count, 0u);
        const auto root = Local(function.blocks.front().label);
        for (bool changed = true; changed;) {
            changed = false;
            for (const auto node : flow.order) {
                bool fenced = node != root;
                for (const auto predecessor : predecessors[node]) fenced = fenced && exits[predecessor] != 0u;
                flow.fencedEntry[node] = fenced ? 1u : 0u;
                const auto leaving = leaves[node][fenced ? 1u : 0u];
                if (exits[node] != leaving) {
                    exits[node] = leaving;
                    changed = true;
                }
            }
        }
    }

    std::size_t Size() const {
        return nonUniform.Size() + storedNonUniform.Size() + varyingFunctions.Size();
    }

    bool NonUniform(std::uint32_t id) const {
        return nonUniform.Contains(id);
    }

    std::uint32_t RootIndexOf(std::uint32_t id) const {
        const auto* found = roots.Find(id);
        return found != nullptr ? *found : 0u;
    }

    std::uint32_t AddRoot(RootKind kind, std::uint32_t id, const Why& why) {
        rootTable.push_back({kind, id, why});
        return static_cast<std::uint32_t>(rootTable.size() - 1u);
    }

    std::uint32_t AddRoot(RootKind kind, std::uint32_t id) {
        return AddRoot(kind, id, Why{});
    }

    std::string WhyText(const Why& why) const {
        switch (why.kind) {
        case WhyKind::Value: return "is stored %" + std::to_string(why.id) + ", which comes from " + RootText(why.root);
        case WhyKind::Pointer: return "is stored through a per-invocation pointer";
        case WhyKind::Divergent: return "is stored in divergent flow in block %" + std::to_string(why.id);
        default: return "is stored a per-invocation value or in divergent flow";
        }
    }

    std::string RootText(std::uint32_t index) const {
        const Root& root = rootTable[index];
        switch (root.kind) {
        case RootKind::Parameter: return "a parameter of function %" + std::to_string(root.id);
        case RootKind::Builtin: return "a load of the " + BuiltinName(root.id) + " built-in";
        case RootKind::Stored: return "a load of %" + std::to_string(root.id) + ", which " + WhyText(root.why);
        case RootKind::Input: return "a load of the Input variable %" + std::to_string(root.id);
        case RootKind::Unfenced: return "a load of %" + std::to_string(root.id) + ", memory the shader writes, with no barrier before the load";
        case RootKind::AtomicLoad: return "an atomic load of memory the shader writes, with no barrier before it";
        case RootKind::Phi: return "a phi of block %" + std::to_string(root.id) + ", where divergent flow merges";
        case RootKind::Call: return "a call to function %" + std::to_string(root.id) + ", which computes a per-invocation value";
        case RootKind::PerInvocation: return "an atomic or subgroup instruction (opcode " + std::to_string(root.id) + ")";
        case RootKind::ImageRead: return "a read of an image the shader writes";
        default: return "a per-invocation value";
        }
    }

    std::string RootOf(std::uint32_t id) const {
        return RootText(RootIndexOf(id));
    }

    static std::vector<std::uint32_t> Successors(const Block& block) {
        if (block.body.empty()) return {};
        const auto& terminator = block.body.back();
        switch (Opcode(terminator)) {
        case spv::OpBranch: return {terminator.at(1)};
        case spv::OpBranchConditional: return {terminator.at(2), terminator.at(3)};
        case spv::OpSwitch: {
            std::vector<std::uint32_t> targets{terminator.at(2)};
            for (std::size_t operand = 4u; operand < terminator.size(); operand += 2u) targets.push_back(terminator[operand]);
            return targets;
        }
        default: return {};
        }
    }

    std::uint32_t Local(std::uint32_t label) const {
        const auto* slot = labelSlots.Find(label);
        return slot != nullptr && slot->function == activeFunction ? slot->local : NoLabel;
    }

    std::uint32_t Number(Flow& flow, std::uint32_t label) {
        if (const auto local = Local(label); local != NoLabel) return local;
        const auto local = static_cast<std::uint32_t>(flow.labels.size());
        flow.labels.push_back(label);
        labelSlots[label] = {activeFunction, local};
        return local;
    }

    void Activate(const Flow& flow, std::size_t functionIndex) {
        activeFunction = functionIndex + 1u;
        for (std::size_t local = 0u; local < flow.labels.size(); ++local) labelSlots[flow.labels[local]] = {activeFunction, static_cast<std::uint32_t>(local)};
        ++activeVisit;
        for (const auto& [pointer, base] : flow.chains) chainSlots[pointer] = {activeVisit, base};
    }

    Flow BuildFlow(const Function& function, std::size_t functionIndex) {
        Flow flow;
        activeFunction = functionIndex + 1u;
        std::vector<std::pair<std::uint32_t, const Block*>> defined;
        defined.reserve(function.blocks.size());
        for (const auto& block : function.blocks) defined.emplace_back(Number(flow, block.label), &block);
        for (const auto& [local, block] : defined) {
            std::vector<std::uint32_t> targets;
            for (const auto target : Successors(*block)) targets.push_back(Number(flow, target));
            const auto& body = block->body;
            if (body.size() >= 2u) {
                const auto& mergeInstruction = body[body.size() - 2u];
                const auto mergeOp = Opcode(mergeInstruction);
                if (mergeOp == spv::OpSelectionMerge || mergeOp == spv::OpLoopMerge) {
                    if (mergeInstruction.size() > 1u) Number(flow, mergeInstruction[1]);
                    if (mergeOp == spv::OpLoopMerge && mergeInstruction.size() > 2u) Number(flow, mergeInstruction[2]);
                }
            }
            for (const auto& instruction : body) {
                const auto op = Opcode(instruction);
                if ((op == spv::OpAccessChain || op == spv::OpInBoundsAccessChain || op == spv::OpPtrAccessChain) && instruction.size() > 3u) flow.chains.emplace_back(instruction[2], instruction[3]);
            }
            const auto known = flow.labels.size();
            if (flow.blocks.size() < known) {
                flow.blocks.resize(known, nullptr);
                flow.successors.resize(known);
                flow.hasSuccessors.resize(known, 0u);
            }
            flow.blocks[local] = block;
            flow.successors[local] = std::move(targets);
            flow.hasSuccessors[local] = 1u;
        }
        const auto count = flow.labels.size();
        flow.blocks.resize(count, nullptr);
        flow.successors.resize(count);
        flow.hasSuccessors.resize(count, 0u);
        flow.index.assign(count, 0u);
        flow.idom.assign(count, NoLabel);
        flow.children.resize(count);
        if (function.blocks.empty()) return flow;
        const auto root = Local(function.blocks.front().label);
        std::vector<std::uint32_t> postorder;
        std::vector<std::uint8_t> seen(count, 0u);
        seen[root] = 1u;
        std::vector<std::pair<std::uint32_t, std::size_t>> stack{{root, 0u}};
        while (!stack.empty()) {
            auto& [node, next] = stack.back();
            flow.hasSuccessors[node] = 1u;
            const auto& successors = flow.successors[node];
            if (next == successors.size()) {
                postorder.push_back(node);
                stack.pop_back();
                continue;
            }
            const auto successor = successors[next++];
            if (seen[successor] == 0u) {
                seen[successor] = 1u;
                stack.emplace_back(successor, 0u);
            }
        }
        flow.order.assign(postorder.rbegin(), postorder.rend());
        for (std::size_t position = 0u; position < flow.order.size(); ++position) flow.index[flow.order[position]] = position;
        std::vector<std::vector<std::uint32_t>> predecessors(count);
        for (const auto node : flow.order) {
            for (const auto successor : flow.successors[node]) predecessors[successor].push_back(node);
        }
        flow.idom[root] = root;
        const auto intersect = [&](std::uint32_t left, std::uint32_t right) {
            while (left != right) {
                while (flow.index[left] > flow.index[right]) left = flow.idom[left];
                while (flow.index[right] > flow.index[left]) right = flow.idom[right];
            }
            return left;
        };
        for (bool changed = true; changed;) {
            changed = false;
            for (std::size_t position = 1u; position < flow.order.size(); ++position) {
                const auto node = flow.order[position];
                std::uint32_t dominator = NoLabel;
                for (const auto predecessor : predecessors[node]) {
                    if (flow.idom[predecessor] == NoLabel) continue;
                    dominator = dominator == NoLabel ? predecessor : intersect(predecessor, dominator);
                }
                if (dominator != NoLabel && flow.idom[node] != dominator) {
                    flow.idom[node] = dominator;
                    changed = true;
                }
            }
        }
        for (const auto node : flow.order) {
            if (node != root) flow.children[flow.idom[node]].push_back(node);
        }
        FenceEntries(function, flow);
        return flow;
    }

    bool Exits(spv::Op op) const {
        return op == spv::OpReturn || op == spv::OpReturnValue || op == spv::OpKill || op == spv::OpTerminateInvocation || (unreachableExits && op == spv::OpUnreachable);
    }

    static std::vector<std::uint32_t> Reachable(const Flow& flow, std::uint32_t from) {
        std::vector<std::uint32_t> blocks;
        std::vector<std::uint8_t> seen(flow.labels.size(), 0u);
        seen[from] = 1u;
        std::vector<std::uint32_t> pending{from};
        while (!pending.empty()) {
            const auto node = pending.back();
            pending.pop_back();
            blocks.push_back(node);
            if (flow.hasSuccessors[node] == 0u) continue;
            for (const auto successor : flow.successors[node]) {
                if (seen[successor] != 0u) continue;
                seen[successor] = 1u;
                pending.push_back(successor);
            }
        }
        return blocks;
    }

    static std::vector<std::uint32_t> Construct(const Flow& flow, std::uint32_t header, std::uint32_t merge) {
        std::vector<std::uint32_t> blocks;
        std::vector<std::uint32_t> pending = flow.children[header];
        while (!pending.empty()) {
            const auto node = pending.back();
            pending.pop_back();
            if (node == merge) continue;
            blocks.push_back(node);
            pending.insert(pending.end(), flow.children[node].begin(), flow.children[node].end());
        }
        return blocks;
    }

    std::uint32_t BaseVariable(std::uint32_t pointer) const {
        for (std::size_t depth = 0u; depth < 64u; ++depth) {
            const auto* found = chainSlots.Find(pointer);
            if (found == nullptr || found->visit != activeVisit) break;
            pointer = found->base;
        }
        return pointer;
    }

    void Visit(const Function& function, const Flow& flow, std::size_t functionIndex) {
        if (function.blocks.empty()) return;
        Activate(flow, functionIndex);
        for (const auto parameter : function.parameters) {
            nonUniform.Insert(parameter);
            if (!roots.Contains(parameter)) roots[parameter] = AddRoot(RootKind::Parameter, function.id);
        }
        const auto count = flow.labels.size();
        std::vector<std::uint8_t> divergent(count, 0u);
        std::vector<std::uint8_t> divergentMerges(count, 0u);
        std::vector<std::uint32_t> inside(count, 0u);
        std::uint32_t insideMark = 0u;
        const auto contains = [](const std::vector<std::uint32_t>& successors, std::uint32_t target) { return std::find(successors.begin(), successors.end(), target) != successors.end(); };
        for (auto position = flow.order.size(); position-- > 0u;) {
            const auto header = flow.order[position];
            const auto& body = flow.blocks[header]->body;
            if (body.size() < 2u) continue;
            const auto& mergeInstruction = body[body.size() - 2u];
            const auto mergeOp = Opcode(mergeInstruction);
            if (mergeOp != spv::OpSelectionMerge && mergeOp != spv::OpLoopMerge) continue;
            const auto merge = Local(mergeInstruction.at(1));
            const auto& terminator = body.back();
            const auto terminatorOp = Opcode(terminator);
            bool split = (terminatorOp == spv::OpBranchConditional || terminatorOp == spv::OpSwitch) && NonUniform(terminator.at(1));
            std::pair<std::uint32_t, std::uint32_t> decider{flow.labels[header], split ? terminator.at(1) : 0u};
            const auto construct = Construct(flow, header, merge);
            if (mergeOp == spv::OpLoopMerge && !split) {
                for (const auto node : construct) {
                    if (!contains(flow.successors[node], merge)) continue;
                    const auto& exit = flow.blocks[node]->body.back();
                    const auto exitOp = Opcode(exit);
                    if (divergent[node] != 0u || ((exitOp == spv::OpBranchConditional || exitOp == spv::OpSwitch) && NonUniform(exit.at(1)))) {
                        split = true;
                        decider = {flow.labels[node], (exitOp == spv::OpBranchConditional || exitOp == spv::OpSwitch) && NonUniform(exit.at(1)) ? exit.at(1) : 0u};
                        break;
                    }
                }
            }
            if (!split) {
                const auto continueLabel = mergeOp == spv::OpLoopMerge ? mergeInstruction.at(2) : 0u;
                const auto continueTarget = continueLabel != 0u ? Local(continueLabel) : NoLabel;
                for (const auto node : construct) {
                    const auto& nodeBody = flow.blocks[node]->body;
                    if (nodeBody.empty()) continue;
                    const auto& exit = nodeBody.back();
                    const auto exitOp = Opcode(exit);
                    if ((exitOp != spv::OpBranchConditional && exitOp != spv::OpSwitch) || !NonUniform(exit.at(1))) continue;
                    if (nodeBody.size() >= 2u && (Opcode(nodeBody[nodeBody.size() - 2u]) == spv::OpSelectionMerge || Opcode(nodeBody[nodeBody.size() - 2u]) == spv::OpLoopMerge)) continue;
                    const auto& successors = flow.successors[node];
                    if (contains(successors, merge) || (continueTarget != NoLabel && contains(successors, continueTarget))) {
                        split = true;
                        decider = {flow.labels[node], exit.at(1)};
                        break;
                    }
                }
            }
            if (!split) continue;
            for (const auto node : construct) decidedBy.Insert(flow.labels[node], decider);
            if (mergeOp == spv::OpLoopMerge) decidedBy.Insert(flow.labels[header], decider);
            ++insideMark;
            for (const auto node : construct) {
                divergent[node] = 1u;
                inside[node] = insideMark;
            }
            if (mergeOp == spv::OpLoopMerge) divergent[header] = 1u;
            divergentMerges[merge] = 1u;
            bool exits = false;
            bool escapes = false;
            for (const auto node : construct) {
                exits = exits || (!flow.blocks[node]->body.empty() && Exits(Opcode(flow.blocks[node]->body.back())));
                for (const auto successor : flow.successors[node]) escapes = escapes || (successor != merge && successor != header && inside[successor] != insideMark);
            }
            if (exits) {
                for (const auto node : Reachable(flow, merge)) divergent[node] = 1u;
            } else if (escapes) {
                divergent[merge] = 1u;
                for (const auto node : Construct(flow, merge, Local(0u))) divergent[node] = 1u;
            }
        }
        for (const auto block : flow.order) {
            const auto label = flow.labels[block];
            const bool inDivergentFlow = divergent[block] != 0u;
            bool fenced = flow.fencedEntry[block] != 0u;
            bool synchronized = false;
            for (const auto& instruction : flow.blocks[block]->body) {
                const auto op = Opcode(instruction);
                const bool fencedBefore = fenced;
                const bool synchronizedBefore = synchronized;
                fenced = Fenced(fenced, instruction);
                synchronized = synchronized || WorkgroupBarrier(instruction);
                if (op == spv::OpStore && instruction.size() >= 3u) {
                    const auto variable = BaseVariable(instruction[1]);
                    const auto* storage = module.storageClasses.Find(variable);
                    const bool joint = barrierStores && synchronizedBefore;
                    if (storage != nullptr && PrivateStorage(*storage) && ((inDivergentFlow && !joint) || NonUniform(instruction[1]) || NonUniform(instruction[2]))) {
                        storedNonUniform.Insert(variable);
                        if (!storedWhy.Contains(variable)) {
                            if (NonUniform(instruction[2])) storedWhy[variable] = {WhyKind::Value, instruction[2], RootIndexOf(instruction[2])};
                            else if (NonUniform(instruction[1])) storedWhy[variable] = {WhyKind::Pointer, 0u, 0u};
                            else storedWhy[variable] = {WhyKind::Divergent, label, 0u};
                        }
                    }
                    continue;
                }
                if (inDivergentFlow && !report && (op == spv::OpControlBarrier || (op == spv::OpFunctionCall && instruction.size() > 3u && barriers.Contains(instruction[3])))) {
                    report = std::string(op == spv::OpControlBarrier ? "an OpControlBarrier" : "a call reaching an OpControlBarrier") + " in block %" + std::to_string(label) + " of function %" + std::to_string(function.id) + " sits in control flow a per-invocation value decides";
                    if (const auto* found = decidedBy.Find(label)) {
                        const auto [branch, condition] = *found;
                        *report += condition != 0u ? "; the branch at the end of block %" + std::to_string(branch) + " on %" + std::to_string(condition) + " decides it, and %" + std::to_string(condition) + " comes from " + RootOf(condition)
                                                   : "; an exit at the end of block %" + std::to_string(branch) + " leaves from divergent flow";
                    }
                }
                const auto result = Result(instruction);
                if (result == 0u || NonUniform(result)) continue;
                bool varying = false;
                std::uint32_t root = 0u;
                const auto inherit = [&](std::uint32_t operand) {
                    if (varying || !NonUniform(operand)) return;
                    varying = true;
                    root = RootIndexOf(operand);
                };
                switch (op) {
                case spv::OpLoad: {
                    const auto variable = BaseVariable(instruction.at(3));
                    const auto* builtin = module.builtins.Find(variable);
                    const auto* storage = module.storageClasses.Find(variable);
                    inherit(instruction[3]);
                    if (varying) break;
                    varying = true;
                    if (builtin != nullptr && VaryingBuiltin(*builtin)) root = AddRoot(RootKind::Builtin, *builtin);
                    else if (storedNonUniform.Contains(variable)) {
                        const auto* why = storedWhy.Find(variable);
                        root = AddRoot(RootKind::Stored, variable, why != nullptr ? *why : Why{});
                    }
                    else if (storage != nullptr && *storage == spv::StorageClassInput && builtin == nullptr) root = AddRoot(RootKind::Input, variable);
                    else if (!snapshots.Contains(variable) && !scalarLoads.Contains(result) && Racy(instruction[3], fencedBefore)) root = AddRoot(RootKind::Unfenced, variable);
                    else varying = false;
                    break;
                }
                case spv::OpAtomicLoad:
                    inherit(instruction.at(3));
                    if (!varying && Racy(instruction[3], fencedBefore)) {
                        varying = true;
                        root = AddRoot(RootKind::AtomicLoad, 0u);
                    }
                    break;
                case spv::OpPhi:
                    if (inDivergentFlow || divergentMerges[block] != 0u) {
                        varying = true;
                        root = AddRoot(RootKind::Phi, label);
                    }
                    for (std::size_t operand = 3u; operand < instruction.size(); operand += 2u) inherit(instruction[operand]);
                    break;
                case spv::OpFunctionCall:
                    if (instruction.size() > 3u && varyingFunctions.Contains(instruction[3]) && !scalarLoads.Contains(result)) {
                        varying = true;
                        root = AddRoot(RootKind::Call, instruction[3]);
                    }
                    for (std::size_t operand = 4u; operand < instruction.size(); ++operand) inherit(instruction[operand]);
                    break;
                default:
                    if (PerInvocationResult(op)) {
                        varying = true;
                        root = AddRoot(RootKind::PerInvocation, static_cast<std::uint32_t>(op));
                    } else if (ImageRead(op) && Written(spv::StorageClassImage)) {
                        varying = true;
                        root = AddRoot(RootKind::ImageRead, 0u);
                    }
                    if (!varying) VisitIdOperands(instruction, 1u, [&](std::size_t operand) { inherit(instruction[operand]); });
                    break;
                }
                if (!varying) continue;
                nonUniform.Insert(result);
                roots.Insert(result, root);
                if (op != spv::OpFunctionCall) varyingFunctions.Insert(function.id);
            }
        }
    }

    static constexpr std::uint32_t UnknownClass = 0xffffffffu;

    const Module& module;
    bool barrierStores;
    bool unreachableExits = true;
    bool writtenUnknown = false;
    IdMap<std::uint32_t> types;
    std::unordered_set<std::uint32_t> written;
    IdSet barriers;
    IdSet nonUniform;
    IdSet storedNonUniform;
    IdSet snapshots;
    IdSet scalarLoads;
    IdSet varyingFunctions;
    IdMap<std::uint32_t> roots;
    std::vector<Root> rootTable;
    IdMap<Why> storedWhy;
    IdMap<std::pair<std::uint32_t, std::uint32_t>> decidedBy;
    IdMap<LabelSlot> labelSlots;
    IdMap<ChainSlot> chainSlots;
    std::size_t activeFunction = 0u;
    std::uint64_t activeVisit = 0u;
    std::optional<std::string> report;
};

}

bool SpannedSnapshotLoadsEnabled(const char* optOut) {
    return optOut == nullptr;
}

bool SpannedStoreProofEnabled(const char* optOut) {
    return optOut == nullptr;
}

bool SpannedScalarLoadsEnabled(const char* optOut) {
    return optOut == nullptr;
}

std::optional<std::string> SpannedBarrierInDivergentFlow(std::span<const std::uint32_t> words, std::span<const std::uint32_t> snapshotVariables, std::span<const std::uint32_t> scalarLoadResults, bool barrierStores, bool unreachableExits) {
    bool barrier = false;
    for (std::size_t cursor = 5u; !barrier && cursor < words.size(); cursor += std::max(words[cursor] >> 16u, 1u)) barrier = (words[cursor] & 0xffffu) == spv::OpControlBarrier;
    if (!barrier) return std::nullopt;
    const auto module = Parse(words);
    return Analysis(module, snapshotVariables, scalarLoadResults, barrierStores, unreachableExits).Run();
}

std::optional<std::string> SpannedUnreachableOutsideSpecializedSwitch(std::span<const std::uint32_t> words) {
    const auto module = Parse(words);
    for (const auto& function : module.functions) {
        std::unordered_set<std::uint32_t> defaults;
        std::unordered_set<std::uint32_t> others;
        for (const auto& block : function.blocks) {
            if (block.body.empty()) continue;
            const auto& terminator = block.body.back();
            const auto op = Opcode(terminator);
            if (op == spv::OpBranch && terminator.size() >= 2u) others.insert(terminator[1]);
            if (op == spv::OpBranchConditional && terminator.size() >= 4u) others.insert({terminator[2], terminator[3]});
            if (op != spv::OpSwitch || terminator.size() < 3u) continue;
            (module.specConstants.Contains(terminator[1]) ? defaults : others).insert(terminator[2]);
            for (std::size_t operand = 4u; operand < terminator.size(); operand += 2u) others.insert(terminator[operand]);
        }
        for (const auto& block : function.blocks) {
            if (block.body.empty() || Opcode(block.body.back()) != spv::OpUnreachable) continue;
            if (defaults.contains(block.label) && !others.contains(block.label)) continue;
            return "the OpUnreachable in block %" + std::to_string(block.label) + " of function %" + std::to_string(function.id) + " is not the default of a switch on a specialization constant";
        }
    }
    return std::nullopt;
}

}
