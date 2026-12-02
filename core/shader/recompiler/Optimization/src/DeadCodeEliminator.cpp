#include "Optimization/DeadCodeEliminator.hpp"
#include <algorithm>
#include <cstddef>
#include <functional>
#include <queue>
#include <utility>
#include <vector>

namespace ShaderRecompiler {

namespace {

bool isRemovable(const IrValue* value) {
    return !value->HasUses() && value->Parent() != nullptr && !value->MayHaveSideEffects();
}

constexpr std::size_t SweepLookahead = 32;

void sweep(IrBlock& block, std::vector<IrValue*>& released) {
    auto& instructions = block.Instructions();
    auto it = instructions.end();
    auto ahead = it;
    for (std::size_t step = 0; step < SweepLookahead && ahead != instructions.begin(); ++step) PrefetchValue(*--ahead);
    while (it != instructions.begin()) {
        if (ahead != instructions.begin()) PrefetchValue(*--ahead);
        --it;
        IrValue* inst = *it;
        if (inst->HasUses() || inst->MayHaveSideEffects()) {
            continue;
        }
        for (IrValue* argument : inst->Arguments()) {
            if (argument != nullptr) released.push_back(argument);
        }
        inst->Invalidate();
        it = instructions.erase(it);
        inst->SetParent(nullptr);
    }
}

void sweepAll(std::span<IrBlock* const> blocks, std::vector<IrValue*>& released) {
    do {
        released.clear();
        for (auto blockIt = blocks.rbegin(); blockIt != blocks.rend(); ++blockIt) sweep(**blockIt, released);
    } while (std::any_of(released.begin(), released.end(), isRemovable));
}

void sweepReleased(std::span<IrBlock* const> blocks, std::vector<IrValue*>& released) {
    if (std::none_of(released.begin(), released.end(), isRemovable)) return;
    std::vector<std::pair<const IrBlock*, std::size_t>> positions;
    positions.reserve(blocks.size());
    std::size_t budget = 0;
    for (std::size_t index = 0; index < blocks.size(); ++index) {
        positions.emplace_back(blocks[index], index);
        budget += blocks[index]->Instructions().size();
    }
    std::sort(positions.begin(), positions.end(), [](const auto& left, const auto& right) { return std::less<const IrBlock*>{}(left.first, right.first); });
    std::vector<bool> queued(blocks.size());
    std::priority_queue<std::size_t> pending;
    const auto enqueue = [&] {
        for (const IrValue* value : released) {
            if (!isRemovable(value)) continue;
            const IrBlock* parent = value->Parent();
            const auto found = std::lower_bound(positions.begin(), positions.end(), parent, [](const auto& position, const IrBlock* block) { return std::less<const IrBlock*>{}(position.first, block); });
            if (found == positions.end() || found->first != parent || queued[found->second]) continue;
            queued[found->second] = true;
            pending.push(found->second);
        }
        released.clear();
    };
    enqueue();
    while (!pending.empty()) {
        const std::size_t index = pending.top();
        pending.pop();
        queued[index] = false;
        IrBlock& block = *blocks[index];
        const std::size_t size = block.Instructions().size();
        if (size > budget) {
            sweepAll(blocks, released);
            return;
        }
        budget -= size;
        sweep(block, released);
        enqueue();
    }
}

}

void DeadCodeEliminator::RemoveIdentities(std::span<IrBlock* const> blocks) const {
    for (IrBlock* block : blocks) {
        auto& instructions = block->Instructions();
        IrInstructionLookahead lookahead(instructions);
        for (auto it = instructions.begin(); it != instructions.end();) {
            lookahead.Advance();
            IrValue* inst = *it;
            if (inst->Opcode() != IrOpcode::Identity) {
                ++it;
                continue;
            }
            IrValue* replacement = inst->Argument(0);
            inst->ReplaceUsesWith(replacement, false);
            it = instructions.erase(it);
            inst->SetParent(nullptr);
        }
    }
}

void DeadCodeEliminator::RemoveIdentities(IrProgram& program) const {
    RemoveIdentities(program.BlockOrder());
}

void DeadCodeEliminator::Eliminate(std::span<IrBlock* const> blocks) const {
    std::vector<IrValue*> released;
    for (auto blockIt = blocks.rbegin(); blockIt != blocks.rend(); ++blockIt) sweep(**blockIt, released);
    sweepReleased(blocks, released);
}

void DeadCodeEliminator::EliminateReleased(IrProgram& program, std::vector<IrValue*>& released) const {
    sweepReleased(program.BlockOrder(), released);
}

void DeadCodeEliminator::Eliminate(IrProgram& program) const {
    Eliminate(program.BlockOrder());
}

}
