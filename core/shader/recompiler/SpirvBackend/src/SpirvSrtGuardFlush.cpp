#include "SpirvBackend/SpirvSrtGuardFlush.hpp"
#include <spirv/unified1/spirv.hpp>
#include <cstddef>
#include <initializer_list>
#include <stdexcept>
#include <utility>

namespace ShaderRecompiler {

void FlushSrtGuardRecordAtReturns(const SpirvSrtGuardFlush& flush, std::uint32_t entryFunction, std::vector<std::uint32_t>& words) {
    if (flush.variable == 0u || words.size() < 5u) return;
    std::vector<std::uint32_t> out(words.begin(), words.begin() + 5);
    out.reserve(words.size());
    auto bound = words[3];
    bool inEntry = false;
    bool sawEntry = false;
    const auto emit = [&](std::initializer_list<std::uint32_t> instruction) {
        out.push_back(static_cast<std::uint32_t>(instruction.size()) << 16u | *instruction.begin());
        out.insert(out.end(), instruction.begin() + 1, instruction.end());
    };
    for (std::size_t cursor = 5u; cursor < words.size();) {
        const auto count = words[cursor] >> 16u;
        const auto op = words[cursor] & 0xffffu;
        if (count == 0u || count > words.size() - cursor) throw std::runtime_error("malformed SPIR-V while flushing the guarded SRT record");
        if (op == spv::OpFunction) {
            if (count < 5u) throw std::runtime_error("malformed OpFunction while flushing the guarded SRT record");
            inEntry = words[cursor + 2u] == entryFunction;
            sawEntry = sawEntry || inEntry;
        } else if (op == spv::OpFunctionEnd) {
            inEntry = false;
        } else if (inEntry && op == spv::OpReturnValue) {
            throw std::runtime_error("the entry point returns a value, so the guarded SRT record has no return to flush at");
        } else if (inEntry && op == spv::OpReturn) {
            const auto value = bound++;
            const auto recorded = bound++;
            const auto record = bound++;
            const auto merge = bound++;
            const auto pointer = bound++;
            const auto exchanged = bound++;
            emit({spv::OpLoad, flush.u32, value, flush.variable});
            emit({spv::OpINotEqual, flush.boolean, recorded, value, flush.zero});
            emit({spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone});
            emit({spv::OpBranchConditional, recorded, record, merge});
            emit({spv::OpLabel, record});
            emit({spv::OpAccessChain, flush.pointerType, pointer, flush.faultBuffer, flush.zero, flush.word});
            emit({spv::OpAtomicCompareExchange, flush.u32, exchanged, pointer, flush.scope, flush.relaxed, flush.relaxed, value, flush.zero});
            emit({spv::OpBranch, merge});
            emit({spv::OpLabel, merge});
        }
        out.insert(out.end(), words.begin() + static_cast<std::ptrdiff_t>(cursor), words.begin() + static_cast<std::ptrdiff_t>(cursor + count));
        cursor += count;
    }
    if (!sawEntry) throw std::runtime_error("the module has no entry function to flush the guarded SRT record in");
    out[3] = bound;
    words = std::move(out);
}

}
