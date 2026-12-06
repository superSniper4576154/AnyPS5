#include "SpirvBackend/SpirvSrtGuardFlush.hpp"
#include <spirv/unified1/spirv.hpp>
#include <spirv-tools/libspirv.hpp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

namespace {

using ShaderRecompiler::FlushSrtGuardRecordAtReturns;
using ShaderRecompiler::SpirvSrtGuardFlush;

constexpr std::uint32_t Main = 20u;
constexpr std::uint32_t Helper = 90u;

const std::string Prefix = R"(OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %20 "main" %7 %11
OpExecutionMode %20 LocalSize 64 1 1
OpDecorate %8 ArrayStride 4
OpDecorate %9 Block
OpMemberDecorate %9 0 Offset 0
OpDecorate %11 DescriptorSet 0
OpDecorate %11 Binding 0
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%3 = OpTypeBool
%4 = OpTypeInt 32 0
%5 = OpConstant %4 0
%6 = OpTypePointer Private %4
%7 = OpVariable %6 Private %5
%8 = OpTypeRuntimeArray %4
%9 = OpTypeStruct %8
%10 = OpTypePointer StorageBuffer %9
%11 = OpVariable %10 StorageBuffer
%12 = OpTypePointer StorageBuffer %4
%13 = OpConstant %4 5
%14 = OpConstant %4 1
%15 = OpConstant %4 2
%90 = OpFunction %1 None %2
%91 = OpLabel
OpReturn
OpFunctionEnd
%20 = OpFunction %1 None %2
%21 = OpLabel
OpStore %7 %15
%24 = OpAccessChain %12 %11 %5 %5
%25 = OpLoad %4 %24
%26 = OpINotEqual %3 %25 %5
%27 = OpFunctionCall %1 %90
)";

const std::string Suffix = "OpFunctionEnd\n";

struct Case {
    const char* name;
    std::string body;
};

const Case Cases[] = {
    {"straight line", "OpReturn\n"},
    {"return inside a selection", R"(OpSelectionMerge %31 None
OpBranchConditional %26 %30 %31
%30 = OpLabel
OpReturn
%31 = OpLabel
OpReturn
)"},
    {"return in both arms of a selection", R"(OpSelectionMerge %32 None
OpBranchConditional %26 %30 %31
%30 = OpLabel
OpReturn
%31 = OpLabel
OpReturn
%32 = OpLabel
OpUnreachable
)"},
    {"return inside a loop body", R"(OpBranch %30
%30 = OpLabel
OpLoopMerge %33 %32 None
OpBranch %31
%31 = OpLabel
OpSelectionMerge %35 None
OpBranchConditional %26 %34 %35
%34 = OpLabel
OpReturn
%35 = OpLabel
OpBranch %32
%32 = OpLabel
OpBranchConditional %26 %30 %33
%33 = OpLabel
OpReturn
)"},
    {"return inside a nested loop", R"(OpBranch %30
%30 = OpLabel
OpLoopMerge %33 %32 None
OpBranch %40
%40 = OpLabel
OpLoopMerge %43 %42 None
OpBranch %41
%41 = OpLabel
OpSelectionMerge %45 None
OpBranchConditional %26 %44 %45
%44 = OpLabel
OpReturn
%45 = OpLabel
OpBranch %42
%42 = OpLabel
OpBranchConditional %26 %40 %43
%43 = OpLabel
OpBranch %32
%32 = OpLabel
OpBranchConditional %26 %30 %33
%33 = OpLabel
OpReturn
)"},
    {"return inside switch cases", R"(OpSelectionMerge %33 None
OpSwitch %25 %33 1 %30 2 %31 3 %32
%30 = OpLabel
OpReturn
%31 = OpLabel
OpBranch %33
%32 = OpLabel
OpSelectionMerge %35 None
OpBranchConditional %26 %34 %35
%34 = OpLabel
OpReturn
%35 = OpLabel
OpBranch %33
%33 = OpLabel
OpReturn
)"},
    {"several returns across constructs", R"(OpSelectionMerge %31 None
OpBranchConditional %26 %30 %31
%30 = OpLabel
OpReturn
%31 = OpLabel
OpBranch %40
%40 = OpLabel
OpLoopMerge %43 %42 None
OpBranch %41
%41 = OpLabel
OpSelectionMerge %50 None
OpSwitch %25 %50 4 %44
%44 = OpLabel
OpReturn
%50 = OpLabel
OpBranch %42
%42 = OpLabel
OpBranchConditional %26 %40 %43
%43 = OpLabel
OpSelectionMerge %46 None
OpBranchConditional %26 %45 %46
%45 = OpLabel
OpReturn
%46 = OpLabel
OpReturn
)"},
};

bool Validate(const std::vector<std::uint32_t>& words, spv_target_env environment, std::string& diagnostics) {
    spvtools::SpirvTools tools(environment);
    tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t& position, const char* message) {
        diagnostics += "word " + std::to_string(position.index) + ": " + (message != nullptr ? message : "") + "\n";
    });
    return tools.Validate(words);
}

struct Counts {
    std::size_t entryReturns = 0;
    std::size_t entryExchanges = 0;
    std::size_t helperReturns = 0;
    std::size_t helperExchanges = 0;
};

Counts Count(const std::vector<std::uint32_t>& words) {
    Counts counts;
    std::uint32_t function = 0;
    for (std::size_t cursor = 5u; cursor < words.size();) {
        const auto count = words[cursor] >> 16u;
        const auto op = words[cursor] & 0xffffu;
        if (op == spv::OpFunction) function = words[cursor + 2u];
        if (op == spv::OpReturn) ++(function == Main ? counts.entryReturns : counts.helperReturns);
        if (op == spv::OpAtomicCompareExchange) ++(function == Main ? counts.entryExchanges : counts.helperExchanges);
        cursor += count == 0u ? words.size() : count;
    }
    return counts;
}

SpirvSrtGuardFlush Flush() {
    SpirvSrtGuardFlush flush;
    flush.variable = 7u;
    flush.u32 = 4u;
    flush.boolean = 3u;
    flush.zero = 5u;
    flush.pointerType = 12u;
    flush.faultBuffer = 11u;
    flush.word = 13u;
    flush.scope = 14u;
    flush.relaxed = 5u;
    return flush;
}

bool Check(const Case& test) {
    spvtools::SpirvTools assembler(SPV_ENV_VULKAN_1_1_SPIRV_1_4);
    std::vector<std::uint32_t> words;
    if (!assembler.Assemble(Prefix + test.body + Suffix, &words, SPV_TEXT_TO_BINARY_OPTION_PRESERVE_NUMERIC_IDS)) {
        std::fprintf(stderr, "%s: the module does not assemble\n", test.name);
        return false;
    }
    std::string diagnostics;
    if (!Validate(words, SPV_ENV_VULKAN_1_3, diagnostics)) {
        std::fprintf(stderr, "%s: the module is invalid before the flush:\n%s", test.name, diagnostics.c_str());
        return false;
    }
    const auto before = Count(words);
    const auto bound = words[3];
    auto untouched = words;
    FlushSrtGuardRecordAtReturns(SpirvSrtGuardFlush {}, Main, untouched);
    if (untouched != words) {
        std::fprintf(stderr, "%s: a module without a deferred record changed\n", test.name);
        return false;
    }
    FlushSrtGuardRecordAtReturns(Flush(), Main, words);
    const auto after = Count(words);
    bool ok = true;
    for (const auto environment : {SPV_ENV_VULKAN_1_1_SPIRV_1_4, SPV_ENV_VULKAN_1_2, SPV_ENV_VULKAN_1_3}) {
        diagnostics.clear();
        if (!Validate(words, environment, diagnostics)) {
            std::fprintf(stderr, "%s: the flushed module fails spirv-val for %s:\n%s", test.name, spvTargetEnvDescription(environment), diagnostics.c_str());
            ok = false;
        }
    }
    if (after.entryReturns != before.entryReturns || after.entryExchanges != before.entryReturns || before.entryExchanges != 0u) {
        std::fprintf(stderr, "%s: %zu returns of the entry point got %zu records\n", test.name, after.entryReturns, after.entryExchanges);
        ok = false;
    }
    if (after.helperReturns != before.helperReturns || after.helperExchanges != 0u) {
        std::fprintf(stderr, "%s: a function other than the entry point got a record\n", test.name);
        ok = false;
    }
    if (words[3] != bound + 6u * static_cast<std::uint32_t>(before.entryReturns)) {
        std::fprintf(stderr, "%s: the id bound is %u, not %u\n", test.name, words[3], bound + 6u * static_cast<std::uint32_t>(before.entryReturns));
        ok = false;
    }
    std::fprintf(stderr, "%s: %zu returns, %s\n", test.name, before.entryReturns, ok ? "valid" : "FAILED");
    return ok;
}

}

int main() {
    try {
        bool ok = true;
        for (const auto& test : Cases) ok = Check(test) && ok;
        std::vector<std::uint32_t> missing;
        spvtools::SpirvTools assembler(SPV_ENV_VULKAN_1_1_SPIRV_1_4);
        if (!assembler.Assemble(Prefix + "OpReturn\n" + Suffix, &missing, SPV_TEXT_TO_BINARY_OPTION_PRESERVE_NUMERIC_IDS)) return EXIT_FAILURE;
        bool threw = false;
        try {
            FlushSrtGuardRecordAtReturns(Flush(), Helper + 100u, missing);
        } catch (const std::exception&) {
            threw = true;
        }
        if (!threw) {
            std::fprintf(stderr, "a module without the named entry function was flushed\n");
            ok = false;
        }
        return ok ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return EXIT_FAILURE;
    }
}
