#include "prx/libc/include/HostThreadLocal.hpp"
#include "Recompiler.hpp"
#include "BdaAbi.hpp"
#include "RdnaDecoder/DiagnosticSink.hpp"
#include "StencilReplay.hpp"
#include <deque>
#include <limits>
#include <algorithm>
#include <charconv>
#include <array>
#include <cstring>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include "CacheKey.hpp"
#include "CompiledVariant.hpp"
#include "VertexInputSpecialization.hpp"
#include "FragmentOutputSpecialization.hpp"
#include "SpirvBackend/SpirvOutliner.hpp"
#include "SpirvBackend/SpirvRedundancy.hpp"
#include "SpirvBackend/SpirvRuntimeBuffer.hpp"
#include "SpirvBackend/SpirvSpecialization.hpp"
#include "RdnaDecoder/RdnaDescriptorFormat.hpp"
#include "ShaderDiskCache.hpp"
#include <filesystem>
#include <list>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <mutex>
#include <new>
#include <shared_mutex>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include "ControlFlow/include/ControlFlow/GraphBuilder.hpp"
#include "ControlFlow/include/ControlFlow/Structurizer.hpp"
#include "RdnaDecoder/include/RdnaDecoder/RdnaInstructionDecoder.hpp"
#include "IntermediateRepresentation/include/IntermediateRepresentation/IrProgram.hpp"
#include "Optimization/include/Optimization/BindingAllocator.hpp"
#include "Optimization/include/Optimization/ConstantFolder.hpp"
#include "Optimization/include/Optimization/DeadCodeEliminator.hpp"
#include "Optimization/include/Optimization/DenormalFlushEliminator.hpp"
#include "Optimization/include/Optimization/DescriptorBindingBuilder.hpp"
#include "Optimization/include/Optimization/HostInterpolationChecker.hpp"
#include "Optimization/include/Optimization/ImageOverwriteProof.hpp"
#include "Optimization/include/Optimization/MaskedSelectEliminator.hpp"
#include "Optimization/include/Optimization/NanPayloadEliminator.hpp"
#include "Optimization/include/Optimization/ReadLaneEliminator.hpp"
#include "Optimization/include/Optimization/GotoPhiRefiner.hpp"
#include "Optimization/include/Optimization/RedundantValueEliminator.hpp"
#include "Optimization/include/Optimization/RequestMemoryView.hpp"
#include "Optimization/include/Optimization/ResourceMaterializer.hpp"
#include "Optimization/ResourceProgram.hpp"
#include "Optimization/include/Optimization/NanFlagPruner.hpp"
#include "Optimization/include/Optimization/ResourceTracker.hpp"
#include "Optimization/include/Optimization/VectorWindowIndexNarrower.hpp"
#include "Optimization/include/Optimization/VectorWindowStoreEliminator.hpp"
#include "Optimization/include/Optimization/ShaderInfoCollector.hpp"
#include "Optimization/include/Optimization/SrtWalker.hpp"
#include "Optimization/include/Optimization/SsaBuilder.hpp"
#include "Optimization/include/Optimization/TessellationLowering.hpp"
#include "SpirvBackend/include/SpirvBackend/SpirvEmitter.hpp"
#if ANYPS5_ENABLE_SPIRV_TOOLS
#include "SpirvBackend/SpirvOptimizer.hpp"
#endif
#include "SpirvBackend/SpirvMemory/SpirvInputOutput.hpp"
#include "Translation/include/Translation/InstructionTranslator.hpp"
#include "Translation/include/Translation/ShaderInputInfoBuilder.hpp"
#include "RuntimeBufferDescriptors.hpp"
#include "RuntimeImageDescriptors.hpp"
#include <exception>
#include <stdexcept>
#include <string>
#include <ControlFlow/RequestSerializer.hpp>

namespace ShaderRecompiler {

namespace {

ShaderStageKind toShaderStageKind(ShaderStage stage) {
    switch (stage) {
    case ShaderStage::Compute:
        return ShaderStageKind::Compute;
    case ShaderStage::Vertex:
        return ShaderStageKind::Vertex;
    case ShaderStage::TessellationControl:
        return ShaderStageKind::TessellationControl;
    case ShaderStage::TessellationEvaluation:
        return ShaderStageKind::TessellationEvaluation;
    case ShaderStage::Fragment:
        return ShaderStageKind::Pixel;
    case ShaderStage::Local:
        return ShaderStageKind::Local;
    case ShaderStage::Mesh:
        return ShaderStageKind::Mesh;
    case ShaderStage::Geometry:
        break;
    }
    throw std::runtime_error("ShaderRecompiler::Recompile: unsupported shader stage");
}

}

ShaderRecompiler::RuntimeBufferDescriptors::Counters& ShaderRecompiler::RuntimeBufferDescriptors::Live() {
    static Counters counters;
    return counters;
}

std::filesystem::path ShaderCacheDirectory();

namespace {

struct SyncedProgramSet {
    std::shared_mutex mutex;
    std::unordered_set<std::uint64_t> addresses;
    bool loaded = false;
    std::atomic<bool> ready{false};
    std::atomic<bool> any{false};
    std::filesystem::path file;
};

SyncedProgramSet& syncedPrograms() {
    static auto* programs = new SyncedProgramSet();
    return *programs;
}

const char* fixedSyncedPrograms() {
    static const char* text = [] {
        const char* value = std::getenv("APS5_RUNTIME_BUFFER_SYNCED_PROGRAMS");
        return value != nullptr && *value != '\0' ? value : nullptr;
    }();
    return text;
}

void loadSyncedPrograms(SyncedProgramSet& programs) {
    if (programs.loaded) return;
    programs.loaded = true;
    struct Ready {
        SyncedProgramSet& programs;
        ~Ready() { programs.ready.store(true, std::memory_order_release); }
    } ready{programs};
    if (const char* fixed = fixedSyncedPrograms()) {
        const std::string_view text(fixed);
        std::size_t position = 0;
        while (position < text.size()) {
            const auto end = std::min(text.find(',', position), text.size());
            const auto item = text.substr(position, end - position);
            std::uint64_t address = 0;
            const auto [last, error] = std::from_chars(item.data(), item.data() + item.size(), address, 16);
            if (item.empty() || error != std::errc{} || last != item.data() + item.size()) throw std::runtime_error("ShaderRecompiler: APS5_RUNTIME_BUFFER_SYNCED_PROGRAMS must be comma-separated hex program addresses");
            programs.addresses.insert(address);
            position = end + 1;
        }
        programs.any.store(!programs.addresses.empty(), std::memory_order_release);
        return;
    }
    const auto directory = ShaderRecompiler::ShaderCacheDirectory();
    if (directory.empty()) return;
    programs.file = directory / "runtime-buffers-synced.txt";
    std::FILE* file = nullptr;
#ifdef _WIN32
    file = _wfopen(programs.file.c_str(), L"r");
#else
    file = std::fopen(programs.file.c_str(), "r");
#endif
    if (file == nullptr) return;
    unsigned long long address = 0;
    while (std::fscanf(file, "%llx", &address) == 1) programs.addresses.insert(static_cast<std::uint64_t>(address));
    std::fclose(file);
    programs.any.store(!programs.addresses.empty(), std::memory_order_release);
}

}

bool ShaderRecompiler::RuntimeBufferDescriptors::SyncedSelected(std::uint64_t codeAddress) {
    if (!SyncedRequested()) return false;
    auto& programs = syncedPrograms();
    if (!programs.ready.load(std::memory_order_acquire)) {
        std::unique_lock lock(programs.mutex);
        loadSyncedPrograms(programs);
    }
    if (!programs.any.load(std::memory_order_acquire)) return false;
    std::shared_lock lock(programs.mutex);
    return programs.addresses.contains(codeAddress);
}

bool ShaderRecompiler::RuntimeBufferDescriptors::SelectSynced(std::uint64_t codeAddress) {
    if (!SyncedRequested()) return false;
    auto& programs = syncedPrograms();
    if (fixedSyncedPrograms() != nullptr) return false;
    std::unique_lock lock(programs.mutex);
    loadSyncedPrograms(programs);
    if (!programs.addresses.insert(codeAddress).second) return false;
    programs.any.store(true, std::memory_order_release);
    if (!programs.file.empty()) {
        std::error_code error;
        std::filesystem::create_directories(programs.file.parent_path(), error);
        std::FILE* file = nullptr;
#ifdef _WIN32
        file = _wfopen(programs.file.c_str(), L"a");
#else
        file = std::fopen(programs.file.c_str(), "a");
#endif
        if (file != nullptr) {
            std::fprintf(file, "%llx\n", static_cast<unsigned long long>(codeAddress));
            std::fclose(file);
        }
    }
    return true;
}

std::uint64_t ShaderRecompiler::RuntimeBufferDescriptors::SyncedPrograms() {
    auto& programs = syncedPrograms();
    std::shared_lock lock(programs.mutex);
    return programs.addresses.size();
}

void ShaderRecompiler::RuntimeBufferDescriptors::ForgetSyncedForTest() {
    auto& programs = syncedPrograms();
    std::unique_lock lock(programs.mutex);
    programs.addresses.clear();
    programs.any.store(false, std::memory_order_release);
    programs.loaded = true;
    programs.ready.store(true, std::memory_order_release);
    programs.file.clear();
}

namespace {

bool MergedHullStage(const RecompileRequest& request) {
    const auto stage = request.shader.stage;
    return (stage == ShaderStage::Local || stage == ShaderStage::TessellationControl) && request.graphics && request.graphics->tessellation && request.graphics->tessellation->mergedHull;
}

bool PixelWave32Subgroups(const RecompileRequest& request) {
    return request.shader.stage == ShaderStage::Fragment && request.context.waveSize == 32u && request.target.pixelWave32Subgroups && request.target.subgroupSize > 32u;
}

// The host subgroup width wave64 programs are laid out for. Debug aid: APS5_SINGLE_LANE=<hex code
// addresses, comma separated, or "all"> keeps the listed programs at one guest lane per invocation.
std::uint32_t HostSubgroupSize(const RecompileRequest& request) {
    const bool vertexStage = request.shader.stage == ShaderStage::Vertex || request.shader.stage == ShaderStage::Local;
    if (vertexStage && !request.target.vertexSubgroups) return 1u;
    if (request.shader.stage == ShaderStage::TessellationEvaluation && !request.target.tessellationEvaluationSubgroups && !(request.graphics && request.graphics->mesh)) return 1u;
    if (request.shader.stage == ShaderStage::TessellationControl && MergedHullStage(request)) return 1u;
    static const std::string list = [] { const char* text = std::getenv("APS5_SINGLE_LANE"); return text ? std::string(text) : std::string(); }();
    if (!list.empty()) {
        if (list == "all") return 64u;
        char address[32];
        std::snprintf(address, sizeof(address), "%llx", static_cast<unsigned long long>(request.shader.codeAddress));
        if (list.find(address) != std::string::npos) return 64u;
    }
    if (PixelWave32Subgroups(request)) return 32u;
    return request.target.subgroupSize;
}

bool CapturesGeometryInput(const RecompileRequest& request) {
    return request.shader.stage == ShaderStage::TessellationEvaluation && request.graphics && request.graphics->mesh;
}

RdnaProgram DecodeStageProgram(ShaderStageKind stage, std::span<const std::uint32_t> code, bool mergedHull, bool vertexHalf) {
    static constexpr std::array<std::uint32_t, 1> EndProgram{0xbf810000u};
    if (stage == ShaderStageKind::Local && mergedHull) {
        RdnaProgram program;
        program.code = EndProgram;
        program.instructions.push_back(DecodeRdnaInstruction(0u, EndProgram, 0u));
        return program;
    }
    if (vertexHalf) {
        auto program = RdnaInstructionDecoder{}.Decode(code);
        const auto guard = std::ranges::find_if(program.instructions, [](const RdnaInstruction& instruction) { return instruction.op == RdnaOpcode::SCbranchExecz; });
        if (guard == program.instructions.end()) throw std::runtime_error("the merged domain and geometry program has no s_cbranch_execz around its vertex half");
        const auto end = std::ranges::find_if(program.instructions, [&](const RdnaInstruction& instruction) { return instruction.programCounter == guard->branchTarget; });
        if (end == program.instructions.end() || end <= guard) throw std::runtime_error("the vertex half of the merged domain and geometry program ends outside the program");
        *end = DecodeRdnaInstruction(end->programCounter, EndProgram, 0u);
        program.instructions.erase(std::next(end), program.instructions.end());
        return program;
    }
    if (stage != ShaderStageKind::Local) return RdnaInstructionDecoder{}.Decode(code);
    auto program = DecodeRdnaFrontProgram(code);
    program.instructions.back() = DecodeRdnaInstruction(program.instructions.back().programCounter, EndProgram, 0u);
    return program;
}

ShaderStageInputInfo RequestInputInfo(const RecompileRequest& request) {
    const auto* mesh = request.graphics && request.graphics->mesh ? &*request.graphics->mesh : nullptr;
    std::optional<TessellationConfiguration> tessellationCopy;
    if (request.graphics && request.graphics->tessellation) {
        tessellationCopy = *request.graphics->tessellation;
        tessellationCopy->instancePatches = TessellationInstancePatches(request);
        const auto& capabilities = request.target.supportedCapabilities;
        tessellationCopy->drawParameters = std::find(capabilities.begin(), capabilities.end(), static_cast<std::uint32_t>(spv::CapabilityDrawParameters)) != capabilities.end();
    }
    const auto* tessellation = tessellationCopy ? &*tessellationCopy : nullptr;
    return BuildShaderStageInputInfo(toShaderStageKind(request.shader.stage), request.context, HostSubgroupSize(request), mesh, tessellation);
}

void ValidateRequestInputs(const RecompileRequest& request) {
    const auto stage = toShaderStageKind(request.shader.stage);
    const bool vertexFamily = stage == ShaderStageKind::Vertex || stage == ShaderStageKind::Local || stage == ShaderStageKind::TessellationControl || stage == ShaderStageKind::TessellationEvaluation || stage == ShaderStageKind::Mesh;
    if (!vertexFamily) {
        static_cast<void>(RequestInputInfo(request));
        return;
    }
    const auto* mesh = request.graphics && request.graphics->mesh ? &*request.graphics->mesh : nullptr;
    const auto* tessellation = request.graphics && request.graphics->tessellation ? &*request.graphics->tessellation : nullptr;
    ValidateVertexStageInputs(stage, request.context, mesh, tessellation);
}

std::uint32_t DeviceMemoryLdsBytes(const RecompileRequest& request) {
    if (!request.context.compute.has_value()) return 0u;
    const auto bytes = static_cast<std::uint64_t>(request.context.compute->ldsSizeDwords) * 4u;
    return bytes + 4u > request.target.maxWorkgroupSharedMemoryBytes ? static_cast<std::uint32_t>(bytes) : 0u;
}

bool BindlessLowering(const RecompileRequest& request) {
    return request.target.bindlessImages && (ResourceMaterializer::MeshBindless() || !(request.graphics && request.graphics->mesh));
}

bool GenericCompute(const RecompileRequest& request) {
    return request.target.genericCompute && request.shader.stage == ShaderStage::Compute;
}

std::string GenericProgramName(std::uint64_t codeAddress) {
    char text[40];
    std::snprintf(text, sizeof(text), "compute program 0x%llx", static_cast<unsigned long long>(codeAddress));
    return text;
}

bool RuntimeImageLowering(const RecompileRequest& request) {
    return request.target.runtimeImageDescriptors && BindlessLowering(request) && !RuntimeImageDescriptors::Denied(request.shader.codeAddress);
}

bool HardwareFloat32Flush(const RecompileRequest& request) {
    return request.target.float32FlushToZero && (!request.context.floatMode.has_value() || ((request.context.floatMode->floatMode >> 4u) & 3u) == 0u);
}

std::atomic<std::uint64_t> frontEndBuilds{0};

bool RuntimeBufferProgram(const IrProgram& program, bool addressable, std::uint64_t codeAddress, std::size_t codeDwords, bool targeted) {
    if (!targeted && !RuntimeBufferDescriptors::Requested() && !RuntimeBufferDescriptors::SyncedTaken(codeAddress, codeDwords)) return false;
    const auto& memory = program.Resources().memoryInfo;
    const bool buffers = std::ranges::any_of(program.Blocks(), [&](const auto& block) {
        return std::ranges::any_of(block->Instructions(), [&](const IrValue* inst) {
            if (BufferAccessOf(inst->Opcode()) == BufferAccess::None) return false;
            const auto index = inst->Flags<MemoryFlags>().index;
            return index < memory.size() && !memory[index].planningOnly;
        });
    });
    if (!buffers) return false;
    const bool hostAttributes = std::ranges::any_of(program.Blocks(), [](const auto& block) {
        return std::ranges::any_of(block->Instructions(), [](const IrValue* inst) { return inst->Opcode() == IrOpcode::GetAttribute && inst->Flags<std::uint32_t>() == 1u; });
    });
    if (hostAttributes) {
        if (targeted) throw std::runtime_error("run-time buffer descriptors: a vertex attribute is fetched through the host vertex input state, which reads its V# outside the shader");
        RuntimeBufferDescriptors::NoteFallback(RuntimeBufferDescriptors::Fallback::VertexInput);
        return false;
    }
    if (RuntimeBufferDescriptors::HostProgramsSlot()) {
        RuntimeBufferDescriptors::NoteFallback(RuntimeBufferDescriptors::Fallback::HostMemory);
        return false;
    }
    if (!addressable) {
        RuntimeBufferDescriptors::NoteFallback(RuntimeBufferDescriptors::Fallback::Target);
        return false;
    }
    return true;
}

enum class TranslationStage : std::size_t {
    Prepare,
    Decode,
    ControlFlow,
    Translate,
    Ssa,
    Simplify,
    Lower,
    SrtPlan,
    Resources,
    ResourcePlan,
    PlanLoad,
    PlanStore,
    VariantLoad,
    Interface,
    Bindings,
    Emit,
    Finish,
    VariantStore,
    Specialize,
    Count,
};

constexpr std::size_t TranslationStageCount = static_cast<std::size_t>(TranslationStage::Count);

constexpr std::array<std::string_view, TranslationStageCount> TranslationStageNames{
    "prepare", "decode", "control flow", "translate", "ssa", "simplify", "lower", "srt plan", "resources", "resource plan",
    "plan load", "plan store", "variant load", "interface", "bindings", "emit", "finish", "variant store", "specialize",
};

struct TranslationStageCounters {
    std::array<std::atomic<std::uint64_t>, TranslationStageCount> calls{};
    std::array<std::atomic<std::uint64_t>, TranslationStageCount> nanoseconds{};
    std::array<std::uint64_t, TranslationStageCount> reportedCalls{};
    std::array<std::uint64_t, TranslationStageCount> reportedNanoseconds{};
    std::atomic<bool> pending{false};
    std::atomic<long long> lastReport{0};
    std::mutex reportMutex;
};

TranslationStageCounters& translationStageCounters() {
    static TranslationStageCounters counters;
    return counters;
}

class StageClock {
public:
    explicit StageClock(TranslationStage first) : stage(first), started(std::chrono::steady_clock::now()) {}
    StageClock(const StageClock&) = delete;
    StageClock& operator=(const StageClock&) = delete;

    ~StageClock() {
        Record(std::chrono::steady_clock::now());
    }

    void Next(TranslationStage next) {
        const auto now = std::chrono::steady_clock::now();
        Record(now);
        stage = next;
        started = now;
    }

private:
    void Record(std::chrono::steady_clock::time_point now) const {
        auto& counters = translationStageCounters();
        const auto index = static_cast<std::size_t>(stage);
        counters.calls[index].fetch_add(1, std::memory_order_relaxed);
        counters.nanoseconds[index].fetch_add(static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now - started).count()), std::memory_order_relaxed);
        counters.pending.store(true, std::memory_order_relaxed);
    }

    TranslationStage stage;
    std::chrono::steady_clock::time_point started;
};

template<typename TStep>
auto timedStage(TranslationStage stage, TStep&& step) -> decltype(step()) {
    const StageClock clock(stage);
    return step();
}

void reportTranslationStages(bool force) {
    auto& counters = translationStageCounters();
    if (!counters.pending.load(std::memory_order_relaxed)) return;
    const auto now = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    auto last = counters.lastReport.load(std::memory_order_relaxed);
    if (force) {
        counters.lastReport.store(now, std::memory_order_relaxed);
    } else {
        if (last == 0) {
            counters.lastReport.compare_exchange_strong(last, now, std::memory_order_relaxed);
            return;
        }
        if (now - last < 10'000'000'000ll || !counters.lastReport.compare_exchange_strong(last, now, std::memory_order_relaxed)) return;
    }
    std::lock_guard lock(counters.reportMutex);
    counters.pending.store(false, std::memory_order_relaxed);
    std::string stages;
    std::uint64_t prepared = 0;
    std::uint64_t prepareNanoseconds = 0;
    for (std::size_t index = 0; index < TranslationStageCount; ++index) {
        const auto calls = counters.calls[index].load(std::memory_order_relaxed);
        const auto nanoseconds = counters.nanoseconds[index].load(std::memory_order_relaxed);
        const auto intervalCalls = calls - counters.reportedCalls[index];
        const auto intervalNanoseconds = nanoseconds - counters.reportedNanoseconds[index];
        counters.reportedCalls[index] = calls;
        counters.reportedNanoseconds[index] = nanoseconds;
        if (static_cast<TranslationStage>(index) == TranslationStage::Prepare) {
            prepared = intervalCalls;
            prepareNanoseconds = intervalNanoseconds;
            continue;
        }
        char item[96];
        std::snprintf(item, sizeof(item), "%s%.*s %llu in %.1f ms", stages.empty() ? "" : ", ", static_cast<int>(TranslationStageNames[index].size()), TranslationStageNames[index].data(), static_cast<unsigned long long>(intervalCalls), static_cast<double>(intervalNanoseconds) / 1e6);
        stages += item;
    }
    ProfileLine("[recompile] translation stages (10 s, thread time): %llu shaders prepared in %.1f ms; stages, each as calls in ms: %s (totals: %llu prepared in %.1f ms)\n", static_cast<unsigned long long>(prepared), static_cast<double>(prepareNanoseconds) / 1e6, stages.c_str(), static_cast<unsigned long long>(counters.reportedCalls[static_cast<std::size_t>(TranslationStage::Prepare)]), static_cast<double>(counters.reportedNanoseconds[static_cast<std::size_t>(TranslationStage::Prepare)]) / 1e6);
    if (RuntimeBufferDescriptors::Requested() || RuntimeBufferDescriptors::SyncedRequested()) {
        static RuntimeBufferDescriptors::Counts reported;
        const auto now = RuntimeBufferDescriptors::Totals();
        ProfileLine("%s", RuntimeBufferDescriptors::Report(now, reported).c_str());
        if (RuntimeBufferDescriptors::SyncedRequested()) ProfileLine("[runtime-buffers] synced: %llu programs selected for run-time V# reads after a capture waited on a GPU-written V# word\n", static_cast<unsigned long long>(RuntimeBufferDescriptors::SyncedPrograms()));
        reported = now;
    }
    if (RuntimeBufferDescriptors::LearnedRequested()) {
        static RuntimeBufferDescriptors::Counts reported;
        const auto now = RuntimeBufferDescriptors::Totals();
        ProfileLine("%s", RuntimeBufferDescriptors::LearnedReport(now, reported).c_str());
        reported = now;
    }
}

}

SharedVectorRegisters GuestSharedVectorRegisters(const GuestContext& context) {
    if (!context.compute.has_value() || context.compute->sharedVgprBlocks == 0u) return {};
    if (context.waveSize != 64u) throw std::runtime_error("ShaderRecompiler: wave-shared VGPRs in a wave32 program are not modeled");
    const SharedVectorRegisters registers{(context.compute->granulatedVgprCount + 1u) * 4u, context.compute->sharedVgprBlocks * 8u};
    if (registers.base + registers.count > 256u) throw std::runtime_error("ShaderRecompiler: wave-shared VGPRs reach past v255");
    return registers;
}

struct PreparedControlFlow {
    PreparedControlFlow(const RecompileRequest& request, const SwappcInfo& swappcInfo)
        : stage(request.shader.stage), mergedHull(MergedHullStage(request)), fallbacks(swappcInfo.linkedCallFallbacks.begin(), swappcInfo.linkedCallFallbacks.end()), swappc(WithFallbacks(swappcInfo, fallbacks)), code(request.shader.code.begin(), request.shader.code.end()),
          vertexHalf(CapturesGeometryInput(request)), decoded(timedStage(TranslationStage::Decode, [&] { return DecodeStageProgram(toShaderStageKind(request.shader.stage), code, mergedHull, vertexHalf); })), cfg(timedStage(TranslationStage::ControlFlow, [&] { return GraphBuilder{}.Build(decoded, &swappc); })) {
        const StageClock clock(TranslationStage::ControlFlow);
        Structurizer{}.Structurize(cfg);
    }

    PreparedControlFlow(const PreparedControlFlow&) = delete;
    PreparedControlFlow& operator=(const PreparedControlFlow&) = delete;

    bool Matches(const RecompileRequest& request, const SwappcInfo& swappcInfo) const {
        return stage == request.shader.stage && mergedHull == MergedHullStage(request) && vertexHalf == CapturesGeometryInput(request) && swappc.fetchCallAllowed == swappcInfo.fetchCallAllowed &&
               swappc.userDataBaseRegister == swappcInfo.userDataBaseRegister && swappc.userDataCount == swappcInfo.userDataCount && swappc.waveSize == swappcInfo.waveSize &&
               std::ranges::equal(fallbacks, swappcInfo.linkedCallFallbacks) && std::ranges::equal(code, request.shader.code);
    }

    static SwappcInfo WithFallbacks(SwappcInfo info, const std::vector<std::uint32_t>& fallbacks) {
        info.linkedCallFallbacks = fallbacks;
        return info;
    }

    ShaderStage stage;
    bool mergedHull;
    std::vector<std::uint32_t> fallbacks;
    SwappcInfo swappc;
    std::vector<std::uint32_t> code;
    bool vertexHalf;
    RdnaProgram decoded;
    ControlFlowGraph cfg;
};

std::shared_ptr<const PreparedControlFlow> ShaderPreparationContext::AcquireFrontend(const RecompileRequest& request) {
    const auto inputInfo = RequestInputInfo(request);
    const SwappcInfo swappc{inputInfo.vertex != nullptr, request.context.userDataBaseRegister, static_cast<std::uint32_t>(request.context.userData.size()), request.context.waveSize, request.context.linkedCallFallbacks};
    static const bool reuse = std::getenv("APS5_NO_PERF_FRONTEND_PAIR") == nullptr;
    if (reuse && frontend != nullptr && frontend->Matches(request, swappc)) {
        return frontend;
    }
    auto prepared = std::make_shared<const PreparedControlFlow>(request, swappc);
    if (reuse) {
        frontend = prepared;
    }
    return prepared;
}

std::uint64_t FrontEndBuilds() {
    return frontEndBuilds.load(std::memory_order_relaxed);
}

std::uint32_t ShaderPreparationContext::ResourcePrograms() const {
    return resourcePrograms;
}

IrProgram PrepareResourceProgram(const RecompileRequest& request) {
    return PrepareResourceProgram(request, nullptr);
}

IrProgram PrepareResourceProgram(const RecompileRequest& request, ShaderPreparationContext* preparation) {
    frontEndBuilds.fetch_add(1, std::memory_order_relaxed);
    ShaderPreparationContext local;
    auto& context = preparation != nullptr ? *preparation : local;
    ++context.resourcePrograms;
    context.interfaceSource.reset();
    context.interfaceProgram.reset();
    const auto frontend = context.AcquireFrontend(request);
    const auto stageKind = toShaderStageKind(request.shader.stage);
    const auto inputInfo = RequestInputInfo(request);
    const auto& decoded = frontend->decoded;
    const auto& cfg = frontend->cfg;

    TranslateOptions translateOptions {};
    translateOptions.stage = stageKind;
    translateOptions.shaderHash = request.shader.codeAddress;
    translateOptions.waveSize = request.context.waveSize;
    translateOptions.userDataBaseRegister = request.context.userDataBaseRegister;
    translateOptions.gcnLegacyVertexInputs = GcnGuestShaders() && request.context.userDataBaseRegister == 0u;
    translateOptions.userDataCount = static_cast<std::uint32_t>(request.context.userData.size());
    translateOptions.scratchDwords = request.context.compute.has_value() ? request.context.compute->scratchDwords : 0u;
    const auto sharedVectors = GuestSharedVectorRegisters(request.context);
    translateOptions.sharedVectorBase = sharedVectors.base;
    translateOptions.sharedVectorCount = sharedVectors.count;
    translateOptions.sharedMemoryBytes = DeviceMemoryLdsBytes(request);
    const bool hostInterpolationFirst = stageKind == ShaderStageKind::Pixel && request.target.fragmentShaderBarycentricEnabled && request.target.hostInterpolationFirst;
    const bool emulatedBarycentrics = stageKind == ShaderStageKind::Pixel && request.graphics.has_value() && request.graphics->emulateBarycentrics;
    translateOptions.fragmentShaderBarycentricEnabled = emulatedBarycentrics || (request.target.fragmentShaderBarycentricEnabled && !hostInterpolationFirst);
    const auto supports = [&](spv::Capability capability) { return std::ranges::find(request.target.supportedCapabilities, static_cast<std::uint32_t>(capability)) != request.target.supportedCapabilities.end(); };
    translateOptions.nativeFloat16 = supports(spv::CapabilityFloat16) && supports(spv::CapabilityRoundingModeRTE) && supports(spv::CapabilityDenormPreserve);
    translateOptions.interpolationFunctions = supports(spv::CapabilityInterpolationFunction);
    translateOptions.nativeFloat16Fma = translateOptions.nativeFloat16 && supports(spv::CapabilityFMAKHR);
    translateOptions.float16HostNans = translateOptions.nativeFloat16 && request.target.float16HostNans;
    translateOptions.nativeInteger16 = supports(spv::CapabilityInt16);
    translateOptions.floatMode = request.context.floatMode;
    translateOptions.float32FlushToZero = HardwareFloat32Flush(request);
    translateOptions.float32FlushDeclared = supports(spv::CapabilityDenormFlushToZero);
    translateOptions.inputInfo = inputInfo;
    translateOptions.float32DenormPreserve = request.target.float32DenormPreserve;
    translateOptions.float64 = supports(spv::CapabilityFloat64);
    translateOptions.nanSpeculation = !GenericCompute(request);

    constexpr InstructionTranslator translator;

    if (frontend->mergedHull && cfg.hasFetchCall) throw std::runtime_error("a merged hull program that calls a fetch subroutine is unsupported");
    EmbeddedFetchPlan embeddedFetch;
    if ((stageKind == ShaderStageKind::Vertex || stageKind == ShaderStageKind::Local) && !frontend->mergedHull && inputInfo.vertex != nullptr && inputInfo.vertex->fetchEmbedded) {
        embeddedFetch = EmbeddedVertexFetchAnalyzer{}.Analyze(decoded, inputInfo.vertex->fetchAttribReg, inputInfo.vertex->fetchBufferReg, request.context.userDataBaseRegister, static_cast<std::uint32_t>(request.context.userData.size()), request.context.waveSize);
        translateOptions.embeddedFetch = &embeddedFetch;
    }
    SplitStateAbi::DecodedPlan splitState;
    if (!request.context.splitState.empty()) {
        if (stageKind != ShaderStageKind::Compute) throw std::runtime_error("only a compute program can split its state");
        splitState = SplitStateAbi::Decode(request.context.splitState);
        splitState.plan.points = splitState.points;
        splitState.plan.registers = splitState.registers;
        splitState.plan.assumed = splitState.assumed;
        translateOptions.splitState = &splitState.plan;
    }
    StageClock clock(TranslationStage::Translate);
    auto program = translator.Translate(decoded, cfg, translateOptions);
    if (emulatedBarycentrics) program.Metadata().barycentricEmulation = true;
    // Debug aid: APS5_DUMP_IR=<hex code address> (or "all") prints the program after each front-end pass.
    const auto dumpIr = [&](const char* pass) {
        static const std::string list = [] { const char* text = std::getenv("APS5_DUMP_IR"); return text ? std::string(text) : std::string(); }();
        if (list.empty()) return;
        char address[32];
        std::snprintf(address, sizeof(address), "%llx", static_cast<unsigned long long>(request.shader.codeAddress));
        if (list != "all" && list.find(address) == std::string::npos) return;
        std::fprintf(stderr, "==== IR 0x%s after %s\n%s\n", address, pass, ProgramToString(program).c_str());
    };

    constexpr SsaBuilder ssaBuilder;
    constexpr ConstantFolder constantFolder;
    constexpr DeadCodeEliminator deadCodeEliminator;
    constexpr ReadLaneEliminator readLaneEliminator;
    constexpr MaskedSelectEliminator maskedSelectEliminator;
    constexpr VectorWindowIndexNarrower vectorWindowIndexNarrower;
    constexpr VectorWindowStoreEliminator vectorWindowStoreEliminator;
    std::vector<IrValue*> released;
    const auto simplify = [&] {
        dumpIr("translate");
        clock.Next(TranslationStage::Ssa);
        ssaBuilder.Rewrite(program);
        clock.Next(TranslationStage::Simplify);
        dumpIr("ssa");

        const bool ancillary = constantFolder.FoldAndRemoveIdentities(program) || program.Blocks().size() != program.BlockOrder().size();
        deadCodeEliminator.Eliminate(program);
        const auto pruned = NanFlagPruner{}.Prune(program);
        program.Metadata().nanSpeculationPrunedChecks += pruned.removedChecks;
        if (pruned.removedChecks != 0u) {
            constantFolder.FoldAndRemoveIdentities(program);
            deadCodeEliminator.Eliminate(program);
        }
        dumpIr("fold");

        const auto readLaneStats = readLaneEliminator.Eliminate(program, translateOptions.waveSize);
        if (readLaneStats.rewrittenReads != 0u) {
            constantFolder.FoldAndRemoveIdentities(program);
            deadCodeEliminator.Eliminate(program);
        }

        if (vectorWindowIndexNarrower.Narrow(program).narrowedLoads != 0u) {
            constantFolder.Fold(program);
            deadCodeEliminator.Eliminate(program);
        }

        released.clear();
        if (vectorWindowStoreEliminator.Eliminate(program, &released).removedStores != 0u) {
            deadCodeEliminator.EliminateReleased(program, released);
        }

        released.clear();
        if (const auto maskedSelects = maskedSelectEliminator.Eliminate(program, &released); maskedSelects.removedSelects != 0u) {
            deadCodeEliminator.EliminateReleased(program, released);
            const bool liveAncillary = ancillary && std::ranges::any_of(program.Blocks(), [](const auto& block) {
                return std::ranges::any_of(block->Instructions(), [](const IrValue* value) {
                    return value->Opcode() == IrOpcode::GetBuiltin && value->HasUses() && value->Argument(0)->Resolve()->ImmediateU32() == static_cast<std::uint32_t>(StageInputKind::PackedAncillary);
                });
            });
            if (liveAncillary || maskedSelects.immediateSelects != 0u) {
                constantFolder.FoldAndRemoveIdentities(program);
                deadCodeEliminator.Eliminate(program);
            }
        }
        if (ancillary && constantFolder.ComposePackedAncillary(program)) {
            deadCodeEliminator.Eliminate(program);
        }
    };
    simplify();
    clock.Next(TranslationStage::Lower);
    if (stageKind == ShaderStageKind::Pixel && !translateOptions.fragmentShaderBarycentricEnabled) program.Metadata().barycentricBuiltinsUnnormalized = request.target.fragmentBarycentricBuiltins && !hostInterpolationFirst;
    bool swept = true;
    if (stageKind == ShaderStageKind::Pixel && !translateOptions.fragmentShaderBarycentricEnabled) {
        if (HostInterpolationChecker{}.Lower(program, *inputInfo.pixel, request.target.fragmentBarycentricBuiltins && !hostInterpolationFirst, !hostInterpolationFirst)) {
            swept = false;
        } else {
            translateOptions.fragmentShaderBarycentricEnabled = true;
            clock.Next(TranslationStage::Translate);
            program = translator.Translate(decoded, cfg, translateOptions);
            program.Metadata().barycentricEmulation = !hostInterpolationFirst;
            simplify();
            clock.Next(TranslationStage::Lower);
        }
    }
    const auto eliminateReleased = [&] {
        if (swept) {
            deadCodeEliminator.EliminateReleased(program, released);
        } else {
            deadCodeEliminator.Eliminate(program);
            swept = true;
        }
    };

    if (NanSpeculation().enabled) {
        const auto& metadata = program.Metadata();
        NoteNanSpeculationProgram(static_cast<std::uint32_t>(request.shader.stage), metadata.nanSpeculationKept != 0u, metadata.nanSpeculationDeclines != 0u);
        std::fprintf(stderr, "[recompile] nan speculation 0x%llx stage=%d candidates=%u speculated=%u clean=%u declined=%u checks_pruned=%u f32_fast_ops=%u f32_repaired_ops=%u\n", static_cast<unsigned long long>(request.shader.codeAddress), static_cast<int>(stageKind), metadata.nanSpeculationCandidates, metadata.nanSpeculationKept, metadata.nanSpeculationClean, metadata.nanSpeculationDeclines, metadata.nanSpeculationPrunedChecks, metadata.nanSpeculationFastOps, metadata.nanSpeculationRepairedOps);
    }

    constexpr DenormalFlushEliminator denormalFlushEliminator;
    released.clear();
    if (denormalFlushEliminator.Eliminate(program, &released).removedFlushes != 0u) {
        eliminateReleased();
    }

    static const bool nanPayloadElimination = std::getenv("APS5_NO_NAN_PAYLOAD_ELIMINATION") == nullptr;
    if (nanPayloadElimination && ExactF32Arithmetic()) {
        constexpr NanPayloadEliminator nanPayloadEliminator;
        released.clear();
        if (nanPayloadEliminator.Eliminate(program, &released).removedSelects != 0u) eliminateReleased();
    }

    if (inputInfo.vertex != nullptr) {
        constexpr TessellationLowering tessellationLowering;
        tessellationLowering.Lower(program, inputInfo.vertex->tess, request.target.tessellation ? &*request.target.tessellation : nullptr);
        swept = false;
    }

    released.clear();
    deadCodeEliminator.EliminateUnobservedPhis(program, &released);
    eliminateReleased();
    constexpr GotoPhiRefiner gotoPhiRefiner;
    if (gotoPhiRefiner.Refine(program).replacedOperands != 0u) {
        deadCodeEliminator.Eliminate(program);
    }
    clock.Next(TranslationStage::SrtPlan);
    const RuntimeBufferDescriptors::Scope runtimeBuffers(RuntimeBufferProgram(program, supports(spv::CapabilityInt64) && supports(spv::CapabilityPhysicalStorageBufferAddresses), request.shader.codeAddress, request.shader.code.size(), request.target.runtimeBufferDescriptors));
    const RuntimeBufferDescriptors::DeferAllScope deferSyncedLoads(RuntimeBufferDescriptors::Active() && !RuntimeBufferDescriptors::Requested() && RuntimeBufferDescriptors::SyncedDefer() && RuntimeBufferDescriptors::SyncedTaken(request.shader.codeAddress, request.shader.code.size()));
    constexpr SrtWalker srtWalker;
    srtWalker.BuildPlan(program);
    deadCodeEliminator.Eliminate(program);
    dumpIr("srt");

    clock.Next(TranslationStage::Resources);
    constexpr ResourceTracker resourceTracker;
    if (RuntimeImageLowering(request)) {
        try {
            resourceTracker.Track(program, true, true);
        } catch (const RuntimeImageDescriptors::Fallback& fallback) {
            RuntimeImageDescriptors::Note(fallback.reason);
            auto plain = request;
            plain.target.runtimeImageDescriptors = false;
            return PrepareResourceProgram(plain, preparation);
        }
        if (std::ranges::any_of(program.Resources().descriptorSources, [](const DescriptorSource& source) { return source.tableColumn.has_value() && source.tableColumn->dynamic; })) RuntimeImageDescriptors::Totals().programs.fetch_add(1, std::memory_order_relaxed);
    } else {
        resourceTracker.Track(program, BindlessLowering(request));
    }
    deadCodeEliminator.Eliminate(program);
    dumpIr("resources");
    if (inputInfo.compute != nullptr) ProveImageOverwrites(program, {inputInfo.compute->threadsNum[0], inputInfo.compute->threadsNum[1], inputInfo.compute->threadsNum[2]});
    program.Resources().srgbDecodeFormats = request.target.srgbDecodeFormats;
    program.Resources().maxImageArrayLayers = request.target.maxImageArrayLayers;
    if (request.context.convertedSamples) {
        for (auto& image : program.Resources().info.images) image.convertedSamples = true;
    }
    if (UnsignedPacked32ModesWanted(request.context) || GenericCompute(request)) {
        for (auto& image : program.Resources().info.images) image.unsignedPacked32Modes = true;
    }
    if (request.context.layerRowSamples) {
        for (auto& image : program.Resources().info.images) image.maxArrayLayers = request.target.maxImageArrayLayers;
    }
    static const bool narrowImageAtomicsDisabled = std::getenv("APS5_NO_NARROW_IMAGE_ATOMICS") != nullptr;
    ResourceMaterializer::MarkNarrowImageAtomics(program, !narrowImageAtomicsDisabled && supports(spv::CapabilityStorageImageReadWithoutFormat) && supports(spv::CapabilityStorageImageWriteWithoutFormat));

    return program;
}

// A materialized result of one variant over one snapshot (Recompile(request, capture)): the
// shared immutable object every later capture that reproduces the snapshot receives, so Populate
// and the per-request copy run once per distinct snapshot.
struct MemoPatch {
    static constexpr std::uint32_t NoBinding = ~0u;
    std::vector<std::pair<std::uint32_t, std::vector<std::uint32_t>>> buffers;
    std::vector<std::uint32_t> userWords;
    std::uint32_t shaderData = NoBinding;
    std::uint32_t flattenedSrt = NoBinding;
    std::vector<std::pair<std::uint32_t, PreparedDescriptorBinding>> tables;
    bool resolvedTables = false;
    bool pushData = false;
    bool valid = false;
};

namespace {
struct MemoCharge;
}

struct ResultMemoEntry {
    std::uint64_t variantId = 0;
    std::uint64_t hash = 0;
    std::shared_ptr<const RecompileResult> result;
    std::uint64_t used = 0;
    std::shared_ptr<const MemoPatch> patch;
    std::shared_ptr<MemoCharge> charge;
    std::uint64_t recipeBytes = 0;
};

struct EmissionFailure {
    std::uint64_t codeAddress;
    BindingLayout layout;
    std::exception_ptr failure;
};

constexpr std::size_t ResultMemoSets = 64;
constexpr std::size_t ResultMemoWays = 16;
using ResultMemoTable = std::array<ResultMemoEntry, ResultMemoSets * ResultMemoWays>;

std::atomic<std::uint64_t>& compactPlanImageBytes() {
    static std::atomic<std::uint64_t> bytes{0};
    return bytes;
}

std::atomic<std::uint64_t>& compactPlanImages() {
    static std::atomic<std::uint64_t> images{0};
    return images;
}

struct CompactPlanImage {
    explicit CompactPlanImage(std::vector<std::byte> encoded) : payload(std::move(encoded)), bytes(static_cast<std::uint64_t>(sizeof(CompactPlanImage)) + payload.capacity()) {
        compactPlanImageBytes().fetch_add(bytes, std::memory_order_relaxed);
        compactPlanImages().fetch_add(1, std::memory_order_relaxed);
    }
    CompactPlanImage(const CompactPlanImage&) = delete;
    CompactPlanImage& operator=(const CompactPlanImage&) = delete;
    ~CompactPlanImage() {
        compactPlanImageBytes().fetch_sub(bytes, std::memory_order_relaxed);
        compactPlanImages().fetch_sub(1, std::memory_order_relaxed);
    }

    std::vector<std::byte> payload;
    std::uint64_t bytes = 0;
};

struct EmittedLayout {
    const IrProgram* program = nullptr;
    std::uint64_t variantId = 0;
    CompiledBindingLayout bindings;
    CompiledBindingLayout discarded;
    std::size_t discardedWords = 0;
    bool twoLanes = false;
    std::vector<std::uint8_t> runtimeFields;
};

namespace {

struct LearnedFields {
    const std::vector<std::uint8_t>* buffers = nullptr;
    const std::vector<std::uint8_t>* images = nullptr;
};

LearnedFields& learnedFieldsSlot() {
    thread_local LearnedFields fields;
    return fields;
}

class LearnedFieldsScope {
public:
    explicit LearnedFieldsScope(LearnedFields fields) : previous(learnedFieldsSlot()) { learnedFieldsSlot() = fields; }
    ~LearnedFieldsScope() { learnedFieldsSlot() = previous; }
    LearnedFieldsScope(const LearnedFieldsScope&) = delete;
    LearnedFieldsScope& operator=(const LearnedFieldsScope&) = delete;

private:
    LearnedFields previous;
};

std::vector<std::uint8_t> learnedFieldsOf(const ShaderInfo& info) {
    auto fields = RuntimeBufferFieldsOf(info);
    const auto images = RuntimeImageFieldsOf(info);
    fields.insert(fields.end(), images.begin(), images.end());
    return fields;
}

}

struct SourceEntry : std::enable_shared_from_this<SourceEntry> {
    std::mutex mutex;
    // The code the entry was built for: the key carries only a hash of it, so a candidate entry is
    // accepted only when its code matches word for word. Owned here because the request's span
    // points into a registration the driver may replace while the entry lives on.
    std::vector<std::uint32_t> code;
    std::vector<std::uint32_t> linkedCallFallbacks;
    std::vector<std::uint32_t> splitState;
    std::shared_ptr<const IrResourcePlan> plan;
    std::vector<std::byte> planKey;
    std::uint64_t planShaderHash = 0;
    std::uint64_t planBytes = 0;
    std::uint64_t planUsed = 0;
    std::shared_ptr<const CompactPlanImage> planImage;
    bool nanSpeculated = false;
    bool runtimeCaptured = false;
    // A plan build that threw (an unsupported resource chain or control flow) is remembered and
    // rethrown: the front end ran every pass before failing, ~13 ms per dispatch of a shader the
    // title issues every frame (0x1048947300 at the intro video). APS5_NO_FAILURE_MEMO=1 rebuilds.
    std::exception_ptr planFailure;
    std::unique_ptr<IrProgram> program;
    std::vector<std::shared_ptr<const CompiledVariant>> variants;
    std::vector<EmittedLayout> emitted;
    std::vector<EmissionFailure> emissionFailures;
    std::unique_ptr<ResultMemoTable> memo;
    std::unique_ptr<ResultMemoTable> maskedMemo;
    std::unique_ptr<ResultMemoTable> tableMemo;
    std::shared_ptr<RuntimeBufferFieldTable> runtimeBufferFields;
    std::shared_ptr<RuntimeImageFieldTable> runtimeImageFields;
};

namespace {

class PrimedSharedMutex : public std::shared_mutex {
public:
    PrimedSharedMutex() {
        lock();
        unlock();
    }
};

struct ResourceProgram {
    explicit ResourceProgram(const RecompileRequest& request, ShaderPreparationContext* preparation = nullptr, bool reclaim = true) : program(std::make_unique<IrProgram>(PrepareResourceProgram(request, preparation))) {
        const auto clearRegisterState = [](const auto& storage) {
            for (const auto& block : storage) {
                block->ssaScalarValues.fill(nullptr);
                block->ssaVectorValues.fill(nullptr);
                block->ssaThreadBitScalarValues.fill(nullptr);
                block->ssaScalarMaskTags.fill(nullptr);
            }
        };
        const StageClock clock(TranslationStage::ResourcePlan);
        clearRegisterState(program->Blocks());
        clearRegisterState(program->Resources().blockStorage);
        if (reclaim) program->ReclaimUnusedValues();
        plan = std::make_shared<const IrResourcePlan>(ResourceMaterializer{}.ExtractPlan(*program));
    }

    std::unique_ptr<IrProgram> program;
    std::shared_ptr<const IrResourcePlan> plan;
};

std::shared_ptr<const IrResourcePlan> makeResourcePlan(const RecompileRequest& request) {
    return ResourceProgram(request, nullptr, false).plan;
}

struct SourceKeyHash {
    std::size_t operator()(const std::vector<std::uint64_t>& key) const {
        std::size_t hash = 0;
        for (const auto value : key) {
            hash ^= static_cast<std::size_t>(value) + static_cast<std::size_t>(0x9e3779b97f4a7c15ull) + (hash << 6u) + (hash >> 2u);
            if constexpr (sizeof(std::size_t) < sizeof(value)) hash ^= static_cast<std::size_t>(value >> 32u);
        }
        return hash;
    }
};

bool FailureMemo() {
    static const bool memo = std::getenv("APS5_NO_FAILURE_MEMO") == nullptr;
    return memo;
}

bool diskPlans() {
    static const bool enabled = [] {
        const char* dumpIr = std::getenv("APS5_DUMP_IR");
        return std::getenv("APS5_NO_PERF_DISK_PLANS") == nullptr && (dumpIr == nullptr || *dumpIr == '\0');
    }();
    return enabled && ShaderDiskCache::Enabled() && !DebugProbeActive();
}

bool sameLayout(const BindingLayout& left, const BindingLayout& right);
bool declaresAtomicLockTable(std::span<const std::uint32_t> words);
void attachSubstitutes(CompiledVariant& variant);

struct ResourcePlanState {
    std::atomic<std::uint64_t> heldBytes{0};
    std::atomic<std::uint64_t> heldPlans{0};
    std::atomic<std::uint64_t> evictions{0};
    std::atomic<std::uint64_t> reloads{0};
    std::atomic<std::uint64_t> compactReloads{0};
    std::atomic<std::uint64_t> compactDrops{0};
    std::atomic<std::uint64_t> clock{0};
    std::atomic<std::uint64_t> trimmedTo{0};
    std::mutex registryMutex;
    std::vector<std::weak_ptr<SourceEntry>> sources;
    std::mutex trimMutex;
    std::mutex reportMutex;
    std::uint64_t reportedReloads = 0;
    std::uint64_t reportedEvictions = 0;
    std::uint64_t reportedCompactReloads = 0;
    std::function<void()> reportHook;
};

ResourcePlanState& resourcePlans() {
    static ResourcePlanState state;
    return state;
}

std::atomic<std::uint64_t>& resourcePlanBudgetBytes() {
    static std::atomic<std::uint64_t> budget{[] {
        const char* value = std::getenv("APS5_RESOURCE_PLAN_MB");
        if (value != nullptr && *value != '\0') return static_cast<std::uint64_t>(std::strtoull(value, nullptr, 10)) << 20u;
        return std::uint64_t{0};
    }()};
    return budget;
}

bool compactPlans() {
    static const bool enabled = std::getenv("APS5_COMPACT_PLANS") != nullptr;
    return enabled;
}

std::uint64_t compactPlanBudgetBytes() {
    static const std::uint64_t budget = [] {
        const char* value = std::getenv("APS5_COMPACT_PLAN_MB");
        if (value != nullptr && *value != '\0') return static_cast<std::uint64_t>(std::strtoull(value, nullptr, 10)) << 20u;
        return std::uint64_t{0};
    }();
    return budget;
}

std::uint64_t resourcePlanBytes(const IrResourcePlan& plan) {
    const auto bytes = [](const auto& values) { return static_cast<std::uint64_t>(values.capacity()) * sizeof(values[0]); };
    auto total = static_cast<std::uint64_t>(sizeof(IrResourcePlan)) + static_cast<std::uint64_t>(plan.valueStorage.Size()) * sizeof(IrValue) + static_cast<std::uint64_t>(plan.blockStorage.size()) * sizeof(IrBlock);
    for (const auto& value : plan.valueStorage) {
        if (value.Arguments().capacity() > IrOperands::InlineCapacity) total += static_cast<std::uint64_t>(value.Arguments().capacity()) * sizeof(IrValue*);
        total += bytes(value.OperandUses());
    }
    total += bytes(plan.blockStorage) + bytes(plan.memoryInfo) + bytes(plan.descriptorSources) + bytes(plan.controlFlow) + bytes(plan.materializationSources) + bytes(plan.srtReads) + bytes(plan.guardedSrtSlots) + bytes(plan.cleanFlatSlots) + bytes(plan.pureFlatSlots);
    total += bytes(plan.compact.values) + bytes(plan.compact.arguments) + bytes(plan.compact.sourceDwords) + bytes(plan.compact.srtReads) + bytes(plan.compact.conditions);
    return total;
}

void holdPlan(SourceEntry& source) {
    auto& plans = resourcePlans();
    source.planBytes = resourcePlanBytes(*source.plan);
    source.planUsed = plans.clock.fetch_add(1, std::memory_order_relaxed) + 1u;
    plans.heldBytes.fetch_add(source.planBytes, std::memory_order_relaxed);
    plans.heldPlans.fetch_add(1, std::memory_order_relaxed);
}

std::shared_ptr<const IrResourcePlan> takePlan(SourceEntry& source) {
    if (source.plan == nullptr) return nullptr;
    auto& plans = resourcePlans();
    plans.heldBytes.fetch_sub(source.planBytes, std::memory_order_relaxed);
    plans.heldPlans.fetch_sub(1, std::memory_order_relaxed);
    source.planBytes = 0;
    return std::exchange(source.plan, nullptr);
}

std::shared_ptr<const IrResourcePlan> loadCompactPlan(SourceEntry& source) {
    if (source.planImage == nullptr) return nullptr;
    auto plan = ShaderDiskCache::DecodeSharedPlan(source.planImage->payload, source.planShaderHash);
    if (plan == nullptr) {
        source.planImage = nullptr;
        return nullptr;
    }
    resourcePlans().compactReloads.fetch_add(1, std::memory_order_relaxed);
    return plan;
}

bool reloadPlan(SourceEntry& source) {
    if (source.planKey.empty() || !diskPlans()) return false;
    source.plan = loadCompactPlan(source);
    if (source.plan == nullptr) {
        source.plan = ShaderDiskCache::LoadSharedPlan(source.planKey, source.planShaderHash);
        if (source.plan == nullptr) return false;
        resourcePlans().reloads.fetch_add(1, std::memory_order_relaxed);
    }
    holdPlan(source);
    return true;
}

bool evictablePlan(const SourceEntry& source) {
    return source.plan != nullptr && !source.planKey.empty();
}

void keepCompactPlan(const std::vector<SourceEntry*>& owners) {
    std::shared_ptr<const CompactPlanImage> image;
    for (const auto* owner : owners) {
        if (owner->planImage != nullptr) {
            image = owner->planImage;
            break;
        }
    }
    if (image == nullptr) {
        std::vector<std::byte> payload;
        if (!ShaderDiskCache::EncodePlan(*owners.front()->plan, payload)) return;
        payload.shrink_to_fit();
        image = std::make_shared<const CompactPlanImage>(std::move(payload));
    }
    for (auto* owner : owners) {
        if (owner->planImage == nullptr) owner->planImage = image;
    }
}

void trimCompactPlans(const std::vector<std::shared_ptr<SourceEntry>>& sources) {
    const auto budget = compactPlanBudgetBytes();
    if (budget == 0 || compactPlanImageBytes().load(std::memory_order_relaxed) <= budget) return;
    struct Holder {
        SourceEntry* source;
        bool resident;
        std::uint64_t used;
    };
    std::vector<Holder> holders;
    for (const auto& source : sources) {
        std::unique_lock lock(source->mutex, std::try_to_lock);
        if (!lock.owns_lock() || source->planImage == nullptr) continue;
        holders.push_back({source.get(), source->plan != nullptr, source->planUsed});
    }
    std::sort(holders.begin(), holders.end(), [](const Holder& left, const Holder& right) { return left.resident != right.resident ? left.resident : left.used < right.used; });
    const auto target = budget / 4u * 3u;
    for (const auto& holder : holders) {
        if (compactPlanImageBytes().load(std::memory_order_relaxed) <= target) break;
        std::unique_lock lock(holder.source->mutex, std::try_to_lock);
        if (!lock.owns_lock() || holder.source->planImage == nullptr || holder.source->planUsed != holder.used) continue;
        holder.source->planImage = nullptr;
        resourcePlans().compactDrops.fetch_add(1, std::memory_order_relaxed);
    }
}

void trimResourcePlans(std::uint64_t budget) {
    auto& plans = resourcePlans();
    if (budget == 0 || plans.heldBytes.load(std::memory_order_relaxed) <= budget || !diskPlans()) return;
    std::unique_lock trim(plans.trimMutex, std::try_to_lock);
    if (!trim.owns_lock()) return;
    std::vector<std::shared_ptr<SourceEntry>> sources;
    {
        std::lock_guard lock(plans.registryMutex);
        std::erase_if(plans.sources, [](const auto& weak) { return weak.expired(); });
        sources.reserve(plans.sources.size());
        for (const auto& weak : plans.sources) {
            if (auto source = weak.lock()) sources.push_back(std::move(source));
        }
    }
    struct Owner {
        SourceEntry* source;
        std::uint64_t used;
    };
    struct Candidate {
        std::uint64_t used = 0;
        const IrResourcePlan* plan = nullptr;
        std::vector<Owner> owners;
    };
    std::vector<Candidate> candidates;
    std::unordered_map<const IrResourcePlan*, std::size_t> candidateOf;
    for (const auto& source : sources) {
        std::unique_lock lock(source->mutex, std::try_to_lock);
        if (!lock.owns_lock() || !evictablePlan(*source)) continue;
        const auto [found, inserted] = candidateOf.try_emplace(source->plan.get(), candidates.size());
        if (inserted) candidates.push_back({0, source->plan.get(), {}});
        auto& candidate = candidates[found->second];
        candidate.used = std::max(candidate.used, source->planUsed);
        candidate.owners.push_back({source.get(), source->planUsed});
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& left, const Candidate& right) { return left.used < right.used; });
    const auto target = budget / 4u * 3u;
    std::vector<std::shared_ptr<const IrResourcePlan>> released;
    for (const auto& candidate : candidates) {
        if (plans.heldBytes.load(std::memory_order_relaxed) <= target) break;
        std::vector<std::unique_lock<std::mutex>> locks;
        locks.reserve(candidate.owners.size());
        for (const auto& owner : candidate.owners) {
            std::unique_lock lock(owner.source->mutex, std::try_to_lock);
            if (!lock.owns_lock() || owner.source->plan.get() != candidate.plan || !evictablePlan(*owner.source) || owner.source->planUsed != owner.used) break;
            locks.push_back(std::move(lock));
        }
        if (locks.size() != candidate.owners.size() || candidate.owners.front().source->plan.use_count() != static_cast<long>(candidate.owners.size())) continue;
        if (compactPlans()) {
            std::vector<SourceEntry*> owners;
            owners.reserve(candidate.owners.size());
            for (const auto& owner : candidate.owners) owners.push_back(owner.source);
            keepCompactPlan(owners);
        }
        for (const auto& owner : candidate.owners) released.push_back(takePlan(*owner.source));
        plans.evictions.fetch_add(candidate.owners.size(), std::memory_order_relaxed);
    }
    plans.trimmedTo.store(plans.heldBytes.load(std::memory_order_relaxed), std::memory_order_relaxed);
    if (compactPlans()) trimCompactPlans(sources);
}

void trimResourcePlansOverBudget() {
    const auto budget = resourcePlanBudgetBytes().load(std::memory_order_relaxed);
    if (resourcePlans().heldBytes.load(std::memory_order_relaxed) < resourcePlans().trimmedTo.load(std::memory_order_relaxed) + budget / 8u) return;
    trimResourcePlans(budget);
}

std::shared_ptr<SourceEntry> getSource(const RecompileRequest& request, ShaderPreparationContext* preparation = nullptr, bool reclaim = true, const SourceHandle* preparedHandle = nullptr) {
    static PrimedSharedMutex mutex;
    // Entries whose code hashes alike share a bucket; the code comparison picks the right one.
    static std::unordered_map<std::vector<std::uint64_t>, std::vector<std::shared_ptr<SourceEntry>>, SourceKeyHash> sources;
    struct SourceKeyStorage {};
    auto& key = HostThreadLocal<std::vector<std::uint64_t>, SourceKeyStorage>();
    RecompileCacheKey::Build(request, key);
    key.push_back(HostSubgroupSize(request));
    const auto find = [&]() -> std::shared_ptr<SourceEntry> {
        const auto found = sources.find(key);
        if (found == sources.end()) return nullptr;
        for (const auto& entry : found->second) {
            if (std::equal(entry->code.begin(), entry->code.end(), request.shader.code.begin(), request.shader.code.end())) return entry;
        }
        return nullptr;
    };
    std::shared_ptr<SourceEntry> source;
    {
        std::shared_lock lock(mutex);
        source = find();
    }
    if (source == nullptr) {
        std::unique_lock lock(mutex);
        source = find();
        if (source == nullptr) {
            source = std::make_shared<SourceEntry>();
            source->code.assign(request.shader.code.begin(), request.shader.code.end());
            source->linkedCallFallbacks.assign(request.context.linkedCallFallbacks.begin(), request.context.linkedCallFallbacks.end());
            source->splitState.assign(request.context.splitState.begin(), request.context.splitState.end());
            auto& bucket = sources[key];
            if (!bucket.empty()) {
                // A second entry under one key is a code hash collision (or the unhashed key with
                // identical code, which cannot happen); each is reported under the profile switch.
                static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
                static std::uint64_t collisions = 0;
                ++collisions;
                if (profile) ShaderRecompiler::ProfileLine("[recompile] source key collision %llu: %zu entries share a key (%zu code words)\n", static_cast<unsigned long long>(collisions), bucket.size() + 1, request.shader.code.size());
            }
            bucket.push_back(source);
            auto& plans = resourcePlans();
            std::lock_guard registry(plans.registryMutex);
            plans.sources.push_back(source);
        }
    }
    {
        std::lock_guard lock(source->mutex);
        if (source->plan == nullptr) {
            const bool hasPreparedArtifact = preparedHandle != nullptr && preparedHandle->artifact != nullptr;
            if (hasPreparedArtifact && (preparedHandle->source != source || !MatchesPreparedShader(request, *preparedHandle))) throw std::runtime_error("ShaderRecompiler: prepared artifact does not match the resource plan source");
            if (FailureMemo() && source->planFailure) std::rethrow_exception(source->planFailure);
            const bool disk = diskPlans();
            const bool reload = !source->planKey.empty();
            std::vector<std::byte> planKey;
            if (disk) {
                if (reload) planKey = source->planKey;
                else ShaderDiskCache::BuildPlanKey(request, HostSubgroupSize(request), planKey);
                const auto shaderHash = reload ? source->planShaderHash : request.shader.codeAddress;
                const StageClock clock(TranslationStage::PlanLoad);
                if (reload) source->plan = loadCompactPlan(*source);
                if (source->plan == nullptr) {
                    source->plan = ShaderDiskCache::LoadSharedPlan(planKey, shaderHash);
                    if (source->plan != nullptr && reload) resourcePlans().reloads.fetch_add(1, std::memory_order_relaxed);
                }
                if (source->plan != nullptr && !reload) {
                    source->planKey = planKey;
                    source->planShaderHash = shaderHash;
                }
            }
            if (source->plan == nullptr) {
                try {
                    ResourceProgram resource(request, preparation, reclaim);
                    source->plan = std::move(resource.plan);
                    if (!hasPreparedArtifact && std::ranges::none_of(source->variants, [&](const auto& variant) { return sameLayout(variant->layout, request.layout) && variant->artifact.leanOverhead == request.target.leanOverhead; })) {
                        if (reclaim) resource.program->ReleaseUseArena();
                        source->program = std::move(resource.program);
                    }
                } catch (...) {
                    if (FailureMemo()) source->planFailure = std::current_exception();
                    throw;
                }
                if (disk) {
                    if (!reload) {
                        source->planKey = planKey;
                        source->planShaderHash = request.shader.codeAddress;
                    }
                    const StageClock clock(TranslationStage::PlanStore);
                    ShaderDiskCache::StorePlan(std::move(planKey), source->plan);
                }
            }
            holdPlan(*source);
        }
    }
    return source;
}

std::shared_ptr<const IrResourcePlan> acquirePlan(const RecompileRequest& request, const std::shared_ptr<SourceEntry>& source, bool runtimeCapture, const SourceHandle* preparedHandle = nullptr) {
    for (;;) {
        {
            std::lock_guard lock(source->mutex);
            if (source->plan != nullptr || reloadPlan(*source)) {
                if (runtimeCapture) source->runtimeCaptured = true;
                source->planUsed = resourcePlans().clock.fetch_add(1, std::memory_order_relaxed) + 1u;
                return source->plan;
            }
        }
        if (getSource(request, nullptr, true, preparedHandle) != source) throw std::runtime_error("ShaderRecompiler: resource plan source changed while reloading");
    }
}

void releaseUndrawnPlan(const SourceHandle& handle) {
    if (handle.source == nullptr || !diskPlans()) return;
    std::shared_ptr<const IrResourcePlan> released;
    std::lock_guard lock(handle.source->mutex);
    if (!handle.source->runtimeCaptured) released = takePlan(*handle.source);
}

std::array<std::uint32_t, 3> partialThreads(const RecompileRequest& request) {
    return request.context.compute ? request.context.compute->partialThreads : std::array<std::uint32_t, 3>{};
}

std::uint64_t nextVariantId() {
    static std::atomic<std::uint64_t> variants{0};
    return variants.fetch_add(1, std::memory_order_relaxed) + 1;
}

template<typename TStep>
auto recordEmissionFailure(std::exception_ptr* emissionFailure, TStep&& step) -> decltype(step()) {
    try {
        return step();
    } catch (const std::bad_alloc&) {
        throw;
    } catch (...) {
        if (emissionFailure != nullptr) *emissionFailure = std::current_exception();
        throw;
    }
}

void prepareInterface(const RecompileRequest& request, IrProgram& program) {
    const StageClock clock(TranslationStage::Interface);
    program.SetEmitValidated(false);
    const auto inputInfo = RequestInputInfo(request);
    constexpr DeadCodeEliminator deadCodeEliminator;
    constexpr ResourceMaterializer resourceMaterializer;
    const bool nativeSampleOffsets = request.target.nonConstantImageOffsets && std::find(request.target.supportedCapabilities.begin(), request.target.supportedCapabilities.end(), spv::CapabilityImageGatherExtended) != request.target.supportedCapabilities.end();
    resourceMaterializer.ApplyStaticInterface(program, nativeSampleOffsets);

    constexpr ConstantFolder constantFolder;
    if (request.shader.stage == ShaderStage::Vertex && constantFolder.FoldVertexLaneBounds(program, HostSubgroupSize(request), request.target.spirvVersion)) {
        constantFolder.Fold(program);
    }

    deadCodeEliminator.RemoveIdentities(program);
    constexpr RedundantValueEliminator redundantValueEliminator;
    static_cast<void>(redundantValueEliminator.Eliminate(program));
    deadCodeEliminator.Eliminate(program);

    constexpr ShaderInfoCollector shaderInfoCollector;
    shaderInfoCollector.Collect(program, inputInfo);
    if (BindlessLowering(request) && ResourceMaterializer::UsesBindlessImages(program.Info(), program.Resources().stage)) {
        program.Info().usesDma = true;
        program.Info().usesFaultBuffer = true;
    }
}

bool sameBindings(const CompiledBindingLayout& left, const CompiledBindingLayout& right) {
    return left.pushConstantOffsetBytes == right.pushConstantOffsetBytes && left.pushConstantSizeBytes == right.pushConstantSizeBytes && left.layout == right.layout;
}

const CompiledVariant* emittedVariant(const SourceEntry& source, const IrProgram& program, const CompiledBindingLayout& bindings, bool registration, std::uint32_t leanOverhead, std::optional<bool> discardedTwoLanes = std::nullopt) {
    for (const auto& emitted : source.emitted) {
        const auto twoLanes = emitted.discardedWords != 0u ? std::optional<bool>(emitted.twoLanes) : std::nullopt;
        if (emitted.program != &program || twoLanes != discardedTwoLanes || !sameBindings(emitted.bindings, bindings) || emitted.runtimeFields != learnedFieldsOf(program.Info())) continue;
        for (const auto& variant : source.variants) {
            if (variant->artifact.variantId == emitted.variantId && variant->artifact.registrationModule == registration && variant->artifact.leanOverhead == leanOverhead) return variant.get();
        }
    }
    return nullptr;
}

const EmittedLayout* discardedRegistration(const SourceEntry& source, const IrProgram& program, const CompiledBindingLayout& bindings, std::size_t limit) {
    const auto found = std::ranges::find_if(source.emitted, [&](const EmittedLayout& emitted) { return emitted.program == &program && emitted.discardedWords > limit && sameBindings(emitted.discarded, bindings); });
    return found != source.emitted.end() ? &*found : nullptr;
}

CompiledVariant reusedVariant(const RecompileRequest& request, const CompiledVariant& emitted, std::uint64_t variantId) {
    CompiledVariant reused{request.layout, {}, emitted.bindings, emitted.artifact, {}};
    reused.artifact.variantId = variantId;
    return reused;
}

CompiledVariant emitVariant(const RecompileRequest& request, IrProgram& program, SourceEntry* source = nullptr) {
    const auto inputInfo = RequestInputInfo(request);
    constexpr BindingAllocator bindingAllocator;
    bool registration = request.target.registrationModules && request.shader.stage == ShaderStage::Fragment;
    program.Metadata().bindingLayoutComplete = false;
    {
        const auto learned = learnedFieldsSlot();
        auto& buffers = program.Info().buffers;
        for (std::size_t index = 0; index < buffers.size(); ++index) buffers[index].runtimeFields = learned.buffers != nullptr && !registration && index < learned.buffers->size() ? (*learned.buffers)[index] : std::uint8_t{0};
        auto& images = program.Info().imageRuntimeFields;
        images.clear();
        if (learned.images != nullptr && !registration && std::ranges::any_of(*learned.images, [](std::uint8_t fields) { return fields != 0u; })) {
            images.assign(program.Info().images.size(), 0u);
            for (std::size_t index = 0; index < images.size() && index < learned.images->size(); ++index) images[index] = (*learned.images)[index];
        }
    }
    const bool stencilReplay = request.shader.stage == ShaderStage::Fragment && std::ranges::any_of(program.Info().outputs, [](const StageOutput& output) { return output.kind == StageOutputKind::StencilRef; }) && std::ranges::find(request.target.supportedCapabilities, static_cast<std::uint32_t>(spv::CapabilityStencilExportEXT)) == request.target.supportedCapabilities.end();
    StageClock clock(TranslationStage::Bindings);
    auto bindings = bindingAllocator.Allocate(program, request.layout, registration, stencilReplay);
    std::optional<EmittedLayout> record;
    if (source != nullptr) {
        if (const auto* emitted = emittedVariant(*source, program, bindings, registration, request.target.leanOverhead)) return reusedVariant(request, *emitted, nextVariantId());
        record.emplace();
        record->program = &program;
        record->runtimeFields = learnedFieldsOf(program.Info());
    }
    clock.Next(TranslationStage::Finish);

    SpirvTargetOptions targetOptions {};
    targetOptions.vulkanVersion = request.target.vulkanVersion;
    targetOptions.spirvVersion = request.target.spirvVersion;
    targetOptions.subgroupSize = HostSubgroupSize(request) == 1u ? 1u : PixelWave32Subgroups(request) ? 32u : request.target.subgroupSize;
    targetOptions.bdaAbiVersion = request.target.bdaAbiVersion;
    targetOptions.supportedCapabilities = request.target.supportedCapabilities;
    targetOptions.supportedExtensions = request.target.supportedExtensions;
    targetOptions.nonConstantImageOffsets = request.target.nonConstantImageOffsets;
    targetOptions.shaderImageMinLod = request.target.shaderImageMinLod;
    targetOptions.genericCompute = GenericCompute(request);
    targetOptions.narrowSubgroupClock = request.target.narrowSubgroupClock;
    targetOptions.float64DenormPreserve = request.target.float64DenormPreserve;
    targetOptions.depthRangeRemap = request.target.depthRangeRemap;
    targetOptions.registrationModules = registration;
    targetOptions.fragmentDescriptorSet = request.target.registrationModules;
    targetOptions.float16DenormPreserve = request.target.float16DenormPreserve;
    targetOptions.spannedWaves = request.target.spannedWaves;
    targetOptions.spannedAnySubgroup = request.target.spannedAnySubgroup;
    targetOptions.robustBufferAccess2 = request.target.robustBufferAccess2;
    targetOptions.exactRobustLoads = request.target.exactRobustLoads;
    targetOptions.float32FlushToZero = HardwareFloat32Flush(request);
    targetOptions.float32DenormPreserve = request.target.float32DenormPreserve;
    targetOptions.fusedExactArithmetic = request.target.fusedExactArithmetic;
    targetOptions.largePixelFunctionLdsBuffer = request.target.largePixelFunctionLdsBuffer;
    targetOptions.pixelFunctionStorageDwords = request.target.pixelFunctionStorageDwords;
    targetOptions.meshBarycentricPixel = request.shader.stage == ShaderStage::Fragment && request.graphics && request.graphics->mesh;
    if (request.shader.stage == ShaderStage::Mesh && request.graphics && request.graphics->meshBarycentrics) {
        const auto& paired = *request.graphics->meshBarycentrics;
        const auto emulated = DescribeEmulatedInterface(paired.parameters, paired.emulation, true);
        const auto& layout = emulated.layout;
        targetOptions.meshBarycentricVertex = true;
        targetOptions.barycentricSmoothLocation = layout.smoothLocation;
        targetOptions.barycentricLinearLocation = layout.linearLocation;
        targetOptions.barycentricPositionsLocation = layout.positionsLocation;
        targetOptions.meshExportedLocations = emulated.passed;
        for (const auto& parameter : emulated.perVertex) targetOptions.meshPerVertexLocations.emplace_back(parameter.sourceLocation, parameter.location);
        if (!request.graphics->mesh || !request.target.mesh) throw std::runtime_error("barycentric emulation on the mesh path needs a mesh configuration and a device with mesh shaders");
        const auto& config = *request.graphics->mesh;
        const auto& limits = *request.target.mesh;
        if (config.provokingVertex != 0u) throw std::runtime_error("barycentric emulation on the mesh path is only measured with the first provoking vertex");
        const std::uint64_t perVertexParameters = emulated.perVertex.size();
        const std::uint64_t sharedBytes = 16ull * config.maxVertices * (1u + perVertexParameters) + DeviceMemoryLdsBytes(request);
        if (sharedBytes > limits.maxSharedMemoryBytes) throw std::runtime_error("barycentric emulation on the mesh path needs " + std::to_string(sharedBytes) + " bytes of mesh shared memory for " + std::to_string(config.maxVertices) + " vertices, the device allows " + std::to_string(limits.maxSharedMemoryBytes));
        MeshOutputUse use;
        std::set<std::uint32_t> flatLocations;
        for (const auto& output : program.Info().outputs) {
            if (output.kind == StageOutputKind::Parameter && std::ranges::find(targetOptions.meshExportedLocations, output.location) != targetOptions.meshExportedLocations.end()) flatLocations.insert(output.location);
            if (output.kind == StageOutputKind::ClipDistance) use.clipDistances = std::max(use.clipDistances, output.index + 1u);
            if (output.kind == StageOutputKind::CullDistance) use.cullDistances = std::max(use.cullDistances, output.index + 1u);
            if (output.kind == StageOutputKind::Layer) use.layer = true;
        }
        use.flatParameters = static_cast<std::uint32_t>(flatLocations.size());
        use.perVertexParameters = static_cast<std::uint32_t>(perVertexParameters);
        use.clipVaryings = emulated.barycentrics;
        const auto budget = MeshBarycentricOutputBudget(config, limits, use);
        if (budget.components > limits.maxOutputComponents) throw std::runtime_error("barycentric emulation on the mesh path needs " + std::to_string(budget.components) + " mesh output components (" + std::to_string(budget.vertexLocations) + " per-vertex and " + std::to_string(budget.primitiveLocations) + " per-primitive locations), the device allows " + std::to_string(limits.maxOutputComponents));
        if (budget.bytes > limits.maxOutputMemoryBytes) throw std::runtime_error("barycentric emulation on the mesh path needs " + std::to_string(budget.bytes) + " bytes of mesh output memory, the device allows " + std::to_string(limits.maxOutputMemoryBytes));
    }
    targetOptions.waveLdsMemoryBarriers = request.target.waveLdsMemoryBarriers;
    targetOptions.deviceScopeLdsMemoryBarriers = request.target.deviceScopeLdsMemoryBarriers;
    targetOptions.ldsLockFences = request.target.ldsLockFences;
    targetOptions.deviceAtomicWorkgroupMemoryBarriers = request.target.deviceAtomicWorkgroupMemoryBarriers;
    targetOptions.meshWindowBuffer = request.target.meshWindowBuffer;
    targetOptions.float16WidenNans = request.target.float16WidenNans;
    targetOptions.float16NarrowNans = request.target.float16NarrowNans;
    targetOptions.meshInlineFunctions = request.target.meshInlineFunctions;
    targetOptions.spannedShuffleThroughMemory = request.target.spannedShuffleThroughMemory;
    targetOptions.twoLaneSpanReadInline = request.target.twoLaneSpanReadInline;
    targetOptions.leanOverhead = request.target.leanOverhead;
    targetOptions.spannedUnreachableStays = request.target.spannedUnreachableStays || request.target.spannedUnreachableVerify;
    targetOptions.spannedUnreachableVerify = request.target.spannedUnreachableVerify;
    targetOptions.bindlessImages = BindlessLowering(request);
    targetOptions.programValidated = program.EmitValidated();
    if (registration) targetOptions.wordLimit = request.target.registrationWordLimit;

    constexpr SpirvEmitter spirvEmitter;
    const LeanBufferProgramScope leanBufferProgram(request.shader.codeAddress);
    const SyncedRuntimeBufferEmissionScope syncedRuntimeBuffers(RuntimeBufferDescriptors::SyncedTaken(request.shader.codeAddress, request.shader.code.size()));
    const BvhNodeFetch::EmissionScope bvhNodeFetch(request.shader.codeAddress);
    CompiledShaderArtifact result;
    result.variantId = nextVariantId();
    SpirvEmitInfo emitted;
    const auto recordEmitted = [&] {
        if (!record) return;
        record->variantId = result.variantId;
        record->bindings = bindings;
        source->emitted.push_back(std::move(*record));
    };
    const EmittedLayout* discarded = record && registration && program.EmitValidated() ? discardedRegistration(*source, program, bindings, request.target.registrationWordLimit) : nullptr;
    bool twoLanes = discarded != nullptr && discarded->twoLanes;
    const auto emitMerged = [&] {
        const auto factor = BdaAbi::WorkgroupMergeFactor(targetOptions.leanOverhead);
        try {
            auto words = spirvEmitter.Emit(program, inputInfo, bindings, targetOptions, &emitted);
            if (factor > 1u) std::fprintf(stderr, "[merge-workgroups] 0x%llx runs %u guest workgroups per host workgroup\n", static_cast<unsigned long long>(request.shader.codeAddress), factor);
            return words;
        } catch (const WorkgroupMergeUnsupported& error) {
            std::fprintf(stderr, "[merge-workgroups] 0x%llx keeps one guest workgroup per host workgroup: %s\n", static_cast<unsigned long long>(request.shader.codeAddress), error.what());
            targetOptions.leanOverhead &= ~BdaAbi::CodegenMergeMask;
            targetOptions.programValidated = true;
            targetOptions.instructionsIndexed = false;
            return spirvEmitter.Emit(program, inputInfo, bindings, targetOptions, &emitted);
        }
    };
    if (discarded != nullptr) {
        if (twoLanes) targetOptions.spannedWaves = false;
    } else {
        clock.Next(TranslationStage::Emit);
        try {
            result.spirv = emitMerged();
        } catch (const SpannedWaveUnsupported& error) {
            std::fprintf(stderr, "[spanned-wave] 0x%llx falls back to two lanes per invocation: %s\n", static_cast<unsigned long long>(request.shader.codeAddress), error.what());
            twoLanes = true;
            targetOptions.spannedWaves = false;
            targetOptions.programValidated = true;
            result.spirv = emitMerged();
        }
        program.SetEmitValidated(true);
    }
    if (record) record->twoLanes = twoLanes;
    if (registration && (discarded != nullptr || emitted.words > request.target.registrationWordLimit)) {
        registration = false;
        if (record) {
            record->discardedWords = discarded != nullptr ? discarded->discardedWords : emitted.words;
            record->discarded = bindings;
        }
        program.Metadata().bindingLayoutComplete = false;
        clock.Next(TranslationStage::Bindings);
        bindings = bindingAllocator.Allocate(program, request.layout, false, stencilReplay);
        if (const auto* full = source != nullptr ? emittedVariant(*source, program, bindings, false, request.target.leanOverhead, twoLanes) : nullptr) {
            recordEmitted();
            return reusedVariant(request, *full, result.variantId);
        }
        targetOptions.registrationModules = false;
        targetOptions.programValidated = true;
        targetOptions.instructionsIndexed = discarded == nullptr;
        targetOptions.wordLimit = std::numeric_limits<std::size_t>::max();
        clock.Next(TranslationStage::Emit);
        result.spirv = emitMerged();
    }
    clock.Next(TranslationStage::Finish);
    if (!emitted.keptPastUnreachable.empty()) std::fprintf(stderr, "[spanned-wave] 0x%llx keeps spanned waves past an OpUnreachable (APS5_SPANNED_UNREACHABLE_STAYS%s); counting it as an exit would refuse: %s\n", static_cast<unsigned long long>(request.shader.codeAddress), targetOptions.spannedUnreachableVerify ? ", verified as specialization-switch defaults" : "", emitted.keptPastUnreachable.c_str());
    result.registrationModule = registration;
    if (request.shader.stage == ShaderStage::Mesh && request.graphics) result.meshBarycentrics = request.graphics->meshBarycentrics;
    result.layerReplaySafe = emitted.instructions.storageOrder ? LayerReplaySafe(program, emitted.instructions.values, emitted.instructions.counts) : LayerReplaySafe(program);
    result.bindlessHeap = BindlessLowering(request) && ResourceMaterializer::UsesBindlessImages(program.Info(), program.Resources().stage);
    if (result.bindlessHeap) ResourceMaterializer::RegisterBindlessInterfaces(program.Info(), program.Resources().stage);
    result.stencilReplaySafe = (request.shader.stage == ShaderStage::Vertex || stencilReplay) && StencilReplaySafe(program, stencilReplay && StencilReplayNeedsStore(program, request.target.supportedCapabilities));
    result.bdaWrites = program.Info().bdaWrites;
    if (stencilReplay) {
        result.stencilReferences = StencilReferenceValues(program, request.context.pixel.has_value() && request.context.pixel->stencilOperationValueExport ? 8u : 0u);
        result.stencilReferenceDword = bindings.layout.stencilReferenceDword;
    }

    result.bdaAbiVersion = program.Info().usesDma || program.Info().usesFaultBuffer ? request.target.bdaAbiVersion : 0u;
    result.windowLaneGuards = emitted.instructions.counts[static_cast<std::size_t>(IrOpcode::WindowLaneGuard)];
    result.descriptorFaults = emitted.instructions.counts[static_cast<std::size_t>(IrOpcode::DescriptorFault)];
    result.memoryOffsetDword = bindings.layout.memoryOffsetDword;
    result.shaderDataDwords = bindings.layout.ShaderDataDwords();
    result.imageMetadataDword = bindings.layout.ImageMetadataDword();
    result.runtimeImageCount = bindings.layout.runtimeImageCount;
    result.hostSubgroupSize = emitted.anySubgroupSize ? 0u : HostSubgroupSize(request);
    result.leanOverhead = request.target.leanOverhead;
    result.fullSubgroups = emitted.fullSubgroups;
    result.functionLdsBuffer = emitted.functionLdsBuffer;
    result.meshWindowBuffer = emitted.meshWindowBuffer;
    result.dispatchThreadLimit = bindings.layout.dispatchThreadLimit;
    result.splitStateLanes = emitted.splitStateLanes;
    result.scratchPoolSlotDwords = emitted.scratchPoolSlotDwords;
    result.vertexOffsetSgpr = program.Info().vertexOffsetSgpr;
    result.instanceOffsetSgpr = program.Info().instanceOffsetSgpr;
    result.vertexOffsetShared = program.Info().vertexOffsetShared;
    result.instanceOffsetShared = program.Info().instanceOffsetShared;
    result.vertexOffsetConflict = program.Info().vertexOffsetConflict;
    result.instanceOffsetConflict = program.Info().instanceOffsetConflict;
    for (const auto& output : program.Info().outputs) {
        if (output.kind == StageOutputKind::Parameter) result.parameterExports.push_back(output.location);
    }
    if (request.shader.stage == ShaderStage::Fragment) {
        result.fragmentParameters = DescribeFragmentParameters(program, emitted.instructions, inputInfo);
        const auto& inputs = program.Info().inputs;
        const auto reads = [&](StageInputKind kind) { return std::any_of(inputs.begin(), inputs.end(), [&](const auto& input) { return input.kind == kind; }); };
        if (program.Metadata().barycentricEmulation) result.barycentricEmulation = {true, reads(StageInputKind::BaryCoordSmooth), reads(StageInputKind::BaryCoordNoPerspective), program.Info().smoothOffsetBarycentrics};
    }
    if (request.shader.stage == ShaderStage::Vertex || request.shader.stage == ShaderStage::Local) {
        if (inputInfo.vertex == nullptr) throw std::runtime_error("vertex input metadata is missing");
        for (const auto& input : program.Info().inputs) {
            if (input.kind != StageInputKind::Parameter) continue;
            if (input.location >= static_cast<std::uint32_t>(inputInfo.vertex->resourcesNum)) throw std::runtime_error("vertex attribute location exceeds resource count");
            result.vertexInputs.push_back({input.location, input.componentCount, inputInfo.vertex->resourcesDst[input.location].fetchIndex});
            if (inputInfo.vertex->fetchEmbedded) {
                emitted.instructions.ForEachInStorage(program, {IrOpcode::GetAttribute}, [&](const IrValue* instruction) {
                    if (instruction->Argument(0)->Resolve()->ImmediateU32() == input.location) result.vertexInputs.back().outputMask |= 1u << instruction->Argument(1)->Resolve()->ImmediateU32();
                });
            }
        }
    }

    const bool embedded = !result.vertexInputs.empty() && inputInfo.vertex != nullptr && inputInfo.vertex->fetchEmbedded;
    if (embedded) PrepareVertexInputSpecialization(result);
#if ANYPS5_ENABLE_SPIRV_TOOLS
    result.spirv = ValidateAndOptimizeSpirv(result.spirv, request.target.vulkanVersion, request.target.spirvVersion, request.target.nonConstantImageOffsets, !embedded);
    if (embedded) {
        std::array<std::uint32_t, ShaderVertexStageInfo::MaxResources> classes{};
        for (std::uint32_t kind = 1u; kind < 3u; ++kind) {
            classes.fill(kind);
            const auto specialized = SpecializeVertexInputTypes(result, classes);
            static_cast<void>(ValidateAndOptimizeSpirv(specialized, request.target.vulkanVersion, request.target.spirvVersion, request.target.nonConstantImageOffsets, false));
        }
    }
#endif
    result.atomicLockTable = declaresAtomicLockTable(result.spirv.Words());
    recordEmitted();

    return {request.layout, {}, std::move(static_cast<CompiledBindingLayout&>(bindings)), std::move(result)};
}

struct InjectedNanFailures {
    std::atomic<std::uint32_t> remaining{0};
    std::atomic<bool> includingExact{false};
};

InjectedNanFailures& injectedNanFailures() {
    static InjectedNanFailures failures;
    return failures;
}

void throwInjectedNanFailure(const RecompileRequest& request) {
    auto& injected = injectedNanFailures();
    if (injected.remaining.load(std::memory_order_relaxed) == 0u || !NanSpeculationApplied(request.shader.codeAddress)) return;
    if (!injected.includingExact.load(std::memory_order_relaxed) && NanSpeculationSuppressed(request.shader.codeAddress)) return;
    auto left = injected.remaining.load(std::memory_order_relaxed);
    while (left != 0u && !injected.remaining.compare_exchange_weak(left, left - 1u, std::memory_order_relaxed)) {}
    if (left != 0u) throw std::runtime_error("injected NaN speculation failure");
}

CompiledVariant compileVariant(const RecompileRequest& request, IrProgram program, std::exception_ptr* emissionFailure = nullptr) {
    return recordEmissionFailure(emissionFailure, [&] {
        prepareInterface(request, program);
        auto variant = emitVariant(request, program);
        throwInjectedNanFailure(request);
        variant.info = std::move(program).TakeCompiledInfo();
        return variant;
    });
}

bool specConstantFormats() {
    static const bool enabled = [] {
        const char* value = std::getenv("APS5_SPEC_CONSTANT_FORMATS");
        return value != nullptr && std::string_view(value) == "1";
    }();
    return enabled;
}

bool sharedFormatConstant(std::uint32_t id) {
    return specConstantFormats() && PipelineSpecialization::IsBufferFormat(id);
}

std::uint64_t moduleKeyWord(const PipelineSpecializationConstant& constant) {
    return (static_cast<std::uint64_t>(constant.id) << 32u) | (sharedFormatConstant(constant.id) ? 0u : constant.value);
}

struct RuntimeSpecializationTotals {
    std::atomic<std::uint64_t> layouts{0};
    std::atomic<std::uint64_t> modules{0};
    std::atomic<std::uint64_t> lowered{0};
    std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(SpecializationTableRefusal::Count)> refused{};
    std::atomic<std::uint64_t> reportedModules{0};
};

RuntimeSpecializationTotals& runtimeSpecializationTotals() {
    static RuntimeSpecializationTotals totals;
    return totals;
}

std::uint32_t specializationTableBinding() {
    return RuntimeAbi::SpecializationTableBinding(RuntimeAbi::Stage::Main);
}

struct SpecializationTableLayout {
    std::vector<std::uint32_t> masked;
    std::vector<std::uint32_t> lowered;
    std::vector<std::pair<std::uint32_t, SpecializationTableRefusal>> refused;
};

std::shared_ptr<const SpecializationTableLayout> specializationTableLayout(const CompiledShaderArtifact& artifact, std::span<const std::uint32_t> candidates) {
    std::vector<std::uint64_t> key{artifact.variantId};
    key.insert(key.end(), candidates.begin(), candidates.end());
    static std::mutex mutex;
    static std::map<std::vector<std::uint64_t>, std::shared_ptr<const SpecializationTableLayout>> layouts;
    {
        std::lock_guard lock(mutex);
        if (const auto found = layouts.find(key); found != layouts.end()) return found->second;
    }
    auto lowered = AnalyzeSpecializationTable(artifact.spirv.Words(), candidates);
    auto layout = std::make_shared<SpecializationTableLayout>();
    layout->lowered = std::move(lowered.lowered);
    layout->refused = std::move(lowered.refused);
    for (const auto id : candidates) {
        if (std::ranges::find(layout->refused, id, &std::pair<std::uint32_t, SpecializationTableRefusal>::first) == layout->refused.end()) layout->masked.push_back(id);
    }
    std::lock_guard lock(mutex);
    const auto [found, inserted] = layouts.emplace(std::move(key), std::move(layout));
    if (inserted) {
        auto& totals = runtimeSpecializationTotals();
        totals.layouts.fetch_add(1, std::memory_order_relaxed);
        totals.lowered.fetch_add(found->second->lowered.size(), std::memory_order_relaxed);
        for (const auto& [id, reason] : found->second->refused) totals.refused.at(static_cast<std::size_t>(reason)).fetch_add(1, std::memory_order_relaxed);
    }
    return found->second;
}

std::uint64_t heapLayoutSignature(const DescriptorBindingPlan& plan) {
    std::uint64_t hash = 0xcbf29ce484222325ull;
    const auto mix = [&](std::uint64_t word) {
        hash ^= word;
        hash *= 0x100000001b3ull;
    };
    for (const auto& constant : plan.specialization) {
        if (!PipelineSpecialization::IsDescriptorDerived(constant.id)) mix((static_cast<std::uint64_t>(constant.id) << 32u) | constant.value);
    }
    for (const auto& binding : plan.bindings) {
        mix((static_cast<std::uint64_t>(binding.descriptor.binding) << 32u) | binding.descriptor.count);
        mix(static_cast<std::uint64_t>(binding.descriptor.role));
        mix(binding.resources.size());
        for (const auto resource : binding.resources) mix(resource);
    }
    return hash;
}

struct RuntimeSelection {
    std::shared_ptr<const SpecializationTableLayout> layout;
    std::vector<std::uint32_t> configurations;
    std::uint32_t row = 0;
    bool uncompacted = false;
};

RuntimeSelection runtimeSelection(const CompiledShaderArtifact& artifact, const VaryingSpecializationTable::Observed& observed, std::span<const PipelineSpecializationConstant> specialization) {
    RuntimeSelection selection;
    if (observed.varying.empty()) return selection;
    std::map<std::uint32_t, std::uint32_t> current;
    for (const auto& constant : specialization) {
        if (PipelineSpecialization::IsDescriptorDerived(constant.id) && !current.emplace(constant.id, constant.value).second) throw std::runtime_error("ShaderRecompiler: a binding plan supplies a descriptor-derived constant twice");
    }
    std::vector<std::uint32_t> candidates;
    for (const auto id : observed.varying) {
        if (current.contains(id)) candidates.push_back(id);
    }
    if (candidates.empty()) return selection;
    auto layout = specializationTableLayout(artifact, candidates);
    if (layout->lowered.empty()) return selection;
    const auto valueOf = [](const VaryingSpecializationTable::Configuration& configuration, std::uint32_t id) -> std::optional<std::uint32_t> {
        const auto found = std::ranges::lower_bound(configuration.values, id, {}, &PipelineSpecializationConstant::id);
        return found != configuration.values.end() && found->id == id ? std::optional(found->value) : std::nullopt;
    };
    std::map<std::vector<std::uint32_t>, std::set<std::uint64_t>> rows;
    for (const auto& configuration : observed.configurations) {
        const bool matches = std::ranges::all_of(layout->refused, [&](const std::pair<std::uint32_t, SpecializationTableRefusal>& refused) { return valueOf(configuration, refused.first) == current.at(refused.first); });
        if (!matches) continue;
        std::vector<std::uint32_t> row;
        row.reserve(layout->lowered.size());
        for (const auto id : layout->lowered) {
            const auto value = valueOf(configuration, id);
            if (!value) break;
            row.push_back(*value);
        }
        if (row.size() == layout->lowered.size()) rows[std::move(row)].insert(configuration.heap);
    }
    std::vector<std::uint32_t> currentRow;
    for (const auto id : layout->lowered) currentRow.push_back(current.at(id));
    const auto found = rows.find(currentRow);
    if (rows.size() < 2u || found == rows.end()) return selection;
    std::set<std::uint64_t> heaps;
    for (const auto& [row, rowHeaps] : rows) {
        if (row == currentRow) selection.row = static_cast<std::uint32_t>(selection.configurations.size() / currentRow.size());
        selection.configurations.insert(selection.configurations.end(), row.begin(), row.end());
        heaps.insert(rowHeaps.begin(), rowHeaps.end());
    }
    selection.uncompacted = heaps.size() > 1u;
    selection.layout = std::move(layout);
    return selection;
}

struct GenericRowLayout {
    std::vector<std::uint32_t> ids;
    std::string refusals;
};

std::shared_ptr<const GenericRowLayout> genericRowLayout(const CompiledShaderArtifact& artifact) {
    static std::mutex mutex;
    static std::unordered_map<std::uint64_t, std::shared_ptr<const GenericRowLayout>> layouts;
    {
        std::lock_guard lock(mutex);
        if (const auto found = layouts.find(artifact.variantId); found != layouts.end()) return found->second;
    }
    auto layout = std::make_shared<GenericRowLayout>();
    std::set<std::uint32_t> ids;
    const auto words = artifact.spirv.Words();
    for (std::size_t cursor = 5; cursor < words.size();) {
        const auto count = words[cursor] >> 16u;
        const auto op = static_cast<spv::Op>(words[cursor] & 0xffffu);
        if (count == 0u || count > words.size() - cursor) throw std::runtime_error("ShaderRecompiler: truncated SPIR-V instruction in a generic compute module");
        if (op == spv::OpFunction) break;
        if (op == spv::OpDecorate && count == 4u && words[cursor + 2u] == spv::DecorationSpecId && PipelineSpecialization::IsDescriptorDerived(words[cursor + 3u])) ids.insert(words[cursor + 3u]);
        cursor += count;
    }
    layout->ids.assign(ids.begin(), ids.end());
    if (!layout->ids.empty()) {
        const auto analysis = AnalyzeSpecializationTable(words, layout->ids);
        for (const auto& [id, reason] : analysis.refused) layout->refusals += " constant " + std::to_string(id) + " is " + SpecializationTableRefusalName(reason) + ";";
    }
    std::lock_guard lock(mutex);
    return layouts.emplace(artifact.variantId, std::move(layout)).first->second;
}

std::vector<std::uint32_t> genericRow(std::span<const std::uint32_t> ids, std::span<const PipelineSpecializationConstant> specialization, std::uint64_t codeAddress) {
    std::vector<std::uint32_t> row;
    row.reserve(ids.size());
    for (const auto id : ids) {
        const auto found = std::ranges::find(specialization, id, &PipelineSpecializationConstant::id);
        if (found == specialization.end()) throw std::runtime_error("ShaderRecompiler: the binding plan of " + GenericProgramName(codeAddress) + " supplies no value for descriptor-derived specialization constant " + std::to_string(id) + ", which APS5_GENERIC_COMPUTE reads at run time");
        row.push_back(found->value);
    }
    return row;
}

PreparedDescriptorBinding specializationTablePreparedBinding(std::span<const std::uint32_t> words) {
    PreparedDescriptorBinding entry{};
    auto& physical = entry.descriptor;
    physical.kind = DescriptorKind::StorageBuffer;
    physical.role = DescriptorRole::SpecializationTable;
    physical.descriptorSet = RuntimeAbi::DescriptorSet;
    physical.binding = specializationTableBinding();
    physical.count = 1u;
    physical.guestDescriptor.assign(words.begin(), words.end());
    return entry;
}

struct SpecializedShrink {
    std::atomic<std::uint64_t> modules{0};
    std::atomic<std::uint64_t> wordsBefore{0};
    std::atomic<std::uint64_t> wordsAfter{0};
    std::atomic<std::uint64_t> calleeFunctions{0};
    std::atomic<std::uint64_t> calleeSites{0};
    std::atomic<std::uint64_t> calleeFallbacks{0};
    std::atomic<std::uint64_t> formatModules{0};
    std::atomic<std::uint64_t> formatShared{0};
};

SpecializedShrink& specializedShrink() {
    static SpecializedShrink shrink;
    return shrink;
}

struct SpecializedModule {
    std::uint64_t specializationId = 0;
    std::vector<PipelineSpecializationConstant> specialization;
    std::vector<std::uint32_t> bindings;
    bool pushData = false;
    SpirvContentHash hash;
    mutable std::mutex mutex;
    mutable SharedSpirv::Weak spirv;
};

struct SpecializedSpirv {
    std::shared_ptr<const SpecializedModule> module;
    SharedSpirv spirv;
};

std::vector<std::uint32_t> specializeWords(const CompiledShaderArtifact& artifact, std::span<const std::uint32_t> classes, std::span<const PipelineSpecializationConstant> constants, const SpirvTarget& target, std::span<const std::uint32_t> tableIds, std::span<const std::uint32_t> tableConfigurations) {
    const StageClock clock(TranslationStage::Specialize);
    auto source = SpecializeVertexInputTypes(artifact, classes);
    std::map<std::uint32_t, std::uint32_t> supplied;
    for (const auto& constant : constants) {
        if (!supplied.emplace(constant.id, constant.value).second) throw std::runtime_error("duplicate prepared specialization ID");
    }
    std::map<std::uint32_t, std::uint32_t> values;
    std::set<std::uint32_t> retained;
    std::set<std::uint32_t> specializedIds;
    std::set<std::uint32_t> pushTypes;
    std::set<std::uint32_t> selected;
    std::optional<std::uint32_t> replaySlotBytes;
    const auto& words = source.Words();
    if (words.size() < 5u || words[0] != spv::MagicNumber) throw std::runtime_error("invalid prepared specialization module");
    for (std::size_t cursor = 5; cursor < words.size();) {
        const auto count = words[cursor] >> 16u;
        const auto op = static_cast<spv::Op>(words[cursor] & 0xffffu);
        if (count == 0u || count > words.size() - cursor) throw std::runtime_error("truncated prepared specialization instruction");
        if (!artifact.stencilReferences.empty() && op == spv::OpTypePointer && count == 4u && words[cursor + 2u] == spv::StorageClassPushConstant) pushTypes.insert(words[cursor + 3u]);
        if (op == spv::OpDecorate && count == 4u && words[cursor + 2u] == spv::DecorationSpecId) {
            if (PipelineSpecialization::IsDispatchSupplied(words[cursor + 3u])) {
                if (supplied.contains(words[cursor + 3u])) throw std::runtime_error("a dispatch specialization value is supplied at dispatch, not prepared");
                if (!retained.insert(words[cursor + 1u]).second) throw std::runtime_error("duplicate dispatch specialization");
                cursor += count;
                continue;
            }
            if (std::ranges::binary_search(tableIds, words[cursor + 3u])) {
                if (!selected.insert(words[cursor + 1u]).second) throw std::runtime_error("duplicate runtime-selected specialization");
                cursor += count;
                continue;
            }
            if (PipelineSpecialization::IsAtomicLockTable(words[cursor + 3u])) {
                if (supplied.contains(words[cursor + 3u])) throw std::runtime_error("the atomic lock table is supplied with the pipeline, not prepared");
                if (!retained.insert(words[cursor + 1u]).second) throw std::runtime_error("duplicate atomic lock table specialization");
                cursor += count;
                continue;
            }
            const auto found = supplied.find(words[cursor + 3u]);
            if (found == supplied.end()) throw std::runtime_error("missing prepared specialization value");
            if (found->first == PipelineSpecialization::MeshLayerBase || found->first == PipelineSpecialization::MeshLayerCount || sharedFormatConstant(found->first)) {
                retained.insert(words[cursor + 1u]);
                cursor += count;
                continue;
            }
            auto value = found->second;
            if (!artifact.stencilReferences.empty()) {
                if (found->first == PipelineSpecialization::StencilReferenceOffset) replaySlotBytes = value / PushData::DwordCount * NativePushSlotSize;
                if (found->first == PipelineSpecialization::StencilReferenceOffset || found->first == PipelineSpecialization::PushDataOffset) value %= PushData::DwordCount;
            }
            if (!values.emplace(words[cursor + 1u], value).second) throw std::runtime_error("duplicate prepared specialization value");
            specializedIds.insert(found->first);
        }
        cursor += count;
    }
    std::vector<std::uint32_t> materialized;
    materialized.reserve(words.size() + words.size() / 4u + 65u);
    materialized.assign(words.begin(), words.begin() + 5);
    std::size_t keptBegin = 5;
    std::size_t keptEnd = 5;
    const auto flushKept = [&](std::size_t resume) {
        materialized.insert(materialized.end(), words.begin() + keptBegin, words.begin() + keptEnd);
        keptBegin = resume;
        keptEnd = resume;
    };
    const auto keep = [&](std::size_t begin, std::size_t end) {
        if (begin != keptEnd) flushKept(begin);
        keptEnd = end;
    };
    for (std::size_t cursor = 5; cursor < words.size();) {
        const auto count = words[cursor] >> 16u;
        const auto op = static_cast<spv::Op>(words[cursor] & 0xffffu);
        if (((op == spv::OpSpecConstant || op == spv::OpSpecConstantTrue || op == spv::OpSpecConstantFalse) && count >= 3u && selected.contains(words[cursor + 2u])) || (op == spv::OpSpecConstant && count == 4u && retained.contains(words[cursor + 2u])) || (op == spv::OpDecorate && count == 4u && words[cursor + 2u] == spv::DecorationSpecId && (retained.contains(words[cursor + 1u]) || selected.contains(words[cursor + 1u])))) {
            keep(cursor, cursor + count);
        } else if (op == spv::OpSpecConstant) {
            const auto found = count == 4u ? values.find(words[cursor + 2u]) : values.end();
            if (found == values.end()) throw std::runtime_error("invalid prepared specialization constant");
            flushKept(cursor + count);
            materialized.insert(materialized.end(), {(4u << 16u) | spv::OpConstant, words[cursor + 1u], words[cursor + 2u], found->second});
        } else if (op == spv::OpMemberDecorate && count == 5u && words[cursor + 3u] == spv::DecorationOffset && pushTypes.contains(words[cursor + 1u])) {
            if (!replaySlotBytes || words[cursor + 2u] != 0u || *replaySlotBytes >= NativePushConstantSize) throw std::runtime_error("invalid stencil replay push constant slot");
            keep(cursor, cursor + count - 1u);
            flushKept(cursor + count);
            materialized.push_back(*replaySlotBytes);
        } else if (!(op == spv::OpDecorate && count == 4u && words[cursor + 2u] == spv::DecorationSpecId)) {
            keep(cursor, cursor + count);
        }
        cursor += count;
    }
    flushKept(words.size());
    if (!tableIds.empty()) {
        auto lowered = tableConfigurations.empty() ? LowerSpecializationToRow(materialized, tableIds, RuntimeAbi::DescriptorSet, specializationTableBinding()) : LowerSpecializationToSelection(materialized, tableIds, tableConfigurations, RuntimeAbi::DescriptorSet, specializationTableBinding());
        if (selected.size() != tableIds.size()) throw std::runtime_error("ShaderRecompiler: a runtime specialization table names constants the module does not declare");
        materialized = std::move(lowered.words);
    }
    materialized = SpecializeFragmentOutputs(SpecializeSpirv(std::move(materialized)), constants, specializedIds);
#if ANYPS5_ENABLE_SPIRV_TOOLS
    materialized = ValidateAndOptimizeSpirv(materialized, target.vulkanVersion, target.spirvVersion, target.nonConstantImageOffsets, true, retained.empty());
#endif
    constexpr std::uint8_t descriptorVariable = 1u;
    constexpr std::uint8_t descriptorUsed = 2u;
    std::vector<std::uint8_t> descriptorIds(std::min<std::size_t>(materialized[3], materialized.size()), 0u);
    std::set<std::uint32_t> descriptorVariables;
    std::set<std::uint32_t> usedDescriptors;
    for (std::size_t cursor = 5; cursor < materialized.size();) {
        const auto count = materialized[cursor] >> 16u;
        const auto op = static_cast<spv::Op>(materialized[cursor] & 0xffffu);
        if (op == spv::OpDecorate && count == 4u && materialized[cursor + 2u] == spv::DecorationBinding) {
            const auto id = materialized[cursor + 1u];
            if (id < descriptorIds.size()) descriptorIds[id] |= descriptorVariable;
            else descriptorVariables.insert(id);
        }
        if ((op == spv::OpAccessChain || op == spv::OpInBoundsAccessChain || op == spv::OpPtrAccessChain || op == spv::OpInBoundsPtrAccessChain || op == spv::OpLoad || op == spv::OpCopyObject || op == spv::OpArrayLength) && count >= 4u) {
            const auto id = materialized[cursor + 3u];
            if (id < descriptorIds.size()) descriptorIds[id] |= descriptorUsed;
            else usedDescriptors.insert(id);
        }
        cursor += count;
    }
    const auto unused = [&](std::uint32_t id) { return id < descriptorIds.size() ? descriptorIds[id] == descriptorVariable : descriptorVariables.contains(id) && !usedDescriptors.contains(id); };
    std::vector<std::uint32_t> compact;
    compact.reserve(materialized.size());
    compact.assign(materialized.begin(), materialized.begin() + 5);
    std::size_t compactBegin = 5;
    std::size_t compactEnd = 5;
    const auto flushCompact = [&](std::size_t resume) {
        compact.insert(compact.end(), materialized.begin() + compactBegin, materialized.begin() + compactEnd);
        compactBegin = resume;
        compactEnd = resume;
    };
    const auto compactKeep = [&](std::size_t begin, std::size_t end) {
        if (begin != compactEnd) flushCompact(begin);
        compactEnd = end;
    };
    for (std::size_t cursor = 5; cursor < materialized.size();) {
        const auto count = materialized[cursor] >> 16u;
        const auto op = static_cast<spv::Op>(materialized[cursor] & 0xffffu);
        if (op == spv::OpEntryPoint) {
            flushCompact(cursor + count);
            const auto start = compact.size();
            std::size_t interfaceIndex = 3u;
            for (; interfaceIndex < count; ++interfaceIndex) {
                const auto word = materialized[cursor + interfaceIndex];
                if ((word & 0xffu) == 0u || (word & 0xff00u) == 0u || (word & 0xff0000u) == 0u || (word & 0xff000000u) == 0u) { ++interfaceIndex; break; }
            }
            compact.insert(compact.end(), materialized.begin() + cursor, materialized.begin() + cursor + interfaceIndex);
            for (auto index = interfaceIndex; index < count; ++index) if (!unused(materialized[cursor + index])) compact.push_back(materialized[cursor + index]);
            compact[start] = (static_cast<std::uint32_t>(compact.size() - start) << 16u) | spv::OpEntryPoint;
        } else if (!((op == spv::OpVariable && unused(materialized[cursor + 2u])) || ((op == spv::OpDecorate || op == spv::OpName) && unused(materialized[cursor + 1u])))) {
            compactKeep(cursor, cursor + count);
        }
        cursor += count;
    }
    flushCompact(materialized.size());
    materialized = std::move(compact);
    auto& shrink = specializedShrink();
    const auto wordsBefore = materialized.size();
    std::vector<std::uint32_t> withoutCallees;
    if (materialized.size() >= SpirvShrinkMinimumWords()) {
        if (SpirvRedundancyEnabled()) materialized = EliminateRedundantSpirv(materialized);
        const bool outline = SpirvOutliningEnabled() && (artifact.leanOverhead & BdaAbi::CodegenNoOutline) == 0u;
        if (outline && SpirvSharedCalleesEnabled()) {
            SpirvOutlineStats stats;
            auto outlined = OutlineRepeatedSpirvRegions(materialized, &stats, true, target.genericCompute);
            if (stats.armFunctions != 0u) {
                withoutCallees = std::move(materialized);
                shrink.calleeFunctions.fetch_add(stats.armFunctions, std::memory_order_relaxed);
                shrink.calleeSites.fetch_add(stats.armCalls, std::memory_order_relaxed);
            }
            materialized = std::move(outlined);
        } else if (outline) {
            materialized = OutlineRepeatedSpirvRegions(materialized, nullptr, false, target.genericCompute);
        }
    }
    if (SpirvDeadConstantsEnabled()) materialized = EliminateDeadConstants(materialized);
#if ANYPS5_ENABLE_SPIRV_TOOLS
    if (withoutCallees.empty()) {
        materialized = ValidateAndOptimizeSpirv(materialized, target.vulkanVersion, target.spirvVersion, target.nonConstantImageOffsets, false);
    } else {
        try {
            materialized = ValidateAndOptimizeSpirv(materialized, target.vulkanVersion, target.spirvVersion, target.nonConstantImageOffsets, false);
        } catch (const std::runtime_error& error) {
            shrink.calleeFallbacks.fetch_add(1, std::memory_order_relaxed);
            std::fprintf(stderr, "[recompile] a module with shared callees (APS5_SHARED_TABLE_CALLEES) failed SPIR-V validation or optimization, so it is built without them: %.600s\n", error.what());
            materialized = OutlineRepeatedSpirvRegions(withoutCallees, nullptr, false, target.genericCompute);
            if (SpirvDeadConstantsEnabled()) materialized = EliminateDeadConstants(materialized);
            materialized = ValidateAndOptimizeSpirv(materialized, target.vulkanVersion, target.spirvVersion, target.nonConstantImageOffsets, false);
        }
    }
#endif
    shrink.modules.fetch_add(1, std::memory_order_relaxed);
    shrink.wordsBefore.fetch_add(wordsBefore, std::memory_order_relaxed);
    shrink.wordsAfter.fetch_add(materialized.size(), std::memory_order_relaxed);
    return materialized;
}

std::vector<std::byte> specializedCacheKey(const CompiledShaderArtifact& artifact, std::span<const std::uint32_t> classes, std::span<const PipelineSpecializationConstant> constants, const SpirvTarget& target, std::span<const std::uint32_t> tableIds, std::span<const std::uint32_t> tableConfigurations) {
    constexpr std::string_view tag = "specialized-spirv";
    std::vector<std::byte> key(tag.size());
    std::memcpy(key.data(), tag.data(), tag.size());
    const auto put = [&key](std::uint64_t value) {
        const auto offset = key.size();
        key.resize(offset + sizeof(value));
        std::memcpy(key.data() + offset, &value, sizeof(value));
    };
    const auto content = artifact.spirv.ContentHash();
    put(content.low);
    put(content.high);
    put((SpirvRedundancyEnabled() ? 1u : 0u) | (SpirvOutliningEnabled() && (artifact.leanOverhead & BdaAbi::CodegenNoOutline) == 0u ? 2u : 0u) | (SpirvDeadConstantsEnabled() ? 4u : 0u) | (SpirvSharedCalleesEnabled() ? 8u : 0u) | (specConstantFormats() ? 16u : 0u) | (tableIds.empty() ? 0u : 32u) | ((artifact.leanOverhead & BdaAbi::CodegenDirectBda) != 0u ? 64u : 0u));
    put(SpirvShrinkMinimumWords());
    put(artifact.vertexInputPatches.size());
    for (const auto& patch : artifact.vertexInputPatches) {
        put((static_cast<std::uint64_t>(patch.location) << 32u) | patch.word);
        for (const auto value : patch.values) put(value);
    }
    put(artifact.stencilReferences.size());
    for (const auto value : artifact.stencilReferences) put(value);
    put(artifact.vertexInputs.size());
    put(artifact.hostSubgroupSize);
    put(artifact.bdaAbiVersion);
    put(artifact.runtimeAbiVersion);
    put(classes.size());
    for (const auto value : classes) put(value);
    put(constants.size());
    for (const auto& constant : constants) put(moduleKeyWord(constant));
    put(target.vulkanVersion);
    put(target.spirvVersion);
    put(target.subgroupSize);
    put(target.bdaAbiVersion);
    put(target.fragmentShaderBarycentricEnabled);
    for (const auto value : target.maxWorkgroupSize) put(value);
    put(target.maxWorkgroupInvocations);
    put(target.maxWorkgroupSharedMemoryBytes);
    put(target.nonConstantImageOffsets);
    const auto features = RecompileCacheKey::FeatureDigest(target);
    put(features[0]);
    put(features[1]);
    put(target.mesh.has_value());
    if (const auto& mesh = target.mesh) {
        for (const auto value : mesh->maxWorkgroupSize) put(value);
        for (const auto value : {mesh->maxWorkgroupInvocations, mesh->maxSharedMemoryBytes, mesh->maxOutputVertices, mesh->maxOutputPrimitives, mesh->maxOutputComponents, mesh->maxOutputMemoryBytes, mesh->outputPerVertexGranularity, mesh->outputPerPrimitiveGranularity}) put(value);
    }
    put(target.tessellation.has_value());
    if (const auto& tessellation = target.tessellation) {
        for (const auto value : {tessellation->maxPatchSize, tessellation->maxControlPerVertexInputComponents, tessellation->maxControlPerVertexOutputComponents, tessellation->maxControlPerPatchOutputComponents, tessellation->maxControlTotalOutputComponents, tessellation->maxEvaluationInputComponents, tessellation->maxEvaluationOutputComponents}) put(value);
    }
    if (!tableIds.empty()) {
        put(tableIds.size());
        for (const auto id : tableIds) put(id);
        put(tableConfigurations.size());
        for (const auto value : tableConfigurations) put(value);
    }
    return key;
}

std::vector<std::uint32_t> cachedSpecializeWords(const CompiledShaderArtifact& artifact, std::span<const std::uint32_t> classes, std::span<const PipelineSpecializationConstant> constants, const SpirvTarget& target, std::span<const std::uint32_t> tableIds, std::span<const std::uint32_t> tableConfigurations) {
    static const bool enabled = std::getenv("APS5_NO_SPECIALIZED_CACHE") == nullptr && ShaderDiskCache::Enabled();
    if (!enabled) return specializeWords(artifact, classes, constants, target, tableIds, tableConfigurations);
    auto key = specializedCacheKey(artifact, classes, constants, target, tableIds, tableConfigurations);
    std::vector<std::uint32_t> words;
    if (ShaderDiskCache::LoadSpecialized(key, words)) return words;
    words = specializeWords(artifact, classes, constants, target, tableIds, tableConfigurations);
    ShaderDiskCache::StoreSpecialized(std::move(key), words);
    return words;
}

void keepSpecializedWords(const SharedSpirv& spirv) {
    static const std::uint64_t budget = [] {
        const char* text = std::getenv("APS5_KEEP_SPECIALIZED_MIB");
        if (text == nullptr) return std::uint64_t{0};
        char* end = nullptr;
        const auto mib = std::strtoull(text, &end, 0);
        if (end == text || *end != '\0') throw std::runtime_error("ShaderRecompiler: APS5_KEEP_SPECIALIZED_MIB must be a whole number of MiB");
        return std::min<std::uint64_t>(mib, std::numeric_limits<std::uint64_t>::max() >> 20u) << 20u;
    }();
    if (budget == 0u || spirv.empty()) return;
    static std::mutex mutex;
    static std::deque<SharedSpirv> kept;
    static std::uint64_t bytes = 0;
    std::lock_guard lock(mutex);
    kept.push_back(spirv);
    bytes += spirv.size() * sizeof(std::uint32_t);
    while (bytes > budget && !kept.empty()) {
        bytes -= kept.front().size() * sizeof(std::uint32_t);
        kept.pop_front();
    }
}

SpecializedSpirv buildSpecializedModule(const CompiledShaderArtifact& artifact, std::span<const std::uint32_t> classes, std::span<const PipelineSpecializationConstant> constants, const SpirvTarget& target, std::span<const std::uint32_t> tableIds, std::span<const std::uint32_t> tableConfigurations) {
    auto materialized = cachedSpecializeWords(artifact, classes, constants, target, tableIds, tableConfigurations);
    if (!tableIds.empty()) runtimeSpecializationTotals().modules.fetch_add(1, std::memory_order_relaxed);
    auto module = std::make_shared<SpecializedModule>();
    std::map<std::uint32_t, std::uint32_t> supplied;
    for (const auto& constant : constants) supplied.emplace(constant.id, constant.value);
    std::map<std::uint32_t, std::uint32_t> bindingNumbers;
    std::unordered_set<std::uint32_t> ldsBuffers;
    bool compute = false;
    for (std::size_t cursor = 5; cursor < materialized.size();) {
        const auto count = materialized[cursor] >> 16u;
        const auto op = static_cast<spv::Op>(materialized[cursor] & 0xffffu);
        if (op == spv::OpEntryPoint && count >= 2u) compute = materialized[cursor + 1u] == spv::ExecutionModelGLCompute;
        if (op == spv::OpDecorate && count == 4u && materialized[cursor + 2u] == spv::DecorationBinding) bindingNumbers.emplace(materialized[cursor + 1u], materialized[cursor + 3u]);
        if (op == spv::OpDecorate && count == 4u && materialized[cursor + 2u] == spv::DecorationDescriptorSet && (materialized[cursor + 3u] == PixelFunctionLdsDescriptorSet || materialized[cursor + 3u] == MeshWindowDescriptorSet || materialized[cursor + 3u] == BindlessImageAbi::HeapDescriptorSet || (compute && materialized[cursor + 3u] == WorkgroupMemoryDescriptorSet))) ldsBuffers.insert(materialized[cursor + 1u]);
        if (op == spv::OpDecorate && count == 4u && materialized[cursor + 2u] == spv::DecorationSpecId) {
            const auto id = materialized[cursor + 3u];
            if (!PipelineSpecialization::IsDispatchSupplied(id) && !PipelineSpecialization::IsAtomicLockTable(id)) module->specialization.push_back({id, supplied.at(id)});
        }
        if (op == spv::OpVariable && count >= 4u && !ldsBuffers.contains(materialized[cursor + 2u])) {
            if (const auto found = bindingNumbers.find(materialized[cursor + 2u]); found != bindingNumbers.end()) module->bindings.push_back(found->second);
            module->pushData |= materialized[cursor + 3u] == spv::StorageClassPushConstant;
        }
        cursor += count;
    }
    auto spirv = InternSpirv(std::move(materialized));
    module->hash = spirv.ContentHash();
    module->spirv = spirv.Weaken();
    module->specializationId = constants.empty() ? 0u : nextVariantId();
    keepSpecializedWords(spirv);
    return {std::move(module), std::move(spirv)};
}

struct SpecializedRebuilds {
    std::atomic<std::uint64_t> count{0};
    std::atomic<std::uint64_t> nanoseconds{0};
    std::atomic<std::uint64_t> words{0};
};

SpecializedRebuilds& specializedRebuilds() {
    static SpecializedRebuilds rebuilds;
    return rebuilds;
}

SharedSpirv specializedWords(const SpecializedModule& module, const CompiledShaderArtifact& artifact, std::span<const std::uint32_t> classes, std::span<const PipelineSpecializationConstant> constants, const SpirvTarget& target, std::span<const std::uint32_t> tableIds, std::span<const std::uint32_t> tableConfigurations) {
    std::lock_guard lock(module.mutex);
    if (auto spirv = module.spirv.Lock(); !spirv.empty()) return spirv;
    const auto started = std::chrono::steady_clock::now();
    auto spirv = InternSpirv(cachedSpecializeWords(artifact, classes, constants, target, tableIds, tableConfigurations));
    auto& rebuilds = specializedRebuilds();
    rebuilds.count.fetch_add(1, std::memory_order_relaxed);
    rebuilds.words.fetch_add(spirv.size(), std::memory_order_relaxed);
    rebuilds.nanoseconds.fetch_add(static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count()), std::memory_order_relaxed);
    if (spirv.ContentHash() != module.hash) throw std::runtime_error("ShaderRecompiler: a specialized module built again from its key differs from its first build");
    module.spirv = spirv.Weaken();
    keepSpecializedWords(spirv);
    return spirv;
}

template <typename Entry, typename Function>
void runOnce(Entry& entry, Function&& function) {
    if (entry.done.load(std::memory_order_acquire)) return;
    std::call_once(entry.ready, [&] {
        function();
        entry.done.store(true, std::memory_order_release);
    });
}

struct SpecializedModuleEntry {
    std::once_flag ready;
    std::atomic<bool> done{false};
    std::exception_ptr failure;
    std::shared_ptr<const SpecializedModule> module;
};

struct PreparedModuleEntry {
    std::once_flag ready;
    std::atomic<bool> done{false};
    std::exception_ptr failure;
    std::shared_ptr<const SpecializedModule> module;
    DescriptorBindingPlan bindings;
    std::vector<PipelineSpecializationConstant> specialization;
    std::uint64_t specializationId = 0;
    std::vector<std::uint32_t> tableIds;
};

std::uint64_t formatSpecializationId(std::uint64_t moduleId, std::span<const PipelineSpecializationConstant> specialization) {
    std::vector<std::uint64_t> key{moduleId};
    for (const auto& constant : specialization) {
        if (PipelineSpecialization::IsBufferFormat(constant.id)) key.push_back((static_cast<std::uint64_t>(constant.id) << 32u) | constant.value);
    }
    static std::mutex mutex;
    static std::map<std::vector<std::uint64_t>, std::uint64_t> ids;
    std::lock_guard lock(mutex);
    const auto [found, inserted] = ids.try_emplace(std::move(key), 0u);
    if (inserted) found->second = nextVariantId();
    return found->second;
}

void shareFormatModule(PreparedModuleEntry& entry, std::span<const PipelineSpecializationConstant> supplied) {
    bool retained = false;
    bool differs = false;
    for (auto& constant : entry.specialization) {
        if (!PipelineSpecialization::IsBufferFormat(constant.id)) continue;
        const auto found = std::ranges::find(supplied, constant.id, &PipelineSpecializationConstant::id);
        if (found == supplied.end()) throw std::runtime_error("ShaderRecompiler: a format specialization value kept in a shared module is missing from the binding plan");
        retained = true;
        differs = differs || found->value != constant.value;
        constant.value = found->value;
    }
    if (!retained) return;
    auto& shrink = specializedShrink();
    shrink.formatModules.fetch_add(1, std::memory_order_relaxed);
    if (differs) shrink.formatShared.fetch_add(1, std::memory_order_relaxed);
    entry.specializationId = formatSpecializationId(entry.specializationId, entry.specialization);
}

struct PreparedBindingPlan {
    std::once_flag ready;
    std::atomic<bool> done{false};
    std::exception_ptr failure;
    DescriptorBindingPlan bindings;
    PrimedSharedMutex mutex;
    std::map<std::vector<std::uint32_t>, std::shared_ptr<PreparedModuleEntry>> modules;
};

struct RegistrationModuleEntry {
    std::once_flag ready;
    std::atomic<bool> done{false};
    std::exception_ptr failure;
    std::shared_ptr<const SpecializedModule> module;
};

SharedSpirv lockedWords(const SpecializedModule& module) {
    std::lock_guard lock(module.mutex);
    return module.spirv.Lock();
}

SpecializedSpirv registrationModule(std::uint64_t variantId, std::span<const std::uint32_t> moduleKey, const std::function<SpecializedSpirv()>& specialize) {
    std::vector<std::uint64_t> key{variantId};
    key.insert(key.end(), moduleKey.begin(), moduleKey.end());
    static PrimedSharedMutex mutex;
    static std::map<std::vector<std::uint64_t>, std::shared_ptr<RegistrationModuleEntry>> modules;
    std::shared_ptr<RegistrationModuleEntry> entry;
    {
        std::shared_lock lock(mutex);
        if (const auto found = modules.find(key); found != modules.end()) entry = found->second;
    }
    if (entry == nullptr) {
        std::unique_lock lock(mutex);
        const auto found = modules.find(key);
        entry = found != modules.end() ? found->second : modules.emplace(key, std::make_shared<RegistrationModuleEntry>()).first->second;
    }
    SharedSpirv built;
    runOnce(*entry, [&] {
        try {
            auto specialized = specialize();
            entry->module = std::move(specialized.module);
            built = std::move(specialized.spirv);
        } catch (...) {
            entry->failure = std::current_exception();
        }
    });
    if (entry->failure) std::rethrow_exception(entry->failure);
    if (built.empty()) built = lockedWords(*entry->module);
    if (built.empty()) built = specialize().spirv;
    return {entry->module, std::move(built)};
}

bool bufferSubstitutesEnabled() {
    static const bool enabled = std::getenv("APS5_NO_BUFFER_SUBSTITUTES") == nullptr;
    return enabled;
}

std::shared_ptr<PreparedBindingPlan> preparedBindingPlan(const CompiledVariant& variant, const ResourceSnapshot& snapshot, std::span<const std::uint8_t> exports, bool fragmentDescriptorSet, std::span<const BufferSubstitute> substitutes, bool shaderImageMinLod, std::span<const std::uint64_t> storageReadFormats, bool uncompactedHeaps) {
    struct BindingPlanKeyStorage {};
    auto& key = HostThreadLocal<std::vector<std::uint64_t>, BindingPlanKeyStorage>();
    key.clear();
    key.push_back(variant.artifact.variantId);
    key.push_back(uncompactedHeaps ? 1u : 0u);
    for (std::size_t index = 0; index < variant.info.info.buffers.size(); ++index) {
        const auto& descriptor = snapshot.buffers.at(index);
        key.push_back(descriptor.dwordCount);
        const auto fields = BufferSpecializationFields(descriptor, substitutes, index);
        key.push_back(fields.word1);
        key.push_back(fields.word3);
        key.push_back(fields.known ? 4u | fields.misalignment | fields.tail << 3u : 0u);
    }
    for (std::size_t index = 0; index < variant.info.info.images.size(); ++index) {
        const auto& descriptor = snapshot.images.at(index);
        key.push_back(descriptor.dwordCount);
        key.push_back(descriptor.dwords[0] != 0u || (descriptor.dwords[1] & 0xffu) != 0u);
        key.push_back(descriptor.dwords[1] & ~0xffu);
        for (std::size_t word = 2; word < 8; ++word) key.push_back(descriptor.dwords[word]);
    }
    for (std::size_t index = 0; index < variant.info.info.samplers.size(); ++index) {
        const auto& descriptor = snapshot.samplers.at(index);
        key.push_back(descriptor.dwordCount);
        for (std::size_t word = 0; word < 4; ++word) key.push_back(descriptor.dwords[word]);
    }
    key.push_back(exports.size());
    for (const auto mapping : exports) key.push_back(mapping);
    static PrimedSharedMutex mutex;
    static std::map<std::vector<std::uint64_t>, std::shared_ptr<PreparedBindingPlan>> plans;
    std::shared_ptr<PreparedBindingPlan> plan;
    {
        std::shared_lock lock(mutex);
        if (const auto found = plans.find(key); found != plans.end()) plan = found->second;
    }
    if (plan == nullptr) {
        std::unique_lock lock(mutex);
        const auto found = plans.find(key);
        plan = found != plans.end() ? found->second : plans.emplace(key, std::make_shared<PreparedBindingPlan>()).first->second;
    }
    runOnce(*plan, [&] {
        try {
            plan->bindings = DescriptorBindingBuilder{}.Prepare(variant.bindings.layout, variant.info.info, variant.info.stage, snapshot, exports, variant.artifact.registrationModule, fragmentDescriptorSet, substitutes, shaderImageMinLod, storageReadFormats, uncompactedHeaps);
        } catch (...) {
            plan->failure = std::current_exception();
        }
    });
    if (plan->failure) std::rethrow_exception(plan->failure);
    for (std::size_t index = 0; index < substitutes.size(); ++index) {
        const auto& descriptor = snapshot.buffers.at(index);
        if (!substitutes[index].known && BufferDescriptorPresent(descriptor)) variant.substitutes->Learn(index, BufferSpecializationFields(descriptor, {}, index));
    }
    return plan;
}

SpecializedSpirv specializeModule(const CompiledShaderArtifact& artifact, std::span<const std::uint32_t> classes, std::span<const PipelineSpecializationConstant> constants, const SpirvTarget& target, std::span<const std::uint32_t> tableIds = {}, std::span<const std::uint32_t> tableConfigurations = {}) {
    struct ModuleKeyStorage {};
    auto& key = HostThreadLocal<std::vector<std::uint64_t>, ModuleKeyStorage>();
    key.clear();
    key.push_back(artifact.variantId);
    for (const auto& constant : constants) key.push_back(moduleKeyWord(constant));
    if (!tableIds.empty()) {
        key.push_back(~std::uint64_t{0});
        key.push_back(tableIds.size());
        key.insert(key.end(), tableIds.begin(), tableIds.end());
        key.push_back(tableConfigurations.size());
        key.insert(key.end(), tableConfigurations.begin(), tableConfigurations.end());
    }
    static PrimedSharedMutex mutex;
    static std::map<std::vector<std::uint64_t>, std::shared_ptr<SpecializedModuleEntry>> modules;
    std::shared_ptr<SpecializedModuleEntry> entry;
    {
        std::shared_lock lock(mutex);
        if (const auto found = modules.find(key); found != modules.end()) entry = found->second;
    }
    if (entry == nullptr) {
        std::unique_lock lock(mutex);
        const auto found = modules.find(key);
        entry = found != modules.end() ? found->second : modules.emplace(key, std::make_shared<SpecializedModuleEntry>()).first->second;
    }
    SharedSpirv built;
    runOnce(*entry, [&] {
        try {
            auto specialized = buildSpecializedModule(artifact, classes, constants, target, tableIds, tableConfigurations);
            entry->module = std::move(specialized.module);
            built = std::move(specialized.spirv);
        } catch (...) {
            entry->failure = std::current_exception();
        }
    });
    if (entry->failure) std::rethrow_exception(entry->failure);
    if (built.empty()) built = specializedWords(*entry->module, artifact, classes, constants, target, tableIds, tableConfigurations);
    return {entry->module, std::move(built)};
}

const ResourceSnapshot& mergeTargetImage(const CompiledVariant& variant, const RecompileRequest& request, const ResourceSnapshot& snapshot, bool registrationDefaults, ResourceSnapshot& merged) {
    const auto& images = variant.info.info.images;
    const auto mergeImage = [](const ImageResource& candidate) { return candidate.targetMerge; };
    const auto image = std::ranges::find_if(images, mergeImage);
    if (image == images.end() || registrationDefaults) return snapshot;
    if (!request.context.pixel || request.context.pixel->targetMerges.empty()) throw std::runtime_error("ShaderRecompiler: a color target merge variant was materialized without the merged target");
    const auto& merges = request.context.pixel->targetMerges;
    if (static_cast<std::size_t>(image - images.begin()) != snapshot.images.size() || snapshot.images.size() + merges.size() != images.size() || !std::all_of(image, images.end(), mergeImage)) throw std::runtime_error("ShaderRecompiler: the captured images do not precede the color target merge images");
    merged = snapshot;
    for (const auto& merge : merges) {
        DescriptorValue descriptor;
        std::ranges::copy(merge.descriptor, descriptor.dwords.begin());
        descriptor.dwordCount = 8u;
        descriptor.availableDwordMask = 0xffu;
        merged.images.push_back(descriptor);
    }
    return merged;
}

bool MemoTablePatch();

void recordMemoPatch(MemoPatch& patch, const DescriptorBindingPlan& plan, const CompiledVariant& variant) {
    const auto& layout = variant.bindings.layout;
    patch = {};
    for (std::size_t index = 0; index < plan.bindings.size(); ++index) {
        const auto& binding = plan.bindings[index];
        const auto position = static_cast<std::uint32_t>(index);
        if (binding.descriptor.role == DescriptorRole::GuestBuffers) {
            patch.buffers.push_back({position, binding.resources});
        } else if (binding.descriptor.role == DescriptorRole::FlattenedSrt) {
            patch.flattenedSrt = position;
        } else if (binding.descriptor.role == DescriptorRole::ShaderData) {
            patch.shaderData = position;
        } else if (MemoTablePatch() && (binding.descriptor.role == DescriptorRole::ImageTable || binding.descriptor.role == DescriptorRole::ImageStorageTable || binding.descriptor.role == DescriptorRole::SamplerTable || binding.descriptor.role == DescriptorRole::ImageTableMap)) {
            patch.tables.push_back({position, binding});
        }
    }
    patch.pushData = layout.UsesPushData();
    if (patch.pushData || plan.storageData) {
        for (const auto reg : layout.userDataRegisters) patch.userWords.push_back(reg - variant.info.userDataBase);
    }
    patch.valid = layout.userDataRegisters.size() <= layout.DispatchThreadLimitDword() && (patch.userWords.empty() || patch.pushData || patch.shaderData != MemoPatch::NoBinding);
}

void dumpFinalSpirv(const RecompileRequest& request, const RecompileResult& result) {
    static const std::string list = [] { const char* text = std::getenv("APS5_DUMP_SPIRV"); return text ? std::string(text) : std::string(); }();
    if (list.empty() || result.spirv.empty()) return;
    const auto words = result.spirv.Words();
    char address[32];
    std::snprintf(address, sizeof(address), "%llx", static_cast<unsigned long long>(request.shader.codeAddress));
    if (list != "all" && list.find(address) == std::string::npos) return;
    char path[128];
    if (request.target.leanOverhead != 0u) std::snprintf(path, sizeof(path), "spirv-%d-%s-lean%u.spv", static_cast<int>(request.shader.stage), address, request.target.leanOverhead);
    else std::snprintf(path, sizeof(path), "spirv-%d-%s.spv", static_cast<int>(request.shader.stage), address);
    static std::mutex mutex;
    std::lock_guard lock(mutex);
    auto* file = std::fopen(path, "wb");
    if (file == nullptr) throw std::runtime_error("cannot open SPIR-V dump " + std::string(path));
    const auto written = std::fwrite(words.data(), sizeof(std::uint32_t), words.size(), file);
    const auto closed = std::fclose(file);
    if (written != words.size() || closed != 0) throw std::runtime_error("cannot write SPIR-V dump " + std::string(path));
    std::fprintf(stderr, "==== SPIR-V 0x%s written to %s\n", address, path);
}

bool declaresAtomicLockTable(std::span<const std::uint32_t> words) {
    for (std::size_t cursor = 5; cursor < words.size();) {
        const auto count = words[cursor] >> 16u;
        const auto op = static_cast<spv::Op>(words[cursor] & 0xffffu);
        if (count == 0u || op == spv::OpFunction) break;
        if (op == spv::OpDecorate && count == 4u && cursor + 3u < words.size() && words[cursor + 2u] == spv::DecorationSpecId && PipelineSpecialization::IsAtomicLockTable(words[cursor + 3u])) return true;
        cursor += count;
    }
    return false;
}

void assignTableResult(RecompileResult& result, const ResolvedImageTables& tables, const ResourceSnapshot& snapshot) {
    result.imageTablePoison.clear();
    result.imageTablePoison.reserve(tables.poison.size());
    for (const auto& poison : tables.poison) result.imageTablePoison.push_back({poison.words, poison.dwordCount, poison.resource, static_cast<std::uint32_t>(poison.reason)});
    result.imageTableRanges = snapshot.tables.ranges;
    result.imageTableReadRanges.clear();
    result.imageTableReadRanges.reserve(snapshot.tables.tables.size());
    for (const auto& table : snapshot.tables.tables) result.imageTableReadRanges.push_back(table.readRanges.Copy());
    result.imageTableShader = snapshot.tables.shader;
    result.imageTableFaults = tables.faults;
}

const ResourceSnapshot& imageSubstitutedSnapshot(const CompiledVariant& variant, const ResourceSnapshot& snapshot, ResourceSnapshot& substituted) {
    const auto& info = variant.info.info;
    if (variant.runtimeImageFields == nullptr || info.imageRuntimeFields.empty()) return snapshot;
    std::vector<RuntimeImageFieldTable::Slot> slots;
    bool copied = false;
    for (std::size_t index = 0; index < info.imageRuntimeFields.size() && index < snapshot.images.size(); ++index) {
        if ((info.imageRuntimeFields[index] & ImageRuntimeField::Presence) == 0u || snapshot.images[index].dwordCount != 8u || !ResourceMaterializer::NullImageDescriptor(info.images.at(index), snapshot.images[index])) continue;
        if (slots.empty()) slots = variant.runtimeImageFields->Slots();
        if (index >= slots.size() || !slots[index].known) continue;
        if (!copied) {
            substituted = snapshot;
            copied = true;
        }
        std::copy(slots[index].words.begin(), slots[index].words.end(), substituted.images[index].dwords.begin());
    }
    return copied ? substituted : snapshot;
}

RecompileResult materializeResult(const CompiledVariant& variant, const RecompileRequest& request, const ResourceSnapshot& captured, bool registrationDefaults = false, MemoPatch* patch = nullptr, const std::vector<BufferSubstitute>* substituteSnapshot = nullptr) {
    const auto localSubstitutes = substituteSnapshot == nullptr && bufferSubstitutesEnabled() && variant.substitutes != nullptr ? variant.substitutes->Slots() : std::vector<BufferSubstitute>{};
    const auto substitutes = substituteSnapshot != nullptr ? std::span<const BufferSubstitute>(*substituteSnapshot) : std::span<const BufferSubstitute>(localSubstitutes);
    ResourceSnapshot merged;
    const auto& snapshot = mergeTargetImage(variant, request, captured, registrationDefaults, merged);
    RecompileResult result;
    const auto& artifact = variant.artifact;
    static_cast<CompiledShaderArtifact&>(result) = {
        .memoryOffsetDword = artifact.memoryOffsetDword,
        .shaderDataDwords = artifact.shaderDataDwords,
        .imageMetadataDword = artifact.imageMetadataDword,
        .runtimeImageCount = artifact.runtimeImageCount,
        .runtimeImageResources = artifact.runtimeImageResources,
        .registrationModule = artifact.registrationModule,
        .bdaAbiVersion = artifact.bdaAbiVersion,
        .windowLaneGuards = artifact.windowLaneGuards,
        .descriptorFaults = artifact.descriptorFaults,
        .runtimeAbiVersion = artifact.runtimeAbiVersion,
        .vertexInputs = artifact.vertexInputs,
        .vertexOffsetSgpr = artifact.vertexOffsetSgpr,
        .instanceOffsetSgpr = artifact.instanceOffsetSgpr,
        .vertexOffsetShared = artifact.vertexOffsetShared,
        .instanceOffsetShared = artifact.instanceOffsetShared,
        .vertexOffsetConflict = artifact.vertexOffsetConflict,
        .instanceOffsetConflict = artifact.instanceOffsetConflict,
        .hostSubgroupSize = artifact.hostSubgroupSize,
        .leanOverhead = artifact.leanOverhead,
        .fullSubgroups = artifact.fullSubgroups,
        .functionLdsBuffer = artifact.functionLdsBuffer,
        .meshWindowBuffer = artifact.meshWindowBuffer,
        .dispatchThreadLimit = artifact.dispatchThreadLimit,
        .splitStateLanes = artifact.splitStateLanes,
        .scratchPoolSlotDwords = artifact.scratchPoolSlotDwords,
        .parameterExports = artifact.parameterExports,
        .fragmentParameters = artifact.fragmentParameters,
        .barycentricEmulation = artifact.barycentricEmulation,
        .meshBarycentrics = artifact.meshBarycentrics,
        .stencilReferences = artifact.stencilReferences,
        .stencilReplaySafe = artifact.stencilReplaySafe,
        .bdaWrites = artifact.bdaWrites,
        .layerReplaySafe = artifact.layerReplaySafe,
        .stencilReferenceDword = artifact.stencilReferenceDword,
        .bindlessHeap = artifact.bindlessHeap,
        .atomicLockTable = artifact.atomicLockTable,
        .variantId = artifact.variantId
    };
    for (const auto reg : variant.bindings.layout.userDataRegisters) {
        const auto index = reg - request.context.userDataBaseRegister;
        result.userDataRegisterReads |= reg >= request.context.userDataBaseRegister && index < 64u ? std::uint64_t{1} << index : ~std::uint64_t{0};
    }
    const bool generic = GenericCompute(request) && !artifact.registrationModule;
    std::shared_ptr<const GenericRowLayout> genericLayout;
    if (generic) {
        genericLayout = genericRowLayout(artifact);
        if (!genericLayout->refusals.empty()) throw std::runtime_error("ShaderRecompiler: APS5_GENERIC_COMPUTE cannot read every descriptor-derived specialization constant of " + GenericProgramName(request.shader.codeAddress) + " at run time:" + genericLayout->refusals);
    }
    const bool runtimeTable = !generic && request.shader.stage == ShaderStage::Compute && request.target.runtimeSpecialization != RuntimeSpecializationMode::Off && !artifact.registrationModule && artifact.spirv.size() >= request.target.runtimeSpecializationMinWords;
    const auto exports = request.context.pixel ? std::span<const std::uint8_t>(request.context.pixel->targetExportMapping) : std::span<const std::uint8_t>{};
    ResourceSnapshot imageSubstituted;
    const auto& planSnapshot = imageSubstitutedSnapshot(variant, snapshot, imageSubstituted);
    auto plan = preparedBindingPlan(variant, planSnapshot, exports, request.target.registrationModules, substitutes, request.target.shaderImageMinLod, request.target.storageReadFormats, generic);
    RuntimeSelection selection;
    if (runtimeTable && variant.varying != nullptr) {
        const auto observed = variant.varying->Observe(plan->bindings.specialization, heapLayoutSignature(plan->bindings));
        selection = runtimeSelection(artifact, *observed, plan->bindings.specialization);
        if (selection.uncompacted) plan = preparedBindingPlan(variant, planSnapshot, exports, request.target.registrationModules, substitutes, request.target.shaderImageMinLod, request.target.storageReadFormats, true);
    }
    const auto tableIds = generic ? std::span<const std::uint32_t>(genericLayout->ids) : selection.layout != nullptr ? std::span<const std::uint32_t>(selection.layout->lowered) : std::span<const std::uint32_t>{};
    const auto tableConfigurations = std::span<const std::uint32_t>(selection.configurations);
    const auto tableMasked = generic ? tableIds : tableIds.empty() ? std::span<const std::uint32_t>{} : std::span<const std::uint32_t>(selection.layout->masked);
    const auto tableRow = generic ? genericRow(tableIds, plan->bindings.specialization, request.shader.codeAddress) : std::vector<std::uint32_t>{selection.row};
    const DescriptorBindingPlan* bindingPlan = &plan->bindings;
    std::shared_ptr<PreparedModuleEntry> entry;
    struct LocalModuleKeyStorage {};
    auto& moduleKey = HostThreadLocal<std::vector<std::uint32_t>, LocalModuleKeyStorage>();
    moduleKey.clear();
    if (variant.bindings.layout.UsesPushData()) moduleKey.push_back(request.layout.pushConstantOffsetBytes / 4u);
    if (!artifact.stencilReferences.empty()) moduleKey.push_back(request.layout.pushConstantOffsetBytes / 4u + artifact.stencilReferenceDword);
    if (request.context.pixel) {
        for (const auto packing : request.context.pixel->targetExportPacking) moduleKey.push_back(static_cast<std::uint32_t>(packing));
        moduleKey.push_back(request.context.pixel->dualSourceBlend ? 1u : 0u);
        moduleKey.push_back(request.context.pixel->reversedBlend);
        if (variant.info.info.rasterPrimitive) moduleKey.push_back(static_cast<std::uint32_t>(request.context.pixel->rasterPrimitive));
        if (variant.info.info.layerExported) moduleKey.push_back(request.context.pixel->layerExported ? 1u : 0u);
    }
    const bool depthRemap = request.target.depthRangeRemap && (request.shader.stage == ShaderStage::Vertex || request.shader.stage == ShaderStage::TessellationEvaluation) && request.context.vertex.has_value();
    if (depthRemap) {
        if (request.context.vertex->depthRemapMode != 0u && request.layout.pushConstantOffsetBytes % (RuntimeAbi::PushConstantDwords * 4u) + request.layout.pushConstantSizeBytes > DepthRemapPushOffsetBytes) {
            throw std::runtime_error("a remapped raster shader's push data must end before the depth remap words");
        }
        moduleKey.push_back(request.context.vertex->depthRemapMode);
    }
    result.vertexAttributes.reserve(result.vertexInputs.size());
    std::array<std::uint32_t, ShaderVertexStageInfo::MaxResources> vertexClasses{};
    std::array<std::uint32_t, ShaderVertexStageInfo::MaxResources / RuntimeAbi::VertexSelectorsPerDword> runtimeSelectors{};
    for (const auto& input : result.vertexInputs) {
        if (!request.context.vertex || input.location >= request.context.vertex->resourcesNum || input.location >= request.context.vertex->resources.size()) throw std::runtime_error("Shader cache: invalid vertex attribute metadata");
        const auto& vertex = *request.context.vertex;
        const auto& resource = vertex.resources[input.location];
        const auto fetchIndex = vertex.fetchEmbedded ? vertex.resourcesDst[input.location].fetchIndex : input.fetchIndex;
        result.vertexAttributes.push_back({input.location, input.components, resource, fetchIndex});
        if (!artifact.vertexInputPatches.empty()) {
            const auto format = static_cast<IrBufferFormat>((resource.fields[3] >> 12u) & 0x7fu);
            const auto numeric = registrationDefaults && format == IrBufferFormat::Invalid ? IrTextureNumericClass::Float : VertexInputNumericClass(format);
            if (numeric == IrTextureNumericClass::Unsupported) throw std::runtime_error("unsupported prepared vertex format");
            const auto kind = numeric == IrTextureNumericClass::Float ? 0u : numeric == IrTextureNumericClass::Sint ? 1u : 2u;
            vertexClasses.at(input.location) = kind;
            std::uint32_t selectors = kind << 12u;
            auto& formatComponents = result.vertexAttributes.back().formatComponents;
            formatComponents = 1u;
            for (std::uint32_t component = 0; component < 4u; ++component) {
                const auto selector = (input.outputMask & (1u << component)) != 0u ? (resource.fields[3] >> (component * 3u)) & 7u : 0u;
                if (selector == 2u || selector == 3u) {
                    const auto& fields = resource.fields;
                    char message[192];
                    std::snprintf(message, sizeof(message), "reserved prepared vertex component selector %u at location %u component %u (V#=[%08x %08x %08x %08x])",
                        selector, input.location, component, fields[0], fields[1], fields[2], fields[3]);
                    throw std::runtime_error(message);
                }
                if (selector >= 4u) formatComponents = std::max(formatComponents, selector - 3u);
                selectors |= selector << (component * 3u);
            }
            moduleKey.push_back(artifact.registrationModule ? selectors & ~0xfffu : selectors);
            if (artifact.registrationModule) runtimeSelectors.at(input.location / RuntimeAbi::VertexSelectorsPerDword) |= (selectors & 0xfffu) << (input.location % RuntimeAbi::VertexSelectorsPerDword * 16u);
        }
    }
    if (!tableIds.empty()) {
        moduleKey.push_back(~0u);
        moduleKey.push_back(static_cast<std::uint32_t>(tableIds.size()));
        moduleKey.insert(moduleKey.end(), tableIds.begin(), tableIds.end());
        moduleKey.push_back(static_cast<std::uint32_t>(tableConfigurations.size()));
        moduleKey.insert(moduleKey.end(), tableConfigurations.begin(), tableConfigurations.end());
    }
    if (!plan->bindings.specialization.empty() || !tableIds.empty() || variant.bindings.layout.UsesPushData() || !artifact.vertexInputPatches.empty() || request.context.pixel || depthRemap || request.shader.stage == ShaderStage::Mesh || artifact.bindlessHeap) {
        {
            std::shared_lock lock(plan->mutex);
            if (const auto found = plan->modules.find(moduleKey); found != plan->modules.end()) entry = found->second;
        }
        if (entry == nullptr) {
            std::unique_lock lock(plan->mutex);
            const auto found = plan->modules.find(moduleKey);
            entry = found != plan->modules.end() ? found->second : plan->modules.emplace(moduleKey, std::make_shared<PreparedModuleEntry>()).first->second;
        }
        const auto specialize = [&] {
            auto constants = plan->bindings.specialization;
            for (auto& constant : constants) {
                if (std::ranges::binary_search(tableMasked, constant.id)) constant.value = 0u;
            }
            constants.push_back({PipelineSpecialization::MeshLayerBase, 0u});
            constants.push_back({PipelineSpecialization::MeshLayerCount, 0xffffffffu});
            std::size_t index = 0;
            if (variant.bindings.layout.UsesPushData()) constants.push_back({PipelineSpecialization::PushDataOffset, moduleKey[index++]});
            if (!artifact.stencilReferences.empty()) constants.push_back({PipelineSpecialization::StencilReferenceOffset, moduleKey[index++]});
            if (request.context.pixel) {
                for (std::uint32_t target = 0; target < request.context.pixel->targetExportPacking.size(); ++target) constants.push_back({PipelineSpecialization::ExportPackingBase + target, moduleKey[index++]});
                constants.push_back({PipelineSpecialization::DualSourceBlend, moduleKey[index++]});
                constants.push_back({PipelineSpecialization::ReversedBlend, moduleKey[index++]});
                if (variant.info.info.rasterPrimitive) constants.push_back({PipelineSpecialization::RasterPrimitive, moduleKey[index++]});
                if (variant.info.info.layerExported) constants.push_back({PipelineSpecialization::LayerExported, moduleKey[index++]});
            }
            if (depthRemap) {
                for (std::uint32_t word = 0; word < PipelineSpecialization::DepthRemapWords; ++word) constants.push_back({PipelineSpecialization::DepthRemapBase + word, moduleKey[index++]});
            }
            if (!artifact.vertexInputPatches.empty()) {
                for (const auto& input : result.vertexInputs) {
                    const auto selectors = moduleKey[index++];
                    const auto first = PipelineSpecialization::VertexBase + input.location * PipelineSpecialization::VertexWords;
                    for (std::uint32_t component = 0; component < 4u; ++component) constants.push_back({first + component, (selectors >> (component * 3u)) & 7u});
                    const auto kind = selectors >> 12u;
                    constants.push_back({first + 4u, kind == 0u ? 0x3f800000u : 1u});
                    constants.push_back({first + 5u, kind});
                }
            }
            return artifact.registrationModule && plan->bindings.specialization.empty() ? registrationModule(artifact.variantId, moduleKey, [&] { return specializeModule(variant.artifact, vertexClasses, constants, request.target); }) : specializeModule(variant.artifact, vertexClasses, constants, request.target, tableIds, tableConfigurations);
        };
        SharedSpirv built;
        const auto prepare = [&] {
            auto specialized = specialize();
            const auto& module = specialized.module;
            if (variant.bindings.layout.UsesPushData() && !module->pushData) throw std::runtime_error("specialization removed the prepared push constant interface");
            DescriptorBindingPlan withTable;
            if (!tableIds.empty()) {
                withTable = plan->bindings;
                withTable.bindings.push_back(specializationTablePreparedBinding(tableRow));
            }
            auto selected = DescriptorBindingBuilder{}.Select(tableIds.empty() ? plan->bindings : withTable, module->bindings);
            entry->bindings = std::move(selected);
            entry->tableIds.assign(tableIds.begin(), tableIds.end());
            entry->module = module;
            entry->specialization = module->specialization;
            entry->specializationId = module->specializationId;
            if (specConstantFormats()) shareFormatModule(*entry, plan->bindings.specialization);
            built = std::move(specialized.spirv);
        };
        runOnce(*entry, [&] {
            try {
                prepare();
            } catch (...) {
                entry->failure = std::current_exception();
            }
        });
        if (entry->failure) std::rethrow_exception(entry->failure);
        const auto& module = entry->module;
        if (built.empty()) built = lockedWords(*module);
        if (built.empty()) built = specialize().spirv;
        result.specializationId = entry->specializationId;
        result.spirv = std::move(built);
        result.specialization = entry->specialization;
        bindingPlan = &entry->bindings;
    } else {
        result.spirv = artifact.spirv;
    }
    const auto resolved = ResourceMaterializer::ResolveImageTablesShared(variant.info.info, snapshot, artifact.variantId);
    const auto& tables = *resolved;
    BindingAllocationResult bindings;
    DescriptorBindingBuilder{}.Populate(bindings, variant.bindings, *bindingPlan, variant.info.userDataBase, snapshot, partialThreads(request), &tables);
    if (patch != nullptr) {
        recordMemoPatch(*patch, *bindingPlan, variant);
        patch->resolvedTables = !tables.map.empty();
    }
    result.workgroupMemoryDwords = WorkgroupMemoryStrideDwords(variant.info.info);
    result.bindings = std::move(bindings.bindings);
    static const bool reporting = [] {
        const auto* sink = Diagnostics();
        return sink != nullptr && sink->descriptor != nullptr && (sink->enabled == nullptr || sink->enabled());
    }();
    if (const auto* sink = Diagnostics(); reporting && sink != nullptr) {
        for (const auto& binding : result.bindings) {
            if (binding.role != DescriptorRole::GuestBuffers && binding.role != DescriptorRole::GuestImages && binding.role != DescriptorRole::GuestSamplers) continue;
            const bool atomic = std::ranges::any_of(binding.bufferAtomic, [](bool value) { return value; }) || std::ranges::any_of(binding.imageAtomic, [](bool value) { return value; });
            const bool written = std::ranges::any_of(binding.imageWritten, [](bool value) { return value; }) || std::ranges::any_of(binding.bufferWritten, [](bool value) { return value; });
            sink->descriptor(static_cast<int>(binding.kind), 0, atomic ? 2 : written ? 1 : binding.readOnly ? 0 : 3);
        }
    }
    if (std::ranges::none_of(result.bindings, [](const DescriptorBinding& binding) { return binding.role == DescriptorRole::BdaPagetable || binding.role == DescriptorRole::FaultBuffer; })) result.bdaAbiVersion = 0u;
    result.pushConstants = std::move(bindings.pushConstants);
    result.readsDepthRemapPush = depthRemap;
    if (request.shader.stage == ShaderStage::Compute) {
        for (std::uint32_t component = 0; component < PipelineSpecialization::WorkgroupOffsetWords; ++component) result.specialization.push_back({PipelineSpecialization::WorkgroupOffsetBase + component, 0u});
        result.specialization.push_back({PipelineSpecialization::StorePages, 0u});
        if ((artifact.leanOverhead & BdaAbi::CodegenMergeMask) != 0u) result.specialization.push_back({PipelineSpecialization::WorkgroupMergeSingle, 0u});
    }
    if (artifact.atomicLockTable) {
        for (std::uint32_t word = 0; word < PipelineSpecialization::AtomicLockTableWords; ++word) result.specialization.push_back({PipelineSpecialization::AtomicLockTableBase + word, 0u});
    }
    if (!artifact.stencilReferences.empty()) {
        if (artifact.stencilReferenceDword * sizeof(std::uint32_t) != result.pushConstants.size() || result.pushConstants.size() + sizeof(std::uint32_t) > request.layout.pushConstantSizeBytes) throw std::runtime_error("stencil replay push constant lies outside the stage range");
        result.pushConstants.resize(result.pushConstants.size() + sizeof(std::uint32_t));
    }
    const auto& layout = variant.bindings.layout;
    if (artifact.registrationModule && request.shader.stage != ShaderStage::Fragment && layout.runtimeStateDwords != 0u) {
        const auto first = layout.RuntimeStateDword() + RuntimeAbi::StateVertexSelectors;
        if (layout.runtimeStateDwords > runtimeSelectors.size()) throw std::runtime_error("vertex selector state exceeds its capacity");
        if (layout.UsesPushData()) {
            if ((first + layout.runtimeStateDwords) * sizeof(std::uint32_t) > result.pushConstants.size()) throw std::runtime_error("vertex selector state lies outside the push data");
            std::memcpy(result.pushConstants.data() + first * sizeof(std::uint32_t), runtimeSelectors.data(), layout.runtimeStateDwords * sizeof(std::uint32_t));
        } else {
            const auto data = std::ranges::find_if(result.bindings, [](const DescriptorBinding& binding) { return binding.role == DescriptorRole::ShaderData; });
            if (data == result.bindings.end() || first + layout.runtimeStateDwords > data->guestDescriptor.size()) throw std::runtime_error("vertex selector state lies outside the shader data");
            std::copy_n(runtimeSelectors.begin(), layout.runtimeStateDwords, data->guestDescriptor.begin() + first);
        }
    }
    result.shaderDataUserWords = std::move(bindings.shaderDataUserWords);
    result.poisonedSrtReads = static_cast<std::uint32_t>(snapshot.srtPoison.size()) + snapshot.nullRootReads;
    if (!tables.map.empty()) assignTableResult(result, tables, snapshot);
    dumpFinalSpirv(request, result);
    if (artifact.bindlessHeap) result.bindlessTables = ResourceMaterializer::BindlessTables(variant.info.info, variant.info.stage, snapshot);
    if (artifact.bindlessHeap && RuntimeImageLowering(request)) result.runtimeImageShader = request.shader.codeAddress;
    return result;
}

bool sameLayout(const BindingLayout& left, const BindingLayout& right) {
    return left.descriptorSet == right.descriptorSet && left.firstBinding == right.firstBinding && left.pushConstantOffsetBytes == right.pushConstantOffsetBytes && left.pushConstantSizeBytes == right.pushConstantSizeBytes;
}

void attachVaryingSpecialization(CompiledVariant& variant) {
    if (variant.info.stage != IrShaderStage::Compute || variant.artifact.spirv.empty()) return;
    std::set<std::uint32_t> eligible;
    const auto words = variant.artifact.spirv.Words();
    for (std::size_t cursor = 5; cursor < words.size();) {
        const auto count = words[cursor] >> 16u;
        const auto op = static_cast<spv::Op>(words[cursor] & 0xffffu);
        if (count == 0u || count > words.size() - cursor || op == spv::OpFunction) break;
        if (op == spv::OpDecorate && count == 4u && words[cursor + 2u] == spv::DecorationSpecId && PipelineSpecialization::IsDescriptorDerived(words[cursor + 3u])) eligible.insert(words[cursor + 3u]);
        cursor += count;
    }
    if (eligible.empty()) return;
    const auto hash = variant.artifact.spirv.ContentHash();
    static std::mutex mutex;
    static std::map<std::tuple<std::uint64_t, std::uint64_t, std::size_t>, std::shared_ptr<VaryingSpecializationTable>> tables;
    std::lock_guard lock(mutex);
    auto& table = tables[{hash.low, hash.high, eligible.size()}];
    if (table == nullptr) {
        table = std::make_shared<VaryingSpecializationTable>(eligible.size());
        static const bool persisted = ShaderDiskCache::Enabled();
        static const auto minimumWords = RuntimeSpecializationMinWords();
        if (persisted && variant.artifact.spirv.size() >= minimumWords) {
            constexpr std::string_view tag = "runtime-specialization-configurations";
            std::vector<std::byte> key(tag.size() + 3u * sizeof(std::uint64_t));
            std::memcpy(key.data(), tag.data(), tag.size());
            const std::uint64_t parts[] = {hash.low, hash.high, eligible.size()};
            std::memcpy(key.data() + tag.size(), parts, sizeof(parts));
            std::vector<std::uint32_t> stored;
            if (!ShaderDiskCache::LoadSpecialized(key, stored)) stored.clear();
            static_cast<void>(table->Seed(stored, [key = std::move(key)](const std::vector<std::uint32_t>& encoded) { ShaderDiskCache::StoreSpecialized(key, encoded); }));
        }
    }
    variant.varying = table;
}

void attachSubstitutes(CompiledVariant& variant) {
    attachVaryingSpecialization(variant);
    const auto slots = variant.info.info.buffers.size();
    if (slots == 0u || variant.artifact.spirv.empty()) return;
    const auto hash = variant.artifact.spirv.ContentHash();
    static std::mutex mutex;
    static std::map<std::tuple<std::uint64_t, std::uint64_t, std::size_t>, std::shared_ptr<BufferSubstituteTable>> tables;
    std::lock_guard lock(mutex);
    auto& table = tables[{hash.low, hash.high, slots}];
    if (table == nullptr) {
        table = std::make_shared<BufferSubstituteTable>(std::vector<BufferSubstitute>(slots));
        // A big program's absent buffer descriptors (a null V# in one dispatch's captured memory, the
        // real one in the next) used to fold as zeros until a dispatch with the descriptor present
        // taught the table, so whichever dispatch came first built a whole extra variant of a module
        // that costs a minute to compile. What the table learned is kept on disk, keyed by the
        // program's own SPIR-V, so the next run starts knowing it. The values are the ones the
        // in-process substitution already uses; only their lifetime changes.
        // APS5_NO_PERSISTED_SUBSTITUTES=1 restores the per-run table; APS5_PERSISTED_SUBSTITUTES_MIN_WORDS
        // (default 100000) is the smallest program that is kept.
        static const bool persisted = std::getenv("APS5_NO_PERSISTED_SUBSTITUTES") == nullptr && ShaderDiskCache::Enabled();
        static const std::size_t minimumWords = [] {
            const char* text = std::getenv("APS5_PERSISTED_SUBSTITUTES_MIN_WORDS");
            if (text == nullptr) return std::size_t{100000};
            char* end = nullptr;
            const auto value = std::strtoull(text, &end, 0);
            if (end == text || *end != '\0') throw std::runtime_error("ShaderRecompiler: APS5_PERSISTED_SUBSTITUTES_MIN_WORDS must be a whole number of SPIR-V words");
            return static_cast<std::size_t>(value);
        }();
        if (persisted && variant.artifact.spirv.size() >= minimumWords) {
            constexpr std::string_view tag = "buffer-substitutes";
            std::vector<std::byte> key(tag.size() + 3u * sizeof(std::uint64_t));
            std::memcpy(key.data(), tag.data(), tag.size());
            const std::uint64_t parts[] = {hash.low, hash.high, slots};
            std::memcpy(key.data() + tag.size(), parts, sizeof(parts));
            std::vector<std::uint32_t> words;
            std::vector<BufferSubstitute> stored;
            std::vector<BufferSubstitute> seed;
            if (ShaderDiskCache::LoadSpecialized(key, words) && BufferSubstituteTable::Decode(words, slots, stored)) seed = std::move(stored);
            table->Seed(seed, [key = std::move(key)](const std::vector<BufferSubstitute>& learned) { ShaderDiskCache::StoreSpecialized(key, BufferSubstituteTable::Encode(learned)); });
        }
    }
    variant.substitutes = table;
}

}

RuntimeSpecializationMode RuntimeSpecializationRequested() {
    const char* value = std::getenv("APS5_RUNTIME_SPECIALIZATION");
    if (value == nullptr || *value == '\0') return RuntimeSpecializationMode::Off;
    const std::string_view text(value);
    if (text == "learned" || text == "eager") return RuntimeSpecializationMode::Learned;
    throw std::runtime_error("ShaderRecompiler: APS5_RUNTIME_SPECIALIZATION must be learned (or its alias eager), not " + std::string(text));
}

bool GenericComputeRequested() {
    static const bool requested = [] {
        const char* value = std::getenv("APS5_GENERIC_COMPUTE");
        if (value == nullptr || *value == '\0' || std::string_view(value) == "0") return false;
        if (std::string_view(value) == "1") return true;
        throw std::runtime_error("ShaderRecompiler: APS5_GENERIC_COMPUTE must be 1 or 0, not " + std::string(value));
    }();
    return requested;
}

std::uint32_t RuntimeSpecializationMinWords() {
    const char* text = std::getenv("APS5_RUNTIME_SPECIALIZATION_MIN_WORDS");
    if (text == nullptr) return 100000u;
    char* end = nullptr;
    const auto value = std::strtoull(text, &end, 0);
    if (end == text || *end != '\0' || value > std::numeric_limits<std::uint32_t>::max()) throw std::runtime_error("ShaderRecompiler: APS5_RUNTIME_SPECIALIZATION_MIN_WORDS must be a whole number of SPIR-V words");
    return static_cast<std::uint32_t>(value);
}

SharedSpirv InternSpirv(std::vector<std::uint32_t> words) {
    SharedSpirv spirv(std::move(words));
    const auto hash = spirv.ContentHash();
    static std::mutex mutex;
    static std::unordered_map<std::uint64_t, std::vector<SharedSpirv::Weak>> interned;
    std::lock_guard lock(mutex);
    const auto bucket = hash.low ^ (hash.high * 0x9e3779b97f4a7c15ull);
    auto& candidates = interned[bucket];
    std::erase_if(candidates, [](const SharedSpirv::Weak& candidate) { return candidate.Expired(); });
    for (const auto& weak : candidates) {
        const auto candidate = weak.Lock();
        if (candidate.ContentHash() == hash && candidate == spirv) return candidate;
    }
    candidates.push_back(spirv.Weaken());
    return spirv;
}

MeshOutputBudget MeshBarycentricOutputBudget(const MeshConfiguration& mesh, const MeshTargetLimits& limits, const MeshOutputUse& use) {
    const auto alignUp = [](std::uint64_t value, std::uint64_t granularity) { return granularity <= 1u ? value : (value + granularity - 1u) / granularity * granularity; };
    MeshOutputBudget budget;
    budget.vertexLocations = 1u + use.flatParameters + use.clipVaryings + (use.clipDistances + 3u) / 4u + (use.cullDistances + 3u) / 4u;
    budget.primitiveLocations = 3u + 3u * use.perVertexParameters + 1u + (use.layer ? 1u : 0u);
    budget.components = 4ull * (budget.vertexLocations + budget.primitiveLocations);
    budget.bytes = 16ull * (budget.vertexLocations * alignUp(mesh.maxVertices, limits.outputPerVertexGranularity) + budget.primitiveLocations * alignUp(mesh.maxPrimitives, limits.outputPerPrimitiveGranularity));
    return budget;
}

std::optional<MeshBarycentricLayout> MeshBarycentricLayoutOf(const RecompileResult& fragment) {
    if (!fragment.barycentricEmulation.active) return std::nullopt;
    MeshBarycentricLayout layout;
    layout.emulation = fragment.barycentricEmulation;
    for (const auto& parameter : fragment.fragmentParameters) {
        layout.parameters.push_back({parameter.location, parameter.sourceLocation, false, parameter.perVertex});
    }
    return layout;
}

struct PreparedInterface {
    static CompiledVariant Compile(SourceEntry& source, const RecompileRequest& request, ShaderPreparationContext& preparation, std::exception_ptr* emissionFailure) {
        if (preparation.interfaceSource.get() != &source || preparation.interfaceProgram->Resources().shaderHash != request.shader.codeAddress) {
            preparation.interfaceSource.reset();
            preparation.interfaceProgram.reset();
            source.emitted.clear();
            auto program = source.program != nullptr ? std::move(source.program) : std::make_unique<IrProgram>(PrepareResourceProgram(request, &preparation));
            recordEmissionFailure(emissionFailure, [&] { prepareInterface(request, *program); });
            preparation.interfaceSource = source.shared_from_this();
            preparation.interfaceProgram = std::move(program);
        }
        auto& program = *preparation.interfaceProgram;
        return recordEmissionFailure(emissionFailure, [&] {
            auto variant = emitVariant(request, program, &source);
            variant.info = program.CompiledInfo();
            return variant;
        });
    }
};

namespace {

void NoteShader(int what) {
    if (const auto* sink = Diagnostics(); sink != nullptr && sink->shader != nullptr) sink->shader(what);
}

void NoteFailureOnce() {
    struct CountedStorage {};
    auto& counted = HostThreadLocal<std::exception_ptr, CountedStorage>();
    const auto current = std::current_exception();
    if (current == nullptr || current == counted) return;
    counted = current;
    NoteShader(1);
    try {
        std::rethrow_exception(current);
    } catch (const UnsupportedInstructionError& error) {
        if (const auto* sink = Diagnostics(); sink != nullptr && sink->unsupportedInstruction != nullptr) sink->unsupportedInstruction(error.encoding, nullptr, error.opcodeValue, error.file, error.line);
    } catch (...) {
    }
}

struct CompileTimer {
    std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
    CompileTimer() = default;
    CompileTimer(const CompileTimer&) = delete;
    CompileTimer& operator=(const CompileTimer&) = delete;
    ~CompileTimer() {
        if (const auto* sink = Diagnostics(); sink != nullptr && sink->compileTime != nullptr) {
            sink->compileTime(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count());
        }
    }
};

template <typename Compile>
auto CountedCompile(Compile&& compile) {
    const CompileTimer timer;
    try {
        auto result = compile();
        NoteShader(0);
        return result;
    } catch (const ConvertedSampleRequired&) {
        throw;
    } catch (const UnsignedPacked32ModesRequired&) {
        throw;
    } catch (const std::exception&) {
        NoteFailureOnce();
        throw;
    }
}

struct HeldProgramArena {
    SourceEntry& source;
    explicit HeldProgramArena(SourceEntry& source) : source(source) {}
    HeldProgramArena(const HeldProgramArena&) = delete;
    HeldProgramArena& operator=(const HeldProgramArena&) = delete;
    ~HeldProgramArena() {
        if (source.program == nullptr) return;
        try {
            source.program->ReleaseUseArena();
        } catch (...) {
            source.program.reset();
        }
    }
};

bool learnsRuntimeBufferFields(const RecompileRequest& request) {
    return (request.target.runtimeBufferFields || GenericCompute(request)) && request.useCache && !(request.target.registrationModules && request.shader.stage == ShaderStage::Fragment);
}

std::shared_ptr<RuntimeBufferFieldTable> learnedTable(SourceEntry& source, const RecompileRequest& request, std::span<const BufferResource> buffers) {
    if (!learnsRuntimeBufferFields(request)) return nullptr;
    const auto count = buffers.size();
    if (source.runtimeBufferFields != nullptr) return count == 0u || source.runtimeBufferFields->Count() == count ? source.runtimeBufferFields : nullptr;
    if (count == 0u) return nullptr;
    auto table = RuntimeBufferDescriptors::Eager(request.shader.code.size()) || GenericCompute(request) ? std::make_shared<RuntimeBufferFieldTable>(LearnableBufferFields(buffers)) : std::make_shared<RuntimeBufferFieldTable>(count);
    if (ShaderDiskCache::Enabled() && !DebugProbeActive()) {
        constexpr std::string_view tag = "runtime-buffer-fields";
        std::vector<std::byte> planKey;
        ShaderDiskCache::BuildPlanKey(request, HostSubgroupSize(request), planKey);
        std::vector<std::byte> key(tag.size());
        std::memcpy(key.data(), tag.data(), tag.size());
        key.insert(key.end(), planKey.begin(), planKey.end());
        std::vector<std::uint32_t> stored;
        if (!ShaderDiskCache::LoadSpecialized(key, stored)) stored.clear();
        static_cast<void>(table->Seed(stored, [key = std::move(key)](const std::vector<std::uint32_t>& encoded) { ShaderDiskCache::StoreSpecialized(key, encoded); }));
    }
    source.runtimeBufferFields = table;
    return table;
}

void observeRuntimeBufferFields(RuntimeBufferFieldTable& table, const ShaderInfo& info, const ResourceSnapshot& snapshot) {
    std::vector<RuntimeBufferFieldTable::Sample> samples(std::min(info.buffers.size(), snapshot.buffers.size()));
    for (std::size_t index = 0; index < samples.size(); ++index) {
        const auto& descriptor = snapshot.buffers[index];
        if (descriptor.dwordCount != 4u || !BufferDescriptorPresent(descriptor)) continue;
        const auto fields = BufferSpecializationFields(descriptor, {}, index);
        samples[index] = {true, info.buffers[index].scalar, !ReadsBaseMisalignmentAtRunTime(info.buffers[index]), fields.word1, fields.word3, fields.tail, fields.misalignment};
    }
    auto& live = RuntimeBufferDescriptors::Live();
    live.learnedObservations.fetch_add(1, std::memory_order_relaxed);
    if (const auto learned = table.Observe(samples); learned != 0u) live.learnedBuffers.fetch_add(learned, std::memory_order_relaxed);
}

std::vector<std::uint8_t> runtimeBufferFieldUses(const CompiledVariant& variant) {
    auto uses = RuntimeBufferFieldsOf(variant.info.info);
    if (variant.artifact.spirv.empty()) return uses;
    const auto words = variant.artifact.spirv.Words();
    for (std::size_t cursor = 5; cursor < words.size();) {
        const auto count = words[cursor] >> 16u;
        const auto op = static_cast<spv::Op>(words[cursor] & 0xffffu);
        if (count == 0u || count > words.size() - cursor || op == spv::OpFunction) break;
        if (op == spv::OpDecorate && count == 4u && words[cursor + 2u] == spv::DecorationSpecId) {
            const auto id = words[cursor + 3u];
            const auto buffer = (id - PipelineSpecialization::BufferBase) / PipelineSpecialization::BufferWords;
            if (id >= PipelineSpecialization::BufferBase && id < PipelineSpecialization::ImageBase && buffer < uses.size()) uses[buffer] |= static_cast<std::uint8_t>(1u << ((id - PipelineSpecialization::BufferBase) % PipelineSpecialization::BufferWords));
        }
        cursor += count;
    }
    return uses;
}

void teachSubstitutes(const CompiledVariant& variant, const RuntimeBufferFieldTable& table) {
    if (variant.substitutes == nullptr) return;
    const auto slots = table.Slots();
    const auto known = variant.substitutes->Slots();
    for (std::size_t index = 0; index < slots.size() && index < known.size(); ++index) {
        if (slots[index].known && !known[index].known) variant.substitutes->Learn(index, {slots[index].word1, slots[index].word3, slots[index].misalignment, slots[index].tail, true});
    }
}

bool sameRuntimeFields(const ShaderInfo& info, std::span<const std::uint8_t> wanted, std::span<const std::uint8_t> wantedImages) {
    for (std::size_t index = 0; index < info.buffers.size(); ++index) {
        if (info.buffers[index].runtimeFields != (index < wanted.size() ? wanted[index] : std::uint8_t{0})) return false;
    }
    const auto images = RuntimeImageFieldsOf(info);
    for (std::size_t index = 0; index < images.size(); ++index) {
        if (images[index] != (index < wantedImages.size() ? wantedImages[index] : std::uint8_t{0})) return false;
    }
    return true;
}

bool eagerRuntimeImages(const RecompileRequest& request) {
    static const std::uint64_t threshold = [] {
        const char* text = std::getenv("APS5_EAGER_RUNTIME_IMAGE_DWORDS");
        if (text == nullptr || *text == '\0') return std::uint64_t{0};
        char* end = nullptr;
        const auto dwords = std::strtoull(text, &end, 10);
        if (end == text || *end != '\0' || std::strchr(text, '-') != nullptr) throw std::runtime_error("ShaderRecompiler: APS5_EAGER_RUNTIME_IMAGE_DWORDS must be a whole number of guest code dwords");
        return static_cast<std::uint64_t>(dwords);
    }();
    return threshold != 0u && request.shader.code.size() >= threshold;
}

std::shared_ptr<RuntimeImageFieldTable> learnedImageTable(SourceEntry& source, const RecompileRequest& request, std::size_t count) {
    if (!learnsRuntimeBufferFields(request) || GcnGuestShaders() || GenericCompute(request)) return nullptr;
    if (source.runtimeImageFields != nullptr) return count == 0u || source.runtimeImageFields->Count() == count ? source.runtimeImageFields : nullptr;
    if (count == 0u) return nullptr;
    auto table = std::make_shared<RuntimeImageFieldTable>(count, eagerRuntimeImages(request));
    if (ShaderDiskCache::Enabled() && !DebugProbeActive()) {
        constexpr std::string_view tag = "runtime-image-fields";
        std::vector<std::byte> planKey;
        ShaderDiskCache::BuildPlanKey(request, HostSubgroupSize(request), planKey);
        std::vector<std::byte> key(tag.size());
        std::memcpy(key.data(), tag.data(), tag.size());
        key.insert(key.end(), planKey.begin(), planKey.end());
        std::vector<std::uint32_t> stored;
        if (!ShaderDiskCache::LoadSpecialized(key, stored)) stored.clear();
        static_cast<void>(table->Seed(stored, [key = std::move(key)](const std::vector<std::uint32_t>& encoded) { ShaderDiskCache::StoreSpecialized(key, encoded); }));
    }
    source.runtimeImageFields = table;
    return table;
}

bool learnsImageFields(const ShaderInfo& info, std::uint32_t index, std::uint32_t mode) {
    const auto& image = info.images.at(index);
    if (image.table != NoTable || image.depthCompare || image.emulatedCompare != 0u || image.volumeGather || image.targetMerge || image.packed || image.byElements != 0u || image.byComponents != 0u) return false;
    if (index >= info.runtimeImageModes.size() || mode >= info.runtimeImageModes[index].size()) return false;
    const auto& selected = info.runtimeImageModes[index][mode];
    if (selected.constantSwizzle || selected.depthCompare || selected.conversionFormat == FmaskExpansion || (selected.conversionFormat == IrBufferFormat::Invalid && !selected.depthBits)) return false;
    if (ResourceMaterializer::StorageReadImage(info, index) != NoTable) return false;
    for (std::uint32_t other = 0; other < info.images.size(); ++other) {
        if (ResourceMaterializer::StorageReadImage(info, other) == index) return false;
    }
    return true;
}

void reportRuntimeImageWidening(const RuntimeImageFieldTable& table, const RecompileRequest& request, std::uint64_t generation) {
    const auto slots = table.Slots();
    std::string text;
    std::size_t nullOnly = 0;
    for (std::size_t index = 0; index < slots.size(); ++index) {
        const auto& slot = slots[index];
        if (slot.sawNull && !slot.known) ++nullOnly;
        if (slot.runtime == 0u && !(slot.sawNull && !slot.known)) continue;
        char entry[96];
        std::snprintf(entry, sizeof(entry), " %zu:%s%s%s mode %u runtime %u", index, slot.known ? "k" : "-", slot.sawNull ? "n" : "-", slot.eligible ? "e" : "-", slot.mode, static_cast<unsigned>(slot.runtime));
        text += entry;
    }
    std::fprintf(stderr, "[runtime-images] program 0x%llx (%zu code dwords, %s) widened to generation %llu: %zu slots, %zu seen only as null;%s\n", static_cast<unsigned long long>(request.shader.codeAddress), request.shader.code.size(), table.Eager() ? "eager" : "learned", static_cast<unsigned long long>(generation), slots.size(), nullOnly, text.c_str());
}

void observeRuntimeImageFields(RuntimeImageFieldTable& table, const ShaderInfo& info, const ResourceSnapshot& snapshot, const RecompileRequest& request) {
    const auto before = table.Generation();
    std::vector<RuntimeImageFieldTable::Sample> samples(std::min({info.images.size(), snapshot.images.size(), info.runtimeImageModes.size()}));
    for (std::uint32_t index = 0; index < samples.size(); ++index) {
        const auto& image = info.images[index];
        const auto& descriptor = snapshot.images[index];
        if (image.table != NoTable || descriptor.dwordCount != 8u || info.runtimeImageModes[index].empty()) continue;
        if (ResourceMaterializer::NullImageDescriptor(image, descriptor)) {
            samples[index].observed = true;
            continue;
        }
        const auto match = ResourceMaterializer::TryRuntimeImageMode(image, descriptor, info.runtimeImageModes[index]);
        if (!match.mode.has_value()) continue;
        auto& sample = samples[index];
        sample = {true, true, learnsImageFields(info, index, *match.mode), *match.mode, descriptor.dwords[3] & 0xfffu, {}};
        std::copy(descriptor.dwords.begin(), descriptor.dwords.begin() + 8, sample.words.begin());
    }
    if (const auto learned = table.Observe(samples); learned != 0u) RuntimeBufferDescriptors::Live().learnedImages.fetch_add(learned, std::memory_order_relaxed);
    if (const auto after = table.Generation(); after != before) reportRuntimeImageWidening(table, request, after);
}

void noteDiskVariantMiss(const RecompileRequest& request, std::span<const std::byte> diskKey, bool runtimeFields, bool runtimeImages) {
    static std::atomic<std::uint32_t> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) >= 64u) return;
    std::uint64_t keyHash = 0xcbf29ce484222325ull;
    for (const auto byte : diskKey) keyHash = (keyHash ^ static_cast<std::uint8_t>(byte)) * 0x100000001b3ull;
    std::vector<std::uint64_t> interfaceKey;
    RecompileCacheKey::BuildInterface(request, interfaceKey);
    std::uint64_t interfaceHash = 0xcbf29ce484222325ull;
    for (const auto word : interfaceKey) interfaceHash = (interfaceHash ^ word) * 0x100000001b3ull;
    const auto features = RecompileCacheKey::FeatureDigest(request.target);
    std::fprintf(stderr, "[shader-disk-cache] miss: stage %d program 0x%llx (%zu code dwords, code hash %016llx), key %zu bytes hash %016llx, interface %zu words hash %016llx, target features %016llx%016llx, generic %d, runtime fields %d, runtime images %d, nan speculation suppressed %d, runtime images denied %d\n", static_cast<int>(request.shader.stage), static_cast<unsigned long long>(request.shader.codeAddress), request.shader.code.size(), static_cast<unsigned long long>(RecompileCacheKey::HashCode(request.shader.code)), diskKey.size(), static_cast<unsigned long long>(keyHash), interfaceKey.size(), static_cast<unsigned long long>(interfaceHash), static_cast<unsigned long long>(features[0]), static_cast<unsigned long long>(features[1]), GenericCompute(request) ? 1 : 0, runtimeFields ? 1 : 0, runtimeImages ? 1 : 0, NanSpeculationSuppressed(request.shader.codeAddress) ? 1 : 0, RuntimeImageDescriptors::Denied(request.shader.codeAddress) ? 1 : 0);
}

std::shared_ptr<const CompiledVariant> findOrCompileVariant(SourceEntry& source, const RecompileRequest& request, bool& cacheHit, ShaderPreparationContext* preparation = nullptr) {
    if (GenericCompute(request) && (request.target.leanOverhead & ~BdaAbi::CodegenMergeMask) != 0u) throw std::runtime_error("ShaderRecompiler: APS5_GENERIC_COMPUTE builds " + GenericProgramName(request.shader.codeAddress) + " with its full overhead, but a lean variant was requested");
    const HeldProgramArena held(source);
    if (source.nanSpeculated) MarkNanSpeculationApplied(request.shader.codeAddress);
    auto fieldTable = learnedTable(source, request, source.plan != nullptr ? std::span<const BufferResource>(source.plan->info.buffers) : std::span<const BufferResource>{});
    const auto wantedFields = fieldTable != nullptr ? fieldTable->Mask() : std::vector<std::uint8_t>{};
    const bool runtimeFields = std::ranges::any_of(wantedFields, [](std::uint8_t fields) { return fields != 0u; });
    auto imageTable = learnedImageTable(source, request, source.plan != nullptr ? source.plan->info.images.size() : std::size_t{0});
    const auto wantedImages = imageTable != nullptr ? imageTable->Mask() : std::vector<std::uint8_t>{};
    const bool runtimeImages = std::ranges::any_of(wantedImages, [](std::uint8_t fields) { return fields != 0u; });
    const LearnedFieldsScope fieldsScope({runtimeFields ? &wantedFields : nullptr, runtimeImages ? &wantedImages : nullptr});
    const auto attachFields = [&](CompiledVariant& variant) {
        if (fieldTable == nullptr) fieldTable = learnedTable(source, request, variant.info.info.buffers);
        if (fieldTable != nullptr && fieldTable->Count() == variant.info.info.buffers.size()) {
            variant.runtimeBufferFields = fieldTable;
            variant.runtimeFieldUses = runtimeBufferFieldUses(variant);
            teachSubstitutes(variant, *fieldTable);
        }
        if (imageTable == nullptr) imageTable = learnedImageTable(source, request, variant.info.info.images.size());
        if (imageTable != nullptr && imageTable->Count() == variant.info.info.images.size()) variant.runtimeImageFields = imageTable;
        if (runtimeFields || runtimeImages) RuntimeBufferDescriptors::Live().learnedVariants.fetch_add(1, std::memory_order_relaxed);
    };
    for (const auto& candidate : source.variants) {
        if (sameLayout(candidate->layout, request.layout) && candidate->artifact.leanOverhead == request.target.leanOverhead && RuntimeBufferFieldsCurrent(*candidate, wantedFields) && RuntimeImageFieldsCurrent(*candidate, runtimeImages ? std::span<const std::uint8_t>(wantedImages) : std::span<const std::uint8_t>{})) {
            cacheHit = true;
            NoteShader(2);
            return candidate;
        }
    }
    for (const auto& failure : source.emissionFailures) {
        if (failure.codeAddress == request.shader.codeAddress && sameLayout(failure.layout, request.layout)) std::rethrow_exception(failure.failure);
    }
    cacheHit = false;
    const bool disk = ShaderDiskCache::Enabled() && !DebugProbeActive();
    std::vector<std::byte> diskKey;
    std::shared_ptr<const CompiledVariant> variant;
    std::shared_ptr<CompiledVariant> unshared;
    if (disk) {
        const StageClock clock(TranslationStage::VariantLoad);
        ShaderDiskCache::BuildKey(request, HostSubgroupSize(request), diskKey);
        if (runtimeFields) {
            constexpr std::string_view tag = "runtime-buffer-fields";
            const auto* bytes = reinterpret_cast<const std::byte*>(tag.data());
            diskKey.insert(diskKey.end(), bytes, bytes + tag.size());
            for (const auto fields : wantedFields) diskKey.push_back(static_cast<std::byte>(fields));
        }
        if (runtimeImages) {
            constexpr std::string_view tag = "runtime-image-fields";
            const auto* bytes = reinterpret_cast<const std::byte*>(tag.data());
            diskKey.insert(diskKey.end(), bytes, bytes + tag.size());
            for (const auto fields : wantedImages) diskKey.push_back(static_cast<std::byte>(fields));
        }
        CompiledVariant loaded;
        if (ShaderDiskCache::Load(diskKey, loaded) && sameRuntimeFields(loaded.info.info, wantedFields, runtimeImages ? std::span<const std::uint8_t>(wantedImages) : std::span<const std::uint8_t>{})) {
            loaded.layout = request.layout;
            if (loaded.artifact.bindlessHeap) ResourceMaterializer::RegisterBindlessInterfaces(loaded.info.info, loaded.info.stage);
            loaded.artifact.variantId = nextVariantId();
            attachSubstitutes(loaded);
            attachFields(loaded);
            ShaderDiskCache::ReleaseMapped(loaded.artifact.spirv);
            variant = std::make_shared<const CompiledVariant>(std::move(loaded));
            NoteShader(2);
            if (NanSpeculation().enabled && !GenericCompute(request)) {
                source.nanSpeculated = true;
                MarkNanSpeculationApplied(request.shader.codeAddress);
            }
        }
    }
    if (variant == nullptr && disk) noteDiskVariantMiss(request, diskKey, runtimeFields, runtimeImages);
    if (variant == nullptr) {
        static const bool layoutPair = std::getenv("APS5_NO_PERF_LAYOUT_PAIR") == nullptr;
        std::exception_ptr emissionFailure;
        try {
            auto compiled = [&] {
                if (layoutPair && preparation != nullptr) return CountedCompile([&] { return PreparedInterface::Compile(source, request, *preparation, &emissionFailure); });
                auto program = source.program != nullptr ? std::move(*source.program) : PrepareResourceProgram(request, preparation);
                source.program.reset();
                return CountedCompile([&] { return compileVariant(request, std::move(program), &emissionFailure); });
            }();
            attachSubstitutes(compiled);
            attachFields(compiled);
            unshared = std::make_shared<CompiledVariant>(std::move(compiled));
            variant = unshared;
        } catch (...) {
            if (emissionFailure != nullptr && FailureMemo()) source.emissionFailures.push_back({request.shader.codeAddress, request.layout, emissionFailure});
            throw;
        }
        if (NanSpeculationApplied(request.shader.codeAddress)) source.nanSpeculated = true;
        if (disk) {
            const StageClock clock(TranslationStage::VariantStore);
            if (!ShaderDiskCache::Persist(diskKey, *unshared)) ShaderDiskCache::Store(std::move(diskKey), variant);
        }
    }
    source.program.reset();
    source.variants.push_back(variant);
    if (GenericCompute(request) && variant->runtimeBufferFields != nullptr && !RuntimeBufferFieldsCurrent(*variant, variant->runtimeBufferFields->Mask())) return findOrCompileVariant(source, request, cacheHit, preparation);
    return variant;
}

std::shared_ptr<const CompiledVariant> learnedVariant(SourceEntry& source, const std::shared_ptr<const CompiledVariant>& variant, const RecompileRequest& request, const ResourceSnapshot& snapshot) {
    auto* table = variant->runtimeBufferFields.get();
    auto* images = variant->runtimeImageFields.get();
    if (table == nullptr && images == nullptr) return variant;
    if (table != nullptr) {
        observeRuntimeBufferFields(*table, variant->info.info, snapshot);
        teachSubstitutes(*variant, *table);
    }
    if (images != nullptr) observeRuntimeImageFields(*images, variant->info.info, snapshot, request);
    const bool buffersCurrent = table == nullptr || RuntimeBufferFieldsCurrent(*variant, table->Mask());
    const bool imagesCurrent = images == nullptr || RuntimeImageFieldsCurrent(*variant, images->Mask());
    if (buffersCurrent && imagesCurrent) return variant;
    bool cacheHit = false;
    std::shared_ptr<const CompiledVariant> learned;
    {
        std::lock_guard lock(source.mutex);
        learned = findOrCompileVariant(source, request, cacheHit);
    }
    if (learned != variant) RuntimeBufferDescriptors::Live().learnedRedirects.fetch_add(1, std::memory_order_relaxed);
    return learned;
}

RecompileResult materializeVariant(SourceEntry& source, const RecompileRequest& request, const ResourceSnapshot& snapshot) {
    std::shared_ptr<const CompiledVariant> variant;
    bool cacheHit = false;
    {
        std::lock_guard lock(source.mutex);
        variant = findOrCompileVariant(source, request, cacheHit);
    }
    variant = learnedVariant(source, variant, request, snapshot);
    auto result = materializeResult(*variant, request, snapshot);
    result.cacheHit = cacheHit;
    return result;
}

RecompileResult recompileOnce(const RecompileRequest& request) {
    static_cast<void>(RequestInputInfo(request));
    RequestMemoryView memory(request.context.memory);
    const auto runtime = memory.MakeRuntime(request.context.userData, request.shader.codeAddress);
    ResourceSnapshot snapshot;
    constexpr ResourceMaterializer materializer;
    if (!request.useCache) {
        auto program = PrepareResourceProgram(request);
        const auto plan = materializer.ExtractPlan(program);
        materializer.Materialize(plan, runtime, snapshot);
        const auto variant = CountedCompile([&] { return compileVariant(request, std::move(program)); });
        return materializeResult(variant, request, snapshot);
    }
    const auto source = getSource(request);
    try {
        materializer.Materialize(*acquirePlan(request, source, true), runtime, snapshot);
    } catch (...) {
        std::lock_guard lock(source->mutex);
        source->program.reset();
        throw;
    }
    return materializeVariant(*source, request, snapshot);
}

std::atomic<std::uint64_t> unsignedPacked32ModeRetries{0};

RecompileResult RecompileImpl(const RecompileRequest& request) {
    auto current = request;
    while (true) {
        try {
            return recompileOnce(current);
        } catch (const ConvertedSampleRequired&) {
            if (current.context.convertedSamples) throw;
            current.context.convertedSamples = true;
        } catch (const UnsignedPacked32ModesRequired&) {
            if (UnsignedPacked32ModesWanted(current.context)) throw;
            NoteUnsignedPacked32ModeRetry();
            current.context.unsignedPacked32Modes = true;
        } catch (const LayerRowSamplesRequired&) {
            if (current.context.layerRowSamples) throw;
            current.context.layerRowSamples = true;
        }
    }
}

// APS5_NO_RESULT_MEMO=1: every Recompile(request, capture) materializes its own result as before.
bool ResultMemo() {
    static const bool resultMemo = std::getenv("APS5_NO_RESULT_MEMO") == nullptr;
    return resultMemo;
}

bool MaskedResultMemo() {
    static const bool masked = std::getenv("APS5_NO_MASKED_RESULT_MEMO") == nullptr;
    return masked;
}

bool VerifyMaskedResultMemo() {
    static const bool verify = std::getenv("APS5_VERIFY_MASKED_RESULT_MEMO") != nullptr;
    return verify;
}

bool MemoTablePatch() {
    static const bool enabled = std::getenv("APS5_MEMO_TABLE_PATCH") != nullptr;
    return enabled;
}

std::uint64_t VerifyMemoTablePatchEvery() {
    static const std::uint64_t every = [] {
        const char* text = std::getenv("APS5_VERIFY_MEMO_TABLE_PATCH");
        if (text == nullptr || *text == '\0') return std::uint64_t{0};
        char* end = nullptr;
        const auto value = std::strtoull(text, &end, 10);
        if (end == text || *end != '\0') throw std::runtime_error("ShaderRecompiler: APS5_VERIFY_MEMO_TABLE_PATCH must be a whole number");
        return static_cast<std::uint64_t>(value);
    }();
    return every;
}

ResultMemoEntry* memoSet(const std::unique_ptr<ResultMemoTable>& table, std::uint64_t index) {
    if (table == nullptr) return nullptr;
    return table->data() + static_cast<std::size_t>((index ^ (index >> 32u)) % ResultMemoSets) * ResultMemoWays;
}

constexpr std::size_t MemoPartCount = 7;
constexpr std::size_t TablePartCount = 8;
constexpr std::array<const char*, MemoPartCount + 1> MemoPartNames{"buffers", "images", "samplers", "registered images", "flat SRT and user data", "tables", "other", "none"};
constexpr std::array<const char*, 7> MemoCauseNames{"trimmed", "evicted from its set", "lost otherwise", "masked repeat with its masked entry trimmed", "masked repeat without a masked entry", "new snapshot", "masked repeat, patch invalid"};
constexpr std::array<const char*, 9> TableKindNames{"descriptor addresses only", "layout only", "pointers only", "codes only", "descriptor content", "read ranges only", "table relocated (base and ranges)", "base only", "several"};

bool memoDiagnostics() {
    static const bool enabled = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    return enabled;
}

std::uint64_t memoKey(std::uint64_t variantId, std::uint64_t hash) {
    return (variantId * 0x9e3779b97f4a7c15ull) ^ hash;
}

struct MemoPartNovelty {
    std::mutex mutex;
    std::unordered_map<std::uint64_t, std::array<std::unordered_set<std::uint64_t>, MemoPartCount>> seen;
    std::unordered_map<std::uint64_t, std::array<std::unordered_set<std::uint64_t>, TablePartCount>> seenTables;
    std::unordered_set<std::uint64_t> seenFull, trimmed, trimmedMasked, evicted;
    std::array<std::atomic<std::uint64_t>, MemoPartCount + 1> firstNew{};
    std::array<std::atomic<std::uint64_t>, 7> cause{};
    std::array<std::atomic<std::uint64_t>, 9> tableKind{};
};

MemoPartNovelty& memoPartNovelty() {
    static MemoPartNovelty novelty;
    return novelty;
}

void noteMemoLoss(std::uint64_t variantId, std::uint64_t hash, int kind) {
    auto& novelty = memoPartNovelty();
    std::lock_guard lock(novelty.mutex);
    auto& set = kind == 0 ? novelty.trimmed : kind == 1 ? novelty.trimmedMasked : novelty.evicted;
    if (set.size() > 4'000'000u) set.clear();
    set.insert(memoKey(variantId, hash));
}

void noteMemoMiss(std::uint64_t variantId, std::uint64_t fullHash, std::uint64_t maskedHash, const std::array<std::uint64_t, MemoPartCount>& parts, const std::array<std::uint64_t, TablePartCount>& tableParts, bool patchValid) {
    auto& novelty = memoPartNovelty();
    std::size_t first = MemoPartCount;
    std::size_t cause = 5;
    std::size_t kind = 8;
    {
        std::lock_guard lock(novelty.mutex);
        auto& seen = novelty.seen[variantId];
        for (std::size_t part = 0; part < MemoPartCount; ++part) {
            if (seen[part].insert(parts[part]).second && first == MemoPartCount) first = part;
        }
        const auto full = memoKey(variantId, fullHash);
        const bool fullSeen = !novelty.seenFull.insert(full).second;
        if (novelty.seenFull.size() > 4'000'000u) novelty.seenFull.clear();
        if (novelty.trimmed.erase(full) != 0) cause = 0;
        else if (novelty.evicted.erase(full) != 0) cause = 1;
        else if (fullSeen) cause = 2;
        else if (first == MemoPartCount) cause = novelty.trimmedMasked.erase(memoKey(variantId, maskedHash)) != 0 ? 3 : patchValid ? 4 : 6;
        if (cause == 5 && first == 5) {
            auto& seenTables = novelty.seenTables[variantId];
            unsigned mask = 0;
            for (std::size_t part = 0; part < TablePartCount; ++part) {
                if (seenTables[part].insert(tableParts[part]).second) mask |= 1u << part;
            }
            const unsigned content = (1u << 3u) | (1u << 4u);
            if (mask == (1u << 4u)) kind = 0;
            else if (mask == (1u << 0u)) kind = 1;
            else if (mask == (1u << 1u)) kind = 2;
            else if (mask == (1u << 2u)) kind = 3;
            else if (mask != 0 && (mask & ~content) == 0) kind = 4;
            else if (mask == (1u << 5u)) kind = 5;
            else if (mask != 0 && (mask & ~((1u << 5u) | (1u << 6u))) == 0 && (mask & (1u << 6u)) != 0 && (mask & (1u << 5u)) != 0) kind = 6;
            else if (mask == (1u << 6u)) kind = 7;
        }
    }
    novelty.cause[cause].fetch_add(1, std::memory_order_relaxed);
    if (cause == 5) novelty.firstNew[first].fetch_add(1, std::memory_order_relaxed);
    if (cause == 5 && first == 5) novelty.tableKind[kind].fetch_add(1, std::memory_order_relaxed);
}

struct ResultMemoCounters {
    std::atomic<std::uint64_t> hits{0}, patched{0}, misses{0}, evictions{0}, trimmed{0}, populateNanoseconds{0}, patchNanoseconds{0}, mismatches{0};
    std::atomic<std::uint64_t> tablePatched{0}, tableNanoseconds{0}, tableNoEntry{0}, tableRecipeInvalid{0}, tableVerified{0}, tableChecks{0};
    std::atomic<std::uint64_t> tableCopyNanoseconds{0}, tableResolveNanoseconds{0}, tableBindingNanoseconds{0}, tableBindlessNanoseconds{0}, tableVerifyNanoseconds{0}, tableInFlight{0}, tableInFlightPeak{0};
    std::atomic<std::int64_t> lastReport{0};
    std::atomic<std::uint64_t> clock{0}, heldBytes{0}, heldEntries{0};
};

void applyMemoPatch(RecompileResult& result, const MemoPatch& patch, const ResourceSnapshot& snapshot) {
    for (const auto& [binding, resources] : patch.buffers) {
        auto& words = result.bindings.at(binding).guestDescriptor;
        if (words.size() != resources.size() * 4u) throw std::runtime_error("a patched guest buffer binding changed its width");
        for (std::size_t element = 0; element < resources.size(); ++element) std::copy_n(snapshot.buffers.at(resources[element]).dwords.begin(), 4u, words.begin() + element * 4u);
    }
    if (!patch.userWords.empty()) {
        if (patch.pushData) {
            if (patch.userWords.size() * sizeof(std::uint32_t) > result.pushConstants.size()) throw std::runtime_error("patched user data lies outside the push data");
            for (std::size_t word = 0; word < patch.userWords.size(); ++word) std::memcpy(result.pushConstants.data() + word * sizeof(std::uint32_t), &snapshot.userData.at(patch.userWords[word]), sizeof(std::uint32_t));
        } else {
            auto& words = result.bindings.at(patch.shaderData).guestDescriptor;
            if (patch.userWords.size() > words.size()) throw std::runtime_error("patched user data lies outside the shader data");
            for (std::size_t word = 0; word < patch.userWords.size(); ++word) words[word] = snapshot.userData.at(patch.userWords[word]);
        }
    }
    if (patch.flattenedSrt != MemoPatch::NoBinding) result.bindings.at(patch.flattenedSrt).guestDescriptor = snapshot.flattenedSrt;
    result.poisonedSrtReads = static_cast<std::uint32_t>(snapshot.srtPoison.size()) + snapshot.nullRootReads;
}

bool sameFlags(const ElementFlags& left, const ElementFlags& right) {
    if (left.size() != right.size()) return false;
    for (std::size_t index = 0; index < left.size(); ++index) {
        if (left[index] != right[index]) return false;
    }
    return true;
}

const char* patchedResultDifference(const RecompileResult& patched, const RecompileResult& full);

const char* tablePatchedResultDifference(const RecompileResult& patched, const RecompileResult& full) {
    if (const auto* difference = patchedResultDifference(patched, full)) return difference;
    for (std::size_t index = 0; index < patched.bindings.size(); ++index) {
        const auto& left = patched.bindings[index];
        const auto& right = full.bindings[index];
        if (left.imageShapes != right.imageShapes || left.imageSamplers != right.imageSamplers) return "table binding image shapes or samplers";
        if (!sameFlags(left.imageWritten, right.imageWritten) || !sameFlags(left.imageDepthCompare, right.imageDepthCompare) || !sameFlags(left.imageAtomic, right.imageAtomic) || !sameFlags(left.imageAtomic64, right.imageAtomic64) || !sameFlags(left.imageUintStorage, right.imageUintStorage) || !sameFlags(left.samplerDepthCompare, right.samplerDepthCompare)) return "table binding element flags";
    }
    if (patched.imageTablePoison.size() != full.imageTablePoison.size()) return "image table poison";
    for (std::size_t index = 0; index < patched.imageTablePoison.size(); ++index) {
        const auto& left = patched.imageTablePoison[index];
        const auto& right = full.imageTablePoison[index];
        if (left.words != right.words || left.dwordCount != right.dwordCount || left.resource != right.resource || left.reason != right.reason) return "image table poison";
    }
    if (patched.imageTableRanges != full.imageTableRanges || patched.imageTableReadRanges != full.imageTableReadRanges) return "image table ranges";
    if (patched.imageTableShader != full.imageTableShader || patched.imageTableFaults != full.imageTableFaults) return "image table shader or faults";
    if (patched.bindlessTables != full.bindlessTables) return "bindless tables";
    return nullptr;
}

const char* patchedResultDifference(const RecompileResult& patched, const RecompileResult& full) {
    if (patched.bindings.size() != full.bindings.size()) return "binding count";
    if (patched.pushConstants != full.pushConstants) return "push constants";
    if (patched.specializationId != full.specializationId || patched.spirv.ContentHash() != full.spirv.ContentHash()) return "module";
    if (patched.poisonedSrtReads != full.poisonedSrtReads) return "poisoned SRT reads";
    if (patched.shaderDataUserWords != full.shaderDataUserWords) return "shader data user words";
    if (patched.specialization.size() != full.specialization.size()) return "specialization";
    for (std::size_t index = 0; index < patched.specialization.size(); ++index) {
        if (patched.specialization[index].id != full.specialization[index].id || patched.specialization[index].value != full.specialization[index].value) return "specialization";
    }
    for (std::size_t index = 0; index < patched.bindings.size(); ++index) {
        const auto& left = patched.bindings[index];
        const auto& right = full.bindings[index];
        if (left.role != right.role || left.binding != right.binding || left.count != right.count) return "binding shape";
        if (left.guestDescriptor != right.guestDescriptor) return "binding words";
    }
    return nullptr;
}

ResultMemoCounters& resultMemoCounters() {
    static ResultMemoCounters counters;
    return counters;
}

std::uint64_t nextMemoUse() {
    return resultMemoCounters().clock.fetch_add(1, std::memory_order_relaxed) + 1u;
}

struct MemoCharge {
    explicit MemoCharge(std::uint64_t held) : bytes(held) { resultMemoCounters().heldBytes.fetch_add(bytes, std::memory_order_relaxed); }
    MemoCharge(const MemoCharge&) = delete;
    MemoCharge& operator=(const MemoCharge&) = delete;
    ~MemoCharge() { resultMemoCounters().heldBytes.fetch_sub(bytes, std::memory_order_relaxed); }
    std::uint64_t bytes;
};

template <typename T>
std::uint64_t vectorBytes(const std::vector<T>& values) {
    return static_cast<std::uint64_t>(values.capacity()) * sizeof(T);
}

std::uint64_t vectorBytes(const std::vector<bool>& values) {
    return static_cast<std::uint64_t>(values.capacity() + 7u) / 8u;
}

std::uint64_t vectorBytes(const ElementFlags& values) {
    return values.size() > 64u ? (static_cast<std::uint64_t>(values.size()) + 7u) / 8u : 0u;
}

std::uint64_t descriptorBindingBytes(const DescriptorBinding& binding) {
    return vectorBytes(binding.guestDescriptor) + vectorBytes(binding.imageShapes) + vectorBytes(binding.imageSamplers) + vectorBytes(binding.bufferExtent) + vectorBytes(binding.bufferReadBound) + vectorBytes(binding.samplerDepthCompare) + vectorBytes(binding.imageWritten) + vectorBytes(binding.imageDepthCompare) + vectorBytes(binding.imageAtomic) + vectorBytes(binding.imageAtomic64) + vectorBytes(binding.imageUintStorage) + vectorBytes(binding.bufferAtomic) + vectorBytes(binding.bufferWritten) + vectorBytes(binding.samplerUnnormalized) + vectorBytes(binding.samplerIntegerBorder) + vectorBytes(binding.samplerCoordinatesIgnored) + vectorBytes(binding.imageUnnormalized) + vectorBytes(binding.imageUnnormalizedBaseLevel) + vectorBytes(binding.bufferRead) + vectorBytes(binding.imageOverwrites);
}

std::uint64_t resultBytes(const RecompileResult& result) {
    const auto bytes = [](const auto& values) { return vectorBytes(values); };
    auto total = static_cast<std::uint64_t>(sizeof(RecompileResult)) + bytes(result.vertexInputPatches) + bytes(result.runtimeImageResources) + bytes(result.vertexInputs) + bytes(result.parameterExports) + bytes(result.fragmentParameters) + bytes(result.stencilReferences) + bytes(result.shaderDataUserWords) + bytes(result.specialization) + bytes(result.bindings) + bytes(result.pushConstants) + bytes(result.vertexAttributes) + bytes(result.imageTablePoison) + bytes(result.imageTableRanges) + bytes(result.imageTableReadRanges);
    for (const auto& ranges : result.imageTableReadRanges) total += bytes(ranges);
    for (const auto& binding : result.bindings) total += descriptorBindingBytes(binding);
    return total;
}

std::uint64_t patchBytes(const MemoPatch& patch) {
    auto total = static_cast<std::uint64_t>(sizeof(MemoPatch)) + vectorBytes(patch.buffers) + vectorBytes(patch.userWords) + vectorBytes(patch.tables);
    for (const auto& buffer : patch.buffers) total += vectorBytes(buffer.second);
    for (const auto& table : patch.tables) total += descriptorBindingBytes(table.second.descriptor) + vectorBytes(table.second.tableSamplerMasks) + vectorBytes(table.second.resources);
    return total;
}

std::atomic<std::uint64_t>& resultMemoBudgetBytes() {
    static std::atomic<std::uint64_t> budget{[] {
        const char* value = std::getenv("APS5_RESULT_MEMO_MB");
        const std::uint64_t megabytes = value == nullptr || *value == '\0' ? 256u : std::strtoull(value, nullptr, 10);
        return megabytes << 20u;
    }()};
    return budget;
}

std::uint64_t resultMemoBudget() {
    return resultMemoBudgetBytes().load(std::memory_order_relaxed);
}

struct ResultMemoRegistry {
    std::mutex mutex;
    std::vector<std::weak_ptr<SourceEntry>> sources;
};

ResultMemoRegistry& resultMemoRegistry() {
    static ResultMemoRegistry registry;
    return registry;
}

std::mutex& resultMemoTrimMutex() {
    static std::mutex mutex;
    return mutex;
}

std::function<void()>& resultMemoTrimHook() {
    static std::function<void()> hook;
    return hook;
}

void trimResultMemo(std::uint64_t budget) {
    std::lock_guard trim(resultMemoTrimMutex());
    auto& counters = resultMemoCounters();
    for (auto held = counters.heldBytes.load(std::memory_order_relaxed); held > budget; held = counters.heldBytes.load(std::memory_order_relaxed)) {
        if (auto hook = std::exchange(resultMemoTrimHook(), nullptr)) hook();
        std::vector<std::shared_ptr<SourceEntry>> sources;
        {
            auto& registry = resultMemoRegistry();
            std::lock_guard lock(registry.mutex);
            sources.reserve(registry.sources.size());
            for (const auto& weak : registry.sources) {
                if (auto source = weak.lock()) sources.push_back(std::move(source));
            }
        }
        std::vector<std::pair<std::uint64_t, std::uint64_t>> stamps;
        for (const auto& source : sources) {
            std::lock_guard lock(source->mutex);
            for (const auto* table : {source->memo.get(), source->maskedMemo.get(), source->tableMemo.get()}) {
                if (table == nullptr) continue;
                for (const auto& entry : *table) {
                    if (entry.result != nullptr) stamps.emplace_back(entry.used, entry.charge->bytes / static_cast<std::uint64_t>(std::max<long>(1, entry.charge.use_count())) + entry.recipeBytes);
                }
            }
        }
        if (stamps.empty()) return;
        std::sort(stamps.begin(), stamps.end());
        const auto excess = held - budget / 4u * 3u;
        std::uint64_t freed = 0;
        std::uint64_t threshold = 0;
        for (const auto& [used, bytes] : stamps) {
            threshold = used;
            freed += bytes;
            if (freed >= excess) break;
        }
        std::uint64_t dropped = 0;
        for (const auto& source : sources) {
            std::lock_guard lock(source->mutex);
            for (auto* table : {source->memo.get(), source->maskedMemo.get(), source->tableMemo.get()}) {
                if (table == nullptr) continue;
                const bool maskedTable = table == source->maskedMemo.get();
                const bool tableEntries = table == source->tableMemo.get();
                for (auto& entry : *table) {
                    if (entry.result == nullptr || entry.used > threshold) continue;
                    counters.heldBytes.fetch_sub(entry.recipeBytes, std::memory_order_relaxed);
                    counters.heldEntries.fetch_sub(1, std::memory_order_relaxed);
                    counters.trimmed.fetch_add(1, std::memory_order_relaxed);
                    if (memoDiagnostics() && !tableEntries) noteMemoLoss(entry.variantId, entry.hash, maskedTable ? 1 : 0);
                    entry = {};
                    ++dropped;
                }
            }
        }
        if (dropped == 0) return;
    }
}

void verifyTablePatchedResult(const RecompileResult& patched, const RecompileResult& full, std::uint64_t variantId) {
    resultMemoCounters().tableVerified.fetch_add(1, std::memory_order_relaxed);
    const auto* difference = tablePatchedResultDifference(patched, full);
    if (difference == nullptr) return;
    char message[192];
    std::snprintf(message, sizeof(message), "ShaderRecompiler: a table-patched result of variant %016llx differs from its full materialization in its %s (APS5_VERIFY_MEMO_TABLE_PATCH)", static_cast<unsigned long long>(variantId), difference);
    throw std::runtime_error(message);
}

std::uint64_t lapNanoseconds(std::chrono::steady_clock::time_point& mark) {
    const auto now = std::chrono::steady_clock::now();
    const auto elapsed = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now - mark).count());
    mark = now;
    return elapsed;
}

struct TablePatchTimes {
    std::uint64_t resolve = 0;
    std::uint64_t bindings = 0;
    std::uint64_t bindless = 0;
};

class TablePatchInFlight {
public:
    explicit TablePatchInFlight(ResultMemoCounters& owner) : counters(owner) {
        const auto running = counters.tableInFlight.fetch_add(1, std::memory_order_relaxed) + 1u;
        auto peak = counters.tableInFlightPeak.load(std::memory_order_relaxed);
        while (running > peak && !counters.tableInFlightPeak.compare_exchange_weak(peak, running, std::memory_order_relaxed)) {
        }
    }
    TablePatchInFlight(const TablePatchInFlight&) = delete;
    TablePatchInFlight& operator=(const TablePatchInFlight&) = delete;
    ~TablePatchInFlight() { counters.tableInFlight.fetch_sub(1, std::memory_order_relaxed); }

private:
    ResultMemoCounters& counters;
};

RecompileResult tablePatchBase(const RecompileResult& donor, const MemoPatch& patch) {
    RecompileResult result;
    static_cast<CompiledShaderArtifact&>(result) = static_cast<const CompiledShaderArtifact&>(donor);
    result.specialization = donor.specialization;
    result.specializationId = donor.specializationId;
    result.pushConstants = donor.pushConstants;
    result.readsDepthRemapPush = donor.readsDepthRemapPush;
    result.vertexAttributes = donor.vertexAttributes;
    result.userDataRegisterReads = donor.userDataRegisterReads;
    result.poisonedSrtReads = donor.poisonedSrtReads;
    if (!donor.bindlessHeap) result.bindlessTables = donor.bindlessTables;
    result.runtimeImageShader = donor.runtimeImageShader;
    result.cacheHit = donor.cacheHit;
    result.workgroupMemoryDwords = donor.workgroupMemoryDwords;
    result.shaderDataUserWords = donor.shaderDataUserWords;
    result.bindings.reserve(donor.bindings.size());
    auto table = patch.tables.begin();
    for (std::size_t position = 0; position < donor.bindings.size(); ++position) {
        const auto& binding = donor.bindings[position];
        if (table == patch.tables.end() || table->first != position) {
            result.bindings.push_back(binding);
            continue;
        }
        const auto& descriptor = table->second.descriptor;
        if (binding.role != descriptor.role || binding.binding != descriptor.binding) throw std::runtime_error("ShaderRecompiler: a table-patched binding changed its role or slot");
        result.bindings.push_back(descriptor);
        ++table;
    }
    if (table != patch.tables.end()) throw std::runtime_error("ShaderRecompiler: a table patch names a binding its cached result does not have");
    return result;
}

void applyTablePatch(RecompileResult& result, const MemoPatch& patch, const CompiledVariant& variant, const RecompileRequest& request, const ResourceSnapshot& captured, TablePatchTimes& times) {
    auto mark = std::chrono::steady_clock::now();
    ResourceSnapshot merged;
    const auto& snapshot = mergeTargetImage(variant, request, captured, false, merged);
    const auto resolved = ResourceMaterializer::ResolveImageTablesShared(variant.info.info, snapshot, variant.artifact.variantId);
    const auto& tables = *resolved;
    if (tables.map.empty()) throw std::runtime_error("ShaderRecompiler: a table-patched result resolved no image table map");
    times.resolve += lapNanoseconds(mark);
    for (const auto& [position, entry] : patch.tables) DescriptorBindingBuilder::PopulateTableBinding(result.bindings.at(position), entry, &tables);
    assignTableResult(result, tables, snapshot);
    times.bindings += lapNanoseconds(mark);
    if (result.bindlessHeap) result.bindlessTables = ResourceMaterializer::BindlessTables(variant.info.info, variant.info.stage, snapshot);
    times.bindless += lapNanoseconds(mark);
}

void verifyPatchedResult(const RecompileResult& patched, const RecompileResult& full, std::uint64_t variantId) {
    const auto* difference = patchedResultDifference(patched, full);
    if (difference == nullptr) return;
    resultMemoCounters().mismatches.fetch_add(1, std::memory_order_relaxed);
    static std::atomic<std::uint32_t> printed{0};
    if (const auto index = printed.fetch_add(1, std::memory_order_relaxed); index < 20u) std::fprintf(stderr, "[recompile] masked result memo mismatch %u: variant %016llx differs in its %s\n", index + 1u, static_cast<unsigned long long>(variantId), difference);
}

void reportResultMemo() {
    reportTranslationStages(false);
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    if (!profile) return;
    auto& counters = resultMemoCounters();
    const auto now = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    auto last = counters.lastReport.load(std::memory_order_relaxed);
    if (last == 0) {
        counters.lastReport.compare_exchange_strong(last, now, std::memory_order_relaxed);
        return;
    }
    if (now - last < 10'000'000'000ll || !counters.lastReport.compare_exchange_strong(last, now, std::memory_order_relaxed)) return;
    const auto hits = counters.hits.exchange(0, std::memory_order_relaxed);
    const auto patched = counters.patched.exchange(0, std::memory_order_relaxed);
    const auto misses = counters.misses.exchange(0, std::memory_order_relaxed);
    const auto evictions = counters.evictions.exchange(0, std::memory_order_relaxed);
    const auto trimmed = counters.trimmed.exchange(0, std::memory_order_relaxed);
    const auto populate = counters.populateNanoseconds.exchange(0, std::memory_order_relaxed);
    const auto patching = counters.patchNanoseconds.exchange(0, std::memory_order_relaxed);
    const auto mismatches = counters.mismatches.exchange(0, std::memory_order_relaxed);
    const auto tablePatched = counters.tablePatched.exchange(0, std::memory_order_relaxed);
    const auto tablePatching = counters.tableNanoseconds.exchange(0, std::memory_order_relaxed);
    const auto tableNoEntry = counters.tableNoEntry.exchange(0, std::memory_order_relaxed);
    const auto tableRecipeInvalid = counters.tableRecipeInvalid.exchange(0, std::memory_order_relaxed);
    const auto tableVerified = counters.tableVerified.exchange(0, std::memory_order_relaxed);
    const auto tableCopy = counters.tableCopyNanoseconds.exchange(0, std::memory_order_relaxed);
    const auto tableResolve = counters.tableResolveNanoseconds.exchange(0, std::memory_order_relaxed);
    const auto tableBinding = counters.tableBindingNanoseconds.exchange(0, std::memory_order_relaxed);
    const auto tableBindless = counters.tableBindlessNanoseconds.exchange(0, std::memory_order_relaxed);
    const auto tableVerify = counters.tableVerifyNanoseconds.exchange(0, std::memory_order_relaxed);
    const auto tableInFlightPeak = counters.tableInFlightPeak.exchange(counters.tableInFlight.load(std::memory_order_relaxed), std::memory_order_relaxed);
    const auto perTablePatch = [&](std::uint64_t nanoseconds) { return tablePatched != 0 ? static_cast<double>(nanoseconds) / 1000.0 / static_cast<double>(tablePatched) : 0.0; };
    char tableText[512] = "";
    if (MemoTablePatch()) std::snprintf(tableText, sizeof(tableText), "; table patched %llu (%.1f us each: copy and word patch %.1f, table resolve %.1f, table bindings %.1f, bindless tables %.1f; the module and its specialization are the cached result's; up to %llu at once), refused: no table entry %llu, recipe not patchable %llu; %llu verified (%.1f ms in total, outside the patch time)", static_cast<unsigned long long>(tablePatched), perTablePatch(tablePatching), perTablePatch(tableCopy), perTablePatch(tableResolve), perTablePatch(tableBinding), perTablePatch(tableBindless), static_cast<unsigned long long>(tableInFlightPeak), static_cast<unsigned long long>(tableNoEntry), static_cast<unsigned long long>(tableRecipeInvalid), static_cast<unsigned long long>(tableVerified), static_cast<double>(tableVerify) / 1e6);
    const auto total = static_cast<double>(hits + patched + misses + tablePatched);
    ProfileLine("[recompile] result memo (10 s): %llu hits, %llu patched, %llu misses (%.1f%% hits, %.1f%% patched), Populate %.1f us per miss / %.1f ms in total, patch %.1f us each / %.1f ms in total, %llu evictions, %llu patch mismatches, %llu trimmed; %llu results held, %.1f MiB%s\n", static_cast<unsigned long long>(hits), static_cast<unsigned long long>(patched), static_cast<unsigned long long>(misses), total != 0.0 ? 100.0 * static_cast<double>(hits) / total : 0.0, total != 0.0 ? 100.0 * static_cast<double>(patched) / total : 0.0, misses != 0 ? static_cast<double>(populate) / 1000.0 / static_cast<double>(misses) : 0.0, static_cast<double>(populate) / 1e6, patched != 0 ? static_cast<double>(patching) / 1000.0 / static_cast<double>(patched) : 0.0, static_cast<double>(patching) / 1e6, static_cast<unsigned long long>(evictions), static_cast<unsigned long long>(mismatches), static_cast<unsigned long long>(trimmed), static_cast<unsigned long long>(counters.heldEntries.load(std::memory_order_relaxed)), static_cast<double>(counters.heldBytes.load(std::memory_order_relaxed)) / 1048576.0, tableText);
    if (const auto skipped = RuntimeImageDescriptors::Totals().captureSkips.exchange(0, std::memory_order_relaxed); skipped != 0u || RuntimeImageDescriptors::Totals().programs.load(std::memory_order_relaxed) != 0u) {
        ProfileLine("[runtime-images] table columns read at run time instead of captured and resolved (10 s): %llu; translations so far: %s\n", static_cast<unsigned long long>(skipped), RuntimeImageDescriptors::Summary().c_str());
    }
    {
        auto& novelty = memoPartNovelty();
        const auto describe = [](const auto& names, auto& counts) {
            std::string text;
            for (std::size_t index = 0; index < counts.size(); ++index) {
                char item[96];
                std::snprintf(item, sizeof(item), "%s%s %llu", index == 0 ? "" : ", ", names[index], static_cast<unsigned long long>(counts[index].exchange(0, std::memory_order_relaxed)));
                text += item;
            }
            return text;
        };
        ProfileLine("[recompile] result memo misses by cause (10 s): %s\n", describe(MemoCauseNames, novelty.cause).c_str());
        ProfileLine("[recompile] result memo new snapshots by the first part not seen before for the variant (10 s): %s\n", describe(MemoPartNames, novelty.firstNew).c_str());
        ProfileLine("[recompile] result memo new snapshots whose first new part is the tables, by what is new (10 s): %s\n", describe(TableKindNames, novelty.tableKind).c_str());
    }
    {
        auto& rebuilds = specializedRebuilds();
        const auto count = rebuilds.count.exchange(0, std::memory_order_relaxed);
        const auto words = rebuilds.words.exchange(0, std::memory_order_relaxed);
        const auto nanoseconds = rebuilds.nanoseconds.exchange(0, std::memory_order_relaxed);
        ProfileLine("[recompile] specialized modules built again after their words were released (10 s): %llu, %.1f ms in total, %llu SPIR-V words (APS5_KEEP_SPECIALIZED_MIB keeps them)\n", static_cast<unsigned long long>(count), static_cast<double>(nanoseconds) / 1e6, static_cast<unsigned long long>(words));
    }
    {
        auto& shrink = specializedShrink();
        const auto modules = shrink.modules.exchange(0, std::memory_order_relaxed);
        const auto before = shrink.wordsBefore.exchange(0, std::memory_order_relaxed);
        const auto after = shrink.wordsAfter.exchange(0, std::memory_order_relaxed);
        const auto functions = shrink.calleeFunctions.exchange(0, std::memory_order_relaxed);
        const auto sites = shrink.calleeSites.exchange(0, std::memory_order_relaxed);
        const auto fallbacks = shrink.calleeFallbacks.exchange(0, std::memory_order_relaxed);
        const auto formatModules = shrink.formatModules.exchange(0, std::memory_order_relaxed);
        const auto formatShared = shrink.formatShared.exchange(0, std::memory_order_relaxed);
        ProfileLine("[recompile] specialized module words (10 s): %llu modules specialized, %llu SPIR-V words before redundancy elimination and outlining, %llu after (%.1f%%); shared callees (APS5_SHARED_TABLE_CALLEES): %llu functions called from %llu sites, %llu modules built again without them; format specialization constants (APS5_SPEC_CONSTANT_FORMATS): %llu prepared modules keep them, %llu of them share a module first built for other format values\n", static_cast<unsigned long long>(modules), static_cast<unsigned long long>(before), static_cast<unsigned long long>(after), before != 0u ? 100.0 * static_cast<double>(after) / static_cast<double>(before) : 0.0, static_cast<unsigned long long>(functions), static_cast<unsigned long long>(sites), static_cast<unsigned long long>(fallbacks), static_cast<unsigned long long>(formatModules), static_cast<unsigned long long>(formatShared));
    }
    {
        auto& totals = runtimeSpecializationTotals();
        const auto modules = totals.modules.load(std::memory_order_relaxed);
        if (modules != totals.reportedModules.exchange(modules, std::memory_order_relaxed)) {
            const auto refused = [&](SpecializationTableRefusal reason) { return static_cast<unsigned long long>(totals.refused.at(static_cast<std::size_t>(reason)).load(std::memory_order_relaxed)); };
            ProfileLine("[recompile] runtime specialization (APS5_RUNTIME_SPECIALIZATION, process totals): %llu modules built with a runtime table from %llu table layouts, %llu constants lowered; refused: %llu %s, %llu %s, %llu %s, %llu %s\n", static_cast<unsigned long long>(modules), static_cast<unsigned long long>(totals.layouts.load(std::memory_order_relaxed)), static_cast<unsigned long long>(totals.lowered.load(std::memory_order_relaxed)), refused(SpecializationTableRefusal::OutsideFunction), SpecializationTableRefusalName(SpecializationTableRefusal::OutsideFunction), refused(SpecializationTableRefusal::ConstantOperand), SpecializationTableRefusalName(SpecializationTableRefusal::ConstantOperand), refused(SpecializationTableRefusal::Decorated), SpecializationTableRefusalName(SpecializationTableRefusal::Decorated), refused(SpecializationTableRefusal::Type), SpecializationTableRefusalName(SpecializationTableRefusal::Type));
        }
    }
    auto& plans = resourcePlans();
    const auto interval = TakeResourcePlanInterval();
    ProfileLine("[recompile] resource plans (10 s): %llu reloaded, %llu evicted; %llu plans held, %.1f MiB of a %.1f MiB budget\n", static_cast<unsigned long long>(interval.reloads), static_cast<unsigned long long>(interval.evictions), static_cast<unsigned long long>(plans.heldPlans.load(std::memory_order_relaxed)), static_cast<double>(plans.heldBytes.load(std::memory_order_relaxed)) / 1048576.0, static_cast<double>(resourcePlanBudgetBytes().load(std::memory_order_relaxed)) / 1048576.0);
    if (compactPlans()) ProfileLine("[recompile] compact resource plans (10 s): %llu decoded from memory; %llu images held, %.1f MiB of a %.1f MiB budget (0 is unbounded), %llu images dropped in total\n", static_cast<unsigned long long>(interval.compactReloads), static_cast<unsigned long long>(compactPlanImages().load(std::memory_order_relaxed)), static_cast<double>(compactPlanImageBytes().load(std::memory_order_relaxed)) / 1048576.0, static_cast<double>(compactPlanBudgetBytes()) / 1048576.0, static_cast<unsigned long long>(plans.compactDrops.load(std::memory_order_relaxed)));
}

// Everything materializeResult reads besides the variant: the snapshot (the descriptor words, the
// flattened SRT, the user data, the uniform fill) and, for the vertex family, the V# table the
// attributes are resolved from.
std::uint64_t snapshotHash(const RecompileRequest& request, const ResourceSnapshot& snapshot, bool masked, std::span<const BufferSubstitute> substitutes = {}, std::array<std::uint64_t, MemoPartCount>* prefixes = nullptr, std::array<std::uint64_t, TablePartCount>* tableParts = nullptr, bool skipTables = false) {
    std::uint64_t hash = 0xcbf29ce484222325ull;
    const auto mix = [&](std::uint64_t value) {
        hash ^= value;
        hash *= 0x100000001b3ull;
    };
    const auto mixWords = [&](std::span<const std::uint32_t> words) {
        mix(words.size());
        for (const auto word : words) mix(word);
    };
    const auto mixDescriptors = [&](const std::vector<DescriptorValue>& values) {
        mix(values.size());
        for (const auto& value : values) {
            mix(value.dwordCount);
            mix(value.availableDwordMask);
            for (std::uint32_t i = 0; i < value.dwordCount && i < value.dwords.size(); ++i) mix(value.dwords[i]);
        }
    };
    if (masked) {
        mix(snapshot.buffers.size());
        for (std::size_t index = 0; index < snapshot.buffers.size(); ++index) {
            const auto& value = snapshot.buffers[index];
            mix(value.dwordCount);
            mix(value.availableDwordMask);
            const auto fields = BufferSpecializationFields(value, substitutes, index);
            mix(fields.known ? 4u | fields.misalignment | fields.tail << 3u : 0u);
            mix(fields.word1);
            if (value.dwordCount > 3u) mix(fields.word3);
            for (std::uint32_t i = 4; i < value.dwordCount && i < value.dwords.size(); ++i) mix(value.dwords[i]);
        }
    } else {
        mixDescriptors(snapshot.buffers);
        for (std::size_t index = 0; index < substitutes.size() && index < snapshot.buffers.size(); ++index) {
            const auto fields = BufferSpecializationFields(snapshot.buffers[index], substitutes, index);
            mix(fields.word1);
            mix(fields.word3);
            mix(fields.known ? 4u | fields.misalignment | fields.tail << 3u : 0u);
        }
    }
    if (prefixes != nullptr) (*prefixes)[0] = hash;
    mixDescriptors(snapshot.images);
    if (prefixes != nullptr) (*prefixes)[1] = hash;
    mixDescriptors(snapshot.samplers);
    if (prefixes != nullptr) (*prefixes)[2] = hash;
    mix(snapshot.registeredImages.size());
    for (const auto& view : snapshot.registeredImages) {
        mix(view.resource);
        mix(view.record);
        mix(view.address);
        mix(view.rangeAddress);
        mix(view.rangeBytes);
        mix(view.allocationAddress);
        mix(view.allocationBytes);
        mix(view.backingSerial);
        mix(view.hasRange);
        mix(view.readable);
        mix(view.writable);
        mix(view.gpu);
        for (const auto word : view.provenance.dwords) mix(word);
        for (const auto word : view.effective.dwords) mix(word);
    }
    if (prefixes != nullptr) (*prefixes)[3] = hash;
    if (masked) {
        mix(snapshot.flattenedSrt.size());
        mix(snapshot.userData.size());
    } else {
        mixWords(snapshot.flattenedSrt);
        mixWords(snapshot.userData);
    }
    mix(static_cast<std::uint64_t>(snapshot.uniformFill.kind));
    mix(snapshot.uniformFill.resource);
    for (const auto stride : snapshot.uniformFill.groupStride) mix(stride);
    mix(snapshot.uniformFill.words);
    mix(snapshot.uniformFill.value);
    if (prefixes != nullptr) (*prefixes)[4] = hash;
    if (tableParts != nullptr) tableParts->fill(0xcbf29ce484222325ull);
    const auto& tables = snapshot.tables;
    if (skipTables) mix(tables.tables.size());
    else mix(tables.shader);
    const auto mixTable = [&](const ImageTableColumnSnapshot& table) {
        mix(table.base);
        mix(table.size);
        mix(table.records);
        mix(table.keys);
        mix(table.fault);
        mix(table.outside ? 1u : 0u);
        mix(table.nested ? 1u : 0u);
        mix(table.pointerKeyed ? 1u : 0u);
        mix(table.pointers.Hash());
        mix(table.codes.Hash());
        mix(table.words.Hash());
        mix(table.readRanges.Hash());
        if (tableParts == nullptr) return;
        const auto component = [&](std::size_t index, std::uint64_t value) { (*tableParts)[index] = ((*tableParts)[index] ^ value) * 0x100000001b3ull; };
        for (const auto field : {table.size, static_cast<std::uint64_t>(table.records), static_cast<std::uint64_t>(table.keys), static_cast<std::uint64_t>(table.fault), std::uint64_t{table.outside}, std::uint64_t{table.nested}, std::uint64_t{table.pointerKeyed}}) component(0, field);
        component(6, table.base);
        for (const auto& range : table.readRanges) {
            component(7, range.first - table.base);
            component(7, range.second);
        }
        component(1, table.pointers.Hash());
        component(2, table.codes.Hash());
        component(4, table.words.Hash());
        component(5, table.readRanges.Hash());
        component(3, table.words.size());
        for (const auto& value : table.words) {
            component(3, value.dwordCount);
            component(3, value.availableDwordMask);
            for (std::size_t dword = 0; dword < value.dwords.size(); ++dword) component(3, dword == 0 ? 0u : dword == 1 ? (value.dwords[dword] & ~0xffu) : value.dwords[dword]);
        }
    };
    if (!skipTables) {
        mix(tables.tables.size());
        for (const auto& table : tables.tables) mixTable(table);
        mix(tables.nested.size());
        for (const auto& table : tables.nested) mixTable(table);
        mix(tables.ranges.size());
        for (const auto& [base, size] : tables.ranges) {
            mix(base);
            mix(size);
        }
    }
    if (prefixes != nullptr) (*prefixes)[5] = hash;
    for (const auto threads : partialThreads(request)) mix(threads);
    mix(request.layout.pushConstantOffsetBytes);
    if (request.context.pixel) {
        for (const auto mapping : request.context.pixel->targetExportMapping) mix(mapping);
        for (const auto packing : request.context.pixel->targetExportPacking) mix(static_cast<std::uint64_t>(packing));
        mix(request.context.pixel->dualSourceBlend);
        mix(request.context.pixel->reversedBlend);
        mix(static_cast<std::uint64_t>(request.context.pixel->rasterPrimitive));
        mix(request.context.pixel->layerExported);
        mix(request.context.pixel->targetMerges.size());
        for (const auto& merge : request.context.pixel->targetMerges) {
            mix(merge.target);
            mix(merge.mask);
            mix(merge.samples);
            mix(static_cast<std::uint64_t>(merge.packing));
            mix(merge.blendControl);
            mix(merge.layered);
            mix(merge.firstSlice);
            mix(merge.lastSlice);
            for (const auto word : merge.descriptor) mix(word);
            if (!merge.blend.enabled) continue;
            mix(merge.blend.snorm);
            mix(merge.blend.colorSource);
            mix(merge.blend.colorDestination);
            mix(merge.blend.colorOperation);
            mix(merge.blend.alphaSource);
            mix(merge.blend.alphaDestination);
            mix(merge.blend.alphaOperation);
            mix(merge.blend.writeMask);
            for (const auto word : merge.blend.constants) mix(word);
        }
    }
    if (request.context.vertex) {
        const auto& vertex = *request.context.vertex;
        const auto count = std::min<std::uint32_t>(vertex.resourcesNum, ShaderVertexStageInfo::MaxResources);
        mix(count);
        for (std::uint32_t i = 0; i < count; ++i) {
            for (const auto field : vertex.resources[i].fields) mix(field);
            mix(vertex.resourcesDst[i].fetchIndex);
        }
    } else {
        mix(1ull << 32u);
    }
    if (request.target.runtimeSpecialization != RuntimeSpecializationMode::Off) mix((static_cast<std::uint64_t>(request.target.runtimeSpecialization) << 32u) | request.target.runtimeSpecializationMinWords);
    if (prefixes != nullptr) (*prefixes)[6] = hash;
    return hash;
}

// The memo'd result of `source`'s variant for the snapshot (design13 R5): a hit returns the shared
// object, a miss materializes outside the source mutex and inserts (a concurrent miss's object is
// as good). `memoHit` reports the hit.
std::shared_ptr<const RecompileResult> materializePreparedMemoized(SourceEntry& source, const std::shared_ptr<const CompiledVariant>& variant, const RecompileRequest& request, const ResourceSnapshot& snapshot, bool cacheHit, bool* memoHit, bool memoOnly = false, bool* contended = nullptr) {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    const auto variantId = variant->artifact.variantId;
    const auto substitutes = bufferSubstitutesEnabled() && variant->substitutes != nullptr ? variant->substitutes->Slots() : std::vector<BufferSubstitute>{};
    const auto fieldSalt = (variant->runtimeBufferFields != nullptr ? variant->runtimeBufferFields->Generation() * 0x9fb21c651e98df25ull : 0u) ^ (variant->runtimeImageFields != nullptr ? variant->runtimeImageFields->Generation() * 0xc4ceb9fe1a85ec53ull : 0u);
    const auto varyingSalt = (request.target.runtimeSpecialization == RuntimeSpecializationMode::Learned && variant->varying != nullptr ? variant->varying->Generation() * 0xd6e8feb86659fd93ull : 0u) ^ fieldSalt;
    const auto hash = snapshotHash(request, snapshot, false, substitutes) ^ varyingSalt;
    const auto index = (variantId * 0x9e3779b97f4a7c15ull) ^ hash;
    auto& counters = resultMemoCounters();
    const auto acquire = [&](std::unique_lock<std::mutex>& lock) {
        if (!memoOnly) {
            lock.lock();
            return true;
        }
        if (lock.try_lock()) return true;
        if (contended != nullptr) *contended = true;
        return false;
    };
    {
        std::unique_lock lock(source.mutex, std::defer_lock);
        if (!acquire(lock)) return nullptr;
        if (auto* set = memoSet(source.memo, index)) {
            for (std::size_t way = 0; way < ResultMemoWays; ++way) {
                auto& entry = set[way];
                if (entry.result == nullptr || entry.variantId != variantId || entry.hash != hash) continue;
                entry.used = nextMemoUse();
                counters.hits.fetch_add(1, std::memory_order_relaxed);
                if (memoHit != nullptr) *memoHit = true;
                reportResultMemo();
                return entry.result;
            }
        }
    }
    const bool masking = MaskedResultMemo();
    std::array<std::uint64_t, MemoPartCount> parts{};
    std::array<std::uint64_t, TablePartCount> tableParts{};
    const auto maskedHash = masking ? snapshotHash(request, snapshot, true, substitutes, profile ? &parts : nullptr, profile ? &tableParts : nullptr) ^ varyingSalt : 0u;
    const auto maskedIndex = (variantId * 0x9e3779b97f4a7c15ull) ^ maskedHash;
    std::shared_ptr<const RecompileResult> donor;
    std::shared_ptr<const MemoPatch> donorPatch;
    if (masking) {
        std::unique_lock lock(source.mutex, std::defer_lock);
        if (!acquire(lock)) return nullptr;
        if (auto* set = memoSet(source.maskedMemo, maskedIndex)) {
            for (std::size_t way = 0; way < ResultMemoWays; ++way) {
                auto& entry = set[way];
                if (entry.result == nullptr || entry.variantId != variantId || entry.hash != maskedHash) continue;
                entry.used = nextMemoUse();
                donor = entry.result;
                donorPatch = entry.patch;
                break;
            }
        }
    }
    if (memoOnly && donor == nullptr) return nullptr;
    const bool tablePatching = masking && MemoTablePatch() && !snapshot.tables.tables.empty();
    const auto tableHash = tablePatching ? snapshotHash(request, snapshot, true, substitutes, nullptr, nullptr, true) ^ varyingSalt : 0u;
    const auto tableIndex = (variantId * 0x9e3779b97f4a7c15ull) ^ tableHash;
    std::shared_ptr<const RecompileResult> tableDonor;
    std::shared_ptr<const MemoPatch> tableDonorPatch;
    if (tablePatching && donor == nullptr) {
        std::lock_guard lock(source.mutex);
        if (auto* set = memoSet(source.tableMemo, tableIndex)) {
            for (std::size_t way = 0; way < ResultMemoWays; ++way) {
                auto& entry = set[way];
                if (entry.result == nullptr || entry.patch == nullptr || entry.variantId != variantId || entry.hash != tableHash) continue;
                entry.used = nextMemoUse();
                tableDonor = entry.result;
                tableDonorPatch = entry.patch;
                break;
            }
        }
        if (tableDonor == nullptr) counters.tableNoEntry.fetch_add(1, std::memory_order_relaxed);
    }
    const auto started = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    std::shared_ptr<RecompileResult> result;
    std::shared_ptr<MemoPatch> patch;
    if (tableDonor != nullptr) {
        TablePatchTimes times;
        {
            const TablePatchInFlight inFlight(counters);
            auto mark = std::chrono::steady_clock::now();
            result = std::make_shared<RecompileResult>(tablePatchBase(*tableDonor, *tableDonorPatch));
            applyMemoPatch(*result, *tableDonorPatch, snapshot);
            const auto copied = lapNanoseconds(mark);
            applyTablePatch(*result, *tableDonorPatch, *variant, request, snapshot, times);
            if (profile) {
                counters.tableNanoseconds.fetch_add(static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count()), std::memory_order_relaxed);
                counters.tableCopyNanoseconds.fetch_add(copied, std::memory_order_relaxed);
                counters.tableResolveNanoseconds.fetch_add(times.resolve, std::memory_order_relaxed);
                counters.tableBindingNanoseconds.fetch_add(times.bindings, std::memory_order_relaxed);
                counters.tableBindlessNanoseconds.fetch_add(times.bindless, std::memory_order_relaxed);
            }
        }
        if (const auto every = VerifyMemoTablePatchEvery(); every != 0 && counters.tableChecks.fetch_add(1, std::memory_order_relaxed) % every == 0) {
            auto mark = std::chrono::steady_clock::now();
            verifyTablePatchedResult(*result, materializeResult(*variant, request, snapshot, false, nullptr, &substitutes), variantId);
            if (profile) counters.tableVerifyNanoseconds.fetch_add(lapNanoseconds(mark), std::memory_order_relaxed);
        }
        counters.tablePatched.fetch_add(1, std::memory_order_relaxed);
    } else if (donor != nullptr) {
        result = std::make_shared<RecompileResult>(*donor);
        applyMemoPatch(*result, *donorPatch, snapshot);
        if (VerifyMaskedResultMemo()) verifyPatchedResult(*result, materializeResult(*variant, request, snapshot, false, nullptr, &substitutes), variantId);
        if (profile) counters.patchNanoseconds.fetch_add(static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count()), std::memory_order_relaxed);
        counters.patched.fetch_add(1, std::memory_order_relaxed);
    } else {
        if (const auto learned = learnedVariant(source, variant, request, snapshot); learned != variant) return materializePreparedMemoized(source, learned, request, snapshot, cacheHit, memoHit, memoOnly, contended);
        if (masking) patch = std::make_shared<MemoPatch>();
        result = std::make_shared<RecompileResult>(materializeResult(*variant, request, snapshot, false, patch.get(), &substitutes));
        if (profile) counters.populateNanoseconds.fetch_add(static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count()), std::memory_order_relaxed);
        counters.misses.fetch_add(1, std::memory_order_relaxed);
        if (profile && masking) noteMemoMiss(variantId, hash, maskedHash, parts, tableParts, patch != nullptr && patch->valid);
    }
    result->cacheHit = cacheHit;
    std::shared_ptr<const RecompileResult> shared = std::move(result);
    if (donor != nullptr) {
        reportResultMemo();
        return shared;
    }
    const std::shared_ptr<const MemoPatch> maskedRecipe = tableDonor != nullptr ? tableDonorPatch : std::shared_ptr<const MemoPatch>(patch);
    const auto charge = std::make_shared<MemoCharge>(resultBytes(*shared));
    const auto insert = [&](std::unique_ptr<ResultMemoTable>& table, std::uint64_t at, std::uint64_t key, std::shared_ptr<const MemoPatch> recipe, bool count) {
        if (table == nullptr) {
            table = std::make_unique<ResultMemoTable>();
            if (source.memo == nullptr || source.maskedMemo == nullptr) {
                auto& registry = resultMemoRegistry();
                std::lock_guard registryLock(registry.mutex);
                registry.sources.push_back(source.weak_from_this());
            }
        }
        auto* set = memoSet(table, at);
        auto* victim = set;
        for (std::size_t way = 0; way < ResultMemoWays; ++way) {
            auto& entry = set[way];
            if (entry.result != nullptr && entry.variantId == variantId && entry.hash == key) {
                entry.used = nextMemoUse();
                return entry.result;
            }
            if (entry.used < victim->used) victim = &entry;
        }
        if (victim->result != nullptr) {
            if (count) counters.evictions.fetch_add(1, std::memory_order_relaxed);
            if (profile && count) noteMemoLoss(victim->variantId, victim->hash, 2);
            counters.heldBytes.fetch_sub(victim->recipeBytes, std::memory_order_relaxed);
            counters.heldEntries.fetch_sub(1, std::memory_order_relaxed);
        }
        const auto held = recipe != nullptr ? patchBytes(*recipe) : 0u;
        *victim = {variantId, key, shared, nextMemoUse(), std::move(recipe), charge, held};
        counters.heldBytes.fetch_add(held, std::memory_order_relaxed);
        counters.heldEntries.fetch_add(1, std::memory_order_relaxed);
        return shared;
    };
    {
        std::lock_guard lock(source.mutex);
        shared = insert(source.memo, index, hash, nullptr, true);
        if (maskedRecipe != nullptr && maskedRecipe->valid) static_cast<void>(insert(source.maskedMemo, maskedIndex, maskedHash, maskedRecipe, false));
        if (tablePatching && tableDonor == nullptr) {
            if (patch != nullptr && patch->valid && patch->resolvedTables) static_cast<void>(insert(source.tableMemo, tableIndex, tableHash, patch, false));
            else counters.tableRecipeInvalid.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (const auto budget = resultMemoBudget(); budget != 0 && counters.heldBytes.load(std::memory_order_relaxed) > budget) trimResultMemo(budget);
    reportResultMemo();
    return shared;
}

std::shared_ptr<const RecompileResult> materializeMemoized(SourceEntry& source, const RecompileRequest& request, const ResourceSnapshot& snapshot, bool* memoHit) {
    std::shared_ptr<const CompiledVariant> variant;
    bool cacheHit = false;
    {
        std::lock_guard lock(source.mutex);
        variant = findOrCompileVariant(source, request, cacheHit);
    }
    return materializePreparedMemoized(source, variant, request, snapshot, cacheHit, memoHit);
}

// The capture already resolved the source entry (stage input validation included) and materialized
// the request over exactly the words the driver captured, so neither is repeated here.
std::shared_ptr<const RecompileResult> RecompileImpl(const RecompileRequest& request, const ResourceCapture& capture, bool* memoHit) {
    if (!request.useCache || capture.source == nullptr) {
        auto program = PrepareResourceProgram(request);
        const auto variant = CountedCompile([&] { return compileVariant(request, std::move(program)); });
        return std::make_shared<const RecompileResult>(materializeResult(variant, request, capture.snapshot));
    }
    if (!ResultMemo()) return std::make_shared<const RecompileResult>(materializeVariant(*capture.source, request, capture.snapshot));
    return materializeMemoized(*capture.source, request, capture.snapshot, memoHit);
}

template <typename Impl, typename Retry>
auto withNanSpeculationFallback(const RecompileRequest& request, Impl&& impl, Retry&& retry) -> decltype(impl()) {
    if (!NanSpeculation().enabled || NanSpeculationSuppressed(request.shader.codeAddress)) return impl();
    try {
        return impl();
    } catch (const ConvertedSampleRequired&) {
        throw;
    } catch (const LayerRowSamplesRequired&) {
        throw;
    } catch (const std::bad_alloc&) {
        throw;
    } catch (const std::exception& error) {
        if (!NanSpeculationApplied(request.shader.codeAddress) || !SuppressNanSpeculation(request.shader.codeAddress)) throw;
        const std::string_view reason(error.what());
        std::fprintf(stderr, "[recompile] nan speculation failed for 0x%llx (%u programs fell back): %.200s; recompiling without it\n", static_cast<unsigned long long>(request.shader.codeAddress), NanSpeculationFallbacks(), std::string(reason.substr(0u, reason.find('\n'))).c_str());
        try {
            auto result = retry();
            NoteNanSpeculationFallback(static_cast<std::uint32_t>(request.shader.stage));
            return result;
        } catch (...) {
            RestoreNanSpeculation(request.shader.codeAddress);
            throw;
        }
    }
}

template <typename Impl>
auto withNanSpeculationFallback(const RecompileRequest& request, Impl&& impl) -> decltype(impl()) {
    return withNanSpeculationFallback(request, impl, impl);
}

template <typename Impl>
auto retryWithoutNanSpeculation(const RecompileRequest& request, Impl&& impl) -> decltype(impl()) {
    if (!NanSpeculation().enabled || NanSpeculationSuppressed(request.shader.codeAddress)) return impl();
    try {
        return impl();
    } catch (const ConvertedSampleRequired&) {
        throw;
    } catch (const LayerRowSamplesRequired&) {
        throw;
    } catch (const std::bad_alloc&) {
        throw;
    } catch (const std::exception& error) {
        if (!NanSpeculationApplied(request.shader.codeAddress) || !SuppressNanSpeculation(request.shader.codeAddress)) throw;
        const std::string_view reason(error.what());
        const std::string text(reason.substr(0u, reason.find('\n')));
        std::fprintf(stderr, "[recompile] nan speculation failed for 0x%llx (%u programs fell back): %.200s; preparing again without it\n", static_cast<unsigned long long>(request.shader.codeAddress), NanSpeculationFallbacks(), text.c_str());
        throw NanSpeculationRetry(text);
    }
}

template <typename Impl>
auto recompileReporting(const RecompileRequest& request, Impl&& impl) -> decltype(impl()) {
    try {
        return impl();
    } catch (const ConvertedSampleRequired&) {
        throw;
    } catch (const UnsignedPacked32ModesRequired&) {
        throw;
    } catch (const std::exception& e) {
        NoteFailureOnce();
        constexpr auto requestSerializer = RequestSerializer{};
        throw std::runtime_error(std::string("ShaderRecompiler::Recompile: ") + e.what() + "\nRecompileRequest:\n" + requestSerializer.Serialize(request));
    } catch (...) {
        throw std::runtime_error("ShaderRecompiler::Recompile: unknown exception");
    }
}

}

std::uint64_t MetadataBytes(const RecompileResult& result) {
    return resultBytes(result);
}

std::shared_ptr<const IrResourcePlan> GetResourcePlan(const RecompileRequest& request) {
    static_cast<void>(RequestInputInfo(request));
    if (request.useCache) {
        const auto source = getSource(request);
        auto plan = acquirePlan(request, source, false);
        trimResourcePlansOverBudget();
        return plan;
    }
    return makeResourcePlan(request);
}

void ReleaseUndrawnResourcePlan(const SourceHandle& handle) {
    releaseUndrawnPlan(handle);
}

namespace {

// The capture's materialization; with pure flat slots in the plan the walk's read addresses are
// traced into the capture (ResourceCapture::readTrace).
void materializeCapture(ResourceCapture& capture, const SrtRuntime& runtime) {
    const auto& plan = *capture.plan;
    SrtRuntime traced = runtime;
    traced.userDataUse = &capture.userDataUse;
    if (std::none_of(plan.pureFlatSlots.begin(), plan.pureFlatSlots.end(), [](std::uint8_t pure) { return pure != 0u; })) {
        ResourceMaterializer{}.Materialize(plan, traced, capture.snapshot);
        return;
    }
    traced.readTrace = &capture.readTrace;
    ResourceMaterializer{}.Materialize(plan, traced, capture.snapshot);
    auto& other = capture.readTrace.otherReads;
    if (other.size() > 1) {
        std::sort(other.begin(), other.end());
        other.erase(std::unique(other.begin(), other.end()), other.end());
    }
}

}

static std::shared_ptr<const ResourceCapture> captureResources(const RecompileRequest& request, const SrtRuntime& runtime);

std::shared_ptr<const ResourceCapture> CaptureResources(const RecompileRequest& request, const SrtRuntime& runtime) {
    return withNanSpeculationFallback(request, [&] { return captureResources(request, runtime); });
}

static std::shared_ptr<const ResourceCapture> captureResources(const RecompileRequest& request, const SrtRuntime& runtime) {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    const auto started = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    // Validates the stage inputs once per request, as GetResourcePlan and Recompile(request) do.
    static_cast<void>(RequestInputInfo(request));
    auto capture = std::make_shared<ResourceCapture>();
    if (request.useCache) {
        capture->source = getSource(request);
        capture->plan = acquirePlan(request, capture->source, true);
        trimResourcePlansOverBudget();
    } else {
        capture->plan = makeResourcePlan(request);
    }
    if (profile) capture->sourceNanoseconds = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count());
    materializeCapture(*capture, runtime);
    return capture;
}

void LearnRuntimeBuffers(const RecompileRequest& request, const ResourceCapture& capture) {
    if (capture.source == nullptr || capture.plan == nullptr) return;
    std::shared_ptr<RuntimeBufferFieldTable> table;
    {
        std::lock_guard lock(capture.source->mutex);
        table = learnedTable(*capture.source, request, capture.plan->info.buffers);
    }
    if (table != nullptr) observeRuntimeBufferFields(*table, capture.plan->info, capture.snapshot);
    std::shared_ptr<RuntimeImageFieldTable> images;
    {
        std::lock_guard lock(capture.source->mutex);
        images = learnedImageTable(*capture.source, request, capture.plan->info.images.size());
    }
    if (images != nullptr) observeRuntimeImageFields(*images, capture.plan->info, capture.snapshot, request);
}

std::shared_ptr<const SourceHandle> ResolveSource(const RecompileRequest& request) {
    if (!request.useCache) return nullptr;
    static_cast<void>(RequestInputInfo(request));
    return std::make_shared<const SourceHandle>(SourceHandle{getSource(request)});
}

std::shared_ptr<const SourceHandle> PrepareShader(const RecompileRequest& request) {
    return PrepareShader(request, nullptr);
}

std::shared_ptr<const SourceHandle> PrepareShader(const RecompileRequest& request, ShaderPreparationContext* preparation) {
    std::shared_ptr<const SourceHandle> prepared;
    {
        const StageClock clock(TranslationStage::Prepare);
        prepared = recompileReporting(request, [&] { return withNanSpeculationFallback(request, [&]() -> std::shared_ptr<const SourceHandle> {
            static_cast<void>(RequestInputInfo(request));
            auto handle = std::make_shared<SourceHandle>();
            handle->source = getSource(request, preparation, false);
            RecompileCacheKey::BuildInterface(request, handle->staticKey);
            handle->staticKey.push_back(HostSubgroupSize(request));
            bool cacheHit = false;
            std::lock_guard lock(handle->source->mutex);
            handle->artifact = findOrCompileVariant(*handle->source, request, cacheHit, preparation);
            return handle;
        }); });
    }
    trimResourcePlansOverBudget();
    reportTranslationStages(false);
    return prepared;
}

bool MatchesPreparedShader(const RecompileRequest& request, const SourceHandle& handle) {
    struct PreparedKeyStorage {};
    auto& key = HostThreadLocal<std::vector<std::uint64_t>, PreparedKeyStorage>();
    BuildPreparedShaderKey(request, key);
    return MatchesPreparedShader(request, handle, key);
}

void BuildPreparedShaderKey(const RecompileRequest& request, std::vector<std::uint64_t>& key) {
    RecompileCacheKey::BuildInterface(request, key);
    key.push_back(HostSubgroupSize(request));
}

bool MatchesPreparedShader(const RecompileRequest& request, const SourceHandle& handle, std::span<const std::uint64_t> key) {
    if (handle.source == nullptr || handle.artifact == nullptr) return false;
    const auto& layout = request.layout;
    const auto& prepared = handle.artifact->bindings.layout;
    if (layout.descriptorSet != handle.artifact->layout.descriptorSet || layout.firstBinding != handle.artifact->layout.firstBinding) return false;
    if (layout.pushConstantOffsetBytes % 4u != 0u || layout.pushConstantSizeBytes % 4u != 0u || layout.pushConstantOffsetBytes > NativePushConstantSize || layout.pushConstantSizeBytes > NativePushConstantSize - layout.pushConstantOffsetBytes) return false;
    const auto words = prepared.ShaderDataDwords();
    const auto pushSize = layout.pushConstantSizeBytes / 4u;
    const auto dataSize = !handle.artifact->artifact.stencilReferences.empty() && pushSize != 0u ? pushSize - 1u : pushSize;
    const bool usesPush = words != 0u && words <= dataSize;
    if (prepared.UsesPushData() != usesPush) return false;
    if (!handle.artifact->artifact.stencilReferences.empty() && (prepared.stencilReferenceDword >= layout.pushConstantSizeBytes / 4u || prepared.stencilReferenceDword != (usesPush ? words : 0u))) return false;
    if (!std::ranges::equal(key, handle.staticKey) || handle.source->code.size() != request.shader.code.size()) return false;
    return handle.source->code.data() == request.shader.code.data() || std::ranges::equal(handle.source->code, request.shader.code);
}

std::span<const std::uint32_t> GetPreparedCode(const SourceHandle& handle) {
    if (handle.source == nullptr || handle.artifact == nullptr) throw std::runtime_error("ShaderRecompiler: prepared artifact is missing");
    return handle.source->code;
}

PreparedShaderInvocation::PreparedShaderInvocation(const RecompileRequest& request, const std::shared_ptr<const SourceHandle>& handle) : request(request), handle(handle) {
    this->request.context.linkedCallFallbacks = handle->source->linkedCallFallbacks;
    this->request.context.splitState = handle->source->splitState;
}

std::optional<PreparedShaderInvocation> PreparedShaderInvocation::TryCreate(const RecompileRequest& request, const std::shared_ptr<const SourceHandle>& handle) {
    struct PreparedKeyStorage {};
    auto& key = HostThreadLocal<std::vector<std::uint64_t>, PreparedKeyStorage>();
    BuildPreparedShaderKey(request, key);
    return TryCreate(request, handle, key);
}

std::optional<PreparedShaderInvocation> PreparedShaderInvocation::TryCreate(const RecompileRequest& request, const std::shared_ptr<const SourceHandle>& handle, std::span<const std::uint64_t> key) {
    if (handle == nullptr || !MatchesPreparedShader(request, *handle, key)) return std::nullopt;
    if (request.shader.stage != ShaderStage::Compute && request.shader.stage != ShaderStage::Fragment) ValidateRequestInputs(request);
    return PreparedShaderInvocation(request, handle);
}

std::shared_ptr<const ResourceCapture> PreparedShaderInvocation::Capture(const SrtRuntime& runtime) const {
    return retryWithoutNanSpeculation(request, [&] {
        throwInjectedNanFailure(request);
        auto capture = std::make_shared<ResourceCapture>();
        capture->source = handle->source;
        capture->plan = acquirePlan(request, handle->source, true, handle.get());
        trimResourcePlansOverBudget();
        materializeCapture(*capture, runtime);
        return capture;
    });
}

std::shared_ptr<const RecompileResult> PreparedShaderInvocation::Materialize(const ResourceCapture& capture) const {
    if (capture.source != handle->source) throw std::runtime_error("ShaderRecompiler: resource capture belongs to another prepared shader");
    if (request.useCache && ResultMemo()) return materializePreparedMemoized(*handle->source, handle->artifact, request, capture.snapshot, true, nullptr);
    const auto variant = learnedVariant(*handle->source, handle->artifact, request, capture.snapshot);
    auto result = std::make_shared<RecompileResult>(materializeResult(*variant, request, capture.snapshot));
    result->cacheHit = true;
    return result;
}

std::shared_ptr<const RecompileResult> PreparedShaderInvocation::MaterializeIfMemoized(const ResourceCapture& capture, bool* contended) const {
    if (capture.source != handle->source) throw std::runtime_error("ShaderRecompiler: resource capture belongs to another prepared shader");
    if (!request.useCache || !ResultMemo()) return nullptr;
    return materializePreparedMemoized(*handle->source, handle->artifact, request, capture.snapshot, true, nullptr, true, contended);
}

PreparedShaderInvocation PreparedShaderInvocation::Rebound(const RecompileRequest& request) const {
    return PreparedShaderInvocation(request, handle);
}

std::uint64_t PreparedShaderInvocation::SnapshotKey(const ResourceCapture& capture) const {
    if (capture.source != handle->source) throw std::runtime_error("ShaderRecompiler: resource capture belongs to another prepared shader");
    const auto substitutes = bufferSubstitutesEnabled() && handle->artifact->substitutes != nullptr ? handle->artifact->substitutes->Slots() : std::vector<BufferSubstitute>{};
    std::uint64_t key = snapshotHash(request, capture.snapshot, false, substitutes);
    for (const std::uint64_t value : {static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(handle.get())), static_cast<std::uint64_t>(handle->artifact->artifact.variantId), static_cast<std::uint64_t>(request.layout.descriptorSet), static_cast<std::uint64_t>(request.layout.pushConstantSizeBytes)}) {
        key ^= value;
        key *= 0x100000001b3ull;
    }
    return key;
}

const CompiledShaderArtifact& GetPreparedArtifact(const SourceHandle& handle) {
    if (handle.artifact == nullptr) throw std::runtime_error("ShaderRecompiler: prepared artifact is missing");
    return handle.artifact->artifact;
}

std::shared_ptr<const RecompileResult> RegistrationResult(const RecompileRequest& request, const SourceHandle& handle) {
    if (handle.artifact == nullptr || !MatchesPreparedShader(request, handle)) throw std::runtime_error("ShaderRecompiler: prepared artifact does not match the static ABI");
    if (!request.target.registrationModules || !handle.artifact->artifact.registrationModule) return nullptr;
    const auto& info = handle.artifact->info.info;
    if (std::ranges::any_of(info.buffers, [](const BufferResource& buffer) { return buffer.descriptorFormatted; }) || std::ranges::any_of(info.samplers, [](const SamplerResource& sampler) { return FoldsTexelOffsets(sampler) || (sampler.uses & SamplerUseGatherLod) != 0u; })) return nullptr;
    ResourceSnapshot snapshot;
    snapshot.buffers.assign(info.buffers.size(), {{}, 4u});
    snapshot.images.assign(info.images.size(), {{}, 8u});
    snapshot.samplers.assign(info.samplers.size(), {{}, 4u});
    snapshot.userData.assign(RuntimeAbi::UserDataCapacity, 0u);
    snapshot.flattenedSrt.assign(1u, 0u);
    return std::make_shared<RecompileResult>(materializeResult(*handle.artifact, request, snapshot, true));
}

std::shared_ptr<const RecompileResult> MaterializeShader(const RecompileRequest& request, const ResourceCapture& capture, const SourceHandle& handle) {
    if (!MatchesPreparedShader(request, handle)) throw std::runtime_error("ShaderRecompiler: prepared artifact does not match the static ABI");
    if (capture.source != handle.source) throw std::runtime_error("ShaderRecompiler: resource capture belongs to another prepared shader");
    if (request.useCache && ResultMemo()) return materializePreparedMemoized(*handle.source, handle.artifact, request, capture.snapshot, true, nullptr);
    const auto variant = learnedVariant(*handle.source, handle.artifact, request, capture.snapshot);
    auto result = std::make_shared<RecompileResult>(materializeResult(*variant, request, capture.snapshot));
    result->cacheHit = true;
    return result;
}

std::shared_ptr<const ResourceCapture> CaptureResources(const RecompileRequest& request, const SrtRuntime& runtime, const SourceHandle& handle) {
    if (handle.source == nullptr) throw std::runtime_error("ShaderRecompiler: source handle is missing");
    if (handle.artifact != nullptr && !MatchesPreparedShader(request, handle)) throw std::runtime_error("ShaderRecompiler: prepared artifact does not match the static ABI");
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    const auto started = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    // The whole vertex family (Vertex, Local, TC, TE, Mesh) validates V# fields the memo key does not cover.
    if (request.shader.stage != ShaderStage::Compute && request.shader.stage != ShaderStage::Fragment) ValidateRequestInputs(request);
    return retryWithoutNanSpeculation(request, [&] {
        throwInjectedNanFailure(request);
        auto capture = std::make_shared<ResourceCapture>();
        capture->source = handle.source;
        capture->plan = acquirePlan(request, handle.source, true, &handle);
        trimResourcePlansOverBudget();
        if (profile) capture->sourceNanoseconds = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count());
        materializeCapture(*capture, runtime);
        return capture;
    });
}

RecompileResult Recompile(const RecompileRequest& request) {
    return recompileReporting(request, [&] { return withNanSpeculationFallback(request, [&] { return RecompileImpl(request); }); });
}

std::shared_ptr<const RecompileResult> Recompile(const RecompileRequest& request, const ResourceCapture& capture, bool* memoHit) {
    if (memoHit != nullptr) *memoHit = false;
    return recompileReporting(request, [&] {
        return withNanSpeculationFallback(
            request, [&] { return RecompileImpl(request, capture, memoHit); },
            [&] {
                auto program = PrepareResourceProgram(request);
                const auto variant = CountedCompile([&] { return compileVariant(request, std::move(program)); });
                return std::make_shared<const RecompileResult>(materializeResult(variant, request, capture.snapshot));
            });
    });
}

void InjectNanSpeculationFailures(std::uint32_t count, bool includingExact) {
    auto& injected = injectedNanFailures();
    injected.includingExact.store(includingExact, std::memory_order_relaxed);
    injected.remaining.store(count, std::memory_order_relaxed);
}

std::uint64_t ResultMemoAuditBytes() {
    std::vector<std::shared_ptr<SourceEntry>> sources;
    {
        auto& registry = resultMemoRegistry();
        std::lock_guard lock(registry.mutex);
        for (const auto& weak : registry.sources) {
            if (auto source = weak.lock()) sources.push_back(std::move(source));
        }
    }
    std::unordered_set<const MemoCharge*> counted;
    std::uint64_t total = 0;
    for (const auto& source : sources) {
        std::lock_guard lock(source->mutex);
        for (const auto* table : {source->memo.get(), source->maskedMemo.get(), source->tableMemo.get()}) {
            if (table == nullptr) continue;
            for (const auto& entry : *table) {
                if (entry.result == nullptr) continue;
                if (counted.insert(entry.charge.get()).second) total += resultBytes(*entry.result);
                if (entry.patch != nullptr) total += patchBytes(*entry.patch);
            }
        }
    }
    return total;
}

void SetResultMemoBudget(std::uint64_t bytes) {
    resultMemoBudgetBytes().store(bytes, std::memory_order_relaxed);
    if (bytes != 0 && resultMemoCounters().heldBytes.load(std::memory_order_relaxed) > bytes) trimResultMemo(bytes);
}

void SetResultMemoTrimHook(std::function<void()> hook) {
    std::lock_guard lock(resultMemoTrimMutex());
    resultMemoTrimHook() = std::move(hook);
}

void NoteUnsignedPacked32ModeRetry() {
    unsignedPacked32ModeRetries.fetch_add(1, std::memory_order_relaxed);
}

std::uint64_t UnsignedPacked32ModeRetries() {
    return unsignedPacked32ModeRetries.load(std::memory_order_relaxed);
}

std::uint64_t ResultMemoBytes() {
    return resultMemoCounters().heldBytes.load(std::memory_order_relaxed);
}

void SetResourcePlanBudget(std::uint64_t bytes) {
    resourcePlanBudgetBytes().store(bytes, std::memory_order_relaxed);
    resourcePlans().trimmedTo.store(0, std::memory_order_relaxed);
    trimResourcePlans(bytes);
}

ResourcePlanInterval TakeResourcePlanInterval() {
    auto& plans = resourcePlans();
    std::lock_guard lock(plans.reportMutex);
    const auto reloads = plans.reloads.load(std::memory_order_relaxed);
    const auto evictions = plans.evictions.load(std::memory_order_relaxed);
    const auto compactReloads = plans.compactReloads.load(std::memory_order_relaxed);
    if (auto hook = std::exchange(plans.reportHook, nullptr)) hook();
    return {reloads - std::exchange(plans.reportedReloads, reloads), evictions - std::exchange(plans.reportedEvictions, evictions), compactReloads - std::exchange(plans.reportedCompactReloads, compactReloads)};
}

void SetResourcePlanReportHook(std::function<void()> hook) {
    auto& plans = resourcePlans();
    std::lock_guard lock(plans.reportMutex);
    plans.reportHook = std::move(hook);
}

ResourcePlanCounters ResourcePlanTotals() {
    auto& plans = resourcePlans();
    return {plans.heldBytes.load(std::memory_order_relaxed), plans.heldPlans.load(std::memory_order_relaxed), plans.evictions.load(std::memory_order_relaxed), plans.reloads.load(std::memory_order_relaxed), compactPlanImageBytes().load(std::memory_order_relaxed), compactPlanImages().load(std::memory_order_relaxed), plans.compactReloads.load(std::memory_order_relaxed)};
}

std::vector<TranslationStageTotal> TranslationStageTotals() {
    auto& counters = translationStageCounters();
    std::vector<TranslationStageTotal> totals;
    totals.reserve(TranslationStageCount);
    for (std::size_t index = 0; index < TranslationStageCount; ++index) totals.push_back({TranslationStageNames[index], counters.calls[index].load(std::memory_order_relaxed), counters.nanoseconds[index].load(std::memory_order_relaxed)});
    return totals;
}

void ReportTranslationStages() {
    reportTranslationStages(true);
}

}
