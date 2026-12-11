#include "prx/libSceAgcDriver/Execution/include/Driver/Memory/DrawWriteRanges.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/DepthSurface.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Draw.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ShaderResources.hpp"
#include "prx/libSceAgcDriver/Graphics/include/SpirvStoreProof.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "Recompiler.hpp"
#include "VulkanTestDevice.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#else
#include <unistd.h>
#endif
#include <algorithm>
#include <array>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using AgcDriver::Graphics::Require;
using Words = std::vector<std::uint32_t>;

constexpr std::size_t BlockBytes = 65536;
constexpr std::uint32_t Initial = 0x3f800000u;
constexpr std::uint32_t Stored = 0x22222222u;
constexpr std::uint32_t Lanes = 64;
constexpr std::uint64_t UnmappedBlock = 0x100000000000;
constexpr std::uint32_t PrivateHigh = 0x70000000u;
constexpr std::uint32_t SharedHigh = 0x80000000u;
constexpr std::uint32_t FlatStore = 0xdc700000u;
constexpr std::uint32_t FlatStoreTwo = 0xdc740000u;
constexpr std::uint32_t FlatStoreByte = 0xdc600000u;
constexpr std::uint32_t FlatAtomicAdd = 0xdcc80000u;
constexpr std::uint32_t GlobalStore = 0xdc708000u;
constexpr std::uint32_t SaveExec = 0xbe96047eu;
constexpr std::uint32_t RestoreExec = 0xbefe0416u;
constexpr std::uint32_t KeepFirstLanes = 0x7da80890u;
constexpr std::uint32_t EndProgram = 0xbf810000u;

class GuestBlock {
public:
    GuestBlock() {
#ifdef _WIN32
        block = static_cast<std::uint32_t*>(VirtualAlloc(nullptr, BlockBytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
        block = static_cast<std::uint32_t*>(std::aligned_alloc(BlockBytes, BlockBytes));
#endif
        Require(block != nullptr, "store proof: cannot allocate the guest block");
        Clear();
        GuestAllocations::Mutation().Add(block, BlockBytes, true, true, true);
    }

    ~GuestBlock() {
        GuestAllocations::Mutation().Remove(block);
#ifdef _WIN32
        VirtualFree(block, 0, MEM_RELEASE);
#else
        std::free(block);
#endif
    }

    GuestBlock(const GuestBlock&) = delete;
    GuestBlock& operator=(const GuestBlock&) = delete;

    void Clear() { std::fill(block, block + BlockBytes / 4u, Initial); }
    bool Untouched() const { return std::all_of(block, block + BlockBytes / 4u, [](std::uint32_t word) { return word == Initial; }); }
    std::uint32_t First() const { return block[0]; }
    std::uint64_t Address() const { return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(block)); }

private:
    std::uint32_t* block = nullptr;
};

void AppendMedian(Words& code, std::uint32_t low) {
    code.insert(code.end(), {0xd5590001u, 20u | (255u << 9u) | (257u << 18u), low});
}

void AppendMaximum(Words& code, std::uint32_t low) {
    code.insert(code.end(), {0x280202ffu, low});
}

void AppendMinimum(Words& code, std::uint32_t high) {
    code.insert(code.end(), {0x260202ffu, high});
}

template<typename TAppend>
Words Kernel(std::uint32_t access, const TAppend& append) {
    Words code{0x7e080300u, 0x7e000208u, 0x7e020209u, 0x7e0402ffu, Stored, 0x7e060302u, 0xbe9403ffu, SharedHigh};
    append(code);
    code.insert(code.end(), {access, 0x007d0200u, EndProgram});
    return code;
}

struct Case {
    const char* name;
    Words code;
    bool proven;
    bool stores;
};

std::vector<Case> Cases() {
    const auto clamped = [](std::uint32_t low) { return [low](Words& code) { AppendMedian(code, low); }; };
    std::vector<Case> cases;
    cases.push_back({"a flat store clamped to the apertures", Kernel(FlatStore, clamped(PrivateHigh)), true, false});
    cases.push_back({"two flat dwords clamped to the apertures", Kernel(FlatStoreTwo, clamped(PrivateHigh)), true, false});
    cases.push_back({"a flat byte clamped to the apertures", Kernel(FlatStoreByte, clamped(PrivateHigh)), true, false});
    cases.push_back({"a flat atomic clamped to the apertures", Kernel(FlatAtomicAdd, clamped(PrivateHigh)), true, false});
    cases.push_back({"a flat store clamped and made under one mask", Kernel(FlatStore, [](Words& code) {
        code.insert(code.end(), {SaveExec, KeepFirstLanes});
        AppendMedian(code, PrivateHigh);
    }), true, false});
    cases.push_back({"a flat store of an unclamped address", Kernel(FlatStore, [](Words&) {}), false, true});
    cases.push_back({"two flat dwords at an unclamped address", Kernel(FlatStoreTwo, [](Words&) {}), false, true});
    cases.push_back({"a flat byte at an unclamped address", Kernel(FlatStoreByte, [](Words&) {}), false, true});
    cases.push_back({"a flat atomic at an unclamped address", Kernel(FlatAtomicAdd, [](Words&) {}), false, true});
    cases.push_back({"a global store of an unclamped address", Kernel(GlobalStore, [](Words&) {}), false, true});
    cases.push_back({"a flat store clamped above zero", Kernel(FlatStore, clamped(1u)), false, true});
    cases.push_back({"a flat store bounded from above", Kernel(FlatStore, [](Words& code) { AppendMinimum(code, PrivateHigh); }), false, true});
    cases.push_back({"a flat store clamped only for some of its lanes", Kernel(FlatStore, [](Words& code) {
        code.insert(code.end(), {SaveExec, KeepFirstLanes});
        AppendMedian(code, PrivateHigh);
        code.push_back(RestoreExec);
    }), false, true});
    return cases;
}

std::vector<Case> FaultingCases() {
    const auto clamped = [](std::uint32_t low) { return [low](Words& code) { AppendMedian(code, low); }; };
    std::vector<Case> cases;
    cases.push_back({"a global store clamped to the apertures", Kernel(GlobalStore, clamped(PrivateHigh)), true, false});
    cases.push_back({"a flat store kept above every guest address", Kernel(FlatStore, clamped(0x20000u)), true, false});
    cases.push_back({"a flat store raised above every guest address, whose last bytes can wrap to zero", Kernel(FlatStore, [](Words& code) { AppendMaximum(code, 0x20000u); }), false, false});
    cases.push_back({"a flat store kept above addresses the table can hold", Kernel(FlatStore, clamped(0x1ffffu)), false, false});
    return cases;
}

ShaderRecompiler::RecompileResult Compile(const Words& code, std::uint64_t base, const ShaderRecompiler::SpirvTarget& target) {
    std::vector<std::uint32_t> userData(10, 0u);
    userData[8] = static_cast<std::uint32_t>(base);
    userData[9] = static_cast<std::uint32_t>(base >> 32u);
    const std::span<const std::uint32_t> words(code);
    const std::array<ShaderRecompiler::MemoryRegion, 1> memory{{{reinterpret_cast<std::uintptr_t>(words.data()), std::as_bytes(words)}}};
    ShaderRecompiler::ShaderComputeStageInfo compute{{Lanes, 1u, 1u}, 256u, {false, false, false}, false, 1u};
    compute.scratchDwords = 4u;
    ShaderRecompiler::RecompileRequest request{
        {ShaderRecompiler::ShaderStage::Compute, reinterpret_cast<std::uintptr_t>(words.data()), words, 0, {}},
        {64u, 0, userData, compute, std::nullopt, std::nullopt, memory},
        target,
        {0, 0, 0, 128}
    };
    request.useCache = false;
    return ShaderRecompiler::Recompile(request);
}

std::string Hex(std::uint64_t value) {
    char text[24];
    std::snprintf(text, sizeof(text), "0x%llx", static_cast<unsigned long long>(value));
    return text;
}

class StderrCapture {
public:
    StderrCapture() {
        std::fflush(stderr);
        file = std::tmpfile();
        Require(file != nullptr, "store proof: cannot open a temporary file for stderr");
#ifdef _WIN32
        saved = _dup(_fileno(stderr));
        _dup2(_fileno(file), _fileno(stderr));
#else
        saved = dup(fileno(stderr));
        dup2(fileno(file), fileno(stderr));
#endif
    }

    ~StderrCapture() { Finish(); }
    StderrCapture(const StderrCapture&) = delete;
    StderrCapture& operator=(const StderrCapture&) = delete;

    std::string Finish() {
        if (file == nullptr) return {};
        std::fflush(stderr);
#ifdef _WIN32
        _dup2(saved, _fileno(stderr));
        _close(saved);
#else
        dup2(saved, fileno(stderr));
        close(saved);
#endif
        std::rewind(file);
        std::string text;
        char buffer[4096];
        for (std::size_t read = 0; (read = std::fread(buffer, 1, sizeof(buffer), file)) != 0;) text.append(buffer, read);
        std::fclose(file);
        file = nullptr;
        std::fwrite(text.data(), 1, text.size(), stderr);
        std::fflush(stderr);
        return text;
    }

private:
    std::FILE* file = nullptr;
    int saved = -1;
};

StderrCapture* wrongProofLog = nullptr;
std::array<std::string, 4> wrongProofTexts;

[[noreturn]] void EndProcess(int code) {
#ifdef _WIN32
    TerminateProcess(GetCurrentProcess(), static_cast<UINT>(code));
#endif
    std::_Exit(code);
}

void CheckWrongProofReport(int) {
    const auto text = wrongProofLog->Finish();
    const bool complete = std::ranges::all_of(wrongProofTexts, [&](const std::string& expected) { return text.find(expected) != std::string::npos; });
    std::puts(complete ? "store proof: the first use of the wrong proof was reported and stopped" : "store proof: the report of the wrong proof is incomplete");
    std::fflush(stdout);
    EndProcess(complete ? 0 : 1);
}

bool ReachPending(std::uint64_t address) {
    std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
    const auto* recorder = AgcDriver::Graphics::Recorder::Active();
    Require(recorder != nullptr, "store proof: no active recorder");
    return recorder->PendingReachOverlaps(address, BlockBytes);
}

void CheckClassification(const Case& test, const ShaderRecompiler::RecompileResult& result) {
    const std::string name(test.name);
    const bool enabled = AgcDriver::Graphics::StoreProofEnabled();
    Require(AgcDriver::Graphics::SpirvStoresThroughAddresses(result.spirv.Words()), "store proof: " + name + " has no store through an address");
    Require(AgcDriver::Graphics::SpirvStoresOutsideGuestMemory(result.spirv.Words()) == test.proven, "store proof: " + name + (test.proven ? " was not proven to miss guest memory" : " was proven to miss guest memory"));
    Require(AgcDriver::Graphics::ShaderStoresThroughAddresses(result.spirv) == !(enabled && test.proven), "store proof: " + name + " is classified wrongly");
    bool bounded = false;
    static_cast<void>(AgcDriver::DriverDetail::DispatchWriteRanges(result, bounded));
    Require(bounded == (enabled && test.proven), "store proof: " + name + " declares the wrong write ranges");
}

void Run(AgcDriver::VulkanDevice& device, GuestBlock& guest, const Case& test) {
    const std::string name(test.name);
    guest.Clear();
    const auto result = Compile(test.code, guest.Address(), device.Target());
    CheckClassification(test, result);
    device.Dispatch(result, 1u, 1u, 1u, {}, reinterpret_cast<std::uintptr_t>(test.code.data()));
    Require(ReachPending(guest.Address()) == AgcDriver::Graphics::ShaderStoresThroughAddresses(result.spirv), "store proof: " + name + " notes the wrong reach");
    device.WaitIdle();
    if (test.stores) Require(guest.First() != Initial, "store proof: " + name + " did not reach guest memory");
    else Require(guest.Untouched(), "store proof: " + name + " changed guest memory");
}

void RunFaulting(const Case& test) {
    const std::string name(test.name);
    const auto device = OpenVulkanTestDevice();
    Require(static_cast<bool>(device), "store proof: cannot open a device for " + name);
    GuestBlock guest;
    const auto result = Compile(test.code, guest.Address(), device->Target());
    CheckClassification(test, result);
    std::string fault;
    {
        StderrCapture log;
        try {
            device->Dispatch(result, 1u, 1u, 1u, {}, reinterpret_cast<std::uintptr_t>(test.code.data()));
            device->WaitIdle();
        } catch (const std::exception& error) {
            fault = error.what();
        }
        fault += log.Finish();
    }
    Require(fault.find("BDA access failed") != std::string::npos, "store proof: " + name + " did not report its unmapped address but \"" + fault + "\"");
    Require(guest.Untouched(), "store proof: " + name + " changed guest memory");
}

int RunWrongProof(std::uint32_t access, bool mapped) {
    Require(AgcDriver::Graphics::StoreProofEnabled(), "store proof: a wrong proof needs APS5_PROVE_STORES");
    const auto device = OpenVulkanTestDevice();
    if (!device) return VulkanTestSkipped;
    GuestBlock guest;
    const auto address = mapped ? guest.Address() : UnmappedBlock;
    const auto code = Kernel(access, [](Words&) {});
    const auto program = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(code.data()));
    const auto result = Compile(code, address, device->Target());
    Require(!AgcDriver::Graphics::SpirvStoresOutsideGuestMemory(result.spirv.Words()), "store proof: the store to a guest page was proven to miss it");
    AgcDriver::Graphics::SetStoresProvenForTest(true);
    Require(!AgcDriver::Graphics::ShaderStoresThroughAddresses(result.spirv), "store proof: the wrong proof is not in use");
    const auto block = Hex(address);
    wrongProofTexts = {"[store-proof] program " + Hex(program) + " variant " + Hex(result.variantId) + " ", " stored to " + (mapped ? block : block.substr(0, block.size() - 2u)), mapped ? "changed guest memory" : "was refused by the address table", "APS5_PROVE_STORES"};
    StderrCapture log;
    wrongProofLog = &log;
    std::signal(SIGABRT, CheckWrongProofReport);
    device->Dispatch(result, 1u, 1u, 1u, {}, program);
    device->WaitIdle();
    log.Finish();
    std::cerr << "store proof: the first use of the wrong proof was not reported\n";
    std::_Exit(1);
}

struct FencedStoreReport {
    StderrCapture* log = nullptr;
    std::string address;
    const std::uint32_t* htile = nullptr;
    std::vector<std::uint32_t> before;
};

FencedStoreReport fencedStoreReport;

void CheckFencedStoreReport(int) {
    auto& report = fencedStoreReport;
    const auto text = report.log->Finish();
    const bool reported = text.find("store into fenced HTILE " + report.address) != std::string::npos && text.find("(APS5_HTILE_STORE_FENCE)") != std::string::npos;
    const bool kept = std::equal(report.before.begin(), report.before.end(), report.htile);
    std::puts(!reported ? "store proof: the store into a fenced HTILE was not reported" : !kept ? "store proof: the store into a fenced HTILE changed it" : "store proof: the store into a fenced HTILE was refused, reported and stopped");
    std::fflush(stdout);
    EndProcess(reported && kept ? 0 : 1);
}

int RunHtileFence() {
    using AgcDriver::Graphics::Recorder;
    Require(AgcDriver::Graphics::HtileStoreFenceEnabled(), "store proof: the HTILE fence case needs APS5_HTILE_STORE_FENCE");
    const auto device = OpenVulkanTestDevice();
    if (!device) return VulkanTestSkipped;
    GuestBlock depth;
    GuestBlock htile;
    GuestBlock stored;
    const AgcDriver::Graphics::DepthTarget target{depth.Address(), 0, {64, 32}, VK_FORMAT_D32_SFLOAT, 1.0f, 0, htile.Address(), false};
    const auto htileBytes = static_cast<std::size_t>(AgcDriver::Graphics::HtileMetadataBytes(target.extent));
    Require(htileBytes != 0u && htileBytes < BlockBytes, "store proof: the HTILE fixture does not leave part of its block outside the HTILE");
    {
        std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
        Require(AgcDriver::Graphics::DepthSurfaceView(device->graphicsContext(), target) != VK_NULL_HANDLE, "store proof: the depth surface over the fenced HTILE did not bind");
    }
    device->WaitIdle();
    const auto code = Kernel(GlobalStore, [](Words&) {});
    const auto program = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(code.data()));
    const auto elsewhere = Compile(code, stored.Address(), device->Target());
    Require(AgcDriver::Graphics::ShaderStoresThroughAddresses(elsewhere.spirv), "store proof: the unclamped global store is not an address-based store");
    device->Dispatch(elsewhere, 1u, 1u, 1u, {}, program);
    {
        std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
        const auto* recorder = Recorder::Active();
        Require(recorder != nullptr, "store proof: no active recorder");
        Require(recorder->PendingReachOverlaps(stored.Address(), BlockBytes), "store proof: the address-based store noted no reach over its own block");
        Require(!recorder->PendingReachOverlaps(htile.Address(), htileBytes), "store proof: the reach note of an address-based store covers the fenced HTILE of a live depth surface");
        Require(recorder->PendingReachOverlaps(htile.Address() + htileBytes, BlockBytes - htileBytes), "store proof: the reach note left out more of the HTILE's block than the HTILE");
    }
    device->WaitIdle();
    Require(stored.First() != Initial, "store proof: the address-based store next to the fenced HTILE did not reach guest memory");
    const auto* words = reinterpret_cast<const std::uint32_t*>(static_cast<std::uintptr_t>(htile.Address()));
    fencedStoreReport.address = Hex(htile.Address());
    fencedStoreReport.htile = words;
    fencedStoreReport.before.assign(words, words + htileBytes / 4u);
    const auto into = Compile(code, htile.Address(), device->Target());
    StderrCapture log;
    fencedStoreReport.log = &log;
    std::signal(SIGABRT, CheckFencedStoreReport);
    device->Dispatch(into, 1u, 1u, 1u, {}, program);
    device->WaitIdle();
    log.Finish();
    std::cerr << "store proof: the store into a fenced HTILE did not stop the run\n";
    std::_Exit(1);
}

int RunHtileFenceLean() {
    using AgcDriver::Graphics::Recorder;
    Require(AgcDriver::Graphics::HtileStoreFenceEnabled(), "store proof: the lean HTILE fence case needs APS5_HTILE_STORE_FENCE");
    const auto device = OpenVulkanTestDevice();
    if (!device) return VulkanTestSkipped;
    GuestBlock depth;
    GuestBlock htile;
    const AgcDriver::Graphics::DepthTarget target{depth.Address(), 0, {64, 32}, VK_FORMAT_D32_SFLOAT, 1.0f, 0, htile.Address(), false};
    const auto htileBytes = static_cast<std::size_t>(AgcDriver::Graphics::HtileMetadataBytes(target.extent));
    Require(htileBytes != 0u && htileBytes < BlockBytes, "store proof: the HTILE fixture does not leave part of its block outside the HTILE");
    {
        std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
        Require(AgcDriver::Graphics::DepthSurfaceView(device->graphicsContext(), target) != VK_NULL_HANDLE, "store proof: the depth surface over the HTILE did not bind");
    }
    device->WaitIdle();
    const auto code = Kernel(GlobalStore, [](Words&) {});
    const auto program = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(code.data()));
    auto lean = device->Target();
    lean.leanOverhead = ShaderRecompiler::BdaAbi::LeanFaultRecords;
    const auto into = Compile(code, htile.Address(), lean);
    Require((into.leanOverhead & ShaderRecompiler::BdaAbi::LeanFaultRecords) != 0u, "store proof: the lean variant does not drop fault records");
    Require(AgcDriver::Graphics::ShaderStoresThroughAddresses(into.spirv), "store proof: the lean global store is not an address-based store");
    device->Dispatch(into, 1u, 1u, 1u, {}, program);
    {
        std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
        const auto* recorder = Recorder::Active();
        Require(recorder != nullptr, "store proof: no active recorder");
        Require(recorder->PendingReachOverlaps(htile.Address(), htileBytes), "store proof: a use whose variant drops fault records was fenced off the live HTILE");
    }
    device->WaitIdle();
    Require(htile.First() != Initial, "store proof: the store of a use whose variant drops fault records was lost instead of reaching the unfenced HTILE");
    std::puts("store proof: a use whose variant drops fault records is not fenced");
    return 0;
}

}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "htile-fence") return RunHtileFence();
        if (argc == 2 && std::string_view(argv[1]) == "htile-fence-lean") return RunHtileFenceLean();
        if (argc == 3) {
            const std::string_view access(argv[1]);
            Require(access == "dword" || access == "byte" || access == "atomic", "store proof: unknown access");
            return RunWrongProof(access == "dword" ? FlatStore : access == "byte" ? FlatStoreByte : FlatAtomicAdd, std::string_view(argv[2]) == "mapped");
        }
        {
            const auto device = OpenVulkanTestDevice();
            if (!device) return VulkanTestSkipped;
            GuestBlock guest;
            for (const auto& test : Cases()) Run(*device, guest, test);
        }
        for (const auto& test : FaultingCases()) RunFaulting(test);
        std::printf("store proof tests passed with the proof %s\n", AgcDriver::Graphics::StoreProofEnabled() ? "in use" : "unused");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
