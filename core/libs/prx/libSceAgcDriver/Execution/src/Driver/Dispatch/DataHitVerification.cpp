#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Shaders/ShaderRegistry.hpp"
#include "Optimization/ResourceProgram.hpp"
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace AgcDriver::DriverDetail {

void Driver::verifyDataHit(const ShaderSnapshot& snapshot, std::size_t codeOffset, ShaderRecompiler::RecompileRequest request, std::span<const ShaderRecompiler::MemoryRegion> memory, std::uint64_t address, const DispatchVariant& variant, std::span<const std::uint32_t> liveWords, const ShaderRecompiler::RecompileResult& patched) {
    const auto fail = [&](const char* what, std::size_t position, std::size_t slot) {
        char text[192];
        std::snprintf(text, sizeof(text), "dispatch cache hit verification: %s disagrees with a fresh capture (program 0x%llx, position %zu, slot %zu)", what, static_cast<unsigned long long>(address), position, slot);
        std::fprintf(stderr, "[dispatch-cache] %s\n", text);
        std::fflush(stderr);
        throw std::runtime_error(text);
    };
    std::vector<ShaderRecompiler::MemoryRegion> stored;
    const std::vector<std::uint32_t> live(liveWords.begin(), liveWords.end());
    AppendVariantRegions(variant, stored, live.empty() ? nullptr : &live);
    auto verifyMemory = std::make_shared<ShaderMemory>(memory, &queryPendingWrite, &observePendingWrite, hookWaitCounter(), &QueryPendingSpan);
    std::shared_ptr<const PreparedShaderState::UserDataLink> linking;
    auto invocation = InvocationFor(snapshot, codeOffset, request, false, &linking);
    const auto capture = CaptureInvocation(*verifyMemory, snapshot, codeOffset, request, invocation, &linking);
    const auto regions = verifyMemory->Regions();
    request.context.memory = regions;
    const auto result = invocation.Materialize(*capture);
    std::size_t position = 0, run = 0;
    for (const auto& region : dispatchRegions(memory, regions, linking.get())) {
        if (run >= stored.size() || stored[run].guestAddress != region.guestAddress || stored[run].bytes.size() != region.bytes.size()) fail("the read set", position, run);
        if (std::memcmp(region.bytes.data(), stored[run].bytes.data(), region.bytes.size()) != 0) fail("the captured bytes", position, run);
        position += region.bytes.size() / sizeof(std::uint32_t);
        ++run;
    }
    if (run != stored.size()) fail("the read set", position, run);
    if (result->variantId != patched.variantId) fail("the variant", 0, 0);
    if (result->bindings.size() != patched.bindings.size() || result->pushConstants != patched.pushConstants) fail("the bindings or push constants", 0, 0);
    for (std::size_t b = 0; b < result->bindings.size(); ++b) {
        const auto& fresh = result->bindings[b];
        const auto& reused = patched.bindings[b];
        if (fresh.kind != reused.kind || fresh.role != reused.role || fresh.binding != reused.binding || fresh.count != reused.count || fresh.guestDescriptor != reused.guestDescriptor) fail("the bindings", b, 0);
    }
    std::lock_guard cacheLock(dispatchCacheMutex);
    ++entryCounters.dataVerified;
    ++entryCounters.verifiedHits;
}

}
