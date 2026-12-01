#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Shaders/ShaderRegistry.hpp"
#include "Optimization/ResourceProgram.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace AgcDriver::DriverDetail {

namespace {

struct StoredWord {
    std::uint64_t address = 0;
    std::uint32_t value = 0;
    std::size_t run = 0;
};

std::string DescribeUserWords(const DispatchVariant& variant, std::span<const std::uint32_t> userData) {
    std::string text;
    for (std::size_t index = 0; index < userData.size() && index < variant.userWords.size(); ++index) {
        if (userData[index] == variant.userWords[index]) continue;
        const auto bit = index < 64u ? std::uint64_t{1} << index : 0u;
        const char* kind = bit == 0 || (variant.userWordsFixed & bit) != 0 ? ((variant.userWordsRebasable & bit) != 0 ? "rebased" : "fixed") : (variant.userWordsData & bit) != 0 ? "patched" : "unread";
        char item[64];
        std::snprintf(item, sizeof(item), " user[%zu] %08x->%08x %s", index, variant.userWords[index], userData[index], kind);
        text += item;
    }
    return text.empty() ? std::string(" no user word differs") : text;
}

}

void Driver::verifyDataHit(const ShaderSnapshot& snapshot, std::size_t codeOffset, ShaderRecompiler::RecompileRequest request, std::span<const ShaderRecompiler::MemoryRegion> memory, std::uint64_t address, const DispatchVariant& variant, std::span<const std::uint32_t> liveWords, const ShaderRecompiler::RecompileResult& patched) {
    const auto userWords = request.context.userData;
    const auto fail = [&](const char* what, std::uint64_t at, std::size_t detail) {
        char text[224];
        std::snprintf(text, sizeof(text), "dispatch cache hit verification: %s disagrees with a fresh capture (program 0x%llx, address 0x%llx, detail %zu, %zu stored runs, %zu of them rebasable, rebased copy %d);", what, static_cast<unsigned long long>(address), static_cast<unsigned long long>(at), detail, variant.runs.size(), static_cast<std::size_t>(std::count_if(variant.runOrigins.begin(), variant.runOrigins.end(), [](std::int8_t origin) { return origin >= 0; })), variant.rebased ? 1 : 0);
        const auto message = std::string(text) + DescribeUserWords(variant, userWords);
        std::fprintf(stderr, "[dispatch-cache] %s\n", message.c_str());
        std::fflush(stderr);
        throw std::runtime_error(message);
    };
    std::vector<ShaderRecompiler::MemoryRegion> stored;
    const std::vector<std::uint32_t> live(liveWords.begin(), liveWords.end());
    AppendVariantRegions(variant, stored, live.empty() ? nullptr : &live);
    std::vector<StoredWord> storedWords;
    for (std::size_t run = 0; run < stored.size(); ++run) {
        const auto count = stored[run].bytes.size() / sizeof(std::uint32_t);
        for (std::size_t word = 0; word < count; ++word) {
            std::uint32_t value = 0;
            std::memcpy(&value, stored[run].bytes.data() + word * sizeof(std::uint32_t), sizeof(value));
            storedWords.push_back({stored[run].guestAddress + word * sizeof(std::uint32_t), value, run});
        }
    }
    std::sort(storedWords.begin(), storedWords.end(), [](const StoredWord& left, const StoredWord& right) { return left.address < right.address; });
    for (std::size_t index = 1; index < storedWords.size(); ++index) {
        if (storedWords[index].address == storedWords[index - 1].address && storedWords[index].value != storedWords[index - 1].value) fail("two stored runs over one dword", storedWords[index].address, storedWords[index].run);
    }
    auto verifyMemory = std::make_shared<ShaderMemory>(memory, &queryPendingWrite, &observePendingWrite, hookWaitCounter(), &QueryPendingSpan);
    std::shared_ptr<const PreparedShaderState::UserDataLink> linking;
    auto invocation = InvocationFor(snapshot, codeOffset, request, false, &linking);
    const auto capture = CaptureInvocation(*verifyMemory, snapshot, codeOffset, request, invocation, &linking);
    const auto regions = verifyMemory->Regions();
    request.context.memory = regions;
    const auto result = invocation.Materialize(*capture);
    std::size_t run = 0;
    for (const auto& region : dispatchRegions(memory, regions, linking.get())) {
        const auto count = region.bytes.size() / sizeof(std::uint32_t);
        for (std::size_t word = 0; word < count; ++word) {
            const auto at = region.guestAddress + word * sizeof(std::uint32_t);
            std::uint32_t value = 0;
            std::memcpy(&value, region.bytes.data() + word * sizeof(std::uint32_t), sizeof(value));
            const auto found = std::lower_bound(storedWords.begin(), storedWords.end(), at, [](const StoredWord& entry, std::uint64_t key) { return entry.address < key; });
            if (found == storedWords.end() || found->address != at) fail("a dword the fresh capture read and the hit never validated", at, run);
            if (found->value != value) fail("the captured bytes", at, found->run);
        }
        ++run;
    }
    if (result->variantId != patched.variantId) fail("the variant", 0, 0);
    if (result->bindings.size() != patched.bindings.size() || result->pushConstants != patched.pushConstants) fail("the bindings or push constants", 0, result->bindings.size());
    for (std::size_t b = 0; b < result->bindings.size(); ++b) {
        const auto& fresh = result->bindings[b];
        const auto& reused = patched.bindings[b];
        if (fresh.kind != reused.kind || fresh.role != reused.role || fresh.binding != reused.binding || fresh.count != reused.count || fresh.guestDescriptor != reused.guestDescriptor) fail("the bindings", 0, b);
    }
    std::lock_guard cacheLock(dispatchCacheMutex);
    ++entryCounters.dataVerified;
    ++entryCounters.verifiedHits;
}

}
