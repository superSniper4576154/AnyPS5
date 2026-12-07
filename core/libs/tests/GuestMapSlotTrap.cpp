#include "prx/libkernel/include/Api.hpp"
#include "prx/libc/include/general/VabiMacros.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "prx/libc/include/GuestArena.hpp"
#include "prx/libc/include/GuestWriteWatch.hpp"
#include "prx/libkernel/DirectMemory/DirectMemory.hpp"
#include "SceTypes.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <windows.h>

namespace {

constexpr std::size_t Block = 65536;
constexpr std::size_t Length = PS5_PAGE_SIZE * 4;

std::atomic<unsigned> resolves{0};
std::atomic<unsigned> heldResolves{0};
std::atomic<std::uintptr_t> rearmPage{0};
std::atomic<unsigned> rearms{0};

void Require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void Resolve(std::uintptr_t begin, std::uintptr_t) {
    resolves.fetch_add(1, std::memory_order_acq_rel);
    auto finished = std::make_shared<std::atomic<bool>>(false);
    std::thread([begin, finished] {
        static_cast<void>(GuestAllocations::GuestAllocationsLookup_nid_postfix(begin, false));
        finished->store(true, std::memory_order_release);
    }).detach();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!finished->load(std::memory_order_acquire)) {
        if (std::chrono::steady_clock::now() >= deadline) {
            heldResolves.fetch_add(1, std::memory_order_acq_rel);
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

void RearmInsideMutation(std::uintptr_t address, std::size_t bytes) {
    auto page = rearmPage.load(std::memory_order_acquire);
    if (page == 0 || (address < page + PS5_PAGE_SIZE && page < address + bytes)) return;
    if (!rearmPage.compare_exchange_strong(page, 0, std::memory_order_acq_rel)) return;
    if (GuestWriteWatch::GuestWriteWatchTrapReads_nid_postfix(page, PS5_PAGE_SIZE)) rearms.fetch_add(1, std::memory_order_acq_rel);
}

struct SlotPage {
    SlotPage() {
        base = static_cast<std::uint8_t*>(GuestArena::GuestArenaAllocate_nid_postfix(Block, Block));
        Require(base != nullptr, "cannot reserve guest memory for the slot");
        GuestArena::GuestArenaCommit_nid_postfix(base, Block, PAGE_READWRITE, Block);
    }

    ~SlotPage() {
        GuestArena::GuestArenaReset_nid_postfix(base, Block);
        GuestArena::GuestArenaRelease_nid_postfix(base, Block);
    }

    void** Arm() {
        auto** slot = reinterpret_cast<void**>(base + 64);
        *slot = nullptr;
        Require(GuestWriteWatch::GuestWriteWatchTrapReads_nid_postfix(reinterpret_cast<std::uintptr_t>(base), PS5_PAGE_SIZE), "cannot trap reads of the slot page");
        rearmPage.store(reinterpret_cast<std::uintptr_t>(base), std::memory_order_release);
        return slot;
    }

    std::uint8_t* base = nullptr;
};

using MapSystemFlexible = int32_t (APS5_VABI*)(void**, std::size_t, int, int, const char*);

MapSystemFlexible ResolveSystemFlexible() {
    const HMODULE module = GetModuleHandleA("libkernel.prx");
    Require(module != nullptr, "libkernel.prx is not loaded");
    auto* symbol = reinterpret_cast<void*>(GetProcAddress(module, "sceKernelMapNamedSystemFlexibleMemory"));
    Require(symbol != nullptr, "sceKernelMapNamedSystemFlexibleMemory is not exported");
    return reinterpret_cast<MapSystemFlexible>(symbol);
}

void CheckNamedDirect() {
    SlotPage page;
    int64_t physical = 0;
    Require(sceKernelAllocateDirectMemory(0, 0x7fffffffffll, Length, 0, 0, &physical) == 0, "cannot allocate direct memory");
    void** slot = page.Arm();
    Require(sceKernelMapNamedDirectMemory(slot, Length, 3, 0, physical, 0, "trapped slot") == 0, "the named direct mapping failed");
    void* mapped = *slot;
    Require(mapped != nullptr, "the named direct mapping did not store its address");
    Require(sceKernelMunmap(reinterpret_cast<uint64_t>(mapped), Length) == 0, "cannot unmap the named direct mapping");
    Require(sceKernelReleaseDirectMemory(physical, Length) == 0, "cannot release direct memory");
}

void CheckNamedSystemFlexible() {
    const auto map = ResolveSystemFlexible();
    SlotPage page;
    void** slot = page.Arm();
    Require(map(slot, Length, 3, 0, "trapped slot") == 0, "the named system flexible mapping failed");
    void* mapped = *slot;
    Require(mapped != nullptr, "the named system flexible mapping did not store its address");
    Require(sceKernelMunmap(reinterpret_cast<uint64_t>(mapped), Length) == 0, "cannot unmap the named system flexible mapping");
}

void CheckFixedRemap() {
    const auto map = ResolveSystemFlexible();
    void* mapped = nullptr;
    Require(map(&mapped, Length, 3, 0, "remapped") == 0 && mapped != nullptr, "the first system flexible mapping failed");
    const auto trapped = reinterpret_cast<std::uintptr_t>(mapped) + PS5_PAGE_SIZE;
    Require(GuestWriteWatch::GuestWriteWatchTrapReads_nid_postfix(trapped, 64), "cannot trap reads inside the mapping");
    constexpr int GuestMapFixed = 0x10;
    void* again = mapped;
    Require(map(&again, Length, 3, GuestMapFixed, "remapped") == 0 && again == mapped, "the fixed remap failed");
    Require(resolves.load() == 1, "the fixed remap did not resolve the trap over the replaced range exactly once");
    Require(sceKernelMunmap(reinterpret_cast<uint64_t>(mapped), Length) == 0, "cannot unmap the remapped range");
}

}

int main(int argc, char** argv) {
    try {
        Require(argc == 2, "expected direct, system or remap");
        if (!GuestWriteWatch::GuestWriteWatchSetReadTrapResolver_nid_postfix(&Resolve)) return 77;
        GuestArena::GuestArenaSetAccessObserver_nid_postfix(&RearmInsideMutation);
        const std::string mode = argv[1];
        if (mode == "direct") CheckNamedDirect();
        else if (mode == "system") CheckNamedSystemFlexible();
        else if (mode == "remap") CheckFixedRemap();
        else throw std::runtime_error("unknown mode");
        GuestArena::GuestArenaSetAccessObserver_nid_postfix(nullptr);
        Require(mode == "remap" || rearms.load() == 1, "no arena access inside the mapping re-armed the slot trap");
        Require(heldResolves.load() == 0, "a read trap was resolved while the guest memory map lock was held");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
