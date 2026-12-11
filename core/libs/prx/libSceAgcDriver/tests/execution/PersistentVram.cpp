#include "prx/libkernel/include/Api.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestBufferMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Texture.hpp"
#include "prx/libSceAgcDriver/Submit/include/Acb.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "prx/libc/include/Shutdown.hpp"
#include "../WatchedBlock.hpp"
#include "VulkanTestDevice.hpp"
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr std::uint32_t Lanes = 64;
constexpr std::uint32_t ComputeQueue = 0x20;
constexpr std::size_t RegionBytes = 4u * 65536u;
constexpr std::size_t FarDword = 3u * 65536u / 4u + 5u;

alignas(256) constexpr std::array<std::uint32_t, 8> IncrementCode{0x34020082u, 0xe0301000u, 0x80000201u, 0xbf8c3f70u, 0x4a040481u, 0xe0701000u, 0x80000201u, 0xbf810000u};
alignas(256) constexpr std::array<std::uint32_t, 5> StoreCode{0x34020082u, 0x4a040087u, 0xe0701000u, 0x80000201u, 0xbf810000u};
alignas(256) constexpr std::array<std::uint32_t, 8> CopyCode{0x34020082u, 0xe0301000u, 0x80000201u, 0xbf8c3f70u, 0x4a060481u, 0xe0701000u, 0x80010301u, 0xbf810000u};
alignas(256) constexpr std::array<std::uint32_t, 11> TableCode{0xf4080200u, 0xfa000000u, 0xbf8cc07fu, 0x34020082u, 0xe0301000u, 0x80020201u, 0xbf8c3f70u, 0x4a060481u, 0xe0701000u, 0x80010301u, 0xbf810000u};

using Counts = AgcDriver::Graphics::ResidentShadowCounts;

void check(bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error("persistent vram: " + what);
}

void setVariable(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

Counts Now() {
    return AgcDriver::Graphics::ResidentShadowCountsForTests();
}

bool Lazy() {
    const char* value = std::getenv("APS5_PERSISTENT_VRAM_LAZY");
    return value != nullptr && value[0] != '\0' && value[0] != '0';
}

AgcDriver::Graphics::GuestBufferMemory::LazyCopyBackCounts LazyNow() {
    return AgcDriver::Graphics::GuestBufferMemory::LazyCopyBackTotals();
}

void Register(const std::uint32_t* code, std::size_t bytes) {
    Shader shader{};
    shader.file_header = 0x34333231;
    shader.version = 0x18;
    shader.header_size = sizeof(Shader);
    shader.shader_size = static_cast<std::uint32_t>(bytes);
    shader.code = code;
    AgcDriverRegisterShader_nid_postfix(&shader);
}

std::array<std::uint32_t, 4> Descriptor(const void* pointer, std::uint32_t bytes) {
    const auto address = reinterpret_cast<std::uintptr_t>(pointer);
    return {static_cast<std::uint32_t>(address), static_cast<std::uint32_t>((address >> 32u) & 0xffffu), bytes, 0x31016facu};
}

void Run(const std::uint32_t* code, std::span<const std::uint32_t> userData) {
    const auto codeAddress = reinterpret_cast<std::uintptr_t>(code);
    std::vector<std::uint32_t> words{
        0xc0027600u, 0x20cu, static_cast<std::uint32_t>(codeAddress >> 8u), static_cast<std::uint32_t>(codeAddress >> 40u),
        0xc0037600u, 0x207u, Lanes, 1u, 1u,
        0xc0017600u, 0x213u, static_cast<std::uint32_t>(userData.size()) << 1u,
    };
    words.push_back(0xc0007600u | (static_cast<std::uint32_t>(userData.size()) << 16u));
    words.push_back(0x240u);
    words.insert(words.end(), userData.begin(), userData.end());
    words.insert(words.end(), {0xc0031500u, 1u, 1u, 1u, 0x8041u});
    Packet packet{words.data(), static_cast<std::uint32_t>(words.size()), 0, {}};
    check(sceAgcDriverSubmitAcb(ComputeQueue, &packet) == 0, "submission failed");
    AgcDriverWaitIdle_nid_postfix();
}

void Increment(std::uint32_t* data, std::uint32_t bytes = RegionBytes) {
    const auto view = Descriptor(data, bytes);
    Run(IncrementCode.data(), view);
}

void Store(std::uint32_t* data, std::uint32_t bytes) {
    const auto view = Descriptor(data, bytes);
    Run(StoreCode.data(), view);
}

void Copy(const std::uint32_t* source, std::uint32_t* destination, std::uint32_t sourceBytes = RegionBytes) {
    const auto input = Descriptor(source, sourceBytes);
    const auto output = Descriptor(destination, RegionBytes);
    const std::array<std::uint32_t, 8> data{input[0], input[1], input[2], input[3], output[0], output[1], output[2], output[3]};
    Run(CopyCode.data(), data);
}

void TableCopy(const std::uint32_t* table, std::uint32_t* destination) {
    const auto address = reinterpret_cast<std::uintptr_t>(table);
    const auto output = Descriptor(destination, RegionBytes);
    const std::array<std::uint32_t, 8> data{static_cast<std::uint32_t>(address), static_cast<std::uint32_t>(address >> 32u), 0u, 0u, output[0], output[1], output[2], output[3]};
    Run(TableCode.data(), data);
}

std::uint32_t Read(std::uint32_t* data, std::size_t dword) {
    AgcDriver::GuestMemory::FlushGpuWrites(reinterpret_cast<std::uintptr_t>(data + dword), 4);
    return std::atomic_ref<std::uint32_t>(data[dword]).load(std::memory_order_acquire);
}

void Write(std::uint32_t* data, std::size_t dword, std::uint32_t value) {
    std::atomic_ref<std::uint32_t>(data[dword]).store(value, std::memory_order_release);
}

void Fill(std::uint32_t* data, std::uint32_t base) {
    for (std::uint32_t lane = 0; lane < Lanes; ++lane) Write(data, lane, base + lane);
}

void Expect(std::uint32_t* data, std::uint32_t base, const std::string& what) {
    for (std::uint32_t lane = 0; lane < Lanes; ++lane) {
        const auto value = Read(data, lane);
        check(value == base + lane, what + ": lane " + std::to_string(lane) + " is " + std::to_string(value) + ", expected " + std::to_string(base + lane));
    }
}

std::uint64_t ResidentUses(const Counts& counts) {
    return counts.fromResident + counts.keptResident;
}

std::uint32_t* NewBlock() {
    auto* block = AllocateWatched(RegionBytes, 65536);
    check(block != nullptr, "cannot allocate a watched block");
    std::memset(block, 0, RegionBytes);
    GuestAllocations::Mutation().Add(block, RegionBytes, true, true, true);
    return static_cast<std::uint32_t*>(block);
}

void FreeBlock(std::uint32_t* block) {
    AgcDriver::Graphics::StorageTexture::FlushPending(reinterpret_cast<std::uint64_t>(block), RegionBytes, nullptr, "test release");
    GuestAllocations::Mutation().Remove(block);
    ReleaseWatched(block, RegionBytes);
}

void ReadOnlyTest(std::uint32_t* input, std::uint32_t* output) {
    Fill(input, 10);
    Write(input, FarDword, 0x55u);
    const auto start = Now();
    Copy(input, output);
    Expect(output, 11, "read-only: first use");
    const auto first = Now();
    check(first.vramMade >= start.vramMade + 2, "read-only: the read-only and written ranges got " + std::to_string(first.vramMade - start.vramMade) + " persistent VRAM buffers (refused " + std::to_string(first.vramRefused - start.vramRefused) + ")");
    Copy(input, output);
    Expect(output, 11, "read-only: second use");
    const auto second = Now();
    check(ResidentUses(second) >= ResidentUses(first) + 2, "read-only: the second use took " + std::to_string(ResidentUses(second) - ResidentUses(first)) + " of its two persistent shadows (absent " + std::to_string(second.absentMisses - first.absentMisses) + ", tracker " + std::to_string(second.trackerMisses - first.trackerMisses) + ", captures " + std::to_string(second.captures - first.captures) + ", refusals " + std::to_string(second.captureRefusals - first.captureRefusals) + ")");
    check(second.refreshedBytes == first.refreshedBytes, "read-only: an unchanged second use refreshed " + std::to_string(second.refreshedBytes - first.refreshedBytes) + " bytes");
    check(second.fromImport == first.fromImport, "read-only: an unchanged second use copied a range from its import again");
    std::puts("persistent vram: a read-only range stayed in VRAM across uses without copies");

    Write(input, 3, 1000u);
    Copy(input, output);
    const auto refreshed = Now();
    check(Read(output, 3) == 1001u && Read(output, 4) == 15u, "read-only: a CPU store between uses did not reach the next use (lane 3 is " + std::to_string(Read(output, 3)) + ")");
    const auto copied = refreshed.refreshedBytes - second.refreshedBytes;
    check(copied != 0 && copied <= 4096u, "read-only: a CPU store into one page refreshed " + std::to_string(copied) + " bytes");
    check(Read(input, FarDword) == 0x55u, "read-only: a byte nobody wrote changed");
    std::printf("persistent vram: a CPU store between uses refreshed %llu bytes of the read-only shadow\n", static_cast<unsigned long long>(copied));
}

void WrittenTest(std::uint32_t* data) {
    Fill(data, 0);
    Write(data, FarDword, 0xabcu);
    Increment(data);
    Expect(data, 1, "written: first use, read back by the CPU");
    const auto before = Now();
    Increment(data);
    Expect(data, 2, "written: second use, read back by the CPU");
    const auto after = Now();
    check(ResidentUses(after) > ResidentUses(before), "written: the second use did not take its persistent shadow");
    if (!Lazy()) {
        check(after.copiedBack > before.copiedBack, "written: the GPU's results were not copied back for the CPU");
        check(after.pairsUsed > before.pairsUsed && after.snapshotCopies == before.snapshotCopies, "written: the copy-back did not compare against the persistent paired snapshot");
    }
    Fill(data, 200);
    Increment(data);
    Expect(data, 201, "written: a use after CPU stores between uses");
    Write(data, FarDword, 0xdefu);
    Increment(data);
    Expect(data, 202, "written: a use after a CPU store into another page");
    check(Read(data, FarDword) == 0xdefu, "written: a CPU store outside the shader's lanes was rolled back");
    std::puts("persistent vram: GPU writes reached the CPU and CPU writes reached the next GPU use");
}

void ConsumersTest(std::uint32_t* data, std::uint32_t* output, std::uint32_t* table) {
    Fill(data, 40);
    Increment(data);
    Expect(data, 41, "consumers: the writer");
    const auto view = Descriptor(data, RegionBytes);
    for (std::size_t index = 0; index < view.size(); ++index) Write(table, index, view[index]);
    TableCopy(table, output);
    Expect(output, 42, "consumers: a program reading the written range through a V# in memory");
    Copy(data, output);
    Expect(output, 42, "consumers: a read-only use of the written range");
    Increment(data);
    Expect(data, 42, "consumers: the writer again");
    Copy(data, output);
    Expect(output, 43, "consumers: a read-only use after the writer wrote again");
    const auto before = Now();
    Store(data, Lanes * 4u);
    Expect(data, 7, "consumers: another build storing into part of the range in place");
    Copy(data, output);
    Expect(output, 8, "consumers: a read-only use after another build's GPU store");
    check(Now().gpuDirtyNotes > before.gpuDirtyNotes, "consumers: another build's GPU store marked no persistent shadow");
    Increment(data);
    Expect(data, 8, "consumers: the writer after another build's GPU store");
    std::puts("persistent vram: other programs and in-place stores saw and fed the persistent shadow");
}

void PeerTest(std::uint32_t* data, std::uint32_t* output) {
    constexpr std::uint32_t Half = RegionBytes / 2u;
    Fill(data, 60);
    Increment(data);
    Expect(data, 61, "peer: the writer of the whole range");
    Copy(data, output, Half);
    Expect(output, 62, "peer: a read-only use of half of the written range");
    Copy(data, output, Half);
    Expect(output, 62, "peer: the half range again");
    const auto before = Now();
    Increment(data);
    Expect(data, 62, "peer: the writer again");
    Copy(data, output, Half);
    Expect(output, 63, "peer: the half range after the writer changed the whole range");
    const auto after = Now();
    std::printf("persistent vram: the half range refreshed %llu bytes, %llu of them from the writer's shadow in VRAM (resident uses %llu, from imports %llu, absent %llu, import %llu, tracker %llu)\n", static_cast<unsigned long long>(after.refreshedBytes - before.refreshedBytes), static_cast<unsigned long long>(after.peerBytes - before.peerBytes), static_cast<unsigned long long>(ResidentUses(after) - ResidentUses(before)), static_cast<unsigned long long>(after.fromImport - before.fromImport), static_cast<unsigned long long>(after.absentMisses - before.absentMisses), static_cast<unsigned long long>(after.importMisses - before.importMisses), static_cast<unsigned long long>(after.trackerMisses - before.trackerMisses));
    if (std::getenv("APS5_NO_RESOURCE_CACHE") != nullptr) check(after.peerBytes > before.peerBytes, "peer: the half range did not refresh from the writer's current shadow");
    Write(data, 2, 900u);
    Copy(data, output, Half);
    check(Read(output, 2) == 901u && Read(output, 3) == 66u, "peer: a CPU store after the writer did not reach the half range (lane 2 is " + std::to_string(Read(output, 2)) + ")");
    std::puts("persistent vram: a range overlapping a written shadow refreshed from it in VRAM and still saw later CPU stores");
}

void EvictionTest() {
    std::vector<std::uint32_t*> blocks;
    for (int index = 0; index < 6; ++index) blocks.push_back(NewBlock());
    const auto before = Now();
    for (int round = 0; round < 3; ++round) {
        for (std::size_t index = 0; index < blocks.size(); ++index) {
            if (round == 0) Fill(blocks[index], static_cast<std::uint32_t>(index * 1000u));
            Increment(blocks[index]);
            Expect(blocks[index], static_cast<std::uint32_t>(index * 1000u) + static_cast<std::uint32_t>(round) + 1u, "eviction: block " + std::to_string(index) + " round " + std::to_string(round));
        }
        Fill(blocks[0], 100u);
        Increment(blocks[0]);
        Expect(blocks[0], 101u, "eviction: CPU stores into a range whose shadow may have been evicted");
        Fill(blocks[0], static_cast<std::uint32_t>(round) + 1u);
    }
    const auto after = Now();
    check(after.evictions > before.evictions, "eviction: six 256 KiB ranges under a 1 MiB budget evicted no shadow");
    for (auto* block : blocks) FreeBlock(block);
    std::printf("persistent vram: %llu evictions under the budget kept every result\n", static_cast<unsigned long long>(after.evictions - before.evictions));
}

void UnmapTest() {
    std::int64_t physical = 0;
    check(sceKernelAllocateDirectMemory(0, 0x7fffffffffll, RegionBytes, 65536, 0, &physical) == 0, "unmap: cannot allocate direct memory");
    void* view = nullptr;
    check(sceKernelMapDirectMemory(&view, RegionBytes, 0x33, 0, physical, 65536) == 0, "unmap: cannot map direct memory");
    auto* data = static_cast<std::uint32_t*>(view);
    Fill(data, 0);
    Increment(data);
    Expect(data, 1, "unmap: first use");
    Increment(data);
    Expect(data, 2, "unmap: second use");
    AgcDriver::Graphics::StorageTexture::FlushPending(reinterpret_cast<std::uint64_t>(view), RegionBytes, nullptr, "test release");
    check(sceKernelMunmap(reinterpret_cast<std::uintptr_t>(view), RegionBytes) == 0, "unmap: cannot unmap");
    check(sceKernelReleaseDirectMemory(physical, RegionBytes) == 0, "unmap: cannot release");
    std::int64_t other = 0;
    check(sceKernelAllocateDirectMemory(0, 0x7fffffffffll, RegionBytes, 65536, 0, &other) == 0, "unmap: cannot allocate the second direct memory");
    void* again = view;
    if (sceKernelMapDirectMemory(&again, RegionBytes, 0x33, 0x10, other, 65536) != 0 || again != view) {
        check(sceKernelReleaseDirectMemory(other, RegionBytes) == 0, "unmap: cannot release the second direct memory");
        std::puts("persistent vram: skipped the remap half of the unmap test, the address could not be mapped again");
        return;
    }
    Fill(data, 300);
    const auto before = Now();
    Increment(data);
    Expect(data, 301, "unmap: a use of new memory mapped at the unmapped range");
    const auto after = Now();
    check(ResidentUses(after) == ResidentUses(before), "unmap: the shadow of unmapped memory served the memory mapped in its place");
    AgcDriver::Graphics::StorageTexture::FlushPending(reinterpret_cast<std::uint64_t>(again), RegionBytes, nullptr, "test release");
    check(sceKernelMunmap(reinterpret_cast<std::uintptr_t>(again), RegionBytes) == 0 && sceKernelReleaseDirectMemory(other, RegionBytes) == 0, "unmap: cannot clean up");
    std::puts("persistent vram: memory mapped over an unmapped shadowed range was copied in, not served from the old shadow");
}

void AliasTest() {
    std::int64_t physical = 0;
    check(sceKernelAllocateDirectMemory(0, 0x7fffffffffll, RegionBytes, 65536, 0, &physical) == 0, "alias: cannot allocate direct memory");
    void* first = nullptr;
    void* second = nullptr;
    check(sceKernelMapDirectMemory(&first, RegionBytes, 0x33, 0, physical, 65536) == 0, "alias: cannot map direct memory");
    auto* data = static_cast<std::uint32_t*>(first);
    Fill(data, 0);
    Increment(data);
    Expect(data, 1, "alias: first use");
    Increment(data);
    Expect(data, 2, "alias: second use");
    const auto captured = Now();
    check(sceKernelMapDirectMemory(&second, RegionBytes, 0x33, 0, physical, 65536) == 0 && second != first, "alias: cannot map a second view");
    auto* other = static_cast<std::uint32_t*>(second);
    Fill(other, 500);
    AgcDriver::Graphics::StorageTexture::FlushPending(reinterpret_cast<std::uint64_t>(second), RegionBytes, nullptr, "test release");
    check(sceKernelMunmap(reinterpret_cast<std::uintptr_t>(second), RegionBytes) == 0, "alias: cannot unmap the second view");
    Increment(data);
    Expect(data, 501, "alias: a use after stores through a view mapped and unmapped since the capture");
    const auto after = Now();
    check(ResidentUses(after) == ResidentUses(captured), "alias: a shadow captured before a second view was mapped, written and unmapped served the next use (alias stamp " + std::to_string(after.aliasStampMisses - captured.aliasStampMisses) + ", import " + std::to_string(after.importMisses - captured.importMisses) + ", absent " + std::to_string(after.absentMisses - captured.absentMisses) + ", aliased " + std::to_string(after.aliasedMisses - captured.aliasedMisses) + ")");
    std::printf("persistent vram: alias misses after the second view: stamp %llu, import %llu, absent %llu\n", static_cast<unsigned long long>(after.aliasStampMisses - captured.aliasStampMisses), static_cast<unsigned long long>(after.importMisses - captured.importMisses), static_cast<unsigned long long>(after.absentMisses - captured.absentMisses));
    std::puts("persistent vram: stores through a view mapped, written and unmapped between uses reached the next use");

    check(sceKernelMapDirectMemory(&second, RegionBytes, 0x33, 0, physical, 65536) == 0 && second != first, "alias: cannot map the second view again");
    other = static_cast<std::uint32_t*>(second);
    const auto made = Now();
    Increment(data);
    Expect(data, 502, "alias: a use while two views exist");
    Fill(other, 600);
    Increment(data);
    Expect(data, 601, "alias: a use after stores through the other live view");
    const auto aliased = Now();
    check(ResidentUses(aliased) == ResidentUses(made), "alias: a shadow served memory with two live views");
    check(aliased.refusedAliased > made.refusedAliased || aliased.vramMade == made.vramMade, "alias: memory with two views got a persistent shadow");
    AgcDriver::Graphics::StorageTexture::FlushPending(reinterpret_cast<std::uint64_t>(first), RegionBytes, nullptr, "test release");
    check(sceKernelMunmap(reinterpret_cast<std::uintptr_t>(second), RegionBytes) == 0 && sceKernelMunmap(reinterpret_cast<std::uintptr_t>(first), RegionBytes) == 0, "alias: cannot unmap the views");
    check(sceKernelReleaseDirectMemory(physical, RegionBytes) == 0, "alias: cannot release direct memory");
    std::puts("persistent vram: memory with two live views was refused a shadow");
}

std::uint32_t RawRead(const std::uint32_t* data, std::size_t dword) {
    return std::atomic_ref<const std::uint32_t>(data[dword]).load(std::memory_order_acquire);
}

void ExpectRaw(const std::uint32_t* data, std::uint32_t base, const std::string& what) {
    for (std::uint32_t lane = 0; lane < Lanes; ++lane) {
        const auto value = RawRead(data, lane);
        check(value == base + lane, what + ": lane " + std::to_string(lane) + " is " + std::to_string(value) + ", expected " + std::to_string(base + lane));
    }
}

void LazyWrite(std::uint32_t* data, const std::string& what) {
    const auto before = LazyNow();
    Increment(data);
    const auto after = LazyNow();
    check(after.deferred > before.deferred && AgcDriver::Graphics::GuestBufferMemory::LazyCopyBacksHeld() != 0, what + ": the written persistent range was copied back at once (deferred " + std::to_string(after.deferred - before.deferred) + ", refused " + std::to_string(after.refused - before.refused) + ")");
}

void LazyCpuReadTest(std::uint32_t* data) {
    Fill(data, 0);
    Increment(data);
    Expect(data, 1, "lazy cpu: first use");
    LazyWrite(data, "lazy cpu");
    const auto before = LazyNow();
    ExpectRaw(data, 2, "lazy cpu: a plain CPU load after the GPU write");
    const auto after = LazyNow();
    check(after.flushedCpu > before.flushedCpu, "lazy cpu: the CPU load was not trapped into a copy-back");
    LazyWrite(data, "lazy cpu store");
    Write(data, 1, 77u);
    check(RawRead(data, 0) == 3u && RawRead(data, 2) == 5u && RawRead(data, 1) == 77u, "lazy cpu: a CPU store into a held range lost the GPU's results around it");
    Increment(data);
    check(Read(data, 0) == 4u && Read(data, 2) == 6u, "lazy cpu: the lanes around a CPU store between uses lost an increment");
    check(Read(data, 1) == 78u, "lazy cpu: the CPU store between uses did not reach the next GPU use");
    std::puts("persistent vram (lazy): plain CPU loads and stores of a held range were trapped and saw the GPU's results");
}

void LazyThreadsTest(std::uint32_t* data) {
    Fill(data, 1000);
    Increment(data);
    LazyWrite(data, "lazy threads");
    std::atomic<int> wrong{0};
    std::vector<std::thread> readers;
    for (int index = 0; index < 8; ++index) {
        readers.emplace_back([&, index] {
            for (std::uint32_t lane = 0; lane < Lanes; ++lane) {
                const auto at = (lane + static_cast<std::uint32_t>(index) * 7u) % Lanes;
                if (RawRead(data, at) != 1002u + at) wrong.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (auto& reader : readers) reader.join();
    check(wrong.load() == 0, "lazy threads: " + std::to_string(wrong.load()) + " concurrent plain loads saw a stale value");
    std::puts("persistent vram (lazy): eight threads loading a held range at once all saw the GPU's results");
}

void LazyKernelReadTest(std::uint32_t* data) {
#ifdef _WIN32
    Fill(data, 2000);
    Increment(data);
    LazyWrite(data, "lazy kernel read");
    GuestArena::GuestArenaPrepareHostRead_nid_no_patch(data, Lanes * 4u);
    char path[MAX_PATH] = {};
    char directory[MAX_PATH] = {};
    check(GetTempPathA(MAX_PATH, directory) != 0 && GetTempFileNameA(directory, "lzc", 0, path) != 0, "lazy kernel read: no temporary file");
    const HANDLE file = CreateFileA(path, GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
    check(file != INVALID_HANDLE_VALUE, "lazy kernel read: cannot create the temporary file");
    DWORD written = 0;
    const BOOL wrote = WriteFile(file, data, Lanes * 4u, &written, nullptr);
    const auto error = GetLastError();
    std::array<std::uint32_t, Lanes> back{};
    DWORD read = 0;
    const bool readBack = wrote && SetFilePointer(file, 0, nullptr, FILE_BEGIN) == 0 && ReadFile(file, back.data(), Lanes * 4u, &read, nullptr) && read == Lanes * 4u;
    CloseHandle(file);
    check(wrote && written == Lanes * 4u, "lazy kernel read: WriteFile from the held range failed (error " + std::to_string(error) + ")");
    check(readBack, "lazy kernel read: cannot read the temporary file back");
    for (std::uint32_t lane = 0; lane < Lanes; ++lane) check(back[lane] == 2002u + lane, "lazy kernel read: WriteFile stored " + std::to_string(back[lane]) + " for lane " + std::to_string(lane));
    std::puts("persistent vram (lazy): a kernel-mode WriteFile from a held range, prepared as a host read, stored the GPU's results");
#else
    static_cast<void>(data);
#endif
}

void LazyUnmapTest() {
    std::int64_t physical = 0;
    check(sceKernelAllocateDirectMemory(0, 0x7fffffffffll, RegionBytes, 65536, 0, &physical) == 0, "lazy unmap: cannot allocate direct memory");
    void* view = nullptr;
    check(sceKernelMapDirectMemory(&view, RegionBytes, 0x33, 0, physical, 65536) == 0, "lazy unmap: cannot map direct memory");
    auto* data = static_cast<std::uint32_t*>(view);
    Fill(data, 3000);
    Increment(data);
    LazyWrite(data, "lazy unmap");
    check(sceKernelMunmap(reinterpret_cast<std::uintptr_t>(view), RegionBytes) == 0, "lazy unmap: cannot unmap");
    void* again = nullptr;
    check(sceKernelMapDirectMemory(&again, RegionBytes, 0x33, 0, physical, 65536) == 0, "lazy unmap: cannot map the memory again");
    ExpectRaw(static_cast<std::uint32_t*>(again), 3002, "lazy unmap: the memory mapped again after an unmap with GPU results held");
    AgcDriver::Graphics::StorageTexture::FlushPending(reinterpret_cast<std::uint64_t>(again), RegionBytes, nullptr, "test release");
    check(sceKernelMunmap(reinterpret_cast<std::uintptr_t>(again), RegionBytes) == 0 && sceKernelReleaseDirectMemory(physical, RegionBytes) == 0, "lazy unmap: cannot clean up");
    std::puts("persistent vram (lazy): an unmap copied the held GPU results back before the memory left the address");
}

void LazyGpuReaderTest(std::uint32_t* data, std::uint32_t* output, std::uint32_t* table) {
    Fill(data, 4000);
    Increment(data);
    LazyWrite(data, "lazy gpu reader");
    const auto view = Descriptor(data, RegionBytes);
    for (std::size_t index = 0; index < view.size(); ++index) Write(table, index, view[index]);
    TableCopy(table, output);
    ExpectRaw(output, 4003, "lazy gpu reader: a program reading the held range through a V# in memory");
    LazyWrite(data, "lazy gpu reader again");
    Copy(data, output, RegionBytes / 2u);
    ExpectRaw(output, 4004, "lazy gpu reader: a program reading half of the held range");
    LazyWrite(data, "lazy gpu reader third");
    Store(data, Lanes * 4u);
    ExpectRaw(data, 7, "lazy gpu reader: another build storing into the held range in place");
    std::puts("persistent vram (lazy): other programs reading or storing into a held range saw its GPU results");
}

void SettleReadOnly(std::uint32_t* data, std::uint32_t* output, std::uint32_t base, const std::string& what) {
    Fill(data, base);
    Copy(data, output);
    Copy(data, output);
    Expect(output, base + 1u, what + ": settled read-only use");
}

void FineDirtyTest(std::uint32_t* data, std::uint32_t* output) {
    constexpr std::uint32_t PerBlock = 10;
    constexpr std::size_t Spacing = 2048u / 4u;
    constexpr std::size_t BlockDwords = 65536u / 4u;
    const std::array<std::size_t, 2> blocks{0u, 3u};
    std::vector<std::size_t> offsets;
    for (const auto block : blocks) {
        for (std::uint32_t index = 0; index < PerBlock; ++index) offsets.push_back(block * BlockDwords + 8192u / 4u + index * Spacing);
    }
    SettleReadOnly(data, output, 5000u, "fine dirty");
    for (const auto offset : offsets) Store(data + offset, Lanes * 4u);
    const auto before = Now();
    Copy(data, output);
    const auto after = Now();
    Expect(output, 5001u, "fine dirty: the read-only use after scattered in-place stores");
    for (const auto offset : offsets) check(Read(data, offset) == 7u && Read(data, offset + Lanes - 1u) == 7u + Lanes - 1u, "fine dirty: the store at dword " + std::to_string(offset) + " did not land");
    const auto refreshed = after.refreshedBytes - before.refreshedBytes;
    check(refreshed != 0 && refreshed <= blocks.size() * 65536u, "fine dirty: " + std::to_string(offsets.size()) + " stores inside two 64 KiB blocks refreshed " + std::to_string(refreshed) + " bytes of the shadow, more than those blocks");
    std::printf("persistent vram (fine dirty): %zu stores in two 64 KiB blocks refreshed %llu bytes\n", offsets.size(), static_cast<unsigned long long>(refreshed));
}

void NarrowReachTest(std::uint32_t* data, std::uint32_t* output) {
    using Memory = AgcDriver::Graphics::GuestBufferMemory;
    const auto base = reinterpret_cast<std::uint64_t>(data);
    const std::array<std::pair<std::uint64_t, std::uint64_t>, 1> reach{{{base, base + RegionBytes}}};
    SettleReadOnly(data, output, 6000u, "narrow reach");
    auto pending = Memory::NarrowReachToken();
    check(pending != nullptr, "narrow reach: APS5_PERSISTENT_NARROW_REACH did not hand out a reach token");
    {
        const Memory::NarrowReachScope scope(pending);
        Memory::NoteGpuReach(reach);
    }
    const auto before = Now();
    Copy(data, output);
    const auto unresolved = Now().refreshedBytes - before.refreshedBytes;
    check(unresolved >= RegionBytes / 2u, "narrow reach: a reach mark of a use not yet completed refreshed only " + std::to_string(unresolved) + " bytes");
    Expect(output, 6001u, "narrow reach: the use after an unresolved reach mark");
    Copy(data, output);
    auto completed = Memory::NarrowReachToken();
    {
        const Memory::NarrowReachScope scope(completed);
        Memory::NoteGpuReach(reach);
    }
    completed->store(true);
    const auto settled = Now();
    Copy(data, output);
    const auto resolved = Now().refreshedBytes - settled.refreshedBytes;
    check(resolved == 0, "narrow reach: a reach mark of a completed use that stamped no page refreshed " + std::to_string(resolved) + " bytes");
    Expect(output, 6001u, "narrow reach: the use after a resolved reach mark");
    std::printf("persistent vram (narrow reach): unresolved mark refreshed %llu bytes, resolved mark 0\n", static_cast<unsigned long long>(unresolved));
}

void LazySharedPageTest(std::uint32_t* data) {
    constexpr std::uint32_t Split = 0x20800u;
    auto* second = data + Split / 4u;
    for (std::uint32_t lane = 0; lane < Lanes; ++lane) {
        Write(data, lane, 100u + lane);
        Write(second, lane, 900u + lane);
    }
    for (int use = 0; use < 2; ++use) {
        Increment(data, Split);
        Increment(second, RegionBytes - Split);
    }
    const auto before = LazyNow();
    Increment(data, Split);
    Increment(second, RegionBytes - Split);
    const auto after = LazyNow();
    check(after.refused == before.refused && after.deferred >= before.deferred + 2u, "lazy shared page: two ranges sharing a 4 KiB page were not both held (deferred " + std::to_string(after.deferred - before.deferred) + ", refused " + std::to_string(after.refused - before.refused) + ")");
    check(AgcDriver::Graphics::GuestBufferMemory::LazyCopyBacksHeld() >= 2u, "lazy shared page: fewer than two ranges are held");
    for (std::uint32_t lane = 0; lane < Lanes; ++lane) {
        check(RawRead(second, lane) == 903u + lane, "lazy shared page: the second range's lane " + std::to_string(lane) + " is " + std::to_string(RawRead(second, lane)));
        check(RawRead(data, lane) == 103u + lane, "lazy shared page: the first range's lane " + std::to_string(lane) + " is " + std::to_string(RawRead(data, lane)));
    }
    std::puts("persistent vram (lazy): two held ranges sharing a page were both held, their shared page copied back at once and their inner pages on CPU loads");
}

void LazyEvictionTest() {
    std::vector<std::uint32_t*> blocks;
    for (int index = 0; index < 6; ++index) blocks.push_back(NewBlock());
    const auto before = LazyNow();
    for (std::size_t index = 0; index < blocks.size(); ++index) {
        Fill(blocks[index], static_cast<std::uint32_t>(index * 1000u));
        for (int use = 0; use < 3; ++use) Increment(blocks[index]);
    }
    const auto after = LazyNow();
    check(after.flushedBudget > before.flushedBudget, "lazy eviction: six held 256 KiB ranges under a 1 MiB lazy budget flushed none");
    for (std::size_t index = 0; index < blocks.size(); ++index) ExpectRaw(blocks[index], static_cast<std::uint32_t>(index * 1000u) + 3u, "lazy eviction: block " + std::to_string(index));
    for (auto* block : blocks) FreeBlock(block);
    std::printf("persistent vram (lazy): %llu budget flushes kept every result\n", static_cast<unsigned long long>(after.flushedBudget - before.flushedBudget));
}

}

int main() {
    setVariable("APS5_PERSISTENT_VRAM_BUFFERS", "1");
    const char* modeValue = std::getenv("PERSISTENT_VRAM_TEST");
    const std::string mode = modeValue != nullptr ? modeValue : "";
    const bool lazyMode = mode == "lazy" || mode == "lazy-evict" || mode == "lazy-shared";
    if (!lazyMode) setVariable("APS5_VERIFY_PERSISTENT_GUEST_MEMORY", "1");
    try {
        {
            const auto device = OpenVulkanTestDevice();
            if (!device) return VulkanTestSkipped;
        }
        if (!AgcDriver::GuestMemory::WriteWatched()) {
            std::puts("skipped, guest memory is not write-watched here");
            LibcRunShutdown_nid_postfix();
            return VulkanTestSkipped;
        }
        check(AgcDriver::Graphics::PersistentVramBuffers(), "APS5_PERSISTENT_VRAM_BUFFERS did not switch the persistent VRAM buffers on");
        Register(IncrementCode.data(), sizeof(IncrementCode));
        Register(StoreCode.data(), sizeof(StoreCode));
        Register(CopyCode.data(), sizeof(CopyCode));
        Register(TableCode.data(), sizeof(TableCode));
        if (mode == "evict") {
            EvictionTest();
        } else if (mode == "lazy-evict") {
            LazyEvictionTest();
        } else if (mode == "lazy-shared") {
            auto* data = NewBlock();
            LazySharedPageTest(data);
            FreeBlock(data);
        } else if (mode == "fine" || mode == "narrow") {
            auto* data = NewBlock();
            auto* output = NewBlock();
            if (mode == "fine") FineDirtyTest(data, output);
            else NarrowReachTest(data, output);
            for (auto* block : {data, output}) FreeBlock(block);
        } else if (mode == "lazy") {
            check(Lazy(), "PERSISTENT_VRAM_TEST=lazy needs APS5_PERSISTENT_VRAM_LAZY=1");
            auto* data = NewBlock();
            auto* output = NewBlock();
            auto* table = NewBlock();
            LazyCpuReadTest(data);
            LazyThreadsTest(data);
            LazyKernelReadTest(data);
            LazyGpuReaderTest(data, output, table);
            LazyUnmapTest();
            check(LazyNow().bypassed == 0, "lazy: a GPU-mutex holder read a held page without a copy-back");
            for (auto* block : {data, output, table}) FreeBlock(block);
        } else {
            auto* input = NewBlock();
            auto* output = NewBlock();
            auto* data = NewBlock();
            auto* table = NewBlock();
            ReadOnlyTest(input, output);
            WrittenTest(data);
            ConsumersTest(data, output, table);
            PeerTest(data, output);
            UnmapTest();
            AliasTest();
            for (auto* block : {input, output, data, table}) FreeBlock(block);
        }
        const auto totals = Now();
        check(lazyMode || totals.verified != 0, "APS5_VERIFY_PERSISTENT_GUEST_MEMORY verified no persistent use");
        check(totals.mismatches == 0, "APS5_VERIFY_PERSISTENT_GUEST_MEMORY found " + std::to_string(totals.mismatches) + " shadows that differ from guest memory");
        std::printf("persistent vram: %llu verified uses, no mismatch\n", static_cast<unsigned long long>(totals.verified));
        LibcRunShutdown_nid_postfix();
        std::puts("persistent vram tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        try { LibcRunShutdown_nid_postfix(); } catch (...) {}
        return 1;
    }
}
