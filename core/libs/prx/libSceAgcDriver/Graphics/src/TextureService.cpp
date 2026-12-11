#include "prx/libSceAgcDriver/Graphics/include/TextureService.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Queues/WorkerAffinity.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ParallelCompare.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ShaderResources.hpp"
#include "BindlessImageAbi.hpp"
#include "Recompiler.hpp"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace AgcDriver::Graphics {

namespace {

namespace Abi = ShaderRecompiler::DeviceImageTableAbi;
namespace Heap = ShaderRecompiler::BindlessImageAbi;

std::atomic<std::uint64_t> oldPathNanoseconds{0};

std::uint64_t Elapsed(std::chrono::steady_clock::time_point started) {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count());
}

std::uint64_t EnvironmentNumber(const char* name, std::uint64_t fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') return fallback;
    char* end = nullptr;
    const auto parsed = std::strtoull(value, &end, 10);
    Require(end != nullptr && *end == '\0', std::string(name) + " is not a decimal number: " + value);
    return parsed;
}

double Milliseconds(std::uint64_t nanoseconds) {
    return static_cast<double>(nanoseconds) / 1.0e6;
}

constexpr std::array<const char*, static_cast<std::size_t>(BindlessRefusalKind::Count)> RefusalKindNames{"storage", "msaa", "compare", "unmapped", "no-mode", "sampler", "interface", "other"};
constexpr std::array<const char*, static_cast<std::size_t>(BindlessStaleReason::Count)> StaleReasonNames{"owner released", "remapped", "refused by the write walk", "outside the tracked ranges", "host region", "unwatched", "unwatched by an import", "unwatched by a failed import walk", "unwatched by a failed store walk", "no generation", "written"};

static_assert(TextureService::MaxRejectionDetails + 1u < Abi::FaultFlag, "a fault record must be able to name every retained rejection");

std::string RejectionDetail(const DeviceImageKeys::Key& key, const std::string& reason) {
    std::string message = "(words";
    for (std::uint32_t word = 0; word < Abi::DescriptorWords; ++word) {
        char text[12];
        std::snprintf(text, sizeof(text), " %08x", key[word]);
        message += text;
    }
    return message + "): rejected by the driver: " + reason;
}

std::string NormalizedReason(std::string_view reason) {
    std::string normalized;
    for (std::size_t index = 0; index < reason.size();) {
        if (reason.substr(index, 2) == "0x") {
            index += 2u;
            while (index < reason.size() && std::isxdigit(static_cast<unsigned char>(reason[index])) != 0) ++index;
            normalized += '#';
            continue;
        }
        if (std::isdigit(static_cast<unsigned char>(reason[index])) != 0) {
            while (index < reason.size() && std::isdigit(static_cast<unsigned char>(reason[index])) != 0) ++index;
            normalized += '#';
            continue;
        }
        normalized += reason[index++];
    }
    return normalized;
}

}

BindlessRefusalKind ClassifyBindlessRefusal(std::string_view reason) {
    const auto has = [&](std::string_view text) { return reason.find(text) != std::string_view::npos; };
    if (has("storage image read or written through the bindless heap")) return BindlessRefusalKind::Storage;
    if (has("multisampled image read through the bindless heap")) return BindlessRefusalKind::Multisample;
    if (has("comparison sampling of a color texture")) return BindlessRefusalKind::ColorCompare;
    if (has("is not mapped")) return BindlessRefusalKind::Unmapped;
    if (has("matches no runtime mode")) return BindlessRefusalKind::NoMode;
    if (has("which no compiled program registered")) return BindlessRefusalKind::Interface;
    if (has("sampler") || has("ANISO_OVERRIDE")) return BindlessRefusalKind::Sampler;
    return BindlessRefusalKind::Other;
}

std::size_t TextureService::KeyHash::operator()(const DeviceImageKeys::Key& key) const noexcept {
    return Abi::Hash(key);
}

std::uint64_t BindlessOldPathNanoseconds() {
    return oldPathNanoseconds.load(std::memory_order_relaxed);
}

void AddBindlessOldPathNanoseconds(std::uint64_t nanoseconds) {
    oldPathNanoseconds.fetch_add(nanoseconds, std::memory_order_relaxed);
}

std::vector<std::pair<std::uint64_t, std::uint64_t>> BindlessReadableRanges(const ShaderRecompiler::RecompileResult& program) {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    if (!program.bindlessHeap) return ranges;
    for (const auto& [base, bytes] : program.imageTableRanges) {
        if (bytes != 0u) ranges.emplace_back(base, bytes);
    }
    for (const auto& table : program.bindlessTables) {
        if (table.records != 0u) ranges.emplace_back(table.base, static_cast<std::uint64_t>(table.records - 1u) * table.stride + table.dwords * 4u);
    }
    return ranges;
}

void PrimeBindlessTables(const Context& context, std::span<const BindlessTableRegistration> tables) {
    if (context.textureService == nullptr) return;
    for (const auto& registration : tables) static_cast<void>(context.textureService->Register(registration));
}

std::optional<std::vector<PassSampled>> ServeBindlessTables(const Context& context, Recorder& recorder, std::span<const BindlessTableRegistration> tables) {
    if (context.textureService == nullptr) return std::nullopt;
    std::vector<std::uint64_t> served;
    served.reserve(tables.size());
    for (const auto& registration : tables) served.push_back(context.textureService->Register(registration));
    context.textureService->Serve(served, recorder);
    return context.textureService->ServedImages(served);
}

bool BindlessStatsRequested() {
    static const bool requested = std::getenv("APS5_BINDLESS_STATS") != nullptr || std::getenv("APS5_PROFILE_DRAW") != nullptr;
    return requested;
}

TextureService::Options TextureService::OptionsFromEnvironment(std::uint64_t defaultBudgetBytes) {
    Options options;
    const char* lazy = std::getenv("APS5_BINDLESS_LAZY");
    options.lazy = lazy != nullptr && std::string_view(lazy) == "1";
    options.commitChunk = static_cast<std::uint32_t>(std::max<std::uint64_t>(1u, EnvironmentNumber("APS5_BINDLESS_COMMIT_CHUNK", options.commitChunk)));
    options.budgetBytes = EnvironmentNumber("APS5_BINDLESS_BUDGET_MIB", defaultBudgetBytes >> 20u) << 20u;
    options.idleSubmits = EnvironmentNumber("APS5_BINDLESS_IDLE_SUBMITS", options.idleSubmits);
    const char* async = std::getenv("APS5_ASYNC_TEXTURE_SERVICE");
    options.asyncRevalidation = async != nullptr && std::string_view(async) == "1";
    options.verifyEvery = EnvironmentNumber("APS5_VERIFY_ASYNC_TEXTURE_SERVICE", 0u);
    Require(options.verifyEvery == 0u || options.asyncRevalidation, "APS5_VERIFY_ASYNC_TEXTURE_SERVICE checks the asynchronous texture service and needs APS5_ASYNC_TEXTURE_SERVICE=1");
    const auto compareThreads = EnvironmentNumber("APS5_TEXTURE_COMPARE_THREADS", 0u);
    Require(compareThreads <= MaxDigestThreads, "APS5_TEXTURE_COMPARE_THREADS takes at most " + std::to_string(MaxDigestThreads) + " threads");
    options.compareThreads = static_cast<unsigned>(compareThreads);
    if (const char* unlocked = std::getenv("APS5_UNLOCKED_PRESENT_COMPARES"); unlocked != nullptr && *unlocked != '\0' && std::string_view(unlocked) != "0") {
        Require(std::string_view(unlocked) == "1" || std::string_view(unlocked) == "verify", std::string("APS5_UNLOCKED_PRESENT_COMPARES takes 0, 1 or verify, not ") + unlocked);
        options.presentCompares = std::string_view(unlocked) == "1" ? PresentCompareMode::Unlocked : PresentCompareMode::Verify;
    }
    return options;
}

TextureService::TextureService(BindlessTable& table, std::shared_ptr<BindlessResolver> resolver, std::shared_ptr<BindlessMemory> memory, Options options) : table(table), resolver(std::move(resolver)), memory(std::move(memory)), options(options), compares(options.presentCompares) {
    Require(this->resolver != nullptr && this->memory != nullptr, "the texture service needs a resolver and a guest memory view");
    mappingSerial = this->memory->MappingSerial();
    budgetBytes = this->options.budgetBytes;
    if (options.worker) worker = std::thread([this] { workerLoop(); });
}

TextureService::~TextureService() {
    {
        std::lock_guard lock(mutex);
        stopping = true;
    }
    changed.notify_all();
    if (worker.joinable()) worker.join();
}

std::uint64_t TextureService::Register(const BindlessTableRegistration& registration) {
    Require(registration.records != 0 && registration.dwords != 0u && registration.dwords <= Abi::DescriptorWords && registration.stride >= registration.dwords * 4u && registration.stride % 4u == 0u && !registration.uses.empty(), "a bindless table registration needs records, 1-8 T# dwords, a stride of at least those dwords in whole dwords and at least one use");
    std::lock_guard lock(mutex);
    if (const auto found = ids.find(registration); found != ids.end()) return found->second;
    const auto id = nextId++;
    auto& tracked = tables[id];
    tracked.id = id;
    tracked.registration = registration;
    tracked.span = static_cast<std::uint64_t>(registration.records - 1u) * registration.stride + registration.dwords * 4u;
    tracked.firstPage = registration.base & ~(PageBytes - 1u);
    tracked.registeredAt = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    tracked.evictionEpoch = evictionEpoch;
    ids.emplace(registration, id);
    ++totals.registered;
    if (options.lazy) {
        tracked.state = TableState::Done;
        return id;
    }
    queue.push_back(id);
    changed.notify_all();
    return id;
}

std::vector<BindlessTableRegistration> TextureService::Registrations() const {
    std::lock_guard lock(mutex);
    std::vector<BindlessTableRegistration> result;
    result.reserve(tables.size());
    for (const auto& [id, tracked] : tables) result.push_back(tracked.registration);
    return result;
}

bool TextureService::Primed(std::uint64_t id) const {
    std::lock_guard lock(mutex);
    const auto found = tables.find(id);
    return found != tables.end() && found->second.state == TableState::Done;
}

bool TextureService::WaitPrimed(std::uint64_t id, std::uint32_t milliseconds) {
    Lock lock(mutex);
    return changed.wait_for(lock, std::chrono::milliseconds(milliseconds), [&] {
        const auto found = tables.find(id);
        return found == tables.end() || found->second.state == TableState::Done;
    });
}

std::vector<DeviceImageKeys::Key> TextureService::recordKeys(const Tracked& tracked, std::uint32_t record) const {
    if (tracked.words.size() < (static_cast<std::size_t>(record) + 1u) * Abi::DescriptorWords) return {};
    const auto words = std::span<const std::uint32_t>(tracked.words).subspan(static_cast<std::size_t>(record) * Abi::DescriptorWords, Abi::DescriptorWords);
    std::vector<DeviceImageKeys::Key> keys;
    keys.reserve(tracked.registration.uses.size());
    const auto descriptor = std::span<const std::uint32_t, Abi::DescriptorWords>(words.data(), Abi::DescriptorWords);
    for (const auto& use : tracked.registration.uses) keys.push_back(Heap::MakeKey(descriptor, use.interfaceId, use.samplerClass, use.sampler));
    return keys;
}

BindlessPrepared TextureService::prepare(const DeviceImageKeys::Key& key) {
    if (Abi::NullDescriptor(key[0], key[1])) {
        BindlessPrepared null;
        null.key = key;
        null.settled = DeviceImageValue{};
        return null;
    }
    try {
        auto prepared = resolver->Prepare(key);
        prepared.key = key;
        return prepared;
    } catch (const BindlessKeyRefusal& error) {
        BindlessPrepared refused;
        refused.key = key;
        refused.refusal = error.what();
        refused.permanent = true;
        return refused;
    } catch (const std::runtime_error& error) {
        BindlessPrepared refused;
        refused.key = key;
        refused.refusal = error.what();
        return refused;
    }
}

void TextureService::readTable(Tracked& tracked) {
    const auto started = std::chrono::steady_clock::now();
    const auto& registration = tracked.registration;
    const auto pages = static_cast<std::size_t>((registration.base + tracked.span - tracked.firstPage + PageBytes - 1u) / PageBytes);
    std::vector<std::uint32_t> words(static_cast<std::size_t>(registration.records) * Abi::DescriptorWords, 0u);
    const auto generation = memory->Collect(registration.base, static_cast<std::size_t>(tracked.span));
    bool mapped = registration.dwords == Abi::DescriptorWords && registration.stride == Abi::DescriptorWords * 4u && memory->Read(registration.base, words);
    if (!mapped) {
        std::fill(words.begin(), words.end(), 0u);
        for (std::uint32_t record = 0; record < registration.records; ++record) {
            const auto slot = std::span<std::uint32_t>(words).subspan(static_cast<std::size_t>(record) * Abi::DescriptorWords, registration.dwords);
            if (memory->Read(registration.base + static_cast<std::uint64_t>(record) * registration.stride, slot)) mapped = true;
            else std::fill(slot.begin(), slot.end(), 0u);
        }
    }
    Tracked shape;
    shape.registration = registration;
    shape.words = std::move(words);
    std::vector<DeviceImageKeys::Key> wanted;
    {
        std::set<DeviceImageKeys::Key> seen;
        for (std::uint32_t record = 0; record < registration.records; ++record) {
            for (const auto& key : recordKeys(shape, record)) {
                if (seen.insert(key).second) wanted.push_back(key);
            }
        }
    }
    {
        std::lock_guard lock(mutex);
        std::erase_if(wanted, [&](const DeviceImageKeys::Key& key) { return entries.contains(key); });
    }
    std::vector<BindlessPrepared> prepared;
    prepared.reserve(wanted.size());
    for (const auto& key : wanted) prepared.push_back(prepare(key));
    std::lock_guard lock(mutex);
    tracked.words = std::move(shape.words);
    tracked.pageGenerations.assign(pages, generation);
    tracked.oldest = generation;
    tracked.pending = std::move(prepared);
    tracked.unmapped = !mapped;
    tracked.perUseEpoch = ~std::uint64_t{0};
    if (tracked.state != TableState::Prepared) ++preparedTables;
    tracked.state = TableState::Prepared;
    tracked.primerNanoseconds += Elapsed(started);
    totals.primedRecords += registration.records;
    totals.primedKeys += tracked.pending.size();
    changed.notify_all();
}

void TextureService::workerLoop() {
    AgcDriver::DriverDetail::NameDriverThread("tex-service");
    while (true) {
        Lock lock(mutex);
        changed.wait_for(lock, std::chrono::milliseconds(4), [&] { return stopping || !queue.empty(); });
        if (stopping) return;
        if (!queue.empty()) {
            const auto id = queue.front();
            queue.pop_front();
            auto found = tables.find(id);
            if (found == tables.end() || found->second.state != TableState::Queued) continue;
            found->second.state = TableState::Reading;
            lock.unlock();
            readTable(found->second);
            lock.lock();
            ++totals.workerPrepared;
            continue;
        }
        takingMisses = true;
        lock.unlock();
        auto misses = table.TakeMisses();
        lock.lock();
        const auto fresh = unresolved(misses);
        lock.unlock();
        std::vector<BindlessPrepared> prepared;
        for (const auto& miss : fresh) prepared.push_back(prepare(miss.key));
        lock.lock();
        totals.misses += misses.size();
        missPending.insert(missPending.end(), std::make_move_iterator(prepared.begin()), std::make_move_iterator(prepared.end()));
        takingMisses = false;
        changed.notify_all();
        const bool work = !missPending.empty() || preparedTables != 0;
        lock.unlock();
        if (!work) continue;
        auto& gpu = GuestMemory::GpuMutex();
        if (!gpu.try_lock()) continue;
        try {
            if (auto* recorder = Recorder::Active(); recorder != nullptr) {
                lock.lock();
                bool committed = false;
                for (auto& [id, tracked] : tables) {
                    if (tracked.state != TableState::Prepared) continue;
                    const auto before = tracked.pending.size();
                    commitTable(tracked, *recorder, lock, options.commitChunk);
                    totals.workerCommitted += before - tracked.pending.size();
                    committed = true;
                    break;
                }
                if (!committed && !missPending.empty()) {
                    auto prepared = std::exchange(missPending, {});
                    totals.missesResolved += prepared.size();
                    totals.workerCommitted += prepared.size();
                    commitPrepared(prepared, *recorder, lock);
                }
                lock.unlock();
            }
        } catch (const std::exception& error) {
            std::fprintf(stderr, "[bindless] texture service worker: %s\n", error.what());
        }
        gpu.unlock();
    }
}

BindlessResolution TextureService::settle(const BindlessPrepared& prepared) {
    if (!prepared.refusal.empty()) {
        BindlessResolution refused;
        refused.value.fault = 1u;
        return refused;
    }
    if (prepared.settled.has_value()) {
        BindlessResolution settled;
        settled.value = *prepared.settled;
        return settled;
    }
    return resolver->Commit(prepared);
}

std::uint32_t TextureService::refuse(const DeviceImageKeys::Key& key, const std::string& reason, bool permanent) {
    ++totals.refusals[static_cast<std::size_t>(ClassifyBindlessRefusal(reason))];
    if (permanent) {
        permanentRefusals.insert(key);
    } else {
        permanentRefusals.erase(key);
    }
    if (BindlessStatsRequested()) {
        if (auto normalized = NormalizedReason(reason); reportedReasons.insert(normalized).second) std::fprintf(stderr, "[bindless] refusal reason (first of its kind, %s, %s): %s\n", RefusalKindNames[static_cast<std::size_t>(ClassifyBindlessRefusal(reason))], permanent ? "kept" : "retried on mapping changes", normalized.c_str());
    }
    if (const auto found = rejectionIndex.find(key); found != rejectionIndex.end()) {
        if (found->second + 1u != cappedRejection) rejections[found->second] = RejectionDetail(key, reason);
        return found->second + 1u;
    }
    if (cappedRejection == 0u) {
        if (rejections.size() < MaxRejectionDetails) {
            rejections.push_back(RejectionDetail(key, reason));
        } else {
            rejections.push_back("further texture service refusal details were suppressed because the detail cap was reached");
            cappedRejection = static_cast<std::uint32_t>(rejections.size());
        }
    }
    const auto fault = cappedRejection != 0u ? cappedRejection : static_cast<std::uint32_t>(rejections.size());
    rejectionIndex.emplace(key, fault - 1u);
    ++totals.refused;
    return fault;
}

std::uint32_t TextureService::acquireImage(VkImageView view, VkImageLayout layout) {
    if (view == VK_NULL_HANDLE) return 0u;
    auto& ref = imageSlots[view];
    if (ref.references++ == 0u) {
        try {
            ref.slot = table.Heap().AllocateImage(DescriptorHeap::Array::SampledImages, view, layout);
        } catch (...) {
            imageSlots.erase(view);
            throw;
        }
    }
    return ref.slot;
}

std::uint32_t TextureService::acquireSampler(VkSampler sampler) {
    if (sampler == VK_NULL_HANDLE) return 0u;
    auto& ref = samplerSlots[sampler];
    if (ref.references++ == 0u) {
        try {
            ref.slot = table.Heap().AllocateSampler(sampler);
        } catch (...) {
            samplerSlots.erase(sampler);
            throw;
        }
    }
    return ref.slot;
}

void TextureService::discard(const BindlessResolution& resolution, Recorder& recorder) {
    if (resolution.owner != nullptr) recorder.Keep(resolution.owner);
    if (resolution.samplerOwner != nullptr) recorder.Keep(resolution.samplerOwner);
}

void TextureService::releaseResolution(const BindlessResolution& resolution, Recorder& recorder) {
    const auto serial = recorder.OpenSerial();
    if (resolution.view != VK_NULL_HANDLE) {
        auto found = imageSlots.find(resolution.view);
        Require(found != imageSlots.end() && found->second.references != 0u, "a bindless entry released an image slot it did not hold");
        if (--found->second.references == 0u) {
            table.Heap().Release(DescriptorHeap::Array::SampledImages, found->second.slot, serial);
            imageSlots.erase(found);
        }
    }
    if (resolution.sampler != VK_NULL_HANDLE) {
        auto found = samplerSlots.find(resolution.sampler);
        Require(found != samplerSlots.end() && found->second.references != 0u, "a bindless entry released a sampler slot it did not hold");
        if (--found->second.references == 0u) {
            table.Heap().Release(DescriptorHeap::Array::Samplers, found->second.slot, serial);
            samplerSlots.erase(found);
        }
    }
    if (resolution.owner != nullptr) {
        auto found = owners.find(resolution.owner.get());
        if (found != owners.end() && --found->second.references == 0u) {
            pinnedBytes -= std::min(pinnedBytes, found->second.bytes);
            owners.erase(found);
        }
        recorder.Keep(resolution.owner);
    }
    if (resolution.samplerOwner != nullptr) recorder.Keep(resolution.samplerOwner);
}

void TextureService::insertValue(const DeviceImageKeys::Key& key, const DeviceImageValue& value, Recorder& recorder) {
    if (table.Insert(key, value) != DeviceImageKeys::Insertion::Full) return;
    ++totals.fullEvictions;
    const auto wanted = std::max<std::size_t>(1u, entries.size() / 4u);
    if (evictIdle(recorder, wanted, recorder.OpenSerial(), 0u) && table.Insert(key, value) != DeviceImageKeys::Insertion::Full) return;
    const auto counts = table.Totals();
    throw std::runtime_error("AGC graphics: the bindless key table is full (" + std::to_string(counts.entries) + " entries in " + std::to_string(counts.buckets) + " buckets) and every entry is used by the batch being recorded");
}

void TextureService::place(const DeviceImageKeys::Key& key, BindlessResolution resolution, Recorder& recorder, std::uint64_t lastUsed) {
    auto value = resolution.value;
    value.slot = acquireImage(resolution.view, resolution.layout);
    try {
        value.samplerSlot = acquireSampler(resolution.sampler);
    } catch (...) {
        auto partial = resolution;
        partial.sampler = VK_NULL_HANDLE;
        partial.owner.reset();
        releaseResolution(partial, recorder);
        throw;
    }
    try {
        insertValue(key, value, recorder);
    } catch (...) {
        auto partial = resolution;
        partial.owner.reset();
        releaseResolution(partial, recorder);
        throw;
    }
    if (resolution.owner != nullptr) {
        auto& owner = owners[resolution.owner.get()];
        if (owner.references++ == 0u) {
            owner.bytes = resolution.bytes;
            pinnedBytes += resolution.bytes;
        }
    }
    const bool perUse = resolution.perUse;
    entries[key] = Entry{value, std::move(resolution), lastUsed};
    if (Recorder::KeepRenderPass()) placedKeys.push_back(key);
    ++surfaceEpoch;
    if (perUse && perUseKeys.insert(key).second) ++perUseEpoch;
}

BindlessResolution TextureService::take(const DeviceImageKeys::Key& key) {
    auto found = entries.find(key);
    Require(found != entries.end(), "the texture service dropped an entry it does not hold");
    auto resolution = std::move(found->second.resolution);
    entries.erase(found);
    permanentRefusals.erase(key);
    ++surfaceEpoch;
    if (perUseKeys.erase(key) != 0u) ++perUseEpoch;
    return resolution;
}

void TextureService::install(const DeviceImageKeys::Key& key, BindlessResolution resolution, Recorder& recorder) {
    if (entries.contains(key)) {
        discard(resolution, recorder);
        return;
    }
    place(key, std::move(resolution), recorder, recorder.OpenSerial());
    ++totals.created;
}

void TextureService::replace(const DeviceImageKeys::Key& key, Recorder& recorder, Lock& lock, const BindlessPrepared* early) {
    lock.unlock();
    const auto started = std::chrono::steady_clock::now();
    BindlessPrepared prepared;
    bool reused = false;
    if (early != nullptr) {
        prepared = *early;
        reused = resolver->RefreshGeneration(prepared) && prepared.mapping == early->mapping;
    }
    if (!reused) prepared = prepare(key);
    const auto prepareNanoseconds = Elapsed(started);
    BindlessResolution fresh;
    std::string refusal = prepared.refusal;
    const bool permanent = prepared.permanent;
    if (refusal.empty()) {
        try {
            fresh = settle(prepared);
        } catch (const std::runtime_error& error) {
            refusal = error.what();
            fresh = {};
        }
    }
    const auto commitNanoseconds = Elapsed(started) - prepareNanoseconds;
    lock.lock();
    totals.replacePrepareNanoseconds += prepareNanoseconds;
    totals.replaceCommitNanoseconds += commitNanoseconds;
    if (early != nullptr) ++(reused ? totals.earlyUsed : totals.earlyDropped);
    auto found = entries.find(key);
    if (found == entries.end()) {
        discard(fresh, recorder);
        return;
    }
    if (refusal.empty() && fresh.view == found->second.resolution.view && fresh.sampler == found->second.resolution.sampler && fresh.owner == found->second.resolution.owner && fresh.value == found->second.resolution.value) {
        auto& kept = found->second.resolution;
        kept.mapping = fresh.mapping;
        kept.generation = fresh.generation;
        kept.perUse = fresh.perUse;
        kept.dcc = fresh.dcc;
        if (!kept.perUse && perUseKeys.erase(key) != 0u) ++perUseEpoch;
        ++totals.replaceKept;
        return;
    }
    ++totals.replaceRewritten;
    const auto lastUsed = found->second.lastUsed;
    const bool wasPerUse = perUseKeys.contains(key);
    const auto epoch = perUseEpoch;
    const auto old = take(key);
    if (!refusal.empty()) {
        fresh = {};
        fresh.value.fault = refuse(key, refusal, permanent);
    }
    place(key, std::move(fresh), recorder, lastUsed);
    if (perUseKeys.contains(key) == wasPerUse) perUseEpoch = epoch;
    releaseResolution(old, recorder);
}

void TextureService::commitPrepared(std::vector<BindlessPrepared>& prepared, Recorder& recorder, Lock& lock) {
    for (auto& item : prepared) {
        if (entries.contains(item.key)) continue;
        lock.unlock();
        BindlessResolution resolution;
        std::string refusal = item.refusal;
        if (refusal.empty()) {
            try {
                resolution = settle(item);
            } catch (const std::runtime_error& error) {
                refusal = error.what();
                resolution = {};
            }
        }
        lock.lock();
        if (!refusal.empty()) {
            resolution = {};
            resolution.value.fault = refuse(item.key, refusal, item.permanent && refusal == item.refusal);
        }
        install(item.key, std::move(resolution), recorder);
    }
    prepared.clear();
}

void TextureService::commitTable(Tracked& tracked, Recorder& recorder, Lock& lock, std::size_t limit) {
    const auto started = std::chrono::steady_clock::now();
    while (!tracked.pending.empty() && limit != 0) {
        const auto count = std::min(limit, tracked.pending.size());
        std::vector<BindlessPrepared> batch(std::make_move_iterator(tracked.pending.end() - static_cast<std::ptrdiff_t>(count)), std::make_move_iterator(tracked.pending.end()));
        tracked.pending.resize(tracked.pending.size() - count);
        limit -= count;
        commitPrepared(batch, recorder, lock);
    }
    tracked.primerNanoseconds += Elapsed(started);
    if (!tracked.pending.empty() || tracked.state != TableState::Prepared) return;
    --preparedTables;
    tracked.state = TableState::Done;
    ++totals.primed;
    totals.primerNanoseconds += tracked.primerNanoseconds;
    changed.notify_all();
}

void TextureService::completeTable(Tracked& tracked, Recorder& recorder, Lock& lock) {
    if (tracked.state == TableState::Queued) {
        std::erase(queue, tracked.id);
        tracked.state = TableState::Reading;
        lock.unlock();
        readTable(tracked);
        lock.lock();
    }
    changed.wait(lock, [&] { return tracked.state != TableState::Reading; });
    if (tracked.state == TableState::Prepared) commitTable(tracked, recorder, lock, tracked.pending.size());
}

void TextureService::redecode(Tracked& tracked, Recorder& recorder, Lock& lock) {
    const auto& registration = tracked.registration;
    if (tracked.unmapped || tracked.pageGenerations.empty()) return;
    lock.unlock();
    memory->Collect(registration.base, static_cast<std::size_t>(tracked.span));
    const bool unchanged = memory->Unchanged(registration.base, static_cast<std::size_t>(tracked.span), tracked.oldest);
    if (unchanged) {
        lock.lock();
        return;
    }
    const auto end = registration.base + tracked.span;
    std::vector<std::pair<std::uint32_t, std::vector<std::uint32_t>>> rewritten;
    std::vector<std::uint64_t> generations = tracked.pageGenerations;
    std::uint64_t pagesChanged = 0;
    std::uint64_t recordsRead = 0;
    for (std::size_t page = 0; page < generations.size(); ++page) {
        const auto first = std::max(registration.base, tracked.firstPage + page * PageBytes);
        const auto last = std::min(end, tracked.firstPage + (page + 1u) * PageBytes);
        if (first >= last || memory->Unchanged(first, static_cast<std::size_t>(last - first), generations[page])) continue;
        ++pagesChanged;
        generations[page] = memory->Collect(first, static_cast<std::size_t>(last - first));
        const auto recordBytes = registration.dwords * 4u;
        const auto firstRecord = static_cast<std::uint32_t>(first - registration.base < recordBytes ? 0u : (first - registration.base - recordBytes) / registration.stride + 1u);
        for (auto record = firstRecord; record < registration.records; ++record) {
            const auto address = registration.base + static_cast<std::uint64_t>(record) * registration.stride;
            if (address >= last) break;
            if (address + recordBytes <= first) continue;
            std::vector<std::uint32_t> words(Abi::DescriptorWords, 0u);
            ++recordsRead;
            if (!memory->Read(address, std::span<std::uint32_t>(words).first(registration.dwords))) std::fill(words.begin(), words.end(), 0u);
            if (std::equal(words.begin(), words.end(), tracked.words.begin() + static_cast<std::ptrdiff_t>(record) * Abi::DescriptorWords)) continue;
            rewritten.emplace_back(record, std::move(words));
        }
    }
    lock.lock();
    tracked.pageGenerations = std::move(generations);
    tracked.oldest = *std::min_element(tracked.pageGenerations.begin(), tracked.pageGenerations.end());
    totals.pagesChanged += pagesChanged;
    totals.recordsRead += recordsRead;
    std::set<DeviceImageKeys::Key> wanted;
    if (!rewritten.empty()) tracked.perUseEpoch = ~std::uint64_t{0};
    for (auto& [record, words] : rewritten) {
        std::copy(words.begin(), words.end(), tracked.words.begin() + static_cast<std::ptrdiff_t>(record) * Abi::DescriptorWords);
        ++totals.recordsChanged;
        for (const auto& key : recordKeys(tracked, record)) {
            if (!entries.contains(key)) wanted.insert(key);
        }
    }
    if (wanted.empty()) return;
    std::vector<BindlessPrepared> prepared;
    lock.unlock();
    for (const auto& key : wanted) prepared.push_back(prepare(key));
    lock.lock();
    commitPrepared(prepared, recorder, lock);
}

void TextureService::reverify(Tracked& tracked, Recorder& recorder, Lock& lock) {
    tracked.evictionEpoch = evictionEpoch;
    std::set<DeviceImageKeys::Key> wanted;
    for (std::uint32_t record = 0; record < tracked.registration.records; ++record) {
        for (const auto& key : recordKeys(tracked, record)) {
            if (!entries.contains(key)) wanted.insert(key);
        }
    }
    if (wanted.empty()) return;
    std::vector<BindlessPrepared> prepared;
    lock.unlock();
    for (const auto& key : wanted) prepared.push_back(prepare(key));
    lock.lock();
    commitPrepared(prepared, recorder, lock);
}

void TextureService::revalidateServed(Tracked& tracked, Recorder& recorder, Lock& lock) {
    if (tracked.surfaceEpoch != surfaceEpoch) {
        tracked.surfaceKeys.clear();
        tracked.surfaces.clear();
        std::set<DeviceImageKeys::Key> seen;
        for (std::uint32_t record = 0; record < tracked.registration.records; ++record) {
            for (const auto& key : recordKeys(tracked, record)) {
                if (!seen.insert(key).second) continue;
                const auto found = entries.find(key);
                if (found == entries.end() || found->second.resolution.owner == nullptr || found->second.resolution.bytes == 0u) continue;
                tracked.surfaceKeys.push_back(key);
                tracked.surfaces.emplace_back(found->second.resolution.address, found->second.resolution.address + found->second.resolution.bytes);
            }
        }
        std::sort(tracked.surfaces.begin(), tracked.surfaces.end());
        tracked.surfaces.erase(std::unique(tracked.surfaces.begin(), tracked.surfaces.end()), tracked.surfaces.end());
        tracked.surfaceEpoch = surfaceEpoch;
    }
    if (tracked.surfaceKeys.empty()) return;
    const auto surfaces = tracked.surfaces;
    const auto keys = tracked.surfaceKeys;
    lock.unlock();
    const auto uncollected = collectSurfaces(surfaces);
    lock.lock();
    std::vector<std::pair<DeviceImageKeys::Key, BindlessStaleReason>> stale;
    for (const auto& key : keys) {
        const auto found = entries.find(key);
        if (found == entries.end() || found->second.resolution.owner == nullptr) continue;
        ++totals.servedChecked;
        if (found->second.resolution.bytes == 0u) continue;
        if (const auto reason = unproven(found->second, uncollected)) stale.emplace_back(key, *reason);
    }
    for (const auto& [key, reason] : stale) {
        if (!entries.contains(key)) continue;
        ++totals.servedStale;
        ++totals.servedStaleReasons[static_cast<std::size_t>(reason)];
        replace(key, recorder, lock);
    }
}

std::vector<DeviceImageMiss> TextureService::unresolved(std::span<const DeviceImageMiss> misses) const {
    std::vector<DeviceImageMiss> fresh;
    fresh.reserve(misses.size());
    for (const auto& miss : misses) {
        if (!entries.contains(miss.key)) fresh.push_back(miss);
    }
    return fresh;
}

void TextureService::resolveMisses(Recorder& recorder, Lock& lock) {
    changed.wait(lock, [&] { return !takingMisses; });
    lock.unlock();
    const auto misses = table.TakeMisses();
    lock.lock();
    const auto fresh = unresolved(misses);
    lock.unlock();
    std::vector<BindlessPrepared> prepared;
    for (const auto& miss : fresh) prepared.push_back(prepare(miss.key));
    lock.lock();
    totals.misses += misses.size();
    prepared.insert(prepared.end(), std::make_move_iterator(missPending.begin()), std::make_move_iterator(missPending.end()));
    missPending.clear();
    totals.missesResolved += prepared.size();
    commitPrepared(prepared, recorder, lock);
}

void TextureService::refreshPerUse(std::span<const std::uint64_t> served, Recorder& recorder, Lock& lock) {
    if (perUseKeys.empty()) return;
    std::set<DeviceImageKeys::Key> keys;
    for (const auto id : served) {
        auto found = tables.find(id);
        if (found == tables.end()) continue;
        auto& tracked = found->second;
        if (tracked.perUseEpoch != perUseEpoch) {
            tracked.perUse.clear();
            for (std::uint32_t record = 0; record < tracked.registration.records; ++record) {
                for (const auto& key : recordKeys(tracked, record)) {
                    if (perUseKeys.contains(key)) tracked.perUse.push_back(key);
                }
            }
            tracked.perUseEpoch = perUseEpoch;
        }
        keys.insert(tracked.perUse.begin(), tracked.perUse.end());
    }
    for (const auto& key : keys) {
        const auto found = entries.find(key);
        if (found == entries.end() || !found->second.resolution.perUse) continue;
        ++totals.refreshed;
        if (found->second.resolution.dcc) ++totals.dccRefreshed;
        replace(key, recorder, lock);
    }
}

std::uint64_t TextureService::currentBudget() {
    if (options.budgetSource) {
        if (const auto live = options.budgetSource(); live != 0) budgetBytes = live;
    }
    return budgetBytes;
}

bool TextureService::evictIdle(Recorder& recorder, std::size_t wanted, std::uint64_t idleBefore, std::uint64_t targetBytes) {
    std::set<DeviceImageKeys::Key> protectedKeys;
    for (const auto& [id, tracked] : tables) {
        if (tracked.lastUsed < idleBefore) continue;
        for (std::uint32_t record = 0; record < tracked.registration.records; ++record) {
            for (const auto& key : recordKeys(tracked, record)) protectedKeys.insert(key);
        }
    }
    std::vector<std::pair<std::uint64_t, DeviceImageKeys::Key>> idle;
    for (const auto& [key, entry] : entries) {
        if (entry.lastUsed >= idleBefore || protectedKeys.contains(key) || retiring.contains(key)) continue;
        idle.emplace_back(entry.lastUsed, key);
    }
    std::sort(idle.begin(), idle.end());
    std::uint64_t projected = pinnedBytes;
    std::map<const void*, std::uint32_t> dropping;
    std::size_t taken = 0;
    for (const auto& [used, key] : idle) {
        if (targetBytes != 0 ? projected <= targetBytes : taken >= wanted) break;
        retiring.insert(key);
        ++taken;
        ++totals.evicted;
        const auto& owner = entries.at(key).resolution.owner;
        if (owner == nullptr) continue;
        const auto found = owners.find(owner.get());
        if (found != owners.end() && ++dropping[owner.get()] == found->second.references) projected -= std::min(projected, found->second.bytes);
    }
    if (taken == 0) return false;
    retireNow(recorder);
    return true;
}

void TextureService::retireNow(Recorder& recorder) {
    if (retiring.empty()) return;
    const auto dropped = table.Retire([&](const DeviceImageKeys::Key& key, const DeviceImageValue&) { return retiring.contains(key); });
    static_cast<void>(dropped);
    for (const auto& key : retiring) {
        if (!entries.contains(key)) continue;
        releaseResolution(take(key), recorder);
        ++totals.retired;
    }
    retiring.clear();
    ++evictionEpoch;
}

void TextureService::checkMapping(Recorder& recorder) {
    const auto serial = memory->MappingSerial();
    if (serial == mappingSerial) return;
    mappingSerial = serial;
    for (auto it = tables.begin(); it != tables.end();) {
        auto& tracked = it->second;
        if (tracked.state == TableState::Done && !memory->Mapped(tracked.registration.base, static_cast<std::size_t>(tracked.span))) {
            ids.erase(tracked.registration);
            it = tables.erase(it);
            ++totals.unmapped;
            continue;
        }
        ++it;
    }
    for (const auto& [key, entry] : entries) {
        if (entry.value.fault != 0u) {
            if (permanentRefusals.contains(key)) ++totals.keptRefusals;
            else retiring.insert(key);
            continue;
        }
        if (entry.resolution.bytes == 0 || memory->Mapped(entry.resolution.address, static_cast<std::size_t>(entry.resolution.bytes))) continue;
        retiring.insert(key);
        ++totals.unmapped;
    }
    retireNow(recorder);
}

void TextureService::Serve(std::span<const std::uint64_t> served, Recorder& recorder) {
    Require(GuestMemory::GpuMutex().HeldByThisThread(), "the texture service publishes only under the GPU lock");
    const auto started = std::chrono::steady_clock::now();
    bool trySlot = false;
    std::vector<PassSampled> placedImages;
    Ranges placedRanges;
    {
        Lock lock(mutex);
        if (check.state == CheckState::Open) {
            const auto finishStarted = std::chrono::steady_clock::now();
            const std::lock_guard held(GuestMemory::GpuMutex());
            finishCheck(recorder, lock);
            ++totals.checksFinishedByUse;
            totals.checkUseNanoseconds += Elapsed(finishStarted);
        }
        const auto serial = recorder.OpenSerial();
        for (const auto id : served) {
            auto found = tables.find(id);
            Require(found != tables.end(), "the texture service was asked to serve a table it does not hold (unregistered or unmapped)");
            auto& tracked = found->second;
            tracked.lastUsed = serial;
            if (tracked.state != TableState::Done) {
                completeTable(tracked, recorder, lock);
            } else {
                redecode(tracked, recorder, lock);
                if (tracked.evictionEpoch != evictionEpoch) reverify(tracked, recorder, lock);
            }
            revalidateServed(tracked, recorder, lock);
        }
        resolveMisses(recorder, lock);
        refreshPerUse(served, recorder, lock);
        retireNow(recorder);
        ++totals.serves;
        trySlot = Recorder::KeepRenderPass() && recorder.HasPassSlot() && !placedKeys.empty();
        for (const auto& key : placedKeys) {
            if (!trySlot) break;
            const auto entry = entries.find(key);
            if (entry == entries.end()) continue;
            const auto image = resolver->ViewedImage(entry->second.resolution);
            if (!image.has_value()) {
                trySlot = false;
                break;
            }
            if (image->image != VK_NULL_HANDLE) placedImages.push_back(*image);
            if (entry->second.resolution.bytes != 0u) placedRanges.emplace_back(entry->second.resolution.address, entry->second.resolution.address + entry->second.resolution.bytes);
        }
        placedKeys.clear();
    }
    if (trySlot) {
        table.Publish(recorder, [&] {
            PassAccess access;
            access.reads = placedRanges;
            access.sampled = placedImages;
            return recorder.PassAllows(access);
        });
    } else {
        table.Publish(recorder);
    }
    std::lock_guard lock(mutex);
    totals.serveNanoseconds += Elapsed(started);
}

std::optional<std::vector<PassSampled>> TextureService::ServedImages(std::span<const std::uint64_t> ids) {
    std::lock_guard lock(mutex);
    std::vector<PassSampled> images;
    for (const auto id : ids) {
        const auto found = tables.find(id);
        if (found == tables.end()) return std::nullopt;
        const auto& tracked = found->second;
        if (tracked.state != TableState::Done || tracked.surfaceEpoch != surfaceEpoch || !tracked.perUse.empty() || tracked.unmapped) return std::nullopt;
        for (const auto& key : tracked.surfaceKeys) {
            const auto entry = entries.find(key);
            if (entry == entries.end()) continue;
            const auto image = resolver->ViewedImage(entry->second.resolution);
            if (!image.has_value()) return std::nullopt;
            if (image->image != VK_NULL_HANDLE && std::find(images.begin(), images.end(), *image) == images.end()) images.push_back(*image);
        }
    }
    return images;
}

std::uint64_t TextureService::PresentSerial(Recorder& recorder) {
    const auto counts = table.Totals();
    std::lock_guard lock(mutex);
    if (counts.rings == lastRings) return 0u;
    lastRings = counts.rings;
    recorder.Submit();
    return recorder.Submissions();
}

bool TextureService::provenBySerial(Entry& entry) {
    auto& resolution = entry.resolution;
    if (!options.asyncRevalidation || resolution.owner == nullptr || resolution.bytes == 0u) return false;
    const auto generation = resolver->SourceGeneration(resolution);
    if (generation == 0u || !memory->Unchanged(resolution.address, static_cast<std::size_t>(resolution.bytes), generation)) return false;
    resolution.generation = generation;
    ++totals.provenBySerial;
    return true;
}

TextureService::Ranges TextureService::surfaceRanges() const {
    Ranges ranges;
    ranges.reserve(entries.size());
    for (const auto& [key, entry] : entries) {
        if (entry.resolution.bytes != 0 && entry.resolution.owner != nullptr) ranges.emplace_back(entry.resolution.address, entry.resolution.address + entry.resolution.bytes);
    }
    std::sort(ranges.begin(), ranges.end());
    ranges.erase(std::unique(ranges.begin(), ranges.end()), ranges.end());
    return ranges;
}

TextureService::Ranges TextureService::collectSurfaces(const Ranges& surfaces) {
    Ranges uncollected;
    for (auto first = surfaces.begin(); first != surfaces.end();) {
        auto last = std::next(first);
        auto end = first->second;
        for (; last != surfaces.end() && last->first <= end; ++last) end = std::max(end, last->second);
        if (memory->Collect(first->first, static_cast<std::size_t>(end - first->first)) == 0u) {
            for (auto surface = first; surface != last; ++surface) {
                const bool alone = std::next(first) == last;
                if (alone || memory->Collect(surface->first, static_cast<std::size_t>(surface->second - surface->first)) == 0u) uncollected.push_back(*surface);
            }
        }
        first = last;
    }
    return uncollected;
}

std::optional<BindlessStaleReason> TextureService::staleness(const BindlessResolution& resolution, const Ranges& uncollected) {
    if (!resolver->Current(resolution)) return BindlessStaleReason::Released;
    if (resolution.bytes == 0u) return std::nullopt;
    const auto bytes = static_cast<std::size_t>(resolution.bytes);
    if (memory->MappingStamp(resolution.address, bytes) != resolution.mapping) return BindlessStaleReason::Remapped;
    if (std::binary_search(uncollected.begin(), uncollected.end(), std::make_pair(resolution.address, resolution.address + resolution.bytes))) return memory->Untracked(resolution.address, bytes);
    if (memory->Unchanged(resolution.address, bytes, resolution.generation)) return std::nullopt;
    return resolution.generation == 0u ? BindlessStaleReason::NoGeneration : BindlessStaleReason::Written;
}

std::optional<BindlessStaleReason> TextureService::unproven(Entry& entry, const Ranges& uncollected) {
    const auto reason = staleness(entry.resolution, uncollected);
    if ((reason == BindlessStaleReason::NoGeneration || reason == BindlessStaleReason::Written) && provenBySerial(entry)) return std::nullopt;
    return reason;
}

void TextureService::verifyRevalidation(std::span<const DeviceImageKeys::Key> keys, Recorder& recorder, Lock& lock) {
    const auto started = std::chrono::steady_clock::now();
    ++totals.verifyPasses;
    for (const auto& key : keys) {
        const auto found = entries.find(key);
        if (found == entries.end()) continue;
        const auto held = found->second;
        lock.unlock();
        auto prepared = prepare(key);
        BindlessResolution fresh;
        std::string refusal = prepared.refusal;
        if (refusal.empty()) {
            try {
                fresh = settle(prepared);
            } catch (const std::runtime_error& error) {
                refusal = error.what();
                fresh = {};
            }
        }
        lock.lock();
        ++totals.verifyChecked;
        discard(fresh, recorder);
        const auto& kept = held.resolution;
        char where[160];
        std::snprintf(where, sizeof(where), "the bindless entry for the surface at 0x%llx (0x%llx bytes, T# words %08x %08x)", static_cast<unsigned long long>(kept.address), static_cast<unsigned long long>(kept.bytes), key[0], key[1]);
        if (!refusal.empty()) {
            if (held.value.fault == 0u) throw std::runtime_error(std::string("AGC graphics: the asynchronous texture service kept ") + where + " live, but the locked re-check refuses it: " + refusal);
            continue;
        }
        if (held.value.fault != 0u) throw std::runtime_error(std::string("AGC graphics: the asynchronous texture service kept ") + where + " refused, but the locked re-check resolves it");
        if (fresh.view != kept.view || fresh.layout != kept.layout || fresh.sampler != kept.sampler || !(fresh.value == kept.value)) throw std::runtime_error(std::string("AGC graphics: the asynchronous texture service and the locked re-check disagree on the descriptor of ") + where + (fresh.view != kept.view ? " (image view)" : fresh.sampler != kept.sampler ? " (sampler)" : " (layout or mode)"));
        if (kept.view != VK_NULL_HANDLE) {
            const auto slot = imageSlots.find(kept.view);
            Require(slot != imageSlots.end() && slot->second.slot == held.value.slot && table.Heap().Live(DescriptorHeap::Array::SampledImages, held.value.slot), "the asynchronous texture service's slot map does not hold the live image slot of " + std::string(where));
        }
        if (kept.sampler != VK_NULL_HANDLE) {
            const auto slot = samplerSlots.find(kept.sampler);
            Require(slot != samplerSlots.end() && slot->second.slot == held.value.samplerSlot && table.Heap().Live(DescriptorHeap::Array::Samplers, held.value.samplerSlot), "the asynchronous texture service's slot map does not hold the live sampler slot of " + std::string(where));
        }
        const auto published = table.Find(key);
        Require(published.has_value() && *published == held.value, "the bindless key table does not hold the asynchronous texture service's value for " + std::string(where));
    }
    totals.verifyNanoseconds += Elapsed(started);
}

void TextureService::PrepareRevalidation() {
    const auto started = std::chrono::steady_clock::now();
    struct Candidate {
        DeviceImageKeys::Key key;
        std::uint64_t address = 0;
        std::uint64_t bytes = 0;
        std::uint64_t mapping = 0;
        std::uint64_t generation = 0;
    };
    std::vector<Candidate> candidates;
    {
        Lock lock(mutex);
        early.clear();
        candidates.reserve(entries.size());
        for (const auto& [key, entry] : entries) {
            if (entry.resolution.owner == nullptr || entry.resolution.bytes == 0) continue;
            candidates.push_back({key, entry.resolution.address, entry.resolution.bytes, entry.resolution.mapping, entry.resolution.generation});
        }
    }
    std::erase_if(candidates, [&](const Candidate& candidate) { return memory->MappingStamp(candidate.address, static_cast<std::size_t>(candidate.bytes)) == candidate.mapping && memory->Unchanged(candidate.address, static_cast<std::size_t>(candidate.bytes), candidate.generation); });
    std::vector<BindlessPrepared> prepared;
    prepared.reserve(candidates.size());
    for (const auto& candidate : candidates) {
        auto item = prepare(candidate.key);
        if (item.refusal.empty()) prepared.push_back(std::move(item));
    }
    Lock lock(mutex);
    early.clear();
    for (auto& item : prepared) {
        const auto key = item.key;
        early.insert_or_assign(key, std::move(item));
    }
    totals.earlyPrepared += early.size();
    totals.earlyNanoseconds += Elapsed(started);
}

void TextureService::openCheck(std::uint64_t checkedFrame, Recorder& recorder, Lock& lock) {
    const auto started = std::chrono::steady_clock::now();
    check = {};
    check.prepared = std::exchange(early, {});
    checkMapping(recorder);
    const auto surfaces = surfaceRanges();
    lock.unlock();
    const auto collectStarted = std::chrono::steady_clock::now();
    const auto uncollected = collectSurfaces(surfaces);
    const auto collectNanoseconds = Elapsed(collectStarted);
    lock.lock();
    totals.revalidateCollectNanoseconds += collectNanoseconds;
    check.verify = options.asyncRevalidation && options.verifyEvery != 0u && checkedFrame % options.verifyEvery == 0u;
    const auto checkStarted = std::chrono::steady_clock::now();
    for (auto& [key, entry] : entries) {
        if (entry.resolution.owner == nullptr) continue;
        ++totals.revalidated;
        const auto proven = totals.provenBySerial;
        const auto reason = unproven(entry, uncollected);
        if (check.verify && (reason.has_value() || totals.provenBySerial != proven)) check.lockedStale.push_back(key);
        if (reason.has_value()) check.stale.emplace_back(key, *reason);
    }
    totals.revalidateCheckNanoseconds += Elapsed(checkStarted);
    check.state = CheckState::Open;
    ++totals.checks;
    totals.revalidateNanoseconds += Elapsed(started);
}

void TextureService::finishCheck(Recorder& recorder, Lock& lock) {
    const auto started = std::chrono::steady_clock::now();
    auto open = std::exchange(check, {});
    check.state = CheckState::Finished;
    const bool unlocked = compares.Mode() != PresentCompareMode::Locked;
    struct NeutralThread {
        GuestMemory::CollectEpochSuspension epoch;
        Recorder::WriterScope writer{Recorder::UnknownWriter};
        Recorder::ReadOrder order = Recorder::ThreadReadOrder();
        NeutralThread() { Recorder::SetReadOrder({}); }
        ~NeutralThread() { Recorder::SetReadOrder(order); }
    };
    std::optional<NeutralThread> neutral;
    if (unlocked) neutral.emplace();
    if (open.job != nullptr) {
        lock.unlock();
        const auto waited = std::chrono::steady_clock::now();
        open.job->Wait();
        const auto waitNanoseconds = Elapsed(waited);
        lock.lock();
        totals.compareWaitNanoseconds += waitNanoseconds;
    }
    {
        struct Compared {
            PresentCompares& compares;
            Recorder& recorder;
            ~Compared() { compares.End(recorder); }
        };
        std::optional<Compared> compared;
        std::optional<GuestMemory::DigestCompareScope> source;
        if (unlocked || BindlessStatsRequested()) {
            compares.Use(open.job);
            compared.emplace(compares, recorder);
            source.emplace(&compares);
        }
        std::optional<DigestHelperScope> helpers;
        std::optional<SampledLookupPass> pass;
        if (!open.stale.empty()) {
            helpers.emplace(options.compareThreads);
            pass.emplace();
        }
        for (const auto& [key, reason] : open.stale) {
            if (!entries.contains(key)) continue;
            ++totals.stale;
            ++totals.staleReasons[static_cast<std::size_t>(reason)];
            const auto found = open.prepared.find(key);
            if (found == open.prepared.end()) {
                replace(key, recorder, lock);
                continue;
            }
            const auto item = std::move(found->second);
            open.prepared.erase(found);
            replace(key, recorder, lock, &item);
        }
        if (pass.has_value()) totals.sharedLookups += pass->Shared();
    }
    totals.compares = compares.Totals();
    totals.earlyDropped += open.prepared.size();
    totals.revalidateNanoseconds += Elapsed(started);
    if (open.verify) verifyRevalidation(open.lockedStale, recorder, lock);
}

bool TextureService::BeginPresentCheck(Recorder& recorder) {
    if (compares.Mode() == PresentCompareMode::Locked) return false;
    Require(GuestMemory::GpuMutex().HeldByThisThread(), "the texture service opens a present check only under the GPU lock");
    Lock lock(mutex);
    if (check.state == CheckState::Open) finishCheck(recorder, lock);
    openCheck(frame + 1u, recorder, lock);
    const auto started = std::chrono::steady_clock::now();
    std::vector<std::uint64_t> addresses;
    addresses.reserve(check.stale.size());
    for (const auto& [key, reason] : check.stale) addresses.push_back(entries.at(key).resolution.address);
    std::sort(addresses.begin(), addresses.end());
    check.job = compares.Begin(recorder, addresses);
    if (check.job != nullptr) ++totals.checksReleased;
    totals.revalidateNanoseconds += Elapsed(started);
    return check.job != nullptr;
}

void TextureService::RunPresentCompares() {
    std::shared_ptr<PresentCompares::Job> job;
    {
        std::lock_guard lock(mutex);
        job = check.job;
    }
    if (job == nullptr) return;
    const auto started = std::chrono::steady_clock::now();
    job->Run(options.compareThreads);
    const auto nanoseconds = Elapsed(started);
    std::lock_guard lock(mutex);
    totals.unlockedCompareNanoseconds += nanoseconds;
}

void TextureService::Revalidate(Recorder& recorder) {
    Lock lock(mutex);
    if (check.state == CheckState::None) openCheck(frame, recorder, lock);
    if (check.state == CheckState::Open) finishCheck(recorder, lock);
    check.state = CheckState::None;
    const auto started = std::chrono::steady_clock::now();
    const auto budget = currentBudget();
    if (budget != 0 && pinnedBytes > budget) {
        const auto open = recorder.OpenSerial();
        const auto idleBefore = open > options.idleSubmits ? open - options.idleSubmits : 0u;
        if (idleBefore != 0) evictIdle(recorder, 0u, idleBefore, budget / 4u * 3u);
    }
    retireNow(recorder);
    totals.revalidateNanoseconds += Elapsed(started);
}

void TextureService::AfterPresentWait(Recorder& recorder, std::uint64_t waitedNanoseconds) {
    {
        std::lock_guard lock(mutex);
        ++frame;
        if (waitedNanoseconds != 0) {
            ++totals.presentWaits;
            totals.presentWaitNanoseconds += waitedNanoseconds;
        }
    }
    Revalidate(recorder);
    table.ForgetReportedMisses();
    const auto started = std::chrono::steady_clock::now();
    Publish(recorder);
    std::lock_guard lock(mutex);
    totals.publishNanoseconds += Elapsed(started);
}

std::optional<DeviceImageValue> TextureService::Find(const DeviceImageKeys::Key& key) const {
    std::lock_guard lock(mutex);
    const auto found = entries.find(key);
    if (found == entries.end()) return std::nullopt;
    return found->second.value;
}

std::shared_ptr<void> TextureService::Owner(const DeviceImageKeys::Key& key) const {
    std::lock_guard lock(mutex);
    const auto found = entries.find(key);
    if (found == entries.end()) return nullptr;
    return found->second.resolution.owner;
}

std::optional<std::string> TextureService::Rejection(std::uint32_t fault) const {
    std::lock_guard lock(mutex);
    if (fault == 0u || fault > rejections.size()) return std::nullopt;
    return rejections[fault - 1u];
}

std::size_t TextureService::queueDepth() const {
    std::size_t depth = queue.size() + missPending.size();
    for (const auto& [id, tracked] : tables) depth += tracked.pending.size() + (tracked.state == TableState::Reading ? 1u : 0u);
    return depth;
}

void TextureService::hostBytes(Counts& counts) const {
    const auto vectorBytes = [](const auto& values) { return static_cast<std::uint64_t>(values.capacity() * sizeof(values[0])); };
    counts.tables = tables.size();
    counts.tableHostBytes = 0;
    for (const auto& [id, tracked] : tables) {
        counts.tableHostBytes += sizeof(tracked) + vectorBytes(tracked.words) + vectorBytes(tracked.pageGenerations) + vectorBytes(tracked.pending) + vectorBytes(tracked.surfaceKeys);
        counts.tableHostBytes += vectorBytes(tracked.surfaces) + vectorBytes(tracked.perUse) + 2u * vectorBytes(tracked.registration.uses);
    }
    counts.entryHostBytes = entries.size() * (sizeof(DeviceImageKeys::Key) + sizeof(Entry) + 2u * sizeof(void*)) + entries.bucket_count() * sizeof(void*);
    counts.rejections = rejections.size();
    counts.rejectionHostBytes = (rejectionIndex.size() + permanentRefusals.size()) * (sizeof(DeviceImageKeys::Key) + 4u * sizeof(void*));
    for (const auto& rejection : rejections) counts.rejectionHostBytes += sizeof(rejection) + rejection.capacity();
}

TextureService::Counts TextureService::Totals() const {
    std::lock_guard lock(mutex);
    auto counts = totals;
    counts.queued = queueDepth();
    counts.entries = entries.size();
    counts.imageSlots = imageSlots.size();
    counts.samplerSlots = samplerSlots.size();
    counts.pinnedBytes = pinnedBytes;
    counts.budgetBytes = budgetBytes;
    hostBytes(counts);
    return counts;
}

std::string TextureService::TakeFrameLine(std::uint64_t oldPathNanoseconds) {
    const auto ring = table.Totals();
    const auto now = Totals();
    std::lock_guard lock(mutex);
    const auto dropped = ring.dropped - lastDropped;
    lastDropped = ring.dropped;
    const auto records = ring.misses - lastRecords;
    lastRecords = ring.misses;
    const auto clears = ring.seenClears - lastSeenClears;
    lastSeenClears = ring.seenClears;
    const auto oldPath = oldPathNanoseconds - std::min(oldPathNanoseconds, reportedOldPath);
    reportedOldPath = oldPathNanoseconds;
    const auto delta = [](std::uint64_t current, std::uint64_t previous) { return static_cast<unsigned long long>(current - previous); };
    std::string refusals;
    for (std::size_t kind = 0; kind < RefusalKindNames.size(); ++kind) {
        refusals += kind == 0u ? "" : ", ";
        refusals += RefusalKindNames[kind];
        refusals += ' ';
        refusals += std::to_string(now.refusals[kind] - reported.refusals[kind]);
    }
    const auto reasons = [&](const auto& current, const auto& previous) {
        std::string listed;
        for (std::size_t reason = 0; reason < StaleReasonNames.size(); ++reason) {
            listed += reason == 0u ? "" : ", ";
            listed += StaleReasonNames[reason];
            listed += ' ';
            listed += std::to_string(current[reason] - previous[reason]);
        }
        return listed;
    };
    const auto staleReasons = reasons(now.staleReasons, reported.staleReasons);
    const auto servedReasons = reasons(now.servedStaleReasons, reported.servedStaleReasons);
    char text[4096];
    std::snprintf(text, sizeof(text), "[bindless] frame %llu: misses %llu (%llu dropped), created %llu, refused %llu, primed %llu tables (%llu records, %llu new keys, primer %.1f ms), re-decoded %llu pages (%llu records changed), served-checked %llu (%llu stale), queue %llu, revalidated %llu (%llu stale, %llu per-use, %llu dcc), retired %llu (%llu unmapped, %llu evicted, %llu full), serve %.1f ms over %llu calls, present wait %.1f ms, entries %llu, slots %llu+%llu, pinned %.1f MiB of a %llu MiB budget, old-path resolve %.1f ms, refusals (%s), kept refusals %llu, host: tables %llu (%.1f MiB), entries %.1f MiB, rejections %llu (%.1f MiB), miss ring: %llu records, %llu set clears; revalidate %.1f ms under the GPU lock (collect %.1f, check %.1f, prepare %.1f, commit %.1f), publish %.1f ms, early prepare %.1f ms off the lock (%llu prepared, %llu used, %llu dropped), replaced %llu (%llu kept, %llu re-written), proven by serial %llu, verify %llu passes (%llu entries, %.1f ms under the GPU lock), stale by reason (%s), served-stale by reason (%s), lookups shared by the present check %llu",
        static_cast<unsigned long long>(frame), delta(now.misses, reported.misses), static_cast<unsigned long long>(dropped), delta(now.created, reported.created), delta(now.refused, reported.refused), delta(now.primed, reported.primed), delta(now.primedRecords, reported.primedRecords), delta(now.primedKeys, reported.primedKeys), Milliseconds(now.primerNanoseconds - reported.primerNanoseconds), delta(now.pagesChanged, reported.pagesChanged), delta(now.recordsChanged, reported.recordsChanged), delta(now.servedChecked, reported.servedChecked), delta(now.servedStale, reported.servedStale), static_cast<unsigned long long>(now.queued), delta(now.revalidated, reported.revalidated), delta(now.stale, reported.stale), delta(now.refreshed, reported.refreshed), delta(now.dccRefreshed, reported.dccRefreshed), delta(now.retired, reported.retired), delta(now.unmapped, reported.unmapped), delta(now.evicted, reported.evicted), delta(now.fullEvictions, reported.fullEvictions), Milliseconds(now.serveNanoseconds - reported.serveNanoseconds), delta(now.serves, reported.serves), Milliseconds(now.presentWaitNanoseconds - reported.presentWaitNanoseconds), static_cast<unsigned long long>(now.entries), static_cast<unsigned long long>(now.imageSlots), static_cast<unsigned long long>(now.samplerSlots), static_cast<double>(now.pinnedBytes) / static_cast<double>(1u << 20u), static_cast<unsigned long long>(now.budgetBytes >> 20u), Milliseconds(oldPath), refusals.c_str(), delta(now.keptRefusals, reported.keptRefusals), static_cast<unsigned long long>(now.tables), static_cast<double>(now.tableHostBytes) / static_cast<double>(1u << 20u), static_cast<double>(now.entryHostBytes) / static_cast<double>(1u << 20u), static_cast<unsigned long long>(now.rejections), static_cast<double>(now.rejectionHostBytes) / static_cast<double>(1u << 20u), static_cast<unsigned long long>(records), static_cast<unsigned long long>(clears), Milliseconds(now.revalidateNanoseconds - reported.revalidateNanoseconds), Milliseconds(now.revalidateCollectNanoseconds - reported.revalidateCollectNanoseconds), Milliseconds(now.revalidateCheckNanoseconds - reported.revalidateCheckNanoseconds), Milliseconds(now.replacePrepareNanoseconds - reported.replacePrepareNanoseconds), Milliseconds(now.replaceCommitNanoseconds - reported.replaceCommitNanoseconds), Milliseconds(now.publishNanoseconds - reported.publishNanoseconds), Milliseconds(now.earlyNanoseconds - reported.earlyNanoseconds), delta(now.earlyPrepared, reported.earlyPrepared), delta(now.earlyUsed, reported.earlyUsed), delta(now.earlyDropped, reported.earlyDropped), delta(now.replaceKept + now.replaceRewritten, reported.replaceKept + reported.replaceRewritten), delta(now.replaceKept, reported.replaceKept), delta(now.replaceRewritten, reported.replaceRewritten), delta(now.provenBySerial, reported.provenBySerial), delta(now.verifyPasses, reported.verifyPasses), delta(now.verifyChecked, reported.verifyChecked), Milliseconds(now.verifyNanoseconds - reported.verifyNanoseconds), staleReasons.c_str(), servedReasons.c_str(), delta(now.sharedLookups, reported.sharedLookups));
    std::string line = text;
    const auto& compared = now.compares;
    const auto& comparedBefore = reported.compares;
    std::snprintf(text, sizeof(text), "; present checks %llu: snapshot compares under the GPU lock %llu (%.1f MiB, %.1f ms); GPU lock given up for %llu checks, %.1f ms comparing without it, %llu of them finished by a draw or dispatch (%.1f ms of its hold), %.1f ms waited for compares under it; compares made without it %llu, used %llu, %llu dropped for a driver write, %llu for other bytes, verified %llu (%llu mismatches)",
        delta(now.checks, reported.checks), delta(compared.locked, comparedBefore.locked), static_cast<double>(compared.lockedBytes - comparedBefore.lockedBytes) / static_cast<double>(1u << 20u), Milliseconds(compared.lockedNanoseconds - comparedBefore.lockedNanoseconds), delta(now.checksReleased, reported.checksReleased), Milliseconds(now.unlockedCompareNanoseconds - reported.unlockedCompareNanoseconds), delta(now.checksFinishedByUse, reported.checksFinishedByUse), Milliseconds(now.checkUseNanoseconds - reported.checkUseNanoseconds), Milliseconds(now.compareWaitNanoseconds - reported.compareWaitNanoseconds), delta(compared.made, comparedBefore.made), delta(compared.used, comparedBefore.used), delta(compared.written, comparedBefore.written), delta(compared.different, comparedBefore.different), delta(compared.verified, comparedBefore.verified), delta(compared.mismatched, comparedBefore.mismatched));
    line += text;
    reported = now;
    return line;
}

}
