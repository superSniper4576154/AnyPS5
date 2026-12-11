#include "prx/libSceAgcDriver/Execution/include/ProfileOutput.hpp"
#include "ThreadOwned.hpp"
#include "prx/libSceAgcDriver/Execution/include/CoalescingWorkers.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Queues/WorkerAffinity.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Dispatch/ComputeLookahead.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Draw/DrawPipeline.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Memory/DrawWriteRanges.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Shaders/ShaderRegistry.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Synchronization/DeferredLabels.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/Pm4.hpp"
#include "prx/libSceAgcDriver/Execution/include/VideoOutput.hpp"
#include "Optimization/ResourceProgram.hpp"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <thread>

namespace AgcDriver::DriverDetail {

std::map<std::size_t, Driver::ResolvedDispatch>& Driver::resolvedAhead() {
    static thread_local std::map<std::size_t, ResolvedDispatch>* resolved = nullptr;
    return ShaderRecompiler::ThreadOwned(resolved);
}

Driver::GroupCaptureStats& Driver::groupCaptureStats() {
    static thread_local GroupCaptureStats stats;
    return stats;
}

std::size_t& Driver::currentPacketOffset() {
    static thread_local std::size_t offset = 0;
    return offset;
}

bool& Driver::resolvingAhead() {
    static thread_local bool resolving = false;
    return resolving;
}

bool& Driver::speculatingAhead() {
    static thread_local bool speculating = false;
    return speculating;
}

bool& Driver::gateOpened() {
    static thread_local bool opened = false;
    return opened;
}

std::size_t& Driver::preparesLeft() {
    static thread_local std::size_t left = 0;
    return left;
}

std::uint64_t Driver::DispatchesAdoptedAhead() const {
    return dispatchesAdoptedAhead.load(std::memory_order_relaxed);
}

std::uint64_t Driver::DispatchesRejectedAhead() const {
    return dispatchesRejectedAhead.load(std::memory_order_relaxed);
}

void Driver::SetAheadAdoptHook(void (*hook)()) {
    aheadAdoptHook.store(hook, std::memory_order_release);
}

struct Driver::AheadMail {
    std::mutex mutex;
    std::map<std::size_t, ResolvedDispatch> parked;
    std::set<std::size_t> published;
    std::uint64_t serial = 0;
    std::atomic<std::size_t> count{0};
    std::size_t previewedUntil = 0;
};

namespace {

struct AsyncSpeculation {
    ComputeLookahead::Progress progress;
    ComputeLookahead::SubmissionState state;
    std::shared_ptr<CoalescingWorkers::Lane> lane;
    std::shared_ptr<CoalescingWorkers::Lane> groupLane;
    std::shared_ptr<const Submission> view;
    std::shared_ptr<Driver::AheadMail> mail = std::make_shared<Driver::AheadMail>();
};

std::atomic<CoalescingWorkers*>& LookaheadWorkersSlot() {
    static std::atomic<CoalescingWorkers*> slot{nullptr};
    return slot;
}

CoalescingWorkers& LookaheadWorkers() {
    static std::once_flag once;
    std::call_once(once, [] {
        LookaheadWorkersSlot().store(new CoalescingWorkers(ComputeLookahead::AsyncThreads(), [] { NameDriverThread("lookahead"); }), std::memory_order_release);
    });
    return *LookaheadWorkersSlot().load(std::memory_order_acquire);
}

std::atomic<CoalescingWorkers*>& GroupWorkersSlot() {
    static std::atomic<CoalescingWorkers*> slot{nullptr};
    return slot;
}

CoalescingWorkers& GroupWorkers() {
    static std::once_flag once;
    std::call_once(once, [] {
        GroupWorkersSlot().store(new CoalescingWorkers(ComputeLookahead::AsyncGroupThreads(), [] { NameDriverThread("group-ahead"); }), std::memory_order_release);
    });
    return *GroupWorkersSlot().load(std::memory_order_acquire);
}

std::shared_ptr<AsyncSpeculation>& AsyncSlot() {
    static thread_local std::shared_ptr<AsyncSpeculation>* slot = nullptr;
    return ShaderRecompiler::ThreadOwned(slot);
}

std::shared_ptr<AsyncSpeculation> EnsureAsync(bool scans, bool group) {
    auto& slot = AsyncSlot();
    if (slot == nullptr) slot = std::make_shared<AsyncSpeculation>();
    if (scans && slot->lane == nullptr) slot->lane = LookaheadWorkers().MakeLane();
    if (group && slot->groupLane == nullptr) slot->groupLane = GroupWorkers().MakeLane();
    return slot;
}

std::shared_ptr<const Submission> ViewOf(AsyncSpeculation& async, const Submission& submission) {
    if (async.view == nullptr || async.view->serial != submission.serial || async.view->queue != submission.queue || async.view->commands.size() != submission.commands.size()) {
        auto copy = std::make_shared<Submission>();
        copy->serial = submission.serial;
        copy->queue = submission.queue;
        copy->commands = submission.commands;
        copy->shaders = submission.shaders;
        copy->registerLists = submission.registerLists;
        async.view = std::move(copy);
    }
    return async.view;
}

constexpr std::size_t GateScan = 0;
constexpr std::size_t Rescan = 1;
constexpr std::size_t GroupRun = 0;
constexpr std::size_t MailLimit = 4096;

void ClearAheadMail() {
    const auto& slot = AsyncSlot();
    if (slot == nullptr) return;
    auto& mail = *slot->mail;
    std::lock_guard lock(mail.mutex);
    mail.parked.clear();
    mail.published.clear();
    mail.serial = 0;
    mail.previewedUntil = 0;
    mail.count.store(0, std::memory_order_release);
}

}

namespace {

std::size_t& PreviewedUntil() {
    static thread_local std::size_t until = 0;
    return until;
}

}

void Driver::clearResolvedAhead() {
    PreviewedUntil() = 0;
    ClearAheadMail();
    auto& resolved = resolvedAhead();
    if (resolved.empty()) return;
    groupCaptureStats().stale += resolved.size();
    resolved.clear();
}

namespace {

struct RunLabel {
    std::uint64_t address;
    std::size_t size;
    std::uint64_t value;
};

bool InCode(const ShaderRecompiler::MemoryRegion& region, const std::shared_ptr<const ShaderSnapshot>& code) {
    if (code == nullptr) return false;
    if (region.guestAddress >= code->codeAddress && region.guestAddress < code->codeAddress + code->code.size() * sizeof(std::uint32_t)) return true;
    return !code->header.empty() && region.guestAddress >= code->headerAddress && region.guestAddress < code->headerAddress + code->header.size();
}

bool OverlapsRange(std::span<const ShaderRecompiler::MemoryRegion> regions, const std::vector<std::pair<std::uint64_t, std::uint64_t>>& ranges, const std::shared_ptr<const ShaderSnapshot>& code, const PreparedShaderState::UserDataLink* linking) {
    for (const auto& region : regions) {
        if (InCode(region, code) && (linking == nullptr || !linking->Overlaps(region.guestAddress, region.bytes.size()))) continue;
        for (const auto& [begin, end] : ranges) {
            if (begin < region.guestAddress + region.bytes.size() && region.guestAddress < end) return true;
        }
    }
    return false;
}

bool WrittenByRun(std::span<const std::uint32_t> wait, const std::vector<RunLabel>& labels) {
    const std::uint64_t awaited = wait[2] | (static_cast<std::uint64_t>(wait[3]) << 32u);
    const auto bytes = Pm4::WaitAwaitedBytes(wait);
    for (auto it = labels.rbegin(); it != labels.rend(); ++it) {
        if (it->address != awaited || it->size < bytes) continue;
        return Pm4::WaitComparesValue(wait, bytes == 8 ? it->value : (it->value & 0xffffffffu));
    }
    return false;
}

void NoteLabel(std::vector<RunLabel>& labels, std::uint64_t address, std::span<const std::byte> bytes) {
    if (bytes.size() != 4 && bytes.size() != 8) return;
    std::uint64_t value = 0;
    std::memcpy(&value, bytes.data(), bytes.size());
    labels.push_back({address, bytes.size(), value});
}

bool OverlapsLabel(std::span<const ShaderRecompiler::MemoryRegion> regions, const std::vector<RunLabel>& labels) {
    for (const auto& label : labels) {
        for (const auto& region : regions) {
            if (label.address < region.guestAddress + region.bytes.size() && region.guestAddress < label.address + label.size) return true;
        }
    }
    return false;
}

}

void Driver::resolveGroupAhead(const Submission& submission, const QueueState& live, std::size_t from) {
    static const bool allQueues = std::getenv("APS5_GROUP_CAPTURE_ALL_QUEUES") != nullptr;
    if (!allQueues && submission.queue == 0) {
        speculateComputeAhead(submission, live, from, false);
        return;
    }
    if (ComputeLookahead::AsyncGroupThreads() != 0 && device.Load() != nullptr && submission.shaders != nullptr && from < submission.commands.size() && resolveGroupAheadAsync(submission, live, from)) {
        speculateComputeAhead(submission, live, from, false);
        return;
    }
    if (runGroupAhead(submission, live, from, nullptr, nullptr, nullptr)) speculateComputeAhead(submission, live, from, false);
}

bool Driver::runGroupAhead(const Submission& submission, const QueueState& live, std::size_t from, AheadMail* mail, ComputeLookahead::Progress* progress, const DeferredLabels* labelSeed) {
    const auto begin = std::chrono::steady_clock::now();
    if (mail == nullptr && submission.queue == 0 && DrawPipeline::Depth() != 0 && DrawPipeline::Queue0().Busy()) DrawPipeline::Queue0().Drain(DrawPipeline::DrainReason::Packet, (submission.commands[from] >> 8u) & 0xffu, "group_ahead");
    auto& resolved = resolvedAhead();
    const auto localDevice = device.Load();
    if (localDevice == nullptr) return false;
    if (mail == nullptr && resolved.contains(from)) return false;
    struct Cleanup {
        std::map<std::size_t, ResolvedDispatch>* map;
        ~Cleanup() {
            if (map != nullptr) map->clear();
        }
    } cleanup{mail != nullptr ? &resolved : nullptr};
    const auto published = [&](std::size_t offset) {
        if (mail == nullptr) return resolved.contains(offset);
        std::lock_guard lock(mail->mutex);
        return mail->published.contains(offset);
    };
    if (mail != nullptr && published(from)) return false;
    auto& stats = groupCaptureStats();
    ++stats.runs;
    QueueState scratch = live;
    std::vector<RunLabel> labels;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> writes;
    for (const auto& label : (labelSeed != nullptr ? *labelSeed : deferredLabels()).labels) NoteLabel(labels, label.address, std::span<const std::byte>(label.bytes).first(label.size));
    struct Resolving {
        std::size_t offset;
        explicit Resolving(std::size_t prepares) : offset(currentPacketOffset()) {
            resolvingAhead() = true;
            preparesLeft() = prepares;
        }
        ~Resolving() {
            resolvingAhead() = false;
            preparesLeft() = 0;
            currentPacketOffset() = offset;
        }
    } resolving(mail != nullptr ? prepareAheadLimit() : 0);
    const auto& commands = submission.commands;
    std::size_t previewed = 0;
    if (mail != nullptr) {
        std::lock_guard lock(mail->mutex);
        previewed = mail->previewedUntil;
    } else {
        previewed = PreviewedUntil();
    }
    if (submission.shaders != nullptr && from >= previewed) {
        bool hasFurtherDispatch = false;
        std::size_t limit = from < commands.size() ? from + Pm4::PacketWords(commands[from]) : commands.size();
        while (limit < commands.size()) {
            const auto header = commands[limit];
            if (Pm4::FillerPacket(header)) {
                ++limit;
                continue;
            }
            const auto count = Pm4::PacketWords(header);
            if (limit + count > commands.size()) break;
            const auto opcode = (header >> 8u) & 0xffu;
            if (header == FlipPacketHeader || header == RenderingWaitPacketHeader || opcode == 0x22 || opcode == 0x3f || opcode == 0x3c || opcode == 0x93) break;
            if (opcode == 0x15 || opcode == 0x16) hasFurtherDispatch = true;
            limit += count;
        }
        if (mail != nullptr) {
            std::lock_guard lock(mail->mutex);
            mail->previewedUntil = limit;
        } else {
            PreviewedUntil() = limit;
        }
        if (hasFurtherDispatch) {
            static thread_local QueueState* previewSlot = nullptr;
            auto& preview = ShaderRecompiler::ThreadOwned(previewSlot);
            preview.shader = live.shader;
            preview.predication = live.predication;
            std::vector<PreparedShaders*> pendingShaders;
            std::vector<PreparedShaders*> submittedShaders;
            std::size_t scan = from;
            while (scan < limit) {
                const auto header = commands[scan];
                if (Pm4::FillerPacket(header)) {
                    ++scan;
                    continue;
                }
                const auto count = Pm4::PacketWords(header);
                if (scan + count > limit) break;
                const auto packet = std::span(commands).subspan(scan, count);
                const auto opcode = (header >> 8u) & 0xffu;
                const auto next = scan + count;
                if (opcode == 0x45 && ((packet[1] >> 8u) & 3u) == 0) break;
                if (opcode == 0x15 || opcode == 0x16) {
                    if (count < (opcode == 0x15 ? 5u : 3u)) break;
                    if (scan > from) {
                        const auto low = preview.shader.find(0x20c);
                        const auto high = preview.shader.find(0x20d);
                        if (low != preview.shader.end() && high != preview.shader.end()) {
                            const auto address = (static_cast<std::uint64_t>(low->second) << 8u) | (static_cast<std::uint64_t>(high->second & 0xffu) << 40u);
                            if (auto registered = RegisteredProgram(*submission.shaders, address, {0}); registered != nullptr && registered->type == 0) {
                                bool isPending = false;
                                bool isEmpty = false;
                                {
                                    std::lock_guard lock(registered->prepared->mutex);
                                    isPending = registered->prepared->pending;
                                    isEmpty = registered->prepared->entries.empty();
                                }
                                if (isPending) {
                                    if (std::ranges::find(pendingShaders, registered->prepared.get()) == pendingShaders.end()) {
                                        pendingShaders.push_back(registered->prepared.get());
                                    }
                                } else if (isEmpty && std::ranges::find(submittedShaders, registered->prepared.get()) == submittedShaders.end()) {
                                    const auto codeOffset = static_cast<std::size_t>((address - registered->codeAddress) / sizeof(std::uint32_t));
                                    if (codeOffset < registered->code.size()) {
                                        try {
                                            auto compute = Graphics::DecodeComputeStageInfo(preview.shader, registered->header);
                                            submittedShaders.push_back(registered->prepared.get());
                                            const auto rsrc2 = preview.shader.find(0x213);
                                            const auto userCount = rsrc2 != preview.shader.end() ? ((rsrc2->second >> 1u) & 0x1fu) : 0u;
                                            std::vector<std::uint32_t> userData(userCount, 0u);
                                            for (std::uint32_t i = 0; i < userCount; ++i) {
                                                if (const auto reg = preview.shader.find(0x240u + i); reg != preview.shader.end()) userData[i] = reg->second;
                                            }
                                            const auto wave = (packet.back() & 0x8000u) != 0 ? 32u : 64u;
                                            SubmitRegistrationPreparation([registered, localDevice, address, codeOffset, wave, compute, userData = std::move(userData), state = preview.shader]() mutable {
                                                std::vector<ShaderRecompiler::MemoryRegion> memory{{registered->codeAddress, std::as_bytes(std::span(registered->code))}};
                                                if (!registered->header.empty()) memory.push_back({registered->headerAddress, registered->header});
                                                ShaderRecompiler::RecompileRequest request{
                                                    {ShaderRecompiler::ShaderStage::Compute, address, std::span(registered->code).subspan(codeOffset), registered->headerAddress, registered->header},
                                                    {wave, 0, userData, compute, std::nullopt, std::nullopt, memory, DispatchFloatMode(*registered, state)},
                                                    localDevice->ComputeTarget(wave, address, std::span(registered->code).subspan(codeOffset)),
                                                    {0, 0, 0, 128}
                                                };
                                                try { static_cast<void>(InvocationFor(*registered, codeOffset, request)); } catch (const std::exception&) {}
                                            }, registered->prepared.get());
                                        } catch (const std::exception&) {}
                                    }
                                }
                            }
                        }
                    }
                    Pm4::NoteDispatchRegisters(packet, preview);
                } else if (Pm4::IndirectRegisterOpcode(opcode)) {
                    const auto* found = submission.registerLists.find(scan);
                    if (count != 5 || found == nullptr || found->size() != static_cast<std::size_t>(packet[4]) * 2 || !Pm4::IndirectRegistersValid(*found)) break;
                    Pm4::ExecuteIndirectRegisters(packet, *found, preview);
                } else if (!Pm4::AccessesMemory(header) && opcode != 0x3c && opcode != 0x93 && opcode != 0x37 && opcode != 0x42 && opcode != 0x46 && opcode != 0x49 && opcode != 0x58) {
                    try {
                        Pm4::Execute(packet, preview);
                    } catch (const std::exception&) {
                        break;
                    }
                }
                scan = next;
            }
            for (auto it = pendingShaders.rbegin(); it != pendingShaders.rend(); ++it) {
                PrioritizeRegistrationPreparation(**it);
            }
        }
    }
    for (std::size_t cursor = from; cursor < commands.size();) {
        const auto header = commands[cursor];
        if (Pm4::FillerPacket(header)) {
            ++cursor;
            continue;
        }
        const auto count = Pm4::PacketWords(header);
        if (cursor + count > commands.size()) break;
        const auto packet = std::span(commands).subspan(cursor, count);
        const auto opcode = (header >> 8u) & 0xffu;
        const auto next = cursor + count;
        if (header == FlipPacketHeader || header == RenderingWaitPacketHeader || opcode == 0x22 || (Pm4::Predicated(header) && scratch.predication.operation != 0)) break;
        if (opcode == 0x3c || opcode == 0x93) {
            if (!Pm4::WaitSatisfiedUnchecked(packet) && !WrittenByRun(packet, labels)) break;
        } else if (opcode == 0x15 || opcode == 0x16) {
            if (count < (opcode == 0x15 ? 5u : 3u) || published(cursor)) break;
            if (mail != nullptr) {
                if (progress->serial.load(std::memory_order_acquire) != submission.serial || mail->count.load(std::memory_order_acquire) >= MailLimit) break;
                if (cursor <= progress->executing.load(std::memory_order_acquire)) {
                    Pm4::NoteDispatchRegisters(packet, scratch);
                    cursor = next;
                    continue;
                }
            }
            if (opcode == 0x16) {
                std::uint64_t arguments = 0;
                try {
                    arguments = Pm4::DispatchArgumentAddress(packet, scratch);
                } catch (const std::exception&) {
                    break;
                }
                const auto argumentsEnd = arguments + 3u * sizeof(std::uint32_t);
                const bool written = std::any_of(writes.begin(), writes.end(), [&](const auto& range) { return range.first < argumentsEnd && arguments < range.second; })
                    || std::any_of(labels.begin(), labels.end(), [&](const RunLabel& label) { return label.address < argumentsEnd && arguments < label.address + label.size; });
                if (written && indirectArgumentsPath(packet, arguments) != IndirectGpu) {
                    ++stats.writtenBefore;
                    break;
                }
            }
            currentPacketOffset() = cursor;
            try {
                if (opcode == 0x15) dispatch(scratch, packet, submission);
                else dispatchIndirect(scratch, packet, submission);
                Pm4::NoteDispatchRegisters(packet, scratch);
            } catch (const std::exception&) {
                ++stats.failures;
                break;
            }
            if (const auto found = resolved.find(cursor); found != resolved.end()) {
                if (OverlapsLabel(found->second.captured, labels)) {
                    resolved.erase(found);
                    ++stats.labelOverlaps;
                    break;
                }
                const auto* linking = found->second.linking != nullptr ? found->second.linking.get() : found->second.keepVariant != nullptr ? found->second.keepVariant->linking.get() : nullptr;
                if (OverlapsRange(found->second.captured, writes, found->second.registeredShader, linking)) {
                    resolved.erase(found);
                    ++stats.writtenBefore;
                    break;
                }
                if (found->second.compiledResult == nullptr) {
                    ++stats.unknownWrites;
                    break;
                }
                if (!found->second.cached && found->second.registeredShader != nullptr) {
                    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
                    const auto& snapshot = *found->second.registeredShader;
                    std::vector<ShaderRecompiler::MemoryRegion> memory{{snapshot.codeAddress, std::as_bytes(std::span(snapshot.code))}};
                    if (!snapshot.header.empty()) memory.push_back({snapshot.headerAddress, snapshot.header});
                    auto lap = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    std::array<double, DriverPhaseCount> phaseMs{};
                    auto phaseLap = lap;
                    DispatchPhaseTiming phaseTiming{profile, lap, phaseMs, phaseLap};
                    insertDispatch(found->second.address, found->second.key, found->second.noDispatchCache, profile, found->second.registeredShader, found->second.forgetAtCapture, memory, found->second.shaderMemory, found->second.captured, found->second.capture, found->second.compiledResult, found->second.missedEntry, found->second.missedDiffering, found->second.attachVariant, phaseTiming, found->second.linking);
                }
                bool bounded = false;
                const auto itemWrites = DispatchWriteRanges(*found->second.compiledResult, bounded);
                if (!bounded) {
                    ++stats.unknownWrites;
                    break;
                }
                writes.insert(writes.end(), itemWrites.begin(), itemWrites.end());
                if (mail != nullptr) {
                    std::lock_guard lock(mail->mutex);
                    if (mail->serial != submission.serial || progress->serial.load(std::memory_order_acquire) != submission.serial) break;
                    mail->parked.insert_or_assign(cursor, std::move(found->second));
                    mail->published.insert(cursor);
                    mail->count.store(mail->parked.size(), std::memory_order_release);
                    resolved.erase(found);
                }
            } else {
                ++stats.unknownWrites;
                break;
            }
        } else if (opcode == 0x37 || opcode == 0x49) {
            const auto label = Pm4::DecodeLabelWrite(packet);
            if (!label) break;
            NoteLabel(labels, label->address, label->Bytes());
            writes.emplace_back(label->address, label->address + label->Bytes().size());
        } else if (opcode != 0x3f && opcode != 0x42 && opcode != 0x46 && opcode != 0x58) {
            if (Pm4::AccessesMemory(header)) break;
            try {
                Pm4::Execute(packet, scratch);
            } catch (const std::exception&) {
                break;
            }
        }
        cursor = next;
    }
    const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    stats.resolveMs += ms;
    stats.resolveMaxMs = std::max(stats.resolveMaxMs, ms);
    reportGroupCapture(submission.queue);
    return true;
}

namespace {

ComputeLookahead::SubmissionState& Speculation() {
    static thread_local ComputeLookahead::SubmissionState* state = nullptr;
    return ShaderRecompiler::ThreadOwned(state);
}

bool AnyWorthResolving(const Submission& submission, const QueueState& live, std::size_t from, const ComputeLookahead::SubmissionState& state) {
    std::optional<std::uint32_t> low;
    std::optional<std::uint32_t> high;
    if (const auto found = live.shader.find(0x20c); found != live.shader.end()) low = found->second;
    if (const auto found = live.shader.find(0x20d); found != live.shader.end()) high = found->second;
    const auto note = [&](std::uint32_t offset, std::uint32_t value) {
        if (offset == 0x20c) low = value;
        else if (offset == 0x20d) high = value;
    };
    std::uint64_t lastAddress = 0;
    bool lastWorth = false;
    const auto& commands = submission.commands;
    for (std::size_t cursor = from; cursor < commands.size();) {
        const auto header = commands[cursor];
        if (Pm4::FillerPacket(header)) {
            ++cursor;
            continue;
        }
        const auto count = Pm4::PacketWords(header);
        if (cursor + count > commands.size()) break;
        const auto opcode = (header >> 8u) & 0xffu;
        if (opcode == 0x76 && count >= 3) {
            const auto first = commands[cursor + 1] & ~0x70000000u;
            for (std::size_t index = 2; index < count; ++index) note(first + static_cast<std::uint32_t>(index - 2), commands[cursor + index]);
        } else if (opcode == 0x63) {
            if (const auto* found = submission.registerLists.find(cursor); found != nullptr) {
                for (std::size_t index = 0; index + 1 < found->size(); index += 2) note((*found)[index] & ~0x70000000u, (*found)[index + 1]);
            }
        } else if ((opcode == 0x15 || opcode == 0x16) && low && high && !state.attempted.contains(cursor)) {
            const auto address = (static_cast<std::uint64_t>(*low) << 8u) | (static_cast<std::uint64_t>(*high & 0xffu) << 40u);
            if (address != lastAddress) {
                lastAddress = address;
                lastWorth = ComputeLookahead::WorthResolving(address);
            }
            if (lastWorth) return true;
        }
        cursor += count;
    }
    return false;
}

}

void Driver::speculateComputeAhead(const Submission& submission, const QueueState& live, std::size_t from, bool again) {
    ComputeLookahead::LogReason(0, submission.queue, submission.serial, from);
    if (!ComputeLookahead::Enabled()) return ComputeLookahead::LogReason(1, submission.queue, submission.serial, from);
    if (submission.shaders == nullptr) return ComputeLookahead::LogReason(2, submission.queue, submission.serial, from);
    if (from >= submission.commands.size()) return ComputeLookahead::LogReason(3, submission.queue, submission.serial, from);
    if (device.Load() == nullptr) return ComputeLookahead::LogReason(4, submission.queue, submission.serial, from);
    if (ComputeLookahead::AsyncThreads() != 0 && speculateAsync(submission, live, from, again)) return;
    auto& state = Speculation();
    if (!state.started || state.serial != submission.serial || state.queue != submission.queue) {
        state = ComputeLookahead::SubmissionState{};
        state.started = true;
        state.serial = submission.serial;
        state.queue = submission.queue;
    }
    const auto now = std::chrono::steady_clock::now();
    if (again) {
        state.scans = 0;
        state.retryAt = {};
        state.attempted.erase(state.attempted.lower_bound(from), state.attempted.end());
    }
    if (state.scans >= ComputeLookahead::ScansPerSubmission) return ComputeLookahead::LogReason(5, submission.queue, submission.serial, from);
    if (!ComputeLookahead::ReadyToScan(state, now)) return ComputeLookahead::LogReason(7, submission.queue, submission.serial, from);
    if (!AnyWorthResolving(submission, live, from, state)) return ComputeLookahead::LogReason(6, submission.queue, submission.serial, from);
    ++state.scans;
    if (again) {
        const auto outcome = speculateScan(submission, live, from, state, true, ComputeLookahead::ScanDeadline(now));
        if (outcome == ScanOutcome::Pending && !ComputeLookahead::Blocking()) ComputeLookahead::SettleScan(state, outcome, std::chrono::steady_clock::now());
        return;
    }
    if (!ComputeLookahead::Blocking()) {
        const auto outcome = speculateScan(submission, live, from, state, false, ComputeLookahead::ScanDeadline(now));
        ComputeLookahead::SettleScan(state, outcome, std::chrono::steady_clock::now());
        return;
    }
    const auto deadline = now + ComputeLookahead::MaximumWait();
    for (;;) {
        const auto outcome = speculateScan(submission, live, from, state, false, ComputeLookahead::ScanDeadline(now));
        if (outcome == ScanOutcome::Done) {
            state.scans = ComputeLookahead::ScansPerSubmission;
            return;
        }
        if (outcome == ScanOutcome::Pending) {
            if (std::chrono::steady_clock::now() >= deadline) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(FastDispatchPrologue() ? 2 : 100));
        }
    }
}


void Driver::StopAsyncLookahead() {
    if (auto* workers = LookaheadWorkersSlot().load(std::memory_order_acquire)) workers->Stop();
    if (auto* workers = GroupWorkersSlot().load(std::memory_order_acquire)) workers->Stop();
}

void Driver::noteSpeculationProgress(std::uint32_t queue, std::uint64_t serial, std::size_t cursor) {
    const auto& slot = AsyncSlot();
    if (slot == nullptr) return;
    slot->progress.executing.store(cursor, std::memory_order_release);
    slot->progress.serial.store(serial, std::memory_order_release);
    importAheadMail(queue, serial, cursor);
}

void Driver::importAheadMail(std::uint32_t queue, std::uint64_t serial, std::size_t cursor) {
    const auto& slot = AsyncSlot();
    if (slot == nullptr) return;
    auto& mail = *slot->mail;
    if (mail.count.load(std::memory_order_acquire) != 0) {
        std::lock_guard lock(mail.mutex);
        if (mail.serial == serial) {
            auto& local = resolvedAhead();
            for (auto& [offset, entry] : mail.parked) {
                if (offset >= cursor) local.insert_or_assign(offset, std::move(entry));
            }
        }
        mail.parked.clear();
        mail.count.store(0, std::memory_order_release);
    }
    reportGroupCapture(queue);
}

bool Driver::resolveGroupAheadAsync(const Submission& submission, const QueueState& live, std::size_t from) {
    const auto async = EnsureAsync(false, true);
    auto& mail = *async->mail;
    if (async->progress.serial.load(std::memory_order_acquire) != submission.serial) {
        async->progress.executing.store(from, std::memory_order_release);
        async->progress.serial.store(submission.serial, std::memory_order_release);
    }
    {
        std::lock_guard lock(mail.mutex);
        if (mail.serial != submission.serial) {
            mail.parked.clear();
            mail.published.clear();
            mail.count.store(0, std::memory_order_release);
            mail.serial = submission.serial;
            mail.previewedUntil = 0;
        }
        if (mail.published.contains(from)) return true;
    }
    if (resolvedAhead().contains(from)) return true;
    auto view = ViewOf(*async, submission);
    DeferredLabels seed = deferredLabels();
    GroupWorkers().Post(async->groupLane, GroupRun, [this, async, view = std::move(view), live, from, seed = std::move(seed)]() -> CoalescingWorkers::Step {
        if (device.Load() == nullptr || async->progress.serial.load(std::memory_order_acquire) != view->serial) return {};
        GuestMemory::TagGpuLockThread(view->queue);
        GuestMemory::SetCurrentPacket(0x15, view->queue);
        runGroupAhead(*view, live, from, async->mail.get(), &async->progress, &seed);
        return {};
    });
    return true;
}

bool Driver::speculateAsync(const Submission& submission, const QueueState& live, std::size_t from, bool again) {
    auto& workers = LookaheadWorkers();
    const auto async = EnsureAsync(true, false);
    {
        std::lock_guard lock(async->progress.mutex);
        auto& state = async->state;
        if (!state.started || state.serial != submission.serial || state.queue != submission.queue) {
            state = ComputeLookahead::SubmissionState{};
            state.started = true;
            state.serial = submission.serial;
            state.queue = submission.queue;
        }
        if (async->progress.serial.load(std::memory_order_acquire) != submission.serial) {
            async->progress.executing.store(from, std::memory_order_release);
            async->progress.serial.store(submission.serial, std::memory_order_release);
        }
        if (again) {
            state.scans = 0;
            state.attempted.erase(state.attempted.lower_bound(from), state.attempted.end());
        }
        if (state.scans >= ComputeLookahead::ScansPerSubmission) {
            ComputeLookahead::LogReason(5, submission.queue, submission.serial, from);
            return true;
        }
        if (!AnyWorthResolving(submission, live, from, state)) {
            ComputeLookahead::LogReason(6, submission.queue, submission.serial, from);
            return true;
        }
        ++state.scans;
    }
    const auto deadline = std::chrono::steady_clock::now() + ComputeLookahead::MaximumWait();
    workers.Post(async->lane, again ? Rescan : GateScan, [this, async, view = ViewOf(*async, submission), live, from, again, deadline]() -> CoalescingWorkers::Step {
        if (device.Load() == nullptr || async->progress.serial.load(std::memory_order_acquire) != view->serial) return {};
        GuestMemory::TagGpuLockThread(view->queue);
        GuestMemory::SetCurrentPacket(0x15, view->queue);
        const auto outcome = speculateScan(*view, live, from, async->state, again, std::chrono::steady_clock::time_point::max(), &async->progress);
        if (again) return {};
        if (outcome == ScanOutcome::Done) {
            std::lock_guard lock(async->progress.mutex);
            if (async->state.serial == view->serial) async->state.scans = ComputeLookahead::ScansPerSubmission;
            return {};
        }
        if (outcome == ScanOutcome::More) return {true, std::chrono::milliseconds(0)};
        if (std::chrono::steady_clock::now() >= deadline) return {};
        return {true, std::chrono::milliseconds(100)};
    });
    return true;
}

Driver::ScanOutcome Driver::speculateScan(const Submission& submission, const QueueState& live, std::size_t from, SpeculationState& state, bool rescan, std::chrono::steady_clock::time_point deadline, ComputeLookahead::Progress* progress) {
    auto& totals = ComputeLookahead::Counters();
    totals.scans.fetch_add(1, std::memory_order_relaxed);
    const auto begin = std::chrono::steady_clock::now();
    const auto startedBefore = totals.started.load(std::memory_order_relaxed);
    std::uint64_t resolvedHere = 0;
    QueueState scratch = live;
    auto& resolved = resolvedAhead();
    struct Speculating {
        std::size_t offset;
        Speculating() : offset(currentPacketOffset()) {
            resolvingAhead() = true;
            speculatingAhead() = true;
        }
        ~Speculating() {
            resolvingAhead() = false;
            speculatingAhead() = false;
            currentPacketOffset() = offset;
        }
    } speculating;
    bool drained = false;
    bool pendingSeen = false;
    bool capped = false;
    std::uint64_t tried = 0;
    const bool blocking = ComputeLookahead::Blocking();
    const auto attempted = [&](std::size_t cursor) {
        if (progress == nullptr) return state.attempted.contains(cursor);
        std::lock_guard lock(progress->mutex);
        return state.attempted.contains(cursor);
    };
    const auto markAttempted = [&](std::size_t cursor) {
        if (progress == nullptr) {
            state.attempted.insert(cursor);
            return;
        }
        std::lock_guard lock(progress->mutex);
        state.attempted.insert(cursor);
    };
    const auto& commands = submission.commands;
    for (std::size_t cursor = from; cursor < commands.size();) {
        const auto header = commands[cursor];
        if (Pm4::FillerPacket(header)) {
            ++cursor;
            continue;
        }
        const auto count = Pm4::PacketWords(header);
        if (cursor + count > commands.size()) break;
        const auto packet = std::span(commands).subspan(cursor, count);
        const auto opcode = (header >> 8u) & 0xffu;
        const auto next = cursor + count;
        if (opcode == 0x15 || opcode == 0x16) {
            if (count < (opcode == 0x15 ? 5u : 3u)) break;
            if (resolvedHere >= (rescan ? ComputeLookahead::RescanLimit() : ComputeLookahead::MaximumResolved())) {
                capped = true;
                break;
            }
            if (progress != nullptr && progress->serial.load(std::memory_order_acquire) != submission.serial) break;
            const bool behind = progress != nullptr && cursor <= progress->executing.load(std::memory_order_acquire);
            const bool skipped = behind || (Pm4::Predicated(header) && scratch.predication.operation != 0) || resolved.contains(cursor) || attempted(cursor);
            const auto low = scratch.shader.find(0x20c);
            const auto high = scratch.shader.find(0x20d);
            if (!skipped && low != scratch.shader.end() && high != scratch.shader.end()) {
                const auto address = (static_cast<std::uint64_t>(low->second) << 8u) | (static_cast<std::uint64_t>(high->second & 0xffu) << 40u);
                const auto registered = RegisteredProgram(*submission.shaders, address, {0});
                const bool worth = ComputeLookahead::WorthResolving(address);
                bool prepared = true;
                if (registered != nullptr) {
                    bool isPending = false;
                    {
                        std::lock_guard lock(registered->prepared->mutex);
                        isPending = registered->prepared->pending;
                    }
                    if (isPending) {
                        PrioritizeRegistrationPreparation(*registered->prepared);
                        if (worth || blocking) pendingSeen = true;
                    }
                    prepared = !isPending;
                }
                if (prepared && (registered == nullptr || registered->type == 0) && worth) {
                    if (tried != 0 && std::chrono::steady_clock::now() >= deadline) {
                        capped = true;
                        break;
                    }
                    ++tried;
                    if (!drained) {
                        drained = true;
                        if (progress == nullptr && submission.queue == 0 && DrawPipeline::Depth() != 0 && DrawPipeline::Queue0().Busy()) {
                            if (FastDispatchPrologue() && deferredLabels().labels.empty()) NoteDeferredDrain({0, 0, 0, 0, 0, 1});
                            else DrawPipeline::Queue0().Drain(DrawPipeline::DrainReason::Packet, opcode);
                        }
                    }
                    const auto pendingBefore = totals.pending.load(std::memory_order_relaxed);
                    const auto startedBeforeDispatch = totals.started.load(std::memory_order_relaxed);
                    currentPacketOffset() = cursor;
                    bool failed = false;
                    try {
                        if (opcode == 0x15) dispatch(scratch, packet, submission);
                        else dispatchIndirect(scratch, packet, submission);
                    } catch (const std::exception&) {
                        failed = true;
                        totals.failed.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (const auto found = resolved.find(cursor); found != resolved.end()) {
                        const auto words = found->second.compiledResult != nullptr ? found->second.compiledResult->spirv.size() : 0u;
                        if (words < ComputeLookahead::MinimumWords()) totals.small.fetch_add(1, std::memory_order_relaxed);
                        resolved.erase(found);
                        if (!failed) ComputeLookahead::NoteResolvedAhead(address, totals.started.load(std::memory_order_relaxed) != startedBeforeDispatch);
                        totals.resolved.fetch_add(1, std::memory_order_relaxed);
                        ++resolvedHere;
                        markAttempted(cursor);
                    } else if (failed || totals.pending.load(std::memory_order_relaxed) == pendingBefore) {
                        markAttempted(cursor);
                    } else {
                        pendingSeen = true;
                    }
                }
            }
            Pm4::NoteDispatchRegisters(packet, scratch);
        } else if (Pm4::IndirectRegisterOpcode(opcode)) {
            const auto found = submission.registerLists.find(cursor);
            if (count == 5 && found != nullptr && found->size() == static_cast<std::size_t>(packet[4]) * 2 && Pm4::IndirectRegistersValid(*found)) Pm4::ExecuteIndirectRegisters(packet, *found, scratch);
        } else if (header != FlipPacketHeader && header != RenderingWaitPacketHeader && opcode != 0x22 && opcode != 0x3f && opcode != 0x42 && opcode != 0x46 && opcode != 0x58 && !Pm4::AccessesMemory(header) && !(Pm4::Predicated(header) && scratch.predication.operation != 0)) {
            try {
                Pm4::Execute(packet, scratch);
            } catch (const std::exception&) {
            }
        }
        cursor = next;
    }
    {
        const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
        const auto started = totals.started.load(std::memory_order_relaxed) - startedBefore;
        std::fprintf(stderr, "[lookahead] queue 0x%x submission %llu: %s%s%s resolved %llu dispatches ahead of the queue in %.0f ms and started %llu pipelines of at least %llu SPIR-V words\n", submission.queue, static_cast<unsigned long long>(submission.serial), rescan ? "rescan" : "scan", pendingSeen ? " (shaders still preparing)" : "", capped ? " (capped)" : "", static_cast<unsigned long long>(resolvedHere), ms, static_cast<unsigned long long>(started), static_cast<unsigned long long>(ComputeLookahead::MinimumWords()));
    }
    return capped ? ScanOutcome::More : pendingSeen ? ScanOutcome::Pending : ScanOutcome::Done;
}

void Driver::reportGroupCapture(std::uint32_t queue) {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    if (!profile) return;
    auto& stats = groupCaptureStats();
    const auto now = std::chrono::steady_clock::now();
    if (now - stats.reported < std::chrono::seconds(10)) return;
    AgcDriver::ProfilePrint_nid_no_patch("[groupcap] queue 0x%x (10 s): %llu runs resolved %llu dispatches (%llu cache hits) in %.1f ms (max %.2f ms); %llu adopted %.2f ms after the resolve on average, max %.2f ms; mismatches: address %llu key %llu memory %llu; %llu resolve failures, %llu stale, %llu label overlaps, %llu read an earlier dispatch's output, %llu stopped at unknown writes, %llu rejected by the device, %llu dropped because the argument re-read differed\n",
                                         queue, static_cast<unsigned long long>(stats.runs), static_cast<unsigned long long>(stats.resolved), static_cast<unsigned long long>(stats.resolvedHits), stats.resolveMs, stats.resolveMaxMs,
                                         static_cast<unsigned long long>(stats.adopted), stats.adopted != 0 ? stats.ageMs / static_cast<double>(stats.adopted) : 0.0, stats.ageMaxMs, static_cast<unsigned long long>(stats.addressMismatches), static_cast<unsigned long long>(stats.keyMismatches), static_cast<unsigned long long>(stats.memoryMismatches),
                                         static_cast<unsigned long long>(stats.failures), static_cast<unsigned long long>(stats.stale), static_cast<unsigned long long>(stats.labelOverlaps), static_cast<unsigned long long>(stats.writtenBefore), static_cast<unsigned long long>(stats.unknownWrites), static_cast<unsigned long long>(stats.deviceRejects), static_cast<unsigned long long>(stats.argumentMismatches));
    stats = GroupCaptureStats{};
    stats.reported = now;
}

}
