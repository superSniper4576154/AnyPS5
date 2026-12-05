#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/RuntimeSwitches.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Texture.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

using namespace AgcDriver::Graphics;

namespace {

using Ranges = std::vector<std::pair<std::uint64_t, std::uint64_t>>;

int failures = 0;

void Expect(bool condition, const std::string& what) {
    if (condition) return;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
}

struct MockDevice {
    std::uintptr_t next = 1;
    std::map<VkFence, bool> signaled;
    std::uint64_t submits = 0;
    std::uint64_t fenceWaits = 0;
    std::uint64_t allocatedCommands = 0;
    std::uint64_t freedCommands = 0;
    VkResult endResult = VK_SUCCESS;
    VkResult submitResult = VK_SUCCESS;
    bool lostSubmissionPending = false;
    std::uint64_t idleWaits = 0;
    VkResult idleResult = VK_ERROR_DEVICE_LOST;
};

MockDevice mock;
std::function<void()> atSubmit;

VKAPI_ATTR VkResult VKAPI_CALL mockAllocateCommandBuffers(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer* commands) {
    *commands = reinterpret_cast<VkCommandBuffer>(mock.next++);
    ++mock.allocatedCommands;
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL mockFreeCommandBuffers(VkDevice, VkCommandPool, std::uint32_t count, const VkCommandBuffer*) {
    Expect(!mock.lostSubmissionPending, "command buffers were freed before the lost submission finished");
    mock.freedCommands += count;
}

VKAPI_ATTR VkResult VKAPI_CALL mockCreateFence(VkDevice, const VkFenceCreateInfo*, const VkAllocationCallbacks*, VkFence* fence) {
    *fence = reinterpret_cast<VkFence>(mock.next++);
    mock.signaled[*fence] = false;
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL mockDestroyFence(VkDevice, VkFence fence, const VkAllocationCallbacks*) {
    Expect(!mock.lostSubmissionPending, "a fence was destroyed before the lost submission finished");
    mock.signaled.erase(fence);
}

VKAPI_ATTR VkResult VKAPI_CALL mockGetFenceStatus(VkDevice, VkFence fence) {
    return mock.signaled.at(fence) ? VK_SUCCESS : VK_NOT_READY;
}

VKAPI_ATTR VkResult VKAPI_CALL mockWaitForFences(VkDevice, std::uint32_t count, const VkFence* fences, VkBool32, std::uint64_t) {
    for (std::uint32_t i = 0; i < count; ++i) mock.signaled.at(fences[i]) = true;
    ++mock.fenceWaits;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL mockResetFences(VkDevice, std::uint32_t count, const VkFence* fences) {
    Expect(!mock.lostSubmissionPending, "a fence was reset before the lost submission finished");
    for (std::uint32_t i = 0; i < count; ++i) mock.signaled.at(fences[i]) = false;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL mockBeginCommandBuffer(VkCommandBuffer, const VkCommandBufferBeginInfo*) {
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL mockEndCommandBuffer(VkCommandBuffer) {
    return mock.endResult;
}

VKAPI_ATTR VkResult VKAPI_CALL mockQueueSubmit(VkQueue, std::uint32_t, const VkSubmitInfo*, VkFence) {
    ++mock.submits;
    if (atSubmit) atSubmit();
    if (mock.submitResult == VK_ERROR_DEVICE_LOST) mock.lostSubmissionPending = true;
    return mock.submitResult;
}

VKAPI_ATTR VkResult VKAPI_CALL mockDeviceWaitIdle(VkDevice) {
    ++mock.idleWaits;
    mock.lostSubmissionPending = false;
    return mock.idleResult;
}

VKAPI_ATTR void VKAPI_CALL mockCmdUpdateBuffer(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, const void*) {}
VKAPI_ATTR void VKAPI_CALL mockCmdPipelineBarrier(VkCommandBuffer, VkPipelineStageFlags, VkPipelineStageFlags, VkDependencyFlags, std::uint32_t, const VkMemoryBarrier*, std::uint32_t, const VkBufferMemoryBarrier*, std::uint32_t, const VkImageMemoryBarrier*) {}
VKAPI_ATTR void VKAPI_CALL mockCmdBeginQuery(VkCommandBuffer, VkQueryPool, std::uint32_t, VkQueryControlFlags) {}
VKAPI_ATTR void VKAPI_CALL mockCmdEndQuery(VkCommandBuffer, VkQueryPool, std::uint32_t) {}
VKAPI_ATTR void VKAPI_CALL mockCmdResetQueryPool(VkCommandBuffer, VkQueryPool, std::uint32_t, std::uint32_t) {}
VKAPI_ATTR void VKAPI_CALL mockCmdCopyQueryPoolResults(VkCommandBuffer, VkQueryPool, std::uint32_t, std::uint32_t, VkBuffer, VkDeviceSize, VkDeviceSize, VkQueryResultFlags) {}
VKAPI_ATTR void VKAPI_CALL mockCmdBindPipeline(VkCommandBuffer, VkPipelineBindPoint, VkPipeline) {}
VKAPI_ATTR void VKAPI_CALL mockCmdPushConstants(VkCommandBuffer, VkPipelineLayout, VkShaderStageFlags, std::uint32_t, std::uint32_t, const void*) {}
VKAPI_ATTR void VKAPI_CALL mockCmdDispatch(VkCommandBuffer, std::uint32_t, std::uint32_t, std::uint32_t) {}

PFN_vkVoidFunction VKAPI_CALL mockProc(VkDevice, const char* name) {
    static const std::map<std::string_view, PFN_vkVoidFunction> table{
        {"vkAllocateCommandBuffers", reinterpret_cast<PFN_vkVoidFunction>(mockAllocateCommandBuffers)},
        {"vkFreeCommandBuffers", reinterpret_cast<PFN_vkVoidFunction>(mockFreeCommandBuffers)},
        {"vkCreateFence", reinterpret_cast<PFN_vkVoidFunction>(mockCreateFence)},
        {"vkDestroyFence", reinterpret_cast<PFN_vkVoidFunction>(mockDestroyFence)},
        {"vkGetFenceStatus", reinterpret_cast<PFN_vkVoidFunction>(mockGetFenceStatus)},
        {"vkWaitForFences", reinterpret_cast<PFN_vkVoidFunction>(mockWaitForFences)},
        {"vkResetFences", reinterpret_cast<PFN_vkVoidFunction>(mockResetFences)},
        {"vkBeginCommandBuffer", reinterpret_cast<PFN_vkVoidFunction>(mockBeginCommandBuffer)},
        {"vkEndCommandBuffer", reinterpret_cast<PFN_vkVoidFunction>(mockEndCommandBuffer)},
        {"vkQueueSubmit", reinterpret_cast<PFN_vkVoidFunction>(mockQueueSubmit)},
        {"vkDeviceWaitIdle", reinterpret_cast<PFN_vkVoidFunction>(mockDeviceWaitIdle)},
        {"vkCmdUpdateBuffer", reinterpret_cast<PFN_vkVoidFunction>(mockCmdUpdateBuffer)},
        {"vkCmdPipelineBarrier", reinterpret_cast<PFN_vkVoidFunction>(mockCmdPipelineBarrier)},
        {"vkCmdBeginQuery", reinterpret_cast<PFN_vkVoidFunction>(mockCmdBeginQuery)},
        {"vkCmdEndQuery", reinterpret_cast<PFN_vkVoidFunction>(mockCmdEndQuery)},
        {"vkCmdResetQueryPool", reinterpret_cast<PFN_vkVoidFunction>(mockCmdResetQueryPool)},
        {"vkCmdCopyQueryPoolResults", reinterpret_cast<PFN_vkVoidFunction>(mockCmdCopyQueryPoolResults)},
        {"vkCmdBindPipeline", reinterpret_cast<PFN_vkVoidFunction>(mockCmdBindPipeline)},
        {"vkCmdPushConstants", reinterpret_cast<PFN_vkVoidFunction>(mockCmdPushConstants)},
        {"vkCmdDispatch", reinterpret_cast<PFN_vkVoidFunction>(mockCmdDispatch)},
    };
    const auto it = table.find(name);
    return it == table.end() ? nullptr : it->second;
}

Context mockContext() {
    Context context{};
    context.device = reinterpret_cast<VkDevice>(mock.next++);
    context.queue = reinterpret_cast<VkQueue>(mock.next++);
    context.deviceProc = mockProc;
    return context;
}

constexpr std::uint64_t Base = 0x10000000;
constexpr std::uint64_t Span = 0x4000;
constexpr std::array<std::uint32_t, 3> Queues{0x20, 0x28, 0x40};

void NoteReach(Recorder& recorder, const Ranges& ranges, bool shared) {
    if (shared) recorder.NotePendingReachList(std::make_shared<const Recorder::ReadList>(ranges));
    else recorder.NotePendingReach(ranges);
}

void NoteReachList(Recorder& recorder, const std::shared_ptr<const Recorder::ReadList>& list, bool shared) {
    if (shared) recorder.NotePendingReachList(list);
    else recorder.NotePendingReach(*list);
}

std::string Merged(Ranges ranges) {
    std::sort(ranges.begin(), ranges.end());
    Ranges merged;
    for (const auto& range : ranges) {
        if (!merged.empty() && range.first <= merged.back().second) merged.back().second = std::max(merged.back().second, range.second);
        else merged.push_back(range);
    }
    std::string text;
    for (const auto& [begin, end] : merged) text += " " + std::to_string(begin - Base) + "-" + std::to_string(end - Base);
    return text;
}

Ranges RandomList(std::mt19937& random) {
    Ranges ranges;
    auto at = Base + random() % 0x400 * 4;
    const auto count = 1 + random() % 24;
    for (std::uint32_t index = 0; index < count; ++index) {
        const auto bytes = 4 + random() % 64 * 4;
        ranges.emplace_back(at, at + bytes);
        at += bytes + random() % 3 * 64;
    }
    return ranges;
}

std::vector<std::string> Transcript(std::uint32_t seed, bool shared, std::array<std::size_t, 3>& answers) {
    mock = MockDevice{};
    std::mt19937 random(seed);
    Recorder recorder(mockContext());
    recorder.Activate();
    std::vector<std::string> lines;
    std::vector<std::size_t> operationOf{0};
    std::vector<std::uint64_t> lastNoteOf{0};
    std::vector<std::pair<std::uint64_t, std::uint64_t>> labels;
    std::uint64_t stamp = 0;
    const std::array lists{std::make_shared<const Recorder::ReadList>(RandomList(random)), std::make_shared<const Recorder::ReadList>(RandomList(random)), std::make_shared<const Recorder::ReadList>(RandomList(random))};
    for (std::size_t operation = 1; operation <= 60; ++operation) {
        const Recorder::WriterScope writer(Queues[random() % Queues.size()]);
        const auto address = Base + random() % (Span / 4) * 4;
        const std::size_t bytes = 4 + random() % 64 * 4;
        switch (random() % 12) {
            case 0:
            case 1: recorder.NotePendingWrite(address, bytes); break;
            case 2: recorder.NotePendingFill(address, bytes, 0x5a); break;
            case 3:
            case 4:
            case 5:
            case 6: NoteReachList(recorder, lists[random() % lists.size()], shared); break;
            case 7:
            case 8: {
                const std::uint32_t value = random();
                recorder.NoteLabel(address, std::as_bytes(std::span(&value, 1)), ++stamp, Queues[0]);
                Recorder::CloseLabelGroup(operation);
                labels.emplace_back(address, stamp);
                break;
            }
            case 9: recorder.Submit(); break;
            case 10:
                for (auto& [fence, signaled] : mock.signaled) {
                    if (signaled) continue;
                    signaled = true;
                    break;
                }
                if (random() % 2 == 0) static_cast<void>(recorder.Reap());
                break;
            case 11:
                if (random() % 4 == 0) recorder.Sync();
                break;
        }
        while (operationOf.size() <= recorder.WriteNoteCount()) operationOf.push_back(operation);
        lastNoteOf.push_back(recorder.WriteNoteCount());
        std::string line = std::to_string(operation) + ":";
        const auto add = [&](const char* name, std::uint64_t value) { line += std::string(" ") + name + "=" + std::to_string(value); };
        Ranges pending;
        recorder.PendingWriteRanges(pending);
        line += " pending" + Merged(pending);
        const auto snapshot = Recorder::PendingWriteSnapshot();
        line += " snapshot" + (snapshot == nullptr ? std::string() : Merged(*snapshot));
        for (const auto& [label, noted] : labels) {
            auto refusal = Recorder::LabelRefusal::None;
            add("label", recorder.PendingLabel(label, 4, noted, &refusal).has_value());
            add("refusal", static_cast<std::uint64_t>(refusal));
            answers[0] += refusal == Recorder::LabelRefusal::Overwritten ? 1u : 0u;
        }
        for (int query = 0; query < 12; ++query) {
            const auto at = Base + random() % (Span + 0x400);
            const std::size_t size = 1 + random() % 700;
            const Recorder::ReadOrder order{Queues[random() % Queues.size()], lastNoteOf[random() % (operation + 1)]};
            const auto except = 1 + random() % operation;
            add("\n at", at - Base);
            add("bytes", size);
            add("write", recorder.PendingWriteOverlaps(at, size));
            add("store", recorder.PendingStoreOverlaps(at, size));
            const auto reached = recorder.PendingReachOverlaps(at, size);
            answers[1] += reached ? 1u : 0u;
            add("reach", reached);
            add("open", recorder.OpenWriteOverlaps(at, size));
            add("settled", recorder.PendingWriteSettled(at, size));
            add("serial", recorder.PendingWriterSerial(at, size));
            std::vector<std::uint64_t> notes;
            for (std::uint64_t note = 1; note < operationOf.size(); ++note) {
                if (operationOf[note] == except) notes.push_back(note);
            }
            add("except", recorder.PendingWriterSerial(at, size, notes));
            add("since", recorder.WriteNotedSince(at, size, order.notes));
            add("newest", operationOf[recorder.NewestWriteNote(at, size)]);
            add("newest-store", operationOf[recorder.NewestStoreNote(at, size)]);
            for (const bool kind : recorder.PendingWriterKinds(at, size, order)) add("kind", kind);
            {
                const Recorder::ReadOrderScope scope(order);
                const auto unordered = Recorder::PendingWritesUnordered(at, size);
                answers[2] += unordered && reached ? 1u : 0u;
                add("unordered", unordered);
            }
            const auto kinds = recorder.DescribePendingNotes(at, size);
            add("waited", kinds.waitedFor);
            add("older", kinds.older);
            if (const auto write = recorder.DescribePendingWrite(at, size)) {
                add("describe", write->serial);
                add("in-open", write->open);
                add("signaled", write->signaled);
                add("begin", write->rangeBegin - Base);
                add("end", write->rangeEnd - Base);
                add("batches", write->batchesToFinish);
            }
            for (const auto& write : recorder.PendingWritesOver(at, size)) {
                add("over", write.begin - Base);
                add("to", write.end - Base);
                add("by", operationOf[write.note]);
                add("value", static_cast<std::uint64_t>(write.value + 2));
                add("queue", write.queue);
                add("done", write.done);
            }
        }
        lines.push_back(std::move(line));
    }
    recorder.Sync();
    return lines;
}

void SharedListsAnswerLikeEntries() {
    std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
    Recorder::SetOrderedReadModeForTest(Recorder::OrderedReads::On);
    static_cast<void>(StorageTexture::FlushPending(Base, Span, nullptr, "test start"));
    std::array<std::size_t, 3> answers{};
    const auto skipped = Recorder::ReachNotesDeduplicated();
    for (std::uint32_t seed = 1; seed <= 150 && failures == 0; ++seed) {
        const auto entries = Transcript(seed, false, answers);
        const auto shared = Transcript(seed, true, answers);
        RuntimeSwitches::Assign(RuntimeSwitch::ReachNoteDedup, true);
        const auto deduplicated = Transcript(seed, true, answers);
        RuntimeSwitches::Assign(RuntimeSwitch::ReachNoteDedup, false);
        for (std::size_t line = 0; line < entries.size(); ++line) {
            if (entries[line] == shared[line]) continue;
            Expect(false, "seed " + std::to_string(seed) + ": shared reach lists answer differently from reach noted range by range\nranges: " + entries[line] + "\nshared: " + shared[line]);
            break;
        }
        for (std::size_t line = 0; line < entries.size(); ++line) {
            if (entries[line] == deduplicated[line]) continue;
            Expect(false, "seed " + std::to_string(seed) + ": deduplicated reach notes answer differently from reach noted range by range\nranges: " + entries[line] + "\ndeduplicated: " + deduplicated[line]);
            break;
        }
    }
    Expect(failures != 0 || (answers[0] != 0 && answers[1] != 0 && answers[2] != 0), "the random sequences overwrote " + std::to_string(answers[0]) + " labels, reached " + std::to_string(answers[1]) + " queries and left " + std::to_string(answers[2]) + " reached ones unordered; every count must be above zero");
    Expect(failures != 0 || Recorder::ReachNotesDeduplicated() > skipped, "APS5_REACH_NOTE_DEDUP skipped no repeated reach note in the random sequences");
    Recorder::SetOrderedReadModeForTest(std::nullopt);
}

void ListIsPublishedBeforeItsSubmit() {
    mock = MockDevice{};
    std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
    Recorder recorder(mockContext());
    recorder.Activate();
    const Ranges ranges{{Base, Base + 64}, {Base + 0x1000, Base + 0x1040}, {Base + 0x3000, Base + 0x3004}};
    unsigned missed = 0;
    unsigned checked = 0;
    atSubmit = [&] {
        std::thread([&] {
            const auto snapshot = Recorder::PendingWriteSnapshot();
            for (const auto& [begin, end] : ranges) {
                ++checked;
                if (!Recorder::SnapshotOverlaps(snapshot.get(), begin, static_cast<std::size_t>(end - begin))) ++missed;
            }
        }).join();
    };
    const auto generation = Recorder::WriteGeneration();
    const auto notes = recorder.WriteNoteCount();
    NoteReach(recorder, ranges, true);
    Expect(recorder.WriteNoteCount() == notes + 1, "a shared list took more than one note number");
    Expect(Recorder::NotedWrites() == recorder.WriteNoteCount(), "a shared list left the published note count behind");
    Expect(Recorder::WriteGeneration() != generation, "a shared list did not move the write generation a poller watches");
    recorder.Submit();
    atSubmit = nullptr;
    Expect(checked == ranges.size() && missed == 0, "a thread without the GPU mutex missed " + std::to_string(missed) + " ranges of a shared list at its submit");
    recorder.Sync();
    const auto snapshot = Recorder::PendingWriteSnapshot();
    Expect(snapshot == nullptr || snapshot->empty(), "a finished shared list stayed in the published pending writes");
}

void ListLivesWithItsBatch() {
    mock = MockDevice{};
    std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
    Recorder recorder(mockContext());
    recorder.Activate();
    auto list = std::make_shared<const Recorder::ReadList>(Ranges{{Base, Base + 64}});
    const std::weak_ptr<const Recorder::ReadList> weak = list;
    recorder.NotePendingReachList(std::move(list));
    recorder.Submit();
    Expect(!weak.expired() && recorder.PendingReachOverlaps(Base + 32, 4), "a batch in flight released its shared list");
    recorder.Sync();
    Expect(!recorder.PendingReachOverlaps(Base + 32, 4), "a finished batch's shared list is still pending");
}

void InactiveRecorderSeesItsList() {
    mock = MockDevice{};
    std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
    Recorder recorder(mockContext());
    recorder.Activate();
    recorder.NotePendingWrite(Base, 64);
    Recorder other(mockContext());
    other.Activate();
    NoteReach(recorder, {{Base + 0x1000, Base + 0x1040}}, true);
    Expect(recorder.PendingReachOverlaps(Base + 0x1000, 4) && recorder.PendingWriteOverlaps(Base + 0x1000, 4), "a recorder that is no longer active missed the shared list noted after its last published pending writes");
}

void DedupSkipsOnlyRepeats() {
    mock = MockDevice{};
    std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
    Recorder recorder(mockContext());
    recorder.Activate();
    RuntimeSwitches::Assign(RuntimeSwitch::ReachNoteDedup, true);
    const auto list = std::make_shared<const Recorder::ReadList>(Ranges{{Base, Base + 64}, {Base + 0x100, Base + 0x140}});
    const auto skipped = Recorder::ReachNotesDeduplicated();
    const auto notes = recorder.WriteNoteCount();
    recorder.NotePendingReachList(list);
    recorder.NotePendingReachList(list);
    Expect(Recorder::ReachNotesDeduplicated() == skipped + 1, "a shared list noted twice in a row was not deduplicated");
    Expect(recorder.WriteNoteCount() == notes + 2 && recorder.NewestWriteNote(Base + 0x100, 4) == recorder.WriteNoteCount(), "a deduplicated reach note is not the newest writer of its ranges");
    Expect(recorder.PendingReachOverlaps(Base + 0x100, 4) && recorder.PendingWriteOverlaps(Base + 0x13c, 4), "a deduplicated shared list is no longer pending");
    const auto snapshot = Recorder::PendingWriteSnapshot();
    Expect(Recorder::SnapshotOverlaps(snapshot.get(), Base + 0x13c, 4), "a deduplicated shared list left the published pending writes");
    recorder.NotePendingWrite(Base + 0x1000, 4);
    recorder.NotePendingReachList(list);
    Expect(Recorder::ReachNotesDeduplicated() == skipped + 1, "a shared list noted again after a write was deduplicated");
    Expect(recorder.WriteNoteCount() == notes + 4 && recorder.NewestWriteNote(Base, 4) == recorder.WriteNoteCount(), "a shared list noted again after a write is not the newest writer of its ranges");
    {
        const Recorder::WriterScope writer(Queues[1]);
        recorder.NotePendingReachList(list);
    }
    Expect(Recorder::ReachNotesDeduplicated() == skipped + 2 && recorder.NewestWriteNote(Base + 0x100, 4) == recorder.WriteNoteCount(), "a shared list noted again by another queue is not its newest writer");
    const std::uint32_t value = 7;
    Recorder::NoteQueuedLabel(Base + 0x104, std::as_bytes(std::span(&value, 1)), 1, Queues[0]);
    recorder.NotePendingReachList(list);
    Recorder::ForgetQueuedLabels();
    Expect(Recorder::ReachNotesDeduplicated() == skipped + 2, "a shared list noted again after a label entered the table was deduplicated");
    RuntimeSwitches::Assign(RuntimeSwitch::ReachNoteDedup, false);
    const auto before = recorder.WriteNoteCount();
    recorder.NotePendingReachList(list);
    recorder.NotePendingReachList(list);
    Expect(Recorder::ReachNotesDeduplicated() == skipped + 2 && recorder.WriteNoteCount() == before + 2, "a repeated shared list was deduplicated with APS5_REACH_NOTE_DEDUP off");
    recorder.Sync();
    Expect(!recorder.PendingReachOverlaps(Base, 4), "a finished batch's deduplicated list is still pending");
}

void OwnedReadsAnswerQueries(bool lazy) {
    mock = MockDevice{};
    std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
    Recorder recorder(mockContext());
    recorder.Activate();
    RuntimeSwitches::Assign(RuntimeSwitch::LazyReadNotes, lazy);
    const auto owned = Recorder::ReadCounts().ownedLists;
    const auto label = std::string(lazy ? "with" : "without") + " APS5_LAZY_READ_NOTES: ";
    recorder.NotePendingReadsOwned(Ranges{{Base + 0x200, Base + 0x240}, {Base, Base + 0x40}, {Base + 0x20, Base + 0x80}}, Recorder::ReadKind::DispatchElement);
    Expect(Recorder::ReadCounts().ownedLists == owned + (lazy ? 1 : 0), label + "the owned read list count moved by " + std::to_string(Recorder::ReadCounts().ownedLists - owned));
    for (const auto at : {Base, Base + 0x3c, Base + 0x70, Base + 0x7f, Base + 0x200, Base + 0x23f}) {
        Expect(recorder.PendingReadOverlaps(at, 1), label + "an owned read list missed the read at +" + std::to_string(at - Base));
    }
    for (const auto at : {Base + 0x80, Base + 0x100, Base + 0x1ff, Base + 0x240}) {
        Expect(!recorder.PendingReadOverlaps(at, 1), label + "an owned read list reported a read at +" + std::to_string(at - Base));
    }
    Expect(recorder.PendingReadOverlaps(Base + 0x100, 0x101), label + "an owned read list missed a query spanning a gap into a read");
    const auto read = recorder.DescribePendingRead(Base + 0x210, 4);
    Expect(read.has_value() && read->kind == Recorder::ReadKind::DispatchElement && read->open, label + "an owned read list was not described as an open dispatch read");
    recorder.Submit();
    Expect(recorder.PendingReadOverlaps(Base + 0x20, 4), label + "an owned read list in flight is no longer pending");
    recorder.Sync();
    Expect(!recorder.PendingReadOverlaps(Base + 0x20, 4) && !recorder.DescribePendingRead(Base + 0x210, 4).has_value(), label + "a finished batch's owned read list is still pending");
    RuntimeSwitches::Assign(RuntimeSwitch::LazyReadNotes, false);
}

}

int main() {
    try {
#ifdef _WIN32
        _putenv_s("APS5_LABEL_TRUST_LATE", "1");
#else
        setenv("APS5_LABEL_TRUST_LATE", "1", 1);
#endif
        SharedListsAnswerLikeEntries();
        ListIsPublishedBeforeItsSubmit();
        ListLivesWithItsBatch();
        InactiveRecorderSeesItsList();
        DedupSkipsOnlyRepeats();
        OwnedReadsAnswerQueries(true);
        OwnedReadsAnswerQueries(false);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    if (failures != 0) {
        std::fprintf(stderr, "%d shared reach note checks failed\n", failures);
        return 1;
    }
    std::printf("shared reach note tests passed\n");
    return 0;
}
