#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"

namespace AgcDriver::Graphics {

Recorder* Recorder::Active() {
    return nullptr;
}

std::int64_t Recorder::DeferredWaitAt(const char*) {
    return -1;
}

void Recorder::Sync() {
    throw std::logic_error("agc_shader_memory_tests has no recorder to sync");
}

bool Recorder::PendingWriteOverlaps(std::uint64_t, std::size_t) const {
    return false;
}

void Recorder::OnComplete(std::function<void()>) {
    throw std::logic_error("agc_shader_memory_tests has no recorder to run a completion");
}

bool Recorder::SpeculatesCaptureRead() {
    return false;
}

Recorder::SpeculativeReadScope::SpeculativeReadScope() : previous(false) {}

Recorder::SpeculativeReadScope::~SpeculativeReadScope() = default;

void Recorder::SpeculativeReadScope::Consumed(std::uint64_t, std::span<const std::byte>, std::uint64_t) {
    throw std::logic_error("agc_shader_memory_tests has no recorder for a speculative capture read");
}

}
