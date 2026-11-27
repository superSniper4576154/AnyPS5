#ifndef CORE_LIBS_PRX_LIBC_INCLUDE_HOSTFAULT_HPP
#define CORE_LIBS_PRX_LIBC_INCLUDE_HOSTFAULT_HPP

#ifdef _WIN32
#include <cstddef>
#include <cstdint>

using LibcHostFaultHandler = bool (*)(void* exceptionPointers) noexcept;

extern "C" void LibcSetHostFaultHandler_nid_no_patch(LibcHostFaultHandler handler) noexcept;

// A section another library adds to the fatal-exception report. The reporter calls it once, after the
// register dump, on the faulting thread, with every address worth looking up (the registers and the
// words their targets hold) and a sink that writes one line at a time. It runs inside the crash
// handler, so it must not allocate, take a lock or fault.
using LibcCrashAnnexSink = void (*)(const char* text);
using LibcCrashAnnex = void (*)(LibcCrashAnnexSink sink, const std::uint64_t* addresses, std::size_t count) noexcept;

extern "C" void LibcSetCrashAnnex_nid_no_patch(LibcCrashAnnex annex) noexcept;
#endif

#endif
