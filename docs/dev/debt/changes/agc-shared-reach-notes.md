# libSceAgcDriver

## add Opt-in draw paths

- [Shared reach notes](../../../core/libs/prx/libSceAgcDriver/Graphics/src/Recorder.cpp) (`APS5_SHARED_REACH_NOTES`) - opt-in. A draw or dispatch that stores through computed addresses notes the writable ranges of its address space as one shared list instead of one by one. The default stays off, because no title run has compared the two paths or shown that the GPU mutex is held for less time. Closes when: a run of PPSA38500 with `APS5_SHARED_REACH_NOTES=verify` reports no difference, and a run with `1` shows a lower time per use in the `[reach-notes]` line than a run without it, with correct frames.
