# libSceAgcDriver

## add Opt-in draw paths

- [Dispatch pipeline wait](../../../core/libs/prx/libSceAgcDriver/Execution/src/Driver/Diagnostics.cpp) (`APS5_DISPATCH_PIPELINE_WAIT`) - opt-in. With `APS5_ASYNC_DRAW_COMPILE`, a dispatch whose compute pipeline is still building on the prebuild pool waits for it, up to `APS5_ASYNC_DRAW_WAIT_MS` per pipeline, instead of being skipped. A dispatch reached while the thread holds GuestMemory::GpuMutex, or after its pipeline outlasted the limit, is still skipped, and what it would have written is missing from then on. The default stays off until a PPSA38500 run shows no new watchdog hangs and the skip count on the `[draw] background waits` line at 0. Closes when: that run is done and the switch becomes the default.
