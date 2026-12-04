# libSceAgcDriver

## add Opt-in draw paths

- [Queued dispatches](../../../core/libs/prx/libSceAgcDriver/Execution/src/Driver/Dispatch/QueuedDispatches.cpp) (`APS5_QUEUED_DISPATCHES`) - opt-in. A queue-0 direct dispatch whose captured memory is clear of queued writes is recorded by the draw pipeline's committer instead of draining it, also after a cache miss and under write-stamp validation. HTILE clears and fix-ups, key fills, depth plane clears, copy kernels, split table calls, pending labels and dispatches whose writes cannot be ranged (stores through addresses) still drain. The committer prepares the dispatch's resources itself, so its load grows by the device call of every queued dispatch. Closes when: a run of PPSA38500 with `APS5_VERIFY_QUEUED_DISPATCHES` shows no mismatch and the `[queued-dispatch]` and `[commits]` lines of a run without it decide whether the switch becomes the default.
