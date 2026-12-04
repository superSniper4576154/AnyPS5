# libSceAgcDriver

## add Opt-in draw paths

- [Draw wait](../../../core/libs/prx/libSceAgcDriver/Execution/src/Driver/Diagnostics.cpp) (`APS5_ASYNC_DRAW_WAIT`) - opt-in. With `APS5_ASYNC_DRAW_COMPILE`, a draw or dispatch waits on the queue or finisher thread for its background shader work, and a dispatch for its compute pipeline, up to `APS5_ASYNC_DRAW_WAIT_MS` per job, instead of being dropped, so that wait is not overlapped with other draws; a job that outlasts the limit drops every draw or dispatch that needs it until it finishes, and what a dropped dispatch would have written once is missing from then on. The default stays off, because no title run has shown that a frame with no dropped draw is faster or free of new hangs. Closes when: a run of PPSA38500 with the switch reports no dropped draws in the `[draw] background waits` line and a frame time that is acceptable.
