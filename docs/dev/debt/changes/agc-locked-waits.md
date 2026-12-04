# libSceAgcDriver

## add Functional

- [Unlocked lease and import wait](../../../core/libs/prx/libSceAgcDriver/Graphics/src/GuestBufferMemory.cpp) (`APS5_UNLOCKED_LEASE_WAIT`) - opt-in. A mutation made by a thread that already holds the GpuMutex still waits for the GPU under it, as do a device without timeline semaphores, the fence of a settle batch, and an import that is still in use after four rounds. Closes when: a title run shows no `[lease-wait]` mismatch and no new hang, and the switch is the default.
- [Label polls that store held results only](../../../core/libs/prx/libSceAgcDriver/Graphics/src/Recorder.cpp) (`APS5_LABEL_POLL_HELD_ONLY`) - opt-in. A wait that must see its label in memory still flushes every recorded write over it. A noted range that only contains the label still submits the open batch. Closes when: a title run with the switch shows no new wait timeout and the switch is the default.
