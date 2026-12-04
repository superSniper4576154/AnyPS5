# libSceAgcDriver

## add Functional

- [Unlocked lease and import wait](../../../core/libs/prx/libSceAgcDriver/Graphics/src/GuestBufferMemory.cpp) (`APS5_UNLOCKED_LEASE_WAIT`) - opt-in. A mutation made by a thread that already holds the GpuMutex still waits for the GPU under it, as do a device without timeline semaphores, the fence of a settle batch, and an import that is still in use after four rounds. Closes when: a title run shows no `[lease-wait]` mismatch and no new hang, and the switch is the default.
