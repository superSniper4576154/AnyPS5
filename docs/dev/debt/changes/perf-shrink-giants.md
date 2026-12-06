# libSceAgcDriver

## add Functional

- [Deferred guarded SRT records](../../../core/shader/recompiler/SpirvBackend/src/SpirvBdaFault.cpp) (libSceAgcDriver) - a compute invocation whose faulting reads continue keeps the record of its first read of a poisoned guarded SRT slot in a private variable and writes it to the fault buffer's guard word before each return of the entry point, instead of at the read. An invocation that never returns, such as one that hangs in a loop, leaves no record where the immediate record would have left one; `APS5_SRT_GUARD_IMMEDIATE=1` restores the record at the read. Which invocation's record wins the first-fault latch can differ, as it already depended on timing. Closes when: a hang report needs the record of an invocation that never returned, or the latch is moved back to the read without the compile-time cost.
