# shader

## add Functional

- [Deferred guarded SRT records](../../../core/shader/recompiler/SpirvBackend/src/SpirvBdaFault.cpp) (shader recompiler) - off by default: with `APS5_SRT_GUARD_DEFERRED=1` NVIDIA (RTX 3090, driver 621.40) lost the device, instruction pointer invalid, in 3 of 3 PPSA38500 runs, last in a wave64 two-lane compute pipeline with `DontInline` calls; its SPIR-V and every recorded module pass spirv-val, and the [return flush](../../../core/shader/recompiler/SpirvBackend/src/SpirvSrtGuardFlush.cpp) stays valid for returns in selections, loops and switch cases, so the cause in the driver is not known. The switch keeps a compute invocation's first poisoned guarded SRT read in a private variable and writes it to the guard word before each return of the entry point, about 30% less NVIDIA compile time for large compute shaders; an invocation that never returns leaves no record. Closes when: the deferred record runs on NVIDIA without a device loss, or it is removed.
