# libSceAgcDriver

## add Functional

- [Stores proven to miss guest memory](../../../core/libs/prx/libSceAgcDriver/Graphics/src/SpirvStoreProof.cpp) (libSceAgcDriver) - with `APS5_PROVE_STORES`, the proof recognises the recompiler's address lookups by their function names and follows an address only through integer adds, subtractions, constant shifts, `and`, `or`, minimum, maximum, clamps, selects, phis and parameters. A value loaded from memory, and a store through a descriptor the shader loads at run time, count as any address, so such shaders keep the write note over the whole address space.
