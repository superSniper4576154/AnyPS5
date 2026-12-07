# libSceAgcDriver

## add Functional

- [Stores proven to miss guest memory](../../../core/libs/prx/libSceAgcDriver/Graphics/src/SpirvStoreProof.cpp) (libSceAgcDriver) - with `APS5_PROVE_STORES`, the proof recognises the recompiler's address lookups by their function names and follows an address only through integer adds, subtractions, constant shifts, `and`, `or`, minimum, maximum, clamps, selects, phis and parameters. A value loaded from memory, and a store through a descriptor the shader loads at run time, count as any address, so such shaders keep the write note over the whole address space.

## add Opt-in draw paths

- [Address-store reach narrowed to the store bases](../../../core/libs/prx/libSceAgcDriver/Graphics/src/GuestBufferMemory.cpp) (`APS5_NARROW_ADDRESS_STORES`) - opt-in. Assumes, unproven, that a store whose address the [analysis](../../../core/libs/prx/libSceAgcDriver/Graphics/src/SpirvStoreProof.cpp) derives from a base of two user data or push constant words stays, at any offset, in the merged run of in-place writable ranges holding that base; only those runs and the declared writes are noted and writable. An offset taken from data, a pointer added to a base, or a buffer spanning a gap between registrations breaks it: the address table refuses the store and the fault record stops the run, so nothing reads stale data. Pointers loaded on the GPU, words patched by guest buffer offsets, push words outside the shader's range, replaced specialization values and analyses that give up stay whole-space. The effect on GPU time and on run stops is unmeasured.
