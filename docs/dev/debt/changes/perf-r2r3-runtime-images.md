# shader

## add Functional

- [Run-time image descriptors](../../../core/shader/recompiler/Optimization/src/ResourceTracker.cpp) (`APS5_RUNTIME_IMAGE_DESCRIPTORS`, opt-in with `APS5_BINDLESS_IMAGES`) - only sampled T# and S# read through a guest address are looked up at run time. Kept on bound descriptors, counted by reason in the `[runtime-images]` line: storage, packed, by-element and multisampled images, T# and S# in user data or flattened into SRT slots (most direct ones), table addresses the tracker cannot express, an S# beside a bound image, the Fetch stage, and Mesh without mesh bindless. Nothing primes the heap for these lookups, so a texture's first use reads the null descriptor (pop-in). A miss on a full miss ring reads zeros once and sends the program back to bound descriptors. Closes when: storage keys are served, user-data and SRT-slot T#s are hashed in the shader, and a PPSA38500 run with the switch shows no pop-in.
