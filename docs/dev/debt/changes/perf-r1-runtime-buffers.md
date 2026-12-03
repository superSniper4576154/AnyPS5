# shader

## add Functional

- [Run-time buffer descriptors](../../../core/shader/recompiler/RuntimeBufferDescriptors.hpp) (`APS5_RUNTIME_BUFFER_DESCRIPTORS`) - opt-in. Buffers are reached through the guest address table, so a V# over host memory outside registered guest allocations faults as unmapped, where the specialized path imports the host pages; the driver's own probe programs and targets without 64-bit integers and physical storage buffer addresses keep the specialized path, counted in the `[runtime-buffers]` line. With the masked memo off, a moved V# still costs a result lookup, though not new SPIR-V. `Deserialize.cpp` still plans programs the specialized way. Not run under the Vulkan validation layer. Closes when: a PPSA38500 run with the switch on shows no BDA faults and fewer buffer specializations, and the switch becomes the default or is removed.
