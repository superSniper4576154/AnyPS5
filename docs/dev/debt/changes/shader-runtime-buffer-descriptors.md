# shader

## add Functional

- [Run-time buffer descriptors target option](../../../core/shader/recompiler/Recompiler.cpp) - `SpirvTarget::runtimeBufferDescriptors` (from boykopovar/AnyPS5#29610 by brajankw) puts one request on the run-time V# path that `APS5_RUNTIME_BUFFER_DESCRIPTORS` full and synced modes already use; no driver caller sets it. A program that fetches a vertex attribute through the host vertex input state is refused with the option and falls back to specialized buffers in the full and synced modes, since the host reads that attribute's V#. A buffer the program writes through a run-time V# now clears the key domains of a table column it keys, as a specialized written buffer does. `agc_driver_buffer_descriptor_differential` compares the two paths in compute shaders only, so registration modules, which only fragment shaders emit, are not compared.
- [Invalid run-time buffer descriptors](../../../core/shader/recompiler/SpirvBackend/src/SpirvRuntimeBuffer.cpp) - per #29610's differential test, a formatted load through a V# with DATA_FORMAT 0 reads zero on the specialized path but stops the invocation with an invalid-descriptor fault on the run-time path; a V# with a nonzero TYPE, or a formatted load with a reserved DST_SEL (2 or 3), is refused when the specialized module is built and stops the invocation on the run-time path. Which result the console gives is not measured.

# libSceAgcDriver

## add Functional

- [Specialized buffer binding range](../../../core/libs/prx/libSceAgcDriver/Graphics/src/ShaderResources.cpp) - a specialized buffer is bound over `stride x NUM_RECORDS` bytes (`NUM_RECORDS` bytes at stride 0), and its loads read zero and its stores are dropped past that range, where the run-time descriptor path's console bounds rules count some accesses in bounds (OOB_SELECT 1 and 2 past the range, swizzled accesses, accesses moved by SOFFSET, OOB_SELECT 3 accesses whose index x stride lies past it) and read and write guest memory there (#29610's differential test). Which result the console gives is not measured.
