# libSceAgcDriver

## add Opt-in draw paths

- [Native indirect arguments from a copied writer](../../../core/libs/prx/libSceAgcDriver/Execution/src/VulkanDevice.cpp) (`APS5_NATIVE_INDIRECT`) - opt-in. Argument bytes the one listed copied writer did not store come from its upload, so a CPU store to them between that upload and the write-back is not seen, where the CPU read sees it. Whether the console's CP orders the read the same way against the writer's stores is not measured. A pending label over the arguments, several listed writers, a writer draw (`DrawCopiedWriters`), a writer region that is not one plain copied buffer (mirror, sparse, shared or pass shadow, overlay), pending storage-image results and device-memory LDS keep the CPU read; indirect draws behind a copied writer still read their records on the CPU.
