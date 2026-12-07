# libSceAgcDriver

## add Opt-in draw paths

- [Split bases ranked by loop nesting](../../../core/shader/recompiler/SpirvBackend/src/SpirvBdaRead.cpp) (`APS5_BDA_SPLIT_BASE_LOOPS`) - opt-in, with `APS5_BDA_SPLIT_BASE`. A base's rank is a static estimate: each read counts 16 to the power of the number of loops around it, so a base read in a deeper loop is kept first whatever its trip count, and the 32-base cap can still drop a base whose loop runs more often. The search for a kept base runs where its halves are defined; a base defined inside a loop is searched once per iteration of that loop. The effect on GPU time is unmeasured.
