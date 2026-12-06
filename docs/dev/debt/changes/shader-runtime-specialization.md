# shader

## add Functional

- [Runtime specialization table](../../../core/shader/recompiler/Recompiler.cpp) (`APS5_RUNTIME_SPECIALIZATION`) - opt-in. Graphics stages still fold every descriptor-derived constant, and the per-stage table binding does not fit the fragment shader's split descriptor sets. A constant used outside a function or in a constant-only operand, decorated with more than `SpecId`, or not a 32-bit scalar still folds. Typed heaps stay uncompacted, so inactive elements need a null descriptor or placeholder. Memo entries from before a `learned` set grew keep their folded modules. Reseeding `learned` from the disk cache is untested. Closes when: PPSA38500 runs in each mode report module counts and pipeline build time against `main`, and graphics stages are covered.
