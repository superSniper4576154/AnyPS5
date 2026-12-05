# shader

## add Functional

- [BDA range cache](../../../core/shader/recompiler/SpirvBackend/src/SpirvBdaRead.cpp) (shader recompiler) - `APS5_DIRECT_BDA=<entries>` keeps up to four translated address ranges per invocation in private variables and serves address-based reads and BVH node reads from a kept range after a range check instead of a table search. Writes, atomics, formatted and bindless reads and anchored user-data reads keep their own lookups. A miss searches once and keeps the range clipped to the next entry, so a hit maps to the entry the search would find; a range the search refuses (unmapped, no read permission, store-page spill) is never kept, and the read takes the normal lookup, which records the fault. Entries are replaced most-recently-used first; the entry count that pays off is not measured on a title. Closes when: frame timings decide whether it becomes the default or is removed.
