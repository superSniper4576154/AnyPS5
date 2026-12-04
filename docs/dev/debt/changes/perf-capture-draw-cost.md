# libSceAgcDriver

## add Opt-in draw paths

- [Ordered capture reads](../../../core/libs/prx/libSceAgcDriver/Execution/src/Driver/Memory/WriteEvidence.cpp) (`APS5_ORDERED_READS`) - opt-in, unmeasured in a title. A capture may read a word from before another queue's pending shader write when no label or packet orders them. A shader that spins on another queue's flag and a later dispatch without a label between them is not ordered, and a descriptor can be read partly from before such a write. Only shader writes of dispatches and draws carry their queue; the queue's own writes, fills, copies and labels are always waited for. Draws recorded by the committer, captures resolved ahead, render target and texture reads and `WAIT_REG_MEM` polls wait for every overlapping write. Closes when: a PPSA38500 run with `verify` and one with `1` show fewer capture waits and no new picture or pipeline differences.
