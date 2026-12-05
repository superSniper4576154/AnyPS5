# libSceAgcDriver

## add Opt-in draw paths

- [HTILE settle skip](../../../core/libs/prx/libSceAgcDriver/Graphics/src/DepthSurface.cpp) (`APS5_HTILE_UNORDERED_SKIP`) - opt-in, unmeasured in a title. A draw commit may read a depth target's HTILE from before another queue's pending shader write when no label or packet orders that write before the draw, so a fast clear such a write makes is seen only by a later draw. Only shader writes of dispatches and draws carry their queue; HTILE under the queue's own writes, fills, copies and labels is always waited for. Closes when: a PPSA38500 run with `1` shows a shorter frame than one without it and no new picture differences.
