# libSceAgcDriver

## add Functional

- [Dirty-block refresh of resident staging shadows](../../../core/libs/prx/libSceAgcDriver/Graphics/src/GuestBufferMemory.cpp) (libSceAgcDriver) - with `APS5_STAGING_DIRTY_BLOCKS`, a resident shadow survives CPU stores and write notes, and the next use copies in only the 64 KiB blocks the write tracker stamped since the capture and the ranges of the notes since (up to 16 per shadow, then their hull). A store into imported memory that no note and no tracker stamp reports leaves the rest of the shadow stale, as for the resident shadows. A dispatch whose copy-back is recorded when its unordered run closes is captured then, with the tracker generation read when it was recorded. The block bounds assume 64 KiB-aligned tracker blocks. Builds that store through computed addresses are still refused a shadow; how many of PPSA38500's overlay regions come from them is not measured.
