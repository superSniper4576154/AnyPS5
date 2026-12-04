# libSceAgcDriver

## add Functional

- [Resident shadows of aliased direct memory](../../../core/libs/prx/libSceAgcDriver/Graphics/src/GuestBufferMemory.cpp) (libSceAgcDriver) - a region whose direct memory another mapping shares is copied in whole on every use, because the write tracker and the write notes see one view only. A mapping made, written through and removed between two uses is not seen.
