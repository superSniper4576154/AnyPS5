# libSceAgcDriver

## add Functional

- [Implied writes in place](../../../core/libs/prx/libSceAgcDriver/Graphics/src/GuestBufferMemory.cpp) (libSceAgcDriver) - with `APS5_IMPLIED_WRITES_IN_PLACE`, elements a compute shader only reads, but which its stores through computed addresses may reach, are bound in their host import instead of a device-local shadow. The shader then sees guest CPU stores made while it runs, where a shadow kept the bytes of the copy-in, and reads each element over the bus as often as it loads it, so a pass that reads one element many times can get slower. The size limit is one setting for every pass, not derived from how often a pass reads the element. Not measured: the GPU time per title, and which size limit is best.
