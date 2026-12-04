# libSceAgcDriver

## add Functional

- [Bindless entries over partly unmapped surfaces](../../../core/libs/prx/libSceAgcDriver/Graphics/src/TextureService.cpp) - an entry whose surface has an unmapped page is resolved again at every present and every use of its table, because write tracking refuses a range with a hole; the `[bindless] frame` line counts it as `refused by the write walk`. Unbacked PRT pages are mapped and tracked, so they do not cause this. Closes when: the service collects and compares the committed parts of such a surface
- [Bindless entries over untracked surfaces](../../../core/libs/prx/libSceAgcDriver/Graphics/src/TextureService.cpp) - an entry whose surface left the write watch (a host import that cannot keep it, a failed walk at an import or a driver store) or never had it (a host region, memory outside the guest arena and the AMM window) is resolved again at every present, and its guest bytes are compared under the GPU lock. Preparing it early saves the decoding, not the compare. The `[bindless] frame` line counts these entries by cause. Closes when: such a surface is proven unchanged without comparing it under the GPU lock
