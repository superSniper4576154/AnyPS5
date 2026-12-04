# libSceAgcDriver

## add Functional

- [Bindless entries over partly unmapped surfaces](../../../core/libs/prx/libSceAgcDriver/Graphics/src/TextureService.cpp) - an entry whose surface has an unmapped page is resolved again at every present and every use of its table, because write tracking refuses a range with a hole; the `[bindless] frame` line counts it as `write tracking refused`. Unbacked PRT pages are mapped and tracked, so they do not cause this. Closes when: the service collects and compares the committed parts of such a surface
