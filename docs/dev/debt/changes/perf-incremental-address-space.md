# libSceAgcDriver

## add Opt-in draw paths

- [Incremental address space](../../../core/libs/prx/libSceAgcDriver/Graphics/src/GuestBufferMemory.cpp) (libSceAgcDriver) - `APS5_INCREMENTAL_ADDRESS_SPACE=1` patches the cached address space and reconciles the host imports from change logs instead of walking them; not measured in a title. A free inside a joined import still drops that import and creates new ones for the rest, which is most of what such a patch costs. Every patch that changes the address table still copies the whole table and uploads it again, every build still lists the space's in-place reads for the recorder, and the pin waiter, its span query and the retiring of imports over a freed span still walk all imports. A patch rebuilds whole import windows (8 MiB by default), every range copied per build and every heap mirror, so a space with many of those gains less. While the verify switch checks a patch, the full build is the one used.
