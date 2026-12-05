# libSceAgcDriver

## add Opt-in draw paths

- [Host writes during a unit shadow publish](../../../core/libs/prx/libSceAgcDriver/Graphics/src/PublishRanges.cpp) (`APS5_HOST_WRITE_PUBLISH_OVERLAP`) - by default every host write into guest memory (`GuestCopyOut_nid_no_patch`, Ajm decode output, file reads) made while any unit shadow publish is in progress takes the GPU mutex and syncs the recorder, whatever its address; while a scene loads this stalls threads with no GPU memory in reach, such as an audio thread writing decoded samples. `APS5_HOST_WRITE_PUBLISH_OVERLAP=1` waits only when the write overlaps the units a publish in progress copies. It is off by default: whether a host write outside every published unit can still be overwritten by a publish has not been shown either way, and the narrowed wait has not been run in game.
