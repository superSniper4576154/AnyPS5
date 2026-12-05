# libSceAgcDriver

## add Opt-in draw paths

- [Early kept-bytes settle](../../../core/libs/prx/libSceAgcDriver/Graphics/src/Recorder.cpp) (`APS5_EARLY_KEPT_BYTES_SETTLE`) - opt-in. An open batch under half its budget is not counted, so a dispatch that adds more than that inside one hold still waits under `GpuMutex`; draws, which have no unlocked settle, wait under it as before. Closes when: a title run shows the bound waits after a submit near zero with the switch, no slower frames, and the switch is the default.
