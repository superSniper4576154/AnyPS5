# libSceAgcDriver

## add Opt-in draw paths

- [Bindless compares with the GPU lock released](../../../core/libs/prx/libSceAgcDriver/Graphics/src/PresentCompares.cpp) (`APS5_UNLOCKED_PRESENT_COMPARES`) - opt-in. A guest store made while the check runs is seen at this present or the next, as before, but the window is longer than one locked check. A draw that takes the mutex during the compares waits under it for the rest of them. Entries rewritten since the last check, with a GPU write pending or seen for the first time are still compared under the mutex. Closes when: a title run with `verify` shows no mismatch that a guest store does not explain, the `present checks` totals show less time under the mutex, and the switch is the default.
