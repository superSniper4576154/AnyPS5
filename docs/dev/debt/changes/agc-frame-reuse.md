# libSceAgcDriver

## add Functional

- [Late drain of indirect arguments](../../../core/libs/prx/libSceAgcDriver/Execution/src/Driver/Draw/Draw.cpp) (libSceAgcDriver) - off by default behind `APS5_LATE_INDIRECT_DRAIN`: an indirect draw whose arguments or count a queued item writes drains queue 0 at its packet, even when the committer binds the arguments on the GPU and the front end never reads them. Closes when: a run of a title that writes its indirect arguments on queue 0 renders the same picture with the switch on and the switch becomes the default.
- [Dispatch insert guard](../../../core/libs/prx/libSceAgcDriver/Execution/include/Driver/Dispatch/DispatchInsertGuard.hpp) (libSceAgcDriver) - off by default behind `APS5_DISPATCH_INSERT_GUARD`: the dispatch cache stores every capture of a compute program, also when none of the program's captures ever hit because its user data words change every frame. Closes when: a run shows no lost dispatch cache hits with the switch on and the switch becomes the default.
