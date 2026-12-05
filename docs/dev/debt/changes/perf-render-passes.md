# libSceAgcDriver

## add Opt-in draw paths

- [Kept render passes](../../../core/libs/prx/libSceAgcDriver/Graphics/src/BindlessTable.cpp) (`APS5_KEEP_RENDER_PASS`) - opt-in. A bindless heap publication that records nothing keeps the open render pass, and a bindless heap draw that samples no GPU-produced surface no longer forces a new pass. A heap draw whose tables reach a surface still breaks the pass, because the heap does not report which images its slots view, so a hazard against the open pass's attachments cannot be checked; other forced breaks (indirect arguments, staged clears, reads of a bound target) and breaks by a non-draw command are unchanged. The default stays off, because no title run has shown that it changes no frame. Closes when: a PPSA38500 run with the switch shows the same frames as without it and fewer render passes on the `[draws]` line.
