# libSceAgcDriver

## add Opt-in draw paths

- [Kept render passes](../../../core/libs/prx/libSceAgcDriver/Graphics/src/BindlessTable.cpp) (`APS5_KEEP_RENDER_PASS`) - opt-in. A bindless heap publication that records nothing keeps the open render pass, and a bindless heap draw adds the mip and layer ranges its served entries view to its pass reads instead of forcing a new pass, so sampling one mip while rendering another keeps the pass; a 3D view counts as every depth slice. When the service cannot name them (per-use or unmapped entries, entries added since the table was last checked) the draw forces a break as before. Indirect draws whose records need no GPU rewrite continue it too; those rewritten on the GPU still force a break. Other forced breaks are unchanged. Off by default: no title run has shown it changes no frame. Closes when: a PPSA38500 run with the switch shows the same frames as without it and fewer render passes on the `[draws]` line.
