# libSceAgcDriver

## add Opt-in draw paths

- [Lean compute variant](../../../core/libs/prx/libSceAgcDriver/Graphics/src/LeanShaderVariant.cpp) (libSceAgcDriver) - `APS5_LEAN_SHADER_VARIANT` builds selected compute programs without report-only fault records, address table header re-checks and loop guards, to measure what they cost. A lean program that runs an access outside the address table, an invalid descriptor or a runaway loop gets the same result as the normal build (zeros, a stopped invocation) but the run no longer stops with a message, and a loop without its guard can hang the GPU unless `APS5_LEAN_SHADER_KEEP_GUARDS` names the program; the guard is only kept automatically after the program trips it once. Programs are chosen by address or `all`, not yet by measured time. Closes when: the measuring run's `[lean-variant]` numbers decide which parts move to a verify-only build, and the switch is removed or replaced by that build.
