# libSceAgcDriver

## add Opt-in draw paths

- [Stable address space](../../../core/libs/prx/libSceAgcDriver/Graphics/src/GuestBufferMemory.cpp) (libSceAgcDriver) - `APS5_STABLE_ADDRESS_SPACE=1` keeps the cached address space across registry changes whose logged spans miss its GPU ranges and hold no GPU range now; not measured in a title. A space whose own ranges changed (freed, unmapped, reprotected or renewed by a pin wait) is still patched or rebuilt under the GPU mutex. In PPSA38500's world (run 20261203-143914) nearly every build followed a pin-waiter drop over a range the space maps, which the switch does not avoid, so those builds keep paying about 28 ms each; the `[space-bumps]` line names the mutation behind them. The rebuild is not moved out of the GPU mutex. A truncated or incomplete change log, a retiring range or more than 4096 changed spans keep the old behaviour.
