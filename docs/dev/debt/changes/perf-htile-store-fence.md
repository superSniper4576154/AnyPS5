# libSceAgcDriver

## add Opt-in draw paths

- [HTILE store fence](../../../core/libs/prx/libSceAgcDriver/Graphics/src/DepthSurface.cpp) (`APS5_HTILE_STORE_FENCE`) - opt-in. Address-based uses with stores lose Write on the HTILE of live depth surfaces unless they declare the range as written or cleared, so a kernel that legitimately stores into a live HTILE through an unbounded address stops the run with a fatal Permission fault instead of being honoured. Whether titles do this is not measured; with the switch unset such stores land as before. Uses that cannot report a blocked store (report-only fault buffers, lean variants that drop fault records) are left unfenced and still waited for. A depth surface whose guest memory was freed stays fenced until it is retired, so a store by a later owner of that memory stops the run.
