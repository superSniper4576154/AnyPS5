Boot progress update on PPSA38500 — AMD host, complete (non-sparse) dump.

## System

- Windows 11 (build 26300), AMD Ryzen 9 9950X3D, NVIDIA GeForce RTX 3090 (driver 621.24), 128 GB
- Content version 01.002.001, all archives fully populated (no sparse regions)
- AnyPS5 `main` at `288e9507a0` plus open PRs: #27532, #27543, #27560, #27648, #27649, #27590, #27563, #27457, #21238, #21763 (which carries #21240 and #21745), #24077, #24070, #26174, #24826 (without its test registration). Converted with `--windows --to-intel`.

## Findings

| finding | detail |
|---|---|
| Bundled modules are SELF in this dump | `sce_module/libc.prx` and `sce_module/libSceNpCppWebApi.prx` are SELF containers and the relinker skips them (`Skipping SELF container`). Without them the eboot falls back to AnyPS5's libraries and stops at `unresolved ELF import d-chdeX3Qmc from libSceNpCppWebApi.prx`. Unwrapping both with `tools/unwrap_self.py` and relinking with `--sce-module-path` pointing at the unwrapped copies gives "Converted modules: 2" and the import resolves. |
| Fixed-mapping overlap on AMD is the AMM range | The abort `fixed mapping 0xf000000000+0xd00000 overlaps a registered guest allocation 0xb617000000+0x41e9000000` is unchanged with #27543 applied: on this host that span is AnyPS5's own AMM range, as the other AMD report in this thread found. #27590 gets past it. |
| The title renders | With #27590 the title presents a steady 30 fps (33.3 ms) for 50–70 s with live audio (the screen stays dark: intro or loading). |
| Then the frame cost climbs | From about 52–70 s, `Driver.Packet` per frame rises from 33 to ~150 ms (`pipeline_drain` ~40–70 ms, `Driver.Dispatch` ~60–96 ms), presents drop to ~10 fps and stop at about 90–110 s. Queue worker 0x0 is at 95–100 % throughout. |
| The crash is the title's own hang watchdog | 30 s after presents stop, a worker writes to address 0 at eboot `0x8bd3a40` (`mov dword [0], 0x4d8bd421`). The watchdog thread (loop at eboot `0x847c400`) sleeps 1 s per round and force-crashes after 30 rounds in which the heartbeat timestamp at `0xe0e75d0` did not change; the main loop writes it at `0x1a1d802` and `0x21d15d1`. |
| What the main loop waits for | One thread spins at eboot `0x255e78` (originally MONITORX/MWAITX; after `--to-intel` a `pause` + `scePthreadYield` loop, 31.7 M calls) for a 64-bit ticket in a table at `0xe3bf118` to reach its value. The ticket is written by the GPU: the producer at eboot `0x8524e22` patches an end-of-pipe RELEASE_MEM to that entry (`sceAgcQueueEndOfPipeActionPatchAddress` / `PatchData`) and submits it with `sceAgcDriverSubmitAcb`. |
| Queue 0 stalls inside one submission | With `APS5_TRACE_GPU=1`, queue 0 executes one submission (serial 3149) whose sub-buffers run seconds apart (95.4 s → 107.6 s → 108.4 s → 114.2 s → 114.5 s → 120.1 s), then nothing. The compute queues 0x20–0x50 wait on labels queue 0 writes. At the crash, queue worker 0x0 is parked on a condition variable. |
| The gaps line up with pinned AMM ranges | Each gap coincides with `[gpu] leased allocation 0x80…+… still pinned after 8 recorder syncs`, always on ranges inside the AMM window #27590 reserves at `0x80000000000`. `GuestAllocationsRequireUnpinned` keeps waiting (up to `APS5_PIN_WAIT_MS`, 60 s by default) while the title's watchdog fires at 30 s, so the pin wait never reaches its own error. |

## Ruled out

- `APS5_LABEL_REAP_ALL_QUEUES=1`, `APS5_DRAIN_COMPLETION_LABELS=1`, `APS5_LABEL_SUBMIT_NOW=1` together: same stall at the same point.
- `--to-intel` (2 MWAITX, 3 MONITORX lowered): same stall.
- `APS5_OUTPUT_RESOLUTION=1920x1080`: same stall (the title keeps 3840x2160).
- #24077, #24070, #26174, #24826 (lost-wakeup fixes): same stall.
- `APS5_STALL_WATCHDOG_SECS=15`: no queue reported waiting in WAIT_REG_MEM.
- `pack/story000_bvh4/` holding only `story000_bvh4.rpf`: that file is a content change-set list pointing into the levels archives; the retail package has no `_concat` there either.

## Local experiments (not PRs)

- Added the retiring check to `GuestAllocationsAcquireMapped_nid_no_patch`, the gap #6565 names: the warnings persist.
- Ported #12157's span query (the driver answers whether a live or parked import maps the mutated bytes), counting only lease snapshots taken at or before the retiring mark, since #6565 leaves the range out of later ones: the title presents at 30 fps until about 70 s instead of 52 s, but the warnings and the stall remain.
- Next: find which holder still pins those AMM ranges (old snapshot or an import covering the span).

AI-assisted: yes.
