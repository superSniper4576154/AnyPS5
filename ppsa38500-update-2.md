Second update on PPSA38500 (content 01.002.001), same AMD host. The earlier stall is understood now: it is several separate blockers, most of them fixable. The title now reaches the story loading screen and loads for several minutes.

## System

- Windows 11 (build 26300), AMD Ryzen 9 9950X3D, NVIDIA GeForce RTX 3090, 128 GB
- AnyPS5 `main` merged up to `2a3d3afab5`, plus the open PRs from the first post and #27821, #26196, #22027, #27779, #26210, #27829

## Findings

| finding | detail |
|---|---|
| The pin warnings were a side issue | The "still pinned" AMM leases go away with a span check, but the stall stays. Not the cause. |
| Freeze 1: a compute pipeline compiled on a queue worker | The stall is queue 0x20 inside `nvgpucomp64` compiling a 451,214-word compute pipeline. Every compute queue hands off to queue 0 through labels at `0x10042787a0`–`0x1004279180`. Queue 0 waits for queue 0x20's done label, so the frame chain stops and the title's 30 s watchdog fires. The title has several 166k–451k-word compute shaders that take 9–16 s each in the NVIDIA compiler; 125k-word ones take 0.7–1.5 s. The others in the chain are pipeline-cache hits from earlier runs (7 ms), which is why every run froze at the same command. `APS5_ASYNC_DRAW_COMPILE=1` builds them in the background; they finish in 9–16 s and land in the cache. |
| Freeze 2: the same on the draw committer | With compute deferred, the next stall was `draw-commit` inside `nvgpucomp64` and queue 0 blocked in `DrawPipeline::enqueue`. `APS5_ASYNC_PIPELINE_WORDS=32768` (with #26196) defers those builds too. |
| #27821 is this title | Issue #27705 (REWIND submits waiting for the whole preparation pool) is this title. #27821 applies cleanly and is in the build above. |
| Guest assert: AMPR ReadFile EBUSY | The title fills a 98,560-byte APR command buffer with about 4,000 commands, averaging 24–26 bytes each. `sceAmprAprCommandBufferReadFile` then returns `SCE_KERNEL_ERROR_EBUSY`, and the title asserts (`int 0x41`) on any non-zero result. The other appends grow a full buffer through `EnsureCommandCapacity`; ReadFile does not. Making ReadFile grow the same way removes the assert. |
| A bindless table costs 0.6–1 s per dispatch, under the GPU mutex | Some compute dispatches bind about 31,000 image-table entries. Per table: about 20,000 untracked snapshots in the AMM window, each re-proved by a full byte compare (8 GB per dispatch, 430 ms). `GuestMemory::Accessible` costs 6.5 µs per entry because the mapper window has no page span, so every check is a VirtualQuery (210 ms). `FlushPending`'s linear scan of pending storage images costs 145 ms. The other queues and the draw committer wait behind it. |
| Missing render-target format | `unsupported color format 17 number type 0 component swap 1` aborts during loading. Open #27829 is exactly this and fixes it. |
| Refusals that end the process during loading | A pixel-shader image atomic on `8_UINT` (`atomic image descriptor uses an unsupported format 5`, shader `0x106e0bc000`). A quad-varying sample mask from a pixel program with early tests that writes memory (the `ValidateSampleMask` Require). With `APS5_SKIP_REFUSED_DRAWS=1` the first one is skipped; the second is thrown outside that path. |
| Device lost with deferred compute | With `APS5_ASYNC_DRAW_COMPILE=1`, two runs lost the device (`vkQueueSubmit` -4) after 5–8 minutes. The device-fault report has only shader instruction pointers, no fault address. Without compute deferral (graphics still deferred) it did not reproduce in the run tested. Suspect: a skipped dispatch leaves indirect arguments unwritten. |

## Local experiments (not PRs yet)

- Untracked-snapshot compare memo. A snapshot of memory outside the write watch, compared equal by a compare that started after the calling thread's ordering point (`CollectSince`), is accepted for later lookups on any thread. The driver-side key (NewestStamp, ForgetSerial, recorder write note) must be unchanged and no write may overlap the snapshot. This is the rule shared collect walks already use. 8 GB to 0 per dispatch on half the dispatches; table time 940 → 171 ms when it applies.
- A page span for the AMM mapper window in `PageStates`, invalidated by the same registry invalidator and access observer as the arena: access check 210 → 3.8 ms per table.
- A sorted index with prefix-max reach for the pending storage images in `FlushPending`: 145 → 4.7 ms per table.
- Diagnostics: `APS5_WAIT_WATCH` (queues blocked over 5 s, with address, reference and memory value), `APS5_GPU_LOCK_WATCH` (OS thread holding the GPU mutex over 5 s), `APS5_LABEL_WATCH_ADDR` (1 ms label sampler), and a per-outcome trace for `APS5_TRACE_LABEL`.

## Where it stands

The title loads for several minutes but falls behind: the draw committer climbs from 0.8 to 10.6 ms per draw, and compute holds the GPU mutex for seconds. With the watchdog left in place it still fires around 210 s. Next: implementing the two refusals above (8/16-bit image atomics, the quad-varying sample mask), porting #25404 (lane-63 `v_readlane` on a 32-lane host), #22439/#26630 (ES-GS-VS) and #21776, and table reuse across dispatches.

AI-assisted: yes.
