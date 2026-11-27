Status report on PPSA38500 (content 01.002.001) from another Windows host, as of 2026-11-27.

**Host:** Windows 11 (build 26300), AMD Ryzen 9 9950X3D, NVIDIA GeForce RTX 3090 (driver 621.40), 128 GB.
**Build:** AnyPS5 `main` merged at `2a3d3afab5`, plus these open PRs: #27532, #27543, #27560, #27648, #27649, #27590, #27563, #27457, #21238, #21763, #24077, #24070, #26174, #24826, #27821, #26196, #22027, #27779, #26210, #27829. Converted with `--windows --to-intel`; the bundled `sce_module` SELF files were unwrapped first.

## Where it gets

The title boots, passes the title screen and prompts, renders the intro and the GTA VI loading art at 30 fps, and starts loading the story at around 50 s. It does not get past loading yet. From about 80 s, queue 0 spends nearly all its time inside single dispatches while their pipelines compile, presents stop, and the title's own 30 s heartbeat check force-crashes the process (`mov dword [0], 0x4d8bd421` at eboot `0x8bd3a40`).

## Blockers found, in the order they appear

| # | blocker | status |
|---|---|---|
| 1 | Fixed mapping overlapped the AMM range on an AMD host | fixed by #27590 |
| 2 | Bundled `libc.prx` / `libSceNpCppWebApi.prx` are SELF and get skipped; the eboot then stops on `d-chdeX3Qmc` | fixed by unwrapping them with `tools/unwrap_self.py` |
| 3 | 336 pixel stages per run refused with `GetSamplerResource dword 0 is not a valid runtime value` | gone with #27779 (0 per run) |
| 4 | Queue 0x20 compiling a 451,214-word compute pipeline synchronously; the cross-queue hand-off labels stall and the watchdog fires | `APS5_ASYNC_DRAW_COMPILE=1` gets past it |
| 5 | The draw committer compiling large graphics pipelines synchronously | `APS5_ASYNC_PIPELINE_WORDS=32768` with #26196 gets past it |
| 6 | `sceAmprAprCommandBufferReadFile` returns `SCE_KERNEL_ERROR_EBUSY` when the 98,560-byte APR command buffer is full (about 4,000 commands); the title asserts with `int 0x41` | fixed locally: ReadFile grows a full buffer through `EnsureCommandCapacity`, as the other appends do |
| 7 | `unsupported color format 17 number type 0 component swap 1` (alternate-swap 1_5_5_5 target) | fixed by #27829 |
| 8 | `atomic image descriptor uses an unsupported format 5` (8_UINT image atomic in a pixel shader) | implemented locally: 8/16-bit integer image atomics emulated on the texel under the existing atomic lock; under test in-game |
| 9 | `v_readlane_b32 of lane 63 is outside the 32-lane host subgroup that runs this wave64 program` (4 pixel shaders, a half-wave OR/min scan over a WQM mask) | implemented locally: the mask is proven to hold only launched lanes, then quad broadcasts plus a subgroup reduce; the 4 shaders now prepare (967,609 words each) |
| 10 | The `ValidateSampleMask` refusal (quad-varying sample mask, early tests, program writes memory) | implemented locally: true early tests when the draw writes no depth/stencil, masked pixels demoted before their stores; draws that write depth/stencil still refuse with a precise message |
| 11 | `VGT_SHADER_STAGES_EN=0x2030` geometry pipelines (21 per run) | open: this is NGG geometry, not legacy ES-GS-VS; the refusal now names the input primitive type, so the next run says which type to add |
| 12 | 5× `GetImageResource dword 0` with the descriptor chosen through constant-buffer loads (nested offset) | in progress: the descriptor web cannot rebuild ReadConstBuffer values |
| 13 | Device lost after 5–8 min when compute dispatches are skipped while their pipelines build | avoided: a new `APS5_ASYNC_COMPUTE_WAIT=1` builds in the background but waits instead of skipping |

## The remaining blocker: pipeline compile time

This title's compute shaders recompile to very large SPIR-V. In one 15-minute run, 177 pipelines over 100k words were built, taking 687 s in total. One was 1,096,980 words and took 96 s; the 150k–270k-word ones take about 4 s each. Pipelines that finish persist through the pipeline journal (620 → 851 entries over the last runs, replayed in about 1 s at startup), so every run gets further. Next I'm testing creating the largest compute pipelines with `VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT`, which trades run time for compile time.

## Per-dispatch cost of the 31,000-entry image table

Measured with a per-step timer:

| step | before | after |
|---|---|---|
| Whole table | 940 ms | 171 ms |
| Byte compares of untracked snapshots in the AMM window | 8 GB per dispatch | none, when a compare already ran after the queue's ordering point |
| `GuestMemory::Accessible` (mapper window had no page span; every check was a `VirtualQuery`) | 210 ms | 3.8 ms |
| `FlushPending` scan of pending storage images | 145 ms | 4.7 ms (sorted index) |

Patches for items 6 and 8–10 and for the table work are ready, and I plan to open them as PRs.

AI-assisted: yes.
