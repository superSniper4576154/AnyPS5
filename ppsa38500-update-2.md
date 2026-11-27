Data from a second host that may help with this. Windows 11, Ryzen 9 9950X3D, RTX 3090, 128 GB, content 01.002.001, `main` at `2a3d3afab5` plus the open PRs listed below.

**`GetSamplerResource dword 0 is not a valid runtime value` goes away with #27779.** Without it I see 336 of these refusals per run. With #27779 applied I see none, and the run reaches the story loading screen. Five `GetImageResource dword 0` refusals with a `Ballot`/`Phi` chain remain, plus four `v_readlane_b32 of lane 63 is outside the 32-lane host subgroup that runs this wave64 program`. It may be worth re-running your 312 captures with #27779.

**A second freeze cause: pipeline compile time, not refusals.** Even with every shader preparing, the frame chain stops. A queue worker sits in `nvgpucomp64` compiling a 451,214-word compute pipeline, and later the draw committer does the same for large graphics pipelines. This title has several 166k–451k-word compute shaders that take 9–16 s each in the NVIDIA compiler; 125k-word ones take 0.7–1.5 s. Every compute queue hands off to queue 0 through labels at `0x10042787a0`–`0x1004279180`. Queue 0 waits on the compiling queue's done label, so nothing presents and the watchdog fires. It froze at the same command every run because the other giant pipelines were already in the pipeline cache. With `APS5_ASYNC_DRAW_COMPILE=1` and `APS5_ASYNC_PIPELINE_WORDS=32768` (plus #26196), the builds finish in the background in 9–16 s and get past that point. With compute deferred, though, two runs lost the device after 5–8 minutes, so deferring only graphics looks safer.

**Further blockers past that point, in order:**

- `sceAmprAprCommandBufferReadFile` returns `SCE_KERNEL_ERROR_EBUSY` once the title fills its 98,560-byte APR command buffer (about 4,000 commands), and the title asserts with `int 0x41`. The other append paths grow a full buffer through `EnsureCommandCapacity`. Letting ReadFile grow the same way removes the assert.
- `unsupported color format 17 number type 0 component swap 1` (alternate-swap 1_5_5_5 target). #27829 fixes exactly this.
- A pixel-shader image atomic on `8_UINT` (`atomic image descriptor uses an unsupported format 5`), and a quad-varying sample mask from a pixel program with early tests that writes memory (the `ValidateSampleMask` refusal). Both end the process; I'm working on both.

Also applied: #27821, which fixes #27705 (this title's REWIND submits waiting on the whole preparation pool), #22027, and #26210.

AI-assisted: yes.
