Follow-up to my status report above, same host and title.

**Build:** AnyPS5 `main` merged at `ba54f13a78`, plus the same open PRs as before.

## Two fixes are now PRs

- #27887 `fix(shader): emulate image atomics on 8- and 16-bit integer texels`: blocker 8 in my report
- #27888 `fix(shader): build wave64 pixel half-wave scans over helper lanes on 32-lane hosts`: blocker 9

## Blockers since the last report

| # | blocker | then | now |
|---|---|---|---|
| 8 | `atomic image descriptor uses an unsupported format 5` | under test | 0 refusals per run in game; PR #27887 |
| 9 | `v_readlane_b32 of lane 63 ...` | the 4 shaders prepared offline | 0 refusals per run in game; PR #27888 |
| 10 | `ValidateSampleMask` refusal | implemented | 0 refusals per run in game |
| 11 | `VGT_SHADER_STAGES_EN=0x2030` NGG geometry | open | line-strip input (`VGT_PRIMITIVE_TYPE` 3) implemented on the mesh path: a strip of N vertices runs N − 1 GS invocations, with primitive restart. 21 messages per run remain, all at pipeline creation and all naming input primitive type 7. Those stages are prepared at use instead, and none has refused at use so far. |
| 12 | `GetImageResource dword 0` with the T# chosen through constant-buffer loads | in progress | implemented: a descriptor web arm whose T# dwords come from `s_buffer_load`, including an offset loaded from another constant buffer, is now rematerialized at the image instruction. Image writes and 32-bit atomics are split per arm like reads. Not yet run in game. |

## Compile time is still the blocker

`VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT` on compute pipelines of 150k words or more helps less than I hoped. One run with an empty cache built 91 pipelines in 964 s of compile time:

| SPIR-V words | pipelines | compile time each |
|---|---|---|
| 1M and up | 4 | 77 s average (the 1,096,475-word one took 72 s, against 96 s optimized) |
| 400k – 1M | 22 | 19 s average |
| 150k – 400k | 57 | 4.1 s average, at most 16 s |

The title still does not get past story loading. Queue 0 waits on these compiles until presents stop.

Two changes help the next boot rather than this one:
- The pipeline journal now records a compute pipeline when its build starts, not when it finishes. A pipeline still compiling when the watchdog kills the process is pre-built on the next boot.
- Merging `main` changes the recompiler hash, so every merge starts a new, empty cache. Old cache folders (about 60 GB each here) pile up unless they are pruned.

Next I'm looking at why these programs recompile to 1M+ words of SPIR-V in the first place. Shrinking the module is the fix that helps every host, not just warm caches.

I also hit the black screen before save/trophy loading on 3 of 4 launches in a row. Restarting the process after 90 s gets past it.

AI-assisted: yes.
