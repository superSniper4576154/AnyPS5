Follow-up to my status report above, same host and title (PPSA38500 01.002.001, RTX 3090, driver 621.40).

**Build:** AnyPS5 `main` merged at `ba54f13a78`, plus the same open PRs as before.

## Two fixes are now PRs

- #27887 `fix(shader): emulate image atomics on 8- and 16-bit integer texels` (blocker 8 in my report)
- #27888 `fix(shader): build wave64 pixel half-wave scans over helper lanes on 32-lane hosts` (blocker 9)

## Blockers since the last report

| # | blocker | now |
|---|---|---|
| 8 | `atomic image descriptor uses an unsupported format 5` | 0 refusals per run in game; PR #27887 |
| 9 | `v_readlane_b32 of lane 63 ...` | 0 refusals per run in game; PR #27888 |
| 10 | `ValidateSampleMask` refusal | 0 refusals per run in game |
| 11 | `VGT_SHADER_STAGES_EN=0x2030` NGG geometry | line-strip input (`VGT_PRIMITIVE_TYPE` 3) implemented on the mesh path: a strip of N vertices runs N − 1 GS invocations, with primitive restart. 21 messages per run remain, all at pipeline creation, all naming input primitive type 7. Those stages are prepared at use instead, and none has refused at use so far. |
| 12 | `GetImageResource dword 0` with the T# chosen through constant-buffer loads | implemented: a descriptor web arm whose T# dwords come from `s_buffer_load`, including an offset loaded from another constant buffer, is now rematerialized at the image instruction; image writes and 32-bit atomics are split per arm like reads. 0 refusals per run in game. |

The title still stops at story loading. The cause is still pipeline compile time: queue 0 waits on compute pipelines of up to 1.66M SPIR-V words, and presents stop until they are built.

## Pipeline cache survives recompiler changes

The shader cache folder is keyed by a hash of the recompiler sources, so every recompiler change (any merge of `main` that touches it) started the Vulkan pipeline cache empty, and every pipeline went back through the driver compiler. The driver keys its own entries by SPIR-V and pipeline state, so I now merge the newest older folder's `vk-pipelines-*.bin` into the live cache once per folder (a `.seeded` marker stops it repeating; the older file is only read). After a recompiler change, 34 of the first 60 pipelines over 100k words came from the cache in under a second. The rest were programs no earlier run had reached. Every program seen in both runs had identical SPIR-V. I plan to open this as a PR.

## Shrinking the giant modules

Measured on six captured compute modules of 430k–580k words:
- About 36–48% of the words are image-table `OpSwitch`es. Each guest image op becomes a switch over the runtime image modes, and each arm repeats its own guard, fetch and swizzle decode.
- 11–13% is plain redundancy, such as bounds checks recomputed per load and `x>>0`, `x|0` and similar identities.
- Real math is a small share: about 1.5k `OpFMul` in a 578k-word module.

Two post-passes for modules of 100k words or more:
1. Dominator-scoped value numbering plus identity folds. This saves words but **no compile time**: NVIDIA does its own CSE.
2. Outlining repeated single-entry single-exit regions of 150 words or more into `DontInline` functions. Outlining into ordinary functions made the compile *slower* (61 s against 26 s): NVIDIA inlines them and the binary grew. It honours `DontInline`, so each region is compiled once.

Offline, on the six captures: 58–61% fewer words and 2.2–3.6× faster `vkCreateComputePipelines`; for example, 578k → 245k words and 28.6 s → 12.7 s. Every output passes `spirv-val`.

In game, against earlier runs with the same settings, the shrink is smaller, because many modules repeat less:

| cold size | pipelines | words | compile time |
|---|---|---|---|
| 100k – 400k | 47 | 228k → 175k | 4.2 s → 3.2 s |
| 400k – 1M | 22 | 572k → 379k | 19.3 s → 12.9 s |
| 1M+ | 1 so far | 1,036k → 744k | 42.9 s → 36.1 s |

Real calls raised per-thread local memory on NVIDIA from 48 to 224 bytes, so these shaders may run slower per dispatch; I have not measured frame time yet.

## The next lever: wave64 two-lane fallback

150 programs in the run logs, including the 1.66M-word one, run wave64 as "two lanes per invocation" on the 32-lane host, which roughly doubles their vector code. Every one logs the same reason: an `OpControlBarrier` sits in control flow decided by a load of a variable that is stored in divergent flow. I'm checking whether these variables are guest scalar registers, which hold one value per wave even when stored from divergent flow. If so, the uniformity proof can admit them soundly; anything it cannot prove keeps falling back.

## Smaller notes

- Of the 178 pipelines over 100k words that runs have reached so far, about 28 minutes of compile time remains at current speed. Each run reaches more of them.
- The black screen before save and trophy loading still happens on most launches (3 of 4 in a row). Restarting the process after 90 s gets past it.

AI-assisted: yes.
