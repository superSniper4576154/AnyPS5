# fix(shader): build wave64 pixel half-wave scans over helper lanes on 32-lane hosts

### What

A wave64 pixel program on a 32-lane host (NVIDIA, for example) was refused with `v_readlane_b32 of lane 63 is outside the 32-lane host subgroup that runs this wave64 program`. The read was the end of a half-wave scan (row and `v_permlanex16` steps, then `v_readlane_b32` of lanes 31 and 63) whose keys are selected by an `s_wqm_b64` mask. The existing entry-lane proof accepts only keys from non-helper lanes, and a WQM mask also holds helper lanes. Four PPSA38500 pixel shaders hit this: `0x106ccc7000`, `0x106ccdcc00`, `0x106ced0c00` and `0x106cee6800`, each an OR scan in a waterfall loop under WQM.

Semantics: no new instruction semantics. `v_readlane_b32` returns the lane's VGPR whether that lane is active or not (RDNA2 ISA), and the existing narrow-host lowering already makes lane 63 the identity when the keys can only come from launched lanes. This PR widens that proof to masks that may hold helper lanes but no lane the wave does not launch:
- `EntryLaneWalk::LaunchedBit`/`LaunchedWord`/`LaunchedWord64` accept `s_wqm_b64` of the entry EXEC, ANDs, selects and phis of such masks, and ballots of predicates built from them. An OR with anything unproven, or an immediate, still fails the proof.
- Lane 63 is the reduction identity.
- Lane 31 cannot just use the subgroup reduction: Vulkan does not require helper invocations to take part in subgroup arithmetic, but quad operations do include them. So each lane first combines its quad's four keys with `OpGroupNonUniformQuadBroadcast`, then the subgroup reduction runs.
- Only idempotent integer reductions take this path (`umin`, `umax`, `smin`, `smax`, `and`, `or`). An add would count a key once per lane of its quad, and floating reductions are excluded, so both still throw. So does a mask that may hold unlaunched lanes.
- The path is taken only in pixel programs on a host whose subgroup is exactly 32 lanes and that supports `GroupNonUniformQuad` and `GroupNonUniformArithmetic`. Every other case keeps the code it had.

Overlap: open PRs #25404, #25660, #25419 and #25609 also touch narrow-host lane reads. All four change Wave32 compute masks or `v_readfirstlane`, and none reaches a wave64 pixel lane-63 read, so this PR does not depend on or duplicate any of them.

Limitations: the quad combine assumes every quad in the subgroup reduction has at least one non-helper lane that runs the reduction, which holds for the pixel quads Vulkan launches. Not checked against console hardware (it changes how the host emulates a cross-lane read, not what the instruction does).

### Tested
<!-- OS, title or homebrew, what was checked. "Not tested" is a valid answer. A performance change: the summary lines of main and of this PR from the same machine and scene, with the traces attached, captured as the Performance report issue form describes. -->
Windows 11 Pro (build 26300), NVIDIA GeForce RTX 3090 (driver 621.40, subgroup size 32), MinGW-w64 GCC 16.2.0, Ninja, Release, `-DBUILD_TESTING=ON`, on `main` `61426d5bf1`. Every test log shows `Selected GPU name=NVIDIA GeForce RTX 3090`.

`verifyHalfWaveReduction` in `tests/ShaderMemory.cpp` (run by `agc_shader_memory`) adds these cases on a 32-lane host with quad operations:
- A UMin scan and an OR scan of keys under `s_wqm_b64` now build: one subgroup reduction and at least four quad broadcasts.
- These still throw the lane-63 refusal: an IAdd scan under WQM; WQM keys whose upper word was set to every lane; a loop initialised with every lane; a scan selected by a compare under the all-lanes EXEC.

```
ANYPS5_REQUIRE_VULKAN=1 ANYPS5_NO_SHADER_CACHE=1 VK_LOADER_DEBUG=layer ctest --test-dir build -R "<87 tests: every agc_shader_memory_tests case, read/write/first lane, permlane16, inactive lane read, exec host lanes, wave32 subgroup/exec lane bits, pixel helper lanes and lane masks, image/buffer/global/LDS/BDA atomics, shader disk cache>" -j 8 -V
```
- this PR: 87/87 passed.
- `main` + only the unrelated change of another branch of mine (8/16-bit image atomics; it does not touch cross-lane code), same tests: 88/88 passed, without the new cases.
- this PR's test with `SpirvAluEmitterMath.cpp` reverted to `main`: `agc_shader_memory` fails on `v_readlane_b32 of lane 63 is outside the 32-lane host subgroup that runs this wave64 program at one lane per invocation`, so the new cases reproduce the refusal.

`python tools/check_conventions.py` and `python tools/debt_fold.py --check`: clean. `python tools/pr_overlap.py --branch`: no line overlap with any open PR that merges with `main`. It cannot compare 56 PRs that conflict with `main` and share `ShaderMemory.cpp`, or, for #12324, #15343, #22439 and #25609, also `SpirvAluEmitterMath.cpp`. None of those four touches the half-wave scan match or the entry-lane proof.

Not run yet with `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`: no Khronos validation layer is installed on this machine. That run (main and this PR, comparing `VUID-` lines) is still owed.

PPSA38500: the four shaders above prepare instead of refusing (967,609 SPIR-V words). That was checked on a local integration branch that also carries other open PRs, not on this branch alone.

### Checklist
<!-- Rules behind each item: https://github.com/boykopovar/AnyPS5/blob/main/CONTRIBUTING.md -->
- [x] Based on current `main`; no other open PR implements the same functions
- [x] One topic per PR; follow-ups go in a new PR
- [x] No comments in code except [technical debt](https://github.com/boykopovar/AnyPS5/blob/main/docs/dev/CONVENTIONS.md) and the licence notice of code adapted from upstream (see AGENTS.md)
- [x] Unimplemented paths throw (`NotImplemented_nid_no_patch`); silent stubs are listed under Silent stubs in their library's [technical debt](https://github.com/boykopovar/AnyPS5/tree/main/docs/dev/debt) file
- [x] No notes, investigation `.md` files or images added to the repository (attach them to this PR)
- [x] New third-party code is a submodule built from source
- [x] Generic behaviour, not specific to one title
- [x] Depends on: none
- [x] Fixes: none
- [x] Unblocks: PPSA38500 #27523
- [x] GPUs tested: NVIDIA GeForce RTX 3090, driver 621.40, Windows 11
- [x] AI-assisted: yes
