# feat(agc): seed a new recompiler folder's pipeline cache from the newest older one

### What

The shader cache folder is keyed by a hash of the recompiler's sources (`ShaderDiskCache::SourceVersion`), and since #6771 the Vulkan pipeline cache file (`vk-pipelines-<vendor>-<device>-<driver>-<uuid>.bin`) lives in that folder. Any recompiler change therefore starts the pipeline cache empty, and every pipeline of the title goes through the driver compiler again. For PPSA38500's compute pipelines of about 1M SPIR-V words that is 40-100 s each on NVIDIA. The driver keys what it stores by the SPIR-V and the pipeline state, so the entries of the old folder are still the right ones for every shader the recompiler change did not touch.

**Why:** a recompiler change that alters a few shaders should cost the pipelines of those shaders, not the whole title. No new instruction semantics and no change to what a pipeline is built from.

**How:** in the `PipelineCache` constructor, once per folder, the file of the same name (same vendor, device, driver and cache UUID) in the sibling folder whose file was written last is merged into the live cache with `vkMergePipelineCaches`.
- It merges instead of seeding the initial data, so a folder that already holds a small file of its own (a first boot that ran before this change, say) gets the sibling's entries too. The saver then writes the merged cache to this folder's own file, as it does for any merge.
- `<file>.seeded` next to the cache file records the outcome (the sibling's folder name, `refused <folder>` or `none`) and stops the merge from repeating. The sibling file is only read.
- The sibling goes through the same validation as the folder's own file (magic, format, length, checksum, Vulkan header vendor, device and UUID). An invalid, truncated or foreign-device file is ignored with a log line and leaves the `refused` marker. A file that cannot be read at all leaves no marker, so the next start tries again. Only the newest sibling is looked at, so a refused newest sibling does not fall back to an older one.
- Seeding runs only where the folder's own file is loaded (`loadFromFile`), so `agc_frame_replay --cold-pipelines` and a windowless device without `APS5_HEADLESS_PIPELINE_CACHE` stay cold.
- `APS5_NO_PIPELINE_CACHE_SEED=1` skips it (ENVIRONMENT.md row added). `USAGE.md`'s shader cache paragraph says what the first start of a new folder does.
- The marker, sibling listing and modification times go through `NativeCachePath_nid_no_patch` on Windows, like the cache file itself, so a cache path past MAX_PATH is handled the same way.
- `std::bad_alloc` propagates, as the startup allocation test requires. Any other exception skips seeding with a log line.
- `Recorder.cpp`'s `agc_pipeline_cache_file` and `agc_pipeline_cache_header` counted every file of the version folder to find the cache file; the marker is a second file there, so both now count `.bin` files.

**Risks:**
- Size. #6771 moved the file into the version folder because it only grew (965 MB for PPSA05684, all of it loaded at device creation). Seeding brings back a milder form of that: a new folder starts from the newest older file, so the file keeps every entry that file held, used or not, and is only dropped when its folder ages out (14 days unused). There is no cap. On PPSA38500 the file is 65 MB. `APS5_NO_PIPELINE_CACHE_SEED=1` is the way out, and the debt fragment records the gap.
- Driver. Measured on NVIDIA only. #11106 reports a Linux NVIDIA driver (615.78.08) that serves a saved file only partly, and a driver may refuse the file or not hit its entries. A refusal logs and leaves a marker; a partial hit costs what it cost before.
- A folder started by two processes at the same moment can merge twice. That is harmless, the second merge adds nothing.
- Startup reads the sibling file once per folder (65 MB here).

### Tested
<!-- OS, title or homebrew, what was checked. "Not tested" is a valid answer. A performance change: the summary lines of main and of this PR from the same machine and scene, with the traces attached, captured as the Performance report issue form describes. -->
Windows 11 Pro (build 26300), NVIDIA GeForce RTX 3090 (driver 621.40), MinGW-w64 GCC 16.2.0, Ninja, Release, `-DBUILD_TESTING=ON`, on `main` `ea49f32e89`. Every GPU test log shows `Selected GPU name=NVIDIA GeForce RTX 3090`.

**Tests.** Ten new modes of `agc_pipeline_cache_allocation_tests` (`tests/PipelineCacheFailures.cpp`, registered in its cmake fragment as `agc_pipeline_cache_own_file` and `agc_pipeline_cache_seed_*`) run against the test's fake Vulkan device, each in its own temporary cache folder:
- `seed_merge`: a sibling folder's valid file is merged exactly once, the live cache holds its entries, the marker names the sibling, the folder's own file is written only by the saver and then holds the merged cache, and the sibling file is byte-identical afterwards.
- `seed_newest`: with two siblings, the one whose file was written last is merged.
- `seed_once`: a second start of a seeded folder does not merge again even when another sibling became newer, and the folder's own file loads as saved.
- `seed_invalid`, `seed_foreign`, `seed_truncated`: a sibling with a wrong magic, one written for another device (valid checksum, other device ID in its Vulkan header) and one cut to 100 bytes are not merged, leave `refused <folder>` as the marker, and are not looked at again on the next start, though an older valid sibling exists.
- `seed_optout`: `APS5_NO_PIPELINE_CACHE_SEED` stops the merge and writes no marker, and the folder still seeds once the variable is gone.
- `seed_unloaded`: a cache created with `loadFromFile = false` neither merges nor writes a marker.
- `seed_alloc`: an allocation failure right after the merge propagates as `std::bad_alloc`, leaves no Vulkan cache and no marker behind, and a retry seeds.
- `own_file`: a folder with no sibling gets the `none` marker, saves its own file, and loads it as saved on the next start.

The existing five allocation modes (`startup`, `now`, `busy`, `destructor`, `worker`) set the opt-out switch, so they test what they tested before; `startup` would otherwise have spent its injected failure in the seeding code instead of the saver start.

`agc_pipeline_cache_file` (real device) gains a block: two pipelines saved by one cache are moved to a sibling folder, a new cache of the real folder holds both pipelines without compiling them, and with the opt-out set it holds neither.

```
ANYPS5_REQUIRE_VULKAN=1 ANYPS5_NO_SHADER_CACHE=1 VK_LOADER_DEBUG=layer ctest --test-dir build -R "<every test of agc_driver_recorder_tests, agc_tessellation_pipeline_cache, and the 16 tests of agc_pipeline_cache_allocation_tests>" -j 6 -V
```
- this PR: 182/182 passed. That is 165 tests of `agc_driver_recorder_tests` (among them `agc_pipeline_cache`, `agc_pipeline_cache_file` and `agc_pipeline_cache_header`), `agc_tessellation_pipeline_cache`, and the 16 of the allocation executable: the 5 existing modes, `agc_pipeline_cache_read_retry` (Windows only) and the 10 new ones.
- Before the `.bin` filter in `Recorder.cpp`, `agc_pipeline_cache_file` and `agc_pipeline_cache_header` failed with "does not hold exactly one pipeline cache file" (the marker); with it they pass.
- I have not run these tests on an unmodified `main` build here, so there is no side-by-side log; the new tests do not exist on `main`.

`python tools/check_conventions.py` and `python tools/debt_fold.py --check`: clean. The change adds no code comments; the gaps are in the debt fragment `docs/dev/debt/changes/feat-agc-pipeline-cache-seed.md`.

**Measurements.** In game on PPSA38500, same machine, with an earlier local build of this change. That build differs from this branch in three ways: it also seeded a cache created with `loadFromFile = false`, it wrote the marker when the sibling could not be read, and it used plain paths on Windows. The title was not run from this branch's build, and it was run on a local tree that also carries other open PRs.
- First boot after the change, with an older folder present: the new folder's own file (3.7 MB) merged with the sibling's (65 MB) gave 65 MB, so nearly all of its entries were already in the sibling's.
- After a recompiler change: 34 of the first 60 pipelines over 100k SPIR-V words built in under 1 s. The others were programs no earlier run had reached.
- Every program that both runs reached had identical SPIR-V, which is what the driver keys on.

This is a start-up cost, not a frame time, so it is titled `feat` rather than `perf`: the `aps5-summary.jsonl` lines of a `main` and a change capture of one scene would not show it, because both captures run after the pipelines are warm.

Overlap: #18082 (re-land of pipeline cache persistence with pipeline binaries) also edits `PipelineCache.cpp`, `PipelineCache.hpp`, `PipelineCacheFailures.cpp` and the allocation cmake fragment: the constructor, `readFile` and the region from `readHeader` to `load`. It conflicts with `main` already, so whichever merges second rebases. It stores pipeline binaries, not the driver cache, and does not seed from another folder. No open or closed PR or issue I found merges one folder's pipeline cache file into another's; #6771 (merged) made the file per version, #4915 (merged) merged the file instead of overwriting it, and #11106 is the NVIDIA report above. `tools/pr_overlap.py --branch feat/pipeline-cache-seed --base main` stopped after fetching 1,099 of 2,102 pull request heads (it cannot fetch the head of #24048), so the overlap list above is from a manual search.

Not run yet with `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`: no Khronos validation layer is installed on this machine. That run (main and this PR, comparing `VUID-` lines) is still owed.

PPSA38500: the title where the cost was measured. This PR fixes no stop; it removes the pipeline rebuild that every recompiler change added to its start-up.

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
