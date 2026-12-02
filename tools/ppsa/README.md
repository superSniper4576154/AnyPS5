# PPSA38500 test loop

Minute-scale feedback on an AnyPS5 change before any long game run. Three tools, from fastest to
slowest; `check-change.ps1` runs them in order and ends with one PASS/FAIL line.

```powershell
tools\ppsa\check-change.ps1            # build + offline replay (~5 min, no game)
tools\ppsa\check-change.ps1 -Smoke     # + in-game smoke run (~10 min, takes the game lock)
```

Exit codes: 0 PASS, 1 FAIL, 2 a build or tool error, 3 the game was locked or already running.

## 1. Offline shader replay (`replay-check.ps1`, `agc_recipe_replay`)

The real compute shaders, recompiled from recorded `compute-ahead` recipes with no game boot:

- **Input**: `E:\raw_dump-pc\replay-set\sample` holds 24 recipes, one per program address and spread
  across sizes: 8 giants (0.8–1.1M words), 5 large, 5 mid and 6 small. They come from a frozen copy of all
  1,872 recipes in `replay-set\all-ahead`; the game prunes its own folder to 1,024.
  `pick_replay_set.py SOURCE DEST` makes a new sample.
- **Per recipe**, `agc_recipe_replay` (built from `core/libs/prx/libSceAgcDriver/tools/RecipeReplay.cpp`):
  1. decodes the recipe (`ComputeAhead::DecodeRecipe`), deserializes the `RecompileRequest` and retargets it
     to a headless device that ran the float-control probes, the same target the game's device gives;
  2. recompiles it (`ComputeAhead::MaterializeRequest`) with `ANYPS5_NO_SHADER_CACHE=1`, so it is cold and
     deterministic;
  3. measures SPIR-V words, functions, blocks of the entry point, `OpFunctionCall`s, and the
     `DontInline` BDA helpers;
  4. runs `spirv-val` (SPIRV-Tools, linked into the tool only; the build keeps `ANYPS5_ENABLE_SPIRV_TOOLS=OFF`
     like the game's build, because that option also makes the recompiler run spirv-opt);
  5. times `vkCreateComputePipelines` on the module with a per-run `OpSourceExtension` tag, so no driver
     or application cache serves it;
  6. reports the pipeline identity, and whether it matches the one the game recorded when the recipe
     comes from the same recompiler version.
- **#27811 hazard**: `hazard_27811` is set when a two-lane module (wave64 on 32-wide host subgroups,
  not spanned) calls a `DontInline` BDA helper such as `read_bda_span`. On NVIDIA, lanes 32–63 then come back
  wrong. `SpirvBdaRead.cpp` emits those helpers `DontInline` itself, so every such module is exposed;
  a new one fails the comparison.
- **Verdict** (`replay_compare.py BASELINE CURRENT`). FAIL on:
  - a replay error or a spirv-val failure;
  - words grown by more than 2% or entry-point blocks by more than 5%;
  - a new #27811 hazard;
  - summed pipeline time up by more than 25%, or summed recompile time up by more than 50%.

  A single pipeline more than 1.5× and 5 s slower only warns. Changed identities are reported, not
  failed.

```powershell
tools\ppsa\replay-check.ps1                               # compare with E:\raw_dump-pc\replay-set\baseline.jsonl
tools\ppsa\replay-check.ps1 -SaveBaseline                 # on a known-good build: store the reference
tools\ppsa\replay-check.ps1 -Env APS5_SPIRV_OUTLINE=0     # try a setting against the baseline
tools\ppsa\replay-check.ps1 -NoPipeline                   # recompile + spirv-val only (~1 min)
```

Each run writes `E:\raw_dump-pc\replay-set\runs\<time>\replay.jsonl` (one JSON object per recipe) and
`verdict.json`. The baseline is per machine and driver; store a new one after a driver update.

## 2. In-game smoke run (`smoke-run.ps1`, `smoke_summary.py`)

Deploys a build's `.prx` files (copied and verified, like `deploy-and-run.ps1`) and starts
`D:\a5\run-ppsa38500.ps1` (`app-nowd.exe`, the usual environment). It waits for the save/trophy load,
lets the game load story for `-CheckpointMin` minutes (default 5) or until the early-stop detector
knows the verdict, samples the game's private bytes,
closes the game so it saves its pipeline cache, and summarizes the archived run:

- how the run ended: clean, FATAL, guest assert or watchdog;
- boot time to the `[trophy]` load;
- lookahead hits and misses;
- summed `Vulkan.ComputePipeline` seconds;
- the highest queue-0 submission reached;
- RAM at the checkpoint.

FAIL on:
- a crash or assert, or the checkpoint not reached;
- against `E:\raw_dump-pc\replay-set\smoke-baseline.json`:
  - boot more than 1.5× and 60 s slower;
  - queue 0 under 80% of the baseline's submissions;
  - RAM over 125%;
  - more than twice the lookahead misses, plus 5.

- **Game lock**: the install is shared. The run refuses to start while `E:\raw_dump-pc\GAME-LOCK.txt`
  exists or `app-nowd`/`app` is running, writes the lock while it runs, and deletes it afterwards,
  failures included.
- **Timing hygiene**: `APS5_PROFILE_DRAW` and `APS5_WAIT_WATCH` are cleared. Their logging costs
  queue-0 time (discussion #27759), so pass them with `-Env` only when diagnosing.
- **Warm vs cold**: a recompiler change gives a new, empty shader-cache folder, so the first boot of
  that build is cold (about 5 minutes of registration). The smoke run sees this in the first
  `[shader-disk-cache]` window (more misses than hits) and raises its limit by `-ColdExtraMin` (8) minutes;
  its boot time is then a cold boot, so run it twice to compare warm numbers.

- **Early stop**: `smoke_summary.py --watch` follows `run.log` beside the game and ends the run as soon
  as the verdict is known; `-CheckpointMin` stays the upper bound and `-NoEarlyStop` runs it in full.
  `-SaveBaseline` always runs in full.
  - FAIL at once on:
    - a FATAL, an uncaught C++ exception, a guest assert;
    - Vulkan device lost (`Vulkan result -4`, `[device-fault]`);
    - a recorded batch still running on the GPU after `-GpuHangS` (60);
    - more lookahead misses than the baseline allows.
  - FAIL after the `[trophy]` load when no present is reported for `-PresentStallS` (90) or queue 0 does
    not advance for `-QueueStallS` (90). The longest healthy gap in the archived runs' 5-minute windows
    is 62 s; 45 or 60 s would have failed that run.
  - FAIL at once when the boot is so late that the checkpoint falls after the time limit.
  - PASS once all of these hold:
    - queue 0 is past the baseline's submission;
    - the run has reached the baseline's giant-dispatch count (lookahead hits + misses) and `-SettleS`
      (60) have passed since;
    - at least `-MinPassS` (180) have passed since `[trophy]`;
    - no failure has been seen.

    Queue 0 alone is not enough. Archived runs pass 4,644 submissions about 100 s after boot, but five
    of them crash 138–170 s after boot, and the lookahead misses come in bursts 150–300 s after boot
    when the story's giant dispatches start.
  - A PASS closes the game through its window as before (pipeline cache saved). A FAIL kills it, after
    up to 30 s for a crash to finish writing its log.
  - The summary prints the reason and the seconds saved against the full checkpoint. Both go into
    `early-stop.json` in the archived run and into `smoke.json`.
- **Offline check of the detector**: `--replay` feeds archived runs through the same detector. Each
  line is timed by the `[memory] working set` line the runner's `APS5_TRACE_MEMORY` writes every 10 s.
  The output is a table: when each run would have stopped, why, the seconds saved, and whether the
  verdict differs from the full smoke run (the log cut at the checkpoint or time limit, judged by the
  rules above apart from boot time and RAM). It exits 1 on any flip:

  ```powershell
  python tools\ppsa\smoke_summary.py --replay "E:\raw_dump-pc\runs\*"
  python tools\ppsa\smoke_summary.py --replay "E:\raw_dump-pc\runs\*" --min-pass-s 0 --settle-s 0   # try thresholds
  ```

```powershell
tools\ppsa\smoke-run.ps1 -Build D:\a5\build\core\libs\libs
tools\ppsa\smoke-run.ps1 -NoDeploy -SaveBaseline
tools\ppsa\smoke-run.ps1 -NoEarlyStop                # today's fixed-length run
```

## 3. The gate (`check-change.ps1`)

Build (`ninja -j 12`: only `agc_recipe_replay` for the replay; every target with `-Smoke`), then the
offline replay, then with `-Smoke` the smoke run with this build's libs. The first failing stage
stops the gate. `-SaveBaseline` stores both references from the current build. `-Env` passes
settings to both stages.

## Comparing two archived runs (`run_diff.py`)

Where two runs in `E:\raw_dump-pc\runs` part ways, from their archived files only (no game, no GPU):

```powershell
python tools\ppsa\run_diff.py 20261201-071409 20261201-073453   # folder names or paths
python tools\ppsa\run_diff.py --last                            # the two newest runs
python tools\ppsa\run_diff.py --last --json                     # machine-readable
```

run.log lines have no time stamps, so times come from the `[memory] working set` report the game prints
every 10 s (about ±5 s), counted from the first `[trophy]` line. The report gives each run's ending, boot
time, highest queue-0 submission and when queue 0 last advanced, when presents fell below 5 fps,
`Vulkan.ComputePipeline` seconds, skipped dispatches, lookahead hits and misses, and peak RAM. It shows
queue-0 submissions every `--interval` seconds, absolute and counted from `[trophy]`, with the first
interval where the runs differ by more than `max(--threshold, --rel × the larger)`. For each run it shows
the first fault (FATAL, guest assert, exception, Vulkan device lost, `[device-fault]`), or the point
where queue 0 stopped advancing, with the builds still running, the last builds, the skipped dispatches
and the queue-0 stalls over `--stall` seconds before it. It ends with the slowest builds matched by
program address (or by word count when the log names program `0x0`) and the env and commit differences.
