<#
  run-ppsa38500.ps1 - start the converted game with logging, press X (cross) automatically
  through every prompt, and wait for it to exit.

    -Presses   how many X presses to send; 0 (default) keeps pressing every -EveryS seconds for as
               long as the game runs, so a prompt that appears late (a slow load) is still answered
    -FirstS    seconds after launch before the first press (default 15)
    -EveryS    seconds between presses (default 5)
    -PressCapS stop pressing once the game is in the world (the first summary window whose one present
               took over 5 s) or after this many seconds, whichever comes first (default 480; 0 = never stop)
    -MaxS      stop the game after this many seconds (default 420; 0 = never), so a run that idles
               or hangs ends on its own
    -Env       extra environment variables as NAME=VALUE, e.g. -Env APS5_TRACE_GPU=1,APS5_PIN_SPAN_ONLY=1
#>
param(
    [string]$OutDir  = "E:\raw_dump-pc",
    [string]$AnyPS5  = "D:\a5",
    [int]$Presses    = 0,
    [int]$FirstS     = 15,
    [int]$EveryS     = 5,
    [int]$PressCapS  = 480,
    [int]$MaxS       = 420,
    [string]$App     = "app.exe",   # app-nowd.exe: the game's 30 s heartbeat crash disabled (diagnosis only)
    [int]$BootTimeoutS = 90,        # restart a run that has not loaded its save/trophy data by then (0 = off)
    [int]$BootRetries  = 4,         # launches allowed before letting a black-screen run continue
    [int]$ColdBootTimeoutS = 480,
    [int]$CpuCount     = 24,        # logical CPUs the game may use (0 = all); 24 of 32 leaves headroom   # boot timeout when the shader disk cache is cold (cold boots take ~270-300 s)
    [string[]]$Env   = @()
)

$pad = Join-Path $OutDir "pad-cmd"
foreach ($f in (Join-Path $OutDir "run.log"), (Join-Path $OutDir "aps5-summary.jsonl"), (Join-Path $OutDir "pad-sent.txt"), $pad) {
    if (Test-Path -LiteralPath $f) { Remove-Item -LiteralPath $f -Force }
}
$env:ANYPS5_LOG_FILE = Join-Path $OutDir "run.log"
$env:APS5_TRACE_SUMMARY_EVERY = "5"
$env:APS5_PAD_INPUT_FILE = $pad
# Measured on PPSA38500: the texture cache holds ~32000 entries a bindless table needs instead of 2048
# (uploads per 10 s 52000 -> 10500), and the image pool reuses released memory (hits 15% -> 84%).
$env:APS5_STORAGE_CACHE_ENTRIES = "65536"
# Measured on PPSA38500 (24 GB RTX 3090): an 8192 MiB device-local staging pool and a 6144 MiB image pool
# left the sampled texture cache 4 GB under its 6.3 GB working set in story loading, so every dispatch
# re-snapshotted ~3000 bindless textures (40k per 10 s, up to 15 s per dispatch) and loading never advanced.
# 2048/1024 cut that to ~100-2700 per 10 s and loading runs on (queue 0 reached 5411 submissions).
$env:APS5_STAGING_POOL_MIB = "2048"
$env:APS5_IMAGE_POOL_MIB = "1024"
# Measured on PPSA38500: a ~20000-entry untracked texture table is byte-compared once per ordering
# point instead of once per dispatch (8 GB per dispatch -> ~0), and the title's 166k-451k word
# compute and graphics pipelines (9-16 s each in the NVIDIA compiler) build in the background with
# their work skipped until ready, instead of blocking queue 0x20 / the draw committer until the
# title's 30 s watchdog fires. Pipelines built once land in the pipeline cache for later runs.
$env:APS5_UNTRACKED_COMPARE_MEMO = "1"
# Measured 2026-11-28: every guest remap or collect epoch dropped the resolved image tables, so story loading
# re-resolved a ~27000-entry bindless table at each heavy dispatch (~180 ms each, 5% table reuse). Keeping tables
# across epochs (spans collected again) and allocation changes that miss their textures, 32 per thread: 27%
# reuse, queue 0 6037 against 4949 in one warm pair, and the run reached the loading fade.
$env:APS5_TABLE_REUSE_EPOCHS = "1"
$env:APS5_TABLE_REUSE_SPANS = "1"
$env:APS5_TABLE_REUSE_COUNT = "32"
# Measured 2026-11-28: the default sampled texture budget reserved a quarter of the 24 GB heap and an eighth
# free, which left the cache ~200 MiB under story loading's working set; with no presents every entry counted
# as used this frame, so ~240 textures were refused and snapshotted again at every heavy dispatch. The demand
# budget (storage cache + 256 MiB, a sixteenth free): budget 6.5 -> 9.2 GB, 0 refused, 242 -> 30 snapshots
# per table, 257 -> 162 ms per ~32k-entry table, VRAM 18.8 of 22.6 GB.
$env:APS5_TEXTURE_BUDGET_DEMAND = "1"
# zeezey's settings (discussion #27523, RTX 4090, reaches the 3D world) that this tree reads, with upstream
# #20519 (bindless image heap) merged; APS5_BINDLESS_MESH and APS5_SPECULATIVE_PIPELINES are not read here.
$env:APS5_BINDLESS_IMAGES = "1"
$env:APS5_BINDLESS_LAZY = "1"
$env:APS5_BINDLESS_RING_RECORDS = "1048576"
$env:APS5_COHERENT_ATOMIC_LOADS = "1"
$env:APS5_GPU_CHECKPOINTS = "1"
$env:APS5_SKIP_REFUSED_DRAWS = "1"
$env:APS5_GROUP_CAPTURE_ALL_QUEUES = "1"
$env:APS5_PAUSE_CLOCK_FOR_PIPELINES = "1"
$env:APS5_LIBRARY_PREBUILD = "1"
$env:APS5_FAST_F32 = "1"
$env:APS5_RESULT_MEMO_MB = "2048"
$env:APS5_KEEP_SPECIALIZED_MIB = "2048"
$env:ANYPS5_PRESENT_MODE = "mailbox"
# Measured 2026-11-28 (first 3D-world run): the bindless service pinned 0 -> 1417 MiB of textures within a few
# frames of entering the world, on top of the 5.6 GB sampled and 4.8 GB storage caches (VRAM 18.0 -> 20.9 GB
# before the device loss); its default budget follows the sampled budget only at presents (0.01 fps here).
$env:APS5_BINDLESS_BUDGET_MIB = "1024"
# Local guess, not for upstream: PPSA38500's save space check unmounts with mode 0x2, which is undocumented.
$env:APS5_SAVEDATA_UMOUNT2_UNKNOWN_AS_DEFAULT = "1"
# Measured 2026-11-29 (runs fps-gnsbase vs fps-gnsallwritten, loop guard 0x10000, a906200 not skipped, same warm
# cache): a BVH-building dispatch's storage buffer is classified read-only, so its stores never reach the heap
# mirror the ray-traversal shaders read; 0xa906200 and the traversals then loop on stale nodes (the device losses).
# Marking every storage buffer written: loop-guard trips 85 -> 0, BVH-read write-back failures 38 -> 0, frame time
# 74.6 -> 21.5 s, and the world renders instead of solid white. A stopgap until the misclassified buffer is fixed;
# runs no longer need APS5_SKIP_SHADER=a906200.
# Measured 2026-11-29 (fps-sdigeston vs fps-snocarried, same driver and warm cache): dropping carried device shadows
# instead leaves 8 loop-guard trips per run in 0xa906200 (0 device losses with the guard) without the pending-write
# syncs and dispatch-cache misses of marking every buffer written; world frame 48.6 -> 32.1 s median.
# APS5_ALL_BUFFERS_WRITTEN=1 in -Env restores the old one. The loop guard stays on for that residual race.
$env:APS5_NO_CARRIED_SHADOWS = "1"
$env:APS5_LOOP_GUARD = "0x10000"
# Keeps the ring of recent APR and AMM operations so a crash report lists the reads and remaps of the failing resource.
$env:APS5_APR_JOURNAL = "1"
# Lab A/B 2026-11-29 (capture-world1, 3 back-to-back pairs): group capture and lookahead on worker threads cut queue 0
# direct dispatch time from 4.4-5.7 s to 1.6-1.9 s per world frame with an unchanged picture. Clear both in -Env to undo.
$env:APS5_ASYNC_GROUP_AHEAD = "2"
$env:APS5_ASYNC_LOOKAHEAD = "2"
$env:APS5_ASYNC_DRAW_COMPILE = "1"
# Lab 2026-11-30 (capture-world1, dw1): with background draw compiles alone the world frame dropped 1,105 of 5,240 draws
# (4.1 M pixels differ, 11.3 s). Waiting for the compile instead drew all 5,240 (3 waits, 140 ms) in 7.19 s against a
# 7.0-7.5 s baseline, picture unchanged. Set APS5_ASYNC_DRAW_WAIT=0 in -Env to undo.
if (-not $env:APS5_ASYNC_DRAW_WAIT) { $env:APS5_ASYNC_DRAW_WAIT = "1" }
# Lab 2026-11-30 (capture-world1, quick/ab1): world draws never hit the draw cache across frames (0 of 14,976 over the
# capture's 3 frames), so building entries is pure cost. Stamp validation skips the draw cache and proves dispatch hits by
# write stamps: world frame 7.97 s -> 6.00 s, all 5,240 draws and 7,237 dispatches run, picture unchanged. Menus lose their
# draw-cache hits. -Env APS5_DISPATCH_STAMP_VALIDATE= (empty) undoes it: -Env runs after these defaults and an empty value
# removes the variable, and the driver only checks that it is present.
if ($null -eq $env:APS5_DISPATCH_STAMP_VALIDATE) { $env:APS5_DISPATCH_STAMP_VALIDATE = "1" }
$env:APS5_ASYNC_PIPELINE_WORDS = "32768"
# The shared background compile budget defaults to 8 MiB of SPIR-V in flight, and this title's giant
# compute modules are 4.4-6.8 MB each, so at most one giant compiled at a time no matter how many
# prebuild or journal-replay threads there were. NVIDIA compiles them in parallel (measured: 8
# concurrent 450k-word builds in 41 s against 205 s serial, ~0.5 GB each), so allow 64 MiB.
$env:APS5_BACKGROUND_COMPILE_KIB = "65536"
# Compute pipelines build on at most half of the prebuild pool, which defaults to half the hardware
# threads: 32 threads let 16 giant modules compile at once (the compute lookahead starts every giant
# dispatch of a submission ahead of the queue, below normal priority).
$env:APS5_PREBUILD_THREADS = "40"
# Compute-ahead leaves recipes of the current recompiler to the pipeline journal, but a run that
# crashes records recipes for pipelines it never started building, which the journal then lacks
# (seen: 282 recipes, 31 journal entries). Replay them all; a present pipeline costs ~0.1 ms.
$env:APS5_COMPUTE_AHEAD_SAME_VERSION = "1"
# Measured 2026-11-28: an 8 GiB dispatch cache (entries carry very large image tables) and 65536 buffer-pool
# slots kept story loading at 20.4 of 23.1 GB of VRAM, so the sampled texture cache rebuilt ~18k textures
# per 10 s and queue 0 took ~1.8 s per dispatch; at the defaults (1 GiB, 4096) VRAM stayed at 17-18 GB,
# rebuilds fell to single digits and loading ran through the character cards (queue 0 5725).
# Measured 2026-11-27: the recompiler kept every resource plan it built, 8.6 GiB by 5 minutes into the
# story load (13,898 plans). Plans not in use reload from the shader disk cache, so 512 MiB keeps the
# hot set; APS5_RESOURCE_PLAN_MB=0 restores the unbounded cache.
# Measured 2026-11-29 in the frame lab (capture-world1, back-to-back pairs): at 512 MiB the giant indirect programs'
# plans thrash, about 1,000 reloads from disk per 10 s and 9 ms per indirect capture; world frame 19.5 / 18.8 s.
# 8 GiB holds the scene's 14,366 plans (8,060 MiB) with no reloads; world frame 8.1 s, picture unchanged.
if (-not $env:APS5_RESOURCE_PLAN_MB) { $env:APS5_RESOURCE_PLAN_MB = "8192" }
# One [memory] line every 10 s: working set, private bytes (on NVIDIA/Windows these include every
# device-local allocation, so they track VRAM too) and the driver's largest host-side holders.
$env:APS5_TRACE_MEMORY = "1"
foreach ($pair in ($Env -split ',')) {
    if ($pair -match '^\s*([A-Za-z_][A-Za-z0-9_]*)=(.*)$') { Set-Item -Path "Env:$($Matches[1])" -Value $Matches[2] }
}

$tool = Join-Path $AnyPS5 "tools\pad_input.py"
$log = Join-Path $OutDir "run.log"
$attempt = 0
do {
    $attempt++
    $restart = $false
    if ($attempt -gt 1) {
        foreach ($f in $log, (Join-Path $OutDir "aps5-summary.jsonl"), $pad) { if (Test-Path -LiteralPath $f) { Remove-Item -LiteralPath $f -Force } }
    }
    $start = Get-Date
    $p = Start-Process -FilePath (Join-Path $OutDir $App) -WorkingDirectory $OutDir -PassThru
    # Leave some logical CPUs free for the desktop: the game (and its NVIDIA compile threads) runs on the first -CpuCount.
    if ($CpuCount -gt 0 -and $CpuCount -lt [Environment]::ProcessorCount) { try { $p.ProcessorAffinity = [IntPtr]([Int64](1 -shl $CpuCount) - 1) } catch { "could not set CPU affinity: $_" } }
    $sent = 0
    $next = $start.AddSeconds($FirstS)
    $pressing = $true
    $nextWorldCheck = $start
    $stopped = $false
    $booted = $BootTimeoutS -le 0
    $nextBootCheck = $start.AddSeconds(5)
    # A cold shader disk cache (any recompiler change gives a new, empty cache folder) is not a hang:
    # the title's boot thread waits ~270 s while the registration pool translates every shader, and
    # only then loads its save/trophy data. Once the first 10 s disk-cache window shows more misses
    # than hits, this attempt gets -ColdBootTimeoutS instead of -BootTimeoutS.
    $bootLimit = $BootTimeoutS
    $coldChecked = $false
    while (-not $p.HasExited) {
        $now = Get-Date
        $elapsed = ($now - $start).TotalSeconds
        if ($MaxS -gt 0 -and $elapsed -ge $MaxS) {
            Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
            $stopped = $true
            break
        }
        # The title sometimes sits on a black screen for minutes before it loads its save data and
        # trophy/activity data (the "[trophy]" lines); a run that has not got there in -BootTimeoutS
        # seconds is restarted instead of left idling.
        if (-not $booted -and $now -ge $nextBootCheck) {
            $nextBootCheck = $now.AddSeconds(5)
            if (Test-Path -LiteralPath $log) { $booted = [bool](Select-String -LiteralPath $log -Pattern '^\[trophy\]' -Quiet) }
            if (-not $booted -and -not $coldChecked -and (Test-Path -LiteralPath $log)) {
                $m = Select-String -LiteralPath $log -Pattern '^\[shader-disk-cache\] \(10 s\): (\d+) hits, (\d+) misses' | Select-Object -First 1
                if ($m) {
                    $coldChecked = $true
                    $hits = [int]$m.Matches[0].Groups[1].Value
                    $misses = [int]$m.Matches[0].Groups[2].Value
                    if ($misses -gt $hits) {
                        $bootLimit = [Math]::Max($BootTimeoutS, $ColdBootTimeoutS)
                        "attempt ${attempt}: cold shader cache ($hits hits, $misses misses in the first 10 s); boot timeout $bootLimit s"
                    }
                }
            }
            if (-not $booted -and $elapsed -ge $bootLimit -and $attempt -lt $BootRetries) {
                "attempt ${attempt}: no save/trophy load after $([int]$elapsed) s (black screen); restarting"
                Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
                $p.WaitForExit()
                # Keep the black-screen attempt's log for diagnosis instead of deleting it with the restart.
                $attempts = Join-Path $OutDir "boot-attempts"
                New-Item -ItemType Directory -Force -Path $attempts | Out-Null
                if (Test-Path -LiteralPath $log) { Copy-Item -LiteralPath $log -Destination (Join-Path $attempts ("{0}-attempt{1}.log" -f $start.ToString("yyyyMMdd-HHmmss"), $attempt)) }
                $restart = $true
                break
            }
        }
        if ($pressing -and $PressCapS -gt 0 -and $now -ge $nextWorldCheck) {
            $nextWorldCheck = $now.AddSeconds(5)
            $why = $null
            if ($elapsed -ge $PressCapS) { $why = "press cap $PressCapS s" }
            else {
                $summary = Join-Path $OutDir "aps5-summary.jsonl"
                if (Test-Path -LiteralPath $summary) {
                    foreach ($row in Get-Content -LiteralPath $summary -Tail 3) {
                        try { $j = $row | ConvertFrom-Json } catch { continue }
                        if ($j.presents -eq 1 -and $j.frame_ms.p50 -gt 5000) { $why = "in the world (a present took $([int]($j.frame_ms.p50 / 1000)) s)"; break }
                    }
                }
            }
            if ($why) {
                $pressing = $false
                Add-Content -LiteralPath (Join-Path $OutDir "pad-sent.txt") -Value "$([int]$elapsed) s: presses stopped, $why"
            }
        }
        if ($pressing -and $now -ge $next -and ($Presses -eq 0 -or $sent -lt $Presses)) {
            python $tool $pad cross | Out-Null
            $sent++
            Add-Content -LiteralPath (Join-Path $OutDir "pad-sent.txt") -Value "$([int]$elapsed) s: cross #$sent"
            $next = $now.AddSeconds($EveryS)
        }
        Start-Sleep -Milliseconds 500
    }
} while ($restart)
$p.WaitForExit()
$how = if ($stopped) { "stopped at -MaxS" } else { "exit code $($p.ExitCode)" }
"$how after $([int]((Get-Date) - $start).TotalSeconds) s; X presses sent: $sent"

# Keep every run: E:\raw_dump-pc\runs\<time>\ gets run.log, the summary, the presses and the env.
$archive = Join-Path $OutDir ("runs\" + $start.ToString("yyyyMMdd-HHmmss"))
New-Item -ItemType Directory -Force -Path $archive | Out-Null
foreach ($f in "run.log", "aps5-summary.jsonl", "pad-sent.txt") {
    $source = Join-Path $OutDir $f
    if (Test-Path -LiteralPath $source) { Copy-Item -LiteralPath $source -Destination $archive }
}
"$how after $([int]((Get-Date) - $start).TotalSeconds) s; env: $($Env -join ',')" | Set-Content -LiteralPath (Join-Path $archive "run-info.txt")
python (Join-Path $AnyPS5 "tools\ppsa\analyze_run.py") $archive --warnings 15 | Tee-Object -FilePath (Join-Path $archive "analysis.txt")
"archived: $archive"
