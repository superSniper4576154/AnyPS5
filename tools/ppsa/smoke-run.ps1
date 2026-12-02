<#
  smoke-run.ps1 - a short in-game check of PPSA38500: deploy a build's libs, boot the game, let it run
  -CheckpointMin minutes past the save/trophy load (story loading), stop it, and print one PASS/FAIL
  summary (boot time, lookahead hits/misses, compile seconds, queue-0 progress, RAM, FATAL/assert).

    -Build          folder of the built .prx files to deploy (default D:\a5\build\core\libs\libs)
    -NoDeploy       run whatever libs the game already has
    -CheckpointMin  minutes to run after the [trophy] load (default 5)
    -MaxMin         hard limit for the whole run, boot included (default 10)
    -ColdExtraMin   minutes added to the limit when the shader disk cache is cold (default 8): a
                    recompiler change gives a new, empty cache folder and a ~5 min registration boot
    -Env            extra environment as NAME=VALUE,NAME=VALUE
    -SaveBaseline   store this run as the smoke baseline when it passes (runs the full checkpoint)
    -NoEarlyStop    always run the full -CheckpointMin instead of stopping once the verdict is known
    -PresentStallS, -QueueStallS, -GpuHangS, -MinPassS, -SettleS
                    early-stop thresholds (defaults 90, 90, 60, 180, 60 s; see smoke_summary.py)
    -Session        name written into the game lock (default the user and this script)

  Game lock: the game install is shared by several sessions. The run refuses to start while
  E:\raw_dump-pc\GAME-LOCK.txt exists or app-nowd/app is running, holds the lock while it runs and
  deletes it when it ends, failures included. APS5_PROFILE_DRAW and APS5_WAIT_WATCH are cleared
  (their logging costs queue-0 time); pass them with -Env only when diagnosing.
  Early stop: smoke_summary.py --watch follows run.log beside the game and ends the run as soon as
  the verdict is known: FAIL on a FATAL, uncaught exception, guest assert, Vulkan device lost, a GPU
  batch running past -GpuHangS, lookahead misses over the baseline's limit, no presents for
  -PresentStallS or queue 0 not advancing for -QueueStallS; PASS once queue 0 is past the baseline's
  submission, the run has reached the baseline's giant-dispatch count and -SettleS have passed since
  with no failure, and at least -MinPassS since the [trophy] load. A boot so late that the checkpoint
  falls after the time limit fails at once. A PASS still closes the game through its window so it
  saves its pipeline cache; a FAIL kills it (after up to 30 s for a crash to finish writing its log).
  -CheckpointMin stays the upper bound.
  Exit code: 0 PASS, 1 FAIL, 3 the game is locked or already running.
#>
param(
    [string]$Build = "D:\a5\build\core\libs\libs",
    [string]$Game = "E:\raw_dump-pc",
    [string]$Runner = "D:\a5\run-ppsa38500.ps1",
    [switch]$NoDeploy,
    [double]$CheckpointMin = 5,
    [double]$MaxMin = 10,
    [double]$ColdExtraMin = 8,
    [string[]]$Env = @(),
    [switch]$SaveBaseline,
    [switch]$NoEarlyStop,
    [double]$PresentStallS = 90,
    [double]$QueueStallS = 90,
    [double]$GpuHangS = 60,
    [double]$MinPassS = 180,
    [double]$SettleS = 60,
    [string]$Baseline = "E:\raw_dump-pc\replay-set\smoke-baseline.json",
    [string]$Session = "smoke-run.ps1 ($env:USERNAME)"
)
$ErrorActionPreference = "Stop"
$lock = Join-Path $Game "GAME-LOCK.txt"
if (Test-Path $lock) { "game locked: $(Get-Content $lock -Raw)"; exit 3 }
$running = @(Get-Process app-nowd, app -ErrorAction SilentlyContinue)
if ($running.Count) { "the game is already running (pid $($running.Id -join ', ')); not starting another"; exit 3 }
"$Session`nstarted $(Get-Date -Format s)`npid $PID" | Set-Content -LiteralPath $lock
$runnerProcess = $null
$watcher = $null
$started = Get-Date
if ($SaveBaseline) { $NoEarlyStop = $true }
try {
    if (-not $NoDeploy) {
        $libs = @(Get-ChildItem "$Build\*.prx")
        if (-not $libs.Count) { throw "no .prx files in $Build" }
        $bad = @()
        foreach ($src in $libs) {
            $dst = Join-Path "$Game\libs" $src.Name
            $ok = $false
            for ($try = 0; $try -lt 20 -and -not $ok; $try++) {
                try { Copy-Item -LiteralPath $src.FullName -Destination $dst -Force -ErrorAction Stop } catch { Start-Sleep -Milliseconds 500; continue }
                $ok = (Get-FileHash $src.FullName).Hash -eq (Get-FileHash $dst).Hash
            }
            if (-not $ok) { $bad += $src.Name }
        }
        if ($bad.Count) { throw "deploy failed for: $($bad -join ', ')" }
        "deployed and verified $($libs.Count) libs from $Build"
    }
    foreach ($name in "APS5_PROFILE_DRAW", "APS5_WAIT_WATCH") { Remove-Item "Env:$name" -ErrorAction SilentlyContinue }
    $runnerOut = Join-Path $env:TEMP ("smoke-runner-" + $started.ToString("yyyyMMdd-HHmmss") + ".txt")
    $maxS = [int](($MaxMin + $ColdExtraMin) * 60) + 60
    $argList = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $Runner, "-App", "app-nowd.exe", "-MaxS", $maxS)
    if ($Env.Count) { $argList += @("-Env", ($Env -join ',')) }
    $log = Join-Path $Game "run.log"
    if (Test-Path -LiteralPath $log) { Remove-Item -LiteralPath $log -Force }
    $runnerProcess = Start-Process powershell -ArgumentList $argList -PassThru -WindowStyle Hidden -RedirectStandardOutput $runnerOut
    "game starting (runner pid $($runnerProcess.Id), checkpoint $CheckpointMin min after the save/trophy load, limit $MaxMin min$(if ($NoEarlyStop) { ', no early stop' }))"
    $decision = Join-Path $env:TEMP ("smoke-decision-" + $started.ToString("yyyyMMdd-HHmmss") + ".json")
    if (Test-Path -LiteralPath $decision) { Remove-Item -LiteralPath $decision -Force }
    $early = $null
    $savedS = $null
    if (-not $NoEarlyStop) {
        $watchArgs = @((Join-Path $PSScriptRoot "smoke_summary.py"), "--watch", $log, "--decision", $decision, "--baseline", $Baseline,
            "--present-stall-s", $PresentStallS, "--queue-stall-s", $QueueStallS, "--gpu-hang-s", $GpuHangS, "--min-pass-s", $MinPassS, "--settle-s", $SettleS)
        $watcher = Start-Process python -ArgumentList $watchArgs -PassThru -WindowStyle Hidden -RedirectStandardOutput ($decision -replace '\.json$', '.txt')
    }
    $bootS = $null
    $checkpointAt = $null
    $ramMiB = $null
    $reached = $false
    $deadline = $started.AddMinutes($MaxMin)
    $nextNote = (Get-Date).AddSeconds(60)
    $coldChecked = $false
    while (-not $runnerProcess.HasExited) {
        Start-Sleep -Seconds 2
        $now = Get-Date
        if (-not $coldChecked -and $null -eq $bootS -and (Test-Path $log)) {
            $m = Select-String -LiteralPath $log -Pattern '^\[shader-disk-cache\] \(10 s\): (\d+) hits, (\d+) misses' | Select-Object -First 1
            if ($m) {
                $coldChecked = $true
                if ([int]$m.Matches[0].Groups[2].Value -gt [int]$m.Matches[0].Groups[1].Value) {
                    $deadline = $deadline.AddMinutes($ColdExtraMin)
                    "cold shader cache ($($m.Matches[0].Groups[1].Value) hits, $($m.Matches[0].Groups[2].Value) misses in the first 10 s): limit raised to $($MaxMin + $ColdExtraMin) min"
                }
            }
        }
        if ($null -eq $bootS -and (Test-Path $log)) {
            if (Select-String -LiteralPath $log -Pattern '^\[trophy\]' -Quiet) {
                $g = Get-Process app-nowd -ErrorAction SilentlyContinue | Select-Object -First 1
                $bootS = ($now - $(if ($g) { $g.StartTime } else { $started })).TotalSeconds
                $checkpointAt = $now.AddMinutes($CheckpointMin)
                "booted: save/trophy data loaded after $([int]$bootS) s"
                if (-not $NoEarlyStop -and $checkpointAt -gt $deadline) {
                    $early = [pscustomobject]@{ verdict = "FAIL"; reason = "booted $([int]$bootS) s in: the checkpoint falls after the time limit"; after_boot_s = 0 }
                }
            }
        }
        if ($watcher -and -not $early -and (Test-Path -LiteralPath $decision)) {
            $early = Get-Content -LiteralPath $decision -Raw | ConvertFrom-Json
        }
        if ($now -ge $nextNote) {
            $g = Get-Process app-nowd -ErrorAction SilentlyContinue | Select-Object -First 1
            $hits = if (Test-Path $log) { (Select-String -LiteralPath $log -Pattern 'before its dispatch reached it' -SimpleMatch).Count } else { 0 }
            "  $([int]($now - $started).TotalSeconds) s: game $(if ($g) { '{0:N0} MiB private' -f ($g.PrivateMemorySize64 / 1MB) } else { 'not running' }), lookahead hits $hits"
            $nextNote = $now.AddSeconds(60)
        }
        $atCheckpoint = $checkpointAt -and $now -ge $checkpointAt
        if ($early -or $atCheckpoint -or $now -ge $deadline) {
            $g = Get-Process app-nowd -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($g) { $ramMiB = $g.PrivateMemorySize64 / 1MB }
            if ($early) {
                $fullStop = if ($checkpointAt -and $checkpointAt -lt $deadline) { $checkpointAt } else { $deadline }
                $savedS = [int][Math]::Max(0, ($fullStop - $now).TotalSeconds)
                $reached = [bool]($early.verdict -eq "PASS" -and $g)
                "early stop at $([int]($now - $started).TotalSeconds) s: $($early.verdict) - $($early.reason); $savedS s before the full checkpoint"
            } else {
                $reached = [bool]($atCheckpoint -and $g)
                "$(if ($reached) { 'checkpoint reached' } else { 'time limit reached before the checkpoint' }) at $([int]($now - $started).TotalSeconds) s; stopping the game"
            }
            if ($g) {
                if ($early -and $early.verdict -eq "FAIL") {
                    if ($early.reason -match '^FATAL|uncaught exception|device lost') { [void]$g.WaitForExit(30000) }
                    if (-not $g.HasExited) { Stop-Process -Id $g.Id -Force; [void]$g.WaitForExit(30000) }
                } else {
                    [void]$g.CloseMainWindow()
                    if (-not $g.WaitForExit(60000)) { Stop-Process -Id $g.Id -Force; [void]$g.WaitForExit(30000) }
                }
            }
            break
        }
    }
    if ($watcher -and -not $early -and (Test-Path -LiteralPath $decision)) {
        $early = Get-Content -LiteralPath $decision -Raw | ConvertFrom-Json
        $savedS = 0
        "the game ended by itself; the detector had seen: $($early.verdict) - $($early.reason)"
    }
    if ($watcher -and -not $watcher.HasExited) { Stop-Process -Id $watcher.Id -Force -ErrorAction SilentlyContinue }
    if ($early) { $early | ConvertTo-Json | Set-Content -LiteralPath $decision }
    if (-not $runnerProcess.WaitForExit(240000)) { "the runner did not finish archiving in 4 min" }
    Get-Content $runnerOut -ErrorAction SilentlyContinue | Where-Object { $_ -match 'attempt|stopped|exit code|archived' }
    $archive = Get-ChildItem (Join-Path $Game "runs") -Directory | Where-Object { $_.CreationTime -ge $started.AddSeconds(-5) -and $_.Name -notmatch 'manual' } | Sort-Object CreationTime | Select-Object -Last 1
    if (-not $archive) { throw "no archived run under $Game\runs" }
    $summaryArgs = @((Join-Path $PSScriptRoot "smoke_summary.py"), $archive.FullName, "--baseline", $Baseline, "--json", (Join-Path $archive.FullName "smoke.json"))
    if ($null -ne $bootS) { $summaryArgs += @("--boot-s", [int]$bootS) }
    if ($null -ne $ramMiB) { $summaryArgs += @("--ram-mib", [int]$ramMiB) }
    if ($reached) { $summaryArgs += "--checkpoint-reached" }
    if ($SaveBaseline) { $summaryArgs += "--save-baseline" }
    if ($early) {
        Copy-Item -LiteralPath $decision -Destination (Join-Path $archive.FullName "early-stop.json")
        $summaryArgs += @("--early-stop", (Join-Path $archive.FullName "early-stop.json"))
        if ($null -ne $savedS) { $summaryArgs += @("--saved-s", $savedS) }
    }
    python @summaryArgs
    $code = $LASTEXITCODE
    "smoke run took $([int]((Get-Date) - $started).TotalSeconds) s"
    exit $code
} finally {
    if ($watcher -and -not $watcher.HasExited) { Stop-Process -Id $watcher.Id -Force -ErrorAction SilentlyContinue }
    $left = @(Get-Process app-nowd -ErrorAction SilentlyContinue)
    if ($runnerProcess -and $left.Count) { $left | Stop-Process -Force -ErrorAction SilentlyContinue }
    if ($runnerProcess -and -not $runnerProcess.HasExited) { Stop-Process -Id $runnerProcess.Id -Force -ErrorAction SilentlyContinue }
    if ((Test-Path $lock) -and ((Get-Content $lock -Raw) -match "pid $PID")) { Remove-Item -LiteralPath $lock -Force }
}
