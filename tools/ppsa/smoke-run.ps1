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
    -SaveBaseline   store this run as the smoke baseline when it passes
    -Session        name written into the game lock (default the user and this script)

  Game lock: the game install is shared by several sessions. The run refuses to start while
  E:\raw_dump-pc\GAME-LOCK.txt exists or app-nowd/app is running, holds the lock while it runs and
  deletes it when it ends, failures included. APS5_PROFILE_DRAW and APS5_WAIT_WATCH are cleared
  (their logging costs queue-0 time); pass them with -Env only when diagnosing.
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
$started = Get-Date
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
    $runnerProcess = Start-Process powershell -ArgumentList $argList -PassThru -WindowStyle Hidden -RedirectStandardOutput $runnerOut
    "game starting (runner pid $($runnerProcess.Id), checkpoint $CheckpointMin min after the save/trophy load, limit $MaxMin min)"
    $log = Join-Path $Game "run.log"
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
        if ($null -eq $bootS -and (Test-Path $log)) {
            if (Select-String -LiteralPath $log -Pattern '^\[trophy\]' -Quiet) {
                $g = Get-Process app-nowd -ErrorAction SilentlyContinue | Select-Object -First 1
                $bootS = ($now - $(if ($g) { $g.StartTime } else { $started })).TotalSeconds
                $checkpointAt = $now.AddMinutes($CheckpointMin)
                "booted: save/trophy data loaded after $([int]$bootS) s"
            }
        }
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
        if ($now -ge $nextNote) {
            $g = Get-Process app-nowd -ErrorAction SilentlyContinue | Select-Object -First 1
            $hits = if (Test-Path $log) { (Select-String -LiteralPath $log -Pattern 'before its dispatch reached it' -SimpleMatch).Count } else { 0 }
            "  $([int]($now - $started).TotalSeconds) s: game $(if ($g) { '{0:N0} MiB private' -f ($g.PrivateMemorySize64 / 1MB) } else { 'not running' }), lookahead hits $hits"
            $nextNote = $now.AddSeconds(60)
        }
        $atCheckpoint = $checkpointAt -and $now -ge $checkpointAt
        if ($atCheckpoint -or $now -ge $deadline) {
            $g = Get-Process app-nowd -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($g) { $ramMiB = $g.PrivateMemorySize64 / 1MB }
            $reached = [bool]($atCheckpoint -and $g)
            "$(if ($reached) { 'checkpoint reached' } else { 'time limit reached before the checkpoint' }) at $([int]($now - $started).TotalSeconds) s; stopping the game"
            if ($g) {
                [void]$g.CloseMainWindow()
                if (-not $g.WaitForExit(60000)) { Stop-Process -Id $g.Id -Force; [void]$g.WaitForExit(30000) }
            }
            break
        }
    }
    if (-not $runnerProcess.WaitForExit(240000)) { "the runner did not finish archiving in 4 min" }
    Get-Content $runnerOut -ErrorAction SilentlyContinue | Where-Object { $_ -match 'attempt|stopped|exit code|archived' }
    $archive = Get-ChildItem (Join-Path $Game "runs") -Directory | Where-Object { $_.CreationTime -ge $started.AddSeconds(-5) -and $_.Name -notmatch 'manual' } | Sort-Object CreationTime | Select-Object -Last 1
    if (-not $archive) { throw "no archived run under $Game\runs" }
    $summaryArgs = @((Join-Path $PSScriptRoot "smoke_summary.py"), $archive.FullName, "--baseline", $Baseline, "--json", (Join-Path $archive.FullName "smoke.json"))
    if ($null -ne $bootS) { $summaryArgs += @("--boot-s", [int]$bootS) }
    if ($null -ne $ramMiB) { $summaryArgs += @("--ram-mib", [int]$ramMiB) }
    if ($reached) { $summaryArgs += "--checkpoint-reached" }
    if ($SaveBaseline) { $summaryArgs += "--save-baseline" }
    python @summaryArgs
    $code = $LASTEXITCODE
    "smoke run took $([int]((Get-Date) - $started).TotalSeconds) s"
    exit $code
} finally {
    $left = @(Get-Process app-nowd -ErrorAction SilentlyContinue)
    if ($runnerProcess -and $left.Count) { $left | Stop-Process -Force -ErrorAction SilentlyContinue }
    if ($runnerProcess -and -not $runnerProcess.HasExited) { Stop-Process -Id $runnerProcess.Id -Force -ErrorAction SilentlyContinue }
    if ((Test-Path $lock) -and ((Get-Content $lock -Raw) -match "pid $PID")) { Remove-Item -LiteralPath $lock -Force }
}
