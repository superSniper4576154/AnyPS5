<#
  check-change.ps1 - the gate every AnyPS5 change for PPSA38500 goes through before a long run:
    1. build   ninja -C <build> -j 12 agc_recipe_replay (plus every lib with -Smoke)
    2. replay  replay-check.ps1: the fixed recipe sample through the recompiler, spirv-val and the
               NVIDIA compiler, compared with the stored baseline (no game; about 5 minutes)
    3. smoke   with -Smoke: smoke-run.ps1 deploys the build's libs, boots the game warm, runs to the
               checkpoint and compares with the smoke baseline (about 10 minutes; takes the game lock)
  Ends with one PASS/FAIL line. Exit code 0 PASS, 1 FAIL, 2 the build or a tool could not run,
  3 the game was locked or running (smoke skipped, the gate fails).

    tools\ppsa\check-change.ps1                       build + offline replay
    tools\ppsa\check-change.ps1 -Smoke                build + replay + smoke run
    tools\ppsa\check-change.ps1 -Env APS5_SPIRV_OUTLINE=0   try a setting without rebuilding
    tools\ppsa\check-change.ps1 -SaveBaseline         make this build the reference (replay, and smoke with -Smoke)
#>
param(
    [string]$Build = (Join-Path (Split-Path (Split-Path $PSScriptRoot)) "build"),
    [switch]$Smoke,
    [switch]$NoBuild,
    [switch]$SaveBaseline,
    [string[]]$Env = @(),
    [int]$Threads = 24,
    [double]$CheckpointMin = 5
)
$mingw = "C:\Users\mstbc\AppData\Local\Microsoft\WinGet\Packages\BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe\mingw64\bin"
$started = Get-Date
$verdicts = [ordered]@{}
function Write-Verdict {
    ""
    "==== check-change: $(($verdicts.GetEnumerator() | ForEach-Object { "$($_.Key) $($_.Value)" }) -join ', ') ($([int]((Get-Date) - $started).TotalSeconds) s)"
}

if (-not $NoBuild) {
    $env:PATH = "$mingw;$env:PATH"
    $targets = @("agc_recipe_replay")
    if ($Smoke) { $targets = @() }
    "== build: ninja -C $Build -j 12 $($targets -join ' ')"
    $buildStarted = Get-Date
    & ninja -C $Build -j 12 @targets 2>&1 | Select-Object -Last 15
    if ($LASTEXITCODE -ne 0) { $verdicts["build"] = "FAIL"; Write-Verdict; "CHECK-CHANGE: FAIL (build)"; exit 2 }
    if ($Smoke) {
        & ninja -C $Build -j 12 agc_recipe_replay 2>&1 | Select-Object -Last 3
        if ($LASTEXITCODE -ne 0) { $verdicts["build"] = "FAIL"; Write-Verdict; "CHECK-CHANGE: FAIL (build)"; exit 2 }
    }
    $verdicts["build"] = "ok ($([int]((Get-Date) - $buildStarted).TotalSeconds) s)"
}

"== offline replay"
$replayArgs = @{ Build = $Build; Threads = $Threads; Env = $Env }
if ($SaveBaseline) { $replayArgs["SaveBaseline"] = $true }
& (Join-Path $PSScriptRoot "replay-check.ps1") @replayArgs
$replay = $LASTEXITCODE
$verdicts["replay"] = switch ($replay) { 0 { "PASS" } 1 { "FAIL" } default { "ERROR" } }
if ($replay -ne 0) { Write-Verdict; "CHECK-CHANGE: FAIL (offline replay; no smoke run)"; exit $(if ($replay -eq 1) { 1 } else { 2 }) }

if ($Smoke) {
    "== smoke run"
    $smokeArgs = @{ Build = (Join-Path $Build "core\libs\libs"); CheckpointMin = $CheckpointMin; Env = $Env }
    if ($SaveBaseline) { $smokeArgs["SaveBaseline"] = $true }
    & (Join-Path $PSScriptRoot "smoke-run.ps1") @smokeArgs
    $smokeCode = $LASTEXITCODE
    $verdicts["smoke"] = switch ($smokeCode) { 0 { "PASS" } 1 { "FAIL" } 3 { "SKIPPED (game locked or running)" } default { "ERROR" } }
    if ($smokeCode -ne 0) { Write-Verdict; "CHECK-CHANGE: FAIL (smoke run)"; exit $(if ($smokeCode -eq 3) { 3 } else { 1 }) }
}
Write-Verdict
"CHECK-CHANGE: PASS"
exit 0
