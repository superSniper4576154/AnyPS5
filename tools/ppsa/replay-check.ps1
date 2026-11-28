<#
  replay-check.ps1 - offline shader replay of PPSA38500 (no game): recompile a fixed sample of
  recorded compute-ahead recipes with a build's recompiler, validate the SPIR-V, time
  vkCreateComputePipelines on uniquified modules, and compare with the stored baseline.

    -Build         build directory holding agc_recipe_replay (default: this checkout's build)
    -Set           recipe folder (default E:\raw_dump-pc\replay-set\sample, made by pick_replay_set.py)
    -Baseline      baseline JSONL (default E:\raw_dump-pc\replay-set\baseline.jsonl)
    -SaveBaseline  write this run as the new baseline instead of comparing
    -Threads       concurrent recipes (default 12)
    -Env           extra environment as NAME=VALUE,NAME=VALUE (e.g. APS5_SPIRV_OUTLINE=0)
    -NoPipeline    skip the driver compile (recompile + validation only, ~1 min)
  Exit code: 0 PASS, 1 FAIL, 2 the replay itself could not run.
#>
param(
    [string]$Build = (Join-Path (Split-Path (Split-Path $PSScriptRoot)) "build"),
    [string]$Set = "E:\raw_dump-pc\replay-set\sample",
    [string]$Baseline = "E:\raw_dump-pc\replay-set\baseline.jsonl",
    [switch]$SaveBaseline,
    [int]$Threads = 12,
    [string[]]$Env = @(),
    [switch]$NoPipeline,
    [string]$Out = ""
)
$ErrorActionPreference = "Stop"
$mingw = "C:\Users\mstbc\AppData\Local\Microsoft\WinGet\Packages\BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe\mingw64\bin"
$exe = Get-ChildItem -Path $Build -Recurse -Filter agc_recipe_replay.exe -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $exe) { "agc_recipe_replay.exe not found under $Build (ninja -C $Build agc_recipe_replay)"; exit 2 }
$unpatched = Join-Path $Build "core\libs\libs\unpatched"
$env:PATH = "$($exe.DirectoryName);$unpatched;$(Join-Path $Build 'core\libs\libs');$mingw;$env:PATH"
$env:ANYPS5_NO_SHADER_CACHE = "1"
Remove-Item Env:APS5_PIPELINE_STATS -ErrorAction SilentlyContinue
foreach ($pair in ($Env -split ',')) {
    if ($pair -match '^\s*([A-Za-z_][A-Za-z0-9_]*)=(.*)$') { Set-Item -Path "Env:$($Matches[1])" -Value $Matches[2] }
}
if (-not $Out) { $Out = Join-Path (Split-Path $Set) ("runs\" + (Get-Date).ToString("yyyyMMdd-HHmmss")) }
New-Item -ItemType Directory -Force $Out | Out-Null
$jsonl = Join-Path $Out "replay.jsonl"
$replayArgs = @("--threads", $Threads, "--output", $jsonl)
if ($NoPipeline) { $replayArgs += "--no-pipeline" }
$replayArgs += $Set
"replay: $($exe.FullName) on $((Get-ChildItem $Set -Filter *.ahead).Count) recipes, $Threads threads, env: $($Env -join ',')"
$started = Get-Date
& $exe.FullName @replayArgs 2> (Join-Path $Out "replay.stderr.txt") | ForEach-Object {
    if ($_ -match '^\{"recipe"') {
        $row = $_ | ConvertFrom-Json
        $p = if ($null -ne $row.pipeline_ms) { "{0,6:N1} s" -f ($row.pipeline_ms / 1000) } else { "" }
        $e = if ($row.error) { " ERROR in $($row.failed_phase): $($row.error)" } elseif ($row.spirv_val -eq "fail") { " SPIRV-VAL FAIL" } else { "" }
        $h = if ($row.hazard_27811) { " two-lane+DontInline BDA" } else { "" }
        "  {0,-24} {1,9} words {2,7} main blocks {3}{4}{5}" -f $row.recipe, $row.words, $row.main_blocks, $p, $h, $e
    }
}
$code = $LASTEXITCODE
"replay finished in $([int]((Get-Date) - $started).TotalSeconds) s (exit $code); results: $jsonl"
if (-not (Test-Path $jsonl) -or (Get-Content $jsonl | Select-String '"summary":true' -Quiet) -eq $false) {
    "the replay did not finish; see $(Join-Path $Out 'replay.stderr.txt')"
    Get-Content (Join-Path $Out "replay.stderr.txt") -Tail 20
    exit 2
}
if ($SaveBaseline) {
    if ($code -ne 0) { "not saving a baseline from a run with failures"; exit 1 }
    Copy-Item $jsonl $Baseline -Force
    "baseline saved: $Baseline"
    exit 0
}
if (-not (Test-Path $Baseline)) { "no baseline at $Baseline; run with -SaveBaseline on a known-good build first"; exit 2 }
python (Join-Path $PSScriptRoot "replay_compare.py") $Baseline $jsonl --json (Join-Path $Out "verdict.json")
exit $LASTEXITCODE
