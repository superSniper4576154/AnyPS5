<#
  keep-running.ps1 - take over a game run whose runner was stopped: keep pressing X (cross) every
  -EveryS seconds while the game process lives, with no time limit, then archive the run like the
  runner does (run.log, summary, presses -> E:\raw_dump-pc\runs\<start>\ + analysis.txt).

    -GameId    the app.exe / app-nowd.exe process id to follow
#>
param(
    [Parameter(Mandatory)][int]$GameId,
    [string]$OutDir = "E:\raw_dump-pc",
    [string]$AnyPS5 = "D:\a5",
    [int]$EveryS = 5,
    [string]$Note = "taken over from the runner; no time limit"
)
$game = Get-Process -Id $GameId -ErrorAction Stop
$start = $game.StartTime
$pad = Join-Path $OutDir "pad-cmd"
$tool = Join-Path $AnyPS5 "tools\pad_input.py"
$sent = 0
while (-not $game.HasExited) {
    python $tool $pad cross | Out-Null
    $sent++
    Add-Content -LiteralPath (Join-Path $OutDir "pad-sent.txt") -Value "$([int]((Get-Date) - $start).TotalSeconds) s: cross (keeper) #$sent"
    Start-Sleep -Seconds $EveryS
    $game.Refresh()
}
$how = "exit code $($game.ExitCode) after $([int]((Get-Date) - $start).TotalSeconds) s; keeper presses: $sent ($Note)"
$how
$archive = Join-Path $OutDir ("runs\" + $start.ToString("yyyyMMdd-HHmmss"))
New-Item -ItemType Directory -Force -Path $archive | Out-Null
foreach ($f in "run.log", "aps5-summary.jsonl", "pad-sent.txt") {
    $source = Join-Path $OutDir $f
    if (Test-Path -LiteralPath $source) { Copy-Item -LiteralPath $source -Destination $archive }
}
$how | Set-Content -LiteralPath (Join-Path $archive "run-info.txt")
python (Join-Path $AnyPS5 "tools\ppsa\analyze_run.py") $archive --warnings 15 | Tee-Object -FilePath (Join-Path $archive "analysis.txt")
"archived: $archive"
