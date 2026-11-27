<#
  run-ppsa38500.ps1 - start the converted game with logging, press X (cross) automatically
  through the title prompt, and wait for it to exit.

    -Presses   how many X presses to send (default 24)
    -FirstS    seconds after launch before the first press (default 15)
    -EveryS    seconds between presses (default 5)
    -Env       extra environment variables as NAME=VALUE, e.g. -Env APS5_TRACE_GPU=1,APS5_PIN_SPAN_ONLY=1
#>
param(
    [string]$OutDir  = "E:\raw_dump-pc",
    [string]$AnyPS5  = "D:\a5",
    [int]$Presses    = 24,
    [int]$FirstS     = 15,
    [int]$EveryS     = 5,
    [string[]]$Env   = @()
)

$pad = Join-Path $OutDir "pad-cmd"
foreach ($f in (Join-Path $OutDir "run.log"), (Join-Path $OutDir "aps5-summary.jsonl"), $pad) {
    if (Test-Path -LiteralPath $f) { Remove-Item -LiteralPath $f -Force }
}
$env:ANYPS5_LOG_FILE = Join-Path $OutDir "run.log"
$env:APS5_TRACE_SUMMARY_EVERY = "5"
$env:APS5_PAD_INPUT_FILE = $pad
# Measured on PPSA38500: the texture cache holds ~32000 entries a bindless table needs instead of 2048
# (uploads per 10 s 52000 -> 10500), and the image pool reuses released memory (hits 15% -> 84%).
$env:APS5_STORAGE_CACHE_ENTRIES = "65536"
$env:APS5_STAGING_POOL_MIB = "8192"
$env:APS5_IMAGE_POOL_MIB = "6144"
$env:APS5_BUFFER_POOL_SLOTS = "65536"
foreach ($pair in ($Env -split ',')) {
    if ($pair -match '^\s*([A-Za-z_][A-Za-z0-9_]*)=(.*)$') { Set-Item -Path "Env:$($Matches[1])" -Value $Matches[2] }
}

$start = Get-Date
$p = Start-Process -FilePath (Join-Path $OutDir "app.exe") -WorkingDirectory $OutDir -PassThru
$tool = Join-Path $AnyPS5 "tools\pad_input.py"
$sent = 0
Start-Sleep -Seconds $FirstS
while (-not $p.HasExited -and $sent -lt $Presses) {
    python $tool $pad cross | Out-Null
    $sent++
    $t = [int]((Get-Date) - $start).TotalSeconds
    Add-Content -LiteralPath (Join-Path $OutDir "pad-sent.txt") -Value "$t s: cross #$sent"
    Start-Sleep -Seconds $EveryS
}
$p.WaitForExit()
"exit code $($p.ExitCode) after $([int]((Get-Date) - $start).TotalSeconds) s; X presses sent: $sent"
