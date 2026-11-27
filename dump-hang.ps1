<#
  dump-hang.ps1 - start the game (with auto X presses), wait until it is frozen, then attach gdb and
  write every thread's backtrace to <OutDir>\hang-bt.txt.
#>
param(
    [string]$OutDir = "E:\raw_dump-pc",
    [int]$AttachAfterS = 150,
    [string]$Env = ""
)
$gdb = "C:\Users\mstbc\AppData\Local\Microsoft\WinGet\Packages\BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe\mingw64\bin\gdb.exe"
$before = @(Get-Process app -ErrorAction SilentlyContinue | ForEach-Object Id)
$runnerArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "D:\a5\run-ppsa38500.ps1")
if ($Env) { $runnerArgs += @("-Env", $Env) }
$runner = Start-Process -FilePath powershell -ArgumentList $runnerArgs -PassThru -WindowStyle Hidden
$start = Get-Date
$game = $null
while (-not $game -and ((Get-Date) - $start).TotalSeconds -lt 60) {
    Start-Sleep -Seconds 1
    $game = Get-Process app -ErrorAction SilentlyContinue | Where-Object { $before -notcontains $_.Id } | Select-Object -First 1
}
if (-not $game) { "game did not start"; exit 1 }
"game PID $($game.Id)"
while (((Get-Date) - $start).TotalSeconds -lt $AttachAfterS -and -not $game.HasExited) { Start-Sleep -Seconds 1 }
if ($game.HasExited) { "game exited before attach (code $($game.ExitCode))"; exit 1 }
foreach ($sample in 1, 2, 3) {
    $out = Join-Path $OutDir "hang-bt$sample.txt"
    & $gdb -p $game.Id -batch -nx -ex "set pagination off" -ex "set print thread-events off" -ex "thread apply all bt 40" -ex "detach" *> $out
    "gdb sample $sample wrote $out ($([int]((Get-Item $out).Length / 1KB)) KB) at $([int]((Get-Date) - $start).TotalSeconds) s"
    if ($sample -eq 1) { Start-Sleep -Seconds 6 }
}
$runner.WaitForExit()
"runner done"
