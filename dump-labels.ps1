<#
  dump-labels.ps1 - start the game (auto X presses), wait until it is frozen, then attach gdb and write
  every thread's pc + registers, the instructions at each pc, and the game's EOP label table to
  <OutDir>\labels-gdb.txt.
#>
param(
    [string]$OutDir = "E:\raw_dump-pc",
    [int]$AttachAfterS = 140,
    [string]$Env = "APS5_UNTRACKED_COMPARE_MEMO=1"
)
$gdb = "C:\Users\mstbc\AppData\Local\Microsoft\WinGet\Packages\BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe\mingw64\bin\gdb.exe"
$before = @(Get-Process app -ErrorAction SilentlyContinue | ForEach-Object Id)
$runnerArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "D:\a5\run-ppsa38500.ps1", "-MaxS", "0")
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
$script = Join-Path $env:TEMP "aps5-labels.gdb"
@"
set pagination off
set print thread-events off
set confirm off
info sharedlibrary app
x/2gx 0xe7bf118
x/2gx 0xe7af118
x/2gx 0xe4e75d0
x/2gx 0xe4d75d0
x/64gx 0x1055c00000
x/32gx 0x1055c00200
x/368gx 0x1004278700
thread apply all -q info registers rip rax rbx rcx rdx rsi rdi r8 r9 r10 r11 r12 r13 r14 r15
thread apply all -q x/4i `$pc
thread apply all bt 40
thread apply all -q x/64gx `$rsp
x/64gx 0x1055c00000
detach
"@ | Set-Content -LiteralPath $script -Encoding ascii
foreach ($sample in 1, 2) {
    $out = Join-Path $OutDir "labels-gdb$sample.txt"
    & $gdb -p $game.Id -batch -nx -x $script *> $out
    "gdb sample $sample wrote $out ($([int]((Get-Item $out).Length / 1KB)) KB) at $([int]((Get-Date) - $start).TotalSeconds) s"
    if ($sample -eq 1) { Start-Sleep -Seconds 5 }
}
$runner.WaitForExit()
"runner done"
