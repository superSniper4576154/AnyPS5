param(
    [Parameter(Mandatory = $true)][string]$Bin,
    [Parameter(Mandatory = $true)][string]$Out,
    [Parameter(Mandatory = $true)][string]$Capture,
    [ValidateSet('worker', 'threads', 'none')][string]$Mode = 'worker',
    [int]$IntervalUs = 0,
    [int]$TimeoutMin = 25,
    [string]$Lock = ''
)
New-Item -ItemType Directory -Force $Out | Out-Null
$locked = $false
if ($Lock -ne '') {
    while (-not $locked) {
        try {
            $stream = [System.IO.File]::Open($Lock, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write)
            $bytes = [System.Text.Encoding]::ASCII.GetBytes('profile_frame')
            $stream.Write($bytes, 0, $bytes.Length)
            $stream.Close()
            $locked = $true
        } catch {
            Start-Sleep -Milliseconds 250
        }
    }
}
try {
    $env:APS5_SAMPLE_AFTER_MARK = '1'
    Remove-Item Env:APS5_SAMPLE_WORKER, Env:APS5_SAMPLE_THREADS, Env:APS5_SAMPLE_INTERVAL_US -ErrorAction SilentlyContinue
    if ($Mode -eq 'worker') { $env:APS5_SAMPLE_WORKER = Join-Path $Out 'worker.txt' }
    if ($Mode -eq 'threads') { $env:APS5_SAMPLE_THREADS = Join-Path $Out 'threads.txt' }
    if ($IntervalUs -gt 0) { $env:APS5_SAMPLE_INTERVAL_US = "$IntervalUs" }
    $arguments = @($Capture, '--profile', '--repeat', '2', '--limit-frames', '1', '--profile-json', (Join-Path $Out 'out.json'))
    $process = Start-Process -FilePath (Join-Path $Bin 'agc_frame_replay.exe') -ArgumentList $arguments -WorkingDirectory $Out -RedirectStandardOutput (Join-Path $Out 'stdout.log') -RedirectStandardError (Join-Path $Out 'stderr.log') -PassThru -WindowStyle Hidden
    if (-not $process.WaitForExit($TimeoutMin * 60 * 1000)) {
        Stop-Process -Id $process.Id -Force
    }
    $process.WaitForExit()
} finally {
    Get-Process agc_frame_replay -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$Bin*" } | Stop-Process -Force
    if ($locked) { Remove-Item $Lock -Force -ErrorAction SilentlyContinue }
}
