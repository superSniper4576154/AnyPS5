<#
  convert-anyps5.ps1 - turn a decrypted PS5 title into a runnable Windows game, in one go,
  WITHOUT copying the game's files.

  AnyPS5 wants this layout:
      <OutDir>\app.exe
      <OutDir>\libs\      (AnyPS5 system libraries)
      <OutDir>\app0\      (the game's own files)
  Instead of copying the game into app0, app0 is a directory JUNCTION (a link) to your game folder,
  so the game runs from where it already is. Nothing of the game is duplicated.

  The one thing written into your game folder: the relinker puts the converted modules
  (*.guest.prx) next to the originals in the game's sce_module folder. The originals are not touched.

  What it does:
    1. checks everything it needs is where the variables say
    2. links <OutDir>\app0  ->  <GameDir>
    3. unwraps a .self to a plain ELF if the input is not already one
    4. runs the relinker  ->  <OutDir>\<AppName>.exe  +  <GameDir>\sce_module\*.guest.prx
    5. copies the AnyPS5 system libraries + the 3 MinGW DLLs into <OutDir>\libs
    6. optionally starts the game

  Edit the variables in the param() block below and run
      powershell -ExecutionPolicy Bypass -File D:\a5\convert-anyps5.ps1
  or pass any of them on the command line:
      powershell -ExecutionPolicy Bypass -File D:\a5\convert-anyps5.ps1 -GameDir "D:\games\MyGame" -Run
#>

param(
    # ---- the game ---------------------------------------------------------------
    # Folder holding the decrypted game: eboot.bin, sce_module\, sce_sys\, ...
    [string]$GameDir   = "D:\games\MyGame",
    # Main executable inside GameDir. Empty = pick it automatically: the decrypted ELF
    # (eboot*.elf, any *.elf, or eboot.bin if that one is already a plain ELF).
    [string]$InputName = "",

    # ---- the output ---------------------------------------------------------------
    # Where app.exe + libs\ go. Empty = a folder beside the game named "<game>-pc".
    # (If your game folder is itself named "app0", empty = the folder that holds it, and no link is made.)
    [string]$OutDir    = "",
    # Name of the .exe it writes
    [string]$AppName   = "app",

    # ---- your AnyPS5 build ----------------------------------------------------------
    [string]$AnyPS5    = "D:\a5",
    [string]$Relinker  = "",   # empty = <AnyPS5>\build-relinker\core\relinker\relinker.exe
    [string]$LibsDir   = "",   # empty = <AnyPS5>\build\core\libs\libs
    [string]$MinGWBin  = "",   # empty = read from <AnyPS5>\build\CMakeCache.txt
    [string]$Python    = "python",

    # ---- options ----------------------------------------------------------------
    # Extra module folders to convert, relative to GameDir (e.g. "Media\Plugins")
    [string[]]$ModuleDirs = @(),
    # "auto" = add --to-intel on an Intel CPU; "on" / "off" to force it
    [ValidateSet("auto", "on", "off")]
    [string]$ToIntel   = "auto",
    # Any other relinker flags, e.g. @("--windows-gui")
    [string[]]$ExtraArgs = @(),

    [switch]$Clean,         # delete OutDir first (the game folder itself is never deleted)
    [switch]$DryRun,        # only show what the relinker would write; changes nothing
    [switch]$Run,           # start the game when done
    [switch]$NoPause        # don't wait for Enter before closing (the window stays open by default)
)

$ErrorActionPreference = "Stop"

function Step($text) { Write-Host ""; Write-Host "==> $text" -ForegroundColor Cyan }
function Pause-Exit($code) {
    if (-not $NoPause) { Write-Host ""; Read-Host "Press Enter to close" | Out-Null }
    exit $code
}
function Fail($text) {
    Write-Host "ERROR: $text" -ForegroundColor Red
    # Don't leave a half-made output behind: drop the app0 link if this run made it.
    if ($script:madeLink -and (Test-Link $script:App0)) { Remove-Link $script:App0 }
    Pause-Exit 1
}
function Test-ElfFile($path) {
    $fs = [IO.File]::OpenRead($path)
    try { $m = New-Object byte[] 4; $n = $fs.Read($m, 0, 4) } finally { $fs.Close() }
    return ($n -eq 4 -and $m[0] -eq 0x7F -and $m[1] -eq 0x45 -and $m[2] -eq 0x4C -and $m[3] -eq 0x46)
}
$script:madeLink = $false
function Warn($text) { Write-Host "WARNING: $text" -ForegroundColor Yellow }
function Test-Link($path) {
    $item = Get-Item -LiteralPath $path -Force -ErrorAction SilentlyContinue
    return ($item -and ($item.Attributes -band [IO.FileAttributes]::ReparsePoint))
}
# Removes ONLY the link, never what it points to (a recursive delete through a junction
# can empty the target in Windows PowerShell 5.1 - so the link always goes first, on its own).
function Remove-Link($path) {
    cmd /c rmdir "$path" | Out-Null
    if (Test-Path -LiteralPath $path) { Write-Host "ERROR: could not remove the link $path" -ForegroundColor Red; Pause-Exit 1 }
}

# ---- resolve defaults --------------------------------------------------------------
if (-not $Relinker) { $Relinker = Join-Path $AnyPS5 "build-relinker\core\relinker\relinker.exe" }
if (-not $LibsDir)  { $LibsDir  = Join-Path $AnyPS5 "build\core\libs\libs" }
if (-not $MinGWBin) {
    $cache = Join-Path $AnyPS5 "build\CMakeCache.txt"
    if (Test-Path -LiteralPath $cache) {
        $line = Select-String -LiteralPath $cache -Pattern '^CMAKE_CXX_COMPILER:\w+=(.+)$' | Select-Object -First 1
        if ($line) { $MinGWBin = Split-Path -Parent $line.Matches[0].Groups[1].Value }
    }
}

$GameDir = [IO.Path]::GetFullPath($GameDir).TrimEnd('\')
if (-not $OutDir) {
    if ((Split-Path -Leaf $GameDir) -eq "app0") { $OutDir = Split-Path -Parent $GameDir }
    else { $OutDir = "$GameDir-pc" }
}
$OutDir    = [IO.Path]::GetFullPath($OutDir).TrimEnd('\')
if (-not (Test-Path -LiteralPath $GameDir)) { Fail "game folder not found: $GameDir" }

# Pick the main executable: the DECRYPTED one. A dump often has both the original eboot.bin
# (still a packed SELF) and a decrypted .elf beside it - the .elf is the one to convert.
if (-not $InputName) {
    $cands  = @(Get-ChildItem -LiteralPath $GameDir -File -Filter "eboot*.elf")
    $cands += @(Get-ChildItem -LiteralPath $GameDir -File -Filter "*.elf" | Where-Object { $_.Name -notlike "eboot*.elf" })
    $cands += @(Get-ChildItem -LiteralPath $GameDir -File -Filter "eboot.bin")
    $elf = @($cands | Where-Object { Test-ElfFile $_.FullName })
    if ($elf.Count -ge 1) {
        $InputName = $elf[0].Name
        if ($elf.Count -gt 1) { Warn "several plain ELF files ($(($elf | ForEach-Object Name) -join ', ')) - using $InputName. Set -InputName to choose another." }
    } elseif (Test-Path -LiteralPath (Join-Path $GameDir "eboot.bin")) {
        $InputName = "eboot.bin"   # not a plain ELF - will be unwrapped as a decrypted SELF below
    } else {
        Fail "no .elf and no eboot.bin in $GameDir - set -InputName to the decrypted executable."
    }
}
$InputPath = Join-Path $GameDir $InputName
$OutExe    = Join-Path $OutDir "$AppName.exe"
$App0      = Join-Path $OutDir "app0"
$OutLibs   = Join-Path $OutDir "libs"
$needLink  = -not ($App0 -ieq $GameDir)   # false when the game folder already IS <OutDir>\app0

# ---- 1. checks -------------------------------------------------------------------
Step "Checking paths"
if (-not (Test-Path -LiteralPath $Relinker))  { Fail "relinker not found: $Relinker" }
if (-not (Test-Path -LiteralPath $LibsDir))   { Fail "system libs not found: $LibsDir" }
if (-not (Test-Path -LiteralPath $InputPath)) { Fail "main executable not found: $InputPath" }
if ($needLink -and ($OutDir + '\').StartsWith($GameDir + '\', [StringComparison]::OrdinalIgnoreCase)) {
    Fail "OutDir ($OutDir) is inside GameDir - pick a folder outside the game."
}
if ((Test-Path (Join-Path $GameDir "sce_module")) -and (Test-Path (Join-Path $GameDir "sce_modules"))) {
    Fail "GameDir has BOTH sce_module and sce_modules - the relinker refuses that. Merge or remove one."
}
$stdModuleDirs = @(@("sce_module", "sce_modules", "prx") | Where-Object { Test-Path -LiteralPath (Join-Path $GameDir $_) })
if (-not (Test-Path (Join-Path $GameDir "sce_sys\param.json")) -and -not (Test-Path (Join-Path $GameDir "sce_sys\param.sfo"))) {
    Warn "no sce_sys\param.json or param.sfo - many titles need it to start."
}
if ($InputName -ne "eboot.bin" -and -not (Test-Path (Join-Path $GameDir "eboot.bin"))) {
    Warn "the game folder has no eboot.bin - titles look for /app0/eboot.bin to find their own folder."
}

Write-Host "  relinker : $Relinker  ($(& $Relinker --version))"
Write-Host "  libs     : $LibsDir"
Write-Host "  game     : $InputPath"
Write-Host "  output   : $OutExe"
Write-Host "  app0     : $(if ($needLink) { "link -> $GameDir" } else { 'the game folder itself' })"
Write-Host "  modules  : $(if ($stdModuleDirs) { $stdModuleDirs -join ', ' } else { '(none found)' })"

if ($DryRun) {
    # Nothing is created in a dry run, so point the relinker at a scratch output path.
    $OutExe = Join-Path $env:TEMP "anyps5-dryrun\$AppName.exe"
}

# ---- 2. unwrap a .self if needed (before anything is created, so a failure leaves nothing behind) ----
$relinkInput = $InputPath
$work = Join-Path $env:TEMP "anyps5_work"
if (-not (Test-ElfFile $InputPath)) {
    Step "$InputName is not a plain ELF - unwrapping it as a decrypted SELF"
    New-Item -ItemType Directory -Force -Path $work | Out-Null
    $relinkInput = Join-Path $work "eboot.elf"
    & $Python (Join-Path $AnyPS5 "tools\unwrap_self.py") $InputPath $relinkInput
    if ($LASTEXITCODE -ne 0) {
        Fail "could not unwrap $InputName (exit $LASTEXITCODE) - it is probably still encrypted, and AnyPS5 cannot decrypt. Point -InputName at the decrypted .elf instead."
    }
}

# ---- 3. OutDir + the app0 link --------------------------------------------------------
if (-not $DryRun) {
    if ($Clean -and $needLink -and (Test-Path -LiteralPath $OutDir)) {
        Step "Cleaning $OutDir"
        if (Test-Link $App0) { Remove-Link $App0 }        # the link first, on its own
        Remove-Item -LiteralPath $OutDir -Recurse -Force
    }
    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

    if ($needLink) {
        Step "Linking app0 -> $GameDir"
        if (Test-Link $App0) {
            $target = (Get-Item -LiteralPath $App0 -Force).Target
            if ($target -is [array]) { $target = $target[0] }
            if ($target -and ([IO.Path]::GetFullPath($target).TrimEnd('\') -ieq $GameDir)) {
                Write-Host "  already linked"
            } else {
                Write-Host "  re-pointing (was -> $target)"
                Remove-Link $App0
            }
        } elseif (Test-Path -LiteralPath $App0) {
            Fail "$App0 is a real folder (probably an old copy of the game). Delete it, or run again with -Clean."
        }
        if (-not (Test-Path -LiteralPath $App0)) {
            New-Item -ItemType Junction -Path $App0 -Target $GameDir | Out-Null
            $script:madeLink = $true
            Write-Host "  linked"
        }
    }

    # Old converted modules from an earlier run: remove them so the relinker never sees them as input.
    # Only *.guest.prx (files this script's relinker made) - the game's own modules are not touched.
    foreach ($d in ($stdModuleDirs + $ModuleDirs)) {
        $p = Join-Path $GameDir $d
        if (Test-Path -LiteralPath $p) {
            Get-ChildItem -LiteralPath $p -Recurse -File -Filter *.guest.prx | Remove-Item -Force
        }
    }
}

# ---- 2b. bundled modules still packed as SELF ---------------------------------------------
# The relinker skips a SELF module ("Skipping SELF container"), and the title then falls back to
# AnyPS5's own library of that name, which may lack functions the title's copy has. So any SELF
# module is unwrapped into <OutDir>\modsrc\<dir>\ (plain ELF ones are copied as they are), and that
# folder becomes the module source. The game folder itself is never changed by this step.
$moduleParent = $GameDir
$allModDirs = @($stdModuleDirs + $ModuleDirs | Where-Object { Test-Path -LiteralPath (Join-Path $GameDir $_) })
$selfMods = @(foreach ($d in $allModDirs) {
    Get-ChildItem -LiteralPath (Join-Path $GameDir $d) -Recurse -File |
        Where-Object { $_.Extension -in ".prx", ".sprx" -and $_.Name -notlike "*.guest.prx" -and -not (Test-ElfFile $_.FullName) }
})
if ($selfMods.Count -gt 0 -and -not $DryRun) {
    Step "Unwrapping $($selfMods.Count) packed (SELF) module(s) into $OutDir\modsrc"
    $moduleParent = Join-Path $OutDir "modsrc"
    foreach ($d in $allModDirs) {
        $src = Join-Path $GameDir $d
        Get-ChildItem -LiteralPath $src -Recurse -File | Where-Object { $_.Name -notlike "*.guest.prx" } | ForEach-Object {
            $dst = Join-Path $moduleParent ($d + $_.FullName.Substring($src.Length))
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
            if (Test-ElfFile $_.FullName) { Copy-Item -LiteralPath $_.FullName -Destination $dst -Force }
            elseif ($_.Extension -in ".prx", ".sprx") {
                & $Python (Join-Path $AnyPS5 "tools\unwrap_self.py") $_.FullName $dst | Out-Null
                if ($LASTEXITCODE -ne 0) { Warn "could not unwrap $($_.Name) (still encrypted?) - it will be skipped"; Remove-Item -LiteralPath $dst -ErrorAction SilentlyContinue }
                else { Write-Host "  $d\$($_.Name)" }
            }
        }
    }
}

# ---- 4. relink -------------------------------------------------------------------
Step "Relinking"
$relArgs = @("--windows", "--sce-module-path", $moduleParent)

$intel = $false
if ($ToIntel -eq "on") { $intel = $true }
elseif ($ToIntel -eq "auto") {
    $vendor = (Get-CimInstance Win32_Processor | Select-Object -First 1).Manufacturer
    $intel = ($vendor -eq "GenuineIntel")
    Write-Host "  CPU vendor: $vendor"
}
if ($intel) { $relArgs += "--to-intel" }

foreach ($m in $ModuleDirs) { $relArgs += @("--module-dir", $m) }
if (-not $stdModuleDirs -and -not $ModuleDirs) {
    Warn "no sce_module / sce_modules / prx folder - converting with --module-dir . (homebrew layout)"
    $relArgs += @("--module-dir", ".")
}
if ($DryRun) { $relArgs += "--dry-run" }
$relArgs += $ExtraArgs
$relArgs += @($relinkInput, $OutExe)

Write-Host "  relinker $($relArgs -join ' ')"
& $Relinker @relArgs
$code = $LASTEXITCODE
if (Test-Path -LiteralPath $work) { Remove-Item -LiteralPath $work -Recurse -Force }
if ($code -ne 0) {
    if ($code -eq 1) { Fail "relinker: invalid arguments or a verify mismatch (exit 1) - see its message above." }
    Fail "relinker: conversion failed (exit $code) - see its message above."
}
if ($DryRun) { Step "Dry run done - nothing was written."; Pause-Exit 0 }

# ---- 5. system libraries + MinGW DLLs -> libs ----------------------------------------------
Step "Copying AnyPS5 system libraries into $OutLibs"
New-Item -ItemType Directory -Force -Path $OutLibs | Out-Null
Get-ChildItem -LiteralPath $LibsDir -File | Where-Object { $_.Extension -in ".prx", ".dll" } |
    Copy-Item -Destination $OutLibs -Force
Write-Host "  $((Get-ChildItem -LiteralPath $OutLibs -File).Count) files"

$dlls = @("libgcc_s_seh-1.dll", "libstdc++-6.dll", "libwinpthread-1.dll")
if (-not $MinGWBin -or -not (Test-Path -LiteralPath $MinGWBin)) {
    Warn "MinGW bin folder not found ('$MinGWBin'). Set -MinGWBin, or copy $($dlls -join ', ') into $OutLibs yourself - otherwise you get error 126."
} else {
    foreach ($d in $dlls) {
        $src = Join-Path $MinGWBin $d
        if (Test-Path -LiteralPath $src) { Copy-Item -LiteralPath $src -Destination $OutLibs -Force; Write-Host "  + $d" }
        else { Warn "$d not found in $MinGWBin" }
    }
}

# ---- done / run -------------------------------------------------------------------------
Step "Done"
Write-Host "  $OutExe"
Write-Host "  Converted modules (in your game folder):"
foreach ($d in ($stdModuleDirs + $ModuleDirs)) {
    $p = Join-Path $GameDir $d
    if (Test-Path -LiteralPath $p) {
        Get-ChildItem -LiteralPath $p -Recurse -File -Filter *.guest.prx |
            ForEach-Object { Write-Host "    $($_.FullName.Substring($GameDir.Length + 1))" }
    }
}

if ($Run) {
    Step "Starting $AppName.exe (working folder: $OutDir)"
    # Keep the runtime's log in a file: the reason for a stop is printed there, not in anyps5-report.json.
    $log = Join-Path $OutDir "run.log"
    if (Test-Path -LiteralPath $log) { Remove-Item -LiteralPath $log -Force }
    $env:ANYPS5_LOG_FILE = $log
    Write-Host "  log: $log"
    Push-Location -LiteralPath $OutDir
    try { & $OutExe; Write-Host "Exit code: $LASTEXITCODE" } finally { Pop-Location }
} else {
    Write-Host ""
    Write-Host "Run it with:  cd '$OutDir'; .\$AppName.exe"
}
Pause-Exit 0
