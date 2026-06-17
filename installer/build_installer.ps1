<#
.SYNOPSIS
  Build the OAK RTSP Server Windows installer (Inno Setup).

.DESCRIPTION
  1. Ensures the Inno Setup compiler (ISCC.exe) is available (installs via winget if missing).
  2. Optionally rebuilds the C++ servers (-Rebuild) per BUILD.md.
  3. Stages the runtime payload into installer\staging (build\Release\* + mediamtx\ minus
     mediamtx.log + README/LICENSE), defensively dropping any debug/leftover artifacts.
  4. Compiles installer\rtsp-server.iss -> installer\Output\OAK-RTSP-Server-Setup-1.0.exe.

.PARAMETER Rebuild
  Run the CMake Release build before staging.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File installer\build_installer.ps1
#>
[CmdletBinding()]
param(
    [switch]$Rebuild
)

$ErrorActionPreference = 'Stop'

# --- Paths -----------------------------------------------------------------
$InstallerDir = $PSScriptRoot
$ProjectDir   = Split-Path -Parent $InstallerDir          # rtsp-streaming-cpp
$ReleaseDir   = Join-Path $ProjectDir 'build\Release'
$MediaMtxDir  = Join-Path $ProjectDir 'third_party\mediamtx'
$StagingDir   = Join-Path $InstallerDir 'staging'
$OutputDir    = Join-Path $InstallerDir 'Output'
$IssScript    = Join-Path $InstallerDir 'rtsp-server.iss'

Write-Host "== OAK RTSP Server installer build ==" -ForegroundColor Cyan
Write-Host "Project: $ProjectDir"

# --- 1. Locate / install Inno Setup (ISCC.exe) -----------------------------
function Find-Iscc {
    $candidates = @(
        "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
        "${env:ProgramFiles}\Inno Setup 6\ISCC.exe",
        "${env:LOCALAPPDATA}\Programs\Inno Setup 6\ISCC.exe"
    )
    foreach ($c in $candidates) { if (Test-Path $c) { return $c } }
    $cmd = Get-Command ISCC.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

$Iscc = Find-Iscc
if (-not $Iscc) {
    Write-Host "Inno Setup not found. Installing via winget..." -ForegroundColor Yellow
    winget install --id JRSoftware.InnoSetup -e --accept-source-agreements --accept-package-agreements
    if ($LASTEXITCODE -ne 0) { throw "winget failed to install Inno Setup (exit $LASTEXITCODE)." }
    $Iscc = Find-Iscc
    if (-not $Iscc) { throw "ISCC.exe still not found after install. Install Inno Setup 6 manually." }
}
Write-Host "ISCC: $Iscc"

# --- 2. Optional rebuild ---------------------------------------------------
if ($Rebuild) {
    Write-Host "Rebuilding C++ servers (Release)..." -ForegroundColor Yellow
    Push-Location $ProjectDir
    try {
        cmake --build build --config Release
        if ($LASTEXITCODE -ne 0) { throw "CMake build failed (exit $LASTEXITCODE)." }
    } finally { Pop-Location }
}

if (-not (Test-Path (Join-Path $ReleaseDir 'depth_server.exe'))) {
    throw "build\Release\depth_server.exe not found. Build the project first (see BUILD.md) or pass -Rebuild."
}

# --- 3. Stage --------------------------------------------------------------
Write-Host "Staging payload -> $StagingDir" -ForegroundColor Yellow
if (Test-Path $StagingDir) { Remove-Item $StagingDir -Recurse -Force }
New-Item -ItemType Directory -Path $StagingDir -Force | Out-Null

# 3a. Runtime binaries only: the .exe + .dll set. This deliberately excludes
#     scratch/log artifacts that builds and test runs leave in build\Release
#     (*.log, _*.txt, etc.) so they never ship.
Get-ChildItem -Path $ReleaseDir -File |
    Where-Object {
        ($_.Extension -in '.exe', '.dll') -and
        # drop debug DLLs and the unused leftover target if a stale build produced them
        ($_.Name -notmatch '^(depthai-cored|dynamic_calibrationd)\.dll$') -and
        ($_.Name -ne 'rtsp_streaming_cpp.exe')
    } |
    Copy-Item -Destination $StagingDir -Force

# 3c. MediaMTX (exclude the runtime log)
$StageMtx = Join-Path $StagingDir 'mediamtx'
New-Item -ItemType Directory -Path $StageMtx -Force | Out-Null
Get-ChildItem -Path $MediaMtxDir -File |
    Where-Object { $_.Name -ne 'mediamtx.log' } |
    Copy-Item -Destination $StageMtx -Force

# 3d. README / LICENSE shown by the installer and shipped into {app}
Copy-Item -Path (Join-Path $InstallerDir 'README.txt')  -Destination $StagingDir -Force
Copy-Item -Path (Join-Path $InstallerDir 'LICENSE.txt') -Destination $StagingDir -Force

$stageSize = (Get-ChildItem $StagingDir -Recurse -File | Measure-Object Length -Sum).Sum
Write-Host ("Staged payload: {0:N1} MB across {1} files" -f ($stageSize/1MB), (Get-ChildItem $StagingDir -Recurse -File).Count)

# --- 4. Compile installer --------------------------------------------------
New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
Write-Host "Compiling installer..." -ForegroundColor Yellow
& $Iscc $IssScript
if ($LASTEXITCODE -ne 0) { throw "ISCC failed (exit $LASTEXITCODE)." }

# --- 5. Report -------------------------------------------------------------
$setup = Get-ChildItem $OutputDir -Filter '*.exe' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if ($setup) {
    Write-Host ("`nDONE -> {0} ({1:N1} MB)" -f $setup.FullName, ($setup.Length/1MB)) -ForegroundColor Green
} else {
    throw "Installer compiled but no .exe found in $OutputDir."
}
