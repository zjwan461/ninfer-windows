# Build the embeddable CPython runtime that ships inside the Windows release archive.
#
# The official python-3.11.9-embed-amd64.zip is extracted, site-packages is enabled, get-pip.py
# installs pip into that private runtime, and the hash-pinned launcher requirements are installed
# from tools/launcher/requirements.lock.txt. pip is removed afterwards, so the packaged runtime
# needs neither the network nor a system Python at first launch.
#
# Usage (from the repository root, no system Python needed):
#   pwsh -File scripts/build-launcher-runtime.ps1
# The result is build-launcher-runtime\python (or -OutDir <dir>\python).
# scripts/package-release.ps1 copies it to tools\launcher\runtime\python in the product root.
[CmdletBinding()]
param(
    [string]$OutDir = '',
    [string]$LockFile = '',
    [switch]$KeepDownload
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Set-StrictMode -Version Latest

$RepoRoot = Split-Path -Parent $PSScriptRoot
. (Join-Path $RepoRoot 'tools\launcher\runtime-release.ps1')

if (-not $OutDir) { $OutDir = Join-Path $RepoRoot 'build-launcher-runtime' }
if (-not $LockFile) { $LockFile = Join-Path $RepoRoot 'tools\launcher\requirements.lock.txt' }
$OutDir = [System.IO.Path]::GetFullPath($OutDir)
$LockFile = [System.IO.Path]::GetFullPath($LockFile)
if (-not (Test-Path -LiteralPath $LockFile -PathType Leaf)) { throw "Missing requirements lock file: $LockFile" }

$PythonDir = Join-Path $OutDir 'python'
$PythonExe = Join-Path $PythonDir 'python.exe'
$Archive = Join-Path $OutDir "python-$LauncherPythonVersion-embed-amd64.zip"
$GetPip = Join-Path $OutDir 'get-pip.py'

function Get-Proxy {
    if ($env:HTTPS_PROXY) { return $env:HTTPS_PROXY }
    if ($env:HTTP_PROXY) { return $env:HTTP_PROXY }
    if ($env:https_proxy) { return $env:https_proxy }
    if ($env:http_proxy) { return $env:http_proxy }
    return $null
}

function Invoke-Download([string]$Uri, [string]$File) {
    $proxy = Get-Proxy
    $arguments = @{ Uri = $Uri; OutFile = $File; UseBasicParsing = $true }
    if ($proxy) {
        $arguments['Proxy'] = $proxy
        Write-Host "Using proxy $proxy"
    }
    Invoke-WebRequest @arguments
}

function Invoke-PythonChecked([string]$Exe, [string[]]$Arguments, [string]$What) {
    # Run from the output directory so any temporary files pip/get-pip leave in the current
    # directory land in the ignored build directory instead of the source tree.
    Push-Location -LiteralPath $OutDir
    try {
        & $Exe @Arguments
        if ($LASTEXITCODE -ne 0) { throw "$What failed with exit code $LASTEXITCODE" }
    } finally {
        Pop-Location
    }
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
if (Test-Path -LiteralPath $PythonDir) {
    Remove-Item -LiteralPath $PythonDir -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $PythonDir | Out-Null
Write-Host "Building launcher runtime: Python $LauncherPythonVersion ($LauncherPythonEmbedUrl)"

Invoke-Download -Uri $LauncherPythonEmbedUrl -File $Archive
$actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $Archive).Hash.ToLower()
if ($actual -ne $LauncherPythonSha256) {
    Remove-Item -LiteralPath $Archive -Force -ErrorAction SilentlyContinue
    throw "SHA256 mismatch for $($LauncherPythonEmbedUrl): expected $LauncherPythonSha256, got $actual"
}
Expand-Archive -LiteralPath $Archive -DestinationPath $PythonDir -Force
if (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) { throw "The embeddable archive contains no python.exe" }
Enable-LauncherSitePackages $PythonDir

Write-Host 'Installing pip into the staging runtime.'
Invoke-Download -Uri 'https://bootstrap.pypa.io/get-pip.py' -File $GetPip
Invoke-PythonChecked $PythonExe @($GetPip, '--no-warn-script-location', '--disable-pip-version-check', '--no-input') 'get-pip.py'

Write-Host 'Installing the hash-pinned launcher requirements.'
Invoke-PythonChecked $PythonExe @(
    '-m', 'pip', 'install', '--disable-pip-version-check', '--no-compile',
    '--no-warn-script-location', '--no-input', '--require-hashes', '--only-binary=:all:',
    '--target', (Join-Path $PythonDir 'Lib\site-packages'), '-r', $LockFile
) 'pip install'

# Record what was installed before pip is removed from the runtime.
$names = @()
foreach ($line in @(Get-Content -LiteralPath $LockFile)) {
    if ($line -match '^([A-Za-z0-9_.-]+)==([^ ]+)') { $names += $Matches[1] }
}
if ($names.Count -eq 0) { throw "No pinned packages found in $LockFile" }
$namesJson = ConvertTo-Json -InputObject @($names) -Compress
$probe = "import importlib.metadata as m, json, sys; print(json.dumps({'python': sys.version.split()[0], 'packages': {n: m.version(n) for n in $namesJson}}, sort_keys=True))"
$probeResult = & $PythonExe -B -c $probe
if ($LASTEXITCODE -ne 0) { throw 'Cannot read installed package versions from the staging runtime' }
$probeInfo = ($probeResult -join "`n") | ConvertFrom-Json
$lockHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $LockFile).Hash.ToLower()
$info = [ordered]@{
    python       = "$($probeInfo.python)"
    python_tag   = 'cp311'
    platform     = 'win_amd64'
    requirements = 'tools/launcher/requirements.txt'
    lock_file    = 'tools/launcher/requirements.lock.txt'
    lock_sha256  = $lockHash
    packages     = $probeInfo.packages
}
$infoPath = Join-Path $PythonDir 'runtime-info.json'
$infoJson = ($info | ConvertTo-Json -Depth 6) + "`n"
[System.IO.File]::WriteAllText($infoPath, $infoJson, (New-Object System.Text.UTF8Encoding($false)))

# pip served only the build. The shipped runtime is a sealed dependency bundle.
$site = Join-Path $PythonDir 'Lib\site-packages'
foreach ($pattern in 'pip', 'pip-*.dist-info', 'setuptools', 'setuptools-*.dist-info', 'wheel', 'wheel-*.dist-info',
        'packaging', 'packaging-*.dist-info', '_virtualenv.py', '_distutils_hack') {
    Get-ChildItem -LiteralPath $site -Filter $pattern -Force -ErrorAction SilentlyContinue |
        Remove-Item -Recurse -Force
}
$scripts = Join-Path $PythonDir 'Scripts'
if (Test-Path -LiteralPath $scripts) { Remove-Item -LiteralPath $scripts -Recurse -Force }
# --target also emits console-script wrappers whose shebang names the build machine's python.exe;
# the launcher does not use them.
$targetBins = Join-Path $site 'bin'
if (Test-Path -LiteralPath $targetBins) { Remove-Item -LiteralPath $targetBins -Recurse -Force }
$stalePth = Join-Path $site 'distutils-precedence.pth'
if (Test-Path -LiteralPath $stalePth) { Remove-Item -LiteralPath $stalePth -Force }
if (Test-Path -LiteralPath (Join-Path $site 'pip')) { throw 'pip still present in the packaged runtime' }

# Fail the build rather than ship an incomplete runtime.
$check = "import fastapi, uvicorn, httpx, sys; print(sys.version.split()[0], fastapi.__version__, uvicorn.__version__, httpx.__version__)"
Invoke-PythonChecked $PythonExe @('-B', '-c', $check) 'Runtime import check'
Get-ChildItem -LiteralPath $PythonDir -Recurse -Directory -Filter '__pycache__' -Force -ErrorAction SilentlyContinue |
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

if (-not $KeepDownload) {
    Remove-Item -LiteralPath $Archive -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $GetPip -Force -ErrorAction SilentlyContinue
}
$files = @(Get-ChildItem -LiteralPath $PythonDir -Recurse -File)
$totalMb = [math]::Round((($files | Measure-Object -Property Length -Sum).Sum / 1MB), 1)
Write-Host "Launcher runtime ready: $PythonDir ($($files.Count) files, $totalMb MB)"
