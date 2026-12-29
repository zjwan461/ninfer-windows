<#
.SYNOPSIS
  NInfer Launcher bootstrap: locate a usable Python 3.10+, download the official
  embeddable Python when the machine has none, install the launcher dependencies,
  then start the WebUI.

.DESCRIPTION
  Interpreter lookup order (first usable wins):
    1. the NINFER_LAUNCHER_PYTHON environment variable
    2. a previously bootstrapped runtime
       (%LOCALAPPDATA%\NInfer-Launcher\runtime\python)
    3. the Windows py launcher (py -3.13 / -3.12 / -3.11 / -3.10)
    4. python / python3 on PATH
    5. common install locations (python.org installer, miniconda/anaconda, scoop, ...)
    6. conda on PATH (conda info --base, conda env list --json)

  When nothing is found, python.org's official embeddable package
  (python-<version>-embed-amd64.zip) is downloaded once, site-packages is enabled in
  python*._pth, pip is installed with get-pip.py, and the launcher dependencies are
  installed into that private runtime. The system Python is never modified.

  Proxy: HTTPS_PROXY / HTTP_PROXY (or the lowercase forms) are honored for all
  downloads and for pip.

  Environment overrides:
    NINFER_LAUNCHER_PYTHON           force a specific interpreter
    NINFER_LAUNCHER_HOME             launcher data dir (default %LOCALAPPDATA%\NInfer-Launcher)
    NINFER_LAUNCHER_PYTHON_VERSION   embeddable Python version (default 3.11.9)
    NINFER_LAUNCHER_PYTHON_URL       full URL of the embeddable zip (overrides the version)

  This file is intentionally ASCII-only without a BOM: Windows PowerShell 5.1 decodes
  .ps1 sources as ANSI, and non-ASCII text would corrupt the parser.
#>
[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$LauncherArgs
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

# Shared Python pin and ._pth helper (also used by scripts/build-launcher-runtime.ps1).
. (Join-Path $PSScriptRoot 'runtime-release.ps1')

# Windows PowerShell 5.1 started from a PowerShell 7 shell (the .bat launched by pwsh, or a
# Start-Process from it) inherits PowerShell 7's module directory first in PSModulePath. Cmdlet
# auto-loading then binds the 7 build of Microsoft.PowerShell.Utility, that module has no
# Get-FileHash under 5.1, and the launcher dies with CommandNotFoundException. Drop the 7 entries
# before the first command; a 7 session keeps its own path untouched.
if ($PSVersionTable.PSEdition -eq 'Desktop') {
    $kept = @($env:PSModulePath -split ';' | Where-Object {
        $_ -and $_ -notmatch '(?i)microsoft\.powershell_7|\\PowerShell\\7(\\|$)'
    })
    $env:PSModulePath = ($kept -join ';')
}

$MinMinor = 10
$PinnedVersion = if ($env:NINFER_LAUNCHER_PYTHON_VERSION) { $env:NINFER_LAUNCHER_PYTHON_VERSION } else { $LauncherPythonVersion }
# SHA256 of python-3.11.9-embed-amd64.zip; other versions are downloaded unverified.
$PinnedSha256 = $LauncherPythonSha256

$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$LauncherScript = Join-Path $PSScriptRoot 'launcher.py'
$Requirements = Join-Path $PSScriptRoot 'requirements.txt'

$HomeDir = if ($env:NINFER_LAUNCHER_HOME) {
    $env:NINFER_LAUNCHER_HOME
} elseif ($env:LOCALAPPDATA) {
    Join-Path $env:LOCALAPPDATA 'NInfer-Launcher'
} else {
    Join-Path (Join-Path $env:USERPROFILE 'AppData\Local') 'NInfer-Launcher'
}
$RuntimeDir = Join-Path $HomeDir 'runtime'
$PythonDir = Join-Path $RuntimeDir 'python'
$PortableExe = Join-Path $PythonDir 'python.exe'
# A release archive ships its own prepared runtime beside this script; it needs no network and no
# system Python. A source checkout has no such directory and keeps the search/download below.
$BundledPythonDir = Join-Path $PSScriptRoot 'runtime\python'
$BundledPython = Join-Path $BundledPythonDir 'python.exe'

$EmbedUrl = if ($env:NINFER_LAUNCHER_PYTHON_URL) {
    $env:NINFER_LAUNCHER_PYTHON_URL
} else {
    "https://www.python.org/ftp/python/$PinnedVersion/python-$PinnedVersion-embed-amd64.zip"
}

function Write-Step([string]$Message) {
    Write-Host "[launcher] $Message" -ForegroundColor Cyan
}

# Native tools write warnings to stderr; with ErrorActionPreference=Stop that would
# terminate the script. Every native call goes through these wrappers instead.
function Invoke-Native([string]$FilePath, [string[]]$Arguments) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        # Collect output first, then echo it, so nothing leaks into the return value.
        $lines = & $FilePath @Arguments 2>&1
        foreach ($line in $lines) { Write-Host "$line" }
        return $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previous
    }
}

function Invoke-NativeCapture([string]$FilePath, [string[]]$Arguments) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $output = & $FilePath @Arguments 2>$null
        return @{ Code = $LASTEXITCODE; Output = $output }
    } finally {
        $ErrorActionPreference = $previous
    }
}

# Run a long command with stdout/stderr captured, echo them, and return the exit code.
# ProcessStartInfo avoids cmd.exe quoting entirely.
function Invoke-NativeStreaming([string]$FilePath, [string[]]$Arguments) {
    $quoted = @()
    foreach ($argument in $Arguments) {
        if ($argument -match '[\s"]') {
            $quoted += '"' + ($argument -replace '"', '\"') + '"'
        } else {
            $quoted += $argument
        }
    }
    $startInfo = New-Object System.Diagnostics.ProcessStartInfo
    $startInfo.FileName = $FilePath
    $startInfo.Arguments = ($quoted -join ' ')
    $startInfo.WorkingDirectory = (Get-Location).Path
    $startInfo.UseShellExecute = $false
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    $startInfo.CreateNoWindow = $true
    try {
        $process = [System.Diagnostics.Process]::Start($startInfo)
    } catch {
        Write-Host "failed to start ${FilePath}: $($_.Exception.Message)"
        return 1
    }
    # Read both pipes concurrently. Draining one to the end before touching the other deadlocks
    # as soon as the child fills the 64 KB buffer of the one nobody is reading -- exactly what pip
    # and get-pip.py do when they write warnings to stderr while still producing stdout.
    $stdoutTask = $process.StandardOutput.ReadToEndAsync()
    $stderrTask = $process.StandardError.ReadToEndAsync()
    $process.WaitForExit()
    $stdout = $stdoutTask.GetAwaiter().GetResult()
    $stderr = $stderrTask.GetAwaiter().GetResult()
    if ($stdout) { Write-Host $stdout.TrimEnd() }
    if ($stderr) { Write-Host $stderr.TrimEnd() }
    return $process.ExitCode
}

# Standard proxy environment variables are honored by every download below and by pip.
function Get-Proxy {
    if ($env:HTTPS_PROXY) { return $env:HTTPS_PROXY }
    if ($env:HTTP_PROXY) { return $env:HTTP_PROXY }
    if ($env:https_proxy) { return $env:https_proxy }
    if ($env:http_proxy) { return $env:http_proxy }
    return $null
}

function Invoke-Download([string]$Uri, [string]$OutFile) {
    $proxy = Get-Proxy
    $arguments = @{ Uri = $Uri; OutFile = $OutFile; UseBasicParsing = $true }
    if ($proxy) {
        $arguments['Proxy'] = $proxy
        Write-Step "Using proxy $proxy"
    }
    Invoke-WebRequest @arguments
}

function Test-PythonUsable([string]$Path) {
    if (-not $Path) { return $false }
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    $result = Invoke-NativeCapture $Path @('-c', 'import sys; print(sys.version_info[0], sys.version_info[1])')
    if ($result.Code -ne 0 -or -not $result.Output) { return $false }
    $parts = "$($result.Output)".Trim() -split '\s+'
    if ($parts.Count -lt 2) { return $false }
    if ($parts[0] -ne '3') { return $false }
    return ([int]$parts[1] -ge $MinMinor)
}

function Resolve-FromPyLauncher {
    $launcher = Get-Command py -ErrorAction SilentlyContinue
    if (-not $launcher) { return $null }
    foreach ($minor in @('3.13', '3.12', '3.11', '3.10')) {
        $result = Invoke-NativeCapture $launcher.Source @("-$minor", '-c', 'import sys; print(sys.executable)')
        if ($result.Code -ne 0 -or -not $result.Output) { continue }
        $exe = "$($result.Output)".Trim()
        if (Test-PythonUsable $exe) { return $exe }
    }
    return $null
}

function Resolve-FromPath {
    foreach ($name in @('python', 'python3')) {
        $command = Get-Command $name -ErrorAction SilentlyContinue
        if (-not $command) { continue }
        if (Test-PythonUsable $command.Source) { return $command.Source }
    }
    return $null
}

function Resolve-FromKnownLocations {
    $patterns = @()
    if ($env:LOCALAPPDATA) {
        $patterns += (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python3*\python.exe')
        $patterns += (Join-Path $env:LOCALAPPDATA 'Microsoft\WindowsApps\python3.exe')
    }
    if ($env:ProgramFiles) {
        $patterns += (Join-Path $env:ProgramFiles 'Python3*\python.exe')
    }
    if (${env:ProgramFiles(x86)}) {
        $patterns += (Join-Path ${env:ProgramFiles(x86)} 'Python3*\python.exe')
    }
    if ($env:USERPROFILE) {
        $patterns += (Join-Path $env:USERPROFILE 'miniconda3\python.exe')
        $patterns += (Join-Path $env:USERPROFILE 'anaconda3\python.exe')
        $patterns += (Join-Path $env:USERPROFILE 'miniforge3\python.exe')
        $patterns += (Join-Path $env:USERPROFILE 'mambaforge\python.exe')
        $patterns += (Join-Path $env:USERPROFILE 'scoop\apps\python\current\python.exe')
    }
    if ($env:ProgramData) {
        $patterns += (Join-Path $env:ProgramData 'miniconda3\python.exe')
        $patterns += (Join-Path $env:ProgramData 'anaconda3\python.exe')
    }
    foreach ($pattern in $patterns) {
        try {
            $found = Get-ChildItem -Path $pattern -ErrorAction SilentlyContinue | Select-Object -First 1
        } catch {
            continue
        }
        if ($found -and (Test-PythonUsable $found.FullName)) { return $found.FullName }
    }
    return $null
}

function Resolve-FromConda {
    $conda = Get-Command conda -ErrorAction SilentlyContinue
    if (-not $conda) { return $null }
    $base = Invoke-NativeCapture $conda.Source @('info', '--base')
    if ($base.Code -eq 0 -and $base.Output) {
        $candidate = Join-Path "$($base.Output)".Trim() 'python.exe'
        if (Test-PythonUsable $candidate) { return $candidate }
    }
    $json = Invoke-NativeCapture $conda.Source @('env', 'list', '--json')
    if ($json.Code -ne 0 -or -not $json.Output) { return $null }
    try {
        $parsed = "$($json.Output)" | ConvertFrom-Json
    } catch {
        return $null
    }
    if (-not $parsed -or -not $parsed.envs) { return $null }
    foreach ($envDir in $parsed.envs) {
        $candidate = Join-Path $envDir 'python.exe'
        if (Test-PythonUsable $candidate) { return $candidate }
    }
    return $null
}

function Find-Python {
    if ($env:NINFER_LAUNCHER_PYTHON) {
        if (Test-PythonUsable $env:NINFER_LAUNCHER_PYTHON) { return $env:NINFER_LAUNCHER_PYTHON }
        Write-Warning "NINFER_LAUNCHER_PYTHON=$($env:NINFER_LAUNCHER_PYTHON) is not a usable Python 3.$MinMinor+ interpreter; probing further."
    }
    if (Test-Path -LiteralPath $BundledPython -PathType Leaf) {
        if (-not (Test-PythonUsable $BundledPython)) {
            throw "The Python runtime bundled with this archive is not usable: $BundledPython. Re-extract the archive or set NINFER_LAUNCHER_PYTHON."
        }
        return $BundledPython
    }
    if (Test-PythonUsable $PortableExe) { return $PortableExe }
    foreach ($resolver in @('Resolve-FromPyLauncher', 'Resolve-FromPath', 'Resolve-FromKnownLocations', 'Resolve-FromConda')) {
        $found = & $resolver
        if ($found) { return $found }
    }
    return $null
}

function Install-Pip([string]$Python) {
    $check = Invoke-NativeCapture $Python @('-m', 'pip', '--version')
    if ($check.Code -eq 0) { return }

    Write-Step 'Installing pip into the private runtime.'
    $getPip = Join-Path $RuntimeDir 'get-pip.py'
    try {
        Invoke-Download -Uri 'https://bootstrap.pypa.io/get-pip.py' -OutFile $getPip
    } catch {
        throw "Failed to download get-pip.py: $($_.Exception.Message)`n  URL: https://bootstrap.pypa.io/get-pip.py"
    }
    $arguments = @($getPip, '--no-warn-script-location', '--disable-pip-version-check')
    $proxy = Get-Proxy
    if ($proxy) { $arguments += @('--proxy', $proxy) }
    $size = 0
    if (Test-Path -LiteralPath $getPip) { $size = (Get-Item -LiteralPath $getPip).Length }
    Write-Step "get-pip.py: $size bytes; running it."
    $code = Invoke-NativeStreaming $Python $arguments
    if ($code -ne 0) {
        throw "get-pip.py failed with exit code $code (script $size bytes). Check the network (or HTTPS_PROXY) and retry."
    }
    Remove-Item -LiteralPath $getPip -Force -ErrorAction SilentlyContinue
}

function Install-PortablePython {
    Write-Step "No Python 3.$MinMinor+ found; downloading the official embeddable Python $PinnedVersion (one time, about 11 MB)."
    New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null
    if (Test-Path -LiteralPath $PythonDir) {
        Remove-Item -LiteralPath $PythonDir -Recurse -Force -ErrorAction SilentlyContinue
    }
    New-Item -ItemType Directory -Force -Path $PythonDir | Out-Null

    # Drop a partial download left by an interrupted run.
    Get-ChildItem -LiteralPath $RuntimeDir -Filter 'python-*-embed-amd64.zip' -ErrorAction SilentlyContinue |
        ForEach-Object { Remove-Item -LiteralPath $_.FullName -Force -ErrorAction SilentlyContinue }

    $archive = Join-Path $RuntimeDir "python-$PinnedVersion-embed-amd64.zip"
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    try {
        Invoke-Download -Uri $EmbedUrl -OutFile $archive
    } catch {
        $reason = $_.Exception.Message
        throw "Failed to download the embeddable Python: $reason`n  URL: $EmbedUrl`n  You can also install Python 3.$MinMinor+ manually or set NINFER_LAUNCHER_PYTHON."
    }

    $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $archive).Hash.ToLower()
    if ($PinnedVersion -eq '3.11.9' -and -not $env:NINFER_LAUNCHER_PYTHON_URL -and $actual -ne $PinnedSha256) {
        Remove-Item -LiteralPath $archive -Force -ErrorAction SilentlyContinue
        throw 'SHA256 mismatch for the downloaded embeddable Python; the file was deleted.'
    }

    Write-Step 'Extracting the embeddable Python.'
    $tar = Get-Command tar.exe -ErrorAction SilentlyContinue
    $code = 1
    if ($tar) { $code = Invoke-Native $tar.Source @('-xf', $archive, '-C', $PythonDir) }
    if ($code -ne 0) {
        Expand-Archive -Path $archive -DestinationPath $PythonDir -Force
    }
    # tar can briefly keep the archive open; retry removal a few times.
    for ($attempt = 0; $attempt -lt 5; $attempt++) {
        if (-not (Test-Path -LiteralPath $archive)) { break }
        Remove-Item -LiteralPath $archive -Force -ErrorAction SilentlyContinue
        if (Test-Path -LiteralPath $archive) { Start-Sleep -Milliseconds 300 }
    }

    Enable-LauncherSitePackages $PythonDir
    Install-Pip $PortableExe

    if (-not (Test-PythonUsable $PortableExe)) {
        throw "The embeddable Python is not usable: $PortableExe"
    }
    return $PortableExe
}

function Ensure-Dependencies([string]$Python) {
    $check = Invoke-NativeCapture $Python @('-c', 'import fastapi, uvicorn, httpx')
    if ($check.Code -eq 0) { return }

    $pip = Invoke-NativeCapture $Python @('-m', 'pip', '--version')
    if ($pip.Code -ne 0) {
        Write-Step 'pip is missing; trying ensurepip.'
        Invoke-Native $Python @('-m', 'ensurepip', '--upgrade') | Out-Null
        $pip = Invoke-NativeCapture $Python @('-m', 'pip', '--version')
        if ($pip.Code -ne 0) {
            throw "pip is not available for $Python. Install pip or set NINFER_LAUNCHER_PYTHON to another interpreter."
        }
    }

    Write-Step 'Installing launcher dependencies (fastapi, uvicorn, httpx).'
    $arguments = @('-m', 'pip', 'install', '--disable-pip-version-check', '-r', $Requirements)
    $proxy = Get-Proxy
    if ($proxy) { $arguments += @('--proxy', $proxy) }
    $code = Invoke-NativeStreaming $Python $arguments
    if ($code -ne 0) {
        throw "Dependency installation failed. Check the network (or HTTPS_PROXY) and retry, or run manually:`n  $Python -m pip install -r $Requirements"
    }
    $check = Invoke-NativeCapture $Python @('-c', 'import fastapi, uvicorn, httpx')
    if ($check.Code -ne 0) { throw 'Dependencies still cannot be imported after installation.' }
}

# ------------------------------------------------- engine onboarding

# First run asks how to obtain ninfer-serve.exe: download the latest GitHub
# release (the GPU is profiled from nvidia-smi) or point at a local build.
# The answer is handed to launcher.py with --engine, which persists it in
# settings.json; the marker file keeps a deliberate "skip" from asking again.
$EngineMarker = Join-Path $HomeDir 'engine-choice.json'
$ReleaseRepo = 'zjwan461/ninfer-windows'

# Published archives: one per compute architecture (ninfer-windows-x64-cuda<ver>-sm<arch>-<rev>.7z.001
# since the per-arch release workflow; older per-card releases used <arch>-<card>-x64-<ver>.zip).
# They are matched by the architecture token; a card token in the name is preferred when present.
#
# A card that is not one of the measured targets still gets a published archive as long as its
# compute capability matches one of them:
#   * compute capability is a hard runtime gate -- startup.cpp compares it bit for bit and the
#     build carries no PTX -- so an archive of another capability cannot run at all;
#   * the SM-count constant only sizes the attention split geometry, and running the 128-SM build
#     on an 80-SM card measured identical (NINFER_4080S_BASELINE.md section 1), so an approximate
#     archive costs throughput within the noise, not correctness.
# Among same-capability archives the smallest SM count is picked: a smaller split cap never pushes
# a narrower card into a second attention wave, while under-filling a wider card measured as noise.
$ReleaseCards = @(
    @{ Card = 'rtx3090';   Match = '3090'; Arch = 86;  SmCount = 82 },
    @{ Card = 'rtx4090';   Match = '4090'; Arch = 89;  SmCount = 128 },
    @{ Card = 'rtx4080s';  Match = '4080'; Arch = 89;  SmCount = 80 },
    @{ Card = 'rtx5060ti'; Match = '5060'; Arch = 120; SmCount = 36 }
)
$ArchTokens = @{ 86 = 'sm86'; 89 = 'sm89'; 120 = 'sm120' }

function Get-GpuProfile {
    # Name, compute capability (89 / 120 / ...) and total VRAM of the first GPU. $null when
    # nvidia-smi is missing or its output cannot be read; the caller then falls back to asking
    # for a local build instead of guessing.
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if (-not $smi) { return $null }
    $result = Invoke-NativeCapture $smi.Source @(
        '--query-gpu=name,compute_cap,memory.total', '--format=csv,noheader,nounits')
    if ($result.Code -ne 0 -or -not $result.Output) { return $null }
    $line = @($result.Output | Where-Object { "$_".Trim() } | Select-Object -First 1)
    if (-not $line) { return $null }
    $fields = "$line".Split(',')
    if ($fields.Count -lt 2) { return $null }
    $capability = 0
    if (-not [int]::TryParse($fields[1].Trim().Replace('.', ''), [ref]$capability)) { return $null }
    $total = 0.0
    if ($fields.Count -ge 3) { [void][double]::TryParse($fields[2].Trim(), [ref]$total) }
    return @{
        Name              = $fields[0].Trim()
        ComputeCapability = $capability
        TotalMib          = $total
    }
}

function Select-ReleaseProfile([hashtable]$Gpu) {
    # Exact model first (a 4090 D still matches 4090), then the conservative same-capability
    # archive. $null means no published archive can run on this GPU at all.
    foreach ($entry in $ReleaseCards) {
        if ($entry.Arch -ne $Gpu.ComputeCapability) { continue }
        if ($Gpu.Name -match $entry.Match) { return @{ Entry = $entry; Exact = $true } }
    }
    $same = @($ReleaseCards |
        Where-Object { $_.Arch -eq $Gpu.ComputeCapability } |
        Sort-Object -Property SmCount)
    if ($same.Count -eq 0) { return $null }
    return @{ Entry = $same[0]; Exact = $false }
}

function Get-SavedEngine {
    $path = Join-Path $HomeDir 'settings.json'
    if (-not (Test-Path -LiteralPath $path)) { return $null }
    try {
        $settings = Get-Content -Raw -LiteralPath $path | ConvertFrom-Json
    } catch {
        return $null
    }
    $engine = $settings.engine_binary
    if ($engine -and (Test-Path -LiteralPath $engine -PathType Leaf)) { return "$engine" }
    return $null
}

function Get-EngineCandidates {
    $candidates = @()
    if ($env:NINFER_SERVER) { $candidates += $env:NINFER_SERVER }
    # Downloaded releases land under the launcher home, which NINFER_LAUNCHER_HOME can move away
    # from %LOCALAPPDATA%; scanning the hardcoded default would then miss its own download.
    $candidates += (Join-Path $HomeDir 'engine\*\*\ninfer-serve.exe')
    $candidates += (Join-Path $RepoRoot 'ninfer-serve.exe')
    $candidates += (Join-Path $RepoRoot 'apps\ninfer-serve.exe')
    # A release extracted beside the launcher: <ProductName>\ninfer-serve.exe
    $candidates += (Join-Path $RepoRoot 'ninfer-windows-*\ninfer-serve.exe')
    $candidates += (Join-Path $RepoRoot 'dist\*\ninfer-serve.exe')
    $candidates += (Join-Path $RepoRoot 'dist\*\*\ninfer-serve.exe')
    $candidates += (Join-Path $RepoRoot 'build\apps\ninfer-serve.exe')
    $candidates += (Join-Path $RepoRoot 'build-ninja\apps\ninfer-serve.exe')
    # One build per compute architecture: sm86 (RTX 30), sm89 (RTX 40) and sm120a (RTX 50).
    $candidates += (Join-Path $RepoRoot 'build-sm86\apps\ninfer-serve.exe')
    $candidates += (Join-Path $RepoRoot 'build-sm89\apps\ninfer-serve.exe')
    $candidates += (Join-Path $RepoRoot 'build-sm120a\apps\ninfer-serve.exe')
    return $candidates
}

function Get-LocalBuildEngine {
    # A build in this checkout beats a downloaded or extracted release: it matches the local
    # revision, and the per-architecture directory name says which cards it runs on. Ask the GPU
    # first (build-sm89 on a 40 series card, build-sm120a on a 50 series one), then any build.
    $order = @()
    $gpu = Get-GpuProfile
    if ($gpu) {
        switch ($gpu.ComputeCapability) {
            86  { $order += 'build-sm86' }
            89  { $order += 'build-sm89' }
            120 { $order += 'build-sm120a' }
        }
    }
    $order += @('build-sm86', 'build-sm89', 'build-sm120a', 'build', 'build-ninja')
    foreach ($name in ($order | Select-Object -Unique)) {
        $candidate = Join-Path $RepoRoot "$name\apps\ninfer-serve.exe"
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            return (Resolve-Path -LiteralPath $candidate).Path
        }
    }
    return $null
}

function Find-ExistingEngine {
    # NINFER_SERVER is the explicit override; a source build in the checkout is the default;
    # a saved choice (a release the WebUI picked, or a path the user typed) comes after it.
    if ($env:NINFER_SERVER -and (Test-Path -LiteralPath $env:NINFER_SERVER -PathType Leaf)) {
        return (Resolve-Path -LiteralPath $env:NINFER_SERVER).Path
    }
    $local = Get-LocalBuildEngine
    if ($local) { return $local }
    $saved = Get-SavedEngine
    if ($saved) { return $saved }
    foreach ($candidate in Get-EngineCandidates) {
        try {
            $found = Get-ChildItem -Path $candidate -ErrorAction SilentlyContinue | Select-Object -First 1
        } catch {
            continue
        }
        if ($found -and $found.PSIsContainer -eq $false) { return $found.FullName }
    }
    return $null
}

function Get-ReleaseHeaders {
    return @{ 'User-Agent' = 'ninfer-launcher'; 'Accept' = 'application/vnd.github+json' }
}

function Invoke-DownloadStreamed([string]$Uri, [string]$OutFile) {
    # Streamed to disk with progress lines instead of Invoke-WebRequest's silent blob, but with
    # no rate cap: the link decides the speed.
    Add-Type -AssemblyName System.Net.Http
    $handler = New-Object System.Net.Http.HttpClientHandler
    $proxy = Get-Proxy
    if ($proxy) {
        $handler.Proxy = New-Object System.Net.WebProxy($proxy)
        $handler.UseProxy = $true
    }
    $client = New-Object System.Net.Http.HttpClient($handler)
    $client.Timeout = [TimeSpan]::FromHours(2)
    foreach ($pair in (Get-ReleaseHeaders).GetEnumerator()) {
        [void]$client.DefaultRequestHeaders.TryAddWithoutValidation($pair.Key, $pair.Value)
    }
    $response = $null
    $input = $null
    $output = $null
    try {
        $response = $client.GetAsync($Uri, [System.Net.Http.HttpCompletionOption]::ResponseHeadersRead).Result
        $response.EnsureSuccessStatusCode() | Out-Null
        $total = $response.Content.Headers.ContentLength
        $input = $response.Content.ReadAsStreamAsync().Result
        $output = [System.IO.File]::Create($OutFile)
        $buffer = New-Object byte[] (1048576)
        [int64]$done = 0
        [int64]$nextReport = 0
        while (($read = $input.Read($buffer, 0, $buffer.Length)) -gt 0) {
            $output.Write($buffer, 0, $read)
            $done += $read
            if ($done -ge $nextReport) {
                $mib = [math]::Round($done / 1MB, 1)
                if ($total -gt 0) {
                    $percent = [math]::Round(100 * $done / $total)
                    Write-Step ("downloading {0} MiB / {1} MiB ({2}%)" -f $mib, [math]::Round($total / 1MB, 1), $percent)
                } else {
                    Write-Step ("downloading {0} MiB" -f $mib)
                }
                $nextReport = $done + (128 * 1MB)
            }
        }
    } finally {
        if ($output) { $output.Close() }
        if ($input) { $input.Close() }
        if ($response) { $response.Dispose() }
        $client.Dispose()
    }
}

function Expand-ArchiveTool([string]$Archive, [string]$Destination) {
    # 7z archives: prefer the 7-Zip CLI (it also reads split .7z.001 volumes), then tar.exe, whose
    # libarchive reads 7z, then Expand-Archive for a plain .zip.
    if ($Archive -like '*.7z*') {
        $sevenZip = Get-Command 7z.exe -ErrorAction SilentlyContinue
        $sevenZipPath = if ($sevenZip) { $sevenZip.Source } else { $null }
        if (-not $sevenZipPath -and $env:ProgramFiles) {
            $candidate = Join-Path $env:ProgramFiles '7-Zip\7z.exe'
            if (Test-Path -LiteralPath $candidate) { $sevenZipPath = $candidate }
        }
        if ($sevenZipPath) {
            $code = Invoke-Native $sevenZipPath @('x', '-y', "-o$Destination", $Archive)
            if ($code -eq 0) { return }
            Write-Warning "7z failed with exit code $code; trying tar."
        }
    }
    $tar = Get-Command tar.exe -ErrorAction SilentlyContinue
    if ($tar) {
        $code = Invoke-Native $tar.Source @('-xf', $Archive, '-C', $Destination)
        if ($code -eq 0) { return }
        Write-Warning "tar failed with exit code $code; falling back to Expand-Archive."
    }
    Expand-Archive -Path $Archive -DestinationPath $Destination -Force
}

function Find-EngineUnder([string]$Root) {
    try {
        $found = Get-ChildItem -LiteralPath $Root -Recurse -Filter 'ninfer-serve.exe' -ErrorAction SilentlyContinue |
            Select-Object -First 1
    } catch {
        return $null
    }
    if ($found) { return $found.FullName }
    return $null
}

function Install-ReleaseEngine {
    $gpu = Get-GpuProfile
    if (-not $gpu) {
        Write-Host '[launcher] Cannot read the GPU: nvidia-smi is missing or its output is unreadable.' -ForegroundColor Yellow
        Write-Host '           Point at a local build, or set NINFER_SERVER.' -ForegroundColor Yellow
        return $null
    }
    $capability = '{0}.{1}' -f [math]::Floor($gpu.ComputeCapability / 10), ($gpu.ComputeCapability % 10)
    # 12.x builds are architecture-specific, so CMake takes the "a" suffix there.
    $cudaArch = if ($gpu.ComputeCapability -ge 100) {
        "$($gpu.ComputeCapability)a"
    } else {
        "$($gpu.ComputeCapability)"
    }
    $pick = Select-ReleaseProfile $gpu
    if (-not $pick) {
        # A binary only runs on the compute capability it was compiled for (no PTX is embedded),
        # so when nothing published matches, a source build is the only route.
        Write-Host ("[launcher] {0} is compute capability {1}; no published archive covers it." -f $gpu.Name, $capability) -ForegroundColor Yellow
        Write-Host '           Build the engine for that capability instead:' -ForegroundColor Yellow
        Write-Host ("             cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release " +
            "-DCMAKE_CUDA_ARCHITECTURES=$cudaArch -DNINFER_ALLOW_UNQUALIFIED_ARCH=ON " +
            "-DNINFER_TARGET_SM_COUNT=<even 32-128, your card's SM count>") -ForegroundColor Yellow
        return $null
    }

    $entry = $pick.Entry
    if ($pick.Exact) {
        Write-Step "Detected $($gpu.Name) - release profile $($entry.Card) ($($entry.SmCount) SMs)."
    } else {
        Write-Step "Detected $($gpu.Name), compute capability $capability - no archive is published for that model."
        Write-Step "Using the closest published profile: $($entry.Card) ($($entry.SmCount) SMs, same capability)."
        Write-Host ("[launcher] Its attention split geometry is sized for {0} SMs, not your card's. That gap" -f $entry.SmCount) -ForegroundColor Yellow
        Write-Host '           measured as noise between the 80- and 128-SM builds, so this archive runs; on a' -ForegroundColor Yellow
        Write-Host '           card much wider than that it only leaves part of the GPU idle. Keep' -ForegroundColor Yellow
        Write-Host '           --kv-capacity auto so the KV pool is sized from your own free VRAM. For a matched' -ForegroundColor Yellow
        Write-Host '           build:' -ForegroundColor Yellow
        Write-Host ("             cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release " +
            "-DCMAKE_CUDA_ARCHITECTURES=$cudaArch -DNINFER_TARGET_SM_COUNT=<your card's SM count>") -ForegroundColor Yellow
    }

    $proxy = Get-Proxy
    $arguments = @{
        Uri = "https://api.github.com/repos/$ReleaseRepo/releases/latest"
        Headers = Get-ReleaseHeaders
        UseBasicParsing = $true
    }
    if ($proxy) { $arguments['Proxy'] = $proxy }
    try {
        $release = Invoke-RestMethod @arguments
    } catch {
        Write-Host "[launcher] Cannot reach GitHub: $($_.Exception.Message)" -ForegroundColor Yellow
        return $null
    }

    $archToken = $ArchTokens[$entry.Arch]
    # One archive per architecture since the release workflow moved to per-arch builds; older
    # per-card releases named the card too. Accept .zip and 7z (.7z / .7z.001).
    $archives = @($release.assets | Where-Object {
        ($_.name -like '*.zip' -or $_.name -like '*.7z' -or $_.name -like '*.7z.001') -and
        $_.name -like "*$archToken*"
    })
    $asset = @($archives | Where-Object { $_.name -like "*$($entry.Card)*" }) | Select-Object -First 1
    if (-not $asset) { $asset = $archives | Select-Object -First 1 }
    if (-not $asset) {
        Write-Host "[launcher] Release $($release.tag_name) has no $archToken archive." -ForegroundColor Yellow
        return $null
    }
    # A split 7z archive is .7z.001, .7z.002, ...; .001 names the set.
    $volumes = @($asset)
    if ($asset.name -match '\.7z\.\d+$') {
        $base = $asset.name -replace '\.7z\.\d+$', ''
        $volumes = @($release.assets | Where-Object {
            $_.name -match ('^' + [regex]::Escape($base) + '\.7z\.\d+$')
        } | Sort-Object name)
    }
    Write-Step "Release $($release.tag_name): $($asset.name) ($([math]::Round($asset.size / 1MB, 1)) MiB)"

    $target = Join-Path (Join-Path $HomeDir 'engine') $release.tag_name
    New-Item -ItemType Directory -Force -Path $target | Out-Null
    foreach ($volume in $volumes) {
        $archive = Join-Path $target $volume.name
        if ((Test-Path -LiteralPath $archive) -and ((Get-Item -LiteralPath $archive).Length -eq $volume.size)) {
            Write-Step "Using the archive already downloaded at $archive"
            continue
        }
        if (Test-Path -LiteralPath $archive) { Remove-Item -LiteralPath $archive -Force }
        Invoke-DownloadStreamed -Uri $volume.browser_download_url -OutFile $archive
        $digest = "$($volume.digest)"
        if ($digest -like 'sha256:*') {
            $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $archive).Hash.ToLower()
            if ($actual -ne $digest.Substring(7).ToLower()) {
                Remove-Item -LiteralPath $archive -Force -ErrorAction SilentlyContinue
                Write-Host '[launcher] The downloaded archive does not match its published SHA-256; deleted.' -ForegroundColor Red
                return $null
            }
            Write-Step 'SHA-256 matches the release digest.'
        }
    }
    $archive = Join-Path $target $asset.name

    Write-Step "Extracting into $target"
    Expand-ArchiveTool -Archive $archive -Destination $target
    $engine = Find-EngineUnder $target
    if (-not $engine) {
        Write-Host "[launcher] No ninfer-serve.exe inside $archive" -ForegroundColor Red
        return $null
    }
    Write-Step "Engine: $engine"
    return $engine
}

function Resolve-LocalEngine([string]$Path) {
    if (-not $Path) { return $null }
    $Path = $Path.Trim('"').Trim()
    if (-not (Test-Path -LiteralPath $Path)) {
        Write-Host "[launcher] Not found: $Path" -ForegroundColor Yellow
        return $null
    }
    if (Test-Path -LiteralPath $Path -PathType Leaf) {
        if ((Split-Path -Leaf $Path) -eq 'ninfer-serve.exe') { return (Resolve-Path -LiteralPath $Path).Path }
        Write-Host "[launcher] That file is not ninfer-serve.exe." -ForegroundColor Yellow
        return $null
    }
    foreach ($relative in @('ninfer-serve.exe', 'apps\ninfer-serve.exe', 'build\apps\ninfer-serve.exe', 'bin\ninfer-serve.exe')) {
        $candidate = Join-Path $Path $relative
        if (Test-Path -LiteralPath $candidate -PathType Leaf) { return (Resolve-Path -LiteralPath $candidate).Path }
    }
    $found = Find-EngineUnder $Path
    if ($found) { return $found }
    Write-Host "[launcher] No ninfer-serve.exe under $Path" -ForegroundColor Yellow
    return $null
}

function Save-EngineChoice([string]$Choice, [string]$Engine) {
    $payload = [ordered]@{
        choice = $Choice
        engine = $Engine
        at = (Get-Date).ToString('o')
    }
    try {
        New-Item -ItemType Directory -Force -Path $HomeDir | Out-Null
        $payload | ConvertTo-Json | Set-Content -LiteralPath $EngineMarker -Encoding Ascii
    } catch {
        # The marker only suppresses the prompt; failing to write it is not fatal.
    }
}

function Invoke-EngineOnboarding {
    if ($env:NINFER_LAUNCHER_NO_PROMPT) { return $null }
    $existing = Find-ExistingEngine
    if ($existing) { return $existing }

    # No prompt any more: detect the GPU and take the matching release automatically. The
    # repository ships sm86 (RTX 30), sm89 (RTX 40) and sm120a (RTX 50) only.
    $gpu = Get-GpuProfile
    if (-not $gpu) {
        Write-Host '[launcher] No ninfer-serve.exe found, and the GPU could not be read (nvidia-smi is missing or its output is unreadable).' -ForegroundColor Yellow
        Write-Host '           Build the engine locally, or set NINFER_SERVER to its path.' -ForegroundColor Yellow
        return $null
    }
    $capability = '{0}.{1}' -f [math]::Floor($gpu.ComputeCapability / 10), ($gpu.ComputeCapability % 10)
    if ($gpu.ComputeCapability -notin 86, 89, 120) {
        Write-Host ("[launcher] {0} is compute capability {1}; this repository ships archives for the RTX 30, 40 and 50 series (sm86, sm89, sm120a) only." -f $gpu.Name, $capability) -ForegroundColor Yellow
        Write-Host '           Build the engine for that capability, or set NINFER_SERVER.' -ForegroundColor Yellow
        return $null
    }
    Write-Step "Detected $($gpu.Name) - downloading the latest release for this architecture."
    $engine = Install-ReleaseEngine
    if ($engine) {
        Save-EngineChoice -Choice 'release' -Engine $engine
        return $engine
    }
    Write-Host '[launcher] The automatic download failed; set the engine later in the WebUI or via NINFER_SERVER.' -ForegroundColor Yellow
    return $null
}

# ------------------------------------------------------------------ main

$python = Find-Python
if (-not $python) {
    $python = Install-PortablePython
} elseif ($python -eq $BundledPython) {
    Write-Step "Using bundled Python runtime: $python"
} else {
    Write-Step "Using Python: $python"
}
if ($python -eq $BundledPython) {
    $check = Invoke-NativeCapture $python @('-c', 'import fastapi, uvicorn, httpx')
    if ($check.Code -ne 0) {
        throw "The Python runtime bundled with this archive cannot import fastapi, uvicorn and httpx: $python. Re-extract the archive or set NINFER_LAUNCHER_PYTHON."
    }
} else {
    Ensure-Dependencies $python
}

if (-not (Test-Path -LiteralPath $LauncherScript)) {
    throw "Launcher entry point not found: $LauncherScript"
}

  $engine = Invoke-EngineOnboarding
  if ($engine) {
      $LauncherArgs = @($LauncherArgs) + @('--engine', $engine)
  }

  # The WebUI (Vue 3 + Vite, tools/launcher/web) is not committed as a bundle: build it on first run
  # when tools/launcher/static/index.html is missing. A release checkout without Node still starts
  # the server and explains what to run.
  $WebRoot = Join-Path $PSScriptRoot 'web'
  $StaticIndex = Join-Path $PSScriptRoot 'static\index.html'
  if (-not (Test-Path -LiteralPath $StaticIndex)) {
      $npm = Get-Command npm.cmd -ErrorAction SilentlyContinue
      if (-not $npm) { $npm = Get-Command npm -ErrorAction SilentlyContinue }
      if ($npm) {
          Write-Step 'Building the launcher WebUI (npm install + npm run build).'
          Push-Location $WebRoot
          try {
              & $npm.Source install --no-audit --no-fund
              if ($LASTEXITCODE -eq 0) { & $npm.Source run build }
              if ($LASTEXITCODE -ne 0) {
                  Write-Host '[launcher] WebUI build failed; run npm install and npm run build in tools/launcher/web.' -ForegroundColor Yellow
              }
          } finally {
              Pop-Location
          }
      } else {
          Write-Host '[launcher] The WebUI bundle is missing. Install Node.js and run npm install and npm run build in tools/launcher/web.' -ForegroundColor Yellow
      }
  }

  & $python $LauncherScript @LauncherArgs
  exit $LASTEXITCODE
