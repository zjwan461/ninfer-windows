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

$MinMinor = 10
$PinnedVersion = if ($env:NINFER_LAUNCHER_PYTHON_VERSION) { $env:NINFER_LAUNCHER_PYTHON_VERSION } else { '3.11.9' }
# SHA256 of python-3.11.9-embed-amd64.zip; other versions are downloaded unverified.
$PinnedSha256 = '009d6bf7e3b2ddca3d784fa09f90fe54336d5b60f0e0f305c37f400bf83cfd3b'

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
    $stdout = $process.StandardOutput.ReadToEnd()
    $stderr = $process.StandardError.ReadToEnd()
    $process.WaitForExit()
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
    if (Test-PythonUsable $PortableExe) { return $PortableExe }
    foreach ($resolver in @('Resolve-FromPyLauncher', 'Resolve-FromPath', 'Resolve-FromKnownLocations', 'Resolve-FromConda')) {
        $found = & $resolver
        if ($found) { return $found }
    }
    return $null
}

function Enable-SitePackages([string]$Directory) {
    $pth = Get-ChildItem -LiteralPath $Directory -Filter 'python*._pth' -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $pth) { throw "Cannot find python*._pth under $Directory" }

    $kept = @()
    foreach ($line in @(Get-Content -LiteralPath $pth.FullName)) {
        if ($line -match '^\s*#?\s*import\s+site\s*$') { continue }
        if ($line -match 'site-packages') { continue }
        $kept += $line
    }
    $kept += 'Lib\site-packages'
    $kept += 'import site'
    Set-Content -LiteralPath $pth.FullName -Value $kept -Encoding Ascii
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

    Enable-SitePackages $PythonDir
    Install-Pip $PortableExe

    if (-not (Test-PythonUsable $PortableExe)) {
        throw "The embeddable Python is not usable: $PortableExe"
    }
    return $PortableExe
}

function Ensure-Dependencies([string]$Python) {
    $check = Invoke-NativeCapture $Python @('-c', 'import fastapi, uvicorn, httpx, huggingface_hub')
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

    Write-Step 'Installing launcher dependencies (fastapi, uvicorn, httpx, huggingface_hub).'
    $arguments = @('-m', 'pip', 'install', '--disable-pip-version-check', '-r', $Requirements)
    $proxy = Get-Proxy
    if ($proxy) { $arguments += @('--proxy', $proxy) }
    $code = Invoke-NativeStreaming $Python $arguments
    if ($code -ne 0) {
        throw "Dependency installation failed. Check the network (or HTTPS_PROXY) and retry, or run manually:`n  $Python -m pip install -r $Requirements"
    }
    $check = Invoke-NativeCapture $Python @('-c', 'import fastapi, uvicorn, httpx, huggingface_hub')
    if ($check.Code -ne 0) { throw 'Dependencies still cannot be imported after installation.' }
}

# ------------------------------------------------- engine onboarding

# First run asks how to obtain ninfer-serve.exe: download the latest GitHub
# release (the card is detected from nvidia-smi) or point at a local build.
# The answer is handed to launcher.py with --engine, which persists it in
# settings.json; the marker file keeps a deliberate "skip" from asking again.
$EngineMarker = Join-Path $HomeDir 'engine-choice.json'
$ReleaseRepo = 'zjwan461/ninfer-windows'
# 20 MiB/s: large model and release downloads are capped, not the network.
$DownloadBytesPerSecond = 20 * 1024 * 1024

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
    if ($env:LOCALAPPDATA) {
        $candidates += (Join-Path (Join-Path $env:LOCALAPPDATA 'NInfer-Launcher') 'engine\*\*\ninfer-serve.exe')
    }
    $candidates += (Join-Path $RepoRoot 'ninfer-serve.exe')
    $candidates += (Join-Path $RepoRoot 'dist\*\*\ninfer-serve.exe')
    $candidates += (Join-Path $RepoRoot 'build\apps\ninfer-serve.exe')
    $candidates += (Join-Path $RepoRoot 'build-5060ti\apps\ninfer-serve.exe')
    $candidates += (Join-Path $RepoRoot 'build-4080s\apps\ninfer-serve.exe')
    $candidates += (Join-Path $RepoRoot 'build-4090\apps\ninfer-serve.exe')
    return $candidates
}

function Find-ExistingEngine {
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

function Get-GpuCard {
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if (-not $smi) { return $null }
    $result = Invoke-NativeCapture $smi.Source @('--query-gpu=name,compute_cap', '--format=csv,noheader')
    if ($result.Code -ne 0 -or -not $result.Output) { return $null }
    $line = @($result.Output | Where-Object { "$_".Trim() } | Select-Object -First 1)
    if (-not $line) { return $null }
    $fields = "$line".Split(',')
    if ($fields.Count -lt 2) { return $null }
    $name = $fields[0].Trim()
    if ($name -match '4090') { return @{ Card = 'rtx4090'; Arch = 'sm89'; Name = $name } }
    if ($name -match '4080') { return @{ Card = 'rtx4080s'; Arch = 'sm89'; Name = $name } }
    if ($name -match '5060') { return @{ Card = 'rtx5060ti'; Arch = 'sm120'; Name = $name } }
    return $null
}

function Get-ReleaseHeaders {
    return @{ 'User-Agent' = 'ninfer-launcher'; 'Accept' = 'application/vnd.github+json' }
}

function Invoke-DownloadLimited([string]$Uri, [string]$OutFile, [int64]$BytesPerSecond = $DownloadBytesPerSecond) {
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
        $watch = [System.Diagnostics.Stopwatch]::StartNew()
        [int64]$done = 0
        [int64]$nextReport = 0
        while (($read = $input.Read($buffer, 0, $buffer.Length)) -gt 0) {
            $output.Write($buffer, 0, $read)
            $done += $read
            $expected = $done / $BytesPerSecond
            if ($expected -gt $watch.Elapsed.TotalSeconds) {
                Start-Sleep -Milliseconds ([int](($expected - $watch.Elapsed.TotalSeconds) * 1000))
            }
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
    $card = Get-GpuCard
    if (-not $card) {
        Write-Host '[launcher] No RTX 4090 / 4080 SUPER / 5060 Ti detected.' -ForegroundColor Yellow
        Write-Host '           The published archives only cover those three cards;' -ForegroundColor Yellow
        Write-Host '           build the engine from source for anything else.' -ForegroundColor Yellow
        return $null
    }
    Write-Step "Detected $($card.Name) - release profile $($card.Card) ($($card.Arch))."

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

    $asset = @($release.assets | Where-Object { $_.name -like '*.zip' -and $_.name -like "*$($card.Card)*" }) |
        Select-Object -First 1
    if (-not $asset) {
        Write-Host "[launcher] Release $($release.tag_name) has no archive for $($card.Card)." -ForegroundColor Yellow
        return $null
    }
    Write-Step "Release $($release.tag_name): $($asset.name) ($([math]::Round($asset.size / 1MB, 1)) MiB)"

    $target = Join-Path (Join-Path $HomeDir 'engine') $release.tag_name
    New-Item -ItemType Directory -Force -Path $target | Out-Null
    $archive = Join-Path $target $asset.name
    if ((Test-Path -LiteralPath $archive) -and ((Get-Item -LiteralPath $archive).Length -eq $asset.size)) {
        Write-Step "Using the archive already downloaded at $archive"
    } else {
        if (Test-Path -LiteralPath $archive) { Remove-Item -LiteralPath $archive -Force }
        Invoke-DownloadLimited -Uri $asset.browser_download_url -OutFile $archive
        $digest = "$($asset.digest)"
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
    if (Test-Path -LiteralPath $EngineMarker) {
        Write-Host '[launcher] No engine configured; set one in the WebUI, or delete' -ForegroundColor Yellow
        Write-Host "           $EngineMarker to see the first-run choices again." -ForegroundColor Yellow
        return $null
    }

    Write-Host ''
    Write-Host '[launcher] No ninfer-serve.exe found yet.' -ForegroundColor Cyan
    Write-Host '           1) Download the latest release from GitHub (recommended; matches your card)'
    Write-Host '           2) Point at a local build (ninfer-serve.exe or the build folder)'
    Write-Host '           3) Skip for now (set it later in the WebUI)'
    $answer = Read-Host '[launcher] Choose 1-3'
    if (-not $answer) { $answer = '1' }

    if ($answer -eq '1') {
        $engine = Install-ReleaseEngine
        if ($engine) {
            Save-EngineChoice -Choice 'release' -Engine $engine
            return $engine
        }
        Write-Host '[launcher] Falling back to a local build path.' -ForegroundColor Yellow
        $answer = '2'
    }
    if ($answer -eq '2') {
        $path = Read-Host '[launcher] Path to ninfer-serve.exe or to the build/release folder'
        $engine = Resolve-LocalEngine $path
        if ($engine) {
            Save-EngineChoice -Choice 'local' -Engine $engine
            return $engine
        }
        Write-Host '[launcher] Keeping the prompt for next time.' -ForegroundColor Yellow
        return $null
    }

    Save-EngineChoice -Choice 'skip' -Engine ''
    Write-Host '[launcher] Skipped; the WebUI still starts.' -ForegroundColor Yellow
    return $null
}

# ------------------------------------------------------------------ main

$python = Find-Python
if (-not $python) {
    $python = Install-PortablePython
} else {
    Write-Step "Using Python: $python"
}
Ensure-Dependencies $python

if (-not (Test-Path -LiteralPath $LauncherScript)) {
    throw "Launcher entry point not found: $LauncherScript"
}

$engine = Invoke-EngineOnboarding
if ($engine) {
    $LauncherArgs = @($LauncherArgs) + @('--engine', $engine)
}

& $python $LauncherScript @LauncherArgs
exit $LASTEXITCODE