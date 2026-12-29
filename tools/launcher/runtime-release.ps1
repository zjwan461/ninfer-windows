# Shared pin and layout helper for the embeddable Python runtime.
# Used by tools/launcher/bootstrap.ps1 (first-run fallback) and
# scripts/build-launcher-runtime.ps1 (release archive build).
# ASCII only without a BOM: Windows PowerShell 5.1 decodes .ps1 sources as ANSI.

$LauncherPythonVersion = '3.11.9'
$LauncherPythonSha256 = '009d6bf7e3b2ddca3d784fa09f90fe54336d5b60f0e0f305c37f400bf83cfd3b'
$LauncherPythonEmbedUrl = "https://www.python.org/ftp/python/$LauncherPythonVersion/python-$LauncherPythonVersion-embed-amd64.zip"

function Enable-LauncherSitePackages([string]$Directory) {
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
