#Requires -Version 5.1
<#
.SYNOPSIS
    Cross-artifact regression matrix for the model formats and draft backends.

.DESCRIPTION
    A change to one weight format must not disturb the others. This runner loads a
    manifest of local artifacts and, for every entry, drives the artifact-gated
    Engine tests plus CLI probes, then requires every enabled draft backend to emit
    exactly the tokens the plain decode emits for the same prompt. It prints one
    line per check and exits 1 when a check fails, so it can gate a release or a
    merge to a format-specific branch.

    Artifacts stay outside the repository; only their paths live in the manifest.

    The runner is Windows-only tooling: it launches the Windows executables through cmd.exe and
    redirects TEMP, so it lives under tests\regression rather than scripts\, whose .bat/.ps1
    pairs each need a Bash counterpart.

.PARAMETER Manifest
    JSON manifest, default model-regression.json next to this script. Schema:

    [
      {
        "name": "int8-dflash2",
        "artifact": "E:/models/qwen3_8_27b_a8.ninfer",
        "draft": [ { "backend": "mtp", "tokens": 3 },
                   { "backend": "dflash2", "tokens": 6 } ],

        "dflash2Matrix": true,
        "expectFailure": [ "prefix-concurrent" ]
      }
    ]

    name           label used in the report and in the per-check log names
    artifact       path to a .ninfer artifact
    draft          optional speculative backends to compare against plain decode
    dflash2Matrix  run the DFlash2 argv matrix (K, graph, optimized head, batch, KV)
    expectFailure  check names that are known to fail on this artifact for reasons
                   unrelated to the change under test; they report XFAIL and do not
                   fail the run

.PARAMETER BuildDirectory
    CMake build tree that holds apps\ and tests\ (default build).

.PARAMETER MaxNewTokens
    Token budget of the CLI probes (default 24). Greedy, thinking off.

.PARAMETER LogDirectory
    Where the per-check logs are written (default $env:TEMP\infer-model-regression).

.EXAMPLE
    tests\regression\run-model-regression.ps1 -BuildDirectory build-4080s
#>
[CmdletBinding()]
param(
    [string]$Manifest,
    [string]$BuildDirectory = 'build',
    [int]$MaxNewTokens = 24,
    [string]$Prompt = 'Write a Python function that merges two sorted lists.',
    [string]$LogDirectory = (Join-Path ([IO.Path]::GetTempPath()) 'infer-model-regression')
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$scriptDirectory = $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($scriptDirectory)) { $scriptDirectory = Split-Path -Parent $PSCommandPath }
if ([string]::IsNullOrWhiteSpace($scriptDirectory)) { $scriptDirectory = (Get-Location).Path }
$root = Split-Path -Parent (Split-Path -Parent $scriptDirectory)
if ([string]::IsNullOrWhiteSpace($Manifest)) { $Manifest = Join-Path $scriptDirectory 'model-regression.json' }
$build = if ([IO.Path]::IsPathRooted($BuildDirectory)) { $BuildDirectory } else { Join-Path $root $BuildDirectory }
$cli = Join-Path $build 'apps\ninfer.exe'
$tests = Join-Path $build 'tests'
$manifestPath = if ([IO.Path]::IsPathRooted($Manifest)) { $Manifest } else { Join-Path $root $Manifest }

foreach ($path in $cli, $manifestPath) {
    if (-not (Test-Path $path)) { throw "missing $path" }
}
New-Item -ItemType Directory -Force -Path $LogDirectory | Out-Null

# The artifact tests write scratch files through the C runtime, which cannot reach a redirected
# system temp directory on every machine; keep their scratch inside the log directory.
$env:TEMP = $LogDirectory
$env:TMP = $LogDirectory

$results = [System.Collections.Generic.List[object]]::new()
function Add-Result([string]$Label, [string]$Status, [double]$Seconds, [string]$Detail) {
    $results.Add([pscustomobject]@{ Check = $Label; Status = $Status; Seconds = $Seconds; Detail = $Detail })
    Write-Host ('{0,-46} {1,-10} {2,7:N1}s  {3}' -f $Label, $Status, $Seconds, $Detail)
}

# A run that dies inside the engine leaves its process behind holding GPU memory and the image
# file, which stalls the following checks. Only test processes are swept, never a served engine.
function Clear-TestProcesses {
    Get-Process | Where-Object { $_.ProcessName -like 'ninfer_qwen*' -and -not $_.HasExited } | ForEach-Object {
        try { $_.Kill() | Out-Null } catch { }
    }
    Start-Sleep -Milliseconds 400
}

function Invoke-Native {
    param([string]$Label, [string]$Exe, [string]$Arguments, [hashtable]$Environment = @{}, [bool]$ExpectFailure = $false)
    $saved = @{}
    foreach ($key in $Environment.Keys) {
        $saved[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
        [Environment]::SetEnvironmentVariable($key, $Environment[$key], 'Process')
    }
    $log = Join-Path $LogDirectory (($Label -replace '[^A-Za-z0-9.-]', '_') + '.log')
    $command = if ($Arguments) { "`"$Exe`" $Arguments" } else { "`"$Exe`"" }
    $watch = [Diagnostics.Stopwatch]::StartNew()
    try {
        & cmd /c "$command > `"$log`" 2>&1"
        $code = $LASTEXITCODE
    }
    finally {
        $watch.Stop()
        Clear-TestProcesses
        foreach ($key in $Environment.Keys) {
            [Environment]::SetEnvironmentVariable($key, $saved[$key], 'Process')
        }
    }
    $tail = ''
    $ids = ''
    if (Test-Path $log) {
        $lines = @(Get-Content $log)
        if ($lines.Count -gt 0) {
            $tail = ($lines[-1] -replace '\s+', ' ').Trim()
            if ($tail.Length -gt 120) { $tail = $tail.Substring(0, 120) }
        }
        $idLine = @($lines | Where-Object { $_ -match 'generated ids' })
        if ($idLine.Count -gt 0) {
            $ids = (($idLine[0] -replace '^.*generated ids\s*', '') -replace '\s+', ' ').Trim()
        }
    }
    $status = if ($ExpectFailure -and $code -ne 0) { 'XFAIL' } elseif ($code -eq 77) { 'SKIP' } elseif ($code -eq 0) { 'PASS' } else { "FAIL($code)" }
    if ($ExpectFailure -and $code -eq 0) { $status = 'PASS(was expected to fail)' }
    Add-Result $Label $status $watch.Elapsed.TotalSeconds $tail
    return [pscustomobject]@{ Code = $code; Ids = $ids; Known = $ExpectFailure }
}

$entries = Get-Content -Raw $manifestPath | ConvertFrom-Json
if (-not $entries) { throw "empty manifest $manifestPath" }

foreach ($entry in @($entries)) {
    $name = $entry.name
    $artifact = $entry.artifact
    if (-not (Test-Path $artifact)) { throw "$name : missing artifact $artifact" }
    "===== $name"
    $failed = 0
    $knownFailures = @()
    if ($entry.PSObject.Properties['expectFailure']) { $knownFailures = @($entry.expectFailure) }
    function Test-Known { param([string]$Label) foreach ($known in $knownFailures) { if ($Label.EndsWith($known)) { return $true } }; return $false }

    # 1. Plain greedy decode: the reference token sequence for every draft backend.
    $arguments = "--prompt `"$Prompt`" --max-context 4096 --max-new $MaxNewTokens --greedy --no-thinking --print-token-ids"
    $plain = Invoke-Native "$name plain" $cli "`"$artifact`" $arguments" @{} (Test-Known 'plain')
    if ($plain.Code -ne 0 -and -not $plain.Known) { $failed++ }
    if (-not $plain.Ids) {
        Add-Result "$name plain-tokens" 'FAIL' 0 'no token ids printed'
        $failed++
    }

    # 2. Speculation must not change the tokens: every backend is verified by the target.
    $drafts = @(); if ($entry.PSObject.Properties['draft']) { $drafts = @($entry.draft) }
    foreach ($draft in $drafts) {
        if ($null -eq $draft) { continue }
        $label = "$name $($draft.backend)$($draft.tokens)"
        $spec = "--spec $($draft.backend) --draft-tokens $($draft.tokens)"
        $run = Invoke-Native $label $cli "`"$artifact`" $arguments $spec" @{} (Test-Known "$($draft.backend)$($draft.tokens)")
        if ($run.Code -ne 0 -and -not $run.Known) { $failed++; continue }
        if ($run.Code -ne 0) { continue }
        if ($run.Ids -ne $plain.Ids) {
            Add-Result "$label tokens" 'FAIL' 0 "diverged from plain decode: $($run.Ids)"
            $failed++
        } else {
            Add-Result "$label tokens" 'PASS' 0 'matches plain decode'
        }
    }

    # 3. Artifact-gated Engine tests.
    $env:NINFER_TEST_ARTIFACT = $artifact
    $checks = @(
        @{ label = "$name verify-batch"; exe = 'ninfer_qwen3_5_verify_batch_real_test.exe'; args = ''; env = @{} },
        @{ label = "$name verify-batch-draft2"; exe = 'ninfer_qwen3_5_verify_batch_real_test.exe'; args = ''; env = @{ NINFER_TEST_DRAFT = '2' } },
        @{ label = "$name prefix-concurrent"; exe = 'ninfer_qwen3_5_prefix_real_test.exe'; args = ''; env = @{ NINFER_PREFIX_REAL_SCENARIO = 'concurrent' } },
        @{ label = "$name score"; exe = 'ninfer_qwen3_5_score_real_test.exe'; args = ''; env = @{} },
        @{ label = "$name ngram-lossless"; exe = 'ninfer_qwen3_5_ngram_lossless_real_test.exe'; args = ''; env = @{} },
        @{ label = "$name loading"; exe = 'ninfer_qwen3_5_loading_real_test.exe'; args = "--artifact `"$artifact`""; env = @{} }
    )
    if ($entry.PSObject.Properties['dflash2Matrix'] -and $entry.dflash2Matrix) {
        $checks += @{ label = "$name dflash2-k15"; exe = 'ninfer_qwen3_5_dflash2_real_test.exe'; args = '15 1 1 8'; env = @{} }
        $checks += @{ label = "$name dflash2-k7-nograph"; exe = 'ninfer_qwen3_5_dflash2_real_test.exe'; args = '7 1 0 2 bf16 0 0'; env = @{} }
        $checks += @{ label = "$name dflash2-k2-int8"; exe = 'ninfer_qwen3_5_dflash2_real_test.exe'; args = '2 0 0 2 int8'; env = @{} }
    }
    foreach ($check in $checks) {
        $exe = Join-Path $tests $check.exe
        if (-not (Test-Path $exe)) {
            Add-Result $check.label 'SKIP' 0 "missing $($check.exe); build with -DBUILD_TESTING=ON"
            continue
        }
        $run = Invoke-Native $check.label $exe $check.args $check.env (Test-Known $check.label)
        if ($run.Code -notin 0, 77 -and -not $run.Known) { $failed++ }
    }
    Remove-Item Env:\NINFER_TEST_ARTIFACT -ErrorAction SilentlyContinue
    $knownCount = @($results | Where-Object { $_.Status -eq 'XFAIL' -and $_.Check.StartsWith("$name ") }).Count
    if ($failed -gt 0) {
        "===== $name FAILED ($failed check(s))"
    } elseif ($knownCount -gt 0) {
        "===== $name OK ($knownCount known failure(s))"
    } else {
        "===== $name OK"
    }
}

$failures = @($results | Where-Object { $_.Status -like 'FAIL*' })
$skips = @($results | Where-Object { $_.Status -eq 'SKIP' })
$known = @($results | Where-Object { $_.Status -eq 'XFAIL' })
''
'{0} checks: {1} passed, {2} failed, {3} skipped, {4} known failures' -f `
    $results.Count, ($results.Count - $failures.Count - $skips.Count - $known.Count), $failures.Count, $skips.Count, $known.Count
if ($failures.Count -gt 0) {
    'failed checks:'
    $failures | ForEach-Object { "  $($_.Check): $($_.Detail)" }
    exit 1
}
exit 0