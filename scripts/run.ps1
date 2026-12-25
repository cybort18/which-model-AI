<#
.SYNOPSIS
    Zero-footprint ephemeral Windows x86_64 runner for which-model-ai.

.DESCRIPTION
    Downloads the latest Windows x86_64 release binary and SHA256SUMS.txt from
    cybort18/which-model-AI into an isolated temporary directory, verifies the
    SHA-256 digest before execution, runs which-model-ai, and guarantees complete
    cleanup inside a try/finally block (even on errors or Ctrl+C).

    Works both via ephemeral execution:
        irm https://raw.githubusercontent.com/cybort18/which-model-AI/main/scripts/run.ps1 | iex

    Passing arguments when piped to iex:
        $env:WHICH_MODEL_AI_ARGS = "--quick --explain"
        irm https://raw.githubusercontent.com/cybort18/which-model-AI/main/scripts/run.ps1 | iex

    Or via direct local invocation:
        .\scripts\run.ps1 -Args "--quick --explain"
        .\scripts\run.ps1 -LocalBinary .\target\release\which-model-ai.exe -LocalChecksums .\SHA256SUMS.txt -Args "--quick --no-color"
#>
param(
    [Alias('Args')]
    [string]$CliArgs = "",

    [string]$LocalBinary = "",

    [string]$LocalChecksums = ""
)

$ErrorActionPreference = 'Stop'

# Validate Windows x86_64 (handles WOW64 32-bit PowerShell on 64-bit Windows cleanly).
$Arch = $env:PROCESSOR_ARCHITECTURE
if ($env:PROCESSOR_ARCHITEW6432) {
    $Arch = $env:PROCESSOR_ARCHITEW6432
}
if ($Arch -ne 'AMD64') {
    [Console]::Error.WriteLine("[Error] which-model-ai requires Windows x86_64 (AMD64); detected architecture: $Arch")
    if ($PSCommandPath) { exit 1 } else { throw "Unsupported architecture: $Arch" }
}

# Enforce TLS 1.2+ on Windows PowerShell 5.1 (preserving TLS 1.3 where supported).
try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
} catch {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
}

$RepoSlug = 'cybort18/which-model-AI'
$AssetName = 'which-model-ai-windows-x86_64.exe'
$ChecksumsName = 'SHA256SUMS.txt'

function Split-CliArguments {
    param([string]$CommandLine)
    $result = New-Object System.Collections.Generic.List[string]
    if ([string]::IsNullOrWhiteSpace($CommandLine)) {
        return @()
    }

    $len = $CommandLine.Length
    $i = 0
    while ($i -lt $len) {
        while ($i -lt $len -and [char]::IsWhiteSpace($CommandLine[$i])) { $i++ }
        if ($i -ge $len) { break }

        $sb = New-Object System.Text.StringBuilder
        $quote = [char]0
        $sawToken = $false

        while ($i -lt $len) {
            $ch = $CommandLine[$i]
            if ($quote -eq [char]0) {
                if ([char]::IsWhiteSpace($ch)) { break }
                if ($ch -eq '"' -or $ch -eq "'") {
                    $quote = $ch
                    $sawToken = $true
                    $i++
                    continue
                }
                if ($ch -eq '\') {
                    $bsCount = 0
                    while ($i -lt $len -and $CommandLine[$i] -eq '\') { $bsCount++; $i++ }
                    if ($i -lt $len -and $CommandLine[$i] -eq '"') {
                        [void]$sb.Append('\', [int][Math]::Floor($bsCount / 2))
                        if (($bsCount % 2) -eq 1) {
                            [void]$sb.Append('"')
                            $sawToken = $true
                            $i++
                        }
                    } else {
                        [void]$sb.Append('\', $bsCount)
                        $sawToken = $true
                    }
                    continue
                }
                [void]$sb.Append($ch)
                $sawToken = $true
                $i++
            } elseif ($quote -eq '"') {
                if ($ch -eq '\') {
                    $bsCount = 0
                    while ($i -lt $len -and $CommandLine[$i] -eq '\') { $bsCount++; $i++ }
                    if ($i -lt $len -and $CommandLine[$i] -eq '"') {
                        [void]$sb.Append('\', [int][Math]::Floor($bsCount / 2))
                        if (($bsCount % 2) -eq 1) {
                            [void]$sb.Append('"')
                            $i++
                        } else {
                            $quote = [char]0
                            $i++
                        }
                    } else {
                        [void]$sb.Append('\', $bsCount)
                    }
                    continue
                }
                if ($ch -eq '"') {
                    $quote = [char]0
                    $i++
                    continue
                }
                [void]$sb.Append($ch)
                $i++
            } else {
                # Single-quoted literal segment (PowerShell-style).
                if ($ch -eq "'") {
                    $quote = [char]0
                    $i++
                    continue
                }
                [void]$sb.Append($ch)
                $i++
            }
        }

        if ($quote -ne [char]0) {
            throw "Unterminated quote in arguments: $CommandLine"
        }
        if ($sawToken) {
            $result.Add($sb.ToString())
        }
    }
    return $result.ToArray()
}

$EffectiveArgsText = $CliArgs
if ([string]::IsNullOrWhiteSpace($EffectiveArgsText) -and -not [string]::IsNullOrWhiteSpace($env:WHICH_MODEL_AI_ARGS)) {
    $EffectiveArgsText = $env:WHICH_MODEL_AI_ARGS
}
$ArgList = @()

$TempDir = Join-Path ([System.IO.Path]::GetTempPath()) ('which-model-ai-' + [Guid]::NewGuid().ToString('N'))
$ExePath = Join-Path $TempDir $AssetName
$ChecksumsPath = Join-Path $TempDir $ChecksumsName
$ExitCode = 1
$ErrorMessage = $null

try {
    $ArgList = @(Split-CliArguments -CommandLine $EffectiveArgsText)
    New-Item -ItemType Directory -Path $TempDir -Force | Out-Null

    $MatchNames = @($AssetName)
    $UsingLocal = (-not [string]::IsNullOrWhiteSpace($LocalBinary)) -or (-not [string]::IsNullOrWhiteSpace($LocalChecksums))

    if ($UsingLocal) {
        if ([string]::IsNullOrWhiteSpace($LocalBinary) -or [string]::IsNullOrWhiteSpace($LocalChecksums)) {
            throw "Both -LocalBinary and -LocalChecksums must be provided together so SHA-256 verification is never skipped."
        }
        if (-not (Test-Path -LiteralPath $LocalBinary -PathType Leaf)) {
            throw "Local binary not found: $LocalBinary"
        }
        if (-not (Test-Path -LiteralPath $LocalChecksums -PathType Leaf)) {
            throw "Local checksums file not found: $LocalChecksums"
        }

        Copy-Item -LiteralPath $LocalBinary -Destination $ExePath -Force
        Copy-Item -LiteralPath $LocalChecksums -Destination $ChecksumsPath -Force
        $LocalLeaf = [System.IO.Path]::GetFileName($LocalBinary)
        if ($LocalLeaf -and ($MatchNames -notcontains $LocalLeaf)) {
            $MatchNames += $LocalLeaf
        }
        Write-Host "[Fetch] Loaded local binary and checksums into temporary staging directory."
    } else {
        $ReleaseApiUrl = "https://api.github.com/repos/$RepoSlug/releases/latest"
        $Headers = @{
            'User-Agent' = 'which-model-ai-runner'
            'Accept'     = 'application/vnd.github+json'
        }
        Write-Host "[Fetch] Querying latest release from $RepoSlug..."
        $Release = Invoke-RestMethod -Uri $ReleaseApiUrl -Headers $Headers -Method Get

        $BinAsset = $Release.assets | Where-Object { $_.name -eq $AssetName } | Select-Object -First 1
        $SumAsset = $Release.assets | Where-Object { $_.name -eq $ChecksumsName } | Select-Object -First 1
        if (-not $BinAsset -or -not $BinAsset.browser_download_url) {
            throw "Release asset '$AssetName' not found in latest release of $RepoSlug."
        }
        if (-not $SumAsset -or -not $SumAsset.browser_download_url) {
            throw "Checksum manifest '$ChecksumsName' not found in latest release of $RepoSlug. Refusing unverified execution."
        }

        Write-Host "[Fetch] Downloading $AssetName and $ChecksumsName..."
        Invoke-WebRequest -Uri $SumAsset.browser_download_url -OutFile $ChecksumsPath -Headers $Headers -UseBasicParsing
        Invoke-WebRequest -Uri $BinAsset.browser_download_url -OutFile $ExePath -Headers $Headers -UseBasicParsing
    }

    # Parse expected SHA-256 digest for the target executable from SHA256SUMS.txt.
    $ExpectedHash = $null
    $Lines = Get-Content -LiteralPath $ChecksumsPath -ErrorAction Stop
    foreach ($Line in $Lines) {
        $Trimmed = $Line.Trim().TrimStart([char]0xFEFF)
        if ([string]::IsNullOrWhiteSpace($Trimmed) -or $Trimmed.StartsWith('#')) {
            continue
        }
        if ($Trimmed -match '^([0-9a-fA-F]{64})\s+\*?(.+)$') {
            $CandidateHash = $Matches[1].ToLowerInvariant()
            $CandidateFile = [System.IO.Path]::GetFileName($Matches[2].Trim())
            if ($MatchNames -contains $CandidateFile) {
                $ExpectedHash = $CandidateHash
                break
            }
        }
    }

    if (-not $ExpectedHash) {
        throw "No matching SHA-256 entry for '$AssetName' found in $ChecksumsName. Refusing to execute."
    }

    $ComputedHash = (Get-FileHash -LiteralPath $ExePath -Algorithm SHA256).Hash.ToLowerInvariant()
    Write-Host "[Verify] Expected SHA-256: $ExpectedHash"
    Write-Host "[Verify] Computed SHA-256: $ComputedHash"

    if ($ComputedHash -ne $ExpectedHash) {
        throw "SHA-256 mismatch! Refusing to execute unverified binary."
    }
    Write-Host "[Verify] SHA-256 checksum verified."

    # Execute verified binary directly in the current console.
    if ($ArgList.Count -gt 0) {
        & $ExePath @ArgList
    } else {
        & $ExePath
    }
    $ExitCode = if ($null -ne $LASTEXITCODE) { [int]$LASTEXITCODE } else { 0 }
} catch {
    $ErrorMessage = $_.Exception.Message
    [Console]::Error.WriteLine("[Error] $ErrorMessage")
    $ExitCode = 1
} finally {
    if (Test-Path -LiteralPath $TempDir) {
        for ($Attempt = 1; $Attempt -le 5; $Attempt++) {
            try {
                Remove-Item -LiteralPath $TempDir -Recurse -Force -ErrorAction Stop
                break
            } catch {
                Start-Sleep -Milliseconds 200
            }
        }
    }
    if (-not (Test-Path -LiteralPath $TempDir)) {
        Write-Host '[Cleanup] Temporary files removed. Zero footprint left on disk.'
    } else {
        [Console]::Error.WriteLine("[Cleanup] Warning: Could not remove temporary directory (locked by OS/AV): $TempDir")
    }
}

if ($PSCommandPath) {
    exit $ExitCode
} elseif ($ExitCode -ne 0) {
    throw "which-model-ai exited with code $ExitCode"
}
