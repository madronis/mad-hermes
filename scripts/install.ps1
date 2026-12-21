<#
.SYNOPSIS
Fail-closed installer for hermes GitHub Releases on Windows.

.DESCRIPTION
Downloads the release archive, SHA256SUMS-<target>, and the Sigstore
.bundle signature files into a private temporary directory and installs
the hermes.exe binary only after BOTH verification layers pass:

  1. the archive's SHA-256 checksum matches SHA256SUMS-<target>;
  2. keyless `cosign verify-blob` succeeds for BOTH SHA256SUMS-<target>
     and the archive, pinned to this repository's release.yml workflow
     identity and OIDC issuer.

The installer fails closed (non-zero exit) whenever cosign is missing or
either check fails. The only escape hatch is the explicit
-UnsafeSkipSignatureVerify switch, which still enforces the SHA-256
checksum.

The target repository is intentionally not hardcoded: pass -Repo
<owner/repo> or set HERMES_REPO in the environment. TODO(owner):repo-slug
in docs/OWNER_ACTIONS.md records the final repository slug once the owner
approves it; until then this installer refuses to guess.

.EXAMPLE
.\install.ps1 -Repo owner/repo

.EXAMPLE
.\install.ps1 -Repo owner/repo -Version v0.1.0 -Dest "$env:LOCALAPPDATA\Programs\hermes"

.EXAMPLE
.\install.ps1 -Repo owner/repo -OfflineDir .\dist -Version v0.1.0
#>

[CmdletBinding()]
param(
    # Release tag (vX.Y.Z). Default: the latest release, resolved via the
    # GitHub Releases API.
    [string]$Version = '',

    # Installation directory. Default: "$env:LOCALAPPDATA\Programs\hermes".
    [string]$Dest = '',

    # Repository to install from, as <owner/repo> on github.com. May also
    # be provided through the HERMES_REPO environment variable.
    [string]$Repo = '',

    # Read the release files from this directory instead of downloading
    # them; requires -Version.
    [string]$OfflineDir = '',

    # Skip cosign signature verification. The SHA-256 checksum check is
    # still enforced.
    [switch]$UnsafeSkipSignatureVerify
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$ProgressPreference = 'SilentlyContinue'

# --- Constants -----------------------------------------------------------------

$Target = 'x86_64-pc-windows-msvc'
$OidcIssuer = 'https://token.actions.githubusercontent.com'
$VersionPattern = '^v\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?$'
$RepoPattern = '^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9._-]+$'
$BinaryName = 'hermes.exe'
# Archive members allowed in a release zip; anything else fails closed.
$AllowedMembers = @('hermes.exe', 'LICENSE', 'README.md')

# --- Helpers -------------------------------------------------------------------

function Note {
    param([string]$Message)
    Write-Host "install.ps1: $Message"
}

# --- TLS 1.2 or later ------------------------------------------------------------

# Ensure every HTTPS request in this session negotiates TLS 1.2 at minimum;
# higher versions the platform already offers stay enabled.
$tls12 = [System.Net.SecurityProtocolType]::Tls12
if (([System.Net.ServicePointManager]::SecurityProtocol -band $tls12) -eq 0) {
    [System.Net.ServicePointManager]::SecurityProtocol = `
        [System.Net.ServicePointManager]::SecurityProtocol -bor $tls12
}

# --- Resolve the repository -------------------------------------------------------

if (-not $Repo) {
    $Repo = "$env:HERMES_REPO"
}
if (-not $Repo) {
    throw @'
install.ps1: no repository configured. Pass -Repo <owner/repo> or set the
HERMES_REPO environment variable. TODO(owner):repo-slug in
docs/OWNER_ACTIONS.md records the final repository slug; this installer
deliberately refuses to hardcode or guess one.
'@
}
if ($Repo -notmatch $RepoPattern) {
    throw "install.ps1: invalid repository '${Repo}': expected <owner/repo> on github.com"
}
$ReleasesUrl = "https://github.com/${Repo}/releases/download"
$LatestApiUrl = "https://api.github.com/repos/${Repo}/releases/latest"

# --- Resolve the release version --------------------------------------------------

if ($Version) {
    if ($Version -notmatch $VersionPattern) {
        throw "install.ps1: invalid -Version '${Version}': expected a vX.Y.Z release tag"
    }
}
elseif ($OfflineDir) {
    throw 'install.ps1: -OfflineDir requires -Version (the latest release cannot be resolved without network access)'
}
else {
    Note "resolving the latest release from ${LatestApiUrl}"
    try {
        $latest = Invoke-RestMethod -Uri $LatestApiUrl -TimeoutSec 60
        $Version = "$($latest.tag_name)"
    }
    catch {
        throw "install.ps1: failed to query ${LatestApiUrl}: $($_.Exception.Message)"
    }
    if ($Version -notmatch $VersionPattern) {
        throw "install.ps1: could not resolve a valid vX.Y.Z release tag from ${LatestApiUrl}"
    }
    Note "resolved latest release ${Version}"
}

# --- Detect the platform -----------------------------------------------------------

# The release pipeline ships a single Windows target: x86_64-pc-windows-msvc.
if ($env:PROCESSOR_ARCHITECTURE -ne 'AMD64') {
    throw "install.ps1: unsupported architecture '${env:PROCESSOR_ARCHITECTURE}'; the only Windows release target is ${Target}"
}

# --- Stage all release files into a private temporary directory ------------------

$Archive = "hermes-$($Version.TrimStart('v'))-${Target}.zip"
$SumsFile = "SHA256SUMS-${Target}"
$RequiredFiles = @($Archive, $SumsFile)
if (-not $UnsafeSkipSignatureVerify) {
    $RequiredFiles += @("${SumsFile}.bundle", "${Archive}.bundle")
}

$WorkDir = Join-Path ([System.IO.Path]::GetTempPath()) ("hermes-install-" + [System.IO.Path]::GetRandomFileName())
New-Item -ItemType Directory -Path $WorkDir | Out-Null

try {
    if ($OfflineDir) {
        if (-not (Test-Path -LiteralPath $OfflineDir -PathType Container)) {
            throw "install.ps1: -OfflineDir '${OfflineDir}' is not a directory"
        }
        foreach ($file in $RequiredFiles) {
            $source = Join-Path $OfflineDir $file
            if (-not (Test-Path -LiteralPath $source -PathType Leaf)) {
                throw "install.ps1: missing '${file}' in -OfflineDir '${OfflineDir}'"
            }
            Copy-Item -LiteralPath $source -Destination (Join-Path $WorkDir $file)
        }
    }
    else {
        foreach ($file in $RequiredFiles) {
            Note "downloading ${Version}/${file}"
            try {
                Invoke-WebRequest -UseBasicParsing -Uri "${ReleasesUrl}/${Version}/${file}" `
                    -OutFile (Join-Path $WorkDir $file) -TimeoutSec 600
            }
            catch {
                throw "install.ps1: failed to download '${file}' from ${ReleasesUrl}/${Version}/: $($_.Exception.Message)"
            }
        }
    }

    $archivePath = Join-Path $WorkDir $Archive
    $sumsPath = Join-Path $WorkDir $SumsFile

    # --- Check 1: SHA-256 checksum against the target's SHA256SUMS ----------------

    $expectedHash = $null
    foreach ($line in @(Get-Content -LiteralPath $sumsPath)) {
        if ($line -match '^([0-9a-fA-F]{64})\s+\*?(.+)$' -and $Matches[2] -eq $Archive) {
            $expectedHash = $Matches[1]
            break
        }
    }
    if (-not $expectedHash) {
        throw "install.ps1: ${SumsFile} does not list '${Archive}' with a canonical SHA-256 checksum"
    }
    Note "verifying the SHA-256 checksum of ${Archive}"
    $actualHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $archivePath).Hash
    if ($actualHash -ne $expectedHash) {
        throw "install.ps1: SHA-256 checksum mismatch for '${Archive}' (expected ${expectedHash}, got ${actualHash})"
    }

    # --- Check 2: Sigstore keyless signatures on checksums and the archive ----------

    if ($UnsafeSkipSignatureVerify) {
        Note 'signature verification SKIPPED via -UnsafeSkipSignatureVerify (the SHA-256 checksum was still enforced)'
    }
    else {
        if (-not (Get-Command cosign -ErrorAction SilentlyContinue)) {
            throw @'
install.ps1: cosign not found; install it from
https://github.com/sigstore/cosign/releases or pass
-UnsafeSkipSignatureVerify (the SHA-256 checksum is still enforced)
'@
        }
        # Anchored to the exact repository, workflow, and release tag so a
        # signature produced by any other workflow, repository, or ref never
        # verifies.
        $escapedVersion = $Version.Replace('.', '\.')
        $identityRegexp = '^https://github\.com/' + [regex]::Escape($Repo) +
            '/\.github/workflows/release\.yml@refs/tags/' + $escapedVersion + '$'
        foreach ($blob in @($SumsFile, $Archive)) {
            Note "verifying the Sigstore keyless signature of ${blob}"
            $blobPath = Join-Path $WorkDir $blob
            & cosign verify-blob --bundle "${blobPath}.bundle" `
                --certificate-oidc-issuer $OidcIssuer `
                --certificate-identity-regexp $identityRegexp `
                $blobPath
            if ($LASTEXITCODE -ne 0) {
                throw "install.ps1: cosign signature verification failed for '${blob}'"
            }
        }
    }

    # --- Validate the release archive ----------------------------------------------

    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = [System.IO.Compression.ZipFile]::OpenRead($archivePath)
    try {
        $binaryEntries = 0
        foreach ($entry in $zip.Entries) {
            $member = "$($entry.FullName)" -replace '\\', '/'
            if ($AllowedMembers -contains $member) {
                if ($member -eq $BinaryName) {
                    $binaryEntries++
                }
                continue
            }
            throw "install.ps1: archive '${Archive}' contains a member outside the release allowlist: '$($entry.FullName)'"
        }
        if ($binaryEntries -ne 1) {
            throw "install.ps1: archive '${Archive}' must contain exactly one 'hermes.exe' entry"
        }
    }
    finally {
        $zip.Dispose()
    }

    $extractDir = Join-Path $WorkDir 'extract'
    Expand-Archive -LiteralPath $archivePath -DestinationPath $extractDir
    $extractedBinary = Join-Path $extractDir $BinaryName
    if (-not (Test-Path -LiteralPath $extractedBinary -PathType Leaf)) {
        throw "install.ps1: archive '${Archive}' does not contain a regular 'hermes.exe' binary"
    }
    if ((Get-Item -LiteralPath $extractedBinary).LinkType) {
        throw "install.ps1: refusing to install the symbolic-link entry 'hermes.exe'"
    }

    # --- Install the binary ----------------------------------------------------------

    if (-not $Dest) {
        $Dest = Join-Path $env:LOCALAPPDATA 'Programs\hermes'
    }
    if (-not (Test-Path -LiteralPath $Dest -PathType Container)) {
        New-Item -ItemType Directory -Path $Dest -Force | Out-Null
    }
    $targetPath = Join-Path $Dest $BinaryName
    if (Test-Path -LiteralPath $targetPath -PathType Container) {
        throw "install.ps1: refusing to replace directory '${targetPath}'"
    }
    if (Test-Path -LiteralPath $targetPath -PathType Leaf) {
        if ((Get-Item -LiteralPath $targetPath).LinkType) {
            throw "install.ps1: refusing to install through the symbolic link '${targetPath}'"
        }
    }
    $stagingPath = Join-Path $Dest ('.' + [System.IO.Path]::GetRandomFileName() + '.tmp')
    Copy-Item -LiteralPath $extractedBinary -Destination $stagingPath -Force
    Move-Item -LiteralPath $stagingPath -Destination $targetPath -Force
    Note "installed hermes $($Version.TrimStart('v')) (${Target}) to ${targetPath}"
    Note "verify with: ${targetPath} --version"
}
finally {
    Remove-Item -LiteralPath $WorkDir -Recurse -Force -ErrorAction SilentlyContinue
}
