<#
.SYNOPSIS
Fail-closed installer for hermes GitHub Releases on Windows.

.DESCRIPTION
Downloads the release archive, the staged CycloneDX SBOM,
SHA256SUMS-<target>, and the Sigstore .bundle signature files into a
private temporary directory and installs the hermes.exe binary only
after BOTH verification layers pass:

  1. the SHA-256 checksums of BOTH the archive and the SBOM match their
     SHA256SUMS-<target> rows;
  2. keyless `cosign verify-blob` succeeds for BOTH SHA256SUMS-<target>
     and the archive, pinned to this repository's release.yml workflow
     identity and OIDC issuer. The signed SHA256SUMS-<target> covers the
     SBOM row as well, so the SBOM bytes are verified against a signed
     digest.

The installer fails closed (non-zero exit) whenever cosign is missing or
either check fails. The only escape hatch is the explicit
-UnsafeSkipSignatureVerify switch, which still enforces the SHA-256
checksums.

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
# Archive members allowed in a release zip: the binary, the release
# documents, and the bundled share/hermes tree; anything else fails closed.
$AllowedMembers = @(
    'hermes.exe',
    'LICENSE',
    'NOTICE',
    'README.md',
    'THIRD_PARTY_LICENSES.txt',
    'UPSTREAM_ATTRIBUTION.md'
)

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
# Other architectures (for example Windows ARM64) have no release archive and
# must build from source.
if ($env:PROCESSOR_ARCHITECTURE -ne 'AMD64') {
    throw "install.ps1: unsupported architecture '${env:PROCESSOR_ARCHITECTURE}'; the only Windows release target is ${Target}. Build from source instead with: cargo install --locked --git https://github.com/${Repo}.git hermes"
}

# --- Stage all release files into a private temporary directory ------------------

$Archive = "hermes-$($Version.TrimStart('v'))-${Target}.zip"
$SumsFile = "SHA256SUMS-${Target}"
$SbomFile = "sbom-${Target}.cdx.json"
$RequiredFiles = @($Archive, $SumsFile, $SbomFile)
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

    # --- Check 1: SHA-256 checksums against the target's SHA256SUMS ----------------

    # The per-target SHA256SUMS file lists exactly the release archive and
    # the staged SBOM; both files are staged above, so both rows are verified.
    foreach ($blob in @($Archive, $SbomFile)) {
        $expectedHash = $null
        foreach ($line in @(Get-Content -LiteralPath $sumsPath)) {
            if ($line -match '^([0-9a-fA-F]{64})\s+\*?(.+)$' -and $Matches[2] -eq $blob) {
                $expectedHash = $Matches[1]
                break
            }
        }
        if (-not $expectedHash) {
            throw "install.ps1: ${SumsFile} does not list '${blob}' with a canonical SHA-256 checksum"
        }
        Note "verifying the SHA-256 checksum of ${blob}"
        $blobPath = Join-Path $WorkDir $blob
        $actualHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $blobPath).Hash
        if ($actualHash -ne $expectedHash) {
            throw "install.ps1: SHA-256 checksum mismatch for '${blob}' (expected ${expectedHash}, got ${actualHash})"
        }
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
        # Windows file names are case-insensitive: two entries that differ
        # only in letter case extract to the same path, so the last writer
        # would silently win. Every member is therefore tracked under its
        # case-folded name and any case-colliding pair (for example
        # 'hermes.exe' and 'HERMES.EXE') fails closed.
        $seenMembers = @{}
        foreach ($entry in $zip.Entries) {
            $member = "$($entry.FullName)" -replace '\\', '/'
            # Every entry's stored Unix mode is inspected before the member
            # allowlist, so no entry type can survive on its name alone: only
            # regular files and trailing-slash directory entries are allowed
            # when mode bits are present, rejecting symlinks (0xA000), FIFOs
            # (0x1000), character/block devices (0x2000/0x6000), and sockets
            # (0xC000). A zero mode carries no file type and is left to the
            # member allowlist below. The Windows reparse-point attribute bit
            # is rejected outright so Expand-Archive can never materialize a
            # link, junction, or mount point from the archive.
            $unixMode = ($entry.ExternalAttributes -shr 16) -band 0xF000
            $isDirectoryEntry = ($unixMode -eq 0x4000) -and $member.EndsWith('/')
            if ($unixMode -ne 0 -and $unixMode -ne 0x8000 -and -not $isDirectoryEntry) {
                $fileType = '{0:X4}' -f $unixMode
                throw "install.ps1: archive '${Archive}' member '$($entry.FullName)' has a non-regular Unix file type 0x${fileType}; refusing symlink, FIFO, device, and socket entries"
            }
            if (($entry.ExternalAttributes -band 0x400) -ne 0) {
                throw "install.ps1: archive '${Archive}' contains a reparse-point member '$($entry.FullName)'"
            }
            $memberKey = $member.ToLowerInvariant()
            if ($seenMembers.ContainsKey($memberKey)) {
                throw "install.ps1: archive '${Archive}' contains duplicate members '$($seenMembers[$memberKey])' and '$($entry.FullName)' that collide case-insensitively; Windows paths are case-insensitive, so refusing the ambiguous archive"
            }
            $seenMembers[$memberKey] = "$($entry.FullName)"
            if ($AllowedMembers -ccontains $member) {
                if ($member -ceq $BinaryName) {
                    $binaryEntries++
                }
                continue
            }
            if ($member -clike 'share/hermes/*') {
                if ($member -match '(^|/)\.\.(/|$)') {
                    throw "install.ps1: archive '${Archive}' contains an unsafe member path '$($entry.FullName)'"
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
    # The post-extraction link check covers every extracted file and
    # directory, not just the binary: the archive checks above already
    # refuse non-regular entry types, and this walk fails closed if any
    # link, junction, or reparse point still reached the disk.
    foreach ($extracted in @(Get-ChildItem -LiteralPath $extractDir -Recurse -Force)) {
        if ((Get-Item -LiteralPath $extracted.FullName -Force).LinkType) {
            throw "install.ps1: refusing to install the symbolic-link entry '$($extracted.FullName)' extracted from '${Archive}'"
        }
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
