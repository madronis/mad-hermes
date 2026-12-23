# Release engineering

Releases are produced **only by CI** - nothing is built, signed, or published
from a maintainer's machine. Everything a user downloads is attributable to
one tag, one commit, and one workflow, and every artifact is verified again by
a separate job before the GitHub Release is created. The pipeline lives in
`.github/workflows/release.yml`.

## Pipeline guarantees

| Guarantee | How it is enforced |
|---|---|
| Tag/version binding | The run must be on `refs/tags/vX.Y.Z`; the tag must resolve to the triggering commit, and the tag must match the workspace version in `Cargo.toml`. Any mismatch fails the build. |
| Reproducible inputs | Builds use the toolchain pinned by `rust-toolchain.toml` and `cargo build --release --locked`. |
| Deterministic SBOM | A CycloneDX SBOM per target (`cargo run --manifest-path xtask/Cargo.toml --locked -- sbom`), with no timestamps and a stable serial, generated from `cargo metadata --locked`. |
| SBOM policy gate | `benchmarks/verify_sbom_guarantees.sh` fails the release if the resolved runtime SBOM contains a banned telemetry SDK or any Python/Node.js runtime dependency. |
| Deterministic archives | `cargo run --manifest-path xtask/Cargo.toml --locked -- package` packs fixed timestamps and modes; each target ships `.tar.gz` (or `.zip` on Windows) plus `SHA256SUMS-<target>`. |
| Signing | Every archive, SBOM, and checksum file gets a keyless Sigstore bundle (`cosign sign-blob`) under the workflow's OIDC identity - no long-lived signing key exists anywhere. |
| Provenance | SLSA build-provenance attestations cover the archive, SBOM, and checksums. |
| Verify before publish | A separate `verify` job re-downloads everything, asserts the complete artifact set, re-runs the SBOM gate, re-verifies every signature and attestation, and re-checks every checksum - before the publish job may run. |
| Immutability | The publish job refuses to run if the release already exists; published releases are never re-tagged or overwritten. |

Four release targets are built: `x86_64-unknown-linux-gnu`,
`aarch64-unknown-linux-gnu`, `aarch64-apple-darwin`, and
`x86_64-pc-windows-msvc`. Each contributes three primary artifacts (archive,
SBOM, checksums) plus their signature bundles and attestations - 12 primary
artifacts asserted by the verify job.

## Verifying a release

Follow the full instructions under "Release Artifact Verification" in
`SECURITY.md`. The core checks, mirroring what the verify job itself runs:

```bash
sha256sum -c SHA256SUMS-<target>

cosign verify-blob \
  --bundle "<archive>.bundle" \
  --certificate-identity "https://github.com/<owner>/<repo>/.github/workflows/release.yml@refs/tags/v<version>" \
  --certificate-oidc-issuer "https://token.actions.githubusercontent.com" \
  "<archive>"

gh attestation verify "<archive>" \
  --repo "<owner>/<repo>" \
  --signer-workflow "<owner>/<repo>/.github/workflows/release.yml" \
  --source-ref "refs/tags/v<version>" \
  --source-digest "<full commit sha>"
```

`<owner>/<repo>` is the final repository slug (pending
`TODO(owner):repo-slug` in `docs/OWNER_ACTIONS.md`); until the rename
resolves it, take the exact identity strings from the release notes of the
release you are verifying. The verified installer,
`scripts/install.sh`, performs the checksum and signature checks for you on
supported platforms.

## Current status

> **Status:** `UNVERIFIED` - no standalone release has been published yet.
> Everything above describes the pipeline as it exists in the repository;
> until the first `v0.1.0` tag is approved (`TODO(owner):first-release-tag`
> in `docs/OWNER_ACTIONS.md`), there are no artifacts to verify.

Distribution beyond GitHub Release archives is deliberately owner-gated: the
Homebrew tap and an OCI image namespace exist only as
`TODO(owner):homebrew-tap` and `TODO(owner):ghcr-namespace` entries, and every
crate stays `publish = false`, so nothing is distributed through a package
registry today. The full list of owner approvals is in `docs/OWNER_ACTIONS.md`.

## Verification tooling you can run yourself

The release scripts carry their own offline tests, so you can exercise the
packaging and SBOM gates without a release:

```bash
bash benchmarks/verify_sbom_guarantees.sh --self-test
bash scripts/test_install.sh
```
