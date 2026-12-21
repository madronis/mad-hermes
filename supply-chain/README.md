# Supply-chain auditing

`cargo vet --locked` checks that every third-party crate is covered by a local
review, a trusted imported review, or an explicit exemption.

## Imported audits and exemptions

`supply-chain/config.toml` imports verified audit sets published by:

- `mozilla`
- `google`
- `isrg`
- `bytecode-alliance`
- `embark-studios`
- `zcash`

The exact imported audit metadata is pinned in `supply-chain/imports.lock`.
The current locked set fully audits **69 crates**. Another **281 crates** are
explicitly exempted, down from the previous **350**.

An exemption records unreviewed trust; it is not an audit. Removing exemptions
requires genuine review coverage, either locally or through a verified import.

## Local audit policy

- Never add fabricated or unreviewed entries to `supply-chain/audits.toml`.
- Every audit must state the criteria actually reviewed, normally
  `safe-to-deploy`, and concise evidence supporting that conclusion.
- Evidence should identify the inspected version or diff and the relevant
  behavior at unsafe-code, parser, network, cryptographic, or data boundaries.
- Remove the matching crate-version exemption when adding a local audit; the
  same crate version must never be both audited and exempted.

Prefer a suitable verified upstream audit over duplicating another review.
Record imports through the normal vet import flow so the lockfile remains the
source of truth for imported coverage.

The exemption count may only decrease under `scripts/check-vet-ratchet.sh`.
The default read-only check enforces both the count ceiling and exact membership
in `supply-chain/vet-exemption-baseline.txt`: every `(crate, version, criteria)`
tuple in `config.toml` must occur in the baseline. Adding or swapping an
exemption therefore fails even when the total count is unchanged. The baseline
contains one tab-separated tuple per line in canonical sorted order.

When reviews remove exemptions, rewrite the baseline explicitly with
`./scripts/check-vet-ratchet.sh --write-baseline`, then lower the script's pinned
default ceiling in the same change. Review both changes together; never use the
update mode to accommodate unreviewed dependencies. The `--max-exemptions N`
option performs a one-off check without changing the default ceiling.

## Priority reviews

These security-boundary crates remain exempted and should be prioritized:

- `ring`, `rustls`, `rustls-pki-types`, and `rustls-webpki`
- `rusqlite`
- `zeroize` and `secrecy`

Replace their exemptions only after a real review or verified import provides
coverage for the versions in use.

## Verification

Run both checks from the repository root:

```bash
cargo vet --locked
./scripts/check-vet-ratchet.sh
```

The ratchet also has fast offline checks, available with
`./scripts/check-vet-ratchet.sh --self-test`.
