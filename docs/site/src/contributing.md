# Contributing

Thank you for contributing. This chapter covers what a good change looks
like and how to verify one before review. `CONTRIBUTING.md` at the repository
root is the canonical text; the two are kept consistent.

## Before you open a pull request

Run the verification set from [Quickstart](quickstart.md), at minimum:

```bash
make check                               # format + clippy + workspace tests
cargo test --test parity_provenance --locked   # required when tests/parity/ changed
```

and, when dependencies changed, the supply-chain gates (`cargo audit`,
`cargo deny check`, `cargo vet --locked`). If your change affects binary size,
cold startup, or peak memory, include `benchmarks/bench_hermes.sh` output and
follow the reporting rules in `docs/BENCHMARKS.md`.

`./scripts/ci-local.sh` reproduces the CI gate in one command, and
`.github/pull_request_template.md` carries the verification checklist a pull
request description is expected to show.

## Commit conventions

- **Conventional Commits:** `type(scope): subject` - for example
  `fix(gateway): scope shared-chat approvals to exact chat`. Types: `feat`,
  `fix`, `docs`, `chore`, `refactor`, `test`, `perf`, `ci`, `security`.
  Imperative subject, 72 characters or fewer, no trailing period.
- **DCO sign-off.** Every commit must carry a Developer Certificate of Origin
  (DCO, version 1.1) sign-off. Create commits with `git commit -s`, which
  appends the standard `Signed-off-by:` trailer, and make sure the sign-off
  identity matches the commit author.
- One logical change per pull request, with the motivating behavior in the
  description and the evidence that the verification set passes.
- Never commit secrets, credentials, or generated lockfiles for anything
  other than the two tracked lockfiles: `Cargo.lock` and
  `web/package-lock.json` are both committed, kept current with every
  dependency change that touches them, and required by CI (Rust builds run
  `--locked` and the dashboard installs with `npm ci`).
- Security-sensitive changes must state which `SECURITY.md` boundary they
  touch - see [Security invariants](security.md).

## Reporting issues

Open a GitHub issue including:

- the output of `hermes --version`,
- the platform and how the binary was obtained (release archive, self-built,
  container),
- the smallest reproduction that shows the problem, and
- relevant logs with secrets removed.

Structured issue templates for bug reports and feature requests live in
`.github/ISSUE_TEMPLATE/` (blank issues are disabled, and the template
configuration routes security reports away from public issues); open a GitHub
issue with the template that fits and include the same information as the
list above.

## Reporting a vulnerability

Vulnerabilities are **not** reported through public issues. Follow the
coordinated disclosure process in `SECURITY.md` (§1 "Reporting a
Vulnerability"). The private reporting contact is owner-gated and tracked as
`TODO(owner):security-contact` in `docs/OWNER_ACTIONS.md`, alongside the
enablement of GitHub private vulnerability reporting
(`TODO(owner):private-vuln-reporting`). Do not open a public issue or pull
request for anything security-sensitive.

## Upstream relationship

This repository is an unofficial Rust port that tracks an upstream
implementation. Any change that synchronizes with upstream must keep
`UPSTREAM.md`, `SYNC_STATE`, and `UPSTREAM_CHANGELOG.md` consistent - see
[Upstream parity tracking](parity.md) for how that record is structured and
machine-checked.

## Conduct

The project's Code of Conduct (`CODE_OF_CONDUCT.md`) and governance model
(`GOVERNANCE.md`) are checked in at the repository root. Conduct violations
are reported to the enforcement contact tracked as
`TODO(owner):coc-contact` in `docs/OWNER_ACTIONS.md`; keep discussions
technical, respectful, and free of personal remarks.
