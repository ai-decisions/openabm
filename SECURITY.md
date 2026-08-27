# Security Policy

## Reporting a vulnerability

Please report vulnerabilities **privately** to **mail@aidecisions.ai**.
Do not open a public issue for security problems. We will acknowledge
your report and coordinate disclosure with you; a fix or a mitigation
plan is published before details are.

This policy covers the code in this repository. Issues in the hosted
AI DECISIONS platform (aidecisions.ai) go to the same address.

## What this code does — and does not do

- The world-state tools query a warehouse **you configure** (Athena/S3
  via `OPENABM_ATHENA_*` / `OPENABM_CACHE_BUCKET`). The only outbound
  network calls this code makes on its own are fetches of the **public**
  OFAC exports over HTTPS — the SDN list plus its remark-overflow
  companion file (SDN_COMMENTS), same host; the second exists because the
  SDN export truncates long remarks mid-address. No telemetry, no
  callbacks.
- No credentials ship with the repo. AWS access uses your default boto3
  credential chain; the optional label file path is read from an
  environment variable, never from files in this repo.
- The repository ships **no warehouse data, no label store, and no model
  weights** (see `README.md` → Boundary). The detector coupling is
  injected by the user (`detector.GnnScorer(model_factory=…)`).

## Supply chain

- CI (GitHub Actions, standard runners) gates every change: module
  compile, lint (`ruff`), a **sanitize gate** (`tools/sanitize_gate.py` —
  a generic scan that blocks secrets, storage URIs, machine-local paths,
  restricted-source data, and model weights), unit tests, and a
  determinism job that recomputes the reproducibility shas.
- Actions are pinned to major versions; runtime dependencies are minimal
  (`numpy`, `torch`, `structlog`, `networkx`; extras: `boto3`, `pyarrow`).
- Contributions require a DCO sign-off (`git commit -s`).
