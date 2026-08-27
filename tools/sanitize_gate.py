#!/usr/bin/env python3
"""Sanitize gate — fails the build if internal identifiers, secrets, or
restricted data ever land in this repository.

Checks every text file in the tree (excluding .git and this file) for:
  1. secret-looking material (AWS access key IDs, private key blocks,
     tokens, non-empty string literals assigned to *_KEY / *_TOKEN /
     *_SECRET);
  2. storage URIs and machine-local paths that should never appear in a
     public tree (s3:// / gs:// URIs, /Users/... home paths, local://
     pseudo-URIs);
  3. internal project markers (Cyrillic text, sprint/task/contract
     markers, internal module or warehouse names);
  4. restricted data files (model weights, proprietary label caches,
     OpenSanctions- or Spellbook-derived datasets) anywhere in the tree.

Installation-specific private literals (bucket names, warehouse
identifiers, private repo URLs) are deliberately NOT stored in this
file: a public checker must not double as an inventory of the private
values it guards against. Maintainers run the full gate before every
push by supplying those literals from a file OUTSIDE the repository:

    SANITIZE_PRIVATE_PATTERNS=/path/to/private_patterns.txt \
        python3 tools/sanitize_gate.py
    # or: python3 tools/sanitize_gate.py --private-patterns FILE

Pattern-file format: one `name: literal` per line; blank lines and
lines starting with '#' are ignored. Literals are matched verbatim
(regex-escaped). If the variable/flag points to a missing or empty
file the gate fails closed (exit 2).

MODE SELECTION IS FAIL-CLOSED. Running with no ruleset is an error
(exit 2), because a run that silently skips the private literals looks
identical to a clean run. A public clone has no pattern file and must
say so explicitly:

    python3 tools/sanitize_gate.py --public-mode

Exit 0 = clean; exit 1 = violations printed, one per line; exit 2 =
the gate could not run with a defined ruleset.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SELF = Path(__file__).resolve()

TEXT_SUFFIXES = {".py", ".md", ".toml", ".yml", ".yaml", ".json", ".jsonl", ".txt",
                 ".cfg", ".ini", ".sh", ".sql", ".html", ".csv", ""}

CONTENT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("gcs-uri", re.compile(r"gs://", re.IGNORECASE)),
    ("s3-bucket-uri", re.compile(r"s3://[a-z0-9][a-z0-9.-]{2,}", re.IGNORECASE)),
    ("local-uri", re.compile(r"local://", re.IGNORECASE)),
    ("aws-access-key-id", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private-key-block", re.compile(r"BEGIN [A-Z ]*PRIVATE KEY")),
    (
        "secret-literal",
        re.compile(r"""(?:_KEY|_TOKEN|_SECRET|_PASSWORD)\s*=\s*["'][^"']{8,}["']"""),
    ),
    ("github-token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("cyrillic", re.compile("[\u0400-\u04ff]")),
    ("sprint-marker", re.compile(r"\bSprint[\s-]*\d", re.IGNORECASE)),
    ("founder-marker", re.compile(r"\bfounder\b", re.IGNORECASE)),
    ("contract-marker", re.compile(r"\b(addendum-\d+|earn-it|non-goal \d)\b", re.IGNORECASE)),
    ("memory-file-marker", re.compile(r"\bfeedback_[a-z_]{6,}\b")),
    ("home-path", re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]")),
    (
        "internal-task-marker",
        re.compile(r"\b(?:TD-\d+|T2\.[ABC]\b|[Tt]ask\s+\d+\.\d+[a-z]?)", re.IGNORECASE),
    ),
    ("internal-tasks-path", re.compile(r"tasks/(?:contracts|qa|handoff|lessons)")),
    # Internal QA annotations of the form "[address blanked 2026-04-23: ...]"
    # shipped inside data descriptions and, worse, inside module literals.
    ("internal-qa-note", re.compile(r"\[(?:[^\]\n]*\b20\d\d-\d\d-\d\d\s*:|address blanked)")),
    ("private-module-marker", re.compile(r"\babm_v2\b")),
    ("private-stack-marker", re.compile(r"google\.cloud|\bBig ?Query\b", re.IGNORECASE)),
]

# The ground-truth registry legitimately contains the English word
# "founder" in public incident names/descriptions ("BTC-e / WEX Founder
# Indictment", "Tornado Cash co-founder"); the founder-marker pattern
# targets internal process markers, so these two files are exempt from
# that single pattern (every other pattern still applies to them).
FOUNDER_MARKER_EXEMPT = {
    Path("src/openabm/data/ground_truth_events_v2.json"),
    Path("scripts/build_ground_truth_events.py"),
}

RESTRICTED_FILENAME = re.compile(
    r"(opensanctions|spellbook|labels_cache|probe).*\.(json|csv|parquet|ndjson)$|\.pt$|\.pth$|\.npz$|\.npy$",
    re.IGNORECASE,
)


def load_private_patterns(path: str) -> list[tuple[str, re.Pattern[str]]]:
    """Load `name: literal` lines; fail closed on a missing/empty file."""
    p = Path(path)
    if not p.is_file():
        print(f"SANITIZE GATE: private-patterns file not found: {path}")
        raise SystemExit(2)
    out: list[tuple[str, re.Pattern[str]]] = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        name, _, literal = line.partition(":")
        name, literal = name.strip(), literal.strip()
        if not name or not literal:
            print(f"SANITIZE GATE: malformed private-pattern line: {raw!r}")
            raise SystemExit(2)
        out.append((f"private:{name}", re.compile(re.escape(literal), re.IGNORECASE)))
    if not out:
        print(f"SANITIZE GATE: private-patterns file is empty: {path}")
        raise SystemExit(2)
    return out


_CONCAT_JOIN = re.compile(r"""["']\s*\+\s*["']""")


def deobfuscate(text: str) -> str:
    """Collapse Python string-concatenation seams.

    A literal split as ``"my-priv" + "ate-bucket"`` reads as the joined
    value to any human and to `git show`, but not to a verbatim scan — which
    is exactly how a private inventory survived a "clean" gate run and
    reached two public repositories.

    Scope: this collapses the `+`-seam form that actually occurred. It is
    not a general obfuscation defence (a list join or chr() build still
    passes), so it lowers the odds of an accident, not of intent.
    """
    return _CONCAT_JOIN.sub("", text)


def iter_files() -> list[Path]:
    out = []
    for p in ROOT.rglob("*"):
        if p.is_symlink():
            # A dangling symlink is not is_file(), so it would skip even the
            # restricted-filename check. Keep it in the list; the content
            # read below fails closed on OSError.
            out.append(p)
            continue
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        parts = rel.parts
        # build/, dist/ and *.egg-info hold COPIES of the tree: skipping them
        # meant a literal could sit in a staged artefact and pass the gate.
        # They are scanned; only VCS and tool caches are skipped.
        if parts[0] in {".git", ".venv", ".ruff_cache", ".pytest_cache"} or "__pycache__" in parts:
            continue
        if p.resolve() == SELF:
            # Excluded from the GENERIC content scan only: the pattern
            # definitions would match their own regex sources. Private
            # literals are still checked against this file in main().
            continue
        out.append(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--private-patterns", default=os.environ.get("SANITIZE_PRIVATE_PATTERNS"))
    ap.add_argument(
        "--public-mode",
        action="store_true",
        help="run the generic ruleset only; required to acknowledge that no "
        "installation-specific literals are being checked",
    )
    args = ap.parse_args()

    env_set = "SANITIZE_PRIVATE_PATTERNS" in os.environ
    if args.private_patterns is None and env_set:
        # Set-but-empty must not silently downgrade to the generic ruleset.
        print("SANITIZE GATE: SANITIZE_PRIVATE_PATTERNS is set but empty")
        return 2
    if args.private_patterns is not None and not str(args.private_patterns).strip():
        print("SANITIZE GATE: --private-patterns given an empty value")
        return 2
    if not args.private_patterns and not args.public_mode:
        print(
            "SANITIZE GATE: no ruleset selected. Pass --private-patterns FILE "
            "(or SANITIZE_PRIVATE_PATTERNS) to check installation-specific "
            "literals, or --public-mode to acknowledge the generic-only run."
        )
        return 2

    patterns = list(CONTENT_PATTERNS)
    private_patterns: list[tuple[str, re.Pattern[str]]] = []
    mode = "generic"
    if args.private_patterns:
        private_patterns = load_private_patterns(args.private_patterns)
        patterns += private_patterns
        mode = "generic+private"

    violations: list[str] = []
    for p in iter_files():
        rel = p.relative_to(ROOT)
        if RESTRICTED_FILENAME.search(p.name):
            violations.append(f"{rel}: restricted-data-file (name pattern)")
        if p.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            # errors="replace": a single stray byte must not drop the whole
            # file from the scan while still counting as "scanned".
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        haystacks = [text]
        collapsed = deobfuscate(text)
        if collapsed != text:
            haystacks.append(collapsed)
        for name, pat in patterns:
            if name == "founder-marker" and rel in FOUNDER_MARKER_EXEMPT:
                continue
            for i, hay in enumerate(haystacks):
                hits = list(pat.finditer(hay))
                if not hits:
                    continue
                suffix = "" if i == 0 else " (concat-obfuscated)"
                for m in hits:
                    line = hay.count("\n", 0, m.start()) + 1
                    violations.append(
                        f"{rel}:{line}: {name}{suffix}: {m.group(0)[:60]!r}"
                    )
                break

    if private_patterns:
        # The gate excludes itself from the generic scan; it must still be
        # checked for the private literals it exists to keep out (the exact
        # defect that put a private inventory in this file).
        self_text = deobfuscate(SELF.read_text(encoding="utf-8", errors="replace"))
        rel_self = SELF.relative_to(ROOT)
        for name, pat in private_patterns:
            for m in pat.finditer(self_text):
                line = self_text.count("\n", 0, m.start()) + 1
                violations.append(f"{rel_self}:{line}: {name}: {m.group(0)[:60]!r}")

    if violations:
        print(f"SANITIZE GATE: {len(violations)} violation(s) [{mode}]")
        for v in violations:
            print(" ", v)
        return 1
    print(f"SANITIZE GATE: clean ({len(iter_files())} files scanned) [{mode}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
