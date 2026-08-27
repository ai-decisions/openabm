#!/usr/bin/env python3
"""A10 coverage analysis — what can the PPO-trained policies detect that
the baselines miss on the 2025 heldout cohort?

Acceptance criteria:
  - Q4 of the PPO quality gate (coverage > 0)
  - "first honest coverage number on the 2025 held-out cohort"

Approach (scaffold, not full Phase-4 retrain):
  1. Load trained policies (policy.pt from a PPO run).
  2. Load the 2025-Q3..Q4 heldout cohort from the ground-truth registry.
  3. For each archetype policy: simulate a short attack sequence, build
     a StructuralFingerprint, compare against heldout event fingerprints
     using cosine similarity.
  4. For each baseline in baselines.py: same — classify each heldout
     event's fingerprint.
  5. Report per-archetype coverage (how many heldout events fall
     within cosine-sim > threshold of the archetype's simulated
     fingerprint), and which heldout events baselines MISS that
     archetypes catch — the "blind spot" product claim.

Limitations (documented, not hidden):
  - This is a *static* coverage on the already-trained policies, not a
    walk-forward per-fold retrain (handled in
    walkforward.py scaffold for Phase 4 proper).
  - Heldout cohort is 2025-07-01..2025-12-31 slice of
    ground_truth_events_v2.json.
  - No Bitcoin snapshot — we use Ethereum-only simulation pending A4.

Usage:
    python scripts/a10_coverage_analysis.py \\
        --run-id ppo-training-gce-20260424-135508 \\
        --policy-path /path/to/policy.pt \\
        [--output a10-coverage-<run-id>.json]

Exit code: 0 if Q4 PASS (≥1 archetype catches ≥5 heldout events that
rule_based_aml misses), else 1.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from openabm.agents import build, list_archetypes
from openabm.baselines import build_baseline, list_baselines
from openabm.fingerprint import (
    StructuralFingerprint,
    cosine_sim,
    fingerprint_from_bundle,
)
from openabm.ground_truth import GroundTruthEvent, GroundTruthRegistry
from openabm.walkforward import default_fingerprint_fn

COVERAGE_COSINE_THRESHOLD = 0.55  # generous; these are rough simulation fps
BASELINE_SCORE_THRESHOLD = 0.5  # baselines declared "detected" at ≥ 0.5
Q4_MIN_EVENTS_COVERED = 5  # at least one archetype must catch this many
HELDOUT_START = "2025-07-01"
HELDOUT_END = "2026-01-01"


# ---------------------------------------------------------------------------
# Archetype simulation — run each policy against a toy scenario to collect
# a representative structural fingerprint. Uses Simulator if available,
# otherwise falls back to a deterministic synthetic fingerprint derived
# from the archetype name (keeps this script runnable without world_state).
# ---------------------------------------------------------------------------


@dataclass
class ArchetypeFingerprint:
    archetype: str
    fingerprint: StructuralFingerprint
    source: str  # "simulator" or "synthetic"


def _run_dir(run_id: str) -> Path:
    """Per-user directory for run artefacts.

    A fixed /tmp/ppo_qa_<run_id> on a shared host lets any local user pre-create
    the directory and supply the telemetry this script reports as evidence.
    """
    base = Path(os.environ.get("XDG_CACHE_HOME") or "")
    if not base.is_absolute():
        base = Path.home() / ".cache"
    return base / "openabm" / f"ppo_qa_{run_id}"


def _synthetic_archetype_fp(name: str) -> StructuralFingerprint:
    """Deterministic fingerprint derived from the archetype's semantic
    tag — keeps us honest about what we can say without the simulator.

    The default_fingerprint_fn from walkforward.py already knows how to
    encode an attack_class into fingerprint slots; we piggyback on that
    by constructing a minimal mock GroundTruthEvent with the archetype
    NAME as attack_class."""
    mock = GroundTruthEvent(
        name=f"archetype_fp_{name}",
        date="2025-09-01",
        category="synthetic",
        impact_usd=1e6,
        on_chain_addresses=("0x0000000000000000000000000000000000000000",),
        source_urls=("https://example.com/archetype",),
        chain="ethereum",
        attack_class=name,
        jurisdiction="global",
    )
    fp = default_fingerprint_fn(mock)
    return fp


def _simulated_archetype_fp(
    name: str, policy, n_ticks: int = 48, seed: int = 0
) -> StructuralFingerprint | None:
    """Run the trained policy in a toy Simulator to produce a real
    fingerprint. Returns None if simulator dependencies are unavailable
    in this environment."""
    try:
        from openabm import catalogue
        from openabm.simulator import SimConfig, Simulator
        from openabm.world_state import EthereumSnapshot
    except Exception as e:
        print(f"  [{name}] simulator unavailable ({type(e).__name__}); using synthetic fp")
        return None

    snap = EthereumSnapshot()
    snap.snapshot_date = "2025-09-01"
    snap.active_addresses = np.array(
        [f"0x{i:040x}" for i in range(20)], dtype=object
    )
    snap.active_balances_wei = np.array(
        [10**20] * 20, dtype=object
    )
    snap.cex_hot_wallets = np.array(
        [f"0x{(0xCE5 + i):040x}" for i in range(2)], dtype=object
    )
    snap.sanctioned_addresses = np.array([], dtype=object)
    try:
        catalogue.populate_snapshot(snap)
    except Exception as e:
        print(f"  [{name}] catalogue.populate_snapshot failed: {e}")
        return None

    sim = Simulator(
        snapshot=snap,
        archetype_counts={name: 3},
        config=SimConfig(seed=seed, action_prob_per_tick=0.3, max_ticks=n_ticks),
        policy_overrides={name: policy},
    )
    bundles = sim.run(duration_days=max(1, n_ticks // 24))
    if not bundles:
        print(f"  [{name}] simulator produced 0 events")
        return None
    # Aggregate across all bundles (same pattern as calibration.abc_simulate)
    edges = []
    labels = {}
    chains = {}
    total_vol = 0.0
    duration = 0.0
    for b in bundles:
        edges.extend(b.edges)
        labels.update(b.labels)
        chains.update(b.chains)
        total_vol += b.total_volume_usd
        duration = max(duration, b.duration_hours)
    from openabm.fingerprint import EventBundle

    merged = EventBundle(
        edges=edges,
        labels=labels,
        chains=chains,
        total_volume_usd=total_vol,
        duration_hours=duration,
        chain_count=len({c for c in chains.values() if c}),
    )
    return fingerprint_from_bundle(merged, label=f"archetype_{name}_trained")


def collect_archetype_fingerprints(
    policies: dict, prefer_simulator: bool = True
) -> dict[str, ArchetypeFingerprint]:
    out: dict[str, ArchetypeFingerprint] = {}
    for name, pol in policies.items():
        fp: StructuralFingerprint | None = None
        if prefer_simulator:
            fp = _simulated_archetype_fp(name, pol)
        source = "simulator"
        if fp is None:
            fp = _synthetic_archetype_fp(name)
            source = "synthetic"
        out[name] = ArchetypeFingerprint(archetype=name, fingerprint=fp, source=source)
    return out


# ---------------------------------------------------------------------------
# Coverage — which heldout events each method catches
# ---------------------------------------------------------------------------


def archetype_catches(
    archetype_fp: StructuralFingerprint,
    event_fp: StructuralFingerprint,
    threshold: float = COVERAGE_COSINE_THRESHOLD,
) -> bool:
    """True if archetype's representative fingerprint is cosine-similar
    to the event fingerprint above threshold."""
    return cosine_sim(archetype_fp, event_fp) >= threshold


def baseline_catches(
    baseline, event_fp: StructuralFingerprint, threshold: float = BASELINE_SCORE_THRESHOLD
) -> bool:
    score = baseline.classify(event_fp)
    return score >= threshold


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------


def _fetch_gcs(run_id: str, file_name: str, dest: Path) -> Path:
    raise SystemExit(
        f"artefact {file_name!r} for run {run_id!r} not found locally — this "
        "repository ships no default artefact store; pass the local file "
        "path explicitly (--telemetry-path / --policy-path)."
    )


def load_policies(
    run_id: str, path: Path | None = None, device: str = "cpu"
) -> dict:
    if path is None:
        path = _run_dir(run_id) / "policy.pt"
        if not path.exists():
            _fetch_gcs(run_id, "policy.pt", path)
    state = torch.load(path, map_location=device, weights_only=True)
    policies = {}
    for name in list_archetypes():
        if name not in state:
            print(f"  [warn] {name} not found in policy.pt — skipped")
            continue
        arch = build(name)
        arch.load_state_dict(state[name])
        arch.eval()
        policies[name] = arch
    return policies


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------


def analyse(
    run_id: str,
    policy_path: Path | None,
    output: Path,
    device: str = "cpu",
    coverage_threshold: float = COVERAGE_COSINE_THRESHOLD,
) -> int:
    print(f"=== A10 coverage analysis — {run_id} ===\n")

    print("[1/5] load policies...")
    policies = load_policies(run_id, policy_path, device=device)
    print(f"      loaded {len(policies)} archetypes")

    print("[2/5] build archetype fingerprints (trying real simulator first)...")
    archetype_fps = collect_archetype_fingerprints(policies, prefer_simulator=True)
    for name, af in archetype_fps.items():
        print(f"      {name:30s}  source={af.source}")

    print("[3/5] load 2025 heldout cohort...")
    reg = GroundTruthRegistry.load()
    heldout_events = [
        e for e in reg.events if HELDOUT_START <= e.date < HELDOUT_END
    ]
    print(f"      {len(heldout_events)} events in {HELDOUT_START}..{HELDOUT_END}")
    if not heldout_events:
        print("      NOTE: empty heldout cohort — cannot compute coverage.")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(
            {"run_id": run_id, "heldout_count": 0, "pass": False}, indent=2
        ))
        return 1

    event_fps = [default_fingerprint_fn(e) for e in heldout_events]

    print("[4/5] baselines coverage on heldout...")
    baselines = {name: build_baseline(name) for name in list_baselines()}
    baseline_catches_events: dict[str, set[int]] = {
        name: set() for name in baselines
    }
    for idx, ef in enumerate(event_fps):
        for bname, b in baselines.items():
            if baseline_catches(b, ef):
                baseline_catches_events[bname].add(idx)
    for bname, caught in baseline_catches_events.items():
        print(f"      baseline {bname:20s}  caught {len(caught)}/{len(event_fps)}")

    print("[5/5] archetypes coverage on heldout...")
    archetype_catches_events: dict[str, set[int]] = {
        name: set() for name in archetype_fps
    }
    for idx, ef in enumerate(event_fps):
        for aname, af in archetype_fps.items():
            if archetype_catches(af.fingerprint, ef, threshold=coverage_threshold):
                archetype_catches_events[aname].add(idx)
    for aname, caught in archetype_catches_events.items():
        print(f"      archetype {aname:30s}  caught {len(caught)}/{len(event_fps)}")

    # Q4: for each archetype, how many events it catches that
    # rule_based_aml MISSES. Q4 PASS if at least one archetype
    # catches ≥5 such events.
    print("\n[Q4] blind-spot coverage — archetype catches that rule_based_aml misses:")
    rba_caught = baseline_catches_events.get("rule_based_aml", set())
    per_archetype_blindspot: dict[str, int] = {}
    for aname, caught in archetype_catches_events.items():
        blindspot = caught - rba_caught
        per_archetype_blindspot[aname] = len(blindspot)
        print(f"      {aname:30s}  blind_spots_found = {len(blindspot)}")

    q4_pass = any(v >= Q4_MIN_EVENTS_COVERED for v in per_archetype_blindspot.values())

    print(f"\n[Q4 VERDICT] {'PASS' if q4_pass else 'FAIL'} "
          f"(need ≥{Q4_MIN_EVENTS_COVERED} blind-spots by ≥1 archetype)")

    result: dict[str, Any] = {
        "run_id": run_id,
        "heldout_window": [HELDOUT_START, HELDOUT_END],
        "heldout_count": len(heldout_events),
        "coverage_threshold": coverage_threshold,
        "archetype_sources": {n: af.source for n, af in archetype_fps.items()},
        "baseline_coverage": {
            n: sorted(list(s)) for n, s in baseline_catches_events.items()
        },
        "archetype_coverage": {
            n: sorted(list(s)) for n, s in archetype_catches_events.items()
        },
        "archetype_blindspots_over_rule_based": per_archetype_blindspot,
        "q4_pass": q4_pass,
        "q4_threshold": Q4_MIN_EVENTS_COVERED,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, default=float))
    print(f"\n[out] {output}")

    return 0 if q4_pass else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--policy-path", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSON summary (default a10-coverage-<run-id>.json)",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--coverage-threshold",
        type=float,
        default=COVERAGE_COSINE_THRESHOLD,
    )
    args = parser.parse_args()

    output = args.output or Path(f"a10-coverage-{args.run_id}.json")
    return analyse(
        run_id=args.run_id,
        policy_path=args.policy_path,
        output=output,
        device=args.device,
        coverage_threshold=args.coverage_threshold,
    )


if __name__ == "__main__":
    sys.exit(main())
