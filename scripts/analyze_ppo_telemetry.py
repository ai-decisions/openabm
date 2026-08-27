#!/usr/bin/env python3
"""QA gate analyser for PPO run telemetry — gates Q1..Q3.

Reads telemetry.json + policy.pt from a PPO training run, then answers:

    Q1  ≥6/8 archetypes end with action_entropy > 0.5
    Q2  Per-archetype loss converges without NaN/Inf; final |loss| <
        |peak|/2 (modulo a small tolerance for already-near-zero losses)
    Q3  Pairwise KL(π_i ‖ π_j) on eval states: ≥5/28 pairs > 0.3
        (policies remain diverse, not all-same)

Q4/Q5/Q6 live in `a10_coverage_analysis.py` because they need the real
2025 heldout cohort + detector, not just the training telemetry.

Usage:
    python scripts/analyze_ppo_telemetry.py \\
        --run-id ppo-training-gce-20260424-135508 \\
        --telemetry-path LOCAL_PATH \\
        --policy-path    LOCAL_PATH \\
        [--output ppo-v2-telemetry-<run-id>.json]

Exit code: 0 = all three gates PASS; 1 = one or more FAIL.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from openabm.agents import build, list_archetypes
from openabm.agents.bc import action_kl, generate_training_states

Q1_H_FLOOR = 0.5
Q1_PASS_COUNT = 6  # at least 6 of 8
Q2_TOLERANCE = 1e-2  # |loss_end| close to zero already counts as converged
Q3_KL_PAIR_FLOOR = 0.3
Q3_PASS_PAIRS = 5  # of 28 unordered pairs among 8 archetypes


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def _run_dir(run_id: str) -> Path:
    """Per-user directory for run artefacts.

    A fixed /tmp/ppo_qa_<run_id> on a shared host lets any local user pre-create
    the directory and supply the telemetry this script reports as evidence.
    """
    base = Path(os.environ.get("XDG_CACHE_HOME") or "")
    if not base.is_absolute():
        base = Path.home() / ".cache"
    return base / "openabm" / f"ppo_qa_{run_id}"


def _fetch_gcs(run_id: str, file_name: str, dest: Path) -> Path:
    raise SystemExit(
        f"artefact {file_name!r} for run {run_id!r} not found locally — this "
        "repository ships no default artefact store; pass the local file "
        "path explicitly (--telemetry-path / --policy-path)."
    )


def load_telemetry(run_id: str, path: Path | None) -> list[dict]:
    if path is None:
        path = _run_dir(run_id) / "telemetry.json"
        if not path.exists():
            _fetch_gcs(run_id, "telemetry.json", path)
    return json.loads(path.read_text())


def load_policies(run_id: str, path: Path | None, device: str = "cpu") -> dict:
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
# Q1 — entropy floor
# ---------------------------------------------------------------------------


def q1_action_entropy_floor(telemetry: list[dict]) -> dict:
    """Per-archetype entropy at final rollout. PASS if ≥6/8 hold > 0.5."""
    if not telemetry:
        return {
            "pass": False,
            "reason": "telemetry empty",
            "per_archetype": {},
        }
    last = telemetry[-1]
    per_arch: dict[str, float] = {}
    for name in list_archetypes():
        key = f"{name}.entropy"
        if key in last:
            per_arch[name] = float(last[key])
    n_pass = sum(1 for v in per_arch.values() if v > Q1_H_FLOOR)
    return {
        "pass": n_pass >= Q1_PASS_COUNT,
        "n_pass": n_pass,
        "n_required": Q1_PASS_COUNT,
        "floor": Q1_H_FLOOR,
        "per_archetype": per_arch,
    }


# ---------------------------------------------------------------------------
# Q2 — loss converges, no NaN
# ---------------------------------------------------------------------------


def q2_loss_converges(telemetry: list[dict]) -> dict:
    """Per-archetype: peak |loss| across training > 0, final |loss| < peak/2
    (or already near-zero). No NaN/Inf anywhere in metrics."""
    per_arch_out: dict[str, dict] = {}
    all_finite = True

    for name in list_archetypes():
        losses = [
            t[f"{name}.loss"]
            for t in telemetry
            if f"{name}.loss" in t and np.isfinite(t[f"{name}.loss"])
        ]
        if not losses:
            per_arch_out[name] = {
                "pass": False,
                "reason": "no loss samples",
            }
            continue

        abs_losses = np.abs(losses)
        peak = float(abs_losses.max())
        final = float(abs_losses[-1])
        converged = final < max(peak / 2.0, Q2_TOLERANCE)

        # Scan all keys for NaN/Inf.
        finite_here = all(
            np.isfinite(t[k])
            for t in telemetry
            for k in t
            if k.startswith(f"{name}.") and isinstance(t[k], int | float)
        )
        all_finite = all_finite and finite_here

        per_arch_out[name] = {
            "pass": converged and finite_here,
            "peak_abs_loss": peak,
            "final_abs_loss": final,
            "converged": converged,
            "finite": finite_here,
        }

    overall_pass = all(a["pass"] for a in per_arch_out.values())
    return {
        "pass": overall_pass,
        "all_finite": all_finite,
        "per_archetype": per_arch_out,
    }


# ---------------------------------------------------------------------------
# Q3 — policies remain diverse
# ---------------------------------------------------------------------------


def q3_pairwise_kl_diversity(
    policies: dict,
    n_eval_states: int = 128,
    seed: int = 9999,
) -> dict:
    """Pairwise KL(π_i ‖ π_j) on a held-out state set. PASS if ≥5/28
    pairs exceed 0.3."""
    names = [n for n in list_archetypes() if n in policies]
    if len(names) < 2:
        return {"pass": False, "reason": "<2 policies", "pairs": {}}

    # Align emb dim across all policies (they should already match).
    emb_dim = next(iter(policies.values())).config.neighbour_embedding_dim
    states = generate_training_states(n_eval_states, seed=seed, emb_dim=emb_dim)

    pairs: dict[str, float] = {}
    diverse_count = 0
    for i, name_i in enumerate(names):
        for name_j in names[i + 1:]:
            kl_ij = action_kl(policies[name_i], policies[name_j], states)
            # action_kl computes KL(teacher ‖ student), which is
            # directional. For diversity we want both directions to be
            # non-trivially large; the max is a reasonable summary —
            # two policies can only look close when BOTH KLs are small.
            kl_ji = action_kl(policies[name_j], policies[name_i], states)
            pair_score = max(kl_ij, kl_ji)
            pair_key = f"{name_i}↔{name_j}"
            pairs[pair_key] = pair_score
            if pair_score > Q3_KL_PAIR_FLOOR:
                diverse_count += 1

    return {
        "pass": diverse_count >= Q3_PASS_PAIRS,
        "diverse_pairs": diverse_count,
        "total_pairs": len(pairs),
        "floor": Q3_KL_PAIR_FLOOR,
        "required": Q3_PASS_PAIRS,
        "pairs": pairs,
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def format_report(run_id: str, q1: dict, q2: dict, q3: dict) -> str:
    lines = [
        f"# PPO run telemetry QA — {run_id}",
        "",
        "## Q1 — action entropy floor",
        f"  n_pass={q1.get('n_pass', 0)}/{q1.get('n_required', '?')} (floor > {q1.get('floor', '?')})",
        f"  VERDICT: {'PASS' if q1['pass'] else 'FAIL'}",
        "  Per-archetype:",
    ]
    for name, val in q1.get("per_archetype", {}).items():
        mark = "✓" if val > Q1_H_FLOOR else "✗"
        lines.append(f"    {mark} {name:30s}  H_end = {val:.4f}")

    lines += [
        "",
        "## Q2 — loss converges, no NaN",
        f"  all_finite: {q2.get('all_finite', False)}",
        f"  VERDICT: {'PASS' if q2['pass'] else 'FAIL'}",
        "  Per-archetype:",
    ]
    for name, info in q2.get("per_archetype", {}).items():
        mark = "✓" if info.get("pass") else "✗"
        lines.append(
            f"    {mark} {name:30s}  peak |L|={info.get('peak_abs_loss', float('nan')):.4f}  "
            f"final |L|={info.get('final_abs_loss', float('nan')):.4f}"
        )

    lines += [
        "",
        "## Q3 — pairwise policy diversity",
        f"  diverse_pairs={q3.get('diverse_pairs', 0)}/{q3.get('total_pairs', 0)} "
        f"(floor {q3.get('floor', '?')}, required {q3.get('required', '?')})",
        f"  VERDICT: {'PASS' if q3['pass'] else 'FAIL'}",
    ]
    # Show top-5 and bottom-5 pairs for sanity.
    pairs = q3.get("pairs", {})
    if pairs:
        sorted_pairs = sorted(pairs.items(), key=lambda x: -x[1])
        lines.append("  Top 5 (most diverse):")
        for k, v in sorted_pairs[:5]:
            lines.append(f"    {k:60s}  KL={v:.4f}")
        lines.append("  Bottom 3 (closest pairs):")
        for k, v in sorted_pairs[-3:]:
            lines.append(f"    {k:60s}  KL={v:.4f}")

    overall = q1["pass"] and q2["pass"] and q3["pass"]
    lines += [
        "",
        "----",
        f"OVERALL: {'PASS' if overall else 'FAIL'} — Q1/Q2/Q3 quality gate",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="e.g. ppo-training-gce-YYYYMMDD-HHMMSS")
    parser.add_argument("--telemetry-path", type=Path, default=None)
    parser.add_argument("--policy-path", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None, help="JSON summary output")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    print(f"=== PPO telemetry QA: {args.run_id} ===\n")

    print("[1/3] load telemetry...")
    telemetry = load_telemetry(args.run_id, args.telemetry_path)
    print(f"      rollouts={len(telemetry)}")

    print("[2/3] load policies...")
    policies = load_policies(args.run_id, args.policy_path, device=args.device)
    print(f"      loaded {len(policies)} archetypes")

    print("\n[3/3] run Q1/Q2/Q3 gates...")
    q1 = q1_action_entropy_floor(telemetry)
    q2 = q2_loss_converges(telemetry)
    q3 = q3_pairwise_kl_diversity(policies)

    report = format_report(args.run_id, q1, q2, q3)
    print("\n" + report)

    output = args.output or Path(f"ppo-v2-telemetry-{args.run_id}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"run_id": args.run_id, "q1": q1, "q2": q2, "q3": q3}, indent=2, default=float)
    )
    print(f"\nJSON summary → {output}")

    overall_pass = q1["pass"] and q2["pass"] and q3["pass"]
    return 0 if overall_pass else 1


if __name__ == "__main__":
    sys.exit(main())
