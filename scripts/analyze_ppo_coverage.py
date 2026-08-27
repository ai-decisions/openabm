#!/usr/bin/env python3
"""Analyze PPO training artifacts + run held-out coverage replay.

Run this the moment a PPO training job SUCCEEDs. Produces:
  1. Telemetry summary (convergence diagnostics).
  2. Coverage against a held-out cohort (default: 14 events from 2025+).
  3. Trained-vs-untrained ABM delta (did PPO actually move the needle?).
  4. Detector-baseline classification over real cohort fingerprints
     (random, rule-based AML, linear) for paper-table comparison.
  5. JSON report at `ppo_coverage_<run_id>.json`.

This is the first HONEST coverage number on real 2025 events — no lexical
judge, no auto-PASS. A zero or near-zero coverage is a legitimate outcome
and should not be massaged.

Usage:
    python scripts/analyze_ppo_coverage.py \\
        --local-dir /path/to/ppo-run-output \\
        --graph-dir /path/to/graph-tensors
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Artifact fetching
# ---------------------------------------------------------------------------


def _require_files(local_dir: Path, names: list[str]) -> None:
    missing = [n for n in names if not (local_dir / n).exists()]
    if missing:
        raise FileNotFoundError(f"Missing artifacts in {local_dir}: {missing}")


# ---------------------------------------------------------------------------
# Telemetry analysis
# ---------------------------------------------------------------------------


def analyze_telemetry(telemetry_path: Path) -> dict[str, Any]:
    """Extract convergence diagnostics from telemetry.json.

    The training loop logs one record per PPO rollout with keys:
      rollout, loss, policy_loss, entropy, clip_fraction, loss_mean, n_steps.
    We report the head / tail bucket means so the reader can see whether
    the signal is monotone, noisy, or collapsed.
    """
    data = json.loads(telemetry_path.read_text())
    if not data:
        return {"status": "empty_telemetry"}

    def bucket(rows: list[dict], key: str) -> float | None:
        vals = [r[key] for r in rows if isinstance(r.get(key), int | float)]
        if not vals:
            return None
        return float(sum(vals) / len(vals))

    n = len(data)
    head = data[: max(1, n // 5)]
    tail = data[-max(1, n // 5) :]

    report = {
        "n_rollouts": n,
        "loss_head_mean": bucket(head, "loss"),
        "loss_tail_mean": bucket(tail, "loss"),
        "entropy_head_mean": bucket(head, "entropy"),
        "entropy_tail_mean": bucket(tail, "entropy"),
        "clip_fraction_tail_mean": bucket(tail, "clip_fraction"),
        "total_steps": sum(r.get("n_steps", 0) for r in data),
    }

    flags: list[str] = []
    if report["loss_tail_mean"] is not None and report["loss_head_mean"] is not None:
        if report["loss_tail_mean"] >= report["loss_head_mean"]:
            flags.append("loss_not_declining")
    if (
        report["entropy_tail_mean"] is not None
        and report["entropy_tail_mean"] < 0.05
    ):
        flags.append("entropy_collapse_suspect")
    if (
        report["clip_fraction_tail_mean"] is not None
        and (
            report["clip_fraction_tail_mean"] < 0.02
            or report["clip_fraction_tail_mean"] > 0.5
        )
    ):
        flags.append("clip_fraction_out_of_range")
    report["flags"] = flags
    return report


# ---------------------------------------------------------------------------
# Snapshot + replay plumbing
# ---------------------------------------------------------------------------


def build_snapshot_from_graph(
    graph_dir: str,
    cache_dir: Path,
    snapshot_date: str,
    sample_size: int,
    seed: int,
):
    """Rebuild a minimal EthereumSnapshot over the same graph the policy saw.

    Samples `sample_size` addresses from the detector address map, pairs
    them with log-uniform synthetic balances matching the training run's
    distribution, and populates the catalogue (DEX / bridge / mixer
    memberships). This keeps the replay snapshot comparable to the
    snapshot the PPO rollouts observed.
    """
    import numpy as np

    from openabm import catalogue
    from openabm.world_state import EthereumSnapshot

    local_map = Path(graph_dir) / "addr_to_idx.json"
    if not local_map.exists():
        raise FileNotFoundError(f"addr_to_idx.json not found in --graph-dir: {graph_dir}")

    with open(local_map) as f:
        addr_to_idx = json.load(f)

    rng = np.random.default_rng(seed)
    addresses = list(addr_to_idx.keys())
    sampled = rng.choice(
        addresses, size=min(sample_size, len(addresses)), replace=False
    )

    snap = EthereumSnapshot()
    snap.snapshot_date = snapshot_date
    snap.active_addresses = np.array(sampled, dtype=object)
    balances = np.array(
        [int(10 ** (17 + 5 * rng.random())) for _ in sampled], dtype=object
    )
    snap.active_balances_wei = balances
    snap.cex_hot_wallets = np.array([], dtype=object)
    snap.sanctioned_addresses = np.array([], dtype=object)
    catalogue.populate_snapshot(snap)
    return snap


def ground_truth_to_bundles(cohort: list) -> list:
    """Convert GroundTruthEvent rows to EventBundle for fingerprinting.

    The registry only stores addresses + date — not internal graph, not
    volume breakdown. We emit a minimal edge chain over the published
    addresses so the motif fillers have something to count. Phase 3 will
    replace this with rekt.news post-mortem extraction later; for
    now the bundle is deliberately sparse and that sparsity is part of
    the measurement — a honest ABM match must beat the low floor these
    bundles produce, not a hand-crafted ceiling.
    """
    from datetime import datetime

    from openabm.fingerprint import EventBundle

    out: list[EventBundle] = []
    for e in cohort:
        addrs = list(e.on_chain_addresses)
        if not addrs:
            continue
        ts = int(datetime.fromisoformat(e.date).timestamp())
        edges: list[tuple[str, str, int, float, str]] = []
        for i in range(len(addrs) - 1):
            edges.append((addrs[i], addrs[i + 1], ts, 0.0, "native"))
        labels = {a: "illicit" for a in addrs}
        chains = {a: e.chain for a in addrs}
        jurisdictions = {a: e.jurisdiction for a in addrs}
        out.append(
            EventBundle(
                edges=edges,
                labels=labels,
                chains=chains,
                jurisdictions=jurisdictions,
                total_volume_usd=float(e.impact_usd or 0.0),
                duration_hours=1.0,
                chain_count=1,
                bridge_count=1 if e.category == "bridge_exploit" else 0,
                cex_touches=0,
                mixer_touches=1 if e.attack_class == "mixer_launderer" else 0,
            )
        )
    return out


def make_runner_with_policy(
    policy_state: dict | None,
    snap,
    archetype_counts: dict,
    device: str,
    action_prob_per_tick: float = 0.3,
    max_ticks_per_day: int = 24,
):
    """Build an AbmRunner that reuses a fresh Simulator each call.

    `policy_state` — torch state_dict to load onto every evolving_mixer
    agent's policy after init. Pass None to leave policies untrained
    (architecturally identical, random weights). This gives a clean
    trained-vs-untrained delta without swapping simulator code paths.
    """

    from openabm.simulator import SimConfig, Simulator

    def runner(snapshot, dur_days: int):
        _ = snapshot
        sim = Simulator(
            snapshot=snap,
            archetype_counts=archetype_counts,
            config=SimConfig(
                seed=0,
                action_prob_per_tick=action_prob_per_tick,
                max_ticks=dur_days * max_ticks_per_day,
                neighbour_embedding_dim=64,
            ),
        )
        if policy_state is not None:
            for agent in sim.agents:
                if agent.archetype_name == "evolving_mixer":
                    # Load trained weights. Strict=False is defensive —
                    # the checkpoint came from the same archetype builder,
                    # so keys match, but a future PPO run with a slightly
                    # different policy head must not silently corrupt.
                    missing, unexpected = agent.policy.load_state_dict(
                        policy_state, strict=False
                    )
                    if missing or unexpected:
                        print(
                            f"  [warn] agent {agent.address[:8]}... "
                            f"missing={len(missing)} unexpected={len(unexpected)}"
                        )
                    agent.policy.to(device)
                    agent.policy.eval()
        return sim.run(dur_days)

    return runner


def empty_runner(snapshot, dur_days: int):
    """No-ABM baseline — agents produce no events at all."""
    _ = snapshot, dur_days
    return []


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local-dir",
        required=True,
        help="Local directory with the run artefacts (policy.pt, telemetry.json, config.json).",
    )
    parser.add_argument(
        "--graph-dir",
        required=True,
        help="Local directory with the detector graph tensors (addr_to_idx.json).",
    )
    parser.add_argument(
        "--snapshot-date", default="2025-03-01",
        help="Held-out cohort represents events from 2025+; snapshot T "
             "should be inside that window.",
    )
    parser.add_argument("--sample-size", type=int, default=2000)
    parser.add_argument("--duration-days", type=int, default=180)
    parser.add_argument("--match-threshold", type=float, default=0.7)
    parser.add_argument("--bootstrap-iters", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--cohort",
        choices=["heldout", "val", "train"],
        default="heldout",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output JSON path. Default: ppo_coverage_<run_id>.json next to the run dir.",
    )
    args = parser.parse_args()

    local_dir = Path(args.local_dir)
    run_id = local_dir.name

    _require_files(local_dir, ["policy.pt", "telemetry.json", "config.json"])

    # --- 1. Telemetry diagnostics ------------------------------------------
    print("\n[1/4] Telemetry convergence check")
    telem = analyze_telemetry(local_dir / "telemetry.json")
    print(json.dumps(telem, indent=2, default=float))

    # --- 2. Build replay inputs --------------------------------------------
    print(f"\n[2/4] Building snapshot for {args.snapshot_date}")
    cache_dir = local_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    snap = build_snapshot_from_graph(
        graph_dir=args.graph_dir,
        cache_dir=cache_dir,
        snapshot_date=args.snapshot_date,
        sample_size=args.sample_size,
        seed=args.seed,
    )

    from openabm.ground_truth import GroundTruthRegistry

    reg = GroundTruthRegistry.load()
    cohorts = {
        "heldout": reg.heldout_cohort(),
        "val": reg.val_cohort(),
        "train": reg.train_cohort(),
    }
    cohort = cohorts[args.cohort]
    print(f"  cohort='{args.cohort}' n={len(cohort)}")
    if not cohort:
        print("  empty cohort — nothing to measure")
        return 1

    real_bundles = ground_truth_to_bundles(cohort)
    n_with_addrs = sum(1 for e in cohort if e.on_chain_addresses)
    n_without = len(cohort) - n_with_addrs
    print(
        f"  address coverage: {n_with_addrs}/{len(cohort)} have on_chain_addresses"
        f" ({n_without} skipped — enrich via rekt/DOJ scrapers)"
    )
    if not real_bundles:
        print("  all cohort events lacked on_chain_addresses — bail")
        return 1

    config = json.loads((local_dir / "config.json").read_text())
    archetype_counts = config.get("archetype_counts") or {"evolving_mixer": 4}

    # --- 3. ABM replay — trained vs untrained vs no_abm --------------------
    import torch

    from openabm.replay import ReplayExperiment

    policy_state = torch.load(
        local_dir / "policy.pt", map_location=args.device, weights_only=True
    )

    def _run(label: str, runner) -> dict:
        t0 = time.time()
        exp = ReplayExperiment(
            snapshot=snap,
            abm_runner=runner,
            ground_truth=real_bundles,
            bootstrap_iters=args.bootstrap_iters,
        )
        result = exp.run(
            duration_days=args.duration_days,
            match_threshold=args.match_threshold,
            rng_seed=args.seed,
        )
        print(
            f"  [{label}] coverage={result.coverage_strict:.3f}"
            f" [{result.coverage_ci_lo:.3f}, {result.coverage_ci_hi:.3f}]"
            f" precision={result.precision:.3f}"
            f" n_abm={result.n_abm} in {time.time()-t0:.1f}s"
        )
        return result.to_dict()

    print("\n[3/4] ABM replay runs")
    runs: dict[str, Any] = {}
    runs["trained"] = _run(
        "trained",
        make_runner_with_policy(policy_state, snap, archetype_counts, args.device),
    )
    runs["untrained"] = _run(
        "untrained",
        make_runner_with_policy(None, snap, archetype_counts, args.device),
    )
    runs["no_abm"] = _run("no_abm", empty_runner)

    # --- 4. Detector baselines — classification on real fingerprints -------
    #
    # Baselines score the held-out event fingerprints directly (they don't
    # produce EventBundles, they classify them). We report the mean score
    # + the fraction of events scored ≥ match_threshold as an "alert rate".
    print("\n[4/4] Detector baselines (classification on real cohort)")
    from openabm.baselines import (
        LinearBaseline,
        RandomBaseline,
        RuleBasedAml,
    )
    from openabm.fingerprint import fingerprint_from_bundle

    real_fps = [
        fingerprint_from_bundle(b, label=f"real_{i}")
        for i, b in enumerate(real_bundles)
    ]
    baselines: dict[str, Any] = {}
    for cls in (RandomBaseline, RuleBasedAml, LinearBaseline):
        det = cls()
        scores = det.classify_batch(real_fps).tolist()
        alert_rate = sum(1 for s in scores if s >= args.match_threshold) / len(scores)
        baselines[det.name] = {
            "mean_score": float(sum(scores) / len(scores)),
            "max_score": float(max(scores)),
            "alert_rate": alert_rate,
        }
        print(
            f"  [{det.name}] mean={baselines[det.name]['mean_score']:.3f}"
            f" alert_rate@{args.match_threshold}={alert_rate:.3f}"
        )

    # --- Output ------------------------------------------------------------
    out_path = Path(args.out) if args.out else Path("out") / f"ppo_coverage_{run_id}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": run_id,
        "snapshot_date": args.snapshot_date,
        "cohort": args.cohort,
        "n_cohort_total": len(cohort),
        "n_cohort_with_addresses": n_with_addrs,
        "n_real_events_fingerprinted": len(real_bundles),
        "duration_days": args.duration_days,
        "match_threshold": args.match_threshold,
        "telemetry": telem,
        "abm_runs": runs,
        "detector_baselines": baselines,
        "delta_trained_vs_untrained": (
            runs["trained"]["coverage_strict"]
            - runs["untrained"]["coverage_strict"]
        ),
        "delta_trained_vs_no_abm": (
            runs["trained"]["coverage_strict"]
            - runs["no_abm"]["coverage_strict"]
        ),
    }
    out_path.write_text(json.dumps(payload, indent=2, default=float))
    print(f"\nReport written: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
