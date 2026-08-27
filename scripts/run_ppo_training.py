#!/usr/bin/env python3
"""Run PPO co-evolution training on GPU (or CPU for smoke runs).

Inputs are local paths — fetch your artefacts from wherever they live
(S3, GCS, disk) before launching:

    --graph-dir     directory holding node_features.pt + edge_index.pt +
                    addr_to_idx.json (the detector's graph tensors)
    --checkpoint    detector checkpoint (.pt). Ships separately — this
                    repository contains no trained detector (README
                    "Boundary").
    --model-factory dotted path "pkg.module:fn" of a factory that builds
                    your detector model from the loaded checkpoint dict
                    (see openabm.detector.ModelFactory). Without it the
                    scorer is a neutral stub and training runs without
                    detector pressure.
    --output-dir    where policies/telemetry/config are written.

Steps:
    1. Load the detector checkpoint through the injected factory.
    2. GnnScorer.prime(features, edges) — compute per-node scores once.
    3. Build a stratified snapshot from the address map.
    4. Instantiate a multi-archetype policy army (BC-initialised).
    5. Run training.train() for N rollouts.
    6. Save policy checkpoints + per-round telemetry.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

# Ensure repo root on sys.path.

def _import_factory(dotted: str):
    """Resolve "pkg.module:fn" into the callable it names."""
    mod_name, _, fn_name = dotted.partition(":")
    if not fn_name:
        raise ValueError(f"--model-factory must look like 'pkg.module:fn', got {dotted!r}")
    return getattr(importlib.import_module(mod_name), fn_name)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--model-factory", default=None)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--n-rollouts", type=int, default=200)
    parser.add_argument("--rollout-days", type=int, default=5)
    parser.add_argument("--agents-per-archetype", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    # Dense reward shaping (off by default).
    parser.add_argument(
        "--dense-reward",
        action="store_true",
        help="Enable dense reward shaping (detector + fingerprint potential).",
    )
    parser.add_argument(
        "--detector-coef",
        type=float,
        default=0.3,
        help="Dense reward: detector pressure coefficient (default 0.3).",
    )
    parser.add_argument(
        "--shaping-coef",
        type=float,
        default=1.0,
        help="Dense reward: potential-based shaping coefficient (default 1.0).",
    )
    # Periodic intermediate policy checkpoints so best-of-training can be
    # picked per archetype in QA, not just the final (possibly
    # post-collapse) policy. Set to 0 to disable.
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=50,
        help="Save intermediate policy every N rollouts (0=disable). Default 50.",
    )
    # Per-archetype early-stop on entropy collapse.
    parser.add_argument(
        "--early-stop",
        action="store_true",
        help="Skip PPO update for an archetype once its "
        "rolling-window entropy falls below min_ratio × target_H.",
    )
    parser.add_argument("--early-stop-window", type=int, default=20)
    parser.add_argument("--early-stop-min-ratio", type=float, default=0.7)
    parser.add_argument("--early-stop-warmup", type=int, default=50)
    args = parser.parse_args()

    import torch

    # --- 1. Locate graph tensors + checkpoint -------------------------------
    print("=" * 70)
    print("STEP A: Locate graph tensors + detector checkpoint")
    print("=" * 70)
    feats_path = args.graph_dir / "node_features.pt"
    edges_path = args.graph_dir / "edge_index.pt"
    addr_map_path = args.graph_dir / "addr_to_idx.json"
    for p in (feats_path, edges_path, addr_map_path):
        if not p.exists():
            print(f"ERROR: missing input {p}", file=sys.stderr)
            return 1
    print(f"  features: {feats_path}")
    print(f"  edges:    {edges_path}")
    print(f"  map:      {addr_map_path}")
    print(f"  ckpt:     {args.checkpoint}")

    # --- 2. Prime GnnScorer -------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP B: Prime GnnScorer with graph tensors")
    print("=" * 70)
    from openabm.detector import GnnScorer, make_stub_scorer

    if args.checkpoint and args.model_factory:
        scorer = GnnScorer.load(
            checkpoint_path=args.checkpoint,
            device=args.device,
            model_factory=_import_factory(args.model_factory),
        )
        if not scorer.is_loaded:
            print("ERROR: GnnScorer failed to load checkpoint", file=sys.stderr)
            return 1
    else:
        print(
            "  WARNING: no --checkpoint/--model-factory — using the neutral "
            "stub scorer; training runs WITHOUT detector pressure."
        )
        scorer = make_stub_scorer()

    node_features = torch.load(feats_path, map_location=args.device, weights_only=True)
    edge_index = torch.load(edges_path, map_location=args.device, weights_only=True)
    print(f"  node_features: {tuple(node_features.shape)} {node_features.dtype}")
    print(f"  edge_index:    {tuple(edge_index.shape)} {edge_index.dtype}")
    t0 = time.time()
    scorer.prime(node_features, edge_index)
    print(f"  primed in {time.time()-t0:.1f}s")

    # --- 3. Build snapshot ---------------------------------------------------
    # Stratified sample: half from the top-K GNN-scored (high-detector-risk)
    # addresses, half uniform random. This keeps reward variance non-zero —
    # a uniformly-random sample makes the GNN score ≈ 0 for almost every
    # agent, reward ≈ 1.0 everywhere, and PPO's advantage (returns - mean
    # / std) collapses to noise. Stratification exposes the policy to both
    # sides of the detector and gives the gradient something to bite on.
    # (Earlier smoke runs saw flat loss / clip_fraction=0 because the
    # scorer returned near-zero for every sampled agent.)
    print("\n" + "=" * 70)
    print("STEP C: Build snapshot from addr_to_idx sample")
    print("=" * 70)
    import numpy as np

    from openabm import catalogue
    from openabm.world_state import EthereumSnapshot

    with open(addr_map_path) as f:
        addr_to_idx = json.load(f)

    rng = np.random.default_rng(args.seed)
    addresses = list(addr_to_idx.keys())
    snapshot_size = min(2000, len(addresses))

    # Score every address via the primed scorer; pick the top half of the
    # snapshot from the highest-risk tail so the RL agent sees both signal
    # classes. `scorer` is a callable address→score set up in STEP B.
    print(f"  scoring {len(addresses):,} addresses for stratified sampling…")
    t_score = time.time()
    scores = np.asarray([scorer(a) for a in addresses], dtype=np.float32)
    print(
        f"  scores ready in {time.time()-t_score:.1f}s "
        f"(mean={scores.mean():.4f}, p95={np.percentile(scores, 95):.4f}, "
        f"max={scores.max():.4f})"
    )
    addr_arr = np.asarray(addresses, dtype=object)
    half = snapshot_size // 2
    top_idx = np.argpartition(-scores, half)[:half]
    remaining = np.setdiff1d(np.arange(len(addr_arr)), top_idx, assume_unique=False)
    random_idx = rng.choice(remaining, size=snapshot_size - half, replace=False)
    sampled_idx = np.concatenate([top_idx, random_idx])
    rng.shuffle(sampled_idx)
    sampled = addr_arr[sampled_idx]

    snap = EthereumSnapshot()
    snap.snapshot_date = "2024-06-01"
    snap.active_addresses = np.array(sampled, dtype=object)
    # Synthetic balance: log-uniform 10^17 .. 10^22 wei (0.1 ETH .. 10K ETH).
    balances = np.array(
        [int(10 ** (17 + 5 * rng.random())) for _ in sampled], dtype=object
    )
    snap.active_balances_wei = balances
    snap.cex_hot_wallets = np.array([], dtype=object)
    snap.sanctioned_addresses = np.array([], dtype=object)
    catalogue.populate_snapshot(snap)

    # Report the in-snapshot score distribution so the training log tells
    # us right away whether stratification worked.
    sampled_scores = scores[sampled_idx]
    print(
        f"  snapshot: {snap.active_addresses.size} addresses, "
        f"{len(snap.dex_pools)} pools, {len(snap.bridges)} bridges"
    )
    print(
        f"  in-sample detector score: mean={sampled_scores.mean():.4f}, "
        f"p50={np.percentile(sampled_scores, 50):.4f}, "
        f"p95={np.percentile(sampled_scores, 95):.4f}, "
        f"max={sampled_scores.max():.4f}"
    )

    # --- 4. Build policy army -----------------------------------------------
    print("\n" + "=" * 70)
    print("STEP D: Build parametrized agent policies")
    print("=" * 70)
    from openabm.agents import build, list_archetypes

    archetype_counts = {name: args.agents_per_archetype for name in list_archetypes()}
    # Build one policy per archetype and train them in parallel
    # from the same rollouts. Each archetype-specific policy learns only
    # from the transitions its own agents produce; per-archetype Adam
    # optimisers are built inside train().
    #
    # Behavioural cloning: rather than starting PPO from random weights we
    # first clone each archetype's v1 hand-crafted action prior into a
    # fresh student, then hand BOTH the student and a frozen teacher of
    # the same class into train(). The teacher anchors KL during PPO so
    # the archetype-specific behaviour survives detector-reward gradient.
    from openabm.agents.bc import clone_from_teacher

    print("\n  Behavioural cloning v1 priors into each archetype student...")
    bc_teachers: dict[str, object] = {}
    policies: dict[str, object] = {}
    for name in list_archetypes():
        teacher = build(name)
        # Student is the clone — starts ≈ v1 (KL < 0.1 on held-out states),
        # then PPO fine-tunes it against detector rewards.
        student = clone_from_teacher(
            teacher, n_samples=512, n_epochs=50, seed=args.seed
        )
        policies[name] = student.to(args.device)
        # Teacher is the frozen reference for the KL anchor. Keep on the
        # same device as the student so the forward doesn't cross
        # cuda↔cpu on every batch.
        bc_teachers[name] = teacher.to(args.device)
    total_params = sum(p.n_parameters() for p in policies.values())
    print(f"  policies:     {len(policies)} archetypes (BC-initialized)")
    for name, pol in policies.items():
        print(f"    - {name:30s}  params={pol.n_parameters():,}")
    print(f"  total params: {total_params:,}")
    print(f"  bc_teachers:  {len(bc_teachers)} frozen (KL-anchor during PPO)")
    print(f"  archetype_counts: {archetype_counts}")

    # --- 5. Train -----------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP E: PPO training")
    print("=" * 70)
    from openabm.reward_shaping import DenseRewardConfig
    from openabm.simulator import SimConfig
    from openabm.training import (
        EarlyStopConfig,
        PPOConfig,
        TrainingConfig,
        build_adaptive_entropy_per_archetype,
        train,
    )

    telemetry: list[dict] = []
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"

    # Periodic checkpoints for best-of-training selection.
    # Each checkpoint is ~300KB per archetype × 8 archetypes = ~2.5MB.
    def _save_intermediate_checkpoint(rollout_idx: int) -> None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {name: pol.state_dict() for name, pol in policies.items()},
            ckpt_dir / f"policy-r{rollout_idx:04d}.pt",
        )

    def on_step(rollout_idx: int, metrics: dict) -> None:
        snapshot = {"rollout": rollout_idx, **metrics}
        telemetry.append(snapshot)
        if rollout_idx % 5 == 0:
            print(json.dumps(snapshot, default=float))
        if (
            args.checkpoint_every > 0
            and rollout_idx > 0
            and rollout_idx % args.checkpoint_every == 0
        ):
            _save_intermediate_checkpoint(rollout_idx)

    dense_cfg = DenseRewardConfig(
        enabled=args.dense_reward,
        detector_coef=args.detector_coef,
        shaping_coef=args.shaping_coef,
        gamma=0.99,
    )
    if args.dense_reward:
        print(
            f"  DENSE REWARD: enabled=True, "
            f"detector_coef={dense_cfg.detector_coef}, "
            f"shaping_coef={dense_cfg.shaping_coef}, "
            f"gamma={dense_cfg.gamma}"
        )
    else:
        print("  DENSE REWARD: disabled (sparse default_reward)")

    # Per-archetype early-stop on entropy collapse.
    # Enabled via --early-stop flag; default off for backward compat.
    early_cfg = EarlyStopConfig(
        enabled=args.early_stop,
        window=args.early_stop_window,
        min_ratio=args.early_stop_min_ratio,
        warmup_rollouts=args.early_stop_warmup,
    )
    if args.early_stop:
        print(
            f"  EARLY STOP: enabled=True, window={early_cfg.window}, "
            f"min_ratio={early_cfg.min_ratio}, warmup={early_cfg.warmup_rollouts}"
        )
    else:
        print("  EARLY STOP: disabled")

    config = TrainingConfig(
        n_rollouts=args.n_rollouts,
        rollout_days=args.rollout_days,
        ppo=PPOConfig(lr=args.lr, n_epochs=4, clip_eps=0.2),
        sim=SimConfig(
            seed=args.seed, action_prob_per_tick=0.3, max_ticks=args.rollout_days * 24
        ),
        dense_reward=dense_cfg,
        early_stop=early_cfg,
    )

    # Per-archetype adaptive entropy. Each archetype gets its
    # own target_entropy (e.g. evolving_mixer=1.2 nats, validator=0.8)
    # via ARCHETYPE_TARGET_ENTROPY in training.py. The static
    # entropy_bonus=0.03 is then irrelevant for archetypes with an
    # adaptive_entropy entry.
    adaptive_entropies = build_adaptive_entropy_per_archetype(
        list(policies.keys()), device=args.device
    )
    print(f"  adaptive_entropies: {len(adaptive_entropies)} archetypes (per-archetype α)")
    for name, ae in adaptive_entropies.items():
        print(
            f"    - {name:30s}  target_H={ae.config.target_entropy:.2f}  "
            f"init_α={ae.alpha():.4f}"
        )

    t0 = time.time()
    train(
        policy=policies,
        snapshot=snap,
        archetype_counts=archetype_counts,
        config=config,
        detector_scorer=scorer,
        on_step=on_step,
        bc_teachers=bc_teachers,  # KL anchor against v1 priors
        adaptive_entropies=adaptive_entropies,  # per-archetype α
    )
    print(f"\nTraining finished in {time.time()-t0:.0f}s")

    # --- 6. Save artifacts --------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP F: Save checkpoints + telemetry")
    print("=" * 70)
    # Save per-archetype policies into one state-dict file, keeping the
    # on-disk artefact single for downstream analyzers; analyzer can
    # load by archetype name.
    torch.save(
        {name: pol.state_dict() for name, pol in policies.items()},
        out_dir / "policy.pt",
    )
    (out_dir / "telemetry.json").write_text(json.dumps(telemetry, indent=2, default=float))
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "n_rollouts": args.n_rollouts,
                "rollout_days": args.rollout_days,
                "agents_per_archetype": args.agents_per_archetype,
                "archetype_counts": archetype_counts,
                "lr": args.lr,
                "seed": args.seed,
                "graph_dir": str(args.graph_dir),
                "checkpoint": str(args.checkpoint),
                "detector_loaded": scorer.is_loaded,
                "n_nodes": int(node_features.shape[0]),
                "n_edges": int(edge_index.shape[1]),
                "dense_reward": {
                    "enabled": args.dense_reward,
                    "detector_coef": args.detector_coef,
                    "shaping_coef": args.shaping_coef,
                    "gamma": 0.99,
                },
            },
            indent=2,
        )
    )
    print(f"  wrote {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
