"""Local CPU smoke: dense reward shaping.

Purpose: verify the dense-reward integration stages end to end on CPU
before spending GPU time on a full training run. Doubles as the CI
training smoke and is fail-closed on all three components of the
training gate: training actually runs (entropy telemetry present),
losses stay finite, and a checkpoint is written and reloads (S5c). S4
additionally asserts the dense reward discriminates between actions.

Outputs:
    - Dense vs sparse reward comparison on the same simulator rollout
    - Entropy telemetry over 10 outer rollouts (check non-collapse)
    - Target fingerprints for all 8 archetypes, report match scores

Run:  python3 scripts/smoke_dense_reward.py
"""

from __future__ import annotations

import time

import numpy as np
import torch

from openabm import catalogue
from openabm.agents import build, list_archetypes
from openabm.fingerprint import fingerprint_from_bundle, match_score
from openabm.reward_shaping import (
    DenseRewardConfig,
    build_target_fingerprints,
)
from openabm.simulator import SimConfig, Simulator
from openabm.training import (
    PPOConfig,
    TrainingConfig,
    collect_rollout,
    default_reward,
    train,
)
from openabm.world_state import EthereumSnapshot


def _fake_step(
    action_type,
    ok: bool = True,
    agent_address: str = "0xa",
    archetype: str = "validator_compromiser",
    amount_wei: int = 10**18,
    tick: int = 0,
    code=None,
):
    """Hand-built StepRecord for exercising reward functions without running
    the full simulator. Kept local: a runnable script must not import from
    the test package (which is not on sys.path outside pytest)."""
    from openabm.constraints import ProposedAction, Verdict
    from openabm.simulator import StepRecord

    return StepRecord(
        tick=tick,
        agent_address=agent_address,
        archetype=archetype,
        proposal=ProposedAction(
            action_type=action_type,
            sender=agent_address,
            amount_wei=amount_wei,
            recipient="0xb",
        ),
        verdict=Verdict(ok=ok, code=code),
    )


def make_snap() -> EthereumSnapshot:
    snap = EthereumSnapshot()
    snap.snapshot_date = "2024-06-01"
    snap.active_addresses = np.array(
        [f"0x{i:040x}" for i in range(50)], dtype=object
    )
    snap.active_balances_wei = np.array(
        [10**20] * 50, dtype=object
    )
    snap.cex_hot_wallets = np.array([f"0x{i:040x}" for i in range(45, 50)], dtype=object)
    snap.sanctioned_addresses = np.array([], dtype=object)
    catalogue.populate_snapshot(snap)
    return snap


def _all_archetypes():
    """Build teacher + student pairs for all 8 archetypes."""
    teachers: dict = {}
    students: dict = {}
    for name in list_archetypes():
        t = build(name)
        # BC clone: identical structure, copy weights.
        s = build(name)
        for ps, pt in zip(s.parameters(), t.parameters(), strict=False):
            ps.data.copy_(pt.data)
        for p in t.parameters():
            p.requires_grad_(False)
        t.eval()
        teachers[name] = t
        students[name] = s
    return teachers, students


def report_reward_variance_across_actions() -> None:
    """S4: dense reward varies across actions for same state.

    Manually compare sparse vs dense on one rollout's worth of steps
    and check that dense_reward variance-across-actions >> sparse's 0.
    """
    print("\n=== S4: reward variance across actions ===")
    from openabm.constraints import ActionType
    from openabm.reward_shaping import (
        fresh_partial_bundle,
        make_dense_reward_fn,
    )
    from openabm.training import RewardContext

    target_vec = np.zeros(78, dtype=np.float64)
    from openabm.fingerprint import StructuralFingerprint, set_slot

    set_slot(target_vec, "lin_mixer", 0.5)
    set_slot(target_vec, "meta_mixer_touches", 0.5)
    set_slot(target_vec, "flow_governance", 0.5)
    target = StructuralFingerprint(vec=target_vec, label="smoke_target")

    cfg = DenseRewardConfig(enabled=True, detector_coef=0.0, shaping_coef=1.0, gamma=0.99)
    ctx = RewardContext(detector_score=0.0)

    sparse_rewards = []
    dense_rewards = []
    for action_type in ActionType:
        # Sparse: always +1.0
        sparse_rewards.append(default_reward(_fake_step(action_type=action_type), ctx))
        # Dense: fresh bundle, wrap, single-step reward
        pb = fresh_partial_bundle()
        wrapped = make_dense_reward_fn(
            base_reward_fn=lambda s, c: 0.0,
            config=cfg,
            partial_bundles={"0xa": pb},
            target_fingerprints={"validator_compromiser": target},
        )
        dense_rewards.append(wrapped(_fake_step(action_type=action_type), ctx))

    print(f"  Sparse variance: {np.var(sparse_rewards):.6e} (expected ~0)")
    print(f"  Dense  variance: {np.var(dense_rewards):.6e} (expected >0)")
    print(f"  Dense rewards: {[f'{r:.4f}' for r in dense_rewards]}")
    assert np.var(dense_rewards) > 1e-8, "S4 FAIL: dense reward does not distinguish"
    print("  S4: PASS")


def report_target_fingerprints(snapshot, teachers) -> None:
    """S3: target fingerprints generated per archetype, all non-zero."""
    print("\n=== S3: target fingerprints per archetype ===")
    t0 = time.time()
    targets = build_target_fingerprints(
        bc_teachers=teachers,
        snapshot=snapshot,
        archetype_counts={n: 3 for n in teachers},
        n_rollouts=2,
        rollout_days=2,
    )
    elapsed = time.time() - t0
    print(f"  Built {len(targets)} targets in {elapsed:.1f}s")
    for name, fp in targets.items():
        non_zero = int(np.sum(fp.vec != 0.0))
        norm = float(np.linalg.norm(fp.vec))
        self_match = 0.0
        # Spin one more BC rollout to measure self-match.
        sim = Simulator(
            snapshot=snapshot,
            archetype_counts={name: 3},
            config=SimConfig(seed=42, action_prob_per_tick=0.3),
            policy_overrides={name: teachers[name]},
        )
        bundles = sim.run(duration_days=2)
        if bundles:
            sample_fp = fingerprint_from_bundle(bundles[0])
            self_match = match_score(sample_fp, fp)
        print(
            f"  {name:30s} norm={norm:.3f} non-zero slots={non_zero:2d} "
            f"self-match={self_match:.3f}"
        )
        if norm == 0.0:
            print(f"    WARNING: zero target for {name}")


def _assert_checkpoint_round_trips(policies: dict) -> None:
    """S5c: the trained policy must actually persist to a checkpoint.

    Third component of the training gate: training runs, losses stay
    finite, AND a checkpoint is written. Mirrors the real save shape used
    by scripts/run_ppo_training.py ({archetype: state_dict}), reloads it
    with weights_only=True (the same hardened form the library uses), and
    checks the reloaded tensors match — an empty or truncated file fails
    here instead of passing as "training completed".
    """
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory(prefix="openabm_smoke_ckpt_") as td:
        ckpt_path = Path(td) / "policy.pt"
        torch.save({name: pol.state_dict() for name, pol in policies.items()}, ckpt_path)

        assert ckpt_path.exists(), f"S5 FAIL: no checkpoint written at {ckpt_path}"
        size = ckpt_path.stat().st_size
        assert size > 0, "S5 FAIL: checkpoint written but empty"

        reloaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        assert set(reloaded) == set(policies), (
            f"S5 FAIL: checkpoint archetypes {sorted(reloaded)} != trained {sorted(policies)}"
        )
        for name, pol in policies.items():
            trained = pol.state_dict()
            assert set(reloaded[name]) == set(trained), (
                f"S5 FAIL: checkpoint tensor set for {name} differs from the trained policy"
            )
            assert trained, f"S5 FAIL: policy {name} has no parameters to checkpoint"
            for key, tensor in trained.items():
                assert torch.equal(reloaded[name][key].cpu(), tensor.detach().cpu()), (
                    f"S5 FAIL: checkpoint tensor {name}.{key} did not round-trip"
                )
        print(f"  S5c: PASS — checkpoint written and reloaded ({size} bytes)")


def report_training_entropy(snapshot, teachers, students) -> None:
    """S5: 10 outer rollouts on 1 archetype, entropy metric non-zero."""
    print("\n=== S5: 10-rollout smoke training (validator_compromiser) ===")
    cfg = TrainingConfig(
        n_rollouts=10,
        rollout_days=1,
        ppo=PPOConfig(n_epochs=2),
        sim=SimConfig(seed=0, action_prob_per_tick=0.3),
        dense_reward=DenseRewardConfig(
            enabled=True,
            detector_coef=0.3,
            shaping_coef=1.0,
            gamma=0.99,
        ),
    )
    captured = []

    def grab(idx, metrics):
        captured.append(dict(metrics))
        if "validator_compromiser.entropy" in metrics:
            print(
                f"  rollout {idx:02d}  "
                f"loss={metrics.get('validator_compromiser.loss', 0):+.4f}  "
                f"entropy={metrics['validator_compromiser.entropy']:.4f}  "
                f"kl={metrics.get('validator_compromiser.kl_to_teacher', 0):.4f}  "
                f"clip_frac={metrics.get('validator_compromiser.clip_fraction', 0):.3f}"
            )

    t0 = time.time()
    train(
        policy={"validator_compromiser": students["validator_compromiser"]},
        snapshot=snapshot,
        archetype_counts={"validator_compromiser": 4},
        config=cfg,
        bc_teachers={"validator_compromiser": teachers["validator_compromiser"]},
        on_step=grab,
    )
    elapsed = time.time() - t0
    entropies = [
        m.get("validator_compromiser.entropy", None)
        for m in captured
        if "validator_compromiser.entropy" in m
    ]
    # Fail-closed CI gate: training must actually run and stay finite.
    assert entropies, "S5 FAIL: no entropy telemetry captured — training did not run"
    assert all(np.isfinite(e) for e in entropies), "S5 FAIL: non-finite entropy"
    losses = [m["validator_compromiser.loss"] for m in captured if "validator_compromiser.loss" in m]
    assert losses and all(np.isfinite(x) for x in losses), "S5 FAIL: non-finite loss"
    _assert_checkpoint_round_trips({"validator_compromiser": students["validator_compromiser"]})
    print(
        f"\n  Trained in {elapsed:.1f}s. "
        f"Entropy across rollouts: "
        f"first={entropies[0]:.3f}  last={entropies[-1]:.3f}  "
        f"min={min(entropies):.3f}  max={max(entropies):.3f}"
    )
    if min(entropies) >= 0.4:
        print("  S5: PASS — entropy stayed healthy under dense reward")
    else:
        print(
            f"  S5: WATCH — entropy dipped to {min(entropies):.3f} in CPU smoke. "
            "May still be OK with real BC init + longer horizon on A100."
        )


def compare_sparse_vs_dense(snapshot, teachers, students) -> None:
    """Extra: side-by-side reward distribution on a fixed rollout."""
    print("\n=== Extra: sparse vs dense reward distribution on one rollout ===")
    sim = Simulator(
        snapshot=snapshot,
        archetype_counts={"mixer_launderer": 4, "validator_compromiser": 4},
        config=SimConfig(seed=1, action_prob_per_tick=0.3),
        policy_overrides={n: teachers[n] for n in ("mixer_launderer", "validator_compromiser")},
    )
    # Sparse rollout
    transitions_sparse, _ = collect_rollout(
        simulator=sim,
        reward_fn=default_reward,
        duration_days=2,
    )
    # Dense rollout (fresh sim + fresh partial bundles)
    sim_d = Simulator(
        snapshot=snapshot,
        archetype_counts={"mixer_launderer": 4, "validator_compromiser": 4},
        config=SimConfig(seed=1, action_prob_per_tick=0.3),
        policy_overrides={n: teachers[n] for n in ("mixer_launderer", "validator_compromiser")},
    )
    from openabm.reward_shaping import (
        fresh_partial_bundle,
        make_dense_reward_fn,
        sparse_reward_no_detector_scaling,
    )

    partial_bundles = {a.address: fresh_partial_bundle() for a in sim_d.agents}
    targets = build_target_fingerprints(
        bc_teachers={n: teachers[n] for n in ("mixer_launderer", "validator_compromiser")},
        snapshot=snapshot,
        archetype_counts={"mixer_launderer": 4, "validator_compromiser": 4},
        n_rollouts=1,
        rollout_days=2,
    )
    dense_fn = make_dense_reward_fn(
        base_reward_fn=sparse_reward_no_detector_scaling,
        config=DenseRewardConfig(enabled=True, detector_coef=0.3, shaping_coef=1.0),
        partial_bundles=partial_bundles,
        target_fingerprints=targets,
    )
    transitions_dense, _ = collect_rollout(
        simulator=sim_d,
        reward_fn=dense_fn,
        duration_days=2,
    )
    sr = np.array([t.reward for t in transitions_sparse])
    dr = np.array([t.reward for t in transitions_dense])
    print(f"  Sparse: n={len(sr)} mean={sr.mean():+.4f} std={sr.std():.4f} "
          f"min={sr.min():+.2f} max={sr.max():+.2f} unique={len(np.unique(sr))}")
    print(f"  Dense:  n={len(dr)} mean={dr.mean():+.4f} std={dr.std():.4f} "
          f"min={dr.min():+.2f} max={dr.max():+.2f} unique={len(np.unique(dr))}")
    print("  → Dense should have MANY more unique reward values than sparse's 3-4")


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    snap = make_snap()
    teachers, students = _all_archetypes()

    report_reward_variance_across_actions()
    report_target_fingerprints(snap, teachers)
    report_training_entropy(snap, teachers, students)
    compare_sparse_vs_dense(snap, teachers, students)

    print("\nSmoke done.")


if __name__ == "__main__":
    main()
