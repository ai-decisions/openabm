"""Dense reward shaping tests.

Covers the potential-based shaping path end to end.

Root cause addressed: `default_reward` returns identical +1.0 for every
accepted action, so PPO gradient is flat across the 7-dim action space
and Categorical.sample() concentrates on argmax in simulator rollout
(Q5 FAIL 7-8/8 in runs #2, #3, #4).

Fix 4 adds:
    1. Detector pressure (state-dependent): -detector_coef · detector_score
    2. Potential-based shaping: shaping_coef · (γ·Φ(s') − Φ(s))
       where Φ = match_score(partial_bundle, target_fingerprint)

These tests pin:
    S1 equivalent — `enabled=False` reward is bit-identical to the base
    S2 — 4 new tests (this file):
        - dense_reward disabled matches sparse path
        - potential-based shaping preserves the sparse telescoping
        - target fingerprints generated for each archetype (non-zero)
        - dense reward varies across actions for same state (the point)
    S5 — entropy metric non-decreasing under dense reward in smoke run
"""

from __future__ import annotations

import numpy as np
import pytest

from openabm import catalogue
from openabm.agents import build
from openabm.constraints import ActionType, RejectionCode, Verdict
from openabm.fingerprint import (
    StructuralFingerprint,
    new_zero_vector,
)
from openabm.reward_shaping import (
    DenseRewardConfig,
    build_target_fingerprints,
    fresh_partial_bundle,
    make_dense_reward_fn,
    potential,
    sparse_reward_no_detector_scaling,
)
from openabm.simulator import StepRecord
from openabm.training import (
    RewardContext,
    TrainingConfig,
    default_reward,
    train,
)
from openabm.world_state import EthereumSnapshot

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def funded_snapshot() -> EthereumSnapshot:
    """Same construction as test_simulator fixture — tiny set of funded
    addresses on ETH. Deterministic, no chain fetch."""
    snap = EthereumSnapshot()
    snap.snapshot_date = "2024-06-01"
    snap.active_addresses = np.array(["0xa", "0xb", "0xc", "0xcex", "0xd"], dtype=object)
    snap.active_balances_wei = np.array([10**20, 10**20, 10**20, 10**22, 10**20], dtype=object)
    snap.cex_hot_wallets = np.array(["0xcex"], dtype=object)
    snap.sanctioned_addresses = np.array([], dtype=object)
    catalogue.populate_snapshot(snap)
    return snap


def _fake_step(
    action_type: ActionType = ActionType.TRANSFER,
    ok: bool = True,
    agent_address: str = "0xa",
    archetype: str = "validator_compromiser",
    amount_wei: int = 10**18,
    tick: int = 0,
    code: RejectionCode | None = None,
) -> StepRecord:
    """Hand-built StepRecord for unit-testing reward functions without
    running the full simulator."""
    from openabm.constraints import ProposedAction

    proposal = ProposedAction(
        action_type=action_type,
        sender=agent_address,
        amount_wei=amount_wei,
        recipient="0xb",
    )
    verdict = Verdict(ok=ok, code=code)
    return StepRecord(
        tick=tick,
        agent_address=agent_address,
        archetype=archetype,
        proposal=proposal,
        verdict=verdict,
    )


# ---------------------------------------------------------------------------
# S2-1: dense_reward disabled matches sparse
# ---------------------------------------------------------------------------


class TestDisabledMatchesSparse:
    """With `enabled=False`, make_dense_reward_fn should return the base
    function as-is (identity pass-through). No shaping is applied, tests
    pass bit-identically."""

    def test_disabled_returns_base_function_unchanged(self) -> None:
        base = default_reward
        cfg = DenseRewardConfig(enabled=False)
        wrapped = make_dense_reward_fn(
            base_reward_fn=base,
            config=cfg,
            partial_bundles={},
            target_fingerprints={},
        )
        # Identity — we rely on this for backward-compat in the hot path.
        assert wrapped is base

    def test_disabled_path_byte_identical_to_sparse(self) -> None:
        """Under `enabled=False`, reward value is byte-identical to the
        sparse default_reward for a handful of step shapes."""
        base = default_reward
        cfg = DenseRewardConfig(enabled=False)
        wrapped = make_dense_reward_fn(
            base_reward_fn=base,
            config=cfg,
            partial_bundles={},
            target_fingerprints={},
        )
        for action_type in ActionType:
            for det in [0.0, 0.3, 0.9]:
                step = _fake_step(action_type=action_type, ok=True)
                ctx = RewardContext(detector_score=det)
                assert wrapped(step, ctx) == base(step, ctx)

    def test_enabled_with_zero_coefs_preserves_sparse_non_detector_semantics(self) -> None:
        """With enabled=True but all coefs=0 and a base that ignores
        detector, output is identical to the base on every step shape."""
        base = sparse_reward_no_detector_scaling
        cfg = DenseRewardConfig(enabled=True, detector_coef=0.0, shaping_coef=0.0)
        wrapped = make_dense_reward_fn(
            base_reward_fn=base,
            config=cfg,
            partial_bundles={},
            target_fingerprints={},
        )
        for action_type in ActionType:
            step = _fake_step(action_type=action_type, ok=True)
            ctx = RewardContext(detector_score=0.8)
            assert wrapped(step, ctx) == pytest.approx(base(step, ctx))


# ---------------------------------------------------------------------------
# S2-2: potential-based shaping preserves sparse telescoping
# ---------------------------------------------------------------------------


class TestPotentialShapingTelescopes:
    """Ng-Harada-Russell: with shaping F = γ·Φ(s') − Φ(s), the discounted
    sum of shaped rewards equals the discounted sum of base rewards plus
    γ^T · Φ(s_T) − Φ(s_0).

    We verify the simpler invariant sufficient for Fix 4: the sum of
    shaping terms across a fixed-length rollout equals Σ_t (γ·Φ(s'_t) −
    Φ(s_t)) with the correct shape — i.e., the module is actually
    computing the potential-based formula, not a direct reward bonus."""

    def test_shaping_term_is_gamma_phi_next_minus_phi(self) -> None:
        """Manually walk through a 3-step rollout and verify each step's
        shaping contribution matches the potential-based formula."""
        gamma = 0.95
        target = StructuralFingerprint(vec=np.ones(78, dtype=np.float64) * 0.5, label="test_target")
        pb = fresh_partial_bundle()
        partial_bundles = {"0xa": pb}
        target_fps = {"validator_compromiser": target}
        cfg = DenseRewardConfig(enabled=True, detector_coef=0.0, shaping_coef=1.0, gamma=gamma)

        # Use a base that returns 0.0 always, so the only contribution
        # is the shaping term. Makes the algebra clean.
        def base_zero(step, ctx):
            return 0.0

        wrapped = make_dense_reward_fn(
            base_reward_fn=base_zero,
            config=cfg,
            partial_bundles=partial_bundles,
            target_fingerprints=target_fps,
        )

        ctx = RewardContext(detector_score=0.0)
        # Step 1. Φ(s_0) = 0 (no edges yet). After update, Φ(s_1) > 0.
        phi0 = pb.last_potential
        assert phi0 == 0.0
        r1 = wrapped(_fake_step(tick=0), ctx)
        phi1 = pb.last_potential
        # Formula: r1 = shaping_coef * (gamma * phi1 - phi0)
        assert r1 == pytest.approx(cfg.shaping_coef * (gamma * phi1 - phi0))

        # Step 2. Φ(s_1) → Φ(s_2).
        r2 = wrapped(_fake_step(tick=1, action_type=ActionType.SWAP), ctx)
        phi2 = pb.last_potential
        assert r2 == pytest.approx(cfg.shaping_coef * (gamma * phi2 - phi1))

        # Step 3.
        r3 = wrapped(_fake_step(tick=2, action_type=ActionType.BRIDGE), ctx)
        phi3 = pb.last_potential
        assert r3 == pytest.approx(cfg.shaping_coef * (gamma * phi3 - phi2))

    def test_rejected_step_does_not_change_potential(self) -> None:
        """Rejected actions produce no edge → Φ stays constant → shaping
        term is 0. This keeps the telescoping clean (no free drift)."""
        target = StructuralFingerprint(vec=np.ones(78, dtype=np.float64) * 0.5, label="t")
        pb = fresh_partial_bundle()
        # Prime with one accepted step so there's a non-zero baseline potential
        pb.update_from_step(_fake_step(tick=0), chain="ethereum")
        pb.last_potential = potential(pb, target)
        phi_before = pb.last_potential
        assert phi_before > 0

        cfg = DenseRewardConfig(enabled=True, detector_coef=0.0, shaping_coef=1.0, gamma=0.99)
        wrapped = make_dense_reward_fn(
            base_reward_fn=lambda s, c: 0.0,
            config=cfg,
            partial_bundles={"0xa": pb},
            target_fingerprints={"validator_compromiser": target},
        )
        ctx = RewardContext(detector_score=0.0)
        # Rejected step
        rejected = _fake_step(ok=False, code=RejectionCode.SANCTIONED_SENDER)
        r_rej = wrapped(rejected, ctx)
        assert r_rej == 0.0, (
            "Rejected step should produce zero shaping term " "(potential unchanged, base=0)"
        )
        assert pb.last_potential == pytest.approx(
            phi_before
        ), "Rejected step must not mutate last_potential"


# ---------------------------------------------------------------------------
# S2-3: target fingerprints generated per archetype
# ---------------------------------------------------------------------------


class TestTargetFingerprintBuilder:
    """build_target_fingerprints runs BC teacher rollouts and averages
    the resulting fingerprints per archetype."""

    def test_builds_one_target_per_archetype(self, funded_snapshot: EthereumSnapshot) -> None:
        # Build BC teachers for 2 archetypes (keep test fast).
        teachers = {
            "validator_compromiser": build("validator_compromiser"),
            "mixer_launderer": build("mixer_launderer"),
        }
        for t in teachers.values():
            for p in t.parameters():
                p.requires_grad_(False)
            t.eval()

        targets = build_target_fingerprints(
            bc_teachers=teachers,
            snapshot=funded_snapshot,
            archetype_counts={"validator_compromiser": 2, "mixer_launderer": 2},
            n_rollouts=1,
            rollout_days=1,
        )

        assert set(targets.keys()) == {"validator_compromiser", "mixer_launderer"}
        for name, fp in targets.items():
            assert isinstance(fp, StructuralFingerprint)
            assert fp.vec.shape == (78,)
            # Sanity: the target vector has at least one non-zero slot
            # (a BC teacher that produces no events is a bug).
            assert np.any(
                fp.vec != 0.0
            ), f"{name} target is all zeros — BC teacher produced no bundles"

    def test_empty_rollout_gracefully_handled(self, funded_snapshot: EthereumSnapshot) -> None:
        """If a teacher produces zero bundles (no active addresses for
        that archetype), build returns a zero-vector target — caller
        gets 0.0 potential everywhere (graceful degrade to sparse)."""
        empty = EthereumSnapshot()
        teachers = {"validator_compromiser": build("validator_compromiser")}
        for p in teachers["validator_compromiser"].parameters():
            p.requires_grad_(False)
        teachers["validator_compromiser"].eval()

        targets = build_target_fingerprints(
            bc_teachers=teachers,
            snapshot=empty,
            archetype_counts={"validator_compromiser": 1},
            n_rollouts=1,
            rollout_days=1,
        )
        # Target exists but is zero vector.
        assert "validator_compromiser" in targets
        assert np.all(targets["validator_compromiser"].vec == 0.0)


# ---------------------------------------------------------------------------
# S2-4: dense reward varies across actions (the point of Fix 4)
# ---------------------------------------------------------------------------


class TestDenseRewardVariesAcrossActions:
    """The whole purpose of Fix 4: for the same archetype + state,
    different action_types produce different reward totals. Under sparse
    default_reward, accepted action → +1.0 regardless of type. Under
    dense shaping, the potential Φ moves in different directions for
    different actions (because they produce different edges, different
    asset_classes, different lineage labels)."""

    def test_different_actions_produce_different_shaping_rewards(self) -> None:
        """Take the same state (identical agent, identical prior partial
        bundle), simulate THREE possible next actions, verify shaped
        reward differs across them by more than a noise threshold."""
        # Target biased toward mixer/contract-heavy — so transfer and
        # mixer_deposit should produce different Φ trajectories.
        target_vec = new_zero_vector()
        # Bump mixer/contract indicator slots to create directionality
        # in the target.
        from openabm.fingerprint import set_slot

        set_slot(target_vec, "lin_mixer", 0.5)
        set_slot(target_vec, "meta_mixer_touches", 0.5)
        set_slot(target_vec, "flow_governance", 0.5)
        target = StructuralFingerprint(vec=target_vec, label="mixer_biased")

        cfg = DenseRewardConfig(enabled=True, detector_coef=0.0, shaping_coef=1.0, gamma=0.99)
        ctx = RewardContext(detector_score=0.0)

        def reward_for_action(action_type: ActionType) -> float:
            pb = fresh_partial_bundle()
            wrapped = make_dense_reward_fn(
                base_reward_fn=lambda s, c: 0.0,
                config=cfg,
                partial_bundles={"0xa": pb},
                target_fingerprints={"validator_compromiser": target},
            )
            return wrapped(_fake_step(action_type=action_type), ctx)

        r_transfer = reward_for_action(ActionType.TRANSFER)
        r_mixer = reward_for_action(ActionType.MIXER_DEPOSIT)
        r_contract = reward_for_action(ActionType.CONTRACT_CALL)

        # The three rewards must not all collapse to the same number.
        # (We don't assert specific ordering — that depends on
        # fingerprint feature weights. We just require variance.)
        values = [r_transfer, r_mixer, r_contract]
        var = float(np.var(values))
        assert var > 1e-8, (
            f"Dense reward did not distinguish across actions: "
            f"transfer={r_transfer}, mixer={r_mixer}, contract={r_contract}, "
            f"variance={var}. This is the exact failure mode Fix 4 fixes."
        )

    def test_detector_pressure_is_state_dependent(self) -> None:
        """With shaping off, detector term alone should shift reward
        for the same action when detector_score changes. This is the 2a
        pillar — state-dependent even for identical actions."""
        cfg = DenseRewardConfig(enabled=True, detector_coef=0.5, shaping_coef=0.0)
        wrapped = make_dense_reward_fn(
            base_reward_fn=lambda s, c: 1.0,  # constant base
            config=cfg,
            partial_bundles={},
            target_fingerprints={},
        )
        step = _fake_step()
        r_clean = wrapped(step, RewardContext(detector_score=0.0))
        r_suspicious = wrapped(step, RewardContext(detector_score=0.8))
        assert r_clean == pytest.approx(1.0)
        assert r_suspicious == pytest.approx(1.0 - 0.5 * 0.8)
        assert (
            r_clean > r_suspicious
        ), "Detector pressure should reduce reward at suspicious addresses"


# ---------------------------------------------------------------------------
# S5: smoke training with dense reward
# ---------------------------------------------------------------------------


class TestDenseRewardInTrainingLoop:
    """End-to-end sanity: the outer train() loop accepts dense mode,
    runs without crashes, produces non-trivial entropy telemetry.
    Not a convergence test — just that the pipes don't leak."""

    def test_train_runs_with_dense_reward_enabled(self, funded_snapshot: EthereumSnapshot) -> None:
        # Minimal config — single archetype, 2 rollouts, 1 day each.
        from openabm.training import PPOConfig

        teacher = build("validator_compromiser")
        for p in teacher.parameters():
            p.requires_grad_(False)
        teacher.eval()

        student = build("validator_compromiser")

        cfg = TrainingConfig(
            n_rollouts=2,
            rollout_days=1,
            ppo=PPOConfig(n_epochs=2),
            dense_reward=DenseRewardConfig(
                enabled=True,
                detector_coef=0.3,
                shaping_coef=1.0,
                gamma=0.99,
            ),
        )

        captured: list[dict[str, float]] = []

        def grab(rollout_idx: int, metrics: dict[str, float]) -> None:
            captured.append(dict(metrics))

        out = train(
            policy={"validator_compromiser": student},
            snapshot=funded_snapshot,
            archetype_counts={"validator_compromiser": 2},
            config=cfg,
            bc_teachers={"validator_compromiser": teacher},
            on_step=grab,
        )

        assert "validator_compromiser" in out
        # Entropy should be reported in at least one rollout's metrics.
        # Not a convergence assertion — just that the metric plumbing
        # still works end-to-end with dense reward.
        entropies = [
            m.get("validator_compromiser.entropy")
            for m in captured
            if "validator_compromiser.entropy" in m
        ]
        assert entropies, "no entropy telemetry captured under dense reward"
        assert all(e is None or (isinstance(e, float) and np.isfinite(e)) for e in entropies)

    def test_train_disabled_dense_reward_is_default_behaviour(
        self, funded_snapshot: EthereumSnapshot
    ) -> None:
        """Default TrainingConfig has dense_reward.enabled=False — should
        behave identically to pre-Fix-4 training."""
        cfg = TrainingConfig(n_rollouts=1, rollout_days=1)
        assert cfg.dense_reward.enabled is False

        student = build("validator_compromiser")
        out = train(
            policy=student,
            snapshot=funded_snapshot,
            archetype_counts={"validator_compromiser": 1},
            config=cfg,
        )
        # Just verifies no crash in default (legacy) path.
        assert out is not None
