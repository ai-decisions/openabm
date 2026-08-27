"""Unit tests for PPO KL anchor (Fix 2).
Root cause from run #1: with random-initialised policies and no anchor to
the v1 archetype prior, PPO gradient pushes every archetype toward
whichever action gives the highest initial reward — archetype identity
is lost within 20 rollouts (validator_compromiser becomes mixer-heavy,
mixer_launderer becomes contract-call-heavy, etc.).

Fix 2:
    1. Behavioural-cloning init (via agents_v2.bc) replaces random weights.
    2. A frozen BC teacher is passed to ppo_update; the loss gets a
       kl_anchor_coef × KL(teacher ‖ current) penalty.

These tests pin:
    - kl_anchor_coef exposed in PPOConfig (don't silently regress to 0)
    - ppo_update accepts bc_teacher kwarg and reports kl_to_teacher metric
    - Teacher remains frozen across an update — no accidental grad step
    - KL anchor actually shrinks the KL(teacher ‖ student) after updates
      compared to running without it.

No world_state import — tests run in slim-env.
"""

from __future__ import annotations

import numpy as np
import torch

from openabm.agents import StatePack, build
from openabm.agents.bc import action_kl, clone_from_teacher
from openabm.training import PPOConfig, Transition, ppo_update


def _synthetic_state(seed: int, emb_dim: int = 64) -> StatePack:
    rng = np.random.default_rng(seed)
    return StatePack(
        balance_log=float(rng.uniform(5.0, 20.0)),
        neighbour_embedding=tuple(float(x) for x in rng.uniform(-1, 1, emb_dim)),
        detector_signal=float(rng.uniform(0, 1)),
        ofac_status=bool(rng.random() < 0.2),
        time_feature=float(rng.uniform(0, 1)),
        recent_rejections=int(rng.integers(0, 5)),
    )


def _make_transitions(policy, n: int = 32, biased_action: int = 0) -> list[Transition]:
    rng = np.random.default_rng(7)
    trs: list[Transition] = []
    with torch.no_grad():
        for i in range(n):
            st = _synthetic_state(i, policy.config.neighbour_embedding_dim)
            logits, _, _ = policy(st)
            logp = float(torch.log_softmax(logits.squeeze(0), dim=-1)[biased_action].item())
            trs.append(
                Transition(
                    state=st,
                    action_idx=biased_action,
                    log_prob_old=logp,
                    entropy=0.0,
                    reward=float(rng.uniform(0.5, 1.0)),
                    amount_fraction=0.5,
                    amount_logprob_old=0.0,
                    archetype_name=policy.NAME,
                )
            )
    return trs


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


class TestConfigFix2:
    def test_kl_anchor_coef_exposed(self) -> None:
        cfg = PPOConfig()
        assert hasattr(
            cfg, "kl_anchor_coef"
        ), "PPOConfig must expose kl_anchor_coef (Fix 2 contract)"
        assert cfg.kl_anchor_coef > 0.0, (
            f"kl_anchor_coef default {cfg.kl_anchor_coef} is not active; "
            "Fix 2 requires a nonzero default."
        )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


class TestMetricsFix2:
    def test_kl_to_teacher_reported_with_teacher(self) -> None:
        # clone_from_teacher(X, ...) freezes X's requires_grad (it treats
        # X as the teacher). To train the policy in ppo_update we need a
        # fresh-built archetype for the policy itself and a SEPARATE
        # build for the BC teacher base — otherwise we've just frozen
        # our student.
        policy = build("mixer_launderer")
        teacher = clone_from_teacher(build("mixer_launderer"), n_samples=128, n_epochs=5, seed=0)
        trs = _make_transitions(policy, n=8)
        metrics = ppo_update(policy, trs, PPOConfig(n_epochs=1), bc_teacher=teacher)
        assert "kl_to_teacher" in metrics
        assert np.isfinite(metrics["kl_to_teacher"])
        assert metrics["kl_to_teacher"] >= 0.0

    def test_kl_to_teacher_is_zero_without_teacher(self) -> None:
        policy = build("cex_offramp_seeker")
        trs = _make_transitions(policy, n=8)
        metrics = ppo_update(policy, trs, PPOConfig(n_epochs=1))
        assert metrics["kl_to_teacher"] == 0.0


# ---------------------------------------------------------------------------
# Teacher immutability
# ---------------------------------------------------------------------------


class TestTeacherFrozen:
    def test_teacher_weights_unchanged_after_update(self) -> None:
        """The teacher must NOT drift during PPO — its whole purpose is
        to be a fixed anchor. Capture all teacher params before, run an
        update, check bit-identical after."""
        student = build("validator_compromiser")
        teacher = clone_from_teacher(
            build("validator_compromiser"), n_samples=128, n_epochs=5, seed=0
        )
        teacher_snapshot = {n: p.detach().clone() for n, p in teacher.named_parameters()}
        # Freeze as caller would (train() does this for us in the real path,
        # but ppo_update doesn't — explicit here for test isolation).
        for p in teacher.parameters():
            p.requires_grad_(False)

        trs = _make_transitions(student, n=16)
        _ = ppo_update(student, trs, PPOConfig(n_epochs=3), bc_teacher=teacher)

        for n, p in teacher.named_parameters():
            assert torch.allclose(p, teacher_snapshot[n]), (
                f"Teacher param {n} drifted during PPO update — anchor "
                "is broken and KL term is meaningless."
            )


# ---------------------------------------------------------------------------
# Differential effect — with vs without anchor
# ---------------------------------------------------------------------------


class TestAnchorEffect:
    def test_anchor_keeps_student_closer_to_teacher(self) -> None:
        """After identical PPO pressure, the anchored run must leave the
        student closer (in action-distribution KL) to the teacher than
        the un-anchored run. Otherwise Fix 2 is cosmetic.

        We use the SAME synthetic transitions and seed so the only
        difference is presence/absence of the KL term.
        """
        # Two independent students from the same seed.
        student_anchored = build("validator_compromiser")
        student_free = build("validator_compromiser")
        # Align initial weights bit-for-bit so comparison is fair.
        with torch.no_grad():
            for p_a, p_f in zip(student_anchored.parameters(), student_free.parameters(), strict=False):
                p_f.copy_(p_a)

        # Teacher is cloned from a FRESH build (not student_anchored /
        # student_free) so clone_from_teacher's internal freeze doesn't
        # touch the policies we're about to train.
        teacher = clone_from_teacher(
            build("validator_compromiser"), n_samples=256, n_epochs=30, seed=0
        )
        # Explicit freeze — bc.py freezes its teacher arg, but we built
        # this teacher fresh for the test, so freeze manually.
        for p in teacher.parameters():
            p.requires_grad_(False)

        trs = _make_transitions(student_anchored, n=32, biased_action=3)

        cfg_anchored = PPOConfig(n_epochs=2, kl_anchor_coef=0.5)
        cfg_free = PPOConfig(n_epochs=2, kl_anchor_coef=0.0)

        # Same number of update passes on each.
        for _ in range(15):
            ppo_update(student_anchored, trs, cfg_anchored, bc_teacher=teacher)
            ppo_update(student_free, trs, cfg_free)

        # Measure action KL on eval states (not the training states).
        eval_states = [_synthetic_state(1000 + i) for i in range(64)]
        kl_anchored = action_kl(teacher, student_anchored, eval_states)
        kl_free = action_kl(teacher, student_free, eval_states)

        assert kl_anchored < kl_free, (
            f"KL anchor failed: anchored KL={kl_anchored:.4f}, "
            f"free KL={kl_free:.4f}. Anchor should keep student closer to teacher."
        )


# ---------------------------------------------------------------------------
# Numerical sanity
# ---------------------------------------------------------------------------


class TestNumericalSanity:
    def test_no_nan_with_teacher(self) -> None:
        policy = build("evolving_mixer")
        teacher = clone_from_teacher(build("evolving_mixer"), n_samples=64, n_epochs=5, seed=0)
        for p in teacher.parameters():
            p.requires_grad_(False)
        trs = _make_transitions(policy, n=16)
        metrics = ppo_update(policy, trs, PPOConfig(n_epochs=2), bc_teacher=teacher)
        for k, v in metrics.items():
            if isinstance(v, int | float):
                assert np.isfinite(v), f"Metric {k}={v} not finite"
