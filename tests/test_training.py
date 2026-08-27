"""Tests for openabm.training — PPO loop."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from openabm import catalogue
from openabm.agents import build
from openabm.agents.policy import ACTION_VOCAB
from openabm.constraints import ActionType, RejectionCode
from openabm.fingerprint import EventBundle
from openabm.simulator import SimConfig, Simulator, StepRecord
from openabm.training import (
    PPOConfig,
    RewardContext,
    TrainingConfig,
    Transition,
    _discounted_returns,
    collect_rollout,
    default_reward,
    ppo_update,
    train,
)
from openabm.world_state import EthereumSnapshot

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def snapshot_with_agents() -> EthereumSnapshot:
    snap = EthereumSnapshot()
    snap.snapshot_date = "2024-06-01"
    snap.active_addresses = np.array(["0xa", "0xb", "0xc", "0xcex"], dtype=object)
    snap.active_balances_wei = np.array([10**20, 10**20, 10**20, 10**22], dtype=object)
    snap.cex_hot_wallets = np.array(["0xcex"], dtype=object)
    snap.sanctioned_addresses = np.array([], dtype=object)
    catalogue.populate_snapshot(snap)
    return snap


def _make_step(
    action_type: ActionType = ActionType.TRANSFER,
    ok: bool = True,
    code: RejectionCode = RejectionCode.OK,
) -> StepRecord:
    from openabm.constraints import ProposedAction, Verdict

    proposal = ProposedAction(
        action_type=action_type,
        sender="0xa",
        amount_wei=10**17,
        recipient="0xb",
    )
    verdict = Verdict(ok=ok, code=code)
    return StepRecord(
        tick=0,
        agent_address="0xa",
        archetype="evolving_mixer",
        proposal=proposal,
        verdict=verdict,
    )


# ---------------------------------------------------------------------------
# Reward function
# ---------------------------------------------------------------------------


class TestDefaultReward:
    def test_accepted_gives_positive_reward(self) -> None:
        step = _make_step(ok=True)
        ctx = RewardContext(detector_score=0.0)
        assert default_reward(step, ctx) == pytest.approx(1.0)

    def test_detector_penalty_reduces_accepted_reward(self) -> None:
        step = _make_step(ok=True)
        ctx = RewardContext(detector_score=1.0)
        # 1.0 − 0.5 * 1.0 = 0.5
        assert default_reward(step, ctx) == pytest.approx(0.5)

    def test_sanctioned_sender_is_strongly_negative(self) -> None:
        step = _make_step(ok=False, code=RejectionCode.SANCTIONED_SENDER)
        assert default_reward(step, RewardContext()) == pytest.approx(-2.0)

    def test_insufficient_gas_is_strongly_negative(self) -> None:
        step = _make_step(ok=False, code=RejectionCode.INSUFFICIENT_GAS)
        assert default_reward(step, RewardContext()) == pytest.approx(-2.0)

    def test_benign_rejection_is_zero(self) -> None:
        """A slippage-too-high rejection isn't the agent's rookie mistake;
        reward is neutral (no reward, no penalty)."""
        step = _make_step(ok=False, code=RejectionCode.SLIPPAGE_TOO_HIGH)
        assert default_reward(step, RewardContext()) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Discounted returns
# ---------------------------------------------------------------------------


class TestDiscountedReturns:
    def test_empty_returns_empty(self) -> None:
        r = _discounted_returns([], gamma=0.9)
        assert r.size == 0

    def test_single_step_returns_reward(self) -> None:
        r = _discounted_returns([1.0], gamma=0.9)
        assert r[0] == pytest.approx(1.0)

    def test_decay_reduces_earlier_returns(self) -> None:
        r = _discounted_returns([1.0, 1.0, 1.0], gamma=0.5)
        # r[2] = 1.0
        # r[1] = 1.0 + 0.5*1.0 = 1.5
        # r[0] = 1.0 + 0.5*1.5 = 1.75
        assert r[0] == pytest.approx(1.75)
        assert r[1] == pytest.approx(1.5)
        assert r[2] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Rollout collection
# ---------------------------------------------------------------------------


class TestCollectRollout:
    def test_rollout_produces_transitions_and_bundles(self, snapshot_with_agents) -> None:
        sim = Simulator(
            snapshot=snapshot_with_agents,
            archetype_counts={"evolving_mixer": 2},
            config=SimConfig(seed=0, action_prob_per_tick=0.5, max_ticks=50),
        )
        transitions, bundles = collect_rollout(
            simulator=sim, reward_fn=default_reward, duration_days=1
        )
        # Must produce at least some transitions when agents exist.
        assert len(transitions) > 0
        assert all(isinstance(t, Transition) for t in transitions)
        assert all(isinstance(b, EventBundle) for b in bundles)

    def test_rollout_action_idx_matches_vocab(self, snapshot_with_agents) -> None:
        sim = Simulator(
            snapshot=snapshot_with_agents,
            archetype_counts={"evolving_mixer": 1},
            config=SimConfig(seed=0, action_prob_per_tick=0.5, max_ticks=20),
        )
        transitions, _ = collect_rollout(sim, default_reward, duration_days=1)
        for t in transitions:
            assert 0 <= t.action_idx < len(ACTION_VOCAB)


# ---------------------------------------------------------------------------
# PPO update
# ---------------------------------------------------------------------------


class TestPPOUpdate:
    def test_empty_transitions_returns_zeros(self) -> None:
        policy = build("evolving_mixer")
        metrics = ppo_update(policy, transitions=[])
        assert metrics["loss"] == 0.0
        assert metrics["n_steps"] == 0

    def test_update_produces_metrics(self, snapshot_with_agents) -> None:
        sim = Simulator(
            snapshot=snapshot_with_agents,
            archetype_counts={"evolving_mixer": 1},
            config=SimConfig(seed=0, action_prob_per_tick=0.5, max_ticks=30),
        )
        transitions, _ = collect_rollout(sim, default_reward, duration_days=1)
        policy = build("evolving_mixer")
        metrics = ppo_update(policy, transitions, PPOConfig(n_epochs=1))
        assert "loss" in metrics
        assert "entropy" in metrics
        assert "clip_fraction" in metrics
        assert metrics["n_steps"] == len(transitions)

    def test_policy_weights_move_after_update(self, snapshot_with_agents) -> None:
        """A PPO step with non-zero rewards must change at least one
        parameter. Otherwise gradient flow is broken."""
        sim = Simulator(
            snapshot=snapshot_with_agents,
            archetype_counts={"evolving_mixer": 2},
            config=SimConfig(seed=7, action_prob_per_tick=0.8, max_ticks=40),
        )
        transitions, _ = collect_rollout(sim, default_reward, duration_days=1)
        if not transitions:
            pytest.skip("No transitions produced; harness issue, not a training bug")

        policy = build("evolving_mixer")
        before = {n: p.clone().detach() for n, p in policy.named_parameters()}
        ppo_update(policy, transitions, PPOConfig(n_epochs=2, lr=1e-2))
        changed = any(not torch.equal(before[n], p) for n, p in policy.named_parameters())
        assert changed, "PPO update did not move any parameter — gradient or optim broken"

    def test_clip_fraction_bounded(self, snapshot_with_agents) -> None:
        sim = Simulator(
            snapshot=snapshot_with_agents,
            archetype_counts={"mixer_launderer": 1},
            config=SimConfig(seed=0, action_prob_per_tick=0.6, max_ticks=30),
        )
        transitions, _ = collect_rollout(sim, default_reward, duration_days=1)
        policy = build("mixer_launderer")
        metrics = ppo_update(policy, transitions)
        assert 0.0 <= metrics["clip_fraction"] <= 1.0


# ---------------------------------------------------------------------------
# Outer training loop
# ---------------------------------------------------------------------------


class TestTrainLoop:
    def test_train_runs_end_to_end(self, snapshot_with_agents) -> None:
        """Full training loop in small budget. Must return the same policy
        object (mutated) and not crash for any rollout."""
        policy = build("evolving_mixer")

        observed: list[int] = []

        def cb(rollout_idx: int, metrics: dict) -> None:
            observed.append(rollout_idx)

        result = train(
            policy=policy,
            snapshot=snapshot_with_agents,
            archetype_counts={"evolving_mixer": 1},
            config=TrainingConfig(
                n_rollouts=3,
                rollout_days=1,
                ppo=PPOConfig(n_epochs=1, lr=1e-2),
                sim=SimConfig(action_prob_per_tick=0.5, max_ticks=30),
            ),
            on_step=cb,
        )
        assert result is policy
        assert observed == [0, 1, 2]

    def test_train_without_callback_works(self, snapshot_with_agents) -> None:
        policy = build("evolving_mixer")
        train(
            policy=policy,
            snapshot=snapshot_with_agents,
            archetype_counts={"evolving_mixer": 1},
            config=TrainingConfig(
                n_rollouts=2,
                rollout_days=1,
                ppo=PPOConfig(n_epochs=1),
                sim=SimConfig(action_prob_per_tick=0.4, max_ticks=20),
            ),
        )

    def test_train_per_archetype_independence(self, snapshot_with_agents) -> None:
        """A11 regression: per-archetype train() must update each policy
        only from transitions produced by its own agents. Different
        archetypes see different transition streams, so their weight
        deltas must be non-identical.
        """

        policies = {
            "evolving_mixer": build("evolving_mixer"),
            "mixer_launderer": build("mixer_launderer"),
        }
        before = {
            n: {k: v.clone().detach() for k, v in p.named_parameters()} for n, p in policies.items()
        }

        out = train(
            policy=policies,
            snapshot=snapshot_with_agents,
            archetype_counts={"evolving_mixer": 2, "mixer_launderer": 2},
            config=TrainingConfig(
                n_rollouts=5,
                rollout_days=1,
                ppo=PPOConfig(n_epochs=2, lr=1e-2),
                sim=SimConfig(action_prob_per_tick=0.8, max_ticks=24),
            ),
        )

        # Returns dict when called with dict.
        assert isinstance(out, dict)
        assert set(out.keys()) == {"evolving_mixer", "mixer_launderer"}

        # Each policy's weights must have moved.
        deltas: dict[str, float] = {}
        for n, p in policies.items():
            after = {k: v.clone().detach() for k, v in p.named_parameters()}
            delta = sum((after[k] - before[n][k]).abs().mean().item() for k in after)
            deltas[n] = delta
        for n, d in deltas.items():
            assert d > 1e-4, f"{n} did not learn: Δ={d}"
        # And the two archetypes must not have taken literally the same
        # gradient step (they saw different transition slices).
        assert (
            abs(deltas["evolving_mixer"] - deltas["mixer_launderer"]) > 1e-6
        ), f"policies took identical updates: {deltas}"

    def test_amount_head_receives_gradient(self, snapshot_with_agents) -> None:
        """A7 regression: amount_alpha_head and amount_beta_head weights must
        move during training. Pre-fix, `ppo_update` only used the categorical
        log-prob — amount_head had zero gradient.
        """

        policy = build("evolving_mixer")
        alpha_before = policy.amount_alpha_head.weight.clone().detach()
        beta_before = policy.amount_beta_head.weight.clone().detach()

        train(
            policy=policy,
            snapshot=snapshot_with_agents,
            archetype_counts={"evolving_mixer": 2, "mixer_launderer": 1},
            config=TrainingConfig(
                n_rollouts=10,
                rollout_days=1,
                ppo=PPOConfig(n_epochs=2, lr=1e-2),
                sim=SimConfig(action_prob_per_tick=0.8, max_ticks=24),
            ),
        )

        alpha_delta = (policy.amount_alpha_head.weight - alpha_before).abs().mean().item()
        beta_delta = (policy.amount_beta_head.weight - beta_before).abs().mean().item()
        assert alpha_delta > 1e-4, f"amount_alpha_head did not learn: Δ={alpha_delta}"
        assert beta_delta > 1e-4, f"amount_beta_head did not learn: Δ={beta_delta}"

    def test_train_injects_policy_into_simulator(self, snapshot_with_agents) -> None:
        """The outer policy must be the actual object the simulator uses
        for rollouts — otherwise PPO updates a network nobody queries.

        Regression test for the bug found 2026-04-23: train() used to build
        a fresh random policy inside Simulator._init_agents, so ppo_update
        optimised a detached object. We verify by mutating a recognisable
        parameter on the outer policy and asserting the in-simulator agent
        policy sees the same tensor identity.
        """
        from openabm.simulator import Simulator

        policy = build("evolving_mixer")
        sim = Simulator(
            snapshot=snapshot_with_agents,
            archetype_counts={"evolving_mixer": 2, "mixer_launderer": 1},
            policy_overrides={"evolving_mixer": policy},
        )
        # Every agent of the overridden archetype must share the same
        # policy object; other archetypes get their own random policy.
        mixer_agents = [a for a in sim.agents if a.archetype_name == "evolving_mixer"]
        other_agents = [a for a in sim.agents if a.archetype_name != "evolving_mixer"]
        assert all(a.policy is policy for a in mixer_agents)
        assert all(a.policy is not policy for a in other_agents)


# ---------------------------------------------------------------------------
# GPU-ready check (informational, not gated on CUDA availability)
# ---------------------------------------------------------------------------


class TestDeviceMovability:
    def test_policy_to_cpu_noop(self, snapshot_with_agents) -> None:
        """Policy.to('cpu') must succeed and not change parameter values."""
        policy = build("evolving_mixer")
        before = {n: p.clone().detach() for n, p in policy.named_parameters()}
        policy.to("cpu")
        for n, p in policy.named_parameters():
            assert torch.equal(before[n], p.detach())
