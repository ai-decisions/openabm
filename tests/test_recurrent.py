"""Tests for the recurrent (GRU) policy path.

Covers the R4b construction requirements:
    - separate actor/critic GRUs (architecture assertions)
    - input = obs + prev_action one-hot (wiring proof: different prev
      action → different logits at the same observation)
    - hidden state carries information across steps and resets per episode
    - BC pretrain reaches KL(teacher ‖ student) < 0.1 (run #7 parity)
    - simulator integration: real embeddings + detector signal land in
      the recorded StatePack; recurrent sampling round-trips
    - recurrent PPO: adversarial conditions included (empty trajectories,
      reward gradient actually moves weights, chunked BPTT beyond
      context_len)
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from openabm import catalogue
from openabm.agents import build
from openabm.agents.bc import generate_training_states
from openabm.agents.policy import ACTION_VOCAB
from openabm.agents.recurrent import (
    RecurrentPolicyConfig,
    RecurrentPolicyNet,
    bc_pretrain_recurrent,
    build_recurrent,
    recurrent_action_kl,
)
from openabm.simulator import SimConfig, Simulator
from openabm.training_recurrent import (
    RecurrentPPOConfig,
    RecurrentTrainingConfig,
    collect_recurrent_rollout,
    ppo_update_recurrent,
    train_recurrent,
)
from openabm.world_state import EthereumSnapshot

EMB_DIM = RecurrentPolicyConfig().neighbour_embedding_dim


def _state(emb_val: float = 0.0, balance_log: float = 10.0):
    from openabm.agents.policy import StatePack

    return StatePack(
        balance_log=balance_log,
        neighbour_embedding=tuple(emb_val for _ in range(EMB_DIM)),
        detector_signal=0.2,
        ofac_status=False,
        time_feature=0.5,
        recent_rejections=0,
    )


@pytest.fixture
def snapshot() -> EthereumSnapshot:
    snap = EthereumSnapshot()
    snap.snapshot_date = "2024-06-01"
    snap.active_addresses = np.array(["0xa", "0xb", "0xc", "0xcex", "0xd"], dtype=object)
    snap.active_balances_wei = np.array([10**20, 10**20, 10**20, 10**22, 10**20], dtype=object)
    snap.cex_hot_wallets = np.array(["0xcex"], dtype=object)
    snap.sanctioned_addresses = np.array([], dtype=object)
    catalogue.populate_snapshot(snap)
    return snap


# ---------------------------------------------------------------------------
# Architecture
# ---------------------------------------------------------------------------


class TestRecurrentPolicyNet:
    def test_separate_actor_and_critic_grus(self) -> None:
        pol = build_recurrent("evolving_mixer")
        assert pol.actor_gru is not pol.critic_gru
        # Mutating one must not touch the other (no weight sharing).
        with torch.no_grad():
            pol.actor_gru.weight_ih_l0.add_(1.0)
        assert not torch.equal(pol.actor_gru.weight_ih_l0, pol.critic_gru.weight_ih_l0)

    def test_prev_action_changes_logits(self) -> None:
        """R4b №1: GRU input carries prev_action — same obs, different
        previous action must produce different logits."""
        pol = build_recurrent("evolving_mixer")
        st = _state()
        p0, _ = pol.sample_step(st, hidden=None, prev_action_idx=0)
        obs = pol.encode_state(st).view(1, 1, -1)
        logits_a = pol.forward_sequence(obs, pol.prev_action_onehot(0).view(1, 1, -1))[0]
        logits_b = pol.forward_sequence(obs, pol.prev_action_onehot(3).view(1, 1, -1))[0]
        assert not torch.allclose(logits_a, logits_b)
        assert p0.action_type_idx in range(len(ACTION_VOCAB))

    def test_hidden_state_carries_history(self) -> None:
        """Same observation at t=2 gives different logits depending on
        what was observed at t=1 — the memory the argmax fix needs."""
        pol = build_recurrent("evolving_mixer")
        st_same = _state(emb_val=0.1)
        seq_a = torch.stack([pol.encode_state(_state(emb_val=0.9)), pol.encode_state(st_same)])
        seq_b = torch.stack([pol.encode_state(_state(emb_val=-0.9)), pol.encode_state(st_same)])
        prev = torch.zeros((2, len(ACTION_VOCAB)))
        logits_a = pol.forward_sequence(seq_a.unsqueeze(0), prev.unsqueeze(0))[0]
        logits_b = pol.forward_sequence(seq_b.unsqueeze(0), prev.unsqueeze(0))[0]
        # First-step inputs differ → fine; the assertion is about step 2.
        assert not torch.allclose(logits_a[0, 1], logits_b[0, 1])

    def test_initial_hidden_is_zero_and_episode_reset(self) -> None:
        pol = build_recurrent("mixer_launderer")
        h_a, h_c = pol.initial_hidden()
        assert float(h_a.abs().sum()) == 0.0 and float(h_c.abs().sum()) == 0.0
        # Two fresh episodes from the same state must produce identical
        # step-1 logits (reset-by-done), regardless of a prior episode.
        st = _state()
        _p1, hidden = pol.sample_step(st, hidden=None, prev_action_idx=-1)
        obs = pol.encode_state(st).view(1, 1, -1)
        prev = pol.prev_action_onehot(-1).view(1, 1, -1)
        fresh_1 = pol.forward_sequence(obs, prev, None)[0]
        fresh_2 = pol.forward_sequence(obs, prev, None)[0]
        carried = pol.forward_sequence(obs, prev, hidden)[0]
        assert torch.allclose(fresh_1, fresh_2)
        assert not torch.allclose(fresh_1, carried)

    def test_action_bias_prior_applied(self) -> None:
        """Archetype prior survives into the recurrent family: the
        mixer-biased archetype must start mixer-heavy vs uniform."""
        mixer = build_recurrent("mixer_launderer")
        uniform = build_recurrent("evolving_mixer")
        st = _state()
        obs_m = mixer.encode_state(st).view(1, 1, -1)
        obs_u = uniform.encode_state(st).view(1, 1, -1)
        prev_m = mixer.prev_action_onehot(-1).view(1, 1, -1)
        logits_m = mixer.forward_sequence(obs_m, prev_m)[0].squeeze()
        logits_u = uniform.forward_sequence(obs_u, prev_m)[0].squeeze()
        mixer_idx = ACTION_VOCAB.index("mixer_deposit")
        assert (logits_m[mixer_idx] - logits_m.mean()) > (
            logits_u[mixer_idx] - logits_u.mean()
        ) + 0.5

    def test_forward_sequence_shapes_and_value_head(self) -> None:
        pol = build_recurrent("cex_offramp_seeker")
        b, t = 3, 5
        obs = torch.randn(b, t, 5 + EMB_DIM)
        prev = torch.zeros(b, t, len(ACTION_VOCAB))
        logits, alpha, beta, values, (h_a, h_c) = pol.forward_sequence(obs, prev)
        assert logits.shape == (b, t, len(ACTION_VOCAB))
        assert alpha.shape == (b, t, 1) and beta.shape == (b, t, 1)
        assert torch.all(alpha >= 1.0) and torch.all(beta >= 1.0)
        assert values.shape == (b, t)
        assert h_a.shape == (1, b, pol.config.hidden_dim)
        assert h_c.shape == (1, b, pol.config.hidden_dim)

    def test_sample_step_contract(self) -> None:
        pol = build_recurrent("validator_compromiser")
        proposal, hidden = pol.sample_step(_state())
        assert 0 <= proposal.action_type_idx < len(ACTION_VOCAB)
        assert 0.0 < proposal.amount_fraction < 1.0
        assert np.isfinite(proposal.log_prob) and np.isfinite(proposal.amount_logprob)
        assert proposal.entropy > 0.0
        assert hidden[0].shape == (1, 1, pol.config.hidden_dim)

    def test_embedding_dim_mismatch_raises(self) -> None:
        pol = build_recurrent("evolving_mixer")
        from openabm.agents.policy import StatePack

        bad = StatePack(
            balance_log=1.0,
            neighbour_embedding=(0.0,) * (EMB_DIM + 1),
            detector_signal=0.0,
            ofac_status=False,
            time_feature=0.0,
            recent_rejections=0,
        )
        with pytest.raises(ValueError, match="neighbour_embedding dim"):
            pol.encode_state(bad)

    def test_unknown_archetype_raises(self) -> None:
        with pytest.raises(KeyError):
            build_recurrent("nonexistent_archetype")


# ---------------------------------------------------------------------------
# Behavioural cloning
# ---------------------------------------------------------------------------


class TestBCRecurrent:
    def test_bc_pretrain_reaches_kl_floor(self) -> None:
        """Run #7 parity: KL(teacher ‖ student) < 0.1 on held-out states."""
        teacher = build("mixer_launderer")
        student = build_recurrent("mixer_launderer", RecurrentPolicyConfig(seed=7))
        held_out = generate_training_states(128, seed=999, emb_dim=EMB_DIM)
        kl_before = recurrent_action_kl(teacher, student, held_out)
        bc_pretrain_recurrent(student, teacher, n_samples=256, n_epochs=60, seed=0)
        kl_after = recurrent_action_kl(teacher, student, held_out)
        assert kl_after < 0.1, f"BC failed: KL {kl_before:.3f} → {kl_after:.3f}"
        assert kl_after < kl_before


# ---------------------------------------------------------------------------
# Simulator integration (recorded-observation fix)
# ---------------------------------------------------------------------------


class TestSimulatorObservations:
    def test_embedding_provider_lands_in_recorded_state(self, snapshot) -> None:
        marker = tuple(float(i) / 100.0 for i in range(EMB_DIM))

        def provider(addr: str):
            return np.array(marker, dtype=np.float32) if addr == "0xa" else None

        sim = Simulator(
            snapshot=snapshot,
            archetype_counts={"evolving_mixer": 2},
            config=SimConfig(seed=0, action_prob_per_tick=1.0, max_ticks=3),
            embedding_provider=provider,
            detector_scorer=lambda addr: 0.7 if addr == "0xa" else 0.1,
        )
        assert sim.embedding_hits == 1
        assert sim.embedding_misses == 1
        sim.run(duration_days=1)
        states_a = [r.state for r in sim.step_log() if r.agent_address == "0xa"]
        states_b = [r.state for r in sim.step_log() if r.agent_address == "0xb"]
        assert states_a and states_b
        assert states_a[0].neighbour_embedding == pytest.approx(marker)
        assert states_a[0].detector_signal == pytest.approx(0.7)
        # Miss → zero fallback, not garbage.
        assert all(v == 0.0 for v in states_b[0].neighbour_embedding)
        assert states_b[0].detector_signal == pytest.approx(0.1)

    def test_wrong_embedding_dim_fails_loudly(self, snapshot) -> None:
        with pytest.raises(ValueError, match="embedding_provider returned dim"):
            Simulator(
                snapshot=snapshot,
                archetype_counts={"evolving_mixer": 1},
                embedding_provider=lambda addr: np.zeros(3, dtype=np.float32),
            )

    def test_recurrent_policy_runs_in_simulator(self, snapshot) -> None:
        pol = build_recurrent("evolving_mixer")
        sim = Simulator(
            snapshot=snapshot,
            archetype_counts={"evolving_mixer": 2},
            config=SimConfig(seed=1, action_prob_per_tick=0.8, max_ticks=24),
            policy_overrides={"evolving_mixer": pol},
        )
        sim.run(duration_days=1)
        assert len(sim.step_log()) > 0
        # Hidden state was created and prev_action tracked per agent.
        acted_ids = {r.agent_id for r in sim.step_log()}
        for agent_id, agent in enumerate(sim.agents):
            if agent_id in acted_ids:
                assert agent.policy_state is not None
                assert agent.prev_action_idx >= 0

    def test_step_records_carry_state_and_agent_id(self, snapshot) -> None:
        sim = Simulator(
            snapshot=snapshot,
            archetype_counts={"validator_compromiser": 2},
            config=SimConfig(seed=2, action_prob_per_tick=0.8, max_ticks=12),
        )
        sim.run(duration_days=1)
        for rec in sim.step_log():
            assert rec.state is not None
            assert rec.agent_id in (0, 1)
            # Recorded state must reflect the acting agent's balance, not a
            # fabricated zero (the old collect_rollout defect).
            assert rec.state.balance_log > 0.0


# ---------------------------------------------------------------------------
# Recurrent PPO
# ---------------------------------------------------------------------------


class TestRecurrentPPO:
    def _rollout(self, snapshot, pol, seed=0, days=2):
        sim = Simulator(
            snapshot=snapshot,
            archetype_counts={"evolving_mixer": 3},
            config=SimConfig(seed=seed, action_prob_per_tick=0.5, max_ticks=days * 24),
            policy_overrides={"evolving_mixer": pol},
        )
        from openabm.training import default_reward

        return collect_recurrent_rollout(sim, default_reward, duration_days=days)

    def test_collect_groups_ordered_trajectories(self, snapshot) -> None:
        pol = build_recurrent("evolving_mixer")
        trajectories, _bundles = self._rollout(snapshot, pol)
        assert trajectories
        for traj in trajectories:
            assert traj.steps[0].prev_action_idx == -1
            for prev_step, step in zip(traj.steps, traj.steps[1:], strict=False):
                assert step.prev_action_idx == prev_step.action_idx

    def test_ppo_update_moves_weights_and_reports_metrics(self, snapshot) -> None:
        pol = build_recurrent("evolving_mixer")
        trajectories, _ = self._rollout(snapshot, pol)
        before = [p.detach().clone() for p in pol.parameters()]
        m = ppo_update_recurrent(pol, trajectories, RecurrentPPOConfig(n_epochs=2))
        assert m["n_steps"] > 0
        for key in ("loss", "entropy", "value_loss", "clip_fraction"):
            assert np.isfinite(m[key]), f"{key} not finite: {m[key]}"
        assert m["entropy"] > 0.0
        changed = any(not torch.equal(b, a) for b, a in zip(before, pol.parameters(), strict=False))
        assert changed, "PPO update did not change any parameter"

    def test_ppo_update_empty_trajectories_is_noop(self) -> None:
        pol = build_recurrent("evolving_mixer")
        m = ppo_update_recurrent(pol, [], RecurrentPPOConfig())
        assert m["n_steps"] == 0

    def test_chunked_bptt_beyond_context_len(self, snapshot) -> None:
        """Adversarial: trajectory longer than context_len must still train
        (hidden detached at chunk boundaries, values flow forward)."""
        pol = build_recurrent("evolving_mixer")
        trajectories, _ = self._rollout(snapshot, pol, seed=3, days=5)
        longest = max(len(t.steps) for t in trajectories)
        cfg = RecurrentPPOConfig(n_epochs=1, context_len=max(2, longest // 3))
        m = ppo_update_recurrent(pol, trajectories, cfg)
        assert m["n_steps"] > 0 and np.isfinite(m["loss"])

    def test_kl_anchor_reported_with_teacher(self, snapshot) -> None:
        pol = build_recurrent("evolving_mixer")
        teacher = build("evolving_mixer")
        trajectories, _ = self._rollout(snapshot, pol, seed=4)
        m = ppo_update_recurrent(
            pol, trajectories, RecurrentPPOConfig(n_epochs=1), bc_teacher=teacher
        )
        assert m["kl_to_teacher"] >= 0.0

    def test_train_recurrent_end_to_end(self, snapshot) -> None:
        policies = {"evolving_mixer": build_recurrent("evolving_mixer")}
        seen: list[dict] = []
        out = train_recurrent(
            policies,
            snapshot,
            archetype_counts={"evolving_mixer": 2},
            config=RecurrentTrainingConfig(
                n_rollouts=2,
                rollout_days=1,
                sim=SimConfig(seed=0, action_prob_per_tick=0.5, max_ticks=24),
            ),
            detector_scorer=lambda addr: 0.3,
            embedding_provider=lambda addr: np.full(EMB_DIM, 0.05, dtype=np.float32),
            on_step=lambda i, m: seen.append(m),
        )
        assert out is policies
        assert len(seen) == 2
        assert "evolving_mixer.entropy" in seen[-1]
        assert seen[-1]["embedding_misses"] == 0.0


# ---------------------------------------------------------------------------
# Backward compatibility — feed-forward path untouched
# ---------------------------------------------------------------------------


class TestFeedForwardUnchanged:
    def test_ff_policy_has_no_recurrent_flag(self) -> None:
        pol = build("evolving_mixer")
        assert not getattr(pol, "RECURRENT", False)

    def test_ff_simulator_run_still_works(self, snapshot) -> None:
        sim = Simulator(
            snapshot=snapshot,
            archetype_counts={"mixer_launderer": 2},
            config=SimConfig(seed=5, action_prob_per_tick=0.5, max_ticks=24),
        )
        bundles = sim.run(duration_days=1)
        assert isinstance(bundles, list)
        assert RecurrentPolicyNet.RECURRENT is True
