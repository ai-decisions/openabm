"""Tests for openabm.agents — parametrized policy networks.

Phase 2 skeleton tests:
- PolicyNet constructs and forwards without crash
- All archetypes exist, differ in init bias
- Sample returns well-formed ActionProposal
- Gradient flow works (required for the training loop)
- Parameter counts are sane for the co-evolution budget
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from openabm.agents import (
    ActionProposal,
    AgentArchetype,
    PolicyConfig,
    PolicyNet,
    StatePack,
    build,
    list_archetypes,
)
from openabm.agents.policy import ACTION_VOCAB


@pytest.fixture
def default_state() -> StatePack:
    return StatePack(
        balance_log=10.0,
        neighbour_embedding=tuple(0.0 for _ in range(64)),
        detector_signal=0.2,
        ofac_status=False,
        time_feature=0.5,
        recent_rejections=0,
    )


class TestPolicyNetBasics:
    def test_forward_returns_logits_alpha_beta(self, default_state: StatePack) -> None:
        """A7: forward returns (action_logits, α, β) — Beta-parametrised amount."""
        net = PolicyNet()
        logits, alpha, beta = net(default_state)
        assert logits.shape == (1, len(ACTION_VOCAB))
        assert alpha.shape == (1, 1)
        assert beta.shape == (1, 1)
        # Softplus floor keeps both ≥ 1 (Beta(1, 1) = Uniform).
        assert float(alpha.min()) >= 1.0
        assert float(beta.min()) >= 1.0

    def test_sample_returns_action_proposal(self, default_state: StatePack) -> None:
        net = PolicyNet(PolicyConfig(seed=42))
        proposal = net.sample(default_state)
        assert isinstance(proposal, ActionProposal)
        assert 0 <= proposal.action_type_idx < len(ACTION_VOCAB)
        assert 0.0 <= proposal.amount_fraction <= 1.0

    def test_param_count_under_100k(self) -> None:
        """Small-model budget sanity — keeps co-evolution cheap."""
        n = PolicyNet().n_parameters()
        assert n < 100_000, f"policy has {n} params, exceeds 100K budget"

    def test_sampled_log_prob_matches_dist(self, default_state: StatePack) -> None:
        """log_prob returned by sample() should match the categorical's own
        log-prob — wiring check for later PPO loss."""
        net = PolicyNet(PolicyConfig(seed=0))
        proposal = net.sample(default_state)
        logits, _alpha, _beta = net(default_state)
        probs = torch.softmax(logits.squeeze(), dim=-1)
        expected = float(torch.log(probs[proposal.action_type_idx] + 1e-12).item())
        assert abs(proposal.log_prob - expected) < 1e-5


class TestStatePackValidation:
    def test_wrong_embedding_dim_raises(self, default_state: StatePack) -> None:
        net = PolicyNet()  # expects 64-dim
        bad = StatePack(
            balance_log=1.0,
            neighbour_embedding=(0.0, 0.0),  # too short
            detector_signal=0.0,
            ofac_status=False,
            time_feature=0.0,
            recent_rejections=0,
        )
        with pytest.raises(ValueError, match="neighbour_embedding dim"):
            net(bad)

    def test_post_init_rejects_non_numeric_embedding(self) -> None:
        with pytest.raises(TypeError):
            StatePack(
                balance_log=1.0,
                neighbour_embedding=("nope",),  # type: ignore[arg-type]
                detector_signal=0.0,
                ofac_status=False,
                time_feature=0.0,
                recent_rejections=0,
            )


class TestArchetypes:
    def test_all_archetypes_registered(self) -> None:
        names = list_archetypes()
        # Eight archetypes from the Phase 2 contract.
        expected = {
            "validator_compromiser",
            "infrastructure_compromiser",
            "entity_lineage_evader",
            "regulatory_arbitrageur",
            "mixer_launderer",
            "cex_offramp_seeker",
            "evolving_mixer",
            "ai_agent_coordinator",
        }
        assert set(names) == expected

    def test_build_returns_correct_type(self) -> None:
        agent = build("validator_compromiser")
        assert isinstance(agent, AgentArchetype)
        assert agent.NAME == "validator_compromiser"

    def test_build_unknown_raises(self) -> None:
        with pytest.raises(KeyError):
            build("unknown_archetype")

    def test_different_archetypes_prefer_different_actions(self, default_state: StatePack) -> None:
        """Bias should shift the most-likely action index across archetypes.
        Not a strict mapping — sampling is stochastic — but the ARGMAX of
        logits should correspond to the archetype's biased slot."""
        transfer_idx = ACTION_VOCAB.index("transfer")
        mixer_idx = ACTION_VOCAB.index("mixer_deposit")

        vc = build("validator_compromiser")
        ml = build("mixer_launderer")
        vc_logits, _a, _b = vc(default_state)
        ml_logits, _a, _b = ml(default_state)
        vc_top = int(torch.argmax(vc_logits.squeeze()).item())
        ml_top = int(torch.argmax(ml_logits.squeeze()).item())
        assert vc_top == transfer_idx
        assert ml_top == mixer_idx

    def test_repr_includes_name_and_params(self) -> None:
        agent = build("evolving_mixer")
        assert "evolving_mixer" in repr(agent)
        assert "params=" in repr(agent)


class TestGradientFlow:
    def test_backward_pass_non_zero_grads(self, default_state: StatePack) -> None:
        """The PPO loop depends on well-formed gradients. A naive
        policy-gradient-style loss must produce non-zero grads on every
        parameter (including both α and β heads from A7)."""
        net = PolicyNet(PolicyConfig(seed=7))
        logits, alpha, beta = net(default_state)

        # Surrogate loss: maximise prob of action 0 AND push α up, β down
        # so gradients flow into both amount heads.
        logp = torch.log_softmax(logits, dim=-1)[0, 0]
        loss = -logp - alpha.mean() + beta.mean()
        loss.backward()

        # Every parameter must have a gradient tensor and at least one
        # non-zero element.
        for name, p in net.named_parameters():
            assert p.grad is not None, f"no grad on {name}"
            assert torch.any(p.grad != 0.0), f"zero grad on {name}"


class TestDeterminism:
    def test_same_seed_same_init(self) -> None:
        """Two PolicyNets with the same seed must have identical initial
        weights — required for reproducibility in calibration."""
        a = PolicyNet(PolicyConfig(seed=123))
        b = PolicyNet(PolicyConfig(seed=123))
        for (na, pa), (nb, pb) in zip(a.named_parameters(), b.named_parameters(), strict=False):
            assert na == nb
            assert torch.equal(pa, pb), f"seed did not lock param {na}"

    def test_different_seed_different_init(self) -> None:
        a = PolicyNet(PolicyConfig(seed=1))
        b = PolicyNet(PolicyConfig(seed=999))
        # At least one parameter should differ.
        diff = any(
            not torch.equal(pa, pb)
            for (_, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters(), strict=False)
        )
        assert diff


class TestCheckpointRoundtrip:
    def test_state_dict_roundtrip_preserves_forward(
        self, default_state: StatePack, tmp_path
    ) -> None:
        net = PolicyNet(PolicyConfig(seed=42))
        logits_before, _alpha, _beta = net(default_state)

        path = tmp_path / "policy.pt"
        torch.save(net.state_dict(), path)

        fresh = PolicyNet(PolicyConfig(seed=999))  # different init
        fresh.load_state_dict(torch.load(path, weights_only=True))
        logits_after, _a, _b = fresh(default_state)

        assert torch.allclose(logits_before, logits_after)


class TestRngIndependence:
    def test_explicit_rng_deterministic(self, default_state: StatePack) -> None:
        """Passing a torch.Generator makes sampling reproducible in a
        multi-agent loop."""
        net = PolicyNet(PolicyConfig(seed=0))
        g1 = torch.Generator().manual_seed(1)
        g2 = torch.Generator().manual_seed(1)
        p1 = net.sample(default_state, rng=g1)
        p2 = net.sample(default_state, rng=g2)
        assert p1.action_type_idx == p2.action_type_idx
        assert p1.log_prob == pytest.approx(p2.log_prob, abs=1e-5)


class TestOfacAndDetectorSignal:
    def test_ofac_flag_changes_output_distribution(self, default_state: StatePack) -> None:
        """Same state with ofac_status=True should not give bit-identical
        logits — otherwise the flag is dead."""
        net = PolicyNet(PolicyConfig(seed=0))
        benign_logits, _alpha, _beta = net(default_state)
        ofac_state = StatePack(
            balance_log=default_state.balance_log,
            neighbour_embedding=default_state.neighbour_embedding,
            detector_signal=default_state.detector_signal,
            ofac_status=True,  # flipped
            time_feature=default_state.time_feature,
            recent_rejections=default_state.recent_rejections,
        )
        ofac_logits, _alpha, _beta = net(ofac_state)
        # Not equal anywhere is too strong; check at least one entry differs.
        assert not torch.equal(benign_logits, ofac_logits)

    def test_detector_signal_numeric_is_passed_through(self) -> None:
        """Sanity: a very high detector_signal should not crash encoding."""
        st = StatePack(
            balance_log=np.log1p(1e22),
            neighbour_embedding=tuple(0.1 for _ in range(64)),
            detector_signal=0.99,
            ofac_status=True,
            time_feature=0.75,
            recent_rejections=1000,
        )
        net = PolicyNet(PolicyConfig(seed=0))
        logits, _alpha, _beta = net(st)
        assert torch.all(torch.isfinite(logits))
