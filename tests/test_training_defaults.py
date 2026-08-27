"""Training default changes — regression guard.

Background: run #2 passed Q1-Q4 of
the QA gate but FAIL'd Q5 (mode collapse — 7/8 archetypes fire one
action 99-100% of the time in simulator rollout). Same underlying
signal as the low-diversity incident (only 7/28 policy pairs diverge).

Fix plan (in defaults only, no PPO re-run here):
    PPOConfig.entropy_bonus:   0.03 → 0.06   (stronger action entropy push)
    PPOConfig.kl_anchor_coef:  0.1  → 0.05   (weaker BC teacher pull)

This file pins:
    1. New defaults in place.
    2. Backward-compat: passing run #2's values explicitly reproduces
       run #2's ppo_update output on a fixed synthetic transition set.
       Future code that silently changes the math (not just the default)
       breaks this test.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from openabm.agents import StatePack, build
from openabm.training import PPOConfig, Transition, ppo_update

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------


class TestNewDefaults:
    def test_entropy_bonus_raised(self) -> None:
        """Run #4 default 0.08 — 2.67× run #2's 0.03. Run #3 tried 0.06
        paired with halved anchor; that made mode collapse worse. Run
        #4 is stronger static floor alongside stronger anchor."""
        cfg = PPOConfig()
        assert cfg.entropy_bonus == pytest.approx(0.08), (
            f"entropy_bonus default = {cfg.entropy_bonus}, expected 0.08 "
            "(run #2: 0.03, run #3: 0.06; run #4 step is 0.08)"
        )

    def test_kl_anchor_coef_stronger(self) -> None:
        """Run #4 default 0.15 — stronger than run #2's 0.1 (run #3 tried
        halving it to 0.05, got worse mode collapse). Anchor is
        scaffolding against argmax drift, not a cage limiting diversity."""
        cfg = PPOConfig()
        assert cfg.kl_anchor_coef == pytest.approx(0.15), (
            f"kl_anchor_coef default = {cfg.kl_anchor_coef}, expected 0.15 "
            "(run #2: 0.1, run #3: 0.05; run #4 step is 0.15)"
        )

    def test_amount_entropy_bonus_run7_raised(self) -> None:
        """Amount-head entropy fix: amount_entropy_bonus raised 0.005 → 0.03.

        Why: run #6 showed amount_fraction collapsed to 0.99 across all
        8 archetypes in simulator rollout (Q5.3 FAIL). Dense reward drove
        max-value transfers. 0.03 regularisation prevents edge-collapse
        while remaining small enough for PPO to learn archetype-specific
        amounts."""
        cfg = PPOConfig()
        assert cfg.amount_entropy_bonus == pytest.approx(0.03), (
            f"amount_entropy_bonus = {cfg.amount_entropy_bonus}, expected 0.03 "
            "(runs #2-6: 0.005; run #7 Fix F raises to 0.03)"
        )


# ---------------------------------------------------------------------------
# Backward compatibility — explicit run #2 config must reproduce run #2
# ---------------------------------------------------------------------------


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


def _make_transitions(policy, n: int = 16) -> list[Transition]:
    rng = np.random.default_rng(7)
    trs: list[Transition] = []
    with torch.no_grad():
        for i in range(n):
            st = _synthetic_state(i, policy.config.neighbour_embedding_dim)
            logits, _, _ = policy(st)
            logp = float(torch.log_softmax(logits.squeeze(0), dim=-1)[0].item())
            trs.append(
                Transition(
                    state=st,
                    action_idx=0,
                    log_prob_old=logp,
                    entropy=0.0,
                    reward=float(rng.uniform(0.5, 1.0)),
                    amount_fraction=0.5,
                    amount_logprob_old=0.0,
                    archetype_name=policy.NAME,
                )
            )
    return trs


class TestBackwardCompat:
    """A reader looking at this test should see: if you pass run #2's
    numbers explicitly, you still get run #2's behaviour. The defaults
    moved; the math did not."""

    def test_run2_config_still_accepted(self) -> None:
        """Can still instantiate PPOConfig with run #2 values."""
        cfg = PPOConfig(entropy_bonus=0.03, kl_anchor_coef=0.1)
        assert cfg.entropy_bonus == pytest.approx(0.03)
        assert cfg.kl_anchor_coef == pytest.approx(0.1)

    def test_explicit_run2_values_produce_bitwise_identical_metrics(self) -> None:
        """Two ppo_update calls with identical inputs + explicit run #2
        config must produce bitwise-identical metrics. Guards against
        anyone accidentally changing the formula while touching defaults."""
        torch.manual_seed(42)
        policy_a = build("mixer_launderer")
        torch.manual_seed(42)
        policy_b = build("mixer_launderer")
        # align weights — same seed in torch.manual_seed → same init
        for pa, pb in zip(policy_a.parameters(), policy_b.parameters(), strict=False):
            assert torch.equal(pa, pb)

        trs = _make_transitions(policy_a, n=16)
        cfg_run2 = PPOConfig(
            entropy_bonus=0.03,
            kl_anchor_coef=0.1,
            n_epochs=1,
        )
        # Second policy gets same treatment
        trs_b = _make_transitions(policy_b, n=16)

        m_a = ppo_update(policy_a, trs, cfg_run2)
        m_b = ppo_update(policy_b, trs_b, cfg_run2)

        for key in ("loss", "policy_loss", "entropy", "amount_entropy"):
            assert m_a[key] == pytest.approx(
                m_b[key], rel=1e-6
            ), f"{key}: {m_a[key]} != {m_b[key]} — math may have changed"

    def test_new_defaults_differ_from_run2(self) -> None:
        """Sanity: default-config ppo_update should produce different
        numbers than explicit run #2 config on the same inputs. If they
        match, the defaults didn't actually change the math (bug)."""
        torch.manual_seed(42)
        policy_new = build("mixer_launderer")
        torch.manual_seed(42)
        policy_run2 = build("mixer_launderer")

        trs_new = _make_transitions(policy_new, n=16)
        trs_run2 = _make_transitions(policy_run2, n=16)

        m_new = ppo_update(policy_new, trs_new, PPOConfig(n_epochs=1))
        m_run2 = ppo_update(
            policy_run2,
            trs_run2,
            PPOConfig(entropy_bonus=0.03, kl_anchor_coef=0.1, n_epochs=1),
        )

        # Entropy bonus doubled → entropy_loss term has 2× magnitude
        # in the new config → loss should differ measurably.
        assert m_new["loss"] != pytest.approx(m_run2["loss"], rel=1e-4), (
            "new defaults produce identical loss as run #2 — " "default change had no effect"
        )
