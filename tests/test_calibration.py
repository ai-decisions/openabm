"""Unit tests for openabm.calibration — Naive ABC rejection sampler.

Acceptance criteria mirror the ABC scaffold design:
    A5.1  module imports
    A5.2  run_abc returns ≥1 accepted sample at a sensible ε
    A5.3  posterior narrower than prior on ≥1 parameter
    A5.4  determinism across re-runs
    A5.5  module has ≥4 unit tests (this file has 6)
    A5.6  N=200 ABC run < 30s CPU
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from openabm.calibration import (
    DEFAULT_CALIBRATION_SLOTS,
    ABCConfig,
    ParameterPrior,
    extract_observables,
    run_abc,
    weighted_l1,
)
from openabm.fingerprint import (
    FEATURE_DIM,
    StructuralFingerprint,
    new_zero_vector,
    set_slot,
)

# ---------------------------------------------------------------------------
# Deterministic synthetic simulator: maps θ → fingerprint in closed form so
# tests don't need the full ABM. Keeps tests < 1 s while still exercising
# the rejection-sampling geometry.
# ---------------------------------------------------------------------------


def make_observed_fingerprint(mixer_frac: float = 0.4, burst: float = 0.3) -> StructuralFingerprint:
    vec = new_zero_vector()
    set_slot(vec, "motif_star_out3", 0.2)
    set_slot(vec, "lin_mixer", mixer_frac)
    set_slot(vec, "lin_sanctioned", 0.1)
    set_slot(vec, "temp_burst_count", burst)
    set_slot(vec, "deg_gini", 0.5)
    set_slot(vec, "meta_total_volume_usd_log", 0.6)
    return StructuralFingerprint(vec=vec, label="real")


def synthetic_simulator(theta: dict[str, float], seed: int) -> StructuralFingerprint:
    """Deterministic map: simulated mixer fraction = theta['mixer_bias_scale'] * 0.4.

    Adds a tiny seed-dependent jitter so two seeds give different results
    — otherwise ABC collapses: every proposal with optimal θ accepts and
    posterior std = 0 trivially.
    """
    vec = new_zero_vector()
    rng = np.random.default_rng(seed)
    jitter = rng.uniform(-0.02, 0.02)
    set_slot(vec, "motif_star_out3", 0.2)
    set_slot(vec, "lin_mixer", float(np.clip(theta["mixer_bias_scale"] * 0.4 + jitter, 0, 1)))
    set_slot(vec, "lin_sanctioned", 0.1)
    set_slot(
        vec,
        "temp_burst_count",
        float(np.clip(theta["action_prob_per_tick"] * 1.5 + jitter, 0, 1)),
    )
    set_slot(vec, "deg_gini", 0.5)
    set_slot(vec, "meta_total_volume_usd_log", 0.6)
    return StructuralFingerprint(vec=vec, label=f"sim_{seed}")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestParameterPrior:
    def test_sample_respects_ranges(self) -> None:
        prior = ParameterPrior(ranges={"a": (0.0, 1.0), "b": (2.0, 3.0)})
        rng = np.random.default_rng(0)
        for _ in range(100):
            theta = prior.sample(rng)
            assert 0.0 <= theta["a"] <= 1.0
            assert 2.0 <= theta["b"] <= 3.0

    def test_std_matches_uniform_analytical(self) -> None:
        prior = ParameterPrior(ranges={"a": (0.0, 1.0)})
        expected = 1.0 / np.sqrt(12.0)
        assert prior.std("a") == pytest.approx(expected, rel=1e-6)

    def test_unknown_param_raises(self) -> None:
        prior = ParameterPrior(ranges={"a": (0.0, 1.0)})
        with pytest.raises(KeyError):
            prior.std("missing")


class TestDistance:
    def test_weighted_l1_matches_manual(self) -> None:
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([0.5, 1.5, 3.0])
        w = np.array([1.0, 2.0, 1.0])
        # |0.5|*1 + |0.5|*2 + 0 = 1.5
        assert weighted_l1(a, b, w) == pytest.approx(1.5)

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError):
            weighted_l1(np.zeros(3), np.zeros(2), np.ones(3))

    def test_extract_observables_roundtrip(self) -> None:
        obs = make_observed_fingerprint(mixer_frac=0.7)
        slim = extract_observables(obs, DEFAULT_CALIBRATION_SLOTS)
        assert slim.shape == (len(DEFAULT_CALIBRATION_SLOTS),)
        assert slim[DEFAULT_CALIBRATION_SLOTS.index("lin_mixer")] == pytest.approx(0.7)


class TestRunAbc:
    """A5.2 + A5.3 — core rejection-sampler behaviour."""

    def test_accept_rate_above_floor(self) -> None:
        """A5.2: at the default quantile ε, we accept at least 10% (20/200)."""
        prior = ParameterPrior(
            ranges={
                "mixer_bias_scale": (0.0, 2.0),
                "action_prob_per_tick": (0.05, 0.5),
            }
        )
        observed = make_observed_fingerprint()
        posterior = run_abc(
            prior=prior,
            simulator_fn=synthetic_simulator,
            observed=observed,
            config=ABCConfig(n_proposals=200, seed=42),
        )
        assert (
            posterior.n_accepted >= 20
        ), f"Expected ≥20 accepted out of 200 at q=0.1, got {posterior.n_accepted}"
        assert 0.05 <= posterior.accept_rate <= 0.25

    def test_posterior_narrower_than_prior(self) -> None:
        """A5.3: posterior std concentrates on the identifiable parameter."""
        prior = ParameterPrior(
            ranges={
                "mixer_bias_scale": (0.0, 2.0),
                "action_prob_per_tick": (0.05, 0.5),
            }
        )
        observed = make_observed_fingerprint()
        posterior = run_abc(
            prior=prior,
            simulator_fn=synthetic_simulator,
            observed=observed,
            config=ABCConfig(n_proposals=400, seed=7),
        )
        assert posterior.is_narrower_than(prior), (
            f"Posterior std {[posterior.std(n) for n in posterior.names]} "
            f"not narrower than prior {[prior.std(n) for n in posterior.names]}"
        )


class TestDeterminism:
    """A5.4 — same seed, same inputs → identical posterior."""

    def test_two_identical_runs_match_bit_for_bit(self) -> None:
        prior = ParameterPrior(
            ranges={"mixer_bias_scale": (0.0, 2.0), "action_prob_per_tick": (0.05, 0.5)}
        )
        observed = make_observed_fingerprint()
        cfg = ABCConfig(n_proposals=150, seed=123)

        post_a = run_abc(prior, synthetic_simulator, observed, cfg)
        post_b = run_abc(prior, synthetic_simulator, observed, cfg)

        assert post_a.n_accepted == post_b.n_accepted
        np.testing.assert_array_equal(post_a.theta, post_b.theta)
        np.testing.assert_array_equal(post_a.distances, post_b.distances)
        assert post_a.epsilon == post_b.epsilon


class TestTiming:
    """A5.6 — N=200 ABC run must complete in <30s on CPU."""

    def test_runs_under_30_seconds(self) -> None:
        prior = ParameterPrior(
            ranges={"mixer_bias_scale": (0.0, 2.0), "action_prob_per_tick": (0.05, 0.5)}
        )
        observed = make_observed_fingerprint()
        cfg = ABCConfig(n_proposals=200, seed=42)

        t0 = time.perf_counter()
        _ = run_abc(prior, synthetic_simulator, observed, cfg)
        dt = time.perf_counter() - t0
        assert dt < 30.0, f"ABC loop took {dt:.2f}s, budget was 30s"


class TestEdgeCases:
    def test_explicit_epsilon_overrides_quantile(self) -> None:
        prior = ParameterPrior(
            ranges={"mixer_bias_scale": (0.0, 2.0), "action_prob_per_tick": (0.05, 0.5)}
        )
        observed = make_observed_fingerprint()
        # Very tight ε -> 0 accepted
        posterior = run_abc(
            prior=prior,
            simulator_fn=synthetic_simulator,
            observed=observed,
            config=ABCConfig(n_proposals=50, epsilon=1e-9, seed=1),
        )
        assert posterior.n_accepted == 0
        # Posterior.std should gracefully return 0.0 rather than raise.
        assert posterior.std("mixer_bias_scale") == 0.0

    def test_observed_shape_validated(self) -> None:
        ParameterPrior(ranges={"x": (0.0, 1.0)})
        bad_vec = np.zeros(FEATURE_DIM - 1)
        with pytest.raises(ValueError):
            StructuralFingerprint(vec=bad_vec)

    def test_posterior_mean_reasonable(self) -> None:
        """The deterministic simulator maps mixer_bias_scale=1.0 → obs=0.4.
        ABC should find mean θ close to 1.0."""
        prior = ParameterPrior(
            ranges={"mixer_bias_scale": (0.0, 2.0), "action_prob_per_tick": (0.05, 0.5)}
        )
        observed = make_observed_fingerprint(mixer_frac=0.4)
        posterior = run_abc(
            prior=prior,
            simulator_fn=synthetic_simulator,
            observed=observed,
            config=ABCConfig(n_proposals=400, seed=19),
        )
        mean = posterior.mean()
        assert (
            abs(mean["mixer_bias_scale"] - 1.0) < 0.5
        ), f"Expected mean mixer_bias_scale≈1.0, got {mean['mixer_bias_scale']:.3f}"
