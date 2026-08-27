"""Tests for openabm.replay — ReplayExperiment end-to-end pipeline."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, dataclass

import pytest

from openabm.fingerprint import EventBundle
from openabm.replay import (
    PerEventScore,
    ReplayExperiment,
    ReplayResult,
    _bootstrap_mean_ci,
    _lead_time_days,
    null_abm_runner,
)

# ---------------------------------------------------------------------------
# Dummy world state — Protocol lets us hand a plain dataclass.
# ---------------------------------------------------------------------------


@dataclass
class _FakeSnap:
    snapshot_date: str | None = "2024-06-01"


# ---------------------------------------------------------------------------
# Null runner — pipeline with zero ABM events.
# ---------------------------------------------------------------------------


class TestNullRunner:
    def test_null_runner_yields_empty_coverage(self) -> None:
        """A runner that produces no events must give coverage=0, not crash."""
        snap = _FakeSnap()
        real_evt = _make_event("ronin_hack")
        exp = ReplayExperiment(
            snapshot=snap,
            abm_runner=null_abm_runner,
            ground_truth=[real_evt],
        )
        result = exp.run(duration_days=30)
        assert result.coverage_strict == 0.0
        assert result.n_abm == 0
        assert result.n_real == 1

    def test_null_runner_produces_per_event_entries(self) -> None:
        """Even with zero ABM forecasts we should still emit one PerEventScore
        per real event so downstream reports show the gaps."""
        snap = _FakeSnap()
        exp = ReplayExperiment(
            snapshot=snap,
            abm_runner=null_abm_runner,
            ground_truth=[_make_event("ronin_hack"), _make_event("nomad_drain")],
        )
        result = exp.run()
        assert len(result.per_event) == 2
        assert all(p.best_score == 0.0 for p in result.per_event)
        assert all(p.best_abm_label is None for p in result.per_event)


# ---------------------------------------------------------------------------
# Identity runner — perfect forecast case.
# ---------------------------------------------------------------------------


class TestIdentityRunner:
    def test_identity_runner_gives_100_coverage(self) -> None:
        """If the ABM runner returns the ground-truth events verbatim,
        coverage should be 1.0 (fingerprint matches itself)."""
        snap = _FakeSnap()
        real_events = [_make_event("ronin"), _make_event("nomad")]

        def identity(_s, _d):
            return real_events

        exp = ReplayExperiment(snapshot=snap, abm_runner=identity, ground_truth=real_events)
        result = exp.run(match_threshold=0.9)
        assert result.coverage_strict == 1.0
        assert result.precision == 1.0

    def test_identity_runner_respects_threshold(self) -> None:
        """Too-strict threshold can reject even an identical fingerprint
        if match_score blend puts it below the bar. Floor check: a very
        permissive threshold MUST pass."""
        snap = _FakeSnap()
        real_events = [_make_event("ronin")]

        def identity(_s, _d):
            return real_events

        exp = ReplayExperiment(snapshot=snap, abm_runner=identity, ground_truth=real_events)
        result = exp.run(match_threshold=0.5)
        assert result.coverage_strict == 1.0


# ---------------------------------------------------------------------------
# Mismatched runner — ABM forecasts unrelated structure.
# ---------------------------------------------------------------------------


class TestUnrelatedRunner:
    def test_unrelated_abm_misses(self) -> None:
        """ABM produces CEX-rebalance events, real events are bridge hacks.
        Coverage should be near zero at strict threshold."""
        snap = _FakeSnap()
        real_events = [_make_event("bridge_hack", hack_like=True)]

        def cex_rebalance(_s, _d):
            return [_make_event("cex_rb", rebalance=True)]

        exp = ReplayExperiment(snapshot=snap, abm_runner=cex_rebalance, ground_truth=real_events)
        result = exp.run(match_threshold=0.95)  # strict
        assert result.coverage_strict == 0.0


# ---------------------------------------------------------------------------
# Bootstrap CI
# ---------------------------------------------------------------------------


class TestBootstrap:
    def test_bootstrap_bounded_and_monotonic(self) -> None:
        # 30% hits → mean ≈ 0.3, CI should bracket it.
        samples = [1] * 30 + [0] * 70
        lo, hi = _bootstrap_mean_ci(samples, n_iters=500, rng_seed=42)
        assert 0.0 <= lo <= 0.3 <= hi <= 1.0

    def test_bootstrap_empty_returns_zero(self) -> None:
        lo, hi = _bootstrap_mean_ci([], n_iters=10, rng_seed=0)
        assert lo == 0.0 and hi == 0.0

    def test_bootstrap_single_sample_degenerate(self) -> None:
        lo, hi = _bootstrap_mean_ci([1], n_iters=10, rng_seed=0)
        assert lo == 1.0 and hi == 1.0

    def test_bootstrap_reproducible(self) -> None:
        samples = [1, 0, 1, 1, 0, 0, 1, 0, 1, 0]
        lo1, hi1 = _bootstrap_mean_ci(samples, 500, rng_seed=42)
        lo2, hi2 = _bootstrap_mean_ci(samples, 500, rng_seed=42)
        assert (lo1, hi1) == (lo2, hi2)


# ---------------------------------------------------------------------------
# Lead time
# ---------------------------------------------------------------------------


class TestLeadTime:
    def test_lead_time_positive_when_abm_before_real(self) -> None:
        abm = _make_event("a", timestamp=1_700_000_000)
        real = _make_event("r", timestamp=1_700_000_000 + 86400 * 10)
        assert _lead_time_days(abm, real) == pytest.approx(10.0)

    def test_lead_time_negative_when_abm_after_real(self) -> None:
        abm = _make_event("a", timestamp=1_700_000_000 + 86400 * 5)
        real = _make_event("r", timestamp=1_700_000_000)
        assert _lead_time_days(abm, real) == pytest.approx(-5.0)

    def test_lead_time_none_without_timestamp(self) -> None:
        abm = EventBundle()  # no edges, no timestamps
        real = _make_event("r", timestamp=1_700_000_000)
        assert _lead_time_days(abm, real) is None


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_result_to_dict_complete(self) -> None:
        result = ReplayResult(
            coverage_strict=0.33,
            coverage_ci_lo=0.1,
            coverage_ci_hi=0.5,
            precision=0.5,
            precision_ci_lo=0.2,
            precision_ci_hi=0.7,
            lead_time_median_days=3.0,
            n_real=10,
            n_abm=5,
            threshold=0.7,
            per_event=(
                PerEventScore(
                    real_label="ronin",
                    best_abm_label="abm_12",
                    best_score=0.85,
                    lead_time_days=7.0,
                ),
            ),
            snapshot_date="2024-06-01",
        )
        d = result.to_dict()
        assert d["coverage_strict"] == 0.33
        assert d["per_event"][0]["real_label"] == "ronin"
        assert d["per_event"][0]["best_abm_label"] == "abm_12"

    def test_result_is_frozen(self) -> None:
        result = ReplayResult(
            coverage_strict=0,
            coverage_ci_lo=0,
            coverage_ci_hi=0,
            precision=0,
            precision_ci_lo=0,
            precision_ci_hi=0,
            lead_time_median_days=0,
            n_real=0,
            n_abm=0,
            threshold=0,
        )
        with pytest.raises(FrozenInstanceError):
            result.n_real = 100  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Helpers to build test EventBundles
# ---------------------------------------------------------------------------


def _make_event(
    label: str,
    hack_like: bool = False,
    rebalance: bool = False,
    timestamp: int = 1_700_000_000,
) -> EventBundle:
    """Build a small EventBundle variants that mirror real-world shapes.

    hack_like: wide fan-out, mixer touches, OFAC flag
    rebalance: single CEX moving funds between its own wallets
    """
    if hack_like:
        edges = []
        for i in range(30):
            edges.append(("0xhacker", f"0xhop{i}", timestamp + i * 60, 1_000_000.0, "native"))
            edges.append((f"0xhop{i}", "0xmixer", timestamp + 1800 + i * 60, 900_000.0, "native"))
        labels = {"0xhacker": "sanctioned", "0xmixer": "mixer"}
        labels.update({f"0xhop{i}": "eoa" for i in range(30)})
        return EventBundle(
            edges=edges,
            labels=labels,
            chains={a: "ethereum" for a in labels},
            jurisdictions={"0xhacker": "ofac"},
            total_volume_usd=30_000_000.0,
            duration_hours=1,
            chain_count=1,
            bridge_count=1,
            mixer_touches=1,
        )
    if rebalance:
        edges = [
            ("0xcex", f"0xcex_{i % 3}", timestamp + i * 3600, 100_000.0, "stable")
            for i in range(10)
        ]
        labels = {"0xcex": "cex"}
        labels.update({f"0xcex_{i}": "cex" for i in range(3)})
        return EventBundle(
            edges=edges,
            labels=labels,
            chains={a: "ethereum" for a in labels},
            total_volume_usd=1_000_000.0,
            duration_hours=10,
            chain_count=1,
            cex_touches=3,
        )
    # Default: small trivial event with a timestamp so _lead_time is defined.
    return EventBundle(
        edges=[("0xa", "0xb", timestamp, 100.0, "native")],
        labels={"0xa": "eoa", "0xb": "eoa"},
        chains={"0xa": "ethereum", "0xb": "ethereum"},
    )
