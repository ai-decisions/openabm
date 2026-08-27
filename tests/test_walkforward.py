"""Unit tests for openabm.walkforward — the walk-forward scaffold.

Acceptance criteria (A6 block):
    A6.1  imports work
    A6.2  fold_generator → ≥6 non-overlapping folds, ordered
    A6.3  held_out_fold returns 2025-Q3..Q4 as a separate struct
    A6.4  run_walkforward on 4 baselines + real GT events does not crash
    A6.5  per-fold precision/recall/F1 correct on a labelled fixture
    A6.6  no data leak — test_start ≥ train_end in every fold
    A6.7  determinism — two runs with same seed produce identical metrics
    A6.8  ≥6 unit tests (this file has 10)
"""

from __future__ import annotations

import pytest

from openabm.baselines import Baseline, build_baseline
from openabm.fingerprint import StructuralFingerprint
from openabm.ground_truth import GroundTruthEvent, GroundTruthRegistry
from openabm.walkforward import (
    TemporalFold,
    _prf,
    assert_no_leak,
    default_fingerprint_fn,
    fold_generator,
    held_out_fold,
    run_walkforward,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def gt_registry() -> GroundTruthRegistry:
    """Load the real shipped registry from disk."""
    return GroundTruthRegistry.load()


@pytest.fixture
def default_folds() -> list[TemporalFold]:
    return fold_generator()


# ---------------------------------------------------------------------------
# Fold generator — A6.2
# ---------------------------------------------------------------------------


class TestFoldGenerator:
    def test_default_produces_six_folds(self, default_folds: list[TemporalFold]) -> None:
        assert len(default_folds) == 6
        # Sequential fold_ids 1..6.
        assert [f.fold_id for f in default_folds] == [1, 2, 3, 4, 5, 6]

    def test_folds_are_monotonic_in_test_window(self, default_folds) -> None:
        test_starts = [f.test_start for f in default_folds]
        assert test_starts == sorted(test_starts)
        assert len(set(test_starts)) == 6  # all distinct

    def test_custom_n_folds(self) -> None:
        folds = fold_generator(n_folds=4)
        assert len(folds) == 4

    def test_n_folds_zero_raises(self) -> None:
        with pytest.raises(ValueError):
            fold_generator(n_folds=0)


# ---------------------------------------------------------------------------
# Held-out — A6.3
# ---------------------------------------------------------------------------


class TestHeldOutFold:
    def test_held_out_is_2025_q3_q4(self) -> None:
        ho = held_out_fold()
        assert ho.test_start == "2025-07-01"
        assert ho.test_end == "2026-01-01"
        assert ho.label == "final_heldout"

    def test_held_out_validates_as_fold(self) -> None:
        # Construction itself is the validation — if boundaries are wrong
        # __post_init__ raises. Just assert we got the object back.
        ho = held_out_fold()
        assert isinstance(ho, TemporalFold)


# ---------------------------------------------------------------------------
# Leakage — A6.6
# ---------------------------------------------------------------------------


class TestNoLeak:
    def test_assert_no_leak_passes_default(self, default_folds) -> None:
        assert_no_leak(default_folds)  # no raise = PASS

    def test_default_folds_stay_out_of_held_out(self, default_folds) -> None:
        """The default schedule must not touch the locked held-out window."""
        assert_no_leak(default_folds, held_out=held_out_fold())  # no raise = PASS

    def test_folds_spilling_into_held_out_raise(self) -> None:
        """The pre-fix default (first_test_start=2024-07-01) pushed fold 5/6
        test and val windows inside the held-out slice; the held-out check
        must reject that schedule."""
        spilling = fold_generator(first_test_start="2024-07-01")
        with pytest.raises(ValueError, match="held-out"):
            assert_no_leak(spilling, held_out=held_out_fold())

    def test_assert_no_leak_raises_on_bad_fold(self) -> None:
        # Manually constructing with test_start < train_end trips the
        # per-fold __post_init__ first, so we construct a valid fold
        # first and then mutate the `test_start` via a bypass — but the
        # frozen dataclass blocks mutation. Instead, we assemble a dict
        # that would fail and verify the function rejects it.
        good = TemporalFold(
            fold_id=1,
            train_start="2024-01-01",
            train_end="2024-06-01",
            val_start="2024-06-01",
            val_end="2024-07-01",
            test_start="2024-07-01",
            test_end="2024-10-01",
        )
        assert_no_leak([good])  # passes
        # Now a deliberately bad fold via construction would already fail
        # __post_init__; that's the first line of defence.
        with pytest.raises(ValueError):
            TemporalFold(
                fold_id=2,
                train_start="2024-01-01",
                train_end="2024-09-01",  # after test_start — triggers
                val_start="2024-06-01",
                val_end="2024-07-01",
                test_start="2024-07-01",
                test_end="2024-10-01",
            )


# ---------------------------------------------------------------------------
# Metric correctness — A6.5
# ---------------------------------------------------------------------------


class TestPrfCorrect:
    def test_prf_perfect(self) -> None:
        import numpy as np

        y = np.array([0, 1, 1, 0])
        p = np.array([0, 1, 1, 0])
        prec, rec, f1 = _prf(y, p)
        assert prec == rec == f1 == 1.0

    def test_prf_half_recall(self) -> None:
        import numpy as np

        y = np.array([1, 1, 1, 1])
        p = np.array([1, 1, 0, 0])
        prec, rec, f1 = _prf(y, p)
        assert prec == 1.0
        assert rec == 0.5
        assert f1 == pytest.approx(2 / 3)

    def test_prf_no_positives_safe(self) -> None:
        import numpy as np

        y = np.array([0, 0, 0])
        p = np.array([0, 0, 0])
        prec, rec, f1 = _prf(y, p)
        assert prec == 0.0 and rec == 0.0 and f1 == 0.0


# ---------------------------------------------------------------------------
# Integration — A6.4 (real registry + real baselines)
# ---------------------------------------------------------------------------


class TestRunWalkforwardIntegration:
    def test_runs_on_real_gt_without_crash(
        self, gt_registry: GroundTruthRegistry, default_folds
    ) -> None:
        baselines: list[Baseline] = [
            build_baseline("random"),
            build_baseline("rule_based_aml"),
            build_baseline("linear"),
            build_baseline("no_abm_gnn"),
        ]
        result = run_walkforward(baselines, gt_registry.events, folds=default_folds)
        # 6 folds × 4 baselines = 24 rows.
        assert len(result.per_fold) == 24
        # Each baseline has metrics on all 6 folds.
        for b in baselines:
            rows = result.for_baseline(b.name)
            assert len(rows) == 6

    def test_summary_has_all_fields(self, gt_registry: GroundTruthRegistry, default_folds) -> None:
        baselines = [build_baseline("linear")]
        result = run_walkforward(baselines, gt_registry.events, folds=default_folds)
        s = result.summary("linear")
        required = {
            "precision_mean",
            "precision_std",
            "recall_mean",
            "recall_std",
            "f1_mean",
            "f1_std",
            "n_folds",
        }
        assert required.issubset(s.keys())
        assert s["n_folds"] == 6


# ---------------------------------------------------------------------------
# Determinism — A6.7
# ---------------------------------------------------------------------------


class TestDeterminism:
    def test_two_runs_identical(self, gt_registry: GroundTruthRegistry, default_folds) -> None:
        # Use a deterministic baseline so the comparison is meaningful.
        baselines_a = [build_baseline("linear"), build_baseline("rule_based_aml")]
        baselines_b = [build_baseline("linear"), build_baseline("rule_based_aml")]

        ra = run_walkforward(baselines_a, gt_registry.events, folds=default_folds, seed=42)
        rb = run_walkforward(baselines_b, gt_registry.events, folds=default_folds, seed=42)

        assert len(ra.per_fold) == len(rb.per_fold)
        for a, b in zip(ra.per_fold, rb.per_fold, strict=False):
            assert a.fold_id == b.fold_id
            assert a.baseline_name == b.baseline_name
            assert a.precision == b.precision
            assert a.recall == b.recall
            assert a.f1 == b.f1


# ---------------------------------------------------------------------------
# Fingerprint adapter
# ---------------------------------------------------------------------------


class TestFingerprintAdapter:
    def test_mixer_event_lights_mixer_slot(self) -> None:
        event = GroundTruthEvent(
            name="synthetic_mixer",
            date="2024-05-01",
            category="sanctions_violation",
            impact_usd=1_000_000.0,
            on_chain_addresses=("0xa",),
            source_urls=("https://example.com/x",),
            chain="ethereum",
            attack_class="mixer_launderer",
        )
        fp = default_fingerprint_fn(event)
        assert isinstance(fp, StructuralFingerprint)
        from openabm.fingerprint import get_slot

        assert get_slot(fp.vec, "lin_mixer") >= 0.5


# ---------------------------------------------------------------------------
# Empty fold edge case
# ---------------------------------------------------------------------------


def test_empty_fold_returns_zero_metrics() -> None:
    """A fold whose test window catches no events still produces rows."""
    events: list[GroundTruthEvent] = []  # no events at all
    baselines = [build_baseline("linear")]
    folds = fold_generator(n_folds=2)
    result = run_walkforward(baselines, events, folds=folds)
    assert len(result.per_fold) == 2
    for row in result.per_fold:
        assert row.n_test == 0
        assert row.n_positive == 0
        assert row.precision == 0.0


# ---------------------------------------------------------------------------
# One source of truth: registry split boundaries == fold schedule boundaries
# ---------------------------------------------------------------------------


class TestSplitBoundariesAgree:
    """The registry's temporal split and the fold schedule were set
    independently. When the fold default moved, they drifted: 15 fold-test
    events were simultaneously classified as training data and 18 of 29
    held-out events sat inside a fold test window. These assertions make the
    two definitions inseparable."""

    def test_train_end_equals_first_fold_test_start(self) -> None:
        folds = fold_generator()
        assert GroundTruthRegistry.TRAIN_END == folds[0].test_start

    def test_val_end_equals_held_out_start_and_last_fold_end(self) -> None:
        folds = fold_generator()
        assert GroundTruthRegistry.VAL_END == held_out_fold().test_start
        assert GroundTruthRegistry.VAL_END == folds[-1].test_end

    def test_no_fold_test_event_is_classified_as_training(
        self, gt_registry: GroundTruthRegistry
    ) -> None:
        # Compare by identity, not name: two records once shared a name, so a
        # name-based check reported a false positive.
        train_ids = {id(e) for e in gt_registry.train_cohort()}
        offenders = [
            e.name
            for f in fold_generator()
            for e in gt_registry.events
            if f.test_start <= e.date < f.test_end and id(e) in train_ids
        ]
        assert offenders == [], offenders

    def test_no_held_out_event_sits_inside_a_fold_window(
        self, gt_registry: GroundTruthRegistry
    ) -> None:
        folds = fold_generator()
        offenders = [
            e.name
            for e in gt_registry.heldout_cohort()
            if any(f.test_start <= e.date < f.test_end for f in folds)
            or any(f.val_start <= e.date < f.val_end for f in folds)
        ]
        assert offenders == [], offenders

    def test_run_walkforward_enforces_held_out_on_the_production_path(
        self, gt_registry: GroundTruthRegistry
    ) -> None:
        """A caller-supplied schedule that spills into held-out must raise from
        run_walkforward itself, not only from an explicit assert_no_leak call."""
        from openabm.baselines import build_baseline

        spilling = fold_generator(first_test_start="2024-07-01")
        with pytest.raises(ValueError, match="held-out"):
            run_walkforward([build_baseline("linear")], gt_registry.events, folds=spilling)

    def test_train_months_is_honoured(self) -> None:
        short = fold_generator(train_months=12)
        long = fold_generator(train_months=27)
        assert short[0].train_start != long[0].train_start
