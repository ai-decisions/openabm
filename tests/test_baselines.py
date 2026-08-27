"""Tests for openabm.baselines — Phase 4 baseline detectors."""

from __future__ import annotations

import numpy as np
import pytest

from openabm.baselines import (
    Baseline,
    LinearBaseline,
    NoAbmDetector,
    RandomBaseline,
    RuleBasedAml,
    build_baseline,
    list_baselines,
)
from openabm.fingerprint import (
    FEATURE_DIM,
    StructuralFingerprint,
    new_zero_vector,
    set_slot,
)


@pytest.fixture
def suspicious_fingerprint() -> StructuralFingerprint:
    """A fingerprint that trips every rule in RuleBasedAml."""
    vec = new_zero_vector()
    set_slot(vec, "motif_star_out3", 0.9)
    set_slot(vec, "temp_burst_count", 0.9)
    set_slot(vec, "lin_mixer", 0.3)
    set_slot(vec, "jur_ofac_origin", 0.5)
    set_slot(vec, "meta_total_volume_usd_log", 0.9)
    set_slot(vec, "lin_sanctioned", 0.1)
    return StructuralFingerprint(vec=vec, label="suspicious")


@pytest.fixture
def clean_fingerprint() -> StructuralFingerprint:
    """A fingerprint that trips no rules — should get a low score."""
    vec = new_zero_vector()
    set_slot(vec, "lin_eoa", 0.9)
    set_slot(vec, "flow_stable", 0.8)
    return StructuralFingerprint(vec=vec, label="clean")


# ---------------------------------------------------------------------------
# Registry and factory
# ---------------------------------------------------------------------------


class TestRegistry:
    def test_list_baselines_has_expected_entries(self) -> None:
        names = set(list_baselines())
        assert {"random", "rule_based_aml", "linear", "no_abm_gnn"} <= names

    def test_build_unknown_raises(self) -> None:
        with pytest.raises(KeyError):
            build_baseline("does_not_exist")

    def test_build_returns_baseline(self) -> None:
        for name in list_baselines():
            b = build_baseline(name)
            assert isinstance(b, Baseline)


# ---------------------------------------------------------------------------
# Random baseline
# ---------------------------------------------------------------------------


class TestRandomBaseline:
    def test_returns_score_in_unit_interval(
        self, suspicious_fingerprint: StructuralFingerprint
    ) -> None:
        b = RandomBaseline(seed=42)
        for _ in range(50):
            s = b.classify(suspicious_fingerprint)
            assert 0.0 <= s <= 1.0

    def test_seed_determinism(self, suspicious_fingerprint: StructuralFingerprint) -> None:
        """Same seed → same sequence. Phase 4 paper tables need this."""
        b1 = RandomBaseline(seed=7)
        b2 = RandomBaseline(seed=7)
        seq1 = [b1.classify(suspicious_fingerprint) for _ in range(20)]
        seq2 = [b2.classify(suspicious_fingerprint) for _ in range(20)]
        assert seq1 == seq2

    def test_different_seeds_diverge(self, suspicious_fingerprint: StructuralFingerprint) -> None:
        b1 = RandomBaseline(seed=1)
        b2 = RandomBaseline(seed=2)
        seq1 = [b1.classify(suspicious_fingerprint) for _ in range(20)]
        seq2 = [b2.classify(suspicious_fingerprint) for _ in range(20)]
        assert seq1 != seq2


# ---------------------------------------------------------------------------
# Rule-based AML
# ---------------------------------------------------------------------------


class TestRuleBasedAml:
    def test_suspicious_hits_all_rules(self, suspicious_fingerprint: StructuralFingerprint) -> None:
        b = RuleBasedAml()
        assert b.classify(suspicious_fingerprint) == pytest.approx(1.0)

    def test_clean_has_low_score(self, clean_fingerprint: StructuralFingerprint) -> None:
        b = RuleBasedAml()
        assert b.classify(clean_fingerprint) < 0.2

    def test_score_bounded_to_unit(self, suspicious_fingerprint: StructuralFingerprint) -> None:
        """Even if we tighten thresholds and everything trips, the sum
        must not exceed 1.0 (5 × 0.20 = 1.00)."""
        b = RuleBasedAml(
            high_fanout_threshold=0.0,
            fast_velocity_threshold=0.0,
            mixer_exposure_threshold=0.0,
            ofac_touch_threshold=0.0,
            structuring_volume_threshold=0.0,
        )
        assert b.classify(suspicious_fingerprint) == 1.0

    def test_thresholds_tunable(self, suspicious_fingerprint: StructuralFingerprint) -> None:
        """Setting every threshold above the signal should give zero."""
        b = RuleBasedAml(
            high_fanout_threshold=10.0,
            fast_velocity_threshold=10.0,
            mixer_exposure_threshold=10.0,
            ofac_touch_threshold=10.0,
            structuring_volume_threshold=10.0,
        )
        assert b.classify(suspicious_fingerprint) == 0.0


# ---------------------------------------------------------------------------
# Linear baseline
# ---------------------------------------------------------------------------


class TestLinearBaseline:
    def test_default_weights_shape(self) -> None:
        b = LinearBaseline()
        assert b.weights.shape == (FEATURE_DIM,)

    def test_classify_returns_unit_interval(
        self,
        suspicious_fingerprint: StructuralFingerprint,
        clean_fingerprint: StructuralFingerprint,
    ) -> None:
        b = LinearBaseline()
        s1 = b.classify(suspicious_fingerprint)
        s2 = b.classify(clean_fingerprint)
        assert 0.0 <= s1 <= 1.0
        assert 0.0 <= s2 <= 1.0

    def test_suspicious_score_higher_than_clean(
        self,
        suspicious_fingerprint: StructuralFingerprint,
        clean_fingerprint: StructuralFingerprint,
    ) -> None:
        """Default heuristic weights MUST rank suspicious > clean —
        otherwise the Phase 4 comparison is meaningless."""
        b = LinearBaseline()
        assert b.classify(suspicious_fingerprint) > b.classify(clean_fingerprint)

    def test_custom_weights_accepted(self) -> None:
        custom = np.ones(FEATURE_DIM) * 0.1
        b = LinearBaseline(weights=custom)
        assert b.weights is custom


# ---------------------------------------------------------------------------
# No-ABM GNN stub
# ---------------------------------------------------------------------------


class TestNoAbmDetector:
    def test_returns_default_score(self, suspicious_fingerprint: StructuralFingerprint) -> None:
        b = NoAbmDetector(default_score=0.7)
        assert b.classify(suspicious_fingerprint) == pytest.approx(0.7)

    def test_custom_checkpoint_path_stored(self) -> None:
        b = NoAbmDetector(checkpoint_path="/tmp/model.pt")
        assert b.checkpoint_path == "/tmp/model.pt"


# ---------------------------------------------------------------------------
# Batch classification
# ---------------------------------------------------------------------------


class TestClassifyBatch:
    def test_batch_output_shape(
        self,
        suspicious_fingerprint: StructuralFingerprint,
        clean_fingerprint: StructuralFingerprint,
    ) -> None:
        b = RuleBasedAml()
        scores = b.classify_batch([suspicious_fingerprint, clean_fingerprint])
        assert scores.shape == (2,)
        assert scores.dtype == np.float64
        assert scores[0] > scores[1]
