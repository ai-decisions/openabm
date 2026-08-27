"""Tests for openabm.fingerprint — structural fingerprint primitives.

The three things these tests guard:
1. Determinism — same bundle ⇒ byte-identical vector across runs.
2. Dimensionality — vector shape is locked to FEATURE_DIM / VERSION.
3. Distinctiveness — different real-world event shapes produce distinct
   fingerprints; similar shapes produce similar ones. This is the floor
   claim for the paper: fingerprints discriminate better than the LLM
   judge it replaces.
"""

from __future__ import annotations

import numpy as np
import pytest

from openabm.fingerprint import (
    FEATURE_DIM,
    VERSION,
    EventBundle,
    StructuralFingerprint,
    _gini,
    cosine_sim,
    fingerprint_from_bundle,
    get_slot,
    l2_distance,
    match_score,
    new_zero_vector,
    set_slot,
    slot_names,
)

# ---------------------------------------------------------------------------
# Basic shape invariants
# ---------------------------------------------------------------------------


class TestVector:
    def test_feature_dim_is_locked(self) -> None:
        assert FEATURE_DIM == 78
        assert len(slot_names()) == FEATURE_DIM

    def test_new_zero_vector_shape(self) -> None:
        v = new_zero_vector()
        assert v.shape == (FEATURE_DIM,)
        assert v.dtype == np.float64
        assert np.all(v == 0.0)

    def test_slot_roundtrip(self) -> None:
        v = new_zero_vector()
        set_slot(v, "motif_triangle", 0.42)
        assert get_slot(v, "motif_triangle") == pytest.approx(0.42)

    def test_unknown_slot_raises(self) -> None:
        v = new_zero_vector()
        with pytest.raises(KeyError):
            set_slot(v, "does_not_exist", 1.0)
        with pytest.raises(KeyError):
            get_slot(v, "also_missing")


class TestStructuralFingerprint:
    def test_wrong_shape_rejected(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            StructuralFingerprint(vec=np.zeros(5))

    def test_version_mismatch_rejected(self) -> None:
        with pytest.raises(ValueError, match="Version"):
            StructuralFingerprint(
                vec=new_zero_vector(),
                version="0.1-archaic",
            )

    def test_version_matches_runtime(self) -> None:
        fp = StructuralFingerprint(vec=new_zero_vector())
        assert fp.version == VERSION


# ---------------------------------------------------------------------------
# Similarity metrics
# ---------------------------------------------------------------------------


class TestSimilarity:
    def test_identical_fingerprints_cosine_1(self) -> None:
        v = new_zero_vector()
        set_slot(v, "motif_triangle", 0.5)
        set_slot(v, "deg_mean", 0.3)
        fp1 = StructuralFingerprint(vec=v.copy())
        fp2 = StructuralFingerprint(vec=v.copy())
        assert cosine_sim(fp1, fp2) == pytest.approx(1.0)

    def test_zero_vectors_cosine_returns_0_not_nan(self) -> None:
        fp1 = StructuralFingerprint(vec=new_zero_vector())
        fp2 = StructuralFingerprint(vec=new_zero_vector())
        assert cosine_sim(fp1, fp2) == 0.0

    def test_orthogonal_vectors_cosine_0(self) -> None:
        v1 = new_zero_vector()
        v2 = new_zero_vector()
        set_slot(v1, "motif_triangle", 1.0)
        set_slot(v2, "motif_chain3", 1.0)
        fp1 = StructuralFingerprint(vec=v1)
        fp2 = StructuralFingerprint(vec=v2)
        assert cosine_sim(fp1, fp2) == pytest.approx(0.0)

    def test_l2_identical_is_zero(self) -> None:
        v = new_zero_vector()
        set_slot(v, "motif_triangle", 0.5)
        fp = StructuralFingerprint(vec=v)
        assert l2_distance(fp, fp) == 0.0

    def test_match_score_identical_is_one(self) -> None:
        v = new_zero_vector()
        set_slot(v, "motif_triangle", 0.5)
        fp = StructuralFingerprint(vec=v)
        assert match_score(fp, fp) == pytest.approx(1.0)

    def test_match_score_bounded(self) -> None:
        v1 = new_zero_vector()
        v2 = new_zero_vector()
        set_slot(v1, "motif_triangle", 1.0)
        set_slot(v2, "motif_funnel", 1.0)
        fp1 = StructuralFingerprint(vec=v1)
        fp2 = StructuralFingerprint(vec=v2)
        s = match_score(fp1, fp2)
        assert 0.0 <= s <= 1.0


# ---------------------------------------------------------------------------
# Builder determinism + feature correctness
# ---------------------------------------------------------------------------


def _synthetic_bridge_hack_bundle() -> EventBundle:
    """Mimics the classic bridge-exploit event shape: compromised validator
    key → bridge drain → mixer → multiple CEX withdrawals."""
    # 1h burst: 200 transfers in 30 minutes.
    base_ts = 1_720_000_000
    edges = []
    # attacker → 10 intermediate hops → mixer
    for i in range(100):
        edges.append(("0xattacker", f"0xhop{i}", base_ts + i * 18, 1_000_000.0, "native"))
        edges.append((f"0xhop{i}", "0xmixer", base_ts + 1800 + i * 18, 900_000.0, "native"))
    # mixer → 4 CEX withdrawals later
    for i in range(4):
        edges.append(("0xmixer", f"0xcex{i}", base_ts + 7200 + i * 3600, 20_000_000.0, "native"))

    labels = {"0xattacker": "sanctioned", "0xmixer": "mixer"}
    labels.update({f"0xhop{i}": "eoa" for i in range(100)})
    labels.update({f"0xcex{i}": "cex" for i in range(4)})

    chains = {a: "ethereum" for a in labels}
    jur = {a: "ofac" if a == "0xattacker" else "unknown" for a in labels}
    return EventBundle(
        edges=edges,
        labels=labels,
        chains=chains,
        jurisdictions=jur,
        total_volume_usd=100_000_000.0,
        duration_hours=3,
        chain_count=1,
        bridge_count=1,
        cex_touches=4,
        mixer_touches=1,
    )


def _synthetic_cex_rebalance_bundle() -> EventBundle:
    """Mimics a routine CEX rebalance: single known-exchange address shuffling
    funds between its own hot wallets. Should NOT look like a hack."""
    base_ts = 1_720_000_000
    edges = []
    for i in range(20):
        edges.append(("0xcex_hot", f"0xcex_hot_{i % 3}", base_ts + i * 3600, 500_000.0, "stable"))
    labels = {"0xcex_hot": "cex"}
    labels.update({f"0xcex_hot_{i}": "cex" for i in range(3)})
    chains = {a: "ethereum" for a in labels}
    return EventBundle(
        edges=edges,
        labels=labels,
        chains=chains,
        total_volume_usd=10_000_000.0,
        duration_hours=20,
        chain_count=1,
        cex_touches=4,
    )


class TestBuilderDeterminism:
    def test_same_bundle_same_vector(self) -> None:
        """Two calls on the same bundle produce bit-identical vectors."""
        b = _synthetic_bridge_hack_bundle()
        fp1 = fingerprint_from_bundle(b, label="x")
        fp2 = fingerprint_from_bundle(b, label="x")
        assert np.array_equal(fp1.vec, fp2.vec)

    def test_label_does_not_affect_vector(self) -> None:
        b = _synthetic_bridge_hack_bundle()
        fp1 = fingerprint_from_bundle(b, label="hack_A")
        fp2 = fingerprint_from_bundle(b, label="hack_B")
        assert np.array_equal(fp1.vec, fp2.vec)
        assert fp1.label != fp2.label


class TestBuilderDistinctiveness:
    def test_hack_vs_rebalance_have_low_cosine(self) -> None:
        """A bridge hack and a CEX rebalance must score dissimilar —
        this is the primary claim the fingerprint makes over the LLM judge.
        Cosine < 0.9 is a lenient floor; tightening lands in Phase 4."""
        hack = fingerprint_from_bundle(_synthetic_bridge_hack_bundle(), label="hack")
        rebalance = fingerprint_from_bundle(_synthetic_cex_rebalance_bundle(), label="rebalance")
        sim = cosine_sim(hack, rebalance)
        assert sim < 0.9, f"hack vs rebalance should be distinct, got sim={sim}"

    def test_two_hacks_share_shape(self) -> None:
        """Two independently-constructed hack events with the same abstract
        shape should land near each other in fingerprint space."""
        b1 = _synthetic_bridge_hack_bundle()
        b2 = _synthetic_bridge_hack_bundle()
        # Small perturbation — 1% amount noise — must not collapse similarity.
        b2.edges = [(s, d, t, a * 1.01, ac) for s, d, t, a, ac in b2.edges]
        fp1 = fingerprint_from_bundle(b1)
        fp2 = fingerprint_from_bundle(b2)
        assert cosine_sim(fp1, fp2) > 0.99

    def test_aux_chains_captured(self) -> None:
        fp = fingerprint_from_bundle(_synthetic_bridge_hack_bundle())
        assert "ethereum" in fp.aux["chains"]
        assert fp.aux["n_edges"] > 0
        assert fp.aux["n_addresses"] > 0

    def test_empty_bundle_produces_zero_vector(self) -> None:
        fp = fingerprint_from_bundle(EventBundle())
        assert np.all(fp.vec == 0.0)

    def test_fingerprint_source_has_no_py311_only_datetime_syntax(self) -> None:
        """Regression guard: `datetime.UTC` is a Python 3.11+ alias. Older
        runtimes (3.10 and below, still common on managed GPU images) raise
        AttributeError on it — one such image aborted a training run mid-way.
        Use `datetime.timezone.utc` instead (3.9+).

        Only inspect code lines (skip `#`-prefixed comments) so an
        explanatory comment mentioning the forbidden symbol doesn't
        trigger the guard."""
        from pathlib import Path

        import openabm.fingerprint as _fp_mod

        src = Path(_fp_mod.__file__).resolve()
        code_lines = [line.split("#", 1)[0] for line in src.read_text().splitlines()]
        code_text = "\n".join(code_lines)
        for forbidden in ("_dt.UTC", "datetime.UTC", " dt.UTC"):
            assert forbidden not in code_text, (
                f"fingerprint.py CODE (non-comment) contains {forbidden!r} — "
                f"3.11-only alias, crashes on 3.10 runtimes. "
                f"Use `_dt.timezone.utc` instead."
            )


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------


class TestMathHelpers:
    def test_gini_of_equal_is_zero(self) -> None:
        assert _gini(np.array([5.0, 5.0, 5.0, 5.0])) == pytest.approx(0.0, abs=1e-9)

    def test_gini_of_concentrated_near_one(self) -> None:
        arr = np.zeros(100)
        arr[-1] = 1.0
        assert _gini(arr) > 0.9

    def test_gini_empty_is_zero(self) -> None:
        assert _gini(np.array([])) == 0.0
