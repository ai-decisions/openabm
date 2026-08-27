"""Baseline detectors for Phase 4 comparison.

The paper claim "ABM contributes above baseline" requires baselines to
compare against. This module provides cheap, deterministic baselines so
Phase 4 ablations can report `delta_vs_baseline` with 95% CI.

Every baseline implements the same `Baseline` protocol:

    classify(fingerprint: StructuralFingerprint) -> float
        Returns a score in [0, 1] — probability the event is
        AML-suspicious. ReplayExperiment can threshold this.

Baselines intentionally do NOT touch world_state or constraints —
they're pure functions of the fingerprint so Phase 4 walk-forward can
evaluate them at scale without rebuilding the simulator.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from openabm.fingerprint import FEATURE_DIM, StructuralFingerprint, get_slot

# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


class Baseline(ABC):
    """Abstract baseline.

    Concrete classes live below; extend by subclassing and implementing
    `classify`. The class name ends up in paper tables — keep it short.
    """

    name: str = "base"
    description: str = ""

    @abstractmethod
    def classify(self, fingerprint: StructuralFingerprint) -> float:
        """Return probability of AML-suspicious classification in [0, 1]."""

    def classify_batch(self, fingerprints: list[StructuralFingerprint]) -> np.ndarray:
        return np.array([self.classify(fp) for fp in fingerprints], dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Random — true null baseline.
# ---------------------------------------------------------------------------


@dataclass
class RandomBaseline(Baseline):
    """Samples a score uniformly from [0, 1] with a fixed seed.

    Not useful as a detector; it's the nullish floor — any useful method
    must beat this at p<0.05 on held-out events.
    """

    name: str = "random"
    description: str = "Uniform random score in [0, 1]; nullish floor."
    seed: int = 42
    _rng: np.random.Generator = field(init=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    def classify(self, fingerprint: StructuralFingerprint) -> float:
        _ = fingerprint
        return float(self._rng.random())


# ---------------------------------------------------------------------------
# 2. Rule-based AML heuristic — industry-standard compliance pattern.
# ---------------------------------------------------------------------------


@dataclass
class RuleBasedAml(Baseline):
    """Compliance-team-style rule-based detector.

    Mimics what a TRM / Chainalysis KYT rule engine looks like: high
    fan-out, fast tx velocity, mixer exposure, sanctions touch. Each rule
    adds 0.20 up to 1.00. Not learned; its ceiling is the ceiling of the
    chosen rules.

    Phase 4 uses this as the "industry-practice baseline" in the paper
    table next to ABM + random.
    """

    name: str = "rule_based_aml"
    description: str = "Five fincrime rules: fan-out, velocity, mixer, OFAC, structuring."

    # Tunable thresholds are exposed so Phase 4 can sensitivity-analyse them.
    high_fanout_threshold: float = 0.5  # motif_star_out3 slot
    fast_velocity_threshold: float = 0.6  # temp_burst_count slot
    mixer_exposure_threshold: float = 0.05  # lin_mixer slot
    ofac_touch_threshold: float = 0.05  # jur_ofac_origin or lin_sanctioned
    structuring_volume_threshold: float = 0.7  # meta_total_volume_usd_log

    def classify(self, fingerprint: StructuralFingerprint) -> float:
        vec = fingerprint.vec
        score = 0.0
        if get_slot(vec, "motif_star_out3") >= self.high_fanout_threshold:
            score += 0.20
        if get_slot(vec, "temp_burst_count") >= self.fast_velocity_threshold:
            score += 0.20
        if get_slot(vec, "lin_mixer") >= self.mixer_exposure_threshold:
            score += 0.20
        ofac_signal = max(
            get_slot(vec, "jur_ofac_origin"),
            get_slot(vec, "lin_sanctioned"),
        )
        if ofac_signal >= self.ofac_touch_threshold:
            score += 0.20
        if get_slot(vec, "meta_total_volume_usd_log") >= self.structuring_volume_threshold:
            score += 0.20
        return min(score, 1.0)


# ---------------------------------------------------------------------------
# 3. Linear classifier — any scalar output on fingerprint vec.
# ---------------------------------------------------------------------------


@dataclass
class LinearBaseline(Baseline):
    """Weighted sum of fingerprint slots passed through sigmoid.

    Meant as a placeholder for a calibrated logistic model fit in Phase 4.
    For the skeleton we set weights to emphasise the intuitive signal slots:
    mixer, sanctioned, star_out, burst. Phase 4 will replace weights with
    a logistic-regression fit on the shipped ground-truth registry.
    """

    name: str = "linear"
    description: str = "Sigmoid(w · fingerprint) with heuristic weights."

    # Sentinel default lets __post_init__ distinguish "not provided" from
    # "caller passed all-zeros on purpose". np.empty(0) is treated as
    # "fill with heuristic prior".
    weights: np.ndarray = field(default_factory=lambda: np.empty(0))

    def __post_init__(self) -> None:
        if self.weights.size != FEATURE_DIM:
            self.weights = np.zeros(FEATURE_DIM, dtype=np.float64)
            self._seed_default_weights()

    def _seed_default_weights(self) -> None:
        """Heuristic prior — Phase 4 will fit proper weights via LR."""
        from openabm.fingerprint import _SLOT_INDEX

        emphasise = {
            "lin_mixer": 2.0,
            "lin_sanctioned": 2.5,
            "jur_ofac_origin": 2.0,
            "motif_star_out3": 1.0,
            "temp_burst_count": 1.5,
            "rad_1hop": 0.8,
            "flow_btc_share": 0.3,
            "meta_mixer_touches": 1.2,
        }
        for name, w in emphasise.items():
            if name in _SLOT_INDEX:
                self.weights[_SLOT_INDEX[name]] = w

    def classify(self, fingerprint: StructuralFingerprint) -> float:
        logit = float(np.dot(self.weights, fingerprint.vec))
        return 1.0 / (1.0 + float(np.exp(-logit)))


# ---------------------------------------------------------------------------
# 4. No-ABM detector stub — placeholder for a pretrained GNN in inference.
# ---------------------------------------------------------------------------


@dataclass
class NoAbmDetector(Baseline):
    """Stand-in for a pretrained GNN detector used alone.

    Signature matches the other baselines so Phase 4 can swap it in. The
    real class loads the .pt checkpoint; skeleton here returns a constant
    neutral score so integration tests pass without model weights on disk.
    """

    name: str = "no_abm_gnn"
    description: str = "Pretrained GNN detector (without ABM augmentation) — stub."
    default_score: float = 0.5
    checkpoint_path: str | None = None  # Phase 4 fills this in.

    def classify(self, fingerprint: StructuralFingerprint) -> float:
        _ = fingerprint
        # Real inference path lands when Phase 4 reconstructs a small
        # graph view from the fingerprint's aux dict and feeds it through
        # the GNN. Until then we return a neutral score to avoid silent
        # bias in Phase 4 tables.
        return float(self.default_score)


# ---------------------------------------------------------------------------
# Registry + factory
# ---------------------------------------------------------------------------


_BASELINES: dict[str, type[Baseline]] = {
    "random": RandomBaseline,
    "rule_based_aml": RuleBasedAml,
    "linear": LinearBaseline,
    "no_abm_gnn": NoAbmDetector,
}


def build_baseline(name: str, **overrides: Any) -> Baseline:
    """Factory — returns a fresh baseline. Overrides forwarded to dataclass."""
    if name not in _BASELINES:
        raise KeyError(f"Unknown baseline {name!r}. Options: {list(_BASELINES)}")
    return _BASELINES[name](**overrides)


def list_baselines() -> tuple[str, ...]:
    """Stable ordered tuple of baseline names."""
    return tuple(_BASELINES.keys())
