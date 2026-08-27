"""Replay experiment framework — end-to-end measurement pipeline.

Glues world_state + constraints + fingerprint + ground-truth into a single
reproducible experiment:

    ReplayExperiment(snapshot, abm_runner, ground_truth)
        .run(duration_days, match_threshold=0.7)
        → ReplayResult(coverage, precision, lead_time, per_event)

`abm_runner` is injected (callable). Phase 1 accepts a stub; Phase 2
plugs the parametrized-agent simulator in without changing this pipeline.

Metrics emitted are honest, peer-review-grade:
    - Strict coverage: fraction of real events with ANY ABM match ≥ threshold
    - Per-event P/R: per real event, best ABM match score
    - Lead time: days between ABM-event timestamp and real-event timestamp
    - Bootstrap CI: 95% on coverage and precision via resampling

Phase 3 calibration reads ReplayResult's `per_event_scores` as observables.
Phase 4 walk-forward wraps this class over temporal folds.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import structlog

from openabm.fingerprint import (
    EventBundle,
    StructuralFingerprint,
    fingerprint_from_bundle,
    match_score,
)

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Protocols — the simulator is injected, not hard-wired.
# ---------------------------------------------------------------------------


class WorldState(Protocol):
    """Minimal snapshot interface the replay pipeline needs.

    BaseSnapshot (and its concrete subclasses EthereumSnapshot / TronSnapshot)
    satisfies this. Keeping the protocol here lets Phase 2 pass a lighter
    in-memory state without importing world_state.
    """

    snapshot_date: str | None


AbmRunner = Callable[[WorldState, int], list[EventBundle]]
"""Signature: runner(snapshot, duration_days) -> list of simulated events."""


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PerEventScore:
    """Best match an ABM event had against one real event."""

    real_label: str
    best_abm_label: str | None
    best_score: float
    lead_time_days: float | None  # None if no match or no timestamp in ABM event


@dataclass(frozen=True)
class ReplayResult:
    """Immutable summary of a replay run.

    All primitives are serialisable to JSON for the publications/ benchmark
    directory. See `to_dict()` below for the writer format.
    """

    coverage_strict: float  # fraction of real events matched
    coverage_ci_lo: float
    coverage_ci_hi: float
    precision: float  # fraction of ABM events that hit a real
    precision_ci_lo: float
    precision_ci_hi: float
    lead_time_median_days: float
    n_real: int
    n_abm: int
    threshold: float
    per_event: tuple[PerEventScore, ...] = field(default_factory=tuple)
    snapshot_date: str | None = None

    def to_dict(self) -> dict:
        return {
            "coverage_strict": self.coverage_strict,
            "coverage_ci_lo": self.coverage_ci_lo,
            "coverage_ci_hi": self.coverage_ci_hi,
            "precision": self.precision,
            "precision_ci_lo": self.precision_ci_lo,
            "precision_ci_hi": self.precision_ci_hi,
            "lead_time_median_days": self.lead_time_median_days,
            "n_real": self.n_real,
            "n_abm": self.n_abm,
            "threshold": self.threshold,
            "snapshot_date": self.snapshot_date,
            "per_event": [
                {
                    "real_label": p.real_label,
                    "best_abm_label": p.best_abm_label,
                    "best_score": p.best_score,
                    "lead_time_days": p.lead_time_days,
                }
                for p in self.per_event
            ],
        }


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------


@dataclass
class ReplayExperiment:
    """Reproducible replay experiment.

    Construction binds state. Call `.run(...)` to produce a ReplayResult.
    Two runs with the same snapshot + runner + seed + ground_truth are
    bit-identical on metrics (tested).
    """

    snapshot: WorldState
    abm_runner: AbmRunner
    ground_truth: list[EventBundle]
    bootstrap_iters: int = 1000

    def run(
        self,
        duration_days: int = 180,
        match_threshold: float = 0.7,
        rng_seed: int = 0,
    ) -> ReplayResult:
        """Execute the pipeline end-to-end.

        Args:
            duration_days: ABM simulated horizon in days.
            match_threshold: cosine-based match_score above which an ABM
                event is considered to predict a real event. Default 0.7
                is a permissive floor; Phase 4 tunes per walk-forward fold.
            rng_seed: for bootstrap resampling only — the ABM runner itself
                must be deterministic if reproducibility is required.
        """
        abm_events = self.abm_runner(self.snapshot, duration_days)
        logger.info(
            "replay_abm_runner_done",
            n_abm=len(abm_events),
            n_real=len(self.ground_truth),
            duration_days=duration_days,
        )

        # Fingerprint both sides. Ordering is preserved.
        abm_fps: list[StructuralFingerprint] = [
            fingerprint_from_bundle(b, label=getattr(b, "label", f"abm_{i}"))
            for i, b in enumerate(abm_events)
        ]
        real_fps: list[StructuralFingerprint] = [
            fingerprint_from_bundle(b, label=getattr(b, "label", f"real_{i}"))
            for i, b in enumerate(self.ground_truth)
        ]

        per_event = _compute_per_event_scores(
            real_events=self.ground_truth,
            real_fps=real_fps,
            abm_events=abm_events,
            abm_fps=abm_fps,
        )

        # Coverage: fraction of real events with best_score ≥ threshold.
        if per_event:
            hits = [1 if p.best_score >= match_threshold else 0 for p in per_event]
            coverage = float(np.mean(hits))
            cov_lo, cov_hi = _bootstrap_mean_ci(hits, self.bootstrap_iters, rng_seed)
        else:
            coverage = 0.0
            cov_lo, cov_hi = 0.0, 0.0

        # Precision: fraction of ABM events whose best match with any real
        # event clears the threshold. Empty ABM → precision undefined, set 0.
        if abm_fps and real_fps:
            abm_hit_flags = []
            for a_fp in abm_fps:
                best = 0.0
                for r_fp in real_fps:
                    best = max(best, match_score(a_fp, r_fp))
                abm_hit_flags.append(1 if best >= match_threshold else 0)
            precision = float(np.mean(abm_hit_flags))
            prec_lo, prec_hi = _bootstrap_mean_ci(abm_hit_flags, self.bootstrap_iters, rng_seed + 1)
        else:
            precision = 0.0
            prec_lo, prec_hi = 0.0, 0.0

        lead_times = [p.lead_time_days for p in per_event if p.lead_time_days is not None]
        lead_median = float(np.median(lead_times)) if lead_times else 0.0

        return ReplayResult(
            coverage_strict=coverage,
            coverage_ci_lo=cov_lo,
            coverage_ci_hi=cov_hi,
            precision=precision,
            precision_ci_lo=prec_lo,
            precision_ci_hi=prec_hi,
            lead_time_median_days=lead_median,
            n_real=len(self.ground_truth),
            n_abm=len(abm_events),
            threshold=match_threshold,
            per_event=tuple(per_event),
            snapshot_date=getattr(self.snapshot, "snapshot_date", None),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _compute_per_event_scores(
    real_events: list[EventBundle],
    real_fps: list[StructuralFingerprint],
    abm_events: list[EventBundle],
    abm_fps: list[StructuralFingerprint],
) -> list[PerEventScore]:
    """For each real event, find the best-matching ABM forecast."""
    out: list[PerEventScore] = []
    for r_evt, r_fp in zip(real_events, real_fps, strict=False):
        best_score = 0.0
        best_label: str | None = None
        best_lead_days: float | None = None
        for a_evt, a_fp in zip(abm_events, abm_fps, strict=False):
            s = match_score(r_fp, a_fp)
            if s > best_score:
                best_score = s
                best_label = a_fp.label
                best_lead_days = _lead_time_days(a_evt, r_evt)
        out.append(
            PerEventScore(
                real_label=r_fp.label,
                best_abm_label=best_label,
                best_score=best_score,
                lead_time_days=best_lead_days,
            )
        )
    return out


def _lead_time_days(abm_evt: EventBundle, real_evt: EventBundle) -> float | None:
    """Difference (real_t − abm_t) in days.

    Positive = ABM preceded real (forecast).
    Negative = ABM hindsight.
    None if either event lacks a meaningful timestamp.
    """
    abm_ts = _first_timestamp(abm_evt)
    real_ts = _first_timestamp(real_evt)
    if abm_ts is None or real_ts is None:
        return None
    return (real_ts - abm_ts) / 86400.0


def _first_timestamp(evt: EventBundle) -> int | None:
    for _s, _d, ts, _a, _ac in evt.edges:
        if ts:
            return ts
    return None


def _bootstrap_mean_ci(
    samples: list[int],
    n_iters: int,
    rng_seed: int,
    ci: float = 0.95,
) -> tuple[float, float]:
    """Bootstrap 95% CI on the sample mean.

    Returns (lo, hi). Degenerate inputs (empty / constant) return the
    point estimate as both bounds — avoids NaN poisoning in paper tables.
    """
    if not samples:
        return (0.0, 0.0)
    rng = np.random.default_rng(rng_seed)
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 1:
        return (float(arr[0]), float(arr[0]))
    means = np.empty(n_iters, dtype=np.float64)
    n = arr.size
    for i in range(n_iters):
        idx = rng.integers(0, n, size=n)
        means[i] = arr[idx].mean()
    alpha = (1 - ci) / 2
    lo = float(np.quantile(means, alpha))
    hi = float(np.quantile(means, 1 - alpha))
    return lo, hi


# ---------------------------------------------------------------------------
# Trivial ABM runner for wiring tests
# ---------------------------------------------------------------------------


def null_abm_runner(_snapshot: WorldState, _duration_days: int) -> list[EventBundle]:
    """Runner that produces zero ABM events. Useful for:
    - Phase 1 smoke tests — pipeline works with empty forecasts.
    - Phase 4 ablation baseline — coverage should be 0%, precision 0%.
    """
    return []
