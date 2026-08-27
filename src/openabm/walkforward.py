"""Walk-forward validation scaffold.

Why this module exists:
    Phase 4 peer-review demands temporal cross-validation, not a random
    shuffle. Random splits leak future information through shared graph
    structure and correlated market regimes. Walk-forward:

        fold 1: train [2022-01..2023-10] val [2023-Q4] test [2024-Q1]
        fold 2: train [2022-04..2024-01] val [2024-Q1] test [2024-Q2]
        ...
        fold 6: train [2023-04..2025-01] val [2025-Q1] test [2025-Q2]
        (held-out: 2025-Q3..Q4 — starts exactly where the last default
        fold ends; assert_no_leak(folds, held_out=...) enforces that no
        fold window overlaps it)

    This module provides the *scaffold*: fold generator, per-baseline
    evaluation loop, metric aggregation. It intentionally does NOT run
    PPO retraining or re-calibration per fold — those need A100 time
    (Task A10). Real retraining slots into `run_walkforward` once the
    training hook is unblocked.

Scope (this file):
    - fold_generator(start, end, train_months, val_months, test_months)
    - TemporalFold / WalkForwardResult dataclasses
    - held_out_fold() returning the locked 2025-Q3..Q4 slice
    - run_walkforward(baselines, events, folds) — evaluates the four
      baselines from baselines.py on each fold's test partition.

Not in scope:
    - Per-fold PPO retrain (GPU job).
    - Per-fold Bayesian re-calibration (needs A5 integration at scale).
    - Ablation runs.
    - Paper tables export.

Public API:
    TemporalFold, WalkForwardResult
    fold_generator(...) -> list[TemporalFold]
    held_out_fold() -> TemporalFold
    run_walkforward(baselines, events, folds, *, fingerprint_fn=None,
                     threshold=0.5, seed=42) -> WalkForwardResult
    assert_no_leak(folds, held_out=None) -> None
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import structlog

from openabm.baselines import Baseline
from openabm.fingerprint import StructuralFingerprint, new_zero_vector, set_slot
from openabm.ground_truth import GroundTruthEvent

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Fold types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TemporalFold:
    """One train/val/test window.

    All six boundaries are ISO 8601 date strings (YYYY-MM-DD). `train_end`
    is exclusive; `val_start` == `train_end` is the expected wiring so
    there is no gap between partitions.
    """

    fold_id: int
    train_start: str
    train_end: str
    val_start: str
    val_end: str
    test_start: str
    test_end: str
    label: str = ""

    def __post_init__(self) -> None:
        # val_start == val_end is allowed (empty val window) — the final
        # held-out fold uses this to skip validation altogether.
        ok = (
            self.train_start
            < self.train_end
            <= self.val_start
            <= self.val_end
            <= self.test_start
            < self.test_end
        )
        if not ok:
            raise ValueError(f"Fold {self.fold_id} boundaries out of order: {self}")


@dataclass
class FoldMetrics:
    """Per-fold per-baseline metrics.

    Precision/recall/F1 computed at a fixed threshold. Positives count is
    kept so aggregation can weight folds by test-set size.
    """

    fold_id: int
    baseline_name: str
    n_test: int
    n_positive: int
    precision: float
    recall: float
    f1: float


@dataclass
class WalkForwardResult:
    """Aggregate result of a walk-forward run."""

    folds: list[TemporalFold]
    per_fold: list[FoldMetrics] = field(default_factory=list)

    def for_baseline(self, baseline_name: str) -> list[FoldMetrics]:
        return [m for m in self.per_fold if m.baseline_name == baseline_name]

    def summary(self, baseline_name: str) -> dict[str, float]:
        """Mean ± std (population) for precision / recall / F1."""
        rows = self.for_baseline(baseline_name)
        if not rows:
            return {
                "precision_mean": float("nan"),
                "precision_std": float("nan"),
                "recall_mean": float("nan"),
                "recall_std": float("nan"),
                "f1_mean": float("nan"),
                "f1_std": float("nan"),
                "n_folds": 0,
            }
        prec = np.array([r.precision for r in rows])
        rec = np.array([r.recall for r in rows])
        f1 = np.array([r.f1 for r in rows])
        return {
            "precision_mean": float(prec.mean()),
            "precision_std": float(prec.std()),
            "recall_mean": float(rec.mean()),
            "recall_std": float(rec.std()),
            "f1_mean": float(f1.mean()),
            "f1_std": float(f1.std()),
            "n_folds": len(rows),
        }


# ---------------------------------------------------------------------------
# Fold generator
# ---------------------------------------------------------------------------


def _add_months(d: date, months: int) -> date:
    """Add a number of months, clamping day to end-of-month if needed."""
    y = d.year + (d.month - 1 + months) // 12
    m = (d.month - 1 + months) % 12 + 1
    # Clamp day to the last valid day of target month.
    last = _last_day_of_month(y, m)
    return date(y, m, min(d.day, last))


def _last_day_of_month(year: int, month: int) -> int:
    if month == 12:
        return 31
    next_m = date(year, month + 1, 1)
    return (next_m - timedelta(days=1)).day


def fold_generator(
    train_start: str = "2022-01-01",
    first_test_start: str = "2024-01-01",
    train_months: int = 27,
    val_months: int = 3,
    test_months: int = 3,
    n_folds: int = 6,
    step_months: int = 3,
) -> list[TemporalFold]:
    """Roll the train/val/test window forward in ``step_months`` increments.

    The defaults produce six quarterly folds covering 2024-Q1..2025-Q2:

        fold 1: train 2022-01-01..2023-10-01, val 2023-10-01..2024-01-01,
                test  2024-01-01..2024-04-01
        fold 6: train 2023-04-01..2025-01-01, val 2025-01-01..2025-04-01,
                test  2025-04-01..2025-07-01

    The last default fold ends exactly at the start of ``held_out_fold()``
    (2025-07-01), so the held-out window stays outside every default
    train/val/test partition. An earlier default (first_test_start
    2024-07-01) let folds 5-6 spill test/val windows into the held-out
    slice; pass ``held_out_fold()`` to ``assert_no_leak`` to catch any
    such custom schedule.

    Raises ValueError if `n_folds` < 1.
    """
    if n_folds < 1:
        raise ValueError("n_folds must be ≥ 1")

    t0 = date.fromisoformat(train_start)
    test_start_0 = date.fromisoformat(first_test_start)
    # Derive val_start_0 = test_start_0 - val_months; train_end_0 == val_start_0.
    val_start_0 = _add_months(test_start_0, -val_months)
    # `train_months` is honoured, not decorative: the first train window ends
    # at val_start_0, so its start is val_start_0 - train_months. It was
    # previously ignored (train_start was used verbatim), so the declared
    # 27-month default silently became whatever train_start implied.
    t0 = max(t0, _add_months(val_start_0, -train_months))

    folds: list[TemporalFold] = []
    for i in range(n_folds):
        shift = i * step_months
        ts = _add_months(t0, shift)
        ve = _add_months(test_start_0, shift)
        vs = _add_months(val_start_0, shift)
        te_start = _add_months(test_start_0, shift)
        te_end = _add_months(test_start_0, shift + test_months)
        # train_end == val_start; val_end == test_start.
        folds.append(
            TemporalFold(
                fold_id=i + 1,
                train_start=ts.isoformat(),
                train_end=vs.isoformat(),
                val_start=vs.isoformat(),
                val_end=ve.isoformat(),
                test_start=te_start.isoformat(),
                test_end=te_end.isoformat(),
                label=f"fold_{i + 1}",
            )
        )
    return folds


def held_out_fold() -> TemporalFold:
    """Locked final held-out window: 2025-Q3..Q4.

    The guarantee is enforced, not assumed: callers must keep this window
    out of every fold's train/val/test partition and can prove it with
    ``assert_no_leak(folds, held_out=held_out_fold())``. The default
    ``fold_generator()`` schedule ends exactly where this window starts.
    """
    return TemporalFold(
        fold_id=0,
        train_start="2022-01-01",
        train_end="2025-07-01",
        val_start="2025-07-01",
        val_end="2025-07-01",
        test_start="2025-07-01",
        test_end="2026-01-01",
        label="final_heldout",
    )


# ---------------------------------------------------------------------------
# Safety check — refuse to run if any fold has future leakage
# ---------------------------------------------------------------------------


def assert_no_leak(folds: list[TemporalFold], held_out: TemporalFold | None = None) -> None:
    """Raise if any fold's test window precedes or overlaps its train_end.

    The post_init check on TemporalFold guarantees ordering within one
    fold; this check is for the cross-fold case (two folds where fold
    B's train window contains fold A's test window) which would be
    acceptable normally — what we forbid is test_start < train_end
    within the same fold.

    When ``held_out`` is given, additionally raise if any fold's overall
    window [train_start, test_end) overlaps the held-out test window —
    a fold that trains, validates OR tests inside the held-out slice
    makes the held-out number dependent on model selection.
    """
    for f in folds:
        if f.test_start < f.train_end:
            raise ValueError(
                f"Fold {f.fold_id}: test_start={f.test_start} precedes "
                f"train_end={f.train_end}; future data in training."
            )
        if f.val_start < f.train_end:
            raise ValueError(
                f"Fold {f.fold_id}: val_start={f.val_start} precedes " f"train_end={f.train_end}."
            )
        if held_out is not None:
            # Half-open windows: overlap iff start < other_end and end > other_start.
            if f.train_start < held_out.test_end and f.test_end > held_out.test_start:
                raise ValueError(
                    f"Fold {f.fold_id}: window [{f.train_start}, {f.test_end}) overlaps "
                    f"held-out [{held_out.test_start}, {held_out.test_end}); the held-out "
                    "slice must stay outside every fold."
                )


# ---------------------------------------------------------------------------
# Event → fingerprint adapter
# ---------------------------------------------------------------------------


FingerprintFn = Callable[[GroundTruthEvent], StructuralFingerprint]


def default_fingerprint_fn(event: GroundTruthEvent) -> StructuralFingerprint:
    """Cheap deterministic fingerprint from a GroundTruthEvent.

    The ground-truth registry doesn't store a full event graph, so we
    can't compute the real fingerprint here.
    Instead we encode the event's category/attack_class + impact into
    fingerprint slots so baselines see a non-trivial signal.

    This is an ADAPTER, not a production fingerprint. Real scaling
    plugs in fingerprint_from_bundle when events come with
    reconstructed sub-graphs.
    """
    vec = new_zero_vector()
    # Map attack_class → fingerprint signal slots.
    if event.attack_class == "mixer_launderer":
        set_slot(vec, "lin_mixer", 0.8)
    elif event.attack_class == "validator_compromiser":
        set_slot(vec, "motif_star_out3", 0.7)
        set_slot(vec, "lin_validator", 0.6)
    elif event.attack_class == "regulatory_arbitrageur":
        set_slot(vec, "lin_bridge", 0.7)
        set_slot(vec, "jur_ofac_origin", 0.5)
    elif event.attack_class == "cex_offramp_seeker":
        set_slot(vec, "lin_cex", 0.8)
    elif event.attack_class == "infrastructure_compromiser":
        set_slot(vec, "lin_contract", 0.8)
    elif event.attack_class == "entity_lineage_evader":
        set_slot(vec, "lin_dex", 0.5)
        set_slot(vec, "lin_bridge", 0.5)
    elif event.attack_class == "ai_agent_coordinator":
        set_slot(vec, "temp_burst_count", 0.9)
    # Sanctioned / OFAC tag lifts an orthogonal slot.
    if event.jurisdiction == "ofac":
        set_slot(vec, "lin_sanctioned", 0.7)
        set_slot(vec, "jur_ofac_origin", 0.7)
    # Impact on the volume slot (log1p-scaled, clamped to [0, 1]).
    if event.impact_usd:
        impact_log = min(np.log1p(event.impact_usd) / 25.0, 1.0)
        set_slot(vec, "meta_total_volume_usd_log", float(impact_log))
    return StructuralFingerprint(
        vec=vec,
        aux={"chain": event.chain, "date": event.date},
        label=event.name,
    )


# ---------------------------------------------------------------------------
# Scoring + metrics
# ---------------------------------------------------------------------------


def _prf(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    """Precision / recall / F1 for a binary classifier.

    Binary-only. Zero-division handled: precision/recall returns 0.0 when
    denominator is 0 (no positives predicted / no actual positives).
    """
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return float(prec), float(rec), float(f1)


# ---------------------------------------------------------------------------
# Main entry point — run_walkforward
# ---------------------------------------------------------------------------


def run_walkforward(
    baselines: list[Baseline],
    events: list[GroundTruthEvent],
    folds: list[TemporalFold] | None = None,
    *,
    fingerprint_fn: FingerprintFn | None = None,
    threshold: float = 0.5,
    seed: int = 42,
    positive_attack_classes: tuple[str, ...] = (
        "mixer_launderer",
        "validator_compromiser",
        "regulatory_arbitrageur",
        "cex_offramp_seeker",
        "infrastructure_compromiser",
        "entity_lineage_evader",
        "ai_agent_coordinator",
        "evolving_mixer",
    ),
) -> WalkForwardResult:
    """Run the walk-forward evaluation.

    Parameters
    ----------
    baselines : list[Baseline]
        Already-constructed baseline instances. No training happens here
        — baselines.py baselines are rule-based or stateless. Real PPO
        retrain per fold is the A10 GPU job.
    events : list[GroundTruthEvent]
        Ground-truth registry to split by date.
    folds : list[TemporalFold] | None
        If None, uses `fold_generator()` defaults (6 quarterly folds).
    fingerprint_fn : callable
        Event → StructuralFingerprint. Defaults to the cheap adapter
        above; real runs can inject the production fingerprint builder.
    threshold : float
        Classification threshold in [0, 1]. 0.5 matches baselines'
        bounded-score contract.
    seed : int
        Reserved for stochastic baselines (RandomBaseline already reads
        its own seed; we pass ours through to future stochastic ones
        and keep the API deterministic).
    positive_attack_classes : tuple[str, ...]
        Event attack_classes treated as positive label = 1. The eight
        archetype names cover the cases we actually care about; anything
        else (``"other"``, empty) is label = 0.

    Returns
    -------
    WalkForwardResult
        Per-fold per-baseline metrics + fold list for summary().
    """
    rng = np.random.default_rng(seed)  # noqa: F841 — reserved for stochastic baselines
    if folds is None:
        folds = fold_generator()
    # Enforce the held-out guarantee on the production path, not only in
    # tests: a caller-supplied schedule that spills into the held-out window
    # must fail here rather than quietly report contaminated metrics.
    assert_no_leak([f for f in folds if f.label != "final_heldout"], held_out=held_out_fold())

    fp_fn = fingerprint_fn or default_fingerprint_fn

    result = WalkForwardResult(folds=folds)
    positive_set = set(positive_attack_classes)

    for fold in folds:
        test_events = [e for e in events if fold.test_start <= e.date < fold.test_end]
        if not test_events:
            logger.warning(
                "walkforward_empty_fold",
                fold_id=fold.fold_id,
                test_start=fold.test_start,
                test_end=fold.test_end,
            )
            for b in baselines:
                result.per_fold.append(
                    FoldMetrics(
                        fold_id=fold.fold_id,
                        baseline_name=b.name,
                        n_test=0,
                        n_positive=0,
                        precision=0.0,
                        recall=0.0,
                        f1=0.0,
                    )
                )
            continue

        fingerprints = [fp_fn(e) for e in test_events]
        y_true = np.array(
            [1 if e.attack_class in positive_set else 0 for e in test_events],
            dtype=np.int64,
        )
        n_pos = int(y_true.sum())

        for b in baselines:
            scores = b.classify_batch(fingerprints)
            y_pred = (scores >= threshold).astype(np.int64)
            prec, rec, f1 = _prf(y_true, y_pred)
            result.per_fold.append(
                FoldMetrics(
                    fold_id=fold.fold_id,
                    baseline_name=b.name,
                    n_test=len(test_events),
                    n_positive=n_pos,
                    precision=prec,
                    recall=rec,
                    f1=f1,
                )
            )

    logger.info(
        "walkforward_complete",
        n_folds=len(folds),
        n_baselines=len(baselines),
        total_rows=len(result.per_fold),
    )
    return result
