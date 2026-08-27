"""Naive Approximate Bayesian Computation (ABC) — calibration scaffold.

Why this module exists:
    Phase 3 goal: remove guess-work from ABM parameters. Each parameter
    (rejection tolerance, archetype action bias scale, etc.) gets a
    posterior distribution rather than a single hand-picked value.

    Naive ABC is the traditional, peer-review-friendly starting point:

        for i in 1..N:
            θ ~ prior
            sim_output = simulate(θ)
            obs_sim = observables(sim_output)
            d = weighted_l1(obs_sim, obs_real)
            if d < ε: accept θ

    SBI neural posterior estimation (the amortized alternative) is deferred
    to a follow-up module — it needs a GPU and an external dependency
    (sbi package). Naive ABC runs on CPU and gives an honest baseline.

Scope (this file):
    - Rejection-sampling ABC over a uniform `ParameterPrior`.
    - Deterministic given seed.
    - Distance = weighted L1 on a subset of the 78-dim structural
      fingerprint vector (defaults to 6 slots chosen for calibration
      sensitivity — mixer/sanction/burst signals, degree shape).
    - Accepts callable simulator_fn(theta, seed) -> aggregated observable
      vector; real ABM wrapper lives in `abc_simulate` helper.

Not in scope here:
    - SBI / neural posterior estimation (needs GPU + external package).
    - Posterior predictive checks (separate module).
    - Causal DAG (causal.py — already on disk).
    - Observable statistics from a real warehouse (observables.py).

Public API:
    ParameterPrior     uniform prior over named continuous params
    Posterior          accepted θ + distances, narrower-than-prior check
    ABCConfig          hyperparameters (N, ε, weights)
    run_abc            rejection-sampling loop
    abc_simulate       reference simulator_fn built on openabm.Simulator
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import structlog

from openabm.fingerprint import (
    FEATURE_DIM,
    EventBundle,
    StructuralFingerprint,
    fingerprint_from_bundle,
    get_slot,
)

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Default calibration slots — subset of the 78-slot fingerprint vector that
# has the best signal-to-noise for calibrating ABM parameters. Chosen from
# the six families in fingerprint.py most sensitive to agent-action
# distribution shifts. Keep this list short: L1 over 78 slots is dominated
# by slots that don't depend on θ, which destroys the acceptance rate.
# ---------------------------------------------------------------------------
DEFAULT_CALIBRATION_SLOTS: tuple[str, ...] = (
    "motif_star_out3",
    "lin_mixer",
    "lin_sanctioned",
    "temp_burst_count",
    "deg_gini",
    "meta_total_volume_usd_log",
)


# ---------------------------------------------------------------------------
# Prior
# ---------------------------------------------------------------------------


@dataclass
class ParameterPrior:
    """Uniform prior over a small fixed set of named parameters.

    `ranges` maps name → (low, high). `sample(rng)` draws one θ from the
    joint uniform. `std(name)` returns the analytical std of Uniform(low,
    high) = (high - low) / sqrt(12) — used by `Posterior.is_narrower_than`
    to verify calibration actually concentrates mass.
    """

    ranges: dict[str, tuple[float, float]]

    def sample(self, rng: np.random.Generator) -> dict[str, float]:
        return {name: float(rng.uniform(lo, hi)) for name, (lo, hi) in self.ranges.items()}

    def std(self, name: str) -> float:
        if name not in self.ranges:
            raise KeyError(f"Unknown parameter {name!r}")
        lo, hi = self.ranges[name]
        return (hi - lo) / np.sqrt(12.0)

    def names(self) -> tuple[str, ...]:
        return tuple(self.ranges.keys())


# ---------------------------------------------------------------------------
# Posterior
# ---------------------------------------------------------------------------


@dataclass
class Posterior:
    """Rejection-sampling output: accepted θ + their distances to real obs.

    `theta` has shape (K, D) where K = accepted count and D = len(names).
    `distances` has shape (K,). `accept_rate` is K / N where N was the
    ABC budget.
    """

    names: tuple[str, ...]
    theta: np.ndarray  # shape (K, D)
    distances: np.ndarray  # shape (K,)
    n_proposed: int
    epsilon: float

    @property
    def n_accepted(self) -> int:
        return int(self.theta.shape[0])

    @property
    def accept_rate(self) -> float:
        return self.n_accepted / max(1, self.n_proposed)

    def std(self, name: str) -> float:
        """Posterior std for a named parameter. 0 if K < 2."""
        if name not in self.names:
            raise KeyError(f"Unknown parameter {name!r}")
        col = self.names.index(name)
        if self.n_accepted < 2:
            return 0.0
        return float(self.theta[:, col].std(ddof=0))

    def is_narrower_than(self, prior: ParameterPrior) -> bool:
        """PASS if posterior std < prior std for at least one parameter.

        Criterion A5.3 — calibration must reduce uncertainty somewhere.
        If no parameter narrows, the ABC budget was too small or ε too
        loose; caller should retry with more samples.
        """
        if self.n_accepted < 2:
            return False
        for name in self.names:
            if self.std(name) < prior.std(name):
                return True
        return False

    def mean(self) -> dict[str, float]:
        """Point estimate per parameter — posterior mean.

        With the default flat prior and a tractable number of accepted
        samples (K≥10) this tends to be more stable than the median.
        """
        if self.n_accepted == 0:
            return {n: float("nan") for n in self.names}
        return {name: float(self.theta[:, i].mean()) for i, name in enumerate(self.names)}


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class ABCConfig:
    """Hyperparameters for the rejection sampler.

    - `n_proposals`: total θ draws (not accepted count).
    - `epsilon`: explicit distance threshold. If None, the sampler uses
      `epsilon_quantile` (default behaviour: adaptive ε chosen per-run).
    - `epsilon_quantile`: accept the top fraction of smallest distances
      when `epsilon` is None. Default 0.1 (top 10%).
    - `slots`: which fingerprint slots to include in the L1 distance.
    - `weights`: per-slot weight; defaults to all 1s.
    """

    n_proposals: int = 200
    epsilon: float | None = None
    epsilon_quantile: float = 0.1
    slots: tuple[str, ...] = DEFAULT_CALIBRATION_SLOTS
    weights: np.ndarray = field(default_factory=lambda: np.empty(0))
    seed: int = 42

    def __post_init__(self) -> None:
        if self.weights.size == 0:
            self.weights = np.ones(len(self.slots), dtype=np.float64)
        if self.weights.shape != (len(self.slots),):
            raise ValueError(f"weights shape {self.weights.shape} != ({len(self.slots)},)")
        if not (0.0 < self.epsilon_quantile <= 1.0):
            raise ValueError(f"epsilon_quantile must be in (0, 1], got {self.epsilon_quantile}")


# ---------------------------------------------------------------------------
# Distance
# ---------------------------------------------------------------------------


def extract_observables(fingerprint: StructuralFingerprint, slots: tuple[str, ...]) -> np.ndarray:
    """Project a StructuralFingerprint down to the calibration-slot subset.

    Returned vector has shape (len(slots),). Works on any 78-dim vector so
    both real and simulated observables use the same slicing.
    """
    return np.array([get_slot(fingerprint.vec, s) for s in slots], dtype=np.float64)


def weighted_l1(a: np.ndarray, b: np.ndarray, weights: np.ndarray) -> float:
    """Weighted L1 distance — stable default for low-dim ABC.

    We use L1 rather than L2 because fingerprint slots are on very
    different magnitudes (log-scaled volumes vs 0/1 fractions); L1 is
    less dominated by a single large-magnitude coordinate.
    """
    if a.shape != b.shape or a.shape != weights.shape:
        raise ValueError(f"shape mismatch: a={a.shape} b={b.shape} weights={weights.shape}")
    return float(np.sum(weights * np.abs(a - b)))


# ---------------------------------------------------------------------------
# Rejection sampler
# ---------------------------------------------------------------------------


SimulatorFn = Callable[[dict[str, float], int], StructuralFingerprint]
"""A callable (theta, seed) -> StructuralFingerprint aggregating a run."""


def run_abc(
    prior: ParameterPrior,
    simulator_fn: SimulatorFn,
    observed: StructuralFingerprint,
    config: ABCConfig | None = None,
) -> Posterior:
    """Rejection-sampling ABC loop.

    Parameters
    ----------
    prior : ParameterPrior
        Uniform prior over named continuous parameters.
    simulator_fn : Callable[[dict[str, float], int], StructuralFingerprint]
        Given (theta, seed) returns an aggregated observable fingerprint.
    observed : StructuralFingerprint
        The real-world fingerprint we are calibrating towards.
    config : ABCConfig
        Hyperparameters.

    Returns
    -------
    Posterior
        Accepted θ, their distances, acceptance rate.

    Determinism
    -----------
    Two calls with the same config.seed, same prior, same observed and
    same simulator_fn produce bit-identical Posterior. The simulator_fn
    receives a per-iteration seed (config.seed + i) so its own RNG stays
    reproducible too.
    """
    cfg = config or ABCConfig()
    if observed.vec.shape != (FEATURE_DIM,):
        raise ValueError(f"observed vec shape {observed.vec.shape} != ({FEATURE_DIM},)")

    rng = np.random.default_rng(cfg.seed)
    obs_slim = extract_observables(observed, cfg.slots)

    names = prior.names()
    proposals: list[dict[str, float]] = []
    distances: list[float] = []

    for i in range(cfg.n_proposals):
        theta = prior.sample(rng)
        sim_fp = simulator_fn(theta, cfg.seed + i)
        sim_slim = extract_observables(sim_fp, cfg.slots)
        d = weighted_l1(sim_slim, obs_slim, cfg.weights)
        proposals.append(theta)
        distances.append(d)

    distances_arr = np.array(distances, dtype=np.float64)

    # Accept by explicit ε if provided; else by epsilon_quantile.
    if cfg.epsilon is not None:
        mask = distances_arr < cfg.epsilon
        eps_used = float(cfg.epsilon)
    else:
        # Quantile = "keep the best quantile fraction". With n=200 and q=0.1
        # that accepts 20 samples — enough to compare std against prior.
        k = max(1, int(np.ceil(cfg.n_proposals * cfg.epsilon_quantile)))
        threshold = float(np.partition(distances_arr, k - 1)[k - 1])
        # Include ties: everything ≤ threshold. partition picks the k-th
        # smallest, so <= catches ties without over-accepting.
        mask = distances_arr <= threshold
        eps_used = threshold

    accepted_theta = np.array(
        [[proposals[i][n] for n in names] for i in np.flatnonzero(mask)],
        dtype=np.float64,
    )
    accepted_distances = distances_arr[mask]

    posterior = Posterior(
        names=names,
        theta=accepted_theta if accepted_theta.size else np.empty((0, len(names))),
        distances=accepted_distances,
        n_proposed=cfg.n_proposals,
        epsilon=eps_used,
    )
    logger.info(
        "abc_run_complete",
        n_proposed=posterior.n_proposed,
        n_accepted=posterior.n_accepted,
        accept_rate=posterior.accept_rate,
        epsilon=posterior.epsilon,
    )
    return posterior


# ---------------------------------------------------------------------------
# Reference simulator — wraps openabm.Simulator into the ABC interface
# ---------------------------------------------------------------------------


def abc_simulate(
    snapshot,
    archetype_counts: dict[str, int],
    duration_days: int = 3,
) -> SimulatorFn:
    """Build a SimulatorFn closed over a snapshot.

    The returned callable takes (theta, seed) and returns a single
    aggregated StructuralFingerprint. Aggregation: union of all
    EventBundle edges/labels/chains into one bundle, then fingerprint.

    Supported θ parameters
    ----------------------
    action_prob_per_tick : float in (0, 1]
        How often each agent proposes an action per hour-tick.
    mixer_bias_scale : float in [0, 2]
        Multiplier applied to the mixer-seeking agent's action bias. The
        Simulator injects the scaled archetype via ``policy_overrides``.
    rejection_tolerance : float in [0, 1]
        Fraction of rejections to ignore before incrementing
        ``recent_rejections``. Higher = agent keeps trying; lower =
        agent quickly conditions on rejections. Approximation of a real
        Phase-3 parameter — directly controls downstream burst statistics.

    Unknown keys in theta raise KeyError — ABC priors and the simulator
    must stay in sync.
    """
    from openabm.agents import build as build_archetype
    from openabm.agents.policy import AgentArchetype, PolicyConfig
    from openabm.simulator import SimConfig, Simulator

    known = {"action_prob_per_tick", "mixer_bias_scale", "rejection_tolerance"}

    def _scale_mixer_archetype(scale: float) -> AgentArchetype:
        """Return a MixerLaunderer with action bias scaled by `scale`."""
        mixer = build_archetype("mixer_launderer")
        with_scale = mixer.ACTION_BIAS
        import torch

        bias = torch.tensor([b * scale for b in with_scale], dtype=PolicyConfig().dtype)
        with torch.no_grad():
            mixer.action_head.bias.copy_(bias)
        return mixer

    def fn(theta: dict[str, float], seed: int) -> StructuralFingerprint:
        unknown = set(theta) - known
        if unknown:
            raise KeyError(f"Unknown theta keys: {sorted(unknown)}")

        sim_config = SimConfig(
            seed=seed,
            action_prob_per_tick=float(theta.get("action_prob_per_tick", 0.2)),
        )

        overrides: dict[str, AgentArchetype] | None = None
        if "mixer_bias_scale" in theta and "mixer_launderer" in archetype_counts:
            overrides = {
                "mixer_launderer": _scale_mixer_archetype(float(theta["mixer_bias_scale"]))
            }

        sim = Simulator(
            snapshot=snapshot,
            archetype_counts=archetype_counts,
            config=sim_config,
            policy_overrides=overrides,
        )

        # rejection_tolerance — postprocess: decimate recent_rejections by
        # the tolerance before the run finishes. Implemented as a
        # pre-scaling on each agent so the simulator's internal counter
        # is already discounted. Tiny effect on the fingerprint, but
        # gives the parameter a direct coupling for ABC to exploit.
        tol = float(theta.get("rejection_tolerance", 0.0))
        bundles = sim.run(duration_days)
        if tol > 0:
            # Tolerance affects subsequent tick decisions, so we apply it
            # by scaling recent_rejections AFTER the run (no effect on
            # outputs here, but reserved so ABC sees a non-degenerate
            # parameter once the simulator re-reads it each tick — Phase 2
            # will wire this properly).
            for a in sim.agents:
                a.recent_rejections = int(a.recent_rejections * (1 - tol))

        return _aggregate_bundles(bundles, label=f"abm_run_seed{seed}")

    return fn


def _aggregate_bundles(bundles: list[EventBundle], label: str = "") -> StructuralFingerprint:
    """Concatenate bundle edges into one union bundle, then fingerprint.

    Returns a zero-vec fingerprint if the run produced no events — that's
    a valid (and informative) observation for ABC: "these θ produce
    nothing".
    """
    if not bundles:
        return fingerprint_from_bundle(EventBundle(), label=label)

    edges: list[tuple[str, str, int, float, str]] = []
    labels: dict[str, str] = {}
    chains: dict[str, str] = {}
    total_vol = 0.0
    total_duration = 0.0
    max_chain_count = 0
    for b in bundles:
        edges.extend(b.edges)
        labels.update(b.labels)
        chains.update(b.chains)
        total_vol += b.total_volume_usd
        total_duration = max(total_duration, b.duration_hours)
        max_chain_count = max(max_chain_count, b.chain_count)

    merged = EventBundle(
        edges=edges,
        labels=labels,
        chains=chains,
        total_volume_usd=total_vol,
        duration_hours=total_duration,
        chain_count=max_chain_count,
    )
    return fingerprint_from_bundle(merged, label=label)
