"""Dense reward shaping for PPO training.

Problem this module solves:
    `default_reward` returns +1.0 for every accepted action regardless of
    ActionType. The detector score path has been None across all PPO runs
    to date. Consequence: reward gradient is flat across the 7-dim action
    space → Categorical.sample() in the simulator concentrates on one
    argmax per archetype (Q5 FAIL 7-8/8 in runs #2, #3, #4).

Design:
    reward_total = sparse_reward
                 - detector_coef · detector_score(state)     # 2a
                 + shaping_coef  · (γ·Φ(s') − Φ(s))         # 2b

Φ is a potential function: cosine-based match_score between the agent's
partial EventBundle (bundle of accepted edges so far) and a target
fingerprint specific to its archetype. The `γ·Φ(s') − Φ(s)` form is the
Ng-Harada-Russell 1999 potential-based shaping that preserves the MDP's
optimal policy set (agent cannot game shaping into reward; only receives
a denser gradient on the path toward the sparse objective).

Target fingerprints are generated from BC teacher rollouts: for each
archetype, we run the frozen teacher N times, aggregate each agent's
EventBundle into a per-archetype average fingerprint. That average is
"what the supervised prior looks like in bundle space" — a concrete,
cheap target for every archetype without hand-crafted priors.

Not here (deferred):
    - Hand-crafted historical targets (Ronin, Tornado Cash, Lazarus)
    - Archetype-specific gamma tuning
    - Recurrent-state policy
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import structlog

from openabm.constraints import ActionType, RejectionCode
from openabm.fingerprint import (
    EventBundle,
    StructuralFingerprint,
    fingerprint_from_bundle,
    match_score,
    new_zero_vector,
)
from openabm.simulator import StepRecord, _asset_class_for

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class DenseRewardConfig:
    """Knobs for dense reward shaping.

    All off by default — with `enabled=False` or all coefs=0, the shaped
    reward is byte-identical to `default_reward`. This preserves the
    existing 145 passing tests and allows ablation in A100 run telemetry.

    Defaults chosen for the initial dense-reward run (sensible but not tuned):
        detector_coef=0.3 — smaller than the historical 0.5 in
            default_reward so the combined detector pressure (sparse -0.5
            + dense -0.3 per accepted step when combined) doesn't swamp
            the sparse +1.0. For a typical 30-day rollout with ~20
            accepted steps the dense detector term can accumulate to
            ~-6.0 vs. sparse ~+20.0 — net positive but with a strong
            per-action state-dependent signal.
        shaping_coef=0.5 — **run #7 Fix D (was 1.0 in run #6)**.
            Halved so entropy bonus has more relative weight. Run #6
            showed potential-based shaping saturates (γ·Φ(s') − Φ(s) → 0
            as Φ maxes out) AND drove amount_fraction → 0.99 universally.
            Reducing shaping dominance lets adaptive-α push entropy back
            and prevents amount-head collapse. Since match_score ∈ [0, 1]
            and shaping_coef=0.5, per-step shaping is bounded by ±0.5 —
            half the sparse +1.0 per accepted step, not equal to it.
        gamma=0.99 — matches PPOConfig default.
    """

    enabled: bool = False
    detector_coef: float = 0.3
    shaping_coef: float = 0.5
    gamma: float = 0.99


# ---------------------------------------------------------------------------
# Incremental partial-bundle builder
# ---------------------------------------------------------------------------


@dataclass
class PartialBundleState:
    """Stateful accumulator of a single agent's EventBundle as the rollout
    proceeds.

    `potential(...)` reads the current aggregate + target fingerprint and
    returns a scalar in [0, 1]. Mutated in place by `update_from_step` on
    each accepted step.

    Why stateful (not recomputed from scratch per step):
        fingerprint_from_bundle is O(N²) in edges for some motifs. Ten
        thousand agent-steps would be O(agents × steps²) of fingerprint
        work — fine for replay but wasteful in-loop. The accumulator
        pays a single O(1) per step for edge append, then the Φ call
        recomputes on the current bundle (still O(step_count²) total
        per agent, but only when Φ is actually called — once per step
        vs. millions of times).

    Invariant: bundle.labels / chains are populated sparsely (only the
    addresses touched by this agent).
    """

    bundle: EventBundle
    last_potential: float = 0.0  # Φ(s_{t-1}) for computing γ·Φ(s') − Φ(s)

    def update_from_step(
        self,
        step: StepRecord,
        chain: str,
        base_timestamp: int = 1_700_000_000,
    ) -> None:
        """Append an accepted step's edge to the running bundle.

        Mirrors Simulator._record_edge but lives here so the training
        loop can keep its own per-agent state without re-entering the
        simulator's internals. Called only on `verdict.ok`.
        """
        proposal = step.proposal
        dst = proposal.recipient or proposal.pool_id or proposal.bridge_id or "sink"
        asset_class = _asset_class_for(proposal.action_type)
        timestamp = base_timestamp + step.tick * 3600
        self.bundle.edges.append(
            (
                step.agent_address,
                dst,
                timestamp,
                float(proposal.amount_wei) / 1e18,
                asset_class,
            )
        )
        self.bundle.chains.setdefault(step.agent_address, chain)
        self.bundle.chains.setdefault(dst, chain)
        self.bundle.labels.setdefault(step.agent_address, step.archetype)
        self.bundle.labels.setdefault(dst, "eoa")
        # Running metadata counters — mirror what a full bundle carries.
        self.bundle.total_volume_usd += float(proposal.amount_wei) / 1e18
        if proposal.action_type == ActionType.BRIDGE:
            self.bundle.bridge_count += 1
        if proposal.action_type == ActionType.CEX_DEPOSIT:
            self.bundle.cex_touches += 1
        if proposal.action_type == ActionType.MIXER_DEPOSIT:
            self.bundle.mixer_touches += 1


def fresh_partial_bundle() -> PartialBundleState:
    """Factory for an empty PartialBundleState."""
    return PartialBundleState(
        bundle=EventBundle(
            edges=[],
            labels={},
            chains={},
            jurisdictions={},
            total_volume_usd=0.0,
            duration_hours=0.0,
            chain_count=1,
        ),
    )


# ---------------------------------------------------------------------------
# Potential function Φ
# ---------------------------------------------------------------------------


def potential(
    partial: PartialBundleState,
    target: StructuralFingerprint | None,
) -> float:
    """Potential Φ(s) = match_score(fingerprint_from_partial, target).

    Returns 0.0 when target is None (no shaping available) or when the
    partial bundle has no edges yet (nothing to compare).

    Range: [0, 1] via match_score's composite cosine + L2 formula.
    Monotonicity: as the partial bundle accumulates edges matching the
    target's feature distribution, Φ increases. This is what gives the
    shaping a well-defined "moving toward target" gradient.
    """
    if target is None:
        return 0.0
    if not partial.bundle.edges:
        return 0.0
    current_fp = fingerprint_from_bundle(partial.bundle, label="partial")
    return match_score(current_fp, target)


# ---------------------------------------------------------------------------
# Target-fingerprint generator (from BC teacher rollouts)
# ---------------------------------------------------------------------------


def _mean_fingerprint(fps: list[StructuralFingerprint]) -> StructuralFingerprint:
    """Element-wise mean of the feature vectors.

    Averaging in vector space is the simplest unbiased reduction that
    preserves relative feature weights; a median would be robust to
    outlier rollouts but BC teacher rollouts are nearly-deterministic
    by construction so mean suffices.
    """
    if not fps:
        return StructuralFingerprint(vec=new_zero_vector(), label="empty_target")
    stacked = np.stack([fp.vec for fp in fps], axis=0)
    mean_vec = stacked.mean(axis=0)
    return StructuralFingerprint(vec=mean_vec, label=f"mean_of_{len(fps)}_bc_rollouts")


def build_target_fingerprints(
    bc_teachers: dict[str, Any],
    snapshot: Any,
    archetype_counts: dict[str, int],
    n_rollouts: int = 2,
    rollout_days: int = 3,
    seed_base: int = 9000,
) -> dict[str, StructuralFingerprint]:
    """Generate per-archetype target fingerprints from frozen BC teachers.

    For each archetype with a teacher, runs `n_rollouts` simulations with
    only that archetype's teacher injected, collects the teacher-produced
    EventBundles, averages their fingerprints.

    Args:
        bc_teachers: {archetype_name → frozen AgentArchetype}
        snapshot: world snapshot (same type passed to Simulator)
        archetype_counts: total {name → N} across all archetypes in the
            training setup — we reuse the same count for each target-gen
            rollout, but only inject the one teacher at a time so the
            bundle reflects that archetype's behaviour in isolation
        n_rollouts: how many rollouts to average per archetype (2 is
            enough for BC teachers because they're nearly deterministic)
        rollout_days: simulator horizon per rollout
        seed_base: starting seed; consecutive rollouts use seed_base,
            seed_base+1, …

    Returns:
        {archetype_name → StructuralFingerprint} with one entry per
        archetype in `bc_teachers`. Each target's label encodes its
        source for debug.
    """
    from openabm.simulator import SimConfig, Simulator

    targets: dict[str, StructuralFingerprint] = {}
    for archetype_name, teacher in bc_teachers.items():
        fps: list[StructuralFingerprint] = []
        for i in range(n_rollouts):
            sim = Simulator(
                snapshot=snapshot,
                archetype_counts={archetype_name: archetype_counts.get(archetype_name, 1)},
                config=SimConfig(seed=seed_base + i, action_prob_per_tick=0.3),
                policy_overrides={archetype_name: teacher},
            )
            bundles = sim.run(duration_days=rollout_days)
            for b in bundles:
                fps.append(fingerprint_from_bundle(b, label=f"{archetype_name}_bc_r{i}"))
        if not fps:
            logger.warning(
                "bc_teacher_rollout_produced_no_bundles",
                archetype=archetype_name,
                n_rollouts=n_rollouts,
            )
            # Zero vector target → potential stays 0 everywhere for this
            # archetype. Graceful degrade: archetype just gets the sparse
            # + detector signal, no shaping.
            targets[archetype_name] = StructuralFingerprint(
                vec=new_zero_vector(),
                label=f"{archetype_name}_empty_target",
            )
            continue
        targets[archetype_name] = StructuralFingerprint(
            vec=_mean_fingerprint(fps).vec,
            label=f"{archetype_name}_target_from_{len(fps)}_bc_bundles",
        )
        logger.info(
            "target_fingerprint_built",
            archetype=archetype_name,
            n_bundles=len(fps),
            sample_match_to_self=match_score(fps[0], targets[archetype_name]) if fps else 0.0,
        )
    return targets


# ---------------------------------------------------------------------------
# Dense reward function (composes with default_reward)
# ---------------------------------------------------------------------------


def make_dense_reward_fn(
    base_reward_fn: Callable,
    config: DenseRewardConfig,
    partial_bundles: dict[str, PartialBundleState],
    target_fingerprints: dict[str, StructuralFingerprint],
    snapshot_chain: str = "ethereum",
) -> Callable:
    """Wrap the base (sparse) reward function with dense shaping.

    Returns a new `reward_fn(step, ctx) -> float` that:
      1. Computes sparse base reward
      2. Subtracts detector_coef · detector_score (state-dependent)
      3. Adds shaping_coef · (γ·Φ(s') − Φ(s)) per Ng-Harada-Russell
      4. Mutates `partial_bundles[agent_address].last_potential` in place

    Detector term note: `ctx.detector_score` already flows through
    `default_reward` with its own -0.5 coefficient when a scorer is
    present. We ADD an independent -detector_coef·score term here for two
    reasons: (a) historical `default_reward` scales score by 0.5 only for
    accepted steps, we want it independent of verdict; (b) keeps the
    dense config's detector knob orthogonal to the sparse one for clean
    ablation. In practice for Fix 4 we pass a scorer but set the sparse
    default_reward's λ=0 via a small adapter — see training.py.

    Args:
        base_reward_fn: the sparse default_reward (or any other base)
        config: DenseRewardConfig
        partial_bundles: {agent_address → PartialBundleState}. Must be
            pre-populated for every address that will appear in rollout;
            the factory `fresh_partial_bundle()` seeds an empty entry.
        target_fingerprints: {archetype_name → StructuralFingerprint}
        snapshot_chain: chain label for edge metadata (matches simulator)

    Returns:
        Callable matching RewardFn signature.
    """
    if not config.enabled:
        # Fast path: shaping off → behave exactly like base_reward_fn.
        # Using `is` identity so downstream code can detect "no shaping
        # wrapper was applied" if it wants to.
        return base_reward_fn

    def dense_reward(step: StepRecord, ctx: Any) -> float:
        base = base_reward_fn(step, ctx)

        # 2a. State-dependent detector pressure. Applied regardless of
        # verdict — even a rejected action at a flagged address signals
        # "don't do things here" to the agent.
        detector_penalty = -config.detector_coef * ctx.detector_score

        # 2b. Potential-based shaping. Only accepted actions advance the
        # partial bundle; rejected actions produce no edge and therefore
        # don't change Φ.
        shaping_term = 0.0
        state = partial_bundles.get(step.agent_address)
        target = target_fingerprints.get(step.archetype)
        if state is not None and step.verdict.ok:
            phi_before = state.last_potential
            state.update_from_step(step, chain=snapshot_chain)
            phi_after = potential(state, target)
            shaping_term = config.shaping_coef * (config.gamma * phi_after - phi_before)
            state.last_potential = phi_after
        elif state is not None and not step.verdict.ok:
            # Keep Φ(s) constant across rejected steps. The shaping term
            # is then γ·Φ − Φ = (γ−1)·Φ — a small negative drift. To
            # keep the telescoping clean for the theorem, we zero it
            # instead (pure shaping, no artificial decay pressure on
            # rejection).
            shaping_term = 0.0

        return float(base + detector_penalty + shaping_term)

    return dense_reward


# ---------------------------------------------------------------------------
# Sparse-reward adapter (used when dense mode is on)
# ---------------------------------------------------------------------------


def sparse_reward_no_detector_scaling(step: StepRecord, ctx: Any) -> float:
    """Same as default_reward but WITHOUT the −0.5·detector_score term.

    Reason: when dense mode is on, detector pressure is applied by the
    dense wrapper with its own independent `detector_coef`. Leaving the
    sparse -0.5 term in AND adding the dense term would double-count.

    Preserves:
      +1.0 for accepted action (value actually transferred)
       0.0 for non-sanctioned rejection
      -2.0 for SANCTIONED_SENDER / INSUFFICIENT_GAS rejections

    Use this as `base_reward_fn` when building a dense reward fn.
    """
    if step.verdict.ok:
        return 1.0
    if step.verdict.code in (
        RejectionCode.SANCTIONED_SENDER,
        RejectionCode.INSUFFICIENT_GAS,
    ):
        return -2.0
    return 0.0
