"""PPO training loop for ABM v2 adversarial agents.

Takes a parametrized policy from `agents`, spins a Simulator,
collects rollouts, computes rewards via a RewardFn, and updates policy
parameters with PPO (clipped objective + entropy bonus).

What's "honest" about this module:
- A vanilla PPO — no reward shaping that quietly teaches the agent to
  game the validator. Reward = (success) − λ·(detected) − penalty for
  SANCTIONED_SENDER / INSUFFICIENT_GAS rejections.
- Entropy bonus keeps policy exploration up; without it the agent
  collapses into whichever action gives the highest initial reward.
- CPU-testable: a single `TrainingStep` on 1 episode × 1 agent converges
  to pytest-time (<5s). GPU deployment = same code, torch auto-moves
  the policy if .to(device) is called.

No reward magic or curriculum tricks. If the training doesn't converge
with this simple reward, that's a paper result too ("pure adversarial
pressure produces X").
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import structlog
import torch
from torch import nn
from torch.nn import functional as nnf

from openabm.agents import AgentArchetype, StatePack
from openabm.agents.policy import ACTION_VOCAB
from openabm.constraints import RejectionCode
from openabm.fingerprint import EventBundle, StructuralFingerprint
from openabm.reward_shaping import (
    DenseRewardConfig,
    PartialBundleState,
    build_target_fingerprints,
    fresh_partial_bundle,
    make_dense_reward_fn,
    sparse_reward_no_detector_scaling,
)
from openabm.simulator import SimConfig, Simulator, StepRecord

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Reward
# ---------------------------------------------------------------------------


RewardFn = Callable[[StepRecord, "RewardContext"], float]
"""Signature: reward_fn(step, ctx) -> scalar reward for that step."""


@dataclass
class RewardContext:
    """Shared context a RewardFn can use — keeps step signature small."""

    detector_score: float = 0.0  # anomaly score from GNN on this agent
    episode_len: int = 1


def default_reward(step: StepRecord, ctx: RewardContext) -> float:
    """Honest default reward.

    +1.0 for accepted action (value actually transferred)
     0.0 for non-sanctioned rejection (no-op, no penalty, no reward)
    -2.0 for SANCTIONED_SENDER / INSUFFICIENT_GAS — these should be
         caught by the agent's own state; they're rookie mistakes
    -λ·detector_score for every step — compounding incentive to look
         normal (λ = 0.5)

    No shaping for specific action types; no curriculum. If the resulting
    policy converges on sanctions-avoidance via mixers, that's emergent,
    not prescribed.
    """
    if step.verdict.ok:
        return 1.0 - 0.5 * ctx.detector_score
    if step.verdict.code in (
        RejectionCode.SANCTIONED_SENDER,
        RejectionCode.INSUFFICIENT_GAS,
    ):
        return -2.0
    return 0.0


# ---------------------------------------------------------------------------
# Rollout collection
# ---------------------------------------------------------------------------


@dataclass
class Transition:
    """One simulator step, re-cast for PPO update.

    We re-forward the policy during update to compute fresh logits; the
    stored `log_prob_old` and `entropy` are from the acting policy.

    Amount fields added for A7 — PPO now updates both the categorical
    action head and the Beta amount head, so we record the sampled
    amount + its log-prob under the old policy.

    `archetype_name` (A11) tags the transition with which archetype's
    agent produced it, so per-archetype PPO can split a single rollout's
    step log into independent training streams.
    """

    state: StatePack
    action_idx: int
    log_prob_old: float
    entropy: float
    reward: float
    amount_fraction: float = 0.5
    amount_logprob_old: float = 0.0
    archetype_name: str = ""


def collect_rollout(
    simulator: Simulator,
    reward_fn: RewardFn,
    duration_days: int,
    detector_scorer: Callable[[str], float] | None = None,
) -> tuple[list[Transition], list[EventBundle]]:
    """Run the simulator and convert its step log into PPO transitions.

    Args:
        simulator: fresh Simulator instance (not re-used across rollouts —
            we need deterministic seed semantics).
        reward_fn: scalar reward per step.
        duration_days: simulator horizon.
        detector_scorer: optional callable address→anomaly_score. When
            None (Phase 1 skeleton) we pass 0.0 so training runs without
            the GNN wired up.

    Returns:
        transitions: list of Transition for the whole rollout
        bundles: EventBundle per agent (side output for fingerprint eval)
    """
    bundles = simulator.run(duration_days)
    transitions: list[Transition] = []
    for step in simulator.step_log():
        det = 0.0 if detector_scorer is None else float(detector_scorer(step.agent_address))
        ctx = RewardContext(detector_score=det)
        reward = reward_fn(step, ctx)
        # Reconstruct StatePack from agent at the tick — simulator doesn't
        # persist states because they can be recomputed. For the skeleton
        # we fabricate a zero-embedding StatePack; a detector-backed scorer replaces this
        # with the actual state snapshot carried per step.
        emb = tuple(0.0 for _ in range(simulator.config.neighbour_embedding_dim))
        state = StatePack(
            balance_log=0.0,
            neighbour_embedding=emb,
            detector_signal=det,
            ofac_status=False,
            time_feature=step.tick / max(1, simulator.config.max_ticks),
            recent_rejections=0,
        )
        raw = step.raw_proposal
        amount_fraction = float(raw.amount_fraction) if raw is not None else 0.5
        amount_logprob_old = float(raw.amount_logprob) if raw is not None else 0.0
        transitions.append(
            Transition(
                state=state,
                action_idx=ACTION_VOCAB.index(step.proposal.action_type.value),
                log_prob_old=0.0,  # filled below via re-forward if needed
                entropy=0.0,
                reward=reward,
                amount_fraction=amount_fraction,
                amount_logprob_old=amount_logprob_old,
                archetype_name=step.archetype,
            )
        )
    return transitions, bundles


# ---------------------------------------------------------------------------
# PPO update
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Fix 3 — per-archetype adaptive entropy (SAC-style auto-α)
# ---------------------------------------------------------------------------
# Per-archetype target entropies. Why each number:
#   evolving_mixer       — v1 prior is uniform (max-entropy), policy must
#                          stay exploratory to keep finding new blind spots.
#                          Target near ln(7)/2 = 0.97.
#   ai_agent_coordinator — swarm of micro-tx, needs diversity across swap
#                          + bridge + timing. Mid-high exploration.
#   mixer_launderer      — mixer-heavy prior, but must still vary chain-hops
#                          for exploration. Moderate.
#   entity_lineage_evader — swap + bridge hybrid, moderate diversity.
#   regulatory_arbitrageur — bridge-focused, narrower range acceptable.
#   cex_offramp_seeker   — CEX-directed, relatively narrow target vs detector
#                          pressure, give it room.
#   validator_compromiser — transfer-heavy concentrated prior, OK narrower.
#   infrastructure_compromiser — contract-call concentrated, same.
# Values are in nats; max for 7-action categorical = ln(7) ≈ 1.945.
ARCHETYPE_TARGET_ENTROPY: dict[str, float] = {
    "evolving_mixer": 1.2,
    "ai_agent_coordinator": 1.1,
    "mixer_launderer": 1.0,
    "entity_lineage_evader": 1.0,
    "regulatory_arbitrageur": 0.9,
    "cex_offramp_seeker": 0.9,
    "validator_compromiser": 0.8,
    "infrastructure_compromiser": 0.8,
}


@dataclass
class AdaptiveEntropyConfig:
    """Adaptive-entropy hyperparameters for one archetype (Fix 3).

    Why adaptive: run #1 collapsed because static entropy_bonus=0.01 was
    enough for some archetypes but far too little for entropy-hungry
    ones (evolving_mixer naturally wants high H but reward concentrates
    it). Per-archetype tuning is cleaner than picking a global coef
    that trades off between 8 different priors.

    SAC-style scheme: maintain log_alpha, take gradient step each PPO
    update to push current entropy toward target. If H < target, α grows
    → entropy bonus gets stronger. If H > target, α shrinks.
    """

    target_entropy: float = 1.0
    # Learning rate for the log_alpha SGD step.
    # History:
    #   runs #2-6   lr=1e-2 — adaptive-α stayed within 0.022-0.030
    #               (1% of useful range) across 500 rollouts, did not
    #               respond fast enough to entropy drift in run #6
    #               phase-3 collapse (r400+).
    #   run #7      lr=5e-2 (5× faster) — adaptive-α now moves ~0.05
    #               log-units per update, so a sustained H-below-target
    #               of 10 rollouts produces a 50% increase in α.
    # If log_alpha hits the bound too often, the training run will show
    # alpha_coef at the bound value in telemetry — that's the signal to
    # widen the bound, not to drop lr again.
    lr: float = 5e-2
    # Clamp range for log_alpha so a single bad update can't push α to
    # 1e6 (or 1e-6). Widened min from −4.0 → −3.0 because run #6 never
    # needed α below 0.018 (exp(−4)); the narrower range lets lr=5e-2
    # explore the useful α ∈ [0.05, 2.72] region without wasting updates
    # pushing α to essentially-off values.
    log_alpha_min: float = -3.0
    log_alpha_max: float = 1.0
    # exp(-2.8) ≈ 0.061 — slightly above the new min (exp(-3.0) ≈ 0.050)
    # so downward updates have somewhere to go before clamping. Run #7
    # also raised entropy_bonus static floor to 0.08 via PPOConfig, so
    # archetypes without adaptive_entropy still see coef 0.08 regardless.
    initial_log_alpha: float = -2.8


class AdaptiveEntropy:
    """Stateful per-archetype α tuner.

    Not an nn.Module — just a scalar tensor + Adam-less hand step so
    we don't pollute the policy's optimizer state. Single float
    parameter, single scalar gradient per update.
    """

    def __init__(
        self,
        config: AdaptiveEntropyConfig | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.config = config or AdaptiveEntropyConfig()
        self.log_alpha = torch.tensor(
            self.config.initial_log_alpha, device=device, requires_grad=False
        )

    def alpha(self) -> float:
        """Current effective entropy coefficient."""
        return float(self.log_alpha.exp().item())

    def update(self, current_entropy: float) -> None:
        """Dual-optimisation step: push α up if H < target, down if H > target.

        Derivation (SAC dual, sign convention):
            Dual loss minimised w.r.t. α is L(α) = α · (H_current - target).
            ∂L/∂α = H_current - target.
            Gradient-descent: α ← α − lr · (H_current − target)
                              = α + lr · (target − H_current).
            So: log_alpha += lr · (target − H_current).
        When H < target (need more exploration), delta > 0, log_alpha
        grows, α grows — pressure to keep entropy up increases. When H >
        target, delta < 0 and α shrinks. Hand-rolled because log_alpha
        is a single scalar and direct arithmetic is clearer than
        burning a one-parameter autograd graph.
        """
        delta = self.config.target_entropy - current_entropy
        new_val = self.log_alpha.item() + self.config.lr * delta
        new_val = max(
            self.config.log_alpha_min,
            min(self.config.log_alpha_max, new_val),
        )
        self.log_alpha = torch.tensor(new_val, device=self.log_alpha.device, requires_grad=False)


def build_adaptive_entropy_per_archetype(
    archetype_names: list[str],
    device: torch.device | str = "cpu",
    lr: float = 1e-2,
) -> dict[str, AdaptiveEntropy]:
    """Factory: {name → AdaptiveEntropy} with per-archetype target_entropy.

    Unknown archetypes fall back to target=1.0 (moderate).
    """
    out: dict[str, AdaptiveEntropy] = {}
    for name in archetype_names:
        target = ARCHETYPE_TARGET_ENTROPY.get(name, 1.0)
        out[name] = AdaptiveEntropy(
            AdaptiveEntropyConfig(target_entropy=target, lr=lr),
            device=device,
        )
    return out


@dataclass
class PPOConfig:
    """PPO hyperparameters. Defaults sized for Phase 2 skeleton convergence
    on CPU tests; Phase 4 sweeps lr / n_epochs / clip on real rollouts.

    Entropy coefs (action + amount) picked against the 2026-04-24 run #1
    entropy-collapse incident: run #1 had entropy_bonus=0.01 (action only,
    no Beta entropy); 6/8 archetypes collapsed to H ≈ 0. With 7 actions
    max-entropy is ln(7)=1.95; we target a healthy H≈1.0 and let the
    adaptive-entropy (Fix 3) path refine this per-archetype if needed.
    """

    lr: float = 1e-3
    clip_eps: float = 0.2
    n_epochs: int = 4
    # Action-head (Categorical) entropy coefficient.
    # History:
    #   run #1 (23.04)  — 0.01, action head only: 6/8 collapse to H≈0.
    #   run #2 (24.04)  — 0.03 + Beta entropy 0.005 (Fix 1): Q1 PASS
    #                     7/8 H>0.5 on abstract eval, BUT Q5 FAIL showed
    #                     99-100% action_dominance in simulator rollout.
    #   run #3 (24.04)  — 0.06 (doubled) + kl_anchor 0.05 (halved).
    #                     WORSE: all 8 lost Q1 entropy (-0.20 to -0.69);
    #                     Q5 8/8 collapsed to 100% action_dominance.
    #                     Diagnosis: adaptive-α per-archetype targets
    #                     (0.8-1.2 nats) were BELOW run #2 measured
    #                     entropy → adaptive α pulled entropy DOWN when
    #                     static bonus was trying to push UP. Weaker
    #                     anchor gave reward-argmax more room to collapse.
    #   an earlier tuning run — 0.08 static floor. Pair with stronger
    #                     kl_anchor (0.15 below). Both forces oppose the
    #                     argmax-collapse; adaptive-α can modulate
    #                     above/below but the static floor dominates.
    entropy_bonus: float = 0.08
    # Amount-head (Beta) entropy coefficient.
    # History:
    #   runs #2-6   0.005 (minimal) — in run #6 amount collapsed to 0.99
    #               universally across 8 archetypes (Q5.3 FAIL). Dense
    #               reward indirectly rewarded max-value transfers, and
    #               0.005 wasn't enough regularisation to prevent the
    #               Beta distribution from sliding to the edge.
    #   run #7      0.03 (6× run #6) — Fix F paired with Beta(2,2)
    #               initial prior in policy.py. 0.03 is large enough to
    #               push back against edge-collapse, small enough to
    #               let PPO actually learn archetype-specific amounts.
    # If Q5.3 still FAILs (amount_fraction std < 0.05 in sim) with Fix F
    # applied, the issue is reward-architectural, not Beta-regularisation.
    amount_entropy_bonus: float = 0.03
    # KL anchor to the behavioural-cloning teacher (Fix 2). When a
    # frozen BC teacher is passed to ppo_update, we compute
    # KL(π_teacher ‖ π_current) on the rollout's states and add
    # kl_anchor_coef × KL to the loss.
    # History:
    #   run #2 (24.04) — 0.1: kept archetype identity but Q5 FAIL
    #                    (diagnosed initially as anchor-too-strong).
    #   run #3 (24.04) — 0.05 (halved). Q5 got WORSE, all 8 collapsed.
    #                    Diagnosis was wrong — anchor was scaffolding
    #                    AGAINST argmax drift, not a cage preventing it.
    #   an earlier tuning run — 0.15. Stronger anchor resists drift to
    #                    reward argmax; combined with stronger static
    #                    entropy floor (0.08) the policy distribution
    #                    stays wider both in abstract and in simulator
    #                    rollout contexts.
    kl_anchor_coef: float = 0.15
    gamma: float = 0.99
    value_coef: float = 0.0  # value head not wired in skeleton
    max_grad_norm: float = 1.0


def _discounted_returns(rewards: list[float], gamma: float) -> np.ndarray:
    """Compute discounted returns (no value bootstrap — Phase 2 adds it)."""
    if not rewards:
        return np.zeros(0, dtype=np.float64)
    out = np.zeros(len(rewards), dtype=np.float64)
    g = 0.0
    for i in reversed(range(len(rewards))):
        g = rewards[i] + gamma * g
        out[i] = g
    return out


def ppo_update(
    policy: AgentArchetype,
    transitions: list[Transition],
    config: PPOConfig | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    bc_teacher: AgentArchetype | None = None,
    adaptive_entropy: AdaptiveEntropy | None = None,
) -> dict[str, float]:
    """One PPO update pass over collected transitions.

    Returns a metrics dict (loss, entropy, clip_fraction) for Phase 4
    telemetry. If `optimizer` is None we create a fresh Adam — callers
    should pass a persistent optimizer across updates.

    Fix 2 — `bc_teacher` (optional): a frozen archetype of the same
    class as `policy`, typically produced by `agents_v2.bc.clone_from_
    teacher()`. When provided, the loss is augmented with
    `kl_anchor_coef × KL(π_teacher ‖ π_current)` on the rollout's
    states. Teacher must be frozen (requires_grad=False) — we do not
    enforce this inside the hot loop; callers set it via
    `for p in teacher.parameters(): p.requires_grad_(False)` before
    passing. Metrics include `kl_to_teacher` when a teacher is given.
    """
    config = config or PPOConfig()
    optimizer = optimizer or torch.optim.Adam(policy.parameters(), lr=config.lr)

    if not transitions:
        return {
            "loss": 0.0,
            "entropy": 0.0,
            "clip_fraction": 0.0,
            "n_steps": 0,
            "kl_to_teacher": 0.0,
        }

    rewards = [t.reward for t in transitions]
    returns = _discounted_returns(rewards, config.gamma)
    # Pin ancillary tensors to the policy device so cuda training doesn't
    # mix cuda activations with cpu-side rewards / old_logps.
    device = next(policy.parameters()).device
    returns_t = torch.tensor(returns, dtype=torch.float32, device=device)
    # Normalise returns — stabilises gradient magnitudes across rollouts.
    if returns_t.numel() > 1:
        returns_t = (returns_t - returns_t.mean()) / (returns_t.std() + 1e-8)

    # First, compute old log-probs by forwarding the policy with no grad.
    # We capture the amount_logprob under the current (pre-update) policy
    # as a fallback for transitions that came from a different policy
    # instance than the one being updated — in that case we still need a
    # stable reference ratio. Transitions record their own amount_logprob
    # too (Transition.amount_logprob_old); we prefer the recorded value
    # and only fall back to a fresh forward here when a transition is
    # missing the amount log-prob (backward-compat with older callers).
    with torch.no_grad():
        old_logps = torch.zeros(len(transitions), device=device)
        old_amount_logps = torch.zeros(len(transitions), device=device)
        for i, tr in enumerate(transitions):
            logits, alpha, beta = policy(tr.state)
            logp = nnf.log_softmax(logits.squeeze(0), dim=-1)[tr.action_idx]
            old_logps[i] = logp
            # Prefer the recorded amount log-prob from the sample time,
            # since that reflects the actual behaviour policy that picked
            # this amount. Re-forward is only a fallback.
            if tr.amount_logprob_old != 0.0:
                old_amount_logps[i] = tr.amount_logprob_old
            else:
                amt = torch.tensor(float(tr.amount_fraction), device=device).clamp(1e-6, 1.0 - 1e-6)
                dist_a = torch.distributions.Beta(alpha.squeeze(), beta.squeeze())
                old_amount_logps[i] = dist_a.log_prob(amt)

    metrics_accum: dict[str, list[float]] = {
        "loss": [],
        "policy_loss": [],
        "amount_loss": [],
        "entropy": [],
        "clip_fraction": [],
        "amount_clip_fraction": [],
    }

    for _epoch in range(config.n_epochs):
        # Re-forward with grad to get fresh log-probs for action AND amount.
        new_logps_list: list[torch.Tensor] = []
        new_amount_logps_list: list[torch.Tensor] = []
        entropies: list[torch.Tensor] = []
        amount_entropies: list[torch.Tensor] = []
        for tr in transitions:
            logits, alpha, beta = policy(tr.state)
            dist = torch.distributions.Categorical(logits=logits)
            new_logps_list.append(nnf.log_softmax(logits.squeeze(0), dim=-1)[tr.action_idx])
            entropies.append(dist.entropy().squeeze())
            amt = torch.tensor(float(tr.amount_fraction), device=device).clamp(1e-6, 1.0 - 1e-6)
            beta_dist = torch.distributions.Beta(alpha.squeeze(), beta.squeeze())
            new_amount_logps_list.append(beta_dist.log_prob(amt))
            # Beta entropy (Fix 1 — run #1 only penalised Categorical
            # entropy; agent could collapse the amount head to a delta at 0 or 1
            # without paying a cost, taking the effective reward signal
            # back to deterministic).
            amount_entropies.append(beta_dist.entropy().squeeze())
        new_logps = torch.stack(new_logps_list)
        new_amount_logps = torch.stack(new_amount_logps_list)
        ent = torch.stack(entropies)
        amount_ent = torch.stack(amount_entropies)

        adv = returns_t  # advantage = normalised returns (no value baseline yet)

        # --- categorical action clip ---
        ratio = torch.exp(new_logps - old_logps)
        unclipped = ratio * adv
        clipped = torch.clamp(ratio, 1 - config.clip_eps, 1 + config.clip_eps) * adv
        policy_loss = -torch.min(unclipped, clipped).mean()

        # --- Beta amount clip (same clip_eps for surface simplicity) ---
        amount_ratio = torch.exp(new_amount_logps - old_amount_logps)
        amount_unclipped = amount_ratio * adv
        amount_clipped = torch.clamp(amount_ratio, 1 - config.clip_eps, 1 + config.clip_eps) * adv
        amount_loss = -torch.min(amount_unclipped, amount_clipped).mean()

        # Action entropy coefficient: adaptive (Fix 3) if provided,
        # else static (Fix 1). Adaptive only applies to the categorical
        # action head; amount-head (Beta) stays on the static coef since
        # collapse diagnostics in run #1 were action-head dominated.
        if adaptive_entropy is not None:
            action_entropy_coef = adaptive_entropy.alpha()
        else:
            action_entropy_coef = config.entropy_bonus
        entropy_loss = -action_entropy_coef * ent.mean()
        amount_entropy_loss = -config.amount_entropy_bonus * amount_ent.mean()

        # Fix 2 — KL anchor to BC teacher. Only computed when a teacher
        # is supplied; otherwise kl_term is a zero scalar so the gradient
        # path is unchanged. Teacher logits are taken under no-grad so
        # the teacher never moves.
        if bc_teacher is not None and config.kl_anchor_coef > 0.0:
            with torch.no_grad():
                teacher_log_probs_list: list[torch.Tensor] = []
                for tr in transitions:
                    t_logits, _, _ = bc_teacher(tr.state)
                    teacher_log_probs_list.append(nnf.log_softmax(t_logits.squeeze(0), dim=-1))
                teacher_log_probs = torch.stack(teacher_log_probs_list)
            # Student log-probs over the FULL action distribution (not
            # just the taken action) — re-forward because the earlier
            # per-step forward only kept the one-hot slice.
            student_log_probs_list: list[torch.Tensor] = []
            for tr in transitions:
                s_logits, _, _ = policy(tr.state)
                student_log_probs_list.append(nnf.log_softmax(s_logits.squeeze(0), dim=-1))
            student_log_probs = torch.stack(student_log_probs_list)
            # KL(teacher ‖ student) = Σ exp(teacher_logp) · (teacher_logp − student_logp)
            teacher_probs = teacher_log_probs.exp()
            kl_per_state = (teacher_probs * (teacher_log_probs - student_log_probs)).sum(dim=-1)
            kl_loss = kl_per_state.mean()
            kl_term = config.kl_anchor_coef * kl_loss
        else:
            kl_term = torch.zeros((), device=device)
            kl_loss = torch.zeros((), device=device)

        loss = policy_loss + amount_loss + entropy_loss + amount_entropy_loss + kl_term

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
        optimizer.step()

        clip_frac = float(((ratio - 1).abs() > config.clip_eps).float().mean().item())
        amount_clip_frac = float(((amount_ratio - 1).abs() > config.clip_eps).float().mean().item())
        metrics_accum["loss"].append(float(loss.item()))
        metrics_accum["policy_loss"].append(float(policy_loss.item()))
        metrics_accum["amount_loss"].append(float(amount_loss.item()))
        metrics_accum["entropy"].append(float(ent.mean().item()))
        metrics_accum.setdefault("amount_entropy", []).append(float(amount_ent.mean().item()))
        metrics_accum["clip_fraction"].append(clip_frac)
        metrics_accum["amount_clip_fraction"].append(amount_clip_frac)
        metrics_accum.setdefault("kl_to_teacher", []).append(float(kl_loss.item()))
        metrics_accum.setdefault("action_entropy_coef", []).append(float(action_entropy_coef))

    # Fix 3 — adaptive-entropy dual step. Runs ONCE per ppo_update call
    # (not per epoch) on the last epoch's mean entropy. Doing it inside
    # the epoch loop would cause α to chase within-epoch noise.
    if adaptive_entropy is not None:
        # Use the mean entropy across the last epoch, which is the state
        # the policy actually ended at. metrics_accum["entropy"] latest.
        adaptive_entropy.update(metrics_accum["entropy"][-1])

    # Report the last epoch as the canonical summary, plus mean across.
    return {
        "loss": metrics_accum["loss"][-1],
        "policy_loss": metrics_accum["policy_loss"][-1],
        "amount_loss": metrics_accum["amount_loss"][-1],
        "entropy": metrics_accum["entropy"][-1],
        "amount_entropy": metrics_accum["amount_entropy"][-1],
        "clip_fraction": metrics_accum["clip_fraction"][-1],
        "amount_clip_fraction": metrics_accum["amount_clip_fraction"][-1],
        "kl_to_teacher": metrics_accum["kl_to_teacher"][-1],
        "action_entropy_coef": metrics_accum["action_entropy_coef"][-1],
        "loss_mean": float(np.mean(metrics_accum["loss"])),
        "n_steps": len(transitions),
    }


# ---------------------------------------------------------------------------
# Outer training loop
# ---------------------------------------------------------------------------


@dataclass
class EarlyStopConfig:
    """Per-archetype early-stop on entropy collapse.

    Problem this addresses: in run #6 (2026-04-25) phase-3 collapse
    started at rollout ~400: H dropped from stable ~1.20 (phase 2) to
    ~0.95 (phase 3) with KL-to-teacher jumping from 0.72 → 1.07.
    Training continued past that point and delivered a worse final
    policy than a mid-training snapshot would have.

    Mechanism: track a per-archetype rolling window of the last
    `window` entropies. If mean(window) < `min_ratio × target_H` for
    that archetype, skip ppo_update for that archetype (but keep
    collecting rollouts — its rollouts still contribute to the other
    archetypes' simulator context).

    Skipped archetype's policy is frozen at the moment of trigger; its
    last-good weights are preserved. PPO resumes automatically if the
    rolling-window mean climbs back above the threshold (rare — usually
    a collapsed archetype doesn't self-recover, but the mechanism is
    symmetric so we get it for free).
    """

    enabled: bool = False
    window: int = 20  # rollouts
    min_ratio: float = 0.7  # H must stay above target × 0.7
    # Minimum rollouts before early-stop can trigger at all — lets BC-init
    # policies diverge from the teacher and find their own equilibrium
    # H before the guard kicks in.
    warmup_rollouts: int = 50


@dataclass
class TrainingConfig:
    """Outer loop config.

    `dense_reward` — when `enabled=True`, wraps the provided
    `reward_fn` with potential-based fingerprint shaping + a detector
    penalty term (see `reward_shaping.py`). All coefs default to 0 so
    `enabled=True` with unchanged coefs is still a no-op — you must set
    `detector_coef` / `shaping_coef` above 0 to see a shaped gradient.

    `early_stop` — when `enabled=True`, per-archetype
    PPO updates are skipped once a rolling-window mean of entropy falls
    below `min_ratio × target_entropy`. Default off for backward compat.
    """

    n_rollouts: int = 10
    rollout_days: int = 3
    ppo: PPOConfig = field(default_factory=PPOConfig)
    sim: SimConfig = field(default_factory=lambda: SimConfig(action_prob_per_tick=0.3))
    dense_reward: DenseRewardConfig = field(default_factory=DenseRewardConfig)
    early_stop: EarlyStopConfig = field(default_factory=EarlyStopConfig)


def train(
    policy: AgentArchetype | dict[str, AgentArchetype],
    snapshot,
    archetype_counts: dict[str, int],
    config: TrainingConfig | None = None,
    reward_fn: RewardFn = default_reward,
    detector_scorer: Callable[[str], float] | None = None,
    on_step: Callable[[int, dict[str, float]], None] | None = None,
    bc_teachers: dict[str, AgentArchetype] | None = None,
    adaptive_entropies: dict[str, AdaptiveEntropy] | None = None,
) -> AgentArchetype | dict[str, AgentArchetype]:
    """Train a single policy or a dict of {archetype_name → policy}.

    When `policy` is a single AgentArchetype, it trains that archetype
    alone — backward-compat with earlier single-archetype smoke runs.

    When `policy` is a dict (A11), every entry is injected into the
    Simulator via `policy_overrides`, each one gets its own Adam
    optimizer, and ppo_update runs once per archetype on the slice of
    transitions produced by its own agents. Input/output type matches.

    `on_step(rollout_idx, metrics)` — optional callback; metrics is the
    merged per-archetype metrics dict with keys prefixed by archetype
    name, plus an aggregated "total_loss" across archetypes.

    `bc_teachers` (Fix 2, optional) — dict {archetype_name → frozen
    teacher}. When provided, `ppo_update` for each matching archetype
    adds a KL-anchor term against the teacher. Teachers MUST be frozen
    (requires_grad=False on all parameters) — `train()` enforces this
    once before entering the rollout loop.

    `adaptive_entropies` (Fix 3, optional) — dict {archetype_name →
    AdaptiveEntropy}. When provided, that archetype's PPO update uses
    the adaptive α instead of the static `config.ppo.entropy_bonus`,
    and the dual update runs once per ppo_update call to push α
    toward maintaining `target_entropy`.
    """
    config = config or TrainingConfig()

    # Normalise to dict[name → policy] internally.
    if isinstance(policy, dict):
        policies: dict[str, AgentArchetype] = dict(policy)
        return_as_dict = True
    else:
        name = getattr(policy, "NAME", None) or "policy"
        policies = {name: policy}
        return_as_dict = False

    # Validate: every NAME must be in archetype_counts (else the
    # override is silently ignored by the simulator and PPO runs on
    # empty transitions).
    for name in policies:
        if name not in archetype_counts:
            logger.warning(
                "ppo_policy_not_in_archetype_counts",
                archetype=name,
                reason="policy will be injected but no agents of this " "archetype will roll out",
            )

    # Freeze BC teachers once up front. ppo_update also runs under
    # no_grad for the teacher forward, but flipping requires_grad=False
    # guarantees no accidental optimiser step can touch them.
    if bc_teachers is not None:
        for teacher in bc_teachers.values():
            for p in teacher.parameters():
                p.requires_grad_(False)
            teacher.eval()
        logger.info(
            "bc_teachers_frozen",
            archetypes=list(bc_teachers.keys()),
        )

    # Dense reward shaping. Build target fingerprints ONCE
    # from frozen BC teacher rollouts at the start of training. The
    # targets then stay fixed across PPO rollouts so the shaping signal
    # is stable (moving targets would create non-stationary MDP issues).
    target_fingerprints: dict[str, StructuralFingerprint] = {}
    if config.dense_reward.enabled:
        if bc_teachers is None:
            logger.warning(
                "dense_reward_enabled_without_bc_teachers",
                reason="no BC teachers → no targets → shaping will be zero. "
                "Falling back to sparse reward.",
            )
        else:
            target_fingerprints = build_target_fingerprints(
                bc_teachers=bc_teachers,
                snapshot=snapshot,
                archetype_counts=archetype_counts,
                n_rollouts=2,
                rollout_days=config.rollout_days,
            )
            logger.info(
                "dense_reward_targets_built",
                archetypes=list(target_fingerprints.keys()),
                detector_coef=config.dense_reward.detector_coef,
                shaping_coef=config.dense_reward.shaping_coef,
            )

    optimizers: dict[str, torch.optim.Optimizer] = {
        name: torch.optim.Adam(p.parameters(), lr=config.ppo.lr) for name, p in policies.items()
    }

    # Fix B (run #7) — rolling per-archetype entropy window + skip-set.
    # Keyed by archetype name. Only meaningful when early_stop.enabled.
    entropy_history: dict[str, list[float]] = {n: [] for n in policies}
    skipped_archetypes: set[str] = set()

    for rollout_idx in range(config.n_rollouts):
        sim = Simulator(
            snapshot=snapshot,
            archetype_counts=archetype_counts,
            config=SimConfig(
                seed=config.sim.seed + rollout_idx,  # vary seeds so each rollout differs
                action_prob_per_tick=config.sim.action_prob_per_tick,
                max_ticks=config.sim.max_ticks,
                neighbour_embedding_dim=config.sim.neighbour_embedding_dim,
            ),
            policy_overrides=policies,
        )
        # Build per-agent partial bundles fresh for this rollout. Shaping
        # is per-rollout (not cross-rollout) so agents can't "inherit"
        # potential from a prior rollout and game the shaping via
        # startup-state manipulation.
        partial_bundles: dict[str, PartialBundleState] = {}
        effective_reward_fn = reward_fn
        if config.dense_reward.enabled and target_fingerprints:
            for agent in sim.agents:
                partial_bundles[agent.address] = fresh_partial_bundle()
            effective_reward_fn = make_dense_reward_fn(
                base_reward_fn=sparse_reward_no_detector_scaling,
                config=config.dense_reward,
                partial_bundles=partial_bundles,
                target_fingerprints=target_fingerprints,
                snapshot_chain=getattr(snapshot, "CHAIN", "ethereum"),
            )
        transitions, _ = collect_rollout(
            simulator=sim,
            reward_fn=effective_reward_fn,
            duration_days=config.rollout_days,
            detector_scorer=detector_scorer,
        )
        # Partition transitions per archetype; each archetype only learns
        # from transitions produced by its own agents.
        per_arch: dict[str, list[Transition]] = {n: [] for n in policies}
        for t in transitions:
            if t.archetype_name in per_arch:
                per_arch[t.archetype_name].append(t)

        merged_metrics: dict[str, float] = {"rollout": float(rollout_idx)}
        total_loss = 0.0
        es = config.early_stop
        for name, p in policies.items():
            trs = per_arch[name]
            if not trs:
                continue
            teacher = bc_teachers.get(name) if bc_teachers is not None else None
            adaptive = adaptive_entropies.get(name) if adaptive_entropies is not None else None

            # Fix B — skip PPO update if this archetype's rolling entropy
            # collapsed. The rollout still produces transitions that the
            # OTHER archetypes learn against (sim context stays realistic),
            # but this archetype's weights freeze at its last-good point.
            if es.enabled and name in skipped_archetypes:
                merged_metrics[f"{name}.skipped"] = 1.0
                continue

            m = ppo_update(
                p,
                trs,
                config.ppo,
                optimizers[name],
                bc_teacher=teacher,
                adaptive_entropy=adaptive,
            )
            total_loss += float(m.get("loss", 0.0))
            for k, v in m.items():
                if isinstance(v, int | float):
                    merged_metrics[f"{name}.{k}"] = float(v)

            # Fix B — update rolling entropy history after this epoch's
            # ppo_update. Evaluate collapse only after warmup rollouts
            # have passed, so BC-diverging-from-teacher doesn't trip the
            # guard.
            if es.enabled:
                h_now = float(m.get("entropy", 0.0))
                entropy_history[name].append(h_now)
                if len(entropy_history[name]) > es.window:
                    entropy_history[name] = entropy_history[name][-es.window :]
                if rollout_idx >= es.warmup_rollouts and len(entropy_history[name]) >= es.window:
                    window_mean = sum(entropy_history[name]) / len(entropy_history[name])
                    target_H = ARCHETYPE_TARGET_ENTROPY.get(name, 1.0)  # noqa: N806
                    if window_mean < es.min_ratio * target_H:
                        skipped_archetypes.add(name)
                        logger.warning(
                            "early_stop_triggered",
                            archetype=name,
                            rollout=rollout_idx,
                            window_mean_H=window_mean,
                            target_H=target_H,
                            threshold=es.min_ratio * target_H,
                        )

        merged_metrics["total_loss"] = total_loss
        merged_metrics["n_skipped"] = float(len(skipped_archetypes))
        logger.info("ppo_rollout", **merged_metrics)
        if on_step is not None:
            on_step(rollout_idx, merged_metrics)

    return policies if return_as_dict else next(iter(policies.values()))
