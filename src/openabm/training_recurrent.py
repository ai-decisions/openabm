"""Recurrent PPO training loop (GRU policies).

Sibling of training.py, specialised for RecurrentPolicyNet. Kept as a
separate module so the 8-archetype feed-forward path (runs #1-#7 and its
374-test surface) stays byte-identical while the recurrent path carries
the R4b construction requirements:

    1. Hidden state reset at episode boundaries — every trajectory is one
       episode (fresh Simulator per rollout); each PPO re-forward starts
       from zero hidden.
    2. SEQUENTIAL minibatches — trajectories are processed in rollout
       order, steps inside a trajectory are never shuffled.
    3. Hidden-state reconstruction at training time — updates re-forward
       the recorded observation sequence from episode start each epoch
       instead of reusing stale acting-time hiddens.
    4. Weight init — lives in RecurrentPolicyNet._init_weights.
    5. Truncated-BPTT context ≈ 64 — sequences are forwarded in chunks of
       `context_len` with the hidden state detached between chunks.

Deltas vs the feed-forward loop, each pinned to R4b:
    - Static entropy_bonus = 0.01 (A3C/PPO canonical for discrete action
      catalogues) instead of the adaptive-α scheme — R4b's verdict is
      that entropy pressure does not fix an uninformative observation,
      and the run #3 history shows adaptive-α actively fighting the
      static floor. Amount-head Beta entropy keeps run #7's Fix F coef.
    - A real critic: separate critic GRU (R4b №1) → value baseline
      (advantage = returns − V) + value MSE loss. The feed-forward loop
      ran without a baseline (value_coef=0.0 skeleton).
    - Old log-probs are the ones RECORDED at sampling time (the acting
      policy's), not a post-hoc re-forward.

Reward functions, dense shaping and early-stop are reused from
training.py / reward_shaping.py unchanged.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import structlog
import torch
from torch import nn
from torch.nn import functional as nnf

from openabm.agents import AgentArchetype, StatePack
from openabm.agents.recurrent import RecurrentPolicyNet
from openabm.fingerprint import EventBundle, StructuralFingerprint
from openabm.reward_shaping import (
    DenseRewardConfig,
    PartialBundleState,
    build_target_fingerprints,
    fresh_partial_bundle,
    make_dense_reward_fn,
    sparse_reward_no_detector_scaling,
)
from openabm.simulator import SimConfig, Simulator
from openabm.training import (
    ARCHETYPE_TARGET_ENTROPY,
    EarlyStopConfig,
    RewardContext,
    RewardFn,
    _discounted_returns,
    default_reward,
)

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Trajectory containers
# ---------------------------------------------------------------------------


@dataclass
class RecurrentStep:
    """One step of one agent's episode, in acting order."""

    state: StatePack
    prev_action_idx: int  # -1 at episode start
    action_idx: int
    log_prob_old: float  # recorded by the acting policy
    amount_fraction: float
    amount_logprob_old: float
    reward: float


@dataclass
class AgentTrajectory:
    """Ordered steps of a single agent across one rollout (= one episode)."""

    archetype_name: str
    agent_id: int
    steps: list[RecurrentStep]


def collect_recurrent_rollout(
    simulator: Simulator,
    reward_fn: RewardFn,
    duration_days: int,
    detector_scorer: Callable[[str], float] | None = None,
) -> tuple[list[AgentTrajectory], list[EventBundle]]:
    """Run the simulator and regroup its step log into per-agent trajectories.

    Unlike training.collect_rollout, the TRUE recorded StatePack is used —
    fabricating zero states here would reintroduce the exact
    constant-observation defect this path removes.
    """
    bundles = simulator.run(duration_days)
    by_agent: dict[int, AgentTrajectory] = {}
    for step in simulator.step_log():
        if step.state is None or step.raw_proposal is None:
            raise RuntimeError(
                "StepRecord is missing state/raw_proposal — the recurrent "
                "trainer requires the recorded-observations simulator."
            )
        det = 0.0 if detector_scorer is None else float(detector_scorer(step.agent_address))
        reward = reward_fn(step, RewardContext(detector_score=det))
        traj = by_agent.get(step.agent_id)
        if traj is None:
            traj = AgentTrajectory(archetype_name=step.archetype, agent_id=step.agent_id, steps=[])
            by_agent[step.agent_id] = traj
        raw = step.raw_proposal
        prev_idx = traj.steps[-1].action_idx if traj.steps else -1
        traj.steps.append(
            RecurrentStep(
                state=step.state,
                prev_action_idx=prev_idx,
                action_idx=raw.action_type_idx,
                log_prob_old=float(raw.log_prob),
                amount_fraction=float(raw.amount_fraction),
                amount_logprob_old=float(raw.amount_logprob),
                reward=reward,
            )
        )
    # step_log is tick-ordered, so per-agent order is preserved; return
    # trajectories in agent order for deterministic iteration.
    return [by_agent[k] for k in sorted(by_agent)], bundles


# ---------------------------------------------------------------------------
# PPO update
# ---------------------------------------------------------------------------


@dataclass
class RecurrentPPOConfig:
    """PPO hyperparameters for the GRU path (R4b construction)."""

    lr: float = 3e-4
    clip_eps: float = 0.2
    n_epochs: int = 4
    # Static categorical entropy coef — A3C β=0.01 / PPO eq.9 canonical
    # value for discrete action catalogues (R4b №3/№6). Deliberately NOT
    # the adaptive-α scheme: entropy pressure is a stochasticity floor,
    # not a fix for uninformative observations.
    entropy_bonus: float = 0.01
    # Amount-head (Beta) entropy — run #7 Fix F value carried over.
    amount_entropy_bonus: float = 0.03
    # KL anchor to the frozen feed-forward v1 teacher (Fix 2 carried over).
    kl_anchor_coef: float = 0.15
    gamma: float = 0.99
    value_coef: float = 0.5
    max_grad_norm: float = 1.0
    # Truncated-BPTT window (R4b №6: context ~64).
    context_len: int = 64


@dataclass
class _TrajTensors:
    """Pre-encoded tensors for one trajectory (built once per update)."""

    obs: torch.Tensor  # (T, obs_dim)
    prev: torch.Tensor  # (T, n_actions)
    actions: torch.Tensor  # (T,) long
    old_logps: torch.Tensor  # (T,)
    old_amount_logps: torch.Tensor  # (T,)
    amounts: torch.Tensor  # (T,)
    returns: torch.Tensor  # (T,)


def _encode_trajectory(
    policy: RecurrentPolicyNet, traj: AgentTrajectory, gamma: float
) -> _TrajTensors:
    device = next(policy.parameters()).device
    obs = torch.stack([policy.encode_state(s.state) for s in traj.steps])
    prev = torch.stack([policy.prev_action_onehot(s.prev_action_idx) for s in traj.steps])
    actions = torch.tensor([s.action_idx for s in traj.steps], dtype=torch.long, device=device)
    old_logps = torch.tensor(
        [s.log_prob_old for s in traj.steps], dtype=torch.float32, device=device
    )
    old_amount_logps = torch.tensor(
        [s.amount_logprob_old for s in traj.steps], dtype=torch.float32, device=device
    )
    amounts = torch.tensor(
        [s.amount_fraction for s in traj.steps], dtype=torch.float32, device=device
    ).clamp(1e-6, 1.0 - 1e-6)
    returns = torch.tensor(
        _discounted_returns([s.reward for s in traj.steps], gamma),
        dtype=torch.float32,
        device=device,
    )
    return _TrajTensors(obs, prev, actions, old_logps, old_amount_logps, amounts, returns)


def _forward_chunked(
    policy: RecurrentPolicyNet,
    obs: torch.Tensor,
    prev: torch.Tensor,
    context_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Forward one full episode from zero hidden in context_len chunks.

    Hidden is DETACHED between chunks (truncated BPTT); the values still
    flow forward so late steps see the full history — only the gradient
    window is truncated.
    """
    hidden = None
    logits_l, alpha_l, beta_l, values_l = [], [], [], []
    for s in range(0, obs.shape[0], context_len):
        o = obs[s : s + context_len].unsqueeze(0)
        p = prev[s : s + context_len].unsqueeze(0)
        logits, alpha, beta, values, hidden = policy.forward_sequence(o, p, hidden)
        hidden = (hidden[0].detach(), hidden[1].detach())
        logits_l.append(logits.squeeze(0))
        alpha_l.append(alpha.squeeze(0))
        beta_l.append(beta.squeeze(0))
        values_l.append(values.squeeze(0))
    return (
        torch.cat(logits_l),
        torch.cat(alpha_l),
        torch.cat(beta_l),
        torch.cat(values_l),
    )


def ppo_update_recurrent(
    policy: RecurrentPolicyNet,
    trajectories: list[AgentTrajectory],
    config: RecurrentPPOConfig | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    bc_teacher: AgentArchetype | None = None,
) -> dict[str, float]:
    """One PPO update over an archetype's trajectories. Returns metrics."""
    config = config or RecurrentPPOConfig()
    optimizer = optimizer or torch.optim.Adam(policy.parameters(), lr=config.lr)
    trajectories = [t for t in trajectories if t.steps]

    if not trajectories:
        return {
            "loss": 0.0,
            "entropy": 0.0,
            "clip_fraction": 0.0,
            "value_loss": 0.0,
            "n_steps": 0,
            "kl_to_teacher": 0.0,
        }

    encoded = [_encode_trajectory(policy, t, config.gamma) for t in trajectories]
    returns_all = torch.cat([e.returns for e in encoded])

    # Advantage = returns − V under the PRE-update critic, computed once,
    # then normalised across the whole batch (mirrors the feed-forward
    # loop's return normalisation, now with a baseline).
    with torch.no_grad():
        values_old = torch.cat(
            [_forward_chunked(policy, e.obs, e.prev, config.context_len)[3] for e in encoded]
        )
    adv = returns_all - values_old
    if adv.numel() > 1:
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    old_logps = torch.cat([e.old_logps for e in encoded])
    old_amount_logps = torch.cat([e.old_amount_logps for e in encoded])
    actions = torch.cat([e.actions for e in encoded])
    amounts = torch.cat([e.amounts for e in encoded])

    # Teacher log-probs are fixed across epochs — compute once.
    teacher_log_probs = None
    if bc_teacher is not None and config.kl_anchor_coef > 0.0:
        with torch.no_grad():
            teacher_log_probs = torch.stack(
                [
                    nnf.log_softmax(bc_teacher(s.state)[0].squeeze(0), dim=-1)
                    for t in trajectories
                    for s in t.steps
                ]
            )

    metrics: dict[str, float] = {}
    for _epoch in range(config.n_epochs):
        # Sequential re-forward, trajectory by trajectory, from zero hidden.
        logits_l, alpha_l, beta_l, values_l = [], [], [], []
        for e in encoded:
            logits, alpha, beta, values = _forward_chunked(
                policy, e.obs, e.prev, config.context_len
            )
            logits_l.append(logits)
            alpha_l.append(alpha)
            beta_l.append(beta)
            values_l.append(values)
        logits = torch.cat(logits_l)
        alpha = torch.cat(alpha_l).squeeze(-1)
        beta = torch.cat(beta_l).squeeze(-1)
        values = torch.cat(values_l)

        log_probs = nnf.log_softmax(logits, dim=-1)
        new_logps = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
        dist = torch.distributions.Categorical(logits=logits)
        ent = dist.entropy()
        beta_dist = torch.distributions.Beta(alpha, beta)
        new_amount_logps = beta_dist.log_prob(amounts)
        amount_ent = beta_dist.entropy()

        ratio = torch.exp(new_logps - old_logps)
        unclipped = ratio * adv
        clipped = torch.clamp(ratio, 1 - config.clip_eps, 1 + config.clip_eps) * adv
        policy_loss = -torch.min(unclipped, clipped).mean()

        amount_ratio = torch.exp(new_amount_logps - old_amount_logps)
        amount_unclipped = amount_ratio * adv
        amount_clipped = torch.clamp(amount_ratio, 1 - config.clip_eps, 1 + config.clip_eps) * adv
        amount_loss = -torch.min(amount_unclipped, amount_clipped).mean()

        value_loss = nnf.mse_loss(values, returns_all)
        entropy_loss = -config.entropy_bonus * ent.mean()
        amount_entropy_loss = -config.amount_entropy_bonus * amount_ent.mean()

        if teacher_log_probs is not None:
            teacher_probs = teacher_log_probs.exp()
            kl_loss = (teacher_probs * (teacher_log_probs - log_probs)).sum(dim=-1).mean()
            kl_term = config.kl_anchor_coef * kl_loss
        else:
            kl_loss = torch.zeros((), device=logits.device)
            kl_term = kl_loss

        loss = (
            policy_loss
            + amount_loss
            + config.value_coef * value_loss
            + entropy_loss
            + amount_entropy_loss
            + kl_term
        )

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
        optimizer.step()

        metrics = {
            "loss": float(loss.item()),
            "policy_loss": float(policy_loss.item()),
            "amount_loss": float(amount_loss.item()),
            "value_loss": float(value_loss.item()),
            "entropy": float(ent.mean().item()),
            "amount_entropy": float(amount_ent.mean().item()),
            "clip_fraction": float(((ratio - 1).abs() > config.clip_eps).float().mean().item()),
            "amount_clip_fraction": float(
                ((amount_ratio - 1).abs() > config.clip_eps).float().mean().item()
            ),
            "kl_to_teacher": float(kl_loss.item()),
            "action_entropy_coef": float(config.entropy_bonus),
        }

    metrics["n_steps"] = int(returns_all.numel())
    metrics["n_trajectories"] = len(trajectories)
    return metrics


# ---------------------------------------------------------------------------
# Outer training loop
# ---------------------------------------------------------------------------


@dataclass
class RecurrentTrainingConfig:
    """Outer loop config for the GRU path (mirrors TrainingConfig)."""

    n_rollouts: int = 10
    rollout_days: int = 3
    ppo: RecurrentPPOConfig = field(default_factory=RecurrentPPOConfig)
    sim: SimConfig = field(default_factory=lambda: SimConfig(action_prob_per_tick=0.3))
    dense_reward: DenseRewardConfig = field(default_factory=DenseRewardConfig)
    early_stop: EarlyStopConfig = field(default_factory=EarlyStopConfig)


def train_recurrent(
    policies: dict[str, RecurrentPolicyNet],
    snapshot,
    archetype_counts: dict[str, int],
    config: RecurrentTrainingConfig | None = None,
    reward_fn: RewardFn = default_reward,
    detector_scorer: Callable[[str], float] | None = None,
    embedding_provider: Callable[[str], Any] | None = None,
    on_step: Callable[[int, dict[str, float]], None] | None = None,
    bc_teachers: dict[str, AgentArchetype] | None = None,
) -> dict[str, RecurrentPolicyNet]:
    """Train a dict of {archetype_name → GRU policy} against the simulator.

    `detector_scorer` feeds BOTH the reward term (as in train()) and the
    observation's detector_signal; `embedding_provider` feeds the real
    pretrained-detector neighbour embeddings — together the observation fix.
    """
    config = config or RecurrentTrainingConfig()

    if bc_teachers is not None:
        for teacher in bc_teachers.values():
            for p in teacher.parameters():
                p.requires_grad_(False)
            teacher.eval()
        logger.info("bc_teachers_frozen", archetypes=list(bc_teachers.keys()))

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

    optimizers = {
        name: torch.optim.Adam(p.parameters(), lr=config.ppo.lr) for name, p in policies.items()
    }

    entropy_history: dict[str, list[float]] = {n: [] for n in policies}
    skipped_archetypes: set[str] = set()

    for rollout_idx in range(config.n_rollouts):
        sim = Simulator(
            snapshot=snapshot,
            archetype_counts=archetype_counts,
            config=SimConfig(
                seed=config.sim.seed + rollout_idx,
                action_prob_per_tick=config.sim.action_prob_per_tick,
                max_ticks=config.sim.max_ticks,
                neighbour_embedding_dim=config.sim.neighbour_embedding_dim,
            ),
            policy_overrides=policies,
            embedding_provider=embedding_provider,
            detector_scorer=detector_scorer,
        )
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
        trajectories, _ = collect_recurrent_rollout(
            simulator=sim,
            reward_fn=effective_reward_fn,
            duration_days=config.rollout_days,
            detector_scorer=detector_scorer,
        )
        per_arch: dict[str, list[AgentTrajectory]] = {n: [] for n in policies}
        for t in trajectories:
            if t.archetype_name in per_arch:
                per_arch[t.archetype_name].append(t)

        merged_metrics: dict[str, float] = {"rollout": float(rollout_idx)}
        total_loss = 0.0
        es = config.early_stop
        for name, p in policies.items():
            trs = per_arch[name]
            if not trs:
                continue
            if es.enabled and name in skipped_archetypes:
                merged_metrics[f"{name}.skipped"] = 1.0
                continue
            teacher = bc_teachers.get(name) if bc_teachers is not None else None
            m = ppo_update_recurrent(p, trs, config.ppo, optimizers[name], bc_teacher=teacher)
            total_loss += float(m.get("loss", 0.0))
            for k, v in m.items():
                if isinstance(v, int | float):
                    merged_metrics[f"{name}.{k}"] = float(v)

            if es.enabled:
                h_now = float(m.get("entropy", 0.0))
                entropy_history[name].append(h_now)
                if len(entropy_history[name]) > es.window:
                    entropy_history[name] = entropy_history[name][-es.window :]
                if rollout_idx >= es.warmup_rollouts and len(entropy_history[name]) >= es.window:
                    window_mean = sum(entropy_history[name]) / len(entropy_history[name])
                    target_h = ARCHETYPE_TARGET_ENTROPY.get(name, 1.0)
                    if window_mean < es.min_ratio * target_h:
                        skipped_archetypes.add(name)
                        logger.warning(
                            "early_stop_triggered",
                            archetype=name,
                            rollout=rollout_idx,
                            window_mean_H=window_mean,
                            target_H=target_h,
                            threshold=es.min_ratio * target_h,
                        )

        merged_metrics["total_loss"] = total_loss
        merged_metrics["n_skipped"] = float(len(skipped_archetypes))
        merged_metrics["embedding_misses"] = float(sim.embedding_misses)
        logger.info("ppo_recurrent_rollout", **merged_metrics)
        if on_step is not None:
            on_step(rollout_idx, merged_metrics)

    return policies
