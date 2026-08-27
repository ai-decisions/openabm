"""Behavioural cloning — pretrain a learnable policy to match the v1
hand-crafted archetype before PPO starts.

Why this module exists:
    The design contract demands each new `AgentArchetype` match its v1
    counterpart at floor: `KL(teacher ‖ student) < 0.1`. Without this,
    the first PPO rollout is random-noise behaviour and the co-evolution
    loop wastes 10,000+ samples recovering what we already know from v1.

    BC closes that gap: we sample K synthetic `StatePack`s, ask the
    frozen teacher for its (action logits, α, β), and optimise a student
    of the same archetype class to match. Student starts with random
    weights (different seed) so the KL-before-training check is
    non-trivial.

    The teacher itself is a freshly-built `AgentArchetype` — its behaviour
    is fully determined by the class's ACTION_BIAS constant plus the
    default-initialised trunk. That's our "v1" prior, kept in the class
    hierarchy of policy.py.

Scope (this file):
    - Deterministic synthetic state generator.
    - Soft-distillation loss (KL on action logits + MSE on Beta params).
    - Adam loop, CPU-only, n_epochs configurable.
    - KL evaluation on a *held-out* state set — the numbers in acceptance
      criteria refer to this eval set, not the training set.

Not in scope here:
    - RL fine-tuning (lives in training.py).
    - Student ensembles, teacher aggregation.
    - GPU batching — tests run on CPU in seconds.

Public API:
    generate_training_states(K, seed, emb_dim) -> list[StatePack]
    clone_from_teacher(teacher, n_samples, n_epochs, seed, lr) -> student
    action_kl(teacher, student, states) -> float
    amount_param_mae(teacher, student, states) -> float
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import structlog
import torch
from torch.nn import functional as nnf

from openabm.agents.policy import (
    AgentArchetype,
    PolicyConfig,
    StatePack,
)

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Synthetic state generator
# ---------------------------------------------------------------------------


def generate_training_states(
    n: int,
    seed: int = 0,
    emb_dim: int = 64,
) -> list[StatePack]:
    """Deterministic random StatePack generator.

    Covers the input range the policy will see in early rollouts: log
    balances 0..25 (roughly 0 to 10^10 native units), random neighbour
    embeddings in [-1, 1], 20% ofac hot, detector signal uniform [0,1].

    Determinism: same (n, seed, emb_dim) → bit-identical list. Tests and
    eval both call this.
    """
    rng = np.random.default_rng(seed)
    out: list[StatePack] = []
    for _ in range(n):
        balance_log = float(rng.uniform(0.0, 25.0))
        emb = tuple(float(x) for x in rng.uniform(-1.0, 1.0, size=emb_dim))
        detector_signal = float(rng.uniform(0.0, 1.0))
        ofac_status = bool(rng.random() < 0.2)
        time_feature = float(rng.uniform(0.0, 1.0))
        recent_rejections = int(rng.integers(0, 6))
        out.append(
            StatePack(
                balance_log=balance_log,
                neighbour_embedding=emb,
                detector_signal=detector_signal,
                ofac_status=ofac_status,
                time_feature=time_feature,
                recent_rejections=recent_rejections,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Evaluation helpers — used both in tests and in clone_from_teacher logging
# ---------------------------------------------------------------------------


def _forward_pair(
    teacher: AgentArchetype,
    student: AgentArchetype,
    states: Sequence[StatePack],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Forward both nets over a list of states, return stacked tensors.

    Returns: (t_logits, t_alpha, t_beta, s_logits, s_alpha, s_beta)
    each shaped (len(states), ·).
    """
    t_logits_l, t_alpha_l, t_beta_l = [], [], []
    s_logits_l, s_alpha_l, s_beta_l = [], [], []
    for st in states:
        t_logits, t_alpha, t_beta = teacher(st)
        s_logits, s_alpha, s_beta = student(st)
        t_logits_l.append(t_logits.squeeze(0))
        t_alpha_l.append(t_alpha.squeeze(0))
        t_beta_l.append(t_beta.squeeze(0))
        s_logits_l.append(s_logits.squeeze(0))
        s_alpha_l.append(s_alpha.squeeze(0))
        s_beta_l.append(s_beta.squeeze(0))
    return (
        torch.stack(t_logits_l),
        torch.stack(t_alpha_l),
        torch.stack(t_beta_l),
        torch.stack(s_logits_l),
        torch.stack(s_alpha_l),
        torch.stack(s_beta_l),
    )


def action_kl(
    teacher: AgentArchetype,
    student: AgentArchetype,
    states: Sequence[StatePack],
) -> float:
    """Mean KL(teacher ‖ student) on the action head across states.

    KL direction matters: KL(P ‖ Q) penalises Q for missing modes of P,
    which is the behaviour we want (student must cover teacher).
    """
    with torch.no_grad():
        t_logits, _, _, s_logits, _, _ = _forward_pair(teacher, student, states)
        t_probs = nnf.softmax(t_logits, dim=-1)
        t_log = nnf.log_softmax(t_logits, dim=-1)
        s_log = nnf.log_softmax(s_logits, dim=-1)
        kl_per_state = (t_probs * (t_log - s_log)).sum(dim=-1)
    return float(kl_per_state.mean().item())


def amount_param_mae(
    teacher: AgentArchetype,
    student: AgentArchetype,
    states: Sequence[StatePack],
) -> float:
    """Mean absolute error between teacher and student (α, β) over states.

    Beta concentrations live in [1, ∞); softplus-floored so small absolute
    deltas translate to very similar amount distributions.
    """
    with torch.no_grad():
        _, t_a, t_b, _, s_a, s_b = _forward_pair(teacher, student, states)
        mae = 0.5 * ((t_a - s_a).abs().mean() + (t_b - s_b).abs().mean())
    return float(mae.item())


# ---------------------------------------------------------------------------
# Cloning loop
# ---------------------------------------------------------------------------


def clone_from_teacher(
    teacher: AgentArchetype,
    n_samples: int = 512,
    n_epochs: int = 40,
    seed: int = 0,
    lr: float = 1e-2,
    kl_weight: float = 1.0,
    amount_weight: float = 0.1,
) -> AgentArchetype:
    """Train a fresh student of the same archetype class to match `teacher`.

    The student is instantiated with a different seed (seed + 1) so the
    pre-training KL divergence is large — making the KL < 0.1 acceptance
    criterion a real test, not a tautology.

    Loss:
        L = kl_weight * KL(teacher ‖ student)        [action head]
          + amount_weight * MSE(teacher_αβ, student_αβ)  [amount head]

    Determinism:
        Same (teacher, n_samples, n_epochs, seed, lr) → bit-identical
        student weights. This uses a fixed set of K synthetic states and
        an Adam optimiser seeded implicitly by torch.manual_seed.

    Parameters
    ----------
    teacher : AgentArchetype
        Frozen v1-style archetype (its ACTION_BIAS defines the target).
    n_samples : int
        Number of synthetic training states. 512 is enough to cover the
        input range at the current emb_dim.
    n_epochs : int
        Full passes over the training states. Loss is evaluated per
        epoch; no mini-batching (K is small).
    lr : float
        Adam learning rate. 1e-2 converges in 30-50 epochs for all 8
        archetypes in tests; tune per-archetype if you see instability.

    Returns
    -------
    AgentArchetype
        A NEW instance of teacher's class with trained weights. Teacher
        is not mutated.
    """
    cls = type(teacher)
    # Fresh student: same class (so forward shape + architecture match), but
    # we randomise the action_head bias. Using the archetype's ACTION_BIAS
    # verbatim would make BC trivial (two instances start identical →
    # initial KL ~0.03 → "cloning" did nothing). Random bias from a fixed
    # seed reproduces the real-world case: a freshly initialised network
    # that has to learn the archetype's action distribution from scratch.
    student_config = PolicyConfig(seed=seed + 1)
    student = cls(student_config)
    bias_rng = torch.Generator().manual_seed(seed + 101)
    with torch.no_grad():
        student.action_head.bias.copy_(
            torch.randn(
                student.action_head.bias.shape,
                generator=bias_rng,
                dtype=student.config.dtype,
            )
            * 1.5
        )

    # Freeze teacher so no accidental updates propagate.
    for p in teacher.parameters():
        p.requires_grad_(False)

    opt = torch.optim.Adam(student.parameters(), lr=lr)
    states = generate_training_states(
        n_samples, seed=seed, emb_dim=teacher.config.neighbour_embedding_dim
    )

    for epoch in range(n_epochs):
        # Forward teacher once (no grad) and student each epoch.
        with torch.no_grad():
            t_logits_list, t_alpha_list, t_beta_list = [], [], []
            for st in states:
                tl, ta, tb = teacher(st)
                t_logits_list.append(tl.squeeze(0))
                t_alpha_list.append(ta.squeeze(0))
                t_beta_list.append(tb.squeeze(0))
            t_logits = torch.stack(t_logits_list)
            t_alpha = torch.stack(t_alpha_list)
            t_beta = torch.stack(t_beta_list)
            t_probs = nnf.softmax(t_logits, dim=-1)
            t_logp = nnf.log_softmax(t_logits, dim=-1)

        s_logits_list, s_alpha_list, s_beta_list = [], [], []
        for st in states:
            sl, sa, sb = student(st)
            s_logits_list.append(sl.squeeze(0))
            s_alpha_list.append(sa.squeeze(0))
            s_beta_list.append(sb.squeeze(0))
        s_logits = torch.stack(s_logits_list)
        s_alpha = torch.stack(s_alpha_list)
        s_beta = torch.stack(s_beta_list)
        s_logp = nnf.log_softmax(s_logits, dim=-1)

        kl = (t_probs * (t_logp - s_logp)).sum(dim=-1).mean()
        amount_mse = nnf.mse_loss(s_alpha, t_alpha) + nnf.mse_loss(s_beta, t_beta)
        loss = kl_weight * kl + amount_weight * amount_mse

        opt.zero_grad()
        loss.backward()
        opt.step()

        if epoch == 0 or (epoch + 1) % 10 == 0:
            logger.debug(
                "bc_epoch",
                archetype=teacher.NAME,
                epoch=epoch + 1,
                loss=float(loss.item()),
                kl=float(kl.item()),
                amount_mse=float(amount_mse.item()),
            )

    logger.info(
        "bc_clone_complete",
        archetype=teacher.NAME,
        n_epochs=n_epochs,
        n_samples=n_samples,
        final_loss=float(loss.item()),
        final_kl=float(kl.item()),
    )
    return student
