"""Recurrent (GRU) policy networks — the argmax-collapse fix.

Why this module exists (R4b literature note,
literature-grounded design notes):
    Run #7 left three archetypes (validator_compromiser, cex_offramp_seeker,
    ai_agent_coordinator) argmax-locked. Root cause was architectural — the
    observation was effectively constant (zero neighbour_embedding), and a
    memoryless policy over an uninformative observation collapses to a
    deterministic action (Jaakkola/Singh/Jordan 1994; Cui 2025 entropy
    mechanism). The fix, in priority order per R4b:
      1. Enrich the observation (real v74 neighbour embeddings + detector
         signal — done in Simulator._build_state, simulator.py).
      2. Recurrent policy so the agent can infer hidden state from its own
         action/observation history (Ni et al. ICML 2022).

Construction constraints pinned by R4b (each maps to a source in the note):
    - SEPARATE actor and critic GRUs — shared RNN "failed to learn" on a
      subset of POMDP tasks (Ni et al. §5).
    - GRU input = encoded obs + one-hot(prev_action) — obs+prev_action was
      the best input variant for standard POMDPs (Ni et al.).
    - GRU ≈ LSTM ("no significant difference") — GRU chosen, fewer params.
    - Hidden state resets at episode boundaries; training reconstructs
      hidden states by re-forwarding sequences (training_recurrent.py).
    - Orthogonal weight init (37 Implementation Details / CleanRL
      ppo_atari_lstm) — action head scaled 0.01 so initial logits are
      dominated by the archetype's ACTION_BIAS prior, matching the
      feed-forward archetypes' init behaviour.

The observation feature layout is shared byte-for-byte with the
feed-forward PolicyNet via `policy.state_to_features` so BC teachers
(feed-forward archetypes) and GRU students read the same input space.
"""

from __future__ import annotations

from dataclasses import dataclass

import structlog
import torch
from torch import nn
from torch.nn import functional as nnf

from openabm.agents.policy import (
    _ARCHETYPES,
    ACTION_VOCAB,
    ActionProposal,
    AgentArchetype,
    StatePack,
    state_to_features,
)

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class RecurrentPolicyConfig:
    """Hyperparameters for the GRU policy.

    Defaults keep unit tests CPU-cheap (emb_dim 64 matches SimConfig
    default); the reference production run sets neighbour_embedding_dim=128
    to match the v74 serve_chunks space.
    """

    neighbour_embedding_dim: int = 64
    encoder_dim: int = 64
    hidden_dim: int = 64
    n_actions: int = len(ACTION_VOCAB)
    dtype: torch.dtype = torch.float32
    seed: int = 0


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------


class RecurrentPolicyNet(nn.Module):
    """obs encoder → [actor GRU → action/amount heads] ∥ [critic GRU → value].

    The simulator drives it one step at a time via `sample_step`
    (per-agent hidden state carried in AgentInstance.policy_state);
    training re-forwards whole sequences via `forward_sequence`.
    """

    RECURRENT = True
    NAME: str = "base"
    ACTION_BIAS: tuple[float, ...] = tuple(0.0 for _ in ACTION_VOCAB)

    def __init__(self, config: RecurrentPolicyConfig | None = None) -> None:
        super().__init__()
        self.config = config or RecurrentPolicyConfig()
        torch.manual_seed(self.config.seed)

        obs_dim = 5 + self.config.neighbour_embedding_dim
        enc = self.config.encoder_dim
        h = self.config.hidden_dim
        n_act = self.config.n_actions

        self.obs_encoder = nn.Sequential(nn.Linear(obs_dim, enc), nn.ReLU())
        gru_in = enc + n_act  # encoded obs + one-hot prev_action (R4b №1)
        self.actor_gru = nn.GRU(gru_in, h, num_layers=1, batch_first=True)
        self.critic_gru = nn.GRU(gru_in, h, num_layers=1, batch_first=True)
        self.action_head = nn.Linear(h, n_act)
        self.amount_alpha_head = nn.Linear(h, 1)
        self.amount_beta_head = nn.Linear(h, 1)
        self.value_head = nn.Linear(h, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        """Orthogonal weight init (37-implementation-details / CleanRL)."""
        for lin in self.obs_encoder:
            if isinstance(lin, nn.Linear):
                nn.init.orthogonal_(lin.weight, gain=2.0**0.5)
                nn.init.zeros_(lin.bias)
        for gru in (self.actor_gru, self.critic_gru):
            for name, p in gru.named_parameters():
                if "weight" in name:
                    nn.init.orthogonal_(p, gain=1.0)
                elif "bias" in name:
                    nn.init.zeros_(p)
        # Action head scaled small so initial logits ≈ ACTION_BIAS prior —
        # same starting behaviour as the feed-forward archetypes.
        nn.init.orthogonal_(self.action_head.weight, gain=0.01)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)
        with torch.no_grad():
            self.action_head.bias.copy_(torch.tensor(self.ACTION_BIAS, dtype=self.config.dtype))
            # Fix F carried over from run #7: initial Beta(α, β) ≈ Beta(2, 2)
            # (bell centred at 0.5) — 1 + softplus(0.5413) = 2.0.
            self.amount_alpha_head.weight.zero_()
            self.amount_beta_head.weight.zero_()
            self.amount_alpha_head.bias.fill_(0.5413)
            self.amount_beta_head.bias.fill_(0.5413)

    # --- hidden state ------------------------------------------------------

    def initial_hidden(self, batch: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        """Zero (actor, critic) hidden states — episode start (reset by done)."""
        device = next(self.parameters()).device
        h = self.config.hidden_dim
        shape = (1, batch, h)  # (num_layers, B, H)
        return (
            torch.zeros(shape, dtype=self.config.dtype, device=device),
            torch.zeros(shape, dtype=self.config.dtype, device=device),
        )

    # --- encoding ------------------------------------------------------------

    def encode_state(self, state: StatePack) -> torch.Tensor:
        emb_dim = self.config.neighbour_embedding_dim
        if len(state.neighbour_embedding) != emb_dim:
            raise ValueError(
                f"neighbour_embedding dim {len(state.neighbour_embedding)} != "
                f"expected {emb_dim}"
            )
        device = next(self.parameters()).device
        return torch.tensor(state_to_features(state), dtype=self.config.dtype, device=device)

    def prev_action_onehot(self, prev_action_idx: int) -> torch.Tensor:
        """One-hot of the previous action; -1 (no previous action) → zeros."""
        device = next(self.parameters()).device
        out = torch.zeros(self.config.n_actions, dtype=self.config.dtype, device=device)
        if 0 <= prev_action_idx < self.config.n_actions:
            out[prev_action_idx] = 1.0
        return out

    # --- forward -------------------------------------------------------------

    def forward_sequence(
        self,
        obs: torch.Tensor,
        prev_actions: torch.Tensor,
        hidden: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor],
    ]:
        """Forward a (B, T, obs_dim) observation sequence.

        Args:
            obs: (B, T, 5 + emb_dim)
            prev_actions: (B, T, n_actions) one-hot (zeros at episode start)
            hidden: (h_actor, h_critic) each (1, B, H); None → zeros.

        Returns:
            logits (B, T, n_actions), alpha (B, T, 1), beta (B, T, 1),
            values (B, T), (h_actor', h_critic').
        """
        if hidden is None:
            hidden = self.initial_hidden(batch=obs.shape[0])
        h_actor, h_critic = hidden
        enc = self.obs_encoder(obs)
        x = torch.cat([enc, prev_actions], dim=-1)
        actor_out, h_actor_new = self.actor_gru(x, h_actor)
        critic_out, h_critic_new = self.critic_gru(x, h_critic)
        logits = self.action_head(actor_out)
        alpha = 1.0 + nnf.softplus(self.amount_alpha_head(actor_out))
        beta = 1.0 + nnf.softplus(self.amount_beta_head(actor_out))
        values = self.value_head(critic_out).squeeze(-1)
        return logits, alpha, beta, values, (h_actor_new, h_critic_new)

    # --- acting ----------------------------------------------------------------

    def sample_step(
        self,
        state: StatePack,
        hidden: tuple[torch.Tensor, torch.Tensor] | None = None,
        prev_action_idx: int = -1,
        rng: torch.Generator | None = None,
    ) -> tuple[ActionProposal, tuple[torch.Tensor, torch.Tensor]]:
        """One acting step: sample action + amount, return the new hidden.

        Mirrors PolicyNet.sample's output contract (ActionProposal with
        recorded log-probs) so the simulator and PPO stay agnostic of
        which head family produced the step.
        """
        obs = self.encode_state(state).view(1, 1, -1)
        prev = self.prev_action_onehot(prev_action_idx).view(1, 1, -1)
        with torch.no_grad():
            logits, alpha, beta, _values, new_hidden = self.forward_sequence(obs, prev, hidden)
        logits = logits.squeeze(0).squeeze(0)
        dist = torch.distributions.Categorical(logits=logits)
        if rng is not None:
            probs = nnf.softmax(logits, dim=-1)
            action_idx = int(torch.multinomial(probs, num_samples=1, generator=rng).item())
            log_prob = float(torch.log(probs[action_idx] + 1e-12).item())
        else:
            action = dist.sample()
            action_idx = int(action.item())
            log_prob = float(dist.log_prob(action).item())
        entropy = float(dist.entropy().item())

        alpha_s = alpha.squeeze()
        beta_s = beta.squeeze()
        beta_dist = torch.distributions.Beta(alpha_s, beta_s)
        amount_sample = beta_dist.sample().clamp(1e-6, 1.0 - 1e-6)
        amount_logprob = float(beta_dist.log_prob(amount_sample).item())

        proposal = ActionProposal(
            action_type_idx=action_idx,
            amount_fraction=float(amount_sample.item()),
            log_prob=log_prob,
            entropy=entropy,
            amount_logprob=amount_logprob,
            amount_alpha=float(alpha_s.item()),
            amount_beta=float(beta_s.item()),
        )
        return proposal, new_hidden

    # --- misc ---------------------------------------------------------------

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def __repr__(self) -> str:
        return f"<RecurrentPolicyNet {self.NAME} params={self.n_parameters()}>"


# ---------------------------------------------------------------------------
# Archetype factory — reuses the feed-forward registry's NAME/ACTION_BIAS
# so both families stay in lockstep (one place defines archetype priors).
# ---------------------------------------------------------------------------


def build_recurrent(name: str, config: RecurrentPolicyConfig | None = None) -> RecurrentPolicyNet:
    """Fresh GRU policy carrying the named archetype's action prior."""
    if name not in _ARCHETYPES:
        raise KeyError(f"Unknown archetype {name!r}. Options: {tuple(_ARCHETYPES)}")
    ff_cls = _ARCHETYPES[name]
    cls = type(
        f"Recurrent_{ff_cls.__name__}",
        (RecurrentPolicyNet,),
        {"NAME": ff_cls.NAME, "ACTION_BIAS": ff_cls.ACTION_BIAS},
    )
    return cls(config)


# ---------------------------------------------------------------------------
# Behavioural-cloning pretrain — GRU student ← feed-forward v1 teacher.
# ---------------------------------------------------------------------------


def bc_pretrain_recurrent(
    student: RecurrentPolicyNet,
    teacher: AgentArchetype,
    n_samples: int = 512,
    n_epochs: int = 50,
    seed: int = 0,
    lr: float = 1e-2,
    kl_weight: float = 1.0,
    amount_weight: float = 0.1,
) -> RecurrentPolicyNet:
    """Distill the v1 archetype prior into the GRU student (in place).

    The teacher is memoryless, so distillation happens on length-1
    sequences (zero hidden, zero prev-action) — exactly the state the
    GRU is in at every episode start. Keeps run #7's BC-init property
    (KL(teacher ‖ student) < 0.1) for the recurrent family.
    """
    from openabm.agents.bc import generate_training_states

    for p in teacher.parameters():
        p.requires_grad_(False)

    states = generate_training_states(
        n_samples, seed=seed, emb_dim=student.config.neighbour_embedding_dim
    )
    opt = torch.optim.Adam(student.parameters(), lr=lr)

    with torch.no_grad():
        t_logits = torch.stack([teacher(st)[0].squeeze(0) for st in states])
        t_alpha = torch.stack([teacher(st)[1].squeeze(0) for st in states])
        t_beta = torch.stack([teacher(st)[2].squeeze(0) for st in states])
        t_probs = nnf.softmax(t_logits, dim=-1)
        t_logp = nnf.log_softmax(t_logits, dim=-1)

    obs = torch.stack([student.encode_state(st) for st in states]).unsqueeze(1)
    prev = torch.zeros((len(states), 1, student.config.n_actions), dtype=student.config.dtype)

    loss = torch.zeros(())
    for _epoch in range(n_epochs):
        s_logits, s_alpha, s_beta, _v, _h = student.forward_sequence(obs, prev)
        s_logp = nnf.log_softmax(s_logits.squeeze(1), dim=-1)
        kl = (t_probs * (t_logp - s_logp)).sum(dim=-1).mean()
        amount_mse = nnf.mse_loss(s_alpha.squeeze(1), t_alpha) + nnf.mse_loss(
            s_beta.squeeze(1), t_beta
        )
        loss = kl_weight * kl + amount_weight * amount_mse
        opt.zero_grad()
        loss.backward()
        opt.step()

    logger.info(
        "bc_recurrent_pretrain_complete",
        archetype=student.NAME,
        n_epochs=n_epochs,
        n_samples=n_samples,
        final_loss=float(loss.item()),
    )
    return student


def recurrent_action_kl(
    teacher: AgentArchetype,
    student: RecurrentPolicyNet,
    states: list[StatePack],
) -> float:
    """Mean KL(teacher ‖ student) at episode-start hidden (h=0, no prev action)."""
    with torch.no_grad():
        t_logits = torch.stack([teacher(st)[0].squeeze(0) for st in states])
        obs = torch.stack([student.encode_state(st) for st in states]).unsqueeze(1)
        prev = torch.zeros((len(states), 1, student.config.n_actions), dtype=student.config.dtype)
        s_logits, _a, _b, _v, _h = student.forward_sequence(obs, prev)
        t_probs = nnf.softmax(t_logits, dim=-1)
        t_logp = nnf.log_softmax(t_logits, dim=-1)
        s_logp = nnf.log_softmax(s_logits.squeeze(1), dim=-1)
        kl = (t_probs * (t_logp - s_logp)).sum(dim=-1)
    return float(kl.mean().item())
