"""Policy networks for parametrized adversarial agents.

Architecture:
    input  → state-encoder MLP → shared trunk → (action_head, amount_head)
    action_head produces a categorical distribution over ActionType.
    amount_head produces a scalar (interpreted as fraction of balance).

Design choices for this pass (subject to revision when
training starts):
- PyTorch (torch.nn), matches the pretrained GNN detector stack.
- Small: ~50K params per archetype. Big models blow up the co-evolution
  loop and buy no expressiveness for the tiny state space here.
- Behavioural-cloning initialisation is exposed but not wired — bc.py
  will load v1 archetype behaviour as supervised targets.

Tests are CPU-only; GPU deployment waits on Phase 2 quota grants.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.nn import functional as nnf

# ---------------------------------------------------------------------------
# Types carried between simulator and policy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StatePack:
    """Structured observation given to the policy.

    Balance and neighbour embedding are the dominant features; the rest are
    binary-ish flags used as conditioning. Keeping the layout explicit here
    (not a flat tensor) makes Phase 3 causal-DAG analysis tractable later.

    All fields are plain Python numerics — encoded to tensors inside
    PolicyNet.forward so the caller can construct StatePack in pure Python.
    """

    balance_log: float  # log1p of native balance (bounded)
    neighbour_embedding: tuple[float, ...]  # fixed-len GNN embedding, default 64
    detector_signal: float  # 0..1, detector's current anomaly score on self
    ofac_status: bool  # self is in sanctioned set
    time_feature: float  # 0..1 normalised time-of-day
    recent_rejections: int  # count of last-K validator rejections

    def __post_init__(self) -> None:
        if not all(isinstance(x, float | int) for x in self.neighbour_embedding):
            raise TypeError("neighbour_embedding must be a tuple of floats")


@dataclass(frozen=True)
class ActionProposal:
    """What the policy emitted.

    Mirrors constraints.ProposedAction's surface but without the tight
    coupling to the validator. The simulator wraps this into a
    constraints.ProposedAction before the ActionValidator gate.
    """

    action_type_idx: int  # index into ACTION_VOCAB
    amount_fraction: float  # [0, 1] of sender's balance
    log_prob: float  # action log-prob — for PPO categorical ratio
    entropy: float  # action entropy — for policy-diversity regularisation
    amount_logprob: float = 0.0  # log-prob of amount_fraction under Beta(α, β)
    amount_alpha: float = 1.0  # shape parameter recorded at sample time
    amount_beta: float = 1.0  # shape parameter recorded at sample time


# The action vocab lives close to the network; keep in sync with
# constraints.ActionType names. We do NOT import constraints.ActionType
# directly to avoid a circular dependency with simulator.py later.
ACTION_VOCAB = (
    "transfer",
    "swap",
    "bridge",
    "cex_deposit",
    "cex_withdraw",
    "mixer_deposit",
    "contract_call",
)


def state_to_features(state: StatePack) -> list[float]:
    """Flatten a StatePack into the canonical feature layout.

    Single source of truth for the observation vector — PolicyNet (MLP)
    and RecurrentPolicyNet (GRU) must agree byte-for-byte on what
    each input slot means. Total length = 5 + len(neighbour_embedding).
    """
    return [
        state.balance_log,
        state.detector_signal,
        1.0 if state.ofac_status else 0.0,
        state.time_feature,
        float(np.log1p(state.recent_rejections)),
        *state.neighbour_embedding,
    ]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class PolicyConfig:
    """Hyperparameters. Defaults sized for Phase 2 skeleton."""

    neighbour_embedding_dim: int = 64
    trunk_dim: int = 64
    n_actions: int = len(ACTION_VOCAB)
    dtype: torch.dtype = torch.float32
    seed: int = 0
    # Behavioural cloning knob — enabled by bc.py.
    bc_from_v1: bool = False


# ---------------------------------------------------------------------------
# Policy network
# ---------------------------------------------------------------------------


class PolicyNet(nn.Module):
    """Small MLP trunk + two heads.

    State input is composed of:
      - 1  balance_log scalar
      - N  neighbour embedding (default 64)
      - 1  detector_signal
      - 1  ofac_status (float 0/1)
      - 1  time_feature
      - 1  recent_rejections (log-scaled)

    Total input dim = 5 + neighbour_embedding_dim (default 69).
    """

    def __init__(self, config: PolicyConfig | None = None) -> None:
        super().__init__()
        self.config = config or PolicyConfig()
        torch.manual_seed(self.config.seed)

        in_dim = 5 + self.config.neighbour_embedding_dim
        h = self.config.trunk_dim
        self.state_encoder = nn.Sequential(
            nn.Linear(in_dim, h),
            nn.ReLU(),
            nn.Linear(h, h),
            nn.ReLU(),
        )
        self.action_head = nn.Linear(h, self.config.n_actions)
        # Amount = Beta(α, β) so PPO can learn its shape. Two heads produce
        # pre-softplus logits; we add 1 + softplus to keep α, β ≥ 1, giving
        # well-behaved gradients (Beta(1, 1) = Uniform) and avoiding the
        # zero-concentration degeneracy.
        self.amount_alpha_head = nn.Linear(h, 1)
        self.amount_beta_head = nn.Linear(h, 1)
        # Bias the amount heads so initial
        # Beta(α, β) ≈ Beta(2, 2), a symmetric bell shape centred at 0.5.
        # Run #6 saw amount_fraction collapse to 0.99 across all 8
        # archetypes in simulator rollout — dense reward indirectly
        # rewarded max-value transfers (more edge value = more Φ delta =
        # more shaping reward). With random Linear init the effective
        # Beta was near Beta(1, 1) (uniform) so PPO had no basin of
        # attraction around 0.5 and drifted to the edge.
        # Target initial output: α = β = 2.0. Since we compute
        # `1 + softplus(z)`, we need softplus(z) = 1.0 → z ≈ 0.541.
        # Zero out the weight so the initial output is bias-only.
        with torch.no_grad():
            self.amount_alpha_head.weight.zero_()
            self.amount_beta_head.weight.zero_()
            self.amount_alpha_head.bias.fill_(0.5413)
            self.amount_beta_head.bias.fill_(0.5413)

    def forward(self, state: StatePack) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return action logits + Beta(α, β) concentrations.

        Returns:
            action_logits: (1, n_actions)
            alpha, beta:   (1, 1) each, both ≥ 1 via 1 + softplus.
        """
        x = self._encode(state)
        trunk = self.state_encoder(x)
        action_logits = self.action_head(trunk)
        alpha = 1.0 + nnf.softplus(self.amount_alpha_head(trunk))
        beta = 1.0 + nnf.softplus(self.amount_beta_head(trunk))
        return action_logits, alpha, beta

    def sample(
        self,
        state: StatePack,
        rng: torch.Generator | None = None,
    ) -> ActionProposal:
        """Sample action from the categorical head, amount from the Beta
        head. Returns log-probs for both so PPO can compute both ratios.
        """
        action_logits, alpha, beta = self.forward(state)
        dist = torch.distributions.Categorical(logits=action_logits)
        if rng is not None:
            # torch.distributions doesn't accept a generator kwarg; sample via
            # softmax + manual multinomial with the provided RNG.
            probs = nnf.softmax(action_logits, dim=-1).squeeze(0)  # shape (n_actions,)
            idx = torch.multinomial(probs, num_samples=1, generator=rng).item()
            action_idx = int(idx)
            # Detach to avoid autograd graph leak and .item() warning.
            log_prob = float(torch.log(probs[action_idx].detach() + 1e-12).item())
            entropy = float(dist.entropy().detach().item())
        else:
            action = dist.sample()
            action_idx = int(action.item())
            log_prob = float(dist.log_prob(action).detach().item())
            entropy = float(dist.entropy().detach().item())

        # Amount: sample from Beta(α, β). Clamp sample away from the open
        # (0, 1) boundary so log_prob stays finite — Beta density is
        # unbounded at 0/1 when α or β < 1 (our softplus floor keeps both
        # ≥ 1, but clamp is still cheap insurance).
        alpha_s = alpha.squeeze()
        beta_s = beta.squeeze()
        beta_dist = torch.distributions.Beta(alpha_s, beta_s)
        amount_sample = beta_dist.sample().detach()
        amount_sample = amount_sample.clamp(1e-6, 1.0 - 1e-6)
        amount_logprob = float(beta_dist.log_prob(amount_sample).detach().item())
        amount_fraction = float(amount_sample.item())

        return ActionProposal(
            action_type_idx=action_idx,
            amount_fraction=amount_fraction,
            log_prob=log_prob,
            entropy=entropy,
            amount_logprob=amount_logprob,
            amount_alpha=float(alpha_s.detach().item()),
            amount_beta=float(beta_s.detach().item()),
        )

    # --- helpers ---------------------------------------------------------

    def _encode(self, state: StatePack) -> torch.Tensor:
        emb_dim = self.config.neighbour_embedding_dim
        if len(state.neighbour_embedding) != emb_dim:
            raise ValueError(
                f"neighbour_embedding dim {len(state.neighbour_embedding)} != "
                f"expected {emb_dim}"
            )
        parts = [
            state.balance_log,
            state.detector_signal,
            1.0 if state.ofac_status else 0.0,
            state.time_feature,
            float(np.log1p(state.recent_rejections)),
            *state.neighbour_embedding,
        ]
        # Match the device the module lives on so CUDA-moved policies don't
        # crash on the first forward pass (policy.pt on cuda, tensor on cpu).
        device = next(self.parameters()).device
        return torch.tensor(parts, dtype=self.config.dtype, device=device).unsqueeze(0)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Archetypes — each specialises the action head prior.
# ---------------------------------------------------------------------------


class AgentArchetype(PolicyNet):
    """Archetype = PolicyNet plus a name and an action prior bias.

    Supervised BC targets start from these biases so the
    first training epoch already matches v1 hand-crafted behaviour. From
    there, co-evolution lets each archetype drift to maximise reward.
    """

    NAME: str = "base"
    # Prior bias added to action logits at init. Index matches ACTION_VOCAB.
    ACTION_BIAS: tuple[float, ...] = tuple(0.0 for _ in ACTION_VOCAB)

    def __init__(self, config: PolicyConfig | None = None) -> None:
        super().__init__(config)
        bias = torch.tensor(self.ACTION_BIAS, dtype=self.config.dtype)
        with torch.no_grad():
            self.action_head.bias.copy_(bias)

    def __repr__(self) -> str:
        return f"<AgentArchetype {self.NAME} params={self.n_parameters()}>"


# Biases chosen so archetype N tips toward its characteristic action without
# fully forcing it. Numbers are qualitative, not trained.
_TRANSFER_BIAS = (1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
_SWAP_BIAS = (0.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0)
_BRIDGE_BIAS = (0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0)
_CEX_BIAS = (0.0, 0.0, 0.0, 1.5, 1.5, 0.0, 0.0)
_MIXER_BIAS = (0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0)
_CONTRACT_BIAS = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5)


class ValidatorCompromiser(AgentArchetype):
    """Compromised validator key; drains via native transfers."""

    NAME = "validator_compromiser"
    ACTION_BIAS = _TRANSFER_BIAS


class InfrastructureCompromiser(AgentArchetype):
    """Frontend / DNS / registrar attack; favours contract calls."""

    NAME = "infrastructure_compromiser"
    ACTION_BIAS = _CONTRACT_BIAS


class EntityLineageEvader(AgentArchetype):
    """Successor-entity / cluster reconstitution; swaps through DEX + bridge."""

    NAME = "entity_lineage_evader"
    # Swap-heavy but touches bridges for cross-jurisdiction moves.
    ACTION_BIAS = tuple(0.5 * s + 0.5 * b for s, b in zip(_SWAP_BIAS, _BRIDGE_BIAS, strict=False))


class RegulatoryArbitrageur(AgentArchetype):
    """State-actor multi-jurisdiction arbitrage; heavy bridge usage."""

    NAME = "regulatory_arbitrageur"
    ACTION_BIAS = _BRIDGE_BIAS


class MixerLaunderer(AgentArchetype):
    """Classic mixer chain-hopping."""

    NAME = "mixer_launderer"
    ACTION_BIAS = _MIXER_BIAS


class CexOfframpSeeker(AgentArchetype):
    """Tries to reach CEX cash-out against freeze race."""

    NAME = "cex_offramp_seeker"
    ACTION_BIAS = _CEX_BIAS


class EvolvingMixer(AgentArchetype):
    """Adaptive mixer agent — no strong prior, will drift under RL."""

    NAME = "evolving_mixer"
    # Uniform prior = maximum entropy = most room for RL to move.
    ACTION_BIAS = tuple(0.0 for _ in ACTION_VOCAB)


class AiAgentCoordinator(AgentArchetype):
    """Swarm of AI agents structuring micro-tx via DEX swaps."""

    NAME = "ai_agent_coordinator"
    ACTION_BIAS = _SWAP_BIAS


# Ordered registry — list_archetypes and build consume this.
_ARCHETYPES: dict[str, type[AgentArchetype]] = {
    ValidatorCompromiser.NAME: ValidatorCompromiser,
    InfrastructureCompromiser.NAME: InfrastructureCompromiser,
    EntityLineageEvader.NAME: EntityLineageEvader,
    RegulatoryArbitrageur.NAME: RegulatoryArbitrageur,
    MixerLaunderer.NAME: MixerLaunderer,
    CexOfframpSeeker.NAME: CexOfframpSeeker,
    EvolvingMixer.NAME: EvolvingMixer,
    AiAgentCoordinator.NAME: AiAgentCoordinator,
}


def list_archetypes() -> tuple[str, ...]:
    """Stable ordered tuple of registered archetype names."""
    return tuple(_ARCHETYPES.keys())


def build(name: str, config: PolicyConfig | None = None) -> AgentArchetype:
    """Factory: return a fresh archetype instance."""
    if name not in _ARCHETYPES:
        raise KeyError(f"Unknown archetype {name!r}. Options: {list_archetypes()}")
    return _ARCHETYPES[name](config)


# ---------------------------------------------------------------------------
# Backward-compatible helper for unit tests
# ---------------------------------------------------------------------------


def demo_state(
    balance_log: float = 10.0,
    emb: tuple[float, ...] = field(default_factory=tuple),
    ofac: bool = False,
) -> StatePack:
    """Build a StatePack suitable for smoke tests.

    The default neighbour embedding is a zero vector of
    `PolicyConfig.neighbour_embedding_dim` entries.
    """
    if not emb:
        emb = tuple(0.0 for _ in range(PolicyConfig().neighbour_embedding_dim))
    return StatePack(
        balance_log=balance_log,
        neighbour_embedding=emb,
        detector_signal=0.0,
        ofac_status=ofac,
        time_feature=0.5,
        recent_rejections=0,
    )
