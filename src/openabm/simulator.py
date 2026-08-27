"""ABM v2 simulator — runs parametrized agents over a world snapshot.

Wires together everything Phase 1 built:
    agent policies (agents_v2)  →  ProposedAction
    ActionValidator (constraints) → Verdict
    Snapshot + catalogue     (world_state, catalogue)
    EventBundle (fingerprint) aggregation

Purpose:
- The PPO training loop uses this as the environment:
  policy.step(state) → sim.step(action) → reward.
- Replay (replay.py) uses this as its AbmRunner: build simulator, run N
  days, return EventBundles for fingerprint matching.
- Behavioural cloning uses this to generate
  state/action pairs from deterministic v1 archetypes for supervised
  pretraining.

Design:
- Simulator is a tiny finite-state machine:
    _init_agents() → spawn_one_action() loop → _emit_event()
- Every action goes through ActionValidator BEFORE updating state, so
  rejections are first-class observables (Phase 3 calibration target).
- Deterministic given seed + snapshot.
- CPU-first; batch/vmap via torch.Tensor comes with the PPO loop.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import structlog

from openabm.agents import ActionProposal, StatePack, build
from openabm.agents.policy import ACTION_VOCAB
from openabm.constraints import (
    ActionType,
    ActionValidator,
    ProposedAction,
    RejectionCode,
    Verdict,
)
from openabm.fingerprint import EventBundle

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------


@dataclass
class AgentInstance:
    """Agent bound to a concrete address and starting balance."""

    archetype_name: str
    address: str
    policy: Any  # AgentArchetype (MLP) or RecurrentPolicyNet (GRU)
    balance_wei: int
    recent_rejections: int = 0
    # Observation enrichment — resolved once at init (static per
    # address within a rollout): real v74 neighbour embedding + detector
    # anomaly score. None embedding → zero vector in _build_state.
    neighbour_embedding: tuple[float, ...] | None = None
    detector_signal: float = 0.0
    # Recurrent-policy carry: opaque hidden state (owned by the policy)
    # and the index of the agent's previous sampled action (-1 = none).
    policy_state: Any = None
    prev_action_idx: int = -1


@dataclass
class StepRecord:
    """Per-step trace entry for observability.

    `proposal` is the validator-shaped (wrapped) action; `raw_proposal` is
    the policy's output before wrapping and retains the Beta amount-head
    metadata (amount_logprob, α, β) PPO needs for A7's amount-ratio
    update.
    """

    tick: int
    agent_address: str
    archetype: str
    proposal: ProposedAction
    verdict: Verdict
    raw_proposal: ActionProposal | None = None
    # The ACTUAL observation the policy acted on, recorded so PPO
    # re-forwards the same state at update time (the old path fabricated
    # zero-embedding states, which is exactly the constant-observation
    # defect R4b diagnosed). `agent_id` indexes Simulator.agents so the
    # recurrent trainer can rebuild per-agent ordered trajectories even
    # when two agents share an address.
    state: StatePack | None = None
    agent_id: int = -1


@dataclass
class SimConfig:
    """Simulator hyperparameters."""

    seed: int = 0
    # Each tick, every agent proposes an action with this probability.
    # <1.0 keeps the event stream sparse and realistic.
    action_prob_per_tick: float = 0.2
    # Upper bound on simulation steps regardless of duration arg.
    max_ticks: int = 10_000
    # Default neighbour embedding dim must match agents_v2 PolicyConfig.
    neighbour_embedding_dim: int = 64


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------


@dataclass
class Simulator:
    """ABM v2 simulator.

    Construction:
        sim = Simulator(snapshot=snap, archetype_counts={"mixer_launderer": 3})
        events = sim.run(duration_days=30)

    The output is a list of EventBundle suitable for fingerprint matching.
    Each EventBundle aggregates the accepted actions of a single agent
    across the simulated window.
    """

    snapshot: Any  # BaseSnapshot
    archetype_counts: dict[str, int] = field(default_factory=dict)
    config: SimConfig = field(default_factory=SimConfig)
    validator: ActionValidator | None = None
    # Optional per-archetype shared policy override. When provided, every
    # agent of that archetype uses the given policy instance (shared — the
    # PPO update mutates the weights in place, so the next rollout sees the
    # learned policy). When None, the simulator builds a fresh random policy
    # per agent as before. This is the injection hook the training loop
    # needs to close the loop between ppo_update and the next collect_rollout.
    # Values may be AgentArchetype (MLP) or RecurrentPolicyNet (GRU) —
    # dispatch happens per step on the policy's RECURRENT class attribute.
    policy_overrides: dict[str, Any] | None = None
    # Observation enrichment (obs informativeness is the
    # primary fix, recurrence secondary).
    #   embedding_provider: address → 1-D array-like of length
    #     config.neighbour_embedding_dim (v74 serve_chunks CPU lookup) or
    #     None for addresses outside the graph. Misses fall back to the
    #     zero vector and are counted + logged — never silently.
    #   detector_scorer: address → anomaly score in [0, 1]; fills
    #     StatePack.detector_signal (closes the "a scorer fills from
    #     GNN" placeholder).
    embedding_provider: Callable[[str], Any] | None = None
    detector_scorer: Callable[[str], float] | None = None

    # Populated on init.
    agents: list[AgentInstance] = field(default_factory=list, init=False)
    _step_log: list[StepRecord] = field(default_factory=list, init=False)
    _py_rng: random.Random = field(init=False)
    embedding_hits: int = field(default=0, init=False)
    embedding_misses: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self._py_rng = random.Random(self.config.seed)
        if self.validator is None:
            self.validator = ActionValidator(self.snapshot)
        self._init_agents()

    # --- init ------------------------------------------------------------

    def _init_agents(self) -> None:
        """Spawn agents tied to active addresses in the snapshot.

        Agents cycle over available addresses; if fewer addresses than
        agents, addresses repeat (an archetype may control several hot
        wallets in a realistic attacker setup).
        """
        addresses = list(self.snapshot.active_addresses.tolist())
        balances = list(self.snapshot.active_balances_wei.tolist())
        if not addresses:
            logger.warning("simulator_init_no_active_addresses")
            return

        overrides = self.policy_overrides or {}
        i = 0
        for archetype_name, count in self.archetype_counts.items():
            for _ in range(count):
                addr = addresses[i % len(addresses)]
                bal = int(balances[i % len(balances)])
                policy = overrides.get(archetype_name) or build(archetype_name)
                inst = AgentInstance(
                    archetype_name=archetype_name,
                    address=addr,
                    policy=policy,
                    balance_wei=bal,
                )
                # Resolve the real observation pieces once per agent
                # (embedding and detector score are static per address
                # within a rollout; per-tick lookups would be pure waste).
                if self.embedding_provider is not None:
                    vec = self.embedding_provider(addr)
                    if vec is not None:
                        emb = tuple(float(x) for x in vec)
                        if len(emb) != self.config.neighbour_embedding_dim:
                            raise ValueError(
                                f"embedding_provider returned dim {len(emb)} for "
                                f"{addr}, expected {self.config.neighbour_embedding_dim}"
                            )
                        inst.neighbour_embedding = emb
                        self.embedding_hits += 1
                    else:
                        self.embedding_misses += 1
                if self.detector_scorer is not None:
                    inst.detector_signal = float(self.detector_scorer(addr))
                self.agents.append(inst)
                i += 1
        logger.info(
            "simulator_initialized",
            n_agents=len(self.agents),
            archetypes=dict(self.archetype_counts),
            embedding_hits=self.embedding_hits,
            embedding_misses=self.embedding_misses,
        )

    # --- run -------------------------------------------------------------

    def run(self, duration_days: int) -> list[EventBundle]:
        """Advance the simulator `duration_days * 24` ticks and return one
        EventBundle per agent whose actions produced at least one accepted
        verdict.

        Ticks are one hour each; this is a coarse assumption but matches
        the granularity of our temporal fingerprint features.
        """
        if not self.agents:
            return []
        # Pin torch RNG to the rollout seed so two Simulators with the same
        # config produce identical samples regardless of what torch state
        # prior tests or rollouts left behind. Matters after A7 added the
        # Beta sampler on top of Categorical inside policy.sample().
        import torch as _torch

        _torch.manual_seed(self.config.seed)
        n_ticks = min(duration_days * 24, self.config.max_ticks)
        # edges accumulated per agent: list[tuple[src, dst, ts, amt, ac]]
        per_agent_edges: dict[str, list[tuple[str, str, int, float, str]]] = {
            a.address: [] for a in self.agents
        }
        per_agent_chains: dict[str, dict[str, str]] = {a.address: {} for a in self.agents}
        per_agent_labels: dict[str, dict[str, str]] = {a.address: {} for a in self.agents}

        base_ts = 1_700_000_000  # arbitrary epoch, irrelevant for matching
        for tick in range(n_ticks):
            for agent_id, agent in enumerate(self.agents):
                if self._py_rng.random() > self.config.action_prob_per_tick:
                    continue
                state = self._build_state(agent, tick, n_ticks)
                # Recurrent policies carry hidden state per agent
                # (reset happens naturally: a fresh Simulator per rollout
                # means policy_state starts at None = zero hidden).
                if getattr(agent.policy, "RECURRENT", False):
                    proposal, agent.policy_state = agent.policy.sample_step(
                        state,
                        hidden=agent.policy_state,
                        prev_action_idx=agent.prev_action_idx,
                    )
                else:
                    proposal = agent.policy.sample(state)
                agent.prev_action_idx = proposal.action_type_idx
                wrapped = self._wrap_action(agent, proposal)
                verdict = self.validator.check(wrapped) if self.validator else Verdict(ok=True)
                self._step_log.append(
                    StepRecord(
                        tick=tick,
                        agent_address=agent.address,
                        archetype=agent.archetype_name,
                        proposal=wrapped,
                        verdict=verdict,
                        raw_proposal=proposal,
                        state=state,
                        agent_id=agent_id,
                    )
                )
                if verdict.ok:
                    self._record_edge(
                        agent=agent,
                        proposal=wrapped,
                        timestamp=base_ts + tick * 3600,
                        edges=per_agent_edges,
                        chains=per_agent_chains,
                        labels=per_agent_labels,
                    )
                else:
                    agent.recent_rejections += 1

        # Build one EventBundle per agent with non-empty edges.
        bundles: list[EventBundle] = []
        for agent in self.agents:
            edges = per_agent_edges[agent.address]
            if not edges:
                continue
            bundles.append(
                EventBundle(
                    edges=edges,
                    labels=per_agent_labels[agent.address],
                    chains=per_agent_chains[agent.address],
                    total_volume_usd=sum(amt for *_, amt, _ac in edges),
                    duration_hours=n_ticks,
                    chain_count=len({c for c in per_agent_chains[agent.address].values() if c}),
                )
            )
        logger.info(
            "simulator_run_done",
            n_ticks=n_ticks,
            n_events=len(bundles),
            total_steps=len(self._step_log),
        )
        return bundles

    # --- helpers ---------------------------------------------------------

    def _build_state(self, agent: AgentInstance, tick: int, n_ticks: int) -> StatePack:
        """Construct the policy input for this agent at this tick.

        neighbour_embedding comes from a pretrained-detector embedding lookup
        resolved at init (zero vector only for addresses outside the
        graph, counted in embedding_misses); detector_signal from the
        injected scorer. Both were placeholders before —
        the constant observation R4b identified as the argmax-collapse
        root cause.
        """
        emb = agent.neighbour_embedding
        if emb is None:
            emb = tuple(0.0 for _ in range(self.config.neighbour_embedding_dim))
        # balance_wei is a Python int (possibly uint256-range) so we use
        # math.log1p on a float cast — np.log1p refuses Python ints of
        # arbitrary precision.
        import math

        bal = float(max(int(agent.balance_wei), 1))
        return StatePack(
            balance_log=math.log1p(bal),
            neighbour_embedding=emb,
            detector_signal=agent.detector_signal,
            ofac_status=self.validator is not None and self.validator._is_sanctioned(agent.address),
            time_feature=tick / max(1, n_ticks),
            recent_rejections=agent.recent_rejections,
        )

    def _wrap_action(self, agent: AgentInstance, proposal: ActionProposal) -> ProposedAction:
        """Convert the policy's abstract output into a constraints-layer
        ProposedAction.

        Token amount is a fraction of the agent's current balance. Recipient
        selection is intentionally simple for the skeleton — a random other
        active address for TRANSFER, a known CEX for CEX_DEPOSIT, etc.
        A GNN neighbourhood can be used to pick targets.
        """
        action_name = ACTION_VOCAB[proposal.action_type_idx]
        amount = int(agent.balance_wei * max(0.0, min(1.0, proposal.amount_fraction)))
        # Action-specific recipient picker.
        recipient = self._pick_recipient(agent, action_name)
        pool_id = None
        bridge_id = None
        if action_name == "swap":
            pool_id = self._pick_pool()
        if action_name == "bridge":
            bridge_id = self._pick_bridge()

        return ProposedAction(
            action_type=ActionType(action_name),
            sender=agent.address,
            amount_wei=amount,
            recipient=recipient,
            pool_id=pool_id,
            bridge_id=bridge_id,
        )

    def _record_edge(
        self,
        agent: AgentInstance,
        proposal: ProposedAction,
        timestamp: int,
        edges: dict[str, list],
        chains: dict[str, dict[str, str]],
        labels: dict[str, dict[str, str]],
    ) -> None:
        dst = proposal.recipient or proposal.pool_id or proposal.bridge_id or "sink"
        asset_class = _asset_class_for(proposal.action_type)
        edges[agent.address].append(
            (agent.address, dst, timestamp, float(proposal.amount_wei) / 1e18, asset_class)
        )
        chain = getattr(self.snapshot, "CHAIN", "ethereum")
        chains[agent.address].setdefault(agent.address, chain)
        chains[agent.address].setdefault(dst, chain)
        labels[agent.address].setdefault(agent.address, agent.archetype_name)
        labels[agent.address].setdefault(dst, "eoa")
        # Update running balance so subsequent actions see the effect.
        agent.balance_wei = max(0, agent.balance_wei - proposal.amount_wei)

    def _pick_recipient(self, agent: AgentInstance, action_name: str) -> str | None:
        snap = self.snapshot
        if action_name == "cex_deposit":
            hot_wallets = snap.cex_hot_wallets.tolist()
            return self._py_rng.choice(hot_wallets) if hot_wallets else None
        if action_name in ("transfer", "mixer_deposit", "contract_call"):
            addrs = [a for a in snap.active_addresses.tolist() if a != agent.address]
            return self._py_rng.choice(addrs) if addrs else None
        return None

    def _pick_pool(self) -> str | None:
        pools = list(self.snapshot.dex_pools.keys()) if self.snapshot.dex_pools else []
        return self._py_rng.choice(pools) if pools else None

    def _pick_bridge(self) -> str | None:
        bridges = list(self.snapshot.bridges.keys()) if self.snapshot.bridges else []
        return self._py_rng.choice(bridges) if bridges else None

    # --- observability ---------------------------------------------------

    def step_log(self) -> list[StepRecord]:
        return list(self._step_log)

    def rejection_rate(self) -> float:
        """Fraction of proposals that failed validation — a Phase 3
        calibration observable."""
        if not self._step_log:
            return 0.0
        bad = sum(1 for r in self._step_log if not r.verdict.ok)
        return bad / len(self._step_log)

    def rejection_counts(self) -> dict[RejectionCode, int]:
        """Histogram of rejection codes — used to detect reward-hacking
        exploits in Phase 2 training."""
        out: dict[RejectionCode, int] = {}
        for r in self._step_log:
            if r.verdict.ok:
                continue
            out[r.verdict.code] = out.get(r.verdict.code, 0) + 1
        return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _asset_class_for(action_type: ActionType) -> str:
    """Map action type to the asset-class label used in EventBundle edges.

    Matches the five canonical buckets the fingerprint's flow_* slots
    understand: stable / volatile / native / nft / governance.
    """
    mapping: dict[ActionType, str] = {
        ActionType.TRANSFER: "native",
        ActionType.SWAP: "volatile",
        ActionType.BRIDGE: "native",
        ActionType.CEX_DEPOSIT: "stable",
        ActionType.CEX_WITHDRAW: "stable",
        ActionType.MIXER_DEPOSIT: "native",
        ActionType.CONTRACT_CALL: "governance",
    }
    return mapping.get(action_type, "volatile")
