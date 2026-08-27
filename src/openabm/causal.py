"""Causal DAG layer for ABM v2 Phase 3.

Why this module exists:
    Phase 3 (Bayesian calibration) lets us say "this parameter has
    posterior X". But banks don't ask about parameters — they ask about
    interventions: "if OFAC sanctions address Y, what happens?", "if
    bridge Z shuts down, where does flow go?". Those questions require an
    explicit causal structure, not a black-box simulator.

    Each archetype has a small DAG where nodes are observable factors
    (balance, OFAC status, detector signal, bridge availability) and edges
    carry a justification string (taken from literature or data). The DAG
    is a contract the simulator honours: the policy's action distribution
    must be expressible as P(action | parents(action)).

Public surface:
    Node, Edge: dataclasses
    CausalDAG: container with validity checks (acyclicity, edge
      justifications, interventional + counterfactual queries)
    archetype_dag(name) -> CausalDAG: registry lookup

Skeleton stage. Full interventional queries using dowhy land
once we have a fitted structural equation per edge.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import structlog

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Node / edge types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Node:
    """A factor in the causal graph."""

    name: str
    kind: str = "observed"  # "observed" | "latent" | "intervention_target"
    domain: str = "continuous"  # "continuous" | "binary" | "categorical"
    description: str = ""

    def __hash__(self) -> int:
        return hash(self.name)


@dataclass(frozen=True)
class Edge:
    """A directed causal edge with required justification.

    `justification` is mandatory at construction — if a reviewer asks
    "why does OFAC status affect bridge wait time?" the answer is in the
    string. Empty justifications are rejected.

    `mechanism` is a short token classifying the causal mechanism so
    Phase 4 ablation can turn off entire mechanism categories at once
    ("drop all legal-compliance edges").
    """

    source: str
    target: str
    justification: str
    mechanism: str = "generic"
    # Optional sign constraint: +1 monotonic positive, -1 monotonic
    # negative, 0 no monotonic assumption.
    sign: int = 0

    def __post_init__(self) -> None:
        if not self.justification or not self.justification.strip():
            raise ValueError(
                f"Causal edge {self.source} -> {self.target} requires a "
                "non-empty justification (paper reviewer expects it)."
            )
        if self.sign not in (-1, 0, 1):
            raise ValueError(f"sign must be -1, 0, or +1; got {self.sign}")


# ---------------------------------------------------------------------------
# CausalDAG
# ---------------------------------------------------------------------------


@dataclass
class CausalDAG:
    """A causal DAG: nodes + edges + archetype label.

    Not frozen because archetype_dag() composes by pattern (base DAG +
    archetype-specific additions) and Phase 3 calibration may add
    derived nodes at runtime. Immutability happens at the snapshot layer
    (`freeze()`).
    """

    archetype: str
    nodes: dict[str, Node] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)

    # --- building --------------------------------------------------------

    def add_node(self, node: Node) -> None:
        if node.name in self.nodes:
            raise ValueError(f"Node {node.name!r} already in DAG")
        self.nodes[node.name] = node

    def add_edge(self, edge: Edge) -> None:
        if edge.source not in self.nodes:
            raise KeyError(f"Edge source {edge.source!r} missing from DAG nodes")
        if edge.target not in self.nodes:
            raise KeyError(f"Edge target {edge.target!r} missing from DAG nodes")
        self.edges.append(edge)

    # --- integrity -------------------------------------------------------

    def to_networkx(self) -> nx.DiGraph:
        g = nx.DiGraph()
        for n in self.nodes.values():
            g.add_node(n.name, kind=n.kind, domain=n.domain)
        for e in self.edges:
            g.add_edge(e.source, e.target, justification=e.justification, mechanism=e.mechanism)
        return g

    def assert_acyclic(self) -> None:
        """Raise if the graph has a cycle.

        Cycles mean the "causal" graph isn't actually causal; Phase 3
        interventional queries would be ill-defined.
        """
        g = self.to_networkx()
        if not nx.is_directed_acyclic_graph(g):
            cycles = list(nx.simple_cycles(g))
            raise ValueError(f"CausalDAG {self.archetype} has cycle(s): {cycles[:3]}")

    def parents(self, node_name: str) -> list[str]:
        return [e.source for e in self.edges if e.target == node_name]

    def children(self, node_name: str) -> list[str]:
        return [e.target for e in self.edges if e.source == node_name]

    def ancestors(self, node_name: str) -> set[str]:
        """Transitive closure of `parents` — used by do-calculus."""
        g = self.to_networkx()
        return nx.ancestors(g, node_name)

    def descendants(self, node_name: str) -> set[str]:
        g = self.to_networkx()
        return nx.descendants(g, node_name)

    def edges_from(self, mechanism: str) -> list[Edge]:
        """Edges tagged with a given mechanism — used by ablation."""
        return [e for e in self.edges if e.mechanism == mechanism]

    # --- interventional queries (skeleton) -------------------------------

    def intervene(self, target: str, value: Any) -> CausalDAG:
        """do(target = value): return a new DAG with `target` severed
        from its parents and its downstream descendants marked as the
        query's response set.

        Phase 3 will attach structural equations and actually
        compute the distribution shift. This pass just does the graph
        surgery so tests can lock the topology-level correctness.
        """
        if target not in self.nodes:
            raise KeyError(f"Intervention target {target!r} not in DAG")
        new_edges = [e for e in self.edges if e.target != target]
        new_nodes = dict(self.nodes)
        # Replace target node's kind to mark the intervention.
        tn = new_nodes[target]
        new_nodes[target] = Node(
            name=tn.name,
            kind="intervention_target",
            domain=tn.domain,
            description=f"do({target} = {value})",
        )
        return CausalDAG(archetype=self.archetype, nodes=new_nodes, edges=new_edges)

    def counterfactual_path(self, start: str, end: str) -> list[str] | None:
        """Shortest directed path from `start` to `end`, None if none.

        Used by paper's example section: "if bridge X were unavailable, is
        there still a path from agent → CEX cash-out?"
        """
        if start not in self.nodes or end not in self.nodes:
            return None
        g = self.to_networkx()
        try:
            return list(nx.shortest_path(g, source=start, target=end))
        except nx.NetworkXNoPath:
            return None


# ---------------------------------------------------------------------------
# Shared base DAG applied to every archetype
# ---------------------------------------------------------------------------


def _base_nodes() -> list[Node]:
    return [
        Node("balance", domain="continuous", description="Native-asset balance"),
        Node("gas_price", domain="continuous", description="Prevailing base fee"),
        Node(
            "detector_signal",
            domain="continuous",
            description="Detector's current anomaly score on this agent",
        ),
        Node(
            "ofac_status",
            domain="binary",
            description="Agent appears on OFAC SDN list",
        ),
        Node(
            "bridge_availability",
            domain="binary",
            description="At least one bridge has capacity for this route",
        ),
        Node(
            "cex_kyc_status",
            domain="binary",
            description="Agent has passed CEX KYC (can withdraw)",
        ),
        Node(
            "mempool_congestion",
            domain="continuous",
            description="Fraction of pending-tx capacity in use",
        ),
        Node(
            "neighbour_observations",
            kind="observed",
            domain="continuous",
            description="Aggregated GNN embedding of neighbourhood",
        ),
        Node(
            "action_choice",
            domain="categorical",
            description="Categorical action type emitted by the policy",
        ),
        Node(
            "amount_fraction",
            domain="continuous",
            description="Fraction of balance the agent commits to the action",
        ),
        Node(
            "action_outcome",
            domain="categorical",
            description="ActionValidator verdict: OK / rejected_why",
        ),
    ]


def _base_edges() -> list[Edge]:
    return [
        # Balance influences every amount-based decision.
        Edge(
            "balance",
            "amount_fraction",
            justification="Agents cannot commit more than their balance; larger balance admits larger-share moves without tripping gas reserves.",
            mechanism="accounting",
            sign=1,
        ),
        Edge(
            "gas_price",
            "action_choice",
            justification="High gas discourages frequent transfers; Heimbach & Wang 2022 show gas spikes move volume to off-chain rails.",
            mechanism="economic",
            sign=-1,
        ),
        Edge(
            "detector_signal",
            "action_choice",
            justification="Rational agents drift to less-detected actions; Goodfellow-style adversarial adaptation in fincrime context.",
            mechanism="adversarial",
            sign=0,
        ),
        Edge(
            "ofac_status",
            "cex_kyc_status",
            justification="OFAC listing forces CEXes to freeze or close accounts per FinCEN 2023 guidance.",
            mechanism="legal",
            sign=-1,
        ),
        Edge(
            "ofac_status",
            "action_choice",
            justification="Sanctioned agents avoid KYC rails and prefer bridges/mixers; see Chainalysis 2024 Crime Report.",
            mechanism="legal",
            sign=0,
        ),
        Edge(
            "bridge_availability",
            "action_choice",
            justification="If bridges are frozen (Nomad 2022), agents cannot execute BRIDGE actions and substitute towards other channels.",
            mechanism="infrastructure",
            sign=0,
        ),
        Edge(
            "mempool_congestion",
            "action_outcome",
            justification="Congestion raises tx drop rate; see Daian et al. 2020 on mempool economics.",
            mechanism="infrastructure",
            sign=-1,
        ),
        Edge(
            "neighbour_observations",
            "action_choice",
            justification="Agent's perception of neighbourhood risk (captured by GNN embedding) informs next action.",
            mechanism="perception",
            sign=0,
        ),
        Edge(
            "action_choice",
            "action_outcome",
            justification="Direct structural: the chosen action feeds the ActionValidator.",
            mechanism="simulation",
            sign=0,
        ),
        Edge(
            "amount_fraction",
            "action_outcome",
            justification="Large amounts trip liquidity / bridge-cap constraints and get rejected.",
            mechanism="simulation",
            sign=-1,
        ),
        Edge(
            "cex_kyc_status",
            "action_outcome",
            justification="CEX_DEPOSIT without KYC is refused by the ActionValidator.",
            mechanism="legal",
            sign=1,
        ),
    ]


def _build_base(archetype: str) -> CausalDAG:
    dag = CausalDAG(archetype=archetype)
    for n in _base_nodes():
        dag.add_node(n)
    for e in _base_edges():
        dag.add_edge(e)
    return dag


# ---------------------------------------------------------------------------
# Per-archetype additions
# ---------------------------------------------------------------------------


def _validator_compromiser_dag() -> CausalDAG:
    dag = _build_base("validator_compromiser")
    dag.add_node(
        Node(
            "validator_key_compromised",
            domain="binary",
            description="Private key of validator / multisig signer is known to the agent",
        )
    )
    dag.add_edge(
        Edge(
            "validator_key_compromised",
            "action_choice",
            justification="A compromised validator enables direct native-asset drains (Ronin 2022, Horizon 2022).",
            mechanism="capability",
            sign=0,
        )
    )
    dag.add_edge(
        Edge(
            "validator_key_compromised",
            "amount_fraction",
            justification="Typical pattern drains much of the multisig treasury in one move (Ronin drained 173K ETH in two tx).",
            mechanism="capability",
            sign=1,
        )
    )
    return dag


def _regulatory_arbitrageur_dag() -> CausalDAG:
    dag = _build_base("regulatory_arbitrageur")
    dag.add_node(
        Node(
            "jurisdiction_of_counterparty",
            domain="categorical",
            description="Regulatory regime of the receiving entity",
        )
    )
    dag.add_edge(
        Edge(
            "jurisdiction_of_counterparty",
            "action_choice",
            justification="Arbitrageurs route through jurisdictions with weaker rails; see Garantex/A7A5 Iran story.",
            mechanism="legal",
            sign=0,
        )
    )
    dag.add_edge(
        Edge(
            "ofac_status",
            "jurisdiction_of_counterparty",
            justification="OFAC-listed agents specifically seek non-US/non-EU counterparties.",
            mechanism="legal",
            sign=0,
        )
    )
    return dag


def _mixer_launderer_dag() -> CausalDAG:
    dag = _build_base("mixer_launderer")
    dag.add_node(
        Node(
            "mixer_reputation",
            domain="continuous",
            description="Perceived safety of the mixer (inverse of enforcement intensity)",
        )
    )
    dag.add_edge(
        Edge(
            "mixer_reputation",
            "action_choice",
            justification="Post-Tornado sanctions, flows shifted to CoinJoin-style alternatives.",
            mechanism="adversarial",
            sign=1,
        )
    )
    return dag


# Base-only archetypes (no unique nodes beyond shared set).
_BASE_ONLY_ARCHETYPES = (
    "infrastructure_compromiser",
    "entity_lineage_evader",
    "cex_offramp_seeker",
    "evolving_mixer",
    "ai_agent_coordinator",
)


_ARCHETYPE_BUILDERS: dict[str, Any] = {
    "validator_compromiser": _validator_compromiser_dag,
    "regulatory_arbitrageur": _regulatory_arbitrageur_dag,
    "mixer_launderer": _mixer_launderer_dag,
}
for name in _BASE_ONLY_ARCHETYPES:
    _ARCHETYPE_BUILDERS[name] = lambda n=name: _build_base(n)


def archetype_dag(archetype: str) -> CausalDAG:
    """Return the causal DAG for a named archetype. Validates acyclicity."""
    if archetype not in _ARCHETYPE_BUILDERS:
        raise KeyError(f"No causal DAG defined for archetype {archetype!r}")
    dag = _ARCHETYPE_BUILDERS[archetype]()
    dag.assert_acyclic()
    return dag


def list_archetype_dags() -> tuple[str, ...]:
    return tuple(sorted(_ARCHETYPE_BUILDERS.keys()))
