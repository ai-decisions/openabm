"""Parametrized agent policies for ABM v2 Phase 2.

Replaces the v1 hand-crafted archetypes (ValidatorCompromiser,
InfrastructureCompromiser, etc.) with learnable policy networks. The
purpose of Phase 2 is adversarial co-evolution: agents adapt their
parameters against the GNN detector, surfacing blind spots.

Public surface:
    StatePack       — structured observation the policy reads
    ActionProposal  — typed output sampled from the policy
    PolicyNet       — nn.Module base, forward + sample
    AgentArchetype  — PolicyNet subclass with archetype-specific head
    list_archetypes() / build(archetype_name, config) — factory
"""

from openabm.agents.policy import (
    ActionProposal,
    AgentArchetype,
    PolicyConfig,
    PolicyNet,
    StatePack,
    build,
    list_archetypes,
)

__all__ = [
    "ActionProposal",
    "AgentArchetype",
    "PolicyConfig",
    "PolicyNet",
    "StatePack",
    "build",
    "list_archetypes",
]
