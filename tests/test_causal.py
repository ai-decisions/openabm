"""Tests for openabm.causal — Causal DAG per archetype."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from openabm.agents import list_archetypes
from openabm.causal import (
    CausalDAG,
    Edge,
    Node,
    archetype_dag,
    list_archetype_dags,
)

# ---------------------------------------------------------------------------
# Edge / node basics
# ---------------------------------------------------------------------------


class TestEdge:
    def test_empty_justification_rejected(self) -> None:
        with pytest.raises(ValueError, match="justification"):
            Edge(source="a", target="b", justification="")

    def test_whitespace_justification_rejected(self) -> None:
        with pytest.raises(ValueError, match="justification"):
            Edge(source="a", target="b", justification="   \t\n")

    def test_valid_edge_accepted(self) -> None:
        e = Edge(source="a", target="b", justification="because of reasons")
        assert e.source == "a"
        assert e.target == "b"

    def test_sign_domain_enforced(self) -> None:
        with pytest.raises(ValueError, match="sign"):
            Edge(source="a", target="b", justification="x", sign=2)

    def test_frozen(self) -> None:
        e = Edge(source="a", target="b", justification="x")
        with pytest.raises(FrozenInstanceError):
            e.source = "c"  # type: ignore[misc]


class TestNode:
    def test_node_is_hashable(self) -> None:
        n = Node(name="balance")
        s = {n}
        assert n in s

    def test_node_is_frozen(self) -> None:
        n = Node(name="x")
        with pytest.raises(FrozenInstanceError):
            n.name = "y"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# CausalDAG construction + integrity
# ---------------------------------------------------------------------------


class TestCausalDAGConstruction:
    def test_add_duplicate_node_raises(self) -> None:
        dag = CausalDAG(archetype="test")
        dag.add_node(Node("a"))
        with pytest.raises(ValueError, match="already"):
            dag.add_node(Node("a"))

    def test_add_edge_requires_existing_source(self) -> None:
        dag = CausalDAG(archetype="test")
        dag.add_node(Node("b"))
        with pytest.raises(KeyError, match="source"):
            dag.add_edge(Edge("a", "b", justification="x"))

    def test_add_edge_requires_existing_target(self) -> None:
        dag = CausalDAG(archetype="test")
        dag.add_node(Node("a"))
        with pytest.raises(KeyError, match="target"):
            dag.add_edge(Edge("a", "b", justification="x"))


class TestAcyclicity:
    def test_cycle_detected(self) -> None:
        dag = CausalDAG(archetype="bad")
        dag.add_node(Node("a"))
        dag.add_node(Node("b"))
        dag.add_edge(Edge("a", "b", justification="x"))
        dag.add_edge(Edge("b", "a", justification="y"))
        with pytest.raises(ValueError, match="cycle"):
            dag.assert_acyclic()

    def test_tree_is_acyclic(self) -> None:
        dag = CausalDAG(archetype="tree")
        dag.add_node(Node("root"))
        dag.add_node(Node("leaf"))
        dag.add_edge(Edge("root", "leaf", justification="x"))
        dag.assert_acyclic()  # must not raise


class TestQueries:
    def _dag(self) -> CausalDAG:
        dag = CausalDAG(archetype="q")
        for n in ("a", "b", "c", "d"):
            dag.add_node(Node(n))
        dag.add_edge(Edge("a", "b", justification="x", mechanism="legal"))
        dag.add_edge(Edge("b", "c", justification="y", mechanism="economic"))
        dag.add_edge(Edge("a", "d", justification="z", mechanism="legal"))
        return dag

    def test_parents_children(self) -> None:
        dag = self._dag()
        assert set(dag.parents("c")) == {"b"}
        assert set(dag.children("a")) == {"b", "d"}

    def test_ancestors(self) -> None:
        dag = self._dag()
        assert dag.ancestors("c") == {"a", "b"}

    def test_descendants(self) -> None:
        dag = self._dag()
        assert dag.descendants("a") == {"b", "c", "d"}

    def test_edges_from_mechanism(self) -> None:
        dag = self._dag()
        legal = dag.edges_from("legal")
        assert len(legal) == 2
        assert {(e.source, e.target) for e in legal} == {("a", "b"), ("a", "d")}

    def test_counterfactual_path_exists(self) -> None:
        dag = self._dag()
        assert dag.counterfactual_path("a", "c") == ["a", "b", "c"]

    def test_counterfactual_path_none(self) -> None:
        dag = self._dag()
        assert dag.counterfactual_path("c", "a") is None


# ---------------------------------------------------------------------------
# Interventions
# ---------------------------------------------------------------------------


class TestIntervention:
    def test_intervene_severs_parents(self) -> None:
        dag = CausalDAG(archetype="iv")
        dag.add_node(Node("cause"))
        dag.add_node(Node("target"))
        dag.add_node(Node("downstream"))
        dag.add_edge(Edge("cause", "target", justification="x"))
        dag.add_edge(Edge("target", "downstream", justification="y"))

        post = dag.intervene("target", value=1)
        # Parent edge gone; downstream edge preserved.
        assert all(e.target != "target" for e in post.edges)
        assert any(e.source == "target" and e.target == "downstream" for e in post.edges)
        # Target node marked as intervention.
        assert post.nodes["target"].kind == "intervention_target"
        assert "do(target = 1)" in post.nodes["target"].description

    def test_intervene_unknown_target_raises(self) -> None:
        dag = CausalDAG(archetype="iv")
        dag.add_node(Node("cause"))
        with pytest.raises(KeyError, match="Intervention target"):
            dag.intervene("missing", value=1)

    def test_intervention_preserves_original(self) -> None:
        """intervene() returns a new DAG — original must be untouched so
        repeated what-if analysis starts from the same baseline."""
        dag = CausalDAG(archetype="iv")
        dag.add_node(Node("cause"))
        dag.add_node(Node("target"))
        dag.add_edge(Edge("cause", "target", justification="x"))
        original_n_edges = len(dag.edges)
        dag.intervene("target", value=0)
        assert len(dag.edges) == original_n_edges


# ---------------------------------------------------------------------------
# Archetype registry
# ---------------------------------------------------------------------------


class TestArchetypeDags:
    def test_every_policy_archetype_has_a_dag(self) -> None:
        """Any archetype exposed by agents_v2 must have a causal DAG —
        otherwise Phase 3 calibration is inconsistent."""
        policy_names = set(list_archetypes())
        dag_names = set(list_archetype_dags())
        assert policy_names == dag_names, (
            f"Mismatch — only in policy: {policy_names - dag_names}, "
            f"only in DAG: {dag_names - policy_names}"
        )

    def test_all_archetype_dags_are_acyclic(self) -> None:
        for name in list_archetype_dags():
            dag = archetype_dag(name)
            dag.assert_acyclic()

    def test_every_edge_has_justification(self) -> None:
        """Per-archetype review property: no silent / empty justifications
        slip in when someone adds a new edge."""
        for name in list_archetype_dags():
            dag = archetype_dag(name)
            for e in dag.edges:
                assert (
                    e.justification.strip()
                ), f"{name} edge {e.source}->{e.target} has empty justification"

    def test_validator_compromiser_dag_has_capability_node(self) -> None:
        dag = archetype_dag("validator_compromiser")
        assert "validator_key_compromised" in dag.nodes

    def test_regulatory_arbitrageur_dag_has_jurisdiction_node(self) -> None:
        dag = archetype_dag("regulatory_arbitrageur")
        assert "jurisdiction_of_counterparty" in dag.nodes

    def test_unknown_archetype_raises(self) -> None:
        with pytest.raises(KeyError):
            archetype_dag("nonexistent")

    def test_legal_mechanism_edges_exist(self) -> None:
        """Multiple archetypes must carry legal-mechanism edges — Phase 4
        ablation "remove all legal constraints" relies on this."""
        for name in list_archetype_dags():
            dag = archetype_dag(name)
            legal = dag.edges_from("legal")
            assert len(legal) > 0, f"{name} DAG has no legal-mechanism edges"
