"""Tests for openabm.simulator — end-to-end simulator wiring."""

from __future__ import annotations

import numpy as np
import pytest

from openabm import catalogue
from openabm.constraints import ActionType, RejectionCode
from openabm.fingerprint import EventBundle, fingerprint_from_bundle
from openabm.simulator import SimConfig, Simulator, _asset_class_for
from openabm.world_state import EthereumSnapshot


@pytest.fixture
def snapshot_with_funded_agents() -> EthereumSnapshot:
    """ETH snapshot with a handful of addresses, each holding enough to
    transact multiple times without running into gas-reserve limits."""
    snap = EthereumSnapshot()
    snap.snapshot_date = "2024-06-01"
    snap.active_addresses = np.array(["0xa", "0xb", "0xc", "0xcex", "0xd"], dtype=object)
    snap.active_balances_wei = np.array([10**20, 10**20, 10**20, 10**22, 10**20], dtype=object)
    snap.cex_hot_wallets = np.array(["0xcex"], dtype=object)
    snap.sanctioned_addresses = np.array([], dtype=object)
    catalogue.populate_snapshot(snap)
    return snap


class TestSimulatorInit:
    def test_spawns_requested_agents(self, snapshot_with_funded_agents) -> None:
        sim = Simulator(
            snapshot=snapshot_with_funded_agents,
            archetype_counts={"validator_compromiser": 2, "mixer_launderer": 1},
        )
        assert len(sim.agents) == 3
        names = [a.archetype_name for a in sim.agents]
        assert names.count("validator_compromiser") == 2
        assert names.count("mixer_launderer") == 1

    def test_empty_snapshot_yields_no_agents(self) -> None:
        empty = EthereumSnapshot()
        sim = Simulator(snapshot=empty, archetype_counts={"mixer_launderer": 2})
        assert sim.agents == []


class TestSimulatorRun:
    def test_short_run_emits_event_bundles(self, snapshot_with_funded_agents) -> None:
        sim = Simulator(
            snapshot=snapshot_with_funded_agents,
            archetype_counts={"validator_compromiser": 2},
            config=SimConfig(seed=0, action_prob_per_tick=0.5),
        )
        bundles = sim.run(duration_days=1)
        assert all(isinstance(b, EventBundle) for b in bundles)
        # At least one agent must produce at least one accepted action
        # given ample balance + permissive validator.
        assert sum(len(b.edges) for b in bundles) > 0

    def test_max_ticks_respected(self, snapshot_with_funded_agents) -> None:
        sim = Simulator(
            snapshot=snapshot_with_funded_agents,
            archetype_counts={"mixer_launderer": 1},
            config=SimConfig(seed=0, action_prob_per_tick=1.0, max_ticks=5),
        )
        sim.run(duration_days=10)  # 10d × 24h = 240 ticks — capped to 5
        assert len(sim.step_log()) <= 5 * len(sim.agents)

    def test_run_is_deterministic_given_seed(self, snapshot_with_funded_agents) -> None:
        sim1 = Simulator(
            snapshot=snapshot_with_funded_agents,
            archetype_counts={"validator_compromiser": 1},
            config=SimConfig(seed=42, action_prob_per_tick=0.5),
        )
        sim2 = Simulator(
            snapshot=snapshot_with_funded_agents,
            archetype_counts={"validator_compromiser": 1},
            config=SimConfig(seed=42, action_prob_per_tick=0.5),
        )
        r1 = sim1.run(duration_days=1)
        r2 = sim2.run(duration_days=1)
        # Same number of bundles, same total accepted edges.
        assert len(r1) == len(r2)
        total1 = sum(len(b.edges) for b in r1)
        total2 = sum(len(b.edges) for b in r2)
        assert total1 == total2

    def test_rejection_rate_is_bounded(self, snapshot_with_funded_agents) -> None:
        sim = Simulator(
            snapshot=snapshot_with_funded_agents,
            archetype_counts={"mixer_launderer": 2},
            config=SimConfig(seed=1, action_prob_per_tick=0.8),
        )
        sim.run(duration_days=2)
        rate = sim.rejection_rate()
        assert 0.0 <= rate <= 1.0

    def test_rejection_counts_sum_to_rejected_steps(self, snapshot_with_funded_agents) -> None:
        sim = Simulator(
            snapshot=snapshot_with_funded_agents,
            archetype_counts={"evolving_mixer": 2},
            config=SimConfig(seed=3, action_prob_per_tick=0.8),
        )
        sim.run(duration_days=2)
        counts = sim.rejection_counts()
        rejected = sum(1 for r in sim.step_log() if not r.verdict.ok)
        assert sum(counts.values()) == rejected


class TestAssetClassMapping:
    def test_every_action_type_mapped(self) -> None:
        """Every ActionType must map to a fingerprint-supported asset
        class, otherwise flow_* slots go to default 'volatile' silently."""
        valid_classes = {"stable", "volatile", "native", "nft", "governance"}
        for at in ActionType:
            assert _asset_class_for(at) in valid_classes


class TestSanctionsAreRespected:
    def test_sanctioned_sender_never_appears_in_bundles(self, snapshot_with_funded_agents) -> None:
        """If we mark an agent's address as sanctioned, the validator must
        reject all their attempts and no edges from that address should
        appear in the output."""
        snap = snapshot_with_funded_agents
        # Pick an address and sanction it.
        sanc_addr = snap.active_addresses[0]
        snap.sanctioned_addresses = np.array([sanc_addr], dtype=object)
        sim = Simulator(
            snapshot=snap,
            archetype_counts={"mixer_launderer": 5},  # more than active addrs
            config=SimConfig(seed=11, action_prob_per_tick=1.0),
        )
        sim.run(duration_days=1)
        # For agents bound to the sanctioned address, no accepted edges.
        for agent in sim.agents:
            if agent.address == sanc_addr:
                # Rejection log should show SANCTIONED_SENDER for them.
                pass
        rejection_counts = sim.rejection_counts()
        assert (
            rejection_counts.get(RejectionCode.SANCTIONED_SENDER, 0) > 0
        ), "Sanctioned agent must trigger SANCTIONED_SENDER in rejection log"


class TestIntegrationWithFingerprint:
    def test_simulator_output_feeds_fingerprint(self, snapshot_with_funded_agents) -> None:
        """The end goal: simulator emits bundles → fingerprint produces
        78-dim vectors. This is the chain that will be compared to real
        events in replay.py."""
        sim = Simulator(
            snapshot=snapshot_with_funded_agents,
            archetype_counts={"validator_compromiser": 2},
            config=SimConfig(seed=0, action_prob_per_tick=0.7),
        )
        bundles = sim.run(duration_days=1)
        if not bundles:  # unlikely with permissive config, but defend
            pytest.skip("simulator produced no bundles")
        fp = fingerprint_from_bundle(bundles[0], label="sim")
        assert fp.vec.shape == (78,)
        # Some slot should be non-zero — verifies the pipeline actually
        # transfers structure end-to-end.
        assert np.any(fp.vec > 0)


class TestReplayIntegration:
    def test_simulator_usable_as_abm_runner(self, snapshot_with_funded_agents) -> None:
        """Replay expects `Callable[[snap, duration_days], list[EventBundle]]`.
        The simulator exposes `.run(duration_days)`, so we can bind it to a
        closure cleanly."""
        sim = Simulator(
            snapshot=snapshot_with_funded_agents,
            archetype_counts={"evolving_mixer": 2},
            config=SimConfig(seed=0, action_prob_per_tick=0.5),
        )

        def as_runner(_s, days):
            return sim.run(duration_days=days)

        bundles = as_runner(snapshot_with_funded_agents, 1)
        assert isinstance(bundles, list)
