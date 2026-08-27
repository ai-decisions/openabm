"""Tests for openabm.ground_truth — GroundTruthEvent + Registry."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from openabm.ground_truth import (
    SEED_EVENTS,
    GroundTruthEvent,
    GroundTruthRegistry,
    seed_registry,
)

# ---------------------------------------------------------------------------
# Event invariants
# ---------------------------------------------------------------------------


class TestEventValidation:
    def test_missing_name_rejected(self) -> None:
        with pytest.raises(ValueError, match="name"):
            GroundTruthEvent(
                name="",
                date="2024-01-01",
                category="x",
                impact_usd=None,
                on_chain_addresses=(),
                source_urls=("https://example.com",),
                chain="ethereum",
                attack_class="other",
            )

    def test_invalid_date_rejected(self) -> None:
        with pytest.raises(ValueError):
            GroundTruthEvent(
                name="Test",
                date="not-a-date",
                category="x",
                impact_usd=None,
                on_chain_addresses=(),
                source_urls=("https://example.com",),
                chain="ethereum",
                attack_class="other",
            )

    def test_empty_source_urls_rejected(self) -> None:
        """Provenance is mandatory — paper reviewers expect ≥1 source."""
        with pytest.raises(ValueError, match="source_url"):
            GroundTruthEvent(
                name="Test",
                date="2024-01-01",
                category="x",
                impact_usd=None,
                on_chain_addresses=(),
                source_urls=(),
                chain="ethereum",
                attack_class="other",
            )

    def test_year_quarter_derived(self) -> None:
        e = GroundTruthEvent(
            name="X",
            date="2025-08-15",
            category="x",
            impact_usd=None,
            on_chain_addresses=(),
            source_urls=("https://example.com",),
            chain="ethereum",
            attack_class="other",
        )
        assert e.year == 2025
        assert e.quarter == "2025Q3"

    def test_event_is_frozen(self) -> None:
        e = GroundTruthEvent(
            name="X",
            date="2025-01-01",
            category="x",
            impact_usd=None,
            on_chain_addresses=(),
            source_urls=("https://example.com",),
            chain="ethereum",
            attack_class="other",
        )
        with pytest.raises(FrozenInstanceError):
            e.name = "Y"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Registry basics
# ---------------------------------------------------------------------------


def _evt(name: str, date_: str, chain: str = "ethereum") -> GroundTruthEvent:
    return GroundTruthEvent(
        name=name,
        date=date_,
        category="test",
        impact_usd=None,
        on_chain_addresses=(),
        source_urls=("https://example.com",),
        chain=chain,
        attack_class="other",
    )


class TestRegistryBasics:
    def test_add_and_len(self) -> None:
        reg = GroundTruthRegistry()
        reg.add(_evt("A", "2024-01-01"))
        reg.add(_evt("B", "2024-02-01"))
        assert len(reg) == 2

    def test_duplicate_skipped(self) -> None:
        reg = GroundTruthRegistry()
        reg.add(_evt("Dup", "2024-01-01"))
        reg.add(_evt("Dup", "2024-01-01"))
        assert len(reg) == 1

    def test_same_name_different_date_kept(self) -> None:
        """Name collisions with different dates are kept — e.g. multiple
        rounds of OFAC designations for the same entity."""
        reg = GroundTruthRegistry()
        reg.add(_evt("Sanction", "2023-01-01"))
        reg.add(_evt("Sanction", "2024-06-01"))
        assert len(reg) == 2

    def test_filter_by_chain(self) -> None:
        reg = GroundTruthRegistry()
        reg.add(_evt("E1", "2024-01-01", chain="ethereum"))
        reg.add(_evt("T1", "2024-01-01", chain="tron"))
        eth = reg.by_chain("ethereum")
        assert len(eth) == 1
        assert eth[0].name == "E1"


# ---------------------------------------------------------------------------
# Temporal split
# ---------------------------------------------------------------------------


class TestTemporalSplit:
    def test_split_respects_frozen_boundaries(self) -> None:
        """Split dates are locked constants; changing them silently would
        invalidate all Phase 4 walk-forward numbers."""
        reg = GroundTruthRegistry()
        # Dates chosen against the locked boundaries: train < 2024-01-01,
        # val in [2024-01-01, 2025-07-01), held-out >= 2025-07-01.
        reg.add(_evt("Train1", "2022-06-01"))
        reg.add(_evt("Train2", "2023-12-31"))
        reg.add(_evt("Val1", "2024-09-01"))
        reg.add(_evt("Val2", "2025-06-30"))
        reg.add(_evt("Held1", "2025-07-01"))
        reg.add(_evt("Held2", "2025-11-01"))

        train = {e.name for e in reg.train_cohort()}
        val = {e.name for e in reg.val_cohort()}
        held = {e.name for e in reg.heldout_cohort()}

        assert train == {"Train1", "Train2"}
        assert val == {"Val1", "Val2"}
        assert held == {"Held1", "Held2"}

    def test_cohorts_are_disjoint(self) -> None:
        reg = seed_registry()
        train = set(reg.train_cohort())
        val = set(reg.val_cohort())
        held = set(reg.heldout_cohort())
        assert train & val == set()
        assert val & held == set()
        assert train & held == set()

    def test_cohorts_union_equals_all(self) -> None:
        reg = seed_registry()
        union = set(reg.train_cohort()) | set(reg.val_cohort()) | set(reg.heldout_cohort())
        assert union == set(reg.events)


# ---------------------------------------------------------------------------
# Seed registry
# ---------------------------------------------------------------------------


class TestSeedRegistry:
    def test_seed_is_non_empty(self) -> None:
        reg = seed_registry()
        assert len(reg) >= 10

    def test_seed_spans_multiple_chains(self) -> None:
        reg = seed_registry()
        chains = {e.chain for e in reg.events}
        # Must cover at least ETH and Tron (BTC when parser lands).
        assert "ethereum" in chains
        assert "tron" in chains

    def test_seed_spans_the_temporal_split(self) -> None:
        """The seed must straddle the split so cohort logic is exercised
        without the shipped artifact. Held-out coverage itself comes from the
        shipped registry (asserted in TestShippedRegistryManifest), whose
        held-out window starts at VAL_END = 2025-07-01."""
        reg = seed_registry()
        assert len(reg.train_cohort()) >= 2
        assert len(reg.val_cohort()) >= 1

    def test_shipped_registry_has_held_out_events(self) -> None:
        """Held-out cohort must be non-empty, otherwise temporal validation
        has nothing to test on."""
        assert len(GroundTruthRegistry.load().heldout_cohort()) >= 2

    def test_seed_events_have_sources(self) -> None:
        for e in SEED_EVENTS:
            assert len(e.source_urls) >= 1

    def test_seed_events_map_to_archetypes(self) -> None:
        """Every event's attack_class should be a known archetype or
        'other' — otherwise the Phase 4 ablation by attack_class has a
        hole."""
        from openabm.agents import list_archetypes

        valid = set(list_archetypes()) | {"other"}
        for e in SEED_EVENTS:
            assert e.attack_class in valid, f"Unknown attack_class: {e.attack_class}"


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


class TestSummary:
    def test_summary_reports_totals(self) -> None:
        reg = seed_registry()
        s = reg.summary()
        assert s["total"] == len(reg)
        assert isinstance(s["by_chain"], dict)
        assert isinstance(s["by_year"], dict)
        assert s["train_count"] + s["val_count"] + s["heldout_count"] == s["total"]


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------


class TestIO:
    def test_save_load_roundtrip(self, tmp_path: Path) -> None:
        reg = seed_registry()
        path = tmp_path / "gt.json"
        reg.save(path)
        loaded = GroundTruthRegistry.load(path)
        assert len(loaded) == len(reg)
        # Set of (name, date, chain) tuples must match exactly.
        orig_keys = {(e.name, e.date, e.chain) for e in reg.events}
        new_keys = {(e.name, e.date, e.chain) for e in loaded.events}
        assert orig_keys == new_keys

    def test_load_missing_returns_empty(self, tmp_path: Path) -> None:
        reg = GroundTruthRegistry.load(tmp_path / "nonexistent.json")
        assert len(reg) == 0


# ---------------------------------------------------------------------------
# Shipped-artifact manifest — composition gate
# ---------------------------------------------------------------------------


class TestShippedRegistryManifest:
    """Pin the SHIPPED registry's size and composition.

    Why: 49 events (18.5 % of the registry) were once removed with the whole
    suite green, because the only count assertion ran against the 15 in-code
    seed events. A deliberate change updates this manifest in the same commit;
    an accidental one fails here.
    """

    EXPECTED_N = 253
    EXPECTED_COHORTS = {"train": 175, "val": 60, "heldout": 18}
    EXPECTED_CATEGORIES = {
        "bridge_exploit": 20,
        "darknet_exploitation": 1,
        "darknet_market_takedown": 8,
        "defi_exploit": 28,
        "entity_reconstitution": 1,
        "exchange_breach": 27,
        "exchange_collapse": 1,
        "exchange_enforcement": 1,
        "exchange_fraud": 1,
        "exchange_hack": 1,
        "exploit": 3,
        "frontend_compromise": 5,
        "governance_attack": 3,
        "insider_attack": 2,
        "key_compromise": 6,
        "law_enforcement": 2,
        "legal_action": 5,
        "market_manipulation": 1,
        "mixer_enforcement": 1,
        "mixer_indictment": 3,
        "mixer_takedown": 1,
        "money_laundering": 4,
        "ofac_designation": 83,
        "oracle_manipulation": 3,
        "sanctions_designation": 32,
        "sanctions_enforcement": 1,
        "scam": 2,
        "state_actor_rail": 2,
        "unlicensed_exchange": 1,
        "validator_compromise": 1,
        "wallet_breach": 2,
        "wallet_compromise": 1,
    }

    def _shipped(self) -> GroundTruthRegistry:
        return GroundTruthRegistry.load()

    def test_shipped_event_count(self) -> None:
        assert len(self._shipped()) == self.EXPECTED_N

    def test_shipped_declared_count_matches_array(self) -> None:
        import json

        from openabm.ground_truth import DEFAULT_GT_PATH

        payload = json.loads(DEFAULT_GT_PATH.read_text(encoding="utf-8"))
        assert payload["n_events"] == len(payload["events"]) == self.EXPECTED_N

    def test_shipped_category_histogram(self) -> None:
        from collections import Counter

        actual = dict(Counter(e.category for e in self._shipped().events))
        assert actual == self.EXPECTED_CATEGORIES

    def test_shipped_cohort_sizes(self) -> None:
        reg = self._shipped()
        actual = {
            "train": len(reg.train_cohort()),
            "val": len(reg.val_cohort()),
            "heldout": len(reg.heldout_cohort()),
        }
        assert actual == self.EXPECTED_COHORTS

    def test_every_shipped_event_has_a_public_http_source(self) -> None:
        offenders = [
            e.name
            for e in self._shipped().events
            if not any(str(u).startswith(("http://", "https://")) for u in e.source_urls)
        ]
        assert offenders == [], offenders

    def test_no_internal_qa_notes_in_shipped_descriptions(self) -> None:
        import re

        note = re.compile(r"\[(?:[^\]\n]*\b20\d\d-\d\d-\d\d\s*:|address blanked)")
        offenders = [e.name for e in self._shipped().events if note.search(e.description)]
        assert offenders == [], offenders

    def test_seed_events_carry_no_internal_qa_notes(self) -> None:
        """The same notes lived in SEED_EVENTS long after being stripped from
        the JSON — code and shipped data must agree."""
        import re

        from openabm.ground_truth import SEED_EVENTS

        note = re.compile(r"\[(?:[^\]\n]*\b20\d\d-\d\d-\d\d\s*:|address blanked)")
        offenders = [e.name for e in SEED_EVENTS if note.search(e.description)]
        assert offenders == [], offenders

    def test_save_round_trips_the_shipped_bytes(self, tmp_path) -> None:
        """`save()` must reproduce the shipped artifact byte-for-byte, so a
        documented regeneration is a content diff, not a whole-file reformat."""
        from openabm.ground_truth import DEFAULT_GT_PATH

        out = tmp_path / "regen.json"
        self._shipped().save(out)
        assert out.read_bytes() == DEFAULT_GT_PATH.read_bytes()

    def test_no_two_events_share_an_address_list(self) -> None:
        """25 events once shared 3 identical address lists, because the
        generator attached the first 5 of the GLOBAL per-chain SDN pool to
        every named designation. Real OFAC addresses were therefore published
        under the wrong programmes (Lazarus addresses appeared under
        unrelated designations). An event either has its own list or none."""
        from collections import Counter

        lists = Counter(
            tuple(e.on_chain_addresses) for e in self._shipped().events if e.on_chain_addresses
        )
        shared = {k: v for k, v in lists.items() if v > 1}
        assert shared == {}, {k[0][:16] + "...": v for k, v in shared.items()}

    def test_designation_events_only_claim_addresses_they_can_source(self) -> None:
        """A designation event with addresses must cite a source that could
        carry them (the SDN list itself or a designating action), not a blog."""
        for e in self._shipped().events:
            if e.category in {"ofac_designation", "sanctions_designation"} and e.on_chain_addresses:
                assert any(
                    ("ofac" in u.lower() or "treasury" in u.lower() or "sdn" in u.lower())
                    for u in e.source_urls
                ), (e.name, e.source_urls)

    def test_no_two_events_share_a_name(self) -> None:
        """One incident was recorded twice under the same name a day apart
        ($81.0M and $81.6M), inflating both the count and the impact total."""
        from collections import Counter

        dupes = {k: v for k, v in Counter(e.name for e in self._shipped().events).items() if v > 1}
        assert dupes == {}, dupes

    def test_every_address_is_well_formed(self) -> None:
        """Ten shipped 'addresses' were truncated fragments — '3', '1Gq',
        'bc1qtnr3t28l' — because extraction emitted whatever a regex matched.
        Publishing a fragment in an address field of an AML dataset is a defect,
        so every address must match a known family, and the base58check
        families must verify.
        """
        import hashlib
        import re

        b58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"

        def b58check_ok(a: str) -> bool:
            n = 0
            for ch in a:
                i = b58.find(ch)
                if i < 0:
                    return False
                n = n * 58 + i
            raw = n.to_bytes((n.bit_length() + 7) // 8, "big")
            raw = b"\x00" * (len(a) - len(a.lstrip("1"))) + raw
            if len(raw) < 5:
                return False
            return hashlib.sha256(hashlib.sha256(raw[:-4]).digest()).digest()[:4] == raw[-4:]

        families = (
            (re.compile(r"\A0x[0-9a-fA-F]{40}\Z"), None),                       # EVM
            (re.compile(r"\Abc1[a-z0-9]{25,59}\Z"), None),                      # bech32
            (re.compile(r"\AT[1-9A-HJ-NP-Za-km-z]{33}\Z"), b58check_ok),        # Tron
            (re.compile(r"\A[13][1-9A-HJ-NP-Za-km-z]{25,34}\Z"), b58check_ok),  # BTC legacy/P2SH
            (re.compile(r"\A[48][1-9A-HJ-NP-Za-km-z]{94}\Z"), None),            # Monero
            (re.compile(r"\A[qp][a-z0-9]{41}\Z"), None),                        # Bitcoin Cash
            (re.compile(r"\A[1-9A-HJ-NP-Za-km-z]{32,44}\Z"), None),             # Solana
            (re.compile(r"\ASP[0-9A-Z]{38,42}\Z"), None),                       # Stacks
        )

        offenders = []
        for e in self._shipped().events:
            for a in e.on_chain_addresses:
                for pattern, check in families:
                    if pattern.match(a):
                        if check and not check(a):
                            offenders.append((e.name, a, "checksum"))
                        break
                else:
                    offenders.append((e.name, a, "unknown-format"))
        assert offenders == [], offenders
