"""Tests for openabm.labels — LabelIndex and snapshot enrichment."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from openabm.labels import (
    ENV_LABELS_PATH,
    LabelIndex,
    enrich_snapshot,
    load_labels,
    load_labels_with_ofac,
)
from openabm.ofac_sdn import SdnAddresses
from openabm.world_state import EthereumSnapshot, TronSnapshot


@pytest.fixture
def fake_labels_file(tmp_path) -> Path:
    data = {
        "0xAAA": {
            "chain": "ethereum",
            "exchange": True,
            "name": "Binance 14",
            "source": "known_exchanges",
        },
        "0xBBB": {
            "chain": "ethereum",
            "illicit": True,
            "source": "ofac",
            "name": "OFAC SDN Lazarus",
        },
        "0xCCC": {
            "chain": "ethereum",
            "ai_agent": True,
            "source": "virtuals",
            "name": "virtuals agent 7",
        },
        "0xDDD": {
            "chain": "bitcoin",  # wrong chain — filtered out
            "illicit": True,
            "source": "known_mixers",
        },
        # Upper-case key to verify we normalise to lower.
        "0xEEE": {"chain": "ethereum", "illicit": True, "source": "walletexplorer"},
    }
    p = tmp_path / "labels.json"
    p.write_text(json.dumps(data))
    return p


class TestLoadLabels:
    def test_filters_by_chain(self, fake_labels_file: Path) -> None:
        # Bypass lru_cache — different paths → different keys.
        idx = load_labels("ethereum", labels_path=fake_labels_file)
        # 0xDDD is bitcoin-only and must not appear.
        assert "0xddd" not in idx.illicit_addresses

    def test_exchange_flag_populates_cex(self, fake_labels_file: Path) -> None:
        idx = load_labels("ethereum", labels_path=fake_labels_file)
        assert "0xaaa" in idx.cex_addresses
        assert idx.name("0xAAA") == "Binance 14"

    def test_ofac_populates_sanctioned(self, fake_labels_file: Path) -> None:
        idx = load_labels("ethereum", labels_path=fake_labels_file)
        assert "0xbbb" in idx.sanctioned_addresses

    def test_illicit_flag_populates(self, fake_labels_file: Path) -> None:
        idx = load_labels("ethereum", labels_path=fake_labels_file)
        assert "0xeee" in idx.illicit_addresses

    def test_ai_agent_flag_populates(self, fake_labels_file: Path) -> None:
        idx = load_labels("ethereum", labels_path=fake_labels_file)
        assert "0xccc" in idx.ai_agent_addresses

    def test_unknown_chain_returns_empty(self, fake_labels_file: Path) -> None:
        # Clear cache first since it keys on (chain, path).
        load_labels.cache_clear()
        idx = load_labels("solana", labels_path=fake_labels_file)
        assert idx.n_labels == 0
        assert idx.chain == "solana"

    def test_missing_file_returns_empty(self, tmp_path: Path) -> None:
        load_labels.cache_clear()
        idx = load_labels("ethereum", labels_path=tmp_path / "does-not-exist.json")
        assert idx.n_labels == 0


class TestLabelIndexLookups:
    def test_lookups_are_case_insensitive(self) -> None:
        idx = LabelIndex(
            chain="ethereum",
            cex_addresses=frozenset({"0xaaa"}),
            sanctioned_addresses=frozenset({"0xbbb"}),
        )
        # Caller can pass mixed-case addresses (checksummed); lookup lowers.
        assert idx.is_cex("0xAAA")
        assert idx.is_sanctioned("0xBBB")
        assert not idx.is_cex("0xBBB")

    def test_n_labels_unions_categories(self) -> None:
        idx = LabelIndex(
            chain="ethereum",
            cex_addresses=frozenset({"0x1"}),
            sanctioned_addresses=frozenset({"0x1", "0x2"}),  # overlap
            illicit_addresses=frozenset({"0x2", "0x3"}),
        )
        # Union should deduplicate overlaps: {0x1, 0x2, 0x3}
        assert idx.n_labels == 3


class TestEnrichSnapshot:
    def test_enriches_ethereum_snapshot(self) -> None:
        snap = EthereumSnapshot()
        snap.active_addresses = np.array(["0xAAA", "0xBBB", "0xCCC", "0xZZZ"], dtype=object)
        labels = LabelIndex(
            chain="ethereum",
            cex_addresses=frozenset({"0xaaa"}),
            sanctioned_addresses=frozenset({"0xbbb"}),
        )
        enrich_snapshot(snap, labels=labels)

        assert snap.cex_hot_wallets.tolist() == ["0xaaa"]
        assert snap.sanctioned_addresses.tolist() == ["0xbbb"]
        # 0xZZZ is not in any label set and must not appear.
        assert "0xzzz" not in snap.cex_hot_wallets.tolist()

    def test_enriches_tron_snapshot(self) -> None:
        snap = TronSnapshot()
        # Tron in this dataset uses hex-form addresses, same lookup path.
        snap.active_addresses = np.array(
            ["0x00000000000000000000000000000000000000f1", "0xdead"], dtype=object
        )
        labels = LabelIndex(
            chain="tron",
            sanctioned_addresses=frozenset({"0x00000000000000000000000000000000000000f1"}),
        )
        enrich_snapshot(snap, labels=labels)
        assert snap.sanctioned_addresses.size == 1

    def test_enrich_none_labels_noop_loads_default(self, monkeypatch) -> None:
        """Passing labels=None triggers load_labels(chain) — verify it does
        not crash when no label file is configured (the shipped default:
        this repo carries no label store)."""
        snap = EthereumSnapshot()
        snap.active_addresses = np.array([], dtype=object)
        monkeypatch.setenv(ENV_LABELS_PATH, "/nonexistent/labels.json")
        load_labels.cache_clear()
        enrich_snapshot(snap, labels=None)
        assert snap.cex_hot_wallets.size == 0
        assert snap.sanctioned_addresses.size == 0


class TestLoadLabelsWithOfac:
    """load_labels_with_ofac layers OFAC SDN on top of the static cache."""

    def test_augments_ethereum_sanctions(self, fake_labels_file: Path) -> None:
        load_labels.cache_clear()
        fake_sdn = SdnAddresses(
            ethereum=frozenset({"0xnew1", "0xnew2"}),
            tron=frozenset(),
            bitcoin=frozenset(),
            source_path="/fake/sdn.csv",
        )
        with (
            patch("openabm.labels.fetch_sdn_csv", return_value=Path("/fake/sdn.csv")),
            patch(
                "openabm.labels.fetch_sdn_comments_csv",
                return_value=Path("/fake/sdn_comments.csv"),
            ),
            patch("openabm.labels.extract_crypto_addresses", return_value=fake_sdn),
        ):
            idx = load_labels_with_ofac("ethereum", labels_path=fake_labels_file)
        # Cache contributed 0xbbb, OFAC adds 0xnew1/2.
        assert "0xbbb" in idx.sanctioned_addresses
        assert "0xnew1" in idx.sanctioned_addresses
        assert "0xnew2" in idx.sanctioned_addresses

    def test_populates_tron_from_ofac_only(self, fake_labels_file: Path) -> None:
        """Tron has zero entries in the static cache; OFAC is the only
        source for Tron sanctions."""
        load_labels.cache_clear()
        fake_sdn = SdnAddresses(
            ethereum=frozenset(),
            tron=frozenset({"TAAA", "TBBB"}),
            bitcoin=frozenset(),
            source_path="/fake/sdn.csv",
        )
        with (
            patch("openabm.labels.fetch_sdn_csv", return_value=Path("/fake/sdn.csv")),
            patch(
                "openabm.labels.fetch_sdn_comments_csv",
                return_value=Path("/fake/sdn_comments.csv"),
            ),
            patch("openabm.labels.extract_crypto_addresses", return_value=fake_sdn),
        ):
            idx = load_labels_with_ofac("tron", labels_path=fake_labels_file)
        assert idx.sanctioned_addresses == frozenset({"TAAA", "TBBB"})

    def test_falls_back_to_cache_on_ofac_error(self, fake_labels_file: Path) -> None:
        """OFAC fetch exception must degrade to cache-only labels, not raise."""
        load_labels.cache_clear()
        with patch("openabm.labels.fetch_sdn_csv", side_effect=RuntimeError("offline")):
            idx = load_labels_with_ofac("ethereum", labels_path=fake_labels_file)
        # Cache-only result: 0xbbb is still sanctioned, no OFAC addresses added.
        assert "0xbbb" in idx.sanctioned_addresses
        assert len(idx.sanctioned_addresses) == 1

    def test_extraction_shortfall_degrades_but_is_not_filed_as_offline(
        self, fake_labels_file: Path
    ) -> None:
        """The reconciliation gate's refusal (lost designations) must reach
        the caller's log as its OWN event, not be swallowed by the generic
        offline fallback — a partial sanctions source is data loss, not a
        network blip. The served result stays conservative (cache-only)."""
        from openabm.ofac_sdn import SdnExtractionShortfall

        load_labels.cache_clear()
        with (
            patch("openabm.labels.fetch_sdn_csv", return_value=Path("/fake/sdn.csv")),
            patch(
                "openabm.labels.fetch_sdn_comments_csv",
                return_value=Path("/fake/sdn_comments.csv"),
            ),
            patch(
                "openabm.labels.extract_crypto_addresses",
                side_effect=SdnExtractionShortfall("lost XBT 1TruncFrag"),
            ),
            patch("openabm.labels.logger") as log,
        ):
            idx = load_labels_with_ofac("ethereum", labels_path=fake_labels_file)
        assert "0xbbb" in idx.sanctioned_addresses
        assert len(idx.sanctioned_addresses) == 1
        log.error.assert_called_once()
        assert log.error.call_args[0][0] == "ofac_extraction_refused_partial_set"
        log.warning.assert_not_called()
