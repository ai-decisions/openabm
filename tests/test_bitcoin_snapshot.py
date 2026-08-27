"""Interface tests for openabm.bitcoin_snapshot — Athena/S3 UTXO snapshots.

Parallels test_world_state: FakeSource exercises the real build/load wiring
(one UNLOAD, manifest, materialisation) with zero AWS. The true-UTXO SQL is
contract-pinned structurally — the join shape is what makes the balance a
balance and not a flow proxy.
"""

from __future__ import annotations

import pytest

# The warehouse extra (pyarrow) is optional; these tests exercise the
# Athena/Parquet path, so skip rather than error on a core-only install.
pytest.importorskip("pyarrow")

from datetime import date

import pyarrow as pa

from openabm.bitcoin_snapshot import (
    BITCOIN_MAINNET_DATE,
    BitcoinSnapshot,
    _btc_active_utxo_sql,
)
from tests.fake_athena import FakeSource


class TestBitcoinSnapshotInit:
    def test_empty_init(self) -> None:
        snap = BitcoinSnapshot()
        assert snap.CHAIN == "bitcoin"
        assert snap.NATIVE_UNIT == "satoshi"
        assert snap.MAINNET_DATE == BITCOIN_MAINNET_DATE
        assert snap.active_addresses.size == 0
        assert snap.active_balances_wei.size == 0
        assert snap.dex_pools == {}
        assert snap.bridges == {}
        assert snap.meta is None


class TestBitcoinSnapshotLoadValidation:
    def test_rejects_future_date(self) -> None:
        future = date.today().replace(year=date.today().year + 10)
        with pytest.raises(ValueError, match="future"):
            BitcoinSnapshot.load(future)

    def test_rejects_pre_mainnet_date(self) -> None:
        with pytest.raises(ValueError, match="mainnet"):
            BitcoinSnapshot.load("2008-12-31")


class TestBitcoinSnapshotBuild:
    def _fake(self, tmp_path) -> FakeSource:
        fs = FakeSource(tmp_path)
        fs.unload_results["active"] = pa.table(
            {
                "address": ["bc1A", "bc1B", "1CCC"],
                "n_tx": [40, 12, 2],
                "balance_net": ["100000", "50000", "0"],
            }
        )
        return fs

    def test_cache_miss_builds_then_materialises(self, tmp_path) -> None:
        fs = self._fake(tmp_path)
        snap = BitcoinSnapshot.load("2024-06-01", source=fs)

        assert snap.active_addresses.tolist() == ["bc1A", "bc1B", "1CCC"]
        assert snap.active_balances_wei.tolist() == [100_000, 50_000, 0]
        assert snap.meta is not None
        assert snap.meta.chain == "bitcoin"
        assert snap.meta.n_active_addresses == 3
        assert "UTXO" in snap.meta.extra["balance_semantics"]
        assert len(fs.unload_calls) == 1

    def test_cache_hit_short_circuits(self, tmp_path) -> None:
        fs = self._fake(tmp_path)
        BitcoinSnapshot.load("2024-06-01", source=fs)
        n = len(fs.unload_calls)
        snap = BitcoinSnapshot.load("2024-06-01", source=fs)
        assert len(fs.unload_calls) == n
        assert snap.active_balances_wei.tolist() == [100_000, 50_000, 0]

    def test_cache_is_chain_scoped(self, tmp_path) -> None:
        fs = self._fake(tmp_path)
        BitcoinSnapshot.load("2024-06-01", source=fs)
        assert any("/bitcoin/2024-06-01" in u for u in fs.objects)


class TestBtcSql:
    def test_true_utxo_join_shape(self) -> None:
        """The balance must come from the outputs≤T anti-join on inputs≤T —
        if the LEFT JOIN / IS NULL pair disappears, the query degrades to a
        flow proxy and every downstream budget is wrong."""
        sql = _btc_active_utxo_sql(date(2026, 8, 1), window_days=7)
        assert "LEFT JOIN" in sql
        assert "i.spent_transaction_hash IS NULL" in sql
        assert "CROSS JOIN UNNEST" in sql
        assert "btc_patch_outputs_normalized" in sql
        assert "btc_patch_inputs_normalized" in sql
        # window pruning: only 2026 partitions for a 7-day window
        assert "year IN ('2026')" in sql
        # history side scans mainnet→T
        assert "'2009'" in sql
        assert f"LIMIT {20_000_000}" in sql
