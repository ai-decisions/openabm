"""Interface tests for openabm.world_state — Athena/S3 warehouse snapshots.

These tests run without AWS auth: every load()/build() gets a FakeSource
(duck-typed AthenaSource over the local filesystem), so the REAL build/load
wiring — manifest write, cache hit, part reads, uint256 coercion — is
exercised end-to-end with zero network. Their job is to pin the public
contract of the module for downstream code (constraints, simulator,
fingerprint, replay).
"""

from __future__ import annotations

import pytest

# The warehouse extra (pyarrow) is optional; these tests exercise the
# Athena/Parquet path, so skip rather than error on a core-only install.
pytest.importorskip("pyarrow")

from dataclasses import FrozenInstanceError
from datetime import date

import pyarrow as pa

from openabm.world_state import (
    DEFAULT_CACHE_PREFIX,
    ENV_CACHE_BUCKET,
    EthereumSnapshot,
    SnapshotMeta,
    TronSnapshot,
    _coerce_date,
    _evm_active_flows_sql,
    resolve_cache_location,
)
from tests.fake_athena import FakeSource


class TestDateCoercion:
    def test_accepts_date(self) -> None:
        d = date(2024, 6, 1)
        assert _coerce_date(d) is d

    def test_accepts_iso_str(self) -> None:
        assert _coerce_date("2024-06-01") == date(2024, 6, 1)

    def test_rejects_wrong_type(self) -> None:
        with pytest.raises(TypeError):
            _coerce_date(1717200000)  # type: ignore[arg-type]

    def test_rejects_malformed_str(self) -> None:
        with pytest.raises(ValueError):
            _coerce_date("06/01/2024")


class TestEthereumSnapshotInit:
    def test_empty_init(self) -> None:
        """Constructing without load() gives an empty, well-typed snapshot.

        Address dtype is `object` because a 42-char hex string and a uint256
        balance exceed fixed-width numpy types; both stored as Python objects.
        """
        snap = EthereumSnapshot()
        assert snap.snapshot_date is None
        assert snap.active_addresses.size == 0
        assert snap.active_addresses.dtype == object
        assert snap.active_balances_wei.size == 0
        assert snap.dex_pools == {}
        assert snap.bridges == {}
        assert snap.cex_hot_wallets.size == 0
        assert snap.sanctioned_addresses.size == 0
        assert snap.meta is None


class TestEthereumSnapshotLoad:
    def test_rejects_future_date(self) -> None:
        future = (date.today()).replace(year=date.today().year + 10)
        with pytest.raises(ValueError, match="future"):
            EthereumSnapshot.load(future)

    def test_rejects_pre_mainnet_date(self) -> None:
        with pytest.raises(ValueError, match="mainnet"):
            EthereumSnapshot.load("2014-01-01")

    def test_cache_miss_builds_then_materialises(self, tmp_path) -> None:
        """Cache miss → one UNLOAD, manifest written, arrays materialised.

        uint256 balances must survive the varchar round-trip exactly.
        """
        huge = 2**200
        fs = FakeSource(tmp_path)
        fs.unload_results["active"] = pa.table(
            {
                "address": ["0xaaa", "0xbbb", "0xccc"],
                "n_tx": [50, 10, 3],
                "balance_net": [str(10**18), "0", str(huge)],
            }
        )
        snap = EthereumSnapshot.load("2024-06-01", source=fs)

        assert snap.active_addresses.tolist() == ["0xaaa", "0xbbb", "0xccc"]
        assert snap.active_balances_wei.tolist() == [10**18, 0, huge]
        assert snap.meta is not None
        assert snap.meta.n_active_addresses == 3
        assert snap.meta.source_dataset == EthereumSnapshot.SOURCE_TABLES
        assert snap.meta.extra["scanned_bytes"]["active"] == 111_000_000
        assert len(fs.unload_calls) == 1
        # manifest landed at the canonical cache location (conftest exports
        # the test bucket via OPENABM_CACHE_BUCKET)
        import os

        meta_uri = (
            f"s3://{os.environ[ENV_CACHE_BUCKET]}/{DEFAULT_CACHE_PREFIX}/ethereum/"
            "2024-06-01/_snapshot_meta.json"
        )
        assert fs.object_exists(meta_uri)

    def test_cache_hit_short_circuits_athena(self, tmp_path) -> None:
        """A second load() of the same date must not touch Athena again."""
        fs = FakeSource(tmp_path)
        fs.unload_results["active"] = pa.table(
            {"address": ["0xaaa"], "n_tx": [1], "balance_net": ["5"]}
        )
        EthereumSnapshot.load("2024-06-01", source=fs)
        n_after_first = len(fs.unload_calls)

        snap2 = EthereumSnapshot.load("2024-06-01", source=fs)
        assert len(fs.unload_calls) == n_after_first  # no new UNLOAD
        assert snap2.active_balances_wei.tolist() == [5]


class TestSnapshotMeta:
    def test_is_frozen(self) -> None:
        meta = SnapshotMeta(
            chain="ethereum",
            snapshot_date="2024-06-01",
            n_active_addresses=0,
            n_dex_pools=0,
            n_bridges=0,
            n_cex_addresses=0,
            n_sanctioned_addresses=0,
            source_dataset="eth_transactions",
        )
        with pytest.raises(FrozenInstanceError):
            meta.chain = "tron"  # type: ignore[misc]


class TestDefaults:
    def test_cache_bucket_has_no_baked_in_default(self, monkeypatch) -> None:
        # The bucket identifies a private deployment: with no argument and
        # no OPENABM_CACHE_BUCKET there must be NO default — resolution
        # fails loudly instead of inventing a bucket.
        monkeypatch.delenv(ENV_CACHE_BUCKET, raising=False)
        with pytest.raises(ValueError, match="cache bucket"):
            resolve_cache_location(None, None)
        # the prefix, by contrast, always has a neutral default
        monkeypatch.setenv(ENV_CACHE_BUCKET, "some-bucket")
        assert resolve_cache_location(None, None) == ("some-bucket", DEFAULT_CACHE_PREFIX)


class TestSqlBuilder:
    def test_partition_pruning_and_window(self) -> None:
        """The single-scan query must prune by year and bound the timestamp
        window on BOTH branches (in/out), or a snapshot silently scans the
        full table (the mechanical cap catches it at $5, but the snapshot
        would be wrong-cost, not wrong-data)."""
        sql = _evm_active_flows_sql(
            table="eth_transactions",
            value_expr="CAST(value AS decimal(38,0))",
            d=date(2026, 1, 15),
            window_days=90,
        )
        assert sql.count("year IN ('2025', '2026')") == 2
        assert sql.count("BETWEEN TIMESTAMP '2025-10-17 00:00:00'") == 2
        assert "ORDER BY n_tx DESC" in sql
        assert "LIMIT" in sql

    def test_uncapped_variant_has_no_limit(self) -> None:
        sql = _evm_active_flows_sql(
            table="t",
            value_expr="v",
            d=date(2026, 1, 15),
            window_days=7,
            cap=None,
            balance_col="usdt_net",
        )
        assert "LIMIT" not in sql
        assert "usdt_net" in sql


# ---------------------------------------------------------------------------
# TronSnapshot tests — parallel surface of the ETH tests plus USDT coverage.
# ---------------------------------------------------------------------------


class TestTronSnapshotInit:
    def test_empty_init(self) -> None:
        snap = TronSnapshot()
        assert snap.CHAIN == "tron"
        assert snap.NATIVE_UNIT == "sun"
        assert "tron_transactions_normalized" in snap.SOURCE_TABLES
        assert snap.active_addresses.size == 0
        assert snap.usdt_balances_wei.size == 0
        assert snap.meta is None


class TestTronSnapshotLoad:
    def test_rejects_pre_mainnet_date(self) -> None:
        with pytest.raises(ValueError, match="mainnet"):
            TronSnapshot.load("2017-01-01")

    def _fake(self, tmp_path) -> FakeSource:
        fs = FakeSource(tmp_path)
        fs.unload_results["active"] = pa.table(
            {
                "address": ["0xaa1", "0xbb2", "0xcc3"],
                "n_tx": [100, 50, 10],
                "balance_net": ["1000000", "0", "-500000"],
            }
        )
        fs.unload_results["usdt"] = pa.table(
            {
                "address": ["0xbb2"],  # only one has USDT exposure
                "n_tx": [4],
                "usdt_net": ["6000000"],  # 6 USDT (6 decimals)
            }
        )
        return fs

    def test_cache_miss_builds_native_and_usdt(self, tmp_path) -> None:
        fs = self._fake(tmp_path)
        snap = TronSnapshot.load("2024-06-01", source=fs)

        assert snap.active_addresses.tolist() == ["0xaa1", "0xbb2", "0xcc3"]
        # Native balance: negative net flow must survive (proxy semantics).
        assert snap.active_balances_wei.tolist() == [1_000_000, 0, -500_000]
        # USDT: aligned to active_addresses; missing → 0.
        assert snap.usdt_balances_wei.tolist() == [0, 6_000_000, 0]
        assert snap.meta is not None
        assert snap.meta.chain == "tron"
        assert snap.meta.n_active_addresses == 3
        assert len(fs.unload_calls) == 2  # native + usdt

    def test_tron_cache_is_chain_scoped(self, tmp_path) -> None:
        """Cache URIs must include the chain so ETH and Tron snapshots for
        the same date don't collide."""
        fs = self._fake(tmp_path)
        TronSnapshot.load("2024-06-01", source=fs)
        assert any("/tron/2024-06-01" in u for u in fs.objects)
        assert not any("/ethereum/" in u for u in fs.objects)

    def test_usdt_query_filters_contract(self, tmp_path) -> None:
        fs = self._fake(tmp_path)
        TronSnapshot.load("2024-06-01", source=fs)
        usdt_sql = next(sql for sql, dest in fs.unload_calls if dest.endswith("usdt"))
        assert TronSnapshot.USDT_CONTRACT in usdt_sql

    def test_cache_hit_short_circuits(self, tmp_path) -> None:
        fs = self._fake(tmp_path)
        TronSnapshot.load("2024-06-01", source=fs)
        n = len(fs.unload_calls)
        snap = TronSnapshot.load("2024-06-01", source=fs)
        assert len(fs.unload_calls) == n
        assert snap.usdt_balances_wei.tolist() == [0, 6_000_000, 0]


class TestEmptyWindowGuard:
    def test_empty_active_build_fails_loudly(self, tmp_path) -> None:
        """A window with no data must raise, not write a silent empty
        manifest (measured 22.08: eth substrate ends 2026-04-24; a
        2026-08-01 build wrote 0 files and looked 'built')."""
        import pyarrow as pa

        fs = FakeSource(tmp_path)
        fs.unload_results["active"] = pa.table(
            {
                "address": pa.array([], type=pa.string()),
                "n_tx": pa.array([], type=pa.int64()),
                "balance_net": pa.array([], type=pa.string()),
            }
        )
        # FakeSource writes a part file even for an empty table — emulate the
        # real UNLOAD (no rows → no files) by clearing the returned file list.
        orig = fs.unload

        def empty_unload(sql, dest, timeout_s=0):
            r = orig(sql, dest, timeout_s)
            return {**r, "files": []}

        fs.unload = empty_unload  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="NO rows"):
            EthereumSnapshot.load("2024-06-01", source=fs)
