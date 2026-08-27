"""Tests for openabm.observables — real-data EventBundle from Athena."""

from __future__ import annotations

import pytest

# The warehouse extra (pyarrow) is optional; these tests exercise the
# Athena/Parquet path, so skip rather than error on a core-only install.
pytest.importorskip("pyarrow")

import pyarrow as pa

from openabm.observables import ENV_STAGE_URI, _edges_sql, load_real_bundle, window_around
from tests.fake_athena import FakeSource


class TestLoadRealBundle:
    def test_bitcoin_refuses_explicitly(self) -> None:
        with pytest.raises(NotImplementedError, match="input"):
            load_real_bundle("bitcoin", ["1abc"], "2024-06-01", "2024-06-10", native_to_usd=1.0)

    def test_unknown_chain_rejected(self) -> None:
        with pytest.raises(ValueError, match="unknown chain"):
            load_real_bundle("solana", ["x"], "2024-06-01", "2024-06-10", native_to_usd=1.0)

    def test_missing_stage_uri_fails_closed(self, monkeypatch) -> None:
        """The staging prefix identifies a private deployment: with neither
        argument nor OPENABM_OBSERVABLES_STAGE_URI the load must refuse,
        never invent a destination."""
        monkeypatch.delenv(ENV_STAGE_URI, raising=False)
        with pytest.raises(ValueError, match="staging URI"):
            load_real_bundle(
                "ethereum", ["0xaaa"], "2024-06-01", "2024-06-10", native_to_usd=1.0
            )

    def test_empty_addresses_gives_empty_bundle(self) -> None:
        b = load_real_bundle("ethereum", [], "2024-06-01", "2024-06-10", native_to_usd=1.0)
        assert b.edges == []

    def test_eth_native_edges_and_usd_conversion(self, tmp_path) -> None:
        fs = FakeSource(tmp_path)
        fs.unload_results["native"] = pa.table(
            {
                "from_address": ["0xaaa", "0xbbb"],
                "to_address": ["0xbbb", "0xccc"],
                "ts_unix": [1717200000.0, 1717203600.0],
                "amount_native": [str(2 * 10**18), str(10**18)],  # 2 ETH, 1 ETH
            }
        )
        # 1 wei = 3000/1e18 USD → 1 ETH = $3000
        bundle = load_real_bundle(
            "ethereum",
            ["0xaaa", "0xccc"],
            "2024-06-01",
            "2024-06-10",
            native_to_usd=3000 / 1e18,
            source=fs,
            stage_uri="stage://test/observables",
        )
        assert len(bundle.edges) == 2
        src, dst, ts, usd, asset = bundle.edges[0]
        assert (src, dst, ts, asset) == ("0xaaa", "0xbbb", 1717200000, "native")
        assert usd == pytest.approx(6000.0)
        assert bundle.total_volume_usd == pytest.approx(9000.0)
        assert bundle.duration_hours == pytest.approx(1.0)
        assert bundle.chains["0xaaa"] == "ethereum"

    def test_tron_usdt_second_query(self, tmp_path) -> None:
        fs = FakeSource(tmp_path)
        fs.unload_results["native"] = pa.table(
            {
                "from_address": ["0xt1"],
                "to_address": ["0xt2"],
                "ts_unix": [1717200000.0],
                "amount_native": ["1000000"],  # 1 TRX in sun
            }
        )
        fs.unload_results["usdt"] = pa.table(
            {
                "from_address": ["0xt2"],
                "to_address": ["0xt1"],
                "ts_unix": [1717201000.0],
                "amount_native": ["5000000"],  # 5 USDT
            }
        )
        bundle = load_real_bundle(
            "tron",
            ["0xt1", "0xt2"],
            "2024-06-01",
            "2024-06-10",
            native_to_usd=0.12 / 1e6,
            include_usdt=True,
            source=fs,
            stage_uri="stage://test/observables",
        )
        assets = sorted(e[4] for e in bundle.edges)
        assert assets == ["native", "usdt"]
        usdt_edge = next(e for e in bundle.edges if e[4] == "usdt")
        assert usdt_edge[3] == pytest.approx(5.0)  # 5e6 × 1e-6


class TestEdgesSql:
    def test_window_pruning_and_address_filter(self) -> None:
        sql = _edges_sql(
            "eth_transactions",
            "CAST(value AS decimal(38,0))",
            ["0xa", "0xb"],
            "2025-12-20",
            "2026-01-05",
            cap=1000,
            asset="native",
        )
        assert "year IN ('2025', '2026')" in sql
        assert "('0xa')" in sql and "('0xb')" in sql
        assert "LIMIT 1000" in sql
        assert "ORDER BY e.block_timestamp" in sql

    def test_injection_address_rejected(self) -> None:
        """Addresses reach this builder from data, not code — a quote must
        raise instead of landing inside the VALUES row."""
        import pytest

        with pytest.raises(ValueError):
            _edges_sql(
                "eth_transactions",
                "CAST(value AS decimal(38,0))",
                ["0xa'); DROP TABLE eth_transactions; --"],
                "2025-12-20",
                "2026-01-05",
                cap=1000,
                asset="native",
            )

    def test_injection_table_rejected(self) -> None:
        import pytest

        with pytest.raises(ValueError):
            _edges_sql(
                "eth_transactions; DROP TABLE x",
                "v",
                ["0xa"],
                "2025-12-20",
                "2026-01-05",
                cap=10,
                asset="native",
            )

    def test_usdt_contract_filter(self) -> None:
        sql = _edges_sql(
            "tron_trc20_transfers",
            "v",
            ["0xa"],
            "2024-06-01",
            "2024-06-10",
            cap=10,
            asset="usdt",
        )
        assert "token_address = '0xa614f803b6fd780986a42c78ec9c7f77e6ded13c'" in sql


class TestWindowAround:
    def test_default_bounds(self) -> None:
        lo, hi = window_around("2024-06-10")
        assert (lo, hi) == ("2024-06-07", "2024-06-24")
