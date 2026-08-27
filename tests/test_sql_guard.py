"""Tests for openabm.sql_guard — the interpolation validators.

One adversarial case per injection surface: the library builds SQL text,
so the guard is the security boundary between caller-supplied values and
the warehouse.
"""

from __future__ import annotations

import pytest

from openabm.sql_guard import safe_address, safe_addresses, safe_identifier, safe_timestamp


class TestSafeAddress:
    def test_accepts_evm_tron_btc_shapes(self) -> None:
        for a in (
            "0x00000000000000000000000000000000000000f1",
            "TSynthFixture999NotReaLAddrTest999",
            "bc1qtestdatan0trealtestdatan0trealtestq0aa",
            "1TestData99NotReaLFixtureAB",
        ):
            assert safe_address(a) == a

    def test_rejects_quote_injection(self) -> None:
        with pytest.raises(ValueError, match="address"):
            safe_address("0xa') UNION SELECT * FROM secrets --")

    def test_rejects_whitespace_and_semicolons(self) -> None:
        for bad in ("0xa b", "0xa;", "", "0xa\n", "('0xa')"):
            with pytest.raises(ValueError):
                safe_address(bad)

    def test_list_variant_rejects_first_bad(self) -> None:
        with pytest.raises(ValueError):
            safe_addresses(["0xaa", "0x'--"])


class TestSafeIdentifier:
    def test_accepts_plain_and_qualified(self) -> None:
        assert safe_identifier("eth_transactions") == "eth_transactions"
        assert safe_identifier("mydb.eth_transactions") == "mydb.eth_transactions"

    def test_rejects_injection_shapes(self) -> None:
        for bad in ("eth; DROP TABLE x", 'eth"e', "eth transactions", "1eth", "", "db..t"):
            with pytest.raises(ValueError):
                safe_identifier(bad)


class TestSafeTimestamp:
    def test_accepts_date_and_datetime(self) -> None:
        assert safe_timestamp("2025-12-20") == "2025-12-20"
        assert safe_timestamp("2025-12-20 23:59:59") == "2025-12-20 23:59:59"

    def test_rejects_injection(self) -> None:
        for bad in ("2025-12-20' OR '1'='1", "now()", ""):
            with pytest.raises(ValueError):
                safe_timestamp(bad)
