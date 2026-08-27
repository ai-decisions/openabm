"""Tests for openabm.catalogue — DEX pool / bridge / mixer static registry."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from openabm.catalogue import (
    Bridge,
    DexPool,
    get_bridge,
    get_dex_pool,
    get_mixer,
    list_bridges,
    list_dex_pools,
    list_mixers,
    populate_snapshot,
)
from openabm.world_state import EthereumSnapshot, TronSnapshot

# ---------------------------------------------------------------------------
# Lookups
# ---------------------------------------------------------------------------


class TestDexPoolLookup:
    def test_known_pool_returns_entry(self) -> None:
        p = get_dex_pool("uniswap_v3_eth_usdc")
        assert p is not None
        assert isinstance(p, DexPool)
        assert p.chain == "ethereum"
        assert p.protocol == "uniswap_v3"

    def test_unknown_pool_returns_none(self) -> None:
        assert get_dex_pool("does_not_exist") is None

    def test_tron_pool_lookup(self) -> None:
        p = get_dex_pool("sunswap_trx_usdt")
        assert p is not None
        assert p.chain == "tron"

    def test_list_all_pools_spans_multiple_chains(self) -> None:
        chains = {p.chain for p in list_dex_pools()}
        assert "ethereum" in chains
        assert "tron" in chains

    def test_list_pools_filtered_by_chain(self) -> None:
        pools = list_dex_pools(chain="ethereum")
        assert len(pools) > 0
        assert all(p.chain == "ethereum" for p in pools)


class TestBridgeLookup:
    def test_known_bridge(self) -> None:
        b = get_bridge("wbtc_custodian")
        assert b is not None
        assert isinstance(b, Bridge)
        assert b.source_chain == "bitcoin"
        assert b.target_chain == "ethereum"

    def test_unknown_bridge(self) -> None:
        assert get_bridge("imaginary_bridge") is None

    def test_list_bridges_filtered(self) -> None:
        eth_sourced = list_bridges(source_chain="ethereum")
        assert all(b.source_chain == "ethereum" for b in eth_sourced)
        btc_sourced = list_bridges(source_chain="bitcoin")
        assert any(b.bridge_id == "wbtc_custodian" for b in btc_sourced)


class TestMixerLookup:
    def test_tornado_is_not_currently_sanctioned(self) -> None:
        """OFAC DELISTED the Tornado Cash pools on 2025-03-21 (post Van Loon).

        This test was previously the inverse and pinned a false live-designation
        claim in CI, so correcting the data broke the build. Verified against a
        live SDN fetch: zero hits for all four pool addresses.
        """
        m = get_mixer("tornado_cash_eth")
        assert m is not None
        assert not m.sanctioned
        assert "DELISTED 2025-03-21" in m.source
        assert len(m.contract_addresses) == 4  # 0.1/1/10/100 ETH pools

    def test_wasabi_heuristic_not_sanctioned(self) -> None:
        """Heuristic clusters are NOT OFAC-designated; Wasabi entry must
        not carry a sanctioned flag that could mislead compliance analysis."""
        m = get_mixer("wasabi_v2_btc")
        assert m is not None
        assert not m.sanctioned

    def test_list_sanctioned_only_filters(self) -> None:
        sanc = list_mixers(sanctioned_only=True)
        assert all(m.sanctioned for m in sanc)

    def test_no_mixer_claims_a_designation_without_naming_the_action(self) -> None:
        """Any sanctioned=True entry must name the designating action in
        `source`, so a stale flag cannot sit there unattributed."""
        for m in list_mixers(sanctioned_only=True):
            assert "OFAC" in m.source or "SDN" in m.source, (m.mixer_id, m.source)


# ---------------------------------------------------------------------------
# Snapshot integration
# ---------------------------------------------------------------------------


class TestPopulateSnapshot:
    def test_ethereum_snapshot_gets_eth_pools_only(self) -> None:
        snap = EthereumSnapshot()
        populate_snapshot(snap)
        assert len(snap.dex_pools) > 0
        # No Tron pool should leak into Ethereum snapshot.
        assert "sunswap_trx_usdt" not in snap.dex_pools
        # Verify expected key exists.
        assert "uniswap_v3_eth_usdc" in snap.dex_pools

    def test_tron_snapshot_gets_tron_pools_only(self) -> None:
        snap = TronSnapshot()
        populate_snapshot(snap)
        assert "sunswap_trx_usdt" in snap.dex_pools
        assert "uniswap_v3_eth_usdc" not in snap.dex_pools

    def test_bridges_visible_on_both_source_and_target_snapshots(self) -> None:
        """A bridge ETH→Tron must populate both an Ethereum and a Tron
        snapshot so either agent can reason about the route."""
        eth_snap = EthereumSnapshot()
        tron_snap = TronSnapshot()
        populate_snapshot(eth_snap)
        populate_snapshot(tron_snap)
        assert "cbridge_eth_tron" in eth_snap.bridges
        assert "cbridge_eth_tron" in tron_snap.bridges

    def test_validator_compatible_dict_shape(self) -> None:
        """Validator reads snap.dex_pools[id]['reserve_in'] etc.
        Populated values must carry those keys."""
        snap = EthereumSnapshot()
        populate_snapshot(snap)
        pool_info = snap.dex_pools["uniswap_v3_eth_usdc"]
        assert "reserve_in" in pool_info
        assert "reserve_out" in pool_info
        assert "protocol" in pool_info

    def test_validator_compatible_bridge_shape(self) -> None:
        snap = EthereumSnapshot()
        populate_snapshot(snap)
        bridge_info = snap.bridges["wbtc_custodian"]
        assert "tvl_wei" in bridge_info
        assert "median_wait_seconds" in bridge_info


# ---------------------------------------------------------------------------
# Frozen / immutable
# ---------------------------------------------------------------------------


class TestAddressFieldsAreRealOrNone:
    """Every address-typed field in the catalogue must hold either a
    structurally valid on-chain address or None — never a fabricated
    placeholder string. Publishing a made-up string in an address field
    (or a real third-party address labelled as a custodian) is a false
    public claim in an AML product."""

    import re as _re

    _EVM = _re.compile(r"^0x[0-9a-fA-F]{40}$")
    _TRON = _re.compile(r"^T[1-9A-HJ-NP-Za-km-z]{33}$")
    _BTC = _re.compile(r"^(bc1[a-z0-9]{25,59}|[13][a-km-zA-HJ-NP-Z1-9]{25,34})$")

    @classmethod
    def _is_addr_or_none(cls, v: str | None) -> bool:
        if v is None:
            return True
        return bool(cls._EVM.match(v) or cls._TRON.match(v) or cls._BTC.match(v))

    def test_all_dex_pool_contracts_valid(self) -> None:
        for p in list_dex_pools():
            assert self._is_addr_or_none(p.contract_address), (p.pool_id, p.contract_address)

    def test_all_bridge_addresses_valid(self) -> None:
        for b in list_bridges():
            assert self._is_addr_or_none(b.custodian_address), (b.bridge_id, b.custodian_address)
            assert self._is_addr_or_none(b.mint_address), (b.bridge_id, b.mint_address)

    def test_all_mixer_contract_addresses_valid(self) -> None:
        from openabm.catalogue import list_mixers

        for m in list_mixers():
            for a in m.contract_addresses:
                assert self._is_addr_or_none(a), (m.mixer_id, a)

    def test_no_placeholder_substring_anywhere(self) -> None:
        from openabm.catalogue import list_mixers

        for b in list_bridges():
            for v in (b.custodian_address, b.mint_address):
                assert v is None or "placeholder" not in v.lower()
        for m in list_mixers():
            for a in m.contract_addresses:
                assert "placeholder" not in a.lower(), (m.mixer_id, a)


class TestImmutability:
    def test_dex_pool_is_frozen(self) -> None:
        p = get_dex_pool("uniswap_v2_eth_usdc")
        with pytest.raises(FrozenInstanceError):
            p.name = "other"  # type: ignore[misc]

    def test_bridge_is_frozen(self) -> None:
        b = get_bridge("wormhole")
        with pytest.raises(FrozenInstanceError):
            b.tvl_wei = 0  # type: ignore[misc]

    def test_mixer_is_frozen(self) -> None:
        m = get_mixer("tornado_cash_eth")
        with pytest.raises(FrozenInstanceError):
            m.sanctioned = False  # type: ignore[misc]
