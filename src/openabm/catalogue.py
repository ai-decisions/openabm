"""Static registry of DEX pools, bridges, and mixers for ABM v2.

Why static + tiny, not loaded from chain:
    The simulator needs "is X a known bridge?" answers in microseconds,
    for millions of actions per run. Live chain queries are out of scope
    for this pass — full dynamic reserves come from snapshot warehouse
    queries once pool-reserves schema lands in Phase 2.

Every entry carries provenance metadata (`source`, `first_seen`) so the
paper's reproducibility appendix can trace every number back to a public
dataset / audit report.

Public surface:
    get_dex_pool(pool_id) -> DexPool | None
    get_bridge(bridge_id) -> Bridge | None
    get_mixer(mixer_id) -> Mixer | None
    populate_snapshot(snap) -> None
        fills snap.dex_pools and snap.bridges from the registry and from
        any Tron/ETH-specific filters (e.g. BTC snap has no DEX pools)

Lookups are O(1) via module-level dicts. Write additions alphabetically.
"""

from __future__ import annotations

from dataclasses import dataclass

import structlog

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DexPool:
    """A decentralised exchange liquidity pool."""

    pool_id: str
    chain: str
    name: str
    protocol: str  # "uniswap_v2", "uniswap_v3", "sunswap_v2", etc.
    token_in: str  # base asset symbol, e.g. "ETH"
    token_out: str
    contract_address: str | None
    # Reserves are proxies — the snapshot build enriches them at runtime;
    # these defaults are used by the ActionValidator before runtime data
    # is available (sanity swaps won't crash on empty snapshot).
    reserve_in: int = 0
    reserve_out: int = 0
    source: str = ""  # provenance: "uniswap subgraph 2024-06", etc.


@dataclass(frozen=True)
class Bridge:
    """Cross-chain bridge with one-directional capacity."""

    bridge_id: str
    source_chain: str
    target_chain: str
    # source-chain deposit sink; None when the operator has no single
    # publicly attributable address (never a made-up placeholder — this
    # catalogue publishes real-world claims).
    custodian_address: str | None
    mint_address: str | None  # target-chain mint/wrap address
    tvl_wei: int  # current TVL in source-chain native units
    median_wait_seconds: int
    source: str = ""


@dataclass(frozen=True)
class Mixer:
    """On-chain mixing / privacy-preserving service."""

    mixer_id: str
    chain: str
    name: str
    contract_addresses: tuple[str, ...]  # e.g. Tornado Cash pool contracts per denomination
    sanctioned: bool = False
    source: str = ""


# ---------------------------------------------------------------------------
# Ethereum DEX pools — top by 2024 volume, Uniswap v2/v3 + Curve.
# Reserves are placeholder integers; they're overwritten by the snapshot
# enricher at runtime. Addresses are checksummed lowercase.
# ---------------------------------------------------------------------------


_ETH_DEX_POOLS: dict[str, DexPool] = {
    "uniswap_v2_eth_usdc": DexPool(
        pool_id="uniswap_v2_eth_usdc",
        chain="ethereum",
        name="Uniswap v2 WETH/USDC",
        protocol="uniswap_v2",
        token_in="WETH",
        token_out="USDC",
        contract_address="0xb4e16d0168e52d35cacd2c6185b44281ec28c9dc",
        source="uniswap v2 subgraph",
    ),
    "uniswap_v3_eth_usdc": DexPool(
        pool_id="uniswap_v3_eth_usdc",
        chain="ethereum",
        name="Uniswap v3 WETH/USDC 0.05%",
        protocol="uniswap_v3",
        token_in="WETH",
        token_out="USDC",
        contract_address="0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640",
        source="uniswap v3 subgraph",
    ),
    "uniswap_v3_eth_usdt": DexPool(
        pool_id="uniswap_v3_eth_usdt",
        chain="ethereum",
        name="Uniswap v3 WETH/USDT 0.3%",
        protocol="uniswap_v3",
        token_in="WETH",
        token_out="USDT",
        contract_address="0x4e68ccd3e89f51c3074ca5072bbac773960dfa36",
        source="uniswap v3 subgraph",
    ),
    "curve_3pool": DexPool(
        pool_id="curve_3pool",
        chain="ethereum",
        name="Curve 3Pool",
        protocol="curve",
        token_in="USDT",
        token_out="USDC",
        contract_address="0xbebc44782c7db0a1a60cb6fe97d0b483032ff1c7",
        source="curve.fi",
    ),
    "sushi_eth_usdc": DexPool(
        pool_id="sushi_eth_usdc",
        chain="ethereum",
        name="SushiSwap WETH/USDC",
        protocol="sushiswap_v2",
        token_in="WETH",
        token_out="USDC",
        contract_address="0x397ff1542f962076d0bfe58ea045ffa2d347aca0",
        source="sushiswap subgraph",
    ),
}


_TRON_DEX_POOLS: dict[str, DexPool] = {
    "sunswap_trx_usdt": DexPool(
        pool_id="sunswap_trx_usdt",
        chain="tron",
        name="SunSwap TRX/USDT",
        protocol="sunswap_v2",
        token_in="TRX",
        token_out="USDT",
        # No verified public pool address: the value previously here exists on
        # neither Tron nor Ethereum (empty getcontract, zero codesize).
        contract_address=None,
        source="pool identity only; address not verified",
    ),
    "justswap_trx_usdd": DexPool(
        pool_id="justswap_trx_usdd",
        chain="tron",
        name="JustSwap TRX/USDD",
        protocol="justswap_v2",
        token_in="TRX",
        token_out="USDD",
        contract_address=None,
        source="pool identity only; address not verified",
    ),
}


# ---------------------------------------------------------------------------
# Bridges — 2024 TVL-ranked cross-chain routes relevant to fincrime.
# TVL values are illustrative (USD at capture date); runtime enricher
# replaces them with current warehouse-derived figures.
# ---------------------------------------------------------------------------


_BRIDGES: dict[str, Bridge] = {
    "wbtc_custodian": Bridge(
        bridge_id="wbtc_custodian",
        source_chain="bitcoin",
        target_chain="ethereum",
        # BitGo custodian cold wallets rotate; there is no single public
        # deposit address to attribute — None, not a placeholder.
        custodian_address=None,
        mint_address="0x2260fac5e5542a773aa44fbcfedf7c193bc2c599",  # WBTC contract
        tvl_wei=170_000 * 10**8,  # 170K BTC in satoshis
        median_wait_seconds=3600,
        source="BitGo / Coinbase Custody",
    ),
    "wormhole": Bridge(
        bridge_id="wormhole",
        source_chain="ethereum",
        target_chain="solana",
        custodian_address="0x3ee18b2214aff97000d974cf647e7c347e8fa585",
        mint_address=None,
        tvl_wei=500_000 * 10**18,  # 500K ETH illustrative
        median_wait_seconds=600,
        source="wormhole explorer",
    ),
    "cbridge_eth_tron": Bridge(
        bridge_id="cbridge_eth_tron",
        source_chain="ethereum",
        target_chain="tron",
        custodian_address="0x5427fefa711eff984124bfbb1ab6fbf5e3da1820",
        # Tron-side receiver has no verified public attribution — None,
        # not a fabricated string in an address-typed field.
        mint_address=None,
        tvl_wei=50_000 * 10**18,
        median_wait_seconds=1800,
        source="cbridge api",
    ),
    "tbtc_v2": Bridge(
        bridge_id="tbtc_v2",
        source_chain="bitcoin",
        target_chain="ethereum",
        # tBTC v2 derives a wallet per deposit; no fixed custodian address
        # exists to publish.
        custodian_address=None,
        mint_address="0x18084fba666a33d37592fa2633fd49a74dd93a88",  # tBTC token
        tvl_wei=5_000 * 10**8,
        median_wait_seconds=10800,
        source="threshold network",
    ),
    # Historical — retired 2023 but referenced by pre-retirement ground-truth.
    "multichain_historical": Bridge(
        bridge_id="multichain_historical",
        source_chain="ethereum",
        target_chain="tron",
        custodian_address="0x6b7a87899490ece95443e979ca9485cbe7e71522",
        mint_address=None,
        tvl_wei=0,
        median_wait_seconds=0,
        source="Multichain (defunct 2023-07)",
    ),
}


# ---------------------------------------------------------------------------
# Mixers — sanctioned status captured per entity.
# ---------------------------------------------------------------------------


_MIXERS: dict[str, Mixer] = {
    "tornado_cash_eth": Mixer(
        mixer_id="tornado_cash_eth",
        chain="ethereum",
        name="Tornado Cash (ETH pools)",
        contract_addresses=(
            "0x12d66f87a04a9e220743712ce6d9bb1b5616b8fc",  # 0.1 ETH
            "0x47ce0c6ed5b0ce3d3a51fdb1c52dc66a7c3c2936",  # 1 ETH
            "0x910cbd523d972eb0a6f4cae4618ad62622b39dbf",  # 10 ETH
            "0xa160cdab225685da1d56aa342ad8841c3b53f291",  # 100 ETH
        ),
        # OFAC DELISTED the Tornado Cash pools on 2025-03-21 (recent-actions/
        # 20250321) following Van Loon. Verified against a live SDN fetch:
        # zero hits for all four pool addresses, control address present.
        # Keeping sanctioned=True would be a false live-designation claim.
        sanctioned=False,
        source="OFAC SDN 2022-08-08, re-designated 2022-11-08, DELISTED 2025-03-21",
    ),
    "wasabi_v2_btc": Mixer(
        mixer_id="wasabi_v2_btc",
        chain="bitcoin",
        name="Wasabi Wallet v2 CoinJoin",
        contract_addresses=(),  # No single contract; heuristic cluster
        sanctioned=False,  # Heuristic-classified, not a legal designation
        source="zkSNACKs coordinator (until 2024-06 shutdown)",
    ),
    "samourai_whirlpool": Mixer(
        mixer_id="samourai_whirlpool",
        chain="bitcoin",
        name="Samourai Whirlpool",
        contract_addresses=(),
        sanctioned=False,
        source="samouraiwallet (co-founders indicted 2024-04)",
    ),
}


# ---------------------------------------------------------------------------
# Public accessors
# ---------------------------------------------------------------------------


def get_dex_pool(pool_id: str) -> DexPool | None:
    """Return the pool, or None if unknown. Looks up Ethereum and Tron
    namespaces simultaneously since pool_ids are already chain-prefixed."""
    return _ETH_DEX_POOLS.get(pool_id) or _TRON_DEX_POOLS.get(pool_id)


def get_bridge(bridge_id: str) -> Bridge | None:
    return _BRIDGES.get(bridge_id)


def get_mixer(mixer_id: str) -> Mixer | None:
    return _MIXERS.get(mixer_id)


def list_dex_pools(chain: str | None = None) -> list[DexPool]:
    pools = list(_ETH_DEX_POOLS.values()) + list(_TRON_DEX_POOLS.values())
    if chain is None:
        return pools
    return [p for p in pools if p.chain == chain]


def list_bridges(
    source_chain: str | None = None,
    target_chain: str | None = None,
) -> list[Bridge]:
    out = list(_BRIDGES.values())
    if source_chain is not None:
        out = [b for b in out if b.source_chain == source_chain]
    if target_chain is not None:
        out = [b for b in out if b.target_chain == target_chain]
    return out


def list_mixers(chain: str | None = None, sanctioned_only: bool = False) -> list[Mixer]:
    out = list(_MIXERS.values())
    if chain is not None:
        out = [m for m in out if m.chain == chain]
    if sanctioned_only:
        out = [m for m in out if m.sanctioned]
    return out


# ---------------------------------------------------------------------------
# Snapshot enrichment
# ---------------------------------------------------------------------------


def populate_snapshot(snap) -> None:
    """Populate ``snap.dex_pools`` and ``snap.bridges`` with per-chain
    registry entries in the dict-of-dicts form ActionValidator expects.

    Validator reads e.g. ``snap.dex_pools["uniswap_v3_eth_usdc"]["reserve_in"]``,
    so we adapt DexPool dataclass into dicts at fill time. The snapshot
    build can override individual entries' `reserve_in`/`reserve_out`/`tvl_wei`
    by re-running its warehouse enricher; the catalogue just seeds the
    structure.
    """
    chain = getattr(snap, "CHAIN", "")
    pools: dict[str, dict] = {}
    for p in list_dex_pools(chain=chain):
        pools[p.pool_id] = {
            "reserve_in": p.reserve_in,
            "reserve_out": p.reserve_out,
            "protocol": p.protocol,
            "token_in": p.token_in,
            "token_out": p.token_out,
            "contract_address": p.contract_address,
        }
    snap.dex_pools = pools

    bridges: dict[str, dict] = {}
    for b in _BRIDGES.values():
        # A bridge is visible on both its source and target chains — the
        # validator typically runs on the source-chain snapshot, so include
        # a bridge if the snapshot chain matches either end.
        if chain and b.source_chain != chain and b.target_chain != chain:
            continue
        bridges[b.bridge_id] = {
            "tvl_wei": b.tvl_wei,
            "median_wait_seconds": b.median_wait_seconds,
            "source_chain": b.source_chain,
            "target_chain": b.target_chain,
            "custodian_address": b.custodian_address,
        }
    snap.bridges = bridges

    logger.info(
        "catalogue_populated",
        chain=chain,
        n_pools=len(pools),
        n_bridges=len(bridges),
    )
