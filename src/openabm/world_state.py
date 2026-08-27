"""World-state snapshots — Athena/S3 warehouse-backed chain state.

Loads on-chain state at a reference date T from a user-managed warehouse
(Athena over transfer tables, S3 Parquet cache) and materialises it as
immutable numpy arrays.

Two-phase design — the query/consume role split is a feature:

  build(T)  operator side (athena rights, capped workgroup): one UNLOAD per
            concern writes the snapshot Parquet straight to the S3 cache
            prefix + a `_snapshot_meta.json` manifest (files, scanned
            bytes, query ids). Nothing is materialised on the operator
            machine.
  load(T)   consumer side (compute box / test env): reads the manifest +
            the EXPLICIT part list into numpy arrays. If the cache is
            absent and the caller holds athena rights, load() builds
            first — the classic single-machine flow.

Balance semantics (documented proxy):
  ETH   net native flow over the activity window (a transfer table holds
        no balances; true as-of-T reconstruction needs traces).
  Tron  net native flow (sun) + net TRC-20 USDT flow (6 decimals).
  BTC   sibling module bitcoin_snapshot.py (true UTXO balances).

Table names and the cache location identify a private deployment, so they
are configuration (constructor/class attributes + OPENABM_* environment
variables), never baked-in values.

Public contract pinned by tests/test_world_state.py.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import structlog

from openabm.athena_source import AthenaSource
from openabm.sql_guard import safe_address, safe_identifier

logger = structlog.get_logger(__name__)


# Cache location identifies a private deployment — supplied per call or via
# environment (resolved at call time); the bucket has no built-in default
# on purpose.
ENV_CACHE_BUCKET = "OPENABM_CACHE_BUCKET"
ENV_CACHE_PREFIX = "OPENABM_CACHE_PREFIX"
DEFAULT_CACHE_PREFIX = "openabm/snapshots"


def resolve_cache_location(bucket: str | None, prefix: str | None) -> tuple[str, str]:
    """Resolve the snapshot cache bucket/prefix from args or environment."""
    bucket = bucket or os.environ.get(ENV_CACHE_BUCKET, "")
    prefix = prefix or os.environ.get(ENV_CACHE_PREFIX, DEFAULT_CACHE_PREFIX)
    if not bucket:
        raise ValueError(
            "snapshot cache bucket is not set — pass cache_bucket= or "
            f"export {ENV_CACHE_BUCKET}"
        )
    return bucket, prefix

# Cost/size guard: addresses beyond the cap are dropped in activity-score
# order (ORDER BY n_tx DESC LIMIT cap inside the UNLOAD), so the tail that
# falls out is the least-active addresses.
ACTIVE_ADDRESS_CAP = 20_000_000

_META_NAME = "_snapshot_meta.json"


@dataclass(frozen=True)
class SnapshotMeta:
    """Immutable provenance record stored alongside every snapshot."""

    chain: str
    snapshot_date: str
    n_active_addresses: int
    n_dex_pools: int
    n_bridges: int
    n_cex_addresses: int
    n_sanctioned_addresses: int
    source_dataset: str
    cache_uri: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Base class — common skeleton for all Athena-backed chain snapshots.
# ---------------------------------------------------------------------------


class BaseSnapshot:
    """Abstract base for Athena-backed chain snapshots.

    Subclasses override CHAIN, SOURCE_TABLES, MAINNET_DATE and the
    `_unload_queries` / `_materialise` methods. The cache/manifest/Parquet
    machinery is shared — differences between chains collapse to
    chain-specific Athena SQL.
    """

    CHAIN: str = "base"
    SOURCE_TABLES: str = ""
    MAINNET_DATE: date = date(2009, 1, 3)  # Bitcoin genesis fallback
    NATIVE_UNIT: str = "wei"

    def __init__(self) -> None:
        self.snapshot_date: str | None = None
        self.active_addresses: np.ndarray = np.empty(0, dtype=object)
        self.active_balances_wei: np.ndarray = np.empty(0, dtype=object)
        self.dex_pools: dict[str, np.ndarray] = {}
        self.bridges: dict[str, np.ndarray] = {}
        self.cex_hot_wallets: np.ndarray = np.empty(0, dtype=object)
        self.sanctioned_addresses: np.ndarray = np.empty(0, dtype=object)
        self.meta: SnapshotMeta | None = None

    # --- shared plumbing -----------------------------------------------------

    @classmethod
    def _cache_dir_uri(cls, d: date, bucket: str | None, prefix: str | None) -> str:
        bucket, prefix = resolve_cache_location(bucket, prefix)
        return f"s3://{bucket}/{prefix}/{cls.CHAIN}/{d.isoformat()}"

    @classmethod
    def _validate_date(cls, snapshot_date: date | str) -> date:
        d = _coerce_date(snapshot_date)
        if d > date.today():
            raise ValueError(f"snapshot_date {d} is in the future")
        if d < cls.MAINNET_DATE:
            raise ValueError(f"snapshot_date {d} predates {cls.CHAIN} mainnet")
        return d

    @classmethod
    def build(
        cls,
        snapshot_date: date | str,
        *,
        source: AthenaSource | None = None,
        cache_bucket: str | None = None,
        cache_prefix: str | None = None,
        activity_window_days: int = 90,
        force: bool = False,
    ) -> dict:
        """Operator-side phase: UNLOAD the snapshot Parquet to the S3 cache.

        Returns the manifest dict (also written to `<cache>/_snapshot_meta.json`).
        Requires athena rights — under a consume-only role this fails loudly
        with the role-split explanation (AthenaSource._run).
        """
        d = cls._validate_date(snapshot_date)
        src = source or AthenaSource()
        cache_dir = cls._cache_dir_uri(d, cache_bucket, cache_prefix)
        meta_uri = f"{cache_dir}/{_META_NAME}"
        if not force and src.object_exists(meta_uri):
            logger.info(f"{cls.CHAIN}_snapshot_cache_hit", uri=meta_uri)
            return _read_json(src, meta_uri)

        logger.info(
            f"{cls.CHAIN}_snapshot_build_start",
            chain=cls.CHAIN,
            snapshot_date=d.isoformat(),
            activity_window_days=activity_window_days,
        )
        parts: dict[str, dict] = {}
        for name, sql in cls._unload_queries(d, activity_window_days).items():
            parts[name] = src.unload(sql, f"{cache_dir}/{name}")
        # Empty 'active' = the window holds no data (e.g. T past the
        # warehouse's coverage edge — a build past that edge once wrote a
        # silent empty manifest). A zero-address snapshot is not a snapshot;
        # fail loudly, write nothing.
        if not parts["active"]["files"]:
            raise RuntimeError(
                f"{cls.CHAIN} snapshot {d.isoformat()}: the activity window "
                f"returned NO rows — is T inside the warehouse's data "
                f"coverage? (query {parts['active']['query_id']})"
            )
        manifest = {
            "chain": cls.CHAIN,
            "snapshot_date": d.isoformat(),
            "activity_window_days": activity_window_days,
            "source_dataset": cls.SOURCE_TABLES,
            "cache_uri": cache_dir,
            "parts": {
                n: {
                    "files": p["files"],
                    "scanned_bytes": p["scanned_bytes"],
                    "query_id": p["query_id"],
                }
                for n, p in parts.items()
            },
        }
        _write_json(src, meta_uri, manifest)
        logger.info(
            f"{cls.CHAIN}_snapshot_built",
            chain=cls.CHAIN,
            scanned_gb=round(sum(p["scanned_bytes"] for p in parts.values()) / 1e9, 2),
        )
        return manifest

    @classmethod
    def load(
        cls,
        snapshot_date: date | str,
        *,
        source: AthenaSource | None = None,
        use_cache: bool = True,
        cache_bucket: str | None = None,
        cache_prefix: str | None = None,
        activity_window_days: int = 90,
    ) -> BaseSnapshot:
        """Build (if needed) and materialise a snapshot for ``snapshot_date``.

        Raises ValueError if `snapshot_date` is in the future or before the
        chain's mainnet launch.
        """
        d = cls._validate_date(snapshot_date)
        src = source or AthenaSource()
        cache_dir = cls._cache_dir_uri(d, cache_bucket, cache_prefix)
        meta_uri = f"{cache_dir}/{_META_NAME}"

        if use_cache and src.object_exists(meta_uri):
            manifest = _read_json(src, meta_uri)
            logger.info(f"{cls.CHAIN}_snapshot_cache_hit", chain=cls.CHAIN, uri=meta_uri)
        else:
            manifest = cls.build(
                d,
                source=src,
                cache_bucket=cache_bucket,
                cache_prefix=cache_prefix,
                activity_window_days=activity_window_days,
                force=not use_cache,
            )

        inst = cls()
        inst.snapshot_date = d.isoformat()
        inst._materialise(src, manifest)
        inst.meta = SnapshotMeta(
            chain=cls.CHAIN,
            snapshot_date=d.isoformat(),
            n_active_addresses=int(inst.active_addresses.size),
            n_dex_pools=int(sum(arr.size for arr in inst.dex_pools.values())),
            n_bridges=int(sum(arr.size for arr in inst.bridges.values())),
            n_cex_addresses=int(inst.cex_hot_wallets.size),
            n_sanctioned_addresses=int(inst.sanctioned_addresses.size),
            source_dataset=cls.SOURCE_TABLES,
            cache_uri=manifest.get("cache_uri"),
            extra={
                "balance_semantics": cls._balance_semantics(),
                "scanned_bytes": {
                    n: p["scanned_bytes"] for n, p in manifest.get("parts", {}).items()
                },
            },
        )
        logger.info(
            f"{cls.CHAIN}_snapshot_ready",
            chain=cls.CHAIN,
            n_active=inst.meta.n_active_addresses,
            n_sanctioned=inst.meta.n_sanctioned_addresses,
        )
        return inst

    # --- abstract -------------------------------------------------------------

    @classmethod
    def _unload_queries(cls, d: date, window_days: int) -> dict[str, str]:
        """name → SELECT sql (wrapped in UNLOAD by build())."""
        raise NotImplementedError

    def _materialise(self, src: AthenaSource, manifest: dict) -> None:
        raise NotImplementedError

    @classmethod
    def _balance_semantics(cls) -> str:
        return (
            f"net native flow over the activity window in {cls.NATIVE_UNIT} "
            "(proxy — the warehouse holds transfers, not balances; true "
            "as-of-T reconstruction needs traces)"
        )

    # --- shared materialisation helper ----------------------------------------

    @staticmethod
    def _read_part(src: AthenaSource, manifest: dict, name: str):
        files = manifest["parts"][name]["files"]
        with tempfile.TemporaryDirectory(prefix="abm_snap_") as td:
            return src.read_parquet_table(files, Path(td))


# ---------------------------------------------------------------------------
# Ethereum
# ---------------------------------------------------------------------------


class EthereumSnapshot(BaseSnapshot):
    """Immutable snapshot of Ethereum state at a given date.

    `TABLE` is resolved inside the database configured on the AthenaSource
    (QueryExecutionContext) — override the class attribute if your
    warehouse names the transfer table differently.
    """

    CHAIN = "ethereum"
    TABLE = "eth_transactions"
    SOURCE_TABLES = TABLE
    MAINNET_DATE = date(2015, 7, 30)
    NATIVE_UNIT = "wei"

    @classmethod
    def _unload_queries(cls, d: date, window_days: int) -> dict[str, str]:
        return {
            "active": _evm_active_flows_sql(
                table=cls.TABLE,
                value_expr="CAST(value AS decimal(38,0))",
                d=d,
                window_days=window_days,
            )
        }

    def _materialise(self, src: AthenaSource, manifest: dict) -> None:
        t = self._read_part(src, manifest, "active")
        self.active_addresses = t.column("address").to_numpy(zero_copy_only=False)
        self.active_balances_wei = np.array(
            [int(s) for s in t.column("balance_net").to_pylist()], dtype=object
        )


# ---------------------------------------------------------------------------
# Tron
# ---------------------------------------------------------------------------


class TronSnapshot(BaseSnapshot):
    """Immutable snapshot of Tron state at a given date.

    Tron is the #1 rail for USDT-denominated financial crime per
    Chainalysis Crypto Crime Report 2024-2025, so the snapshot carries
    TRC-20 USDT net flows in addition to native TRX.

    Additional Tron-specific attribute:
      - usdt_balances_wei: ndarray aligned with active_addresses; net
        TRC-20 USDT flow over the window (6 decimals, smallest unit).
        Addresses with zero USDT exposure keep 0.
    """

    CHAIN = "tron"
    TABLE = "tron_transactions_normalized"
    TRC20_TABLE = "tron_trc20_transfers"
    SOURCE_TABLES = f"{TABLE} + {TRC20_TABLE}"
    MAINNET_DATE = date(2018, 5, 31)
    NATIVE_UNIT = "sun"

    # TRC-20 USDT contract, normalised hex form (base58
    # TR7NHqjeKQxGTCi8q8ZY4pL8otSzgjLj6t).
    USDT_CONTRACT = "0xa614f803b6fd780986a42c78ec9c7f77e6ded13c"

    def __init__(self) -> None:
        super().__init__()
        self.usdt_balances_wei: np.ndarray = np.empty(0, dtype=object)

    @classmethod
    def _unload_queries(cls, d: date, window_days: int) -> dict[str, str]:
        return {
            "active": _evm_active_flows_sql(
                table=cls.TABLE,
                value_expr="coalesce(try_cast(value_str AS decimal(38,0)), 0)",
                d=d,
                window_days=window_days,
            ),
            "usdt": _evm_active_flows_sql(
                table=cls.TRC20_TABLE,
                value_expr="coalesce(try_cast(value_str AS decimal(38,0)), 0)",
                d=d,
                window_days=window_days,
                token_filter=cls.USDT_CONTRACT,
                balance_col="usdt_net",
                cap=None,  # all USDT-touching addresses; joined to active set below
            ),
        }

    def _materialise(self, src: AthenaSource, manifest: dict) -> None:
        t = self._read_part(src, manifest, "active")
        self.active_addresses = t.column("address").to_numpy(zero_copy_only=False)
        self.active_balances_wei = np.array(
            [int(s) for s in t.column("balance_net").to_pylist()], dtype=object
        )
        # An empty USDT part is legitimate (no USDT transfers in a narrow
        # window) — zeros for everyone, unlike the required 'active' part.
        if manifest["parts"]["usdt"]["files"]:
            u = self._read_part(src, manifest, "usdt")
            usdt_map = {
                a: int(s)
                for a, s in zip(u.column("address").to_pylist(), u.column("usdt_net").to_pylist(), strict=False)
            }
        else:
            usdt_map = {}
        self.usdt_balances_wei = np.array(
            [usdt_map.get(a, 0) for a in self.active_addresses.tolist()], dtype=object
        )


# ---------------------------------------------------------------------------
# Athena SQL builders (chain-agnostic EVM shape)
# ---------------------------------------------------------------------------


def _window_bounds(d: date, window_days: int) -> tuple[str, str, list[str]]:
    """(start_ts, end_ts, partition years) for [T - window, T] EOD."""
    start = d - timedelta(days=window_days)
    years = [str(y) for y in range(start.year, d.year + 1)]
    return f"{start.isoformat()} 00:00:00", f"{d.isoformat()} 23:59:59", years


def _evm_active_flows_sql(
    *,
    table: str,
    value_expr: str,
    d: date,
    window_days: int,
    token_filter: str | None = None,
    balance_col: str = "balance_net",
    cap: int | None = ACTIVE_ADDRESS_CAP,
) -> str:
    """Single-scan active-address + net-flow query over a from/to/value table.

    Partition-pruned by `year`; inbound counts positive, outbound negative.

    `token_filter` is a token CONTRACT ADDRESS, not a SQL fragment: a
    free-form `extra_where` used to be interpolated raw, which let a value
    close the quoted literal and append arbitrary SQL.
    """
    table = safe_identifier(table)
    balance_col = safe_identifier(balance_col)
    start_ts, end_ts, years = _window_bounds(d, window_days)
    years_in = ", ".join(f"'{y}'" for y in years)
    extra = f"AND token_address = '{safe_address(token_filter)}'" if token_filter else ""
    base_where = (
        f"WHERE year IN ({years_in}) "
        f"AND block_timestamp BETWEEN TIMESTAMP '{start_ts}' AND TIMESTAMP '{end_ts}' {extra}"
    )
    limit = f"LIMIT {int(cap)}" if cap else ""
    return f"""
    SELECT address,
           count(*) AS n_tx,
           CAST(sum(delta) AS varchar) AS {balance_col}
    FROM (
      SELECT to_address AS address, {value_expr} AS delta
      FROM {table} {base_where} AND to_address IS NOT NULL
      UNION ALL
      SELECT from_address AS address, -({value_expr}) AS delta
      FROM {table} {base_where} AND from_address IS NOT NULL
    )
    GROUP BY address
    ORDER BY n_tx DESC
    {limit}
    """


# ---------------------------------------------------------------------------
# Module-level helpers (chain-agnostic)
# ---------------------------------------------------------------------------


def _coerce_date(d: date | str) -> date:
    if isinstance(d, date):
        return d
    if isinstance(d, str):
        return date.fromisoformat(d)
    raise TypeError(f"snapshot_date must be date or ISO-8601 str, got {type(d).__name__}")


def _read_json(src: AthenaSource, uri: str) -> dict:
    with tempfile.TemporaryDirectory(prefix="abm_meta_") as td:
        local = src.download(uri, Path(td) / "meta.json")
        return json.loads(local.read_text())


def _write_json(src: AthenaSource, uri: str, payload: dict) -> None:
    with tempfile.TemporaryDirectory(prefix="abm_meta_") as td:
        local = Path(td) / "meta.json"
        local.write_text(json.dumps(payload, indent=1))
        src.upload(local, uri)


_ = logging
