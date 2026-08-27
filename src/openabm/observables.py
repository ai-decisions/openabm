"""Real-data observables for ABM calibration — Athena warehouse edges.

Naive-ABC needs a REAL fingerprint to compare simulated fingerprints
against. This module pulls the transfer edges touching a given address set
inside a time window from the configured warehouse and emits the same
`EventBundle` the simulator emits, so `fingerprint_from_bundle` is a pure
function of either.

Scope:
  - eth  : native transfer table
  - tron : native transfer table — TRC-20 via include_usdt
  - btc  : NOT implemented — BTC edges need the input→prev-output join per
    transaction, so the BTC bundle is refused explicitly rather than
    emitting a silently wrong outputs-only motif structure.

USD conversion: the caller SUPPLIES `native_to_usd` (and `usdt_to_usd`
defaults to 1e-6 per smallest unit). No built-in price oracle — a hidden
default rate would fabricate flow magnitudes; tests pass explicit rates.
"""

from __future__ import annotations

import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import structlog

from openabm.athena_source import AthenaSource
from openabm.fingerprint import EventBundle
from openabm.sql_guard import (
    safe_address,
    safe_addresses,
    safe_identifier,
    safe_timestamp,
)
from openabm.world_state import EthereumSnapshot, TronSnapshot

logger = structlog.get_logger(__name__)

# Staging prefix identifies a private deployment — supplied per call or via
# environment; no built-in default on purpose.
ENV_STAGE_URI = "OPENABM_OBSERVABLES_STAGE_URI"
EDGE_CAP = 200_000  # per-load edge bound; hub addresses can explode a window

# Maximum span, in calendar years, of one observables window.
MAX_WINDOW_YEARS = 3

_CHAIN_TABLES = {
    "ethereum": (EthereumSnapshot.TABLE, "CAST(value AS decimal(38,0))"),
    "tron": (
        TronSnapshot.TABLE,
        "coalesce(try_cast(value_str AS decimal(38,0)), 0)",
    ),
}


def load_real_bundle(
    chain: str,
    addresses: list[str],
    t_start: str,
    t_end: str,
    *,
    native_to_usd: float,
    source: AthenaSource | None = None,
    stage_uri: str | None = None,
    include_usdt: bool = False,
    usdt_to_usd: float = 1e-6,
    edge_cap: int = EDGE_CAP,
    labels: dict[str, str] | None = None,
) -> EventBundle:
    """Edges touching `addresses` in [t_start, t_end] as an EventBundle.

    Args:
        chain: "ethereum" | "tron" ("bitcoin" raises — see module docstring).
        addresses: canonical (warehouse-normalised) addresses; inlined as VALUES,
            so keep the set event-sized (≤ a few thousand).
        t_start / t_end: ISO dates or timestamps (inclusive window).
        native_to_usd: USD per smallest native unit (wei / sun) — REQUIRED.
        include_usdt: tron only — add TRC-20 USDT transfer edges.
        labels: optional {addr: lineage class} passed through to the bundle.
    """
    if chain == "bitcoin":
        raise NotImplementedError(
            "BTC observables need the input→prev-output join per tx; refused "
            "explicitly rather than emitting a wrong outputs-only structure."
        )
    if chain not in _CHAIN_TABLES:
        raise ValueError(f"unknown chain {chain!r}; known: {sorted(_CHAIN_TABLES)}")
    if not addresses:
        return EventBundle()
    stage_uri = stage_uri or os.environ.get(ENV_STAGE_URI)
    if not stage_uri:
        raise ValueError(
            f"observables staging URI is not set — pass stage_uri= or export {ENV_STAGE_URI}"
        )

    src = source or AthenaSource()
    table, value_expr = _CHAIN_TABLES[chain]
    queries = [(table, value_expr, "native", native_to_usd)]
    if include_usdt and chain == "tron":
        queries.append(
            (
                TronSnapshot.TRC20_TABLE,
                "coalesce(try_cast(value_str AS decimal(38,0)), 0)",
                "usdt",
                usdt_to_usd,
            )
        )

    edges: list[tuple[str, str, int, float, str]] = []
    for tbl, vexpr, asset, rate in queries:
        sql = _edges_sql(tbl, vexpr, addresses, t_start, t_end, edge_cap, asset)
        res = src.unload(sql, f"{stage_uri}/{chain}/{asset}")
        with tempfile.TemporaryDirectory(prefix="abm_obs_") as td:
            t = src.read_parquet_table(res["files"], Path(td))
        n = t.num_rows
        if n >= edge_cap:
            logger.warning("observables_edge_cap_hit", chain=chain, asset=asset, cap=edge_cap)
        for f, to, ts, v in zip(
            t.column("from_address").to_pylist(),
            t.column("to_address").to_pylist(),
            t.column("ts_unix").to_pylist(),
            t.column("amount_native").to_pylist(), strict=False,
        ):
            edges.append((f or "", to or "", int(ts), float(int(v)) * rate, asset))

    edges.sort(key=lambda e: e[2])
    total_usd = sum(e[3] for e in edges)
    duration_h = 0.0
    if len(edges) >= 2:
        duration_h = (edges[-1][2] - edges[0][2]) / 3600.0
    bundle = EventBundle(
        edges=edges,
        labels=dict(labels or {}),
        chains={a: chain for a in addresses},
        total_volume_usd=total_usd,
        duration_hours=duration_h,
        chain_count=1,
    )
    logger.info(
        "observables_bundle_ready",
        chain=chain,
        n_edges=len(edges),
        total_usd=round(total_usd, 2),
    )
    return bundle


def _edges_sql(
    table: str,
    value_expr: str,
    addresses: list[str],
    t_start: str,
    t_end: str,
    cap: int,
    asset: str,
) -> str:
    def _bound(s: str, end: bool) -> str:
        return s if " " in s or "T" in s else f"{s} {'23:59:59' if end else '00:00:00'}"

    # Addresses and time bounds can originate outside the caller's code
    # (registry rows, API parameters) — validate before interpolation.
    table = safe_identifier(table)
    addresses = safe_addresses(addresses)
    cap = int(cap)
    lo, hi = safe_timestamp(_bound(t_start, False)), safe_timestamp(_bound(t_end, True))
    # Bound the window: the year list is derived from caller bounds, so
    # "0001-01-01".."9999-12-31" (both valid timestamps) would emit a 78 KB
    # IN-list and scan every partition. Athena bills bytes scanned.
    y_lo, y_hi = int(lo[:4]), int(hi[:4])
    if not (2009 <= y_lo <= y_hi <= 2100):
        raise ValueError(f"refusing implausible year range: {y_lo}..{y_hi}")
    if y_hi - y_lo > MAX_WINDOW_YEARS:
        raise ValueError(
            f"window spans {y_hi - y_lo} years; cap is {MAX_WINDOW_YEARS} "
            "(raise MAX_WINDOW_YEARS deliberately if you mean it)"
        )
    years = ", ".join(f"'{y}'" for y in range(y_lo, y_hi + 1))
    rows = ",\n      ".join(f"('{a}')" for a in sorted(set(addresses)))
    extra = ""
    if asset == "usdt":
        # Class attribute on a published class — treat as untrusted input.
        extra = f"AND token_address = '{safe_address(TronSnapshot.USDT_CONTRACT)}'"
    return f"""
    WITH a AS (SELECT address FROM (VALUES
      {rows}
    ) AS t(address))
    SELECT e.from_address,
           e.to_address,
           to_unixtime(e.block_timestamp) AS ts_unix,
           CAST({value_expr} AS varchar) AS amount_native
    FROM {table} e
    WHERE e.year IN ({years})
      AND e.block_timestamp BETWEEN TIMESTAMP '{lo}' AND TIMESTAMP '{hi}'
      {extra}
      AND (e.from_address IN (SELECT address FROM a)
           OR e.to_address IN (SELECT address FROM a))
    ORDER BY e.block_timestamp
    LIMIT {cap}
    """


def window_around(event_date: str, days_before: int = 3, days_after: int = 14) -> tuple[str, str]:
    """Convenience: calibration window around a ground-truth event date."""
    from datetime import date, timedelta

    d = date.fromisoformat(event_date)
    return (d - timedelta(days=days_before)).isoformat(), (
        d + timedelta(days=days_after)
    ).isoformat()


_ = datetime, timezone  # reserved for future tz-aware bounds
