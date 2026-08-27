"""Bitcoin world-state snapshot — Athena/S3 warehouse, UTXO source tables.

Separate module from world_state.py because Bitcoin is UTXO-based: the
snapshot is built from outputs/inputs tables (+ optional patch tables)
instead of a from/to transfer table. Same two-phase build/load contract as
BaseSnapshot — downstream code (simulator, constraints, fingerprint)
treats BitcoinSnapshot and EthereumSnapshot uniformly.

Balance semantics — TRUE UTXO as-of-T, not a flow proxy: the Athena join

    unspent(T) = outputs(≤T) LEFT JOIN inputs(≤T) ON (spent_tx_hash, idx)
                 WHERE no spend row

reconstructs per-address unspent satoshi in one distributed query.
"Active" = recipient OR spender inside [T - window, T] (the spender side
resolves input → previous output's addresses via the same join), capped at
ACTIVE_ADDRESS_CAP by activity.

Table names are module constants — override them to match your warehouse.

Public contract pinned by tests/test_bitcoin_snapshot.py.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import structlog

from openabm.athena_source import AthenaSource
from openabm.sql_guard import safe_identifier
from openabm.world_state import (
    ACTIVE_ADDRESS_CAP,
    BaseSnapshot,
)

logger = structlog.get_logger(__name__)

BITCOIN_MAINNET_DATE = date(2009, 1, 3)

# Resolved inside the database configured on the AthenaSource — override to
# match your warehouse's naming.
OUTPUTS_TABLE = "btc_outputs_normalized"
INPUTS_TABLE = "btc_inputs_normalized"
PATCH_OUTPUTS_TABLE = "btc_patch_outputs_normalized"
PATCH_INPUTS_TABLE = "btc_patch_inputs_normalized"


class BitcoinSnapshot(BaseSnapshot):
    """Immutable snapshot of Bitcoin state at a given date.

    Attributes (BaseSnapshot surface):
      - active_addresses: ndarray[object] of base58 / bech32 addresses
        active in [T - window, T].
      - active_balances_wei: ndarray[object] of satoshi balances (name kept
        for cross-chain compatibility; unit is satoshi). TRUE unspent
        balance as of EOD(T).
      - dex_pools, bridges: empty (BTC has no native DEX/bridge) — API parity.
      - cex_hot_wallets, sanctioned_addresses: filled by labels.enrich_snapshot.
    """

    CHAIN = "bitcoin"
    SOURCE_TABLES = f"{OUTPUTS_TABLE} + {INPUTS_TABLE} (+patch)"
    MAINNET_DATE = BITCOIN_MAINNET_DATE
    NATIVE_UNIT = "satoshi"

    @classmethod
    def _unload_queries(cls, d: date, window_days: int) -> dict[str, str]:
        return {"active": _btc_active_utxo_sql(d, window_days)}

    def _materialise(self, src: AthenaSource, manifest: dict) -> None:
        t = self._read_part(src, manifest, "active")
        self.active_addresses = t.column("address").to_numpy(zero_copy_only=False)
        self.active_balances_wei = np.array(
            [int(s) for s in t.column("balance_net").to_pylist()], dtype=object
        )

    @classmethod
    def _balance_semantics(cls) -> str:
        return (
            "TRUE unspent (UTXO) satoshi balance as of EOD(T) via the "
            "outputs≤T LEFT JOIN inputs≤T anti-join; multisig outputs credit "
            "the full value to each participant address (flow-of-funds "
            "convention)"
        )


def _btc_active_utxo_sql(d: date, window_days: int) -> str:
    """One UNLOAD: active set (recipients ∪ spenders in the window, by
    activity) LEFT JOIN true unspent balances as of T.

    The patch tables are partitioned by `date` (projection), not `year` —
    their union legs derive year via substr("date",1,4).

    block_timestamp in the btc tables is an ISO-8601 string with offset
    ('2017-07-30T00:52:46+00:00') — compared via from_iso8601_timestamp
    (Athena bills bytes scanned, not CPU). Window-scoped CTEs carry a
    `year` partition predicate; the unspent join necessarily reads
    mainnet→T (year <= T.year).
    """
    # Table names are documented as user-overridable, so they are
    # untrusted input to the query text — validate before interpolation.
    outs_table = safe_identifier(OUTPUTS_TABLE)
    ins_table = safe_identifier(INPUTS_TABLE)
    patch_outs_table = safe_identifier(PATCH_OUTPUTS_TABLE)
    patch_ins_table = safe_identifier(PATCH_INPUTS_TABLE)
    start = d - timedelta(days=window_days)
    lo = f"{start.isoformat()}T00:00:00+00:00"
    hi = f"{d.isoformat()}T23:59:59+00:00"
    win_years = ", ".join(f"'{y}'" for y in range(start.year, d.year + 1))
    hist_years = ", ".join(f"'{y}'" for y in range(BITCOIN_MAINNET_DATE.year, d.year + 1))
    return f"""
    WITH outs AS (
      SELECT transaction_hash, index, addresses, value, block_timestamp, year
      FROM {outs_table}
      UNION ALL
      SELECT transaction_hash, index, addresses, value, block_timestamp,
             substr("date", 1, 4) AS year
      FROM {patch_outs_table}
    ),
    ins AS (
      SELECT spent_transaction_hash, spent_output_index, block_timestamp, year
      FROM {ins_table}
      UNION ALL
      SELECT spent_transaction_hash, spent_output_index, block_timestamp,
             substr("date", 1, 4) AS year
      FROM {patch_ins_table}
    ),
    recip AS (
      SELECT t.addr, count(*) AS n
      FROM outs o
      CROSS JOIN UNNEST(o.addresses) AS t(addr)
      WHERE o.year IN ({win_years})
        AND from_iso8601_timestamp(o.block_timestamp)
            BETWEEN from_iso8601_timestamp('{lo}') AND from_iso8601_timestamp('{hi}')
      GROUP BY t.addr
    ),
    spend AS (
      SELECT t.addr, count(*) AS n
      FROM (
        SELECT spent_transaction_hash, spent_output_index
        FROM ins
        WHERE year IN ({win_years})
          AND from_iso8601_timestamp(block_timestamp)
              BETWEEN from_iso8601_timestamp('{lo}') AND from_iso8601_timestamp('{hi}')
      ) i
      JOIN outs o
        ON o.transaction_hash = i.spent_transaction_hash
       AND o.index = i.spent_output_index
      CROSS JOIN UNNEST(o.addresses) AS t(addr)
      GROUP BY t.addr
    ),
    active AS (
      SELECT addr, sum(n) AS n_tx
      FROM (SELECT * FROM recip UNION ALL SELECT * FROM spend)
      GROUP BY addr
      ORDER BY n_tx DESC
      LIMIT {int(ACTIVE_ADDRESS_CAP)}
    ),
    unspent_outs AS (
      SELECT o.addresses, o.value
      FROM (
        SELECT * FROM outs
        WHERE year IN ({hist_years})
          AND from_iso8601_timestamp(block_timestamp) <= from_iso8601_timestamp('{hi}')
      ) o
      LEFT JOIN (
        SELECT spent_transaction_hash, spent_output_index
        FROM ins
        WHERE from_iso8601_timestamp(block_timestamp) <= from_iso8601_timestamp('{hi}')
      ) i
        ON i.spent_transaction_hash = o.transaction_hash
       AND i.spent_output_index = o.index
      WHERE i.spent_transaction_hash IS NULL
    ),
    unspent AS (
      SELECT t.addr, sum(u.value) AS bal
      FROM unspent_outs u
      CROSS JOIN UNNEST(u.addresses) AS t(addr)
      GROUP BY t.addr
    )
    SELECT a.addr AS address,
           a.n_tx,
           CAST(coalesce(un.bal, 0) AS varchar) AS balance_net
    FROM active a
    LEFT JOIN unspent un ON un.addr = a.addr
    """
