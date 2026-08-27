"""Label loader for CEX / OFAC / illicit / AI-agent classifications.

Reads a user-supplied JSON label file (path via the `labels_path` argument
or the OPENABM_LABELS_PATH environment variable) mapping address →
attributes:

    {"0xabc…": {"chain": "ethereum", "exchange": true, "source": "ofac",
                "illicit": false, "ai_agent": false, "name": "…"}, …}

No label file ships with this repository — labels are the *result* of
attribution work, not part of the framework. `load_labels_with_ofac`
augments any (possibly empty) file with a live parse of the public OFAC
SDN list, so the sanctions gate works out of the box.

Public surface:
    load_labels(chain) -> LabelIndex
    LabelIndex.is_cex(address) -> bool
    LabelIndex.is_sanctioned(address) -> bool
    LabelIndex.is_illicit(address) -> bool
    LabelIndex.is_ai_agent(address) -> bool
    LabelIndex.cex_addresses / sanctioned_addresses — flat sets

Used by:
- EthereumSnapshot, TronSnapshot enrichment in Phase 1
- constraints.py — refuses CEX onramp for sanctioned
- simulator.py (Phase 2) — agents aware of own label classification
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import structlog

from openabm.ofac_sdn import (
    SdnExtractionShortfall,
    extract_crypto_addresses,
    fetch_sdn_comments_csv,
    fetch_sdn_csv,
)

logger = structlog.get_logger(__name__)

ENV_LABELS_PATH = "OPENABM_LABELS_PATH"


def _default_labels_path() -> Path | None:
    env = os.environ.get(ENV_LABELS_PATH)
    return Path(env) if env else None


@dataclass(frozen=True)
class LabelIndex:
    """Read-only index of on-chain labels for a single chain.

    Field sets are stable and should be treated as immutable after
    construction. Address lookups are O(1) via set membership.
    """

    chain: str
    cex_addresses: frozenset[str] = field(default_factory=frozenset)
    sanctioned_addresses: frozenset[str] = field(default_factory=frozenset)
    illicit_addresses: frozenset[str] = field(default_factory=frozenset)
    ai_agent_addresses: frozenset[str] = field(default_factory=frozenset)
    # Optional per-address display name (e.g. "Binance 14", "OFAC SDN").
    names: dict[str, str] = field(default_factory=dict)

    def is_cex(self, address: str) -> bool:
        return address.lower() in self.cex_addresses

    def is_sanctioned(self, address: str) -> bool:
        return address.lower() in self.sanctioned_addresses

    def is_illicit(self, address: str) -> bool:
        return address.lower() in self.illicit_addresses

    def is_ai_agent(self, address: str) -> bool:
        return address.lower() in self.ai_agent_addresses

    def name(self, address: str) -> str | None:
        return self.names.get(address.lower())

    @property
    def n_labels(self) -> int:
        """Total labelled addresses (union across all categories)."""
        return len(
            self.cex_addresses
            | self.sanctioned_addresses
            | self.illicit_addresses
            | self.ai_agent_addresses
        )


def load_labels(chain: str, labels_path: Path | None = None) -> LabelIndex:
    """Load labels for a single chain, indexed for O(1) lookup.

    Args:
        chain: "ethereum" | "tron" | "bitcoin" | ... — filters the file
            by the chain field.
        labels_path: path to the JSON label file; falls back to
            OPENABM_LABELS_PATH. Missing/unset → empty index with a warning.

    Returns:
        Cached `LabelIndex`. Repeated calls for the same chain are cheap.

    The path is resolved BEFORE the cache is consulted, and the cache key
    includes it. Caching on `(chain, None)` while reading the environment
    inside the body would pin whatever the first call saw — a process that
    loaded labels before the env var was set would keep an empty sanctions
    index for its whole life, with no second warning.
    """
    return _load_labels_cached(chain, labels_path or _default_labels_path())


def _clear_label_cache() -> None:
    """Drop the resolved-path cache (tests, or after rewriting a label file)."""
    _load_labels_cached.cache_clear()


# Public alias so callers keep the familiar lru_cache-style entry point.
load_labels.cache_clear = _clear_label_cache  # type: ignore[attr-defined]


@lru_cache(maxsize=8)
def _load_labels_cached(chain: str, path: Path | None) -> LabelIndex:
    """Cached by the RESOLVED path — see load_labels()."""
    if path is None:
        logger.warning("labels_file_missing", path=None, env_var=ENV_LABELS_PATH)
        return LabelIndex(chain=chain)
    if not path.exists():
        logger.warning("labels_file_missing", path=str(path), env_var=ENV_LABELS_PATH)
        return LabelIndex(chain=chain)

    with open(path) as f:
        raw = json.load(f)

    cex: set[str] = set()
    sanctioned: set[str] = set()
    illicit: set[str] = set()
    ai_agent: set[str] = set()
    names: dict[str, str] = {}

    for addr, v in raw.items():
        if v.get("chain") != chain:
            continue
        a = addr.lower()
        if v.get("exchange"):
            cex.add(a)
        if v.get("source") == "ofac" or "OFAC" in (v.get("name") or ""):
            sanctioned.add(a)
        if v.get("illicit"):
            illicit.add(a)
        if v.get("ai_agent"):
            ai_agent.add(a)
        if v.get("name"):
            names[a] = v["name"]

    idx = LabelIndex(
        chain=chain,
        cex_addresses=frozenset(cex),
        sanctioned_addresses=frozenset(sanctioned),
        illicit_addresses=frozenset(illicit),
        ai_agent_addresses=frozenset(ai_agent),
        names=names,
    )
    logger.info(
        "labels_loaded",
        chain=chain,
        cex=len(cex),
        sanctioned=len(sanctioned),
        illicit=len(illicit),
        ai_agent=len(ai_agent),
    )
    return idx


def load_labels_with_ofac(
    chain: str,
    labels_path: Path | None = None,
    sdn_cache_path: Path | None = None,
) -> LabelIndex:
    """Load labels and augment sanctioned set with live OFAC SDN extract.

    Motivation: the static labels cache has no Tron coverage and lags OFAC
    updates. Pulling the current SDN directly catches Tron + new adds.

    Ethereum: sanctioned = cache ∪ SDN.ethereum
    Tron:     sanctioned = cache ∪ SDN.tron (cache usually empty for Tron)
    Bitcoin:  sanctioned = cache ∪ SDN.bitcoin
    Other chains: fall back to cache-only.

    Safe to call offline — OFAC fetch failures degrade to cache-only
    labels rather than raising.
    """
    base = load_labels(chain, labels_path=labels_path)

    try:
        csv_path = fetch_sdn_csv(cache_path=sdn_cache_path)
        # SDN.CSV truncates long remarks mid-address; the comments export
        # carries the tails. Without the join, truncated designations are
        # lost and the extraction gate refuses to serve a partial set.
        comments_path = fetch_sdn_comments_csv(
            cache_path=(
                sdn_cache_path.with_name(sdn_cache_path.stem + "_comments.csv")
                if sdn_cache_path is not None
                else None
            )
        )
        sdn = extract_crypto_addresses(csv_path, comments_path)
    except SdnExtractionShortfall as exc:
        # Extraction REFUSED to serve a partial designation set. The fallback
        # is the same conservative cache-only result as for a network error,
        # but the cause must not be filed under "offline": this is data loss
        # in the sanctions source, logged as an error naming the tokens.
        logger.error("ofac_extraction_refused_partial_set", error=str(exc))
        return base
    except Exception as exc:  # noqa: BLE001 — degradation acceptable
        logger.warning("ofac_fetch_failed_falling_back_to_cache", error=str(exc))
        return base

    chain_to_sdn_field = {
        "ethereum": sdn.ethereum,
        "tron": sdn.tron,
        "bitcoin": sdn.bitcoin,
    }
    extra_sanctioned = chain_to_sdn_field.get(chain, frozenset())
    if not extra_sanctioned:
        return base

    augmented = LabelIndex(
        chain=chain,
        cex_addresses=base.cex_addresses,
        sanctioned_addresses=frozenset(base.sanctioned_addresses | extra_sanctioned),
        illicit_addresses=base.illicit_addresses,
        ai_agent_addresses=base.ai_agent_addresses,
        names=base.names,
    )
    logger.info(
        "labels_augmented_with_ofac",
        chain=chain,
        cache_sanctioned=len(base.sanctioned_addresses),
        ofac_added=len(extra_sanctioned - base.sanctioned_addresses),
        total_sanctioned=len(augmented.sanctioned_addresses),
    )
    return augmented


def enrich_snapshot(snap, labels: LabelIndex | None = None) -> None:
    """Populate `snap.cex_hot_wallets` / `snap.sanctioned_addresses` from
    the label index for `snap.CHAIN`.

    Mutates the snapshot in-place. The function accepts `None` labels for
    clean separation of tests; in that case it no-ops.
    """
    import numpy as np

    if labels is None:
        labels = load_labels(snap.CHAIN)

    active_lower = [a.lower() if isinstance(a, str) else a for a in snap.active_addresses.tolist()]
    cex = [a for a in active_lower if a in labels.cex_addresses]
    sanc = [a for a in active_lower if a in labels.sanctioned_addresses]

    snap.cex_hot_wallets = np.array(cex, dtype=object)
    snap.sanctioned_addresses = np.array(sanc, dtype=object)
    logger.info(
        "snapshot_enriched",
        chain=snap.CHAIN,
        n_cex=len(cex),
        n_sanctioned=len(sanc),
    )
