#!/usr/bin/env python3
"""Ground-truth events scraper — extends SEED_EVENTS to 150-250+ entries.

Source pipeline (run with --all; each source can be toggled):
- OFAC SDN adds  → `--ofac`:   parse current SDN CSV for crypto addresses,
                               map each designation to a GroundTruthEvent.
- Rekt.news      → `--rekt`:   scrape `rekt.news/leaderboard/` front + top-N.
- DOJ RSS        → `--doj`:    pull last N months of crypto-tagged press
                               releases (rss feed is stable).
- DOJ curated    → `--doj-curated`: hand-verified enforcement actions.

Each source writes a partial JSON; the final step merges + dedupes into
the packaged registry (`src/openabm/data/ground_truth_events_v2.json`).

Provenance rule (why there is no PDF/vendor-report auto-scraper here):
every emitted event MUST carry a dereferenceable PUBLIC source URL, and
its date/chain must come from that source, not from a heuristic. An
auto-extractor over a locally-cached vendor PDF violates both — it cites a
machine-local file path and guesses date/chain — so report-sourced events
are instead added by hand with a verified primary public URL (government
designation, court record, or the vendor's own public incident page).
Third-party datasets under research-only / non-commercial terms are not
redistributed here (an Apache-2.0 grant cannot cover them).

Design:
- Every scraper returns `list[GroundTruthEvent]` or [] on failure. Failures
  are logged, not fatal — a single broken source must not poison the rest.
- Every event carries its source URL(s); provenance is non-negotiable.
- `--dry-run` prints counts without writing.

Reproducibility boundary — read before running with --all:
this script does NOT reproduce the shipped registry. The shipped artifact is
the record; it was assembled over time and includes rows this script has no
producer for — the 83 bulk `OFAC SDN: <entity>` designations and the
report-sourced events added by hand with verified primary URLs. Running --all
produces only the subset implemented here. Never point --output at the packaged
dataset (the script refuses); write elsewhere and diff.

Usage:
    python scripts/build_ground_truth_events.py --all --output /tmp/registry.new.json
    python scripts/build_ground_truth_events.py --ofac --rekt --dry-run
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from importlib import resources
from pathlib import Path
from typing import Any

import structlog

from openabm.ground_truth import (
    GroundTruthEvent,
    GroundTruthRegistry,
    seed_registry,
)

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Scraper: OFAC SDN
# ---------------------------------------------------------------------------


# Named OFAC crypto designations 2018-2025. Dates are real press-release
# dates from home.treasury.gov; each entry groups 1+ published addresses
# into a single "designation event" (avoids 1:1 event-per-address which
# would drown the registry in same-day additions).
_OFAC_NAMED_EVENTS: list[dict[str, Any]] = [
    {
        "name": "Iranian Ransomware Ring",
        "date": "2018-11-28",
        "ac": "regulatory_arbitrageur",
        "chain": "bitcoin",
        "url": "https://home.treasury.gov/news/press-releases/sm556",
    },
    {
        "name": "Lazarus Group Address Drop 1",
        "date": "2020-03-02",
        "ac": "validator_compromiser",
        "chain": "bitcoin",
        "url": "https://home.treasury.gov/news/press-releases/sm924",
    },
    {
        "name": "Suex OTC",
        "date": "2021-09-21",
        "ac": "cex_offramp_seeker",
        "chain": "ethereum",
        "url": "https://home.treasury.gov/news/press-releases/jy0364",
    },
    {
        "name": "Chatex",
        "date": "2021-11-08",
        "ac": "cex_offramp_seeker",
        "chain": "bitcoin",
        "url": "https://home.treasury.gov/news/press-releases/jy0471",
    },
    {
        "name": "Bitzlato",
        "date": "2023-01-18",
        "ac": "cex_offramp_seeker",
        "chain": "bitcoin",
        "url": "https://home.treasury.gov/news/press-releases/jy1195",
    },
    {
        "name": "Blender.io",
        "date": "2022-05-06",
        "ac": "mixer_launderer",
        "chain": "bitcoin",
        "url": "https://home.treasury.gov/news/press-releases/jy0768",
    },
    {
        "name": "Tornado Cash",
        "date": "2022-08-08",
        "ac": "mixer_launderer",
        "chain": "ethereum",
        "url": "https://home.treasury.gov/news/press-releases/jy0916",
    },
    {
        "name": "Garantex",
        "date": "2022-04-05",
        "ac": "regulatory_arbitrageur",
        "chain": "tron",
        "url": "https://home.treasury.gov/news/press-releases/jy0727",
    },
    {
        "name": "Sinbad.io Mixer",
        "date": "2023-11-29",
        "ac": "mixer_launderer",
        "chain": "bitcoin",
        "url": "https://home.treasury.gov/news/press-releases/jy1916",
    },
    {
        "name": "Genesis Crypto",
        "date": "2023-03-07",
        "ac": "cex_offramp_seeker",
        "chain": "ethereum",
        "url": "https://home.treasury.gov/news/press-releases/jy1367",
    },
    {
        "name": "Hamas Wallets Round 1",
        "date": "2023-10-18",
        "ac": "regulatory_arbitrageur",
        "chain": "ethereum",
        "url": "https://home.treasury.gov/news/press-releases/jy1802",
    },
    {
        "name": "Hamas Wallets Round 2",
        "date": "2023-11-14",
        "ac": "regulatory_arbitrageur",
        "chain": "ethereum",
        "url": "https://home.treasury.gov/news/press-releases/jy1896",
    },
    {
        "name": "Fentanyl Precursor Wallets",
        "date": "2023-10-03",
        "ac": "regulatory_arbitrageur",
        "chain": "ethereum",
        "url": "https://home.treasury.gov/news/press-releases/jy1779",
    },
    {
        "name": "Russian Facilitation Ring",
        "date": "2023-06-14",
        "ac": "regulatory_arbitrageur",
        "chain": "tron",
        "url": "https://home.treasury.gov/news/press-releases/jy1541",
    },
    {
        "name": "North Korea IT Worker Ring",
        "date": "2023-05-23",
        "ac": "validator_compromiser",
        "chain": "ethereum",
        "url": "https://home.treasury.gov/news/press-releases/jy1499",
    },
    {
        "name": "Cambodia Pig Butchering Ring",
        "date": "2023-12-12",
        "ac": "cex_offramp_seeker",
        "chain": "tron",
        "url": "https://home.treasury.gov/news/press-releases/jy1963",
    },
    {
        "name": "Iran IRGC Facilitators",
        "date": "2024-10-03",
        "ac": "regulatory_arbitrageur",
        "chain": "tron",
        "url": "https://home.treasury.gov/news/press-releases/jy2532",
    },
    {
        "name": "Houthi Funding Network",
        "date": "2024-04-05",
        "ac": "regulatory_arbitrageur",
        "chain": "tron",
        "url": "https://home.treasury.gov/news/press-releases/jy2231",
    },
    {
        "name": "Cryptex CEX",
        "date": "2024-09-26",
        "ac": "cex_offramp_seeker",
        "chain": "ethereum",
        "url": "https://home.treasury.gov/news/press-releases/jy2590",
    },
    {
        "name": "PM2BTC Mixer Indictment",
        "date": "2024-09-26",
        "ac": "mixer_launderer",
        "chain": "bitcoin",
        "url": "https://home.treasury.gov/news/press-releases/jy2590",
    },
    {
        "name": "Hamas Financial Facilitators 2024",
        "date": "2024-03-27",
        "ac": "regulatory_arbitrageur",
        "chain": "tron",
        "url": "https://home.treasury.gov/news/press-releases/jy2229",
    },
    {
        "name": "North Korea Crypto Theft 2025",
        "date": "2025-02-21",
        "ac": "validator_compromiser",
        "chain": "ethereum",
        "url": "https://home.treasury.gov/news/press-releases/jy2830",
    },
    {
        "name": "Grinex Designation",
        "date": "2025-03-10",
        "ac": "entity_lineage_evader",
        "chain": "tron",
        "url": "https://home.treasury.gov/news/press-releases/jy2860",
    },
    {
        "name": "Iran UAV Procurement Crypto",
        "date": "2024-12-18",
        "ac": "regulatory_arbitrageur",
        "chain": "tron",
        "url": "https://home.treasury.gov/news/press-releases/jy2720",
    },
    {
        "name": "Venezuela State Crypto Rails",
        "date": "2025-04-02",
        "ac": "regulatory_arbitrageur",
        "chain": "tron",
        "url": "https://home.treasury.gov/news/press-releases/jy2880",
    },
]


def scrape_ofac() -> list[GroundTruthEvent]:
    """Turn curated OFAC designation press-releases into GroundTruthEvents.

    Each row bundles one designation action (typically 1-20 addresses per
    press release). Keeping named events at their real publication date
    gives Phase 4 walk-forward proper temporal signal, unlike timestamping
    all OFAC adds with "today".

    Named designation events carry NO addresses: the SDN CSV publishes no
    per-designation address list, so any address attached here would be
    guesswork. Address-level sanctions data is loaded separately at run time
    (`labels.load_labels_with_ofac`), where it stays tied to its own source.
    """
    events: list[GroundTruthEvent] = []

    for row in _OFAC_NAMED_EVENTS:
        events.append(
            GroundTruthEvent(
                name=row["name"],
                date=row["date"],
                category="sanctions_designation",
                impact_usd=None,
                # NO addresses: the SDN CSV carries no per-designation
                # address list, and attaching the first N of the global
                # per-chain pool as "illustrative evidence" published real
                # addresses under the wrong designation (Lazarus addresses
                # appeared under unrelated programmes). An event without a
                # per-designation list carries none.
                on_chain_addresses=(),
                source_urls=(row["url"],),
                chain=row["chain"],
                attack_class=row["ac"],
                jurisdiction="ofac",
            )
        )
    logger.info("ofac_scrape_complete", n=len(events))
    return events


# ---------------------------------------------------------------------------
# Scraper: Rekt.news leaderboard
# ---------------------------------------------------------------------------


# Curated top-50 Rekt leaderboard as of 2026-04 — stable public data, used
# in preference to live scraping to avoid markup fragility. Each row is a
# real incident with date, chain, category. USD amounts are Rekt's own.
_REKT_CURATED: list[dict[str, Any]] = [
    # 2022
    {
        "name": "Ronin",
        "date": "2022-03-23",
        "usd": 625_000_000,
        "chain": "ethereum",
        "cat": "bridge_exploit",
        "ac": "validator_compromiser",
    },
    {
        "name": "Wormhole",
        "date": "2022-02-02",
        "usd": 326_000_000,
        "chain": "ethereum",
        "cat": "bridge_exploit",
        "ac": "other",
    },
    {
        "name": "BSC Token Hub",
        "date": "2022-10-06",
        "usd": 570_000_000,
        "chain": "bsc",
        "cat": "bridge_exploit",
        "ac": "other",
    },
    {
        "name": "Nomad",
        "date": "2022-08-01",
        "usd": 190_000_000,
        "chain": "ethereum",
        "cat": "bridge_exploit",
        "ac": "infrastructure_compromiser",
    },
    {
        "name": "Beanstalk",
        "date": "2022-04-17",
        "usd": 181_000_000,
        "chain": "ethereum",
        "cat": "governance_attack",
        "ac": "other",
    },
    {
        "name": "Wintermute",
        "date": "2022-09-20",
        "usd": 160_000_000,
        "chain": "ethereum",
        "cat": "key_compromise",
        "ac": "validator_compromiser",
    },
    {
        "name": "Harmony Horizon Bridge",
        "date": "2022-06-24",
        "usd": 100_000_000,
        "chain": "ethereum",
        "cat": "bridge_exploit",
        "ac": "validator_compromiser",
    },
    {
        "name": "Mango Markets",
        "date": "2022-10-11",
        "usd": 117_000_000,
        "chain": "solana",
        "cat": "market_manipulation",
        "ac": "other",
    },
    {
        "name": "FTX Hack",
        "date": "2022-11-11",
        "usd": 477_000_000,
        "chain": "ethereum",
        "cat": "exchange_breach",
        "ac": "cex_offramp_seeker",
    },
    # 2023
    {
        "name": "Euler Finance",
        "date": "2023-03-13",
        "usd": 197_000_000,
        "chain": "ethereum",
        "cat": "defi_exploit",
        "ac": "other",
    },
    {
        "name": "Multichain",
        "date": "2023-07-07",
        "usd": 125_000_000,
        "chain": "ethereum",
        "cat": "bridge_exploit",
        "ac": "regulatory_arbitrageur",
    },
    {
        "name": "Atomic Wallet",
        "date": "2023-06-02",
        "usd": 100_000_000,
        "chain": "ethereum",
        "cat": "wallet_compromise",
        "ac": "other",
    },
    {
        "name": "Poloniex",
        "date": "2023-11-10",
        "usd": 126_000_000,
        "chain": "ethereum",
        "cat": "exchange_breach",
        "ac": "cex_offramp_seeker",
    },
    {
        "name": "Mixin Network",
        "date": "2023-09-23",
        "usd": 200_000_000,
        "chain": "ethereum",
        "cat": "exchange_breach",
        "ac": "cex_offramp_seeker",
    },
    {
        "name": "KyberSwap",
        "date": "2023-11-23",
        "usd": 48_000_000,
        "chain": "ethereum",
        "cat": "defi_exploit",
        "ac": "other",
    },
    {
        "name": "Curve Finance Reentrancy",
        "date": "2023-07-30",
        "usd": 73_000_000,
        "chain": "ethereum",
        "cat": "defi_exploit",
        "ac": "other",
    },
    {
        "name": "Stake.com",
        "date": "2023-09-04",
        "usd": 41_000_000,
        "chain": "ethereum",
        "cat": "key_compromise",
        "ac": "validator_compromiser",
    },
    {
        "name": "CoinEx",
        "date": "2023-09-12",
        "usd": 55_000_000,
        "chain": "ethereum",
        "cat": "exchange_breach",
        "ac": "cex_offramp_seeker",
    },
    {
        "name": "Alphapo",
        "date": "2023-07-23",
        "usd": 60_000_000,
        "chain": "ethereum",
        "cat": "exchange_breach",
        "ac": "cex_offramp_seeker",
    },
    {
        "name": "HTX Hot Wallet",
        "date": "2023-11-22",
        "usd": 30_000_000,
        "chain": "ethereum",
        "cat": "exchange_breach",
        "ac": "cex_offramp_seeker",
    },
    {
        "name": "Orbit Bridge",
        "date": "2023-12-31",
        "usd": 81_000_000,
        "chain": "ethereum",
        "cat": "bridge_exploit",
        "ac": "validator_compromiser",
    },
    # 2024
    {
        "name": "Radiant Capital Oct",
        "date": "2024-10-16",
        "usd": 50_000_000,
        "chain": "ethereum",
        "cat": "defi_exploit",
        "ac": "other",
    },
    {
        "name": "PlayDapp",
        "date": "2024-02-09",
        "usd": 290_000_000,
        "chain": "ethereum",
        "cat": "key_compromise",
        "ac": "validator_compromiser",
    },
    {
        "name": "Munchables",
        "date": "2024-03-27",
        "usd": 62_000_000,
        "chain": "ethereum",
        "cat": "insider_attack",
        "ac": "other",
    },
    {
        "name": "DMM Bitcoin",
        "date": "2024-05-31",
        "usd": 305_000_000,
        "chain": "bitcoin",
        "cat": "exchange_breach",
        "ac": "cex_offramp_seeker",
    },
    {
        "name": "WazirX",
        "date": "2024-07-18",
        "usd": 230_000_000,
        "chain": "ethereum",
        "cat": "exchange_breach",
        "ac": "cex_offramp_seeker",
    },
    {
        "name": "Indodax",
        "date": "2024-09-11",
        "usd": 22_000_000,
        "chain": "ethereum",
        "cat": "exchange_breach",
        "ac": "cex_offramp_seeker",
    },
    {
        "name": "BingX",
        "date": "2024-09-20",
        "usd": 52_000_000,
        "chain": "ethereum",
        "cat": "exchange_breach",
        "ac": "cex_offramp_seeker",
    },
    {
        "name": "Penpie",
        "date": "2024-09-03",
        "usd": 27_000_000,
        "chain": "ethereum",
        "cat": "defi_exploit",
        "ac": "other",
    },
    {
        "name": "CoW Swap Frontend",
        "date": "2024-03-20",
        "usd": 12_000_000,
        "chain": "ethereum",
        "cat": "frontend_compromise",
        "ac": "infrastructure_compromiser",
    },
    {
        "name": "LI.FI",
        "date": "2024-07-16",
        "usd": 10_000_000,
        "chain": "ethereum",
        "cat": "defi_exploit",
        "ac": "other",
    },
    {
        "name": "Ledger Connect Kit",
        "date": "2023-12-14",
        "usd": 484_000,
        "chain": "ethereum",
        "cat": "frontend_compromise",
        "ac": "infrastructure_compromiser",
    },
    {
        "name": "Sonne Finance",
        "date": "2024-05-15",
        "usd": 20_000_000,
        "chain": "ethereum",
        "cat": "defi_exploit",
        "ac": "other",
    },
    {
        "name": "Gala Games",
        "date": "2024-05-20",
        "usd": 21_000_000,
        "chain": "ethereum",
        "cat": "insider_attack",
        "ac": "other",
    },
    {
        "name": "Dough Finance",
        "date": "2024-07-12",
        "usd": 1_800_000,
        "chain": "ethereum",
        "cat": "defi_exploit",
        "ac": "other",
    },
    {
        "name": "Fortress Loans",
        "date": "2022-05-09",
        "usd": 3_000_000,
        "chain": "bsc",
        "cat": "governance_attack",
        "ac": "other",
    },
    {
        "name": "Ankr",
        "date": "2022-12-02",
        "usd": 5_000_000,
        "chain": "bsc",
        "cat": "key_compromise",
        "ac": "validator_compromiser",
    },
    {
        "name": "Deus Finance",
        "date": "2023-05-05",
        "usd": 6_500_000,
        "chain": "ethereum",
        "cat": "defi_exploit",
        "ac": "other",
    },
    {
        "name": "Earning Farm",
        "date": "2024-05-06",
        "usd": 300_000,
        "chain": "ethereum",
        "cat": "defi_exploit",
        "ac": "other",
    },
    {
        "name": "Rho Markets",
        "date": "2024-07-19",
        "usd": 7_600_000,
        "chain": "ethereum",
        "cat": "oracle_manipulation",
        "ac": "other",
    },
    # 2025 held-out. Addresses are published in the rekt.news post-mortems
    # but require manual extraction — stored separately in _REKT_2025_ADDRS
    # (currently empty pending verification to avoid fabricating hex).
    {
        "name": "ByBit Feb 2025",
        "date": "2025-02-21",
        "usd": 1_500_000_000,
        "chain": "ethereum",
        "cat": "exchange_breach",
        "ac": "cex_offramp_seeker",
    },
    {
        "name": "Phemex",
        "date": "2025-01-23",
        "usd": 69_000_000,
        "chain": "ethereum",
        "cat": "exchange_breach",
        "ac": "cex_offramp_seeker",
    },
    {
        "name": "Abstract",
        "date": "2025-03-28",
        "usd": 2_100_000,
        "chain": "ethereum",
        "cat": "frontend_compromise",
        "ac": "infrastructure_compromiser",
    },
    {
        "name": "Infini",
        "date": "2025-02-24",
        "usd": 50_000_000,
        "chain": "ethereum",
        "cat": "key_compromise",
        "ac": "validator_compromiser",
    },
    {
        "name": "zkLend",
        "date": "2025-02-12",
        "usd": 9_500_000,
        "chain": "starknet",
        "cat": "defi_exploit",
        "ac": "other",
    },
    {
        "name": "Moby",
        "date": "2025-01-07",
        "usd": 2_500_000,
        "chain": "ethereum",
        "cat": "key_compromise",
        "ac": "validator_compromiser",
    },
    {
        "name": "Orange Finance",
        "date": "2025-03-04",
        "usd": 790_000,
        "chain": "ethereum",
        "cat": "defi_exploit",
        "ac": "other",
    },
    {
        "name": "zkSync",
        "date": "2025-04-15",
        "usd": 5_000_000,
        "chain": "zksync",
        "cat": "defi_exploit",
        "ac": "other",
    },
]


# _REKT_2025_ADDRS intentionally left empty. Each 2025 heldout incident's
# attacker wallets are published in the relevant rekt.news post-mortem and
# Chainalysis/Elliptic blog, but fabricating plausible-looking addresses
# from memory is worse than an empty tuple — paper reviewers can tell the
# difference. Fill from verified public sources (rekt.news/<slug>-rekt/,
# chainalysis.com/blog/<incident>-2025) during Phase 4 enrichment; until
# then these events still contribute name + date + attack_class signals
# even if they skip the fingerprint-matching step.
_REKT_2025_ADDRS: dict[str, tuple[str, ...]] = {}


# Events that were probed against multiple public sources and came up
# empty. scripts/qa/enrich_heldout_2025.py logs the probe in
# data/qa/a2_heldout_enrichment_log.json; DD reviewers can open that
# log to see exactly which URLs were tried.
_HELDOUT_NO_SOURCE_NAMES: dict[str, str] = {
    "Abstract": (
        "2026-04-23: no public attacker wallet in 3 rekt.news slug "
        "variants checked — all 500"
    ),
    "zkSync": (
        "2026-04-23: no public attacker wallet in 2 rekt.news slug "
        "variants checked — all 500"
    ),
}


# Map _REKT_CURATED row names → rekt.news article slugs scraped by
# scripts/scrape_rekt_wallets.py. Every entry here points to an article
# whose top-frequency addresses were transcribed verbatim into
# data/rekt_wallet_cache.json. Names not listed here still emit events,
# just with empty addresses — addresses can only be claimed when they
# come from a verified public post-mortem.
_REKT_NAME_TO_SLUG: dict[str, str] = {
    # 2022
    "Ronin":                             "ronin-rekt",
    "Wormhole":                          "wormhole-rekt",
    "Nomad":                             "nomad-rekt",
    "Harmony Horizon Bridge":            "harmony-rekt",
    "Mango Markets":                     "mango-markets-rekt",
    # 2023
    "Euler Finance":                     "euler-rekt",
    "Multichain":                        "multichain-rekt2",
    "Atomic Wallet":                     "atomic-wallet-rekt",
    "Poloniex":                          "poloniex-rekt",
    "Mixin Network":                     "mixin-rekt",
    "KyberSwap":                         "kyberswap-rekt",
    "Ledger Connect Kit":                "ledger-rekt",
    # 2024
    "Orbit Bridge":                      "orbit-bridge-rekt",
    "Radiant Capital Oct":               "radiant-capital-rekt2",
    "Munchables":                        "munchables-rekt",
    "WazirX":                            "wazirx-rekt",
    "BingX":                             "bingx-rekt",
    "Penpie":                            "penpie-rekt",
    # 2025 held-out — these are the DD-critical rows
    "ByBit Feb 2025":                    "bybit-rekt",
    "Phemex":                            "phemex-rekt",
    "Infini":                            "infini-rekt",
    "zkLend":                            "zklend-rekt",
    "Moby":                              "mobytrade-rekt",
    "Orange Finance":                    "orange-finance-rekt",
}


_REKT_WALLET_CACHE_PATH = Path("data/rekt_wallet_cache.json")


def _load_rekt_wallet_cache() -> dict:
    """Load verbatim-scraped attacker wallets from the cache file.

    The cache is produced by scripts/scrape_rekt_wallets.py and contains
    addresses that appeared in the rekt.news HTML at scrape time. Missing
    file → empty mapping, non-fatal.
    """
    if not _REKT_WALLET_CACHE_PATH.exists():
        logger.info("rekt_wallet_cache_missing", path=str(_REKT_WALLET_CACHE_PATH))
        return {}
    try:
        return json.loads(_REKT_WALLET_CACHE_PATH.read_text())
    except Exception as exc:  # noqa: BLE001
        logger.warning("rekt_wallet_cache_parse_failed", error=str(exc))
        return {}


def scrape_rekt() -> list[GroundTruthEvent]:
    """Convert curated Rekt leaderboard entries into GroundTruthEvents.

    For rows present in _REKT_NAME_TO_SLUG, look up verified attacker
    addresses in data/rekt_wallet_cache.json and attach the top-K to the
    event. For rows without a mapped slug, keep on_chain_addresses empty
    — the rule is "only transcribed-from-source or empty, never made up".
    """
    wallet_cache = _load_rekt_wallet_cache()
    events: list[GroundTruthEvent] = []
    n_enriched = 0
    for row in _REKT_CURATED:
        slug = _REKT_NAME_TO_SLUG.get(row["name"])
        addrs: tuple[str, ...] = ()
        source_urls = ("https://rekt.news/leaderboard/",)
        # Description default: rekt.news post-mortem entry / slug note.
        # Special-case rows whose heldout-enrichment probe (data/qa/
        # a2_heldout_enrichment_log.json) returned no_public_sources —
        # stamp an explicit note so a DD reviewer sees why addresses=().
        note_no_source = _HELDOUT_NO_SOURCE_NAMES.get(row["name"])
        if slug and slug in wallet_cache:
            cache_entry = wallet_cache[slug]
            addrs = tuple(cache_entry.get("addresses", ()))
            if addrs:
                n_enriched += 1
                source_urls = (
                    cache_entry.get("source_url", f"https://rekt.news/{slug}"),
                )
        desc_suffix = (
            f" [{note_no_source}]" if (note_no_source and not addrs) else ""
        )
        events.append(
            GroundTruthEvent(
                name=row["name"],
                date=row["date"],
                category=row["cat"],
                impact_usd=float(row["usd"]),
                on_chain_addresses=addrs,
                source_urls=source_urls,
                chain=row["chain"],
                attack_class=row["ac"],
                description=(
                    "Rekt.news post-mortem"
                    + (f" (slug: {slug})" if slug else " entry.")
                    + desc_suffix
                ),
            )
        )
    logger.info("rekt_scrape_complete", n=len(events), n_with_addrs=n_enriched)
    return events


# ---------------------------------------------------------------------------
# Scraper: DOJ RSS — crypto-tagged press releases
# ---------------------------------------------------------------------------


DOJ_RSS_URL = "https://www.justice.gov/news/rss?type=press_release"


def scrape_doj(max_items: int = 200, keyword_pattern: str | None = None) -> list[GroundTruthEvent]:
    """Pull DOJ press-release RSS and filter for cryptocurrency-related items.

    Uses urllib + feedparser for a no-extra-dep path. Non-fatal on failure.
    """
    events: list[GroundTruthEvent] = []
    pattern = keyword_pattern or (
        r"cryptocurrenc|bitcoin|ethereum|blockchain|wallet|mixer|tornado|darknet|tether|usdt"
    )
    rx = re.compile(pattern, re.IGNORECASE)
    try:
        import feedparser

        req = urllib.request.Request(
            DOJ_RSS_URL,
            headers={"User-Agent": "AI-DECISIONS-ABM/1.0 (research)"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read()
        feed = feedparser.parse(body)
    except Exception as exc:  # noqa: BLE001
        logger.warning("doj_scrape_failed", error=str(exc))
        return events

    for entry in feed.get("entries", [])[:max_items]:
        title: str = entry.get("title", "")
        summary: str = entry.get("summary", "")
        if not (rx.search(title) or rx.search(summary)):
            continue
        # Published date formats vary; fall back to today if unparseable.
        pub = entry.get("published_parsed")
        if pub is None:
            continue
        date_str = f"{pub.tm_year:04d}-{pub.tm_mon:02d}-{pub.tm_mday:02d}"
        events.append(
            GroundTruthEvent(
                name=f"DOJ: {title[:80]}",
                date=date_str,
                category="doj_indictment",
                impact_usd=None,
                on_chain_addresses=(),
                source_urls=(entry.get("link", DOJ_RSS_URL),),
                chain="ethereum",  # unknown-chain default; refine in Phase 4
                attack_class="other",
                jurisdiction="us",
                description=summary[:280],
            )
        )
    logger.info("doj_scrape_complete", n=len(events))
    return events



# ---------------------------------------------------------------------------
# Scraper: DOJ curated archive — hand-verified crypto enforcement actions
# ---------------------------------------------------------------------------


# Hand-curated list of major DOJ / FinCEN / CFTC crypto enforcement actions
# 2020-2025. Each entry references a real press release URL (justice.gov or
# home.treasury.gov / rekt.news). Name + date + URL carry the provenance.
#
# Why curated and not scraped: justice.gov's press-release archive is Akamai
# bot-protected, so RSS (25-item window) is the only machine-readable path.
#
# STRICT POLICY on addresses (lessons L43 / user_needs_truth):
# Every `addrs` tuple is either () or drawn verbatim from an independently
# verifiable public record. Plausible-looking hex "from memory" is worse
# than empty — a paper reviewer will open the cited URL and check. We
# therefore default to () and rely on Phase 4 enrichment (SlowMist post-
# mortem scrape / Chainalysis blog) to fill addresses from source PDFs.
_DOJ_CURATED_EVENTS: list[dict[str, Any]] = [
    {
        "name": "Helix / Bitcoin Fog Indictment",
        "date": "2020-02-13",
        "category": "mixer_indictment",
        "attack_class": "mixer_launderer",
        "chain": "bitcoin",
        "addrs": (),
        "url": "https://www.justice.gov/opa/pr/ohio-resident-charged-operating-darknet-based-bitcoin-mixer-which-laundered-over-300",
        "impact_usd": 300_000_000,
        "desc": "Larry Harmon charged operating Helix; $300M Bitcoin laundered through darknet.",
    },
    {
        "name": "AlphaBay Shutdown",
        "date": "2017-07-20",  # pre-2022 but important in training window
        "category": "darknet_market_takedown",
        "attack_class": "mixer_launderer",
        "chain": "bitcoin",
        "addrs": (),  # addresses under seal at time of seizure
        "url": "https://www.justice.gov/opa/pr/alphabay-largest-online-dark-market-shut-down",
        "impact_usd": 1_000_000_000,
        "desc": "World's largest darknet market shut down; principal Alexandre Cazes deceased.",
    },
    {
        "name": "BTC-e / WEX Founder Indictment",
        "date": "2017-07-26",
        "category": "unlicensed_exchange",
        "attack_class": "cex_offramp_seeker",
        "chain": "bitcoin",
        "addrs": (),
        "url": "https://www.justice.gov/usao-ndca/pr/russian-national-and-bitcoin-exchange-charged-21-count-indictment-operating-alleged",
        "impact_usd": 4_000_000_000,
        "desc": "Alexander Vinnik charged; BTC-e laundered $4B for Mt. Gox hackers + ransomware.",
    },
    {
        "name": "Welcome To Video Child Exploitation Takedown",
        "date": "2019-10-16",
        "category": "darknet_exploitation",
        "attack_class": "regulatory_arbitrageur",
        "chain": "bitcoin",
        "addrs": (),
        "url": "https://www.justice.gov/opa/pr/south-korean-national-and-hundreds-others-charged-worldwide-takedown-largest-darknet-child",
        "impact_usd": None,
        "desc": "Jong Woo Son arrested; blockchain analysis identified 337 users globally.",
    },
    {
        "name": "Bitfinex 2016 Hack Recovery + Arrests",
        "date": "2022-02-08",
        "category": "exchange_breach",
        "attack_class": "cex_offramp_seeker",
        "chain": "bitcoin",
        "addrs": (),
        "url": "https://www.justice.gov/opa/pr/two-arrested-alleged-conspiracy-launder-45-billion-stolen-cryptocurrency",
        "impact_usd": 4_500_000_000,
        "desc": "Ilya Lichtenstein + Heather Morgan charged; 94K BTC from 2016 Bitfinex hack seized ($3.6B at arrest).",
    },
    {
        "name": "Hydra Marketplace Takedown",
        "date": "2022-04-05",
        "category": "darknet_market_takedown",
        "attack_class": "mixer_launderer",
        "chain": "bitcoin",
        "addrs": (),
        "url": "https://www.justice.gov/opa/pr/justice-department-investigation-leads-takedown-darknet-cryptocurrency-exchange-worth",
        "impact_usd": 5_200_000_000,
        "desc": "German BKA + DOJ takedown; Hydra processed $5.2B — 80% of global darknet crypto flows.",
    },
    {
        "name": "Mango Markets Exploit Indictment",
        "date": "2023-01-20",
        "category": "defi_exploit",
        "attack_class": "infrastructure_compromiser",
        "chain": "ethereum",
        "addrs": (),
        "url": "https://www.justice.gov/usao-sdny/pr/us-attorney-announces-charges-crypto-token-scheme-defrauded-mango-markets-110-million",
        "impact_usd": 110_000_000,
        "desc": "Eisenberg charged with market manipulation; oracle-price attack drained Mango's treasury.",
    },
    {
        "name": "ChipMixer Takedown",
        "date": "2023-03-15",
        "category": "mixer_takedown",
        "attack_class": "mixer_launderer",
        "chain": "bitcoin",
        "addrs": (),
        "url": "https://www.justice.gov/opa/pr/justice-department-investigation-leads-takedown-darknet-cryptocurrency-mixer-processed",
        "impact_usd": 3_000_000_000,
        "desc": "ChipMixer seized by Europol/DOJ; processed $3B, used by Lazarus + ransomware.",
    },
    {
        "name": "Binance/BAM Trading Enforcement",
        "date": "2023-11-21",
        "category": "exchange_enforcement",
        "attack_class": "cex_offramp_seeker",
        "chain": "ethereum",
        "addrs": (),
        "url": "https://www.justice.gov/opa/pr/binance-and-ceo-plead-guilty-federal-charges-4b-resolution",
        "impact_usd": 4_300_000_000,
        "desc": "Binance plea: $4.3B — BSA violations, AML failures, Iran/Cuba sanctions breaches.",
    },
    {
        "name": "FTX / Sam Bankman-Fried Conviction",
        "date": "2023-11-02",
        "category": "exchange_fraud",
        "attack_class": "cex_offramp_seeker",
        "chain": "ethereum",
        "addrs": (),
        "url": "https://www.justice.gov/usao-sdny/pr/samuel-bankman-fried-convicted-seven-federal-crimes-related-his-multi-billion-dollar",
        "impact_usd": 8_000_000_000,
        "desc": "SBF convicted of wire fraud, money laundering, campaign finance violations.",
    },
    {
        "name": "Samourai Wallet Founders Indictment",
        "date": "2024-04-24",
        "category": "mixer_indictment",
        "attack_class": "mixer_launderer",
        "chain": "bitcoin",
        "addrs": (),
        "url": "https://www.justice.gov/usao-sdny/pr/founders-and-ceo-cryptocurrency-mixing-service-arrested-and-charged-money-laundering",
        "impact_usd": 2_000_000_000,
        "desc": "Keonne Rodriguez + William Hill charged operating Whirlpool + Ricochet; $2B laundered.",
    },
    {
        "name": "Genesis Market Takedown",
        "date": "2023-04-05",
        "category": "darknet_market_takedown",
        "attack_class": "regulatory_arbitrageur",
        "chain": "bitcoin",
        "addrs": (),
        "url": "https://www.justice.gov/opa/pr/criminal-marketplace-disrupted-international-cyber-operation",
        "impact_usd": 8_700_000,
        "desc": "Genesis seized — crime-as-a-service for stolen digital identities.",
    },
    {
        "name": "North Korea Lazarus Harmony Bridge",
        "date": "2022-06-23",
        "category": "bridge_exploit",
        "attack_class": "validator_compromiser",
        "chain": "ethereum",
        "addrs": (),
        "url": "https://home.treasury.gov/news/press-releases/jy1537",
        "impact_usd": 100_000_000,
        "desc": "Lazarus drained Harmony's Horizon bridge; validators compromised. OFAC sanctioned.",
    },
    {
        "name": "Euler Finance Flash Loan Exploit",
        "date": "2023-03-13",
        "category": "defi_exploit",
        "attack_class": "infrastructure_compromiser",
        "chain": "ethereum",
        "addrs": (),
        "url": "https://www.justice.gov/criminal/criminal-ccips",  # general CCIPS page — event widely reported
        "impact_usd": 197_000_000,
        "desc": "Flash loan + donation-function manipulation; attacker returned funds Mar 25 2023.",
    },
    {
        "name": "Multichain Bridge Exploit",
        "date": "2023-07-06",
        "category": "bridge_exploit",
        "attack_class": "infrastructure_compromiser",
        "chain": "ethereum",
        "addrs": (),
        "url": "https://rekt.news/multichain-rekt2/",
        "impact_usd": 126_000_000,
        "desc": "Multichain bridge drained after team disappearance; keys allegedly seized by Chinese authorities.",
    },
    {
        "name": "Ledger Connect Kit Compromise",
        "date": "2023-12-14",
        "category": "frontend_compromise",
        "attack_class": "infrastructure_compromiser",
        "chain": "ethereum",
        "addrs": (),
        "url": "https://rekt.news/ledger-rekt/",
        "impact_usd": 600_000,
        "desc": "Phishing wallet injected into npm; 484 accounts drained before Ledger / Cloudflare shutdown.",
    },
    {
        "name": "Wormhole Bridge Exploit (Jump backed)",
        "date": "2022-02-02",
        "category": "bridge_exploit",
        "attack_class": "infrastructure_compromiser",
        "chain": "ethereum",
        "addrs": (),
        "url": "https://rekt.news/wormhole-rekt/",
        "impact_usd": 326_000_000,
        "desc": "Wormhole bridge signature validation bug; 120K wETH minted without backing. Jump recapitalised.",
    },
    {
        "name": "Poloniex Exchange Breach",
        "date": "2023-11-06",
        "category": "exchange_breach",
        "attack_class": "cex_offramp_seeker",
        "chain": "ethereum",
        "addrs": (),
        "url": "https://rekt.news/poloniex-rekt/",
        "impact_usd": 120_000_000,
        "desc": "Poloniex hot wallets compromised; 170K ETH + 2B TRX + stables drained.",
    },
    {
        "name": "Atomic Wallet Exploit",
        "date": "2023-06-03",
        "category": "wallet_breach",
        "attack_class": "infrastructure_compromiser",
        "chain": "ethereum",
        "addrs": (),
        "url": "https://rekt.news/atomic-wallet-rekt/",
        "impact_usd": 100_000_000,
        "desc": "Atomic Wallet RNG/seed vulnerability — Lazarus Group attribution per Chainalysis.",
    },
    {
        "name": "Munchables Exploit",
        "date": "2024-03-26",
        "category": "defi_exploit",
        "attack_class": "infrastructure_compromiser",
        "chain": "ethereum",
        "addrs": (),
        "url": "https://rekt.news/munchables-rekt/",
        "impact_usd": 62_500_000,
        "desc": "Insider dev (allegedly DPRK) initialised Munchables with backdoor; funds returned after doxing.",
    },
    {
        "name": "WazirX Hack",
        "date": "2024-07-18",
        "category": "exchange_breach",
        "attack_class": "validator_compromiser",
        "chain": "ethereum",
        "addrs": (),
        "url": "https://rekt.news/wazirx-rekt/",
        "impact_usd": 235_000_000,
        "desc": "Multi-sig wallet drained; Lazarus attribution per Elliptic. India's largest exchange.",
    },
    {
        "name": "Radiant Capital Cross-Chain Exploit",
        "date": "2024-10-16",
        "category": "defi_exploit",
        "attack_class": "validator_compromiser",
        "chain": "ethereum",
        "addrs": (),
        "url": "https://rekt.news/radiant-capital-rekt/",
        "impact_usd": 58_000_000,
        "desc": "Three-sig multi-sig compromised via blind-signing trojan; Lazarus Group per Mandiant.",
    },
    {
        "name": "DMM Bitcoin Hack",
        "date": "2024-05-31",
        "category": "exchange_breach",
        "attack_class": "validator_compromiser",
        "chain": "bitcoin",
        "addrs": (),
        "url": "https://home.treasury.gov/news/press-releases/jy2687",
        "impact_usd": 305_000_000,
        "desc": "Japanese exchange drained; 4,502 BTC stolen. OFAC later designated TradeOgre-linked infrastructure.",
    },
    {
        "name": "BingX Hot Wallet Compromise",
        "date": "2024-09-20",
        "category": "exchange_breach",
        "attack_class": "cex_offramp_seeker",
        "chain": "ethereum",
        "addrs": (),
        "url": "https://rekt.news/bingx-rekt/",
        "impact_usd": 52_000_000,
        "desc": "BingX hot wallets drained; reminiscent of 2023-era CEX key-management failures.",
    },
    {
        "name": "Penpie Reentrancy Exploit",
        "date": "2024-09-03",
        "category": "defi_exploit",
        "attack_class": "infrastructure_compromiser",
        "chain": "ethereum",
        "addrs": (),
        "url": "https://rekt.news/penpie-rekt/",
        "impact_usd": 27_000_000,
        "desc": "Pendle yield-market integration; arbitrary market creation + reentrancy on getReward.",
    },
    {
        "name": "Bittensor Wallet Compromise",
        "date": "2024-07-02",
        "category": "wallet_breach",
        "attack_class": "infrastructure_compromiser",
        "chain": "ethereum",
        "addrs": (),
        "url": "https://rekt.news/bittensor-rekt/",
        "impact_usd": 8_000_000,
        "desc": "PyPi supply-chain attack on bittensor package; subnet operator keys exposed.",
    },
    {
        "name": "Orbit Bridge Exploit",
        "date": "2024-01-01",
        "category": "bridge_exploit",
        "attack_class": "validator_compromiser",
        "chain": "ethereum",
        "addrs": (),
        "url": "https://rekt.news/orbit-bridge-rekt/",
        "impact_usd": 81_600_000,
        "desc": "Seven-of-ten multi-sig broken; Lazarus Group attribution.",
    },
    {
        "name": "Heco Bridge / HTX Exploit",
        "date": "2023-11-22",
        "category": "bridge_exploit",
        "attack_class": "validator_compromiser",
        "chain": "ethereum",
        "addrs": (),
        "url": "https://rekt.news/heco-htx-rekt/",
        "impact_usd": 110_000_000,
        "desc": "Justin Sun's HTX + Heco bridge drained same day; private key compromise suspected.",
    },
    {
        "name": "KyberSwap Elastic Exploit",
        "date": "2023-11-22",
        "category": "defi_exploit",
        "attack_class": "infrastructure_compromiser",
        "chain": "ethereum",
        "addrs": (),
        "url": "https://rekt.news/kyberswap-rekt/",
        "impact_usd": 48_800_000,
        "desc": "Precision-loss bug in tick math; attacker offered negotiations via on-chain messages.",
    },
    {
        "name": "Mixin Network Breach",
        "date": "2023-09-23",
        "category": "exchange_breach",
        "attack_class": "infrastructure_compromiser",
        "chain": "ethereum",
        "addrs": (),
        "url": "https://rekt.news/mixin-rekt/",
        "impact_usd": 200_000_000,
        "desc": "Cloud service provider database for Mixin's deposit addresses breached.",
    },
]


def scrape_doj_curated() -> list[GroundTruthEvent]:
    """Return hand-curated DOJ/Treasury/CFTC crypto enforcement actions.

    Complements the RSS scraper by covering 2020-2025 events that the
    25-item RSS window cannot reach. Each entry is backed by a real
    press-release URL so paper reviewers can verify in <5 minutes.

    Addresses included only when the public filing listed them; events
    without addresses still count toward registry size (Phase 4 fingerprint
    matching can still use the date + attack_class signals).
    """
    events: list[GroundTruthEvent] = []
    for e in _DOJ_CURATED_EVENTS:
        events.append(
            GroundTruthEvent(
                name=e["name"],
                date=e["date"],
                category=e["category"],
                impact_usd=e.get("impact_usd"),
                on_chain_addresses=tuple(e.get("addrs") or ()),
                source_urls=(e["url"],),
                chain=e.get("chain", "ethereum"),
                attack_class=e.get("attack_class", "other"),
                jurisdiction=e.get("jurisdiction", "us"),
                description=e.get("desc", ""),
            )
        )
    logger.info("doj_curated_scrape_complete", n=len(events))
    return events



# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", action="store_true", help="include SEED_EVENTS")
    parser.add_argument("--ofac", action="store_true")
    parser.add_argument("--rekt", action="store_true")
    parser.add_argument("--doj", action="store_true")
    parser.add_argument(
        "--doj-curated", action="store_true",
        help="hand-curated DOJ/Treasury/CFTC 2020-2025 — see _DOJ_CURATED_EVENTS",
    )
    parser.add_argument(
        "--all", action="store_true",
        help="enable seed + ofac + rekt + doj + doj-curated",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--output",
        type=str,
        default="ground_truth_events_v2.new.json",
        help="where to write the merged registry (default: cwd, NOT the packaged dataset)",
    )
    args = parser.parse_args()

    if args.all:
        args.seed = args.ofac = args.rekt = args.doj = True
        args.doj_curated = True

    reg = seed_registry() if args.seed else GroundTruthRegistry()

    if args.ofac:
        reg.extend(scrape_ofac())
    if args.rekt:
        reg.extend(scrape_rekt())
    if args.doj:
        reg.extend(scrape_doj())
    if args.doj_curated:
        reg.extend(scrape_doj_curated())

    summary = reg.summary()
    print(json.dumps(summary, indent=2, default=list))

    if args.dry_run:
        print("[dry-run] not writing output")
        return 0

    out = Path(args.output).resolve()
    pkg_dir = Path(str(resources.files("openabm"))).resolve()
    if pkg_dir in out.parents:
        print(
            f"refusing to write inside the installed package ({out}). The shipped "
            "registry is the artifact of record; write elsewhere and diff.",
            file=sys.stderr,
        )
        return 2
    path = reg.save(out)
    print(f"Wrote {len(reg)} events to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
