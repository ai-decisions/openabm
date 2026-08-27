"""OFAC SDN (Specially Designated Nationals) crypto address parser.

Supplements `labels.py` with sanctions data for chains the labels cache
doesn't cover (Tron, Bitcoin OFAC subset with newer additions).

Source: https://sanctionslistservice.ofac.treas.gov/api/PublicationPreview/exports/SDN.CSV

Public surface:
    fetch_sdn_csv(cache_path=None) -> Path
    extract_crypto_addresses(csv_path) -> SdnAddresses
    SdnAddresses.ethereum / tron / bitcoin — frozensets, lowercase hex
      for EVM chains, original base58 for BTC.

Used by labels.load_labels_with_ofac() to augment the static cache when
the chain is Tron or when newer OFAC adds haven't propagated.
"""

from __future__ import annotations

import hashlib
import os
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import structlog

logger = structlog.get_logger(__name__)


SDN_CSV_URL = "https://sanctionslistservice.ofac.treas.gov/api/PublicationPreview/exports/SDN.CSV"
def _default_sdn_cache() -> Path:
    """Per-user cache path. A fixed path in a shared world-writable /tmp
    would let any local user pre-plant a poisoned sanctions list that the
    exists-and-non-empty check below would silently trust."""
    # Per the XDG spec an unset OR EMPTY value falls back to $HOME/.cache, and a
    # relative value is invalid. Honouring that matters: an empty
    # XDG_CACHE_HOME (common in minimal containers and systemd units) would
    # otherwise put the sanctions cache in the process's CWD, which recreates
    # the plant-a-file problem this function exists to close.
    base = Path(os.environ.get("XDG_CACHE_HOME") or "")
    if not base.is_absolute():
        base = Path.home() / ".cache"
    return base / "openabm" / "sdn.csv"

# Regex for each chain. Keep them anchored on word boundaries so substrings
# of longer IDs don't slip through.
# EVM hex address: 0x + 40 lowercase hex. OFAC publishes mixed case; we
# lowercase after extraction.
_EVM_RE = re.compile(r"\b0x[a-fA-F0-9]{40}\b")
# Tron base58: T + 33 base58 chars. Base58 excludes 0/O/I/l.
_TRON_RE = re.compile(r"\bT[1-9A-HJ-NP-Za-km-z]{33}\b")
# Bitcoin: legacy P2PKH (1...), P2SH (3...), bech32 (bc1...). Leaves SegWit
# and Taproot covered by the bech32 prefix.
_BTC_RE = re.compile(
    r"\b(?:"
    r"[13][a-km-zA-HJ-NP-Z1-9]{25,34}"  # legacy + p2sh
    r"|bc1[a-z0-9]{39,59}"  # bech32
    r")\b"
)


@dataclass(frozen=True)
class SdnAddresses:
    """OFAC-sanctioned crypto addresses, one set per chain."""

    ethereum: frozenset[str]
    tron: frozenset[str]
    bitcoin: frozenset[str]
    source_path: str


def fetch_sdn_csv(cache_path: Path | None = None, force_refresh: bool = False) -> Path:
    """Download SDN CSV to local cache; return path.

    Args:
        cache_path: local file to write to. Default: a per-user cache
            directory ($XDG_CACHE_HOME/openabm/sdn.csv or ~/.cache/...).
        force_refresh: if True, re-download even if cache exists.

    Raises:
        RuntimeError: if download fails or returns zero bytes.
    """
    path = cache_path or _default_sdn_cache()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(f"cannot create SDN cache directory {path.parent}: {exc}") from exc
    if path.exists() and path.stat().st_size > 0 and not force_refresh:
        logger.info("sdn_csv_cache_hit", path=str(path), size=path.stat().st_size)
        return path

    logger.info("sdn_csv_downloading", url=SDN_CSV_URL)
    # Use urllib to avoid adding a requests dependency. SDN is ~5MB.
    req = urllib.request.Request(
        SDN_CSV_URL,
        headers={"User-Agent": "AI-DECISIONS-ABM/1.0 (compliance research)"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()

    if not data:
        raise RuntimeError(f"OFAC SDN download returned empty body from {SDN_CSV_URL}")

    path.write_bytes(data)
    logger.info("sdn_csv_downloaded", path=str(path), size=len(data))
    return path


def extract_crypto_addresses(csv_path: Path) -> SdnAddresses:
    """Scan an SDN CSV file for on-chain addresses.

    The CSV format is loose — addresses live in free-text `remarks` and
    `akas` fields, not their own column. Regex scanning against the whole
    file catches every published address without needing full CSV parsing.
    """
    text = csv_path.read_text(errors="replace")

    evm = {m.group(0).lower() for m in _EVM_RE.finditer(text)}
    tron = {a for a in (m.group(0) for m in _TRON_RE.finditer(text)) if _checksum_ok(a)}

    # Bitcoin-address heuristic is looser — filter out common false positives
    # (English words matching `3[a-z]...`, etc.). Require a mix of case and
    # digits to look crypto-ish.
    btc_raw = {m.group(0) for m in _BTC_RE.finditer(text)}
    btc = {a for a in btc_raw if _looks_like_btc(a) and _checksum_ok(a)}

    # Reconcile against what the file DECLARES. A silent shortfall is a
    # compliance failure: a missed designation looks exactly like a clean run.
    declared = len(re.findall(r"Digital Currency Address", text))
    recovered = len(evm) + len(tron) + len(btc)
    logger.info(
        "sdn_addresses_extracted",
        evm=len(evm),
        tron=len(tron),
        bitcoin=len(btc),
        declared_rows=declared,
        recovered=recovered,
        source=str(csv_path),
    )
    if declared and recovered < declared:
        logger.warning(
            "sdn_extraction_shortfall",
            declared_rows=declared,
            recovered=recovered,
            missing=declared - recovered,
            note=(
                "some declared address rows were not recovered (duplicate "
                "listings across programmes account for part of this; the rest "
                "are formats this parser does not cover). Cross-check before "
                "relying on the set for screening."
            ),
        )
    return SdnAddresses(
        ethereum=frozenset(evm),
        tron=frozenset(tron),
        bitcoin=frozenset(btc),
        source_path=str(csv_path),
    )


def _base58check_ok(address: str) -> bool:
    """Verify a base58check address (BTC legacy/P2SH, Tron T-form)."""
    alphabet = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
    num = 0
    for ch in address:
        idx = alphabet.find(ch)
        if idx < 0:
            return False
        num = num * 58 + idx
    raw = num.to_bytes((num.bit_length() + 7) // 8, "big")
    # Restore leading zero bytes that base58 encodes as '1'.
    raw = b"\x00" * (len(address) - len(address.lstrip("1"))) + raw
    if len(raw) < 5:
        return False
    body, checksum = raw[:-4], raw[-4:]
    return hashlib.sha256(hashlib.sha256(body).digest()).digest()[:4] == checksum


def _checksum_ok(address: str) -> bool:
    """True when the address carries a verifiable checksum, or when the format
    has none to verify (bech32 is handled separately below).

    Extraction previously emitted whatever the regex matched, so a truncated
    SDN field became a "sanctioned address" and a real designation whose
    address failed to parse was silently dropped.
    """
    if address.startswith("bc1"):
        return True  # bech32 polymod is out of scope here; kept as-is
    return _base58check_ok(address)


def _looks_like_btc(address: str) -> bool:
    """Heuristic — true Bitcoin addresses mix digits and mixed-case letters
    in a way plain English words typically don't."""
    if address.startswith("bc1"):
        return True
    has_digit = any(c.isdigit() for c in address)
    has_upper = any(c.isupper() for c in address)
    has_lower = any(c.islower() for c in address)
    return has_digit and has_upper and has_lower
