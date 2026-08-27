"""OFAC SDN (Specially Designated Nationals) crypto address parser.

Supplements `labels.py` with sanctions data for chains the labels cache
doesn't cover (Tron, Bitcoin OFAC subset with newer additions).

Source: https://sanctionslistservice.ofac.treas.gov/api/PublicationPreview/exports/SDN.CSV

The SDN.CSV export TRUNCATES long remarks at a fixed width, cutting
designation addresses in half mid-token; the overflow lives in the sibling
SDN_COMMENTS.CSV export, keyed by the same entity number. Extraction that
reads SDN.CSV alone therefore LOSES designations (measured live 2026-08-27:
every truncated designation row of that day's file was recoverable by
joining the comments file — the count varies as OFAC updates the list).
Pass `comments_path` to splice the two before scanning.

Public surface:
    fetch_sdn_csv(cache_path=None) -> Path
    fetch_sdn_comments_csv(cache_path=None) -> Path
    extract_crypto_addresses(csv_path, comments_path=None,
                             allow_unrecovered=()) -> SdnAddresses
    SdnAddresses.ethereum / tron / bitcoin — frozensets, lowercase hex
      for EVM chains, original base58 for BTC.

Extraction reconciles what the file DECLARES ("Digital Currency Address -
<CUR> <addr>") against what it recovered, and RAISES when a declared
address in a covered format (EVM hex / Tron base58 / Bitcoin) was not
recovered — a silent shortfall in a sanctions list looks exactly like a
clean run. Currencies outside the covered formats (XMR, LTC, ...) are
counted and logged, not failed: they are out of screening scope, not
parser defects.

Used by labels.load_labels_with_ofac() to augment the static cache when
the chain is Tron or when newer OFAC adds haven't propagated.
"""

from __future__ import annotations

import csv
import hashlib
import io
import os
import re
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import structlog

logger = structlog.get_logger(__name__)


SDN_CSV_URL = "https://sanctionslistservice.ofac.treas.gov/api/PublicationPreview/exports/SDN.CSV"
SDN_COMMENTS_CSV_URL = (
    "https://sanctionslistservice.ofac.treas.gov/api/PublicationPreview/exports/SDN_COMMENTS.CSV"
)
# Generous ceiling for either export (SDN.CSV runs ~6 MB today). Anything an
# order of magnitude past that is not the sanctions list.
_MAX_DOWNLOAD_BYTES = 64 * 1024 * 1024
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


class SdnExtractionShortfall(RuntimeError):
    """Extraction refused to serve: declared designations were lost.

    A DEDICATED type so callers can tell "the sanctions list is incomplete"
    apart from "the network is down" — filing both under one broad except
    turns a refused partial set into an ordinary offline fallback."""


def _fetch_csv(url: str, path: Path, force_refresh: bool) -> Path:
    """Shared download-to-cache path for the two OFAC exports."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(f"cannot create SDN cache directory {path.parent}: {exc}") from exc
    if path.exists() and path.stat().st_size > 0 and not force_refresh:
        logger.info("sdn_csv_cache_hit", path=str(path), size=path.stat().st_size)
        return path

    logger.info("sdn_csv_downloading", url=url)
    # Use urllib to avoid adding a requests dependency. SDN is ~5MB.
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "AI-DECISIONS-ABM/1.0 (compliance research)"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        declared_len = resp.length  # None on a chunked/unknown-length response
        if declared_len is not None and declared_len > _MAX_DOWNLOAD_BYTES:
            raise RuntimeError(
                f"OFAC download from {url} declares {declared_len} bytes — "
                f"over the {_MAX_DOWNLOAD_BYTES}-byte ceiling, refusing"
            )
        # The size ceiling is enforced on the DECLARED length above and on
        # the accumulated total below — never via read(amount) against a
        # Content-Length response: http.client clamps such a read and
        # returns SHORT without raising when the transfer is cut, which
        # would cache a truncated sanctions list. A truncated list is
        # self-consistent for the reconciliation gate (declared markers only
        # exist in the bytes that survived), so the cut has to be caught
        # HERE, by comparing what arrived against what was declared.
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_DOWNLOAD_BYTES:
                raise RuntimeError(
                    f"OFAC download from {url} exceeds "
                    f"{_MAX_DOWNLOAD_BYTES} bytes — refusing to buffer it"
                )
            chunks.append(chunk)
        data = b"".join(chunks)
        if declared_len is not None and total != declared_len:
            raise RuntimeError(
                f"OFAC download from {url} truncated: got {total} of "
                f"{declared_len} declared bytes — refusing to cache a "
                "partial sanctions list"
            )

    if not data:
        raise RuntimeError(f"OFAC download returned empty body from {url}")

    path.write_bytes(data)
    logger.info("sdn_csv_downloaded", path=str(path), size=len(data))
    return path


def fetch_sdn_csv(cache_path: Path | None = None, force_refresh: bool = False) -> Path:
    """Download SDN CSV to local cache; return path.

    Args:
        cache_path: local file to write to. Default: a per-user cache
            directory ($XDG_CACHE_HOME/openabm/sdn.csv or ~/.cache/...).
        force_refresh: if True, re-download even if cache exists.

    Raises:
        RuntimeError: if download fails or returns zero bytes.
    """
    return _fetch_csv(SDN_CSV_URL, cache_path or _default_sdn_cache(), force_refresh)


def fetch_sdn_comments_csv(cache_path: Path | None = None, force_refresh: bool = False) -> Path:
    """Download SDN_COMMENTS CSV (remark-overflow continuations) to local cache.

    SDN.CSV truncates long remarks; this export carries the tails, keyed by
    the entity number. Without it, addresses cut by the truncation are lost.
    """
    path = cache_path or _default_sdn_cache().with_name("sdn_comments.csv")
    return _fetch_csv(SDN_COMMENTS_CSV_URL, path, force_refresh)


# Declared designation marker inside remarks free text. The token after the
# currency code is whatever the export printed — possibly a truncated
# fragment, which is exactly what reconciliation must catch.
_DECLARED_RE = re.compile(r"Digital Currency Address - (\w+)\s+([0-9A-Za-z]+)")


def _reconstruct_corpus(csv_path: Path, comments_path: Path | None) -> str:
    """Return the scan corpus: SDN rows with truncated remarks re-joined.

    SDN.CSV cuts long remarks at a fixed width mid-token; SDN_COMMENTS.CSV
    carries the continuation for the same entity number (first CSV field).
    The continuation resumes exactly where the cut happened, so plain
    concatenation restores the original remark — including any address the
    cut split in half. Without a comments file the raw text is returned
    unchanged (and reconciliation below will flag surviving fragments).
    """
    text = csv_path.read_text(errors="replace")
    if comments_path is None:
        return text

    continuation: dict[str, str] = {}
    for row in csv.reader(io.StringIO(comments_path.read_text(errors="replace"))):
        if row:
            continuation[row[0].strip()] = row[-1]

    units: list[str] = []
    for row in csv.reader(io.StringIO(text)):
        if not row:
            continue
        tail = continuation.get(row[0].strip())
        if tail is not None:
            row = row[:-1] + [row[-1] + tail]
        units.append(",".join(row))
    return "\n".join(units)


def _classify_unrecovered(currency: str, token: str) -> str | None:
    """For a declared token that full-shape extraction did NOT recover:
    'covered' when the designation belongs to a format this parser screens
    (so losing it is a defect), None when the currency is out of scope."""
    if token.lower().startswith("0x"):
        return "covered"  # EVM designation, malformed/truncated
    if currency in _COVERED_CURRENCIES:
        return "covered"
    return None


# Currencies whose addresses this parser is responsible for. Anything else
# (XMR, LTC, DASH, ZEC, BCH cashaddr, SOL, DOGE, ...) is out of screening
# scope by design and only counted. EVM tokens are recognised by their 0x
# form regardless of currency name, so this list only needs the non-0x
# ones: the Bitcoin aliases OFAC has used (XBT, BTC), Tron, and the
# Tron-ecosystem tokens whose designations are Tron addresses (USDT rides
# both ecosystems; USDD is Tron-only). A covered-format fragment declared
# under a currency OUTSIDE this list is classified out-of-scope — that is
# the deliberate boundary, not an oversight: those chains are not screened,
# so their designations are counted, never served and never gated on.
_COVERED_CURRENCIES = frozenset({"XBT", "BTC", "TRX", "ETH", "USDT", "USDC", "USDD"})


def extract_crypto_addresses(
    csv_path: Path,
    comments_path: Path | None = None,
    *,
    allow_unrecovered: Iterable[str] = (),
) -> SdnAddresses:
    """Scan an SDN CSV file for on-chain addresses, reconciled and gated.

    The CSV format is loose — addresses live in free-text `remarks` and
    `akas` fields, not their own column. Regex scanning against the whole
    file catches every published address without needing full CSV parsing.

    Args:
        csv_path: the SDN.CSV export.
        comments_path: the SDN_COMMENTS.CSV export; when given, truncated
            remarks are re-joined before scanning so addresses cut in half
            by the export are recovered instead of lost.
        allow_unrecovered: declared tokens acknowledged as unrecoverable
            (upstream data defects). Each must match the declared token
            verbatim; anything else unrecovered still raises.

    Raises:
        RuntimeError: when a declared address in a covered format was not
            recovered — a missed designation must never look like a clean
            run. The message names every missing token; pass
            `comments_path` first (that resolves truncation, the usual
            cause) before considering `allow_unrecovered`.
    """
    text = _reconstruct_corpus(csv_path, comments_path)

    evm = {m.group(0).lower() for m in _EVM_RE.finditer(text)}
    tron = {a for a in (m.group(0) for m in _TRON_RE.finditer(text)) if _checksum_ok(a)}

    # Bitcoin-address heuristic is looser — filter out common false positives
    # (English words matching `3[a-z]...`, etc.). Require a mix of case and
    # digits to look crypto-ish.
    btc_raw = {m.group(0) for m in _BTC_RE.finditer(text)}
    btc = {a for a in btc_raw if _looks_like_btc(a) and _checksum_ok(a)}

    # Reconcile against what the file DECLARES, token by token. A silent
    # shortfall is a compliance failure: a missed designation looks exactly
    # like a clean run.
    declared = {(cur, tok) for cur, tok in _DECLARED_RE.findall(text)}
    out_of_scope: dict[str, int] = {}
    unrecovered: list[tuple[str, str]] = []
    for cur, tok in sorted(declared):
        if tok.lower() in evm or tok in tron or tok in btc:
            continue
        if _classify_unrecovered(cur, tok) == "covered":
            unrecovered.append((cur, tok))
        else:
            out_of_scope[cur] = out_of_scope.get(cur, 0) + 1

    logger.info(
        "sdn_addresses_extracted",
        evm=len(evm),
        tron=len(tron),
        bitcoin=len(btc),
        declared_tokens=len(declared),
        out_of_scope_currencies=dict(sorted(out_of_scope.items())),
        source=str(csv_path),
        comments_joined=comments_path is not None,
    )

    allowed = set(allow_unrecovered)
    acknowledged = [(c, t) for c, t in unrecovered if t in allowed]
    failing = [(c, t) for c, t in unrecovered if t not in allowed]
    if acknowledged:
        logger.warning(
            "sdn_unrecovered_acknowledged",
            tokens=[f"{c} {t}" for c, t in acknowledged],
        )
    if failing:
        raise SdnExtractionShortfall(
            "OFAC SDN extraction lost declared designations in covered "
            f"formats: {[f'{c} {t}' for c, t in failing]}. "
            "If these are truncated fragments, pass comments_path "
            "(SDN_COMMENTS.CSV carries the cut-off remark tails); only "
            "acknowledge via allow_unrecovered when the upstream export "
            "itself is defective."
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
