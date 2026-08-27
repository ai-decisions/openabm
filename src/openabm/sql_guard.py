"""Validators for values interpolated into warehouse SQL text.

Athena's Python driver has no server-side parameter binding for DDL-style
string assembly, so this library builds query text. Every value that can
originate outside the caller's own code (addresses, timestamps, table
names from configuration) MUST pass through one of these validators
before interpolation — a library published for reuse cannot assume its
inputs never reach an HTTP endpoint.

All validators raise ValueError on the first offending value.
"""

from __future__ import annotations

import re
from datetime import datetime

# Chain addresses in this codebase are strictly alphanumeric (EVM 0x-hex,
# Tron base58, Bitcoin base58/bech32). Anything else — quotes, spaces,
# parentheses, semicolons — has no business inside a VALUES row.
_ADDRESS_RE = re.compile(r"\A[0-9A-Za-z]{2,128}\Z")

# Identifiers: optionally qualified (db.table), each part starting with a
# letter/underscore. Double quotes are rejected on purpose — quoting is
# the caller's job only for constant literals it owns.
_IDENTIFIER_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]{0,62}(?:\.[A-Za-z_][A-Za-z0-9_]{0,62})?\Z")

_TS_RE = re.compile(r"\A\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}:\d{2})?\Z")


def safe_address(address: str) -> str:
    """Return the address unchanged if it is plain alphanumeric."""
    if not isinstance(address, str) or not _ADDRESS_RE.match(address):
        raise ValueError(f"refusing to interpolate non-alphanumeric address: {address!r}")
    return address


def safe_addresses(addresses: list[str]) -> list[str]:
    return [safe_address(a) for a in addresses]


def safe_identifier(name: str) -> str:
    """Return a table/column identifier unchanged if it is well-formed."""
    if not isinstance(name, str) or not _IDENTIFIER_RE.match(name):
        raise ValueError(f"refusing to interpolate malformed SQL identifier: {name!r}")
    return name


_S3_BUCKET_RE = re.compile(r"\A[a-z0-9][a-z0-9.\-]{1,61}[a-z0-9]\Z")
_S3_KEY_FORBIDDEN = re.compile(r"[\'\"\\\n\r;]")


def safe_s3_uri(uri: str) -> str:
    """Return an s3:// URI unchanged if it cannot break out of a SQL literal.

    UNLOAD destinations are interpolated into ``TO '<uri>'``; a quote in the
    key ends the literal and everything after it is SQL.
    """
    if not isinstance(uri, str) or not uri.startswith("s3://"):
        raise ValueError(f"not an s3:// URI: {uri!r}")
    rest = uri[len("s3://") :]
    bucket, _, key = rest.partition("/")
    if not _S3_BUCKET_RE.match(bucket):
        raise ValueError(f"refusing to interpolate malformed S3 bucket: {bucket!r}")
    if _S3_KEY_FORBIDDEN.search(key):
        raise ValueError(f"refusing to interpolate S3 key with quoting characters: {key!r}")
    return uri


def safe_timestamp(value: str) -> str:
    """Return an ISO date / 'YYYY-MM-DD HH:MM:SS' timestamp unchanged.

    Parsed with datetime.fromisoformat — anything that does not parse
    (including quote characters) raises.
    """
    if not isinstance(value, str):
        raise ValueError(f"timestamp must be str, got {type(value).__name__}")
    # Shape is pinned BEFORE parsing: datetime.fromisoformat accepts any
    # character as the date/time separator, so "2025-12-20'00:00:00" parses
    # and would carry a quote into the SQL literal.
    if not _TS_RE.match(value):
        raise ValueError(f"refusing to interpolate malformed timestamp: {value!r}")
    try:
        datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"refusing to interpolate malformed timestamp: {value!r}") from exc
    return value
