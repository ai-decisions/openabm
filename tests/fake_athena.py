"""Duck-typed AthenaSource stand-in for the test suite — local filesystem, no AWS.

world_state / bitcoin_snapshot / observables call only the AthenaSource
surface (unload, object_exists, download, upload, read_parquet_table), so a
fake implementing it exercises the real build/load wiring without patching
module internals.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


class FakeSource:
    """`unload_results[name]` (name = last path segment of the UNLOAD dest,
    e.g. "active", "usdt", "native") supplies the pyarrow Table each UNLOAD
    'produces'. Raises KeyError for an unexpected UNLOAD — a test that did
    not stage a result should fail loudly, not silently return junk."""

    def __init__(self, tmp: Path) -> None:
        self.tmp = Path(tmp)
        self.objects: dict[str, Path] = {}
        self.unload_results: dict[str, pa.Table] = {}
        self.unload_calls: list[tuple[str, str]] = []
        self._n = 0

    # --- query path ----------------------------------------------------------
    def unload(self, select_sql: str, dest_uri: str, timeout_s: int = 0) -> dict:
        self.unload_calls.append((select_sql, dest_uri))
        name = dest_uri.rstrip("/").split("/")[-1]
        table = self.unload_results[name]
        self._n += 1
        local = self.tmp / f"unload-{name}-{self._n}.parquet"
        pq.write_table(table, local)
        uri = f"{dest_uri.rstrip('/')}/u-test/part-0.parquet"
        self.objects[uri] = local
        return {
            "files": [uri],
            "scanned_bytes": 111_000_000,
            "query_id": f"q-test-{self._n}",
            "uri": dest_uri,
        }

    # --- consume path ----------------------------------------------------------
    def object_exists(self, uri: str) -> bool:
        return uri in self.objects

    def download(self, uri: str, local: Path) -> Path:
        local = Path(local)
        local.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(self.objects[uri], local)
        return local

    def upload(self, local: Path, uri: str) -> None:
        self._n += 1
        stored = self.tmp / f"upload-{self._n}"
        shutil.copy(local, stored)
        self.objects[uri] = stored

    def read_parquet_table(self, file_uris: list[str], tmp_dir: Path) -> pa.Table:
        if not file_uris:
            raise ValueError("empty file list")
        return pa.concat_tables([pq.read_table(self.objects[u]) for u in file_uris])
