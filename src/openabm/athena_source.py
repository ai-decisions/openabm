"""Athena/S3 data source for snapshot builds and observables loads.

Design constraints:

- **Query/consume role split:** many deployments deliberately give compute
  roles NO Athena rights — queries are submitted from an operator-side
  role (ideally inside a workgroup with a bytes-scanned cutoff, which acts
  as a mechanical cost cap), while consumers only read the staged/cached
  Parquet. This module therefore separates the query path
  (`AthenaSource.unload`) from the consume path (S3 reads), and a snapshot
  build fails loudly with that explanation when the caller lacks Athena
  rights, instead of retrying.
- **UNLOAD, not result pagination:** snapshot-sized results (up to
  ACTIVE_ADDRESS_CAP rows) go straight to Parquet on S3 via UNLOAD — the
  UNLOAD output IS the snapshot cache; nothing is round-tripped through
  the client machine.
- **Explicit file lists** when reading Parquet prefixes (no directory-level
  pyarrow.dataset — sibling files under a prefix silently poison a scan).

Costs: DataScannedInBytes is returned to the caller and recorded in
SnapshotMeta.extra by world_state.
"""

from __future__ import annotations

import os
import time
import uuid
from pathlib import Path

import structlog

from openabm.sql_guard import safe_s3_uri

logger = structlog.get_logger(__name__)

# boto3 / pyarrow are the `warehouse` extra, not core deps. They are
# imported lazily inside the methods that need them so that importing this
# module (and the world_state / observables / bitcoin_snapshot modules that
# import it) works with a core-only install — only actually building a
# snapshot requires the extra.

# No baked-in defaults: workgroup and database identify a private
# deployment, so both must be supplied explicitly (or via OPENABM_ATHENA_*
# environment variables). Point the workgroup at one with a bytes-scanned
# cutoff — that is your mechanical cost cap.
ENV_REGION = "OPENABM_ATHENA_REGION"
ENV_WORKGROUP = "OPENABM_ATHENA_WORKGROUP"
ENV_DATABASE = "OPENABM_ATHENA_DATABASE"


def parse_s3_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError(f"not an s3:// URI: {uri!r}")
    bucket, _, key = uri[len("s3://") :].partition("/")
    if not bucket:
        raise ValueError(f"empty bucket in URI: {uri!r}")
    return bucket, key


class AthenaSource:
    """Thin Athena + S3 wrapper for snapshot builds and observables loads."""

    def __init__(
        self,
        region: str | None = None,
        workgroup: str | None = None,
        database: str | None = None,
    ) -> None:
        region = region or os.environ.get(ENV_REGION) or None
        workgroup = workgroup or os.environ.get(ENV_WORKGROUP)
        database = database or os.environ.get(ENV_DATABASE)
        if not workgroup or not database:
            raise ValueError(
                "AthenaSource needs an explicit workgroup and database "
                f"(constructor args or {ENV_WORKGROUP}/{ENV_DATABASE} env vars); "
                "there are no built-in defaults."
            )
        try:
            import boto3
            from botocore.config import Config
        except ImportError as exc:  # pragma: no cover - exercised via extras
            raise ImportError(
                "AthenaSource requires the 'warehouse' extra: "
                "pip install 'openabm[warehouse]'"
            ) from exc
        cfg = Config(retries={"max_attempts": 10, "mode": "adaptive"})
        self._athena = boto3.client("athena", region_name=region, config=cfg)
        self._s3 = boto3.client("s3", region_name=region, config=cfg)
        self.workgroup = workgroup
        self.database = database

    # --- query path (operator side; consumer roles may hold no athena rights) ---

    def unload(self, select_sql: str, dest_uri: str, timeout_s: int = 1800) -> dict:
        """Run `UNLOAD (select_sql) TO dest_uri` (Parquet, zstd).

        UNLOAD requires an EMPTY destination prefix — a unique sub-prefix is
        appended so re-runs never collide. Returns
        {"files": [s3://…], "scanned_bytes": int, "query_id": str, "uri": str}.
        """
        # The destination lands inside a SQL string literal, and it comes from
        # caller kwargs / OPENABM_CACHE_* env vars — validate before use.
        dest = safe_s3_uri(dest_uri).rstrip("/") + f"/u-{uuid.uuid4().hex[:12]}/"
        sql = (
            f"UNLOAD ({select_sql})\n"
            f"TO '{dest}'\n"
            f"WITH (format = 'PARQUET', compression = 'ZSTD')"
        )
        qid = self._run(sql, timeout_s)
        stats = self._athena.get_query_execution(QueryExecutionId=qid)["QueryExecution"][
            "Statistics"
        ]
        files = self.list_files(dest, suffix="")
        # UNLOAD writes data objects only; ignore any manifest-like keys
        files = [f for f in files if not f.endswith(("/", ".csv", ".txt", ".metadata"))]
        out = {
            "files": files,
            "scanned_bytes": int(stats.get("DataScannedInBytes", 0)),
            "query_id": qid,
            "uri": dest,
        }
        logger.info(
            "athena_unload_done",
            query_id=qid,
            n_files=len(files),
            scanned_gb=round(out["scanned_bytes"] / 1e9, 2),
        )
        return out

    def _run(self, sql: str, timeout_s: int) -> str:
        try:
            qid = self._athena.start_query_execution(
                QueryString=sql,
                WorkGroup=self.workgroup,
                QueryExecutionContext={"Database": self.database},
            )["QueryExecutionId"]
        except Exception as exc:  # noqa: BLE001 — re-raise with the role-split hint
            raise RuntimeError(
                "Athena query submission failed. If this role holds no Athena "
                "rights by design (query/consume role split): build snapshots "
                "from the operator side and let the consumer read the staged "
                f"Parquet. Original error: {exc}"
            ) from exc
        t0 = time.time()
        while True:
            qe = self._athena.get_query_execution(QueryExecutionId=qid)["QueryExecution"]
            state = qe["Status"]["State"]
            if state == "SUCCEEDED":
                return qid
            if state in ("FAILED", "CANCELLED"):
                raise RuntimeError(
                    f"Athena query {qid} {state}: "
                    f"{qe['Status'].get('StateChangeReason', '')[:500]}"
                )
            if time.time() - t0 > timeout_s:
                raise TimeoutError(f"Athena query {qid} still {state} after {timeout_s}s")
            time.sleep(3)

    # --- consume path (works under consumer roles for their readable prefixes) ---

    def list_files(self, prefix_uri: str, suffix: str = ".parquet") -> list[str]:
        bucket, prefix = parse_s3_uri(prefix_uri if prefix_uri.endswith("/") else prefix_uri + "/")
        out: list[str] = []
        paginator = self._s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                if obj["Key"].endswith(suffix):
                    out.append(f"s3://{bucket}/{obj['Key']}")
        return sorted(out)

    def object_exists(self, uri: str) -> bool:
        bucket, key = parse_s3_uri(uri)
        try:
            self._s3.head_object(Bucket=bucket, Key=key)
            return True
        except self._s3.exceptions.ClientError:
            return False

    def download(self, uri: str, local: Path) -> Path:
        bucket, key = parse_s3_uri(uri)
        local.parent.mkdir(parents=True, exist_ok=True)
        self._s3.download_file(bucket, key, str(local))
        return local

    def upload(self, local: Path, uri: str) -> None:
        bucket, key = parse_s3_uri(uri)
        self._s3.upload_file(str(local), bucket, key)

    def read_parquet_table(self, file_uris: list[str], tmp_dir: Path):
        """Download an EXPLICIT list of parquet files and read them as one
        pyarrow Table (no directory-dataset scans — sibling-file hazard)."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        tables = []
        for i, uri in enumerate(file_uris):
            local = tmp_dir / f"part-{i:05d}.parquet"
            self.download(uri, local)
            tables.append(pq.read_table(local))
        if not tables:
            raise ValueError("read_parquet_table: empty file list")
        return pa.concat_tables(tables)
