"""Repo-root pytest configuration.

- Exposes no path hacks: `tests.*` helpers and `scripts.*` modules are
  importable because both are packages (`__init__.py`) under the rootdir
  that pytest inserts, and `openabm` itself is installed (`pip install -e .`).
- Exports a throwaway snapshot-cache bucket name: the world-state tests
  run entirely against FakeSource (local filesystem), but URI construction
  requires SOME bucket, and the package deliberately ships no default.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENABM_CACHE_BUCKET", "openabm-test-bucket")
