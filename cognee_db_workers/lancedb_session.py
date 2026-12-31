"""Size limits for LanceDB's index and metadata caches.

Without a ``Session``, lancedb uses Lance's built-in limits (6 GiB index,
1 GiB metadata), which no env setting of lancedb's changes.
"""

from __future__ import annotations

import os
from functools import cache

INDEX_CACHE_ENV = "COGNEE_LANCEDB_INDEX_CACHE_BYTES"
METADATA_CACHE_ENV = "COGNEE_LANCEDB_METADATA_CACHE_BYTES"
DEFAULT_CACHE_BYTES = 256 * 1024 * 1024


def _cache_bytes(name: str) -> int:
    # An empty value (an unset ``${VAR:-}`` in compose) means the default.
    return int(os.getenv(name) or DEFAULT_CACHE_BYTES)


@cache
def _session(index_bytes: int, metadata_bytes: int):
    import lancedb

    return lancedb.Session(
        index_cache_size_bytes=index_bytes, metadata_cache_size_bytes=metadata_bytes
    )


def lancedb_session():
    """The session to pass to ``lancedb.connect_async``.

    One per process for a given pair of sizes, so several connections in one
    process share the limits instead of each getting its own.
    """
    return _session(_cache_bytes(INDEX_CACHE_ENV), _cache_bytes(METADATA_CACHE_ENV))
