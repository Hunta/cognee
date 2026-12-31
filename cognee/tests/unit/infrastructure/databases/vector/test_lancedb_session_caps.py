"""The LanceDB cache limits come from env and reach both connect calls."""

from unittest.mock import AsyncMock, MagicMock

import lancedb
import pytest

from cognee.infrastructure.databases.vector.lancedb.LanceDBAdapter import LanceDBAdapter
from cognee_db_workers import lancedb_session as session_module
from cognee_db_workers.lancedb_worker import _op_connect

MIB = 1024 * 1024


@pytest.fixture
def sessions(monkeypatch):
    """Record the sizes each ``lancedb.Session`` is built with."""
    built = []

    def fake_session(**kwargs):
        built.append(kwargs)
        return object()

    monkeypatch.delenv(session_module.INDEX_CACHE_ENV, raising=False)
    monkeypatch.delenv(session_module.METADATA_CACHE_ENV, raising=False)
    monkeypatch.setattr(lancedb, "Session", fake_session)
    session_module._session.cache_clear()
    yield built
    session_module._session.cache_clear()


async def _connect_local(monkeypatch, tmp_path):
    connect = AsyncMock(return_value=MagicMock())
    monkeypatch.setattr(lancedb, "connect_async", connect)
    adapter = LanceDBAdapter(url=str(tmp_path / "db"), api_key=None, embedding_engine=MagicMock())
    await adapter.get_connection()
    return connect.await_args.kwargs["session"]


async def _connect_worker(monkeypatch, tmp_path):
    connect = AsyncMock(return_value=MagicMock())
    monkeypatch.setattr(lancedb, "connect_async", connect)
    request = MagicMock(kwargs={"url": str(tmp_path / "db")})
    await _op_connect(MagicMock(), request)
    return connect.await_args.kwargs["session"]


@pytest.mark.asyncio
@pytest.mark.parametrize("connect", [_connect_local, _connect_worker])
@pytest.mark.parametrize(
    ("env", "index_bytes", "metadata_bytes"),
    [
        ({}, 256 * MIB, 256 * MIB),
        ({"index": "", "metadata": ""}, 256 * MIB, 256 * MIB),
        ({"index": "1048576", "metadata": "2097152"}, MIB, 2 * MIB),
    ],
    ids=["unset", "empty", "set"],
)
async def test_cache_sizes_reach_the_session(
    monkeypatch, tmp_path, sessions, connect, env, index_bytes, metadata_bytes
):
    if env:
        monkeypatch.setenv(session_module.INDEX_CACHE_ENV, env["index"])
        monkeypatch.setenv(session_module.METADATA_CACHE_ENV, env["metadata"])

    session = await connect(monkeypatch, tmp_path)

    assert sessions == [
        {"index_cache_size_bytes": index_bytes, "metadata_cache_size_bytes": metadata_bytes}
    ]
    assert session is session_module.lancedb_session()


@pytest.mark.asyncio
async def test_a_real_connection_accepts_the_session(tmp_path):
    session_module._session.cache_clear()
    connection = await lancedb.connect_async(
        str(tmp_path / "db"), session=session_module.lancedb_session()
    )
    await connection.create_table("t", [{"id": 1}])
    assert await (await connection.open_table("t")).count_rows() == 1
