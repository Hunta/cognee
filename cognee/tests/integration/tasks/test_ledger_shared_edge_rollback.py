"""Relational-ledger path: a failed document must not take away the edge vector
and ledger row of a relationship it shares with a finished document."""

import asyncio
import functools
import importlib
import json
from unittest.mock import AsyncMock, patch

import litellm
import pytest
from sqlalchemy import select

import cognee
from cognee.infrastructure.databases.graph import get_graph_engine
from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.infrastructure.databases.vector import get_vector_engine
from cognee.modules.data.models import Data, Dataset
from cognee.modules.graph.models import Edge
from cognee.modules.graph.models.EdgeType import EdgeType
from cognee.modules.pipelines.exceptions.exceptions import CognifyFailedError

RELATION = "supplies"
EDGE_TEXT = "acme supplies globex."
GRAPH = {
    "nodes": [
        {"id": name, "name": name, "type": "Company", "description": name}
        for name in ("Acme", "Globex")
    ],
    "edges": [
        {"source_node_id": "Acme", "target_node_id": "Globex", "relationship_name": RELATION}
    ],
}


def _model():
    def reply(*args, **kwargs):
        content = GRAPH if "KnowledgeGraph" in str(kwargs) else {"summary": "s"}
        message = {"role": "assistant", "content": json.dumps(content)}
        return litellm.ModelResponse(choices=[{"message": message, "finish_reason": "stop"}])

    return AsyncMock(side_effect=reply)


async def _state():
    """(graph edge present, ledger rows, edge vector present)"""
    _, edges = await (await get_graph_engine()).get_graph_data()
    async with get_relational_engine().get_async_session() as session:
        rows = (
            (await session.execute(select(Edge).where(Edge.relationship_name == RELATION)))
            .scalars()
            .all()
        )
    vectors = await get_vector_engine().retrieve(
        "EdgeType_relationship_name", [str(EdgeType.id_for(EDGE_TEXT))]
    )
    return any(edge[2] == RELATION for edge in edges), len(rows), bool(vectors)


@pytest.mark.asyncio
async def test_failed_run_keeps_the_edge_shared_with_a_finished_document(tmp_path):
    cognee.config.data_root_directory(str(tmp_path / "data"))
    cognee.config.system_root_directory(str(tmp_path / "system"))
    await cognee.prune.prune_data()
    await cognee.prune.prune_system(metadata=True)
    await cognee.add("FINISHES: Acme supplies Globex.", "ledger")
    await cognee.add("FAILS: Acme supplies Globex, again.", "ledger")

    cognify_module = importlib.import_module("cognee.api.v1.cognify.cognify")
    storage_module = importlib.import_module("cognee.tasks.storage.add_data_points")
    real = cognify_module.add_data_points
    failing_wrote, finished_wrote = asyncio.Event(), asyncio.Event()

    @functools.wraps(real)  # keeps the signature, so cognee still passes ctx
    async def add_data_points(data_points, *args, **kwargs):
        text = " ".join(str(getattr(getattr(p, "made_from", p), "text", "")) for p in data_points)
        fails = "FAILS:" in text
        if not fails:
            await failing_wrote.wait()  # the document that fails writes the edge first
        result = await real(data_points, *args, **kwargs)
        if fails:
            failing_wrote.set()
            await finished_wrote.wait()
            await asyncio.sleep(1)  # let the other document record its completion
            raise RuntimeError("planned failure")
        finished_wrote.set()
        return result

    with (
        patch("litellm.acompletion", _model()),
        # A graph without provenance support: rollback and delete use the ledger.
        patch.object(
            storage_module, "mark_graph_provenance_if_empty", AsyncMock(return_value=False)
        ),
        patch.object(cognify_module, "add_data_points", add_data_points),
        pytest.raises(CognifyFailedError, match="planned failure"),
    ):
        await asyncio.wait_for(cognee.cognify(["ledger"], data_per_batch=2), 120)

    assert await _state() == (True, 1, True)

    # Deleting the finished document still removes the relationship.
    async with get_relational_engine().get_async_session() as session:
        dataset = (await session.execute(select(Dataset))).scalars().one()
        documents = (await session.execute(select(Data))).scalars().all()
    finished = next(d for d in documents if (d.pipeline_status or {}).get("cognify_pipeline"))
    await cognee.datasets.delete_data(dataset.id, finished.id)

    assert await _state() == (False, 0, False)
