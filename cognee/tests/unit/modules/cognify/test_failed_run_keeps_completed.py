"""A cognify run with one failed document keeps the documents it finished.

Drives the real ``run_tasks`` with the rollback handler ``cognify`` wires into
it, over stand-in stores.
"""

import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

import cognee.api.v1.cognify.cognify  # registers the module in sys.modules
import cognee.modules.cognify.rollback as rollback_module
import cognee.modules.pipelines.operations.run_tasks as run_tasks_module
from cognee.infrastructure.databases.provenance import make_source_ref_key
from cognee.modules.pipelines.models.DataItemStatus import DataItemStatus

cognify_module = sys.modules["cognee.api.v1.cognify.cognify"]


async def _wired_rollback_handler():
    calls = []

    async def fake_executor(**kwargs):
        calls.append(kwargs)
        return {}

    with (
        patch.object(
            cognify_module, "get_pipeline_executor", lambda run_in_background: fake_executor
        ),
        patch.object(cognify_module, "get_default_tasks", new=AsyncMock(return_value=[])),
        patch.object(cognify_module, "get_dlt_tasks", new=AsyncMock(return_value=[])),
        patch.object(cognify_module, "get_code_file_tasks", new=MagicMock(return_value=[])),
        patch.object(cognify_module, "get_code_repo_tasks", new=MagicMock(return_value=[])),
    ):
        await cognify_module.cognify(
            datasets=["ds"],
            chunk_size=1024,
            config={"ontology_config": {"ontology_resolver": None}},
        )

    return calls[0]["rollback_handler"]


@pytest.mark.asyncio
async def test_one_failed_document_does_not_remove_the_finished_one(monkeypatch, runner_plumbing):
    rollback_handler = await _wired_rollback_handler()
    dataset = SimpleNamespace(id=uuid4(), name="keep_ds", owner_id=uuid4())
    runner_plumbing(run_tasks_module, dataset)
    monkeypatch.setattr(run_tasks_module, "validate_pipeline_tasks", lambda tasks: None)

    done, failed = (SimpleNamespace(id=uuid4(), pipeline_status={}) for _ in range(2))

    async def item(data_item, *args, **kwargs):
        if data_item == "bad":
            raise RuntimeError("extraction failed")
        done.pipeline_status["cognify_pipeline"] = {
            str(dataset.id): DataItemStatus.DATA_ITEM_PROCESSING_COMPLETED
        }
        return {"run_info": "ok", "data_id": done.id}

    monkeypatch.setattr(run_tasks_module, "run_tasks_data_item", item)

    class _Graph:
        async def find_node_source_refs_by_pipeline_run(self, _run):
            return {
                "n-done": [make_source_ref_key(dataset.id, done.id)],
                "n-failed": [make_source_ref_key(dataset.id, failed.id)],
            }

        async def find_edge_source_refs_by_pipeline_run(self, _run):
            return {}

    unified = SimpleNamespace(
        supports_graph_provenance_delete=lambda: True,
        graph=_Graph(),
        rollback_by_pipeline_run_id=AsyncMock(),
    )

    # First query: which of both documents completed. Second: reset the rest.
    results = []
    for records in ([done, failed], [failed]):
        result = MagicMock()
        result.scalars.return_value.all.return_value = records
        results.append(result)
    session = MagicMock()
    session.execute = AsyncMock(side_effect=results)
    session.commit = AsyncMock()
    session.__aenter__ = AsyncMock(return_value=session)
    session.__aexit__ = AsyncMock(return_value=False)
    engine = SimpleNamespace(get_async_session=lambda: session)

    monkeypatch.setattr(rollback_module, "get_unified_engine", AsyncMock(return_value=unified))
    monkeypatch.setattr(rollback_module, "stores_provenance_in_graph", AsyncMock(return_value=True))
    monkeypatch.setattr(rollback_module, "get_relational_engine", lambda: engine)
    monkeypatch.setattr(rollback_module.orm_attributes, "flag_modified", lambda *_args: None)
    failed.pipeline_status["cognify_pipeline"] = {str(dataset.id): "STARTED"}

    with pytest.raises(RuntimeError, match="extraction failed"):
        async for _ in run_tasks_module.run_tasks(
            tasks=["TASKS"],
            dataset_id=dataset.id,
            data=["good", "bad"],
            user=SimpleNamespace(id=uuid4(), tenant_id=None),
            pipeline_name="cognify_pipeline",
            rollback_handler=rollback_handler,
        ):
            pass

    assert unified.rollback_by_pipeline_run_id.await_args.kwargs == {"keep_data_ids": {done.id}}
    assert str(dataset.id) in done.pipeline_status["cognify_pipeline"]
    assert str(dataset.id) not in failed.pipeline_status["cognify_pipeline"]
