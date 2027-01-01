"""End to end: empty extractions are selected, reset and processed again."""

import importlib
import importlib.util
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import litellm
import pytest
from tenacity import wait_none

import cognee
from cognee.infrastructure.databases.graph import get_graph_engine
from cognee.infrastructure.llm.structured_output_framework.litellm_native.native_adapter import (
    NativeLiteLLMAdapter,
)
from cognee.modules.pipelines.exceptions.exceptions import CognifyFailedError
from cognee.shared.data_models import KnowledgeGraph

# The package re-exports a function under the module's name, so import by path.
extract_graph_from_data = importlib.import_module("cognee.tasks.graph.extract_graph_from_data")

TOOL = Path(__file__).parents[4] / "tools" / "reprocess_documents_without_entities.py"
llm_gateway = importlib.import_module("cognee.infrastructure.llm.LLMGateway")

# With the skip of Hunta/cognee#4, a reply that fails validation skips the chunk
# instead of failing the run.
SKIPS_BAD_CHUNKS = hasattr(extract_graph_from_data, "SKIPPED_CHUNK_LOG")

EMPTY = {"nodes": [], "edges": []}
GRAPH = {
    "nodes": [{"id": "maria", "name": "Maria", "type": "Person", "description": "A manager."}],
    "edges": [],
}


def _tool():
    spec = importlib.util.spec_from_file_location("reprocess_tool", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _model(extraction):
    """A stand-in LLM: ``extraction`` for graph calls, a fixed text for the rest."""

    def reply(*args, **kwargs):
        # The schema title is in the prompt or in response_format, by framework.
        content = extraction if "KnowledgeGraph" in str(kwargs) else {"summary": "s"}
        return litellm.ModelResponse(
            choices=[
                {
                    "message": {"role": "assistant", "content": json.dumps(content)},
                    "finish_reason": "stop",
                }
            ]
        )

    return AsyncMock(side_effect=reply)


async def _entity_count():
    nodes, _ = await (await get_graph_engine()).get_graph_data()
    return sum(properties.get("type") == "Entity" for _, properties in nodes)


async def _fresh_dataset(tmp_path):
    cognee.config.data_root_directory(str(tmp_path / "data"))
    cognee.config.system_root_directory(str(tmp_path / "system"))
    await cognee.prune.prune_data()
    await cognee.prune.prune_system(metadata=True)
    await cognee.add("Maria Keller manages the Lisbon warehouse.", "reprocess")


@pytest.fixture(autouse=True)
def _llm_slot_per_test(monkeypatch):
    # cognee#4 keeps one semaphore per process; each test here has its own event loop.
    monkeypatch.setattr(llm_gateway, "_LLM_GLOBAL_SLOTS", None, raising=False)


def _short_retries(monkeypatch):
    retrying = NativeLiteLLMAdapter.acreate_structured_output.retry
    monkeypatch.setattr(retrying, "wait", wait_none())
    monkeypatch.setattr(retrying, "stop", lambda state: state.attempt_number >= 2)


def _skip_log(tmp_path, monkeypatch):
    """Point the skip logs of Hunta/cognee#4 at a file of this test."""
    log = tmp_path / "skipped_chunks.jsonl"
    summaries = importlib.import_module("cognee.tasks.summarization.summarize_text")
    monkeypatch.setattr(extract_graph_from_data, "SKIPPED_CHUNK_LOG", str(log))
    monkeypatch.setattr(summaries, "SKIPPED_SUMMARY_LOG", str(log))
    return log


@pytest.mark.skipif(SKIPS_BAD_CHUNKS, reason="the chunk is skipped, see the next tests")
@pytest.mark.asyncio
async def test_schema_echo_does_not_finish_the_document(tmp_path, monkeypatch):
    _short_retries(monkeypatch)
    await _fresh_dataset(tmp_path)

    with (
        patch("litellm.acompletion", _model(KnowledgeGraph.model_json_schema())),
        pytest.raises(CognifyFailedError, match="neither 'nodes' nor 'edges'"),
    ):
        await cognee.cognify(["reprocess"])

    assert (await _tool().select_documents())["totals"]["finished"] == 0


@pytest.mark.skipif(not SKIPS_BAD_CHUNKS, reason="needs the skip of Hunta/cognee#4")
@pytest.mark.asyncio
async def test_echoed_chunk_is_logged_and_processed_again(tmp_path, monkeypatch):
    _short_retries(monkeypatch)
    log = _skip_log(tmp_path, monkeypatch)
    await _fresh_dataset(tmp_path)

    with patch("litellm.acompletion", _model(KnowledgeGraph.model_json_schema())):
        await cognee.cognify(["reprocess"])  # one bad chunk does not fail the run

    tool = _tool()
    result = await tool.select_documents(str(log))
    assert result["totals"]["selected"] == 1
    assert result["totals"]["skipped_chunks"] == 1
    assert result["totals"]["skipped_chunks_not_found"] == 0

    assert await tool.reset_documents(result, apply=True) == 1
    with patch("litellm.acompletion", _model(GRAPH)):
        await cognee.cognify(["reprocess"])
    assert await _entity_count() == 1


@pytest.mark.skipif(not SKIPS_BAD_CHUNKS, reason="needs the skip of Hunta/cognee#4")
@pytest.mark.asyncio
async def test_partly_skipped_document_is_selected_from_the_log(tmp_path, monkeypatch):
    _short_retries(monkeypatch)
    log = _skip_log(tmp_path, monkeypatch)
    await _fresh_dataset(tmp_path)
    await cognee.prune.prune_data()
    await cognee.prune.prune_system(metadata=True)
    await cognee.add(
        "Maria Keller manages the Lisbon warehouse.\n\nDaniel Osei leads finance in Porto.",
        "reprocess",
    )

    good = _model(GRAPH)
    echo = _model(KnowledgeGraph.model_json_schema())

    def reply(*args, **kwargs):
        bad = "Daniel" in kwargs["messages"][-1]["content"]
        return (echo if bad else good).side_effect(*args, **kwargs)

    with patch("litellm.acompletion", AsyncMock(side_effect=reply)):
        await cognee.cognify(["reprocess"], chunk_size=12)

    tool = _tool()
    # The document has an entity from its other chunk, so only the log finds it.
    assert (await tool.select_documents())["totals"]["selected"] == 0
    with log.open("a") as handle:
        handle.write('{"chunk_id": "not-a-chunk"}\n{"cut off')
    result = await tool.select_documents(str(log))
    assert result["totals"]["selected"] == 1
    assert result["totals"]["selected_chunks"] > 1  # the whole document, not only the skipped chunk
    assert result["totals"]["skipped_chunks_not_found"] == 1

    assert await tool.reset_documents(result, apply=True) == 1
    rerun = _model(
        {"nodes": [{**GRAPH["nodes"][0], "id": "daniel", "name": "Daniel"}], "edges": []}
    )
    with patch("litellm.acompletion", rerun):
        await cognee.cognify(["reprocess"], chunk_size=12)
    assert rerun.await_count > 0
    assert await _entity_count() == 2


@pytest.mark.asyncio
async def test_empty_documents_are_selected_reset_and_processed_again(tmp_path):
    await _fresh_dataset(tmp_path)
    tool = _tool()

    with patch("litellm.acompletion", _model(EMPTY)):
        await cognee.cognify(["reprocess"])

    result = await tool.select_documents()
    assert result["totals"] == {
        "finished": 1,
        "selected": 1,
        "selected_chunks": 1,
        "not_in_graph": 0,
    }

    # Without a reset, cognify skips the document and calls no model.
    skipped = _model(GRAPH)
    with patch("litellm.acompletion", skipped):
        await cognee.cognify(["reprocess"])
    assert skipped.await_count == 0

    assert await tool.reset_documents(result) == 1  # dry run
    assert (await tool.select_documents())["totals"]["finished"] == 1
    assert await tool.reset_documents(result, apply=True) == 1
    assert await tool.reset_documents(result, apply=True) == 0

    rerun = _model(GRAPH)
    with patch("litellm.acompletion", rerun):
        await cognee.cognify(["reprocess"])
    print(f"LLM calls for one chunk: {rerun.await_count}")

    assert await _entity_count() == 1
    totals = (await tool.select_documents())["totals"]
    assert totals["finished"] == 1 and totals["selected"] == 0


@pytest.mark.asyncio
async def test_limited_batches_reach_every_document(tmp_path):
    await _fresh_dataset(tmp_path)
    await cognee.add("Daniel Osei leads finance in Porto.", "reprocess")
    tool = _tool()

    with patch("litellm.acompletion", _model(EMPTY)):
        await cognee.cognify(["reprocess"])

    selection = await tool.select_documents()
    ((dataset_id, listed),) = selection["datasets"].items()
    listed = list(listed)
    assert len(listed) == 2
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps(selection))

    for batch in (1, 2):
        assert await tool.reset_from_file(str(ids), apply=True, limit=1) == 1
        with patch("litellm.acompletion", _model(GRAPH)):
            await cognee.cognify(["reprocess"])
        # Each batch takes a document the earlier ones did not.
        assert (await tool.select_documents())["totals"]["selected"] == 2 - batch
        assert json.loads(ids.read_text())["reset"][dataset_id] == listed[:batch]

    assert await tool.reset_from_file(str(ids), limit=1) == 0
    assert await tool.reset_from_file(str(ids)) == 0
