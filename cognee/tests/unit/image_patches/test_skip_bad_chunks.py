"""A reply that fails the schema skips its chunk and is logged. Brought in from the live image."""

import asyncio
import importlib
import json

import pytest
from pydantic import ValidationError

from cognee.shared.data_models import KnowledgeGraph

v1 = importlib.import_module("cognee.tasks.graph.extract_graph_from_data")
v2 = importlib.import_module("cognee.tasks.graph.extract_graph_from_data_v2")
summaries = importlib.import_module("cognee.tasks.summarization.summarize_text")

NULL_DESCRIPTION = {"nodes": [{"id": "a", "type": "t", "description": None}], "edges": []}


async def _bad_reply():
    return KnowledgeGraph.model_validate(NULL_DESCRIPTION)


async def _offline():
    raise ConnectionError("offline")


WRAPPERS = [
    (v1, "SKIPPED_CHUNK_LOG", lambda aw: v1._skip_bad_chunk(aw, KnowledgeGraph, "c1")),
    (v2, "SKIPPED_LOG", lambda aw: v2._skip_bad_output(aw, KnowledgeGraph, "c1", "edges")),
    (summaries, "SKIPPED_SUMMARY_LOG", lambda aw: summaries._skip_bad_summary(aw, "c1")),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("module, log_name, wrap", WRAPPERS)
async def test_invalid_reply_is_skipped_and_logged(monkeypatch, tmp_path, module, log_name, wrap):
    log = tmp_path / "skipped_chunks.jsonl"
    monkeypatch.setattr(module, log_name, str(log))
    result = await wrap(_bad_reply())
    if module is summaries:
        assert result.summary == ""
    else:
        assert result.nodes == [] and result.edges == []
    assert json.loads(log.read_text())["chunk_id"] == "c1"


@pytest.mark.asyncio
@pytest.mark.parametrize("module, log_name, wrap", WRAPPERS)
async def test_other_errors_still_raise(monkeypatch, tmp_path, module, log_name, wrap):
    log = tmp_path / "skipped_chunks.jsonl"
    monkeypatch.setattr(module, log_name, str(log))
    with pytest.raises(ConnectionError):
        await wrap(_offline())
    assert not log.exists()


def test_null_node_description_is_still_invalid():
    """The runbook 2d repair is not in this tree, so such a reply is rejected."""
    with pytest.raises(ValidationError):
        KnowledgeGraph.model_validate(NULL_DESCRIPTION)


@pytest.mark.asyncio
async def test_v2_runs_at_most_two_calls_at_once(monkeypatch):
    monkeypatch.setattr(v2, "_LLM_CALL_SLOTS", asyncio.Semaphore(2))
    running, peak = 0, 0

    async def call(value):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01)
        running -= 1
        return value

    assert await v2._bounded_gather(*(call(i) for i in range(5))) == list(range(5))
    assert peak == 2
