"""One global LLM slot, first JSON value, and the chunk cap, brought in from the live image."""

import asyncio
import importlib
import json
from types import SimpleNamespace

import pytest

from cognee.infrastructure.llm.structured_output_framework.litellm_native.native_adapter import (
    _first_json_object,
)

gateway = importlib.import_module("cognee.infrastructure.llm.LLMGateway")
utils = importlib.import_module("cognee.infrastructure.llm.utils")


async def _peak(limit_calls):
    running, peak = 0, 0

    async def call():
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01)
        running -= 1

    await asyncio.gather(*(limit_calls(call()) for _ in range(5)))
    return peak


@pytest.mark.asyncio
@pytest.mark.parametrize("setting, expected", [(None, 1), ("3", 3)])
async def test_global_llm_slot(monkeypatch, setting, expected):
    monkeypatch.setattr(gateway, "_LLM_GLOBAL_SLOTS", None)
    monkeypatch.delenv("COGNEE_LLM_GLOBAL_CONCURRENCY", raising=False)
    if setting:
        monkeypatch.setenv("COGNEE_LLM_GLOBAL_CONCURRENCY", setting)
    assert await _peak(gateway._global_llm_slot) == expected


@pytest.mark.parametrize(
    "reply, expected",
    [
        ('{"nodes": [], "edges": []} and then some prose', {"nodes": [], "edges": []}),
        ('{} Here is the answer: {"nodes": [1]}', {"nodes": [1]}),
        ("[1, 2] trailing", [1, 2]),
    ],
)
def test_first_json_object(reply, expected):
    assert json.loads(_first_json_object(reply)) == expected


@pytest.mark.parametrize("reply", ["no json here", '{"cut": '])
def test_first_json_object_leaves_other_text(reply):
    assert _first_json_object(reply) == reply


@pytest.mark.asyncio
@pytest.mark.parametrize("embedding_max, expected", [(8191, 2000), (512, 512)])
async def test_chunk_size_is_capped(monkeypatch, embedding_max, expected):
    vector = importlib.import_module("cognee.infrastructure.databases.vector")
    limits = importlib.import_module(
        "cognee.infrastructure.databases.vector.embeddings.input_limit"
    )
    engine = SimpleNamespace(embedding_engine=SimpleNamespace(max_completion_tokens=embedding_max))

    async def get_engine():
        return engine

    async def resolved(_engine):
        return None

    monkeypatch.setattr(vector, "get_vector_engine_async", get_engine)
    monkeypatch.setattr(limits, "resolve_input_limit", resolved)
    monkeypatch.setattr(utils, "get_llm_token_ceiling", lambda: 100_000)
    assert await utils.get_max_chunk_tokens() == expected
