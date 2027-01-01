"""A reply that echoes the schema must not pass as an empty knowledge graph."""

import json
from unittest.mock import AsyncMock, patch

import litellm
import pytest
from instructor.core import InstructorRetryException
from pydantic import ValidationError
from tenacity import wait_none

from cognee.infrastructure.llm.structured_output_framework.litellm_instructor.llm.generic_llm_api.adapter import (
    GenericAPIAdapter,
)
from cognee.infrastructure.llm.structured_output_framework.litellm_native.native_adapter import (
    NativeLiteLLMAdapter,
)
from cognee.shared.data_models import KnowledgeGraph

SCHEMA_ECHO = json.dumps(KnowledgeGraph.model_json_schema())


@pytest.mark.parametrize("reply", [SCHEMA_ECHO, "{}", '{"graph": {"nodes": []}}'])
def test_reply_without_nodes_and_edges_is_rejected(reply):
    with pytest.raises(ValidationError, match="neither 'nodes' nor 'edges'"):
        KnowledgeGraph.model_validate_json(reply)


@pytest.mark.parametrize("reply", ['{"nodes": [], "edges": []}', '{"nodes": []}'])
def test_empty_graph_is_still_valid(reply):
    graph = KnowledgeGraph.model_validate_json(reply)
    assert graph.nodes == [] and graph.edges == []


def test_empty_graph_built_in_code_is_still_valid():
    assert KnowledgeGraph().nodes == []


def _reply(content):
    return litellm.ModelResponse(
        choices=[{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}]
    )


async def _extract(completion):
    with patch("litellm.acompletion", completion):
        adapter = GenericAPIAdapter(
            api_key="test",
            model="openai/test",
            max_completion_tokens=100,
            name="test",
            endpoint="http://localhost:1",
            instructor_mode="json_schema_mode",
        )
        return await adapter.acreate_structured_output("text", "prompt", KnowledgeGraph)


@pytest.mark.asyncio
async def test_schema_echo_is_retried_and_then_fails(monkeypatch):
    # Keep the two attempts of the real policy floor, without its waits.
    retrying = GenericAPIAdapter.acreate_structured_output.retry
    monkeypatch.setattr(retrying, "wait", wait_none())
    monkeypatch.setattr(retrying, "stop", lambda state: state.attempt_number >= 2)
    completion = AsyncMock(side_effect=lambda *args, **kwargs: _reply(SCHEMA_ECHO))

    with pytest.raises(InstructorRetryException, match="neither 'nodes' nor 'edges'"):
        await _extract(completion)

    # Both the instructor retry and the adapter retry asked again.
    assert completion.await_count == 2 * GenericAPIAdapter.MAX_RETRIES


@pytest.mark.asyncio
async def test_retry_can_recover_from_a_schema_echo():
    completion = AsyncMock(side_effect=[_reply(SCHEMA_ECHO), _reply('{"nodes": [], "edges": []}')])

    graph = await _extract(completion)

    assert graph.nodes == []
    assert completion.await_count == 2


async def _extract_native(completion):
    """The default framework on a custom endpoint: schema in the prompt."""
    with (
        patch("litellm.acompletion", completion),
        patch("litellm.supports_response_schema", return_value=False),
    ):
        adapter = NativeLiteLLMAdapter(
            api_key="test", model="openai/test", max_completion_tokens=100
        )
        return await adapter.acreate_structured_output("text", "prompt", KnowledgeGraph)


@pytest.mark.asyncio
async def test_native_schema_echo_is_retried_with_the_reason_and_then_fails(monkeypatch):
    retrying = NativeLiteLLMAdapter.acreate_structured_output.retry
    monkeypatch.setattr(retrying, "wait", wait_none())
    monkeypatch.setattr(retrying, "stop", lambda state: state.attempt_number >= 2)
    completion = AsyncMock(side_effect=lambda *args, **kwargs: _reply(SCHEMA_ECHO))

    with pytest.raises(ValidationError, match="neither 'nodes' nor 'edges'"):
        await _extract_native(completion)

    # Three self-correcting calls; the transient-error retry does not repeat them.
    assert completion.await_count == 3
    second_call = completion.await_args_list[1].kwargs["messages"][1]["content"]
    assert "neither 'nodes' nor 'edges'" in second_call
