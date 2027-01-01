"""A reply that fails validation is not sent round the transient-error retry."""

from unittest.mock import AsyncMock, patch

import litellm
import pytest
from pydantic import BaseModel, ValidationError
from tenacity import wait_none

from cognee.infrastructure.llm.structured_output_framework.litellm_native.native_adapter import (
    NativeLiteLLMAdapter,
)

ADAPTER = "cognee.infrastructure.llm.structured_output_framework.litellm_native.native_adapter"


class Answer(BaseModel):
    text: str


def _response(content):
    return litellm.ModelResponse(
        choices=[{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}]
    )


@pytest.fixture(autouse=True)
def _short_retries(monkeypatch):
    retrying = NativeLiteLLMAdapter.acreate_structured_output.retry
    monkeypatch.setattr(retrying, "wait", wait_none())
    monkeypatch.setattr(retrying, "stop", lambda state: state.attempt_number >= 5)


async def _ask(completion, native_schema):
    adapter = NativeLiteLLMAdapter(api_key="k", model="openai/m", max_completion_tokens=100)
    with (
        patch("litellm.acompletion", completion),
        patch(f"{ADAPTER}._supports_native_schema", return_value=native_schema),
    ):
        return await adapter.acreate_structured_output("t", "s", Answer)


@pytest.mark.asyncio
@pytest.mark.parametrize(("native_schema", "calls"), [(False, 3), (True, 4)])
async def test_invalid_reply_gets_a_bounded_number_of_calls(native_schema, calls):
    completion = AsyncMock(return_value=_response('{"other": 1}'))

    with pytest.raises(ValidationError):
        await _ask(completion, native_schema)

    assert completion.await_count == calls


@pytest.mark.asyncio
async def test_connection_error_is_still_retried():
    error = litellm.exceptions.APIConnectionError(message="down", llm_provider="openai", model="m")
    completion = AsyncMock(side_effect=[error, error, _response('{"text": "ok"}')])

    assert (await _ask(completion, False)).text == "ok"
    assert completion.await_count == 3
