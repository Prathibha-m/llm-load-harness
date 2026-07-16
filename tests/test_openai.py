from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from llm.openai import OpenAIConfig, OpenAIModelDeclinedError, OpenAIResponses


def _openai(response, **config_overrides):
    create = AsyncMock(return_value=response)
    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    config = OpenAIConfig(
        model="gpt-5.3-codex",
        max_connections=12,
        parallelism=7,
        request_timeout_s=1.5,
        max_retries=0,
        **config_overrides,
    )
    return OpenAIResponses(config=config, client=client), create


@pytest.mark.asyncio
async def test_complete_maps_response_and_usage():
    response = SimpleNamespace(
        output_text="answer",
        usage=SimpleNamespace(
            input_tokens=11,
            output_tokens=5,
            output_tokens_details=SimpleNamespace(reasoning_tokens=9),
        ),
    )
    provider, create = _openai(
        response,
        reasoning_effort="high",
        max_output_tokens=512,
    )

    result = await provider.complete("system", "question", 0.4)

    assert result.answer == "answer"
    assert result.input_tokens == 11
    assert result.output_tokens == 5
    assert result.thinking_tokens == 9
    assert provider.parallelism() == 7
    assert create.await_args.kwargs == {
        "model": "gpt-5.3-codex",
        "input": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "question"},
        ],
        "temperature": 0.4,
        "reasoning": {"effort": "high"},
        "max_output_tokens": 512,
    }


@pytest.mark.asyncio
async def test_complete_omits_optional_request_fields_when_unset():
    response = SimpleNamespace(output_text="answer", usage=None)
    provider, create = _openai(response)

    result = await provider.complete("system", "question", 0.7)

    assert result.input_tokens == 0
    assert result.output_tokens == 0
    assert result.thinking_tokens == 0
    assert "reasoning" not in create.await_args.kwargs
    assert "max_output_tokens" not in create.await_args.kwargs


@pytest.mark.asyncio
async def test_complete_extracts_output_array_text_when_property_missing():
    response = {
        "output": [
            {
                "content": [
                    {"type": "output_text", "text": "part one"},
                    {"type": "refusal", "text": "ignored"},
                    {"type": "output_text", "text": " part two"},
                ],
            }
        ],
        "usage": {
            "input_tokens": 2,
            "output_tokens": 3,
            "output_tokens_details": {"reasoning_tokens": 4},
        },
    }
    provider, _ = _openai(response)

    result = await provider.complete("system", "question", 0.7)

    assert result.answer == "part one part two"
    assert result.input_tokens == 2
    assert result.output_tokens == 3
    assert result.thinking_tokens == 4


@pytest.mark.asyncio
async def test_missing_text_reports_status_and_reason():
    response = SimpleNamespace(
        output_text=None,
        output=[],
        status="incomplete",
        incomplete_details=SimpleNamespace(reason="max_output_tokens"),
        usage=None,
    )
    provider, _ = _openai(response)

    with pytest.raises(OpenAIModelDeclinedError, match="max_output_tokens"):
        await provider.complete("system", "question", 0.7)
