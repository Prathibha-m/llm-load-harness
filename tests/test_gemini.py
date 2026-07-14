from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from llm.gemini import Gemini, GeminiConfig, ModelDeclinedError


def _gemini(monkeypatch, response, thinking_budget=None):
    generate_content = AsyncMock(return_value=response)
    client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(generate_content=generate_content),
        )
    )
    client_factory = Mock(return_value=client)
    monkeypatch.setattr("llm.gemini.genai.Client", client_factory)
    provider = Gemini(
        GeminiConfig(
            project="test-project",
            location="europe-west4",
            max_connections=12,
            parallelism=7,
            request_timeout_ms=1234,
            thinking_budget=thinking_budget,
        )
    )
    return provider, client_factory, generate_content


@pytest.mark.asyncio
async def test_explicit_config_builds_client_and_maps_response(monkeypatch):
    response = SimpleNamespace(
        text="answer",
        usage_metadata=SimpleNamespace(
            prompt_token_count=11,
            candidates_token_count=5,
            thoughts_token_count=9,
        ),
    )
    provider, client_factory, generate_content = _gemini(monkeypatch, response)

    result = await provider.complete("system", "question", 0.4)

    assert result.answer == "answer"
    assert result.input_tokens == 11
    assert result.output_tokens == 5
    assert result.thinking_tokens == 9
    assert provider.parallelism() == 7
    client_kwargs = client_factory.call_args.kwargs
    assert client_kwargs["project"] == "test-project"
    assert client_kwargs["location"] == "europe-west4"
    http_options = client_kwargs["http_options"]
    assert http_options.timeout == 1234
    async_limits = http_options.async_client_args["limits"]
    sync_limits = http_options.client_args["limits"]
    assert async_limits.max_connections == 12
    assert async_limits.max_keepalive_connections == 12
    assert sync_limits is async_limits
    request_kwargs = generate_content.await_args.kwargs
    assert request_kwargs["model"] == "gemini-2.5-flash"
    assert request_kwargs["contents"] == "question"
    assert request_kwargs["config"].thinking_config is None


@pytest.mark.asyncio
@pytest.mark.parametrize("budget", [0, -1, 512])
async def test_thinking_budget_passed_through(monkeypatch, budget):
    response = SimpleNamespace(
        text="answer",
        usage_metadata=None,
    )
    provider, _, generate_content = _gemini(
        monkeypatch, response, thinking_budget=budget
    )

    await provider.complete("system", "question", 0.7)

    config = generate_content.await_args.kwargs["config"]
    assert config.thinking_config.thinking_budget == budget


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "usage, expected",
    [
        (None, (0, 0)),
        (SimpleNamespace(prompt_token_count=None, candidates_token_count=None), (0, 0)),
    ],
)
async def test_missing_usage_counts_as_zero(monkeypatch, usage, expected):
    provider, _, _ = _gemini(
        monkeypatch,
        SimpleNamespace(text="answer", usage_metadata=usage),
    )

    result = await provider.complete("system", "question", 0.7)

    assert (result.input_tokens, result.output_tokens) == expected


@pytest.mark.asyncio
async def test_missing_text_reports_finish_reason(monkeypatch):
    response = SimpleNamespace(
        text=None,
        candidates=[SimpleNamespace(finish_reason="SAFETY")],
        usage_metadata=None,
    )
    provider, _, _ = _gemini(monkeypatch, response)

    with pytest.raises(ModelDeclinedError, match="SAFETY"):
        await provider.complete("system", "question", 0.7)
