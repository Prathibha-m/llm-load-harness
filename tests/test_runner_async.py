import asyncio

import pytest

from llm import LLM
from load_test import runner


class TrackingLLM:
    def __init__(self):
        self.calls = 0
        self.active = 0
        self.max_active = 0

    async def complete(self, system_prompt, question, temperature):
        self.calls += 1
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        await asyncio.sleep(0.001)
        self.active -= 1
        return LLM.SimpleResponse("answer", 2, 1)


@pytest.mark.asyncio
async def test_run_attempts_every_request_and_respects_concurrency(monkeypatch):
    provider = TrackingLLM()
    monkeypatch.setattr(runner, "_provider", lambda name: provider)

    results, duration = await runner._run("fake", 12, 3, 0.7)

    assert provider.calls == 12
    assert provider.max_active == 3
    assert len(results) == 12
    assert all(result.success for result in results)
    assert duration > 0


@pytest.mark.asyncio
async def test_send_records_status_aware_failure():
    class RateLimitedLLM:
        async def complete(self, system_prompt, question, temperature):
            error = RuntimeError("quota exhausted")
            error.code = 429
            raise error

    results = []

    await runner._send(
        RateLimitedLLM(), asyncio.Semaphore(1), "question", 4, 0.7, results
    )

    assert len(results) == 1
    assert not results[0].success
    assert results[0].question_index == 4
    assert results[0].error == "RuntimeError(429): quota exhausted"


@pytest.mark.asyncio
async def test_send_records_openai_status_code_failure():
    class RateLimitedLLM:
        async def complete(self, system_prompt, question, temperature):
            error = RuntimeError("too many requests")
            error.status_code = 429
            raise error

    results = []

    await runner._send(
        RateLimitedLLM(), asyncio.Semaphore(1), "question", 4, 0.7, results
    )

    assert results[0].error == "RuntimeError(429): too many requests"
