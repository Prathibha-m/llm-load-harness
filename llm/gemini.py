import os
from dataclasses import dataclass
from typing import Optional

import google.genai as genai
import httpx
from google.genai import types

from llm import LLM

# Per-request wall-clock ceiling. A hung connection otherwise holds a
# concurrency slot indefinitely; in a batch of thousands that silently
# throttles the whole run. Value is in milliseconds (google-genai convention).
_REQUEST_TIMEOUT_MS = 60_000
_DEFAULT_LOCATION = "us-central1"
_DEFAULT_MAX_CONNECTIONS = 100
_DEFAULT_PARALLELISM = 100


def _positive_int_from_env(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default

    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(
            f"{name} must be a positive integer; got {raw_value!r}."
        ) from exc

    if value <= 0:
        raise ValueError(f"{name} must be a positive integer; got {raw_value!r}.")
    return value


def _nonblank_from_env(name: str, default: str) -> str:
    value = os.getenv(name)
    if value is None:
        return default
    if not value.strip():
        raise ValueError(f"{name} must not be empty.")
    return value


def _thinking_budget_from_env(name: str) -> Optional[int]:
    """None when unset (model default). Otherwise an int per the Vertex
    contract: 0 disables thinking, -1 requests dynamic thinking, a positive
    value caps the thinking-token budget."""
    raw_value = os.getenv(name)
    if raw_value is None:
        return None

    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(
            f"{name} must be an integer >= -1; got {raw_value!r}."
        ) from exc

    if value < -1:
        raise ValueError(f"{name} must be an integer >= -1; got {raw_value!r}.")
    return value


class ModelDeclinedError(Exception):
    """The model returned a successful response that carries no text — e.g. a
    SAFETY/RECITATION block or a MAX_TOKENS cutoff (common for a reasoning model
    that spends its whole budget on thinking). This is a normal, billable model
    outcome, NOT an infrastructure failure; the load test tallies it under its
    own name so "model declined" stays distinct from a 503/timeout."""


@dataclass(frozen=True)
class GeminiConfig:
    """All env-derived knobs for the provider, read once in from_env(). Holding
    them in one object instead of scattered os.getenv() calls keeps __init__
    declarative and lets a test build a provider with an explicit config rather
    than patching os.environ."""
    project: str
    location: str = _DEFAULT_LOCATION
    max_connections: int = _DEFAULT_MAX_CONNECTIONS
    parallelism: int = _DEFAULT_PARALLELISM
    request_timeout_ms: int = _REQUEST_TIMEOUT_MS
    # None = model default. 0 disables thinking, -1 = dynamic, >0 caps the
    # budget — 2.5 Flash's main latency/cost lever (thinking dominates the
    # intrinsic p95 tail; see docs/LOAD_TEST_RESULTS.md §4).
    thinking_budget: Optional[int] = None

    @classmethod
    def from_env(cls) -> "GeminiConfig":
        project = os.getenv("GOOGLE_CLOUD_PROJECT")
        if not project:
            raise ValueError(
                "GOOGLE_CLOUD_PROJECT environment variable not set. "
                "Point this at the GCP project whose Vertex AI quota you want to use."
            )
        return cls(
            project=project,
            location=_nonblank_from_env(
                "GOOGLE_CLOUD_LOCATION", _DEFAULT_LOCATION
            ),
            max_connections=_positive_int_from_env(
                "GEMINI_MAX_CONNECTIONS", _DEFAULT_MAX_CONNECTIONS
            ),
            parallelism=_positive_int_from_env(
                "GEMINI_PARALLELISM", _DEFAULT_PARALLELISM
            ),
            thinking_budget=_thinking_budget_from_env("GEMINI_THINKING_BUDGET"),
        )


class Gemini(LLM):
    _MODEL = "gemini-2.5-flash"

    def __init__(self, config: Optional[GeminiConfig] = None):
        # Target the *Vertex* backend (not AI Studio) via the non-deprecated
        # google-genai SDK. This is Google's recommended replacement for the
        # removed `vertexai.generative_models` package: same backend, new SDK.
        # Auth is ADC / gcloud (GOOGLE_APPLICATION_CREDENTIALS or `gcloud auth`).
        # Env-derived knobs live in GeminiConfig; pass one to bypass the env.
        cfg = config if config is not None else GeminiConfig.from_env()
        self._cfg = cfg
        # Size the HTTP connection pool to the intended concurrency. The SDK
        # otherwise inherits httpx's defaults (100 max / 20 keep-alive), so only
        # 20 connections stay warm and everything beyond that pays a fresh TLS
        # handshake per request — which silently throttles a high-throughput
        # async deployment. Keep-alive is set equal to max_connections so a
        # sustained run reuses warm connections instead of reconnecting.
        limits = httpx.Limits(
            max_connections=cfg.max_connections,
            max_keepalive_connections=cfg.max_connections,
        )
        self._client = genai.Client(
            vertexai=True,
            project=cfg.project,
            location=cfg.location,
            http_options=types.HttpOptions(
                timeout=cfg.request_timeout_ms,
                async_client_args={"limits": limits},
                client_args={"limits": limits},
                # Retry transient server-side failures with exponential backoff +
                # jitter. Under load the interesting failures are 429 (quota) and
                # 503 (briefly unavailable); without this they become hard errors
                # and overstate the error rate, misplacing the throughput knee.
                # NOTE: this status list is *in addition* to the SDK's built-in
                # retry on httpx.TimeoutException/ConnectError, so a request that
                # hits the 60s per-attempt timeout is also retried — up to
                # `attempts` total tries (~3x60s + backoff, worst case). The 60s
                # ceiling bounds each attempt, not the total wall-clock
                # (see _REQUEST_TIMEOUT_MS).
                retry_options=types.HttpRetryOptions(
                    attempts=3,
                    initial_delay=1.0,
                    max_delay=8.0,
                    exp_base=2.0,
                    jitter=0.5,
                    http_status_codes=[429, 500, 502, 503, 504],
                ),
            ),
        )

    def parallelism(self) -> int:
        return self._cfg.parallelism

    async def complete(
        self, system_prompt: str, question: str, temperature: float
    ) -> LLM.SimpleResponse:
        # Use the SDK's NATIVE async client (client.aio). Concurrency is then
        # real event-loop I/O, bounded by the caller's semaphore and the
        # transport connection pool — NOT asyncio.to_thread, whose default
        # ThreadPoolExecutor (min(32, cpu+4) workers) would silently cap true
        # in-flight requests far below the requested concurrency and make a load
        # test measure its own thread pool instead of Vertex.
        config_kwargs = dict(
            temperature=temperature,
            system_instruction=system_prompt,
        )
        # Only set thinking_config when explicitly configured — omitting it
        # keeps the model's own default, which None is meant to preserve.
        if self._cfg.thinking_budget is not None:
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_budget=self._cfg.thinking_budget
            )
        response = await self._client.aio.models.generate_content(
            model=self._MODEL,
            contents=question,
            config=types.GenerateContentConfig(**config_kwargs),
        )

        # `response.text` is None when the model emits no text part — e.g. a
        # SAFETY/RECITATION block or a MAX_TOKENS cutoff. Surface the finish
        # reason instead of letting a None propagate downstream.
        text = response.text
        if text is None:
            finish = (
                response.candidates[0].finish_reason
                if response.candidates
                else "NO_CANDIDATES"
            )
            raise ModelDeclinedError(
                f"Gemini returned no text (finish_reason={finish})"
            )

        # usage_metadata itself can be absent on some responses, and the token
        # counts within it can be None; coalesce both so a successful answer is
        # never miscounted as a failure and batch aggregation never throws.
        # 2.5 Flash is a reasoning model — thinking tokens are billed but
        # reported separately in usage.thoughts_token_count, NOT in
        # candidates_token_count; surface them so cost accounting stays truthful.
        usage = response.usage_metadata
        return LLM.SimpleResponse(
            answer=text,
            input_tokens=(usage.prompt_token_count or 0) if usage else 0,
            output_tokens=(usage.candidates_token_count or 0) if usage else 0,
            thinking_tokens=(
                getattr(usage, "thoughts_token_count", None) or 0
            ) if usage else 0,
        )
