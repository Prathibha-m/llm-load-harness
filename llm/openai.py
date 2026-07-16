import os
from dataclasses import dataclass
from typing import Any, Optional

import httpx

from llm import LLM

try:
    from openai import AsyncOpenAI
except ModuleNotFoundError:  # pragma: no cover - exercised via explicit client injection
    AsyncOpenAI = None

_DEFAULT_MODEL = "gpt-5.6"
_DEFAULT_MAX_CONNECTIONS = 100
_DEFAULT_PARALLELISM = 100
_DEFAULT_REQUEST_TIMEOUT_S = 60.0
_DEFAULT_MAX_RETRIES = 2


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


def _non_negative_int_from_env(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default

    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(
            f"{name} must be a non-negative integer; got {raw_value!r}."
        ) from exc

    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer; got {raw_value!r}.")
    return value


def _positive_float_from_env(name: str, default: float) -> float:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default

    try:
        value = float(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive number; got {raw_value!r}.") from exc

    if value <= 0:
        raise ValueError(f"{name} must be a positive number; got {raw_value!r}.")
    return value


def _optional_nonblank_from_env(name: str) -> Optional[str]:
    value = os.getenv(name)
    if value is None:
        return None
    if not value.strip():
        raise ValueError(f"{name} must not be empty.")
    return value


def _optional_positive_int_from_env(name: str) -> Optional[int]:
    raw_value = os.getenv(name)
    if raw_value is None:
        return None

    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(
            f"{name} must be a positive integer; got {raw_value!r}."
        ) from exc

    if value <= 0:
        raise ValueError(f"{name} must be a positive integer; got {raw_value!r}.")
    return value


def _attr(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _response_text(response: Any) -> Optional[str]:
    text = _attr(response, "output_text")
    if text:
        return text

    parts = []
    for item in _attr(response, "output", []) or []:
        for content in _attr(item, "content", []) or []:
            if _attr(content, "type") == "output_text":
                content_text = _attr(content, "text")
                if content_text:
                    parts.append(content_text)
    return "".join(parts) or None


class OpenAIModelDeclinedError(Exception):
    """The Responses API returned successfully but did not include output text."""


@dataclass(frozen=True)
class OpenAIConfig:
    """Env-derived knobs for OpenAI Responses API load tests.

    The SDK reads OPENAI_API_KEY itself; from_env() only checks that it exists so
    failed auth does not show up as a whole sweep of avoidable request failures.
    """

    model: str = _DEFAULT_MODEL
    max_connections: int = _DEFAULT_MAX_CONNECTIONS
    parallelism: int = _DEFAULT_PARALLELISM
    request_timeout_s: float = _DEFAULT_REQUEST_TIMEOUT_S
    max_retries: int = _DEFAULT_MAX_RETRIES
    reasoning_effort: Optional[str] = None
    max_output_tokens: Optional[int] = None

    @classmethod
    def from_env(cls) -> "OpenAIConfig":
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError(
                "OPENAI_API_KEY environment variable not set. "
                "Create an OpenAI API key and export it before running the provider."
            )
        return cls(
            model=_optional_nonblank_from_env("OPENAI_MODEL") or _DEFAULT_MODEL,
            max_connections=_positive_int_from_env(
                "OPENAI_MAX_CONNECTIONS", _DEFAULT_MAX_CONNECTIONS
            ),
            parallelism=_positive_int_from_env(
                "OPENAI_PARALLELISM", _DEFAULT_PARALLELISM
            ),
            request_timeout_s=_positive_float_from_env(
                "OPENAI_REQUEST_TIMEOUT_S", _DEFAULT_REQUEST_TIMEOUT_S
            ),
            max_retries=_non_negative_int_from_env(
                "OPENAI_MAX_RETRIES", _DEFAULT_MAX_RETRIES
            ),
            reasoning_effort=_optional_nonblank_from_env("OPENAI_REASONING_EFFORT"),
            max_output_tokens=_optional_positive_int_from_env(
                "OPENAI_MAX_OUTPUT_TOKENS"
            ),
        )


class OpenAIResponses(LLM):
    """OpenAI Responses API provider.

    Use OPENAI_MODEL=gpt-5.3-codex to exercise the Codex-specialized model, or
    leave it unset to use the current general-purpose coding default.
    """

    def __init__(
        self,
        config: Optional[OpenAIConfig] = None,
        client: Optional[Any] = None,
    ):
        cfg = config if config is not None else OpenAIConfig.from_env()
        self._cfg = cfg
        self._http_client = None

        if client is not None:
            self._client = client
            return

        if AsyncOpenAI is None:
            raise ImportError(
                "openai package is not installed. Run `pip install -r requirements.txt`."
            )

        limits = httpx.Limits(
            max_connections=cfg.max_connections,
            max_keepalive_connections=cfg.max_connections,
        )
        self._http_client = httpx.AsyncClient(
            limits=limits,
            timeout=cfg.request_timeout_s,
        )
        self._client = AsyncOpenAI(
            timeout=cfg.request_timeout_s,
            max_retries=cfg.max_retries,
            http_client=self._http_client,
        )

    def parallelism(self) -> int:
        return self._cfg.parallelism

    async def complete(
        self, system_prompt: str, question: str, temperature: float
    ) -> LLM.SimpleResponse:
        request = {
            "model": self._cfg.model,
            "input": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": question,
                },
            ],
            "temperature": temperature,
        }
        if self._cfg.reasoning_effort is not None:
            request["reasoning"] = {"effort": self._cfg.reasoning_effort}
        if self._cfg.max_output_tokens is not None:
            request["max_output_tokens"] = self._cfg.max_output_tokens

        response = await self._client.responses.create(**request)
        text = _response_text(response)
        if text is None:
            status = _attr(response, "status", "unknown")
            incomplete = _attr(response, "incomplete_details")
            reason = _attr(incomplete, "reason", None) if incomplete else None
            suffix = f", reason={reason}" if reason else ""
            raise OpenAIModelDeclinedError(
                f"OpenAI returned no text (status={status}{suffix})"
            )

        usage = _attr(response, "usage")
        output_details = _attr(usage, "output_tokens_details") if usage else None
        return LLM.SimpleResponse(
            answer=text,
            input_tokens=(_attr(usage, "input_tokens", 0) or 0) if usage else 0,
            output_tokens=(_attr(usage, "output_tokens", 0) or 0) if usage else 0,
            thinking_tokens=(
                _attr(output_details, "reasoning_tokens", 0) or 0
            ) if output_details else 0,
        )

    async def aclose(self) -> None:
        if self._http_client is not None:
            await self._http_client.aclose()
