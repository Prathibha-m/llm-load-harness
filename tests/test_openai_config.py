import pytest

from llm.openai import OpenAIConfig


def test_from_env_requires_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        OpenAIConfig.from_env()


def test_from_env_uses_defaults(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    for name in [
        "OPENAI_MODEL",
        "OPENAI_MAX_CONNECTIONS",
        "OPENAI_PARALLELISM",
        "OPENAI_REQUEST_TIMEOUT_S",
        "OPENAI_MAX_RETRIES",
        "OPENAI_REASONING_EFFORT",
        "OPENAI_MAX_OUTPUT_TOKENS",
    ]:
        monkeypatch.delenv(name, raising=False)

    assert OpenAIConfig.from_env() == OpenAIConfig()


def test_from_env_parses_overrides(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-5.3-codex")
    monkeypatch.setenv("OPENAI_MAX_CONNECTIONS", "25")
    monkeypatch.setenv("OPENAI_PARALLELISM", "8")
    monkeypatch.setenv("OPENAI_REQUEST_TIMEOUT_S", "12.5")
    monkeypatch.setenv("OPENAI_MAX_RETRIES", "4")
    monkeypatch.setenv("OPENAI_REASONING_EFFORT", "high")
    monkeypatch.setenv("OPENAI_MAX_OUTPUT_TOKENS", "512")

    config = OpenAIConfig.from_env()

    assert config.model == "gpt-5.3-codex"
    assert config.max_connections == 25
    assert config.parallelism == 8
    assert config.request_timeout_s == 12.5
    assert config.max_retries == 4
    assert config.reasoning_effort == "high"
    assert config.max_output_tokens == 512


@pytest.mark.parametrize("name", ["OPENAI_MODEL", "OPENAI_REASONING_EFFORT"])
@pytest.mark.parametrize("value", ["", "   "])
def test_from_env_rejects_blank_strings(monkeypatch, name, value):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError, match=rf"{name} must not be empty"):
        OpenAIConfig.from_env()


@pytest.mark.parametrize("value", ["", "abc", "0", "-1"])
@pytest.mark.parametrize("name", ["OPENAI_MAX_CONNECTIONS", "OPENAI_PARALLELISM"])
def test_from_env_rejects_invalid_positive_integers(monkeypatch, name, value):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError, match=rf"{name} must be a positive integer"):
        OpenAIConfig.from_env()


@pytest.mark.parametrize("value", ["", "abc", "0", "-1"])
def test_from_env_rejects_invalid_timeout(monkeypatch, value):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_REQUEST_TIMEOUT_S", value)

    with pytest.raises(ValueError, match="OPENAI_REQUEST_TIMEOUT_S must be a positive"):
        OpenAIConfig.from_env()


@pytest.mark.parametrize("value", ["", "abc", "-1"])
def test_from_env_rejects_invalid_retries(monkeypatch, value):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_MAX_RETRIES", value)

    with pytest.raises(
        ValueError, match="OPENAI_MAX_RETRIES must be a non-negative integer"
    ):
        OpenAIConfig.from_env()


@pytest.mark.parametrize("value", ["", "abc", "0", "-1"])
def test_from_env_rejects_invalid_max_output_tokens(monkeypatch, value):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_MAX_OUTPUT_TOKENS", value)

    with pytest.raises(
        ValueError, match="OPENAI_MAX_OUTPUT_TOKENS must be a positive integer"
    ):
        OpenAIConfig.from_env()
