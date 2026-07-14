import pytest

from llm.gemini import GeminiConfig


def test_from_env_requires_project(monkeypatch):
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)

    with pytest.raises(ValueError, match="GOOGLE_CLOUD_PROJECT"):
        GeminiConfig.from_env()


def test_from_env_uses_defaults(monkeypatch):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
    monkeypatch.delenv("GEMINI_MAX_CONNECTIONS", raising=False)
    monkeypatch.delenv("GEMINI_PARALLELISM", raising=False)
    monkeypatch.delenv("GEMINI_THINKING_BUDGET", raising=False)

    config = GeminiConfig.from_env()

    assert config == GeminiConfig(project="test-project")
    assert config.thinking_budget is None


def test_from_env_parses_overrides(monkeypatch):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "europe-west4")
    monkeypatch.setenv("GEMINI_MAX_CONNECTIONS", "25")
    monkeypatch.setenv("GEMINI_PARALLELISM", "8")

    config = GeminiConfig.from_env()

    assert config.location == "europe-west4"
    assert config.max_connections == 25
    assert config.parallelism == 8


@pytest.mark.parametrize("value", ["", "   "])
def test_from_env_rejects_blank_location(monkeypatch, value):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", value)

    with pytest.raises(ValueError, match="GOOGLE_CLOUD_LOCATION must not be empty"):
        GeminiConfig.from_env()


@pytest.mark.parametrize("value", ["", "abc", "0", "-1"])
@pytest.mark.parametrize("name", ["GEMINI_MAX_CONNECTIONS", "GEMINI_PARALLELISM"])
def test_from_env_rejects_invalid_positive_integers(monkeypatch, name, value):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError, match=rf"{name} must be a positive integer"):
        GeminiConfig.from_env()


@pytest.mark.parametrize(
    "value, expected",
    [("0", 0), ("-1", -1), ("512", 512)],
)
def test_from_env_parses_thinking_budget(monkeypatch, value, expected):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    monkeypatch.setenv("GEMINI_THINKING_BUDGET", value)

    assert GeminiConfig.from_env().thinking_budget == expected


@pytest.mark.parametrize("value", ["", "abc", "-2", "1.5"])
def test_from_env_rejects_invalid_thinking_budget(monkeypatch, value):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    monkeypatch.setenv("GEMINI_THINKING_BUDGET", value)

    with pytest.raises(
        ValueError, match="GEMINI_THINKING_BUDGET must be an integer >= -1"
    ):
        GeminiConfig.from_env()
