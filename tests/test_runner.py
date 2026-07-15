import argparse
import json
import sys

import pytest

from load_test import runner
from load_test.runner import Result


def test_summarize_mixed_results():
    results = [
        Result(True, 0.1, input_tokens=10, output_tokens=4),
        Result(True, 0.3, input_tokens=20, output_tokens=6),
        Result(False, 0.2, error="ClientError(429): quota"),
        Result(False, 0.4, error="ClientError(429): quota"),
        Result(False, 0.5, error="ServerError(503): unavailable"),
    ]

    summary = runner.summarize(results, duration_s=2.0, concurrency=5)

    assert summary["success"] == 2
    assert summary["failure"] == 3
    assert summary["error_rate_pct"] == 60.0
    assert summary["goodput_rps"] == 1.0
    assert summary["throughput_rps"] == 2.5
    assert summary["latency"]["mean_s"] == 0.2
    assert summary["attempted_latency"]["p95_s"] == 0.5
    assert summary["tokens"]["total_input"] == 30
    assert summary["tokens"]["total_output"] == 10
    assert summary["errors"] == {"ClientError(429)": 2, "ServerError(503)": 1}
    assert type(summary["errors"]) is dict


def test_summarize_all_failures_has_empty_success_latency():
    summary = runner.summarize(
        [Result(False, 0.2, error="TimeoutError: timed out")],
        duration_s=1.0,
        concurrency=1,
    )

    assert summary["latency"] == {
        "mean_s": None,
        "p50_s": None,
        "p95_s": None,
        "p99_s": None,
        "min_s": None,
        "max_s": None,
    }
    assert summary["attempted_latency"]["p50_s"] == 0.2


def test_write_results_preserves_single_and_sweep_shapes(tmp_path):
    single_path = tmp_path / "single.json"
    sweep_path = tmp_path / "sweep.json"
    entry = {"summary": {"concurrency": 1}, "results": []}

    runner._write_results([entry], str(single_path))
    runner._write_results([entry, entry], str(sweep_path))

    assert isinstance(json.loads(single_path.read_text()), dict)
    assert isinstance(json.loads(sweep_path.read_text()), list)


@pytest.mark.parametrize(
    "arguments, message",
    [
        (["--requests", "0"], "--requests must be >= 1"),
        (["--concurrency", "0"], "--concurrency must be >= 1"),
        (["--temperature", "2.1"], "--temperature must be between"),
    ],
)
def test_parse_args_rejects_invalid_values(monkeypatch, capsys, arguments, message):
    monkeypatch.setattr(sys, "argv", ["runner", *arguments])

    with pytest.raises(SystemExit):
        runner._parse_args()

    assert message in capsys.readouterr().err


def test_run_level_uses_explicit_concurrency(monkeypatch):
    seen = []

    async def fake_run(provider, total, concurrency, temperature):
        seen.append(concurrency)
        return [Result(True, 0.1)], 1.0

    monkeypatch.setattr(runner, "_run", fake_run)
    monkeypatch.setattr(runner, "_print_summary", lambda summary: None)
    args = argparse.Namespace(
        provider="gemini",
        requests=1,
        concurrency=99,
        temperature=0.7,
        output=None,
    )

    summary, raw = runner._run_level(args, concurrency=5, total=1)

    assert seen == [5]
    assert summary["concurrency"] == 5
    assert raw is None
