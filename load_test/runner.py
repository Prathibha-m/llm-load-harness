"""
Usage (from repo root):

  # Single run: 100 requests at concurrency 20
  python -m load_test.runner --requests 100 --concurrency 20

  # Sweep fixed concurrency levels to see the shape of the curve
  python -m load_test.runner --requests 50 --sweep

  # Converge on the breaking point: double concurrency until unhealthy,
  # then binary-search the bracket
  python -m load_test.runner --requests 100 --adaptive

  # Save raw per-request data for post-analysis
  python -m load_test.runner --requests 200 --concurrency 50 --output results.json
"""

import argparse
import asyncio
import json
import math
import statistics
import time
from collections import Counter
from dataclasses import asdict, dataclass
from typing import List, Optional

from llm import LLM
from load_test.workload import QUESTIONS, SYSTEM_PROMPT

SWEEP_LEVELS = [1, 5, 10, 25, 50, 100]

# Provider names only. The class is imported lazily in _provider() so running
# one provider never requires another's SDK to be installed. To add a provider:
# implement the llm.LLM contract, then register its name here.
PROVIDERS = ("gemini", "openai")


def _provider(name: str) -> LLM:
    if name == "gemini":
        from llm.gemini import Gemini
        return Gemini()
    if name == "openai":
        from llm.openai import OpenAIResponses
        return OpenAIResponses()
    raise ValueError(f"unknown provider: {name!r}")


class KneeSearch:
    """Bracket-then-binary-search for the concurrency where the provider stops
    being healthy. A fixed sweep enumerates levels and shows the curve's shape;
    this instead *converges* on the breaking point in O(log cap) probes:
    double from `start` until a probe is unhealthy (or `cap` is reached), then
    binary-search the (highest-healthy, lowest-unhealthy] bracket until it is
    within `resolution` (relative to the unhealthy edge).

    Pure decision logic — the caller runs the probe and reports back via
    observe(), so this is unit-testable without a provider. Assumes health is
    monotone in concurrency; a flaky level can mislead any bisection, which is
    why the caller should give each probe enough requests to be trustworthy."""

    def __init__(self, start: int, cap: int, resolution: float = 0.1):
        if start < 1:
            raise ValueError(f"start must be >= 1; got {start}")
        if cap < start:
            raise ValueError(f"cap must be >= start; got cap={cap}, start={start}")
        self.lo: Optional[int] = None   # highest concurrency observed healthy
        self.hi: Optional[int] = None   # lowest concurrency observed unhealthy
        self._next: Optional[int] = start
        self._cap = cap
        self._resolution = resolution

    def next_probe(self) -> Optional[int]:
        """Concurrency to probe next, or None when the search is finished."""
        return self._next

    def observe(self, concurrency: int, healthy: bool) -> None:
        if healthy:
            self.lo = concurrency if self.lo is None else max(self.lo, concurrency)
        else:
            self.hi = concurrency if self.hi is None else min(self.hi, concurrency)
        self._next = self._plan()

    def _plan(self) -> Optional[int]:
        if self.hi is None:
            # Bracketing: everything so far is healthy. Double until cap.
            if self.lo >= self._cap:
                return None  # healthy at cap — no breaking point found
            return min(self.lo * 2, self._cap)
        # Binary search. lo may still be None when even the first probe was
        # unhealthy — the knee is below `start`, so search down toward 1.
        lo = self.lo or 0
        if self.hi - lo <= max(1, math.ceil(self._resolution * self.hi)):
            return None  # bracket is tight enough
        return (lo + self.hi) // 2


@dataclass
class Result:
    success: bool
    latency_s: float
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    error: str = ""
    question_index: int = 0


async def _send(
    llm: LLM,
    sem: asyncio.Semaphore,
    question: str,
    q_idx: int,
    temperature: float,
    out: List[Result],
) -> None:
    async with sem:
        t0 = time.perf_counter()
        try:
            resp = await llm.complete(SYSTEM_PROMPT, question, temperature)
            out.append(Result(
                success=True,
                latency_s=time.perf_counter() - t0,
                input_tokens=resp.input_tokens,
                output_tokens=resp.output_tokens,
                thinking_tokens=resp.thinking_tokens,
                question_index=q_idx,
            ))
        except Exception as exc:
            # The summary buckets failures by the text before the first ':' (see
            # summarize). Fold the HTTP status into that label so an overload run
            # separates 429 (quota) from 503 (unavailable) from 400 (bad request)
            # instead of lumping every 4xx under "ClientError". google-genai's
            # APIError subclasses carry .code (the status); timeouts and
            # ModelDeclinedError have none and fall back to the class name alone.
            code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
            label = type(exc).__name__ + (f"({code})" if code is not None else "")
            out.append(Result(
                success=False,
                latency_s=time.perf_counter() - t0,
                error=f"{label}: {str(exc)[:300]}",
                question_index=q_idx,
            ))


async def _run(
    provider: str, total: int, concurrency: int, temperature: float
) -> tuple[List[Result], float]:
    llm = _provider(provider)
    sem = asyncio.Semaphore(concurrency)
    results: List[Result] = []

    t0 = time.perf_counter()
    await asyncio.gather(*[
        _send(llm, sem, QUESTIONS[i % len(QUESTIONS)], i % len(QUESTIONS), temperature, results)
        for i in range(total)
    ])
    duration_s = time.perf_counter() - t0
    close = getattr(llm, "aclose", None)
    if close is not None:
        await close()
    return results, duration_s


def _percentile(sorted_vals: List[float], p: int) -> Optional[float]:
    if not sorted_vals:
        return None
    idx = min(int(len(sorted_vals) * p / 100), len(sorted_vals) - 1)
    return round(sorted_vals[idx], 3)


def _fmt_pct(v: Optional[float]) -> str:
    """Right-align a percentile for the sweep table; show '—' when a level had
    zero successes (its percentiles are None) instead of crashing the whole
    table on a None format spec."""
    return f"{'—' if v is None else v:>7}"


def summarize(results: List[Result], duration_s: float, concurrency: int) -> dict:
    ok = [r for r in results if r.success]
    bad = [r for r in results if not r.success]
    latencies = sorted(r.latency_s for r in ok)
    # Success-only percentiles suffer survivor bias at a break point: a
    # ReadTimeout lands at the 60s ceiling and a shed 429 may return fast, so
    # dropping failures from the tail makes a collapsing run look *better*.
    # Track latency over all attempted requests too (failures at their measured
    # latency). The two coincide at 0 errors and diverge exactly when it matters.
    attempted_latencies = sorted(r.latency_s for r in results)

    # Tally failures by label (text before the first ':' — see _send, which folds
    # the HTTP status into that prefix). dict(Counter(...)), not a bare Counter, so
    # the summary keeps a plain-dict repr/JSON shape and first-seen key order.
    error_counts = dict(Counter(r.error.split(":")[0] for r in bad))

    total_in = sum(r.input_tokens for r in ok)
    total_out = sum(r.output_tokens for r in ok)
    total_think = sum(r.thinking_tokens for r in ok)

    return {
        "concurrency": concurrency,
        "total": len(results),
        "success": len(ok),
        "failure": len(bad),
        "error_rate_pct": round(100 * len(bad) / len(results), 2) if results else 0,
        "duration_s": round(duration_s, 2),
        # throughput_rps = attempted (incl. failures); goodput_rps = successes
        # only. They diverge at the break point — where attempted RPS stays flat
        # while goodput collapses — which a single attempted figure would hide.
        "throughput_rps": round(len(results) / duration_s, 2),
        "goodput_rps": round(len(ok) / duration_s, 2),
        # `latency` is successes-only (what a served prompt experienced);
        # `attempted_latency` includes failures (the survivor-bias-free tail).
        "latency": {
            "mean_s": round(statistics.mean(latencies), 3) if latencies else None,
            "p50_s": _percentile(latencies, 50),
            "p95_s": _percentile(latencies, 95),
            "p99_s": _percentile(latencies, 99),
            "min_s": round(min(latencies), 3) if latencies else None,
            "max_s": round(max(latencies), 3) if latencies else None,
        },
        "attempted_latency": {
            "p50_s": _percentile(attempted_latencies, 50),
            "p95_s": _percentile(attempted_latencies, 95),
            "p99_s": _percentile(attempted_latencies, 99),
        },
        "tokens": {
            "total_input": total_in,
            "total_output": total_out,
            # Thinking tokens are billed but excluded from output_per_s; kept
            # separate so generation cost is never understated by answer-only
            # throughput (2.5 Flash reports them in thoughts_token_count).
            "total_thinking": total_think,
            "input_per_s": round(total_in / duration_s, 1),
            "output_per_s": round(total_out / duration_s, 1),
            "thinking_per_s": round(total_think / duration_s, 1),
        },
        "errors": error_counts,
    }


def _print_summary(s: dict) -> None:
    L = s["latency"]
    T = s["tokens"]
    print(f"\n{'─'*58}")
    print(f"  concurrency={s['concurrency']}   {s['success']}/{s['total']} ok   {s['error_rate_pct']}% errors")
    print(f"  duration={s['duration_s']}s   goodput={s['goodput_rps']} rps   (attempted={s['throughput_rps']} rps)")
    print(f"  latency  mean={L['mean_s']}s  p50={L['p50_s']}s  p95={L['p95_s']}s  p99={L['p99_s']}s")
    if s["failure"]:
        A = s["attempted_latency"]
        print(f"  attempted (incl. {s['failure']} fail)  p50={A['p50_s']}s  p95={A['p95_s']}s  p99={A['p99_s']}s")
    print(f"  tokens/s {T['input_per_s']} in / {T['output_per_s']} out / {T['thinking_per_s']} think (billed, not in out)")
    if s["errors"]:
        print(f"  errors   {s['errors']}")
    print(f"{'─'*58}")


def _print_sweep_table(summaries: List[dict], provider: str) -> None:
    print(f"\n{'='*75}")
    print(f"  Sweep summary — {provider}")
    print(f"{'='*75}")
    print(f"  {'conc':>6}  {'gp/s':>7}  {'p50':>7}  {'p95':>7}  {'p99':>7}  {'err%':>6}  errors  (gp/s = goodput, successes only)")
    print(f"  {'─'*6}  {'─'*7}  {'─'*7}  {'─'*7}  {'─'*7}  {'─'*6}  {'─'*20}")
    for s in summaries:
        L = s["latency"]
        errs = ", ".join(f"{k}×{v}" for k, v in s["errors"].items()) or "—"
        print(
            f"  {s['concurrency']:>6}  {s['goodput_rps']:>7}  "
            f"{_fmt_pct(L['p50_s'])}  {_fmt_pct(L['p95_s'])}  {_fmt_pct(L['p99_s'])}  "
            f"{s['error_rate_pct']:>5}%  {errs}"
        )
    print(f"{'='*75}\n")


def _write_results(all_raw: List[dict], path: str) -> None:
    """Persist raw per-request data. Called *before* the sweep table prints: the
    data is expensive to collect and the table is just a view of it, so a
    formatting error in the table must not discard a whole run's results.

    Output shape: a JSON array when there's more than one entry (a --sweep — one
    object per concurrency level) and a single bare object for a one-shot run.
    The flip is intentional: it keeps each one-shot file byte-comparable with the
    committed docs/results/ceiling/conc*.json examples (objects), while a sweep
    stays a list. Consumers should branch on isinstance(data, list)."""
    with open(path, "w") as f:
        json.dump(all_raw if len(all_raw) > 1 else all_raw[0], f, indent=2)
    print(f"Results written → {path}")


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Load test an LLM provider")
    ap.add_argument("--provider", choices=sorted(PROVIDERS), default="gemini",
                    help="Which LLM provider to test (default: gemini)")
    ap.add_argument("--requests", type=int, default=100,
                    help="Total requests per run (default: 100)")
    ap.add_argument("--concurrency", type=int, default=10,
                    help="Max concurrent requests (default: 10)")
    ap.add_argument("--temperature", type=float, default=0.7,
                    help="Generation temperature (default: 0.7)")
    ap.add_argument("--sweep", action="store_true",
                    help=f"Run at concurrency levels {SWEEP_LEVELS} and print comparison table")
    ap.add_argument("--adaptive", action="store_true",
                    help="Converge on the breaking point instead of enumerating levels: "
                         "double concurrency from --concurrency until a level exceeds "
                         "--max-error-rate (or hits --max-concurrency), then binary-search "
                         "the bracket")
    ap.add_argument("--max-concurrency", type=int, default=1024,
                    help="Adaptive mode: stop bracketing at this concurrency (default: 1024)")
    ap.add_argument("--max-error-rate", type=float, default=1.0,
                    help="Adaptive mode: a level is unhealthy above this error %% (default: 1.0)")
    ap.add_argument("--output", type=str,
                    help="Write full JSON results here "
                         "(a JSON array for --sweep/--adaptive, a single object otherwise)")
    args = ap.parse_args()

    # Reject degenerate inputs up front: --requests 0 would print a fake
    # all-zero summary, and --concurrency 0 makes Semaphore(0) block forever.
    if args.requests < 1:
        ap.error("--requests must be >= 1")
    if not args.sweep and args.concurrency < 1:
        ap.error("--concurrency must be >= 1")
    if not 0.0 <= args.temperature <= 2.0:
        ap.error("--temperature must be between 0.0 and 2.0")
    if args.sweep and args.adaptive:
        ap.error("--sweep and --adaptive are mutually exclusive")
    if args.adaptive:
        if args.max_concurrency < args.concurrency:
            ap.error("--max-concurrency must be >= --concurrency (the starting probe)")
        if not 0.0 <= args.max_error_rate <= 100.0:
            ap.error("--max-error-rate must be between 0 and 100")
    return args


def _run_level(
    args: argparse.Namespace, concurrency: int, total: int
) -> tuple[dict, Optional[dict]]:
    """Run one concurrency level end-to-end: execute, summarize, print. Returns
    (summary, raw); raw is the per-request payload only when --output is set, so
    we don't pay asdict() over thousands of results when nothing will read it."""
    print(f"\nRunning {total} requests @ concurrency={concurrency} …")
    results, duration = asyncio.run(_run(args.provider, total, concurrency, args.temperature))
    summary = summarize(results, duration, concurrency)
    _print_summary(summary)
    raw = {"summary": summary, "results": [asdict(r) for r in results]} if args.output else None
    return summary, raw


def _print_knee_verdict(search: KneeSearch, max_error_rate: float) -> None:
    print(f"\n{'='*75}")
    if search.hi is None:
        print(f"  No breaking point found: healthy (≤{max_error_rate}% errors) up to "
              f"concurrency {search.lo}. Raise --max-concurrency to push further.")
    elif search.lo is None:
        print(f"  Unhealthy at the lowest probe: concurrency {search.hi} already "
              f"exceeds {max_error_rate}% errors.")
    else:
        print(f"  Breaking point bracketed: healthy at concurrency {search.lo}, "
              f"unhealthy at {search.hi} (>{max_error_rate}% errors).")
    print(f"{'='*75}\n")


def main() -> None:
    args = _parse_args()

    summaries: List[dict] = []
    all_raw: List[dict] = []

    def run_and_record(level: int, total: int) -> dict:
        summary, raw = _run_level(args, level, total)
        summaries.append(summary)
        if raw is not None:
            all_raw.append(raw)
        return summary

    search: Optional[KneeSearch] = None
    if args.adaptive:
        search = KneeSearch(start=args.concurrency, cap=args.max_concurrency)
        while (level := search.next_probe()) is not None:
            # An under-sampled probe lies: a level needs ≥ ~2 waves of work to
            # warm the pool and produce a trustworthy error rate, and a wrong
            # health verdict misdirects the whole bisection. Scale N with the
            # probe; --requests is the floor.
            summary = run_and_record(level, max(args.requests, 2 * level))
            search.observe(level, summary["error_rate_pct"] <= args.max_error_rate)
    else:
        # A single run is just a one-level sweep; unify so the loop body lives
        # once. (In sweep mode --concurrency is ignored — full ladder always.)
        levels = SWEEP_LEVELS if args.sweep else [args.concurrency]
        for level in levels:
            run_and_record(level, args.requests)

    # Persist before the table so a formatting error can't discard the data.
    if args.output:
        _write_results(all_raw, args.output)
    if args.sweep or args.adaptive:
        _print_sweep_table(summaries, args.provider)
    if search is not None:
        _print_knee_verdict(search, args.max_error_rate)


if __name__ == "__main__":
    main()
