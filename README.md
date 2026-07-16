# llm-load-harness

An async load-testing harness for LLM inference, with a production-grade
**Gemini 2.5 Flash on Vertex AI** provider plus an **OpenAI Responses API**
provider for GPT/Codex coding models. Built to answer one question with evidence
instead of vibes: *how much traffic can a single client actually push through
this model, and what breaks first?*

**Headline finding:** the first two throughput "ceilings" I measured were
artifacts of my own client, not Vertex — and finding that inverted the
conclusion. A phantom ~1.6 RPS plateau turned out to be `asyncio.to_thread`
running the sync SDK on a 14-worker default thread pool; a second stall at
~4.3 RPS was httpx's default 20 keep-alive connections forcing per-request TLS
handshakes. With a native async client and a pool sized to the load, the same
endpoint sustained **26+ RPS at concurrency 400 with zero errors and flat
latency** — and its real ceiling is still above that.

Full write-up, corrected data, and an adversarial review of my own results:
[`docs/LOAD_TEST_RESULTS.md`](docs/LOAD_TEST_RESULTS.md)

## Results at a glance

Closed-loop goodput, single client / region / project, 0% errors throughout:

| concurrency | goodput (RPS) | p50 (s) | p95 (s) |
|------------:|--------------:|--------:|--------:|
| 100         | 9.03          | 5.10    | 16.13   |
| 200         | 15.36         | 6.47    | 16.93   |
| 400         | 25.92         | 7.72    | 17.36   |

p50 stays in a 5–9s band across a 400× concurrency range — the latency tail
belongs to the workload (long generations + thinking budget), not to load.
Raw per-request data lives in [`docs/results/`](docs/results/).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT="your-gcp-project"

# Single run: 100 requests at concurrency 20
python -m load_test.runner --requests 100 --concurrency 20

# Sweep fixed concurrency levels [1, 5, 10, 25, 50, 100]
python -m load_test.runner --sweep --requests 100

# Converge on the breaking point: double concurrency until error rate exceeds
# --max-error-rate, then binary-search the bracket
python -m load_test.runner --adaptive --requests 100

# Persist raw per-request data
python -m load_test.runner --requests 200 --concurrency 50 --output results.json
```

Vertex setup details (auth, region, and the two knobs that matter):
[`docs/GEMINI_SETUP.md`](docs/GEMINI_SETUP.md)

OpenAI setup details, including Codex-model runs through the Responses API:
[`docs/OPENAI_SETUP.md`](docs/OPENAI_SETUP.md)

## Design notes

- **Native async client, never `to_thread`.** The provider contract requires a
  real coroutine; the harness's concurrency is event-loop I/O bounded only by
  an `asyncio.Semaphore` and the connection pool. This is the difference
  between load-testing Vertex and load-testing your own thread pool.
- **Connection pool is a first-class knob** (`GEMINI_MAX_CONNECTIONS`).
  Keep-alive is raised to match max connections; sizing it to the offered
  concurrency doubled measured throughput with no request-path change.
- **Adaptive knee search, not just fixed levels.** `--adaptive` brackets by
  doubling concurrency until a level turns unhealthy, then binary-searches the
  bracket — converging on the breaking point in O(log cap) probes where a
  fixed sweep only enumerates. Requests per probe scale with concurrency so an
  under-sampled level can't misdirect the bisection.
- **Goodput vs attempted throughput** are reported separately — they diverge
  exactly at a break point, where a single attempted-RPS figure hides collapse.
  Survivor-bias-free `attempted_latency` percentiles ride along for runs with
  failures.
- **Thinking tokens are accounted honestly.** 2.5 Flash bills reasoning tokens
  outside `candidates_token_count`; the harness reports thinking tok/s
  separately, and `GEMINI_THINKING_BUDGET` exposes the model's main
  latency/cost lever (0 disables, -1 dynamic, >0 caps).
- **Truthful error taxonomy.** HTTP status folded into error labels (429 quota
  vs 503 unavailable vs 400 bad request), model declines (`SAFETY`,
  `MAX_TOKENS`) kept distinct from infrastructure failures, and transient
  statuses retried with jittered exponential backoff.
- **Varied 3-tier prompt bank** (short factual / medium analytical / long
  generative) so response caching can't flatter the latency numbers.
- **Provider registry** (`--provider`) with lazy imports: adding a vendor means
  implementing the small `llm.LLM` contract and registering a name — no other
  provider's SDK required at import time.

## Layout

```
llm/            provider contract + Gemini/OpenAI implementations
load_test/      runner (sweeps, metrics, error taxonomy) + prompt bank
tests/          unit tests (mocked SDK — no network, no GCP project needed)
docs/           findings write-up, setup guide, raw results data
```

Run the tests with `pytest`.

## Roadmap

- Open-loop (steady arrival-rate) mode — the closed-loop drain can't show
  backlog divergence, which is the real production failure mode.
- `thinking_budget` 0-vs-default A/B: latency, p95 tail, and $/request delta.
- Run the adaptive knee search past concurrency 400 against live Vertex until
  the real knee appears; classify the failure mode (graceful queue vs shed).
- A second provider head-to-head through the same registry.
- 30–60 min soak for leaks and quota-refill behavior.

## Motivation

Vendor rate-limit docs tell you what you're *allowed* to push; they don't tell
you what your client can actually sustain, or what breaks first when you try.
I built this to answer that with evidence — and the headline finding above
(both initial "ceilings" were my own client, not the API) is exactly why the
measurement instrument has to be built and distrusted before the numbers mean
anything.
