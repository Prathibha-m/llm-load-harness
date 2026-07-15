# Gemini 2.5 Flash — Load Test Findings

Full findings from load-testing Gemini 2.5 Flash on Vertex AI: behavior under
load, model-specific findings, decisions/tradeoffs, and what I'd want before
signing off on this path for production.

> **Honesty note up front:** these numbers characterize the *client + Vertex*
> path end-to-end. The most important lesson from this exercise is that the first
> two "ceilings" we measured were **artifacts of the client, not Vertex** — and
> finding that took deliberately attacking our own results (see §6). The numbers
> below are from the corrected harness; the headline is that a single
> client/region/project reached burst/closed-loop goodput above the target.
> Sustained open-loop capacity is still unmeasured.
>
> **Supersedes two earlier invalid runs.** (1) An AI-Studio backend run at
> N=20/level — wrong backend, sample too small. (2) A Vertex run that drove the
> sync SDK through `asyncio.to_thread`, whose default 14-worker thread pool
> capped real in-flight requests and produced a phantom **"~1.6 RPS soft
> ceiling."** Both are retracted. The valid data here uses the SDK's **native
> async client** with a connection pool sized to the offered concurrency.

---

## 1. Workload & method

- **Provider:** Gemini 2.5 Flash on **Vertex AI** (`us-central1`), via the
  non-deprecated **`google-genai`** SDK pointed at the Vertex backend
  (`genai.Client(vertexai=True, …)`). Auth is ADC/gcloud.
- **Harness:** `load_test/runner.py` — `asyncio.Semaphore` for a hard
  concurrency cap; all requests enqueued upfront via `asyncio.gather()`. The
  call uses the SDK's **native async client** (`client.aio.models
  .generate_content`) — real event-loop I/O, **not** `asyncio.to_thread`. (The
  thread-pool version is what produced the retracted 1.6 RPS ceiling: asyncio's
  default `ThreadPoolExecutor` is `min(32, cpu+4)` = 14 workers here, so only
  ~14 requests ever executed regardless of the requested concurrency.)
- **Connection pool:** the provider sizes **both** `httpx` limits (max and
  keep-alive) from `GEMINI_MAX_CONNECTIONS`, **default 100**. The raw SDK instead
  inherits httpx's `100 max / 20 keep-alive`, and those 20 warm connections were a
  *second* hidden ceiling (§3) — the reason the provider raises keep-alive to match
  max. The default-pool sweep below records that pre-sizing SDK behavior; see the
  "Runs" note on reproducing it on the current code.
- **Workload:** 15 prompts cycled across three tiers (short factual, medium
  analytical, long generative) to avoid cache-skewed latency. `temperature=0.7`,
  shared system prompt.
- **Runs:**
  - **Default-pool sweep** — 100 req at each of concurrency `[1, 5, 10, 25, 50,
    100]` against the raw SDK pool (`100 max / 20 keep-alive`). A *historical
    baseline*: the run that exposed the 20-keep-alive ceiling (§3), not the
    provider's current default (now 100). The single `GEMINI_MAX_CONNECTIONS` knob
    sets both limits equal, so it can't re-express `100/20` exactly — these rows
    aren't bit-reproducible on current code; `GEMINI_MAX_CONNECTIONS=20` gives a
    tighter `20/20` cap that exhibits the same ceiling.
  - **Warm-pool probe** — concurrency `100 / 200 / 400` at `N = 300 / 400 / 600`
    (N ≥ 1.5–3× concurrency so the pool warms past the ramp), `GEMINI_MAX_CONNECTIONS=500`.
  - Per-request 60s timeout throughout.
- **Commands:**
  ```
  # Default-pool sweep — historical baseline (raw SDK 100 max / 20 keep-alive).
  # Current code defaults the pool to 100; pin =20 to re-show the ceiling
  # (a tighter 20/20 cap — see the "Runs" note above). Writes to a scratch path,
  # NOT docs/results/sweep-gemini-async.json: that committed file is the 100/20
  # baseline this 20/20 run can't regenerate, so it must not clobber it.
  GOOGLE_CLOUD_PROJECT=… GEMINI_MAX_CONNECTIONS=20 python -m load_test.runner \
    --provider gemini --sweep --requests 100 \
    --output /tmp/sweep-20conn-approx.json

  GOOGLE_CLOUD_PROJECT=… GEMINI_MAX_CONNECTIONS=500 python -m load_test.runner \
    --provider gemini --requests 600 --concurrency 400 \
    --output docs/results/ceiling/conc400.json
  ```

Raw per-request data: `docs/results/sweep-gemini-async.json` (default pool) and
`docs/results/ceiling/conc{100,200,400}.json` (warm pool). These summaries
predate the `attempted_latency` field (§6.5) — it was added after these runs.
Because every committed run has 0 failures, attempted latency would equal the
success-only `latency` already shown, so the tables stand as-is; the field will
appear in any future run that has failures.

## 2. Results

**Default connection pool (raw SDK: 100 max / 20 keep-alive), N=100/level — goodput = successful RPS:**

| concurrency | goodput (RPS) | p50 (s) | p95 (s) | p99 (s) | out tok/s | errors |
|------------:|--------------:|--------:|--------:|--------:|----------:|--------|
| 1           | 0.14          | 5.32    | 17.51   | 19.82   | 62.4      | 0% |
| 5           | 0.67          | 5.91    | 16.40   | 17.15   | 313.0     | 0% |
| 10          | 1.20          | 6.36    | 16.77   | 29.54   | 564.7     | 0% |
| 25          | 2.41          | 7.58    | 17.37   | 19.19   | 1142.6    | 0% |
| 50          | 3.84          | 7.82    | 16.58   | 23.09   | 1765.1    | 0% |
| 100         | 4.30          | 8.64    | 17.25   | 23.26   | 1909.0    | 0% |

**Warm connection pool (keep-alive = 500), N≥1.5× concurrency:**

| concurrency | goodput (RPS) | p50 (s) | p95 (s) | p99 (s) | out tok/s | errors |
|------------:|--------------:|--------:|--------:|--------:|----------:|--------|
| 100         | **9.03**      | 5.10    | 16.13   | 17.59   | 4189.5    | 0% |
| 200         | **15.36**     | 6.47    | 16.93   | 17.84   | 7114.4    | 0% |
| 400         | **25.92**     | 7.72    | 17.36   | 18.82   | 12281.7   | 0% |

## 3. What we observed

1. **Burst/closed-loop goodput reached ≥26 RPS; sustained capacity is unmeasured.**
   With a pool sized to the load, goodput climbs 9.0 → 15.4 → 25.9 RPS across
   concurrency 100 → 200 → 400, with **zero errors** at every level. That clears
   the 5–15 RPS target in these short closed-loop drains on a **single client,
   single region, single project**. It does **not** prove sustained open-loop
   capacity; Vertex's true serving ceiling is above 26 RPS and we did not reach it.

2. **Per-request latency is essentially flat under load.** p50 stays in the
   5–9s band and p95 is pinned at ~16–17s across a 400× concurrency range
   (conc 1 → 400). The tail is set by output length and 2.5 Flash's thinking
   budget — **not** by contention. This is the opposite of a saturated server.

3. **The two earlier "ceilings" were both client-side.**
   - *14-thread executor:* `asyncio.to_thread` capped real in-flight requests at
     14 → a phantom ~1.6 RPS plateau. Fixed by the native async client → 4.3 RPS
     at conc 100.
   - *20-keepalive pool:* even on the async path, httpx keeps only 20 connections
     warm by default, so effective in-flight stalled at ~35 (Little's law:
     4.3 RPS × 8.1s ≈ 35). Raising keep-alive to match the load **doubled**
     conc=100 throughput (4.3 → **9.03 RPS**) with *no* code change to the request
     path — just connection reuse instead of per-request TLS handshakes.

4. **Efficiency tapers as concurrency rises — a limit is approaching, just not
   yet hit.** Goodput-vs-ideal (`conc / mean_latency`) falls 66% → 58% → 53% at
   conc 100 → 200 → 400; effective in-flight (Little's law) is 66 → 116 → 212.
   So returns are diminishing, but throughput is still climbing and errors are
   still zero. The conc=400 run is only ~1.5 waves of work (N=600), so 25.9 RPS
   likely *understates* steady state. Pinning the real knee needs larger N at
   conc ≥ 400.

5. **Graceful everywhere — no 429s, no error wall, no timeouts.** Across all
   runs (1,900 requests) we saw **zero** failures, including the conc=1 level
   that the retracted run reported as having ReadTimeouts (that was the
   thread-pool starving the single request, not a thinking-tail timeout).

6. **The latency tail has one dominant source: the workload, not load.** p95 ≈
   2–3× p50 at *every* concurrency — the intrinsic spread from long generative
   prompts and variable thinking budget. Because it doesn't grow with load, SLOs
   can be set per workload class on the *intrinsic* tail and trusted to hold as
   throughput scales.

## 4. Model-specific findings / quirks

- **2.5 Flash is a reasoning model.** Thinking tokens are billed but reported
  separately in `usage_metadata.thoughts_token_count`, **not** in
  `candidates_token_count` — so answer-only "out tok/s" *understates* true
  generation cost. Thinking is the most likely driver of the intrinsic p95
  tail. The harness now reports thinking tok/s alongside output tok/s, and the
  provider exposes the budget via `GEMINI_THINKING_BUDGET` (0 disables, -1
  dynamic, >0 caps) — the committed runs predate both, so the 0-vs-default A/B
  in §7 is still unrun.
- **Connection-pool sizing is a real throughput lever, not a footnote.** The
  SDK's default 20 warm connections cap a high-concurrency async deployment at
  ~2× below its potential. Size the pool to your concurrency (`GEMINI_MAX_CONNECTIONS`).
- **System instruction is config, not a message** (unlike chat-completions-style
  APIs with a `system` role): passed as `system_instruction` on
  `GenerateContentConfig`.
- **`response.text` can be `None`** on a SAFETY/RECITATION block or MAX_TOKENS
  cutoff; the provider surfaces `finish_reason` instead of propagating a `None`.
- **`usage_metadata` (and its token fields) can be `None`** on some responses;
  guarded and coalesced to 0 so a successful answer is never miscounted as a
  failure and batch aggregation never throws mid-run.
- **SDK migration done:** the deprecated `vertexai.generative_models` (removed
  June 24 2026) is replaced by `google-genai` with `vertexai=True` — same Vertex
  backend, supported SDK.

## 5. Decisions & tradeoffs

| Decision | Why | Tradeoff |
|---|---|---|
| `google-genai` SDK, Vertex backend (`vertexai=True`) | Non-deprecated; keeps the Vertex backend, IAM/ADC auth, project quota | New SDK surface vs. the old `vertexai.*` examples |
| **Native async client (`client.aio`)** | Real event-loop concurrency bounded by the semaphore + pool; the `to_thread` path silently capped in-flight at 14 and measured the thread pool, not Vertex | Async-only call path; sync callers would need the sync client |
| **Configurable connection pool** (`GEMINI_MAX_CONNECTIONS`) | The default 20 keep-alive connections throttle high concurrency; sizing the pool to the load ~doubled throughput | One more knob to set correctly per deployment |
| Per-request 60s timeout | A hung connection otherwise holds a concurrency slot forever and silently throttles a batch | A legitimately-slow thinking generation would be cut (none were, in these runs) |
| `asyncio.Semaphore`, all tasks enqueued upfront (closed-loop) | Models the batch-report use case: fixed prompt pool, drain to completion | Does **not** model open-loop arrival; can't show backlog growth |
| Varied 3-tier prompt bank | Defeats caching; exposes the output-length tail | A single aggregate p95 is less meaningful |
| Adaptive knee search (`--adaptive`) alongside the fixed sweep | Bracket-then-binary-search *converges* on the breaking point in O(log cap) probes; a fixed ladder only shows the curve's shape and can straddle the knee | Assumes health is monotone in concurrency; error-rate criterion won't see a graceful-queue collapse (that needs the open-loop mode) |
| `--provider` registry + lazy imports | Apples-to-apples cross-vendor runs; one provider never requires another's SDK | Slightly more CLI/registry surface |
| Goodput reported alongside attempted throughput | The two diverge at a break point; a single attempted figure hides a collapse | Two numbers to read |

## 6. Adversarial Review (poking holes in the above)

> Written against my own results on purpose — and this section is *why* the
> earlier 1.6 RPS conclusion got caught and retracted.

1. **We have not found Vertex's actual ceiling.** Throughput is still climbing at
   conc=400 / 25.9 RPS. The efficiency taper (§3.4) says a limit is approaching,
   but its location, and whether it's a 429 cliff or a graceful queue, is
   **unmeasured**. The conc=400 run is also under-sampled (N=600 ≈ 1.5 waves).

2. **The measured throughput depends on a knob we set.** 9.0 vs 4.3 RPS at
   conc=100 is purely the keep-alive setting. That's a *client* tuning result;
   production must set `GEMINI_MAX_CONNECTIONS` deliberately, and a misconfigured
   pool will reproduce the artificial ceiling.

3. **Closed-loop hides the real production failure mode.** We enqueue a fixed
   pool and drain it, so we never let a queue build the way a steady arrival rate
   would. The "zero errors" result is partly an artifact of that. A steady-arrival
   (open-loop) mode is the key missing test for finding where latency/backlog
   diverge.

4. **p99 is still "worst of ~100–600."** The percentile picks index
   `min(int(n·p/100), n-1)`, so p99 at N=100 is the max sample. Directionally
   right; ≥1000 samples/level would firm it up.

5. **Headline latency is success-only and excludes semaphore-wait.** The `latency`
   block counts served prompts only; with 0 failures here the survivor-bias
   concern is moot. For runs that *do* fail, the harness now also reports an
   `attempted_latency` block across all requests (timeouts at their measured
   cutoff), so a tail collapse can't hide behind success-only percentiles —
   alongside goodput, which already separates successful from attempted RPS.

6. **Single region, single project, single short window.** No cross-region/
   failover data, no sustained soak (leaks, quota-bucket refill over minutes), no
   time-of-day variance. No thinking-token cost measured; no correctness check.

## 7. What I'd do before production

- **Find the real knee.** The harness now has an adaptive mode for exactly this
  (`--adaptive`): bracket by doubling concurrency until a level exceeds
  `--max-error-rate`, then binary-search the bracket — converging on the
  breaking point in O(log cap) probes instead of enumerating a fixed ladder.
  The committed runs predate it; the search itself (past conc 400, warm pool,
  N scaled to the probe) is still unrun. When it lands, characterize the
  failure mode (graceful queue vs. shed). We've shown ≥26 RPS is reachable;
  the ceiling is the open question.
- **Set the connection pool deliberately.** `GEMINI_MAX_CONNECTIONS` ≈ peak
  concurrency. The default would silently cap throughput at ~2× below potential.
- **Add an open-loop (steady arrival-rate) mode** to the harness to find where
  backlog diverges, which the closed-loop run can't show.
- **Bound total time across retries.** `HttpRetryOptions` already retries the
  retryable HTTP statuses *and* `ReadTimeout`/`ConnectError` (the SDK's retry
  predicate OR's in httpx timeouts), so a hung request is retried up to 3
  attempts — worst case ~3×60s + backoff, not a single 60s failure. The real
  gap is a *total* per-request deadline / circuit breaker so a pathological
  tail can't hold a slot for minutes when production hits the knee.
- **Measure the thinking-budget lever:** sweep `thinking_budget` 0 vs default for
  latency, p95 tail, and cost delta; wire `thoughts_token_count` into a
  $/request dashboard.
- **Run a second vendor head-to-head** via the `--provider` registry — same
  prompts, temperature — on latency, cost, and (if in scope) quality.
- **Soak test** (30–60 min) for leaks and quota-refill behavior.
