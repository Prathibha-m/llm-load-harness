# Google Gemini (Vertex AI) Setup

The Gemini provider uses the **`google-genai` SDK pointed at the Vertex AI
backend** (`vertexai=True`). This is Google's recommended replacement for the
removed `vertexai.generative_models` package — same Vertex backend, new SDK.
Auth is Application Default Credentials (gcloud), not an API key.

## Authenticate

```bash
gcloud auth application-default login
```

(Or set `GOOGLE_APPLICATION_CREDENTIALS` to a service-account key file.)

## Environment

```bash
export GOOGLE_CLOUD_PROJECT="your-gcp-project"      # required
export GOOGLE_CLOUD_LOCATION="us-central1"          # optional, defaults to us-central1
export GEMINI_MAX_CONNECTIONS=100                   # optional; size ≈ peak concurrency —
                                                    # the default httpx pool (20 keep-alive)
                                                    # silently halves high-conc throughput
export GEMINI_THINKING_BUDGET=0                     # optional; unset = model default,
                                                    # 0 = disable thinking, -1 = dynamic,
                                                    # >0 = cap thinking tokens
```

Then run:

```bash
python -m load_test.runner --provider gemini --requests 10
```

## Why Vertex, not the AI Studio API

The two backends are different products. We target **Vertex** because:

- **Quota** is project-level and provisionable — it can match a production
  scale of hundreds of thousands of prompts/day. The AI Studio free tier
  (~10 RPM) cannot.
- **Data governance** is enterprise-grade (no training on inputs, region
  residency in `us-central1`).
- Auth is IAM/ADC, consistent with the rest of a GCP production footprint.

The deprecation only affected the *SDK*, not the *backend*: `google-genai` with
`vertexai=True` is the supported way to keep using Vertex.

## SDK reference

- Migration guide: https://cloud.google.com/vertex-ai/generative-ai/docs/deprecations/genai-vertexai-sdk
- The deprecated `vertexai.generative_models` was removed June 24 2026.
