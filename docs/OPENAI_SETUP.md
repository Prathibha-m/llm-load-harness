# OpenAI Responses setup

This provider targets the OpenAI Responses API. It can run the same load-test
workload against general coding models or a Codex-specialized model by changing
`OPENAI_MODEL`.

## Auth

Create an API key in the OpenAI dashboard, then export it:

```bash
export OPENAI_API_KEY="your-api-key"
```

The official OpenAI SDK reads `OPENAI_API_KEY` from the environment.

## Provider knobs

```bash
export OPENAI_MODEL="gpt-5.6"                 # default; API coding default
export OPENAI_MODEL="gpt-5.3-codex"           # Codex-specialized model
export OPENAI_MAX_CONNECTIONS=100             # size near peak concurrency
export OPENAI_PARALLELISM=100                 # provider-recommended ceiling
export OPENAI_REQUEST_TIMEOUT_S=60            # per-request SDK timeout
export OPENAI_MAX_RETRIES=2                   # SDK retry attempts
export OPENAI_REASONING_EFFORT=high           # optional; unset = model default
export OPENAI_MAX_OUTPUT_TOKENS=512           # optional response cap
```

## Run

```bash
python -m load_test.runner --provider openai --requests 20 --concurrency 5
python -m load_test.runner --provider openai --sweep --requests 100
python -m load_test.runner --provider openai --adaptive --requests 100
```

## Note on Codex

OpenAI documents Codex as a coding agent available through the CLI, IDE, cloud,
and SDK surfaces. For raw LLM inference/load testing, this repo uses the
Responses API with coding models. Use `OPENAI_MODEL=gpt-5.3-codex` when you want
to exercise the Codex-specialized model through that API surface.
