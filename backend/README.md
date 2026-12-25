# Backend Setup

## Overview

FastAPI application managed with [uv](https://docs.astral.sh/uv/).

## Requirements

- [uv](https://docs.astral.sh/uv/) >= 0.6

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## Getting Started

### Create virtual environment and install dependencies

```bash
uv sync --all-groups
```

### Database & migrations

The backend uses async PostgreSQL. Set `DATABASE_URL` or rely on Docker Compose.

```bash
uv run alembic upgrade head
```

### Choose the model

Copy `.env.sample` to `.env` if needed. For a native backend using a local Ollama
server, set these values in `backend/.env` and restart the backend.

```dotenv
LLM_PROVIDER=ollama
LLM_MODEL=qwen3.5:9b
LLM_BASE_URL=http://localhost:11434
OLLAMA_NUM_CTX=16384
BROWSER_HEADLESS=false
ANONYMIZED_TELEMETRY=false
BROWSER_USE_CLOUD_SYNC=false
```

Check `ollama list` for the installed model name. Use Ollama's native server
URL without a `/v1` suffix. The browser agent sends screenshots, so choose a
vision model that supports structured responses. Set `BROWSER_EXECUTABLE_PATH`
if Chrome is not detected. Browser sessions use temporary profiles.

The selected provider handles simulation, tagging, issue detection, editing,
and preview. Ollama errors never trigger a fallback to Anthropic. To switch
back, set `LLM_PROVIDER=anthropic`, remove `LLM_MODEL` to restore the default
Sonnet and Haiku models, and supply `ANTHROPIC_API_KEY`.

Run the offline provider tests with `uv run python -m unittest discover -s tests`.

### Run a standalone experiment

From `UXCascade/backend`, check the [sample](experiments/currybo.yaml) offline.
This validates the configuration and counts runs without opening a browser,
contacting a provider or writing results.

```bash
uv run --locked python run_experiment.py --config experiments/currybo.yaml --dry-run
```

For the live test, start UXCascade's PostgreSQL and MinIO services with
`docker compose up -d db minio` from the repository root, apply the backend
migrations above and start the local CurryBO app on port 3000. Use the Ollama
and visible Chrome settings above. The CLI needs neither UXCascade's frontend
nor its API server. Run this from `backend`.

```bash
uv run --locked python run_experiment.py --config experiments/currybo.yaml
```

The sample opens `http://localhost:3000/en` in a fresh profile. With
`observation_only: true`, the model can scroll or finish. It cannot log in or
edit campaigns. Setting it to false enables regular browser-use tools. The
CLI limits browser navigation to the target hostname. Use only test data.
This is a navigation limit, not a network sandbox.

#### Signed-in local CurryBO

With the sibling `currybo-webapp` running in development mode, set
`ENABLE_TEST_AUTH=true` and a dedicated `TEST_AUTH_PASSWORD` in that app's
ignored `.env.local`. Keep credentials out of the YAML. From `backend`, run

```bash
uv run --locked python run_experiment.py --config experiments/currybo-signed-in.yaml
```

This example uses a task-focused prompt. The runner fills the development
login form for a fresh `uxagent` account before handing control to the model.
It checks the account and the local campaign page before the first recorded
step. This setup is enabled by `local_currybo_login: true` only for
`http://localhost:3000/en/campaigns`. The model can click, type, scroll,
use dropdowns and finish. The example asks it to create and open a campaign.
The test user and any campaign it creates remain in the local CurryBO database.

#### Configuring the experiment

Copy the YAML for a different experiment. Each distinct combination of
trait values runs once per goal per repetition, sequentially. Every run
starts a new browser session. Keep a multi-step task in a single goal.
The CLI uses the original simulation prompts and temperature 1.0 by default.
Optional YAML strings `behavior_template` and `task_template` can override
them. Include `{persona}` in the former and `{site_url}` and `{focus_bullets}`
in the latter. The task also accepts `{site_name}`.

#### Switching the browser model

The standalone runner uses the YAML provider and model unless overridden.
The server's `LLM_PROVIDER` stays independent. The CLI skips judging,
annotation and recommendations. Run the following commands from `backend`.

1. Put the key for one provider in the ignored `backend/.env`. Replace any
   placeholder. Keep credentials and service URLs out of YAML and command lines.
   Check for missing settings offline with `uv run --locked python run_experiment.py --list-providers`.

| `--provider` | Default when explicitly selected | Required settings |
|---|---|---|
| `anthropic` | [claude-sonnet-4-6](https://platform.claude.com/docs/en/models/overview) | `ANTHROPIC_API_KEY` |
| `openai` | [gpt-5.4-mini](https://developers.openai.com/api/docs/models/gpt-5.4-mini) | `OPENAI_API_KEY` |
| `gemini` | [gemini-3.6-flash](https://ai.google.dev/gemini-api/docs/models/gemini-3.6-flash) | `GEMINI_API_KEY` for Gemini Developer API |
| `openrouter` | Supply `--model organization/model-id` | `OPENROUTER_API_KEY` |
| `compatible` | Supply `--model served-model-id` | `COMPATIBLE_BASE_URL` and `COMPATIBLE_API_KEY` |
| `ollama` | `qwen3.5:9b` | Local server via `LLM_BASE_URL` and `OLLAMA_NUM_CTX` |

2. Optionally test the selected model with a synthetic color image and a
   structured response. This contacts the provider and can incur charges.
   It uses no browser, database, account or CurryBO data.

```bash
uv run --locked python run_experiment.py --check-model --provider anthropic
```

3. Check the same CurryBO task offline. Replace `anthropic` to change provider.
   Use `--model` to specify another model ID. Remove `--dry-run` only when
   ready to start a real session. Hosted providers receive page contents and
   screenshots even when the website is local. Use mock data.

```bash
uv run --locked python run_experiment.py --config experiments/currybo-signed-in.yaml --provider anthropic --dry-run
```

#### Saved checkpoints

The runner accepts an arbitrary served model ID. A separate inference runtime
loads the weights, tokenizer, vision processor and any required base model or
adapter. For a screenshot-based study the combined model must process images
and return valid JSON actions. A text-only checkpoint cannot see the interface.

- If [Ollama supports the checkpoint](https://docs.ollama.com/import), import
  it there and select `provider: ollama` with its local tag.
- Otherwise use a runtime that supports the architecture and exposes multimodal
  Chat Completions. Select `provider: compatible` and set `model` to the served
  ID, such as `my-lab/checkpoint-1200`. Use a unique ID per revision so the
  experiment manifest identifies the weights. This route needs no OpenRouter account.

Example settings in the ignored `backend/.env` for a local server without auth

```dotenv
COMPATIBLE_BASE_URL=http://localhost:8001/v1
COMPATIBLE_API_KEY=local
COMPATIBLE_OUTPUT_MODE=schema
```

Use the server's own key if authentication is enabled. Legacy `OPENAI_BASE_URL`
overrides still route `OPENAI_API_KEY` to that URL. Leave it unset for direct
OpenAI access.

The default `schema` mode sends a JSON schema via `response_format`. For servers
without that capability, explicitly select `prompt` to include the schema in the
system prompt and omit `response_format`. The client validates replies in both
modes. The manifest records the mode because it changes what the model sees.
There is no automatic switch or page-specific recovery.

The manifest stores the resolved provider and model. The runner requests
temperature 1.0. For recognized OpenAI reasoning models, browser-use omits
temperature and sends reasoning effort instead. The manifest records this
difference. A successful image check alone cannot verify a full browser task.

#### Reading results

- The existing event bus commits each step to PostgreSQL. Screenshots are
  stored in MinIO. The default local bucket allows anonymous reads by URL.
  Keep the service on loopback and avoid sensitive or participant data.
- `output/experiments/<experiment-id>/` at the repository root is ignored by Git.
  `manifest.json` contains the resolved configuration including prompt templates,
  source revision, dependency lock hash, runtime settings, Ollama model digest
  when available and run summaries. Pin the code and model for comparisons.
  Sampling remains stochastic.
- Each `<run-id>.json` is read back from PostgreSQL after the matrix finishes.
  It includes the persona, goal, step actions, results, errors and screenshot
  URLs. Raw HTML and rendered simulation prompts remain in PostgreSQL.
  A completed run can report an unsuccessful task. This flag is the model's
  assessment and requires independent verification for a scientific study.
- Exit codes are 0 for complete recordings with all tasks reported successful,
  1 for execution failures or incomplete recordings, 2 for invalid configuration
  and 3 for a complete recording with an unsuccessful task.

### Start development server

```bash
uv run uvicorn main:app --reload
```

The API will be available at [http://localhost:8000](http://localhost:8000).
Interactive docs (Swagger UI) are at [http://localhost:8000/docs](http://localhost:8000/docs).

## Available Commands

### Application

| Command | Description |
|---------|-------------|
| `uv run uvicorn main:app --reload` | Start dev server with auto-reload |
| `uv add <package>` | Add a runtime dependency |
| `uv add --dev <package>` | Add a dev dependency |
| `uv remove <package>` | Remove a dependency |
| `uv sync` | Sync environment with `pyproject.toml` |

### Linting & Formatting (indent: 2 spaces)

| Command | Description |
|---------|-------------|
| `uv run ruff check .` | Lint with ruff |
| `uv run ruff check --fix .` | Lint and auto-fix |
| `uv run ruff format .` | Format with ruff |
| `uv run ruff format --check .` | Check formatting without writing |

### Type Checking

| Command | Description |
|---------|-------------|
| `uv run ty check` | Type-check with ty (Astral) |

## Tech Stack

### Runtime

- **FastAPI** 0.132
- **Uvicorn** 0.41 (ASGI server)
- **Python** >= 3.13
- **uv** (package and environment manager)

### Dev Tools

| Tool | Package | Description |
|------|---------|-------------|
| ruff | `ruff` | Fast linter + formatter (Rust-based, indent: 2 spaces) |
| ty | `ty` | Fast type checker (Rust-based, Astral, beta) |
