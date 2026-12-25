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
