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

### Run the CurryBO study on your Mac

Run these commands from the **UXCascade repository root**. This launcher
uses the existing Mac setup with Docker Desktop, Ollama and the sibling
`currybo-webapp` checkout on `ux-agent-testing`. It expects the existing
`currybo-db`, `uxcascade-db-1` and `uxcascade-minio-1` containers, migrated
databases, local test login, and the webapp's Python and Node dependencies.

1. Open Docker Desktop. Start Ollama only for local runs. In terminal 1, run `./study start` and
   leave it open. Wait for Next.js to say Ready. If the study site is
   already running on port 3000, use that session.
2. In terminal 2, use `./study run --dry-run` to preview the plan offline.
   Add `--dry-run` to any run command below to verify the number of sessions.
3. Choose **one** command. Each live invocation starts fresh sessions.

| Command | Scope |
|---|---|
| `./study run` | One experimental chemist, one repetition, up to 300 browser steps, then Flash review |
| `./study run --steps 20 --browser-only` | Same task, up to 20 steps, postpone review |
| `./study run --local --steps 20` | Local Qwen for both browsing and review, no paid API |
| `./study run --persona "Computational chemist"` | One of the [configured profiles](experiments/currybo-study.yaml) |
| `./study run --all --repetitions 2` | Four personas twice each, eight sequential sessions |

### Optional pilot conditions

`./study run --pilot-tools --task-card` keeps the same website and changes
two independent study conditions. Both are opt-in. The first adds file headers
and row counts, removes the next-page action example from file previews and
asks for a general self-check. Explicit page copies yield literal clipboard
references that can be used in any lab input. The agent still has to find and
copy each value and decide which argument receives it. The lab does no
proposal matching or auto-correction. The second appends the editable
[task card](experiments/currybo-study/task-card.md) to the goal. Confirm it
still matches the brief before changing the task. Compare the actual prompts in
the run folder. Set `pilot_tools: true` in a custom YAML for the first option.

An independent opt-in flag, `--wait-for-idle` (`wait_for_idle: true` in YAML),
adds up to 10 seconds after the normal settling interval for visible buttons
with loading or busy indicators. The observer records the extra time and
status in `browser_context` under `idle_wait`. A timeout or navigation lets
the session continue. This does not retry an action or check any result.
It changes exposure to transient screens. Keep it fixed for a study cohort
and leave it off when testing interaction during loading.

The study action `close_browser_tab` closes the requested tab. Closing the
last tab opens a fresh study home page and marks the action as a technical
event. A dialog still requires an interaction with the page. Unsaved work can
be lost. The recording retains the original action and outcome.

Before testing, run `uv run --locked python study_previews.py` from
`backend`. The offline check covers both light and dark local previews
for the study structures. With the server stopped, `--repair` uses the
webapp's own Python renderer to populate missing files and replace cached
error placeholders. It leaves working drawings and source molecules
untouched. Use the same cache condition for both study groups. A renderable
image alone cannot establish chemical accuracy.

The default browser uses **paid Mistral 5 Flash**. It sends task text,
page contents and screenshots to Mistral. Set `COMPATIBLE_BASE_URL=https://api.mistral.ai/v1`
and `COMPATIBLE_API_KEY` in the ignored `backend/.env` for this route.
Use study data only. Flash studies now produce **two ranked predictions**
about people. One describes likely difficulties. The other lists changes
researchers may request, including improvements to successful interactions.

### Using another AI4Science website

Run the target application separately. A repository needs its own server
running first. A live site only needs a URL and permission to exercise the
intended workflow. Use test data. Browser actions can change live data,
and the Flash route sends selected content and images to Mistral.

1. Copy [the example plan](experiments/website.yaml) and edit its name,
   starting URL, traits, task, and step limit. Use a single origin, with
   no credentials or query string in the starting URL. For exploration
   limited to scrolling and finishing, set `observation_only: true`.
2. From the repository root, check the plan offline with
   `./study run --config backend/experiments/website.yaml --dry-run`.
3. With the backend installed and database migrations applied,
   `./study services` starts only UXCascade's PostgreSQL and MinIO.
   Start the target application yourself if using a local URL.
4. Run `./study run --config backend/experiments/website.yaml` for paid
   Flash browsing and review. The launcher uses Flash by default and runs
   every configured trait combination in a custom plan. For Qwen capture
   only, add `--local --browser-only`. The lower-level `run_experiment.py`
   honors other providers in YAML and performs capture only.

The [website adapter](app/sites/website.py) uses the visible interface,
records control labels and screenshots and leaves completion unverified.
The browser's success flag is a self-report. The
[generic reviewers](experiments/website/prediction/) assess data
representation in place of chemical representation. Keep sites separate
when combining reports. The generic mode has no automatic login, simulated
lab, task release or private database access. Sites requiring these need
their own adapter, as illustrated by the [CurryBO adapter](app/sites/currybo.py).
CurryBO's `./study start` and `./study run` retain the original defaults.

Run `uv run --locked python export_study_prompts.py` from `backend` to
regenerate the CurryBO persona and instruction sheet in
`output/personas-and-prompts.html` and Markdown. This uses local study
materials only. The two visual prediction reviewers are independent of
the earlier text-only debrief.

### Reviewing saved Flash recordings

From the repository root, substitute the printed experiment IDs. These
commands never launch a browser. Keep MinIO available until local screenshots
have been archived. Missing Flash calls use paid credits.

```sh
./study review <experiment-id>
./study predict <experiment-id> <another-experiment-id>
./study predict --cached-only <experiment-id> <another-experiment-id>
```

The first command also runs automatically after a new Flash session unless
you use `--browser-only`. Open `output/experiments/<experiment-id>/predictions/feedback.html`
or `feedback.md`. The second command combines recordings under
`output/feedback/<group>/`. Use the same order to reuse a group. Only group
comparable sessions for a study. The predictions are per recording before
ranking. Add `--cached-only` to prevent API calls and stop if any matching
response is unavailable. Open **Evidence** to inspect the original screens or the footer to
replay a recording. Prior reviews at the experiment root are preserved.

The [prompts](experiments/currybo-study/prediction/) are separate from
the browser. Flash selects up to ten pre-action screens from the action
index per task phase, split when the scope update is released. Two fresh
requests see the same screens, task and persona. Neither sees the other
predictions, actor reasoning, progress scores or the old reports. They may
return no items. Each cites only selected screens. The two ranking calls
independently group equivalent proposals and rank all supported themes
by likely human relevance and consequence. The ranking calls see
the candidates and evidence descriptions, not the screenshots. Check the
source images before accepting claims. A sample can miss important views.

Both CurryBO reviewers consider assumed scientific knowledge, information
needed to act on a recommendation and work the researcher would otherwise
do outside the application. They can return any number of distinct,
supported predictions within the response token budget. There are no
per-category quotas. The ranking roles can only select from those predictions.
Neither website adapter nor the legacy study review sets a fixed count limit
on suggestions. The final ranking keeps only themes with a concrete consequence
for the researcher's work. The audit preserves the full reviewer output.

An incomplete recording, observer gap or unreviewed phase excludes that
record from ranking. The audit retains the reason, raw predictions, rejected
citations and image references. `predictions/<run-id>/` contains hashed
request/response files, usage logs and a replay. Ranking files and usage
sit beside the two tables. Re-running with unchanged inputs reuses cached
responses. Changing recorded inputs or reviewer prompts can incur new charges.
Freeze the full predictions JSON and referenced files for a study.

The launcher honors the saved review provider. Ollama and older local
manifests retain the original text pipeline and `recommendations.md`.
The separate `review_study.py` command below can reproduce that earlier
text-based method on compatible recordings.

Exit code 3 means the recording finished but at least one session did
not complete the workflow. The launcher still reviews that recording.
For partial recordings choose `--steps` in advance. Interrupting the
browser with Ctrl+C can prevent export, and browser runs cannot resume.
After the run, Ctrl+C in terminal 1 stops the webapp. Docker containers
remain available for later review.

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
`http://localhost:3000/en/campaigns` and `http://localhost:3000/en`. The latter
returns to the signed-in home page before recording, so the agent must
discover the campaign area itself. The model can click, type, scroll,
use dropdowns and finish. The example asks it to create and open a campaign.
The test user and any campaign it creates remain in the local CurryBO database.

#### Five-round study preparation

Edit the [shared task](experiments/currybo-study/brief.md) to change the briefing.
The [study YAML](experiments/currybo-study.yaml) reads it anew at each launch.
To compare variants, point `brief_file` to another UTF-8 Markdown or text file
relative to the YAML. Use either `goals` or `brief_file`. The latter becomes a
single goal for the whole session. Regenerate the participant copy after edits
to the default brief. For a variant, give participants the same file selected
in the YAML.

Preview the instructions and filenames offline from `backend` with

```bash
uv run --locked python prepare_currybo.py
uv run --locked python run_experiment.py --config experiments/currybo-study.yaml --dry-run
```

Set `entry_mode` in the YAML to control the tools. The agent chooses each
target field. All four modes allow reading the named files and typing.

| Mode | Additional capabilities |
|---|---|
| `choice` (default) | Copy, paste and upload when the page provides a suitable control |
| `manual` | Single-cell typing only. Rejects tabs and line breaks in input actions |
| `clipboard` | Copy an entire supplied file and paste into a field or use a site paste button |
| `upload` | Attach a supplied file to a selected file input |

Manual entry records the text the model chose for each field. It does not
simulate human keystroke errors. Check recorded values against the source
and saved site state before interpreting transcription errors. The CurryBO
study limits each persona to 300 browser steps per run.

Use trusted YAML. `initial_files` is an explicit list of relative paths to
UTF-8 TSV, CSV or text files with unique filenames. The agent receives only
filenames and can request their contents. Experiments preserve the resolved
goal, entry mode and file hashes in the manifest, with copies in `inputs/`.
The private clipboard replaces the Clipboard API in the disposable profile on the
target origin. With clipboard entry enabled, tabs share text across page loads.
The actor can inspect copied text with read_clipboard and keep its own session
notes with write_note and read_notes. Neither tool extracts reaction data or
checks answers. The research trace retains these actions.
Keep the [evaluation rules](experiments/currybo-study/evaluation.md) and
[scope update](experiments/currybo-study/after-round-3.md) out of the initial files.
Release the update only after verifying round three.

Each of five rounds
requires one batch of three recommendations and three saved lab results. The signed-in
example above remains a short creation task.

From `backend`, `uv run --locked python prepare_currybo.py` prepares **standard Denmark**
from the three `denmark_*.csv` files in the sibling `currybo-webapp/public/datasets`.
It regenerates only the participant materials in `output/currybo-denmark/`.
This is offline data preparation. It never starts a browser or model.

- Use the 1,075 combinations listed in the options file. The full table also
  contains 1,720 rows outside these options. The generator verifies that the
  options form a complete grid before extracting unique SMILES by column.
- Give agents and participants only `initial/` at the start. Fix the N-acylimine
  to Ph–CH=N–C(O)–Ph. The 43 CPAs and five thiols give 215 combinations.
  For development, keep the example's five catalyst–thiol pairs and retrieve
  the correct signed `Delta_Delta_G` for each pair with this imine from the full
  table. The original CSVs remain untouched.
- Release `after-round-3/` following three verified batches. Its instruction
  and four additional imines expand the design to 1,075 combinations. The final
  goal is one CPA maximizing mean ΔΔG‡ across all 25 imine–thiol pairs.

#### Running the simulated lab

The YAML field `denmark_lab_update_file` enables the lab and selects the
follow-up brief. It requires local test login and the two unmodified initial
TSVs. The dry run verifies both files against the sibling repository.
Keep the five starting values provisional until the study team confirms them.

For a local pilot, use the services and test login described above. Start
the sibling webapp from `currybo-webapp` in its Python environment with

```bash
source .venv/bin/activate
npm run dev:study
```

For a second local instance, run the webapp in a separate working directory
with its own Next.js build cache. Set `AUTH_URL=http://localhost:3100`, pass
`-- --port 3100` to `npm run dev:study` and use `http://localhost:3100/en`
as the study target. Login and verification use that exact origin.

This opt-in mode hides the example downloads and returns HTTP 404 for
`/datasets/*`. The runner checks the restriction on the full CSV before
starting a model session. Normal `npm run dev` keeps the public examples.
The evaluator reads the full data from disk. Keep participants and agents
away from the source directory and researcher outputs.

From `UXCascade/backend`, start a session with

```bash
uv run --locked python run_experiment.py --config experiments/currybo-study.yaml
```

The evaluator reads the local PostgreSQL connection from the webapp's
`.env.local` and uses read-only queries on port 5433. It filters by the
verified test account and the campaign ID in the active localhost URL.
The lab and observer are independent. The lab takes one reaction through
`measure_reaction(catalyst, imine, thiol)`. It returns only the signed number
as text, or `Unknown reaction` for an unrecognized combination. Lookup covers
only the 1,075 reactions in `denmark_options.csv`. The 1,720 other rows in
`denmark_full.csv` are excluded. No login, active batch, recommendation or configuration
is required for lookup. Only the materials are released in stages.

The read-only observer checks saved initial option sets against the supplied
structures and records counts even before the first measurement is entered.
These facts are visible only in the research trace and reviewer inputs. It also
tracks a saved campaign, rendered form, settings,
three-point executions, lab transfers on one branch, expansion and results
panel visibility. Each of three distinct recommended reactions must have a
successful lab lookup after the proposals appeared and before the matching
saved row. The three new rows may be reordered. Numeric equivalents such as
0.10 and 0.1 match. A wrong value, wrong reaction, duplicate or unrelated row
cannot complete the batch. Three verified rounds release the follow-up once.
The observer never scores the optimum or sends correction hints. A skipped expansion leaves its own milestone open.
Potential misunderstandings are review flags. See the [rubric](experiments/currybo-study/evaluation.md).

Inspect `output/experiments/<experiment-id>/<run-id>.progress.json` for
`verified_rounds` (verified transfers in groups of three), `results_visible_steps`, `review_flags`,
`observer_gaps` and `workflow_steps_observed`. The latter is a screening
marker pending human review of the actions and final explanation. Keep
earlier runs without `workflow_version: 4` separate from current results.
Version 4 records proposal counts and can follow a single branch past a
wrong-size execution once a subsequent execution is visible. It checks that
the prior complete rows remain present. Excluded executions appear under
`skipped_executions`. They earn no credit, and later batches require their own
lookups. The observer never skips an incomplete three-proposal batch. Report
recovered completions separately from exact five-execution completions.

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
  and 3 for a complete recording with an unsuccessful task. For study runs,
  codes 0 and 3 use the observed workflow marker instead of self-report.
  Code 0 still requires independent review.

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

### Researcher personas and retrospective debrief

The [study plan](experiments/currybo-study.yaml) selects four [researcher profiles](experiments/currybo-study/personas.yaml).
Two experimental chemists share five years of asymmetric synthesis experience
and differ in prior Bayesian optimization (BO) use. A computational chemist
brings molecular modeling experience. A BO expert has little chemistry experience.
All four receive the same two-sentence introduction in the [shared task](experiments/currybo-study/brief.md).
Historical P1–P4 labels refer only to the original pilot profiles.

The default launches one session per profile. Set `profiles: [Experimental chemist]` for one pilot.
Set `repetitions` for repeated trials. The profiles explore plausible backgrounds.
Only the experimental pair holds other stated background factors constant.
For comparisons, interleave profile order across plans, use the same release and step budget, and report repeated runs within model and persona.

The runner uses the existing persona matrix with one composite trait per profile. It stores the resolved profiles in the manifest, opening instructions in `<run-id>.prompts.json` and a frozen copy of [the debrief](experiments/currybo-study/debrief.md) under `review_inputs/`.
The browser never receives analyst questions. After a run, use the experiment UUID printed by the CLI.
The following two commands set the local fallback. For new Flash studies the
saved reviewer takes precedence and missing reviews use paid Mistral calls.

```bash
LLM_PROVIDER=ollama LLM_MODEL=qwen3.5:9b uv run --locked python review_study.py <experiment-uuid>
```

This separate review reads actions, outcomes and errors in windows of up to twelve steps, split at the scope update.
Review `<run-id>.debrief.json` as a reconstruction from text. The reviewer may be different from the actor.
It has no image input. It cannot verify chemical drawings or prove a feature is missing.
The evidence for those questions is in the recorded screens and requires human inspection.
Local reviews use temperature zero. Flash requires temperature 1.0 under its default reasoning settings. The manifest records the hosted model ID or local model configuration. Only local reviews record a weights digest. Its failure leaves browser traces intact.

Study runs allow unlisted element IDs and inappropriate text targets. The
browser can reject an invalid action during execution. The trace retains the
attempt. There is no default history item cap. Model context windows still
apply. Use `study_history_items` only to replicate a capped configuration.
The step budget, one action per snapshot and the separate retrospective
review windows are independent of actor history.

The study permits direct navigation and links to CurryBO pages and docs on the configured origin. Internal API and source URLs are excluded. It exposes Back, wait, tabs,
keyboard input, hover, screenshot and page search in addition to form controls.
Keep the restricted materials and lab tools. Arbitrary JS, external search
and filesystem access are outside the study. Observation-only and simple
non-study sign-in trials retain their original control sets.

An agent can read TSV
previews ten data rows at a time with the required `page` argument. Copy
and upload transfer the entire file. The study also records the agent's
stated next goal and the selected element's accessible name and placeholder
when available. This metadata describes the observation before execution.
The element can change while a model is choosing its action.

### Inspecting difficulty episodes

From `backend`, after a study run, run the following command using its UUID.

```bash
LLM_PROVIDER=ollama LLM_MODEL=qwen3.5:9b uv run --locked python review_study.py <experiment-uuid> --detect --archive
```

If an issue request fails, preserve any existing shortlist and adjudication
files separately before using `review_study.py <experiment-uuid> --retry-issues --archive`.
Only failed response windows are submitted again. Invalid citations remain
flagged. Rebuild recommendations from the revised findings. Flash review requests
can use up to 16,384 output tokens each, including reasoning.

The optional `--archive` flag includes detection and copies the original screenshots
from local MinIO. For a text-only review omit that flag and retain `--detect`.
The analysis reuses the saved debrief for matching inputs. Each run produces
`<run-id>.findings.json` and `<run-id>.review.md`. Open the Markdown file to
inspect a step, its screenshot, the corresponding action and the result.
The snapshot precedes the action. Verify a state change on the next screen
and against the progress JSON. Treat the browser success flag as a separate field.

The original intent tagger characterizes the actor's stated intent. A study
method on the issue detector uses the original UPT vocabulary with explicit
step IDs, in windows of twelve events. It reads action records independently
of debrief judgments. Its text-only hypotheses cannot prove structure identity,
feature absence or human experience. The prompts are saved in `review_inputs/`.
Tags are discarded on alignment errors. Review any gaps and events crossing
window boundaries manually. An empty set of candidate issues does not establish
that no difficulty occurred.

Stages are discovery, creation, setup, initial rounds, expansion, final rounds
and interpretation. Exposure comes from recorded screens and saved milestones.
An unfinished stage can reflect a truncated pilot, deliberate stop or technical
failure. The observer never grants independent scientific completion.
Inspect the raw evidence for explicit difficulty, a help request or at least
three failed attempts at one goal. Automatic checks use cited text, final
reports and failure indicators. They deliberately leave same-goal grouping,
impacts, assistance, unclear causes and final interpretation to a reviewer.

With `--archive`, open `<run-id>.review.html` in a browser to step through
the saved screens offline. The file embeds the screenshots and study prompts.
Keep it private. Do not distribute raw traces or screenshots as participant
materials. The archive accepts only this project's local MinIO screenshot URLs.

Following pilot observations, TSV previews require a page number and report
the next available page. The actor can skip previews entirely. Study sessions
wait one second after UI changes before refreshing the database evidence.
This fixed delay cannot guarantee that all asynchronous updates have finished.
Repeated previews are flagged for tool review. The analyst receives a positive
delivery receipt for material reads with nonempty responses, without the TSV rows.

Use `--retry-tags --archive` to retry only failed tagging windows with the
same traces, reviewer and issue prompt. It preserves the first findings
and existing issue judgments. Study tags use explicit step keys within each
window and are joined back to the original step IDs.

### From recorded episodes to proposed changes

Run the following command after the review finishes. Each aggregation
covers one experiment with a common task, budget and model configuration.

```bash
uv run --locked python recommend_study.py <experiment-uuid>
```

Open `recommendations.md` at **Ranked issues**. The table gives each hypothesis,
priority, affected and exposed runs, runs with difficulty signals, median severity
and proposed change. Match its rank to the numbered test and step citations below.
Within each priority, themes with more affected runs come first. IDs break any
remaining ties for reproducibility. Inspect the linked step evidence. Sources and
counts are also in `recommendations.json`. The stage counts separate discovery,
a saved campaign, a loaded form, configuration, the first three rounds, expansion,
two further rounds and interpretation. After a controlled fresh login the
observer queries the account's own saved campaigns and checks for a rendered
campaign form. These checks are passive. Revalidate the rendering check when
CurryBO's DOM changes.

The Ollama schema requests one tool per step without filtering element
IDs or excluding non-text controls. Preserve the study manifest
and record the exact webapp revision and code changes for formal comparisons.

The aggregator retains citations with a possible interface source, positive
provisional severity, stage exposure and screenshots. It excludes flagged
technical events. It groups by stage, component, topic and UPT code. Each
exposed run counts once per theme. The provisional severity is the median
of the per-run maximum ratings. A theme has high review priority when at
least two runs have candidate difficulty signals and severity is at least
three. Medium priority requires recurrence or one candidate difficulty.
Other items require inspection. Priority is a review order, not a population
estimate. Split or reconcile mechanisms manually before interpretation.
Keep the separate debrief suggestions visible without counting them again.
Inspect `excluded-observations.md` alongside the shortlist. It preserves
proposals held for technical review and their exclusion reasons. Check the
next screenshot after an input mismatch, since a field can reformat valid text.

Reviewers fill in `adjudication.csv`. Use `include` or `exclude` and document
a review note for every theme. For inclusion also record `supported` for the
evidence verdict, `approved` for the scientific check, `yes` for feasibility,
the final change and its expected effect. Save a copy of the experiment
directory and then run the following command before opening baseline results.

```bash
uv run --locked python recommend_study.py <experiment-uuid> --freeze-reviewed
```

The command creates a timestamped `frozen-shortlist.json` with a hash of
the source report and refuses to overwrite an existing lock. This is a local
audit record. Use separate access controls or immutable storage for a formal
study. Follow the [human comparison plan](experiments/currybo-study/validation.md)
for independent coding, implementation tracking and the four human outcomes.
