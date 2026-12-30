"""Run a UXCascade simulation matrix without starting FastAPI or annotation."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import platform
import subprocess
from functools import partial
from importlib.metadata import version
from pathlib import Path
from string import Formatter
from tempfile import TemporaryDirectory
from typing import Annotated

import yaml
from ollama import AsyncClient
from pydantic import (
  BaseModel,
  ConfigDict,
  Field,
  HttpUrl,
  PositiveInt,
  PrivateAttr,
  StringConstraints,
  TypeAdapter,
  ValidationError,
  model_validator,
)

from app.agents.simulation_agent import BEHAVIOR_PROMPT, TASK_PROMPT, SimulationAgent
from app.core.config import settings
from app.domain.entities.experiment import Experiment
from app.domain.services.currybo_lab import CurryBOLab
from app.domain.services.persona_matrix import PersonaMatrix
from app.domain.value_objects.persona import TraitConfig
from app.infrastructure.currybo_login import START_PAGES, sign_in
from app.infrastructure.currybo_study import Study, StudyError, check_study_mode
from app.infrastructure.event_bus import IWebSocketManager
from app.infrastructure.mistral import FLASH, MISTRAL_URL, DirectMistral
from app.infrastructure.orchestration.simulation_runner import SimulationRunner
from app.infrastructure.simulation_models import (
  DEFAULT_MODELS,
  Provider,
  check_vision,
  configuration_error,
)
from app.infrastructure.study_materials import (
  EntryMode,
  digest,
  read_input,
  snapshot_files,
)
from prepare_currybo import prepare_denmark

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT.parent / "output" / "experiments"
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Values = Annotated[list[Text], Field(min_length=1)]


class ResearcherProfile(BaseModel):
  model_config = ConfigDict(extra="forbid", strict=True)
  lab: Text
  optimization: Text
  software: Text

  def description(self) -> str:
    return " ".join((self.lab, self.optimization, self.software))


class ExperimentConfig(BaseModel):
  """Only public, replayable configuration goes in the manifest."""

  model_config = ConfigDict(extra="forbid", strict=True)
  name: Text
  target_url: HttpUrl
  provider: Provider
  model: Text
  traits: dict[Text, Values] = Field(min_length=1)
  goals: Values
  repetitions: PositiveInt = 1
  max_steps: PositiveInt = SimulationAgent.MAX_STEPS
  observation_only: bool = False
  local_currybo_login: bool = False
  entry_mode: EntryMode = "choice"
  denmark_lab_update_file: Text | None = None
  pilot_tools: bool = False
  wait_for_idle: bool = False
  study_history_items: int | None = Field(default=None, ge=6)
  _profiles: dict[str, str] = PrivateAttr(default_factory=dict)
  _debrief: str = PrivateAttr(default="")
  _lab: CurryBOLab | None = PrivateAttr(default=None)
  _update: str = PrivateAttr(default="")
  _imines: str = PrivateAttr(default="")
  _files: dict[str, str] = PrivateAttr(default_factory=dict)
  behavior_template: str = BEHAVIOR_PROMPT
  task_template: str = TASK_PROMPT

  @classmethod
  def from_file(
    cls,
    path: Path,
    *,
    provider: str | None = None,
    model: str | None = None,
    persona: str | None = None,
  ):
    """Resolve the brief and initial file list once, relative to the YAML."""
    plan = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(plan, dict):
      raise ValueError("Expected a YAML mapping")
    if provider:
      plan["provider"] = provider
    if model:
      plan["model"] = model
    if persona is not None and "personas_file" not in plan:
      raise ValueError("Selecting a persona requires a personas_file")
    descriptions = {}
    if "personas_file" in plan or "profiles" in plan:
      if "traits" in plan:
        raise ValueError("Choose either traits or a list of profiles")
      source = plan.pop("personas_file", None)
      if (
        not isinstance(source, str)
        or Path(source).is_absolute()
        or Path(source).suffix not in (".yaml", ".yml")
      ):
        raise ValueError("Use a relative YAML file for personas_file")
      profiles = TypeAdapter(dict[Text, ResearcherProfile]).validate_python(
        yaml.safe_load((path.parent / source).read_text(encoding="utf-8"))
      )
      selected = TypeAdapter(Values).validate_python(
        plan.pop("profiles", list(profiles)), strict=True
      )
      if len(set(selected)) != len(selected) or not set(selected) <= profiles.keys():
        raise ValueError("Choose distinct named researcher profiles")
      if persona is not None:
        if persona not in selected:
          raise ValueError(f"Choose a study persona from {', '.join(selected)}")
        selected = [persona]
      descriptions = {name: profiles[name].description() for name in selected}
      plan["traits"] = {"researcher_profile": list(descriptions.values())}
    debrief = plan.pop("debrief_file", None)
    if debrief is not None and not isinstance(debrief, str):
      raise ValueError("Expected a text file in debrief_file")
    if "brief_file" in plan:
      if "goals" in plan:
        raise ValueError("Choose either brief_file or goals")
      brief = plan.pop("brief_file")
      if not isinstance(brief, str):
        raise ValueError("Expected a Markdown or text file in brief_file")
      plan["goals"] = [read_input(path.parent, brief, brief=True)]
    files = plan.pop("initial_files", [])
    if not isinstance(files, list) or not all(isinstance(f, str) for f in files):
      raise ValueError("initial_files must be a list of relative paths")
    if "entry_mode" in plan and not files:
      raise ValueError("entry_mode requires initial_files")
    config = cls.model_validate(plan)
    config._profiles = descriptions
    if debrief is not None:
      config._debrief = read_input(path.parent, debrief, brief=True)
    if files and config.observation_only:
      raise ValueError("Initial file interactions require observation_only: false")
    for relative in files:
      name = Path(relative).name
      if name in config._files:
        raise ValueError("Initial files must have unique filenames")
      config._files[name] = read_input(path.parent, relative)
    if config.pilot_tools and (
      config.entry_mode not in ("choice", "clipboard")
      or not config.denmark_lab_update_file
    ):
      raise ValueError("Pilot tools require a clipboard-enabled reaction study")
    if config.denmark_lab_update_file:
      if not config.local_currybo_login or not files:
        raise ValueError("The study lab requires local sign-in and initial files")
      config._update = read_input(
        path.parent, config.denmark_lab_update_file, brief=True
      )
      with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        config._lab = prepare_denmark(ROOT.parent.parent, folder)
        expected = {
          name: read_input(folder / "initial", name)
          for name in ("measurements.tsv", "options.tsv")
        }
        if config.initial_files != expected:
          raise ValueError(
            "Use only the two original study TSV files from prepare_currybo.py"
          )
        config._imines = read_input(folder / "after-round-3", "options.tsv")
    return config

  def review_inputs(self, directory: Path) -> dict:
    metadata = {}
    if self._profiles:
      metadata["profiles"] = self._profiles
    if self._debrief:
      snapshot_files(directory / "review_inputs", {"debrief.md": self._debrief})
      metadata["debrief_sha256"] = digest(self._debrief)
    return metadata

  def prepare_study(self, directory: Path) -> Study | None:
    if not self.denmark_lab_update_file:
      return None
    if not self._lab:
      raise StudyError("Load a study with ExperimentConfig.from_file")
    filename = "additional-imines.tsv"
    files = snapshot_files(directory / "delayed", {filename: self._imines})
    return Study(
      self._lab,
      self._update,
      files[filename],
      directory,
      str(self.target_url),
      self.study_history_items,
      pilot_tools=self.pilot_tools,
      wait_for_idle=self.wait_for_idle,
    )

  @property
  def initial_files(self) -> dict[str, str]:
    return self._files.copy()

  @model_validator(mode="after")
  def check_inputs(self):
    if self.local_currybo_login and str(self.target_url) not in START_PAGES:
      raise ValueError(f"Local CurryBO sign-in requires one of {START_PAGES}")
    if self.target_url.username or self.target_url.password or self.target_url.query:
      raise ValueError("Use a target URL without credentials or a query string")
    if "_url" in self.traits:
      raise ValueError("_url is reserved for the target URL")
    for group in [self.goals, *self.traits.values()]:
      if len(set(group)) != len(group):
        raise ValueError("Duplicate goals or trait values. Use repetitions instead.")
    for template, required, optional in [
      (self.behavior_template, {"persona"}, set()),
      (self.task_template, {"site_url", "focus_bullets"}, {"site_name"}),
    ]:
      fields = set()
      for _, field, spec, conversion in Formatter().parse(template):
        if field is not None:
          if spec or conversion or field not in required | optional:
            raise ValueError("Invalid prompt template placeholder")
          fields.add(field)
      if missing := required - fields:
        raise ValueError(f"Missing prompt placeholders: {sorted(missing)}")
    return self

  @property
  def run_count(self) -> int:
    return (
      PersonaMatrix(self.trait_configs()).combination_count()
      * self.repetitions
      * len(self.goals)
    )

  def trait_configs(self) -> list[TraitConfig]:
    return [
      TraitConfig(name=k.replace("_", " ").title(), key=k, values=v)
      for k, v in self.traits.items()
    ]

  def experiment(self) -> Experiment:
    return Experiment(
      name=self.name,
      target_url=str(self.target_url),
      goals=self.goals,
      traits=self.trait_configs(),
    )


class ConsoleProgress(IWebSocketManager):
  async def broadcast(self, experiment_id: str, message: dict) -> None:
    print(f"Saved run {message['agent_run_id']} step {message['step']}", flush=True)


def write_json(path: Path, data: dict) -> None:
  tmp = path.with_suffix(".tmp")
  tmp.write_text(
    json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
  )
  tmp.replace(path)


def revision() -> dict:
  def git(*args: str) -> str:
    return subprocess.check_output(
      ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
    ).strip()

  try:
    return {
      "commit": git("rev-parse", "HEAD"),
      "dirty": bool(git("status", "--porcelain")),
    }
  except (OSError, subprocess.CalledProcessError):
    return {"commit": None}


async def ollama_digest(model: str) -> str | None:
  """Tags can change between experiments. Record the resolved local model if available."""
  client = AsyncClient(host=settings.LLM_BASE_URL, timeout=5, trust_env=False)
  models = (await client.list()).models
  return next((m.digest for m in models if m.model in {model, f"{model}:latest"}), None)


async def execute(
  config: ExperimentConfig, experiment: Experiment, directory: Path
) -> int:
  from app.infrastructure.browser_adapter import BrowserUseAdapter
  from app.infrastructure.db.database import async_session, engine
  from app.infrastructure.repositories.sqlalchemy_agent_run_repository import (
    SQLAlchemyAgentRunRepository,
  )
  from app.infrastructure.repositories.sqlalchemy_experiment_repository import (
    SQLAlchemyExperimentRepository,
  )

  manifest = {
    "experiment_id": experiment.id,
    "status": "starting",
    "created_at": experiment.created_at.isoformat(),
    "config": config.model_dump(mode="json"),
    "source": revision(),
    "python": platform.python_version(),
    "browser_use": version("browser-use"),
    "uv_lock_sha256": hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
    "headless": settings.BROWSER_HEADLESS,
    "requested_temperature": SimulationAgent.TEMPERATURE,
    "max_actions_per_step": 1,
    "ollama_num_ctx": settings.OLLAMA_NUM_CTX if config.provider == "ollama" else None,
  }
  if config.provider == "compatible":
    manifest["compatible_output_mode"] = settings.COMPATIBLE_OUTPUT_MODE
  directory.mkdir(parents=True, mode=0o700, exist_ok=False)
  print(f"Experiment records: {directory}", flush=True)
  write_json(directory / "manifest.json", manifest)
  try:
    manifest.update(config.review_inputs(directory))
    study = config.prepare_study(directory)
    if study:
      from app.infrastructure.browser_adapter import STUDY_CONTROLS

      manifest.update(
        workflow_version=4,
        study_reviewer=FLASH
        if config.provider == "compatible"
        and config.model == FLASH
        and settings.COMPATIBLE_BASE_URL.rstrip("/") == MISTRAL_URL
        else "local",
        browser_controls=sorted(
          (STUDY_CONTROLS - {"close"})
          | {"close_browser_tab", "hover", "write_note", "read_notes"}
          | (
            {"read_clipboard"}
            if config.entry_mode in ("choice", "clipboard")
            else set()
          )
        ),
        laboratory="single_reaction",
        history_limit=study.history_items,
      )
      manifest["ollama_study_single_tool"] = config.provider == "ollama"
      manifest["study_settle_seconds"] = study.settle_seconds
      manifest["ollama_study_index_constraint"] = False
      manifest["after_round_3"] = {
        "brief": study.update,
        "file": study.imines.name,
        "sha256": digest(study.imines.read_text(encoding="utf-8")),
      }
      await asyncio.to_thread(check_study_mode, study.start_url)
    files = snapshot_files(directory / "inputs", config.initial_files)
    if files:
      manifest["initial_files"] = {
        name: digest(text) for name, text in config.initial_files.items()
      }
      write_json(directory / "manifest.json", manifest)
    if config.provider == "ollama":
      manifest["model_digest"] = await ollama_digest(config.model)
      write_json(directory / "manifest.json", manifest)
    llm = BrowserUseAdapter._make_llm(
      SimulationAgent.TEMPERATURE, provider=config.provider, model=config.model
    )
    if isinstance(llm, DirectMistral):
      llm.usage_file = directory / "usage.jsonl"
    # browser-use omits sampling temperature for OpenAI reasoning models.
    reasoning = getattr(llm, "reasoning_models", None) or []
    uses_effort = any(name.lower() in config.model.lower() for name in reasoning)
    manifest["temperature"] = None if uses_effort else SimulationAgent.TEMPERATURE
    if uses_effort:
      manifest["reasoning_effort"] = getattr(llm, "reasoning_effort", None)
    write_json(directory / "manifest.json", manifest)
    browser = BrowserUseAdapter(
      simulation_llm=llm,
      allowed_host=config.target_url.host,
      observation_only=config.observation_only,
      materials=files,
      study=study,
      entry_mode=config.entry_mode,
      prepare_session=partial(sign_in, start_url=str(config.target_url))
      if config.local_currybo_login
      else None,
    )
    agent = SimulationAgent(
      browser,
      max_steps=config.max_steps,
      task_template=config.task_template,
      behavior_template=config.behavior_template,
    )
    async with async_session() as session:
      experiments = SQLAlchemyExperimentRepository(session)
      runs = SQLAlchemyAgentRunRepository(session)
      runner = SimulationRunner(
        agent, experiments, runs, async_session, ConsoleProgress()
      )
      try:
        failures = await runner.run(
          experiment, repetitions=config.repetitions, sequential=True, annotate=False
        )
      except (Exception, asyncio.CancelledError):
        await session.rollback()
        if await experiments.find_by_id(experiment.id):
          experiment.fail()
          await experiments.save(experiment)
        raise
      # Read back committed rows, including partial runs. Keep HTML in PostgreSQL.
      summaries = []
      for run in await runs.find_by_experiment_id(experiment.id):
        data = run.model_dump(
          mode="json", exclude={"event_snapshots": {"__all__": {"raw_html", "prompt"}}}
        )
        data["failure"] = failures.get(run.id)
        write_json(directory / f"{run.id}.json", data)
        missing = sum(not s.screenshot for s in run.event_snapshots)
        summary = {
          "id": run.id,
          "status": run.status.value,
          "agent_reported_success": run.success,
          "steps": len(run.event_snapshots),
          "missing_screenshots": missing,
          "failure": data["failure"],
        }
        if study:
          path = directory / f"{run.id}.progress.json"
          progress = (
            json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
          )
          summary["verified_rounds"] = progress.get("verified_rounds")
          summary["skipped_executions"] = progress.get("skipped_executions", {})
          summary["proposal_counts"] = progress.get("proposal_counts", {})
          summary["interpretation_requires_review"] = True
          summary["workflow_steps_observed"] = progress.get(
            "workflow_steps_observed", False
          )
          summary["observer_gaps"] = progress.get("observer_gaps", [])
          summary["expanded"] = progress.get("expanded", False)
          summary["results_visible_steps"] = progress.get("results_visible_steps", [])
          summary["review_flags"] = progress.get("review_flags", [])
          summary["success_without_verified_batches"] = bool(
            run.success and progress.get("verified_rounds") != 5
          )
        summaries.append(summary)
        print(json.dumps(summary))
      incomplete = (
        failures
        or len(summaries) != config.run_count
        or any(not r["steps"] or r["missing_screenshots"] for r in summaries)
      )
      manifest.update(
        status=experiment.status.value,
        runs=summaries,
        recording_complete=not incomplete,
      )
      if incomplete:
        return 1
      if study:
        return 0 if all(r["workflow_steps_observed"] for r in summaries) else 3
      return 0 if all(r["agent_reported_success"] for r in summaries) else 3
  except (Exception, asyncio.CancelledError) as exc:
    manifest.update(
      status="failed", failure=type(exc).__name__, recording_complete=False
    )
    raise
  finally:
    write_json(directory / "manifest.json", manifest)
    await engine.dispose()


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  mode = parser.add_mutually_exclusive_group(required=True)
  mode.add_argument("--config", type=Path)
  mode.add_argument(
    "--list-providers", action="store_true", help="Check settings offline"
  )
  mode.add_argument(
    "--check-model",
    action="store_true",
    help="Send a synthetic vision request without a browser (may be billed)",
  )
  parser.add_argument(
    "--provider",
    choices=DEFAULT_MODELS,
    help="Override the YAML provider and select its default model",
  )
  parser.add_argument("--model", help="Model ID for the selected provider")
  parser.add_argument(
    "--dry-run", action="store_true", help="Validate and display the plan offline"
  )
  args = parser.parse_args()
  if args.dry_run and not args.config:
    parser.error("--dry-run requires --config")
  if args.list_providers:
    for provider, default in DEFAULT_MODELS.items():
      status = configuration_error(provider) or (
        "no key needed" if provider == "ollama" else "key present, unverified"
      )
      print(f"{provider:12} {default or 'specify --model':24} {status}")
    return 0
  if args.model is not None and not args.model.strip():
    parser.error("Provide a non-empty --model")
  if args.provider and not args.model:
    args.model = DEFAULT_MODELS[args.provider]
    if not args.model:
      parser.error(f"--provider {args.provider} requires --model")
  if not args.dry_run:
    os.environ["ANONYMIZED_TELEMETRY"] = "false"
    os.environ["BROWSER_USE_CLOUD_SYNC"] = "false"
    os.environ["BROWSER_USE_VERSION_CHECK"] = "false"
    os.environ.setdefault("BROWSER_USE_LOGGING_LEVEL", "error")
  if args.check_model:
    if not args.provider:
      parser.error("--check-model requires --provider")
    if error := configuration_error(args.provider):
      parser.error(error)
    from app.infrastructure.browser_adapter import BrowserUseAdapter

    print(f"Testing {args.provider}/{args.model} with a synthetic image only")
    try:
      llm = BrowserUseAdapter._make_llm(
        SimulationAgent.TEMPERATURE, provider=args.provider, model=args.model
      )
      valid = asyncio.run(check_vision(llm))
    except Exception as exc:
      status = getattr(exc, "status_code", None)
      print(
        f"Model check failed ({type(exc).__name__}, status {status}). Check key, model access and endpoint."
      )
      return 1
    print("Vision and structured output passed" if valid else "Incorrect image answer")
    return 0 if valid else 1
  try:
    config = ExperimentConfig.from_file(
      args.config, provider=args.provider, model=args.model
    )
  except ValidationError as exc:
    parser.error(
      str(exc.errors(include_input=False, include_url=False, include_context=False))
    )
  except (OSError, yaml.YAMLError) as exc:
    parser.error(f"Cannot read YAML configuration ({type(exc).__name__})")
  except ValueError as exc:
    parser.error(str(exc))
  experiment = config.experiment()
  print(
    f"{experiment.name} | {experiment.target_url} | {config.provider}/{config.model} | {config.run_count} run(s), {config.max_steps} steps each | observation_only={config.observation_only}",
    flush=True,
  )
  if args.dry_run:
    if config.initial_files:
      print(
        f"Entry mode: {config.entry_mode} | Initial files: {', '.join(config.initial_files)}"
      )
      if config.denmark_lab_update_file:
        print("Validated lab and staged materials offline")
      print("\n\n".join(config.goals))
    return 0
  if error := configuration_error(config.provider):
    parser.error(error)
  try:
    return asyncio.run(execute(config, experiment, OUTPUT / experiment.id))
  except StudyError as exc:
    print(str(exc))
    return 1
  except KeyboardInterrupt:
    return 130
  except Exception as exc:
    print(
      f"Experiment failed ({type(exc).__name__}). Check services, credentials and migrations."
    )
    return 1


if __name__ == "__main__":
  raise SystemExit(main())
