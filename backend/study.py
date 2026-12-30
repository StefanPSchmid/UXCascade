"""Run a local CurryBO study with the existing browser and review pipeline."""

import argparse
import asyncio
import json
from pathlib import Path
from uuid import UUID

from app.core.config import settings
from app.infrastructure.currybo_study import StudyError
from app.infrastructure.mistral import FLASH
from app.infrastructure.simulation_models import configuration_error
from predict_study import predict
from recommend_study import propose
from review_study import review
from run_experiment import OUTPUT, ROOT, ExperimentConfig, execute

PLAN = ROOT / "experiments/currybo-study.yaml"
DEFAULT_PERSONA = "Experimental chemist"


def parse_args(argv: list[str] | None):
  parser = argparse.ArgumentParser(
    prog="./study",
    description="Run ./study start in a separate terminal first. "
    "Live runs use paid Mistral 5 Flash unless you pass --local.",
  )
  commands = parser.add_subparsers(dest="command", required=True)
  run = commands.add_parser(
    "run", help="Start fresh sessions and review with the selected model"
  )
  run.add_argument(
    "--config", type=Path, help="Website plan (default is the CurryBO study)"
  )
  profiles = run.add_mutually_exclusive_group()
  profiles.add_argument(
    "--persona", help="Profile to run (CurryBO default is Experimental chemist)"
  )
  profiles.add_argument(
    "--all", action="store_true", help="Use all configured personas"
  )
  run.add_argument(
    "--repetitions", type=int, default=1, help="Runs per persona (default 1)"
  )
  run.add_argument(
    "--steps", type=int, help="Shorten the browser budget per run (default 300)"
  )
  run.add_argument(
    "--local",
    action="store_true",
    help="Use local Qwen for browsing and all review roles",
  )
  run.add_argument(
    "--pilot-tools",
    action="store_true",
    help="Enable the experimental clipboard history and file summaries",
  )
  run.add_argument(
    "--wait-for-idle",
    action="store_true",
    help="Wait up to 10 extra seconds for visible busy buttons after an interaction",
  )
  run.add_argument(
    "--task-card",
    action="store_true",
    help="Repeat the task requirements as a short checklist",
  )
  run.add_argument("--browser-only", action="store_true", help="Skip analysis")
  run.add_argument("--dry-run", action="store_true", help="Check the plan offline")
  saved = commands.add_parser(
    "review", help="Analyze using the saved experiment’s reviewer"
  )
  saved.add_argument("experiment", type=UUID, help="Experiment ID printed by run")
  combined = commands.add_parser(
    "predict",
    help="Rank likely human feedback across saved Flash recordings (paid on cache miss)",
  )
  combined.add_argument("experiments", type=UUID, nargs="+")
  combined.add_argument(
    "--cached-only",
    action="store_true",
    help="Use saved reviews only, with no API calls",
  )
  return parser.parse_args(argv)


def plan(args: argparse.Namespace) -> ExperimentConfig:
  config = ExperimentConfig.from_file(
    args.config or PLAN,
    persona=None
    if args.all
    else (args.persona or (None if args.config else DEFAULT_PERSONA)),
    provider="ollama" if args.local else "compatible",
    model="qwen3.5:9b" if args.local else "mistral-5-flash",
  )
  if args.config and config.site_adapter != "website":
    raise ValueError(
      "Use --config for site_adapter: website plans. Omit it for CurryBO."
    )
  if args.config and (args.task_card or args.pilot_tools):
    raise ValueError("The task card and pilot tools are specific to the CurryBO study")
  if args.config and args.local and not args.browser_only:
    raise ValueError("Use --browser-only with local models for generic websites")
  if args.wait_for_idle:
    config.wait_for_idle = True
  if args.task_card:
    card = (PLAN.parent / "currybo-study" / "task-card.md").read_text(encoding="utf-8")
    config.goals = [goal + "\n\n" + card.strip() for goal in config.goals]
  if args.pilot_tools:
    if (
      config.entry_mode not in ("clipboard", "choice")
      or not config.denmark_lab_update_file
    ):
      raise ValueError("Pilot tools require a clipboard-enabled reaction study")
    config.pilot_tools = True
  if args.steps is not None:
    if not 1 <= args.steps <= config.max_steps:
      raise ValueError(f"Choose --steps between 1 and {config.max_steps}")
    config.max_steps = args.steps
  if args.repetitions < 1:
    raise ValueError("Choose at least one repetition")
  config.repetitions = args.repetitions
  return config


async def analyze(directory: Path) -> int:
  if not (directory / "manifest.json").is_file():
    raise ValueError(f"No saved experiment at {directory}")
  try:
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("study_reviewer") == FLASH:
      await predict([directory])
      return 0
    if manifest["config"].get("site_adapter") == "website":
      raise ValueError(
        "Website predictions require a study recorded with Flash review enabled"
      )
    await review(directory, detect_issues=True, archive=True)
    propose(directory)
  except Exception:
    print(
      f"Review stopped. Retry without rerunning the browser with ./study review {directory.name}"
    )
    raise
  print("Recommendations:", directory / "recommendations.md")
  return 0


async def launch(args: argparse.Namespace) -> int:
  if args.command == "predict":
    await predict(
      [OUTPUT / str(key) for key in args.experiments], cached_only=args.cached_only
    )
    return 0
  if args.command == "review":
    return await analyze(OUTPUT / str(args.experiment))

  config = plan(args)
  print("Site:", config.target_url)
  print("Personas:", ", ".join(config._profiles) or config.traits)
  print(
    f"{config.model} | {config.run_count} run(s) | up to {config.max_steps} browser steps each"
  )
  if args.dry_run:
    print("Plan validated. No browser or model requests.")
    return 0
  if not args.local:
    if settings.COMPATIBLE_BASE_URL.rstrip("/") != "https://api.mistral.ai/v1":
      raise ValueError(
        "Set COMPATIBLE_BASE_URL=https://api.mistral.ai/v1 in backend/.env"
      )
    print(
      "Live study. Mistral charges for browser text and screenshots. Flash also reviews actions and selected screenshots unless --browser-only is set."
    )
  error = configuration_error(config.provider)
  if error:
    raise ValueError(error)
  experiment = config.experiment()
  directory = OUTPUT / experiment.id
  status = await execute(config, experiment, directory)
  if status not in (0, 3):
    print("Recording incomplete. Inspect", directory)
    return status
  if status == 3:
    print("Recording saved. At least one session did not complete the workflow.")
  if args.browser_only:
    if args.config and args.local:
      print("Saved local browser trace in", directory)
    else:
      print(f"Review later with ./study review {experiment.id}")
  else:
    await analyze(directory)
  return status


def main(argv: list[str] | None = None) -> int:
  args = parse_args(argv)
  try:
    return asyncio.run(launch(args))
  except KeyboardInterrupt:
    return 130
  except (StudyError, FileNotFoundError, ValueError) as exc:
    print(exc)
    return 1
  except Exception as exc:
    print(
      f"Study stopped ({type(exc).__name__}). Check ./study start, Docker Desktop and the selected model."
    )
    return 1


if __name__ == "__main__":
  raise SystemExit(main())
