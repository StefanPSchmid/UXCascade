"""CurryBO-only study inputs, release schedule and verification."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from app.domain.services.currybo_lab import CurryBOLab
from app.domain.services.study_evidence import milestones
from app.infrastructure.currybo_login import START_PAGES, sign_in
from app.infrastructure.currybo_study import Study, StudyError, check_study_mode
from app.infrastructure.study_materials import digest, read_input, snapshot_files
from app.sites.website import EXPERIMENTS, Website
from prepare_currybo import prepare_denmark


@dataclass(frozen=True)
class CurryInputs:
  lab: CurryBOLab
  update: str
  imines: str


class CurryBO(Website):
  key = "currybo"
  audience = "chemist"
  label = "CurryBO"
  prompts = EXPERIMENTS / "currybo-study/prediction"
  representation = "Chemical representation"
  timeline = staticmethod(milestones)

  @staticmethod
  def validate_login(url):
    if url not in START_PAGES:
      raise ValueError(f"Local CurryBO sign-in requires one of {START_PAGES}")

  @staticmethod
  def login(url):
    return partial(sign_in, start_url=url)

  @staticmethod
  def valid_record(manifest):
    config = manifest["config"]
    return (
      manifest.get("workflow_version") in (3, 4)
      and config.get("local_currybo_login")
      and config["target_url"]
      in (
        "http://localhost:3000/en",
        "http://127.0.0.1:3000/en",
        "http://localhost:3100/en",
      )
    )

  @staticmethod
  def update(manifest):
    return manifest.get("after_round_3", {}).get("brief", "")

  @staticmethod
  def outcome(progress):
    return f"{progress.get('verified_rounds', '?')}/5 batches verified"

  @staticmethod
  def load(config, base):
    if not config.local_currybo_login or not config.initial_files:
      raise ValueError("The study lab requires local sign-in and initial files")
    update = read_input(base, config.denmark_lab_update_file, brief=True)
    with TemporaryDirectory() as tmp:
      folder = Path(tmp)
      lab = prepare_denmark(EXPERIMENTS.parents[2], folder)
      expected = {
        name: read_input(folder / "initial", name)
        for name in ("measurements.tsv", "options.tsv")
      }
      if config.initial_files != expected:
        raise ValueError(
          "Use only the two original study TSV files from prepare_currybo.py"
        )
      return CurryInputs(
        lab, update, read_input(folder / "after-round-3", "options.tsv")
      )

  @staticmethod
  def prepare(config, directory):
    inputs = config._study_inputs
    if not inputs:
      raise StudyError("Load a study with ExperimentConfig.from_file")
    filename = "additional-imines.tsv"
    files = snapshot_files(directory / "delayed", {filename: inputs.imines})
    return Study(
      inputs.lab,
      inputs.update,
      files[filename],
      directory,
      str(config.target_url),
      config.study_history_items,
      pilot_tools=config.pilot_tools,
      wait_for_idle=config.wait_for_idle,
    )

  @staticmethod
  async def metadata(study):
    await asyncio.to_thread(check_study_mode, study.start_url)
    return dict(
      workflow_version=4,
      laboratory="single_reaction",
      after_round_3={
        "brief": study.update,
        "file": study.imines.name,
        "sha256": digest(study.imines.read_text(encoding="utf-8")),
      },
    )

  @staticmethod
  def exit_status(summaries):
    return 0 if all(r["workflow_steps_observed"] for r in summaries) else 3

  @staticmethod
  def summarize(progress, success):
    summary = {}
    summary["verified_rounds"] = progress.get("verified_rounds")
    summary["skipped_executions"] = progress.get("skipped_executions", {})
    summary["proposal_counts"] = progress.get("proposal_counts", {})
    summary["interpretation_requires_review"] = True
    summary["workflow_steps_observed"] = progress.get("workflow_steps_observed", False)
    summary["observer_gaps"] = progress.get("observer_gaps", [])
    summary["expanded"] = progress.get("expanded", False)
    summary["results_visible_steps"] = progress.get("results_visible_steps", [])
    summary["review_flags"] = progress.get("review_flags", [])
    summary["success_without_verified_batches"] = bool(
      success and progress.get("verified_rounds") != 5
    )
    return summary
