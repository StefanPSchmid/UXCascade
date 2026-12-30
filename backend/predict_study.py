"""Re-evaluate recorded Flash study sessions without driving a browser."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from uuid import UUID

from app.agents.human_predictions import (
  KINDS,
  action_index,
  fingerprint,
  predict_section,
  rank,
  save,
  sections,
)
from app.agents.study_review import load_record
from app.domain.services.study_evidence import technical_flag
from app.infrastructure.mistral import FLASH, DirectMistral
from app.infrastructure.study_report import archive_image, portable_report
from app.sites import recorded_site


def read_inputs(directory):
  manifest = json.loads((directory / "manifest.json").read_text())
  config = manifest["config"]
  if not (
    directory.name == manifest["experiment_id"]
    and manifest.get("runs")
    and manifest.get("study_reviewer") == FLASH
    and recorded_site(manifest).valid_record(manifest)
    and config["provider"] == "compatible"
    and config["model"] == FLASH
  ):
    raise ValueError("Use a recorded study explicitly configured for Flash review")
  return manifest


def collect(directory, run):
  folder = directory / "evidence" / run.id
  folder.mkdir(parents=True, exist_ok=True)
  images = {}
  for event in run.event_snapshots:
    if event.screenshot and (
      path := archive_image(event.screenshot, folder / f"step-{event.step:03}")
    ):
      images[event.step] = path
  return images


async def review_recording(directory, manifest, summary, *, cached_only=False):
  rid = str(UUID(summary["id"]))
  run = load_record(directory, rid)
  progress = json.loads((directory / f"{rid}.progress.json").read_text())
  site = recorded_site(manifest)
  timeline = site.timeline(run, progress)
  traits = run.persona.traits
  description = traits.get("researcher_profile", traits.get("chemist_profile"))
  profile = next(
    (k for k, v in manifest.get("profiles", {}).items() if v == description), None
  )
  if not profile:
    profile = description = run.persona.model_copy(
      update={"traits": {k: v for k, v in traits.items() if k != "_url"}}
    ).to_text()
  images = collect(directory, run)
  print(
    directory.name,
    profile,
    len(images),
    "of",
    len(run.event_snapshots),
    "screens archived",
    flush=True,
  )
  if not images or any(
    e.screenshot and e.step not in images for e in run.event_snapshots
  ):
    raise ValueError(
      "Screens unavailable. Start local MinIO to retrieve the recorded images."
    )
  folder = directory / "predictions" / rid
  folder.mkdir(parents=True, exist_ok=True)
  client = None if cached_only else DirectMistral.reviewer(folder)
  excluded = []
  if len(images) != len(run.event_snapshots) or not manifest.get(
    "recording_complete", False
  ):
    excluded.append("Incomplete recording")
  if progress.get("observer_gaps"):
    excluded.append("Observer gaps")
  parts = []
  for task, events in sections(run, progress, site.update(manifest)):
    rows = action_index(events, progress, timeline, images)
    parts.append(
      await predict_section(client, folder, description, task, rows, images, site=site)
    )
  if any("gap" in p for p in parts):
    excluded.append("Missing visual review")
  result = dict(
    experiment=directory.name,
    run=rid,
    profile=profile,
    description=description,
    workflow=manifest["workflow_version"],
    trace_sha256=fingerprint(run.model_dump(mode="json")),
    progress_sha256=fingerprint(progress),
    verified_rounds=progress.get("verified_rounds"),
    steps=len(run.event_snapshots),
    archived=len(images),
    excluded=excluded,
    sections=parts,
  )
  save(folder / f"review-{fingerprint(result)}.json", result)
  issues = [
    {"steps": item["steps"], "observation": kind.title() + " · " + item["prediction"]}
    for part in parts
    for kind in KINDS
    for item in part[kind]
  ]
  replay = {
    "issues": issues,
    "timeline": timeline,
    "retrospective_feedback": [],
    "technical_events": [
      {"step": e.step, "technical_flag": flag}
      for e in run.event_snapshots
      if (flag := technical_flag(e))
    ],
    "predictions": [f"Steps {i['steps']} · {i['observation']}" for i in issues],
    "review_questions": "\n".join(
      site.prompt(k) for k in ("tagging", "shared", *KINDS)
    ),
  }
  portable_report(
    directory,
    run,
    profile,
    replay,
    {n: p.relative_to(directory).as_posix() for n, p in images.items()},
    forecast_dir=folder,
  )
  return result


async def predict(directories: list[Path], *, cached_only=False):
  if not directories or len(directories) != len(set(directories)):
    raise ValueError("Provide distinct Flash study folders")
  inputs = [(d, read_inputs(d)) for d in directories]
  site = recorded_site(inputs[0][1])
  config = inputs[0][1]["config"]
  if any(
    recorded_site(m) != site or m["config"]["target_url"] != config["target_url"]
    for _, m in inputs
  ):
    raise ValueError("Rank recordings from one site and start URL at a time")
  print(
    "Using saved Flash responses only."
    if cached_only
    else "Paid Flash analysis of archived actions and selected screenshots. No browser runs.",
    flush=True,
  )
  records = [
    await review_recording(d, m, r, cached_only=cached_only)
    for d, m in inputs
    for r in m["runs"]
  ]
  folder = (
    directories[0] / "predictions"
    if len(directories) == 1
    else directories[0].parent.parent
    / "feedback"
    / fingerprint([d.name for d in directories])[:12]
  )
  folder.mkdir(exist_ok=True, parents=True)
  client = None if cached_only else DirectMistral.reviewer(folder)
  result = {"model": FLASH, "recordings": records}
  if site.key == "website":
    result.update(site=config["name"], audience=site.audience)

  async def rank_list(kind):
    candidates = [
      dict(item, profile=rec["profile"], run=rec["run"])
      for rec in records
      if not rec["excluded"]
      for part in rec["sections"]
      for item in part[kind]
    ]
    return await rank(client, folder, kind, candidates, site=site)

  result.update(
    zip(KINDS, await asyncio.gather(*(rank_list(k) for k in KINDS)), strict=True)
  )
  save(folder / f"predictions-{fingerprint(result)}.json", result)
  from app.infrastructure.prediction_report import render_predictions

  render_predictions(folder, result, directories[0].parent)
  print("Open", folder / "feedback.html")
  return folder
