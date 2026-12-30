"""Independent human-facing forecasts from a recorded scientific workflow."""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.agents.study_review import compact_event
from app.domain.services.study_evidence import technical_flag
from app.infrastructure.mistral import FLASH
from app.sites.website import Website

KINDS = ("difficulties", "requests")
Axis = Literal[
  "Navigation",
  "Misunderstandings",
  "Scientific explanations",
  "Chemical representation",
  "Data representation",
  "Visualization",
  "Workflow efficiency",
  "Missing features",
]


class Record(BaseModel):
  model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class Exposure(Record):
  step: int
  decision: str = Field(min_length=1)


class Selection(Record):
  screens: list[Exposure] = Field(max_length=10)


class Prediction(Record):
  axis: Axis
  location: str = Field(min_length=1)
  prediction: str = Field(min_length=1)
  steps: list[int] = Field(min_length=1, max_length=3)
  evidence: str = Field(min_length=1)
  reason: str = Field(min_length=1)


class Forecast(Record):
  items: list[Prediction] = Field(max_length=5)


class Theme(Record):
  representative: int
  duplicates: list[int]
  reason: str


class Ranking(Record):
  themes: list[Theme] = Field(max_length=8)


def action_index(events, progress, timeline, available):
  rows = []
  for event in events:
    item = compact_event(event)
    n = event.step
    context = progress.get("browser_context", {}).get(str(n), {})
    # Never pass the actor's goals, opinions, summary, lab inputs or measured values.
    name = context.get("name") or context.get("placeholder") or ""
    action = item["action"]
    if action in {
      "done",
      "write_note",
      "read_notes",
      "measure_reaction",
      "read_material",
      "read_clipboard",
      "copy_material",
      "close",
      "close_browser_tab",
    }:
      action, name = "other", ""
    rows.append(
      {
        "step": n,
        "stage": timeline["by_step"][str(n)],
        "action": action,
        "control": name[:80],
        "eligible": n in available
        and not technical_flag(event)
        and context.get("index_found") is not False,
      }
    )
  return rows


def sections(run, progress, update):
  release = progress.get("release_step")
  events = run.event_snapshots
  if release is None:
    yield run.goal, events
    return
  if not 1 <= release <= len(events):
    raise ValueError("Scope release is outside the recording")
  yield run.goal, events[:release]
  if release < len(events):
    yield run.goal + "\n\nTask update\n" + update, events[release:]


def fingerprint(value):
  return hashlib.sha256(
    json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
  ).hexdigest()


def save(path, value):
  tmp = path.with_suffix(".tmp")
  tmp.write_text(
    json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
  )
  tmp.replace(path)


async def ask(
  client, folder, role, system, data, model, *, screens=None, choices=None, site=Website
):
  """Cache each call by its exact instructions, schema, input and image bytes."""
  schema = model.model_json_schema()
  if choices:
    defs = schema["$defs"]
    if model is Selection:
      defs["Exposure"]["properties"]["step"]["enum"] = choices
    if model is Forecast:
      axis = defs["Prediction"]["properties"]["axis"]
      axis["enum"] = [
        x
        for x in axis["enum"]
        if not x.endswith(" representation") or x == site.representation
      ]
      defs["Prediction"]["properties"]["steps"]["items"]["enum"] = choices
    if model is Ranking:
      props = defs["Theme"]["properties"]
      props["representative"]["enum"] = choices
      props["duplicates"]["items"]["enum"] = choices
  request = dict(
    model=client.model if client else FLASH,
    role=role,
    system=system,
    data=data,
    schema=schema,
    screens={str(n): hashlib.sha256(b).hexdigest() for n, b in (screens or {}).items()},
  )
  path = folder / f"{role}-{fingerprint(request)}.json"
  if path.exists():
    cached = json.loads(path.read_text())
    if cached["request"] != request:
      raise ValueError("Cached prediction inputs changed")
    return model.model_validate(cached["response"])
  if client is None:
    raise ValueError(
      f"No matching saved response for {role}. Cached-only review stopped."
    )
  print(role, len(screens or {}), "screens", flush=True)
  raw = await client.structured(
    role, system, json.dumps(data, ensure_ascii=False), schema, screens=screens
  )
  result = model.model_validate_json(raw)
  save(path, dict(request=request, response=result.model_dump()))
  return result


def accept(items, allowed):
  valid, rejected = [], []
  for item in items:
    if not set(item.steps) <= set(allowed) or len(set(item.steps)) != len(item.steps):
      rejected.append(item.model_dump())
    else:
      valid.append(item.model_dump())
  return valid, rejected


async def predict_section(client, folder, profile, task, rows, images, site=Website):
  allowed = [x["step"] for x in rows if x["eligible"]]
  result = {
    "steps": [rows[0]["step"], rows[-1]["step"]],
    "tags": [],
    "rejected": [],
    **{k: [] for k in KINDS},
  }
  if not allowed:
    result["gap"] = "No eligible screenshots"
    return result
  data = dict(profile=profile, task=task, actions=rows)
  selection = await ask(
    client,
    folder,
    "ExposureTagger",
    site.prompt("tagging"),
    data,
    Selection,
    choices=allowed,
  )
  tags = {x.step: x.decision for x in selection.screens if x.step in allowed}
  if not tags:
    result["gap"] = "No screens selected"
    return result
  result["tags"] = [dict(step=n, decision=tags[n]) for n in sorted(tags)]
  screens = {n: images[n].read_bytes() for n in sorted(tags)}
  # The two roles receive identical observations and never see one another's outputs.
  for kind in KINDS:
    role = "DifficultyReviewer" if kind == "difficulties" else "RequestReviewer"
    forecasts = await ask(
      client,
      folder,
      role,
      site.prompt("shared") + "\n" + site.prompt(kind),
      data,
      Forecast,
      screens=screens,
      choices=list(screens),
      site=site,
    )
    result[kind], bad = accept(forecasts.items, screens)
    result["rejected"].extend(dict(kind=kind, item=i) for i in bad)
  return result


def groups(ranking, candidates):
  used = set()
  output = []
  for theme in ranking.themes:
    ids = [theme.representative, *theme.duplicates]
    if (
      len(ids) != len(set(ids))
      or used.intersection(ids)
      or not set(ids) <= candidates.keys()
    ):
      raise ValueError("Ranking must use distinct supplied candidate IDs")
    used.update(ids)
    output.append(
      {
        "example": candidates[ids[0]],
        "matches": [candidates[n] for n in ids[1:]],
        "reason": theme.reason,
      }
    )
  return output


async def rank(client, folder, kind, items, site=Website):
  candidates = dict(enumerate(items, 1))
  if not candidates:
    return []
  data = {
    "kind": kind,
    "candidates": [
      dict(id=i, **{k: v for k, v in item.items() if k not in ("steps", "run")})
      for i, item in candidates.items()
    ],
  }
  result = await ask(
    client,
    folder,
    kind.title() + "Ranking",
    site.prompt("ranking"),
    data,
    Ranking,
    choices=list(candidates),
  )
  return groups(result, candidates)
