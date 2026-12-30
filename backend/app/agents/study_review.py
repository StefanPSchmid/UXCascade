"""Researcher-side review of frozen UXCascade traces, after the browser closes."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field

from app.agents.base import BaseAgent
from app.core.config import settings
from app.domain.entities.experiment import AgentRun
from app.domain.entities.snapshot import EventSnapshot
from app.infrastructure.study_materials import digest


class Feedback(BaseModel):
  model_config = ConfigDict(extra="forbid")
  step: int
  topic: Literal[
    "difficulty",
    "misunderstanding",
    "theory",
    "structure",
    "visualization",
    "missing_feature",
    "other",
  ]
  source: Literal["possible_interface", "agent_or_tool", "unclear"]
  observation: str
  consequence: str
  suggestion: str
  certainty: Literal["uncertain", "supported_by_text"]


class Debrief(BaseModel):
  model_config = ConfigDict(extra="forbid")
  account: str
  items: list[Feedback] = Field(max_length=5)


def require_local_reviewer() -> str:
  endpoint = urlsplit(settings.LLM_BASE_URL)
  if (
    settings.LLM_PROVIDER != "ollama"
    or endpoint.scheme != "http"
    or endpoint.hostname not in {"localhost", "127.0.0.1", "::1"}
    or endpoint.username
    or endpoint.password
  ):
    raise ValueError(
      "Study review requires local Ollama. No external reviewer will be called."
    )
  return settings.model_for("")


def load_record(directory: Path, run_id: str) -> AgentRun:
  data = json.loads((directory / f"{run_id}.json").read_text())
  for event in data["event_snapshots"]:
    # The CLI omits raw HTML and full prompts from its exported run JSON.
    event.update(prompt="", raw_html="")
  run = AgentRun.model_validate(data)
  if run.id != run_id or run.experiment_id != directory.name:
    raise ValueError("Run does not belong to this experiment")
  if any(
    s.agent_run_id != run.id or s.step != i
    for i, s in enumerate(run.event_snapshots, 1)
  ):
    raise ValueError("Trace has missing, duplicated or foreign steps")
  return run


def compact_event(event: EventSnapshot) -> dict:
  """Bound per-event context. Study files and long structures stay out of review prompts."""
  action = event.action
  result = event.action_result
  if action.type in ("read_clipboard", "read_notes") and result and not event.errors:
    result = (
      result
      if result in {"Empty clipboard", "No notes"}
      else "Text delivered to the agent"
    )
  if action.type == "read_material" and not event.errors:
    if result:
      label = re.search(
        r"page [0-9]+ of [0-9]+ \([0-9]+ rows\)", result.splitlines()[0]
      )
      result = "File content delivered successfully to the agent"
      if label:
        result += " · " + label.group(0)
    else:
      result = "No recorded material response"
  return {
    "step": event.step,
    "page": urlsplit(event.tab_metadata.url).path,
    "action": action.type,
    "target": action.selector,
    "value": "[personal note]"
    if action.type == "write_note"
    else (action.value or "")[:180],
    "result": result[:200],
    "errors": [e[:150] for e in event.errors[:2]],
  }


def review_windows(events: list[EventSnapshot], size: int = 12):
  for i in range(0, len(events), size):
    yield events[i : i + size]


def observer_summary(progress: dict, step: int) -> dict:
  """A reviewer can see only the observer state available by this point."""
  latest = next(
    (
      o["evidence"]
      for o in reversed(progress.get("observations", []))
      if o["step"] <= step
    ),
    {},
  )
  counts = {
    "through_step": step,
    "verified_rounds": sum(
      b["verified_step"] <= step for b in progress.get("batches", [])
    ),
    "observation_missing": step in progress.get("observer_gaps", []),
  }
  if latest.get("proposal_counts"):
    counts["proposal_counts_by_child"] = latest["proposal_counts"]
  if latest.get("initial_options"):
    counts["initial_options"] = latest["initial_options"]
  if progress.get("workflow_version", 1) >= 3:
    counts.update(
      pending_matched=latest.get("matched", 0),
      pending_saved=latest.get("saved", 0),
      transfer_checks=latest.get("transfers", []),
    )
  return counts


class DebriefAgent(BaseAgent):
  """A separate retrospective inference. Never part of the browser prompt."""

  async def review(
    self,
    run: AgentRun,
    brief: str,
    release_step: int | None,
    update: str,
    context: dict | None = None,
    progress: dict | None = None,
  ) -> dict:
    windows = []
    chunks = (
      [run.event_snapshots]
      if release_step is None
      else [run.event_snapshots[:release_step], run.event_snapshots[release_step:]]
    )
    for events in (window for chunk in chunks for window in review_windows(chunk)):
      task = run.goal
      if release_step is not None and events[-1].step > release_step:
        task += f"\nAfter step {release_step} only: {update}"
      request = {
        "profile": {k: v for k, v in run.persona.traits.items() if k != "_url"},
        "task": task,
        "events": [
          compact_event(s) | {"context": (context or {}).get(str(s.step), {})}
          for s in events
        ],
      }
      if progress:
        request["observer"] = observer_summary(progress, events[-1].step)
      # Ground citations in this exact window. Reject guessed steps independently
      # of the model's structured-output implementation.
      schema = Debrief.model_json_schema()
      steps = [s.step for s in events]
      schema["$defs"]["Feedback"]["properties"]["step"]["enum"] = steps
      raw = await self._call(
        system=brief,
        user=json.dumps(request, ensure_ascii=False),
        output_format=schema,
        temperature=0,
        max_tokens=1600,
      )
      feedback = Debrief.model_validate_json(self._extract_json(raw))
      windows.append(
        {
          "steps": steps,
          "account": feedback.account,
          "items": [f.model_dump() for f in feedback.items if f.step in steps],
          "rejected_citations": sum(f.step not in steps for f in feedback.items),
        }
      )
    return {
      "run_id": run.id,
      "kind": "retrospective text reconstruction",
      "windows": windows,
    }


def review_prompt(directory: Path, manifest: dict) -> str:
  prompt = (directory / "review_inputs" / "debrief.md").read_text(encoding="utf-8")
  if digest(prompt) != manifest.get("debrief_sha256"):
    raise ValueError("The frozen debrief prompt has changed")
  return prompt
