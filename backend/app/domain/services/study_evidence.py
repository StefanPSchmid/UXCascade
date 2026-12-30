"""Reconstruct exposure and saved work without consulting the reviewing LLM."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from urllib.parse import urlsplit

from app.domain.entities.experiment import AgentRun
from app.domain.entities.snapshot import EventSnapshot

STAGES = (
  "discover",
  "create",
  "open",
  "configure",
  "rounds_1_3",
  "expand",
  "rounds_4_5",
  "interpret",
)
CAMPAIGN = re.compile(r"^/(?:en|de)/campaigns/(\d+)/?$")
LIST = re.compile(r"^/(?:en|de)/campaigns/?$")


def milestones(run: AgentRun, progress: dict) -> dict:
  """Use pre-action URLs for exposure and post-action records for completion."""
  stages = {
    key: {"first_step": None, "verified_step": None, "state": "unreached"}
    for key in STAGES
  }
  if not run.event_snapshots:
    return {
      "stages": stages,
      "by_step": {},
      "verified_rounds": None,
      "coverage": "no_trace",
    }

  def enter(key, step):
    if stages[key]["first_step"] is None:
      stages[key].update(first_step=step, state="attempted_unfinished")

  def verify(key, step):
    enter(key, step)
    if stages[key]["verified_step"] is None:
      stages[key].update(verified_step=step, state="verified")

  changes = {o["step"]: o["evidence"] for o in progress.get("observations", [])}
  completed = {
    b["verified_step"]: i for i, b in enumerate(progress.get("batches", []), 1)
  }
  stage = "discover"
  by_step = {}
  for s in run.event_snapshots:
    path = urlsplit(s.tab_metadata.url).path
    if stage == "discover" and (LIST.fullmatch(path) or CAMPAIGN.fullmatch(path)):
      verify("discover", s.step)
      stage = "create"
    enter(stage, s.step)
    by_step[str(s.step)] = stage
    evidence = changes.get(s.step, {})
    if s.step == (
      progress.get("first_created_step") or progress.get("first_campaign_step")
    ):
      if stage == "discover":
        verify("discover", s.step)
      verify("create", s.step)
      stage = "open"
    if s.step == progress.get("first_campaign_step"):
      if stage == "discover":
        verify("discover", s.step)
      verify("open", s.step)
      stage = "configure"
    if stage == "configure" and (
      s.step == progress.get("setup_step")
      or evidence.get("status")
      in {"awaiting_recommendations", "wrong_batch_size", "batch_in_progress"}
      or completed.get(s.step) == 1
    ):
      verify(stage, s.step)
      stage = "rounds_1_3"
    if completed.get(s.step) == 3:
      verify("rounds_1_3", s.step)
      stage = "expand"
    if stage == "expand":
      if s.step == progress.get("expansion_step"):
        verify(stage, s.step)
        stage = "rounds_4_5"
      elif completed.get(s.step) == 4:
        # Continuing a campaign does not demonstrate a scope change.
        stage = "rounds_4_5"
        enter(stage, s.step)
    if completed.get(s.step) == 5:
      verify("rounds_4_5", s.step)
      stage = "interpret"
    if stage == "interpret" and s.action.type == "done":
      enter("interpret", s.step)
      stages["interpret"]["state"] = "requires_expert_review"
  if not progress:
    for key in STAGES[2:]:
      stages[key]["state"] = "insufficient_evidence"
  return {
    "stages": stages,
    "by_step": by_step,
    "verified_rounds": progress.get("verified_rounds"),
    "coverage": "observer_gaps"
    if progress.get("observer_gaps")
    else "trace_and_database"
    if progress
    else "trace_only",
    "results_visible_steps": progress.get("results_visible_steps", []),
    "review_flags": progress.get("review_flags", []),
    "workflow_version": progress.get("workflow_version", 1),
    "pending_transfers": (progress.get("observations") or [{}])[-1]
    .get("evidence", {})
    .get("transfers", []),
    "executions": len(progress.get("execution_children", [])),
    **(
      {"skipped_executions": progress.get("skipped_executions", {})}
      if progress.get("workflow_version") == 4
      else {}
    ),
  }


def technical_flag(s: EventSnapshot) -> str | None:
  """Conservative triage. Never turn tool or recording failures into website claims."""
  result = (s.action_result + " " + " ".join(s.errors)).lower()
  if not s.screenshot or s.action.type == "error":
    return "recording_or_inference"
  if (
    s.action.type in {"close", "close_browser_tab"}
    and "fresh tab on the study home page" in result
  ):
    return "last_tab_closed"
  if s.action.type == "measure_reaction":
    try:
      # Preserve the ability to read the old labelled pilot responses.
      if not Decimal(s.action_result.removeprefix("Delta_Delta_G = ")).is_finite():
        return "lab_or_request"
    except InvalidOperation:
      return "lab_or_request"
  if s.action.type == "type" and "differs from typed text" in result:
    # This can also be legitimate reformatting. Check the subsequent screen.
    return "input_value_mismatch"
  if s.action.type == "type" and re.match(
    r"\s*(read_material|measure_reaction|upload_material|copy_material|paste_material)\b",
    s.action.value or "",
  ):
    return "tool_as_text"
  if s.errors or any(
    term in result
    for term in (
      "not available - page",
      "stale element",
      "element not found",
      "timed out",
      "timeout",
      "no such element",
      "could not find element",
      "invalid index",
      "unavailable element",
      "does not exist in browser state",
    )
  ):
    return "browser_or_tool"
  return None
