"""Generate review candidates while keeping observations separate from interpretation."""

from __future__ import annotations

import re

from app.agents.issue_detector_agent import IssueDetectorAgent
from app.agents.study_review import compact_event, observer_summary, review_windows
from app.agents.tagging_agent import TaggingAgent
from app.domain.entities.experiment import AgentRun
from app.domain.entities.snapshot import EventSnapshot
from app.domain.services.study_evidence import milestones, technical_flag
from app.domain.value_objects.study_issue import StudyIssue


def evidence(s: EventSnapshot) -> dict:
  return compact_event(s) | {
    "screenshot": s.screenshot,
    "technical_flag": technical_flag(s),
  }


def assess(
  item: StudyIssue, events: list[EventSnapshot], timeline: dict
) -> dict | None:
  index = {s.step: s for s in events}
  ids = sorted(set(item.steps))
  if not ids or not set(ids) <= index.keys():
    return None
  steps = [index[i] for i in ids]
  stages = {timeline["by_step"][str(i)] for i in ids}
  if len(stages) != 1:
    return None
  stage = stages.pop()
  technical = any(technical_flag(s) for s in steps) or all(
    s.action.type
    in (
      "read_material",
      "copy_material",
      "measure_reaction",
      "write_note",
      "read_notes",
      "read_clipboard",
    )
    for s in steps
  )
  signal = item.signal
  if signal in ("explicit_difficulty", "help_request"):
    if len(item.quote.strip()) < 5 or not any(
      s.action.type == "done"
      and item.quote in ((s.action.value or "") + " " + s.action_result)
      for s in steps
    ):
      signal = "observation"
  if signal == "three_failed_attempts":
    # Repetition or an analyst's conjecture alone cannot establish failed attempts.
    failures = [
      s
      for s in steps
      if s.action.type not in ("scroll", "wait", "done")
      and (
        s.errors
        or re.search(
          r"\b(error|failed|invalid|rejected|unable|cannot|could not|not found|not available)\b",
          s.action_result,
          re.I,
        )
      )
    ]
    if len(failures) < 3:
      signal = "observation"
  source = (
    "agent_or_tool" if technical or item.component == "browser_tools" else item.source
  )
  verified = timeline["stages"][stage]["verified_step"]
  return {
    **item.model_dump(),
    "steps": ids,
    "stage": stage,
    "signal": signal,
    "source": source,
    "status": "technical_review" if source == "agent_or_tool" else "needs_review",
    "difficulty_candidate": source != "agent_or_tool" and signal != "observation",
    "evidence": [evidence(s) for s in steps],
    "later_stage_completion": verified if verified and verified > ids[-1] else None,
  }


async def retry_missing_tags(run: AgentRun, result: dict, *, study_client=None) -> None:
  """Repair unaligned tag windows without re-generating or selecting issues."""
  tagger = TaggingAgent(study_client=study_client)
  invalid = {g["first_step"] for g in result["review_gaps"] if g["stage"] == "tags"}
  if not invalid:
    return
  rows = {row["step"]: row for row in result["intent_tags"]}
  for events in review_windows(run.event_snapshots):
    if events[0].step in invalid:
      tags = await tagger.run([s.reasoning[:300] for s in events], strict=True)
      for event, row in zip(events, tags, strict=True):
        rows[event.step]["tags"] = row
  result["review_gaps"] = [g for g in result["review_gaps"] if g["stage"] != "tags"]
  result["retagged_windows"] = sorted(invalid)


async def detect(
  run: AgentRun,
  progress: dict,
  debrief: dict,
  *,
  study_client=None,
  retry_from: dict | None = None,
) -> dict:
  timeline = milestones(run, progress)
  technical = []
  annotations = []
  proposals = []
  problems = [
    {"stage": "observer", "first_step": step, "error": "observation_missing"}
    for step in progress.get("observer_gaps", [])
  ]
  retry_windows = set()
  if retry_from is not None:
    # Preserve all previous calls except issue windows with no usable response.
    if retry_from["run_id"] != run.id or retry_from["timeline"] != timeline:
      raise ValueError("Cannot retry a different recording")
    retry_windows = {
      g["first_step"]
      for g in retry_from["review_gaps"]
      if g["stage"] == "issues" and g["error"] != "invalid_or_cross_stage_citation"
    }
    if not retry_windows:
      return retry_from
    proposals = list(retry_from["issues"])
    problems.extend(
      g
      for g in retry_from["review_gaps"]
      if g["stage"] == "tags"
      or (g["stage"] == "issues" and g["first_step"] not in retry_windows)
    )
    prior_tags = {entry["step"]: entry["tags"] for entry in retry_from["intent_tags"]}
  tagger = TaggingAgent(study_client=study_client)
  detector = IssueDetectorAgent(study_client=study_client)
  last_preview = None
  for events in review_windows(run.event_snapshots):
    # Use the original tagger to characterize intent. Do not feed inferred tags or
    # debrief conclusions to the independent issue detector.
    if retry_from is not None:
      tags = [prior_tags[s.step] for s in events]
    else:
      tags = [[] for _ in events]
      try:
        tags = await tagger.run([s.reasoning[:300] for s in events], strict=True)
      except Exception as exc:
        problems.append(
          {"stage": "tags", "first_step": events[0].step, "error": type(exc).__name__}
        )
    records = []
    for s, row in zip(events, tags, strict=True):
      stage = timeline["by_step"][str(s.step)]
      annotations.append({"step": s.step, "stage": stage, "tags": row})
      flag = technical_flag(s)
      context = progress.get("browser_context", {}).get(str(s.step), {})
      # A mismatch needs review, even when the browser reports a successful action.
      if re.match(
        r"^click\b", context.get("reported_goal", ""), re.I
      ) and s.action.type in {
        "type",
        "read_material",
        "copy_material",
        "measure_reaction",
        "upload_material",
        "paste_material",
      }:
        flag = flag or "goal_action_mismatch"
      if context.get("index_found") is False:
        flag = flag or "unavailable_index"
      if s.action.type == "type" and context.get("tag") in {
        "svg",
        "button",
        "a",
        "img",
        "option",
        "select",
      }:
        flag = flag or "invalid_input_target"
      if (
        s.action.type == "read_material"
        and s.action.value
        and last_preview == s.action.value
      ):
        flag = flag or "repeated_preview"
      last_preview = s.action.value if s.action.type == "read_material" else None
      if flag:
        technical.append(evidence(s) | {"stage": stage, "technical_flag": flag})
      records.append(
        compact_event(s)
        | {
          "stage": stage,
          "technical_flag": flag,
          "context": context,
          "results_panel_in_view": s.step in timeline["results_visible_steps"],
          "workflow_review_flags": next(
            (
              o["evidence"].get("review_flags", [])
              for o in progress.get("observations", [])
              if o["step"] == s.step
            ),
            [],
          ),
          "verified_at_step": [
            name
            for name, stage_record in timeline["stages"].items()
            if stage_record["verified_step"] == s.step
          ],
          "observer": observer_summary(progress, s.step) if progress else None,
          "saved_batches": sum(
            1 for b in progress.get("batches", []) if b["verified_step"] <= s.step
          ),
          "campaign_saved": bool(
            progress.get("first_created_step")
            and progress["first_created_step"] <= s.step
          ),
        }
      )
    if retry_from is not None and events[0].step not in retry_windows:
      continue
    try:
      result = await detector.study_issues(records)
    except Exception as exc:
      problems.append(
        {"stage": "issues", "first_step": events[0].step, "error": type(exc).__name__}
      )
      continue
    for item in result.issues:
      if candidate := assess(item, events, timeline):
        flags = {e["step"]: e["technical_flag"] for e in technical}
        if any(i in flags for i in candidate["steps"]):
          candidate.update(
            source="agent_or_tool",
            status="technical_review",
            difficulty_candidate=False,
          )
          for entry in candidate["evidence"]:
            entry["technical_flag"] = flags.get(entry["step"])
        proposals.append(candidate)
      else:
        problems.append(
          {
            "stage": "issues",
            "first_step": events[0].step,
            "error": "invalid_or_cross_stage_citation",
          }
        )
  # Keep separate model retrospective feedback traceable even if the detector disagrees.
  feedback = []
  for window in debrief["windows"]:
    if window.get("rejected_citations"):
      problems.append(
        {
          "stage": "debrief",
          "first_step": window["steps"][0],
          "error": "invalid_citation",
        }
      )
    for item in window["items"]:
      event = run.get_snapshot_at_step(item["step"])
      if event and event.step in window["steps"]:
        feedback.append(
          item
          | {"stage": timeline["by_step"][str(event.step)], "evidence": evidence(event)}
        )
  if retry_from is not None:
    return retry_from | {
      "issues": sorted(proposals, key=lambda item: min(item["steps"])),
      "review_gaps": problems,
      "retried_issue_windows": sorted(retry_windows),
    }
  return {
    "run_id": run.id,
    "timeline": timeline,
    "intent_tags": annotations,
    "technical_events": technical,
    "issues": proposals,
    "retrospective_feedback": feedback,
    "review_gaps": problems,
    "task_success_claim": run.success,
    "requires_human_review": True,
  }
