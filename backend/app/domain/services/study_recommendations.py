"""Descriptive aggregation. One denominator per milestone, one vote per exposed run."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from statistics import median

from app.domain.services.study_evidence import STAGES


def exclusion_reasons(item: dict, exposed: bool) -> list[str]:
  reasons = []
  if item["source"] != "possible_interface":
    reasons.append(item["source"])
  if not item["severity"]:
    reasons.append("zero_severity")
  if not exposed:
    reasons.append("stage_unreached")
  if not item["evidence"] or any(not e["screenshot"] for e in item["evidence"]):
    reasons.append("missing_evidence")
  for e in item["evidence"]:
    if flag := e["technical_flag"]:
      reasons.append(flag)
  return sorted(set(reasons))


def aggregate(records: list[dict]) -> dict:
  if not records or len({r["run_id"] for r in records}) != len(records):
    raise ValueError("Provide unique run IDs from a single experiment")
  exposure = {key: set() for key in STAGES}
  completion = Counter()
  profiles = {}
  review_gaps = {}
  technical = Counter()
  counts = {}
  themes = {}
  feedback = []
  for record in records:
    run = record["run_id"]
    profiles[run] = record["profile"]
    if record["review_gaps"]:
      review_gaps[run] = record["review_gaps"]
    for stage, item in record["timeline"]["stages"].items():
      if item["first_step"] is not None:
        exposure[stage].add(run)
      if item["state"] == "verified":
        completion[stage] += 1
    technical.update(e["technical_flag"] for e in record["technical_events"])
    counts[run] = record["timeline"]["verified_rounds"]
    for item in record["retrospective_feedback"]:
      feedback.append({"run_id": run, **item})
    for item in record["issues"]:
      stage = item["stage"]
      if exclusion_reasons(item, run in exposure[stage]):
        continue
      # This coarse code groups related proposals for review. Keep all source
      # descriptions so distinct mechanisms can be split by a human coder.
      key = (stage, item["component"], item["topic"], item["upt_code"])
      group = themes.setdefault(key, [])
      group.append({"run_id": run, "profile": profiles[run], **item})
  recommendations = []
  for key, items in sorted(themes.items()):
    stage, component, topic, upt = key
    affected = sorted({x["run_id"] for x in items})
    candidates = sorted({x["run_id"] for x in items if x["difficulty_candidate"]})
    severity = median(
      max(x["severity"] for x in items if x["run_id"] == r) for r in affected
    )
    priority = "inspect"
    if len(candidates) >= 2 and severity >= 3:
      priority = "high"
    elif len(affected) >= 2 or candidates:
      priority = "medium"
    representative = max(
      items, key=lambda x: (x["difficulty_candidate"], x["severity"])
    )
    recommendations.append(
      {
        "id": sha256("|".join(key).encode()).hexdigest()[:10],
        "stage": stage,
        "component": component,
        "topic": topic,
        "upt_code": upt,
        "affected_runs": affected,
        "exposed_runs": sorted(exposure[stage]),
        "difficulty_candidate_runs": candidates,
        "profiles": sorted({profiles[r] for r in affected}),
        "priority": priority,
        "median_provisional_severity": severity,
        "proposed_change": representative["suggestion"],
        "expected_effect": representative["expected_effect"],
        "hypothesis": representative["hypothesis"],
        "sources": items,
        "requires_scientific_review": True,
      }
    )
  recommendations.sort(
    key=lambda i: (
      {"high": 0, "medium": 1, "inspect": 2}[i["priority"]],
      -len(i["affected_runs"]),
      i["id"],
    )
  )
  return {
    "runs": profiles,
    "verified_rounds": counts,
    "milestones": {
      s: {"reached": len(exposure[s]), "verified": completion[s]} for s in STAGES
    },
    "recommendations": recommendations,
    "technical_event_counts": dict(technical),
    "retrospective_feedback": feedback,
    "gaps": review_gaps,
    "status": "exploratory_pending_review",
  }
