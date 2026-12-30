"""Aggregate completed post-task reviews and optionally lock an adjudicated shortlist."""

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

from app.domain.services.study_recommendations import aggregate, exclusion_reasons
from app.infrastructure.study_materials import digest
from app.infrastructure.study_report import cell
from run_experiment import OUTPUT, write_json

FIELDS = [
  "id",
  "stage",
  "component",
  "topic",
  "verdict",
  "scientific_check",
  "feasible",
  "decision",
  "final_change",
  "expected_effect",
  "review_note",
]


def ranked_issues(report: dict) -> str:
  """Show the same review order as the detailed proposals in the JSON report."""
  if not report["recommendations"]:
    return "No website proposal passed the evidence filter. See the observations held for review."
  lines = [
    "| Rank | Possible issue | Priority | Affected / exposed | Difficulty signals | Severity (0–4) | Proposed change |",
    "|---:|---|---|---:|---:|---:|---|",
  ]
  for rank, item in enumerate(report["recommendations"], start=1):
    lines.append(
      f"| {rank} | {cell(item['hypothesis'])} | {item['priority'].capitalize()} "
      f"| {len(item['affected_runs'])}/{len(item['exposed_runs'])} "
      f"| {len(item['difficulty_candidate_runs'])} "
      f"| {item['median_provisional_severity']:g} | {cell(item['proposed_change'])} |"
    )
  return "\n".join(lines)


def markdown(report: dict) -> str:
  n = len(report["runs"])
  lines = [
    "# CurryBO · candidate improvements",
    "",
    f"{n} recorded runs · {len(report['recommendations'])} candidate themes · {len(report['gaps'])} runs with review gaps.",
    "",
    "Counts describe model runs. Themes are hypotheses pending review. Each run counts once per theme among runs reaching its stage. Coverage gaps can hide issues.",
    "",
    "## Ranked issues",
    "",
    ranked_issues(report),
    "",
    "## Workflow coverage",
    "",
    "| Stage | Reached | Verified |",
    "|---|---:|---:|",
  ]
  for stage, counts in report["milestones"].items():
    verified = counts["verified"] if stage != "interpret" else "manual"
    lines.append(f"| {stage} | {counts['reached']} | {verified} |")
  lines += ["", "## Runs", ""]
  for rid, profile in report["runs"].items():
    lines.append(
      f"- [{cell(profile)} · {rid}]({rid}.review.md) · {report['verified_rounds'][rid]} verified batches"
    )
  if report["recommendations"]:
    lines += ["", "## Proposed tests", ""]
  for rank, rec in enumerate(report["recommendations"], start=1):
    lines.extend(
      [
        f"### {rank}. {rec['stage']} / {rec['component']} / {rec['topic']} · {rec['id']}",
        "",
        f"**{len(rec['affected_runs'])}/{len(rec['exposed_runs'])} exposed runs** · {len(rec['difficulty_candidate_runs'])} with candidate difficulty signals · review priority **{rec['priority']}** · {cell(', '.join(rec['profiles']))}",
        "",
        f"- **Hypothesis** — {cell(rec['hypothesis'])}",
        f"- **Proposed change** — {cell(rec['proposed_change'])}",
        f"- **Expected effect** — {cell(rec['expected_effect'])}",
        "",
      ]
    )
    for item in rec["sources"]:
      lines.append(
        f"- [{cell(item['profile'])} · steps {', '.join(map(str, item['steps']))}]({item['run_id']}.review.md) · {cell(item['observation'])}"
      )
    lines.append("")
  lines += [
    "",
    "## Technical events",
    "",
    cell(report["technical_event_counts"]),
    "",
    "## Retrospective feedback",
    "",
    "These suggestions may overlap with the hypotheses above. They do not add votes or establish that a feature is missing.",
    "",
  ]
  for item in report["retrospective_feedback"]:
    lines.append(
      f"- [{cell(report['runs'][item['run_id']])} · step {item['step']}]({item['run_id']}.review.md) · {item['topic']} · {item['source']} · {cell(item['suggestion'])}"
    )
  if not report["retrospective_feedback"]:
    lines.append("No cited suggestions.")
  return "\n".join(lines) + "\n"


def excluded_observations(records: list[dict]) -> str:
  lines = [
    "# Observations held for review",
    "",
    "These model interpretations do not count toward the website shortlist. Compare the cited actions with the following screen and saved state. A technical flag does not rule out a simultaneous interface problem.",
    "",
  ]
  for record in records:
    for item in record["issues"]:
      stage = record["timeline"]["stages"][item["stage"]]
      reasons = exclusion_reasons(item, stage["first_step"] is not None)
      if not reasons:
        continue
      steps = ", ".join(map(str, item["steps"]))
      lines += [
        f"## [{cell(record['profile'])} · steps {steps}]({record['run_id']}.review.md) · {cell(item['topic'])}",
        "",
        f"- **Held because of** {cell(', '.join(reasons))}",
        f"- **Model account** — {cell(item['observation'])}",
        f"- **Unverified suggestion** — {cell(item['suggestion'])}",
        "",
      ]
  if len(lines) == 4:
    lines.append("No excluded observations.")
  return "\n".join(lines) + "\n"


def propose(directory: Path) -> dict:
  manifest = json.loads((directory / "manifest.json").read_text())
  if directory.name != manifest["experiment_id"]:
    raise ValueError("Experiment identity mismatch")
  if not manifest.get("recording_complete") or (directory / "EXCLUDED.md").exists():
    raise ValueError(
      "Exclude incomplete or invalidated experiments from recommendations. Inspect individual traces instead."
    )
  records = []
  signatures = set()
  for run in manifest["runs"]:
    rid = str(UUID(run["id"]))
    record = json.loads((directory / f"{rid}.findings.json").read_text())
    if record["run_id"] != rid:
      raise ValueError("Review and run IDs differ")
    metadata = record["metadata"]
    if metadata["trace_sha256"] != digest((directory / f"{rid}.json").read_text()):
      raise ValueError("Trace changed after review")
    progress = json.loads((directory / f"{rid}.progress.json").read_text())
    if metadata["progress_sha256"] != digest(json.dumps(progress, sort_keys=True)):
      raise ValueError("Progress changed after review")
    signatures.add(
      (
        metadata["digest"] or metadata["reviewer"],
        metadata["prompt_sha256"],
        record["detector_sha256"],
      )
    )
    records.append(record)
  if len(signatures) != 1:
    raise ValueError(
      "Do not combine reports using different reviewers or detector prompts"
    )
  report = aggregate(records)
  report["experiment_id"] = directory.name
  report["manifest_sha256"] = digest((directory / "manifest.json").read_text())
  path = directory / "recommendations.json"
  if path.exists() and json.loads(path.read_text()) != report:
    raise ValueError(
      "The previous shortlist has different inputs. Preserve it for audit."
    )
  write_json(path, report)
  (directory / "recommendations.md").write_text(markdown(report))
  (directory / "excluded-observations.md").write_text(excluded_observations(records))
  form = directory / "adjudication.csv"
  if not form.exists():
    with form.open("x", newline="") as f:
      writer = csv.DictWriter(f, fieldnames=FIELDS)
      writer.writeheader()
      for item in report["recommendations"]:
        writer.writerow({k: item[k] for k in FIELDS[:4]})
  return report


def freeze(directory: Path, report: dict) -> Path:
  """Human decision is required for every item. Never inspect baseline responses here."""
  form = directory / "adjudication.csv"
  with form.open(newline="") as f:
    decisions = list(csv.DictReader(f))
  expected = {item["id"]: item for item in report["recommendations"]}
  if len(decisions) != len(expected) or {d["id"] for d in decisions} != set(expected):
    raise ValueError("One decision required for each theme")
  for d in decisions:
    if any(d[k] != expected[d["id"]][k] for k in FIELDS[:4]):
      raise ValueError("Theme labels changed")
    if d["decision"] not in ("include", "exclude") or not d["review_note"].strip():
      raise ValueError("Record a decision and review note for every theme")
    if d["decision"] == "include" and (
      d["verdict"] != "supported"
      or d["scientific_check"] != "approved"
      or d["feasible"] != "yes"
      or not d["final_change"].strip()
      or not d["expected_effect"].strip()
    ):
      raise ValueError(
        "Included changes need evidence, scientific approval, feasibility, change and expected effect"
      )
  target = directory / "frozen-shortlist.json"
  payload = {
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "experiment_id": directory.name,
    "report_sha256": digest((directory / "recommendations.json").read_text()),
    "decisions": decisions,
  }
  with target.open("x") as f:
    json.dump(payload, f, indent=2, ensure_ascii=False)
  return target


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("experiment", type=UUID)
  parser.add_argument("--freeze-reviewed", action="store_true")
  args = parser.parse_args()
  directory = OUTPUT / str(args.experiment)
  report = propose(directory)
  print(directory / "recommendations.md")
  if args.freeze_reviewed:
    print(freeze(directory, report))
