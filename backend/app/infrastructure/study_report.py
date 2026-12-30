"""Portable step evidence for researchers. No network except the configured local MinIO."""

from __future__ import annotations

import html
import re
from http.client import HTTPConnection, HTTPException
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image

from app.core.config import settings
from app.domain.entities.experiment import AgentRun


def cell(value) -> str:
  # Model output is data. Prevent embedded HTML, links and broken table cells.
  text = html.escape(" ".join(str(value).split()))
  return (
    text.replace("|", "&#124;")
    .replace("[", "&#91;")
    .replace("]", "&#93;")
    .replace("`", "&#96;")
    .replace("*", "&#42;")
    .replace("_", "&#95;")
  )


def archive_image(url: str, base: Path) -> Path | None:
  origin = urlsplit(settings.MINIO_PUBLIC_URL)
  target = urlsplit(url)
  if (
    origin.scheme != "http"
    or origin.hostname not in {"localhost", "127.0.0.1", "::1"}
    or target.scheme != origin.scheme
    or target.netloc != origin.netloc
    or target.query
    or target.fragment
    or not re.fullmatch(
      r"/" + re.escape(settings.MINIO_BUCKET) + r"/steps/[0-9a-f-]{36}\.png",
      target.path,
    )
  ):
    return None
  for ext in (".png", ".jpg"):
    if base.with_suffix(ext).exists():
      return base.with_suffix(ext)
  client = HTTPConnection(origin.hostname, origin.port, timeout=6)
  try:
    client.request("GET", target.path)
    response = client.getresponse()
    if response.status != 200:
      return None
    data = response.read(12 * 1024 * 1024)
    with Image.open(BytesIO(data)) as image:
      if image.format not in ("PNG", "JPEG"):
        return None
      destination = base.with_suffix(".png" if image.format == "PNG" else ".jpg")
      image.verify()
    destination.write_bytes(data)
    return destination
  except (OSError, ValueError, HTTPException, SyntaxError):
    return None
  finally:
    client.close()


def transfer_summary(timeline: dict) -> str:
  pending = timeline.get("pending_transfers", [])
  message = f"Optimizer executions observed · {timeline.get('executions', 0)}. Each verified round requires all three lab results saved against the proposed reactions."
  if skipped := timeline.get("skipped_executions"):
    message += f" Excluded {len(skipped)} off-size execution(s) before recovery. Inspect departures from the planned sequence."
  if pending:
    matched = sum(item["status"] == "matched" for item in pending)
    statuses = ", ".join(
      f"{item['proposal']} {item['status'].replace('_', ' ')}" for item in pending
    )
    message += f" Pending round · {matched}/3 matched ({statuses})."
  return message


def render_run(
  directory: Path, run: AgentRun, profile: str, report: dict, archive: bool
) -> Path:
  from app.agents.study_review import compact_event

  timeline = report["timeline"]
  folder = directory / "evidence" / run.id
  links = {}
  if archive:
    folder.mkdir(parents=True, exist_ok=True)
    for event in run.event_snapshots:
      file = archive_image(event.screenshot, folder / f"step-{event.step:03}")
      if file:
        links[event.step] = file.relative_to(directory).as_posix()

  def step(n):
    return f"[{n}]({links[n]})" if n in links else str(n)

  lines = [
    f"# Pilot record · {cell(profile)}",
    "",
    f"Run `{run.id}` · {len(run.event_snapshots)} actions · {len(links)} local screenshots",
    "",
    f"Browser success flag **{run.success}** · Verified batches **{timeline['verified_rounds']}** of 5.",
    "",
    "Check whether the user found the results and explained what they thought the display meant. Check measurement transfers separately from the ungraded optimum. Unreached stages carry no evidence of ease or difficulty.",
    "",
    "## Milestones",
    "",
    "| Stage | First evidence | Verified | Status |",
    "|---|---:|---:|---|",
  ]
  if run.success and timeline["verified_rounds"] != 5:
    lines[5:5] = [
      "**Discrepancy** — The browser returned success without five verified batches. Inspect the final response before coding the outcome.",
      "",
    ]
  if timeline.get("workflow_version", 1) >= 2:
    lines[5:5] = [
      transfer_summary(timeline)
      if timeline.get("workflow_version", 1) >= 3
      else "Counts reflect saved workflow steps. A panel in view does not prove understanding.",
      f"Results panel in view after steps {timeline['results_visible_steps'] or '—'}.",
      f"Checks for the reviewer · {cell(', '.join(timeline['review_flags']) or 'none')}",
      "",
    ]
  for stage, record in timeline["stages"].items():
    lines.append(
      f"| {stage} | {record['first_step'] or '—'} | {record['verified_step'] or '—'} | {record['state']} |"
    )
  lines.extend(
    [
      "",
      "## Recorded actions",
      "",
      "Step links open the screen before that action. Compare the next screenshot for its effect. The step table abbreviates long values.",
      "",
      "| Step | Page | Action and target | Recorded result | Technical flag |",
      "|---:|---|---|---|---|",
    ]
  )
  for s in run.event_snapshots:
    e = compact_event(s)
    target = " ".join(filter(None, [e["action"], e["target"], e["value"][:85]]))
    flag = next(
      (x["technical_flag"] for x in report["technical_events"] if x["step"] == s.step),
      "",
    )
    outcome = " ".join([e["result"], *e["errors"]])[:165]
    lines.append(
      f"| {step(s.step)} | {cell(e['page'])} | {cell(target)} | {cell(outcome)} | {flag} |"
    )
  lines += [
    "",
    "## Candidate findings",
    "",
    "A model suggested these interpretations from text. Check the cited screenshots before coding a difficulty. Technical flags require separate review.",
    "",
  ]
  if not report["issues"]:
    lines.append("No eligible issue citations were returned. Check review gaps below.")
  for item in report["issues"]:
    lines += [
      f"### {item['topic']} · {item['source']} · steps "
      + ", ".join(step(n) for n in item["steps"]),
      "",
      f"- **Model account** — {cell(item['observation'])}",
      f"- **Hypothesis** — {cell(item['hypothesis'])}",
      f"- **Proposed test** — {cell(item['suggestion'])} {cell(item['expected_effect'])}",
      f"- **Coding** — {item['signal']} · {item['upt_code']} · {item['status']}",
      "",
    ]
  lines += [
    "",
    "## Retrospective suggestions",
    "",
    "These are a separate reconstruction of the chemist perspective. They are not independent replications.",
    "",
  ]
  for item in report["retrospective_feedback"]:
    lines.append(
      f"- Step {step(item['step'])} · {item['source']} · {cell(item['observation'])} {cell(item['suggestion'])}"
    )
  if not report["retrospective_feedback"]:
    lines.append("No cited suggestions.")
  lines += [
    "",
    "## Evidence quality",
    "",
    f"Local images available for {len(links)} of {len(run.event_snapshots)} steps. See the run JSON for original screenshot URLs.",
  ]
  for gap in report["review_gaps"]:
    lines.append(
      f"- Window starting at {gap['first_step']} · {gap['stage']} · {gap['error']}"
    )
  path = directory / f"{run.id}.review.md"
  path.write_text("\n".join(lines) + "\n", encoding="utf-8")
  if archive:
    portable_report(directory, run, profile, report, links)
  return path


def portable_report(
  directory: Path,
  run: AgentRun,
  profile: str,
  report: dict,
  links: dict,
  *,
  forecast_dir: Path | None = None,
) -> None:
  import base64
  import json

  from app.agents.study_review import compact_event

  def read(name):
    path = directory / name
    return json.loads(path.read_text()) if path.exists() else {}

  from app.sites import recorded_site

  manifest = read("manifest.json")
  site = recorded_site(manifest) if forecast_dir else None
  progress = read(f"{run.id}.progress.json")
  prompts = read(f"{run.id}.prompts.json")
  questions = directory / "review_inputs/debrief.md"
  events = []
  for s in run.event_snapshots:
    event = compact_event(s)
    target = progress.get("browser_context", {}).get(str(s.step), {})
    path = directory / links[s.step] if s.step in links else None
    image = ""
    if path and forecast_dir:
      import os

      image = os.path.relpath(path, forecast_dir)
    elif path:
      mime = "image/png" if path.suffix == ".png" else "image/jpeg"
      image = "data:" + mime + ";base64," + base64.b64encode(path.read_bytes()).decode()
    flag = next(
      (x["technical_flag"] for x in report["technical_events"] if x["step"] == s.step),
      "",
    )
    notes = [i["observation"] for i in report["issues"] if s.step in i["steps"]]
    identified = " · ".join(
      filter(
        None,
        [
          target.get("tag"),
          target.get("name"),
          "Placeholder " + target["placeholder"] if target.get("placeholder") else None,
        ],
      )
    )
    events.append(
      dict(
        step=s.step,
        page=event["page"],
        stage=report["timeline"]["by_step"][str(s.step)],
        image=image,
        control=identified
        or (
          "Index unavailable"
          if target.get("index_found") is False
          else "No label recorded"
        ),
        action=" ".join(
          filter(None, [event["action"], event["target"], event["value"]])
        ),
        result=" ".join([event["result"], *event["errors"]]).strip()
        or "No text result recorded",
        flag=f"Check instrumentation · {flag}" if flag else "",
        note=(
          ("Prediction · " if forecast_dir else "Model hypothesis · ") + " ".join(notes)
        )
        if notes
        else "No cited issue at this step.",
      )
    )
  release = progress.get("release_step")
  suggestions = (
    report["predictions"].copy()
    if forecast_dir
    else [
      f"Steps {i['steps']} · {i['source']}\n{i['hypothesis']}\n{i['suggestion']}\n{i['expected_effect']}"
      for i in report["issues"]
    ]
  )
  suggestions += [
    f"Retrospective · step {i['step']} · {i['source']}\n{i['observation']}\n{i['suggestion']}"
    for i in report["retrospective_feedback"]
  ]
  if progress.get("workflow_version", 1) >= 2:
    suggestions.insert(
      0,
      f"Process only · Results panel in view after steps {progress.get('results_visible_steps') or '—'}. Review flags · {', '.join(progress.get('review_flags', [])) or 'none'}. Check interpretation separately. The optimum is ungraded.",
    )
  if progress.get("workflow_version", 1) >= 3:
    suggestions.insert(0, transfer_summary(report["timeline"]))
  data = dict(
    events=events,
    identity=f"{manifest.get('config', {}).get('model', '')} · {profile} · {run.id} · Local record, no network requests",
    outcome=f"{profile} · {len(events)} steps · "
    + (
      site.outcome(progress)
      if site
      else f"{progress.get('verified_rounds', '?')}/5 batches verified"
    ),
    prompt=prompts.get("system", "") + "\n\n" + prompts.get("task", run.goal),
    questions=report["review_questions"]
    if site and site.key == "website"
    else (
      f"Released after step {release}"
      if release
      else "Scope update withheld during this run"
    )
    + "\n\n"
    + manifest.get("after_round_3", {}).get("brief", "")
    + "\n\nRetrospective only\n"
    + (
      report["review_questions"]
      if forecast_dir
      else questions.read_text()
      if questions.exists()
      else ""
    ),
    findings="\n\n".join(suggestions) or "No suggestions with eligible evidence.",
  )
  template = Path(__file__).with_name("templates") / "study_review.html"
  output = template.read_text().replace(
    "__RECORD__", json.dumps(data, ensure_ascii=True).replace("<", "\\u003c")
  )
  if forecast_dir:
    output = output.replace("img-src data:;", "img-src data: 'self' file:;")
  if site and site.key == "website":
    output = (
      output.replace("CurryBO · Pilot review", "Website · Pilot review", 1)
      .replace("CurryBO campaign review", "Website review", 1)
      .replace("Scope update and retrospective questions", "Review questions", 1)
    )
  ((forecast_dir or directory) / f"{run.id}.review.html").write_text(
    output, encoding="utf-8"
  )
