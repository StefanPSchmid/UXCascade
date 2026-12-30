"""Read-only CurryBO evidence and browser tools scoped to one study session."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import asyncpg
from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict

from app.domain.services.currybo_lab import CurryBOLab
from app.domain.services.currybo_progress import CampaignProgress, SavedRun
from app.infrastructure.currybo_login import ENV_FILE, LOCAL_HOME, START_PAGES

if TYPE_CHECKING:
  from browser_use import BrowserSession, Tools


class StudyError(RuntimeError):
  """Safe to display on the researcher's console."""


def database_url() -> str:
  source = dotenv_values(ENV_FILE, interpolate=False).get("DATABASE_URL")
  if source:
    url = urlsplit(source)
    if (
      url.scheme in {"postgresql", "postgres"}
      and url.hostname in {"localhost", "127.0.0.1", "::1"}
      and url.port == 5433
      and url.path == "/currybo"
    ):
      return url._replace(query="", fragment="").geturl()
  raise StudyError(
    "Expected the local CurryBO database on port 5433 in currybo-webapp/.env.local"
  )


def check_study_mode(start_url: str = LOCAL_HOME) -> None:
  if start_url not in START_PAGES:
    raise StudyError("Invalid local study URL")
  database_url()
  client = HTTPConnection("localhost", urlsplit(start_url).port, timeout=30)
  try:
    client.request("HEAD", "/datasets/denmark_full.csv")
    response = client.getresponse()
    if response.status == 404 and response.getheader("X-CurryBO-Study") == "restricted":
      return
  except (OSError, HTTPException):
    pass
  finally:
    client.close()
  raise StudyError(
    f"Study downloads must be blocked. Use npm run dev:study for {start_url}."
  )


RUNS = """
SELECT r.id, r."parentId" AS parent_id, r.options, r.measurements, r.objectives,
       r.results, (SELECT COALESCE(json_agg(json_build_object(
       'id', col.id, 'name', col.name, 'columnType', col."columnType",
       'dataType', col."dataType")), '[]'::json)
       FROM "Column" col WHERE col."runId" = r.id) AS columns
FROM "Run" r JOIN "Campaign" c ON r."campaignId" = c.id
WHERE c.email = $1 AND c.id = $2 ORDER BY r.id
"""


def saved_run(row) -> SavedRun:
  """Resolve per-run column IDs, independently of names and chemical meaning."""
  invalid = SavedRun(row["id"], row["parent_id"], {}, [], [], False)
  try:
    columns = json.loads(row["columns"])
    names = {col["id"]: col["name"] for col in columns}
    roles = {col["name"]: col["columnType"] for col in columns}
    if not columns or len(roles) != len(columns):
      return invalid

    def table(field: str) -> dict[str, list[str]]:
      cells = json.loads(row[field])
      result = {names[c["columnId"]]: c["values"] for c in cells}
      if len(result) != len(cells) or any(
        not isinstance(v, list) for v in result.values()
      ):
        raise ValueError("Incomplete columns")
      return result

    options = table("options")
    data = table("measurements")
    if data and data.keys() != roles.keys():
      return invalid
    measurements = [
      dict(zip(data, values)) for values in zip(*data.values(), strict=True)
    ]
    objectives = json.loads(row["objectives"]) or []
    minimized = any(
      p.get("option") == "maximize" and p.get("value") is False
      for obj in objectives
      for p in obj.get("params", [])
    )
    results = json.loads(row["results"]) if row["results"] else {}
    points = [
      entry.get("point", {}) for entry in (results or {}).get("next_points", [])
    ]
    return SavedRun(
      row["id"],
      row["parent_id"],
      options,
      measurements,
      points,
      bool(options and measurements and objectives),
      roles,
      minimized,
    )
  except (ValueError, KeyError, TypeError, AttributeError):
    return invalid


async def _owned_rows(email: str, campaign: int | None):
  """A list view needs only evidence that this fresh test account saved a campaign."""
  if not re.fullmatch(r"uxagent[0-9]{12}@test\.local", email):
    raise StudyError("Missing verified test identity")
  try:
    connection = await asyncpg.connect(
      database_url(),
      timeout=5,
      command_timeout=5,
      server_settings={"default_transaction_read_only": "on"},
    )
    try:
      if campaign is None:
        return await connection.fetch(
          'SELECT id FROM "Campaign" WHERE email=$1 LIMIT 1', email
        )
      return await connection.fetch(RUNS, email, campaign)
    finally:
      await connection.close()
  except (OSError, asyncpg.PostgresError, asyncpg.InterfaceError) as exc:
    raise StudyError("Could not read the local CurryBO campaign") from exc


async def read_campaign(email: str, campaign: int) -> list[SavedRun]:
  return [saved_run(row) for row in await _owned_rows(email, campaign)]


async def campaign_visible(session: BrowserSession) -> bool:
  """Read-only check. A valid campaign URL can also show a server error."""
  try:
    page = await session.get_current_page()
    if page is None:
      return False
    return (
      await page.evaluate("""() => Boolean(
      document.querySelector('h1') &&
      document.querySelector('[role="tab"]') &&
      document.querySelector('[role="tabpanel"] input, [role="tabpanel"] button')
    ) ? "loaded" : "pending" """)
    ) == "loaded"
  except RuntimeError:
    return False


class Reaction(BaseModel):
  model_config = ConfigDict(extra="forbid")
  catalyst: str
  imine: str
  thiol: str


@dataclass(frozen=True)
class Study:
  lab: CurryBOLab
  update: str
  imines: Path
  directory: Path
  start_url: str = LOCAL_HOME
  history_items: int | None = None
  settle_seconds: float = 1.0
  pilot_tools: bool = False
  wait_for_idle: bool = False


class StudySession:
  """Keep every account's pending measurements and material release independent."""

  def __init__(self, study: Study, run_id: str, materials: dict[str, Path]):
    self.study = study
    self.path = study.directory / f"{run_id}.progress.json"
    self.materials = materials
    self.progress = CampaignProgress(
      study.lab.materials(release=False), study.lab.materials(release=True)["Imine"]
    )
    self.initial_options: dict | None = None
    self.copies: dict[str, str] = {}
    self.results_steps: list[int] = []
    self.results_campaigns: dict[int, int] = {}
    self.observer_gaps: list[int] = []
    self.email = ""
    self.completion_steps: list[int] = []
    self.last_step = 0
    self.release_step: int | None = None
    self.first_campaign_step: int | None = None
    self.first_created_step: int | None = None
    self.setup_step: int | None = None
    self.expansion_step: int | None = None
    self.observations: list[dict] = []
    self.context: dict[str, dict] = {}

  def record_target(
    self, step: int, selector: str | None, nodes: dict, goal: str | None
  ) -> None:
    """Save limited pre-action evidence, including unresolved model targets."""
    match = re.fullmatch(r"\[data-index='([0-9]+)'\]", selector or "")
    item = {"reported_goal": (goal or "")[:320]}
    if match:
      node = nodes.get(int(match[1]))
      item["index_found"] = node is not None
      if node is not None:
        attrs = node.attributes or {}
        item["tag"] = node.tag_name
        if attrs.get("type") != "password":
          item["name"] = (getattr(node.ax_node, "name", "") or "")[:100]
          item["placeholder"] = attrs.get("placeholder", "")[:100]
    self.context[str(step)] = item

  async def _campaign(self, session: BrowserSession) -> int | None:
    url = urlsplit(await session.get_current_page_url())
    match = re.fullmatch(r"/(?:de|en)/campaigns/([0-9]{1,10})/?", url.path)
    if (
      url.scheme == "http"
      and url.netloc == urlsplit(self.study.start_url).netloc
      and match
    ):
      number = int(match[1])
      if 0 < number <= 2147483647:
        return number
    return None

  async def collect_copy(self, session: BrowserSession, step: int) -> str:
    """A literal paste buffer. Never inspect page elements, proposals or lab data."""
    if not self.study.pilot_tools:
      return ""
    try:
      page = await session.get_current_page()
      if not page:
        return ""
      value = await page.evaluate(
        """(origin) => location.origin === origin && window.__uxTakeCopy
            ? window.__uxTakeCopy() : ''""",
        f"http://{urlsplit(self.study.start_url).netloc}",
      )
    except (RuntimeError, OSError, TimeoutError):
      return ""
    if not value or len(value) > 2048 or "\n" in value or "\t" in value:
      return ""
    ref = f"@clip{step}"
    self.copies[ref] = value
    return f"Clipboard history {ref} = {value}"

  def register(self, tools: Tools) -> None:
    @tools.action(
      "Return ΔΔG‡ for a reaction specified by catalyst, imine and thiol SMILES.",
      param_model=Reaction,
    )
    async def measure_reaction(params: Reaction):
      reaction = {
        "Catalyst": params.catalyst,
        "Imine": params.imine,
        "Thiol": params.thiol,
      }
      if self.study.pilot_tools:
        reaction = {
          role: self.copies.get(text.strip(), text) for role, text in reaction.items()
        }
      lab = self.study.lab
      try:
        value = lab.lookup(reaction)
      except ValueError:
        return "Unknown reaction"
      canonical = dict(zip(lab.fields, lab.key(reaction, expanded=True)))
      self.progress.record_lab(canonical, value, self.last_step + 1)
      return str(value)

  async def _observe(self, session: BrowserSession, step: int) -> int | None:
    current = self.progress
    campaign = await self._campaign(session)
    if campaign is not None:
      runs = await read_campaign(self.email, campaign)
      if runs:
        self.first_created_step = self.first_created_step or step
        if self.first_campaign_step is None and await campaign_visible(session):
          self.first_campaign_step = step
      self.initial_options = current.initial_options_evidence(runs)
      current.observe(campaign, runs, step)
      if (
        runs
        and any(r.parent_id for r in runs)
        and current.campaign_id in (None, campaign)
      ):
        page = await session.get_current_page()
        if (
          page
          and await page.evaluate("""() => [...document.querySelectorAll(
          '[role="tabpanel"] [role="alert"]'
        )].some(el => {
          const box = el.getBoundingClientRect();
          return el.querySelector('button') && box.width && box.bottom > 0 && box.top < innerHeight;
        }) ? 'visible' : 'absent'""")
          == "visible"
        ):
          self.results_steps.append(step)
          self.results_campaigns[step] = campaign
    elif self.first_created_step is None:
      url = urlsplit(await session.get_current_page_url())
      if (
        url.scheme == "http"
        and url.netloc == urlsplit(self.study.start_url).netloc
        and re.fullmatch(r"/(?:en|de)/campaigns/?", url.path)
        and await _owned_rows(self.email, None)
      ):
        self.first_created_step = step
    return campaign

  async def refresh(self, session: BrowserSession, step: int) -> str | None:
    """Observe after each action. A missing observation must not interrupt the actor."""
    self.last_step = step
    self.initial_options = None
    current = self.progress
    try:
      campaign = await self._observe(session, step)
    except (StudyError, RuntimeError, OSError):
      self.observer_gaps.append(step)
      campaign = None
    if current.setup_observed and self.setup_step is None:
      self.setup_step = step
    if not current.expanded:
      self.expansion_step = None
    elif self.expansion_step is None:
      self.expansion_step = step
    if current.rounds > len(self.completion_steps):
      self.completion_steps.append(step)
    update = None
    if current.rounds >= 3 and self.release_step is None:
      self.release_step = step
      file = self.study.imines
      self.materials[file.name] = file
      update = f"{self.study.update}\nNew study file: {file.name}"
    pending = current.pending
    evidence = {
      "campaign_id": campaign,
      "initial_options": self.initial_options,
      "status": current.status,
      "verified_rounds": current.rounds,
      "pending_child": pending.child if pending else None,
      "executions": len(current.executions),
      "proposal_counts": {str(k): v for k, v in current.execution_sizes.items()},
      "review_flags": sorted(current.flags),
      "saved": pending.saved if pending else 0,
      "matched": pending.matched if pending else 0,
      "transfers": pending.checks if pending else [],
    }
    if not self.observations or self.observations[-1]["evidence"] != evidence:
      self.observations.append({"step": step, "evidence": evidence})
    results_steps = [
      i
      for i in self.results_steps
      if current.campaign_id in (None, self.results_campaigns[i])
    ]
    report = {
      "campaign_id": current.campaign_id,
      "first_campaign_step": self.first_campaign_step,
      "first_created_step": self.first_created_step,
      "setup_step": self.setup_step,
      "expansion_step": self.expansion_step,
      "verified_rounds": current.rounds,
      "batches": [
        {
          "parent": b.parent,
          "child": b.child,
          "baseline_rows": b.baseline,
          "added_rows": b.saved,
          "transfers": b.checks,
          "verified_step": s,
        }
        for b, s in zip(current.completed, self.completion_steps, strict=True)
      ],
      "release_step": self.release_step,
      "expanded": current.expanded,
      "workflow_version": 4,
      "skipped_executions": {str(k): v for k, v in current.skipped.items()},
      "workflow_steps_observed": bool(
        current.rounds == 5
        and current.expanded
        and self.first_campaign_step
        and results_steps
      ),
      "results_visible_steps": results_steps,
      "observer_gaps": self.observer_gaps,
      "review_flags": sorted(current.flags),
      "execution_children": sorted(current.executions),
      "proposal_counts": {str(k): v for k, v in current.execution_sizes.items()},
      "interpretation_requires_review": True,
      "observations": self.observations,
      "browser_context": self.context,
    }
    temp = self.path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temp.replace(self.path)
    return update
