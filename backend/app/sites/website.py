"""Website interaction and review without access to application internals."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parents[2] / "experiments"


@dataclass(frozen=True)
class WebsiteStudy:
  directory: Path
  start_url: str
  history_items: int | None = None
  wait_for_idle: bool = False
  settle_seconds = 0.0
  requires_login = False
  pilot_tools = False
  tool_instructions = ""
  route_pattern = r"^/.*$"

  def session(self, run_id, materials):
    return WebsiteSession(self, run_id, materials)


class WebsiteSession:
  """Collect pre-action targets. Only specialized adapters may verify completion."""

  def __init__(self, study, run_id, materials):
    self.study = study
    self.path = study.directory / f"{run_id}.progress.json"
    self.materials = materials
    self.context: dict[str, dict] = {}
    self.email = ""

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

  def register(self, tools):
    pass

  async def collect_copy(self, session, step):
    return ""

  async def refresh(self, session, step):
    self.path.write_text(
      json.dumps({"browser_context": self.context}), encoding="utf-8"
    )
    return None


class Website:
  key = "website"
  audience = "researcher"
  prompts = EXPERIMENTS / "website/prediction"
  label = "Website"
  representation = "Data representation"

  @classmethod
  def prompt(cls, name):
    return (cls.prompts / f"{name}.md").read_text(encoding="utf-8")

  @staticmethod
  def load(config, base):
    return None

  @staticmethod
  def prepare(config, directory):
    return WebsiteStudy(
      directory,
      str(config.target_url),
      config.study_history_items,
      config.wait_for_idle,
    )

  @staticmethod
  def valid_record(manifest):
    config = manifest["config"]
    return (
      manifest.get("workflow_version") == 1
      and not config.get("local_currybo_login")
      and not config.get("denmark_lab_update_file")
    )

  @staticmethod
  def timeline(run, progress):
    return {"by_step": {str(e.step): "explore" for e in run.event_snapshots}}

  @staticmethod
  def update(manifest):
    return ""

  @staticmethod
  def outcome(progress):
    return "Completion unverified"

  @staticmethod
  def summarize(progress, success):
    return {"completion_verified": None}

  @staticmethod
  async def metadata(study):
    return {"workflow_version": 1}

  @staticmethod
  def exit_status(summaries):
    return 0 if all(r["agent_reported_success"] for r in summaries) else 3
