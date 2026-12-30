"""Exercise a non-chemistry website without credentials, data files or network."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from app.infrastructure.browser_adapter import BrowserUseAdapter, _study_page
from app.sites.website import Website, WebsiteStudy
from run_experiment import ROOT, ExperimentConfig
from study import parse_args, plan

PLAN = ROOT / "experiments/website.yaml"


class WebsiteTests(unittest.IsolatedAsyncioTestCase):
  def test_standalone_config_and_no_lab(self):
    with patch("app.sites.currybo.prepare_denmark", side_effect=AssertionError):
      config = plan(parse_args(["run", "--config", str(PLAN), "--dry-run"]))
      self.assertFalse(config.local_currybo_login)
      self.assertFalse(config.initial_files)
      self.assertIsInstance(config.prepare_study(ROOT), WebsiteStudy)
      self.assertEqual(Website.summarize({}, True), {"completion_verified": None})
      for flag in ["--task-card", "--pilot-tools"]:
        with self.assertRaises(ValueError):
          plan(parse_args(["run", "--config", str(PLAN), flag]))
      for key, value in [
        ("local_currybo_login", True),
        ("denmark_lab_update_file", "file.md"),
      ]:
        with self.assertRaises(ValueError):
          ExperimentConfig.model_validate(config.model_dump() | {key: value})

  def test_origin(self):
    origin = "https://example.org"
    for url, valid in [
      (origin + "/catalog/entries?x=3", True),
      (origin + ":8000/", False),
      ("https://other.example.org/", False),
      ("file:///tmp/local", False),
    ]:
      self.assertEqual(_study_page(url, origin, WebsiteStudy.route_pattern), valid)

  async def test_actor_records_a_generic_action_without_login(self):
    with (
      TemporaryDirectory() as folder,
      patch("app.infrastructure.browser_adapter.browser_use") as bu,
      patch(
        "app.infrastructure.browser_adapter._get_page_data",
        AsyncMock(return_value=("before", [])),
      ),
      patch("app.infrastructure.browser_adapter.get_storage_service") as storage,
    ):
      config = ExperimentConfig.from_file(PLAN)
      study = config.prepare_study(Path(folder))
      adapter = BrowserUseAdapter(
        allowed_host=config.target_url.host,
        study=study,
        simulation_llm=Mock(provider="test"),
      )
      storage.return_value.save_step_screenshot_async = AsyncMock(return_value="saved")
      agent = bu.Agent.return_value
      session = agent.browser_session
      session.navigate_to = AsyncMock()
      session.agent_focus_target_id = None
      bu.Tools.return_value.registry.registry.actions = {
        "navigate": SimpleNamespace(function=AsyncMock()),
        "close": SimpleNamespace(function=AsyncMock()),
      }

      async def run(max_steps, on_step_start, on_step_end):
        await on_step_start(agent)
        state = SimpleNamespace(
          url=study.start_url,
          title="Materials",
          screenshot="image",
          browser_errors=[],
          dom_state=SimpleNamespace(selector_map={}),
        )
        action = SimpleNamespace(model_dump=lambda **kw: {"scroll": {"down": True}})
        actor = SimpleNamespace(
          thinking="test", action=[action], next_goal="Inspect data"
        )
        await bu.Agent.call_args.kwargs["register_new_step_callback"](state, actor, 1)
        agent.state.last_result = [
          SimpleNamespace(error=None, extracted_content="scrolled")
        ]
        await on_step_end(agent)
        return SimpleNamespace(is_successful=lambda: True)

      agent.run = run
      await adapter.run_simulation(
        study.start_url, "Explore", "Researcher", 1, AsyncMock(), run_id="sample"
      )
      session.navigate_to.assert_awaited_once_with(study.start_url)
      self.assertEqual(
        json.loads((Path(folder) / "sample.prompts.json").read_text())["task"],
        "Explore",
      )
      progress = json.loads((Path(folder) / "sample.progress.json").read_text())
      self.assertIn("1", progress["browser_context"])
      self.assertNotIn("verified_rounds", progress)
