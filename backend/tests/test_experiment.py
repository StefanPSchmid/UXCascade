"""Offline checks for the CLI and the shared simulation path."""

import json
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import yaml
from browser_use import ChatOpenAI
from pydantic import ValidationError

from app.agents.ports import StepData
from app.agents.simulation_agent import SimulationAgent
from app.core.config import settings
from app.domain.value_objects.enums import ExperimentStatus
from app.infrastructure.browser_adapter import BrowserUseAdapter
from app.infrastructure.currybo_login import LOCAL_CAMPAIGNS, LOCAL_HOME, LOGIN, sign_in
from app.infrastructure.event_bus import InMemoryWebSocketManager
from app.infrastructure.orchestration.simulation_runner import SimulationRunner
from app.infrastructure.repositories.in_memory_agent_run_repository import (
  InMemoryAgentRunRepository,
)
from app.infrastructure.repositories.in_memory_experiment_repository import (
  InMemoryExperimentRepository,
)
from run_experiment import ROOT, ExperimentConfig, execute, main


def config(**kwargs):
  example = yaml.safe_load((ROOT / "experiments/currybo.yaml").read_text())
  return ExperimentConfig.model_validate(example | kwargs)


@asynccontextmanager
async def session():
  yield AsyncMock()


class SimulationTests(unittest.IsolatedAsyncioTestCase):
  def test_invalid_configuration(self):
    for changes in [
      {"provider": "typo"},
      {"api_key": "secret"},
      {"goals": []},
      {"traits": {"test": []}},
      {"traits": {"_url": ["url"]}},
      {"repetitions": 0},
      {"max_steps": 0},
      {"target_url": "http://user:pass@localhost/"},
      {"target_url": "https://example.org/en/campaigns", "local_currybo_login": True},
      {"target_url": LOCAL_HOME + "/other", "local_currybo_login": True},
      {"goals": ["a", "a"]},
      {"behavior_template": "No persona"},
      {"task_template": "{site_url} {focus_bullets} {extra}"},
    ]:
      with self.subTest(changes=changes), self.assertRaises(ValidationError):
        config(**changes)

  async def test_login_uses_only_local_form_and_checks_account(self):
    cfg = config(local_currybo_login=True, target_url=LOCAL_CAMPAIGNS)
    session = AsyncMock()
    page = session.get_current_page.return_value
    username, password, submit = AsyncMock(), AsyncMock(), AsyncMock()
    account = "uxagent123456789012"
    with (
      patch(
        "app.infrastructure.currybo_login.dotenv_values",
        return_value={"ENABLE_TEST_AUTH": "true", "TEST_AUTH_PASSWORD": "fake-secret"},
      ),
      patch(
        "app.infrastructure.currybo_login.secrets.randbelow", return_value=123456789012
      ),
      patch("app.infrastructure.currybo_login.asyncio.sleep", new_callable=AsyncMock),
    ):
      page.evaluate.side_effect = ["https://example.org/en/login"]
      page.get_elements_by_css_selector.return_value = [submit]
      with self.assertRaisesRegex(RuntimeError, "Unexpected login"):
        await sign_in(session)
      password.fill.assert_not_awaited()
      page.get_elements_by_css_selector.side_effect = [
        [submit],
        [username],
        [password],
        [submit],
      ]
      page.evaluate.side_effect = [
        LOGIN,
        account,
        LOGIN,
        LOCAL_CAMPAIGNS,
        f"{account}@test.local",
      ]
      with patch("builtins.print"):
        self.assertEqual(await sign_in(session), f"{account}@test.local")
      session.navigate_to.assert_awaited_with(LOGIN)
      username.fill.assert_awaited_once_with(account)
      password.fill.assert_awaited_once_with("fake-secret")
      submit.click.assert_awaited_once()
      self.assertIn("/api/auth/session", page.evaluate.await_args.args[0])
      self.assertNotIn("fake-secret", cfg.model_dump_json())

  async def test_study_start_on_signed_in_home_page(self):
    cfg = config(local_currybo_login=True, target_url=LOCAL_HOME)
    session = AsyncMock()
    page = session.get_current_page.return_value
    with self.assertRaises(ValueError):
      await sign_in(session, start_url="https://example.org/en")
    session.navigate_to.assert_not_awaited()
    with (
      patch(
        "app.infrastructure.currybo_login.dotenv_values",
        return_value={"ENABLE_TEST_AUTH": "true", "TEST_AUTH_PASSWORD": "fake-secret"},
      ),
      patch("app.infrastructure.currybo_login.secrets.randbelow", return_value=42),
      patch("app.infrastructure.currybo_login.asyncio.sleep", new_callable=AsyncMock),
      patch("builtins.print"),
    ):
      page.get_elements_by_css_selector.return_value = [AsyncMock()]
      identity = "uxagent000000000042"
      for landing in (LOCAL_HOME, LOCAL_CAMPAIGNS):
        session.reset_mock()
        page.evaluate.side_effect = [
          LOGIN,
          identity,
          LOCAL_CAMPAIGNS,
          f"{identity}@test.local",
          landing,
        ]
        if landing == LOCAL_HOME:
          await sign_in(session, start_url=str(cfg.target_url))
        else:
          with self.assertRaisesRegex(RuntimeError, "home page"):
            await sign_in(session, start_url=str(cfg.target_url))
        self.assertEqual(
          [call.args[0] for call in session.navigate_to.await_args_list],
          [LOGIN, LOCAL_HOME],
        )

  def test_offline_plan(self):
    with (
      patch(
        "sys.argv",
        [
          "run_experiment.py",
          "--config",
          str(ROOT / "experiments/currybo.yaml"),
          "--dry-run",
        ],
      ),
      patch("run_experiment.execute") as run,
      patch("builtins.print"),
    ):
      self.assertEqual(main(), 0)
      run.assert_not_called()

  def test_per_experiment_model(self):
    with patch.multiple(
      settings,
      LLM_PROVIDER="ollama",
      OPENAI_API_KEY="test",
      OPENAI_BASE_URL="http://localhost:8001/v1",
    ):
      llm = BrowserUseAdapter._make_llm(1, provider="openai", model="local-checkpoint")
      assert isinstance(llm, ChatOpenAI)
      self.assertEqual(
        (llm.model, llm.base_url), ("local-checkpoint", "http://localhost:8001/v1")
      )
      self.assertEqual(settings.LLM_PROVIDER, "ollama")
      self.assertEqual(
        BrowserUseAdapter._make_llm(1, provider="anthropic", model="remote").model,
        "remote",
      )

  async def test_default_web_runner_still_annotates(self):
    runs = InMemoryAgentRunRepository()
    runner = SimulationRunner(
      AsyncMock(),
      InMemoryExperimentRepository(),
      runs,
      session,
      InMemoryWebSocketManager(),
    )
    exp = config().experiment()
    with patch.object(runner, "_run_single_agent", new_callable=AsyncMock) as simulate:
      await runner.run(exp)
    self.assertEqual(simulate.await_count, 2)
    self.assertEqual(exp.status, ExperimentStatus.ANNOTATING)

  async def test_matrix_records_partial_failure_and_continues(self):
    cfg = config(
      traits={"role": ["chemist", "scientist"]},
      repetitions=2,
      goals=["first", "second"],
      max_steps=7,
      behavior_template="Role: {persona}",
      task_template="{site_url} {focus_bullets}",
    )
    exp = cfg.experiment()
    calls = []

    async def simulate(self, *, url, task, behavior_prompt, max_steps, on_step, run_id):
      calls.append((url, task, behavior_prompt, max_steps))
      await on_step(
        StepData(
          1,
          "<html/>",
          "http://localhost:9000/image",
          "",
          "prompt",
          "done",
          None,
          None,
          "result",
        )
      )
      if len(calls) == 1:
        raise RuntimeError("private message")
      return True

    runs = InMemoryAgentRunRepository()
    # In-memory save holds the same run object, which already carries the snapshot.
    with (
      patch.object(runs, "append_snapshot", new_callable=AsyncMock) as append,
      patch("run_experiment.ollama_digest", return_value="test-digest"),
      TemporaryDirectory() as folder,
      patch("app.infrastructure.db.database.async_session", session),
      patch("app.infrastructure.db.database.engine", AsyncMock()),
      patch(
        "app.infrastructure.repositories.sqlalchemy_experiment_repository.SQLAlchemyExperimentRepository",
        return_value=InMemoryExperimentRepository(),
      ),
      patch(
        "app.infrastructure.repositories.sqlalchemy_agent_run_repository.SQLAlchemyAgentRunRepository",
        return_value=runs,
      ),
      patch.object(BrowserUseAdapter, "run_simulation", simulate),
      patch("builtins.print"),
      self.assertLogs(
        "app.infrastructure.orchestration.simulation_runner", level="ERROR"
      ),
    ):
      directory = Path(folder) / exp.id
      self.assertEqual(await execute(cfg, exp, directory), 1)
      manifest = json.loads((directory / "manifest.json").read_text())
      self.assertEqual(manifest["status"], "failed")
      self.assertEqual(manifest["model_digest"], "test-digest")
      self.assertFalse(manifest["recording_complete"])
      self.assertEqual(len(manifest["runs"]), 8)
      self.assertEqual(append.await_count, 8)
      self.assertEqual(manifest["runs"][0]["failure"], "RuntimeError")
      self.assertNotIn("private message", str(manifest))
      self.assertEqual(manifest["runs"][-1]["status"], "completed")
      self.assertEqual(calls[0][:2], (exp.target_url, exp.target_url + " - first"))
      self.assertTrue(calls[0][2].startswith("Role: - Role: chemist"))
      self.assertTrue(all(c[3] == 7 for c in calls))
      first = json.loads(
        (directory / (manifest["runs"][0]["id"] + ".json")).read_text()
      )
      self.assertEqual(first["event_snapshots"][0]["action"]["type"], "done")

  async def test_pre_action_capture_and_failed_inference(self):
    adapter = BrowserUseAdapter(allowed_host="localhost", observation_only=True)
    callback = AsyncMock()
    with (
      patch("app.infrastructure.browser_adapter.browser_use") as bu,
      patch(
        "app.infrastructure.browser_adapter._get_page_data",
        AsyncMock(return_value=("before", [])),
      ),
      patch("app.infrastructure.browser_adapter.get_storage_service") as storage,
      patch.object(settings, "LLM_PROVIDER", "ollama"),
    ):
      agent = bu.Agent.return_value
      agent.browser_session.navigate_to = AsyncMock()
      agent.history.history = []
      storage.return_value.save_step_screenshot_async = AsyncMock(return_value="saved")

      async def run(max_steps, on_step_start, on_step_end):
        await on_step_start(agent)
        agent.state.last_result = [
          SimpleNamespace(error="invalid action", extracted_content=None)
        ]
        await on_step_end(agent)
        await on_step_start(agent)
        state = SimpleNamespace(
          url="http://localhost/", title="Test", screenshot="img", browser_errors=[]
        )
        action = SimpleNamespace(model_dump=lambda **kw: {"scroll": {"down": True}})
        output = SimpleNamespace(thinking="test", action=[action])
        await bu.Agent.call_args.kwargs["register_new_step_callback"](state, output, 2)
        agent.state.last_result = [
          SimpleNamespace(error=None, extracted_content="scrolled")
        ]
        await on_step_end(agent)
        return SimpleNamespace(is_successful=lambda: False)

      agent.run = run
      self.assertFalse(
        await adapter.run_simulation(
          "http://localhost/", "my task", "my system", 2, callback
        )
      )
      agent.browser_session.navigate_to.assert_awaited_once_with("http://localhost/")
      first, second = [a.args[0] for a in callback.await_args_list]
      self.assertEqual(first.action_type, "error")
      self.assertIn("invalid action", first.errors)
      self.assertEqual(
        (second.step, second.html, second.action_result), (2, "before", "scrolled")
      )
      self.assertEqual(
        json.loads(second.full_prompt), {"system": "my system", "task": "my task"}
      )
      self.assertEqual(json.loads(second.action_value), {"down": True})
      self.assertEqual(SimulationAgent._map_action_type("done"), "done")
