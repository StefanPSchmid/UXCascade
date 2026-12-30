"""Offline checks for the local study commands."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import yaml

import study


class LauncherTests(unittest.TestCase):
  def setUp(self):
    folder = TemporaryDirectory()
    self.addCleanup(folder.cleanup)
    root = Path(folder.name)
    path = root / "study.yaml"
    path.write_text(
      yaml.safe_dump(
        dict(
          name="Local study",
          target_url="http://localhost:3000/en",
          provider="ollama",
          model="test",
          goals=["goal"],
          max_steps=300,
          profiles=["Experimental chemist", "BO expert"],
          personas_file="personas.yaml",
        )
      )
    )
    (root / "personas.yaml").write_text(
      (study.ROOT / "experiments/currybo-study/personas.yaml").read_text()
    )
    self.enterContext(patch.multiple(study, PLAN=path, OUTPUT=root))
    self.enterContext(redirect_stdout(StringIO()))
    self.enterContext(
      patch.multiple(
        study.settings,
        COMPATIBLE_API_KEY="fake",
        COMPATIBLE_BASE_URL="https://api.mistral.ai/v1",
      )
    )
    self.execute = self.enterContext(patch("study.execute", return_value=0))
    self.analyze = self.enterContext(patch("study.analyze", return_value=0))

  def test_dry_run_and_invalid_settings_never_start_a_browser(self):
    self.assertEqual(study.main(["run", "--dry-run"]), 0)
    for opt, value in (
      ("--steps", "0"),
      ("--steps", "301"),
      ("--persona", "unknown"),
      ("--repetitions", "0"),
    ):
      self.assertNotEqual(study.main(["run", opt, value]), 0)
    with patch.object(study.settings, "COMPATIBLE_BASE_URL", "https://other.invalid"):
      self.assertNotEqual(study.main(["run"]), 0)
    self.execute.assert_not_called()
    self.analyze.assert_not_called()

  def test_task_card_is_optional_and_contains_no_expansion_or_route(self):
    (study.PLAN.parent / "currybo-study").mkdir()
    (study.PLAN.parent / "currybo-study" / "task-card.md").write_text(
      (study.ROOT / "experiments/currybo-study/task-card.md").read_text()
    )
    default = study.plan(study.parse_args(["run"]))
    self.assertEqual(default.goals, ["goal"])
    self.assertFalse(default.pilot_tools)
    self.assertFalse(default.wait_for_idle)
    timing = study.plan(study.parse_args(["run", "--wait-for-idle"]))
    self.assertTrue(timing.wait_for_idle)
    self.assertEqual(timing.goals, default.goals)
    plan = study.plan(study.parse_args(["run", "--task-card"]))
    self.assertIn("three", plan.goals[0])
    for hint in ("imines", "expand", "click", "button", "Batch Size", "/campaigns"):
      self.assertNotIn(hint, plan.goals[0])

  def test_default_run_and_unsuccessful_task_still_get_reviewed(self):
    for status in (0, 3):
      self.execute.return_value = status
      self.assertEqual(study.main(["run"]), status)
      cfg, exp, output = self.execute.await_args.args
      self.assertEqual((cfg.run_count, cfg.repetitions, cfg.max_steps), (1, 1, 300))
      self.assertEqual(list(cfg._profiles), ["Experimental chemist"])
      self.assertEqual((cfg.provider, cfg.model), ("compatible", "mistral-5-flash"))
      self.assertEqual(output.name, exp.id)
      self.analyze.assert_awaited_with(output)

  def test_short_local_matrix_and_separate_review(self):
    self.assertEqual(
      study.main(
        [
          "run",
          "--all",
          "--repetitions",
          "2",
          "--steps",
          "15",
          "--local",
          "--browser-only",
        ]
      ),
      0,
    )
    cfg, _, output = self.execute.await_args.args
    self.assertEqual((cfg.provider, cfg.max_steps, cfg.run_count), ("ollama", 15, 4))
    self.analyze.assert_not_called()
    self.assertEqual(study.main(["review", output.name]), 0)
    self.analyze.assert_awaited_once_with(output)
    self.execute.assert_awaited_once()

  def test_recording_failure_does_not_propose_changes(self):
    self.execute.return_value = 1
    self.assertEqual(study.main(["run", "--persona", "BO expert"]), 1)
    cfg = self.execute.await_args.args[0]
    self.assertEqual(list(cfg._profiles), ["BO expert"])
    self.analyze.assert_not_called()
