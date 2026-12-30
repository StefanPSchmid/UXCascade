"""Simulate CurryBO's persisted state without a browser, database or API."""

import json
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import yaml

from app.domain.services.currybo_lab import CurryBOLab
from app.domain.services.currybo_progress import SavedRun
from app.infrastructure import currybo_study as study
from run_experiment import ROOT, ExperimentConfig

EMAIL = "uxagent123456789012@test.local"
URL = "http://localhost:3000/en/campaigns/12"
TARGET = "Delta_Delta_G"


class ProgressTests(unittest.IsolatedAsyncioTestCase):
  def setUp(self):
    tmp = TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.root = root = Path(tmp.name)
    fields = ["Catalyst", "Imine", "Thiol"]
    header = ",".join(fields + [TARGET]) + "\n"
    (root / "options.csv").write_text("Catalyst,Imine,Thiol\nA,X,P\nB,Y,Q\nC,,R\nD,,\n")
    rows = [dict(zip(fields, (c, i, t))) for i, c, t in product("XY", "ABCD", "PQR")]
    lines = [",".join(point.values()) + f",{-n / 10}\n" for n, point in enumerate(rows)]
    (root / "full.csv").write_text(header + "".join(lines))
    (root / "seed.csv").write_text(header + lines[0])
    self.lab = CurryBOLab(
      root / "options.csv",
      root / "seed.csv",
      root / "full.csv",
      reserve={"Imine": ["Y"]},
      target=TARGET,
    )
    self.points = rows[1:10] + rows[12:18]
    self.parent = SavedRun(
      1,
      None,
      self.lab.materials(release=False),
      [rows[0] | {TARGET: "0"}],
      self.points[:3],
      True,
    )
    self.child = SavedRun(
      2, 1, self.lab.materials(release=False), self.parent.measurements.copy(), [], True
    )
    self.runs = [self.parent, self.child]
    self.plan = study.Study(
      self.lab, "Expand now", root / "additional-imines.tsv", root
    )
    self.plan.imines.write_text("Imine\nY\n")
    self.session = study.StudySession(self.plan, "one", {})
    self.session.email = EMAIL
    self.browser = AsyncMock()
    self.browser.get_current_page_url.return_value = URL + "?tab=results"

    tools = MagicMock()
    self.session.register(tools)
    self.tool = tools.action.return_value.call_args.args[0]

  async def request(self, point):
    params = study.Reaction(**{k.lower(): v for k, v in point.items()})
    return await self.tool(params)

  async def test_five_batches_and_isolated_release(self):
    other = study.StudySession(self.plan, "two", {})
    page = self.browser.get_current_page.return_value
    page.evaluate.side_effect = lambda script: (
      "visible" if "innerHeight" in script else "loaded"
    )
    with patch.object(
      study, "read_campaign", AsyncMock(return_value=self.runs)
    ) as read:
      for n in range(5):
        parent, child = self.runs[-2:]
        points = self.points[n * 3 : n * 3 + 3]
        parent.recommendations = points

        if n == 3:
          self.runs.pop()
          self.assertEqual(float(await self.request(points[0])), -1.2)
          for run in (parent, child):
            run.options["Imine"] = ["Y", "X"]
          self.runs.append(child)
        await self.session.refresh(self.browser, 10 * n + 1)
        for j, point in enumerate(reversed(points)):
          result = await self.request(point)
          self.assertEqual(float(result), float(self.lab.lookup(point)))
          self.assertEqual(await self.request(point), result)
          self.assertIsNone(await self.session.refresh(self.browser, 10 * n + j + 2))
          self.assertEqual(self.session.progress.rounds, n)
          child.measurements.insert(0, point | {TARGET: result})
        update = await self.session.refresh(self.browser, 10 * n + 5)
        self.assertEqual(self.session.progress.rounds, n + 1)
        if n == 2:
          assert update is not None
          self.assertIn("Expand now", update)
          self.assertIn(self.plan.imines.name, self.session.materials)
        else:
          self.assertIsNone(update)
        if n < 2:
          self.assertFalse(self.session.materials)
        self.assertIsNone(await self.session.refresh(self.browser, 10 * n + 6))
        self.assertFalse(other.materials)
        if n < 4:
          self.runs.append(
            SavedRun(
              child.id + 1,
              child.id,
              child.options.copy(),
              child.measurements.copy(),
              [],
              True,
            )
          )
      self.assertEqual(await self.request(self.points[0]), "-0.1")
      read.assert_awaited_with(EMAIL, 12)
    report = json.loads(self.session.path.read_text())
    self.assertEqual(report["verified_rounds"], 5)
    self.assertEqual(report["release_step"], 25)
    self.assertTrue(report["expanded"])
    self.assertNotIn("latest_estimate", report)
    self.assertTrue(report["workflow_steps_observed"])
    self.assertIn(45, report["results_visible_steps"])
    self.assertEqual([x["child"] for x in report["batches"]], [2, 3, 4, 5, 6])

  async def test_optional_clipboard_history_is_literal_and_private(self):
    from dataclasses import replace

    other = study.StudySession(replace(self.plan, pilot_tools=True), "other", {})
    tools = MagicMock()
    other.register(tools)
    action = tools.action.return_value.call_args.args[0]
    page = self.browser.get_current_page.return_value
    page.evaluate.side_effect = ["A", "X", "Q", "", "A\tX\tQ", "typo"]
    for n, value in enumerate("AXQ", 1):
      self.assertIn(value, await other.collect_copy(self.browser, n))
    for n in [4, 5]:
      self.assertEqual("", await other.collect_copy(self.browser, n))
    await other.collect_copy(self.browser, 6)
    params = study.Reaction(catalyst="@clip1", imine="@clip2", thiol="@clip3")
    self.assertEqual(await action(params), "-0.1")
    self.assertEqual(await self.tool(params), "Unknown reaction")
    self.assertEqual(
      await action(params.model_copy(update={"thiol": "@clip6"})), "Unknown reaction"
    )
    self.assertEqual(
      await action(study.Reaction(catalyst="@clip3", imine="X", thiol="@clip1")),
      "Unknown reaction",
    )
    self.assertFalse(self.session.copies)
    self.assertEqual(other.progress.rounds, 0)

  async def test_lab_has_no_access_to_browser_database_or_campaign(self):
    with patch.object(study, "read_campaign", AsyncMock()) as db:
      for p in (self.points[0], self.points[-1]):
        self.assertEqual(float(await self.request(p)), float(self.lab.lookup(p)))
      self.assertEqual(
        await self.request(self.points[0] | {"Imine": "?"}), "Unknown reaction"
      )
      db.assert_not_awaited()
      self.browser.get_current_page_url.assert_not_awaited()
      self.assertEqual(self.session.progress.rounds, 0)

  def test_renamed_columns_inverted_goal_and_arbitrary_values(self):
    p = self.session.progress
    self.parent.options["CPA"] = self.parent.options.pop("Catalyst")
    self.parent.roles = {"CPA": "SUBSTRATE"}
    self.parent.minimized = True
    self.child.measurements.extend([pt | {TARGET: "123"} for pt in self.points[:3]])
    p.observe(12, self.runs)
    self.assertEqual(p.rounds, 0)
    self.assertIn("review_objective_direction", p.flags)
    self.assertIn("review_parameter_roles", p.flags)

  def test_transfer_order_and_assignment(self):
    p = self.session.progress
    points = self.points[:3]
    values = [self.lab.lookup(pt) for pt in points]
    p.record_lab(points[0], values[0], 1)  # before proposals
    p.observe(12, self.runs, 2)
    for pt, value in zip(points[1:], values[1:]):
      p.record_lab(pt, value, 3)
    self.child.measurements.extend(
      pt | {TARGET: str(v)} for pt, v in zip(points, [values[0], values[2], values[1]])
    )
    p.observe(12, self.runs, 4)
    assert p.pending is not None
    self.assertEqual(
      [x["status"] for x in p.pending.checks],
      ["no_prior_matching_lookup", "value_mismatch", "value_mismatch"],
    )
    p.record_lab(points[0], values[0], 5)
    self.child.measurements[2][TARGET] = str(values[1])
    self.child.measurements[3][TARGET] = str(values[2])
    p.observe(12, self.runs, 6)
    assert p.pending is not None
    self.assertEqual(p.pending.matched, 2)
    self.assertEqual(p.rounds, 0)
    self.child.measurements.pop(1)
    p.observe(12, self.runs, 7)
    self.child.measurements.extend([points[0] | {TARGET: "-0.10"}] * 2)
    p.observe(12, self.runs, 8)
    assert p.pending is not None
    self.assertEqual(p.pending.checks[0]["status"], "duplicate_row")
    self.child.measurements.pop()
    p.observe(12, self.runs, 9)
    self.assertEqual(p.rounds, 1)
    p.observe(13, self.runs)
    self.assertEqual(p.status, "different_campaign")
    self.assertEqual(p.rounds, 1)

  def test_recovery_excludes_the_single_and_needs_three_fresh_receipts(self):
    p = self.session.progress
    self.parent.recommendations = self.points[:1]
    p.observe(12, self.runs, 1)
    self.assertEqual(p.status, "wrong_batch_size")
    self.child.measurements.append(self.points[0] | {TARGET: "-0.1"})
    self.child.recommendations = self.points[1:4]
    grandchild = SavedRun(
      3, 2, self.child.options, self.child.measurements.copy(), [], True
    )
    self.runs.append(grandchild)
    p.observe(12, self.runs, 3)
    assert p.pending is not None
    self.assertEqual(p.pending.parent, 2)
    self.assertEqual(p.skipped, {2: 1})
    for pt in self.child.recommendations:
      p.record_lab(pt, self.lab.lookup(pt), 4)
      grandchild.measurements.append(pt | {TARGET: str(self.lab.lookup(pt))})
    p.observe(12, self.runs, 5)
    self.assertEqual(p.rounds, 1)
    self.assertEqual(p.completed[0].child, 3)
    self.assertIn("review_recovery_after_wrong_batch", p.flags)

  def test_cannot_skip_a_triple_or_discard_the_baseline(self):
    p = self.session.progress
    self.child.recommendations = self.points[3:6]
    self.runs.append(
      SavedRun(3, 2, self.child.options, self.child.measurements.copy(), [], True)
    )
    p.observe(12, self.runs, 1)
    assert p.pending is not None
    self.assertEqual(p.pending.child, 2)
    self.parent.recommendations = self.points[:1]
    self.child.measurements.clear()
    p.observe(12, self.runs, 2)
    self.assertEqual(p.status, "baseline_changed")
    self.assertFalse(p.skipped)

  def test_executions_beyond_a_broken_round_are_visible_but_unverified(self):
    p = self.session.progress
    self.parent.recommendations = self.points[:1]
    p.observe(12, self.runs)
    self.child.recommendations = self.points[1:4]
    grandchild = SavedRun(3, 2, self.child.options, self.child.measurements, [], True)
    p.observe(12, [*self.runs, grandchild])
    self.assertEqual(p.execution_sizes, {2: 1, 3: 3})
    self.assertEqual(p.executions, {2, 3})
    self.assertEqual(p.rounds, 0)
    self.assertIn("review_batch_size", p.flags)
    self.parent.recommendations = self.points[:3]
    p.observe(
      12,
      [
        *self.runs,
        grandchild,
        SavedRun(4, 1, self.child.options, self.child.measurements, [], True),
      ],
    )
    self.assertEqual(p.execution_sizes, {2: 1, 3: 3, 4: 3})
    self.assertEqual(p.rounds, 0)

  def test_partial_rows_retries_and_wrong_batch_size(self):
    p = self.session.progress
    p.observe(12, self.runs)
    self.assertEqual(p.rounds, 0)
    self.child.measurements.extend([pt | {TARGET: "0"} for pt in self.points[:2]])
    self.child.measurements.append(self.points[2] | {TARGET: ""})
    p.observe(12, self.runs)
    assert p.pending is not None
    self.assertEqual(p.pending.saved, 2)
    other = study.SavedRun(
      3, 1, self.parent.options, self.parent.measurements.copy(), [], True
    )
    self.runs.append(other)
    other.measurements.append(self.points[2] | {TARGET: "0"})
    p.observe(12, self.runs)
    assert p.pending is not None
    self.assertEqual(p.pending.saved, 1)
    self.assertEqual(p.rounds, 0)
    other.measurements.extend(self.child.measurements[1:3])
    self.parent.recommendations = self.points[:1]
    p.observe(12, self.runs)
    self.assertEqual(p.status, "wrong_batch_size")
    self.assertEqual(p.rounds, 0)
    self.parent.recommendations = self.points[:3]
    p.observe(12, self.runs)
    self.assertEqual(p.rounds, 0)
    self.assertIn("review_multiple_branches", p.flags)

  async def test_skipped_expansion_logged_without_stopping_five_batches(self):
    with patch.object(study, "read_campaign", AsyncMock(return_value=self.runs)):
      for i in range(5):
        parent, child = self.runs[-2:]
        parent.recommendations = self.points[3 * i : 3 * i + 3]
        await self.session.refresh(self.browser, 3 * i)
        for pt in parent.recommendations:
          child.measurements.append(pt | {TARGET: await self.request(pt)})
        update = await self.session.refresh(self.browser, 3 * i + 2)
        self.assertEqual(bool(update), i == 2)
        if i == 3:
          parent.options["Imine"] = ["X", "Y"]
        self.runs.append(
          SavedRun(
            child.id + 1,
            child.id,
            child.options.copy(),
            child.measurements.copy(),
            [],
            True,
          )
        )
    report = json.loads(self.session.path.read_text())
    self.assertEqual(report["verified_rounds"], 5)
    self.assertIsNone(report["expansion_step"])
    self.assertIn("review_expansion_before_round_four", report["review_flags"])
    self.assertFalse(report["workflow_steps_observed"])

  async def test_observer_failure_preserves_lab_and_records_gap(self):
    with patch.object(study, "read_campaign", side_effect=study.StudyError("offline")):
      await self.session.refresh(self.browser, 3)
      self.assertEqual(await self.request(self.points[0]), "-0.1")
      self.assertEqual(json.loads(self.session.path.read_text())["observer_gaps"], [3])

  def test_pre_action_context_distinguishes_placeholder_from_value(self):
    field = SimpleNamespace(
      tag_name="input",
      attributes={"placeholder": "Trial", "value": "private"},
      ax_node=None,
    )
    self.session.record_target(4, "[data-index='7']", {7: field}, "Name the project")
    self.session.record_target(5, "[data-index='8']", {7: field}, None)
    self.assertEqual(self.session.context["4"]["placeholder"], "Trial")
    self.assertNotIn("private", str(self.session.context))
    self.assertFalse(self.session.context["5"]["index_found"])

  async def test_a_saved_campaign_is_not_a_rendered_form(self):
    page = self.browser.get_current_page.return_value
    with patch.object(study, "read_campaign", AsyncMock(return_value=self.runs)):
      page.evaluate.return_value = "pending"
      await self.session.refresh(self.browser, 1)
      self.assertEqual(self.session.first_created_step, 1)
      self.assertIsNone(self.session.first_campaign_step)
      page.evaluate.return_value = "loaded"
      await self.session.refresh(self.browser, 2)
      self.assertEqual(self.session.first_campaign_step, 2)

  async def test_study_checks_the_configured_origin_only(self):
    home = "http://localhost:3100/en"
    plan = study.Study(self.lab, "Expand", self.plan.imines, self.root, home)
    session = study.StudySession(plan, "alternate", {})
    self.assertIsNone(await session._campaign(self.browser))
    self.browser.get_current_page_url.return_value = home + "/campaigns/12"
    self.assertEqual(await session._campaign(self.browser), 12)
    with (
      patch.object(study, "database_url"),
      patch.object(study, "HTTPConnection") as client,
    ):
      response = client.return_value.getresponse.return_value
      response.status = 404
      response.getheader.return_value = "restricted"
      study.check_study_mode(home)
      client.assert_called_once_with("localhost", 3100, timeout=30)

  async def test_local_identity_and_campaign_only(self):
    with patch.object(study.asyncpg, "connect", AsyncMock()) as connect:
      with self.assertRaises(study.StudyError):
        await study.read_campaign("unrelated@test.local", 12)
      for url in [
        "https://example.org/en/campaigns/12",
        URL + "/other",
        "http://localhost:3001/en/campaigns/12",
      ]:
        self.browser.get_current_page_url.return_value = url
        self.assertIsNone(await self.session._campaign(self.browser))
      connect.assert_not_awaited()
      with patch.object(study, "database_url", return_value="local"):
        db = connect.return_value
        db.fetch.return_value = []
        self.assertEqual(await study.read_campaign(EMAIL, 12), [])
        db.fetch.assert_awaited_once_with(study.RUNS, EMAIL, 12)
        db.close.assert_awaited_once()
        assert connect.await_args is not None
        self.assertEqual(
          connect.await_args.kwargs["server_settings"]["default_transaction_read_only"],
          "on",
        )

  def test_column_mapping_and_objective(self):
    for base in (1, 45):
      roles = {
        "Catalyst": ("SUBSTRATE", "SMILES"),
        "Imine": ("CONDITION", "SMILES"),
        "Thiol": ("SUBSTRATE", "SMILES"),
        TARGET: ("TARGET", "SCALAR"),
      }
      names = list(roles)
      columns = [
        dict(id=base + i, name=k, columnType=t, dataType=d)
        for i, (k, (t, d)) in enumerate(roles.items())
      ]

      def table(data):
        return json.dumps(
          [dict(columnId=base + names.index(k), values=data[k]) for k in reversed(data)]
        )

      columns[0]["name"] = "my CPA"
      raw = dict(
        id=base,
        parent_id=None,
        columns=json.dumps(columns),
        options=table(self.parent.options),
        measurements=table({k: [v] for k, v in self.parent.measurements[0].items()}),
        results=json.dumps(dict(next_points=[dict(point=p) for p in self.points[:3]])),
      )
      for maximize in [True, False]:
        raw["objectives"] = json.dumps(
          [dict(columnId=base + 3, params=[dict(option="maximize", value=maximize)])]
        )
        parsed = study.saved_run(raw)
        self.assertTrue(parsed.configured)
        self.assertEqual(parsed.minimized, not maximize)
        self.assertEqual(parsed.measurements[0]["my CPA"], "A")
        self.assertEqual(parsed.recommendations, self.points[:3])
      raw["measurements"] = "[]"
      partial = study.saved_run(raw)
      self.assertFalse(partial.configured)
      self.assertTrue(partial.options)
      progress = self.session.progress
      evidence = progress.initial_options_evidence([partial])
      assert evidence is not None
      self.assertTrue(evidence["matches_initial_files"])
      partial.options["my CPA"][0] = "incorrect"
      evidence = progress.initial_options_evidence([partial])
      assert evidence is not None
      self.assertFalse(evidence["matches_initial_files"])
      self.assertEqual(progress.rounds, 0)

  def test_study_startup_checks(self):
    with (
      patch.object(study, "dotenv_values") as env,
      patch.object(study, "HTTPConnection") as client,
    ):
      env.return_value = {"DATABASE_URL": "postgresql://remote:5433/currybo"}
      with self.assertRaises(study.StudyError):
        study.check_study_mode()
      env.return_value = {
        "DATABASE_URL": "postgresql://localhost:5433/currybo?schema=public"
      }
      self.assertEqual(study.database_url(), "postgresql://localhost:5433/currybo")
      response = client.return_value.getresponse.return_value
      for status, header in [(200, "restricted"), (404, None)]:
        response.status = status
        response.getheader.return_value = header
        with self.assertRaises(study.StudyError):
          study.check_study_mode()
      response.getheader.return_value = "restricted"
      study.check_study_mode()

  def test_config_excludes_other_materials(self):
    plan = yaml.safe_load((ROOT / "experiments/currybo-study.yaml").read_text())
    for name in ("personas_file", "profiles", "debrief_file"):
      plan.pop(name)
    plan["traits"] = {"background": ["chemist"]}
    for name in (
      "brief.md",
      "later.md",
      "measurements.tsv",
      "options.tsv",
      "answers.tsv",
    ):
      (self.root / name).write_text(name)
    plan.update(
      brief_file="brief.md",
      denmark_lab_update_file="later.md",
      initial_files=["options.tsv", "measurements.tsv"],
    )

    def generate(_, folder):
      for name in ("initial", "after-round-3"):
        (folder / name).mkdir()
        (folder / name / "options.tsv").write_text(
          "options.tsv" if name == "initial" else "new imines"
        )
      (folder / "initial" / "measurements.tsv").write_text("measurements.tsv")
      return self.lab

    path = self.root / "example.yaml"
    with patch("app.sites.currybo.prepare_denmark", generate):
      path.write_text(yaml.safe_dump(plan))
      config = ExperimentConfig.from_file(path)
      self.assertNotIn("new imines", config.model_dump_json())
      self.assertEqual(config.goals, ["brief.md"])
      self.assertEqual(config.prepare_study(self.root).imines.read_text(), "new imines")
      plan["initial_files"].append("answers.tsv")
      path.write_text(yaml.safe_dump(plan))
      with self.assertRaises(ValueError):
        ExperimentConfig.from_file(path)
