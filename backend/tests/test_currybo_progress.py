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
from app.domain.services.currybo_progress import CampaignProgress, SavedRun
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
    return await self.tool(params, self.browser)

  async def test_five_batches_and_isolated_release(self):
    other = study.StudySession(self.plan, "two", {})
    with patch.object(
      study, "read_campaign", AsyncMock(return_value=self.runs)
    ) as read:
      for n in range(5):
        parent, child = self.runs[-2:]
        points = self.points[n * 3 : n * 3 + 3]
        parent.recommendations = points
        parent.estimate = {"point": {"Catalyst": "C"}}
        if n == 3:
          self.runs.pop()
          self.assertIn("No matching", await self.request(points[0]))
          for run in (parent, child):
            run.options["Imine"] = ["Y", "X"]
          self.runs.append(child)
        for j, point in enumerate(reversed(points)):
          result = await self.request(point)
          self.assertTrue(result.startswith("Delta_Delta_G = "), result)
          self.assertEqual(await self.request(point), result)
          self.assertIsNone(await self.session.refresh(self.browser, 10 * n + j + 1))
          self.assertEqual(self.session.progress.rounds, n)
          child.measurements.insert(0, point | {TARGET: result.split(" = ")[1]})
        update = await self.session.refresh(self.browser, 10 * n + 4)
        self.assertEqual(self.session.progress.rounds, n + 1)
        if n == 2:
          assert update is not None
          self.assertIn("Expand now", update)
          self.assertIn(self.plan.imines.name, self.session.materials)
        else:
          self.assertIsNone(update)
        if n < 2:
          self.assertFalse(self.session.materials)
        self.assertIsNone(await self.session.refresh(self.browser, 10 * n + 5))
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
      self.assertIn("No matching", await self.request(self.points[0]))
      read.assert_awaited_with(EMAIL, 12)
    report = json.loads(self.session.path.read_text())
    self.assertEqual(report["verified_rounds"], 5)
    self.assertEqual(report["release_step"], 24)
    self.assertTrue(report["expanded"])
    self.assertEqual(report["latest_estimate"]["rounds_included"], 4)
    self.assertEqual([x["child"] for x in report["batches"]], [2, 3, 4, 5, 6])

  def test_preexisting_rows_wrong_value_and_branch_change(self):
    p = CampaignProgress(self.lab)
    self.child.measurements.append(self.points[0] | {TARGET: "-0.1"})
    with self.assertRaises(ValueError):
      p.measure(12, self.runs, self.points[0])
    self.child.measurements.pop()
    for point in self.points[:3]:
      value = p.measure(12, self.runs, point)
      self.child.measurements.append(point | {TARGET: str(value)})
    self.child.measurements[-1][TARGET] = "-100"
    p.observe(12, self.runs)
    assert p.pending is not None
    self.assertEqual(p.pending.saved, 2)
    with self.assertRaises(ValueError):
      p.measure(13, self.runs, self.points[0])
    self.runs.append(
      SavedRun(3, 1, self.parent.options, self.parent.measurements.copy(), [], True)
    )
    self.child.measurements[-1][TARGET] = "-0.3"
    p.observe(12, self.runs)
    self.assertEqual(p.rounds, 0)
    assert p.pending is not None
    self.assertFalse(p.pending.requested)

  async def test_pre_expansion_batch_cannot_be_reused_after_edit(self):
    progress = self.session.progress
    for n in range(3):
      parent, child = self.runs[-2:]
      parent.recommendations = self.points[3 * n : 3 * n + 3]
      for point in parent.recommendations:
        result = progress.measure(12, self.runs, point)
        child.measurements.append(point | {TARGET: str(result)})
      progress.observe(12, self.runs)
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
    self.assertEqual(progress.rounds, 3)
    progress.observe(12, self.runs)
    parent, child = self.runs[-2:]
    for run in (parent, child):
      run.options["Imine"] = ["Y", "X"]
    parent.recommendations = self.points[9:12]
    with self.assertRaises(ValueError):
      progress.measure(12, self.runs, self.points[9])
    self.assertEqual(progress.status, "recommendations_before_expansion")

  def test_incomplete_or_wrong_recommendations(self):
    p = CampaignProgress(self.lab)
    for points in [self.points[:1], self.points[:1] * 3, self.points[7:10]]:
      self.parent.recommendations = points
      with self.assertRaises(ValueError):
        p.measure(12, self.runs, points[0])
    self.parent.recommendations = self.points[:3]
    with self.assertRaises(ValueError):
      p.measure(12, self.runs, self.points[4])
    self.parent.measurements[0][TARGET] = "bad"
    with self.assertRaises(ValueError):
      p.measure(12, self.runs, self.points[0])
    self.assertEqual(p.rounds, 0)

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
        self.assertIn("Open the campaign", await self.request(self.points[0]))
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
      names = list(study.ROLES)
      columns = [
        dict(id=base + i, name=k, columnType=t, dataType=d)
        for i, (k, (t, d)) in enumerate(study.ROLES.items())
      ]

      def table(data):
        return json.dumps(
          [dict(columnId=base + names.index(k), values=data[k]) for k in reversed(data)]
        )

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
        self.assertEqual(parsed.setup_valid, maximize)
        self.assertEqual(parsed.measurements, self.parent.measurements)
        self.assertEqual(parsed.recommendations, self.points[:3])
      raw["measurements"] = "[]"
      self.assertFalse(study.saved_run(raw).setup_valid)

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
    with patch("run_experiment.prepare_denmark", generate):
      path.write_text(yaml.safe_dump(plan))
      config = ExperimentConfig.from_file(path)
      self.assertNotIn("new imines", config.model_dump_json())
      self.assertEqual(config.goals, ["brief.md"])
      self.assertEqual(config.prepare_study(self.root).imines.read_text(), "new imines")
      plan["initial_files"].append("answers.tsv")
      path.write_text(yaml.safe_dump(plan))
      with self.assertRaises(ValueError):
        ExperimentConfig.from_file(path)
