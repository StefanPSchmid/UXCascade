"""Offline checks for human forecasting, evidence selection and saved run re-use."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from app.agents.human_predictions import (
  Forecast,
  Ranking,
  Theme,
  groups,
  predict_section,
  sections,
)
from app.agents.study_review import Debrief
from app.domain.entities.experiment import AgentRun
from app.domain.entities.snapshot import EventSnapshot
from app.domain.value_objects.action import Action, TabMetadata
from app.domain.value_objects.persona import Persona
from app.domain.value_objects.study_issue import StudyIssues
from app.infrastructure.mistral import FLASH, DirectMistral
from app.sites.currybo import CurryBO
from predict_study import predict
from study import analyze, main

ITEM = dict(
  axis="Workflow efficiency",
  location="Results",
  prediction="Export results <script> | lab",
  steps=[1],
  evidence="A table",
  reason="Spreadsheet workflow",
)


class PredictionTests(unittest.IsolatedAsyncioTestCase):
  def setUp(self):
    folder = TemporaryDirectory()
    self.addCleanup(folder.cleanup)
    self.root = Path(folder.name)
    self.client = DirectMistral(model=FLASH, api_key="test")
    self.enterContext(patch.object(DirectMistral, "reviewer", return_value=self.client))

  def study(self, complete=True):
    folder = self.root / "experiments" / str(uuid4())
    rid = str(uuid4())
    evidence = folder / "evidence" / rid
    evidence.mkdir(parents=True)
    (evidence / "step-001.png").write_bytes(b"\x89PNGcontent")
    (folder / "recommendations.md").write_text("frozen")
    (folder / "manifest.json").write_text(
      json.dumps(
        dict(
          experiment_id=folder.name,
          workflow_version=4,
          study_reviewer=FLASH,
          config=dict(
            provider="compatible",
            model=FLASH,
            local_currybo_login=True,
            target_url="http://localhost:3000/en",
          ),
          runs=[dict(id=rid)],
          profiles={"Chemist": "scientist"},
          recording_complete=complete,
        )
      )
    )
    run = AgentRun(
      id=rid,
      experiment_id=folder.name,
      goal="task",
      persona=Persona(traits={"researcher_profile": "scientist"}),
      event_snapshots=[
        EventSnapshot(
          agent_run_id=rid,
          step=1,
          raw_html="",
          prompt="",
          reasoning="secret opinion",
          action=Action(type="click"),
          action_result="success",
          screenshot="example",
          tab_metadata=TabMetadata(url="http://localhost:3000/en", title="Study"),
        )
      ],
    )
    (folder / f"{rid}.json").write_text(run.model_dump_json())
    (folder / f"{rid}.progress.json").write_text(
      json.dumps(
        dict(
          workflow_version=4,
          verified_rounds=0,
          browser_context={"1": {"name": "Data", "reported_goal": "actor guess"}},
        )
      )
    )
    self.enterContext(
      patch(
        "predict_study.archive_image", side_effect=lambda url, p: p.with_suffix(".png")
      )
    )
    return folder

  def answer(self, payload):
    role = payload["response_format"]["json_schema"]["name"]
    content = payload["messages"][1]["content"]
    self.assertNotIn("secret opinion", str(content))
    self.assertNotIn("actor guess", str(content))
    if role == "ExposureTagger":
      self.assertIsInstance(content, str)
      data = dict(screens=[dict(step=1, decision="check results")])
    elif role in ("DifficultyReviewer", "RequestReviewer"):
      self.assertIn("data:image/png;base64,", str(content))
      self.assertEqual(content[1]["text"], "Screen before action 1")
      self.assertNotIn("check results", str(content))
      data = dict(items=[] if role == "DifficultyReviewer" else [ITEM])
    else:
      self.assertEqual(role, "RequestsRanking")
      self.assertIsInstance(content, str)
      data = dict(themes=[dict(representative=1, duplicates=[], reason="relevant")])
    return dict(choices=[dict(message=dict(content=json.dumps(data)))])

  async def test_success_can_yield_only_request_and_original_review_survives(self):
    directory = self.study()
    with patch.object(
      DirectMistral, "_post", new_callable=AsyncMock, side_effect=self.answer
    ) as post:
      await analyze(directory)
      folder = await predict([directory], cached_only=True)
      self.assertEqual(post.await_count, 4)
      self.assertEqual((directory / "recommendations.md").read_text(), "frozen")
      html = (folder / "feedback.html").read_text()
      self.assertIn("No predictions with eligible evidence", html)
      self.assertIn("Export results &lt;script&gt;", html)
      self.assertNotIn("<script>", html)
      self.assertIn("step-001.png", html)
      self.assertIn("&#124;", (folder / "feedback.md").read_text())
      self.assertTrue(list(folder.glob("*/*.review.html")))
      image = next(directory.glob("evidence/*/*.png"))
      image.write_bytes(b"\x89PNGdifferent")
      with self.assertRaisesRegex(ValueError, "Cached-only"):
        await predict([directory], cached_only=True)
      self.assertEqual(post.await_count, 4)
      await predict([directory])
      self.assertEqual(post.await_count, 6)

  async def test_excluded_session_cannot_add_votes_or_requests(self):
    a, b = self.study(), self.study(complete=False)
    with patch.object(
      DirectMistral, "_post", new_callable=AsyncMock, side_effect=self.answer
    ) as post:
      folder = await predict([a, b])
      assert post.await_args is not None
      candidates = json.loads(post.await_args.args[0]["messages"][1]["content"])[
        "candidates"
      ]
      self.assertEqual(len(candidates), 1)
      self.assertIn("Incomplete recording", (folder / "feedback.md").read_text())
      with self.assertRaises(ValueError):
        await predict([a, a])

  async def test_citations_and_no_future_evidence(self):
    run = SimpleNamespace(goal="open", event_snapshots=[1, 2, 3])
    parts = list(sections(run, {"release_step": 2}, "expand"))
    self.assertEqual(parts[0], ("open", [1, 2]))
    self.assertEqual(parts[1][1], [3])
    self.assertIn("expand", parts[1][0])
    file = self.root / "one.png"
    file.write_bytes(b"image")
    responses = [
      dict(screens=[dict(step=n, decision="test") for n in (1, 2)]),
      dict(items=[dict(ITEM, steps=[2])]),
      dict(items=[ITEM]),
    ]
    client = SimpleNamespace(
      model=FLASH, structured=AsyncMock(side_effect=[json.dumps(r) for r in responses])
    )
    result = await predict_section(
      client,
      self.root,
      "person",
      "open",
      [dict(step=1, eligible=True), dict(step=2, eligible=False)],
      {1: file},
    )
    self.assertEqual(len(result["rejected"]), 1)
    self.assertFalse(result["difficulties"])
    self.assertEqual(result["requests"], [ITEM])
    self.assertEqual(client.structured.await_args.kwargs["screens"], {1: b"image"})

  def test_no_fixed_count_limit_on_suggestions_or_rankings(self):
    for model, field in (
      (Forecast, "items"),
      (Debrief, "items"),
      (StudyIssues, "issues"),
      (Ranking, "themes"),
    ):
      with self.subTest(model=model.__name__):
        self.assertNotIn("maxItems", model.model_json_schema()["properties"][field])

  def test_ranking_preserves_more_than_eight_distinct_themes(self):
    candidates = {i: {"id": i} for i in range(1, 11)}
    ranking = Ranking(
      themes=[
        Theme(representative=i, duplicates=[], reason="supported") for i in candidates
      ]
    )
    self.assertEqual(
      [g["example"]["id"] for g in groups(ranking, candidates)], list(candidates)
    )
    self.assertNotIn("maxItems", Ranking.model_json_schema()["properties"]["themes"])

  def test_ranking_can_omit_minor_requests_without_marking_them_as_duplicates(self):
    candidates = {1: {"id": 1}, 2: {"id": 2}}
    ranking = Ranking(
      themes=[Theme(representative=2, duplicates=[], reason="Avoid a transfer error")]
    )
    kept = groups(ranking, candidates)
    self.assertEqual([g["example"]["id"] for g in kept], [2])
    self.assertEqual(kept[0]["matches"], [])
    self.assertEqual(groups(Ranking(themes=[]), candidates), [])

  async def test_currybo_reviewers_can_keep_more_than_five_predictions(self):
    screen = self.root / "one.png"
    screen.write_bytes(b"screen")
    items = [dict(ITEM, prediction=f"Check decision {n}") for n in range(7)]
    responses = [
      dict(screens=[dict(step=1, decision="inspect")]),
      dict(items=items),
      dict(items=items),
    ]
    client = SimpleNamespace(
      model=FLASH, structured=AsyncMock(side_effect=[json.dumps(r) for r in responses])
    )
    result = await predict_section(
      client,
      self.root,
      "chemist",
      "task",
      [dict(step=1, eligible=True)],
      {1: screen},
      site=CurryBO,
    )
    self.assertEqual(result["difficulties"], items)
    self.assertEqual(result["requests"], items)
    for call in client.structured.await_args_list[1:]:
      _, system, _, schema = call.args
      self.assertNotIn("maxItems", schema["properties"]["items"])
      self.assertIn("background knowledge", system)
      self.assertIn("trust a recommendation", system)
      self.assertIn("outside this software", system)
      self.assertNotIn("up to five", system)
      self.assertEqual(
        schema["$defs"]["Prediction"]["properties"]["steps"]["maxItems"], 3
      )

  def test_reject_foreign_or_duplicated_ranking_ids(self):
    item = Theme(representative=1, duplicates=[], reason="test")
    for themes in [
      [item, item],
      [Theme(representative=3, duplicates=[], reason="bad")],
    ]:
      with self.assertRaises(ValueError):
        groups(Ranking(themes=themes), {1: ITEM})

  def test_saved_analysis_never_starts_browser(self):
    directory = self.study()
    with (
      patch("study.OUTPUT", directory.parent),
      patch("study.predict") as mock,
      patch("study.execute") as launch,
    ):
      self.assertEqual(main(["predict", directory.name]), 0)
      mock.assert_awaited_once_with([directory], cached_only=False)
      launch.assert_not_called()

  async def test_website_replay_and_feedback_use_generic_labels(self):
    directory = self.study()
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.pop("profiles")
    manifest.update(workflow_version=1)
    manifest["config"].update(
      site_adapter="website",
      name="Materials explorer",
      local_currybo_login=False,
      target_url="https://example.org/",
    )
    manifest_path.write_text(json.dumps(manifest))
    rid = manifest["runs"][0]["id"]
    (directory / f"{rid}.progress.json").write_text('{"browser_context":{}}')
    with patch.object(
      DirectMistral, "_post", new_callable=AsyncMock, side_effect=self.answer
    ) as post:
      with self.assertRaisesRegex(ValueError, "one site"):
        await predict([directory, self.study()])
      post.assert_not_awaited()
      folder = await predict([directory])
      report = (folder / "feedback.html").read_text()
      self.assertIn("Materials explorer", report)
      self.assertIn("What researchers may ask for", report)
      self.assertNotIn("chemist", report)
      replay = next(folder.glob("*/*.review.html")).read_text()
      self.assertIn("Completion unverified", replay)
      self.assertNotIn("CurryBO", replay)
      self.assertNotIn("batches verified", replay)
      for call in post.await_args_list:
        self.assertNotIn("Chemical representation", str(call.args[0]))
        self.assertNotIn("CurryBO", str(call.args[0]))
        schema = call.args[0]["response_format"]["json_schema"]
        if schema["name"] in ("DifficultyReviewer", "RequestReviewer"):
          self.assertNotIn("maxItems", schema["schema"]["properties"]["items"])
          self.assertNotIn("up to five", str(call.args[0]))
