import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from test_study_review import event, recorded

from app.agents.study_detection import assess, detect
from app.domain.services.study_evidence import milestones, technical_flag
from app.domain.value_objects.study_issue import StudyIssue, StudyIssues
from app.infrastructure.study_materials import digest
from review_study import review


def issue(**overrides):
  return StudyIssue.model_validate(
    dict(
      steps=[1],
      topic="navigation",
      component="home",
      signal="observation",
      source="possible_interface",
      quote="",
      observation="Searched",
      hypothesis="Label unclear",
      suggestion="Test label",
      expected_effect="Find campaign",
      upt_code="D2",
      severity=2,
    )
    | overrides
  )


class StudyDetectionTests(unittest.IsolatedAsyncioTestCase):
  async def test_issue_retry_preserves_other_windows_and_all_tags(self):
    run = recorded([event(i) for i in range(1, 14)])
    with (
      patch(
        "app.agents.study_detection.TaggingAgent.run",
        AsyncMock(side_effect=[[["browse"]] * 12, [["search"]]]),
      ) as tagger,
      patch(
        "app.agents.study_detection.IssueDetectorAgent.study_issues",
        AsyncMock(
          side_effect=[
            StudyIssues(issues=[issue()]),
            ValueError("truncated"),
            StudyIssues(issues=[issue(steps=[13])]),
          ]
        ),
      ) as detector,
    ):
      original = await detect(run, {}, {"windows": []})
      revised = await detect(run, {}, {"windows": []}, retry_from=original)
      self.assertEqual(len(original["review_gaps"]), 1)
      self.assertEqual(revised["review_gaps"], [])
      self.assertEqual(revised["retried_issue_windows"], [13])
      self.assertEqual(revised["intent_tags"], original["intent_tags"])
      self.assertEqual([i["steps"] for i in revised["issues"]], [[1], [13]])
      self.assertEqual(tagger.await_count, 2)
      self.assertEqual(detector.await_count, 3)
      self.assertEqual([x["step"] for x in detector.await_args.args[0]], [13])

  def test_exposure_requires_evidence(self):
    run = recorded(
      [event(1), event(2, path="/en/campaigns"), event(3, path="/en/campaigns/12")]
    )
    result = milestones(run, {"first_campaign_step": 2, "verified_rounds": 0})
    self.assertEqual(
      result["by_step"], {"1": "discover", "2": "create", "3": "configure"}
    )
    self.assertEqual(result["stages"]["create"]["state"], "verified")
    self.assertEqual(result["stages"]["configure"]["state"], "attempted_unfinished")
    self.assertEqual(result["stages"]["rounds_1_3"]["state"], "unreached")
    self.assertEqual(
      milestones(run, {})["stages"]["configure"]["state"], "insufficient_evidence"
    )

  def test_save_precedes_change_of_stage_and_final_explanation_needs_review(self):
    events = (
      [event(1), event(2, path="/en/campaigns")]
      + [event(i, path="/en/campaigns/5") for i in range(3, 10)]
      + [event(10, "done")]
    )
    trace = milestones(
      recorded(events),
      dict(
        first_campaign_step=2,
        setup_step=3,
        verified_rounds=5,
        expansion_step=7,
        batches=[{"verified_step": i} for i in (4, 5, 6, 8, 9)],
      ),
    )
    self.assertEqual(trace["by_step"]["6"], "rounds_1_3")
    self.assertEqual(trace["by_step"]["7"], "expand")
    self.assertEqual(trace["by_step"]["8"], "rounds_4_5")
    self.assertEqual(trace["stages"]["interpret"]["state"], "requires_expert_review")

  def test_skipped_expansion_never_inferred_from_execution(self):
    events = [event(i, path="/en/campaigns/12") for i in range(1, 10)]
    report = milestones(
      recorded(events),
      dict(
        first_campaign_step=1,
        setup_step=2,
        verified_rounds=5,
        batches=[{"verified_step": i} for i in (3, 4, 5, 7, 8)],
      ),
    )
    self.assertIsNone(report["stages"]["expand"]["verified_step"])
    self.assertEqual(report["stages"]["rounds_4_5"]["verified_step"], 8)

  def test_numeric_lab_responses_and_legacy_results(self):
    for value in ["-0.234", "0", "1.20", "Delta_Delta_G = -0.02"]:
      self.assertIsNone(technical_flag(event(1, "measure_reaction", result=value)))
    for value in ["Unknown reaction", "NaN", ""]:
      self.assertEqual(
        technical_flag(event(1, "measure_reaction", result=value)), "lab_or_request"
      )

  def test_repeated_click_and_fabricated_quote_are_not_difficulties(self):
    events = [event(i) for i in range(1, 4)]
    trace = milestones(recorded(events), {})
    self.assertIsNone(assess(issue(steps=[9]), events, trace))
    for proposal in [
      issue(signal="three_failed_attempts", steps=[1, 2, 3]),
      issue(signal="help_request", quote="please help"),
    ]:
      self.assertFalse(assess(proposal, events, trace)["difficulty_candidate"])
    events[-1] = event(3, "done", result="Please help identify the target column")
    candidate = assess(
      issue(signal="help_request", quote="Please help", steps=[3]), events, trace
    )
    self.assertTrue(candidate["difficulty_candidate"])
    self.assertEqual(candidate["evidence"][0]["screenshot"], "image3")

  def test_separate_technical_and_website_evidence(self):
    events = [
      event(i, result="Element index 5 not available - page may have changed")
      for i in (1, 2, 3)
    ]
    result = assess(
      issue(signal="three_failed_attempts", steps=[1, 2, 3]),
      events,
      milestones(recorded(events), {}),
    )
    self.assertFalse(result["difficulty_candidate"])
    self.assertEqual(result["source"], "agent_or_tool")
    self.assertEqual(
      technical_flag(event(1, "measure_reaction", result="Open the campaign")),
      "lab_or_request",
    )
    warning = event(
      1,
      "type",
      result="The field's actual value '' differs from typed text 'SUBSTRATE'.",
    )
    self.assertEqual(technical_flag(warning), "input_value_mismatch")
    self.assertEqual(
      assess(issue(), [warning], milestones(recorded([warning]), {}))["source"],
      "agent_or_tool",
    )
    events = [event(i, result="Submission rejected by validation") for i in (1, 2, 3)]
    result = assess(
      issue(signal="three_failed_attempts", steps=[1, 2, 3]),
      events,
      milestones(recorded(events), {}),
    )
    self.assertTrue(result["difficulty_candidate"])

  async def test_gaps_and_invalid_citations_are_retained(self):
    run = recorded([event(1), event(2, path="/en/campaigns")])
    with (
      patch(
        "app.agents.study_detection.TaggingAgent.run",
        AsyncMock(side_effect=ValueError()),
      ),
      patch(
        "app.agents.study_detection.IssueDetectorAgent.study_issues",
        AsyncMock(
          return_value=StudyIssues(
            issues=[issue(steps=[1, 2]), issue(steps=[3]), issue()]
          )
        ),
      ),
    ):
      result = await detect(run, {}, {"windows": []})
    self.assertEqual(len(result["review_gaps"]), 3)
    self.assertEqual(len(result["issues"]), 1)
    self.assertEqual(len(result["intent_tags"]), 2)

  async def test_complete_local_review_and_reuse(self):
    with TemporaryDirectory() as tmp:
      folder = Path(tmp) / "E"
      folder.mkdir()
      (folder / "review_inputs").mkdir()
      (folder / "review_inputs" / "debrief.md").write_text("questions")
      rid = str(uuid4())
      run = recorded([event(1)])
      run.id = rid
      run.success = True
      run.event_snapshots = [
        run.event_snapshots[0].model_copy(update={"agent_run_id": rid})
      ]
      (folder / f"{rid}.json").write_text(run.model_dump_json())
      manifest = dict(
        experiment_id="E",
        profiles={"P2": "test"},
        runs=[{"id": rid}],
        debrief_sha256=digest("questions"),
      )
      (folder / "manifest.json").write_text(json.dumps(manifest))
      with (
        patch("builtins.print"),
        patch("review_study.require_local_reviewer", return_value="local"),
        patch("review_study.ollama_digest", AsyncMock(return_value="digest")),
        patch(
          "app.agents.base.BaseAgent._call",
          AsyncMock(
            side_effect=[
              '{"account":"ok","items":[]}',
              '{"step_1":["explore"]}',
              json.dumps({"issues": [issue().model_dump()]}),
            ]
          ),
        ) as call,
      ):
        await review(folder, detect_issues=True)
        await review(folder, detect_issues=True, archive=True)
        self.assertEqual(call.await_count, 3)
      report = json.loads((folder / f"{rid}.findings.json").read_text())
      self.assertEqual(report["profile"], "P2")
      self.assertIn("Step", (folder / f"{rid}.review.html").read_text())
      self.assertEqual(len(report["issues"]), 1)
      self.assertIn("Discrepancy", (folder / f"{rid}.review.md").read_text())

  async def test_typing_into_an_icon_is_not_a_website_issue(self):
    run = recorded([event(1, "type")])
    with (
      patch(
        "app.agents.study_detection.TaggingAgent.run", AsyncMock(return_value=[[]])
      ),
      patch(
        "app.agents.study_detection.IssueDetectorAgent.study_issues",
        AsyncMock(return_value=StudyIssues(issues=[issue()])),
      ),
    ):
      result = await detect(
        run, {"browser_context": {"1": {"tag": "svg"}}}, {"windows": []}
      )
    self.assertEqual(
      result["technical_events"][0]["technical_flag"], "invalid_input_target"
    )
    self.assertEqual(result["issues"][0]["source"], "agent_or_tool")

  async def test_declared_click_with_different_action_needs_review(self):
    run = recorded([event(1, "type")])
    with (
      patch(
        "app.agents.study_detection.TaggingAgent.run", AsyncMock(return_value=[[]])
      ),
      patch(
        "app.agents.study_detection.IssueDetectorAgent.study_issues",
        AsyncMock(return_value=StudyIssues(issues=[issue()])),
      ),
    ):
      result = await detect(
        run,
        {"browser_context": {"1": {"reported_goal": "Click the requested button"}}},
        {"windows": []},
      )
    self.assertEqual(
      result["technical_events"][0]["technical_flag"], "goal_action_mismatch"
    )
    self.assertEqual(result["issues"][0]["source"], "agent_or_tool")
