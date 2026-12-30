import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

import yaml

from app.agents.study_review import (
  DebriefAgent,
  compact_event,
  load_record,
  observer_summary,
  require_local_reviewer,
  review_prompt,
)
from app.core.config import settings
from app.domain.entities.experiment import AgentRun
from app.domain.entities.snapshot import EventSnapshot
from app.domain.value_objects.action import Action, TabMetadata
from app.domain.value_objects.persona import Persona
from app.infrastructure.browser_adapter import STUDY_CONTROLS, _study_action_schema
from run_experiment import ROOT, ExperimentConfig


def event(step, kind="click", path="/en", result="clicked", errors=None):
  return EventSnapshot(
    agent_run_id="R",
    step=step,
    raw_html="hidden",
    prompt="hidden",
    reasoning="test",
    screenshot=f"image{step}",
    tab_metadata=TabMetadata(url="http://localhost:3000" + path, title="CurryBO"),
    action=Action(type=kind),
    action_result=result,
    errors=errors or [],
  )


def recorded(events):
  return AgentRun(
    id="R",
    experiment_id="E",
    persona=Persona(traits={"chemist_profile": "test", "_url": "private"}),
    goal="goal",
    event_snapshots=events,
  )


class ReviewTests(unittest.IsolatedAsyncioTestCase):
  async def test_flash_pipeline_and_reuse(self):
    from uuid import uuid4

    from app.infrastructure.mistral import FLASH, MISTRAL_URL, DirectMistral
    from app.infrastructure.study_materials import digest
    from review_study import review

    with TemporaryDirectory() as tmp:
      directory = Path(tmp) / str(uuid4())
      (directory / "review_inputs").mkdir(parents=True)
      (directory / "review_inputs" / "debrief.md").write_text("Review")
      run = recorded([event(1)])
      rid = str(uuid4())
      run = run.model_copy(
        update={
          "id": rid,
          "experiment_id": directory.name,
          "event_snapshots": [event(1).model_copy(update={"agent_run_id": rid})],
        }
      )
      (directory / f"{run.id}.json").write_text(run.model_dump_json())
      (directory / f"{run.id}.progress.json").write_text(
        json.dumps({"workflow_version": 3, "verified_rounds": 0})
      )
      manifest = {
        "workflow_version": 3,
        "study_reviewer": FLASH,
        "config": {"provider": "compatible", "model": FLASH},
        "debrief_sha256": digest("Review"),
        "experiment_id": directory.name,
        "runs": [{"id": run.id}],
      }
      (directory / "manifest.json").write_text(json.dumps(manifest))

      def answer(payload):
        self.assertEqual(payload["model"], FLASH)
        self.assertEqual(payload["temperature"], 1.0)
        schema = payload["response_format"]["json_schema"]
        self.assertTrue(schema["strict"])
        role = schema["name"]
        if role == "DebriefAgent":
          self.assertEqual(
            json.loads(payload["messages"][1]["content"])["observer"][
              "verified_rounds"
            ],
            0,
          )
        out = {
          "DebriefAgent": {"account": "Partial", "items": []},
          "TaggingAgent": {"step_1": ["search"]},
          "IssueDetectorAgent": {"issues": []},
        }[role]
        return {
          "choices": [
            {
              "message": {
                "content": [
                  {"type": "thinking", "text": "ignore"},
                  {"type": "text", "text": json.dumps(out)},
                ]
              }
            }
          ]
        }

      with (
        patch.multiple(
          settings, COMPATIBLE_API_KEY="test", COMPATIBLE_BASE_URL=MISTRAL_URL
        ),
        patch.object(DirectMistral, "_post", AsyncMock(side_effect=answer)) as call,
        patch("review_study.ollama_digest", side_effect=AssertionError),
      ):
        await review(directory, detect_issues=True)
        await review(directory, detect_issues=True)
        self.assertEqual(call.await_count, 3)
        result = json.loads((directory / f"{run.id}.findings.json").read_text())
        self.assertEqual(result["metadata"]["reviewer"], FLASH)
        self.assertIsNone(result["metadata"]["digest"])
        self.assertEqual(result["review_gaps"], [])
        self.assertEqual(result["intent_tags"][0]["tags"], ["search"])
        with patch.object(settings, "COMPATIBLE_BASE_URL", "https://other.invalid"):
          with self.assertRaises(ValueError):
            await review(directory, detect_issues=True)
        self.assertEqual(call.await_count, 3)

  def test_observer_hides_future_counts(self):
    progress = {
      "workflow_version": 3,
      "batches": [{"verified_step": 5}],
      "observations": [
        {"step": 3, "evidence": {"matched": 1}},
        {"step": 5, "evidence": {"matched": 0}},
      ],
    }
    self.assertEqual(observer_summary(progress, 4)["verified_rounds"], 0)
    self.assertEqual(observer_summary(progress, 4)["pending_matched"], 1)
    self.assertEqual(observer_summary(progress, 5)["verified_rounds"], 1)

  def test_profile_selection_and_debrief_isolation(self):
    with TemporaryDirectory() as tmp:
      folder = Path(tmp)
      source = ROOT / "experiments/currybo-study"
      (folder / "profiles.yaml").write_text((source / "personas.yaml").read_text())
      (folder / "after.md").write_text("only post task")
      plan = dict(
        name="study",
        model="test",
        provider="ollama",
        goals=["shared"],
        target_url="http://localhost:3000/en",
        personas_file="profiles.yaml",
        debrief_file="after.md",
        profiles=["Experimental chemist", "BO expert"],
        repetitions=2,
      )
      file = folder / "plan.yaml"
      file.write_text(yaml.safe_dump(plan))
      config = ExperimentConfig.from_file(file)
      self.assertEqual(config.run_count, 4)
      self.assertNotIn("only post task", config.model_dump_json())
      metadata = config.review_inputs(folder)
      self.assertEqual(set(metadata["profiles"]), {"Experimental chemist", "BO expert"})
      self.assertEqual(review_prompt(folder, metadata), "only post task")
      (folder / "review_inputs/debrief.md").write_text("changed")
      with self.assertRaises(ValueError):
        review_prompt(folder, metadata)
      for change in (
        dict(profiles=["unknown"]),
        dict(profiles=["Experimental chemist", "Experimental chemist"]),
        dict(traits={"x": ["y"]}),
      ):
        file.write_text(yaml.safe_dump(plan | change))
        with self.assertRaises(ValueError):
          ExperimentConfig.from_file(file)

  def test_current_profiles_share_context_without_assuming_expertise(self):
    cfg = ExperimentConfig.from_file(ROOT / "experiments/currybo-study.yaml")
    self.assertEqual(cfg.run_count, 4)
    self.assertEqual(len(set(cfg.traits["researcher_profile"])), 4)
    self.assertIn("five years", cfg._profiles["Experimental chemist"])
    self.assertIn("little chemistry experience", cfg._profiles["BO expert"])
    self.assertIn("computational chemist", cfg._profiles["Computational chemist"])
    self.assertIn(
      "several Bayesian optimization campaigns",
      cfg._profiles["Experimental chemist with BO experience"],
    )
    self.assertNotIn("can read molecular structures", cfg.behavior_template)
    self.assertIn("CurryBO uses Bayesian optimization", cfg.goals[0])
    self.assertIn("In the following reaction", cfg.goals[0])
    self.assertNotIn("additional imines", cfg.goals[0])

  async def test_no_future_scope_or_file_payload_and_no_guessed_steps(self):
    events = [event(1, "read_material", result="file payload"), event(2)]
    item = dict(
      step=2,
      topic="other",
      source="unclear",
      observation="x",
      consequence="y",
      suggestion="z",
      certainty="uncertain",
    )
    call = AsyncMock(return_value=json.dumps(dict(account="ok", items=[item])))
    with patch.object(DebriefAgent, "_call", call):
      result = await DebriefAgent().review(
        recorded(events), "instructions", 1, "new imines"
      )
    first, last = [c.kwargs["user"] for c in call.await_args_list]
    self.assertNotIn("new imines", first)
    self.assertIn("new imines", last)
    self.assertNotIn("private", first)
    self.assertNotIn("file payload", str(compact_event(events[0])))
    self.assertIn("delivered successfully", first)
    self.assertIn(
      "page 2 of 5",
      compact_event(
        event(
          3, "read_material", result="Read options.tsv, page 2 of 5 (43 rows)\nprivate"
        )
      )["result"],
    )
    self.assertEqual(result["windows"][0]["rejected_citations"], 1)
    self.assertEqual(result["windows"][1]["items"], [item])

  def test_reject_partial_or_foreign_trace(self):
    with TemporaryDirectory() as tmp:
      directory = Path(tmp) / "E"
      directory.mkdir()
      path = directory / "R.json"
      path.write_text(recorded([event(1)]).model_dump_json())
      self.assertEqual(load_record(directory, "R").id, "R")
      path.write_text(recorded([event(2)]).model_dump_json())
      with self.assertRaises(ValueError):
        load_record(directory, "R")

  def test_offline_review_guard(self):
    with (
      patch.object(settings, "LLM_PROVIDER", "ollama"),
      patch.object(settings, "LLM_BASE_URL", "https://example.org"),
    ):
      with self.assertRaises(ValueError):
        require_local_reviewer()

  def test_recovery_controls_and_history_default(self):
    config = ExperimentConfig.from_file(ROOT / "experiments/currybo-study.yaml")
    self.assertIsNone(config.study_history_items)
    self.assertTrue(
      {"navigate", "go_back", "send_keys", "switch", "close", "wait", "find_text"}
      <= STUDY_CONTROLS
    )
    self.assertFalse(
      {"evaluate", "read_file", "search", "upload_file"} & STUDY_CONTROLS
    )

  def test_ollama_schema_never_filters_ids_or_types(self):
    schema = {
      "$defs": {
        "Actions": {
          "properties": {
            "measure_reaction": {"anyOf": [{"$ref": "#/Reaction"}, {"type": "null"}]},
            "input": {"$ref": "#/Input"},
          }
        },
        "Input": {
          "properties": {"index": {"type": "integer"}, "text": {"type": "string"}}
        },
      }
    }
    _study_action_schema(schema)
    self.assertEqual(
      schema["$defs"]["Input"]["properties"]["index"], {"type": "integer"}
    )
    options = schema["$defs"]["Actions"]["oneOf"]
    self.assertEqual(
      [o["required"] for o in options], [["measure_reaction"], ["input"]]
    )
    self.assertTrue(all(not o["additionalProperties"] for o in options))
