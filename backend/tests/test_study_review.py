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
