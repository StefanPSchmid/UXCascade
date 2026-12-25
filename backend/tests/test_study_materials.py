"""Offline checks for editable briefs, isolated file access and agent-chosen entry."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import browser_use
import yaml

from app.agents.simulation_agent import SimulationAgent
from app.domain.entities.experiment import AgentRun
from app.domain.value_objects.persona import Persona
from app.infrastructure.study_materials import (
  FieldChoice,
  ReadChoice,
  UploadChoice,
  instructions,
  register_material_tools,
  snapshot_files,
)
from run_experiment import ROOT, ExperimentConfig


class StudyTests(unittest.IsolatedAsyncioTestCase):
  def setUp(self):
    folder = TemporaryDirectory()
    self.addCleanup(folder.cleanup)
    self.root = Path(folder.name)
    self.plan = yaml.safe_load((ROOT / "experiments/currybo-study.yaml").read_text())
    for name in ("personas_file", "profiles", "debrief_file"):
      self.plan.pop(name)
    self.plan["traits"] = {"background": ["chemist"]}
    self.plan.pop("denmark_lab_update_file")
    self.plan.update(brief_file="brief.md", initial_files=["input.tsv"])
    self.brief = self.root / "brief.md"
    self.brief.write_text("Select a CPA. Use {literal} and ΔΔG‡.")
    self.data = self.root / "input.tsv"
    self.table = "Parameter\tTarget\nC=C\\C\t-0.123\n"
    self.data.write_text(self.table)
    (self.root / "later.tsv").write_text("unreleased")

  def load(self, **overrides):
    path = self.root / "config.yaml"
    path.write_text(yaml.safe_dump(self.plan | overrides))
    return ExperimentConfig.from_file(path)

  async def test_editable_brief_and_input_snapshot(self):
    config = self.load()
    self.assertEqual(config.run_count, 1)
    original = self.brief.read_text()
    self.brief.write_text("Revised instructions")
    self.assertEqual(self.load().goals, ["Revised instructions"])
    self.data.write_text("later changes")
    files = snapshot_files(self.root / "frozen", config.initial_files)
    self.assertEqual(set(files), {"input.tsv"})
    self.assertEqual(files["input.tsv"].read_text(), self.table)
    self.assertNotIn(self.table, config.model_dump_json())

    browser = AsyncMock()
    player = SimulationAgent(
      browser,
      behavior_template=config.behavior_template,
      task_template=config.task_template,
    )
    persona = config.trait_configs()[0]
    run = AgentRun(
      experiment_id="test",
      goal=config.goals[0],
      persona=Persona(
        traits={persona.key: persona.values[0], "_url": str(config.target_url)}
      ),
    )
    await player.run(run, AsyncMock())
    request = browser.run_simulation.await_args.kwargs
    self.assertIn(original, request["task"])
    self.assertNotIn("unreleased", request["task"])

  def test_invalid_inputs(self):
    for changes in [
      dict(goals=["conflicting goal"]),
      dict(brief_file="missing.md"),
      dict(initial_files=["input.tsv", "input.tsv"]),
      dict(initial_files=[".env"]),
      dict(initial_files="input.tsv"),
      dict(initial_files=[]),
      dict(entry_mode="automatic"),
      dict(observation_only=True),
    ]:
      with self.subTest(changes=changes), self.assertRaises(ValueError):
        self.load(**changes)

  def tools(self, mode):
    actions = {"input": SimpleNamespace(function=AsyncMock(return_value="typed"))}
    tools = MagicMock()
    tools.registry.registry.actions = actions

    def action(description, param_model):
      def register(fn):
        actions[fn.__name__] = fn
        return fn

      return register

    tools.action.side_effect = action
    # Avoid loading macOS browser dependencies in the offline test suite.
    with patch.dict(vars(browser_use), ActionResult=SimpleNamespace):
      register_material_tools(
        tools, {self.data.name: self.data}, mode, "http://localhost:3000"
      )
    return actions

  async def test_modes_and_single_cell_typing(self):
    manual = self.tools("manual")
    self.assertEqual(set(manual), {"read_material", "input"})
    self.assertEqual(
      await manual["input"].function(params=SimpleNamespace(text="C=O")), "typed"
    )
    for value in ("A\tB", "A\nB", "A\rB"):
      result = await manual["input"].function(params=SimpleNamespace(text=value))
      self.assertIn("one cell", result.error)
    self.assertNotIn("upload_material", self.tools("clipboard"))
    self.assertNotIn("copy_material", self.tools("upload"))
    self.assertNotIn("paste_material", instructions({}, "manual"))

  async def test_only_declared_files_and_selected_fields(self):
    actions = self.tools("choice")
    file = ReadChoice(filename="input.tsv", page=1)
    read = await actions["read_material"](file)
    self.assertEqual(read.extracted_content, self.table)
    for name in ("later.tsv", "../input.tsv", str(self.data)):
      with self.assertRaises(ValueError):
        await actions["read_material"](ReadChoice(filename=name, page=1))
    session = AsyncMock()
    session.agent_focus_target_id = "tab"
    session.get_current_page_url.return_value = "http://localhost:3000/en"
    page = session.get_current_page.return_value
    page.evaluate.return_value = "copied"
    await actions["copy_material"](file, session)
    self.assertEqual(page.evaluate.await_args.args[-1], self.table)
    node = SimpleNamespace(
      backend_node_id=9, target_id="tab", tag_name="textarea", attributes={}
    )
    session.get_element_by_index.return_value = node
    cdp = session.cdp_client_for_node.return_value
    send = cdp.cdp_client.send
    send.DOM.resolveNode.return_value = {"object": {"objectId": "element"}}
    send.Runtime.callFunctionOn.return_value = {"result": {"value": self.table}}
    await actions["paste_material"](FieldChoice(index=12), session)
    session.get_element_by_index.assert_awaited_with(12)
    send.Input.insertText.assert_awaited_once_with(
      params={"text": self.table}, session_id=cdp.session_id
    )
    attach = UploadChoice(filename=file.filename, index=12)
    await actions["upload_material"](attach, session)
    send.DOM.setFileInputFiles.assert_not_awaited()
    node.tag_name = "input"
    node.attributes = {"type": "file"}
    await actions["upload_material"](attach, session)
    self.assertEqual(
      send.DOM.setFileInputFiles.await_args.kwargs["params"]["files"], [str(self.data)]
    )
    session.get_current_page_url.return_value = "http://localhost:9000/"
    with self.assertRaises(ValueError):
      await actions["upload_material"](attach, session)
    send.DOM.setFileInputFiles.assert_awaited_once()

  async def test_paged_material_preview(self):
    self.data.write_text("Header\n" + "".join(f"row{n}\n" for n in range(1, 24)))
    actions = self.tools("choice")
    first = await actions["read_material"](ReadChoice(filename="input.tsv", page=1))
    self.assertIn("page 1 of 3", first.extracted_content)
    self.assertNotIn("row11", first.extracted_content)
    self.assertIn('"page": 2', first.extracted_content)
    with self.assertRaises(ValueError):
      ReadChoice.model_validate({"filename": "input.tsv"})
    last = await actions["read_material"](ReadChoice(filename="input.tsv", page=3))
    self.assertIn("Header\nrow21\nrow22\nrow23", last.extracted_content)
    self.assertEqual(len(self.data.read_text().splitlines()), 24)
