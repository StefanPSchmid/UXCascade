"""Observe persisted workflow transitions without looking up scientific answers."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.domain.services.currybo_lab import BATCH_SIZE, Condition


@dataclass
class SavedRun:
  id: int
  parent_id: int | None
  options: dict[str, list[str]]
  measurements: list[dict[str, str]]
  recommendations: list[Condition]
  configured: bool
  roles: dict[str, str] = field(default_factory=dict)
  minimized: bool = False

  @property
  def complete_rows(self) -> int:
    return sum(
      bool(row) and all(str(v).strip() for v in row.values())
      for row in self.measurements
    )


@dataclass
class Batch:
  parent: int
  child: int
  baseline: int
  saved: int = 0


class CampaignProgress:
  """Count a three-point execution followed by three new rows on the same branch.

  The observer has no answer table. Naming, objective direction, assignments and
  numerical values never gate measurement requests or the round counter.
  """

  def __init__(self, initial: dict[str, list[str]], additions: list[str]):
    self.initial = {k: set(v) for k, v in initial.items()}
    self.additions = set(additions)
    self.campaign_id: int | None = None
    self.completed: list[Batch] = []
    self.pending: Batch | None = None
    self.setup_observed = False
    self.expanded = False
    self.executions: set[int] = set()
    self.flags: set[str] = set()
    self.status = "awaiting_campaign"
    self._baselines: dict[tuple[int, int], int] = {}
    self._fourth_requested = False

  @property
  def rounds(self) -> int:
    return len(self.completed)

  def _review_configuration(self, run: SavedRun) -> None:
    if run.minimized:
      self.flags.add("review_objective_direction")
    # Use the supplied structures, never header spelling, to identify roles.
    for name, values in run.options.items():
      for reagent, structures in self.initial.items():
        expected = "CONDITION" if reagent == "Catalyst" else "SUBSTRATE"
        if (
          run.roles.get(name)
          and structures.intersection(values)
          and run.roles[name] != expected
        ):
          self.flags.add("review_parameter_roles")

  def observe(self, campaign_id: int, runs: list[SavedRun]) -> None:
    self.pending = None
    if self.campaign_id is not None and campaign_id != self.campaign_id:
      self.status = "different_campaign"
      return
    if not runs:
      self.status = "awaiting_campaign"
      return
    if self.completed:
      prior = self.completed[-1]
      parent = next((r for r in runs if r.id == prior.child), None)
      if not parent:
        self.status = "branch_missing"
        return
      if parent.complete_rows < prior.baseline + BATCH_SIZE:
        self.flags.add("review_prior_rows_removed")
    else:
      roots = [r for r in runs if r.parent_id is None]
      if len(roots) != 1:
        self.status = "ambiguous_branch"
        return
      parent = roots[0]

    children = [r for r in runs if r.parent_id == parent.id]
    if parent.configured or children:
      self.setup_observed = True
      self._review_configuration(parent)
    if self.rounds == 3 and not self._fourth_requested:
      # Compare the scope of the run used for batch four with the earlier run.
      # Never infer expansion from the existence of another execution.
      before = next((r for r in runs if r.id == self.completed[-1].parent), None)
      earlier = {v for vs in before.options.values() for v in vs} if before else set()
      options = [set(values) for values in parent.options.values()]
      original = self.initial.get("Imine", set())
      self.expanded = bool(before and self.additions - earlier) and any(
        self.additions | original <= values for values in options
      )
      if children:
        self._fourth_requested = True
        if not self.expanded:
          self.flags.add("review_expansion_before_round_four")
        if not earlier.issubset(set().union(*options)):
          self.flags.add("review_prior_options_removed")

    if self.rounds >= 5:
      self.status = "five_batches_saved"
      return
    if not children:
      self.status = (
        "awaiting_recommendations" if parent.configured else "setup_incomplete"
      )
      return
    # The site overwrites the parent's result on a retry. Only the newest
    # child can be paired with that result. Never pool rows from siblings.
    child = max(children, key=lambda r: r.id)
    self.executions.add(child.id)
    if len(children) > 1:
      self.flags.add("review_multiple_branches")
    if len(parent.recommendations) != BATCH_SIZE:
      self.status = "wrong_batch_size"
      return
    if not parent.complete_rows:
      self.status = "missing_baseline"
      return
    baseline = self._baselines.setdefault((campaign_id, child.id), parent.complete_rows)
    added = child.complete_rows - baseline
    self.pending = Batch(parent.id, child.id, baseline, max(0, added))
    if added != BATCH_SIZE:
      self.status = "batch_in_progress" if added < BATCH_SIZE else "extra_rows"
      return
    # A transcription error or a different chemical assignment is a possible
    # misunderstanding to examine. Never compare the numerical target.
    if not all(
      isinstance(point, dict)
      and point
      and any(
        all(row.get(k) == v for k, v in point.items()) for row in child.measurements
      )
      for point in parent.recommendations
    ):
      self.flags.add("review_recommended_rows")
    self.campaign_id = campaign_id
    self.completed.append(self.pending)
    self.pending = None
    self.status = "five_batches_saved" if self.rounds == 5 else "batch_saved"
