"""Verify one campaign branch without controlling the browser or writing lab data."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

from app.domain.services.currybo_lab import BATCH_SIZE, Condition, CurryBOLab

Key = tuple[str, ...]
Observations = dict[Key, Decimal]


@dataclass
class SavedRun:
  id: int
  parent_id: int | None
  options: dict[str, list[str]]
  measurements: list[dict[str, str]]
  recommendations: list[Condition]
  setup_valid: bool
  estimate: dict | None = None


@dataclass
class Batch:
  parent: int
  child: int
  values: Observations
  requested: set[Key] = field(default_factory=set)
  saved: int = 0


def matches(required: Observations, saved: Observations) -> bool:
  # Converting browser numbers through JavaScript can change the last decimal.
  return all(
    k in saved and abs(saved[k] - v) <= Decimal("1e-12") for k, v in required.items()
  )


class CampaignProgress:
  """One study session. Only persisted, matched child rows advance a round."""

  def __init__(self, lab: CurryBOLab):
    self.lab = lab
    self.campaign_id: int | None = None
    self.completed: list[Batch] = []
    self.pending: Batch | None = None
    self.expected = lab.seeds.copy()
    self.setup_verified = False
    self.expanded = False
    self._premature_children: set[int] = set()
    self.status = "awaiting_campaign"
    self.estimate: dict | None = None
    self._ready = False

  @property
  def rounds(self) -> int:
    return len(self.completed)

  def _observations(self, run: SavedRun) -> Observations:
    result = {}
    for row in run.measurements:
      point = dict(row)
      value = Decimal(str(point.pop(self.lab.target)))
      key = self.lab.key(point, expanded=self.rounds >= 3)
      if not value.is_finite() or key in result:
        raise ValueError("Invalid measurement")
      result[key] = value
    return result

  def _scope(self, run: SavedRun, expanded: bool) -> bool:
    expected = self.lab.materials(release=False)
    if expanded:
      for name, additions in self.lab.materials(release=True).items():
        expected[name].extend(additions)
    return run.options.keys() == expected.keys() and all(
      sorted(run.options[name]) == sorted(values) for name, values in expected.items()
    )

  def observe(self, campaign_id: int, runs: list[SavedRun]) -> None:
    self._ready = False
    if self.campaign_id is not None and campaign_id != self.campaign_id:
      self.status = "different_campaign"
      return
    try:
      self._observe(campaign_id, runs)
    except (ValueError, KeyError, TypeError, InvalidOperation, AttributeError):
      # A partially edited table is a valid observation, never a lab authorization.
      self.status = "invalid_or_partial_data"

  def _observe(self, campaign_id: int, runs: list[SavedRun]) -> None:
    by_id = {r.id: r for r in runs}
    if not runs:
      self.status = "awaiting_campaign"
      return
    if self.completed:
      parent = by_id.get(self.completed[-1].child)
      if parent is None:
        self.status = "branch_missing"
        return
    else:
      roots = [r for r in runs if r.parent_id is None]
      if len(roots) != 1:
        self.status = "ambiguous_branch"
        return
      parent = roots[0]

    if not parent.setup_valid:
      self.status = "setup_incomplete"
      return
    previous = self._observations(parent)
    if previous.keys() != self.expected.keys() or not matches(self.expected, previous):
      self.status = "measurements_changed"
      return
    children = [r for r in runs if r.parent_id == parent.id]
    if not self._scope(parent, self.rounds >= 3):
      if self.rounds == 3:
        # Editing the options later cannot retroactively expand an existing batch.
        self._premature_children.update(child.id for child in children)
      self.status = "awaiting_expansion" if self.rounds == 3 else "scope_mismatch"
      return
    self.setup_verified = True
    if self.rounds >= 3:
      self.expanded = True
    if parent.estimate:
      self.estimate = {
        "run_id": parent.id,
        "rounds_included": self.rounds,
        "optimum": parent.estimate,
      }
    if self.rounds == 5:
      self.status = "five_batches_saved"
      return
    if not children:
      self.status = "awaiting_recommendations"
      return
    # A parent has just one mutable results field. Only its newest child
    # corresponds to the current recommendation, never combine siblings.
    child = max(children, key=lambda r: r.id)
    if child.id in self._premature_children:
      self.status = "recommendations_before_expansion"
      return
    points = parent.recommendations
    if len(points) != BATCH_SIZE:
      self.status = "wrong_batch_size"
      return
    if not child.setup_valid or not self._scope(child, self.rounds >= 3):
      self.status = "child_setup_mismatch"
      return
    batch = self.lab.batch_values(points, completed_rounds=self.rounds)
    if batch.keys() & self.expected.keys():
      self.status = "repeated_recommendation"
      return
    if (
      self.pending is None
      or self.pending.parent != parent.id
      or self.pending.child != child.id
      or self.pending.values != batch
    ):
      self.pending = Batch(parent.id, child.id, batch)
    current = self.pending
    current.saved = 0
    saved = self._observations(child)
    if (
      not matches(self.expected, saved)
      or saved.keys() - self.expected.keys() - current.requested
    ):
      self.status = "unexpected_child_measurements"
      return
    self._ready = True
    current.saved = sum(matches({key: batch[key]}, saved) for key in current.requested)
    if current.saved != BATCH_SIZE:
      self.status = "batch_in_progress"
      return
    self._ready = False
    self.completed.append(current)
    self.expected.update(batch)
    self.pending = None
    self.status = "five_batches_saved" if self.rounds == 5 else "batch_saved"

  def measure(
    self, campaign_id: int, runs: list[SavedRun], request: Condition
  ) -> Decimal:
    self.observe(campaign_id, runs)
    if not self._ready or self.pending is None:
      raise ValueError("No verifiable active batch")
    key = self.lab.key(request, expanded=self.rounds >= 3)
    if key not in self.pending.values:
      raise ValueError("Condition not in active batch")
    self.campaign_id = campaign_id
    self.pending.requested.add(key)
    return self.pending.values[key]
