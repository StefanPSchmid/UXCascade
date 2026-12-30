"""Observe persisted workflow transitions and verify transfers against actual lab receipts."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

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
  matched: int = 0
  checks: list[dict] = field(default_factory=list)


def numeric(value: str) -> Decimal | None:
  try:
    number = Decimal(str(value))
    return number if number.is_finite() else None
  except InvalidOperation:
    return None


def row_key(row: dict):
  return tuple(sorted((k, str(v).strip()) for k, v in row.items()))


class CampaignProgress:
  """Verify complete proposal transfers along one campaign branch."""

  def __init__(self, initial: dict[str, list[str]], additions: list[str]):
    self.initial = {k: set(v) for k, v in initial.items()}
    self.additions = set(additions)
    self.campaign_id: int | None = None
    self.completed: list[Batch] = []
    self.pending: Batch | None = None
    self.setup_observed = False
    self.expanded = False
    self.executions: set[int] = set()
    self.execution_sizes: dict[int, int] = {}
    self.skipped: dict[int, int] = {}
    self.flags: set[str] = set()
    self.status = "awaiting_campaign"
    self._baseline: Counter | None = None
    self._branch: tuple[int, int, int] | None = None
    self._receipts: dict[tuple[str, ...], tuple[Decimal, int]] = {}
    self._seen_rows: dict[tuple, int] = {}
    self._last_step = 0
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

  def initial_options_evidence(self, runs: list[SavedRun]) -> dict | None:
    """Check the first saved option sets even before a measurement exists."""
    roots = [r for r in runs if r.parent_id is None]
    if len(roots) != 1 or not roots[0].options:
      return None
    groups = [
      Counter(str(v).strip() for v in values if v is not None and str(v).strip())
      for values in roots[0].options.values()
    ]
    expected = [Counter(values) for values in self.initial.values()]
    return {
      "saved_counts": sorted(g.total() for g in groups),
      "matches_initial_files": len(groups) == len(expected)
      and all(g in groups for g in expected),
    }

  def record_lab(self, reaction: Condition, result: Decimal, step: int) -> None:
    """Log a successful request privately, without changing the lab response."""
    if self.pending is None:
      return
    key = tuple(reaction[name].strip() for name in self.initial)
    self._receipts.setdefault(key, (result, step))

  def _verify(self, parent: SavedRun, child: SavedRun, step: int) -> None:
    assert self.pending is not None and self._baseline is not None
    batch = self.pending
    # Subtract the original rows as a multiset. A repeated row, edit or
    # reordering must never substitute for a missing proposal.
    rows = Counter(
      row_key(row)
      for row in child.measurements
      if row and all(str(v).strip() for v in row.values())
    )
    added = rows - self._baseline
    batch.saved = added.total()
    self._seen_rows = {row: self._seen_rows.get(row, step) for row in added}
    if self._baseline - rows:
      self.flags.add("review_prior_rows_removed")
      self.status = "baseline_changed"
      return
    # Map named columns through the actual option sets, including custom labels.
    names = {}
    for role, initial in self.initial.items():
      matches = [
        name
        for name, options in parent.options.items()
        if initial.intersection(options)
      ]
      if len(matches) != 1:
        self.status = "ambiguous_reagents"
        return
      names[role] = matches[0]
    targets = [k for k, role in child.roles.items() if role == "TARGET"]
    if not child.roles:
      targets = [k for k in parent.measurements[0] if k not in names.values()]
    if len(targets) != 1 or len(set(names.values())) != 3:
      self.status = "ambiguous_columns"
      return
    target = targets[0]

    def identity(row):
      return tuple(str(row.get(names[role], "")).strip() for role in self.initial)

    points = [identity(p) for p in parent.recommendations]
    if len(set(points)) != BATCH_SIZE or any(not all(point) for point in points):
      self.status = "invalid_proposals"
      self.flags.add("review_recommended_rows")
      return
    for index, key in enumerate(points, 1):
      matching = [row for row in added.elements() if identity(dict(row)) == key]
      check = {"proposal": index, "status": "not_saved"}
      batch.checks.append(check)
      if not matching:
        continue
      if len(matching) != 1:
        check["status"] = "duplicate_row"
        continue
      row = matching[0]
      saved_step = self._seen_rows[row]
      check["saved_step"] = saved_step
      receipt = self._receipts.get(key)
      if receipt is None or receipt[1] >= saved_step:
        check["status"] = "no_prior_matching_lookup"
        continue
      expected, lab_step = receipt
      check["lab_step"] = lab_step
      actual = numeric(dict(row).get(target, ""))
      if actual != expected:
        check["status"] = "value_mismatch"
        continue
      check["status"] = "matched"
      batch.matched += 1
    if batch.saved != BATCH_SIZE:
      self.status = "batch_in_progress" if batch.saved < BATCH_SIZE else "extra_rows"
    elif batch.matched != BATCH_SIZE:
      self.status = "unverified_transfers"
      self.flags.add("review_recommended_rows")

  def observe(
    self, campaign_id: int, runs: list[SavedRun], step: int | None = None
  ) -> None:
    self._last_step = step if step is not None else self._last_step + 1
    self.pending = None
    if self.campaign_id is not None and campaign_id != self.campaign_id:
      self.status = "different_campaign"
      return
    if not runs:
      self.status = "awaiting_campaign"
      return
    # Count all saved executions, even beyond a break in the verified path.
    # A retry overwrites the parent results. Only the newest child can be
    # paired to that result. Never reconstruct sizes for unseen older retries.
    by_id = {run.id: run for run in runs}
    newest = {}
    for run in runs:
      if run.parent_id is not None and run.parent_id in by_id:
        self.executions.add(run.id)
        newest[run.parent_id] = max(newest.get(run.parent_id, run.id), run.id)
    for parent_id, child_id in newest.items():
      proposals = by_id[parent_id].recommendations
      if proposals:
        self.execution_sizes[child_id] = len(proposals)
        if len(proposals) != BATCH_SIZE:
          self.flags.add("review_batch_size")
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

    # A user may continue in a child after accidentally requesting a different
    # batch size. That execution earns no credit. Only advance across a unique
    # chain with a subsequent execution, never across an unverified triple.
    # Skip no missing results and require the copied baseline to survive.
    seen = set()
    while (
      parent.id in newest
      and parent.recommendations
      and len(parent.recommendations) != BATCH_SIZE
    ):
      if parent.id in seen:
        self.status = "ambiguous_branch"
        return
      seen.add(parent.id)
      child_id = newest[parent.id]
      if child_id not in newest or sum(r.parent_id == parent.id for r in runs) != 1:
        break
      descendant = by_id[child_id]
      baseline = Counter(
        row_key(row)
        for row in parent.measurements
        if row and all(str(v).strip() for v in row.values())
      )
      if not baseline or baseline - Counter(
        row_key(row) for row in descendant.measurements
      ):
        self.flags.add("review_prior_rows_removed")
        self.status = "baseline_changed"
        return
      self.skipped[child_id] = len(parent.recommendations)
      self.flags.add("review_recovery_after_wrong_batch")
      parent = descendant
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
    if len(children) > 1:
      self.flags.add("review_multiple_branches")
    if len(parent.recommendations) != BATCH_SIZE:
      self.status = "wrong_batch_size"
      return
    if not parent.complete_rows:
      self.status = "missing_baseline"
      return
    branch = (campaign_id, parent.id, child.id)
    if branch != self._branch:
      self._branch = branch
      self._receipts.clear()
      self._seen_rows.clear()
      self._baseline = Counter(
        row_key(row)
        for row in parent.measurements
        if row and all(str(v).strip() for v in row.values())
      )
    assert self._baseline is not None
    self.pending = Batch(parent.id, child.id, self._baseline.total())
    self._verify(parent, child, self._last_step)
    if self.pending.saved != BATCH_SIZE or self.pending.matched != BATCH_SIZE:
      return
    self.campaign_id = campaign_id
    self.completed.append(self.pending)
    self.pending = None
    self.status = "five_batches_saved" if self.rounds == 5 else "batch_saved"
