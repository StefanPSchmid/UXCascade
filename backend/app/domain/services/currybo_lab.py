"""Offline validation and lookup for a single-target, fully measured design."""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
from math import prod
from pathlib import Path
from typing import Literal

Condition = Mapping[str, str]
BATCH_SIZE = 3


def read_table(path: Path) -> tuple[tuple[str, ...], list[dict[str, str]]]:
  with path.open(encoding="utf-8-sig", newline="") as stream:
    reader = csv.reader(stream, strict=True)
    fields = tuple(cell.strip() for cell in next(reader, []))
    if not fields or not all(fields) or len(set(fields)) != len(fields):
      raise ValueError(f"{path.name} requires unique, nonempty headers")
    rows = []
    for row in reader:
      if row:
        if len(row) != len(fields):
          raise ValueError(
            f"{path.name} has an incomplete row at line {reader.line_num}"
          )
        rows.append(dict(zip(fields, (cell.strip() for cell in row))))
    if not rows:
      raise ValueError(f"{path.name} has no data")
    return fields, rows


class CurryBOLab:
  """Research-side answer table. Never pass the table or release state to the agent."""

  def __init__(
    self,
    options: Path,
    measurements: Path,
    full: Path,
    *,
    reserve: Mapping[str, Sequence[str]],
    target: Literal["Yield", "Delta_Delta_G"] = "Yield",
  ):
    self.target = target
    self.fields, rows = read_table(options)
    if target in self.fields or not reserve or not set(reserve) <= set(self.fields):
      raise ValueError("Specify a reagent release using option column names")
    self._aliases: dict[str, dict[str, str]] = {}
    self._initial: dict[str, list[str]] = {}
    self._release: dict[str, list[str]] = {}
    for field in self.fields:
      held = set(reserve.get(field, ()))
      aliases = self._aliases[field] = {}
      initial = self._initial[field] = []
      release = self._release[field] = []
      for row in rows:
        cell = row[field]
        if not cell:
          continue
        label, _, structure = cell.partition(";")
        if not label or (";" in cell and not structure):
          raise ValueError(f"Invalid option in {field}")
        for alias in {label, structure or label, cell}:
          if alias in aliases:
            raise ValueError(f"Ambiguous reagent identifier in {field}")
          aliases[alias] = cell
        if label in held:
          release.append(cell)
          held.remove(label)
        else:
          initial.append(cell)
      if held or not initial:
        raise ValueError(f"Invalid reagent split in {field}")
    if not any(self._release.values()):
      raise ValueError("Reserve at least one reagent for expansion")

    self._table = self._load_observations(full, expanded=True)
    if len(self._table) != self.size(expanded=True):
      raise ValueError("Missing measurements in the expanded answer table")
    seeds = self._load_observations(measurements, expanded=False)
    if any(self._table[key] != value for key, value in seeds.items()):
      raise ValueError("Initial measurements disagree with the answer table")
    self.seeds = seeds
    self.seed_count = len(seeds)

  def size(self, *, expanded: bool) -> int:
    return prod(
      len(self._initial[f]) + (len(self._release[f]) if expanded else 0)
      for f in self.fields
    )

  def materials(self, *, release: bool) -> dict[str, list[str]]:
    """Return only the initial list or only the additional reagents."""
    source = self._release if release else self._initial
    return {f: list(items) for f, items in source.items() if items}

  def key(self, condition: Condition, *, expanded: bool) -> tuple[str, ...]:
    if set(condition) != set(self.fields):
      raise ValueError("Expected one value for each parameter")
    values = []
    for field in self.fields:
      value = self._aliases[field].get(condition[field].strip())
      if value is None or (not expanded and value not in self._initial[field]):
        raise ValueError(f"Unavailable reagent in {field}")
      values.append(value)
    return tuple(values)

  def _load_observations(
    self, path: Path, *, expanded: bool
  ) -> dict[tuple[str, ...], Decimal]:
    headers, rows = read_table(path)
    if set(headers) != {*self.fields, self.target}:
      raise ValueError(f"{path.name} requires all parameter columns and {self.target}")
    data = {}
    for row in rows:
      try:
        value = Decimal(row.pop(self.target))
      except InvalidOperation as exc:
        raise ValueError(f"Invalid {self.target} in {path.name}") from exc
      if not value.is_finite():
        raise ValueError(f"Nonfinite {self.target} in {path.name}")
      if self.target == "Yield" and not 0 <= value <= 1:
        raise ValueError(f"Expected a fractional yield in {path.name}")
      key = self.key(row, expanded=expanded)
      if key in data:
        raise ValueError(f"Repeated condition in {path.name}")
      data[key] = value
    return data

  def batch_values(
    self, recommended: Sequence[Condition], *, completed_rounds: int
  ) -> dict[tuple[str, ...], Decimal]:
    """Evaluator only. Validate the recommendations read from a saved run."""
    if not 0 <= completed_rounds < 5:
      raise ValueError("No active round")
    if len(recommended) != BATCH_SIZE:
      raise ValueError(f"Expected a batch of {BATCH_SIZE} conditions")
    keys = [self.key(row, expanded=completed_rounds >= 3) for row in recommended]
    if len(set(keys)) != BATCH_SIZE:
      raise ValueError("Each batch must contain distinct conditions")
    return {key: self._table[key] for key in keys}

  def lookup_batch(
    self,
    requests: Sequence[Condition],
    *,
    recommended: Sequence[Condition],
    completed_rounds: int,
  ) -> list[Decimal]:
    """Verify one full batch against one saved run. Return values in request order."""
    expected = self.batch_values(recommended, completed_rounds=completed_rounds)
    if len(requests) != BATCH_SIZE:
      raise ValueError(f"Expected a batch of {BATCH_SIZE} conditions")
    keys = [self.key(row, expanded=completed_rounds >= 3) for row in requests]
    if len(set(keys)) != BATCH_SIZE:
      raise ValueError("Each batch must contain distinct conditions")
    if set(keys) != expected.keys():
      raise ValueError("Batch does not match the saved recommendations")
    return [expected[key] for key in keys]
