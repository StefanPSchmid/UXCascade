"""Prepare the development example offline. Do not use the public answer table for a study."""

from __future__ import annotations

import csv
from itertools import product, zip_longest
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from app.domain.services.currybo_lab import CurryBOLab, read_table

ROOT = Path(__file__).resolve().parent.parent
STUDY = ROOT / "backend" / "experiments" / "currybo-study"
INITIAL_IMINE = "O=C(C1=CC=CC=C1)/N=C/C2=CC=CC=C2"


def prepare_denmark(workspace: Path, destination: Path) -> CurryBOLab:
  """Normalize Denmark's enumerated candidate rows to CurryBO's option columns."""
  source = workspace / "currybo-webapp" / "public" / "datasets"
  fields, options = read_table(source / "denmark_options.csv")
  target = "Delta_Delta_G"
  if fields != ("Catalyst", "Imine", "Thiol"):
    raise ValueError("Unexpected Denmark parameters")
  columns = [list(dict.fromkeys(row[field] for row in options)) for field in fields]
  candidates = {tuple(row[f] for f in fields) for row in options}
  if len(candidates) != len(options) or candidates != set(product(*columns)):
    raise ValueError("Denmark options must enumerate the complete study space once")

  # The full table has additional thiols outside the published option set.
  def observations(suffix: str) -> dict[tuple[str, ...], str]:
    headers, rows = read_table(source / f"denmark_{suffix}.csv")
    if set(headers) != {*fields, target}:
      raise ValueError(f"Unexpected Denmark {suffix} columns")
    results = {}
    for row in rows:
      key = tuple(row[f] for f in fields)
      if key in results:
        raise ValueError(f"Repeated Denmark condition in {suffix}")
      results[key] = row[target]
    return results

  full = observations("full")
  supplied = observations("measurements")
  if not supplied.keys() <= candidates <= full.keys():
    raise ValueError("Missing Denmark conditions in options or full table")
  if INITIAL_IMINE not in columns[1]:
    raise ValueError("The study imine is missing from Denmark options")
  reserve = {"Imine": [imine for imine in columns[1] if imine != INITIAL_IMINE]}
  # Hold the imine fixed, preserving the original catalyst/thiol pairings.
  # Read each new triple's own measured value from the complete table.
  seeds = [(cpa, INITIAL_IMINE, thiol) for cpa, _, thiol in supplied]
  if len(set(seeds)) != len(seeds):
    raise ValueError("Fixed imine creates duplicate starting conditions")
  with TemporaryDirectory() as tmp:
    normalized = Path(tmp)
    options_path = normalized / "options.csv"
    measurements = normalized / "measurements.csv"
    answers = normalized / "answers.csv"
    with options_path.open("w", encoding="utf-8", newline="") as stream:
      writer = csv.writer(stream)
      writer.writerow(fields)
      writer.writerows(zip_longest(*columns, fillvalue=""))
    for path, keys in [(measurements, seeds), (answers, sorted(candidates))]:
      with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((*fields, target))
        writer.writerows((*key, full[key]) for key in keys)
    lab = CurryBOLab(
      options_path,
      measurements,
      answers,
      reserve=reserve,
      target=target,
      additional_observations={k: v for k, v in full.items() if k not in candidates},
    )
    _write_materials(lab, measurements, destination)
    copyfile(STUDY / "brief.md", destination / "initial" / "brief.md")
    copyfile(STUDY / "after-round-3.md", destination / "after-round-3" / "brief.md")
    return lab


def prepare_deoxyfluorination(workspace: Path, destination: Path) -> CurryBOLab:
  dataset = "reduced_deoxyfluorination"
  source = workspace / "mock_datasets" / dataset
  measurements = source / f"{dataset}_measurements.csv"
  answers = workspace / "currybo-webapp" / "public" / "datasets"
  lab = CurryBOLab(
    source / f"{dataset}_options.csv",
    measurements,
    answers / f"{dataset}_full.csv",
    reserve={
      "Sulfonyl Fluoride": ["PyFluor", "4-Trifluoromethylbenzenesulfonyl fluoride"]
    },
  )
  _write_materials(lab, measurements, destination)
  return lab


def _write_materials(lab: CurryBOLab, measurements: Path, destination: Path) -> None:
  # CurryBO's spreadsheet paste field splits on literal tabs and LF.
  for release, folder in [(False, "initial"), (True, "after-round-3")]:
    path = destination / folder
    path.mkdir(parents=True, exist_ok=True)
    columns = lab.materials(release=release)
    with (path / "options.tsv").open("w", encoding="utf-8", newline="") as stream:
      writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
      writer.writerow(columns)
      writer.writerows(zip_longest(*columns.values(), fillvalue=""))
  with (
    measurements.open(encoding="utf-8-sig", newline="") as data,
    (destination / "initial" / "measurements.tsv").open(
      "w", encoding="utf-8", newline=""
    ) as stream,
  ):
    csv.writer(stream, delimiter="\t", lineterminator="\n").writerows(csv.reader(data))


if __name__ == "__main__":
  output = ROOT / "output" / "currybo-denmark"
  lab = prepare_denmark(ROOT.parent, output)
  print(f"Denmark development materials in {output}")
  print(
    f"{lab.seed_count} initial measurements, {lab.size(expanded=False)} initial "
    f"conditions, {lab.size(expanded=True)} after expansion."
  )
