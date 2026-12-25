"""Small synthetic fixtures. No CurryBO, model, database or browser involved."""

import unittest
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from app.domain.services.currybo_lab import CurryBOLab
from prepare_currybo import INITIAL_IMINE, prepare_denmark


class LabTests(unittest.TestCase):
  def setUp(self):
    temp = TemporaryDirectory()
    self.addCleanup(temp.cleanup)
    root = Path(temp.name)
    self.options = root / "options.csv"
    self.measurements = root / "measurements.csv"
    self.full = root / "full.csv"
    self.options.write_text("A,B\na;C,x;O\nb;CC,y;N\nc;CCC,\n")
    self.measurements.write_text("A,B,Yield\na,x,0.70\n")
    self.full.write_text(
      "B,A,Yield\nO,C,0.7\nN,C,0.0\nO,CC,0.8\nN,CC,1\nO,CCC,0.2\nN,CCC,0.6\n"
    )

  def lab(self):
    return CurryBOLab(self.options, self.measurements, self.full, reserve={"A": ["b"]})

  def test_batch_in_request_order_and_expansion(self):
    lab = self.lab()
    self.assertEqual(lab.size(expanded=False), 4)
    self.assertEqual(lab.size(expanded=True), 6)
    self.assertEqual(lab.seed_count, 1)
    self.assertEqual(
      lab.materials(release=False), {"A": ["a;C", "c;CCC"], "B": ["x;O", "y;N"]}
    )
    self.assertEqual(lab.materials(release=True), {"A": ["b;CC"]})
    batch = [{"A": "a", "B": "y"}, {"A": "c", "B": "x"}, {"A": "c", "B": "y"}]
    expected = [{"A": "CCC", "B": "N"}, {"B": "N", "A": "a;C"}, {"A": "c", "B": "x;O"}]
    self.assertEqual(
      lab.lookup_batch(batch, recommended=expected, completed_rounds=2),
      [Decimal("0"), Decimal("0.2"), Decimal("0.6")],
    )
    batch[0] = {"A": "CC", "B": "O"}
    expected[1] = {"A": "b", "B": "x"}
    with self.assertRaisesRegex(ValueError, "Unavailable"):
      lab.lookup_batch(batch, recommended=expected, completed_rounds=2)
    for count in (3, 4):
      self.assertEqual(
        lab.lookup_batch(batch, recommended=expected, completed_rounds=count),
        [Decimal("0.8"), Decimal("0.2"), Decimal("0.6")],
      )
    with self.assertRaisesRegex(ValueError, "active round"):
      lab.lookup_batch(batch, recommended=expected, completed_rounds=5)

  def test_partial_oversized_duplicate_and_mismatched_batches(self):
    lab = self.lab()
    valid = [{"A": "a", "B": "y"}, {"A": "c", "B": "x"}, {"A": "c", "B": "y"}]
    for bad in (
      valid[:1],
      valid[:2],
      valid + [{"A": "a", "B": "x"}],
      [*valid[:2], {"A": "C", "B": "N"}],
      [*valid[:2], {"A": "a", "B": "x"}],
    ):
      for request, saved in ((bad, valid), (valid, bad)):
        with self.subTest(request=request, saved=saved), self.assertRaises(ValueError):
          lab.lookup_batch(request, recommended=saved, completed_rounds=0)
    duplicate = [*valid[:2], {"A": "C", "B": "N"}]
    with self.assertRaisesRegex(ValueError, "distinct"):
      lab.lookup_batch(duplicate, recommended=duplicate, completed_rounds=0)

  def test_incomplete_duplicate_or_invalid_table(self):
    source = self.full.read_text()
    for bad in (
      source.replace("N,CC,1\n", ""),
      source + "N,b,1\n",
      source.replace("N,CC,1", "N,CC,NaN"),
      source.replace("N,CC,1", "N,CC,99"),
      source.replace("N,CC,1", "N,XX,1"),
    ):
      self.full.write_text(bad)
      with self.subTest(table=bad), self.assertRaises(ValueError):
        self.lab()

  def test_initial_data_cannot_leak_expansion_or_contradict_table(self):
    for bad in ("b,x,0.8", "a,x,0.8", "a,,0.7"):
      self.measurements.write_text(f"A,B,Yield\n{bad}\n")
      with self.subTest(measurement=bad), self.assertRaises(ValueError):
        self.lab()

  def test_denmark_preserves_signed_values_and_excludes_extra_conditions(self):
    root = self.full.parent
    data = root / "currybo-webapp/public/datasets"
    data.mkdir(parents=True)
    header = "Catalyst,Imine,Thiol"
    full_header = header + ",Delta_Delta_G\n"
    options = data / "denmark_options.csv"
    x = INITIAL_IMINE
    options.write_text(header + f"\nA,{x},S\nA,{x},T\nA,Y,S\nA,Y,T\n")
    (data / "denmark_measurements.csv").write_text(full_header + "A,Y,S,0.2\n")
    (data / "denmark_full.csv").write_text(
      full_header + f"A,{x},S,-0.4\nA,{x},T,1.3\nA,Y,S,2\nA,Y,T,1\nA,Y,U,10\n"
    )
    out = root / "materials"
    lab = prepare_denmark(root, out)
    self.assertEqual(lab.size(expanded=False), 2)
    self.assertEqual(lab.size(expanded=True), 4)
    self.assertEqual(lab.materials(release=True), {"Imine": ["Y"]})
    self.assertEqual(lab.materials(release=False)["Imine"], [x])
    self.assertEqual(lab.materials(release=False)["Thiol"], ["S", "T"])
    self.assertNotIn("additional N-acylimines", (out / "initial/brief.md").read_text())
    self.assertIn(
      "expand the chemical space", (out / "after-round-3/brief.md").read_text()
    )
    self.assertEqual(
      (out / "initial/measurements.tsv").read_text(),
      full_header.replace(",", "\t") + f"A\t{x}\tS\t-0.4\n",
    )
    batch = [
      dict(Catalyst="A", Imine=i, Thiol=t) for i, t in [(x, "S"), (x, "T"), ("Y", "S")]
    ]
    with self.assertRaisesRegex(ValueError, "Unavailable reagent in Imine"):
      lab.lookup_batch(batch, recommended=batch, completed_rounds=2)
    self.assertEqual(
      lab.lookup_batch(batch, recommended=batch, completed_rounds=3),
      [Decimal("-0.4"), Decimal("1.3"), Decimal("2")],
    )
    options.write_text(header + "\nA,X,S\nA,X,T\nB,X,S\n")
    with self.assertRaisesRegex(ValueError, "complete study space"):
      prepare_denmark(root, out)
