import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from test_study_detection import issue
from test_study_review import event, recorded

from app.agents.study_detection import assess
from app.domain.services.study_evidence import milestones
from app.domain.services.study_recommendations import aggregate
from app.infrastructure.study_report import archive_image, cell
from recommend_study import FIELDS, excluded_observations, freeze, markdown


def report(rid, events):
  timeline = milestones(recorded(events), {})
  return {
    "run_id": rid,
    "profile": "P1",
    "timeline": timeline,
    "issues": [],
    "technical_events": [],
    "retrospective_feedback": [],
    "review_gaps": [],
  }


class RecommendationTests(unittest.TestCase):
  def test_unique_exposed_denominators(self):
    events = [event(1), event(2, path="/en/campaigns")]
    a = report("a", events)
    candidate = assess(
      issue(steps=[2], component="campaign_list"), events, a["timeline"]
    )
    a["issues"] = [candidate, candidate]
    b = report("b", events)
    b["issues"] = [candidate | {"source": "agent_or_tool"}]
    c = report("c", events[:1])
    doc = aggregate([a, b, c])
    (rec,) = doc["recommendations"]
    self.assertEqual(rec["exposed_runs"], ["a", "b"])
    self.assertEqual(rec["affected_runs"], ["a"])
    held = excluded_observations([a, b, c])
    self.assertIn("b.review.md", held)
    self.assertNotIn("a.review.md", held)
    self.assertIn("Test label", held)
    self.assertIn("1/2 exposed runs", markdown(doc))
    self.assertEqual(rec["priority"], "inspect")
    with self.assertRaises(ValueError):
      aggregate([a, a])

  def test_ranked_summary_matches_priority_and_evidence_order(self):
    events = [event(1)]
    records = [report(rid, events) for rid in ("a", "b", "c")]
    low = assess(issue(hypothesis="Rare | issue"), events, records[0]["timeline"])
    high = low | {
      "topic": "feedback",
      "severity": 3,
      "difficulty_candidate": True,
      "hypothesis": "Unclear feedback",
    }
    records[0]["issues"] = [low, high, high]
    records[1]["issues"] = [high]
    summary = markdown(aggregate(records))
    self.assertIn("| 1 | Unclear feedback | High | 2/3 | 2 | 3 |", summary)
    self.assertIn("| 2 | Rare &#124; issue | Inspect | 1/3 | 0 | 2 |", summary)
    self.assertLess(
      summary.index("### 1. discover / home / feedback"),
      summary.index("### 2. discover / home / navigation"),
    )

  def test_empty_and_no_remote_archive(self):
    doc = aggregate([report("a", [event(1)])])
    self.assertIn("No website proposal", markdown(doc))
    self.assertIsNone(archive_image("https://example.org/a", Path("/tmp/unused")))
    self.assertNotIn("![", cell("![fake](bad)"))

  def test_freeze_is_human_controlled_and_exclusive(self):
    events = [event(1)]
    a = report("a", events)
    a["issues"] = [assess(issue(), events, a["timeline"])]
    doc = aggregate([a])
    item = doc["recommendations"][0]
    with TemporaryDirectory() as tmp:
      folder = Path(tmp)
      (folder / "recommendations.json").write_text(json.dumps(doc))
      row = {k: item[k] for k in FIELDS[:4]}
      row.update(decision="include", review_note="checked")

      def save():
        with (folder / "adjudication.csv").open("w", newline="") as f:
          writer = csv.DictWriter(f, fieldnames=FIELDS)
          writer.writeheader()
          writer.writerow(row)

      save()
      with self.assertRaises(ValueError):
        freeze(folder, doc)
      row.update(
        scientific_check="approved",
        feasible="yes",
        verdict="supported",
        final_change="Change",
        expected_effect="Effect",
      )
      save()
      self.assertTrue(freeze(folder, doc).exists())
      with self.assertRaises(FileExistsError):
        freeze(folder, doc)
