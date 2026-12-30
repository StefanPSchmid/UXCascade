import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from study_previews import check


class PreviewTests(unittest.TestCase):
  def test_preflight_preserves_working_images_and_rebuilds_only_placeholders(self):
    with TemporaryDirectory() as tmp:
      app = Path(tmp)
      for path in ("public/datasets", "data/molecules", "python"):
        (app / path).mkdir(parents=True)
      (app / "public/datasets/denmark_options.csv").write_text("Catalyst\nA/B\nA/B\n")
      (app / "python/invalid_smiles.svg").write_text("invalid")
      light = app / "data/molecules/A!B.svg"
      dark = app / "data/molecules/A!B_dark.svg"
      light.write_text("<svg><path id='original'/></svg>")
      dark.write_text("invalid")

      def render(cmd, **kwargs):
        self.assertEqual(cmd[2], "A/B")
        img = cmd[3]
        img.write_text("<svg><path/></svg>")
        img.with_name(img.stem + "_dark.svg").write_text("<svg><path/></svg>")

      with patch("study_previews.subprocess.run", side_effect=render) as run:
        self.assertEqual(check(app), 1)
        run.assert_not_called()
        self.assertEqual(check(app, repair=True), 0)
        self.assertEqual(check(app), 0)
        run.assert_called_once()
        self.assertIn("original", light.read_text())
        dark.write_text("unrecognized")
        with self.assertRaises(ValueError):
          check(app, repair=True)
        self.assertEqual(dark.read_text(), "unrecognized")
