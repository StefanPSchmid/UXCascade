"""Offline check of CurryBO study thumbnails. Uses only the options file."""

import argparse
import csv
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from xml.etree import ElementTree


def valid_svg(data: bytes) -> bool:
  try:
    root = ElementTree.fromstring(data)
  except ElementTree.ParseError:
    return False
  return root.tag.endswith("svg") and any(
    node.tag.endswith("path") for node in root.iter()
  )


def check(app: Path, repair: bool = False) -> int:
  cache = app / "data/molecules"
  fallback = (app / "python/invalid_smiles.svg").read_bytes()
  with (app / "public/datasets/denmark_options.csv").open(
    encoding="utf-8-sig", newline=""
  ) as f:
    entries = list(csv.DictReader(f))
  values = list(dict.fromkeys(v for row in entries for v in row.values() if v))
  failed = 0
  with TemporaryDirectory() as temp:
    for i, value in enumerate(values):
      base = value.replace("/", "!")
      targets = [cache / (base + suffix) for suffix in (".svg", "_dark.svg")]
      missing = []
      for j, target in enumerate(targets):
        if target.is_symlink() or len(target.name.encode()) > 255:
          raise ValueError("Unexpected image cache path")
        data = target.read_bytes() if target.exists() else b""
        if not data or data == fallback:
          missing.append(j)
        elif not valid_svg(data):
          raise ValueError(
            f"Unexpected cache content for structure {i + 1}. Inspect manually."
          )
      if not missing:
        continue
      print(f"Structure {i + 1} needs {len(missing)} preview(s)")
      if not repair:
        failed += len(missing)
        continue
      images = [Path(temp) / (str(i) + suffix) for suffix in (".svg", "_dark.svg")]
      subprocess.run(
        [app / ".venv/bin/python", app / "python/smilesToImage.py", value, images[0]],
        check=True,
        capture_output=True,
        timeout=45,
      )
      if not all(valid_svg(f.read_bytes()) for f in images):
        raise ValueError(f"Could not render structure {i + 1}")
      cache.mkdir(parents=True, exist_ok=True)
      for j in missing:
        with NamedTemporaryFile(dir=cache, delete=False) as tmp:
          tmp.write(images[j].read_bytes())
        Path(tmp.name).replace(targets[j])
  print(f"{len(values)} structures checked. {failed} previews missing or invalid.")
  return int(bool(failed))


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--repair",
    action="store_true",
    help="Rebuild only missing or fallback study images",
  )
  args = parser.parse_args()
  raise SystemExit(
    check(Path(__file__).resolve().parents[2] / "currybo-webapp", args.repair)
  )
