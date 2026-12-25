"""Local post-task assessment. The browser never receives analyst instructions."""

import argparse
import asyncio
import json
from pathlib import Path
from uuid import UUID

from app.agents.study_review import (
  DebriefAgent,
  load_record,
  require_local_reviewer,
  review_prompt,
)
from app.core.config import settings
from app.infrastructure.study_materials import digest
from run_experiment import OUTPUT, ollama_digest, revision, write_json


async def review(directory: Path) -> None:
  model = require_local_reviewer()
  manifest = json.loads((directory / "manifest.json").read_text())
  if directory.name != manifest["experiment_id"] or not manifest.get("runs"):
    raise ValueError("Choose a finished study experiment with run records")
  brief = review_prompt(directory, manifest)
  reviewer = DebriefAgent()
  model_digest = await ollama_digest(model)
  if not model_digest:
    raise ValueError("Install the configured local review model first")
  for summary in manifest["runs"]:
    run_id = str(UUID(summary["id"]))
    run = load_record(directory, run_id)
    progress_path = directory / f"{run_id}.progress.json"
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    output = directory / f"{run_id}.debrief.json"
    metadata = {
      "reviewer": model,
      "digest": model_digest,
      "temperature": 0,
      "num_ctx": settings.OLLAMA_NUM_CTX,
      "prompt_sha256": digest(brief),
      "progress_sha256": digest(json.dumps(progress, sort_keys=True)),
      "trace_sha256": digest((directory / f"{run_id}.json").read_text()),
    }
    if output.exists():
      if json.loads(output.read_text())["metadata"] != metadata:
        raise ValueError("Stored review inputs differ. Preserve the existing review.")
      print("Reusing", output)
      continue
    report = await reviewer.review(
      run,
      brief,
      progress.get("release_step"),
      manifest.get("after_round_3", {}).get("brief", ""),
      progress.get("browser_context"),
    )
    write_json(output, report | {"metadata": metadata, "source": revision()})
    print("Saved", output, flush=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("experiment", type=UUID)
  args = parser.parse_args()
  asyncio.run(review(OUTPUT / str(args.experiment)))


if __name__ == "__main__":
  main()
