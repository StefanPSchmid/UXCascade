"""Post-task assessment. The browser never receives analyst instructions."""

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
from app.infrastructure.mistral import FLASH, FLASH_TEMPERATURE, DirectMistral
from app.infrastructure.study_materials import digest
from run_experiment import OUTPUT, ollama_digest, revision, write_json


async def review(
  directory: Path,
  *,
  detect_issues: bool = False,
  archive: bool = False,
  retry_tags: bool = False,
  retry_issues: bool = False,
) -> None:
  manifest = json.loads((directory / "manifest.json").read_text())
  if directory.name != manifest["experiment_id"] or not manifest.get("runs"):
    raise ValueError("Choose a finished study experiment with run records")
  brief = review_prompt(directory, manifest)
  client = None
  if manifest.get("study_reviewer") == FLASH:
    if (
      manifest.get("workflow_version") not in (3, 4)
      or manifest["config"]["provider"] != "compatible"
      or manifest["config"]["model"] != FLASH
    ):
      raise ValueError("Unexpected Flash review configuration")
    client = DirectMistral.reviewer(directory)
    model, model_digest = FLASH, None
    print(
      "Paid Mistral 5 Flash review of recorded text. Debrief, tags and issues use the same model.",
      flush=True,
    )
  else:
    model = require_local_reviewer()
    model_digest = await ollama_digest(model)
    if not model_digest:
      raise ValueError("Install the configured local review model first")
    print(f"Local review with {model}.", flush=True)
  reviewer = DebriefAgent(study_client=client)
  for summary in manifest["runs"]:
    run_id = str(UUID(summary["id"]))
    run = load_record(directory, run_id)
    progress_path = directory / f"{run_id}.progress.json"
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    output = directory / f"{run_id}.debrief.json"
    metadata = {
      "reviewer": model,
      "digest": model_digest,
      "temperature": FLASH_TEMPERATURE if client else 0,
      "num_ctx": None if client else settings.OLLAMA_NUM_CTX,
      "prompt_sha256": digest(brief),
      "progress_sha256": digest(json.dumps(progress, sort_keys=True)),
      "trace_sha256": digest((directory / f"{run_id}.json").read_text()),
    }
    if client:
      metadata["provider"] = "mistral"
    if output.exists():
      if json.loads(output.read_text())["metadata"] != metadata:
        raise ValueError("Stored review inputs differ. Preserve the existing review.")
      print("Reusing", output)
      report = json.loads(output.read_text())
    else:
      report = await reviewer.review(
        run,
        brief,
        progress.get("release_step"),
        manifest.get("after_round_3", {}).get("brief", ""),
        progress.get("browser_context"),
        progress,
      )
      write_json(output, report | {"metadata": metadata, "source": revision()})
      print("Saved", output, flush=True)

    if detect_issues:
      from app.agents.issue_detector_agent import STUDY_DETECTION_PROMPT
      from app.agents.study_detection import detect, retry_missing_tags
      from app.agents.tagging_agent import STUDY_TAGGING_PROMPT
      from app.infrastructure.study_report import render_run

      descriptions = manifest.get("profiles", {})
      profile = next(
        (
          key
          for key, v in descriptions.items()
          if v
          == run.persona.traits.get(
            "researcher_profile", run.persona.traits.get("chemist_profile")
          )
        ),
        "unknown",
      )
      instructions = {
        "detection": STUDY_DETECTION_PROMPT,
        "tagging": STUDY_TAGGING_PROMPT,
      }
      detector_hash = digest(json.dumps(instructions, sort_keys=True))
      findings = directory / f"{run_id}.findings.json"
      if findings.exists():
        result = json.loads(findings.read_text())
        if retry_tags and any(g["stage"] == "tags" for g in result["review_gaps"]):
          original = json.loads(
            (directory / "review_inputs" / "analyst-prompts.json").read_text()
          )
          if (
            result["metadata"] != metadata
            or original["detection"] != instructions["detection"]
          ):
            raise ValueError("Reviewer, observations or issue prompt changed")
          previous = directory / f"{run_id}.findings.initial.json"
          if not previous.exists():
            write_json(previous, result)
          await retry_missing_tags(run, result, study_client=client)
          result["detector_sha256"] = detector_hash
          write_json(directory / "review_inputs" / "retag-prompts.json", instructions)
          write_json(findings, result)
        if result["metadata"] != metadata or result["detector_sha256"] != detector_hash:
          raise ValueError("Stored analysis differs. Preserve the existing review.")
        if retry_issues and any(g["stage"] == "issues" for g in result["review_gaps"]):
          if (directory / "recommendations.json").exists():
            raise ValueError(
              "Archive the current shortlist and adjudication files before retrying issue review"
            )
          previous = directory / f"{run_id}.findings.before-retry.json"
          if not previous.exists():
            write_json(previous, result)
          result = await detect(
            run, progress, report, study_client=client, retry_from=result
          )
          write_json(findings, result)
      else:
        result = await detect(run, progress, report, study_client=client)
        result.update(
          profile=profile,
          source=revision(),
          metadata=metadata,
          detector_sha256=detector_hash,
        )
        write_json(directory / "review_inputs" / "analyst-prompts.json", instructions)
        write_json(findings, result)
      print("Review", render_run(directory, run, profile, result, archive), flush=True)
      if result["review_gaps"]:
        print("Review gaps", result["review_gaps"], flush=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("experiment", type=UUID)
  parser.add_argument(
    "--detect", action="store_true", help="Run intent tagging and issue detection"
  )
  parser.add_argument(
    "--archive",
    action="store_true",
    help="Include local MinIO screenshots in the review",
  )
  parser.add_argument(
    "--retry-tags", action="store_true", help="Retry failed intent tagging windows only"
  )
  parser.add_argument(
    "--retry-issues",
    action="store_true",
    help="Retry issue windows that returned no usable response",
  )
  args = parser.parse_args()
  asyncio.run(
    review(
      OUTPUT / str(args.experiment),
      detect_issues=args.detect or args.archive or args.retry_tags or args.retry_issues,
      retry_issues=args.retry_issues,
      retry_tags=args.retry_tags,
      archive=args.archive,
    )
  )


if __name__ == "__main__":
  main()
