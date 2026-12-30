"""Export the current CurryBO actor and analyst text locally, with no model calls."""

from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

from app.domain.value_objects.persona import Persona
from app.infrastructure.browser_adapter import study_task
from app.infrastructure.study_materials import snapshot_files
from app.sites.currybo import CurryBO
from study import PLAN, ROOT, parse_args, plan


def collect():
  config = plan(parse_args(["run", "--all"]))
  source = PLAN.parent / "currybo-study"
  systems = {}
  for name, description in config._profiles.items():
    persona = Persona(traits={"researcher_profile": description})
    systems[name] = config.behavior_template.format(persona=persona.to_text())
  tasks = {}
  for flags in ([], ["--pilot-tools", "--task-card"]):
    selected = plan(parse_args(["run", *flags]))
    with TemporaryDirectory() as tmp:
      directory = Path(tmp)
      study = selected.prepare_study(directory)
      files = snapshot_files(directory / "inputs", selected.initial_files)
      initial = selected.task_template.format(
        site_url=selected.target_url, focus_bullets="- " + selected.goals[0]
      )
      tasks["Pilot with both options" if flags else "Default browser task"] = (
        study_task(initial, files, selected.entry_mode, study)
      )
      release = study.released_task()
  return [
    (
      "Personas",
      "One description enters each session. Only the first profile appeared in the six Flash recordings.",
      config._profiles,
      True,
    ),
    (
      "Browser instructions",
      "The same behavior template applies to each profile. The task and tool guidance are shared.",
      {
        "Behavior template": config.behavior_template,
        **tasks,
        "After three verified rounds": release,
      },
      True,
    ),
    (
      "Exact system messages",
      "Each combines the behavior template and one profile.",
      systems,
      False,
    ),
    (
      "Flash reviewers",
      "The two reviewers receive the same selected screens, action index, profile and task. Each receives the shared instructions plus its own role. Each ranking sees only its own candidate list.",
      {
        "Screen selection": CurryBO.prompt("tagging"),
        "Shared reviewer instructions": CurryBO.prompt("shared"),
        "Likely human difficulties": CurryBO.prompt("difficulties"),
        "Requested changes": CurryBO.prompt("requests"),
        "Independent ranking": CurryBO.prompt("ranking"),
      },
      False,
    ),
    (
      "Legacy debrief",
      "The original text review uses this prompt. The two Flash prediction tables use the visual reviewers above.",
      {"Text-only debrief": (source / "debrief.md").read_text()},
      False,
    ),
  ]


STYLE = """
body{margin:0;background:#f6f6f1;color:#183438;font:16px/1.52 system-ui,sans-serif;border-top:6px solid #076758}
main{max-width:920px;margin:4vh auto;padding:0 4vw 4em}h1,h2{font:normal 2.5em/1.1 Georgia,serif;letter-spacing:-.03em}
h2{font-size:1.8em;margin:1.5em 0 .3em}p{margin:.5em 0 1em;color:#44565d}
details{background:white;padding:14px 18px;border:1px solid #d3dfd8;border-radius:8px;margin:.4em 0}
summary{cursor:pointer;font-weight:600;color:#006557}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit;margin:.8em 0 .1em}
nav{display:flex;gap:1em;flex-wrap:wrap}a{color:#006557}header{font-size:.86em;color:#006557;font-weight:650;letter-spacing:.09em}
button{color:#fff;background:#075c50;border:none;padding:.6em 1em;border-radius:6px;cursor:pointer}
"""


def export(folder: Path):
  sections = collect()
  title = "CurryBO personas and prompts"
  intro = "Four profiles · Five rounds of three · 200 browser steps. The task card and pilot tools are optional. The default task omits both. The scope update stays hidden until release."
  page = [
    f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title><style>{STYLE}</style><main><header>UXCASCADE &nbsp; / &nbsp; PROMPT REVIEW</header><h1>{title}</h1><p>{intro}</p>'
  ]
  page.append(
    "<nav>"
    + "".join(
      f'<a href="#section-{i}">{escape(name)}</a>'
      for i, (name, *_) in enumerate(sections)
    )
    + "</nav>"
  )
  md = [f"# {title}", "", intro, ""]
  for i, (title, info, entries, expand) in enumerate(sections):
    page.append(f'<h2 id="section-{i}">{escape(title)}</h2><p>{escape(info)}</p>')
    md.extend(["## " + title, "", info, ""])
    for key, body in entries.items():
      opened = " open" if expand and key != "Pilot with both options" else ""
      page.append(
        f"<details{opened}><summary>{escape(key)}</summary><pre>{escape(body)}</pre></details>"
      )
      md.extend(["### " + key, "", "~~~text", body, "~~~", ""])
  page.append("</main></html>")
  folder.mkdir(exist_ok=True, parents=True)
  for extension, lines in [("html", page), ("md", md)]:
    path = folder / f"personas-and-prompts.{extension}"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(path)


if __name__ == "__main__":
  export(ROOT.parent / "output")
