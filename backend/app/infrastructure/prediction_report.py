"""Two short, distinct lists with local, auditable screenshot citations."""

from __future__ import annotations

import os
from html import escape
from pathlib import Path

from app.agents.human_predictions import KINDS, fingerprint
from app.infrastructure.study_report import cell

HEADINGS = {
  "difficulties": ("Where chemists may struggle", "Likely difficulty"),
  "requests": ("What chemists may ask for", "Requested change"),
}

STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f6f6f2;color:#1e3037;font:16px/1.45 system-ui,sans-serif}
main{max-width:1120px;margin:auto;padding:42px 4% 60px}header{color:#076453;font-weight:700;letter-spacing:.12em;font-size:13px}
h1,h2{font-family:Georgia,serif;font-weight:500;letter-spacing:-.025em;line-height:1.15}
h1{font-size:clamp(2rem,5vw,3rem);margin:.3em 0}h2{font-size:1.7rem;margin:1.35em 0 .5em}
section{--color:#8b3d21}section+section{--color:#075e51}
table{width:100%;border-spacing:0;background:white;border-radius:10px;overflow:hidden}
td,th{padding:.78rem .9rem;text-align:left;vertical-align:top}th{background:var(--color);color:white;font-size:.85rem}
td{border-bottom:1px solid #e5e5de}td:first-child{font-weight:700;color:var(--color);width:5%}
td:nth-child(2){width:23%;font-weight:600}tr:last-child td{border:0}summary{cursor:pointer;color:#076453;font-size:.86rem;font-weight:550}
small{display:block;color:#56686d;font-weight:400;font-size:.84rem;margin:.12rem 0}details{margin-top:.25rem}
details p{font-size:.93rem;margin:.65rem 0}img{display:block;width:100%;margin:.35rem 0 .7rem;border:1px solid #e5e5de}
a{color:#066455;text-underline-offset:3px}footer{margin-top:1.7rem;border-top:1px solid #bdc8c5;padding-top:.65rem}p{max-width:88ch}
@media(max-width:650px){main{padding:24px 3%}table{font-size:14px}td,th{padding:.6rem .35rem}td:nth-child(2){width:29%;overflow-wrap:anywhere}small{font-size:12px}}
@media print{body{background:white;font-size:10pt}main{padding:0}tr{break-inside:avoid}summary{display:none}th{color:black}h2{break-after:avoid}}
"""


def render_predictions(folder: Path, result: dict, experiments: Path):
  audience = result.get("audience", "chemist")
  name = result.get("site", "CurryBO")
  records = {r["run"]: r for r in result["recordings"]}
  names = {run: f"R{i}" for i, run in enumerate(records, 1)}
  included = [r for r in records.values() if not r["excluded"]]
  screens = sum(len(part["tags"]) for r in included for part in r["sections"])
  profiles = ", ".join(dict.fromkeys(r["profile"] for r in records.values()))
  coverage = f"{len(included)} of {len(records)} recordings included · {screens} screens reviewed in those recordings"
  caveat = "Model predictions for human testing. Each list is ranked independently. Repeated runs do not measure human agreement."
  audit = f"predictions-{fingerprint(result)}.json"
  page = [
    '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
    f"<title>{escape(name)} · Predicted feedback</title><style>{STYLE}</style><main>",
    f"<header>{escape(name.upper())} &nbsp; / &nbsp; UX STUDY</header><h1>Predicted {escape(audience)} feedback</h1><strong>{escape(profiles)}</strong>",
    f"<small>{coverage}</small><p>{caveat}</p>",
  ]
  md = [
    f"# {cell(name)} · Predicted {cell(audience)} feedback",
    "",
    cell(profiles),
    "",
    coverage,
    "",
    caveat,
    "",
  ]

  def link(path):
    return Path(os.path.relpath(path, folder)).as_posix()

  def evidence(item):
    run = item["run"]
    base = experiments / records[run]["experiment"] / "evidence" / run
    images = []
    for n in item["steps"]:
      path = next(
        p for ext in ("png", "jpg") if (p := base / f"step-{n:03}.{ext}").exists()
      )
      images.append((f"{names[run]} · {n}", link(path)))
    return images

  for kind in KINDS:
    title, heading = HEADINGS[kind]
    title = title.replace("chemist", escape(audience))
    page.append(f"<section><h2>{title}</h2>")
    md.extend(["## " + title, ""])
    if not result[kind]:
      message = "No predictions with eligible evidence."
      page.append(f"<p>{message}</p></section>")
      md.extend([message, ""])
      continue
    md.extend(
      [f"| Rank | Where | {heading} | Axis | Screens |", "|---:|---|---|---|---|"]
    )
    page.append(
      f"<table><thead><tr><th>Rank</th><th>Where</th><th>{heading}</th></tr></thead><tbody>"
    )
    for i, theme in enumerate(result[kind], 1):
      item = theme["example"]
      links = " · ".join(f"[{label}]({url})" for label, url in evidence(item))
      md.append(
        f"| {i} | {cell(item['location'])} | {cell(item['prediction'])} | {cell(item['axis'])} | {links} |"
      )
      page.append(f"""<tr><td>{i}</td><td>{escape(item["location"])}<small>{escape(item["axis"])}</small></td>
      <td>{escape(item["prediction"])}<details><summary>Evidence</summary>
      <p>{escape(item["evidence"])}</p><p><b>{escape(item["profile"])}</b> · {escape(item["reason"])}</p>""")
      for label, url in evidence(item):
        page.append(
          f'<a href="{url}">{label} · Open screenshot<img loading="lazy" alt="Screen {label}" src="{url}"></a>'
        )
      page.append("</details></td></tr>")
    page.append("</tbody></table></section>")
    md.append("")
  page.append("<footer><details><summary>Recordings and review coverage</summary>")
  md.append(f"[Full review data]({audit})")
  for run, r in records.items():
    source = experiments / r["experiment"]
    replay = source / "predictions" / run / f"{run}.review.html"
    path = link(replay if replay.is_file() else source / f"{run}.json")
    status = ", ".join(r["excluded"]) or "Included"
    tags = sum(len(part["tags"]) for part in r["sections"])
    page.append(
      f'<p><a href="{path}">{names[run]}</a> · {escape(r["profile"])} · {escape(status)} · {tags} selected · {r["archived"]}/{r["steps"]} archived</p>'
    )
    if r["excluded"]:
      md.extend(["", f"{names[run]} excluded · {cell(status)}"])
  page.append(
    f'<a href="{audit}">Full review data</a> · <a href="feedback.md">Markdown tables</a></details></footer></main></html>'
  )
  (folder / "feedback.md").write_text("\n".join(md) + "\n", encoding="utf-8")
  (folder / "feedback.html").write_text("\n".join(page), encoding="utf-8")
