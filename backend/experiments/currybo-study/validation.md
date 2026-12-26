# Exploratory comparison with chemists

## Before recruitment

Keep engineering pilots separate from study runs. Confirm the five seed values and
the campaign setup with a chemistry reviewer. Check that the selected CurryBO
version can run the exact task, including one fixed imine and later expansion.
Test the measurement service and release timing with a facilitator. Align the
materials, task, entry permissions and access to experimental results for humans
and agents. A human-facing measurement interface still needs a pilot. Keep the
answer file, future scope, model reports and rubric outside participant access.

Choose and record a fixed browser version, viewport, build, interaction language,
time limit, assistance policy and corresponding agent step budget before the study.
Use pilots to choose a budget that permits five full rounds. Do not equate step
counts with time spent by humans. Use isolated accounts and no hints about the
route. Record start failures, timeouts and early stops including technical losses.
Prespecify which sessions to exclude and report every exclusion by reason.
Obtain appropriate study approval and consent before collecting participant data.

## Two questions

1. Which agent-predicted problems are also observed among chemists using the original site?
2. After implementing a reviewed shortlist, do researchers using the revised site
   show different completion, difficulty, workload and missing feature reports?

Use two independent cohorts of roughly ten chemists each. Match recruitment as
closely as feasible on lab experience, familiarity with Bayesian optimization
and scientific software. Record differences. A sequential before/after comparison
is vulnerable to cohort and time effects. Treat it as exploratory. If feasible,
randomly assign participants to two concurrently available versions after the
shortlist is locked. Avoid repeat exposure to the same task.

## Separate observation from interpretation

- An observer gives the [opening task](brief.md) and initial files. Release the
  [follow-up](after-round-3.md) only after three verified batches. Ask everyone
  for post-task feedback, including early stops. Keep participant instructions
  distinct from the role-play and browser tool prompts.
- Keep baseline notes sealed from the agent recommendation team until the
  human-reviewed shortlist is locked. Have two coders independently identify
  episodes in human records without seeing agent suggestions. Reconcile differences
  and retain original decisions. Then map episodes to the same stage, goal, control
  and failure mechanism as the agent observations. Two episodes about one screen
  can have different causes.
- For each agent theme code corroborated, unobserved despite comparable exposure,
  or insufficient exposure. Record human-only issues too. Absence of corroboration
  in this sample cannot establish a false positive. Keep technical failures,
  repeated runs of one model and retrospective suggestions separate.
- Keep a dated implementation log with frozen theme IDs, proposed and implemented
  changes, rationale, site revision and remaining differences between versions.
  Avoid attributing a combined effect to one change.

## Four human outcomes

| Outcome | Coding |
|---|---|
| Completion | Count independent full completions among all attempts. Record assisted and unfinished sessions separately. Require all five tasks in the [rubric](evaluation.md), including finding the results and offering an interpretation. A misunderstanding is coded separately. Never grade the chemical answer or rank optimization performance. |
| Moments of difficulty | One episode per goal from an explicit difficulty report, help request or three demonstrably failed attempts until recovery or abandonment. Merge overlapping signs. Exclude ordinary waits. Report per-participant counts and how many participants experienced at least one episode. |
| NASA-TLX | Administer the same unweighted instrument after each attempt. Enter the human score on the 0–100 workload scale, with performance oriented consistently. Report missing responses separately. Never impute agent scores. |
| Missing features | First ask what would help. Then ask which capability was missing or difficult to find. Count each person once per theme. Verify whether each capability was absent, hard to discover or unclear. |

Report counts with denominators and participant-level medians. Keep stage-specific
exposure counts for participants who could encounter each feature. A shorter
failed attempt can have fewer opportunities for difficulty. Do not interpret that
alone as an improvement. Describe incomplete records alongside totals.
