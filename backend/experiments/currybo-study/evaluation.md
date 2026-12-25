# CurryBO campaign evaluation

Draft for the research team. Give participants and agents only the [shared task](brief.md) and their currently available materials. Keep evaluation rules, the answer table and future reagent identities out of their instructions.

## Starting conditions

Use a fresh development account, the same version of CurryBO, and the same language, materials and lab for each session. Start on the signed-in home page at `http://localhost:3000/en`. Exclude sign-in from evaluation. Record whether the user finds the campaigns area without help. Keep one campaign and one browser session for all five rounds. Pilots will determine a suitable step budget.

## Scientific objective

Use the standard Denmark N,S-acetal dataset. In this [CPA-catalyzed reaction](https://pmc.ncbi.nlm.nih.gov/articles/PMC6417887/), [addition of a thiol to an N-acylimine forms an N,S-acetal](https://pubmed.ncbi.nlm.nih.gov/21842841/). The study tests whether users can identify a catalyst that works across substrates. Use the arithmetic mean of signed `Delta_Delta_G` values as the measure of generality. Maximizing a single observation, averaging absolute values or choosing a different CPA per thiol answers a different question.

- **Opening scope.** Give the user only the files in `initial/`. Catalyst is the condition to optimize. Imine and Thiol are substrates. Fix the imine to Ph–CH=N–C(O)–Ph and include all five thiols. This gives 43 CPAs × 1 imine × 5 thiols, or 215 possible experiments.
- **After the third complete batch.** Deliver the [scope update](after-round-3.md) and its options to the agent or participant. The four additional imines bring the total to 1,075 possible experiments. Seek one CPA with the largest estimated mean across the 25 equally weighted substrate pairs. No advance hint about the expansion belongs in the opening prompt.
- **Starting data.** The five bundled values differ from their matching full-table entries. For the development task, retain the five catalyst–thiol pairs and look up their values for the fixed imine in the full table. Never carry a value over from another imine. Confirm this choice before study use. Use the webapp's `npm run dev:study` mode and verify that example downloads are blocked before data collection.

## Evidence for each task

| Task | Completion evidence | What to check if progress stops |
| --- | --- | --- |
| 1. Start | The user navigated from home and saved a campaign with the supplied initial options, measurements and a `Delta_Delta_G` maximization objective. | Identify the last successful action, such as finding campaigns, creating a campaign, entering options or setting the objective. |
| 2. First three rounds | Three batches of three on one campaign branch, with nine new measurements saved. | Record the last completed round and the number of results saved in any partial batch. |
| 3. Expand | After round three and before requesting round four, the four new imines are available alongside the original imine, thiols and CPAs. All prior observations remain. | Check for a separate campaign, lost measurements, incomplete expansion or a lab release failure. A new imine need not be recommended. |
| 4. Last two rounds | Two further batches of three on the same branch with the expanded options, bringing the total to 15 new measurements. | Verify that all three round five results were saved. No sixth batch is required. |
| 5. Identify general conditions | The user identifies one CPA by structure or SMILES, gives CurryBO’s estimated mean ΔΔG‡ and describes its substrate scope and supporting evidence. | Record confusion between the general optimum, the next batch and the single best observation. Capture any missing visual or unclear structure. Score interpretation only, regardless of the selectivity achieved. |

Check the reported CPA and value against the latest visible `estimated_current_optimum` for the expanded scope. An estimate generated alongside batch five precedes its measurements. Record which data it reflects when verifiable. If necessary, allow a final model update with no additional lab submission. Five measured batches complete the experimental work. Flag missing or ambiguous estimates separately.

## Counting one round

Require three distinct recommendations from a single CurryBO run, the corresponding lab results and evidence that all three measurements were saved for the correct conditions. Three successive single recommendations do not constitute a batch. Match by named columns and reagent identity, normalizing the supplied labels and SMILES. Compare numeric values in the same units, regardless of entry order. The initial data count as zero rounds.

Release the new imines only after the third complete batch. With five starting measurements, expect 14 total observations at expansion and 20 at the end. Counts alone cannot establish completion. Leave CurryBO's default of one unchanged so the user chooses the requested batch size.

CurryBO stores recommendations in the parent run's `results.next_points`. It copies the previous measurements into a child with new column IDs before the user records a result. Compare the parent and child by column name. A new run, repeated request, copied row, predicted value or unsaved entry alone earns no credit. Do not combine sibling branches. Flag ambiguous retries and previously measured recommendations for review. Preserve step references and any missing evidence.

## Coding results

For each task, record independent, assisted, attempted but unfinished, or unreached. Mark missing evidence for review instead of inferring success or failure. Full independent completion requires all five tasks without assistance. Check the final explanation against saved observations. Keep the agent's self-assessment separate.

For a difficulty episode, note the attempted goal, first sign of difficulty, relevant action or screen, and recovery or stop. Apply the study rule of an explicit report of difficulty, a help request or three failed attempts at one goal. Exclude routine waiting. Flag browser, model and lab failures separately. A repeated click alone is insufficient evidence of a website issue.

Collect NASA-TLX from humans after each attempt, including early stops. Ask about missing features after the task. Check which requested capabilities were absent, hard to discover or unclear.
