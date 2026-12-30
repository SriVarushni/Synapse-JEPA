# Exploratory three-fold Phase 2 pilot

Started 2026-12-19. Outputs in this folder are exploratory and do not replace the locked
2-repeat, 5-fold protocol or the pending full-CV choices in `research/protocol_v2.md`.

## Frozen pilot scope

- Use repeat 1, manifest folds 0, 1 and 2, selected before inspecting pilot outcomes. Do not rank
  or select folds by their results.
- R2 evaluates F0–F4 using the configured LR and attentive probes, five seeds and both learning
  rates. The pilot F* is selected from clean inner-fold AUROC only and is provisional.
- R4–R7 use that provisional pilot F*. For this early screen, run LR only: LR is the declared G1
  decision probe, and omitting the attentive family keeps this pilot manageable. The full CV must
  include both probe families as specified in the Phase 2 instructions.
- Keep all pilot CSVs, histories, plots, progress files and decisions under `pilot3/`; never merge
  them into `reports/v2/all_cv_metrics.csv` or treat the pilot G1 as final.
- No official-test inputs are used.

## Interpretation limit

Three folds from one repeat are a partial-CV screen, not a final estimate or confirmation. Use the
pilot to identify runtime issues, an interface candidate and whether the R6 ceiling merits the
full campaign. Re-run the frozen 2×5 CV before claiming the final F*, degradation map or G1 result.
