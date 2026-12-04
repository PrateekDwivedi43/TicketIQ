# Phase 3 decisions and limitations

Numbers are in [model_report.md](model_report.md).

## Selection

- Logistic regression with balanced class weights was selected for all four tasks.
- Tuning changed cross-validation macro F1 by at most 0.002 over the Phase 2 baselines.
  More parameter search is unlikely to help; the limit is the data and bag-of-words features.
- No probability calibration was applied. Sigmoid and isotonic calibration lowered
  validation macro F1 by more than the allowed 0.02 on at least `queue`, `priority` and
  `incident_priority`.

## What can be trusted

| Task | Verdict |
|---|---|
| `type` | Useful for Change and Request. Incident vs Problem is often wrong |
| `queue` | Weak. Billing and Service Outages are usable; several queues are close to guessing |
| `priority` | Weak. Treat as a hint only |
| `incident_priority` | **Not usable.** Accuracy is far below always answering "Major"; macro F1 barely beats it. Shown only as experimental |

Confidence is shown only where validation ECE <= 0.05 (`queue`, `priority`). `type` missed
the target on validation (0.058), so its probabilities are hidden.

## Checks

- Maximum similarity between a validation and a training ticket is 0.449, as intended.
- `queue` and `priority` accuracy does not rise with that similarity. `type` rises from 0.74
  to 0.89, so its score probably includes some benefit from related wording.
- A few misclassified `queue` tickets showed no clear rule separating IT Support, Technical
  Support and Product Support. This is an impression from five examples, not a label audit.

## Missed target

Baselines (12 min) plus tuning (39 min) took about 51 minutes; the target was 30.
`incident_priority` and the 5-fold feature search dominate.

## Caveats

- The test split was used once per task, after all choices. Any further model change should
  be judged on validation, not on these test numbers.
- `queue` test macro F1 (0.333) is above cross-validation (0.297), partly because the final
  model trains on more rows than each fold did.
