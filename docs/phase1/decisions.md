# Phase 1 decisions and findings

Numbers are in [data_report.md](data_report.md), which the pipeline generates.

## Changes from the Phase 0 plan

| Change | Reason |
|---|---|
| Project lives in `E:\ML\Projects\TicketIQ` and runs in the Windows conda env `ml` (Python 3.10), not WSL with uv and 3.12 | Owner works in this folder and environment |
| Processed tables are CSV, not Parquet | A Windows Application Control policy blocks `pyarrow`'s Parquet DLL |
| pytest does not load the `langsmith` plugin | Unrelated global plugin with a blocked DLL |
| Near-duplicate threshold is 0.45 | See below |

The same policy also blocks coverage's compiled tracer (coverage still works, more slowly).
It may block other compiled packages later (check MLflow and FastAPI dependencies early).
The fallback is the WSL environment.

There is no lock file for the conda environment yet, so package versions are not pinned.
Pin them before Phase 2 results are recorded.

## Finding: the support data consists of paraphrase families

Most synthetic tickets have rewritten siblings with the same labels. At TF-IDF cosine
0.7-0.8, every pair had identical queue, priority and type. A random split, or the first
threshold tried (0.8, which left 1,069 pairs at 0.7+ across splits), would score models on
near-copies of training data.

- 0.45 was chosen: pairs just above it still mostly share a queue, and the largest group stays
  under 1% of rows. At 0.4 and below, groups start chaining into large clusters.
- 16,337 tickets form 8,767 groups. The data carries less independent information than the
  row count suggests.
- Residual risk: pairs at 0.40-0.45 still agree far more than chance and can cross splits.
- The threshold was chosen using labels from all rows. This affects only how rows are
  grouped, not any model, but it is stated here for honesty.
- Phase 2 should also report a random split, to show how large the inflation would have been.

## Other findings

- Incident tickets: median 41 words but a maximum of 14,446 (logs). Consider truncation.
- Spark has no description on 29% of tickets.
- 15 later incident tickets repeat training text verbatim (flagged `repeats_train_text`).
- `version` shows similar queue shares across its three values.

## Not done in this phase

- Exploratory notebooks: the generated report replaces them.
- Label-noise audit: deferred to the Phase 2 gate, which needs a baseline.
