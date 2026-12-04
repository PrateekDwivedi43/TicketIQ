# Evaluation plan and success criteria

All thresholds are **targets**, not results. No model has been trained.

## Splits

- **Support:** no timestamps, so group-aware stratified 70/15/15. Group exact and
  near-duplicate bodies (e.g. TF-IDF cosine above a documented threshold) so one group cannot
  cross splits. Strip greeting boilerplate and compare with and without it.
- **Incident classification/priority:** by time. Train 2020-2022, validate 2023, test 2024.
- **Incident duplicates:** tune on pairs whose later ticket is 2020-2022 (388 pairs),
  test on 2023-2024 (172 pairs). Query = later ticket; candidates = same project, created
  earlier. Remove issue keys that name the duplicate from query text.
- Vectorizers are fitted on training data only. The test set is scored once per final model.

## Classification and priority

- Primary metric: macro F1. Also accuracy, precision, recall, weighted F1, per-class
  report, confusion matrix.
- Models: majority-class dummy, Multinomial NB, Logistic Regression, Linear SVM.
- Selection: stratified group 5-fold CV on training data; bootstrap 95% CI on test.
  A more complex choice must win by more than the fold-to-fold noise.
- Compare no weighting with `class_weight="balanced"`.
- Calibration: report reliability curve, Brier score and ECE; target ECE <= 0.05 for any
  probability shown to users.
- **Phase 2 gate:** if the best `queue` model does not beat the dummy macro F1 by at least
  0.20, audit labels before any tuning; fall back to Banking77 if they are unusable.
- No absolute F1 target is set before a baseline exists.

## Duplicates and retrieval

- Recall@1/5/10, MRR@10, per project and pooled, with bootstrap CIs.
- Precision@K is capped near 1/K when a query has one known duplicate; report it with that note.
- Target: the chosen method beats plain TF-IDF cosine on dev Recall@10, or TF-IDF stays.
- Unlinked pairs are **not** confirmed non-duplicates. Estimate threshold precision by
  hand-checking a sample (about 100 candidates above threshold).
- 172 test pairs give wide intervals; small differences are inconclusive.

## Sentiment

- Hand-label about 200 support tickets (written guideline, before seeing VADER output).
- Report macro F1 against a majority baseline. One annotator is a stated limitation.
- Synthetic polite templates may be mostly neutral or mildly negative; report the
  distribution first.

## System (measured on this laptop, 2 threads)

| Measure | Target |
|---|---|
| Single-ticket analysis incl. retrieval, p95 after warm-up | <= 200 ms |
| API process memory (without embeddings) | <= 1 GB |
| Full baseline training and tuning | <= 30 min |
| Test coverage of `src/ticketiq` | >= 80% lines |
| Reproducibility | Same seed and data hash give metrics within 0.001 |
