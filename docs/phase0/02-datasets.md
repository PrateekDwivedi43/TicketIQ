# Dataset selection

Statistics below were measured on files downloaded on 2026-12-04
(hashes in `dataset_manifest.sha256`). Phase 1 must reproduce them with repository code.

## Decision: two datasets, two tracks, never pooled

| | Support track | Incident track |
|---|---|---|
| Source | [Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) | [GitBugs](https://github.com/av9ash/gitbugs): Cassandra, Hadoop, HBase, Spark |
| File(s) | `aa_dataset-tickets-multi-lang-5-2-50-version.csv` | `<project>_bugs.csv`, `<project>_bugs-combined.csv` |
| Nature | **Synthetic** | Real Apache Jira issues |
| Size | 28,587 rows; 16,338 English; 26 MB | 32,793 rows; about 34 MB |
| License | CC BY-NC 4.0 (non-commercial) | CC BY 4.0 (as stated by the GitBugs repo) |

## Support track (English subset)

- Fields: `subject`, `body`, `answer`, `type`, `queue`, `priority`, `language`, `version`, tags.
- `type` (4): Incident 6,571; Request 4,665; Problem 3,397; Change 1,705.
- `queue` (10): from Technical Support 4,737 down to General Inquiry 236 (about 20:1).
- `priority` (3): medium 6,618; high 6,346; low 3,374. **There is no Critical class.**
- Body length: median 55 words, p95 90. Subject empty in 2,607 rows.

Quality problems:
- Synthetic: the source calls itself a "Synthetic IT Ticket Generator". Scores do not
  transfer to real customers.
- Templated: 6,211 of 16,338 bodies share their first 8 words with another body.
- The second file (`multi-lang-4-20k`) repeats 4,599 of its 11,923 English bodies from the
  chosen file. **Do not concatenate them.**
- Some labels look doubtful (a smart-home integration question is queued as
  "Returns and Exchanges"). Label noise is not yet quantified.
- 740 bodies contain literal `\n` sequences to clean.
- A Kaggle listing of this author's data reportedly shows CC BY 4.0. We follow the stricter
  Hugging Face license.

## Incident track

| Project | Rows | Priority scale | Unique duplicate pairs |
|---|---|---|---|
| Cassandra | 4,612 | Urgent/High/Normal/Low | 164 |
| Hadoop | 2,503 | Blocker..Trivial | 66 |
| HBase | 5,403 | Blocker..Trivial | 61 |
| Spark | 20,275 | Blocker..Trivial | 269 |

- Fields: Summary, Issue id, Status, Priority, Resolution, Created, Resolved, Description
  (and Affects Version/s except Cassandra). Dates 2020-2024.
- **No comments and no resolution text**, so this track cannot show historical *solutions*.
- Duplicate files list each link in both directions: 1,042 directed edges are only
  **560 unique pairs**. By year of the later ticket: 2020 115, 2021 142, 2022 131,
  2023 122, 2024 50. All pairs resolve to rows in the same project file.
- Only 54 of 560 pairs have identical normalised titles.
- Priority is badly skewed. In Hadoop/HBase/Spark, Major is 73.9% and Blocker+Critical 3.2%.
  Cassandra is 93% Normal. Major/Normal likely include "nobody changed the default".
- Empty descriptions: Spark 5,915; HBase 817; Hadoop 143; Cassandra 116.
- About 7,700 descriptions contain code blocks or stack traces.
- `Status`, `Resolution`, `Resolved` are known only after triage: **never use as features**.
  `Priority` and `Description` may also have been edited after creation (cannot be detected
  from this export).

## What each task can honestly use

| Task | Data | Ground truth | Verdict |
|---|---|---|---|
| A. Classification | Support: `queue` (main), `type` (secondary) | Synthetic labels | Supported |
| B. Priority | Support: 3 levels. Incident: native scale, separate model | Synthetic / real but noisy | Partial; no model predicts "Critical" for support |
| C. Sentiment | Neither | **None** | Lexicon (VADER); evaluate on a small hand-labelled set |
| D. Duplicates | Incident | 560 positive pairs | Supported for ranking; weak for thresholds |
| E. Retrieval | Incident (duplicates as relevance); Support `answer` for display | Duplicates only | Ticket retrieval measurable; solution quality **not** measurable |
| F. Explainability | Any linear model | n/a | Supported |
| G. Monitoring | Any | Drift is simulated or time-based | Supported with that caveat |

## Rejected or deferred

| Dataset | Reason |
|---|---|
| Bitext customer support | Hybrid synthetic, about 1,000 per intent, built for chatbot training; no priority |
| Banking77 | Good intent benchmark (13,083 rows, CC BY 4.0) but no priority. **Fallback for task A** |
| Eclipse issue dataset (Zenodo) | 17.2 GB download |
| LogPAI BugHub | No named license ("research purposes"); data ends 2013-2018 |
| Other Kaggle priority sets | Mostly synthetic; seen only as search summaries, not inspected |

## Data handling

- Raw files are not committed; a download script verifies SHA-256.
- `data/raw` (immutable), `data/processed` (cleaned), split ID lists versioned.
- Attribution for both sources goes in the README.
