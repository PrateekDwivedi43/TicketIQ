# Technical design

## Data flow

```
OFFLINE
download (pinned revision + SHA-256) -> schema check -> clean -> group near-duplicates
  -> split -> baselines -> tune -> versioned artifacts -> MLflow
                                -> retrieval evaluation -> search index artifacts

ONLINE
Web app   --HTTP--> FastAPI --> ModelService (loaded once)
                       |            |- classifiers + term explanations
                       |            |- VADER sentiment, keyword escalation flags
                       |            '- similar-ticket search
                       '--> SQLite or PostgreSQL --> /stats, /monitoring
```

## Modules (`src/ticketiq`)

| Module | Responsibility |
|---|---|
| `core` | Configuration, settings, JSON logging |
| `data` | Download, validation, cleaning, grouping, splits, data report |
| `models` | Task definitions, evaluation, baselines, tuning, registry, retraining |
| `retrieval` | TF-IDF, BM25, rank fusion, duplicate evaluation |
| `inference` | Serving-time prediction, explanation, sentiment, rules |
| `database` | Tables for tickets, predictions, human feedback |
| `api` | Validation, HTTP, demo-mode guards, evaluation summary |
| `web` | Static pages, plain JavaScript modules, no build step |
| `monitoring` | Drift and operational indicators from stored data |

## Key decisions

| Decision | Reason | Cost |
|---|---|---|
| Two tracks, never pooled | Different sources and populations | Two sets of models and indexes |
| Same cleaning functions in training and serving | Prevents training/serving skew | Cleaning changes require retraining |
| Near-duplicate groups kept in one split (cosine 0.45) | Synthetic paraphrases inflated random-split scores | Scores look much lower; some weak similarity remains |
| Linear models over TF-IDF | CPU, small, explainable term by term | No understanding of meaning or word order |
| Content-hashed artifact versions on disk | Reproducible, no registry server | Single machine |
| Joblib artifacts, hash checked on load | Native scikit-learn format | Pickle: load only your own artifacts |
| Synchronous endpoints, in-process inference | One user, CPU-bound work | No independent scaling |
| Sparse matrices for search | 33k documents fit in memory | Index is rebuilt, not updated |
| Web app served by the API, no framework | One process, nothing to build, same origin | Hand-written components |
| Release folder instead of containers | Runs on a Python host; owner does not want Docker | Host must offer the pinned Python and wheels |
| Alembic migrations, applied on first use | Data survives schema changes | Every change needs a migration |
| Row level security with no policies | Supabase's web API exposes `public` tables | New tables must enable it (tested) |
| Server starts without the database | A paused free database must not take the demo down | Failures appear per request and in `/health` |

## Explainability

For a linear model each term adds `tfidf(term) x weight(class, term)` to a class score. The
API returns the largest positive contributions. This explains the model's arithmetic, not
whether the prediction is correct.

## Monitoring

- Prediction drift: PSI of predicted classes against predictions on validation data.
- Input drift: PSI of ticket length against training deciles; share of unknown words.
- Latency and length percentiles; model versions seen.
- Agreement with human feedback, the only ground truth available in operation.

Indicators need at least 100 tickets. Drift is not evidence that accuracy changed.

## Retraining

`python -m ticketiq.models.retrain` refits with the current settings when the data hash
changes and promotes only if validation macro F1 drops by no more than 0.01. A promoted
model has no test score. Feedback is not fed into training automatically.

## Security boundaries

**Without Supabase settings** there is no sign-in: the app is for localhost and stores ticket
text as entered. `TICKETIQ_PUBLIC_DEMO=1` makes it safe to expose by switching off storing,
listing, feedback, statistics and monitoring (403).

**With sign-in** ([sign-in.md](sign-in.md)) those need a verified token (401 otherwise) and are
filtered by user id; another user's ticket is a 404. Isolation is enforced in the application,
not by database policies. Tokens must be ES256 or RS256; the server holds no signing secret.

In the public demo, analysis, search and saving share one global rate limit (a single visitor
can use it up). Users are limited to 500 tickets, tickets to 50 feedback entries.

Always on: input length limits, a 256 KB request limit (by declared `Content-Length`), and a
content security policy on the web app, which inserts data only as text and may call only
this server and the sign-in service. `/docs` loads Swagger UI from a public CDN.
