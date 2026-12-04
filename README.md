# TicketIQ

Customer support and incident triage: ticket classification, priority hints, similar-ticket
and duplicate search, explanations and monitoring, on CPU.

**A learning and portfolio project, not production-ready.** Support models are trained on
synthetic data and most are weak. There is no authentication.

**Live demo:** https://ticketiq-y9nl.onrender.com/ (free hosting: the first visit after a quiet spell takes about a
minute; nothing you type is stored).

![Overview page](docs/screenshots/overview.png)

A web app served by the API itself: triage with word-level explanations, duplicate search,
saved tickets with feedback, model evaluation and monitoring. More screenshots:
[triage](docs/screenshots/triage.png), [search](docs/screenshots/search.png),
[models](docs/screenshots/models.png), [monitoring](docs/screenshots/monitoring.png).

## Results (test split, used once)

| Task | Data | Macro F1 (95% CI) | Majority baseline | Use |
|---|---|---|---|---|
| Ticket type | synthetic support | 0.808 (0.789-0.827) | 0.145 | Change and Request are reliable |
| Priority (3 levels) | synthetic support | 0.414 (0.385-0.440) | 0.195 | Weak hint |
| Queue (10 classes) | synthetic support | 0.333 (0.301-0.360) | 0.044 | Weak |
| Incident priority | Apache Jira | 0.250 (0.235-0.266) | 0.177 | Not usable |

Duplicate retrieval on 172 later Apache duplicate pairs: Recall@10 0.651 (0.58-0.72) with
TF-IDF; plain TF-IDF 0.627, BM25 0.592.

Single-ticket analysis p95 under 30 ms and about 0.4 GB memory on an i3-1005G1.

**What mattered most:** the synthetic data contains reworded copies. A random split scored a
linear SVM at macro F1 0.706 on `queue`; keeping copies together gave 0.287.

## Setup (Windows, conda)

```powershell
conda activate ml                       # Python 3.10
pip install -e . --no-deps
pip install -e ".[api,tracking,dev]"    # only if packages are missing

# Dashboard gets its own environment
python -m venv .venv-dashboard
.\.venv-dashboard\Scripts\python.exe -m pip install streamlit httpx pandas pytest
```

Tested versions: `requirements.lock.txt`. Use `python -m ...`: a Windows Application Control
policy on the development machine blocks generated `.exe` launchers.

## Train

```powershell
python -m ticketiq.data.pipeline all      # download, verify, clean, split      (~3 min)
python -m ticketiq.models.baseline        # Phase 2 comparison and gate         (~12 min)
python -m ticketiq.models.tune            # tune, calibrate, final test         (~40 min)
python -m ticketiq.retrieval.evaluate     # duplicate search and indexes        (~2 min)
python -m ticketiq.models.lexicon_eval    # sentiment and rules report
python -m ticketiq.tracking               # log results to MLflow
```

## Run

```powershell
conda activate ml
.\run.ps1             # web app on http://127.0.0.1:8000 ; tickets saved locally
.\run.ps1 -Demo       # public demo mode: nothing stored, calls rate limited
```

API docs: http://127.0.0.1:8000/docs. If PowerShell refuses to run the script:
`python -m uvicorn ticketiq.api.app:create_app --factory --port 8000`.

| Endpoint | Purpose |
|---|---|
| `GET /` | Web app |
| `POST /analyze` | Predict without storing |
| `POST /tickets`, `GET /tickets`, `GET /tickets/{id}` | Store and read tickets |
| `POST /tickets/{id}/feedback` | Human label |
| `POST /search` | Similar tickets |
| `GET /evaluation`, `GET /models` | Offline results |
| `GET /stats`, `GET /monitoring`, `GET /health`, `GET /config` | Operations |

SQLite is used unless `TICKETIQ_DATABASE_URL` is set, in the environment or in `.env` (read by
`run.ps1`). To use Supabase, see [docs/supabase.md](docs/supabase.md). Schema changes are
Alembic migrations, applied automatically.

GitHub sign-in with private per-user tickets is optional: see
[docs/sign-in.md](docs/sign-in.md).

An optional Streamlit operations view still works:
`.\.venv-dashboard\Scripts\python.exe -m streamlit run dashboard/app.py`.

## Deploy (no Docker)

```powershell
python scripts/build_release.py       # writes dist/ticketiq-release
```

The folder is self-contained (code, models, indexes, pinned requirements, `render.yaml`) and
starts with `python serve.py` in public demo mode. It was verified in a clean Python 3.10
environment on Linux: same predictions as on Windows, about 0.4 GB memory. The live demo is
deployed on Render from the `render` branch, which holds this folder. See
[deploy/README.md](deploy/README.md).

The support data is **non-commercial** (CC BY-NC 4.0), so a public deployment must be too.

## Test and operate

```powershell
python -m pytest --cov=ticketiq
.\.venv-dashboard\Scripts\python.exe -m pytest dashboard/tests
python -m ruff check . ; python -m ruff format --check .
python scripts/benchmark.py
python -m ticketiq.models.retrain --dry-run
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Documentation

- [Technical design](docs/design.md)
- [Datasets and licenses](docs/phase0/02-datasets.md), [evaluation plan](docs/phase0/04-evaluation.md)
- [Data report](docs/phase1/data_report.md) and [findings](docs/phase1/decisions.md)
- [Baselines](docs/phase2/baseline_report.md)
- [Models](docs/phase3/model_report.md) and [limitations](docs/phase3/decisions.md)
- [Retrieval](docs/phase4/retrieval_report.md), [sentiment](docs/phase4/sentiment_report.md), [notes](docs/phase4/decisions.md)
- [Benchmark](docs/phase5/benchmark.md) and [verification](docs/phase5/decisions.md)
- [Progress](PROGRESS.md)

## Limitations

- Synthetic support data; scores say nothing about real customers.
- No "Critical" priority is predicted for support; keyword flags only prompt human review.
- Sentiment (VADER) and duplicate precision are **unevaluated**: they need human labels.
- No semantic embeddings; search is lexical.
- Without sign-in configured there are no accounts; expose only demo mode.

## Data and attribution

| Data | Source | License |
|---|---|---|
| Support tickets (**synthetic**) | [Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) | CC BY-NC 4.0 (non-commercial) |
| Apache incidents | [av9ash/gitbugs](https://github.com/av9ash/gitbugs) | CC BY 4.0 |

The [MIT license](LICENSE) covers the code only. Dataset text keeps the licenses above.

Raw data is not committed. `data/annotation/` contains excerpts of both datasets; keep this
attribution if you publish it.
