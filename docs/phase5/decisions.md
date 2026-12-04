# Phases 5 to 8: verification notes

| Item | Status |
|---|---|
| API tests on SQLite and PostgreSQL 18.6 (temporary private cluster) | Passed |
| Live API over HTTP with real models | Passed |
| Streamlit view against the real API | Passed (driven by code; not visually inspected) |
| Web app in headless Edge: light, dark, 390 px wide, demo mode | Inspected by screenshot; no console errors |
| `run.ps1` starts the app | Passed |
| Release folder in a clean Linux environment (WSL, Python 3.10) | Passed: same predictions as Windows, 412 MB peak, ready in about 10 s |
| Live demo on Render (2026-12-05) | Passed: models loaded, private endpoints 403, same predictions as the laptop, no console errors at 1280 and 390 px |
| Live demo: cold start, memory on the host, rate limit, concurrent load | **Not verified** |
| Latency p95 <= 200 ms | Met: see [benchmark.md](benchmark.md) |
| API memory <= 1 GB | Met |
| Same seed and data give the same validation scores | Exact for all four models |
| Coverage >= 80% | 97% |
| Baselines + tuning <= 30 min | **Missed**: about 51 min |
| Docker | Dropped at the owner's request |

## Hosting caveats

Memory was measured after a few dozen requests, not under concurrent load. The 10 s start-up
was on a laptop; a free host with a fraction of a CPU will be much slower.

## Latency fix

The first benchmark missed the target (p95 369 ms support, 218 ms incident). Profiling showed
the vocabulary array being rebuilt on every explanation and the search index converted on
every query. Caching both brought p95 under 30 ms.

## Database

SQLite is the default. For your own PostgreSQL server, create a database and set
`TICKETIQ_DATABASE_URL`; on Windows also set `TICKETIQ_LIBPQ_DIR`. The tests used a
throwaway cluster, so your installed server has not been configured.

## Dashboard environment

Streamlit in the conda env `ml` fails to import (version conflict with its `starlette`), so
the dashboard has its own `.venv-dashboard` and only talks to the API.
