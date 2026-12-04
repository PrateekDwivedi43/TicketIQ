# TicketIQ progress

**Current phase:** 8 complete. Live demo: https://ticketiq-y9nl.onrender.com/

- [x] **0 Research and planning** (approved 2026-12-04)
- [x] **1 Data engineering**
- [x] **2 ML baselines**: gate passed narrowly (macro F1 gain 0.251, required 0.20)
- [x] **3 Model improvement**: tuning added almost nothing
- [x] **4 NLP intelligence**: two human-labelling checks outstanding (below)
- [x] **5 Backend**: verified on SQLite and PostgreSQL 18.6
- [x] **6 Frontend**: web app served by the API; Streamlit view kept as optional
- [x] **7 ML operations**
- [x] **8 Testing and deployment**
  - [x] Unit, integration and API tests; benchmarks; documentation; screenshots
  - [x] Docker-free launcher (`run.ps1`) and release folder, verified on Linux
  - [x] Published on Render from the `render` branch and checked there

## Version 2: accounts and Experiment Lab (approved 2026-12-05)

Decisions: GitHub sign-in; CSV text classification only; training runs on a worker on the
owner's laptop, designed to move to a paid worker later.

- [x] **Step 1** CI, migrations, Supabase database
  - [x] Alembic migrations, row level security, start-up without a database
  - [x] CI workflow, rehearsed on clean Linux
  - [x] CI green on GitHub (commit a7e22be)
  - [x] Owner's Supabase project connected: schema 0002, row level security on (2026-12-05)
  - [x] A saved ticket survives a restart (owner, Oregon database)
- [ ] **Step 2** Sign-in and per-user data
  - [x] Token verification, per-user filtering, deletion, limits; isolation tests
  - [x] Browser sign-in flow checked against a stand-in sign-in service
  - [ ] Verified with the owner's Supabase project and GitHub app
  - [ ] Enabled on the live site
- [ ] **Step 3** Experiment Lab: upload, leakage check, train, compare, delete
- [ ] **Step 4** Load test, architecture diagram, resume bullets

## Needs the owner

1. Keep the demo non-commercial (support data license).
2. Label `data/annotation/sentiment.csv` (200 rows: positive/neutral/negative).
3. Label `data/annotation/duplicate_audit.csv` (`is_duplicate`: yes/no).
4. Optional: approve a PyTorch + all-MiniLM-L6-v2 download for semantic search.

## Missed or open

- Training time target (30 min) missed: about 51 min.
- `incident_priority` is not usable; shown as experimental.

## Environment

`E:\ML\Projects\TicketIQ`; conda env `ml` (Windows, Python 3.10); dashboard in
`.venv-dashboard`; versions in `requirements.lock.txt`.
