# TicketIQ progress

**Current phase:** 8, complete apart from publishing, which needs the owner.

- [x] **0 Research and planning** (approved 2026-12-04)
- [x] **1 Data engineering**
- [x] **2 ML baselines**: gate passed narrowly (macro F1 gain 0.251, required 0.20)
- [x] **3 Model improvement**: tuning added almost nothing
- [x] **4 NLP intelligence**: two human-labelling checks outstanding (below)
- [x] **5 Backend**: verified on SQLite and PostgreSQL 18.6
- [x] **6 Frontend**: web app served by the API; Streamlit view kept as optional
- [x] **7 ML operations**
- [ ] **8 Testing and deployment**
  - [x] Unit, integration and API tests; benchmarks; documentation; screenshots
  - [x] Docker-free launcher (`run.ps1`) and release folder, verified on Linux
  - [ ] Publish the demo to a host and check it there

## Needs the owner

1. Choose a host and account for the public demo (prepared for Render), and accept that the
   support data is non-commercial.
2. Label `data/annotation/sentiment.csv` (200 rows: positive/neutral/negative).
3. Label `data/annotation/duplicate_audit.csv` (`is_duplicate`: yes/no).
4. Review and commit (nothing has been committed). Choose a code license if publishing.
5. Optional: approve a PyTorch + all-MiniLM-L6-v2 download for semantic search.
6. Optional clean-up: `E:\WSL\Ubuntu\ext4.vhdx` (stale copy), the Ubuntu backup in
   `E:\WSL-backup`, and the old `~/projects/ticketiq` in Ubuntu.

## Missed or open

- Training time target (30 min) missed: about 51 min.
- `incident_priority` is not usable; shown as experimental.

## Environment

`E:\ML\Projects\TicketIQ`; conda env `ml` (Windows, Python 3.10); dashboard in
`.venv-dashboard`; versions in `requirements.lock.txt`.
