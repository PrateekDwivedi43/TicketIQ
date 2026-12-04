# Environment (checked 2026-12-04, read-only)

| Item | Observed |
|---|---|
| CPU | i3-1005G1, 2 cores / 4 threads, 1.2 GHz base |
| RAM | 19.8 GB total; 6.6 GB free at time of check |
| Disk free | C: 19 GB, D: 196 GB, E: 176 GB, F: 60 GB |
| WSL | WSL2, Ubuntu 26.04 LTS, kernel 6.6.114.1 |
| WSL limits | 4 CPUs, 9.6 GiB RAM, 3 GiB swap (defaults; no `.wslconfig`) |
| Ubuntu virtual disk | 11.3 GB, stored on **C:** |
| Ubuntu Python | 3.14.4; no `pip`, no `ensurepip`, no `uv` |
| Ubuntu tools | git 2.53.0, make; no `psql` |
| Docker | Docker Desktop installed (data on E:); WSL integration for Ubuntu **not enabled** |
| Windows Python | 3.11.9 (not the development target) |

## Issues to fix before Phase 1

1. **Disk.** The Ubuntu disk grows on C:, which has only 19 GB free. Move the distro to E:.
2. **Project location.** The folder is `E:\ML\Projects\TicketIQ`. From WSL this is `/mnt/e`,
   where file-heavy work (virtualenvs, git, pytest) is much slower than on the Linux filesystem.
   Proposal: move the distro to E:, then keep the repo at `~/projects/ticketiq`.
3. **Python.** Install `uv` and use a project-local Python 3.12, chosen for broad wheel
   support. Leave the system 3.14 alone.
4. **Docker.** Enable Ubuntu under Docker Desktop > Settings > Resources > WSL integration
   (needed from Phase 5).

## Resource limits (proposed)

- `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, scikit-learn `n_jobs=2`.
- Sparse matrices throughout; never densify the TF-IDF matrix.
