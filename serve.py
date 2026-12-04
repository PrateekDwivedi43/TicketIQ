"""Start the web app on a host. Public demo mode is on unless TICKETIQ_PUBLIC_DEMO says otherwise.

python serve.py          # listens on 0.0.0.0:$PORT (default 10000)
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Before numpy is imported: small hosts have a fraction of a CPU.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TICKETIQ_ROOT", str(ROOT))
os.environ.setdefault("TICKETIQ_PUBLIC_DEMO", "1")
sys.path.insert(0, str(ROOT / "src"))

import uvicorn  # noqa: E402

if __name__ == "__main__":
    uvicorn.run(
        "ticketiq.api.app:create_app",
        factory=True,
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "10000")),
    )
