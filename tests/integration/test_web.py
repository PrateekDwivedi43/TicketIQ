"""The web app, the evaluation endpoint and the protections for a public demo."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ticketiq.api.app import WEB_DIR, create_app
from ticketiq.api.evaluation import load_evaluation
from ticketiq.api.guards import MAX_BODY_BYTES, RateLimiter
from ticketiq.core.settings import Settings

TICKET = {"track": "support", "body": "The router is down"}


class FakeService:
    """The guards do not depend on the models, so no training is needed here."""

    def analyze(self, *args):
        return {"similar": []}

    def search(self, *args):
        return []


def make_client(tmp_path: Path, **settings) -> TestClient:
    config = Settings(
        database_url=f"sqlite:///{tmp_path / 'w.db'}",
        artifacts_dir=tmp_path,
        nltk_dir=tmp_path,
        **settings,
    )
    return TestClient(create_app(config, FakeService()))


def test_page_and_every_referenced_file_are_served(tmp_path):
    with make_client(tmp_path) as client:
        page = client.get("/")
        assert page.status_code == 200 and "TicketIQ" in page.text
        assert "default-src 'self'" in page.headers["content-security-policy"]
        referenced = set(re.findall(r'(?:src|href)="(/static/[^"]+)"', page.text))
        for script in WEB_DIR.glob("*.js"):
            imports = re.findall(r'from "\./([^"]+)"', script.read_text("utf-8"))
            referenced |= {f"/static/{name}" for name in imports}
        assert {"/static/app.js", "/static/styles.css", "/static/triage.js"} <= referenced
        for path in referenced:
            response = client.get(path)
            assert response.status_code == 200, path
            if path.endswith(".js"):
                assert response.headers["content-type"].startswith("text/javascript")


def test_web_code_never_parses_data_as_html():
    for script in WEB_DIR.glob("*.js"):
        source = script.read_text("utf-8")
        for unsafe in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
            assert unsafe not in source, f"{unsafe} in {script.name}"
    # The content security policy would block inline styles and scripts.
    page = (WEB_DIR / "index.html").read_text("utf-8")
    assert " style=" not in page and not re.search(r"<script(?![^>]*src=)", page)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is not installed")
def test_scripts_parse():
    for script in WEB_DIR.glob("*.js"):
        done = subprocess.run(
            ["node", "--input-type=module", "--check"],
            input=script.read_bytes(),
            capture_output=True,
        )
        assert done.returncode == 0, f"{script.name}: {done.stderr.decode()}"


def test_local_mode_allows_stored_data(tmp_path):
    with make_client(tmp_path) as client:
        assert client.get("/config").json() == {"public_demo": False, "accounts": None}
        assert client.get("/tickets").status_code == 200
        assert client.get("/stats").json()["tickets"] == 0


def test_public_demo_stores_and_reveals_nothing(tmp_path):
    with make_client(tmp_path, public_demo=True) as client:
        assert client.get("/config").json() == {"public_demo": True, "accounts": None}
        assert client.post("/tickets", json=TICKET).status_code == 403
        feedback = {"task": "queue", "label": "x"}
        assert client.post("/tickets/1/feedback", json=feedback).status_code == 403
        for path in ("/tickets", "/tickets/1", "/stats", "/monitoring"):
            assert client.get(path).status_code == 403, path
        assert client.post("/analyze", json=TICKET).status_code == 200
        assert client.post("/search", json=TICKET).status_code == 200


def test_public_demo_limits_the_rate(tmp_path):
    with make_client(tmp_path, public_demo=True, rate_limit_per_minute=2) as client:
        codes = [client.post("/analyze", json=TICKET).status_code for _ in range(3)]
        assert codes == [200, 200, 429]
        assert client.get("/health").status_code == 200


def test_rate_limit_window_moves():
    now = [0.0]
    limiter = RateLimiter(1, window=10, clock=lambda: now[0])
    assert limiter.allow() and not limiter.allow()
    now[0] = 10.0
    assert limiter.allow()


def test_oversized_body_is_rejected(tmp_path):
    with make_client(tmp_path) as client:
        body = "x" * (MAX_BODY_BYTES + 1)
        assert client.post("/analyze", json={"body": body}).status_code == 413


def test_settings_read_demo_variables(monkeypatch):
    monkeypatch.setenv("TICKETIQ_PUBLIC_DEMO", "1")
    monkeypatch.setenv("TICKETIQ_RATE_LIMIT_PER_MINUTE", "5")
    settings = Settings.from_env()
    assert settings.public_demo and settings.rate_limit_per_minute == 5


def test_evaluation_without_reports_is_empty(tmp_path):
    assert load_evaluation(tmp_path) == {"tasks": None, "retrieval": None, "leakage": None}
