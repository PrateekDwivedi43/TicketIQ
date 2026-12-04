"""Render every page against a fake API (run with the dashboard environment).

.venv-dashboard\\Scripts\\python.exe -m pytest dashboard/tests -q
"""

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

DASHBOARD = Path(__file__).parents[1]
sys.path.insert(0, str(DASHBOARD))
import api_client  # noqa: E402

ANALYSIS = {
    "id": 7,
    "predictions": [
        {"task": "queue", "label": "Billing", "confidence": 0.91, "experimental": False,
         "explanation": [{"term": "invoice", "contribution": 1.2}]},
        {"task": "incident_priority", "label": "Major", "confidence": None,
         "experimental": True, "explanation": []},
    ],
    "sentiment": {"label": "negative"},
    "escalation_flags": ["outage"],
    "limitations": "Limited.",
    "latency_ms": 20.0,
    "similar": [{"ticket_id": "sup_1", "subject": "Old", "body": "text", "answer": "do this",
                 "similarity": 0.6, "likely_duplicate": True}],
}  # fmt: skip
RESPONSES = {
    "/monitoring": {"tickets": 1, "latency_ms": {"p95": 20.0}, "words": {"p50": 4},
                    "tasks": {"queue": {"model_version": "abc", "predictions": 1,
                              "feedback": {"judged": 0, "agreement": None},
                              "prediction_drift": {"value": None, "level": "needs 100"},
                              "unknown_word_rate": 0.1}}},
    "/tickets": [{"id": 7, "track": "support", "subject": "", "body": "charged twice",
                  "predictions": [{"task": "queue", "label": "Billing"}], "feedback": []}],
    "/stats": {"tickets": 1, "predictions": {"queue": {"Billing": 1}}},
    "/models": [{"task": "queue", "version": "abc", "model": "logistic_regression",
                 "experimental": False,
                 "test_metrics": {"macro_f1": 0.33, "accuracy": 0.38,
                                  "macro_f1_ci95": [0.3, 0.36]}}],
}  # fmt: skip


@pytest.fixture
def calls(monkeypatch):
    made = []

    def fake(method, path, **kwargs):
        made.append((method, path, kwargs.get("json")))
        if method == "POST" and path == "/tickets":
            return ANALYSIS
        if path == "/search":
            return ANALYSIS["similar"]
        return RESPONSES[path]

    monkeypatch.setattr(api_client, "request", fake)
    return made


def open_page(name: str) -> AppTest:
    app = AppTest.from_file(str(DASHBOARD / "app.py"), default_timeout=60).run()
    app.sidebar.radio[0].set_value(name).run()
    assert not app.exception, app.exception
    return app


@pytest.mark.parametrize(
    "page", ["Recent tickets", "Distribution", "Model performance", "Monitoring"]
)
def test_read_only_pages_render(calls, page):
    app = open_page(page)
    assert not app.error and app.title[0].value


def test_submit_shows_prediction_warnings_and_similar_tickets(calls):
    app = open_page("Submit ticket")
    app.text_area[0].input("I was charged twice")
    app.button[0].click().run()
    assert not app.exception
    sent = {"track": "support", "subject": "", "body": "I was charged twice"}
    assert calls[-1] == ("POST", "/tickets", sent)
    assert "queue: Billing" in [s.value for s in app.subheader]
    assert any("Experimental" in e.value for e in app.error)
    assert any("human review" in w.value for w in app.warning)
    assert any("likely duplicate" in e.label for e in app.expander)


def test_empty_description_is_not_sent(calls):
    app = open_page("Submit ticket")
    app.button[0].click().run()
    assert app.warning and not calls


def test_unreachable_api_gives_a_message(monkeypatch):
    monkeypatch.setattr(api_client, "BASE_URL", "http://127.0.0.1:9")
    app = open_page("Distribution")
    assert "Cannot reach the API" in app.error[0].value
