"""Streamlit dashboard.

.venv-dashboard\\Scripts\\python.exe -m streamlit run dashboard/app.py
"""

import api_client
import pandas as pd
import streamlit as st

# One hue for every chart: each chart has a single series, so colour carries no identity.
BAR_COLOR = "#2a78d6"
PROJECTS = ["(any)", "cassandra", "hadoop", "hbase", "spark"]


def bars(values: dict, value_name: str) -> None:
    """A sorted single-series bar chart with its table."""
    frame = pd.DataFrame({"label": list(values), value_name: list(values.values())})
    frame = frame.sort_values(value_name, ascending=False)
    st.bar_chart(frame, x="label", y=value_name, color=BAR_COLOR, horizontal=True, sort=False,
                 x_label=value_name, y_label="")  # fmt: skip
    with st.expander("Table"):
        st.dataframe(frame, hide_index=True)


def ticket_form(key: str, button: str) -> dict | None:
    with st.form(key):
        track = st.radio("Track", ["support", "incident"], horizontal=True, key=f"{key}-track")
        project = st.selectbox("Incident project", PROJECTS, key=f"{key}-project")
        subject = st.text_input("Subject", max_chars=300, key=f"{key}-subject")
        body = st.text_area("Description", max_chars=20_000, height=160, key=f"{key}-body")
        if not st.form_submit_button(button):
            return None
    if not body.strip():
        st.warning("Enter a description.")
        return None
    ticket = {"track": track, "subject": subject, "body": body}
    if track == "incident" and project != "(any)":
        ticket["project"] = project
    return ticket


def show_similar(hits: list[dict]) -> None:
    if not hits:
        st.info("No ticket shares any word with this one.")
    for hit in hits:
        title = hit.get("subject") or hit.get("summary") or "(no subject)"
        flag = " · likely duplicate" if hit.get("likely_duplicate") else ""
        with st.expander(f"{hit['similarity']:.2f} · {title[:90]}{flag}"):
            st.caption(f"{hit['ticket_id']} · cosine similarity {hit['similarity']:.3f}")
            st.text(hit.get("body") or hit.get("description") or "(no description)")
            if hit.get("answer"):
                st.markdown("**Historical answer** (synthetic data, illustration only)")
                st.text(hit["answer"])


def show_analysis(result: dict) -> None:
    for prediction in result["predictions"]:
        name = prediction["task"].replace("_", " ")
        st.subheader(f"{name}: {prediction['label']}")
        if prediction["experimental"]:
            st.error("Experimental: this model is not accurate enough to act on.")
        if prediction["confidence"] is None:
            st.caption("Confidence not shown: this model's probabilities are not calibrated.")
        else:
            st.caption(f"Model confidence {prediction['confidence']:.0%} (not a guarantee).")
        if prediction["explanation"]:
            with st.expander("Why? Terms that pushed towards this label"):
                st.dataframe(pd.DataFrame(prediction["explanation"]), hide_index=True)
    if result["sentiment"]:
        st.write(f"Sentiment (VADER, unvalidated): **{result['sentiment']['label']}**")
    if result["escalation_flags"]:
        st.warning("Keyword rules suggest human review: " + ", ".join(result["escalation_flags"]))
    st.caption(f"{result['limitations']} Analysed in {result['latency_ms']:.0f} ms.")
    st.header("Similar tickets")
    show_similar(result["similar"])


def submit_page() -> None:
    st.title("Submit a ticket")
    ticket = ticket_form("submit", "Analyse and save")
    if ticket:
        result = api_client.request("POST", "/tickets", json=ticket)
        st.success(f"Saved as ticket {result['id']}.")
        show_analysis(result)


def search_page() -> None:
    st.title("Search historical tickets")
    ticket = ticket_form("search", "Search")
    if ticket:
        show_similar(api_client.request("POST", "/search", json={**ticket, "k": 10}))


def tickets_page() -> None:
    st.title("Recent tickets")
    tickets = api_client.request("GET", "/tickets", params={"limit": 50})
    if not tickets:
        st.info("No tickets yet.")
        return
    rows = [
        {
            "id": t["id"],
            "track": t["track"],
            "subject": t["subject"] or t["body"][:60],
            **{p["task"]: p["label"] for p in t["predictions"]},
            "human labels": ", ".join(f"{f['task']}={f['label']}" for f in t["feedback"]),
        }
        for t in tickets
    ]
    st.caption("Model columns are predictions. Only 'human labels' were entered by a person.")
    st.dataframe(pd.DataFrame(rows), hide_index=True)

    st.subheader("Correct a prediction")
    with st.form("feedback"):
        ticket_id = st.selectbox("Ticket", [t["id"] for t in tickets])
        task = st.selectbox("Task", ["queue", "type", "priority", "incident_priority"])
        label = st.text_input("Correct label", max_chars=80)
        if st.form_submit_button("Save label") and label.strip():
            api_client.request(
                "POST", f"/tickets/{ticket_id}/feedback", json={"task": task, "label": label}
            )
            st.success("Saved.")


def distribution_page() -> None:
    st.title("Prediction distribution")
    stats = api_client.request("GET", "/stats")
    st.metric("Tickets stored", stats["tickets"])
    if not stats["predictions"]:
        st.info("No predictions yet.")
    for task, counts in stats["predictions"].items():
        st.subheader(f"Predicted {task.replace('_', ' ')}")
        bars(counts, "tickets")


def _interval(metrics: dict) -> str:
    """A retrained model has no test result yet."""
    bounds = metrics.get("macro_f1_ci95")
    return "{:.3f} to {:.3f}".format(*bounds) if bounds else "not tested"


def monitoring_page() -> None:
    st.title("Monitoring")
    report = api_client.request("GET", "/monitoring")
    st.caption(
        f"Latest {report['tickets']} tickets. Drift shows that data changed, not that "
        "accuracy fell."
    )
    columns = st.columns(2)
    columns[0].metric("Latency p95 (ms)", report["latency_ms"].get("p95", "n/a"))
    columns[1].metric("Median words", report["words"].get("p50", "n/a"))
    for task, entry in report["tasks"].items():
        st.subheader(task.replace("_", " "))
        st.caption(
            f"Model {entry['model_version']} · {entry['predictions']} predictions · "
            f"human labels: {entry['feedback']['judged']}"
        )
        for key, name in (("prediction_drift", "Prediction"), ("length_drift", "Length")):
            if key in entry:
                value = entry[key]["value"]
                shown = "" if value is None else f" (PSI {value:.3f})"
                st.write(f"{name} drift: **{entry[key]['level']}**{shown}")
        if "unknown_word_rate" in entry:
            st.write(f"Words unknown to the model: **{entry['unknown_word_rate']:.1%}**")
        if entry["feedback"]["agreement"] is not None:
            st.write(f"Agreement with human labels: **{entry['feedback']['agreement']:.0%}**")


def models_page() -> None:
    st.title("Model performance")
    st.caption("Measured once on held-out test data. Support figures come from synthetic tickets.")
    models = api_client.request("GET", "/models")
    rows = [
        {
            "task": m["task"],
            "version": m["version"],
            "model": m["model"],
            "macro F1": m["test_metrics"].get("macro_f1"),
            "95% CI": _interval(m["test_metrics"]),
            "accuracy": m["test_metrics"].get("accuracy"),
            "experimental": m["experimental"],
        }
        for m in models
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.subheader("Test macro F1 by task")
    tested = {r["task"]: round(r["macro F1"], 3) for r in rows if r["macro F1"] is not None}
    bars(tested, "macro F1")


PAGES = {
    "Submit ticket": submit_page,
    "Recent tickets": tickets_page,
    "Search": search_page,
    "Distribution": distribution_page,
    "Model performance": models_page,
    "Monitoring": monitoring_page,
}


def main() -> None:
    st.set_page_config(page_title="TicketIQ", layout="centered")
    page = st.sidebar.radio("TicketIQ", list(PAGES))
    try:
        PAGES[page]()
    except api_client.ApiError as error:
        st.error(str(error))


main()
