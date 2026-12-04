// Overview, Models, Tickets, Monitoring and Limitations. Scores come from the API, not from here.
import { api, evaluation } from "./api.js";
import { bars, card, confusion, el, num, percent, pretty, table } from "./ui.js";

const tile = (value, label) => el("div", { class: "card tile" }, el("div", { class: "value" }, value), el("div", { class: "label" }, label));
// The server stores UTC; some databases return it without a zone.
const localTime = (stamp) => new Date(/(Z|[+-]\d\d:\d\d)$/.test(stamp) ? stamp : `${stamp}Z`).toLocaleString();
const noReports = () => el("p", { class: "muted" }, "Evaluation reports are not available on this server.");

export async function overviewPage() {
  const { tasks, retrieval, leakage } = await evaluation();
  const header = [
    el("h1", {}, "Ticket triage that says how much to trust it"),
    el("p", { class: "lead" }, "Classification, priority hints, similar-ticket search and word-level explanations, running on a laptop CPU. Every score on this page comes from the saved evaluation of the models being served."),
    el("p", { class: "row" }, el("a", { class: "button", href: "#triage" }, "Try the triage workbench"),
      el("a", { class: "button ghost", href: "#models" }, "Inspect the models")),
  ];
  if (!tasks) return [...header, card("Results", noReports())];

  const best = retrieval?.test[retrieval.chosen];
  const type = tasks.type?.test;
  const tiles = el("div", { class: "grid tiles" },
    type && tile(num(type.macro_f1, 2), `Ticket type macro F1 (always guessing the commonest class: ${num(type.majority_macro_f1, 2)})`),
    best && tile(percent(best["recall@10"]), `Known duplicates found in the top 10 (${retrieval.pairs.test} later pairs)`),
    tile(String(Object.keys(tasks).length), "Models, all linear and explainable term by term"),
    tile("CPU", "No GPU and no external AI service"));

  const scores = card("How good is each model?",
    el("p", { class: "muted small" }, "Macro F1 on a test split used once. 1.0 is perfect; the second bar is what always guessing the commonest class scores."),
    bars(Object.entries(tasks).map(([name, t]) => ({
      label: pretty(name) + (t.experimental ? " (experimental)" : ""),
      values: [t.test.macro_f1, t.test.majority_macro_f1],
      note: `95% interval ${num(t.test.macro_f1_ci95[0])} to ${num(t.test.macro_f1_ci95[1])}`,
    })), { series: ["Model", "Majority baseline"], max: 1 }));

  const leak = leakage?.length && card("The finding that mattered most",
    el("p", { class: "muted small" }, "The synthetic support data holds reworded copies of tickets. A random split lets copies land in both training and validation and inflates the score. Queue prediction, macro F1:"),
    bars(leakage.map((r) => ({ label: pretty(r.model), values: [r.grouped, r.random] })),
      { series: ["Copies kept together (honest)", "Random split (inflated)"], max: 1 }));

  const pipeline = card("Pipeline",
    el("ol", { class: "steps" }, [
      "Pinned, checksummed downloads", "Cleaning and masking, shared by training and serving",
      "Near-duplicate grouping before splitting", "Baselines with a pass gate, then tuning",
      "Versioned, hash-checked model files", "API, search, monitoring and drift checks",
    ].map((s) => el("li", {}, s))));

  return [...header, tiles, el("div", { class: "grid cols-2" }, scores, leak), pipeline];
}

function taskReport(name, t) {
  const test = t.test;
  const perClass = Object.entries(test.per_class).filter(([, v]) => typeof v === "object");
  return [
    t.experimental && el("div", { class: "notice" }, "Experimental: this model is not fit for decisions."),
    el("div", { class: "grid tiles" },
      tile(num(test.macro_f1), `Macro F1, 95% interval ${num(test.macro_f1_ci95[0])} to ${num(test.macro_f1_ci95[1])}`),
      tile(num(test.accuracy), "Accuracy"),
      tile(num(test.majority_macro_f1), "Macro F1 of the majority baseline"),
      tile(num(test.ece), "Calibration error (lower is better)")),
    el("p", { class: "muted small" }, `${pretty(t.model)} on TF-IDF. Rows: ${t.rows.train} train, ${t.rows.val} validation, ${t.rows.test} test. Version ${t.version ?? "–"}. Confidence is ${t.shows_confidence ? "shown" : "hidden"} for this model.`),
    el("div", { class: "grid cols-2" },
      card("F1 by class", bars(perClass.map(([label, v]) => ({ label, values: [v.f1], note: `precision ${num(v.precision)}, recall ${num(v.recall)}, ${v.support} test tickets` })), { series: ["F1"], max: 1 })),
      card("Strongest words per class", table(["Class", "Words"], Object.entries(t.top_terms).map(([label, terms]) => [label, terms.slice(0, 8).join(", ")])))),
    card("Confusion matrix", el("p", { class: "muted small" }, "Rows are true classes. Darker means a larger share of that row."), confusion(test.confusion.labels, test.confusion.matrix)),
  ].filter(Boolean);
}

export async function modelsPage() {
  const { tasks, retrieval } = await evaluation();
  const title = [el("h1", {}, "Models and evaluation"), el("p", { class: "lead" }, "Test-split results. The test data was used once, after all choices were made on validation data.")];
  if (!tasks) return [...title, card(null, noReports())];

  const detail = el("div");
  const buttons = Object.keys(tasks).map((name) => el("button", { type: "button", class: "chip", "data-task": name, onclick: () => show(name) }, pretty(name)));
  function show(name) {
    buttons.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.task === name)));
    detail.replaceChildren(...taskReport(name, tasks[name]));
  }
  show(Object.keys(tasks)[0]);

  const search = retrieval && card("Duplicate search",
    el("p", { class: "muted small" }, `${retrieval.queries.test} later tickets with ${retrieval.pairs.test} known duplicate links from Apache Jira. Recall@10 is the share of known duplicates in the top ten. Served method: ${retrieval.chosen}.`),
    bars(Object.entries(retrieval.test).map(([method, m]) => ({
      label: method, values: [m["recall@10"]],
      note: `95% interval ${num(m["recall@10_ci95"][0])} to ${num(m["recall@10_ci95"][1])}\nMRR@10 ${num(m["mrr@10"])}`,
    })), { series: ["Recall@10"], max: 1 }),
    el("h3", {}, "Served method by project"),
    table(["Project", "Queries", "Recall@1", "Recall@10"], Object.entries(retrieval.by_project).map(([p, m]) => [p, m.queries, num(m["recall@1"]), num(m["recall@10"])]), [1, 2, 3]));

  return [...title, el("div", { class: "row actions" }, buttons), el("div", { class: "actions" }, detail), search].filter(Boolean);
}

// Deleting redraws the page; a failure is shown on the button that was pressed.
async function remove(path, button) {
  button.disabled = true;
  try {
    await api(path, null, "DELETE");
    window.dispatchEvent(new Event("hashchange"));
  } catch (error) {
    button.textContent = error.message;
  }
}

export async function ticketsPage() {
  const [tickets, reports] = await Promise.all([api("/tickets?limit=50"), evaluation()]);
  const title = [el("h1", {}, "Saved tickets"), el("p", { class: "lead" }, "Add the correct label as feedback. It is kept apart from the prediction and feeds the agreement figure under Monitoring. It does not retrain anything.")];
  if (!tickets.length) return [...title, card(null, el("p", {}, "No tickets saved yet. ", el("a", { href: "#triage" }, "Analyse and save one.")))];

  const removeAll = el("button", { type: "button", class: "ghost" }, "Delete all my tickets");
  removeAll.addEventListener("click", async () => {
    if (!window.confirm("Delete every ticket you saved, with its feedback? This cannot be undone.")) return;
    await remove("/tickets", removeAll);
  });

  return [...title, el("p", { class: "row" }, removeAll), ...tickets.map((ticket) => {
    const rows = ticket.predictions.map((p) => {
      const given = el("span", { class: "small muted" }, ticket.feedback.filter((f) => f.task === p.task).map((f) => f.label).at(-1) ?? "none");
      const labels = reports.tasks?.[p.task]?.test.confusion.labels ?? [p.label];
      const choice = el("select", { "aria-label": `Correct ${pretty(p.task)} for ticket ${ticket.id}` }, el("option", { value: "" }, "Correct label…"), labels.map((l) => el("option", { value: l }, l)));
      choice.addEventListener("change", async () => {
        if (!choice.value) return;
        try {
          await api(`/tickets/${ticket.id}/feedback`, { task: p.task, label: choice.value });
          given.textContent = choice.value;
        } catch (error) {
          given.textContent = error.message;
        }
      });
      return [pretty(p.task), p.label, percent(p.confidence), choice, given];
    });
    return card(`#${ticket.id} ${ticket.subject || "(no subject)"}`,
      el("div", { class: "small muted" }, `${ticket.track} · ${localTime(ticket.created_at)}`),
      el("details", {}, el("summary", {}, "Show text"), el("p", {}, ticket.body)),
      table(["Task", "Predicted", "Confidence", "Feedback", "Latest feedback"], rows),
      el("p", { class: "row actions" }, el("button", {
        type: "button",
        class: "chip",
        onclick: (event) => {
          if (window.confirm(`Delete ticket #${ticket.id}?`)) remove(`/tickets/${ticket.id}`, event.target);
        },
      }, "Delete ticket")));
  })];
}

export async function monitoringPage() {
  const [report, stats] = await Promise.all([api("/monitoring"), api("/stats")]);
  const drift = (d) => (!d ? "no predictions" : d.value === null ? d.level : `${num(d.value)} (${d.level})`);
  const tiles = el("div", { class: "grid tiles" },
    tile(String(stats.tickets), "Tickets saved"),
    tile(num(report.latency_ms.p50, 1), "Median analysis time, ms"),
    tile(num(report.latency_ms.p95, 1), "95th percentile time, ms"),
    tile(num(report.words.p50, 0), "Median words per ticket"));
  const health = card("Model indicators",
    el("p", { class: "muted small" }, "Drift compares recent inputs and outputs with training data. It does not show that accuracy changed. Only human feedback says anything about accuracy."),
    table(["Task", "Predictions", "Prediction drift", "Length drift", "Unknown words", "Feedback agreement"],
      Object.entries(report.tasks).map(([name, t]) => [
        pretty(name), t.predictions, drift(t.prediction_drift), drift(t.length_drift), percent(t.unknown_word_rate),
        t.feedback.judged ? `${percent(t.feedback.agreement)} of ${t.feedback.judged}` : "no feedback",
      ]), [1]));
  const shares = Object.entries(report.tasks).filter(([, t]) => t.predictions)
    .map(([name, t]) => card(`${pretty(name)}: predicted classes`,
      bars(Object.entries(t.predicted_share).sort((a, b) => b[1] - a[1]).map(([label, share]) => ({ label, values: [share] })), { series: ["Share"], max: 1, format: percent })));
  return [el("h1", {}, "Monitoring"), el("p", { class: "lead" }, `The most recent ${report.window} saved tickets.`), tiles, health, el("div", { class: "grid cols-2" }, shares)];
}

export function aboutPage() {
  const list = (items) => el("ul", {}, items.map((i) => el("li", {}, i)));
  return [
    el("h1", {}, "Limitations"),
    el("p", { class: "lead" }, "What this project does not do, and what has not been measured."),
    card("About the data", list([
      "Support tickets are synthetic. Their scores say nothing about real customers.",
      "Incident models are trained on public Apache Jira issues; other software will differ.",
      "Support and incident data are never mixed.",
    ])),
    card("About the models", list([
      "Queue and priority predictions are weak. Treat them as hints.",
      "Incident priority is not usable and is marked experimental.",
      "Support data has three priority levels, so no “Critical” is predicted. Keyword flags only ask for human review.",
      "Explanations show the model's arithmetic, not whether it is right.",
      "Search matches words, not meaning.",
    ])),
    card("Not evaluated", list([
      "Tone detection (VADER) has not been checked against human labels.",
      "The precision of the duplicate flag has not been measured.",
    ])),
    card("Not production-ready", list([
      "Sign-in, where configured, separates users' saved tickets. There are no roles or organisations.",
      "Saved ticket text is stored as typed.",
      "One process on one machine; no independent scaling.",
    ])),
  ];
}
