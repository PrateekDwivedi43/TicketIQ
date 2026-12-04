// The Triage and Search pages.
import { api } from "./api.js";
import { bars, card, el, num, percent, pretty } from "./ui.js";

// Written for this demo; they are not from either dataset.
const EXAMPLES = {
  support: [
    ["Outage", "Service down for all users", "Since 09:00 our whole team cannot log in to the analytics dashboard. The service is down and we are losing money every hour. Please treat this as urgent and restore access immediately."],
    ["Billing", "Charged twice this month", "I was charged twice for my subscription this month. Could you refund the duplicate payment and send me a corrected invoice?"],
    ["Change request", "Enhance reporting export", "We would like to request an enhancement to the reporting module so that monthly reports can be exported to CSV. Please let us know whether this change can be scheduled."],
    ["Security", "Possible data breach", "We noticed unauthorized access to a customer database last night and suspect a data breach. Please help us investigate and secure the account."],
  ],
  incident: [
    ["Crash", "NullPointerException during compaction", "The node crashes with a NullPointerException while running compaction after upgrading. The stack trace points to the SSTable reader. Restarting does not help."],
    ["Memory", "Executor runs out of memory on shuffle", "Executors are killed with OutOfMemoryError during a large shuffle join. Increasing executor memory only delays the failure."],
    ["Test", "Flaky unit test in CI", "A unit test fails intermittently on the build server with a timeout but passes locally."],
  ],
};
const PROJECTS = ["cassandra", "hadoop", "hbase", "spark"];

function ticketForm(buttons, onSubmit) {
  let track = "support";
  const subject = el("input", { id: "subject", maxlength: 300, autocomplete: "off" });
  const body = el("textarea", { id: "body", maxlength: 20000, required: true });
  const project = el("select", { id: "project" }, el("option", { value: "" }, "All projects"),
    PROJECTS.map((p) => el("option", { value: p }, p)));
  const projectField = el("div", {}, el("label", { for: "project" }, "Project (limits similar issues)"), project);
  const examples = el("div", { class: "row" });
  const trackButtons = Object.entries({ support: "Customer support", incident: "Software incident" })
    .map(([value, text]) => el("button", { type: "button", class: "chip", "data-track": value, onclick: () => setTrack(value) }, text));
  const errorBox = el("div", { class: "notice error", role: "alert", hidden: true });

  function setTrack(value) {
    track = value;
    trackButtons.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.track === value)));
    projectField.hidden = value !== "incident";
    examples.replaceChildren(el("span", { class: "small muted" }, "Try an example:"),
      ...EXAMPLES[value].map(([name, s, b]) => el("button", { type: "button", class: "chip", onclick: () => { subject.value = s; body.value = b; } }, name)));
  }
  setTrack(track);

  const submitters = buttons.map(({ label, action, ghost }) =>
    el("button", { type: "submit", value: action, class: ghost ? "ghost" : null }, label));

  const form = el("form", {
    class: "card",
    onsubmit: async (event) => {
      event.preventDefault();
      errorBox.hidden = true;
      const payload = { track, subject: subject.value, body: body.value };
      if (track === "incident" && project.value) payload.project = project.value;
      submitters.forEach((b) => { b.disabled = true; });
      try {
        await onSubmit(payload, event.submitter?.value ?? buttons[0].action);
      } catch (error) {
        errorBox.textContent = error.message;
        errorBox.hidden = false;
      } finally {
        submitters.forEach((b) => { b.disabled = false; });
      }
    },
  },
  el("div", { class: "row" }, trackButtons),
  el("label", { for: "subject" }, "Subject"), subject,
  el("label", { for: "body" }, "Description"), body,
  projectField,
  el("div", { class: "actions row" }, submitters),
  errorBox,
  el("div", { class: "actions" }, examples));
  return form;
}

function predictionBlock(p) {
  return el("div", { class: "prediction" },
    el("div", { class: "row spread" }, el("span", { class: "muted small" }, pretty(p.task)),
      p.experimental && el("span", { class: "badge warn" }, "Experimental: do not rely on it")),
    el("div", { class: "answer" }, p.label),
    el("div", { class: "small muted" }, p.confidence === null
      ? "No confidence shown: the scores were not reliable probabilities."
      : `Model confidence ${percent(p.confidence)}. This is not a guarantee.`),
    p.explanation.length > 0 && el("details", {}, el("summary", {}, "Which words pushed this answer"),
      bars(p.explanation.map((t) => ({ label: t.term, values: [t.contribution] })), { series: ["Contribution"], format: (v) => num(v, 2), tableView: false })));
}

export function similarList(records) {
  if (!records.length) return el("p", { class: "muted" }, "No similar tickets found.");
  return el("div", {}, records.map((r) => {
    const title = r.subject || r.summary || "(no subject)";
    const tags = [r.project, r.queue, r.priority && `priority: ${r.priority}`].filter(Boolean);
    const text = r.body || r.description || "";
    return el("article", { class: "record" },
      el("div", { class: "row spread" }, el("h3", {}, title),
        el("span", { class: "row" }, r.likely_duplicate && el("span", { class: "badge dup" }, "Possible duplicate"),
          el("span", { class: "badge" }, `similarity ${num(r.similarity, 2)}`))),
      el("div", { class: "row small muted" }, el("span", {}, r.ticket_id), tags.map((t) => el("span", { class: "badge" }, t))),
      (text || r.answer) && el("details", {}, el("summary", {}, "Show text"),
        el("p", {}, text),
        r.answer && el("p", { class: "muted" }, `Recorded answer: ${r.answer}`)));
  }));
}

function results(result, savedId) {
  const mood = result.sentiment;
  return [
    savedId && el("div", { class: "notice", role: "status" }, `Saved as ticket #${savedId}. `, el("a", { href: "#tickets" }, "Add feedback")),
    card("Predictions", result.predictions.map(predictionBlock),
      el("p", { class: "small muted" }, result.limitations)),
    card("Signals",
      mood && el("p", {}, "Tone: ", el("strong", {}, mood.label), el("span", { class: "muted small" }, ` (${mood.method}, ${mood.validated ? "validated" : "not validated on these tickets"})`)),
      result.escalation_flags.length
        ? el("p", { class: "row" }, "Needs a human look:", result.escalation_flags.map((f) => el("span", { class: "badge warn" }, f)))
        : el("p", { class: "muted" }, "No escalation keywords found."),
      el("p", { class: "small muted" }, `Analysed ${result.word_count} words in ${num(result.latency_ms, 1)} ms.`)),
    card("Similar past tickets", similarList(result.similar)),
  ];
}

export function triagePage(config) {
  const output = el("div", { "aria-live": "polite" },
    card("Results", el("p", { class: "muted" }, "Enter a ticket, or pick an example, then analyse it.")));
  const buttons = [{ label: "Analyse", action: "analyze" }];
  if (config.can_save) buttons.push({ label: "Analyse and save", action: "save", ghost: true });
  const form = ticketForm(buttons, async (payload, action) => {
    const result = await api(action === "save" ? "/tickets" : "/analyze", payload);
    output.replaceChildren(...results(result, action === "save" ? result.id : null).filter(Boolean));
  });
  return [
    el("h1", {}, "Triage a ticket"),
    el("p", { class: "lead" }, "Predictions, the words behind them, review flags and similar past tickets.",
      config.accounts && !config.can_save && " Sign in with GitHub to save tickets."),
    el("div", { class: "grid workbench" }, form, output),
  ];
}

export function searchPage() {
  const output = el("div", { "aria-live": "polite" },
    card("Matches", el("p", { class: "muted" }, "Describe a problem to find earlier tickets like it.")));
  const form = ticketForm([{ label: "Search", action: "search" }], async (payload) => {
    const records = await api("/search", { ...payload, k: 10 });
    output.replaceChildren(card("Matches", similarList(records)));
  });
  return [
    el("h1", {}, "Find similar tickets and duplicates"),
    el("p", { class: "lead" }, "Lexical TF-IDF search: it matches shared words, not meaning. The duplicate flag is a similarity threshold whose precision has not been measured."),
    el("div", { class: "grid workbench" }, form, output),
  ];
}
