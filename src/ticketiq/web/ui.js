// DOM helpers and charts. Data is only ever inserted as text, never parsed as HTML.

export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

export const card = (title, ...children) =>
  el("section", { class: "card" }, title && el("h2", {}, title), ...children);

export const num = (value, digits = 3) =>
  value === null || value === undefined ? "–" : Number(value).toFixed(digits);

export const percent = (value) => (value === null || value === undefined ? "–" : `${(100 * value).toFixed(0)}%`);

export function pretty(name) {
  const names = {
    queue: "Queue", type: "Ticket type", priority: "Priority", incident_priority: "Incident priority",
    logistic_regression: "Logistic regression", linear_svm: "Linear SVM", naive_bayes: "Naive Bayes",
    complement_nb: "Complement NB",
  };
  return names[name] ?? name;
}

const tip = () => document.getElementById("tip");

function showTip(target, text, x, y) {
  const box = tip();
  box.textContent = text;
  box.hidden = false;
  if (x === undefined) {
    const r = target.getBoundingClientRect();
    [x, y] = [r.left + r.width / 2, r.top];
  }
  box.style.left = `${Math.min(x + 12, window.innerWidth - box.offsetWidth - 8)}px`;
  box.style.top = `${Math.max(y - box.offsetHeight - 10, 8)}px`;
}

export const hideTip = () => { tip().hidden = true; };

export function hoverable(node, text) {
  node.tabIndex = 0;
  node.addEventListener("pointermove", (e) => showTip(node, text, e.clientX, e.clientY));
  node.addEventListener("pointerleave", hideTip);
  node.addEventListener("focus", () => showTip(node, text));
  node.addEventListener("blur", hideTip);
  return node;
}

export function table(headers, rows, numeric = []) {
  const cls = (i) => (numeric.includes(i) ? "num" : null);
  return el("div", { class: "scroll" }, el("table", {},
    el("thead", {}, el("tr", {}, headers.map((h, i) => el("th", { class: cls(i), scope: "col" }, h)))),
    el("tbody", {}, rows.map((r) => el("tr", {}, r.map((c, i) => el("td", { class: cls(i) }, c)))))));
}

/**
 * Horizontal bars. rows: [{label, values: [..], note}], series: names (1 or 2).
 * All series share one scale from 0 to `max`.
 */
export function bars(rows, { series = ["Value"], max, format = (v) => num(v), tableView = true } = {}) {
  const top = max ?? Math.max(...rows.flatMap((r) => r.values), 1e-9);
  const chart = el("div", { class: "bars" }, rows.map((row) => {
    const lines = row.values.map((value, i) => {
      const bar = el("div", { class: i ? "bar s2" : "bar" });
      bar.style.width = `${Math.max(0, Math.min(1, value / top)) * 100}%`;
      return el("div", { class: "bar-line" }, el("div", { class: "bar-area" }, bar),
        el("span", { class: "bar-value" }, format(value)));
    });
    const text = [row.label, ...row.values.map((v, i) => `${series[i]}: ${format(v)}`), row.note]
      .filter(Boolean).join("\n");
    return hoverable(el("div", { class: "bar-row" }, el("div", { class: "bar-label" }, row.label), el("div", {}, lines)), text);
  }));
  const legend = series.length > 1 && el("div", { class: "legend" },
    series.map((name, i) => el("span", {}, el("span", { class: i ? "key s2" : "key" }), name)));
  const data = tableView && el("details", {}, el("summary", {}, "Show as table"),
    table(["", ...series], rows.map((r) => [r.label, ...r.values.map(format)]), series.map((_, i) => i + 1)));
  return el("div", {}, legend, chart, data);
}

/** Confusion matrix shaded by the share of each true class (one hue). */
export function confusion(labels, matrix) {
  const body = matrix.map((row, i) => {
    const total = row.reduce((a, b) => a + b, 0) || 1;
    return el("tr", {}, el("th", { scope: "row" }, labels[i]), row.map((count, j) => {
      const share = count / total;
      const cell = el("td", { class: "num" }, String(count));
      cell.style.backgroundColor = `color-mix(in srgb, var(--series-1) ${Math.round(share * 100)}%, transparent)`;
      if (share > 0.55) cell.style.color = "#fff";
      return hoverable(cell, `True: ${labels[i]}\nPredicted: ${labels[j]}\n${count} tickets (${percent(share)} of true)`);
    }));
  });
  return el("div", { class: "scroll" }, el("table", { class: "matrix" },
    el("thead", {}, el("tr", {}, el("th", {}, "True \\ Predicted"), labels.map((l) => el("th", { class: "num", scope: "col" }, l)))),
    el("tbody", {}, body)));
}
