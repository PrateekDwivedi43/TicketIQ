// Hash routing. Form pages are kept, so switching tabs does not lose what was typed.
import { api } from "./api.js";
import { aboutPage, modelsPage, monitoringPage, overviewPage, ticketsPage } from "./pages.js";
import { searchPage, triagePage } from "./triage.js";
import { el, hideTip } from "./ui.js";

const view = document.getElementById("view");
const status = document.getElementById("status");
let config = { public_demo: false };

const PAGES = {
  overview: { render: overviewPage },
  triage: { render: triagePage, keep: true },
  search: { render: searchPage, keep: true },
  tickets: { render: ticketsPage, private: true },
  models: { render: modelsPage },
  monitoring: { render: monitoringPage, private: true },
  about: { render: aboutPage },
};
const kept = new Map();
let navigation = 0;

async function route() {
  let name = location.hash.slice(1);
  if (name === "view") return; // the skip link
  if (!PAGES[name] || (PAGES[name].private && config.public_demo)) name = "overview";
  const page = PAGES[name];
  const current = ++navigation;
  hideTip();
  document.querySelectorAll("#nav a").forEach((a) => {
    if (a.hash === `#${name}`) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  let nodes = kept.get(name);
  if (!nodes) {
    view.replaceChildren(el("p", { class: "muted" }, "Loading…"));
    try {
      nodes = await page.render(config);
      if (page.keep) kept.set(name, nodes);
    } catch (error) {
      nodes = [el("div", { class: "notice error", role: "alert" }, error.message)];
    }
  }
  // A slow page must not overwrite one opened after it.
  if (current === navigation) view.replaceChildren(...nodes.filter(Boolean));
}

async function checkHealth() {
  try {
    const health = await api("/health");
    status.textContent = health.models_loaded ? "Models loaded" : "Models not loaded";
    status.className = `status ${health.models_loaded ? "ok" : "bad"}`;
  } catch {
    status.textContent = "Server unavailable";
    status.className = "status bad";
  }
}

async function start() {
  try {
    config = await api("/config");
  } catch {
    // The health indicator reports the problem.
  }
  document.getElementById("demo-banner").hidden = !config.public_demo;
  document.querySelectorAll("[data-private]").forEach((a) => { a.hidden = config.public_demo; });
  window.addEventListener("hashchange", () => { route(); window.scrollTo(0, 0); });
  window.addEventListener("scroll", hideTip, { passive: true });
  await Promise.all([route(), checkHealth()]);
}

start();
