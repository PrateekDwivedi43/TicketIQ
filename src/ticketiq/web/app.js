// Hash routing. Form pages are kept, so switching tabs does not lose what was typed.
import { api } from "./api.js";
import * as auth from "./auth.js";
import { aboutPage, modelsPage, monitoringPage, overviewPage, ticketsPage } from "./pages.js";
import { searchPage, triagePage } from "./triage.js";
import { card, el, hideTip } from "./ui.js";

const view = document.getElementById("view");
const status = document.getElementById("status");
let config = { public_demo: false, accounts: null, can_save: false };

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
  if (!PAGES[name] || (PAGES[name].private && !hasPrivatePages())) name = "overview";
  const page = PAGES[name];
  const current = ++navigation;
  hideTip();
  document.querySelectorAll("#nav a").forEach((a) => {
    if (a.hash === `#${name}`) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  let nodes = kept.get(name);
  if (page.private && config.accounts && !auth.signedIn()) {
    nodes = [signInPrompt()];
  } else if (!nodes) {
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

// Saved tickets exist in local mode, or for signed-in users when accounts are configured.
const hasPrivatePages = () => Boolean(config.accounts) || !config.public_demo;

const signInButton = () => el("button", { type: "button", onclick: auth.signIn }, "Sign in with GitHub");

const signInPrompt = () => card("Sign in required",
  el("p", {}, "Saved tickets are private to the person who saved them."), signInButton());

function showAccount() {
  const slot = document.getElementById("account");
  if (!config.accounts) return;
  slot.replaceChildren(...(auth.signedIn()
    ? [el("span", { class: "small muted" }, auth.userName()),
      el("button", { type: "button", class: "chip", onclick: auth.signOut }, "Sign out")]
    : [signInButton()]));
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
  auth.configure(config.accounts);
  const problem = await auth.completeSignIn();
  if (problem) document.getElementById("notice").replaceChildren(el("div", { class: "notice error" }, problem));
  config.can_save = config.accounts ? auth.signedIn() : !config.public_demo;
  showAccount();

  document.getElementById("demo-banner").hidden = !config.public_demo;
  if (config.accounts) {
    document.getElementById("demo-text").textContent =
      "Public demo: text is stored only when you sign in and choose to save it. Do not paste real or personal data.";
  }
  document.querySelectorAll("[data-private]").forEach((a) => { a.hidden = !hasPrivatePages(); });
  window.addEventListener("hashchange", () => { route(); window.scrollTo(0, 0); });
  window.addEventListener("scroll", hideTip, { passive: true });
  await Promise.all([route(), checkHealth()]);
}

start();
