// GitHub sign-in through Supabase, using the PKCE flow with plain fetch.
const SESSION = "ticketiq.session";
const VERIFIER = "ticketiq.verifier";

let service = null; // {url, key} from /config, or null when sign-in is off
let refreshing = null;

export function configure(accounts) {
  service = accounts;
}

function load() {
  try {
    return JSON.parse(localStorage.getItem(SESSION));
  } catch {
    return null;
  }
}

function store(data) {
  const session = {
    access_token: data.access_token,
    refresh_token: data.refresh_token,
    expires_at: data.expires_at ?? Math.floor(Date.now() / 1000) + (data.expires_in ?? 3600),
    name: data.user?.user_metadata?.user_name ?? data.user?.email ?? load()?.name ?? "Signed in",
  };
  localStorage.setItem(SESSION, JSON.stringify(session));
  return session;
}

export const clearSession = () => localStorage.removeItem(SESSION);
export const signedIn = () => Boolean(service && load());
export const userName = () => load()?.name;

const base64url = (bytes) => btoa(String.fromCharCode(...bytes)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");

export async function signIn() {
  // The verifier stays in this tab; only its hash travels with the redirect.
  const verifier = base64url(crypto.getRandomValues(new Uint8Array(48)));
  sessionStorage.setItem(VERIFIER, verifier);
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(verifier));
  const query = new URLSearchParams({
    provider: "github",
    redirect_to: `${location.origin}/`,
    code_challenge: base64url(new Uint8Array(digest)),
    code_challenge_method: "s256",
  });
  location.assign(`${service.url}/auth/v1/authorize?${query}`);
}

const call = (path, body, token) => fetch(`${service.url}/auth/v1/${path}`, {
  method: "POST",
  headers: {
    apikey: service.key,
    "Content-Type": "application/json",
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
  },
  body: JSON.stringify(body ?? {}),
});

/** Finish a sign-in after the redirect back. Returns an error message, or null. */
export async function completeSignIn() {
  if (!service) return null;
  const query = new URLSearchParams(location.search);
  const fragment = new URLSearchParams(location.hash.slice(1));
  const code = query.get("code");
  const problem = query.get("error_description") ?? fragment.get("error_description");
  if (!code && !problem) return null;

  // Take the one-time code out of the address bar and history.
  history.replaceState(null, "", `${location.pathname}#triage`);
  if (problem) return `Sign-in failed: ${problem}`;
  const verifier = sessionStorage.getItem(VERIFIER);
  sessionStorage.removeItem(VERIFIER);
  if (!verifier) return "Sign-in must be finished in the same tab that started it. Try again.";
  try {
    const response = await call("token?grant_type=pkce", { auth_code: code, code_verifier: verifier });
    if (!response.ok) return "Sign-in failed. Try again.";
    store(await response.json());
    return null;
  } catch {
    return "The sign-in service cannot be reached.";
  }
}

async function refresh(session) {
  const response = await call("token?grant_type=refresh_token", { refresh_token: session.refresh_token });
  if (response.ok) return store(await response.json()).access_token;
  // Rejected for good; a server fault (5xx) keeps the session for a later try.
  if (response.status < 500) clearSession();
  return null;
}

/** A token that is still valid, or null when signed out. */
export async function accessToken() {
  const session = service && load();
  if (!session) return null;
  if (session.expires_at - 60 > Date.now() / 1000) return session.access_token;
  // Refresh tokens work once, so concurrent requests must share one refresh.
  refreshing ??= refresh(session).catch(() => null).finally(() => { refreshing = null; });
  return refreshing;
}

export async function signOut() {
  const token = await accessToken();
  if (token) await call("logout?scope=local", {}, token).catch(() => {});
  clearSession();
  location.assign(`${location.pathname}#overview`);
  location.reload();
}
