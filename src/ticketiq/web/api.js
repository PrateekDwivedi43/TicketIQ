import { accessToken, clearSession } from "./auth.js";

export async function api(path, body, method) {
  const headers = body ? { "Content-Type": "application/json" } : {};
  // Paths are always on this server, so the token goes nowhere else.
  const token = await accessToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  const options = { method: method ?? (body ? "POST" : "GET"), headers };
  if (body) options.body = JSON.stringify(body);
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("The server cannot be reached.");
  }
  if (response.status === 401 && token) clearSession();
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = data?.detail;
    const message = Array.isArray(detail)
      ? detail.map((d) => `${d.loc?.at(-1)}: ${d.msg}`).join("; ")
      : detail;
    throw new Error(message || `Request failed (${response.status}).`);
  }
  return data;
}

let evaluationPromise;
// Reports do not change while the server runs.
export function evaluation() {
  evaluationPromise ??= api("/evaluation").catch((error) => {
    evaluationPromise = undefined;
    throw error;
  });
  return evaluationPromise;
}
