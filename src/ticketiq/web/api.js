export async function api(path, body) {
  const options = body
    ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
    : {};
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("The server cannot be reached.");
  }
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
