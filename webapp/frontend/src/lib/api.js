export function getApiBase() {
  const envBase = process.env.NEXT_PUBLIC_API_BASE;
  if (envBase) {
    return envBase.replace(/\/+$/, "");
  }
  if (typeof window === "undefined") return "";
  if (window.location.port === "3000") {
    return "http://127.0.0.1:8000";
  }
  return "";
}

export function apiUrl(path) {
  const base = getApiBase();
  if (!path) return base;
  if (path.startsWith("http://") || path.startsWith("https://") || path.startsWith("data:")) {
    return path;
  }
  return `${base}${path}`;
}

export async function fetchJson(path, options = {}) {
  const res = await fetch(apiUrl(path), options);
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { detail: text || `HTTP ${res.status}` };
  }
  if (!res.ok) {
    const msg = (data && data.detail) || `Request failed (${res.status})`;
    throw new Error(msg);
  }
  return data;
}
