/**
 * PROJECT ATLAS — Engineering Black Box Store (Level 2)
 *
 * Isomorphic persistent shift handover store (`candidate/black-box/handover.json`).
 * - In Node.js (CLI / validator): reads and writes `handover.json` directly via dynamic
 *   `node:fs` imports so Vite browser builds never bundle Node builtins.
 * - In the browser dashboard (`npm run dev` / `npm run build`): persists via `/api/black-box`
 *   and falls back to reading `handover.json`.
 */

export const BLACK_BOX_STATUS = {
  implemented: true,
  storeFile: 'candidate/black-box/handover.json',
  message: 'Level 2 persistent Black Box handover store is active.',
};

const EMPTY_STORE = {
  schemaVersion: 1,
  workcell: 'ATLAS-6R Cell 04',
  updatedAt: null,
  summary: {},
  entries: [],
};

function isNodeRuntime() {
  return typeof process !== 'undefined' && Boolean(process.versions?.node);
}

async function getNodeContext() {
  const fsMod = await import(/* @vite-ignore */ `${'node:'}fs`);
  const pathMod = await import(/* @vite-ignore */ `${'node:'}path`);
  const urlMod = await import(/* @vite-ignore */ `${'node:'}url`);
  const dir = pathMod.dirname(urlMod.fileURLToPath(import.meta.url));
  return {
    fs: fsMod.default || fsMod,
    storePath: pathMod.join(dir, 'handover.json'),
  };
}

async function readStore() {
  if (isNodeRuntime()) {
    const { fs, storePath } = await getNodeContext();
    if (!fs.existsSync(storePath)) return structuredClone(EMPTY_STORE);
    return JSON.parse(fs.readFileSync(storePath, 'utf8'));
  }

  // Browser path: prefer /api/black-box, falling back to static handover.json
  try {
    const apiRes = await fetch('/api/black-box');
    if (apiRes.ok) {
      const payload = await apiRes.json();
      if (payload?.data && Array.isArray(payload.data.entries)) {
        return payload.data;
      }
    }
  } catch {
    // Fall through to static handover.json
  }

  try {
    const fileRes = await fetch('/candidate/black-box/handover.json');
    if (fileRes.ok) {
      return await fileRes.json();
    }
  } catch {
    // Return empty store if unavailable
  }
  return structuredClone(EMPTY_STORE);
}

async function writeStore(data) {
  data.updatedAt = new Date().toISOString();
  if (isNodeRuntime()) {
    const { fs, storePath } = await getNodeContext();
    fs.writeFileSync(storePath, JSON.stringify(data, null, 2) + '\n', 'utf8');
    return;
  }

  await fetch('/api/black-box', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  });
}

/**
 * Save or update a contextual engineering record on disk.
 * @param {object} entry
 */
export async function saveEntry(entry) {
  if (!entry || !entry.id || !entry.claim) {
    return { ok: false, message: 'Entry requires at least `id` and `claim`.' };
  }
  const store = await readStore();
  const idx = store.entries.findIndex((e) => e.id === entry.id);
  if (idx >= 0) {
    store.entries[idx] = { ...store.entries[idx], ...entry };
  } else {
    store.entries.push(entry);
  }
  await writeStore(store);
  return { ok: true, id: entry.id, totalEntries: store.entries.length };
}

/**
 * List all stored engineering context entries.
 */
export async function listEntries() {
  const store = await readStore();
  return {
    ok: true,
    implemented: true,
    updatedAt: store.updatedAt,
    entries: store.entries || [],
  };
}

/**
 * Query relevant context entries by status (`verified` | `outdated` | `contradicted` | `false`),
 * topic, keyword, or citation.
 * @param {{ status?: string, topic?: string, keyword?: string, citation?: string }} [query]
 */
export async function queryEntries(query = {}) {
  const store = await readStore();
  const kw = typeof query.keyword === 'string' ? query.keyword.toLowerCase() : null;
  const filtered = (store.entries || []).filter((e) => {
    if (query.status && e.status !== query.status) return false;
    if (query.topic && e.topic !== query.topic) return false;
    if (query.citation) {
      const cHit = (e.citations || []).some((c) => c.toLowerCase().includes(query.citation.toLowerCase()));
      if (!cHit) return false;
    }
    if (kw) {
      const blob = JSON.stringify(e).toLowerCase();
      if (!blob.includes(kw)) return false;
    }
    return true;
  });
  return { ok: true, implemented: true, count: filtered.length, entries: filtered };
}

/**
 * Generate a concise shift-handover summary for a fresh engineering / AI agent session.
 */
export async function exportHandover() {
  const store = await readStore();
  const entries = store.entries || [];
  const verifiedFacts = entries.filter((e) => e.status === 'verified');
  const debunkedClaims = entries.filter((e) => e.status !== 'verified');
  return {
    ok: true,
    implemented: true,
    workcell: store.workcell,
    updatedAt: store.updatedAt,
    summary: store.summary,
    verifiedFacts,
    debunkedClaims,
  };
}
