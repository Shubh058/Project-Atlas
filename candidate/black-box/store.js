/**
 * PROJECT ATLAS — Engineering Black Box Store (Level 2)
 *
 * Persistent JSON-backed shift handover store (`candidate/black-box/handover.json`).
 * Supports saving, listing, querying, and exporting a concise zero-context briefing
 * separating verified facts from outdated/contradicted claims with exact citations.
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const STORE_PATH = path.join(__dirname, 'handover.json');

export const BLACK_BOX_STATUS = {
  implemented: true,
  storePath: STORE_PATH,
  message: 'Level 2 persistent Black Box handover store is active.',
};

function readStore() {
  if (!fs.existsSync(STORE_PATH)) {
    return { schemaVersion: 1, workcell: 'ATLAS-6R Cell 04', updatedAt: null, summary: {}, entries: [] };
  }
  return JSON.parse(fs.readFileSync(STORE_PATH, 'utf8'));
}

function writeStore(data) {
  data.updatedAt = new Date().toISOString();
  fs.writeFileSync(STORE_PATH, JSON.stringify(data, null, 2) + '\n', 'utf8');
}

/**
 * Save or update a contextual engineering record on disk.
 * @param {object} entry
 */
export async function saveEntry(entry) {
  if (!entry || !entry.id || !entry.claim) {
    return { ok: false, message: 'Entry requires at least `id` and `claim`.' };
  }
  const store = readStore();
  const idx = store.entries.findIndex((e) => e.id === entry.id);
  if (idx >= 0) {
    store.entries[idx] = { ...store.entries[idx], ...entry };
  } else {
    store.entries.push(entry);
  }
  writeStore(store);
  return { ok: true, id: entry.id, totalEntries: store.entries.length };
}

/**
 * List all stored engineering context entries.
 */
export async function listEntries() {
  const store = readStore();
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
  const store = readStore();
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
  const store = readStore();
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
