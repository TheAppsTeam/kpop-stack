// The vault: compiled programs kept in the browser (IndexedDB), as PCE-IR JSON with a thumbnail.
// Nothing leaves the machine. Entries read back are validated by programFromJSON before use.
import { type Program, programDuration, programFromJSON, programToJSON } from '../ir.ts';

export interface VaultEntry {
  id: string;
  name: string;
  saved: number;
  duration: number;
  shots: number;
  clips: number;
  thumb: Blob | null;
  json: string;
}

const DB = 'video2pce', STORE = 'programs';

function open(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const r = indexedDB.open(DB, 1);
    r.onupgradeneeded = () => { if (!r.result.objectStoreNames.contains(STORE)) r.result.createObjectStore(STORE, { keyPath: 'id' }); };
    r.onsuccess = () => resolve(r.result);
    r.onerror = () => reject(r.error ?? new Error('IndexedDB is not available'));
  });
}

async function tx<T>(mode: IDBTransactionMode, f: (s: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  const db = await open();
  try {
    return await new Promise<T>((resolve, reject) => {
      const t = db.transaction(STORE, mode);
      const r = f(t.objectStore(STORE));
      t.oncomplete = () => resolve(r.result);
      t.onerror = () => reject(t.error ?? r.error);
      t.onabort = () => reject(t.error ?? new Error('aborted'));
    });
  } finally {
    db.close();
  }
}

export async function vaultList(): Promise<VaultEntry[]> {
  const all = await tx<VaultEntry[]>('readonly', (s) => s.getAll() as IDBRequest<VaultEntry[]>);
  return all.sort((a, b) => b.saved - a.saved);
}

export async function vaultSave(p: Program, id: string, thumb: Blob | null): Promise<VaultEntry> {
  const e: VaultEntry = {
    id, name: p.name, saved: Date.now(), duration: programDuration(p), shots: p.shots.length, clips: p.clips.length,
    thumb, json: JSON.stringify(programToJSON(p)),
  };
  await tx('readwrite', (s) => s.put(e));
  return e;
}

export async function vaultDelete(id: string): Promise<void> {
  await tx('readwrite', (s) => s.delete(id));
}

/** Read a program from JSON text (the vault, or an imported file): validated, never trusted. */
export function readProgram(text: string): { program: Program | null; error: string | null } {
  let json: unknown;
  try { json = JSON.parse(text); } catch (e) { return { program: null, error: `not JSON: ${(e as Error).message}` }; }
  const { program, errors } = programFromJSON(json);
  if (!program) return { program: null, error: errors.slice(0, 3).map((d) => `${d.path}: ${d.message}`).join('; ') || 'not a Video2PCE program' };
  return { program, error: null };
}
