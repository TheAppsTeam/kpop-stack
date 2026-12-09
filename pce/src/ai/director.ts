// The AI director loop: request -> PSL -> validate -> feed diagnostics back -> repair.
// It is model-independent: any backend that turns a conversation into text can drive it.
import type { Block, Diagnostic } from '../psl/ast.ts';
import { compileBlocks, type SceneDesc } from '../psl/compile.ts';
import { applyPatch } from '../psl/merge.ts';
import { parse } from '../psl/parser.ts';
import { printDocument } from '../psl/printer.ts';
import { systemPrompt } from './prompt.ts';

export interface ChatTurn { role: 'user' | 'assistant'; content: string; }

/** A text model. Implementations: ClaudeModel (src/ai/claude.ts); tests use scripted fakes. */
export interface SceneModel {
  readonly label: string;
  complete(system: string, turns: ChatTurn[], opts: { signal?: AbortSignal; onText?: (delta: string) => void }): Promise<string>;
}

export type DirectorEvent =
  | { type: 'attempt'; attempt: number }
  | { type: 'text'; delta: string }
  | { type: 'invalid'; attempt: number; errors: string[] };

export interface DirectorResult {
  ok: boolean;
  mode: 'scene' | 'patch' | null;
  /** The full scene document after the change (printed PSL), when ok. */
  psl: string | null;
  scene: SceneDesc | null;
  /** The model's sentence about what it made. */
  summary: string;
  attempts: number;
  warnings: Diagnostic[];
  errors: string[];
}

export interface DirectorOptions {
  maxAttempts?: number;
  signal?: AbortSignal;
  onEvent?: (e: DirectorEvent) => void;
}

const FENCE = /```psl-(scene|patch)[ \t]*\n([\s\S]*?)```/g;

export function extractPSL(reply: string): { mode: 'scene' | 'patch'; code: string; summary: string } | null {
  const matches = [...reply.matchAll(FENCE)];
  if (!matches.length) return null;
  const last = matches[matches.length - 1];
  const summary = reply.slice(0, matches[0].index).trim();
  return { mode: last[1] as 'scene' | 'patch', code: last[2], summary };
}

function firstUserMessage(request: string, current: string | null): string {
  if (!current) return `There is no current scene.\n\nRequest:\n${request}`;
  return `Current scene:\n\`\`\`psl-scene\n${current.trim()}\n\`\`\`\n\nRequest:\n${request}`;
}

/** Validate a reply. Returns the resulting document, or error lines to send back to the model. */
export function evaluateReply(
  reply: string,
  currentBlocks: Block[] | null,
): { ok: true; mode: 'scene' | 'patch'; psl: string; scene: SceneDesc; summary: string; warnings: Diagnostic[] } | { ok: false; errors: string[] } {
  const ex = extractPSL(reply);
  if (!ex) return { ok: false, errors: ['No ```psl-scene or ```psl-patch block found. Answer with one sentence and exactly one such block.'] };
  const parsed = parse(ex.code);
  const codeLines = ex.code.split('\n');
  const show = (d: Diagnostic, lines: string[]) =>
    `line ${d.line}: ${d.message}${lines[d.line - 1] !== undefined ? `\n    > ${lines[d.line - 1].trim()}` : ''}`;
  if (parsed.diagnostics.length) return { ok: false, errors: parsed.diagnostics.map((d) => show(d, codeLines)) };
  if (ex.mode === 'patch' && !currentBlocks) return { ok: false, errors: ['There is no current scene to patch: send a complete ```psl-scene block.'] };

  const doc = ex.mode === 'patch' ? applyPatch(currentBlocks!, parsed.blocks) : parsed.blocks;
  // Print and re-parse so that line numbers refer to text the model can see.
  const printed = printDocument(doc);
  const printedLines = printed.split('\n');
  const diags: Diagnostic[] = [];
  const scene = compileBlocks(parse(printed).blocks, diags);
  const errors = diags.filter((d) => d.severity === 'error');
  if (!scene || errors.length) {
    const where = ex.mode === 'patch' ? ' (line numbers refer to the scene after your patch was merged)' : '';
    return { ok: false, errors: errors.map((d) => show(d, printedLines) + where) };
  }
  return { ok: true, mode: ex.mode, psl: printed, scene, summary: ex.summary, warnings: diags.filter((d) => d.severity === 'warning') };
}

export async function direct(model: SceneModel, request: string, currentPSL: string | null, opts: DirectorOptions = {}): Promise<DirectorResult> {
  const maxAttempts = opts.maxAttempts ?? 3;
  const emit = opts.onEvent ?? (() => {});
  const current = currentPSL?.trim() ? currentPSL : null;
  const currentBlocks = current ? parse(current).blocks : null;
  const system = systemPrompt();
  const turns: ChatTurn[] = [{ role: 'user', content: firstUserMessage(request, current) }];
  let lastErrors: string[] = [];

  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    emit({ type: 'attempt', attempt });
    const reply = await model.complete(system, turns, { signal: opts.signal, onText: (delta) => emit({ type: 'text', delta }) });
    const r = evaluateReply(reply, currentBlocks?.length ? currentBlocks : null);
    if (r.ok) return { ok: true, mode: r.mode, psl: r.psl, scene: r.scene, summary: r.summary, attempts: attempt, warnings: r.warnings, errors: [] };
    lastErrors = r.errors;
    emit({ type: 'invalid', attempt, errors: r.errors });
    turns.push({ role: 'assistant', content: reply });
    turns.push({ role: 'user', content: `Your PSL was rejected by the engine:\n${r.errors.map((e) => `- ${e}`).join('\n')}\n\nReturn the corrected block.` });
  }
  return { ok: false, mode: null, psl: null, scene: null, summary: '', attempts: maxAttempts, warnings: [], errors: lastErrors };
}
