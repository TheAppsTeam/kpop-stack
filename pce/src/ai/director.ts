// The AI director loop: request -> PSL -> validate -> feed diagnostics back -> repair, then
// (optionally) look at the result: the engine renders a contact sheet of the shots and measures
// what the cameras see, and the model either accepts its scene or patches it.
// It is model-independent: any backend that turns a conversation into text can drive it.
import type { Block, Diagnostic } from '../psl/ast.ts';
import { compileBlocks, type SceneDesc } from '../psl/compile.ts';
import { applyPatch } from '../psl/merge.ts';
import { parse } from '../psl/parser.ts';
import { printDocument } from '../psl/printer.ts';
import { systemPrompt } from './prompt.ts';

export interface TextPart { type: 'text'; text: string }
/** A picture for the model: base64 data, no data: prefix. */
export interface ImagePart { type: 'image'; mediaType: 'image/jpeg' | 'image/png'; data: string }
export interface ChatTurn { role: 'user' | 'assistant'; content: string | (TextPart | ImagePart)[]; }

/** The text of a turn (pictures left out). */
export const textOf = (c: ChatTurn['content']): string =>
  typeof c === 'string' ? c : c.flatMap((p) => (p.type === 'text' ? [p.text] : [])).join('\n');

/** What the engine saw in a valid scene: a contact sheet and measurements (src/ai/review.ts). */
export interface SceneReview {
  /** Measurements as text: one line per moment, then the problems found. */
  text: string;
  /** The contact sheet, and anything else for the model to look at. */
  images: ImagePart[];
  /** Problems the measurements found (0 when nothing is wrong with the cameras). */
  problems: number;
}

/** A model that reads text and pictures. Implementations: ClaudeModel (src/ai/claude.ts); tests use scripted fakes. */
export interface SceneModel {
  readonly label: string;
  complete(system: string, turns: ChatTurn[], opts: { signal?: AbortSignal; onText?: (delta: string) => void }): Promise<string>;
}

export type DirectorEvent =
  | { type: 'attempt'; attempt: number }
  | { type: 'text'; delta: string }
  | { type: 'invalid'; attempt: number; errors: string[] }
  | { type: 'review'; round: number; review: SceneReview }
  | { type: 'verdict'; round: number; verdict: 'good' | 'revised' | 'kept'; note: string }
  | { type: 'reviewError'; message: string };

export interface DirectorResult {
  ok: boolean;
  mode: 'scene' | 'patch' | null;
  /** The full scene document after the change (printed PSL), when ok. */
  psl: string | null;
  scene: SceneDesc | null;
  /** The model's sentence about what it made. */
  summary: string;
  /** Model calls in all, reviews included. */
  attempts: number;
  warnings: Diagnostic[];
  errors: string[];
  /** Review rounds done, and whether the model changed its scene after looking at it. */
  reviews: number;
  revised: boolean;
  /** The model's sentence after its last review: what the frames show, or what it changed. */
  reviewNote: string;
}

export interface DirectorOptions {
  /** Model calls allowed to get valid PSL, at first and in each review round. */
  maxAttempts?: number;
  signal?: AbortSignal;
  onEvent?: (e: DirectorEvent) => void;
  /**
   * Look at a valid scene (render a contact sheet, measure what the cameras see). Null skips
   * the review. A review that fails never costs the valid scene.
   */
  review?: (scene: SceneDesc, psl: string) => Promise<SceneReview | null>;
  /** Review rounds at most (default 1): look, patch, look again … */
  maxReviews?: number;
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

const LOOKS_GOOD = /\bLOOKS GOOD\b/;

function reviewRequest(review: SceneReview, request: string): string {
  return `The engine rendered your scene. ${review.images.length ? 'The picture is a contact sheet: frames at the moments listed below, left to right and top to bottom, each labelled with its time and shot.' : ''}

Measurements by the engine (what each camera sees of its target):
${review.text}

Check the result against the request ("${request.replace(/\s+/g, ' ').trim()}"): is the subject visible and well framed, do the light, weather and mood read as intended, is anything broken (black or blown-out frames, a camera in a wall or behind a hill)? Problems found by the engine need a fix unless the shot is meant to be that way.

If the scene is good, answer: LOOKS GOOD, then one sentence on what the frames show.
Otherwise answer with one sentence on what you change and exactly one \`\`\`psl-patch block (or \`\`\`psl-scene to start over).`;
}

type Valid = Extract<ReturnType<typeof evaluateReply>, { ok: true }>;

export async function direct(model: SceneModel, request: string, currentPSL: string | null, opts: DirectorOptions = {}): Promise<DirectorResult> {
  const maxAttempts = opts.maxAttempts ?? 3;
  const maxReviews = opts.review ? (opts.maxReviews ?? 1) : 0;
  const emit = opts.onEvent ?? (() => {});
  const current = currentPSL?.trim() ? currentPSL : null;
  const currentBlocks = current ? parse(current).blocks : null;
  const system = systemPrompt();
  const turns: ChatTurn[] = [{ role: 'user', content: firstUserMessage(request, current) }];
  let calls = 0;

  // Ask until the reply is valid PSL (patches apply to `base`), or, in a review, LOOKS GOOD.
  const ask = async (base: Block[] | null, review: boolean): Promise<{ valid: Valid } | { good: string } | { errors: string[] }> => {
    let errors: string[] = [];
    for (let k = 1; k <= maxAttempts; k++) {
      emit({ type: 'attempt', attempt: ++calls });
      const reply = await model.complete(system, turns, { signal: opts.signal, onText: (delta) => emit({ type: 'text', delta }) });
      turns.push({ role: 'assistant', content: reply });
      if (review && LOOKS_GOOD.test(reply) && !extractPSL(reply)) return { good: reply.replace(LOOKS_GOOD, '').replace(/^[\s.:—-]+/, '').trim() };
      const r = evaluateReply(reply, base?.length ? base : null);
      if (r.ok) return { valid: r };
      errors = r.errors;
      emit({ type: 'invalid', attempt: calls, errors });
      turns.push({ role: 'user', content: `Your PSL was rejected by the engine:\n${errors.map((e) => `- ${e}`).join('\n')}\n\nReturn the corrected block.` });
    }
    return { errors };
  };

  const first = await ask(currentBlocks, false);
  if (!('valid' in first)) {
    const errors = 'errors' in first ? first.errors : [];
    return { ok: false, mode: null, psl: null, scene: null, summary: '', attempts: calls, warnings: [], errors, reviews: 0, revised: false, reviewNote: '' };
  }

  let best = first.valid, reviews = 0, revised = false, reviewNote = '';
  // The scene is valid from here on: a review can improve it, never lose it.
  try {
    while (reviews < maxReviews) {
      const rv = await opts.review!(best.scene, best.psl);
      if (!rv) break;
      reviews++;
      emit({ type: 'review', round: reviews, review: rv });
      // Pictures first, then the question about them.
      turns.push({ role: 'user', content: [...rv.images, { type: 'text', text: reviewRequest(rv, request) }] });
      const r = await ask(parse(best.psl).blocks, true);
      if ('good' in r) {
        reviewNote = r.good;
        emit({ type: 'verdict', round: reviews, verdict: 'good', note: r.good });
        break;
      }
      if ('valid' in r) {
        best = r.valid;
        revised = true;
        reviewNote = r.valid.summary;
        emit({ type: 'verdict', round: reviews, verdict: 'revised', note: r.valid.summary });
        continue;
      }
      emit({ type: 'verdict', round: reviews, verdict: 'kept', note: r.errors.join('\n') });
      break;
    }
  } catch (e) {
    emit({ type: 'reviewError', message: (e as Error).message });
  }
  return {
    ok: true, mode: first.valid.mode, psl: best.psl, scene: best.scene, summary: first.valid.summary,
    attempts: calls, warnings: best.warnings, errors: [], reviews, revised, reviewNote,
  };
}
