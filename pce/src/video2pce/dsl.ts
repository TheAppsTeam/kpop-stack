// The edit as text, in PSL (the language of PCE scenes): a `film` block of `clip` blocks.
//
//   film("trailer") {
//       clip("c1") {
//           shot: s1
//           in: 0.4s
//           out: 2.9s
//           style: risograph
//           zoom: [1, 1.3]          # a dolly in over the clip
//           track("t1") { scale: 1.2, offset: [0.05, 0] }
//       }
//   }
//
// Shots are compiled facts and are not in the text: a clip names one and the range of source time
// it plays. Patches use PSL's applyPatch: `clip("c2") { style: woodcut }` changes one property,
// `clip("c3") { remove: true }` drops a clip, a new name appends one, `order: [c3, c1, c2]` on the
// film reorders. The same text is what an AI director reads and writes.
import type { Block, Diagnostic, Prop, Value } from '../psl/ast.ts';
import { applyPatch } from '../psl/merge.ts';
import { parse } from '../psl/parser.ts';
import { printDocument } from '../psl/printer.ts';
import { CAMERA_MODES, type CameraMode, type Clip, defaultEdits, type Program, type RGB, type TrackEdit } from './ir.ts';
import { styleById } from './styles.ts';
import { MIN_CLIP, SPEED_RANGE } from './timeline.ts';

// Numbers are written as they are (PSL prints 6 decimals): a printed edit reads back to the same clips.
const num = (value: number, unit?: string): Value => (unit ? { kind: 'number', value, unit } : { kind: 'number', value });
const ident = (value: string): Value => ({ kind: 'ident', value });
const list = (items: Value[]): Value => ({ kind: 'list', items });
const prop = (key: string, value: Value): Prop => ({ key, value, line: 0, col: 0 });
const block = (kind: string, name: string | undefined, props: Prop[], children: Block[] = []): Block => ({ kind, ...(name !== undefined ? { name } : {}), props, children, line: 0, col: 0 });
const isId = (s: string) => /^[A-Za-z_][A-Za-z0-9_]*$/.test(s);
const nameValue = (s: string): Value => (isId(s) ? ident(s) : { kind: 'string', value: s });

/** The edit as PSL blocks: one film block; only edits that differ from the defaults are written. */
export function programToBlocks(p: Program): Block[] {
  const clips = p.clips.map((c) => {
    const e = c.edits;
    const props = [prop('shot', nameValue(c.shot)), prop('in', num(c.in, 's')), prop('out', num(c.out, 's'))];
    if (c.speed !== 1) props.push(prop('speed', num(c.speed)));
    if (e.style !== 'program') props.push(prop('style', ident(e.style)));
    if (e.camera !== 'source') props.push(prop('camera', ident(e.camera)));
    if (e.zoom !== 1 || e.zoomEnd !== 1) props.push(prop('zoom', e.zoom === e.zoomEnd ? num(e.zoom) : list([num(e.zoom), num(e.zoomEnd)])));
    if (e.panX || e.panY) props.push(prop('pan', list([num(e.panX), num(e.panY)])));
    if (e.flipX) props.push(prop('flip', ident('true')));
    if (e.exposure) props.push(prop('exposure', num(e.exposure)));
    if (e.tint) props.push(prop('tint', list(e.tint.map((v) => num(v)))));
    if (e.caption) props.push(prop('caption', { kind: 'string', value: e.caption }));
    const tracks = Object.entries(e.tracks).map(([id, t]) => {
      const tp: Prop[] = [];
      if (t.hidden) tp.push(prop('hidden', ident('true')));
      if (t.scale !== undefined && t.scale !== 1) tp.push(prop('scale', num(t.scale)));
      if (t.dx || t.dy) tp.push(prop('offset', list([num(t.dx ?? 0), num(t.dy ?? 0)])));
      if (t.hue) tp.push(prop('hue', num(t.hue)));
      return block('track', id, tp);
    }).filter((b) => b.props.length);
    return block('clip', c.id, props, tracks);
  });
  return [block('film', p.name, [prop('aspect', num(p.aspect))], clips)];
}

/** The edit as text, with the shots and their objects listed in comments for reference. */
export function programToDSL(p: Program): string {
  const lines = [`# Video2PCE edit of "${p.source.name.replace(/[\r\n]/g, ' ')}". Shots (source seconds) and their objects:`];
  for (const s of p.shots) lines.push(`#   ${s.id}: ${s.s0.toFixed(2)}–${s.s1.toFixed(2)} s${s.tracks.length ? `, objects ${s.tracks.map((t) => t.id).join(', ')}` : ''}`);
  return lines.join('\n') + '\n\n' + printDocument(programToBlocks(p));
}

/** Read an edit (blocks) against the program whose shots it refers to. */
export function programFromBlocks(blocks: Block[], base: Program): { program: Program | null; diagnostics: Diagnostic[] } {
  const diags: Diagnostic[] = [];
  const at = (n: { line: number; col: number }) => ({ line: n.line, col: n.col });
  const err = (n: { line: number; col: number }, message: string) => diags.push({ severity: 'error', message, ...at(n) });
  const warn = (n: { line: number; col: number }, message: string) => diags.push({ severity: 'warning', message, ...at(n) });
  const films = blocks.filter((b) => b.kind === 'film');
  for (const b of blocks) if (b.kind !== 'film') err(b, `unknown block '${b.kind}': an edit is one film { clip(...) { } } block`);
  if (films.length !== 1) {
    if (!films.length) err({ line: 1, col: 1 }, 'no film block');
    else err(films[1], 'only one film block is allowed');
    return { program: null, diagnostics: diags };
  }
  const film = films[0];
  const shotIds = base.shots.map((s) => s.id).join(', ');
  const numOf = (p: Prop, lo: number, hi: number): number | null => {
    if (p.value.kind !== 'number' || p.value.unit) { err(p, `${p.key}: expected a number`); return null; }
    if (p.value.value < lo || p.value.value > hi) { err(p, `${p.key}: ${p.value.value} is outside ${lo}..${hi}`); return null; }
    return p.value.value;
  };
  const numsOf = (p: Prop, n: number, lo: number, hi: number): number[] | null => {
    const v = p.value;
    const items = v.kind === 'list' ? v.items : [v];
    if (items.length !== n && !(n === 2 && items.length === 1 && p.key === 'zoom')) { err(p, `${p.key}: expected ${n} numbers`); return null; }
    const out: number[] = [];
    for (const it of items) {
      if (it.kind !== 'number' || it.unit) { err(p, `${p.key}: expected numbers`); return null; }
      if (it.value < lo || it.value > hi) { err(p, `${p.key}: ${it.value} is outside ${lo}..${hi}`); return null; }
      out.push(it.value);
    }
    return out;
  };
  const boolOf = (p: Prop): boolean | null => {
    if (p.value.kind === 'ident' && (p.value.value === 'true' || p.value.value === 'false')) return p.value.value === 'true';
    err(p, `${p.key}: expected true or false`);
    return null;
  };
  const timeOf = (p: Prop): number | null => {
    const v = p.value;
    if (v.kind !== 'number' || (v.unit && v.unit !== 's' && v.unit !== 'ms')) { err(p, `${p.key}: expected a time such as 1.5s`); return null; }
    return v.unit === 'ms' ? v.value / 1000 : v.value;
  };

  const clips: Clip[] = [];
  const seen = new Set<string>();
  for (const pr of film.props) if (pr.key !== 'aspect' && pr.key !== 'order') warn(pr, `unknown film property '${pr.key}' (ignored)`);
  for (const cb of film.children) {
    if (cb.kind !== 'clip') { err(cb, `unknown block '${cb.kind}' in film: expected clip("id") { }`); continue; }
    const id = cb.name ?? '';
    if (!id || id.length > 64) { err(cb, 'a clip needs a name: clip("c1") { }'); continue; }
    if (seen.has(id)) { err(cb, `duplicate clip "${id}"`); continue; }
    seen.add(id);
    const shotP = cb.props.find((p) => p.key === 'shot');
    const shotId = shotP && (shotP.value.kind === 'ident' || shotP.value.kind === 'string') ? shotP.value.value : null;
    const shot = base.shots.find((s) => s.id === shotId);
    if (!shot) { err(shotP ?? cb, shotP ? `no shot "${shotId}" (shots: ${shotIds})` : `clip "${id}" needs shot: <id> (shots: ${shotIds})`); continue; }
    const e = defaultEdits();
    let tin = shot.s0, tout = shot.s1, speed = 1;
    for (const p of cb.props) {
      switch (p.key) {
        case 'shot': break;
        case 'in': { const v = timeOf(p); if (v !== null) tin = v; break; }
        case 'out': { const v = timeOf(p); if (v !== null) tout = v; break; }
        case 'speed': { const v = numOf(p, SPEED_RANGE[0], SPEED_RANGE[1]); if (v !== null) speed = v; break; }
        case 'style': {
          const v = p.value.kind === 'ident' || p.value.kind === 'string' ? p.value.value : '';
          const st = styleById(v);
          if (!st) err(p, `unknown style '${v}'`);
          else if (st.kind === 'generator') err(p, `'${v}' is a Brief2PCE generator, not a restyle of video`);
          else e.style = st.id;
          break;
        }
        case 'camera': {
          const v = p.value.kind === 'ident' ? p.value.value : '';
          if (CAMERA_MODES.includes(v as CameraMode)) e.camera = v as CameraMode; else err(p, `camera: expected ${CAMERA_MODES.join(', ')}`);
          break;
        }
        case 'zoom': { const v = numsOf(p, 2, 0.2, 8); if (v) { e.zoom = v[0]; e.zoomEnd = v[1] ?? v[0]; } break; }
        case 'pan': { const v = numsOf(p, 2, -2, 2); if (v) { e.panX = v[0]; e.panY = v[1]; } break; }
        case 'flip': { const v = boolOf(p); if (v !== null) e.flipX = v; break; }
        case 'exposure': { const v = numOf(p, -4, 4); if (v !== null) e.exposure = v; break; }
        case 'tint': { const v = numsOf(p, 3, 0, 4); if (v) e.tint = v as RGB; break; }
        case 'caption': if (p.value.kind === 'string' && p.value.value.length <= 500) e.caption = p.value.value; else err(p, 'caption: expected a string (up to 500 characters)'); break;
        default: err(p, `unknown clip property '${p.key}'`);
      }
    }
    if (tin < shot.s0 - 1e-3 || tout > shot.s1 + 1e-3) warn(cb, `clip "${id}": ${tin}..${tout} s is clamped to shot ${shot.id} (${shot.s0.toFixed(3)}..${shot.s1.toFixed(3)} s)`);
    // Clamp to the shot; a time printed to 6 decimals snaps back onto the shot's boundary.
    const snap = (t: number) => (Math.abs(t - shot.s0) < 1e-6 ? shot.s0 : Math.abs(t - shot.s1) < 1e-6 ? shot.s1 : t);
    tin = snap(Math.max(shot.s0, Math.min(shot.s1, tin)));
    tout = snap(Math.max(shot.s0, Math.min(shot.s1, tout)));
    if (tout - tin < MIN_CLIP) { err(cb, `clip "${id}" is shorter than ${MIN_CLIP} s`); continue; }
    for (const tb of cb.children) {
      if (tb.kind !== 'track' || !tb.name) { err(tb, `unknown block '${tb.kind}' in clip: expected track("t1") { }`); continue; }
      if (!shot.tracks.some((t) => t.id === tb.name)) warn(tb, `shot ${shot.id} has no object "${tb.name}" (objects: ${shot.tracks.map((t) => t.id).join(', ') || 'none'})`);
      const te: TrackEdit = {};
      for (const p of tb.props) {
        switch (p.key) {
          case 'hidden': { const v = boolOf(p); if (v) te.hidden = true; break; }
          case 'scale': { const v = numOf(p, 0.05, 10); if (v !== null && v !== 1) te.scale = v; break; }
          case 'offset': { const v = numsOf(p, 2, -2, 2); if (v) { if (v[0]) te.dx = v[0]; if (v[1]) te.dy = v[1]; } break; }
          case 'hue': { const v = numOf(p, -360, 360); if (v) te.hue = v; break; }
          default: err(p, `unknown track property '${p.key}'`);
        }
      }
      if (Object.keys(te).length) e.tracks[tb.name] = te;
    }
    clips.push({ id, shot: shot.id, in: tin, out: tout, speed, edits: e });
  }
  const orderP = film.props.find((p) => p.key === 'order');
  if (orderP) {
    if (orderP.value.kind !== 'list') err(orderP, 'order: expected a list of clip names');
    else {
      const names = orderP.value.items.map((v) => (v.kind === 'ident' || v.kind === 'string' ? v.value : ''));
      for (const n of names) if (!clips.some((c) => c.id === n)) err(orderP, `order: no clip "${n}"`);
      const rank = (c: Clip) => { const i = names.indexOf(c.id); return i < 0 ? names.length + clips.indexOf(c) : i; };
      clips.sort((a, b) => rank(a) - rank(b));
    }
  }
  if (!clips.length && !diags.some((d) => d.severity === 'error')) err(film, 'the film has no clips');
  if (diags.some((d) => d.severity === 'error')) return { program: null, diagnostics: diags };
  return { program: { ...base, clips }, diagnostics: diags };
}

/** Parse an edit written as text. */
export function programFromDSL(text: string, base: Program): { program: Program | null; diagnostics: Diagnostic[] } {
  const { blocks, diagnostics } = parse(text);
  if (diagnostics.length) return { program: null, diagnostics };
  return programFromBlocks(blocks, base);
}

/**
 * Apply a patch (a film block, or bare clip blocks) to a program's edit: properties are replaced,
 * blocks merge by kind and name, `remove: true` deletes, new clips are appended.
 */
export function applyDSLPatch(base: Program, patchText: string): { program: Program | null; diagnostics: Diagnostic[] } {
  const { blocks, diagnostics } = parse(patchText);
  if (diagnostics.length) return { program: null, diagnostics };
  // PSL's applyPatch merges into a top-level `scene`; a film is merged the same way.
  const asScene = (b: Block): Block => ({ ...b, kind: 'scene' });
  const merged = applyPatch(programToBlocks(base).map(asScene), blocks.map((b) => (b.kind === 'film' ? asScene(b) : b)));
  return programFromBlocks(merged.map((b) => (b.kind === 'scene' ? { ...b, kind: 'film' } : b)), base);
}
