// The edit (EDL) over a program: clips point into shots by source time, so splitting, trimming,
// reordering and speed changes never lose track of the source (the MVP's split/merge did).
// Every operation returns a new Program that shares the shots (read-only facts) with the old one,
// so an undo stack only keeps clip lists.
import { type Clip, type ClipEdits, clipDuration, defaultEdits, type Program, type TrackEdit } from './ir.ts';

export const MIN_CLIP = 0.1;
export const SPEED_RANGE: [number, number] = [0.25, 4];

export interface Located { clip: Clip; index: number; s: number; u: number; clipStart: number }

/** Which clip plays at program time t, and the source time it shows. */
export function locate(program: Program, t: number): Located | null {
  let start = 0;
  const clips = program.clips;
  for (let i = 0; i < clips.length; i++) {
    const c = clips[i], d = clipDuration(c);
    if (t < start + d || i === clips.length - 1) {
      const local = Math.max(0, Math.min(d, t - start));
      return { clip: c, index: i, s: c.in + local * c.speed, u: d > 0 ? local / d : 0, clipStart: start };
    }
    start += d;
  }
  return null;
}

/** Program time where clip i starts. */
export function clipStart(program: Program, index: number): number {
  let t = 0;
  for (let i = 0; i < index && i < program.clips.length; i++) t += clipDuration(program.clips[i]);
  return t;
}

const withClips = (p: Program, clips: Clip[]): Program => ({ ...p, clips });
/** The next free clip name: c1, c2, … (readable in the edit's text and in the audit). */
export function nextClipId(p: Program): string {
  const used = new Set(p.clips.map((c) => c.id));
  let n = p.clips.length + 1;
  while (used.has(`c${n}`)) n++;
  return `c${n}`;
}
const copyClip = (c: Clip, id: string): Clip => ({ ...c, id, edits: structuredClone(c.edits) });
const zoomAt = (e: ClipEdits, u: number) => Math.exp(Math.log(e.zoom) + (Math.log(e.zoomEnd) - Math.log(e.zoom)) * u);

/** Split the clip playing at program time t; a zoom ramp is split where it is. */
export function splitAt(p: Program, t: number): Program | null {
  const loc = locate(p, t);
  if (!loc) return null;
  const c = loc.clip;
  if (loc.s - c.in < MIN_CLIP || c.out - loc.s < MIN_CLIP) return null;
  const z = zoomAt(c.edits, loc.u);
  const a = copyClip(c, c.id), b = copyClip(c, nextClipId(p));
  a.out = loc.s; a.edits.zoomEnd = z;
  b.in = loc.s; b.edits.zoom = z;
  const clips = p.clips.slice();
  clips.splice(loc.index, 1, a, b);
  return withClips(p, clips);
}

/** Join clip i with the next one when they are contiguous parts of the same shot at the same speed. */
export function joinNext(p: Program, i: number): Program | null {
  const a = p.clips[i], b = p.clips[i + 1];
  if (!a || !b || a.shot !== b.shot || Math.abs(a.out - b.in) > 1e-3 || Math.abs(a.speed - b.speed) > 1e-6) return null;
  const m = copyClip(a, a.id);
  m.out = b.out;
  m.edits.zoomEnd = b.edits.zoomEnd;
  const clips = p.clips.slice();
  clips.splice(i, 2, m);
  return withClips(p, clips);
}

/** Move one edge of clip i to source time s, inside its shot and keeping a minimum length. */
export function trim(p: Program, i: number, edge: 'in' | 'out', s: number): Program {
  const c = p.clips[i];
  const shot = p.shots.find((x) => x.id === c?.shot);
  if (!c || !shot) return p;
  const n = copyClip(c, c.id);
  if (edge === 'in') n.in = Math.max(shot.s0, Math.min(c.out - MIN_CLIP, s));
  else n.out = Math.min(shot.s1, Math.max(c.in + MIN_CLIP, s));
  const clips = p.clips.slice();
  clips[i] = n;
  return withClips(p, clips);
}

export function setSpeed(p: Program, i: number, speed: number): Program {
  const c = p.clips[i];
  if (!c || !Number.isFinite(speed)) return p;
  const clips = p.clips.slice();
  clips[i] = { ...copyClip(c, c.id), speed: Math.max(SPEED_RANGE[0], Math.min(SPEED_RANGE[1], speed)) };
  return withClips(p, clips);
}

export function move(p: Program, from: number, to: number): Program {
  if (from === to || from < 0 || from >= p.clips.length) return p;
  const clips = p.clips.slice();
  const [c] = clips.splice(from, 1);
  clips.splice(Math.max(0, Math.min(clips.length, to)), 0, c);
  return withClips(p, clips);
}

/** Remove clip i (a program keeps at least one clip). */
export function remove(p: Program, i: number): Program | null {
  if (p.clips.length <= 1 || !p.clips[i]) return null;
  return withClips(p, p.clips.filter((_, k) => k !== i));
}

export function duplicate(p: Program, i: number): Program {
  const c = p.clips[i];
  if (!c) return p;
  const clips = p.clips.slice();
  clips.splice(i + 1, 0, copyClip(c, nextClipId(p)));
  return withClips(p, clips);
}

/** Insert a whole shot as a new clip at position `at` (the end by default). */
export function insertShot(p: Program, shotId: string, at = p.clips.length): Program {
  const s = p.shots.find((x) => x.id === shotId);
  if (!s) return p;
  const clips = p.clips.slice();
  clips.splice(Math.max(0, Math.min(clips.length, at)), 0, { id: nextClipId(p), shot: s.id, in: s.s0, out: s.s1, speed: 1, edits: defaultEdits() });
  return withClips(p, clips);
}

/** Change some edits of clip i. */
export function setEdits(p: Program, i: number, patch: Partial<ClipEdits>): Program {
  const c = p.clips[i];
  if (!c) return p;
  const clips = p.clips.slice();
  clips[i] = { ...c, edits: { ...structuredClone(c.edits), ...structuredClone(patch) } };
  return withClips(p, clips);
}

/** Change the edit of one object (track) in clip i; an empty edit is dropped. */
export function setTrackEdit(p: Program, i: number, trackId: string, patch: Partial<TrackEdit>): Program {
  const c = p.clips[i];
  if (!c) return p;
  const tracks = { ...structuredClone(c.edits.tracks) };
  const merged: TrackEdit = { ...tracks[trackId], ...patch };
  for (const k of Object.keys(merged) as (keyof TrackEdit)[]) if (merged[k] === undefined || merged[k] === false) delete merged[k];
  if (merged.scale === 1) delete merged.scale;
  if (merged.dx === 0) delete merged.dx;
  if (merged.dy === 0) delete merged.dy;
  if (merged.hue === 0) delete merged.hue;
  if (Object.keys(merged).length) tracks[trackId] = merged; else delete tracks[trackId];
  return setEdits(p, i, { tracks });
}
