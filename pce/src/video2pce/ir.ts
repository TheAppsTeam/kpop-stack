// PCE-IR 0.2: a video as an editable program.
//
//   Program ── shots[]  what the compiler recovered from each source shot (read-only facts)
//          └─ clips[]  the edit: which shot, which source range, speed and edits (what you change)
//
// A shot holds a camera path, a background plate (mesh + splats in the shot's reference
// coordinates) and object tracks (contour + appearance per keyframe). Nothing in it is a pixel of
// the source: the renderer works from this structure alone. Units: frame heights (y ∈ [0, 1],
// x ∈ [0, aspect]); times in seconds of source time unless named otherwise.
import type { Region } from './regions.ts';
import { decodeF32, encodeF32, type Mesh, type Rect, type SplatSet, STRIDE } from './splats.ts';

export const IR_VERSION = 'PCE-IR-0.2';

export type RGB = [number, number, number];
export type ScaleClass = 'ELS' | 'LS' | 'MS' | 'MCU' | 'CU';
export const SCALE_CLASSES: ScaleClass[] = ['ELS', 'LS', 'MS', 'MCU', 'CU'];

/** Scale class of the main object from its height in frame heights (null without one). */
export function scaleClass(height: number): ScaleClass | null {
  if (!(height > 0)) return null;
  return height < 0.12 ? 'ELS' : height < 0.35 ? 'LS' : height < 0.6 ? 'MS' : height < 0.85 ? 'MCU' : 'CU';
}

/** Camera at source time t: maps the plate (reference) coordinates to frame coordinates. */
export interface CamKey { t: number; s: number; r: number; x: number; y: number }

/**
 * Appearance of a layer in its own coordinates: flat regions (polygons with gradient fills, optional),
 * then a mesh gradient over rect, then splats, added in that order.
 */
export interface Layer { rect: Rect; mesh: Mesh; splats: SplatSet; regions?: Region[] }

export interface TrackKey {
  t: number;
  /** Centroid in frame coordinates (smoothed). */
  x: number; y: number;
  /** Closed contour: N points as offsets from the centroid. */
  contour: number[];
  /** Appearance in coordinates relative to the centroid. */
  layer: Layer;
}

export interface Track {
  id: string;
  color: RGB;
  /** Mean area as a fraction of the frame. */
  area: number;
  /** Source times while the object is on screen (it is drawn only then). */
  t0: number; t1: number;
  keys: TrackKey[];
}

export interface ShotStats {
  luma0: number; luma1: number;
  /** Focal point (0..1 of width and height) at the start and end of the shot. */
  focal0: [number, number]; focal1: [number, number];
  /** Velocity of the main object (frame heights per second) at the start and end; [0, 0] without objects. */
  motion0: [number, number]; motion1: [number, number];
  scale: ScaleClass | null;
  /** Height of the main object (frame heights), 0 without objects: the scale class before edits. */
  subject: number;
  /** Largest fraction of the frame covered by moving objects. */
  mass: number;
  /** Camera summary: pan speed (frame heights / s) and zoom rate (ln scale / s). */
  pan: [number, number]; zoom: number;
}

export interface Shot {
  id: string;
  s0: number; s1: number;
  cams: CamKey[];
  plate: Layer;
  tracks: Track[];
  palette: { color: RGB; share: number }[];
  stats: ShotStats;
  /** How close the program renders to the source at its keyframes (work resolution). */
  fidelity: { psnr: number; ssim: number; frames: number } | null;
}

export interface TrackEdit { hidden?: boolean; scale?: number; dx?: number; dy?: number; hue?: number }
export type CameraMode = 'source' | 'locked' | 'smooth';
export const CAMERA_MODES: CameraMode[] = ['source', 'locked', 'smooth'];

export interface ClipEdits {
  style: string;
  camera: CameraMode;
  /** Extra zoom at the start and end of the clip (1 = none): a dolly in or out. */
  zoom: number; zoomEnd: number;
  /** Extra pan (frame heights). */
  panX: number; panY: number;
  flipX: boolean;
  /** Exposure in stops. */
  exposure: number;
  /** Per-channel colour gains (a grade), null = none. */
  tint: RGB | null;
  tracks: Record<string, TrackEdit>;
  caption: string;
}

export interface Clip { id: string; shot: string; in: number; out: number; speed: number; edits: ClipEdits }

export interface Program {
  version: typeof IR_VERSION;
  name: string;
  source: { name: string; width: number; height: number; duration: number; hasAudio: boolean };
  aspect: number;
  analysis: { fps: number; workHeight: number; zeta: number; omega: number };
  /** 10 ms RMS envelope (0..1) and onset times, when the source has sound. */
  audio: { env: number[]; onsets: number[] } | null;
  shots: Shot[];
  clips: Clip[];
}

export const defaultEdits = (): ClipEdits => ({
  style: 'program', camera: 'source', zoom: 1, zoomEnd: 1, panX: 0, panY: 0,
  flipX: false, exposure: 0, tint: null, tracks: {}, caption: '',
});

export const clipDuration = (c: Clip): number => (c.out - c.in) / c.speed;
export const programDuration = (p: Program): number => p.clips.reduce((s, c) => s + clipDuration(c), 0);

let counter = 0;
export const newId = (prefix: string): string => `${prefix}${(++counter).toString(36)}${Math.floor(Math.random() * 36 ** 4).toString(36).padStart(4, '0')}`;

// ---------------------------------------------------------------------------- serialisation

/** JSON-safe form: Float32Arrays become base64, numbers are rounded. */
export function programToJSON(p: Program): unknown {
  const r4 = (v: number) => Math.round(v * 1e4) / 1e4;
  const layer = (l: Layer) => ({
    rect: l.rect.map(r4),
    mesh: { w: l.mesh.w, h: l.mesh.h, colors: Array.from(l.mesh.colors, r4) },
    splats: { n: l.splats.n, b64: encodeF32(l.splats.data.subarray(0, l.splats.n * STRIDE)) },
    ...(l.regions?.length ? { regions: l.regions.map((r) => ({ c: r.c.map(r4), gx: r.gx.map(r4), gy: r.gy.map(r4), o: r.o.map(r4), poly: r.poly.map(r4) })) } : {}),
  });
  return {
    ...p,
    shots: p.shots.map((s) => ({
      ...s,
      cams: s.cams.map((c) => ({ t: r4(c.t), s: r4(c.s), r: r4(c.r), x: r4(c.x), y: r4(c.y) })),
      plate: layer(s.plate),
      tracks: s.tracks.map((t) => ({ ...t, keys: t.keys.map((k) => ({ ...k, x: r4(k.x), y: r4(k.y), contour: k.contour.map(r4), layer: layer(k.layer) })) })),
    })),
  };
}

export interface IRDiagnostic { path: string; message: string }

/** Validate untrusted JSON (an imported file, a vault entry) and rebuild the program. */
export function programFromJSON(json: unknown): { program: Program | null; errors: IRDiagnostic[] } {
  const errors: IRDiagnostic[] = [];
  const err = (path: string, message: string) => { errors.push({ path, message }); };
  const isObj = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v);
  const num = (v: unknown, path: string, lo = -1e9, hi = 1e9): number => {
    if (typeof v !== 'number' || !Number.isFinite(v) || v < lo || v > hi) { err(path, `expected a number in [${lo}, ${hi}]`); return lo > 0 ? lo : 0; }
    return v;
  };
  const str = (v: unknown, path: string, max = 2000): string => {
    if (typeof v !== 'string' || v.length > max) { err(path, 'expected a string'); return ''; }
    return v;
  };
  const arr = (v: unknown, path: string, max = 1e7): unknown[] => {
    if (!Array.isArray(v) || v.length > max) { err(path, 'expected an array'); return []; }
    return v;
  };
  const rgb = (v: unknown, path: string): RGB => {
    const a = arr(v, path, 3);
    return [num(a[0], path, -2, 3), num(a[1], path, -2, 3), num(a[2], path, -2, 3)];
  };
  const layer = (v: unknown, path: string): Layer => {
    const o = isObj(v) ? v : (err(path, 'expected a layer'), {});
    const rectA = arr(o.rect, `${path}.rect`, 4);
    const rect: Rect = [0, 1, 2, 3].map((i) => num(rectA[i], `${path}.rect[${i}]`, -100, 100)) as Rect;
    const m = isObj(o.mesh) ? o.mesh : (err(`${path}.mesh`, 'expected a mesh'), {});
    const mw = num(m.w, `${path}.mesh.w`, 1, 256), mh = num(m.h, `${path}.mesh.h`, 1, 256);
    const colors = arr(m.colors, `${path}.mesh.colors`, 3 * 256 * 256).map((c, i) => num(c, `${path}.mesh.colors[${i}]`, -2, 3));
    if (colors.length !== mw * mh * 3) err(`${path}.mesh.colors`, `expected ${mw * mh * 3} values`);
    const sp = isObj(o.splats) ? o.splats : (err(`${path}.splats`, 'expected splats'), {});
    const n = num(sp.n, `${path}.splats.n`, 0, 200000);
    let data: Float32Array<ArrayBufferLike> = new Float32Array(0);
    try { data = typeof sp.b64 === 'string' ? decodeF32(sp.b64) : new Float32Array(0); } catch { err(`${path}.splats.b64`, 'bad base64'); }
    if (data.length < n * STRIDE) err(`${path}.splats`, 'splat data is shorter than n');
    for (let i = 0; i < Math.min(data.length, n * STRIDE); i++) if (!Number.isFinite(data[i])) { err(`${path}.splats`, 'non-finite splat value'); break; }
    const vec3 = (v: unknown, q: string, lim: number): RGB => { const a = arr(v, q, 3); return [num(a[0], q, -lim, lim), num(a[1], q, -lim, lim), num(a[2], q, -lim, lim)]; };
    const regions = o.regions === undefined ? undefined : arr(o.regions, `${path}.regions`, 5000).map((rv, ri): Region => {
      const r = isObj(rv) ? rv : (err(`${path}.regions[${ri}]`, 'expected a region'), {});
      const q = `${path}.regions[${ri}]`;
      const oa = arr(r.o, `${q}.o`, 2);
      const poly = arr(r.poly, `${q}.poly`, 20000).map((v, i) => num(v, `${q}.poly[${i}]`, -100, 100));
      if (poly.length < 6 || poly.length % 2) err(`${q}.poly`, 'expected at least 3 points');
      return { c: vec3(r.c, `${q}.c`, 3), gx: vec3(r.gx, `${q}.gx`, 200), gy: vec3(r.gy, `${q}.gy`, 200), o: [num(oa[0], `${q}.o`, -100, 100), num(oa[1], `${q}.o`, -100, 100)], poly };
    });
    return { rect, mesh: { w: mw, h: mh, colors: Float32Array.from(colors) }, splats: { n, data: data.slice(0, n * STRIDE) }, ...(regions ? { regions } : {}) };
  };
  if (!isObj(json)) return { program: null, errors: [{ path: '', message: 'expected a JSON object' }] };
  if (json.version !== IR_VERSION) err('version', `expected "${IR_VERSION}"`);
  const src = isObj(json.source) ? json.source : (err('source', 'expected an object'), {});
  const an = isObj(json.analysis) ? json.analysis : (err('analysis', 'expected an object'), {});
  const shots = arr(json.shots, 'shots', 10000).map((sv, si): Shot => {
    const p = `shots[${si}]`;
    const s = isObj(sv) ? sv : (err(p, 'expected an object'), {});
    const st = isObj(s.stats) ? s.stats : (err(`${p}.stats`, 'expected an object'), {});
    const pair = (v: unknown, path: string): [number, number] => { const a = arr(v, path, 2); return [num(a[0], path, -100, 100), num(a[1], path, -100, 100)]; };
    const scale = st.scale === null ? null : (['ELS', 'LS', 'MS', 'MCU', 'CU'] as const).find((c) => c === st.scale) ?? (err(`${p}.stats.scale`, 'unknown scale class'), null);
    const fid = s.fidelity;
    return {
      id: str(s.id, `${p}.id`, 64),
      s0: num(s.s0, `${p}.s0`, 0, 1e6), s1: num(s.s1, `${p}.s1`, 0, 1e6),
      cams: arr(s.cams, `${p}.cams`).map((cv, ci) => {
        const c = isObj(cv) ? cv : {};
        const q = `${p}.cams[${ci}]`;
        return { t: num(c.t, `${q}.t`, 0, 1e6), s: num(c.s, `${q}.s`, 1e-3, 1e3), r: num(c.r, `${q}.r`, -10, 10), x: num(c.x, `${q}.x`, -100, 100), y: num(c.y, `${q}.y`, -100, 100) };
      }),
      plate: layer(s.plate, `${p}.plate`),
      tracks: arr(s.tracks, `${p}.tracks`, 64).map((tv, ti) => {
        const t = isObj(tv) ? tv : {};
        const q = `${p}.tracks[${ti}]`;
        return {
          id: str(t.id, `${q}.id`, 64), color: rgb(t.color, `${q}.color`), area: num(t.area, `${q}.area`, 0, 10),
          t0: num(t.t0, `${q}.t0`, 0, 1e6), t1: num(t.t1, `${q}.t1`, 0, 1e6),
          keys: arr(t.keys, `${q}.keys`, 10000).map((kv, ki) => {
            const k = isObj(kv) ? kv : {};
            const kp = `${q}.keys[${ki}]`;
            return {
              t: num(k.t, `${kp}.t`, 0, 1e6), x: num(k.x, `${kp}.x`, -100, 100), y: num(k.y, `${kp}.y`, -100, 100),
              contour: arr(k.contour, `${kp}.contour`, 4096).map((v, i) => num(v, `${kp}.contour[${i}]`, -100, 100)),
              layer: layer(k.layer, `${kp}.layer`),
            };
          }),
        };
      }),
      palette: arr(s.palette, `${p}.palette`, 16).map((pv, pi) => {
        const e = isObj(pv) ? pv : {};
        return { color: rgb(e.color, `${p}.palette[${pi}].color`), share: num(e.share, `${p}.palette[${pi}].share`, 0, 1) };
      }),
      stats: {
        luma0: num(st.luma0, `${p}.stats.luma0`, 0, 1), luma1: num(st.luma1, `${p}.stats.luma1`, 0, 1),
        focal0: pair(st.focal0, `${p}.stats.focal0`), focal1: pair(st.focal1, `${p}.stats.focal1`),
        motion0: pair(st.motion0, `${p}.stats.motion0`), motion1: pair(st.motion1, `${p}.stats.motion1`),
        scale, subject: num(st.subject, `${p}.stats.subject`, 0, 100), mass: num(st.mass, `${p}.stats.mass`, 0, 1), pan: pair(st.pan, `${p}.stats.pan`), zoom: num(st.zoom, `${p}.stats.zoom`, -100, 100),
      },
      fidelity: isObj(fid) ? { psnr: num(fid.psnr, `${p}.fidelity.psnr`, 0, 100), ssim: num(fid.ssim, `${p}.fidelity.ssim`, -1, 1), frames: num(fid.frames, `${p}.fidelity.frames`, 0, 1e5) } : null,
    };
  });
  const ids = new Set(shots.map((s) => s.id));
  const clips = arr(json.clips, 'clips', 10000).map((cv, ci): Clip => {
    const p = `clips[${ci}]`;
    const c = isObj(cv) ? cv : (err(p, 'expected an object'), {});
    const e = isObj(c.edits) ? c.edits : {};
    const d = defaultEdits();
    const tracks: Record<string, TrackEdit> = {};
    if (isObj(e.tracks))
      for (const [k, v] of Object.entries(e.tracks).slice(0, 64)) {
        if (!isObj(v)) continue;
        const q = `${p}.edits.tracks.${k}`;
        tracks[str(k, q, 64)] = {
          hidden: v.hidden === true || undefined,
          scale: v.scale === undefined ? undefined : num(v.scale, `${q}.scale`, 0.05, 20),
          dx: v.dx === undefined ? undefined : num(v.dx, `${q}.dx`, -10, 10),
          dy: v.dy === undefined ? undefined : num(v.dy, `${q}.dy`, -10, 10),
          hue: v.hue === undefined ? undefined : num(v.hue, `${q}.hue`, -360, 360),
        };
      }
    const shot = str(c.shot, `${p}.shot`, 64);
    if (!ids.has(shot)) err(`${p}.shot`, `no shot "${shot}"`);
    return {
      id: str(c.id, `${p}.id`, 64), shot,
      in: num(c.in, `${p}.in`, 0, 1e6), out: num(c.out, `${p}.out`, 0, 1e6), speed: num(c.speed, `${p}.speed`, 0.05, 20),
      edits: {
        style: typeof e.style === 'string' && /^[a-z_]{1,40}$/.test(e.style) ? e.style : d.style,
        camera: CAMERA_MODES.find((m) => m === e.camera) ?? d.camera,
        zoom: e.zoom === undefined ? 1 : num(e.zoom, `${p}.edits.zoom`, 0.2, 8),
        zoomEnd: e.zoomEnd === undefined ? 1 : num(e.zoomEnd, `${p}.edits.zoomEnd`, 0.2, 8),
        panX: e.panX === undefined ? 0 : num(e.panX, `${p}.edits.panX`, -10, 10),
        panY: e.panY === undefined ? 0 : num(e.panY, `${p}.edits.panY`, -10, 10),
        flipX: e.flipX === true,
        exposure: e.exposure === undefined ? 0 : num(e.exposure, `${p}.edits.exposure`, -8, 8),
        tint: e.tint === null || e.tint === undefined ? null : rgb(e.tint, `${p}.edits.tint`),
        tracks,
        caption: e.caption === undefined ? '' : str(e.caption, `${p}.edits.caption`, 500),
      },
    };
  });
  const audioV = json.audio;
  let audio: Program['audio'] = null;
  if (isObj(audioV)) {
    audio = {
      env: arr(audioV.env, 'audio.env', 1e6).map((v, i) => num(v, `audio.env[${i}]`, 0, 1)),
      onsets: arr(audioV.onsets, 'audio.onsets', 1e5).map((v, i) => num(v, `audio.onsets[${i}]`, 0, 1e6)),
    };
  }
  const program: Program = {
    version: IR_VERSION,
    name: str(json.name, 'name', 300),
    source: {
      name: str(src.name, 'source.name', 300), width: num(src.width, 'source.width', 1, 1e5), height: num(src.height, 'source.height', 1, 1e5),
      duration: num(src.duration, 'source.duration', 0, 1e6), hasAudio: src.hasAudio === true,
    },
    aspect: num(json.aspect, 'aspect', 0.1, 10),
    analysis: { fps: num(an.fps, 'analysis.fps', 0.1, 240), workHeight: num(an.workHeight, 'analysis.workHeight', 8, 4096), zeta: num(an.zeta, 'analysis.zeta', 0, 10), omega: num(an.omega, 'analysis.omega', 0, 1000) },
    audio, shots, clips,
  };
  for (const c of clips) {
    const s = shots.find((x) => x.id === c.shot);
    if (s && (c.in < s.s0 - 1e-3 || c.out > s.s1 + 1e-3 || c.out <= c.in)) errors.push({ path: `clips(${c.id})`, message: `range ${c.in}..${c.out} is outside shot ${s.id} (${s.s0}..${s.s1})` });
  }
  return { program: errors.length ? null : program, errors };
}

/** A deep copy that keeps typed arrays (structuredClone does too, but this is explicit about what is shared). */
export const cloneProgram = (p: Program): Program => structuredClone(p);
