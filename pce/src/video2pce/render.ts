// The Video2PCE renderer: a frame from the program alone. It never sees the source video, so
// what it draws is exactly what the program (PCE-IR) says: a plate warped by the camera, object
// layers inside their contours, and the edits of the clip. Deterministic: the same program and
// time give the same pixels, in the browser, a worker or Node.
import { fillPolygon, type Sim } from './geom.ts';
import { type Img, makeImg, sampleBilinear } from './image.ts';
import { type CamKey, type Clip, type ClipEdits, clipDuration, defaultEdits, type Layer, type Program, type RGB, type Shot, type Track, type TrackKey } from './ir.ts';
import { locate } from './timeline.ts';
import { renderRegions } from './regions.ts';
import { addSplats, lerpSplats, renderMesh, type View } from './splats.ts';
import { springSmooth } from './analyze.ts';

// ---------------------------------------------------------------------------------- affine

/** 2×3 affine map: x' = a x + c y + e, y' = b x + d y + f (canvas order). */
export interface Aff { a: number; b: number; c: number; d: number; e: number; f: number }
export const affFromSim = (m: Sim): Aff => {
  const c = Math.cos(m.r) * m.s, s = Math.sin(m.r) * m.s;
  return { a: c, b: s, c: -s, d: c, e: m.x, f: m.y };
};
/** A ∘ B (B first). */
export const affMul = (A: Aff, B: Aff): Aff => ({
  a: A.a * B.a + A.c * B.b, b: A.b * B.a + A.d * B.b,
  c: A.a * B.c + A.c * B.d, d: A.b * B.c + A.d * B.d,
  e: A.a * B.e + A.c * B.f + A.e, f: A.b * B.e + A.d * B.f + A.f,
});
export const affInv = (A: Aff): Aff => {
  const det = A.a * A.d - A.b * A.c || 1e-12;
  const a = A.d / det, b = -A.b / det, c = -A.c / det, d = A.a / det;
  return { a, b, c, d, e: -(a * A.e + c * A.f), f: -(b * A.e + d * A.f) };
};
export const affApply = (A: Aff, x: number, y: number): [number, number] => [A.a * x + A.c * y + A.e, A.b * x + A.d * y + A.f];
const affScale = (A: Aff) => Math.sqrt(Math.abs(A.a * A.d - A.b * A.c));

// ---------------------------------------------------------------------------------- camera

function camToSim(c: CamKey): Sim { return { s: c.s, r: c.r, x: c.x, y: c.y }; }

/** The shot's camera at source time s: plate (reference) → frame coordinates. */
export function cameraAt(cams: CamKey[], s: number): Sim {
  if (!cams.length) return { s: 1, r: 0, x: 0, y: 0 };
  if (s <= cams[0].t) return camToSim(cams[0]);
  if (s >= cams[cams.length - 1].t) return camToSim(cams[cams.length - 1]);
  let lo = 0, hi = cams.length - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (cams[m].t <= s) lo = m; else hi = m; }
  const A = cams[lo], B = cams[hi], t = (s - A.t) / (B.t - A.t || 1);
  return { s: Math.exp(Math.log(A.s) + (Math.log(B.s) - Math.log(A.s)) * t), r: A.r + (B.r - A.r) * t, x: A.x + (B.x - A.x) * t, y: A.y + (B.y - A.y) * t };
}

const smoothCache = new WeakMap<Shot, CamKey[]>();
/** A heavily smoothed camera path: the "smooth" camera mode (stabilised, but follows the move). */
export function smoothCams(shot: Shot): CamKey[] {
  let c = smoothCache.get(shot);
  if (c) return c;
  const t = shot.cams.map((k) => k.t);
  const pick = (f: (k: CamKey) => number) => springSmooth(t, shot.cams.map(f), 1, 2.2);
  const ls = pick((k) => Math.log(k.s)), r = pick((k) => k.r), x = pick((k) => k.x), y = pick((k) => k.y);
  c = shot.cams.map((k, i) => ({ t: k.t, s: Math.exp(ls[i]), r: r[i], x: x[i], y: y[i] }));
  smoothCache.set(shot, c);
  return c;
}

// ---------------------------------------------------------------------------------- tracks

export interface TrackState { x: number; y: number; contour: number[]; layer: Layer }

/** A track at source time s (null when the object is off screen). */
export function trackAt(track: Track, s: number): TrackState | null {
  const keys = track.keys;
  if (!keys.length || s < track.t0 - 1e-6 || s > track.t1 + 1e-6) return null;
  if (s <= keys[0].t) return keyState(keys[0]);
  if (s >= keys[keys.length - 1].t) return keyState(keys[keys.length - 1]);
  let i = 0;
  while (i < keys.length - 2 && keys[i + 1].t <= s) i++;
  const A = keys[i], B = keys[i + 1], t = (s - A.t) / (B.t - A.t || 1);
  const contour = A.contour.map((v, j) => v + ((B.contour[j] ?? v) - v) * t);
  const la = A.layer, lb = B.layer;
  const sameMesh = la.mesh.w === lb.mesh.w && la.mesh.h === lb.mesh.h;
  const layer: Layer = {
    rect: la.rect.map((v, j) => v + (lb.rect[j] - v) * t) as Layer['rect'],
    mesh: sameMesh ? { w: la.mesh.w, h: la.mesh.h, colors: la.mesh.colors.map((v, j) => v + (lb.mesh.colors[j] - v) * t) } : (t < 0.5 ? la : lb).mesh,
    splats: la.splats.n === lb.splats.n ? lerpSplats(la.splats, lb.splats, t) : (t < 0.5 ? la : lb).splats,
  };
  return { x: A.x + (B.x - A.x) * t, y: A.y + (B.y - A.y) * t, contour, layer };
}
const keyState = (k: TrackKey): TrackState => ({ x: k.x, y: k.y, contour: k.contour, layer: k.layer });

// ---------------------------------------------------------------------------------- frames

export type LayerView = 'final' | 'bg' | 'fg';

export interface ObjectOnScreen {
  id: string;
  /** Contour in output pixels. */
  poly: number[];
  cx: number; cy: number;
  color: RGB;
  /** Area as a fraction of the output frame. */
  area: number;
}

export interface FrameInfo {
  clip: Clip | null;
  clipIndex: number;
  shot: Shot | null;
  /** Source time and position in the clip (0..1). */
  s: number; u: number;
  /** Program time where the clip starts. */
  clipStart: number;
  objects: ObjectOnScreen[];
  /** Output units (frame heights) → output pixels scale, and plate → output map. */
  plateToOut: Aff | null;
}

export interface ShotRenderOptions {
  view?: LayerView;
  /** Source time the "locked" camera holds (the middle of the clip by default). */
  lockT?: number;
  /** Position in the clip (0..1) for zoom ramps. */
  u?: number;
}

/** Draw a layer into an image through view: the mesh, the flat regions over it, then the splats. */
export function renderLayer(layer: Layer, out: Img, view: View): void {
  renderMesh(layer.mesh, layer.rect, out, view);
  if (layer.regions?.length) renderRegions(layer.regions, out, view);
  addSplats(layer.splats, out, view);
}

const plateCache = new WeakMap<Layer, Map<number, Img>>();

/** The plate rendered at k pixels per unit (cached per layer and resolution). */
export function plateImage(layer: Layer, k: number): Img {
  let m = plateCache.get(layer);
  if (!m) { m = new Map(); plateCache.set(layer, m); }
  let im = m.get(k);
  if (im) return im;
  const [x0, y0, x1, y1] = layer.rect;
  im = makeImg(Math.max(2, Math.ceil((x1 - x0) * k)), Math.max(2, Math.ceil((y1 - y0) * k)), 3);
  renderLayer(layer, im, { ox: x0, oy: y0, k });
  if (m.size > 3) m.delete(m.keys().next().value!);
  m.set(k, im);
  return im;
}

/** Hue rotation about the grey axis (degrees). */
function hueMatrix(deg: number): number[] | null {
  if (!deg) return null;
  const a = (deg * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a), k = 1 / Math.sqrt(3), t = (1 - c) / 3;
  return [c + t, t - k * s, t + k * s, t + k * s, c + t, t - k * s, t - k * s, t + k * s, c + t];
}

/**
 * Render one shot at source time s with clip edits into a w×h image of the program's aspect.
 * This is the whole picture pipeline; the timeline only chooses the shot, s and the edits.
 */
export function renderShot(shot: Shot, s: number, edits: ClipEdits, w: number, h: number, aspect: number, opts: ShotRenderOptions = {}): { img: Img; objects: ObjectOnScreen[]; plateToOut: Aff } {
  const view = opts.view ?? 'final';
  const u = opts.u ?? 0;
  const img = makeImg(w, h, 3);
  // Output pixels ↔ output units (frame heights); a different output aspect is letterboxed.
  const ox = (w / h - aspect) / 2;
  const pxFromUnits: Aff = { a: h, b: 0, c: 0, d: h, e: ox * h, f: 0 };
  // V: frame → output units (zoom about the centre, pan, mirror).
  const zoom = Math.exp(Math.log(edits.zoom) + (Math.log(edits.zoomEnd) - Math.log(edits.zoom)) * u);
  const cx = aspect / 2, cy = 0.5;
  let V: Aff = { a: zoom, b: 0, c: 0, d: zoom, e: cx - zoom * cx + edits.panX, f: cy - zoom * cy + edits.panY };
  if (edits.flipX) V = affMul({ a: -1, b: 0, c: 0, d: 1, e: aspect, f: 0 }, V);
  const Cs = affFromSim(cameraAt(shot.cams, s));
  const Cr = edits.camera === 'locked' ? affFromSim(cameraAt(shot.cams, opts.lockT ?? (shot.s0 + shot.s1) / 2))
    : edits.camera === 'smooth' ? affFromSim(cameraAt(smoothCams(shot), s)) : Cs;
  const plateToOut = affMul(pxFromUnits, affMul(V, Cr)); // plate units → output pixels

  // ---- background
  if (view === 'fg') {
    const sq = Math.max(6, Math.round(h / 24));
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const v = ((((x / sq) | 0) + ((y / sq) | 0)) & 1) ? 0.16 : 0.1;
        const o = (y * w + x) * 3;
        img.data[o] = v; img.data[o + 1] = v + 0.01; img.data[o + 2] = v + 0.03;
      }
  } else {
    // Plate resolution: what the output needs, in steps of 2^(1/4) so a zoom reuses cached plates.
    const need = Math.min(2 * h, Math.max(16, affScale(plateToOut)));
    const k = Math.pow(2, Math.ceil(Math.log2(need) * 4) / 4);
    const pim = plateImage(shot.plate, k);
    const [rx, ry] = shot.plate.rect;
    // output pixel centre → plate pixel: P = scale(k)·(q − r0), q = plateToOut⁻¹(px)
    const toPlate = affMul({ a: k, b: 0, c: 0, d: k, e: -rx * k, f: -ry * k }, affInv(plateToOut));
    const px = [0, 0, 0];
    for (let y = 0; y < h; y++) {
      let [X, Y] = affApply(toPlate, 0.5, y + 0.5);
      for (let x = 0; x < w; x++) {
        sampleBilinear(pim, X, Y, px);
        const o = (y * w + x) * 3;
        img.data[o] = px[0]; img.data[o + 1] = px[1]; img.data[o + 2] = px[2];
        X += toPlate.a; Y += toPlate.b;
      }
    }
  }

  // ---- objects (largest last, on top)
  const objects: ObjectOnScreen[] = [];
  if (view !== 'bg') {
    const toRef = affInv(Cs);
    for (let ti = shot.tracks.length - 1; ti >= 0; ti--) {
      const track = shot.tracks[ti];
      const te = edits.tracks[track.id] ?? {};
      if (te.hidden) continue;
      const st = trackAt(track, s);
      if (!st) continue;
      const sc = te.scale ?? 1;
      // Edit E (in frame space): scale about the centroid, then offset.
      const E: Aff = { a: sc, b: 0, c: 0, d: sc, e: st.x - sc * st.x + (te.dx ?? 0), f: st.y - sc * st.y + (te.dy ?? 0) };
      // local (offset from the centroid) → output pixels
      const F = affMul(pxFromUnits, affMul(V, affMul(Cr, affMul(toRef, affMul(E, { a: 1, b: 0, c: 0, d: 1, e: st.x, f: st.y })))));
      const n = st.contour.length / 2;
      const poly: number[] = [];
      let bx0 = Infinity, by0 = Infinity, bx1 = -Infinity, by1 = -Infinity;
      for (let i = 0; i < n; i++) {
        const [X, Y] = affApply(F, st.contour[2 * i], st.contour[2 * i + 1]);
        poly.push(X, Y);
        bx0 = Math.min(bx0, X); by0 = Math.min(by0, Y); bx1 = Math.max(bx1, X); by1 = Math.max(by1, Y);
      }
      const x0 = Math.max(0, Math.floor(bx0) - 1), y0 = Math.max(0, Math.floor(by0) - 1);
      const x1 = Math.min(w - 1, Math.ceil(bx1) + 1), y1 = Math.min(h - 1, Math.ceil(by1) + 1);
      const [ocx, ocy] = affApply(F, 0, 0);
      if (x0 > x1 || y0 > y1) continue;
      const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
      const cov = new Float32Array(bw * bh);
      fillPolygon(poly.map((v, i) => v - (i % 2 ? y0 : x0)), bw, bh, cov);
      let area = 0;
      for (let i = 0; i < cov.length; i++) area += cov[i];
      objects.push({ id: track.id, poly, cx: ocx, cy: ocy, color: track.color, area: area / (w * h) });
      // Appearance: render the layer in local coordinates at the output's resolution, then sample it.
      const kl = Math.max(4, affScale(F));
      const [lx0, ly0, lx1, ly1] = st.layer.rect;
      const local = makeImg(Math.max(2, Math.ceil((lx1 - lx0) * kl)), Math.max(2, Math.ceil((ly1 - ly0) * kl)), 3);
      renderLayer(st.layer, local, { ox: lx0, oy: ly0, k: kl });
      const toLocal = affMul({ a: kl, b: 0, c: 0, d: kl, e: -lx0 * kl, f: -ly0 * kl }, affInv(F));
      const hm = hueMatrix(te.hue ?? 0);
      const px = [0, 0, 0];
      for (let y = y0; y <= y1; y++)
        for (let x = x0; x <= x1; x++) {
          const a = cov[(y - y0) * bw + (x - x0)];
          if (a <= 0) continue;
          const [X, Y] = affApply(toLocal, x + 0.5, y + 0.5);
          sampleBilinear(local, X, Y, px);
          let r = px[0], g = px[1], b = px[2];
          if (hm) { const r2 = hm[0] * r + hm[1] * g + hm[2] * b, g2 = hm[3] * r + hm[4] * g + hm[5] * b, b2 = hm[6] * r + hm[7] * g + hm[8] * b; r = r2; g = g2; b = b2; }
          const o = (y * w + x) * 3;
          img.data[o] += (r - img.data[o]) * a; img.data[o + 1] += (g - img.data[o + 1]) * a; img.data[o + 2] += (b - img.data[o + 2]) * a;
        }
    }
    objects.reverse();
  }

  // ---- grade
  const gain = Math.pow(2, edits.exposure);
  const tint = edits.tint ?? [1, 1, 1];
  const n3 = w * h * 3;
  for (let i = 0; i < n3; i++) img.data[i] = Math.max(0, Math.min(1, img.data[i] * gain * tint[i % 3]));
  return { img, objects, plateToOut };
}

// --------------------------------------------------------------------------------- program

/** Render the program at time t: the timeline picks the clip, renderShot draws it. */
export function renderProgram(program: Program, t: number, w: number, h: number, opts: { view?: LayerView; quantize?: number } = {}): { img: Img; info: FrameInfo } {
  const loc = locate(program, t);
  const shot = loc ? program.shots.find((s) => s.id === loc.clip.shot) ?? null : null;
  if (!loc || !shot) {
    return { img: makeImg(w, h, 3), info: { clip: null, clipIndex: -1, shot: null, s: 0, u: 0, clipStart: 0, objects: [], plateToOut: null } };
  }
  let { s, u } = loc;
  // Styles drawn "on twos" (8–12 fps) hold each picture: quantise time inside the clip.
  if (opts.quantize && opts.quantize > 0) {
    const local = (t - loc.clipStart);
    const q = Math.floor(local * opts.quantize) / opts.quantize;
    s = loc.clip.in + q * loc.clip.speed;
    u = clipDuration(loc.clip) > 0 ? q / clipDuration(loc.clip) : 0;
  }
  const edits = loc.clip.edits ?? defaultEdits();
  const r = renderShot(shot, s, edits, w, h, program.aspect, { view: opts.view, u, lockT: (loc.clip.in + loc.clip.out) / 2 });
  return { img: r.img, info: { clip: loc.clip, clipIndex: loc.index, shot, s, u, clipStart: loc.clipStart, objects: r.objects, plateToOut: r.plateToOut } };
}
