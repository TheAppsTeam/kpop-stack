// The Video2PCE compiler: a video in, a program (PCE-IR 0.2) out.
//
//   1. scan     sample the video at `fps`: colour histograms, luma, global motion between samples
//   2. cuts     histogram jumps, refined by bisection to a frame
//   3. shots    per shot: camera path (chained similarities), keyframes, a clean background plate
//               (median of the warped keyframes) fitted as mesh + splats, moving objects
//               (difference to the plate) tracked with identities, each fitted as contour +
//               mesh + splats, spring-smoothed paths, statistics for montage rules, palette
//   4. verify   render the program at every keyframe and measure PSNR / SSIM against the source
//
// It reads frames only through FrameSource, so it runs in a worker with frames sent from the page,
// and in Node tests with a synthetic film.
import { applySim, IDENTITY, invertSim, type Sim } from './geom.ts';
import { colorHistogram, dilate, fromRGBA, histDistance, type Img, lumaOf, makeImg, resize } from './image.ts';
import {
  alignCyclic, blobContour, buildPlate, chainToReference, detectBlobs, detectCuts, detectOnsets, estimateMotion,
  focalPoint, type FrameSource, palette, plateInFrame, rmsEnvelope, sampleTimes, springSmooth, trackBlobs,
} from './analyze.ts';
import { defaultEdits, IR_VERSION, type CamKey, type Program, scaleClass, type Shot, type ShotStats, type Track, type TrackKey } from './ir.ts';
import { psnr, ssim } from './metrics.ts';
import { extractRegions } from './regions.ts';
import { renderShot } from './render.ts';
import { fitLayer, type Rect, type SplatSet } from './splats.ts';

export interface CompileOptions {
  name: string;
  /** Analysis samples per second, and at most this many in all. */
  fps: number;
  maxSamples: number;
  /** Height of the work images (frame heights → pixels). */
  workHeight: number;
  /** Keyframes per second of a shot (plates and objects are fitted there), at most maxKeys a shot. */
  keysPerSecond: number;
  maxKeys: number;
  /** Splat budget of a frame-sized plate (scaled by the plate's area, at most twice) and Adam steps. */
  plateSplats: number;
  plateIters: number;
  /** Mesh control points per frame height of a plate. */
  meshDensity: number;
  objectSplats: number;
  objectIters: number;
  maxTracks: number;
  /** Contour points of a small object (larger ones get more, up to 128). */
  contourPoints: number;
  /** Smallest object (fraction of the frame). */
  minObjectArea: number;
  /** Spring that smooths object paths (zeta 0.86, omega 10.5 rad/s: solved exactly, so it is stable). */
  zeta: number;
  omega: number;
  refineCuts: boolean;
  /** Flat regions (polygons) under the plate's mesh and splats: sharp edges for graphics and walls. */
  regions: boolean;
  /** Measure PSNR / SSIM of the program at every keyframe. */
  verify: boolean;
  /** Mono PCM of the soundtrack, for the envelope and onsets (tempo rule, beat-snapped cuts). */
  audio: { pcm: Float32Array; sampleRate: number } | null;
  onProgress: ((p: CompileProgress) => void) | null;
  signal: AbortSignal | null;
}

export interface CompileProgress { stage: 'scan' | 'cuts' | 'shot' | 'done'; done: number; total: number; message: string }

export const COMPILE_DEFAULTS: CompileOptions = {
  name: 'video', fps: 6, maxSamples: 360, workHeight: 180, keysPerSecond: 4, maxKeys: 14,
  plateSplats: 700, plateIters: 30, meshDensity: 8, objectSplats: 48, objectIters: 15, maxTracks: 4,
  contourPoints: 32, minObjectArea: 0.0015, zeta: 0.86, omega: 10.5, refineCuts: true, regions: true, verify: true,
  audio: null, onProgress: null, signal: null,
};

const yieldNow = () => new Promise<void>((r) => setTimeout(r, 0));

interface Scan { times: number[]; hists: Float32Array[]; luma: number[]; focal: [number, number][]; pair: Sim[] }

export async function compileVideo(src: FrameSource, options: Partial<CompileOptions> = {}): Promise<Program> {
  const o: CompileOptions = { ...COMPILE_DEFAULTS, ...options };
  const check = () => { if (o.signal?.aborted) throw new DOMException('compilation cancelled', 'AbortError'); };
  const progress = (stage: CompileProgress['stage'], done: number, total: number, message: string) => o.onProgress?.({ stage, done, total, message });
  const aspect = src.width / src.height;
  const H = Math.round(o.workHeight), W = Math.max(8, Math.round(H * aspect));
  const grab = async (t: number): Promise<Img> => fromRGBA(await src.frame(t, W, H), W, H);

  // ---- 1. scan
  const times = sampleTimes(src.duration, o.fps, o.maxSamples);
  const scan: Scan = { times, hists: [], luma: [], focal: [], pair: [] };
  let prev: Img | null = null;
  for (let i = 0; i < times.length; i++) {
    check();
    const rgb = await grab(times[i]);
    const L = lumaOf(rgb);
    scan.hists.push(colorHistogram(rgb));
    let s = 0;
    for (let p = 0; p < L.data.length; p++) s += L.data[p];
    scan.luma.push(s / L.data.length);
    scan.focal.push(focalPoint(resize(L, Math.max(8, W >> 1), Math.max(8, H >> 1))));
    scan.pair.push(prev ? estimateMotion(prev, L).m : { ...IDENTITY });
    prev = L;
    progress('scan', i + 1, times.length, `scanning ${times[i].toFixed(1)} s`);
  }

  // ---- 2. cuts
  const cutIdx = detectCuts(scan.hists, times);
  const cutTimes: number[] = [];
  for (let c = 0; c < cutIdx.length; c++) {
    check();
    const i = cutIdx[c];
    let a = times[i - 1], b = times[i];
    if (o.refineCuts) {
      const ha = scan.hists[i - 1], hb = scan.hists[i];
      for (let it = 0; it < 6 && b - a > 1 / 120; it++) {
        const m = (a + b) / 2;
        const hm = colorHistogram(await grab(m));
        if (histDistance(hm, ha) <= histDistance(hm, hb)) a = m; else b = m;
      }
    }
    // Bisection stops below a third of a 30 fps frame: a millisecond is finer than that.
    const tc = Math.round(((a + b) / 2) * 1000) / 1000;
    cutTimes.push(tc);
    progress('cuts', c + 1, cutIdx.length, `cut at ${tc.toFixed(2)} s`);
  }
  const bounds = [0, ...cutTimes, src.duration];

  // ---- 3. shots
  const shots: Shot[] = [];
  const nShots = bounds.length - 1;
  for (let j = 0; j < nShots; j++) {
    check();
    progress('shot', j, nShots, `shot ${j + 1}/${nShots}: camera and plate`);
    const shot = await compileShot(`s${j + 1}`, bounds[j], bounds[j + 1], scan, grab, W, H, aspect, o, (m) => progress('shot', j, nShots, `shot ${j + 1}/${nShots}: ${m}`));
    shots.push(shot);
  }

  // ---- audio
  let audio: Program['audio'] = null;
  if (o.audio && o.audio.pcm.length) {
    const env = rmsEnvelope(o.audio.pcm, o.audio.sampleRate, 0.01);
    audio = { env: Array.from(env, (v) => Math.round(v * 1000) / 1000), onsets: detectOnsets(env, 0.01).map((t) => Math.round(t * 1000) / 1000) };
  }
  progress('done', nShots, nShots, 'done');
  return {
    version: IR_VERSION,
    name: o.name,
    source: { name: o.name, width: src.width, height: src.height, duration: src.duration, hasAudio: !!audio },
    aspect,
    analysis: { fps: o.fps, workHeight: H, zeta: o.zeta, omega: o.omega },
    audio,
    shots,
    clips: shots.map((s, i) => ({ id: `c${i + 1}`, shot: s.id, in: s.s0, out: s.s1, speed: 1, edits: defaultEdits() })),
  };
}

async function compileShot(
  id: string, s0: number, s1: number, scan: Scan, grab: (t: number) => Promise<Img>,
  W: number, H: number, aspect: number, o: CompileOptions, say: (m: string) => void,
): Promise<Shot> {
  const idx: number[] = [];
  scan.times.forEach((t, i) => { if (t >= s0 && t < s1) idx.push(i); });
  if (!idx.length) {
    // A shot shorter than the sampling step: use its middle.
    idx.push(scan.times.reduce((best, t, i) => (Math.abs(t - (s0 + s1) / 2) < Math.abs(scan.times[best] - (s0 + s1) / 2) ? i : best), 0));
  }
  const m = idx.length;
  const times = idx.map((i) => Math.min(s1, Math.max(s0, scan.times[i])));

  // Camera: chain the pairwise motions inside the shot to the middle sample.
  const pair = idx.map((gi, k) => (k === 0 ? { ...IDENTITY } : scan.pair[gi]));
  const toRef = chainToReference(pair, m >> 1);
  const cams: CamKey[] = toRef.map((r, k) => ({ t: times[k], ...invertSim(r) }));

  // Footprint of every sample in the reference frame.
  let ex0 = Infinity, ey0 = Infinity, ex1 = -Infinity, ey1 = -Infinity;
  for (const r of toRef)
    for (const [cx, cy] of [[0, 0], [aspect, 0], [0, 1], [aspect, 1]]) {
      const [x, y] = applySim(r, cx, cy);
      ex0 = Math.min(ex0, x); ey0 = Math.min(ey0, y); ex1 = Math.max(ex1, x); ey1 = Math.max(ey1, y);
    }
  // On the work pixel grid: with a still camera the plate's pixels are the frames' own pixels, not
  // resampled between them (a half-pixel blur of fine texture would show up as false objects).
  const lo = (v: number) => Math.floor(v * H) / H, hi = (v: number) => Math.ceil(v * H) / H;
  const extent: Rect = [lo(Math.max(-aspect, ex0) - 0.02), lo(Math.max(-1, ey0) - 0.02), hi(Math.min(2 * aspect, ex1) + 0.02), hi(Math.min(2, ey1) + 0.02)];

  // Keyframes: evenly spread samples, first and last included.
  const K = Math.min(m, Math.max(2, Math.min(o.maxKeys, Math.ceil((s1 - s0) * o.keysPerSecond) + 1)));
  const keyLocal = [...new Set(Array.from({ length: K }, (_, j) => (K === 1 ? 0 : Math.round((j * (m - 1)) / (K - 1)))))];
  const keyImgs: Img[] = [];
  for (const k of keyLocal) keyImgs.push(await grab(times[k]));
  const keyRef = keyLocal.map((k) => toRef[k]);
  const keyTimes = keyLocal.map((k) => times[k]);
  await yieldNow();

  // Plate: median of the warped keyframes, then fitted as mesh + splats.
  const raw = buildPlate(keyImgs, keyRef, extent, H);
  const rect = raw.rect;
  const areaRatio = ((rect[2] - rect[0]) * (rect[3] - rect[1])) / aspect;
  const weight = new Float32Array(raw.img.w * raw.img.h);
  for (let p = 0; p < weight.length; p++) weight[p] = raw.coverage[p] ? 1 : 0.15;
  say('fitting the plate');
  // Structure first: flat regions keep hard edges; mesh and splats fit what they leave.
  const pview = { ox: rect[0], oy: rect[1], k: raw.k };
  const regions = o.regions ? extractRegions(raw.img, pview) : [];
  const plateFit = fitLayer(raw.img, {
    view: { ox: rect[0], oy: rect[1], k: raw.k }, rect,
    meshW: Math.max(3, Math.round((rect[2] - rect[0]) * o.meshDensity) + 1),
    meshH: Math.max(3, Math.round((rect[3] - rect[1]) * o.meshDensity) + 1),
    splats: Math.round(o.plateSplats * Math.min(2, Math.max(0.5, areaRatio))), iters: o.plateIters, weight, regions,
  });
  await yieldNow();

  // Objects: what differs from the plate, tracked across keyframes.
  say('finding objects');
  const perKey = keyImgs.map((im, j) => detectBlobs(im, plateInFrame(raw, keyRef[j], W, H), { minArea: o.minObjectArea }).blobs);
  // A track must last (3 keyframes, fewer in a short shot) and move against the plate: a difference
  // that stays put is a plate error (the median keeps anything present in most keyframes).
  const minPoints = Math.min(3, keyLocal.length);
  const rawTracks = trackBlobs(perKey, keyRef, keyTimes, 2)
    .filter((t) => {
      if (t.points.length < minPoints) return false;
      let len = 0;
      for (let q = 1; q < t.points.length; q++) len += Math.hypot(t.points[q].ref[0] - t.points[q - 1].ref[0], t.points[q].ref[1] - t.points[q - 1].ref[1]);
      return len >= 0.04;
    })
    .map((t) => ({ t, mass: t.points.reduce((s, p) => s + p.blob.area, 0) }))
    .sort((a, b) => b.mass - a.mass)
    .slice(0, o.maxTracks)
    .map((e) => e.t);
  const tracks: Track[] = [];
  const massPerKey = new Float64Array(keyLocal.length);
  for (let ti = 0; ti < rawTracks.length; ti++) {
    say(`fitting object ${ti + 1}/${rawTracks.length}`);
    const rt = rawTracks[ti];
    // Spring-smoothed path in reference coordinates (camera motion removed), back to frames.
    const pts = rt.points;
    const pt = pts.map((p) => keyTimes[p.key]);
    // The spring removes measurement jitter only: its correction is limited to a pixel and a half,
    // so a real fast move (a bounce between keyframes) is not rounded off.
    const eps = 1.5 / H;
    const jitterOnly = (raw: number[], sm: number[]) => sm.map((v, i) => raw[i] + Math.max(-eps, Math.min(eps, v - raw[i])));
    const rx = pts.map((p) => p.ref[0]), ry = pts.map((p) => p.ref[1]);
    const sx = jitterOnly(rx, springSmooth(pt, rx, o.zeta, o.omega));
    const sy = jitterOnly(ry, springSmooth(pt, ry, o.zeta, o.omega));
    const keys: TrackKey[] = [];
    // Contour detail grows with the object (every key of a track has the same count, so keys blend).
    const maxArea = Math.max(...pts.map((p) => p.blob.comp.area));
    const nPts = Math.max(o.contourPoints, Math.min(128, 8 * Math.round((1.84 * Math.sqrt(maxArea)) / 8)));
    let prevContour: number[] | null = null;
    let warm: SplatSet | undefined;
    for (let q = 0; q < pts.length; q++) {
      const { blob: b, key: j } = pts[q];
      massPerKey[j] += b.area;
      let contour = blobContour(b, W, H, nPts);
      if (prevContour) contour = alignCyclic(prevContour, contour);
      prevContour = contour;
      // Appearance in coordinates relative to the measured centroid, from a crop of the keyframe.
      const c = b.comp, im = keyImgs[j];
      const x0 = Math.max(0, c.x0 - 2), y0 = Math.max(0, c.y0 - 2), x1 = Math.min(W - 1, c.x1 + 2), y1 = Math.min(H - 1, c.y1 + 2);
      const cw = x1 - x0 + 1, ch = y1 - y0 + 1;
      const crop = makeImg(cw, ch, 3), wt = new Float32Array(cw * ch);
      const dm = dilate(b.mask, W, H);
      for (let y = 0; y < ch; y++)
        for (let x = 0; x < cw; x++) {
          const p = (y0 + y) * W + x0 + x, d = y * cw + x;
          crop.data[d * 3] = im.data[p * 3]; crop.data[d * 3 + 1] = im.data[p * 3 + 1]; crop.data[d * 3 + 2] = im.data[p * 3 + 2];
          wt[d] = dm[p] ? 1 : 0;
        }
      const lrect: Rect = [x0 / H - b.x, y0 / H - b.y, (x1 + 1) / H - b.x, (y1 + 1) / H - b.y];
      const fit = fitLayer(crop, { view: { ox: lrect[0], oy: lrect[1], k: H }, rect: lrect, meshW: 3, meshH: 3, splats: o.objectSplats, iters: o.objectIters, warm, weight: wt });
      warm = fit.splats;
      const [fx, fy] = applySim(invertSim(keyRef[j]), sx[q], sy[q]);
      keys.push({ t: keyTimes[j], x: fx, y: fy, contour, layer: { rect: lrect, mesh: fit.mesh, splats: fit.splats } });
    }
    const first = pts[0].key, last = pts[pts.length - 1].key;
    const col = [0, 1, 2].map((ch) => pts.reduce((s, p) => s + p.blob.color[ch], 0) / pts.length) as [number, number, number];
    tracks.push({
      id: `t${ti + 1}`, color: col, area: pts.reduce((s, p) => s + p.blob.area, 0) / pts.length,
      t0: first === 0 ? s0 : keyTimes[first], t1: last === keyLocal.length - 1 ? s1 : keyTimes[last], keys,
    });
    await yieldNow();
  }

  // Statistics for the montage rules.
  const main = tracks[0];
  const vel = (a: TrackKey, b: TrackKey): [number, number] => { const dt = b.t - a.t || 1; return [(b.x - a.x) / dt, (b.y - a.y) / dt]; };
  let subject = 0;
  if (main) {
    for (const k of main.keys) {
      let lo = Infinity, hi = -Infinity;
      for (let i = 1; i < k.contour.length; i += 2) { lo = Math.min(lo, k.contour[i]); hi = Math.max(hi, k.contour[i]); }
      subject += (hi - lo) / main.keys.length;
    }
  }
  const centre = (r: Sim) => applySim(r, aspect / 2, 0.5);
  const dt = times[m - 1] - times[0];
  const [c0x, c0y] = centre(toRef[0]), [c1x, c1y] = centre(toRef[m - 1]);
  const stats: ShotStats = {
    luma0: scan.luma[idx[0]], luma1: scan.luma[idx[m - 1]],
    focal0: scan.focal[idx[0]], focal1: scan.focal[idx[m - 1]],
    motion0: main && main.keys.length > 1 ? vel(main.keys[0], main.keys[1]) : [0, 0],
    motion1: main && main.keys.length > 1 ? vel(main.keys[main.keys.length - 2], main.keys[main.keys.length - 1]) : [0, 0],
    scale: scaleClass(subject), subject,
    mass: Math.min(1, Math.max(0, ...massPerKey)),
    pan: dt > 0 ? [(c1x - c0x) / dt, (c1y - c0y) / dt] : [0, 0],
    zoom: dt > 0 ? (Math.log(cams[m - 1].s) - Math.log(cams[0].s)) / dt : 0,
  };

  // Palette of what the shot shows (keyframes, subsampled).
  const samples: number[] = [];
  for (const im of keyImgs.slice(0, 6))
    for (let y = 1; y < im.h; y += 4) for (let x = 1; x < im.w; x += 4) { const p = (y * im.w + x) * 3; samples.push(im.data[p], im.data[p + 1], im.data[p + 2]); }
  const pal = palette(Float32Array.from(samples), 5).map((e) => ({ color: e.color.map((v) => Math.round(v * 1000) / 1000) as [number, number, number], share: Math.round(e.share * 1000) / 1000 }));

  const plate = regions.length ? { rect, mesh: plateFit.mesh, splats: plateFit.splats, regions } : { rect, mesh: plateFit.mesh, splats: plateFit.splats };
  const shot: Shot = { id, s0, s1, cams, plate, tracks, palette: pal, stats, fidelity: null };

  // Verify: render the program at the keyframes and compare with the source.
  if (o.verify) {
    say('measuring fidelity');
    let ps = 0, ss = 0;
    const ed = defaultEdits();
    for (let j = 0; j < keyImgs.length; j++) {
      const r = renderShot(shot, keyTimes[j], ed, W, H, aspect).img;
      ps += psnr(r, keyImgs[j]);
      ss += ssim(r, keyImgs[j]);
    }
    shot.fidelity = { psnr: Math.round((ps / keyImgs.length) * 100) / 100, ssim: Math.round((ss / keyImgs.length) * 1000) / 1000, frames: keyImgs.length };
  }
  return shot;
}
