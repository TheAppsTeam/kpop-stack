// A synthetic test film with known ground truth: four shots, three hard cuts, a car crossing a
// skyline, two balls passing each other, a bouncing ball over colour bars and a panorama with a
// camera pan and a slow zoom. Tests compile it and compare the program with the truth; the
// studio offers it as a demo clip. Pure and deterministic: the same (t, w, h) gives the same bytes.
import type { FrameSource } from './analyze.ts';

export const SYNTH_ASPECT = 16 / 9;
export const SYNTH_DURATION = 12;
export const SYNTH_FPS = 30;

/** What the film contains, in frame heights and seconds. */
export const SYNTH_TRUTH = {
  cuts: [3.0, 6.2, 9.2],
  /** Centre of the car's body (shot 1). */
  car: (t: number): [number, number] => [0.25 + 0.42 * t, 0.79],
  carHeight: 0.21,
  /** Centres of the cyan ball (moving right) and the magenta ball (moving left) in shot 2. */
  balls: (t: number): [[number, number], [number, number]] => {
    const u = t - 3.0;
    return [[0.2 + 0.42 * u, 0.33], [1.58 - 0.42 * u, 0.68]];
  },
  ballRadius: 0.085,
  /** The bouncing ball of shot 3. */
  bounce: (t: number): [number, number] => {
    const u = t - 6.2;
    return [0.3 + 0.36 * u, 0.8 - 0.5 * Math.abs(Math.sin((Math.PI * u) / 1.2))];
  },
  /** Shot 4: the camera pans right at `pan` panorama units per second and zooms in. */
  pan: 0.3,
  zoomAt: (t: number): number => 1 + 0.04 * (t - 9.2),
  /** Clicks of the soundtrack (onsets): a beat every 0.5 s plus a hit on every cut. */
  clicks: [...Array.from({ length: 24 }, (_, i) => 0.25 + 0.5 * i), 3.0, 6.2, 9.2].sort((a, b) => a - b),
};

const hash = (a: number, b = 0, c = 0): number => {
  let h = Math.imul(a | 0, 0x27d4eb2d) ^ Math.imul(b | 0, 0x165667b1) ^ Math.imul(c | 0, 0x9e3779b9);
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
};

type RGB3 = [number, number, number];
const mix = (a: RGB3, b: RGB3, t: number): RGB3 => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

function skyline(t: number, u: number, v: number): RGB3 {
  // Car first (it is in front).
  const [cx, cy] = SYNTH_TRUTH.car(t);
  for (const wx of [cx - 0.1, cx + 0.1]) if (Math.hypot(u - wx, v - (cy + 0.055)) < 0.035) return [0.05, 0.05, 0.06];
  if (u > cx - 0.17 && u < cx + 0.17 && v > cy - 0.05 && v < cy + 0.05) return [0.86, 0.12, 0.1];
  if (u > cx - 0.09 && u < cx + 0.07 && v > cy - 0.11 && v <= cy - 0.05) {
    if (u > cx - 0.07 && u < cx + 0.05 && v > cy - 0.095 && v < cy - 0.06) return [0.62, 0.8, 0.95];
    return [0.86, 0.12, 0.1];
  }
  if (v >= 0.78) {
    if (v > 0.86 && v < 0.875 && ((u + 10) % 0.2) < 0.1) return [0.85, 0.85, 0.8];
    return [0.2, 0.2, 0.22];
  }
  const bi = Math.floor(u / 0.16);
  const top = 0.78 - (0.22 + 0.3 * hash(bi, 7));
  if (v >= top && (u - bi * 0.16) > 0.012) {
    const wx = Math.floor((u - bi * 0.16) / 0.03), wy = Math.floor((v - top) / 0.04);
    const fx = ((u - bi * 0.16) % 0.03) / 0.03, fy = ((v - top) % 0.04) / 0.04;
    if (fx > 0.35 && fy > 0.3 && wy > 0) return hash(bi, wx, wy) > 0.45 ? [1, 0.85, 0.42] : [0.14, 0.16, 0.22];
    const g = 0.3 + 0.18 * hash(bi, 3);
    return [g, g + 0.03, g + 0.09];
  }
  return mix([0.36, 0.55, 0.85], [0.93, 0.78, 0.62], Math.min(1, v / 0.62));
}

function crossing(t: number, u: number, v: number): RGB3 {
  const [a, b] = SYNTH_TRUTH.balls(t), r = SYNTH_TRUTH.ballRadius;
  if (Math.hypot(u - a[0], v - a[1]) < r) return [0.1, 0.85, 0.9];
  if (Math.hypot(u - b[0], v - b[1]) < r) return [0.92, 0.15, 0.7];
  const stripe = Math.sin((u + v) * 40) > 0 ? 0.05 : 0;
  const check = (Math.floor(u * 6) + Math.floor(v * 6)) & 1 ? 0.04 : 0;
  return [0.18 + stripe + check, 0.1 + stripe, 0.3 + stripe + check];
}

const BARS: RGB3[] = [[0.75, 0.75, 0.75], [0.75, 0.75, 0], [0, 0.75, 0.75], [0, 0.75, 0], [0.75, 0, 0.75], [0.75, 0, 0], [0, 0, 0.75]];
function bars(t: number, u: number, v: number): RGB3 {
  const [x, y] = SYNTH_TRUTH.bounce(t);
  if (Math.hypot(u - x, v - y) < 0.09) return [0.97, 0.97, 0.95];
  if (v > 0.9) return ((Math.floor(u * 10) & 1) ? [0.1, 0.1, 0.1] : [0.9, 0.9, 0.9]);
  return BARS[Math.max(0, Math.min(6, Math.floor((u / SYNTH_ASPECT) * 7)))];
}

function panorama(X: number, Y: number): RGB3 {
  if (Math.hypot(X - 2.2, Y - 0.22) < 0.08) return [1, 0.95, 0.7];
  const far = 0.55 + 0.06 * Math.sin(3.1 * X) + 0.03 * Math.sin(7.3 * X + 1);
  const near = 0.7 + 0.05 * Math.sin(2.3 * X + 2) + 0.025 * Math.sin(9.1 * X);
  const ti = Math.round(X / 0.37), tx = ti * 0.37 + 0.1 * (hash(ti, 11) - 0.5), base = 0.7 + 0.05 * Math.sin(2.3 * tx + 2) + 0.025 * Math.sin(9.1 * tx);
  const th = 0.1 + 0.05 * hash(ti, 12);
  if (Y < base + 0.01 && Y > base - th && Math.abs(X - tx) < 0.035 * (Y - (base - th)) / th) return [0.1, 0.3, 0.12];
  if (Y > near) return Math.sin(X * 30 + Y * 10) > 0 ? [0.29, 0.49, 0.27] : [0.22, 0.41, 0.22];
  if (Y > far) return [0.45, 0.55, 0.66];
  return mix([0.62, 0.76, 0.93], [0.98, 0.9, 0.75], Math.max(0, Math.min(1, (Y + 0.1) / 0.7)));
}

/** The colour of the film at time t and frame point (u, v) in frame heights. */
export function syntheticColor(t: number, u: number, v: number): RGB3 {
  const [c1, c2, c3] = SYNTH_TRUTH.cuts;
  if (t < c1) return skyline(t, u, v);
  if (t < c2) return crossing(t, u, v);
  if (t < c3) return bars(t, u, v);
  const s = SYNTH_TRUTH.zoomAt(t), p = 0.2 + SYNTH_TRUTH.pan * (t - c3);
  return panorama(p + SYNTH_ASPECT / 2 + (u - SYNTH_ASPECT / 2) / s, 0.5 + (v - 0.5) / s);
}

/** RGBA bytes of the frame shown at t (the film is quantised to 30 fps, like a decoded video). */
export function syntheticFrame(t: number, w: number, h: number, ss = w * h <= 320 * 180 ? 2 : 1): Uint8ClampedArray {
  const tf = Math.floor(t * SYNTH_FPS + 1e-6) / SYNTH_FPS;
  const out = new Uint8ClampedArray(w * h * 4);
  const ox = (w / h - SYNTH_ASPECT) / 2; // letterbox a different aspect
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let r = 0, g = 0, b = 0;
      for (let j = 0; j < ss; j++)
        for (let i = 0; i < ss; i++) {
          const c = syntheticColor(tf, (x + (i + 0.5) / ss) / h - ox, (y + (j + 0.5) / ss) / h);
          r += c[0]; g += c[1]; b += c[2];
        }
      const o = (y * w + x) * 4, k = 255 / (ss * ss);
      out[o] = r * k; out[o + 1] = g * k; out[o + 2] = b * k; out[o + 3] = 255;
    }
  return out;
}

/** The film as a FrameSource (what the compiler reads). */
export function syntheticSource(width = 1280, height = 720): FrameSource {
  return { duration: SYNTH_DURATION, width, height, frame: async (t, w, h) => syntheticFrame(t, w, h) };
}

/** The soundtrack: a short decaying tone at every click. */
export function syntheticAudio(sampleRate = 16000, duration = SYNTH_DURATION): Float32Array {
  const pcm = new Float32Array(Math.round(sampleRate * duration));
  for (const c of SYNTH_TRUTH.clicks) {
    const a = Math.round(c * sampleRate);
    const loud = SYNTH_TRUTH.cuts.includes(c) ? 0.9 : 0.5;
    for (let i = 0; i < sampleRate * 0.12 && a + i < pcm.length; i++) {
      const tt = i / sampleRate;
      pcm[a + i] += loud * Math.exp(-tt * 40) * Math.sin(2 * Math.PI * 440 * tt);
    }
  }
  // A quiet bed so the envelope is never exactly zero.
  for (let i = 0; i < pcm.length; i++) pcm[i] += 0.01 * Math.sin(2 * Math.PI * 110 * (i / sampleRate));
  return pcm;
}
