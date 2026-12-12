// Keyframe animation: any property of environment, camera, vehicle, object or audio can
// change over the film. A track is a list of (time, value) keys and a curve per segment;
// sampling is a pure function of time, like the rest of the timeline.

export const CURVES = ['smooth', 'linear', 'ease_in', 'ease_out', 'ease_in_out', 'step'] as const;
export type Curve = (typeof CURVES)[number];

export interface Key<V = unknown> {
  t: number;
  v: V;
  /** Curve of the segment that ends at this key (overrides the track's curve). */
  curve?: Curve;
}

export interface Track {
  /** Property name inside its block. */
  prop: string;
  /**
   * number/vector: interpolated; time: hours, always moving forward through midnight;
   * discrete: enums, booleans and names hold their value until the next key.
   */
  kind: 'number' | 'vector' | 'time' | 'discrete';
  curve: Curve;
  keys: Key[];
  min?: number;
  max?: number;
}

/** Per-block animations, keyed by property name. */
export type Animations = Record<string, Track>;

const ease = (c: Curve, s: number): number => {
  switch (c) {
    case 'linear': return s;
    case 'ease_in': return s * s;
    case 'ease_out': return 1 - (1 - s) * (1 - s);
    case 'step': return 0;
    default: return s * s * (3 - 2 * s); // ease_in_out, and smooth with flat tangents
  }
};

/** ∫₀ᵘ ease(c, s) ds, for the exact integral of a speed curve. */
const easeIntegral = (c: Curve, u: number): number => {
  switch (c) {
    case 'linear': return (u * u) / 2;
    case 'ease_in': return (u * u * u) / 3;
    case 'ease_out': return u * u - (u * u * u) / 3;
    case 'step': return 0;
    default: return u * u * u - (u * u * u * u) / 2;
  }
};

const vec = (v: unknown): number[] => (typeof v === 'number' ? [v] : (v as number[]));

/**
 * Tangent at key j for the smooth curve: a monotone cubic (Fritsch–Carlson). Flat at the
 * first and last key and at every local extremum, so a curve never overshoots its keys
 * (rain does not go negative, a held value stays held).
 */
function tangent(keys: Key[], j: number, c: number): number {
  if (j <= 0 || j >= keys.length - 1) return 0;
  const p = vec(keys[j - 1].v)[c], q = vec(keys[j].v)[c], r = vec(keys[j + 1].v)[c];
  const d0 = (q - p) / (keys[j].t - keys[j - 1].t), d1 = (r - q) / (keys[j + 1].t - keys[j].t);
  if (d0 * d1 <= 0) return 0;
  const m = (r - p) / (keys[j + 1].t - keys[j - 1].t);
  const lim = 3 * Math.min(Math.abs(d0), Math.abs(d1));
  return Math.sign(m) * Math.min(Math.abs(m), lim);
}

/** Index i of the segment [keys[i], keys[i+1]] containing t (keys sorted, t inside). */
function segment(keys: Key[], t: number): number {
  let lo = 0, hi = keys.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (keys[mid].t <= t) lo = mid; else hi = mid;
  }
  return lo;
}

function sampleVec(tr: Track, t: number): number[] {
  const k = tr.keys, n = k.length;
  if (t <= k[0].t || n === 1) return vec(k[0].v);
  if (t >= k[n - 1].t) return vec(k[n - 1].v);
  const i = segment(k, t);
  const a = vec(k[i].v), b = vec(k[i + 1].v);
  const dt = k[i + 1].t - k[i].t, s = (t - k[i].t) / dt;
  const curve = k[i + 1].curve ?? tr.curve;
  if (curve === 'smooth') {
    const s2 = s * s, s3 = s2 * s;
    const h00 = 2 * s3 - 3 * s2 + 1, h10 = s3 - 2 * s2 + s, h01 = -2 * s3 + 3 * s2, h11 = s3 - s2;
    return a.map((av, c) => h00 * av + h10 * dt * tangent(k, i, c) + h01 * b[c] + h11 * dt * tangent(k, i + 1, c));
  }
  const e = ease(curve, s);
  return a.map((av, c) => av + (b[c] - av) * e);
}

/** Value of a track at time t, clamped to the property's range. */
export function sample(tr: Track, t: number): unknown {
  if (tr.kind === 'discrete') {
    const k = tr.keys;
    if (t < k[0].t) return k[0].v;
    if (t >= k[k.length - 1].t) return k[k.length - 1].v;
    return k[segment(k, t)].v;
  }
  let v = sampleVec(tr, t);
  if (tr.min !== undefined || tr.max !== undefined) v = v.map((x) => Math.min(tr.max ?? Infinity, Math.max(tr.min ?? -Infinity, x)));
  if (tr.kind === 'time') return ((v[0] % 24) + 24) % 24;
  return tr.kind === 'number' ? v[0] : v;
}

/**
 * ∫₀ᵗ track(τ) dτ for a number track, exact for every curve (piecewise polynomials).
 * Used for vehicle speed: distance travelled is the integral of the speed curve.
 */
export function integrate(tr: Track, t: number): number {
  const k = tr.keys, n = k.length;
  const val = (j: number) => vec(k[j].v)[0];
  if (t <= k[0].t) return val(0) * t;
  let sum = val(0) * k[0].t;
  for (let i = 0; i < n - 1; i++) {
    const t0 = k[i].t, t1 = k[i + 1].t;
    if (t <= t0) break;
    const dt = t1 - t0, u = Math.min(1, (t - t0) / dt);
    const a = val(i), b = val(i + 1);
    const curve = k[i + 1].curve ?? tr.curve;
    if (curve === 'smooth') {
      const u2 = u * u, u3 = u2 * u, u4 = u3 * u;
      const A00 = u4 / 2 - u3 + u, A10 = u4 / 4 - (2 * u3) / 3 + u2 / 2, A01 = -u4 / 2 + u3, A11 = u4 / 4 - u3 / 3;
      sum += dt * (a * A00 + dt * tangent(k, i, 0) * A10 + b * A01 + dt * tangent(k, i + 1, 0) * A11);
    } else {
      sum += dt * (a * u + (b - a) * easeIntegral(curve, u));
    }
  }
  if (t > k[n - 1].t) sum += val(n - 1) * (t - k[n - 1].t);
  return sum;
}

/** A copy of `desc` with its animated properties sampled at t (or `desc` itself if none). */
export function applyAnimations<T extends { anim?: Animations }>(desc: T, t: number): T {
  if (!desc.anim) return desc;
  const out: Record<string, unknown> = { ...desc };
  for (const tr of Object.values(desc.anim)) out[tr.prop] = sample(tr, t);
  return out as T;
}
