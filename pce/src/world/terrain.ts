// Landscape terrain: a heightfield generated from noise, carved by hydraulic erosion, with a
// valley and a grade-limited road along the main axis (x = 0) and an optional water level.
//
// The height of any point is one formula, evaluated on the CPU (cars, trees, the camera) and
// on the GPU (the terrain mesh, the water depth) from the same data:
//   coarse grid (bilinear) + fine detail noise, blended into the road profile near x = 0.
// Past the edge of the grid the ground turns into low rolling hills that go on to the horizon,
// so no camera ever sees the end of the world.
// The grid and the road profile are uploaded as textures, the detail noise is the shared
// integer-hash noise (noise.ts), so both sides agree to float precision.

import { clamp, norm, smoothstep, type Vec3 } from '../core/math.ts';
import { hashString, stream } from '../core/rng.ts';
import type { WorldDesc } from '../psl/compile.ts';
import { erode } from './erosion.ts';
import { detail, fbm2, NOISE_WGSL, noise2, ridged2 } from './noise.ts';

/** The road surface: asphalt half width + shoulder, and the steepest grade allowed. */
const SHOULDER = 2.5;
const MAX_GRADE = 0.04;
/** The far hills take over from FAR_START x extent from the centre, over FAR_BLEND metres. */
export const FAR_START = 0.4;
export const FAR_BLEND = 1200;
/** Terrain patches are drawn at most this far (when the fog does not end them sooner). */
const FAR_LIMIT = 40000;

export class Terrain {
  /** Square extent of the terrain in metres, centred on the origin. */
  readonly extent: number;
  readonly origin: number;
  /** Grid resolution (n x n samples) and spacing in metres. */
  readonly n: number;
  readonly cell: number;
  /** Heights in metres, row-major by z: grid[iz * n + ix]. */
  readonly grid: Float32Array;
  /** Road profile along z: road[i] is the road height at z = origin + i * roadSpacing. */
  readonly road: Float32Array;
  readonly roadSpacing: number;
  /** Half width of the flat road bed (asphalt + shoulders). */
  readonly roadHalf: number;
  readonly asphaltHalf: number;
  /** Amplitude of the fine detail noise (m). */
  readonly detailAmp: number;
  /** Seed of the detail noise: small enough to pass to the GPU as a float. */
  readonly noiseSeed: number;
  /** Water surface height, or null without water. */
  readonly water: number | null;
  readonly minH: number;
  readonly maxH: number;
  /** Generation time in ms (for the editor's status line). */
  readonly buildMs: number;
  private ranges = new Map<string, [number, number]>();

  constructor(seed: number, w: Pick<WorldDesc, 'area' | 'height' | 'erosion' | 'road_width' | 'water' | 'water_level'>) {
    const t0 = typeof performance !== 'undefined' ? performance.now() : 0;
    this.extent = w.area * 1.5;
    this.origin = -this.extent / 2;
    // ~16 m cells for small worlds, never more than 385 x 385 samples (detail noise adds the rest).
    this.n = clamp(Math.round(this.extent / 16) + 1, 129, 385);
    this.cell = this.extent / (this.n - 1);
    this.noiseSeed = hashString(`terrain:${seed}`) & 0xffff;
    this.asphaltHalf = w.road_width / 2;
    this.roadHalf = this.asphaltHalf + SHOULDER;
    this.detailAmp = Math.min(6, 1 + w.height * 0.012);

    const n = this.n;
    const relief = Math.max(w.height, 1e-3);
    const h = baseGrid(seed, this.noiseSeed, n, w.erosion, w.height > 0);
    this.grid = new Float32Array(n * n);
    let minH = Infinity, maxH = -Infinity;
    for (let i = 0; i < h.length; i++) {
      const y = h[i] * relief;
      this.grid[i] = y;
      minH = Math.min(minH, y);
      maxH = Math.max(maxH, y);
    }

    // Water: the given level, or (auto) a level that floods 3-12 % of the land where the shores
    // are steepest (the least extra land within 1.5 m above it): lakes, not flooded plains.
    if (w.water) {
      if (w.water_level >= 0) this.water = w.water_level;
      else {
        const sorted = Float32Array.from(this.grid).sort();
        const N = sorted.length, at = (p: number) => sorted[Math.min(N - 1, Math.floor(p * N))];
        let best = at(0.07), bestGrowth = Infinity;
        for (let p = 0.03; p <= 0.12; p += 0.005) {
          const level = at(p);
          let k = Math.floor(p * N);
          while (k < N && sorted[k] < level + 1.5) k++;
          const growth = k / N - p;
          if (growth < bestGrowth) { bestGrowth = growth; best = level; }
        }
        this.water = best;
      }
    } else this.water = null;

    // Road: the valley floor along x = 0, smoothed, kept above water, grade-limited.
    const m = Math.min(8192, Math.ceil(this.extent / 2) + 1);
    this.roadSpacing = this.extent / (m - 1);
    let r: Float64Array = new Float64Array(m);
    for (let i = 0; i < m; i++) r[i] = this.gridRaw(0, this.origin + i * this.roadSpacing);
    const win = Math.max(1, Math.round(150 / this.roadSpacing));
    for (let pass = 0; pass < 3; pass++) r = boxBlur(r, win);
    const g = MAX_GRADE * this.roadSpacing;
    const floor = this.water === null ? -Infinity : this.water + 1.2;
    for (let pass = 0; pass < 4; pass++) {
      for (let i = 1; i < m; i++) r[i] = clamp(r[i], r[i - 1] - g, r[i - 1] + g);
      for (let i = m - 2; i >= 0; i--) r[i] = clamp(r[i], r[i + 1] - g, r[i + 1] + g);
      for (let i = 0; i < m; i++) r[i] = Math.max(r[i], floor);
    }
    // Raising only from here on: keeps the floor and makes every grade <= MAX_GRADE.
    for (let i = 1; i < m; i++) r[i] = Math.max(r[i], r[i - 1] - g);
    for (let i = m - 2; i >= 0; i--) r[i] = Math.max(r[i], r[i + 1] - g);
    this.road = Float32Array.from(r);
    for (const y of this.road) { minH = Math.min(minH, y); maxH = Math.max(maxH, y); }
    this.minH = minH - this.detailAmp;
    this.maxH = maxH + this.detailAmp;
    this.buildMs = (typeof performance !== 'undefined' ? performance.now() : 0) - t0;
  }

  /** The coarse height (no detail, no road): the grid inside, the far hills outside. */
  gridAt(x: number, z: number): number {
    const g = this.gridRaw(x, z);
    const o = Math.max(Math.abs(x), Math.abs(z)) - this.extent * FAR_START;
    if (o <= 0) return g;
    return g + (this.farAt(x, z) - g) * smoothstep(0, FAR_BLEND, o);
  }

  /** Low rolling hills beyond the grid, always above the water. */
  farAt(x: number, z: number): number {
    const k = noise2(x / 1500, z / 1500, this.noiseSeed + 31) * 0.7 + noise2(x / 600, z / 600, this.noiseSeed + 32) * 0.3;
    return Math.max((this.water ?? -1e6) + 3, this.minH + (this.maxH - this.minH) * (0.08 + 0.4 * k * k));
  }

  /** Bilinear height of the grid, clamped at its edges. */
  private gridRaw(x: number, z: number): number {
    const n = this.n;
    const gx = clamp((x - this.origin) / this.cell, 0, n - 1);
    const gz = clamp((z - this.origin) / this.cell, 0, n - 1);
    const ix = Math.min(Math.floor(gx), n - 2), iz = Math.min(Math.floor(gz), n - 2);
    const fx = gx - ix, fz = gz - iz;
    const k = iz * n + ix, g = this.grid;
    const a = g[k], b = g[k + 1], c = g[k + n], d = g[k + n + 1];
    return a + (b - a) * fx + (c - a) * fz + (a - b - c + d) * fx * fz;
  }

  /** Road height at z (linear between profile samples). */
  roadAt(z: number): number {
    const m = this.road.length;
    const gz = clamp((z - this.origin) / this.roadSpacing, 0, m - 1);
    const i = Math.min(Math.floor(gz), m - 2);
    const f = gz - i;
    return this.road[i] + (this.road[i + 1] - this.road[i]) * f;
  }

  /** Ground height at (x, z): the formula the GPU evaluates too (see TERRAIN_WGSL). */
  heightAt(x: number, z: number): number {
    const t = this.gridAt(x, z) + detail(x, z, this.noiseSeed) * this.detailAmp;
    const r = this.roadAt(z);
    const w = 1 - smoothstep(this.roadHalf, this.roadHalf + 6 + Math.abs(t - r) * 2.5, Math.abs(x));
    return t + (r - t) * w;
  }

  normalAt(x: number, z: number, eps = 1): Vec3 {
    const hx = this.heightAt(x + eps, z) - this.heightAt(x - eps, z);
    const hz = this.heightAt(x, z + eps) - this.heightAt(x, z - eps);
    return norm([-hx, 2 * eps, -hz]);
  }

  /** Conservative height range over a square region (cached), for culling terrain patches. */
  range(x0: number, z0: number, size: number): [number, number] {
    const key = `${x0}:${z0}:${size}`;
    let r = this.ranges.get(key);
    if (r) return r;
    const n = this.n;
    const i0 = clamp(Math.floor((x0 - this.origin) / this.cell), 0, n - 1);
    const i1 = clamp(Math.ceil((x0 + size - this.origin) / this.cell), 0, n - 1);
    const j0 = clamp(Math.floor((z0 - this.origin) / this.cell), 0, n - 1);
    const j1 = clamp(Math.ceil((z0 + size - this.origin) / this.cell), 0, n - 1);
    let lo = Infinity, hi = -Infinity;
    for (let j = j0; j <= j1; j++)
      for (let i = i0; i <= i1; i++) {
        const y = this.grid[j * n + i];
        if (y < lo) lo = y;
        if (y > hi) hi = y;
      }
    // The road bed can sit above or below the grid (embankments, cuts).
    if (x0 < this.roadHalf + 400 && x0 + size > -this.roadHalf - 400) {
      const m = this.road.length;
      const k0 = clamp(Math.floor((z0 - this.origin) / this.roadSpacing), 0, m - 1);
      const k1 = clamp(Math.ceil((z0 + size - this.origin) / this.roadSpacing), 0, m - 1);
      for (let k = k0; k <= k1; k++) { lo = Math.min(lo, this.road[k]); hi = Math.max(hi, this.road[k]); }
    }
    // Past FAR_START the ground blends towards the far hills.
    if (Math.max(Math.abs(x0), Math.abs(z0), Math.abs(x0 + size), Math.abs(z0 + size)) > this.extent * FAR_START) {
      const floor = (this.water ?? -1e6) + 3, relief = this.maxH - this.minH;
      lo = Math.min(lo, Math.max(floor, this.minH + relief * 0.08));
      hi = Math.max(hi, Math.max(floor, this.minH + relief * 0.48));
    }
    r = [lo - this.detailAmp, hi + this.detailAmp];
    if (this.ranges.size > 20000) this.ranges.clear();
    this.ranges.set(key, r);
    return r;
  }
}

/**
 * Normalised heights in [0, 1] before scaling by the relief: noise, a valley along x = 0,
 * then erosion. Cached on its own, so changing water or the road does not erode again.
 */
const grids: { key: string; h: Float64Array }[] = [];
function baseGrid(seed: number, s: number, n: number, erosion: number, erodes: boolean): Float64Array {
  const key = `${seed}:${n}:${erosion}:${erodes}`;
  const hit = grids.find((g) => g.key === key);
  if (hit) return hit.h;
  const h = new Float64Array(n * n);
  for (let iz = 0; iz < n; iz++)
    for (let ix = 0; ix < n; ix++) {
      const u = ix / (n - 1) - 0.5, v = iz / (n - 1) - 0.5;
      // Domain warp bends the ranges so they don't line up with the axes.
      const wx = fbm2(u * 3, v * 3, s + 1, 4) * 0.45;
      const wz = fbm2(u * 3 + 5.2, v * 3 + 1.3, s + 2, 4) * 0.45;
      // Massifs: broad uplifted regions, carved into sharp ridges; plains with hills between.
      const massif = smoothstep(0.32, 0.72, noise2(u * 1.8 + 3.1, v * 1.8 - 1.7, s + 5) * 0.75 + noise2(u * 4, v * 4, s + 7) * 0.25);
      const ridge = ridged2((u + wx) * 3.2, (v + wz) * 3.2, s + 3, 7);
      const hills = fbm2(u * 9, v * 9, s + 4, 5) + 0.5;
      let y = hills * 0.1 + massif * (0.2 + 0.8 * ridge * Math.sqrt(ridge));
      // Lake basins: shallow bowls in the lowlands, so lakes get real shores, not flood plains.
      const bowl = smoothstep(0.55, 0.85, noise2(u * 3.3 - 7.1, v * 3.3 + 2.9, s + 8));
      y -= bowl * bowl * 0.07 * (1 - massif);
      // A broad valley along the road (x = 0): mountains are cut down to a gently rolling
      // floor, lower ground is left alone (lakes form there too, and the road crosses them).
      const floor = 0.07 + 0.06 * noise2(u * 6, v * 5, s + 6);
      const k = smoothstep(0.02, 0.14, Math.abs(u));
      y = Math.min(y, floor) + (y - Math.min(y, floor)) * k;
      h[iz * n + ix] = y;
    }
  let lo = Infinity, hi = -Infinity;
  for (const y of h) { lo = Math.min(lo, y); hi = Math.max(hi, y); }
  for (let i = 0; i < h.length; i++) h[i] = (h[i] - lo) / Math.max(hi - lo, 1e-9);
  if (erodes && erosion > 0) erode(h, n, { droplets: Math.round(n * n * 1.2 * erosion), rng: stream(seed, 'erosion') });
  grids.unshift({ key, h });
  grids.length = Math.min(grids.length, 3);
  return h;
}

function boxBlur(a: Float64Array, r: number): Float64Array {
  const n = a.length, out = new Float64Array(n);
  const pre = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) pre[i + 1] = pre[i] + a[i];
  for (let i = 0; i < n; i++) {
    const lo = Math.max(0, i - r), hi = Math.min(n - 1, i + r);
    out[i] = (pre[hi + 1] - pre[lo]) / (hi - lo + 1);
  }
  return out;
}

// ---- per-scene cache -------------------------------------------------------------------

const cache: { key: string; terrain: Terrain }[] = [];

/** The terrain of a scene's world (null for flat worlds). Built once per world, then cached. */
export function terrainFor(seed: number, world: WorldDesc): Terrain | null {
  if (world.type !== 'landscape') return null;
  const key = JSON.stringify([seed, world.area, world.height, world.erosion, world.road_width, world.water, world.water_level]);
  const hit = cache.find((c) => c.key === key);
  if (hit) return hit.terrain;
  const terrain = new Terrain(seed, world);
  cache.unshift({ key, terrain });
  cache.length = Math.min(cache.length, 3);
  return terrain;
}

/** Ground height of any world at (x, z): 0 on flat worlds. */
export function groundAt(seed: number, world: WorldDesc, x: number, z: number): number {
  const t = terrainFor(seed, world);
  return t ? t.heightAt(x, z) : 0;
}

// ---- terrain patches (quadtree LOD) -----------------------------------------------------

/** Grid cells per patch side: every patch is the same mesh, scaled. */
export const PATCH_GRID = 32;
export const MIN_PATCH = 64;

/**
 * Pick terrain patches for a camera: a quadtree split wherever a patch is close compared to
 * its size, so detail is dense near the eye and sparse at the horizon. Returns
 * [x0, z0, size, 0] per patch. Patches outside the frustum planes are skipped.
 */
export function selectPatches(t: Terrain, eye: Vec3, planes: Float32Array[] | null, detailFactor: number, maxDistance = Infinity): Float32Array {
  const out: number[] = [];
  const visit = (x0: number, z0: number, size: number) => {
    const [lo, hi] = t.range(x0, z0, size);
    // Distance from the eye to the patch's bounding box.
    const dx = Math.max(x0 - eye[0], 0, eye[0] - x0 - size);
    const dz = Math.max(z0 - eye[2], 0, eye[2] - z0 - size);
    const dy = Math.max(lo - eye[1], 0, eye[1] - hi);
    const d = Math.hypot(dx, dy, dz);
    if (d > reach) return;
    if (planes) {
      for (const p of planes) {
        // The box corner furthest along the plane normal.
        const px = p[0] > 0 ? x0 + size : x0, py = p[1] > 0 ? hi : lo, pz = p[2] > 0 ? z0 + size : z0;
        if (p[0] * px + p[1] * py + p[2] * pz + p[3] < 0) return;
      }
    }
    // The far hills are smooth: half the detail is plenty once a patch lies wholly among them.
    const inner = Math.max(Math.max(x0, -x0 - size, 0), Math.max(z0, -z0 - size, 0));
    const factor = inner > farFrom ? detailFactor * 0.6 : detailFactor;
    if (size / 2 >= MIN_PATCH && d < size * factor) {
      const h = size / 2;
      visit(x0, z0, h); visit(x0 + h, z0, h); visit(x0, z0 + h, h); visit(x0 + h, z0 + h, h);
    } else out.push(x0, z0, size, 0);
  };
  // One root square centred on the world, MIN_PATCH x 2^k wide, so every node keeps its place
  // (and its cached height range) from frame to frame. It covers everything within reach.
  const reach = Math.min(maxDistance, FAR_LIMIT);
  const farFrom = t.extent * FAR_START + FAR_BLEND;
  const half = Math.max(Math.abs(eye[0]), Math.abs(eye[2])) + reach;
  let size = MIN_PATCH;
  while (size < 2 * half) size *= 2;
  visit(-size / 2, -size / 2, size);
  return new Float32Array(out);
}

/**
 * The patch mesh: (PATCH_GRID + 1)^2 vertices in [0, 1]^2 plus a skirt hanging below every
 * edge, which hides the cracks between patches of different detail. Vertex: u, v, skirt.
 */
export function patchMesh(): { vertices: Float32Array; indices: Uint32Array } {
  const G = PATCH_GRID, v: number[] = [], idx: number[] = [];
  for (let j = 0; j <= G; j++) for (let i = 0; i <= G; i++) v.push(i / G, j / G, 0);
  for (let j = 0; j < G; j++)
    for (let i = 0; i < G; i++) {
      const a = j * (G + 1) + i, b = a + 1, c = a + G + 1, d = c + 1;
      idx.push(a, c, b, b, c, d);
    }
  // Skirts: a copy of each edge, flagged to be pushed down, stitched to the edge.
  const edge = (vert: (k: number) => number) => {
    const base = v.length / 3;
    for (let k = 0; k <= G; k++) {
      const src = vert(k);
      v.push(v[src * 3], v[src * 3 + 1], 1);
    }
    for (let k = 0; k < G; k++) {
      const a = vert(k), b = vert(k + 1), c = base + k, d = base + k + 1;
      idx.push(a, b, c, b, d, c);
    }
  };
  edge((k) => k);
  edge((k) => G * (G + 1) + k);
  edge((k) => k * (G + 1));
  edge((k) => k * (G + 1) + G);
  return { vertices: new Float32Array(v), indices: new Uint32Array(idx) };
}

/**
 * WGSL: the same height formula, reading the grid and road profile from textures.
 * Needs UNIFORMS (u.terrain*) and the bindings `heightTex`, `roadTex`.
 */
export const TERRAIN_WGSL = NOISE_WGSL + /* wgsl */ `
fn terrainOn() -> bool { return u.terrain2.x > 0.5; }
fn gridH(p: vec2f) -> f32 {
  let n = i32(u.terrain.w);
  let g = clamp((p - u.terrain.xy) / u.terrain.z, vec2f(0.0), vec2f(f32(n - 1)));
  let i = min(vec2i(floor(g)), vec2i(n - 2));
  let f = g - vec2f(i);
  let a = textureLoad(heightTex, i, 0).r;
  let b = textureLoad(heightTex, i + vec2i(1, 0), 0).r;
  let c = textureLoad(heightTex, i + vec2i(0, 1), 0).r;
  let d = textureLoad(heightTex, i + vec2i(1, 1), 0).r;
  let h = a + (b - a) * f.x + (c - a) * f.y + (a - b - c + d) * f.x * f.y;
  // Far hills past the edge (Terrain.gridAt); the centre is at 0, origin = -extent / 2.
  let o = max(abs(p.x), abs(p.y)) + u.terrain.x * ${2 * FAR_START};
  if (o <= 0.0) { return h; }
  let seed = u32(u.terrain3.w);
  let k = noise2(p / 1500.0, seed + 31u) * 0.7 + noise2(p / 600.0, seed + 32u) * 0.3;
  let far = max(u.terrain3.x + 3.0, u.terrain4.x + u.terrain3.y * (0.08 + 0.4 * k * k));
  return h + (far - h) * smoothstep(0.0, ${FAR_BLEND}.0, o);
}
fn roadH(z: f32) -> f32 {
  let m = i32(u.terrain3.z);
  let g = clamp((z - u.terrain.y) / u.terrain2.w, 0.0, f32(m - 1));
  let i = min(i32(floor(g)), m - 2);
  let f = g - f32(i);
  let a = textureLoad(roadTex, vec2i(i, 0), 0).r;
  let b = textureLoad(roadTex, vec2i(i + 1, 0), 0).r;
  return a + (b - a) * f;
}
fn terrainH(p: vec2f) -> f32 {
  if (!terrainOn()) { return 0.0; }
  let t = gridH(p) + detailNoise(p, u32(u.terrain3.w)) * u.terrain2.y;
  let r = roadH(p.y);
  let w = 1.0 - smoothstep(u.terrain2.z, u.terrain2.z + 6.0 + abs(t - r) * 2.5, abs(p.x));
  return t + (r - t) * w;
}
fn terrainNormal(p: vec2f, eps: f32) -> vec3f {
  let hx = terrainH(p + vec2f(eps, 0.0)) - terrainH(p - vec2f(eps, 0.0));
  let hz = terrainH(p + vec2f(0.0, eps)) - terrainH(p - vec2f(0.0, eps));
  return normalize(vec3f(-hx, 2.0 * eps, -hz));
}
`;
