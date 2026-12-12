// Signed distance fields and a Surface Nets mesher.
//
// A shape is a function f(p) < 0 inside, > 0 outside. Surface Nets samples f on a grid, puts
// one vertex in every cell the surface passes through (the mean of the edge crossings) and
// joins the vertices of the four cells around every crossed edge into a quad. The result is
// a closed, smooth mesh whose density is set by the grid: that is the level of detail.

import { hashString } from '../core/rng.ts';
import { noise3 } from '../world/noise.ts';

export type SDF = (x: number, y: number, z: number) => number;

/**
 * A boulder: an ellipsoid cut by a few random planes (the facets of broken rock), roughened
 * with 3D noise. Fits the unit cube centred on the origin, like every mesh.
 */
export function rockSDF(variant: number): SDF {
  const seed = hashString(`rock:${variant}`);
  let s = seed;
  const rnd = () => {
    s = (Math.imul(s ^ (s >>> 15), 0x2c1b3c6d) + 0x9e3779b9) >>> 0;
    return s / 4294967296;
  };
  const r = [0.46, 0.4 + rnd() * 0.06, 0.42 + rnd() * 0.04];
  const cuts: number[][] = [];
  for (let i = 0; i < 7; i++) {
    // Random direction (not too far below the horizon: rocks sit on a flat-ish base).
    const a = rnd() * Math.PI * 2, y = rnd() * 1.5 - 0.5;
    const k = Math.sqrt(Math.max(0, 1 - y * y));
    cuts.push([Math.cos(a) * k, y, Math.sin(a) * k, 0.2 + rnd() * 0.12]);
  }
  cuts.push([0, -1, 0, 0.26]); // flat bottom
  return (x, y, z) => {
    const q = Math.hypot(x / r[0], y / r[1], z / r[2]);
    let d = (q - 1) * Math.min(r[0], r[1], r[2]);
    for (const c of cuts) d = Math.max(d, x * c[0] + y * c[1] + z * c[2] - c[3]);
    return d + (noise3(x * 6, y * 6, z * 6, seed) - 0.5) * 0.07 + (noise3(x * 17, y * 17, z * 17, seed + 1) - 0.5) * 0.025;
  };
}

/** Mesh the zero level set of `f` on a res^3 grid over [-0.5, 0.5]^3. Vertices: position, normal. */
export function surfaceNets(f: SDF, res: number): { vertices: Float32Array; indices: Uint32Array } {
  const N = res + 1, h = 1 / res;
  const at = (i: number) => -0.5 + i * h;
  const val = new Float64Array(N * N * N);
  const id = (i: number, j: number, k: number) => (k * N + j) * N + i;
  for (let k = 0; k < N; k++) for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
    // The outermost layer is forced outside, so the surface is always closed.
    const edge = i === 0 || j === 0 || k === 0 || i === res || j === res || k === res;
    val[id(i, j, k)] = edge ? Math.max(1e-3, f(at(i), at(j), at(k))) : f(at(i), at(j), at(k));
  }

  const cellVertex = new Int32Array(res * res * res).fill(-1);
  const cid = (i: number, j: number, k: number) => (k * res + j) * res + i;
  const pos: number[] = [];
  const CORNERS = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
  const EDGES = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
  for (let k = 0; k < res; k++) for (let j = 0; j < res; j++) for (let i = 0; i < res; i++) {
    const v = CORNERS.map(([a, b, c]) => val[id(i + a, j + b, k + c)]);
    let inside = 0;
    for (const x of v) if (x < 0) inside++;
    if (inside === 0 || inside === 8) continue;
    let sx = 0, sy = 0, sz = 0, cnt = 0;
    for (const [a, b] of EDGES) {
      if ((v[a] < 0) === (v[b] < 0)) continue;
      const t = v[a] / (v[a] - v[b]);
      const A = CORNERS[a], B = CORNERS[b];
      sx += A[0] + (B[0] - A[0]) * t; sy += A[1] + (B[1] - A[1]) * t; sz += A[2] + (B[2] - A[2]) * t;
      cnt++;
    }
    cellVertex[cid(i, j, k)] = pos.length / 3;
    pos.push(at(i) + (sx / cnt) * h, at(j) + (sy / cnt) * h, at(k) + (sz / cnt) * h);
  }

  // One quad per crossed grid edge, between the four cells that share it.
  const idx: number[] = [];
  const quad = (a: number, b: number, c: number, d: number, flip: boolean) => {
    if (a < 0 || b < 0 || c < 0 || d < 0) return;
    // Counter-clockwise seen from outside, whichever side of the edge is inside.
    if (flip) idx.push(a, b, c, b, d, c);
    else idx.push(a, c, b, b, c, d);
  };
  for (let k = 1; k < res; k++) for (let j = 1; j < res; j++) for (let i = 0; i < res; i++) {
    const a = val[id(i, j, k)], b = val[id(i + 1, j, k)];
    if ((a < 0) !== (b < 0)) quad(cellVertex[cid(i, j - 1, k - 1)], cellVertex[cid(i, j, k - 1)], cellVertex[cid(i, j - 1, k)], cellVertex[cid(i, j, k)], a < 0);
  }
  for (let k = 1; k < res; k++) for (let j = 0; j < res; j++) for (let i = 1; i < res; i++) {
    const a = val[id(i, j, k)], b = val[id(i, j + 1, k)];
    if ((a < 0) !== (b < 0)) quad(cellVertex[cid(i - 1, j, k - 1)], cellVertex[cid(i - 1, j, k)], cellVertex[cid(i, j, k - 1)], cellVertex[cid(i, j, k)], a < 0);
  }
  for (let k = 0; k < res; k++) for (let j = 1; j < res; j++) for (let i = 1; i < res; i++) {
    const a = val[id(i, j, k)], b = val[id(i, j, k + 1)];
    if ((a < 0) !== (b < 0)) quad(cellVertex[cid(i - 1, j - 1, k)], cellVertex[cid(i, j - 1, k)], cellVertex[cid(i - 1, j, k)], cellVertex[cid(i, j, k)], a < 0);
  }

  // Normals from the field's gradient.
  const out = new Float32Array((pos.length / 3) * 6);
  const e = h * 0.5;
  for (let v = 0; v < pos.length / 3; v++) {
    const [x, y, z] = [pos[v * 3], pos[v * 3 + 1], pos[v * 3 + 2]];
    let nx = f(x + e, y, z) - f(x - e, y, z), ny = f(x, y + e, z) - f(x, y - e, z), nz = f(x, y, z + e) - f(x, y, z - e);
    const l = Math.hypot(nx, ny, nz) || 1;
    nx /= l; ny /= l; nz /= l;
    out.set([x, y, z, nx, ny, nz], v * 6);
  }
  return { vertices: out, indices: new Uint32Array(idx) };
}
