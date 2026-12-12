// Procedural meshes with discrete levels of detail (PLOD).
// Nothing is loaded from disk: every mesh is computed on demand and cached per (kind, lod).
// Vertex layout: position.xyz, normal.xyz (interleaved float32). All shapes fit a unit cube
// centred on the origin, so the instance scale is the object's size in metres.
// Rocks are signed distance fields meshed by Surface Nets: the grid resolution is the LOD.

import { rockSDF, surfaceNets } from './sdf.ts';

export const ROCK_VARIANTS = 4;
export type RockKind = 'rock0' | 'rock1' | 'rock2' | 'rock3';
export type MeshKind = 'box' | 'sphere' | 'cylinder' | 'wheel' | 'cone' | RockKind;

export interface MeshData {
  key: string;
  vertices: Float32Array;
  indices: Uint32Array;
  triangles: number;
}

export const MAX_LOD: Record<MeshKind, number> = { box: 0, sphere: 5, cylinder: 5, wheel: 5, cone: 5, rock0: 3, rock1: 3, rock2: 3, rock3: 3 };
const CYL_SEGMENTS = [6, 10, 16, 24, 32, 48];
const ROCK_GRID = [5, 8, 12, 18];

const cache = new Map<string, MeshData>();

export function getMesh(kind: MeshKind, lod: number): MeshData {
  const level = Math.max(0, Math.min(MAX_LOD[kind], lod | 0));
  const key = `${kind}:${level}`;
  let m = cache.get(key);
  if (!m) {
    if (kind.startsWith('rock')) {
      const r = surfaceNets(rockSDF(+kind.slice(4)), ROCK_GRID[level]);
      m = { key, vertices: r.vertices, indices: r.indices, triangles: r.indices.length / 3 };
      cache.set(key, m);
      return m;
    }
    const [v, i] =
      kind === 'box' ? box()
      : kind === 'sphere' ? icosphere(level)
      : kind === 'cone' ? cone(CYL_SEGMENTS[level])
      : cylinder(CYL_SEGMENTS[level], kind === 'wheel' ? 'x' : 'y');
    m = { key, vertices: new Float32Array(v), indices: new Uint32Array(i), triangles: i.length / 3 };
    cache.set(key, m);
  }
  return m;
}

function box(): [number[], number[]] {
  const v: number[] = [];
  const idx: number[] = [];
  const faces: [number[], number[], number[]][] = [
    [[1, 0, 0], [0, 0, -1], [0, 1, 0]], [[-1, 0, 0], [0, 0, 1], [0, 1, 0]],
    [[0, 1, 0], [1, 0, 0], [0, 0, -1]], [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
    [[0, 0, 1], [1, 0, 0], [0, 1, 0]], [[0, 0, -1], [-1, 0, 0], [0, 1, 0]],
  ];
  for (const [n, u, w] of faces) {
    const base = v.length / 6;
    for (const [su, sw] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
      for (let k = 0; k < 3; k++) v.push(0.5 * (n[k] + su * u[k] + sw * w[k]));
      v.push(...n);
    }
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }
  return [v, idx];
}

/** Icosphere: level L has 20 * 4^L triangles (20, 80, 320, 1280, 5120, 20480). */
function icosphere(level: number): [number[], number[]] {
  const t = (1 + Math.sqrt(5)) / 2;
  const pos: number[][] = [
    [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
    [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
  ].map(normalize);
  let tris = [
    0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8,
    3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1,
  ];
  for (let l = 0; l < level; l++) {
    const mid = new Map<number, number>();
    const midpoint = (a: number, b: number) => {
      const key = a < b ? a * 1e6 + b : b * 1e6 + a;
      let i = mid.get(key);
      if (i === undefined) {
        i = pos.length;
        pos.push(normalize([0, 1, 2].map((k) => pos[a][k] + pos[b][k])));
        mid.set(key, i);
      }
      return i;
    };
    const next: number[] = [];
    for (let i = 0; i < tris.length; i += 3) {
      const [a, b, c] = [tris[i], tris[i + 1], tris[i + 2]];
      const ab = midpoint(a, b), bc = midpoint(b, c), ca = midpoint(c, a);
      next.push(a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca);
    }
    tris = next;
  }
  const v: number[] = [];
  for (const p of pos) v.push(p[0] * 0.5, p[1] * 0.5, p[2] * 0.5, p[0], p[1], p[2]);
  return [v, tris];
}

function cylinder(seg: number, axis: 'x' | 'y'): [number[], number[]] {
  const v: number[] = [];
  const idx: number[] = [];
  // Built along Y, swizzled to X for wheels.
  const put = (x: number, y: number, z: number, nx: number, ny: number, nz: number) =>
    axis === 'y' ? v.push(x, y, z, nx, ny, nz) : v.push(y, x, z, ny, nx, nz);
  for (let i = 0; i <= seg; i++) {
    const a = (i / seg) * Math.PI * 2, c = Math.cos(a), s = Math.sin(a);
    put(c * 0.5, -0.5, s * 0.5, c, 0, s);
    put(c * 0.5, 0.5, s * 0.5, c, 0, s);
  }
  for (let i = 0; i < seg; i++) {
    const b = i * 2;
    idx.push(b, b + 1, b + 3, b, b + 3, b + 2);
  }
  for (const y of [-0.5, 0.5]) {
    const centre = v.length / 6;
    put(0, y, 0, 0, Math.sign(y), 0);
    for (let i = 0; i <= seg; i++) {
      const a = (i / seg) * Math.PI * 2;
      put(Math.cos(a) * 0.5, y, Math.sin(a) * 0.5, 0, Math.sign(y), 0);
    }
    for (let i = 0; i < seg; i++) idx.push(centre, centre + 1 + i, centre + 2 + i);
  }
  return [v, idx];
}

/** Cone along Y: radius 0.5 at y = -0.5, apex at y = 0.5 (one apex vertex per side for sharp shading). */
function cone(seg: number): [number[], number[]] {
  const v: number[] = [];
  const idx: number[] = [];
  const k = 1 / Math.hypot(1, 0.5);
  for (let i = 0; i < seg; i++) {
    const a0 = (i / seg) * Math.PI * 2, a1 = ((i + 1) / seg) * Math.PI * 2, am = (a0 + a1) / 2;
    const base = v.length / 6;
    v.push(Math.cos(a0) * 0.5, -0.5, Math.sin(a0) * 0.5, Math.cos(a0) * k, 0.5 * k, Math.sin(a0) * k);
    v.push(Math.cos(a1) * 0.5, -0.5, Math.sin(a1) * 0.5, Math.cos(a1) * k, 0.5 * k, Math.sin(a1) * k);
    v.push(0, 0.5, 0, Math.cos(am) * k, 0.5 * k, Math.sin(am) * k);
    idx.push(base, base + 2, base + 1);
  }
  const centre = v.length / 6;
  v.push(0, -0.5, 0, 0, -1, 0);
  for (let i = 0; i <= seg; i++) {
    const a = (i / seg) * Math.PI * 2;
    v.push(Math.cos(a) * 0.5, -0.5, Math.sin(a) * 0.5, 0, -1, 0);
  }
  for (let i = 0; i < seg; i++) idx.push(centre, centre + 1 + i, centre + 2 + i);
  return [v, idx];
}

function normalize(p: number[]): number[] {
  const l = Math.hypot(p[0], p[1], p[2]);
  return [p[0] / l, p[1] / l, p[2] / l];
}

/**
 * Screen-space LOD selection: the projected radius in pixels picks the level.
 * ~4 px -> level 0, doubling the size adds one level. `bias` comes from the quality setting
 * or the adaptive controller.
 */
export function selectLod(kind: MeshKind, radius: number, distance: number, pxPerUnit: number, bias: number): number {
  const max = MAX_LOD[kind];
  if (max === 0) return 0;
  const px = (radius / Math.max(distance, 1e-3)) * pxPerUnit;
  const level = Math.floor(Math.log2(Math.max(px, 1) / 4)) + Math.round(bias);
  return Math.max(0, Math.min(max, level));
}
