// Streamed vegetation and rocks for open worlds (landscape, open_field). Each chunk is
// generated from (seed, chunk coordinates) alone: forests where a low-frequency noise says
// so, conifers higher up, no trees above the tree line, on steep slopes, in water or on the
// road; rocks on steep and high ground. Rocks are SDF meshes (see geometry/sdf.ts).

import { smoothstep } from '../core/math.ts';
import { hashString, mulberry32 } from '../core/rng.ts';
import { ROCK_VARIANTS, type MeshKind } from '../geometry/meshes.ts';
import type { WorldDesc } from '../psl/compile.ts';
import { hash2, noise2 } from './noise.ts';
import { MAT, obj, type Obj } from './object.ts';
import type { Terrain } from './terrain.ts';

/** Chunk side in metres. */
export const CHUNK = 64;
/** Candidate spacing inside a chunk: at most one tree or rock per cell. */
const CELL = 8;

/** Vegetation draw distance by LOD mode (the fog may cut it shorter). */
export const VEGETATION_RANGE = { low: 350, medium: 600, high: 1000, adaptive: 750 } as const;

export function vegetation(seed: number, world: WorldDesc, terrain: Terrain | null): (cx: number, cz: number) => Obj[] {
  const s = hashString(`vegetation:${seed}`) & 0xffff;
  // Landscapes go on past the grid (the far hills), and so do their forests.
  const bound = terrain ? Infinity : world.area * 0.75;
  const relief = terrain ? Math.max(terrain.maxH - terrain.minH, 1) : 1;
  const base = terrain ? terrain.minH : 0;
  const treeline = terrain ? base + relief * 0.62 : Infinity;
  const water = terrain?.water ?? -Infinity;
  const clear = (terrain ? terrain.roadHalf : world.road_width / 2) + 5;

  return (cx, cz) => {
    const x0 = cx * CHUNK, z0 = cz * CHUNK;
    if (x0 > bound || z0 > bound || x0 + CHUNK < -bound || z0 + CHUNK < -bound) return [];
    const rnd = mulberry32(Math.floor(hash2(cx, cz, s) * 16777216) ^ seed);
    const out: Obj[] = [];
    for (let j = 0; j < CHUNK / CELL; j++)
      for (let i = 0; i < CHUNK / CELL; i++) {
        // Always draw the same randoms per cell, so one rejected cell never shifts the next.
        const r1 = rnd(), r2 = rnd(), r3 = rnd(), r4 = rnd(), r5 = rnd(), r6 = rnd(), r7 = rnd();
        const x = x0 + (i + r1) * CELL, z = z0 + (j + r2) * CELL;
        if (Math.abs(x) > bound || Math.abs(z) > bound || Math.abs(x) < clear) continue;
        const h = terrain ? terrain.heightAt(x, z) : 0;
        if (h < water + 0.6) continue;
        const ny = terrain ? terrain.normalAt(x, z, 2)[1] : 1;
        const alt = (h - base) / relief;
        const forest = smoothstep(0.38, 0.62, noise2(x / 380, z / 380, s + 1));
        const density = world.trees * (0.12 + 0.88 * forest)
          * (1 - smoothstep(treeline - relief * 0.12, treeline, h)) * smoothstep(0.74, 0.88, ny);
        const rocky = smoothstep(0.9, 0.65, ny) + 0.5 * smoothstep(treeline - relief * 0.1, treeline + relief * 0.1, h);
        const k = 0.7 + r5 * 0.8;
        if (r3 < density * 0.85) {
          const conifer = terrain ? r4 < alt * 1.7 - 0.15 + (noise2(x / 150, z / 150, s + 2) - 0.5) * 0.8 : r4 < 0.2 * forest;
          if (conifer) {
            const trunk = obj('cylinder', [x, h + 1.0 * k - 0.3, z], [0.3 * k, 2.0 * k, 0.3 * k], [0.16, 0.1, 0.06]);
            const crown = obj('cone', [x, h + 1.4 * k + 4.6 * k, z], [3.0 * k, 9.2 * k, 3.0 * k],
              [0.02 + r6 * 0.015, 0.065 + r6 * 0.03, 0.04 + r7 * 0.015], MAT.matte, 0, r7 * 6.283);
            trunk.far = 220; trunk.rank = crown.rank = r6;
            out.push(trunk, crown);
          } else {
            const trunk = obj('cylinder', [x, h + 1.6 * k - 0.3, z], [0.35 * k, 3.2 * k, 0.35 * k], [0.18, 0.11, 0.06]);
            const crown = obj('sphere', [x, h + 4.4 * k, z], [3.4 * k, 3.8 * k, 3.4 * k],
              [0.05 + r6 * 0.05, 0.15 + r7 * 0.1, 0.04]);
            trunk.far = 220; trunk.rank = crown.rank = r6;
            out.push(trunk, crown);
          }
        } else if (r4 < 0.012 + 0.22 * Math.min(1, rocky)) {
          const variant = Math.floor(r5 * ROCK_VARIANTS);
          const big = 0.6 + r6 * r6 * 3.5 * (1 + Math.min(1, rocky));
          const size: [number, number, number] = [big * (0.8 + r7 * 0.5), big * (0.55 + r1 * 0.4), big * (0.8 + r2 * 0.5)];
          const grey = 0.18 + r7 * 0.1;
          const rock = obj(`rock${variant}` as MeshKind, [x, h + size[1] * 0.2, z], size,
            [grey * 1.05, grey, grey * 0.9], MAT.matte, 0, r3 * 6.283);
          rock.far = 120 + big * 70;
          rock.rank = r6;
          out.push(rock);
        }
      }
    return out;
  };
}
