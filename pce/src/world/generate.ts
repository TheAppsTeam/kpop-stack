// World generators: a few numbers in PSL become thousands of objects, deterministically.
import { stream } from '../core/rng.ts';
import type { Vec3 } from '../core/math.ts';
import type { SceneDesc } from '../psl/compile.ts';
import { MAT, obj, type Obj } from './object.ts';

const MODERN: Vec3[] = [[0.16, 0.18, 0.21], [0.3, 0.32, 0.35], [0.1, 0.14, 0.2], [0.42, 0.43, 0.45], [0.22, 0.26, 0.3]];
const CLASSIC: Vec3[] = [[0.42, 0.2, 0.13], [0.6, 0.52, 0.4], [0.5, 0.44, 0.36], [0.35, 0.18, 0.12], [0.55, 0.5, 0.45]];

export function buildWorld(scene: SceneDesc): Obj[] {
  const w = scene.world;
  const out: Obj[] = [];
  const half = w.area / 2;
  const city = w.type === 'procedural_city';
  out.push(obj('box', [0, -0.5, 0], [w.area * 1.6, 1, w.area * 1.6], city ? [0.05, 0.05, 0.055] : [0.12, 0.2, 0.07], MAT.ground));

  if (city) buildCity(scene, out, half);
  else scatterTrees(scene, out, half);

  for (const o of scene.objects) {
    if (o.anim) continue; // animated objects are posed per frame by the timeline
    const m = MAT[o.material];
    out.push(obj(o.shape, o.position, o.size, o.color, m, o.emissive, (o.rotation * Math.PI) / 180));
  }
  return out;
}

function buildCity(scene: SceneDesc, out: Obj[], half: number) {
  const w = scene.world;
  const rw = w.road_width;
  // Main road, sidewalks, lane markings, street lamps.
  out.push(obj('box', [0, 0.02, 0], [rw, 0.04, w.area], [0.035, 0.035, 0.04], MAT.ground));
  for (const sx of [-1, 1]) out.push(obj('box', [sx * (rw / 2 + 2), 0.08, 0], [4, 0.16, w.area], [0.2, 0.2, 0.21]));
  for (let z = -half; z < half; z += 12) out.push(obj('box', [0, 0.05, z], [0.18, 0.02, 3], [0.75, 0.75, 0.7]));
  for (let z = -half + 10; z < half; z += 35)
    for (const sx of [-1, 1]) {
      const x = sx * (rw / 2 + 1);
      out.push(obj('cylinder', [x, 3.5, z], [0.16, 7, 0.16], [0.08, 0.08, 0.09], MAT.metallic));
      const globe = obj('sphere', [x, 7.1, z], [0.6, 0.6, 0.6], [1, 0.78, 0.5], MAT.glossy, 6);
      globe.light = { c: [1, 0.72, 0.42], i: 60, r: 26, night: true };
      out.push(globe);
    }

  // Buildings on a jittered grid, never on the road.
  const rnd = stream(scene.seed, 'buildings');
  const cells = Math.max(1, Math.ceil(Math.sqrt(w.buildings / Math.max(w.density, 0.05))));
  const cell = w.area / cells;
  let placed = 0;
  for (let gx = 0; gx < cells && placed < w.buildings; gx++)
    for (let gz = 0; gz < cells && placed < w.buildings; gz++) {
      const r1 = rnd(), r2 = rnd(), r3 = rnd(), r4 = rnd(), r5 = rnd(), r6 = rnd();
      if (r1 > w.density) continue;
      const fw = cell * (0.45 + 0.35 * r2), fd = cell * (0.45 + 0.35 * r3);
      const cx = -half + (gx + 0.5) * cell + (r4 - 0.5) * (cell - fw) * 0.8;
      const cz = -half + (gz + 0.5) * cell + (r5 - 0.5) * (cell - fd) * 0.8;
      if (Math.abs(cx) - fw / 2 < rw / 2 + 5) continue;
      const classic = w.architecture === 'classic' || (w.architecture === 'mixed' && r6 < 0.5);
      // Taller towards the centre of the city.
      const centre = 1 - Math.min(1, Math.hypot(cx, cz) / half);
      const h = classic ? 8 + r6 * 30 * (0.5 + centre) : 10 + Math.pow(rnd(), 2.2) * 200 * (0.35 + centre);
      const pal = classic ? CLASSIC : MODERN;
      const col = pal[Math.floor(rnd() * pal.length)];
      out.push(obj('box', [cx, h / 2, cz], [fw, h, fd], col, MAT.building));
      if (!classic && h > 60 && rnd() < 0.5) {
        const h2 = h * (0.15 + 0.25 * rnd());
        out.push(obj('box', [cx, h + h2 / 2, cz], [fw * 0.6, h2, fd * 0.6], col, MAT.building));
      }
      placed++;
    }

  // Street trees along both sidewalks.
  const tr = stream(scene.seed, 'trees');
  for (let z = -half + 4; z < half; z += 14)
    for (const sx of [-1, 1]) if (tr() < w.trees) tree(out, [sx * (rw / 2 + 3), 0, z + (tr() - 0.5) * 4], 0.8 + tr() * 0.5, tr);
}

function scatterTrees(scene: SceneDesc, out: Obj[], half: number) {
  const tr = stream(scene.seed, 'trees');
  const n = Math.min(4000, Math.round(((scene.world.area * scene.world.area) / 1500) * scene.world.trees));
  for (let i = 0; i < n; i++) tree(out, [(tr() - 0.5) * 2 * half, 0, (tr() - 0.5) * 2 * half], 0.7 + tr() * 0.9, tr);
}

function tree(out: Obj[], at: Vec3, k: number, rnd: () => number) {
  out.push(obj('cylinder', [at[0], 1.6 * k, at[2]], [0.35 * k, 3.2 * k, 0.35 * k], [0.18, 0.11, 0.06]));
  const g: Vec3 = [0.05 + rnd() * 0.05, 0.16 + rnd() * 0.1, 0.04];
  out.push(obj('sphere', [at[0], 4.4 * k, at[2]], [3.4 * k, 3.8 * k, 3.4 * k], g));
}
