import { test } from 'node:test';
import assert from 'node:assert/strict';
import { getMesh } from '../src/geometry/meshes.ts';
import { rockSDF, surfaceNets } from '../src/geometry/sdf.ts';
import { systemPrompt } from '../src/ai/prompt.ts';
import { compile, type SceneDesc } from '../src/psl/compile.ts';
import { evaluate } from '../src/timeline/evaluate.ts';
import { buildWorld, streamChunks } from '../src/world/generate.ts';
import { hash2, NOISE_WGSL } from '../src/world/noise.ts';
import { ChunkStreamer } from '../src/world/stream.ts';
import { FAR_BLEND, FAR_START, MIN_PATCH, PATCH_GRID, patchMesh, selectPatches, Terrain, terrainFor } from '../src/world/terrain.ts';
import { CHUNK, vegetation } from '../src/world/vegetation.ts';

const W = { area: 1500, height: 400, erosion: 0.5, road_width: 14, water: true, water_level: -1 };
const terrain = new Terrain(11, W);

const landscape = (extra = '', world = '') => {
  const r = compile(`scene("l") { seed: 11 duration: 20
    world { type: landscape area: 1500 height: 400m erosion: 0.5 water: true trees: 0.6 ${world} }
    vehicle("car") { speed: 60 } ${extra} }`);
  assert.equal(r.diagnostics.filter((d) => d.severity === 'error').length, 0, JSON.stringify(r.diagnostics));
  return r.scene!;
};

test('terrain is deterministic for a seed', () => {
  assert.deepEqual(new Terrain(11, W).grid, terrain.grid);
  assert.notDeepEqual(new Terrain(12, W).grid, terrain.grid);
  assert.equal(terrainFor(11, landscape().world), terrainFor(11, landscape().world), 'cached per world');
});

test('heights stay in the stated range and the relief matches the request', () => {
  for (let i = 0; i < 2000; i++) {
    const x = (hash2(i, 1, 3) - 0.5) * terrain.extent, z = (hash2(i, 2, 3) - 0.5) * terrain.extent;
    const h = terrain.heightAt(x, z);
    assert.ok(h >= terrain.minH - 1e-6 && h <= terrain.maxH + 1e-6, `${h} at ${x},${z}`);
  }
  const relief = terrain.maxH - terrain.minH;
  assert.ok(relief > W.height * 0.8 && relief < W.height * 1.3, `relief ${relief}`);
});

test('the road is flat across, never steeper than 4 % and stays above the water', () => {
  for (let z = terrain.origin; z < -terrain.origin; z += 7.3) {
    const r = terrain.roadAt(z);
    for (const x of [-terrain.asphaltHalf, -2, 0, 3.5, terrain.asphaltHalf]) assert.ok(Math.abs(terrain.heightAt(x, z) - r) < 1e-9);
    assert.ok(r >= terrain.water! + 1.2 - 1e-9);
  }
  for (let i = 1; i < terrain.road.length; i++) {
    assert.ok(Math.abs(terrain.road[i] - terrain.road[i - 1]) / terrain.roadSpacing <= 0.04 + 1e-5);
  }
});

test('erosion reshapes the mountains; auto water fills lakes, not the whole map', () => {
  const flat = new Terrain(11, { ...W, erosion: 0 });
  let diff = 0;
  for (let i = 0; i < flat.grid.length; i++) diff = Math.max(diff, Math.abs(flat.grid[i] - terrain.grid[i]));
  assert.ok(diff > 5, `erosion changed heights by up to ${diff} m`);
  const under = terrain.grid.filter((h) => h < terrain.water!).length / terrain.grid.length;
  assert.ok(under > 0.02 && under < 0.14, `flooded ${under}`);
  assert.equal(new Terrain(11, { ...W, water_level: 37 }).water, 37);
  assert.equal(new Terrain(11, { ...W, water: false }).water, null);
});

test('CPU and GPU share one noise: the WGSL uses the same hash constants', () => {
  for (const k of ['0x8da6b343u', '0xd8163841u', '0xcb1ab31fu', '0x7feb352du', '0x846ca68bu', '16777216.0']) assert.ok(NOISE_WGSL.includes(k), k);
  // 24-bit results: exactly representable as f32.
  for (let i = 0; i < 100; i++) {
    const v = hash2(i, -i * 7, 99);
    assert.ok(v >= 0 && v < 1 && Number.isInteger(v * 16777216));
  }
});

test('terrain patches tile the ground without gaps, fine near the eye and coarse far away', () => {
  const eye: [number, number, number] = [0, terrain.heightAt(0, 0) + 2, 0];
  const p = selectPatches(terrain, eye, null, 2.2);
  let area = 0, nearest = Infinity, farthest = 0;
  for (let i = 0; i < p.length; i += 4) {
    area += p[i + 2] * p[i + 2];
    assert.ok(p[i + 2] >= MIN_PATCH - 1e-9);
    const d = Math.hypot(p[i] + p[i + 2] / 2, p[i + 1] + p[i + 2] / 2);
    if (d < 200) nearest = Math.min(nearest, p[i + 2]);
    if (d > 800) farthest = Math.max(farthest, p[i + 2]);
  }
  // Every point near the eye, well past the grid too, lies in exactly one patch.
  assert.ok(area > (terrain.extent * 4) ** 2);
  assert.ok(p.length / 4 < 600, `${p.length / 4} patches all round, to 40 km`);
  for (let i = 0; i < 1500; i++) {
    const x = (hash2(i, 11, 3) - 0.5) * terrain.extent * 6, z = (hash2(i, 12, 3) - 0.5) * terrain.extent * 6;
    let hits = 0;
    for (let k = 0; k < p.length; k += 4) if (x >= p[k] && x < p[k] + p[k + 2] && z >= p[k + 1] && z < p[k + 1] + p[k + 2]) hits++;
    assert.equal(hits, 1, `${hits} patches at ${x}, ${z}`);
  }
  assert.ok(farthest >= nearest * 4, `${nearest} near, ${farthest} far`);
  // Patches stay put as the eye moves, so their cached height ranges are reused.
  const q = selectPatches(terrain, [eye[0] + 30, eye[1], eye[2] + 50], null, 2.2);
  const keys = new Set<string>();
  for (let i = 0; i < p.length; i += 4) keys.add(`${p[i]}:${p[i + 1]}:${p[i + 2]}`);
  let shared = 0;
  for (let i = 0; i < q.length; i += 4) if (keys.has(`${q[i]}:${q[i + 1]}:${q[i + 2]}`)) shared++;
  assert.ok(shared > q.length / 4 / 2, `${shared} of ${q.length / 4} patches kept`);
  const mesh = patchMesh();
  const verts = mesh.vertices.length / 3;
  assert.equal(verts, (PATCH_GRID + 1) ** 2 + 4 * (PATCH_GRID + 1));
  assert.ok(mesh.indices.every((i) => i < verts));
});

test('past the grid the ground goes on as low hills, above the water and without a seam', () => {
  const e = terrain.extent, water = terrain.water!;
  const from = e * FAR_START + FAR_BLEND;
  for (let i = 0; i < 600; i++) {
    const a = hash2(i, 7, 3) * Math.PI * 2, r = from * Math.SQRT2 + hash2(i, 8, 3) * e * 6;
    const x = Math.cos(a) * r, z = Math.sin(a) * r;
    const y = terrain.heightAt(x, z);
    assert.ok(y >= water + 1.2 - terrain.detailAmp, `${y} at ${x}, ${z} (water ${water})`);
    assert.ok(y <= terrain.maxH, `${y} > ${terrain.maxH}`);
  }
  // Continuous where the far hills take over and where the grid ends.
  for (const edge of [e * FAR_START, e / 2, from]) {
    for (let z = -e; z <= e; z += 37) {
      assert.ok(Math.abs(terrain.heightAt(edge + 0.005, z) - terrain.heightAt(edge - 0.005, z)) < 0.15, `step at x = ${edge}, z = ${z}`);
    }
  }
  // The culling range of a patch out there holds its ground.
  const [lo, hi] = terrain.range(e * 0.75, -e * 0.25, 1024);
  for (let i = 0; i < 400; i++) {
    const y = terrain.heightAt(e * 0.75 + hash2(i, 9, 3) * 1024, -e * 0.25 + hash2(i, 10, 3) * 1024);
    assert.ok(y >= lo && y <= hi, `${y} outside ${lo}..${hi}`);
  }
});

test('chunks are the same whatever order and budget they were streamed in', () => {
  const gen = vegetation(11, landscape().world, terrain);
  const a = new ChunkStreamer(CHUNK, gen), b = new ChunkStreamer(CHUNK, gen);
  a.around([300, 0, 300], 250);
  a.around([-200, 0, 100], 250);
  let r = b.around([-200, 0, 100], 250, 5);
  assert.equal(r.generated, 5);
  assert.ok(r.pending > 0);
  while (r.pending) r = b.around([-200, 0, 100], 250, 5);
  const ra = a.around([-200, 0, 100], 250);
  assert.equal(ra.generated, 0, 'already cached');
  assert.deepEqual(r.chunks.map((c) => c.objs), ra.chunks.map((c) => c.objs));
  // Nearest first.
  const d = (c: { cx: number; cz: number }) => Math.hypot((c.cx + 0.5) * CHUNK + 200, (c.cz + 0.5) * CHUNK - 100);
  assert.ok(d(r.chunks[0]) <= d(r.chunks[r.chunks.length - 1]));
  // A small cache evicts what is no longer around the eye.
  const small = new ChunkStreamer(CHUNK, gen, 60);
  small.around([0, 0, 0], 300);
  small.around([700, 0, 700], 300);
  assert.ok(small.cached <= 60 + 100);
});

test('vegetation keeps out of the water, off the road and off steep slopes', () => {
  const gen = vegetation(11, landscape().world, terrain);
  let trees = 0, rocks = 0;
  for (let cz = -8; cz < 8; cz++)
    for (let cx = -8; cx < 8; cx++)
      for (const o of gen(cx, cz)) {
        const x = o.p[0], z = o.p[2];
        assert.ok(Math.abs(x) > terrain.roadHalf + 4, `object on the road at ${x}`);
        assert.ok(terrain.heightAt(x, z) > terrain.water!, 'object in the water');
        if (o.mesh === 'sphere' || o.mesh === 'cone') {
          trees++;
          assert.ok(terrain.normalAt(x, z, 2)[1] > 0.7, 'tree on a cliff');
        }
        if (o.mesh.startsWith('rock')) rocks++;
      }
  assert.ok(trees > 100 && rocks > 0, `${trees} trees, ${rocks} rocks`);
  const none = vegetation(11, landscape('', 'trees: 0').world, terrain);
  assert.equal(none(1, 1).filter((o) => o.mesh === 'sphere' || o.mesh === 'cone').length, 0);
});

test('SDF meshes are closed, face outwards, fit the unit cube and get finer with LOD', () => {
  const check = (v: Float32Array, idx: Uint32Array, closed: boolean) => {
    const edges = new Map<string, number>();
    let outward = 0;
    for (let t = 0; t < idx.length; t += 3) {
      const [a, b, c] = [idx[t], idx[t + 1], idx[t + 2]];
      for (const [p, q] of [[a, b], [b, c], [c, a]]) {
        const k = p < q ? `${p},${q}` : `${q},${p}`;
        edges.set(k, (edges.get(k) ?? 0) + 1);
      }
      const P = (i: number) => [v[i * 6], v[i * 6 + 1], v[i * 6 + 2]];
      const [A, B, C] = [P(a), P(b), P(c)];
      const e1 = [B[0] - A[0], B[1] - A[1], B[2] - A[2]], e2 = [C[0] - A[0], C[1] - A[1], C[2] - A[2]];
      const n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
      if (n[0] * v[a * 6 + 3] + n[1] * v[a * 6 + 4] + n[2] * v[a * 6 + 5] > 0) outward++;
    }
    const open = [...edges.values()].filter((x) => x !== 2).length;
    if (closed) assert.equal(open, 0);
    // Surface Nets is not guaranteed manifold where the surface is ambiguous inside a cell: rare.
    else assert.ok(open / edges.size < 0.01, `${open} of ${edges.size} edges non-manifold`);
    assert.ok(outward / (idx.length / 3) > 0.98);
    for (let i = 0; i < v.length; i += 6) for (let k = 0; k < 3; k++) assert.ok(Math.abs(v[i + k]) <= 0.5);
  };
  const ball = surfaceNets((x, y, z) => Math.hypot(x, y, z) - 0.4, 14);
  check(ball.vertices, ball.indices, true);
  let prev = 0;
  for (let l = 0; l <= 3; l++) {
    const m = getMesh('rock2', l);
    check(m.vertices, m.indices, false);
    assert.ok(m.triangles > prev);
    prev = m.triangles;
  }
  assert.ok(rockSDF(1)(0, 0, 0) < 0 && rockSDF(1)(0.5, 0.5, 0.5) > 0);
});

test('cars ride on the road, objects stand on the ground, the camera never goes under', () => {
  const s = landscape(`object("rock") { shape: rock position: [40, 0.5, 60] size: [3, 2, 3] }
    camera { movement: flyover target: car start: 0 end: 10 }
    camera { movement: crane_down target: car start: 10 }`);
  const t = terrainFor(s.seed, s.world)!;
  for (let i = 0; i <= 40; i++) {
    const f = evaluate(s, i * 0.5);
    const car = f.sources[0].pos;
    assert.ok(Math.abs(car[1] - t.heightAt(car[0], car[2])) < 1e-9);
    const e = f.camera.eye;
    assert.ok(e[1] >= t.heightAt(e[0], e[2]) + 1 - 1e-9);
    assert.ok(e[1] >= t.water! + 0.8 - 1e-9);
  }
  const rock = buildWorld(s).statics.find((o) => o.mesh.startsWith('rock'))!;
  assert.ok(Math.abs(rock.p[1] - (t.heightAt(40, 60) + 0.5)) < 1e-9);
  // Streaming feeds the frame: a frame-exact load (export) generates everything in range.
  const world = buildWorld(s);
  const all = streamChunks(world, evaluate(s, 3), 'medium', Infinity);
  assert.equal(all.pending, 0);
  assert.ok(all.chunks.some((c) => c.objs.length));
});

test('flat worlds are unchanged: heights from y = 0, no terrain', () => {
  const s = compile(`scene("c") { world { type: procedural_city } object("o") { position: [5, 2, 5] } camera { movement: static position: [10, 3, 10] } }`).scene!;
  const w = buildWorld(s);
  assert.equal(w.terrain, null);
  assert.equal(w.stream, null);
  assert.deepEqual(w.statics.find((o) => o.mesh === 'box' && o.p[0] === 5)!.p, [5, 2, 5]);
  assert.deepEqual(evaluate(s, 0).camera.eye, [10, 3, 10]);
  const field = buildWorld(compile(`scene("f") { world { type: open_field trees: 0.5 } }`).scene!);
  assert.ok(field.stream, 'open fields stream their trees');
});

test('PSL: landscape properties, new shapes and helpful warnings', () => {
  const r = compile(`scene("w") { world { type: procedural_city water: true height: 300m } object("a") { shape: cone } object("b") { shape: rock } }`);
  assert.ok(r.scene);
  const warns = r.diagnostics.filter((d) => d.severity === 'warning').map((d) => d.message);
  assert.ok(warns.some((m) => m.includes("'water' only applies to type: landscape")));
  assert.ok(warns.some((m) => m.includes("'height' only applies to type: landscape")));
  const s: SceneDesc = landscape();
  assert.equal(s.world.water_level, -1);
  const prompt = systemPrompt();
  assert.ok(prompt.includes('landscape') && prompt.includes('measured from the ground'));
  assert.ok(prompt.includes('water_level: number -1..4000, default auto'));
});

test('every example scene compiles without diagnostics', async () => {
  const { readdirSync, readFileSync } = await import('node:fs');
  const dir = new URL('../examples/', import.meta.url);
  const files = readdirSync(dir).filter((f) => f.endsWith('.psl'));
  assert.ok(files.length >= 2);
  for (const f of files) {
    const r = compile(readFileSync(new URL(f, dir), 'utf8'));
    assert.ok(r.scene, f);
    assert.deepEqual(r.diagnostics, [], f);
  }
});
