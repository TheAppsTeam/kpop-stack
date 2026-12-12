import { test } from 'node:test';
import assert from 'node:assert/strict';
import { getMesh, selectLod } from '../src/geometry/meshes.ts';
import { compile } from '../src/psl/compile.ts';
import { buildWorld } from '../src/world/generate.ts';
import { evaluate } from '../src/timeline/evaluate.ts';

test('icosphere LOD levels have 20 * 4^L triangles', () => {
  for (let l = 0; l <= 5; l++) assert.equal(getMesh('sphere', l).triangles, 20 * 4 ** l);
  assert.equal(getMesh('box', 3).triangles, 12);
});

test('sphere vertices lie on radius 0.5', () => {
  const v = getMesh('sphere', 3).vertices;
  for (let i = 0; i < v.length; i += 6) assert.ok(Math.abs(Math.hypot(v[i], v[i + 1], v[i + 2]) - 0.5) < 1e-6);
});

test('LOD rises as objects approach the camera', () => {
  const far = selectLod('sphere', 1, 1000, 1000, 0);
  const near = selectLod('sphere', 1, 5, 1000, 0);
  assert.ok(near > far);
  assert.equal(selectLod('sphere', 1, 0.01, 1000, 0), 5);
  assert.equal(selectLod('box', 1, 1, 1000, 0), 0);
});

const scene = (seed: number, extra = '') =>
  compile(`scene("t") { seed: ${seed} world { area: 1500 buildings: 400 trees: 0.5 } ${extra} vehicle("car") { speed: 50 } camera { movement: crane_down target: car } }`).scene!;

test('worlds are deterministic for a seed', () => {
  assert.deepEqual(buildWorld(scene(7)), buildWorld(scene(7)));
  assert.notDeepEqual(buildWorld(scene(7)), buildWorld(scene(8)));
});

test('changing trees does not reshuffle buildings', () => {
  const tall = (s: ReturnType<typeof scene>) => buildWorld(s).statics.filter((o) => o.m === 3).map((o) => o.p);
  const a = scene(7);
  const b = scene(7);
  b.world.trees = 0.9;
  assert.deepEqual(tall(a), tall(b));
});

test('no building stands on the road', () => {
  const s = scene(3);
  for (const o of buildWorld(s).statics) if (o.m === 3) assert.ok(Math.abs(o.p[0]) - o.s[0] / 2 >= s.world.road_width / 2);
});

test('timeline evaluation is a pure function of t', () => {
  const s = scene(1);
  assert.deepEqual(evaluate(s, 12.5), evaluate(s, 12.5));
  const a = evaluate(s, 0), b = evaluate(s, 10);
  assert.ok(Math.abs(b.sources[0].pos[2] - a.sources[0].pos[2] - (50 / 3.6) * 10) < 1e-6);
  assert.ok(a.camera.eye[1] > b.camera.eye[1], 'crane_down descends');
});

test('night is dark, noon is bright', () => {
  const night = evaluate(compile('scene("n") { environment { time: 23:30 } }').scene!, 0).env;
  const noon = evaluate(compile('scene("d") { environment { time: 12:00 } }').scene!, 0).env;
  assert.ok(night.night > 0.99 && noon.night < 0.01);
  assert.ok(noon.sunIntensity > night.sunIntensity * 5);
});
