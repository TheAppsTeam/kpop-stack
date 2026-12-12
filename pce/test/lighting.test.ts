import { test } from 'node:test';
import assert from 'node:assert/strict';
import { frustumPlanes, lookAt, multiply, perspective, type Vec3 } from '../src/core/math.ts';
import { compile } from '../src/psl/compile.ts';
import { FLOATS_PER_LIGHT, packLights } from '../src/render/lights.ts';
import { evaluate } from '../src/timeline/evaluate.ts';
import { buildWorld } from '../src/world/generate.ts';
import { obj, type Obj } from '../src/world/object.ts';

const eye: Vec3 = [0, 5, -20];
const planes = frustumPlanes(multiply(perspective(1, 16 / 9, 0.3, 8000), lookAt(eye, [0, 0, 0])));
const lamp = (z: number): Obj => ({ ...obj('sphere', [0, 7, z], [0.6, 0.6, 0.6], [1, 1, 1]), light: { c: [1, 1, 1], i: 50, r: 20, night: true } });
const head = (z: number): Obj => ({ ...obj('sphere', [0, 0.7, z], [0.3, 0.3, 0.3], [1, 1, 1]), light: { c: [1, 1, 1], i: 100, r: 40, dir: [0, 0, 1], cone: [10, 30] } });

test('street lamps are off by day, on at night; vehicle lights are dimmed by day', () => {
  assert.equal(packLights([lamp(0)], 0, planes, eye, 64).count, 0);
  assert.equal(packLights([lamp(0)], 1, planes, eye, 64).count, 1);
  const day = packLights([head(0)], 0, planes, eye, 64).data[4];
  const night = packLights([head(0)], 1, planes, eye, 64).data[4];
  assert.ok(day > 0 && day < night * 0.2);
});

test('lights behind the camera are dropped, the nearest are kept first', () => {
  const r = packLights([lamp(300), lamp(10), lamp(-200), lamp(50)], 1, planes, eye, 64);
  assert.equal(r.count, 3);
  assert.deepEqual([0, 1, 2].map((i) => r.data[i * FLOATS_PER_LIGHT + 2]), [10, 50, 300]);
});

test('the light count is capped', () => {
  const many = Array.from({ length: 100 }, (_, i) => lamp(i * 3));
  assert.equal(packLights(many, 1, planes, eye, 64).count, 64);
});

test('spot lights carry their cone, point lights are marked omnidirectional', () => {
  const r = packLights([head(5), lamp(6)], 1, planes, eye, 64);
  const spot = r.data.subarray(0, FLOATS_PER_LIGHT), point = r.data.subarray(FLOATS_PER_LIGHT, 2 * FLOATS_PER_LIGHT);
  assert.ok(Math.abs(spot[7] - Math.cos(Math.PI / 6)) < 1e-6 && Math.abs(spot[11] - Math.cos(Math.PI / 18)) < 1e-6);
  assert.equal(point[7], -2);
});

test('city lamps and vehicles emit lights; headlights follow the PSL switch', () => {
  const on = compile('scene("c") { world { area: 600 buildings: 50 } vehicle("car") { } }').scene!;
  assert.ok(buildWorld(on).statics.filter((o) => o.light?.night).length > 10);
  assert.equal(evaluate(on, 0).dynamic.filter((o) => o.light).length, 4);
  const off = compile('scene("c") { vehicle("car") { headlights: false } }').scene!;
  assert.equal(evaluate(off, 0).dynamic.filter((o) => o.light).length, 0);
});
