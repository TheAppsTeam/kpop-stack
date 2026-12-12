import { test } from 'node:test';
import assert from 'node:assert/strict';
import { compile, compileBlocks } from '../src/psl/compile.ts';
import { parse } from '../src/psl/parser.ts';
import { applyPatch } from '../src/psl/merge.ts';
import { printDocument } from '../src/psl/printer.ts';

const NIGHT_CITY = `scene("Night City") {
    seed: 84721
    duration: 30
    style: cinematic
    quality: adaptive
    world { type: procedural_city area: 4000 buildings: 1200 architecture: modern density: 0.85 }
    environment { time: 23:30 weather: rain rain_intensity: 0.75 fog: 0.12 wind: 0.3 }
    vehicle("hero_car") { generator: sedan color: black material: metallic speed: 45 follow: main_road }
    camera { lens: 35mm movement: crane_down target: hero_car start: 0 end: 30 depth_of_field: true motion_blur: true }
    audio { rain: procedural traffic: procedural engine: procedural spatial: true reverb: environment }
}`;

test('the reference Night City scene compiles', () => {
  const r = compile(NIGHT_CITY);
  assert.ok(r.scene, JSON.stringify(r.diagnostics));
  assert.equal(r.diagnostics.filter((d) => d.severity === 'error').length, 0);
  assert.equal(r.scene.name, 'Night City');
  assert.equal(r.scene.environment.time, 23.5);
  assert.equal(r.scene.cameras[0].lens, 35);
  assert.equal(r.scene.cameras[0].target, 'hero_car');
  assert.equal(r.scene.vehicles[0].speed, 45);
  // Depth of field and motion blur are rendered now: no "planned" warnings.
  assert.equal(r.diagnostics.filter((d) => d.severity === 'warning').length, 0);
});

test('defaults fill unspecified properties', () => {
  const r = compile('scene("x") { }');
  assert.ok(r.scene);
  assert.equal(r.scene.world.type, 'procedural_city');
  assert.equal(r.scene.environment.weather, 'clear');
});

test('syntax errors carry line and column', () => {
  const r = compile('scene("x") {\n  seed: 1\n  world {\n');
  assert.equal(r.scene, null);
  assert.equal(r.diagnostics[0].severity, 'error');
  assert.match(r.diagnostics[0].message, /not closed/);
});

test('unknown properties get a suggestion', () => {
  const r = compile('scene("x") { environment { wether: rain } }');
  assert.equal(r.scene, null);
  assert.match(r.diagnostics[0].message, /did you mean 'weather'/);
  assert.equal(r.diagnostics[0].line, 1);
});

test('bad enum values, units and references are rejected', () => {
  const r = compile('scene("x") { style: anime camera { lens: 35kg target: ghost } }');
  const msgs = r.diagnostics.map((d) => d.message).join('\n');
  assert.match(msgs, /style: expected one of/);
  assert.match(msgs, /unit 'kg' is not allowed/);
  assert.match(msgs, /target 'ghost' does not exist/);
});

test('out of range numbers are clamped with a warning', () => {
  const r = compile('scene("x") { environment { fog: 7 } }');
  assert.ok(r.scene);
  assert.equal(r.scene.environment.fog, 1);
  assert.equal(r.diagnostics[0].severity, 'warning');
});

test('units convert', () => {
  const r = compile('scene("x") { duration: 2min world { area: 3km } vehicle("v") { speed: 10ms } }');
  assert.ok(r.scene);
  assert.equal(r.scene.duration, 120);
  assert.equal(r.scene.world.area, 3000);
  assert.equal(r.scene.vehicles[0].speed, 36);
});

test('a patch changes only what it names', () => {
  const base = parse(NIGHT_CITY).blocks;
  const p = parse('environment { weather: snow }\nvehicle("taxi") { color: yellow }').blocks;
  const merged = applyPatch(base, p);
  const s = compileBlocks(merged);
  assert.ok(s);
  assert.equal(s.environment.weather, 'snow');
  assert.equal(s.environment.time, 23.5);
  assert.deepEqual(s.vehicles.map((v) => v.name), ['hero_car', 'taxi']);
  assert.equal(compileBlocks(parse('scene("Night City") {}').blocks)?.environment.weather, 'clear');
});

test('a patch can remove a block', () => {
  const base = parse(NIGHT_CITY).blocks;
  const merged = applyPatch(base, parse('camera { remove: true }\nvehicle("hero_car") { remove: true }').blocks);
  const s = compileBlocks(merged);
  assert.ok(s);
  assert.equal(s.vehicles.length, 0);
  assert.equal(s.cameras.length, 0);
});

test('printing and re-parsing is lossless', () => {
  const a = parse(NIGHT_CITY).blocks;
  const b = parse(printDocument(a)).blocks;
  assert.deepEqual(compileBlocks(a), compileBlocks(b));
});
