import { test } from 'node:test';
import assert from 'node:assert/strict';
import { compile, compileBlocks } from '../src/psl/compile.ts';
import { parse } from '../src/psl/parser.ts';
import { printDocument } from '../src/psl/printer.ts';
import { applyPatch } from '../src/psl/merge.ts';
import { integrate, sample, type Curve, type Track } from '../src/timeline/animate.ts';
import { evaluate, sceneAt } from '../src/timeline/evaluate.ts';
import { buildWorld } from '../src/world/generate.ts';
import { vehiclePosition } from '../src/world/vehicles.ts';

const ok = (src: string) => {
  const r = compile(src);
  assert.ok(r.scene, JSON.stringify(r.diagnostics));
  return r.scene;
};
const errors = (src: string) => compile(src).diagnostics.filter((d) => d.severity === 'error').map((d) => d.message);
const near = (a: number, b: number, eps = 1e-6) => assert.ok(Math.abs(a - b) < eps, `${a} ≉ ${b}`);

test('keyframes parse, print and re-parse identically', () => {
  const src = `scene("k") {
    environment {
        animate("rain_intensity") {
            curve: linear
            0s: 0.8
            50%: 0.2 ease_out
            1min: 0
        }
    }
}
`;
  const a = parse(src);
  assert.deepEqual(a.diagnostics, []);
  const printed = printDocument(a.blocks);
  assert.equal(printed, src);
  assert.equal(printDocument(parse(printed).blocks), printed);
});

test('time of day runs forward through midnight', () => {
  const s = ok(`scene("n") { duration: 60s environment { time: 23:30 animate("time") { 0s: 23:30  100%: 05:40 } } }`);
  near(sceneAt(s, 0).environment.time, 23.5);
  near(sceneAt(s, 60).environment.time, 5 + 40 / 60);
  // Smooth with two keys eases in and out: the midpoint in time is the midpoint in value.
  near(sceneAt(s, 30).environment.time, ((23.5 + 29 + 40 / 60) / 2) % 24);
  assert.ok(evaluate(s, 30).env.night > 0.9, 'it is night at 02:35');
  assert.ok(evaluate(s, 60).env.night < evaluate(s, 30).env.night, 'dawn is lighter');
});

test('smooth curves never overshoot their keys', () => {
  const s = ok(`scene("r") { duration: 60s environment { weather: rain animate("rain_intensity") { 0s: 0.8  40s: 0.8  60s: 0 } } }`);
  for (let t = 0; t <= 40; t += 0.5) near(sceneAt(s, t).environment.rain_intensity, 0.8);
  let prev = 1;
  for (let t = 40; t <= 60; t += 0.25) {
    const v = sceneAt(s, t).environment.rain_intensity;
    assert.ok(v <= prev + 1e-12 && v >= 0, `monotone at ${t}`);
    prev = v;
  }
  // A middle key with rising neighbours is passed through without stopping.
  const tr: Track = { prop: 'x', kind: 'number', curve: 'smooth', keys: [{ t: 0, v: 0 }, { t: 1, v: 1 }, { t: 2, v: 2 }] };
  near(sample(tr, 1) as number, 1);
  assert.ok((sample(tr, 1.01) as number) - (sample(tr, 0.99) as number) > 0.015, 'keeps moving through the key');
});

test('every curve: integral matches numeric integration', () => {
  for (const curve of ['smooth', 'linear', 'ease_in', 'ease_out', 'ease_in_out', 'step'] as Curve[]) {
    const tr: Track = { prop: 'speed', kind: 'number', curve, keys: [{ t: 1, v: 10 }, { t: 3, v: 50 }, { t: 4, v: 20 }, { t: 7, v: 60 }] };
    for (const T of [0.5, 2.2, 3.7, 6, 9]) {
      const n = 20000;
      let sum = 0;
      for (let i = 0; i < n; i++) sum += (sample(tr, ((i + 0.5) / n) * T) as number) * (T / n);
      near(integrate(tr, T), sum, curve === 'step' ? 0.05 : 1e-4); // the midpoint rule blurs step jumps
    }
  }
});

test('a speed curve moves the car continuously and exactly', () => {
  const s = ok(`scene("v") { duration: 10s world { area: 5000 } vehicle("car") { speed: 0 animate("speed") { 0s: 0  4s: 72 } } }`);
  const v = s.vehicles[0];
  // ∫₀² 20·smoothstep(t/4) dt = 80·∫₀^½ (3s² − 2s³) ds = 7.5 m
  near(vehiclePosition(v, 5000, 2)[2] - vehiclePosition(v, 5000, 0)[2], 7.5, 1e-9);
  // After the ramp: 20 m/s. Distance over the ramp = 4 s × ½ × 20 m/s = 40 m.
  near(vehiclePosition(v, 5000, 6)[2] - vehiclePosition(v, 5000, 0)[2], 40 + 2 * 20, 1e-9);
  let prev = vehiclePosition(v, 5000, 0)[2];
  for (let t = 0.05; t < 10; t += 0.05) {
    const z = vehiclePosition(v, 5000, t)[2];
    assert.ok(z - prev >= 0 && z - prev < 20 * 0.05 + 1e-9, `no jump at ${t}`);
    prev = z;
  }
  near(evaluate(s, 6).sources[0].speed, 72);
});

test('discrete properties hold until the next key; names are checked', () => {
  const s = ok(`scene("d") { duration: 20s
    vehicle("a") { } vehicle("b") { lane: 3 }
    environment { animate("weather") { 0s: rain  10s: clear } }
    camera { movement: follow target: a animate("target") { 0s: a  12s: b } } }`);
  assert.equal(sceneAt(s, 9.99).environment.weather, 'rain');
  assert.equal(sceneAt(s, 10).environment.weather, 'clear');
  assert.equal(sceneAt(s, 13).cameras[0].target, 'b');
  assert.ok(errors(`scene("d") { vehicle("a") { } camera { target: a animate("target") { 0s: a 5s: bus } } }`)
    .some((m) => m.includes("'bus' does not exist")));
});

test('animated objects are posed per frame, not baked into the world', () => {
  const s = ok(`scene("o") { duration: 10s world { buildings: 0 trees: 0 }
    object("orb") { shape: sphere position: [0, 2, 0] emissive: 5 animate("position") { 0s: [0, 2, 0]  10s: [0, 12, 0] linear } }
    object("box") { } }`);
  const world = buildWorld(s).statics;
  assert.equal(world.filter((o) => o.mesh === 'sphere' && o.e === 5).length, 0);
  const at5 = evaluate(s, 5).dynamic.find((o) => o.mesh === 'sphere');
  assert.ok(at5);
  near(at5.p[1], 7);
});

test('animation errors are reported with suggestions', () => {
  const e = (body: string) => errors(`scene("e") { duration: 10s ${body} }`);
  assert.ok(e('environment { animate("rain") { 0s: 1 } }').some((m) => m.includes("did you mean 'rain_intensity'")));
  assert.ok(e('environment { animate("fog") { curve: bouncy 0s: 1 } }').some((m) => m.includes("unknown curve 'bouncy'")));
  assert.ok(e('environment { animate("fog") { 0s: 1 smoth } }').some((m) => m.includes("did you mean 'smooth'")));
  assert.ok(e('camera { animate("start") { 0s: 1 } }').some((m) => m.includes("'start' cannot be animated")));
  assert.ok(e('world { animate("area") { 0s: 100 } }').some((m) => m.includes('cannot be animated')));
  assert.ok(e('environment { animate("fog") { } }').some((m) => m.includes('at least one keyframe')));
  assert.ok(e('environment { animate("fog") { 2h: 1 } }').some((m) => m.includes("unit 'h'")));
  assert.ok(e('environment { animat("fog") { 0s: 1 } }').some((m) => m.includes("did you mean 'animate'")));
  const p = parse('scene("x") { environment { animate("time") { 10:30: 1 } } }');
  assert.ok(p.diagnostics[0].message.includes('needs a unit'));
  const late = compile('scene("l") { duration: 10s environment { animate("fog") { 0s: 0 20s: 1 } } }');
  assert.ok(late.scene && late.diagnostics.some((d) => d.severity === 'warning' && d.message.includes('after the end')));
});

test('patches add or replace single keyframes', () => {
  const base = parse(`scene("p") { duration: 60s environment { animate("time") { 0s: 22:00  60s: 23:00 } } }`).blocks;
  const merged = applyPatch(base, parse(`environment { animate("time") { 60s: 04:00  30s: 01:00 } }`).blocks);
  const s = compileBlocks(merged);
  assert.ok(s);
  const keys = s.environment.anim!.time.keys;
  assert.deepEqual(keys.map((k) => k.t), [0, 30, 60]);
  near(sceneAt(s, 60).environment.time, 4);
  // Removing the animate block returns to the static value.
  const removed = compileBlocks(applyPatch(merged, parse(`environment { animate("time") { remove: true } }`).blocks));
  assert.ok(removed && !removed.animated);
});

test('a static scene is returned as is (no per-frame copies)', () => {
  const s = ok('scene("s") { }');
  assert.equal(sceneAt(s, 3), s);
});

test('the animation examples in the AI system prompt compile', async () => {
  const { systemPrompt } = await import('../src/ai/prompt.ts');
  const p = systemPrompt();
  const section = p.slice(p.indexOf('# Animation'), p.indexOf('- Keyframe times'));
  const code = section.split('\n').filter((l) => l.startsWith('    ')).join('\n');
  assert.ok(code.includes('animate('));
  const s = ok(`scene("prompt") { duration: 60s\n${code}\n}`);
  assert.ok(s.animated && s.environment.anim?.time && s.vehicles[0].anim?.speed && s.cameras[0].anim?.position);
});
