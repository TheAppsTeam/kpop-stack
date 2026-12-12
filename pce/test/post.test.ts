import { test } from 'node:test';
import assert from 'node:assert/strict';
import { cocPixels, lensParams } from '../src/render/lens.ts';
import { subframeTimes } from '../src/export/film.ts';
import { compile } from '../src/psl/compile.ts';
import { evaluate, shutterHalf } from '../src/timeline/evaluate.ts';

const cam = (lens: number, aperture: number, focus: number) => ({ lens, aperture, focus, dof: true });

test('thin lens: the focus plane is sharp, blur grows away from it', () => {
  const p = lensParams(cam(50, 2, 5), 1080);
  assert.equal(cocPixels(p, 5), 0);
  assert.ok(cocPixels(p, 2) > cocPixels(p, 4));
  assert.ok(cocPixels(p, 50) > cocPixels(p, 10));
  // 50 mm f/2 focused at 5 m: background at infinity ≈ 0.025·0.05/4.95 m on a 24 mm sensor.
  assert.ok(Math.abs(p.scale - ((0.025 * 0.05) / 4.95 / 0.024) * 1080) < 1e-9);
});

test('thin lens: longer lens and wider aperture blur more, CoC is capped', () => {
  const wide = lensParams(cam(24, 8, 10), 1080), tele = lensParams(cam(85, 1.4, 10), 1080);
  assert.ok(tele.scale > wide.scale * 20);
  assert.equal(cocPixels(tele, 0.3), tele.max);
  assert.ok(!lensParams({ ...cam(24, 16, 1000) }, 1080).on, 'negligible blur is skipped');
});

test('autofocus follows the camera target; an explicit focus wins', () => {
  const base = `scene("f") { vehicle("car") { speed: 30 } camera { movement: orbit target: car lens: 85mm depth_of_field: true`;
  const auto = evaluate(compile(base + ' } }').scene!, 2).camera;
  const d = Math.hypot(...auto.eye.map((e, i) => auto.target[i] - e) as [number, number, number]);
  assert.ok(Math.abs(auto.focus - d) < 1e-9);
  assert.equal(evaluate(compile(base + ' focus: 7m } }').scene!, 2).camera.focus, 7);
});

test('motion blur sub-frames span the shutter and never cross a cut', () => {
  const s = compile(`scene("m") {
    duration: 10s
    camera { movement: static start: 0 end: 4 motion_blur: true shutter: 180 }
    camera { movement: orbit start: 4 end: 10 motion_blur: true }
  }`).scene!;
  const half = shutterHalf({ shutter: 180 }, 24);
  assert.equal(half, 1 / 96);
  const ts = subframeTimes(s, 2, 24, 8);
  assert.equal(ts.length, 8);
  assert.ok(Math.min(...ts) > 2 - half && Math.max(...ts) < 2 + half);
  assert.ok(Math.abs(ts.reduce((a, b) => a + b, 0) / 8 - 2) < 1e-12, 'centred on the frame time');
  // Just after the cut at 4 s: the first half of the shutter would see the previous shot.
  const cut = subframeTimes(s, 4, 24, 8);
  assert.ok(cut.every((t) => t >= 4));
  assert.ok(subframeTimes(s, 0, 24, 8).every((t) => t >= 0), 'not before the film starts');
});
