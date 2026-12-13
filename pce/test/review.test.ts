import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { reviewMoments, reviewScene, reviewText } from '../src/ai/review.ts';
import { frameIssue, lumaStats } from '../src/ai/sheet.ts';
import { compile, type SceneDesc } from '../src/psl/compile.ts';
import { buildWorld } from '../src/world/generate.ts';

const scene = (src: string): SceneDesc => {
  const r = compile(src);
  assert.ok(r.scene, JSON.stringify(r.diagnostics));
  assert.deepEqual(r.diagnostics.filter((d) => d.severity === 'error'), []);
  return r.scene!;
};
const review = (s: SceneDesc) => reviewScene(s, buildWorld(s));

// A car parked on an open field at z = -50 (start_offset 0 puts it 5 % of the area behind 0).
const field = (camera: string, extra = '', env = '') => scene(`scene("t") {
  seed: 1
  duration: 10s
  world { type: open_field area: 1000 trees: 0 }
  environment { time: 12:00 ${env} }
  vehicle("car") { generator: sedan speed: 0 }
  ${extra}
  camera { movement: static target: car ${camera} }
}`);

test('review moments: start, middle and end of every shot that shows', () => {
  const s = scene(`scene("m") { duration: 10s
    camera { movement: orbit start: 0s }
    camera { movement: orbit start: 4s }
    camera { movement: orbit start: 4s }
  }`);
  assert.deepEqual(reviewMoments(s), [
    { t: 0.05, shot: 0, }, { t: 2, shot: 0 }, { t: 3.95, shot: 0 },
    { t: 4.05, shot: 2 }, { t: 7, shot: 2 }, { t: 9.95, shot: 2 },
  ]);
  // Too many for the budget: the middle of each shot.
  assert.deepEqual(reviewMoments(s, 4).map((m) => m.t), [2, 7]);
  assert.deepEqual(reviewMoments(scene('scene("d") { duration: 6s }')), [{ t: 0.05, shot: -1 }, { t: 3, shot: -1 }, { t: 5.95, shot: -1 }]);
});

test('review: a clear view of the target has no problems', () => {
  const r = review(field('position: [6, 1.6, -40]'));
  assert.equal(r.problems, 0, reviewText(r));
  const m = r.moments[0];
  assert.equal(m.target, 'car');
  assert.equal(m.blocked, 0);
  assert.ok(m.distance > 9 && m.distance < 15, String(m.distance));
  assert.ok(m.screen > 0.2 && m.screen < 1, String(m.screen));
});

test('review: a wall between the camera and the target', () => {
  const r = review(field('position: [0, 2, -20]', 'object("wall") { shape: box position: [0, 4, -35] size: [30, 8, 1] }'));
  assert.equal(r.moments.length, 3);
  for (const m of r.moments) {
    assert.equal(m.blocked, m.rays);
    assert.deepEqual(m.blockers, ['wall']);
    assert.match(m.problems.join(), /shot 1: The target "car" is hidden behind wall/);
  }
  assert.match(reviewText(r), /PROBLEM/);
});

test('review: the camera inside an object, the target lost in fog, tiny and far', () => {
  const inside = review(field('position: [0, 2, -35]', 'object("hut") { shape: box position: [0, 3, -35] size: [6, 6, 6] }'));
  assert.match(inside.moments[0].problems.join(), /camera is inside "hut"/);
  const fog = review(field('position: [0, 2, 150]', '', 'weather: fog fog: 1'));
  assert.match(fog.moments[0].problems.join(), /lost in the fog at 200 m/);
  const far = review(field('position: [0, 30, 450]'));
  assert.equal(far.problems, 0);
  assert.match(far.moments[0].notes.join(), /tiny: 0\.\d% of the frame height at 50\d m/);
});

test('review: a car that drives off the end of the world', () => {
  const s = scene(`scene("w") { duration: 20s world { type: open_field area: 400 trees: 0 }
    vehicle("car") { generator: sedan speed: 100 }
    camera { movement: follow target: car }
  }`);
  const r = review(s);
  assert.match(r.moments.at(-1)!.notes.join(), /"car" reached the end of the world \(area 400 m\) at about (7\.9|8\.0)s/);
});

test('review: the landscape example sees its car; the old camera lost it behind a hill', () => {
  const src = readFileSync(new URL('../examples/mountain-lake.psl', import.meta.url), 'utf8');
  const good = review(scene(src));
  assert.equal(good.problems, 0, reviewText(good));
  // The first version of the example filmed from here: at the end the car is behind the hill.
  const old = review(scene(src.replace(/animate\("position"\) \{[^}]*\}/, 'position: [140, 5, -560]')));
  const end = old.moments.at(-1)!;
  assert.equal(end.blocked, end.rays);
  assert.deepEqual(end.blockers, ['terrain']);
  assert.match(reviewText(old), /t=23\.95s shot 1: The target "car" is hidden behind terrain/);
});

test('frame check: black, blown-out and empty frames', () => {
  const px = (f: (i: number) => number) => Uint8Array.from({ length: 64 * 64 * 4 }, (_, i) => (i % 4 === 3 ? 255 : f(i >> 2)));
  const black = lumaStats(px(() => 3));
  assert.ok(black.luma < 0.02 && black.spread < 1e-9);
  assert.match(frameIssue(black.luma, black.spread)!, /almost black/);
  const white = lumaStats(px(() => 250));
  assert.match(frameIssue(white.luma, white.spread)!, /almost white/);
  const grey = lumaStats(px(() => 128));
  assert.match(frameIssue(grey.luma, grey.spread)!, /almost uniform/);
  const picture = lumaStats(px((i) => (i % 64 < 32 ? 40 : 200)));
  assert.ok(Math.abs(picture.luma - 0.471) < 0.01, String(picture.luma));
  assert.equal(frameIssue(picture.luma, picture.spread), null);
});
