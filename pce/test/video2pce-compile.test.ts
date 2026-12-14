// Video2PCE end to end on the synthetic film, whose content is known exactly: cuts, camera,
// objects with identities, fidelity of the program, edits, the montage audit. The compile runs
// once (reduced budgets, about 7 s) and every test reads its result.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import type { FrameSource } from '../src/video2pce/analyze.ts';
import { compileVideo, type CompileOptions } from '../src/video2pce/compile.ts';
import { programFromDSL, programToDSL } from '../src/video2pce/dsl.ts';
import { type Img, makeImg } from '../src/video2pce/image.ts';
import { type Program, programFromJSON, programToJSON } from '../src/video2pce/ir.ts';
import { psnr } from '../src/video2pce/metrics.ts';
import { renderProgram } from '../src/video2pce/render.ts';
import { audit } from '../src/video2pce/sokolov.ts';
import { renderStyled } from '../src/video2pce/styles.ts';
import { SYNTH_FPS, SYNTH_TRUTH, syntheticAudio, syntheticSource } from '../src/video2pce/synthetic.ts';
import { setEdits, setTrackEdit } from '../src/video2pce/timeline.ts';

const FAST: Partial<CompileOptions> = {
  workHeight: 144, plateSplats: 250, plateIters: 8, objectSplats: 24, objectIters: 6, maxKeys: 10, keysPerSecond: 3,
};
const SR = 16000;
const compiled: Promise<Program> = compileVideo(syntheticSource(640, 360), { ...FAST, name: 'synthetic', audio: { pcm: syntheticAudio(SR), sampleRate: SR } });

/** The frame a sample at time t shows: the film is quantised to 30 fps like a decoded video. */
const shown = (t: number) => Math.floor(t * SYNTH_FPS + 1e-6) / SYNTH_FPS;
const W = 160, H = 90;
const mirror = (im: Img): Img => {
  const out = makeImg(im.w, im.h, 3);
  for (let y = 0; y < im.h; y++) for (let x = 0; x < im.w; x++) for (let c = 0; c < 3; c++) out.data[(y * im.w + x) * 3 + c] = im.data[(y * im.w + im.w - 1 - x) * 3 + c];
  return out;
};

test('four shots with the cuts at the right frames', async () => {
  const p = await compiled;
  assert.equal(p.shots.length, 4);
  assert.equal(p.clips.length, 4);
  SYNTH_TRUTH.cuts.forEach((c, i) => assert.ok(Math.abs(p.shots[i + 1].s0 - c) < 0.02, `cut ${i + 1}: ${p.shots[i + 1].s0} vs ${c}`));
  assert.equal(p.shots[0].s0, 0);
  assert.equal(p.shots[3].s1, 12);
});

test('the camera: still in shots 1–3, the pan and the zoom of shot 4', async () => {
  const p = await compiled;
  for (const s of p.shots.slice(0, 3)) {
    assert.ok(Math.hypot(...s.stats.pan) < 0.01, `${s.id} pan ${s.stats.pan}`);
    assert.ok(Math.abs(s.stats.zoom) < 0.005, `${s.id} zoom ${s.stats.zoom}`);
  }
  const s4 = p.shots[3].stats;
  // Panorama units per second × the zoom ≈ frame heights per second; ln-scale rate of 1 + 0.04 u.
  const wantPan = SYNTH_TRUTH.pan * SYNTH_TRUTH.zoomAt(10.6), wantZoom = 0.04 / SYNTH_TRUTH.zoomAt(10.6);
  assert.ok(Math.abs(s4.pan[0] - wantPan) < 0.02 && Math.abs(s4.pan[1]) < 0.01, `pan ${s4.pan} vs ${wantPan}`);
  assert.ok(Math.abs(s4.zoom - wantZoom) < 0.008, `zoom ${s4.zoom} vs ${wantZoom}`);
  assert.equal(p.shots[3].tracks.length, 0, 'no moving objects in the panorama');
});

test('objects keep their identities and follow the true paths', async () => {
  const p = await compiled;
  const [s1, s2, s3] = p.shots;
  assert.equal(s1.tracks.length, 1);
  for (const k of s1.tracks[0].keys) assert.ok(Math.abs(k.x - SYNTH_TRUTH.car(shown(k.t))[0]) < 0.03, `car at ${k.t}: ${k.x}`);
  assert.ok(s1.stats.motion0[0] > 0.35 && s1.stats.motion0[0] < 0.5, `car speed ${s1.stats.motion0}`);

  // Two balls pass each other: neither track swaps to the other ball.
  assert.equal(s2.tracks.length, 2);
  const right = s2.tracks.find((t) => t.keys.at(-1)!.x > t.keys[0].x)!, left = s2.tracks.find((t) => t !== right)!;
  assert.ok(right && left);
  for (const k of right.keys) {
    const [x, y] = SYNTH_TRUTH.balls(shown(k.t))[0];
    assert.ok(Math.hypot(k.x - x, k.y - y) < 0.03, `cyan at ${k.t}: ${k.x},${k.y} vs ${x},${y}`);
  }
  for (const k of left.keys) {
    const [x, y] = SYNTH_TRUTH.balls(shown(k.t))[1];
    assert.ok(Math.hypot(k.x - x, k.y - y) < 0.03, `magenta at ${k.t}: ${k.x},${k.y} vs ${x},${y}`);
  }
  assert.ok(right.color[2] > right.color[0] && left.color[0] > left.color[1], 'cyan and magenta');

  // The bouncing ball is one track through its bounces.
  assert.equal(s3.tracks.length, 1);
  const b = s3.tracks[0];
  assert.ok(b.keys.length >= 8);
  for (const k of b.keys) {
    const [x, y] = SYNTH_TRUTH.bounce(shown(k.t));
    assert.ok(Math.hypot(k.x - x, k.y - y) < 0.035, `ball at ${k.t}: ${k.x},${k.y} vs ${x},${y}`);
  }
});

test('the program reproduces the source at its keyframes', async () => {
  const p = await compiled;
  const min = [16, 32, 24, 29];
  p.shots.forEach((s, i) => {
    assert.ok(s.fidelity && s.fidelity.frames > 0);
    assert.ok(s.fidelity.psnr > min[i], `${s.id}: ${s.fidelity.psnr} dB`);
    assert.ok(s.fidelity.ssim > 0.55, `${s.id}: ssim ${s.fidelity.ssim}`);
  });
});

test('the soundtrack: onsets on the clicks and the cuts are on the beat', async () => {
  const p = await compiled;
  assert.ok(p.audio && p.audio.env.length === 1200);
  for (const c of SYNTH_TRUTH.cuts) assert.ok(p.audio.onsets.some((o) => Math.abs(o - c) < 0.02), `onset at ${c}`);
  const a = audit(p);
  assert.equal(a.cuts.length, 3);
  for (const c of a.cuts) assert.equal(c.findings.find((f) => f.rule === 5)!.status, 'ok', `cut at ${c.cut}`);
});

test('JSON and the DSL carry the compiled program without loss', async () => {
  const p = await compiled;
  const json = JSON.stringify(programToJSON(p));
  const { program: q, errors } = programFromJSON(JSON.parse(json));
  assert.deepEqual(errors, []);
  for (const t of [1, 4.5, 7.5, 10.5]) {
    const v = psnr(renderProgram(p, t, W, H).img, renderProgram(q!, t, W, H).img);
    assert.ok(v > 45, `t=${t}: ${v} dB`);
  }
  const back = programFromDSL(programToDSL(p), p);
  assert.deepEqual(back.diagnostics, []);
  assert.deepEqual(back.program!.clips, p.clips);
});

test('edits act on the scene: mirror, hidden object, locked camera', async () => {
  const p = await compiled;
  // flipX mirrors the frame.
  const flipped = renderProgram(setEdits(p, 0, { flipX: true }), 1.5, W, H).img;
  const plain = renderProgram(p, 1.5, W, H).img;
  assert.ok(psnr(flipped, mirror(plain)) > 35, `mirror ${psnr(flipped, mirror(plain))}`);
  // A hidden object leaves the clean background plate.
  const carId = p.shots[0].tracks[0].id;
  const hidden = renderProgram(setTrackEdit(p, 0, carId, { hidden: true }), 1.5, W, H).img;
  const bg = renderProgram(p, 1.5, W, H, { view: 'bg' }).img;
  assert.ok(psnr(hidden, bg) > 60);
  assert.ok(psnr(hidden, plain) < 35, 'the car was in the frame');
  // A locked camera holds the panorama still: the background no longer pans.
  const t0 = p.clips.slice(0, 3).reduce((s, c) => s + (c.out - c.in), 0);
  const source = [renderProgram(p, t0 + 0.4, W, H, { view: 'bg' }).img, renderProgram(p, t0 + 2.2, W, H, { view: 'bg' }).img];
  const lockedP = setEdits(p, 3, { camera: 'locked' });
  const locked = [renderProgram(lockedP, t0 + 0.4, W, H, { view: 'bg' }).img, renderProgram(lockedP, t0 + 2.2, W, H, { view: 'bg' }).img];
  assert.ok(psnr(source[0], source[1]) < 22, `source camera moves: ${psnr(source[0], source[1])}`);
  assert.ok(psnr(locked[0], locked[1]) > 40, `locked camera holds: ${psnr(locked[0], locked[1])}`);
});

test('restyles read the compiled objects and regions', async () => {
  const p = await compiled;
  for (const style of ['flat_vector', 'data_visualization', 'anime_cel', 'fui_hud']) {
    const q = setEdits(setEdits(p, 1, { style }), 2, { style });
    for (const t of [4.5, 7.5]) {
      const { img } = renderStyled(q, t, W, H);
      assert.ok(img.data.every((v) => Number.isFinite(v) && v >= 0 && v <= 1), `${style} at ${t}`);
    }
  }
});

test('a video without cuts is one shot, and compiling is deterministic', async () => {
  const film = syntheticSource(320, 180);
  // 1.5 s of the panorama: no cut may be invented.
  const part: FrameSource = { duration: 1.5, width: 320, height: 180, frame: (t, w, h) => film.frame(9.6 + t, w, h) };
  const opts: Partial<CompileOptions> = { ...FAST, workHeight: 90, plateSplats: 80, plateIters: 3, maxKeys: 4 };
  const a = await compileVideo(part, opts), b = await compileVideo(part, opts);
  assert.equal(a.shots.length, 1);
  assert.equal(JSON.stringify(programToJSON(a)), JSON.stringify(programToJSON(b)));
  const ctl = new AbortController();
  ctl.abort();
  await assert.rejects(compileVideo(part, { ...opts, signal: ctl.signal }), { name: 'AbortError' });
});
