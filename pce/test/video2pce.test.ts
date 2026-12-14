// Video2PCE without a compile: geometry, the spring, cuts, audio, fitting, regions, the timeline,
// the edit DSL, the montage audit and the style registry. A hand-made program stands in for the
// compiler's output; test/video2pce-compile.test.ts compiles the synthetic film.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  detectCuts, detectOnsets, estimateMotion, rmsEnvelope, springSmooth, springStep,
} from '../src/video2pce/analyze.ts';
import { applyDSLPatch, programFromDSL, programToDSL } from '../src/video2pce/dsl.ts';
import {
  applySim, composeSim, fitSim, invertSim, marchingSquares, offsetPolygon, polyArea, type Sim,
} from '../src/video2pce/geom.ts';
import { fromRGBA, type Img, lumaOf, makeImg, resize } from '../src/video2pce/image.ts';
import {
  defaultEdits, IR_VERSION, type Program, programDuration, programFromJSON, programToJSON, scaleClass, type Shot,
} from '../src/video2pce/ir.ts';
import { psnr, ssim } from '../src/video2pce/metrics.ts';
import { extractRegions, renderRegions } from '../src/video2pce/regions.ts';
import { renderProgram } from '../src/video2pce/render.ts';
import { applyFix, audit, auditCut } from '../src/video2pce/sokolov.ts';
import { emptySplats, fitLayer } from '../src/video2pce/splats.ts';
import { CLIP_STYLES, renderStyled, STYLES } from '../src/video2pce/styles.ts';
import { SYNTH_TRUTH, syntheticAudio, syntheticFrame } from '../src/video2pce/synthetic.ts';
import { duplicate, joinNext, locate, move, remove, setEdits, setSpeed, splitAt, trim } from '../src/video2pce/timeline.ts';
import { clipKeyframes, edlSoundtrack } from '../src/video2pce/export.ts';
import { STYLE_RU } from '../src/video2pce/studio/ru.ts';

const frame = (t: number, w: number, h: number): Img => fromRGBA(syntheticFrame(t, w, h), w, h);

// ---------------------------------------------------------------- a hand-made program

/** A shot with a flat plate of one colour and one object moving at `vx` frame heights per second. */
function shot(id: string, s0: number, s1: number, color: [number, number, number], opts: { vx?: number; luma?: number; subject?: number } = {}): Shot {
  const vx = opts.vx ?? 0, subject = opts.subject ?? 0;
  const mesh = { w: 2, h: 2, colors: new Float32Array([...color, ...color, ...color, ...color]) };
  const r = subject / 2;
  const contour: number[] = [];
  for (let i = 0; i < 16; i++) contour.push(r * Math.cos((i / 16) * 2 * Math.PI), r * Math.sin((i / 16) * 2 * Math.PI));
  const objLayer = { rect: [-r, -r, r, r] as [number, number, number, number], mesh: { w: 2, h: 2, colors: new Float32Array(12).fill(0.9) }, splats: emptySplats() };
  const tracks = subject ? [{
    id: 't1', color: [0.9, 0.9, 0.9] as [number, number, number], area: Math.PI * r * r / (16 / 9), t0: s0, t1: s1,
    keys: [s0, s1].map((t) => ({ t, x: 0.4 + vx * (t - s0), y: 0.5, contour, layer: objLayer })),
  }] : [];
  const luma = opts.luma ?? 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2];
  return {
    id, s0, s1,
    cams: [{ t: s0, s: 1, r: 0, x: 0, y: 0 }, { t: s1, s: 1, r: 0, x: 0, y: 0 }],
    plate: { rect: [0, 0, 16 / 9, 1], mesh, splats: emptySplats() },
    tracks,
    palette: [{ color, share: 0.6 }, { color: [0.5, 0.5, 0.5], share: 0.3 }, { color: [1, 1, 1], share: 0.1 }],
    stats: {
      luma0: luma, luma1: luma, focal0: [0.5, 0.5], focal1: [0.5, 0.5],
      motion0: [vx, 0], motion1: [vx, 0], subject, scale: scaleClass(subject), mass: subject ? Math.PI * r * r / (16 / 9) : 0,
      pan: [0, 0], zoom: 0,
    },
    fidelity: null,
  };
}

function program(): Program {
  const shots = [
    shot('s1', 0, 2, [0.2, 0.3, 0.6], { vx: 0.4, subject: 0.3 }),
    shot('s2', 2, 4, [0.6, 0.3, 0.2], { vx: 0.4, subject: 0.5 }),
    shot('s3', 4, 6, [0.25, 0.5, 0.25]),
  ];
  return {
    version: IR_VERSION, name: 'test', source: { name: 'test.mp4', width: 640, height: 360, duration: 6, hasAudio: true },
    aspect: 16 / 9, analysis: { fps: 6, workHeight: 180, zeta: 0.86, omega: 10.5 },
    audio: { env: [], onsets: [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5] },
    shots,
    clips: shots.map((s, i) => ({ id: `c${i + 1}`, shot: s.id, in: s.s0, out: s.s1, speed: 1, edits: defaultEdits() })),
  };
}

// ---------------------------------------------------------------- geometry

test('similarities: fit, compose and invert', () => {
  const m: Sim = { s: 1.2, r: 0.3, x: 0.1, y: -0.2 };
  const src = [0, 0, 1, 0, 0, 1, 1, 1, 0.3, 0.7];
  const dst: number[] = [];
  for (let i = 0; i < src.length; i += 2) dst.push(...applySim(m, src[i], src[i + 1]));
  const f = fitSim(src, dst);
  for (const k of ['s', 'r', 'x', 'y'] as const) assert.ok(Math.abs(f[k] - m[k]) < 1e-9, k);
  const id = composeSim(invertSim(m), m);
  const [x, y] = applySim(id, 0.4, 0.9);
  assert.ok(Math.abs(x - 0.4) < 1e-12 && Math.abs(y - 0.9) < 1e-12);
});

test('marching squares outlines a disc and offsetPolygon grows it', () => {
  const W = 64, H = 64, R = 20;
  const mask = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) mask[y * W + x] = (x + 0.5 - 32) ** 2 + (y + 0.5 - 32) ** 2 < R * R ? 1 : 0;
  const loops = marchingSquares(mask, W, H);
  assert.equal(loops.length, 1);
  const a = Math.abs(polyArea(loops[0]));
  assert.ok(Math.abs(a - Math.PI * R * R) / (Math.PI * R * R) < 0.02, `area ${a}`);
  const grown = Math.abs(polyArea(offsetPolygon(loops[0], 1)));
  assert.ok(Math.abs(grown - Math.PI * (R + 1) ** 2) / (Math.PI * (R + 1) ** 2) < 0.03, `grown ${grown}`);
});

// ---------------------------------------------------------------- the spring (ζ 0.86, ω 10.5)

test('the spring is solved exactly: stable at the MVP step where semi-implicit Euler diverges', () => {
  const zeta = 0.86, omega = 10.5, dt = 0.16;
  // The MVP's update (semi-implicit Euler) at its 0.16 s sample step: |x| grows without bound.
  let x = 0.5, v = 0;
  const target = 0.6;
  let euler = 0;
  for (let i = 0; i < 6; i++) {
    v += (-2 * zeta * omega * v - omega * omega * (x - target)) * dt;
    x += v * dt;
    euler = Math.max(euler, Math.abs(x - target));
  }
  assert.ok(euler > 100, `Euler stays bounded? ${euler}`);
  // The exact step settles monotonically enough: never further than the start, converging.
  let xs = 0.5, vs = 0, worst = 0;
  for (let i = 0; i < 20; i++) {
    [xs, vs] = springStep(xs, vs, target, dt, zeta, omega);
    worst = Math.max(worst, Math.abs(xs - target));
  }
  assert.ok(worst <= 0.1 + 1e-9, `overshoot ${worst}`);
  assert.ok(Math.abs(xs - target) < 1e-6);
});

test('springSmooth removes jitter but keeps a straight motion (no lag, no end compression)', () => {
  const times = Array.from({ length: 30 }, (_, i) => i / 6);
  const line = times.map((t) => 0.2 + 0.4 * t);
  const out = springSmooth(times, line);
  for (let i = 0; i < times.length; i++) assert.ok(Math.abs(out[i] - line[i]) < 1e-9, `t=${times[i]}`);
  const noisy = line.map((v, i) => v + (i % 2 ? 0.01 : -0.01));
  const sm = springSmooth(times, noisy);
  const err = (a: number[]) => Math.sqrt(a.reduce((s, v, i) => s + (v - line[i]) ** 2, 0) / a.length);
  assert.ok(err(sm) < err(noisy) * 0.6, `${err(sm)} vs ${err(noisy)}`);
});

// ---------------------------------------------------------------- cuts, motion, audio

test('cuts are found at histogram jumps, not invented when there are none', () => {
  const times = Array.from({ length: 24 }, (_, i) => i / 6);
  const h = (k: number) => { const a = new Float32Array(64); a[k] = 1; return a; };
  assert.deepEqual(detectCuts(times.map(() => h(3)), times), []);
  // Indices of the samples that start a new shot.
  const cuts = detectCuts(times.map((t) => h(t < 2.1 ? 3 : 40)), times);
  assert.deepEqual(cuts, [13]);
  // A one-sample flash is not a cut.
  assert.deepEqual(detectCuts(times.map((_, i) => h(i === 9 ? 40 : 3)), times), []);
});

test('global motion of the panorama pan is recovered between two frames', () => {
  const W = 320, H = 180;
  // Half a second apart: the camera pans 0.15 panorama units and zooms from ×1.032 to ×1.052.
  const { m } = estimateMotion(lumaOf(frame(10, W, H)), lumaOf(frame(10.5, W, H)));
  // m maps the later frame to the earlier one: u0 = a/2 + (u1 − a/2)·s0/s1 + 0.15·s0.
  const s0 = SYNTH_TRUTH.zoomAt(10), s1 = SYNTH_TRUTH.zoomAt(10.5), a = 16 / 9;
  const want = { s: s0 / s1, x: (a / 2) * (1 - s0 / s1) + SYNTH_TRUTH.pan * 0.5 * s0 };
  assert.ok(Math.abs(m.s - want.s) < 0.003, `s ${m.s} vs ${want.s}`);
  assert.ok(Math.abs(m.x - want.x) < 0.006, `x ${m.x} vs ${want.x}`);
  assert.ok(Math.abs(m.y) < 0.015, `y ${m.y}`);
});

test('a slow zoom over striped ground is not measured short (the aperture problem)', () => {
  // The field's stripes only tell motion across them; trusted along them too, they pulled the
  // zoom of shot 4 to 84 % of the truth, step after step.
  const W = 320, H = 180;
  let got = 0, want = 0;
  for (const t of [9.4, 10.067, 10.733, 11.4]) {
    const { m } = estimateMotion(lumaOf(frame(t, W, H)), lumaOf(frame(t + 1 / 6, W, H)));
    got += Math.log(m.s);
    want += Math.log(SYNTH_TRUTH.zoomAt(Math.floor(t * 30 + 1e-6) / 30) / SYNTH_TRUTH.zoomAt(Math.floor((t + 1 / 6) * 30 + 1e-6) / 30));
  }
  assert.ok(got / want > 0.92 && got / want < 1.08, `zoom measured at ${(got / want).toFixed(3)} of the truth`);
});

test('a ball flying sideways does not move a static camera', () => {
  // At the top of its arc the ball moves 11 px between samples, beyond the block search window:
  // its blocks match badly and must not drag the static colour-bar shot.
  const W = 320, H = 180;
  for (const t of [6.8, 8.133]) {
    const { m } = estimateMotion(lumaOf(frame(t - 1 / 6, W, H)), lumaOf(frame(t, W, H)));
    assert.ok(Math.abs(m.x) * H < 0.08 && Math.abs(m.y) * H < 0.08 && Math.abs(m.s - 1) < 5e-4, `t ${t}: ${JSON.stringify(m)}`);
  }
});

test('onsets of the soundtrack match the clicks (10 ms RMS envelope)', () => {
  const sr = 16000;
  const env = rmsEnvelope(syntheticAudio(sr), sr);
  assert.equal(env.length, Math.floor(12 / 0.01));
  const onsets = detectOnsets(env);
  let hit = 0;
  for (const c of SYNTH_TRUTH.clicks) if (onsets.some((o) => Math.abs(o - c) <= 0.02)) hit++;
  assert.ok(hit >= SYNTH_TRUTH.clicks.length - 3, `${hit}/${SYNTH_TRUTH.clicks.length}`);
  for (const o of onsets) assert.ok(SYNTH_TRUTH.clicks.some((c) => Math.abs(o - c) <= 0.06), `stray onset ${o}`);
});

// ---------------------------------------------------------------- fitting and regions

test('mesh + splats reproduce a frame (PSNR over 24 dB with a small budget)', () => {
  const W = 160, H = 90;
  const target = frame(4, W, H);
  const view = { ox: 0, oy: 0, k: H };
  const r = fitLayer(target, { view, rect: [0, 0, W / H, 1], meshW: 15, meshH: 9, splats: 200, iters: 10 });
  assert.ok(r.psnr > 24, `psnr ${r.psnr}`);
  assert.equal(r.splats.n, 200);
});

test('flat regions capture colour bars as polygons with sharp edges', () => {
  const W = 320, H = 180;
  const img = frame(7.0, W, H);
  const view = { ox: 0, oy: 0, k: H };
  const regions = extractRegions(img, view);
  assert.ok(regions.length >= 7, `${regions.length} regions`);
  const out = makeImg(W, H, 3);
  renderRegions(regions, out, view);
  // Inside the seven bars (above the ball, off the anti-aliased seams) the regions alone reproduce the frame.
  let err = 0, n = 0;
  for (let y = 5; y < 45; y++) for (let x = 0; x < W; x++) {
    const seam = ((x + 0.5) * 7) / W;
    if (Math.abs(seam - Math.round(seam)) * (W / 7) < 1.5) continue;
    const i = (y * W + x) * 3;
    for (let c = 0; c < 3; c++) err += (out.data[i + c] - img.data[i + c]) ** 2;
    n += 3;
  }
  assert.ok(10 * Math.log10(n / err) > 30, `bars ${10 * Math.log10(n / err)} dB`);
});

// ---------------------------------------------------------------- metrics and rendering

test('psnr and ssim: identical images score top, different ones lower', () => {
  const a = frame(1, 96, 54), b = frame(1, 96, 54), c = frame(5, 96, 54);
  assert.equal(psnr(a, b), 100);
  assert.ok(Math.abs(ssim(a, b) - 1) < 1e-9);
  assert.ok(psnr(a, c) < 20 && ssim(a, c) < 0.8);
  assert.equal(resize(a, 48, 27).w, 48);
});

test('a program renders deterministically and only from its data', () => {
  const p = program();
  const a = renderProgram(p, 1, 160, 90).img, b = renderProgram(structuredClone(p), 1, 160, 90).img;
  assert.deepEqual(a.data, b.data);
  // The plate is a flat blue, the object a light disc: both are in the frame.
  const px = (x: number, y: number) => Array.from(a.data.slice((y * 160 + x) * 3, (y * 160 + x) * 3 + 3));
  assert.deepEqual(px(5, 5).map((v) => Math.round(v * 10) / 10), [0.2, 0.3, 0.6]);
  const cx = Math.round((0.4 + 0.4 * 1) * 90), cy = 45;
  assert.ok(px(cx, cy)[0] > 0.85, `object ${px(cx, cy)}`);
});

test('the program survives a JSON round trip', () => {
  const p = program();
  const json = JSON.parse(JSON.stringify(programToJSON(p)));
  const { program: q, errors } = programFromJSON(json);
  assert.deepEqual(errors, []);
  assert.ok(q);
  assert.ok(psnr(renderProgram(p, 3, 160, 90).img, renderProgram(q, 3, 160, 90).img) > 50);
  const bad = programFromJSON({ ...json, clips: [{ ...json.clips[0], shot: 'nope' }] });
  assert.equal(bad.program, null);
  assert.ok(bad.errors.length > 0);
});

// ---------------------------------------------------------------- the timeline (EDL)

test('timeline edits keep every frame mapped to the same source time', () => {
  const p = program();
  const at = (q: Program, t: number) => { const l = locate(q, t)!; return [l.clip.shot, Math.round(l.s * 1e6) / 1e6]; };
  const split = splitAt(p, 1.25)!;
  assert.equal(split.clips.length, 4);
  for (const t of [0.3, 1.2, 1.3, 2.5, 5.9]) assert.deepEqual(at(split, t), at(p, t), `t=${t}`);
  const joined = joinNext(split, 0)!;
  assert.equal(joined.clips.length, 3);
  assert.deepEqual(joined.clips[0], p.clips[0]);
  assert.equal(joinNext(p, 0), null, 'different shots do not join');

  const trimmed = trim(p, 1, 'in', 2.5);
  assert.equal(trimmed.clips[1].in, 2.5);
  assert.equal(programDuration(trimmed), 5.5);
  assert.equal(trim(p, 1, 'in', 9).clips[1].in, 4 - 0.1, 'trims stop at the minimum clip length');
  const slow = setSpeed(p, 0, 0.5);
  assert.equal(programDuration(slow), 8);
  assert.deepEqual(at(slow, 2), ['s1', 1]);
  const moved = move(p, 2, 0);
  assert.deepEqual(moved.clips.map((c) => c.id), ['c3', 'c1', 'c2']);
  assert.equal(remove(p, 1)!.clips.length, 2);
  assert.equal(remove(remove(remove(p, 0)!, 0)!, 0), null, 'the last clip stays');
  const dup = duplicate(p, 0);
  assert.equal(dup.clips.length, 4);
  assert.deepEqual(dup.clips.map((c) => c.id), ['c1', 'c4', 'c2', 'c3'], 'new clips get the next free name');
  assert.deepEqual(splitAt(dup, 0.5)!.clips.map((c) => c.id), ['c1', 'c5', 'c4', 'c2', 'c3']);
  assert.equal(p.clips.length, 3, 'edits return new programs');
  assert.equal(split.shots, p.shots, 'shots are shared, not copied');
});

// ---------------------------------------------------------------- the edit as text

test('the edit prints as PSL and reads back to the same clips', () => {
  let p = program();
  p = setEdits(p, 0, { style: 'risograph', zoom: 1, zoomEnd: 1.3, panX: 0.05, flipX: true, caption: 'Пролог' });
  p = setSpeed(p, 1, 2);
  p = { ...p, clips: p.clips.map((c, i) => (i === 2 ? { ...c, in: 4.25, out: 5.5 } : c)) };
  p = setEdits(p, 0, { tracks: { t1: { scale: 1.2, dx: 0.1 } } });
  const text = programToDSL(p);
  assert.match(text, /film\("test"\)/);
  assert.match(text, /style: risograph/);
  assert.match(text, /zoom: \[1(\.0+)?, 1\.3/);
  const { program: q, diagnostics } = programFromDSL(text, p);
  assert.deepEqual(diagnostics, []);
  assert.deepEqual(q!.clips, p.clips);
});

test('DSL patches change, add, remove and reorder clips', () => {
  const p = program();
  const r1 = applyDSLPatch(p, 'clip("c2") { style: woodcut exposure: 0.5 }');
  assert.deepEqual(r1.diagnostics, []);
  assert.equal(r1.program!.clips[1].edits.style, 'woodcut');
  assert.equal(r1.program!.clips[1].edits.exposure, 0.5);
  assert.equal(r1.program!.clips[0].edits.style, 'program', 'other clips are untouched');

  const r2 = applyDSLPatch(p, 'film { clip("c1") { remove: true } clip("x") { shot: s1 in: 0.5s out: 1500ms } order: [x, c3, c2] }');
  assert.deepEqual(r2.diagnostics, []);
  assert.deepEqual(r2.program!.clips.map((c) => c.id), ['x', 'c3', 'c2']);
  assert.deepEqual([r2.program!.clips[0].in, r2.program!.clips[0].out], [0.5, 1.5]);
});

test('DSL errors carry positions and say what is wrong', () => {
  const p = program();
  const bad = programFromDSL('film("f") {\n  clip("c1") {\n    shot: s9\n  }\n  clip("c2") { shot: s2 style: flow_field }\n  clip("c3") { shot: s3 speed: 9 }\n}', p);
  assert.equal(bad.program, null);
  const msgs = bad.diagnostics.map((d) => `${d.line}: ${d.message}`);
  assert.ok(msgs.some((m) => m.startsWith('3:') && m.includes('no shot "s9"')), msgs.join('\n'));
  assert.ok(msgs.some((m) => m.startsWith('5:') && m.includes('Brief2PCE generator')), msgs.join('\n'));
  assert.ok(msgs.some((m) => m.startsWith('6:') && m.includes('outside')), msgs.join('\n'));
  const warn = programFromDSL('film { clip("a") { shot: s1 in: -1s out: 1s track("t7") { hidden: true } } }', p);
  assert.ok(warn.program);
  assert.equal(warn.program.clips[0].in, 0, 'clamped to the shot');
  assert.ok(warn.diagnostics.every((d) => d.severity === 'warning') && warn.diagnostics.length === 2);
});

// ---------------------------------------------------------------- the montage audit

test('Sokolov rules: direction, light and jump cuts are found, and their fixes repair them', () => {
  let p = program();
  // Rule 3: the object runs right in c1 and left in c2 (c2 mirrored).
  p = setEdits(p, 1, { flipX: true });
  let f = auditCut(p, 0).findings.find((x) => x.rule === 3)!;
  assert.equal(f.status, 'fail');
  p = applyFix(p, f.fix!);
  assert.equal(auditCut(p, 0).findings.find((x) => x.rule === 3)!.status, 'ok');

  // Rule 7: a stop and a half of exposure on c2 is a jump in brightness; the fix grades it back.
  p = setEdits(p, 1, { exposure: 1.5 });
  f = auditCut(p, 0).findings.find((x) => x.rule === 7)!;
  assert.equal(f.status, 'warn');
  p = applyFix(p, f.fix!);
  assert.equal(auditCut(p, 0).findings.find((x) => x.rule === 7)!.status, 'ok');

  // Rule 9: splitting a clip in place is a jump cut; the fix punches in.
  let q = splitAt(program(), 1)!;
  f = auditCut(q, 0).findings.find((x) => x.rule === 9)!;
  assert.equal(f.status, 'fail');
  q = applyFix(q, f.fix!);
  assert.equal(auditCut(q, 0).findings.find((x) => x.rule === 9)!.status, 'ok');

  // Rule 1: the same scale class on both sides of a cut between shots.
  const r = program();
  r.shots[1] = { ...r.shots[1], stats: { ...r.shots[1].stats, subject: 0.3, scale: 'LS' } };
  f = auditCut(r, 0).findings.find((x) => x.rule === 1)!;
  assert.equal(f.status, 'warn');
  assert.ok(f.fix?.edits?.zoom && f.fix.edits.zoom > 1);
  assert.notEqual(auditCut(applyFix(r, f.fix!), 0).findings.find((x) => x.rule === 1)!.status, 'warn');
});

test('Sokolov rule 5 snaps an off-beat cut to the nearest onset', () => {
  let p = program();
  p = trim(p, 0, 'out', 1.75);
  p = trim(p, 1, 'in', 2.4);
  // The sound follows the edit: the cut is at 1.75 s of program time, c1 plays the onset at 1.5 s
  // and c2 the one at 2.5 s, 0.1 s after the cut. The fix moves the cut onto it.
  const f = auditCut(p, 0).findings.find((x) => x.rule === 5)!;
  assert.equal(f.status, 'warn');
  assert.ok(f.fix?.shiftCut);
  const q = applyFix(p, f.fix!);
  assert.equal(auditCut(q, 0).findings.find((x) => x.rule === 5)!.status, 'ok');
  assert.ok(Math.abs(programDuration(q) - programDuration(p)) < 1e-9, 'the rest of the film does not move');
  const a = audit(q);
  assert.equal(a.cuts.length, 2);
  assert.ok(a.score >= 0 && a.score <= 100);
  assert.ok(a.cuts.every((c) => c.findings.length === 9));
});

test('Sokolov rule 10: a caption next to a large moving mass gets the objects scaled down', () => {
  const p = setEdits(program(), 1, { caption: 'Глава 2' });
  assert.equal(audit(p).clips[1].find((x) => x.rule === 10)!.status, 'ok', 'a small object is fine');
  p.shots[1] = { ...p.shots[1], stats: { ...p.shots[1].stats, mass: 0.5 } };
  const f = audit(p).clips[1].find((x) => x.rule === 10)!;
  assert.equal(f.status, 'warn');
  const q = applyFix(p, f.fix!);
  assert.equal(audit(q).clips[1].find((x) => x.rule === 10)!.status, 'ok');
});

// ---------------------------------------------------------------- styles

test('33 catalogue styles plus the plain program: 19 restyle video, 14 are Brief2PCE generators', () => {
  assert.equal(STYLES.length, 34);
  assert.equal(new Set(STYLES.map((s) => s.id)).size, 34);
  assert.equal(STYLES.filter((s) => s.kind === 'restyle').length, 19);
  assert.equal(STYLES.filter((s) => s.kind === 'generator').length, 14);
  assert.equal(STYLES.filter((s) => s.group === 'illustration').length, 15);
  assert.equal(STYLES.filter((s) => s.group === 'tech').length, 18);
  assert.deepEqual(STYLES.filter((s) => s.kind === 'base').map((s) => s.id), ['program']);
  for (const s of STYLES) if (s.kind !== 'base') assert.equal(s.kind === 'generator', !s.kernel, s.id);
});

test('every clip style renders a finite frame from the program alone', () => {
  const p = setEdits(program(), 0, { caption: 'x' });
  for (const s of CLIP_STYLES) {
    const q = setEdits(p, 0, { style: s.id });
    const { img } = renderStyled(q, 1, 96, 54);
    let lo = Infinity, hi = -Infinity;
    for (const v of img.data) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    assert.ok(Number.isFinite(lo) && Number.isFinite(hi) && lo >= 0 && hi <= 1, `${s.id}: ${lo}..${hi}`);
    assert.ok(hi - lo > 0.05, `${s.id} draws something`);
  }
});

// ---------------------------------------------------------------- export and the studio's names

test('the soundtrack follows the edit: ranges, speed and fades at cuts', () => {
  const sr = 1000;
  // A ramp: the source sample at time s has the value s.
  const ramp = Float32Array.from({ length: 6 * sr }, (_, i) => i / sr);
  let p = program();
  p = setSpeed(p, 1, 2);
  p = move(p, 2, 0);
  const [out] = edlSoundtrack(p, { sampleRate: sr, channels: [ramp] }, sr, 1);
  assert.equal(out.length, Math.round(programDuration(p) * sr));
  // c3 (source 4..6 s) plays first, then c1 (0..2 s), then c2 at double speed (2..4 s in 1 s).
  assert.ok(Math.abs(out[1000] - 5) < 1e-3, `${out[1000]}`);
  assert.ok(Math.abs(out[3000] - 1) < 1e-3, `${out[3000]}`);
  assert.ok(Math.abs(out[4500] - 3) < 1e-2, `${out[4500]}`);
  assert.equal(out[2000], 0, 'a cut starts from silence (fade in)');
  // Two parts of one continuous take join without a fade.
  const q = splitAt(program(), 1)!;
  const [o2] = edlSoundtrack(q, { sampleRate: sr, channels: [ramp] }, sr, 1);
  assert.ok(Math.abs(o2[1000] - 1) < 1e-3, `${o2[1000]}`);
  assert.deepEqual([...clipKeyframes(p, 10, 50)].sort((a, b) => a - b), [0, 20, 40]);
});

test('every style has a Russian name and description in the studio', () => {
  assert.deepEqual(Object.keys(STYLE_RU).sort(), STYLES.map((s) => s.id).sort());
  for (const [id, [name, summary]] of Object.entries(STYLE_RU)) assert.ok(name && summary.endsWith('.'), id);
});
