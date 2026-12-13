// Visual self-check of a scene, the analytic half: a few moments of every shot, and for each
// whether the camera's target can be seen at all (on screen, large enough, not behind terrain,
// trees or buildings, not lost in fog, the camera not inside something). Pure CPU, the same
// geometry the renderer draws, so it runs in tests too. The other half, the contact sheet of
// rendered frames, is src/ai/sheet.ts.
import { lookAt, multiply, perspectiveRZ, sub, type Vec3 } from '../core/math.ts';
import type { SceneDesc } from '../psl/compile.ts';
import { activeCamera, activeCameraIndex, evaluate, sceneAt, type FrameState } from '../timeline/evaluate.ts';
import { sceneObject, type World } from '../world/generate.ts';
import { MAT, type Obj } from '../world/object.ts';
import { poseVehicle, vehiclePosition } from '../world/vehicles.ts';

export interface ReviewMoment {
  t: number;
  /** Index of the camera block (0-based), -1 for the default camera. */
  shot: number;
}

export interface MomentReport extends ReviewMoment {
  /** The camera's target, or null when it looks at the world origin. */
  target: string | null;
  /** Distance from the eye to the target (m). */
  distance: number;
  /** Size of the target on screen: its larger side, as a fraction of the frame height. */
  screen: number;
  /** Lines of sight to the target that something blocks, out of `rays`. */
  blocked: number;
  rays: number;
  /** What blocks them, most often first ("terrain", "trees", "building", an object's name …). */
  blockers: string[];
  /** Problems found at this moment (the shot does not show its target), one sentence each. */
  problems: string[];
  /** Things worth a look that may be intended (a tiny target in a wide shot …). */
  notes: string[];
}

export interface Review {
  moments: MomentReport[];
  problems: number;
}

/** Shots are reviewed at their start, middle and end; at most `max` moments in all. */
export function reviewMoments(scene: SceneDesc, max = 9): ReviewMoment[] {
  const D = scene.duration;
  const spans: [number, number, number][] = scene.cameras.length
    ? scene.cameras.map((c, i) => [i, Math.max(0, c.start), Math.min(D, scene.cameras[i + 1]?.start ?? D)])
    : [[-1, 0, D]];
  // A later block that starts at the same time hides an earlier one: only shots that show.
  const shown = spans.filter(([i, a, b]) => b > a && (i < 0 || activeCameraIndex(scene, (a + b) / 2) === i));
  const pick = (k: number[]) => shown.flatMap(([i, a, b]) => k.map((f) => ({ t: round2(Math.min(b - 0.05, Math.max(a + 0.05, a + (b - a) * f))), shot: i })));
  let out = pick([0, 0.5, 1]);
  if (out.length > max) out = pick([0.5]);
  if (out.length > max) out = Array.from({ length: max }, (_, k) => out[Math.floor((k * out.length) / max)]);
  // Very short shots give the same instant twice.
  return out.filter((m, k) => !out.slice(0, k).some((o) => Math.abs(o.t - m.t) < 0.02));
}

const round2 = (x: number) => Math.round(x * 100) / 100;

/**
 * When a vehicle reached the end of the world between `from` and t (it reappears at the other
 * end), the time it did; null otherwise.
 */
function wrapTime(scene: SceneDesc, name: string, from: number, t: number): number | null {
  const z = (u: number) => {
    const v = sceneAt(scene, u).vehicles.find((v) => v.name === name);
    return v ? vehiclePosition(v, scene.world.area, u)[2] : 0;
  };
  let last = z(from);
  for (let u = from + 0.25; u < t + 0.25; u += 0.25) {
    const k = Math.min(u, t), now = z(k);
    if (Math.abs(now - last) > scene.world.area / 2) return k;
    last = now;
  }
  return null;
}

/** The parts of the camera's target at t, as the timeline poses them. */
function targetParts(scene: SceneDesc, world: World, t: number, name: string | null): Obj[] {
  if (!name) return [];
  const s = sceneAt(scene, t);
  const ground = (x: number, z: number) => (world.terrain ? world.terrain.heightAt(x, z) : 0);
  const v = s.vehicles.find((v) => v.name === name);
  if (v) {
    const p = vehiclePosition(v, s.world.area, t);
    p[1] = ground(p[0], p[2]);
    return poseVehicle(v, p, 0);
  }
  const o = s.objects.find((o) => o.name === name);
  return o ? [sceneObject(o, ground)] : [];
}

/** Axis-aligned half extents of an object (rotation around Y included). */
function halfExtents(o: Obj): Vec3 {
  const c = Math.abs(Math.cos(o.r)), s = Math.abs(Math.sin(o.r));
  // Round shapes fill less of their box: a slightly smaller box is closer to what is drawn.
  const k = o.mesh === 'box' ? 0.5 : 0.42;
  return [(c * o.s[0] + s * o.s[2]) * k, o.s[1] * k, (s * o.s[0] + c * o.s[2]) * k];
}

/** Does the segment a + (b - a) * u, u in [u0, u1], pass through the box? */
function segmentHitsBox(a: Vec3, d: Vec3, u0: number, u1: number, lo: Vec3, hi: Vec3): boolean {
  for (let k = 0; k < 3; k++) {
    if (Math.abs(d[k]) < 1e-12) {
      if (a[k] < lo[k] || a[k] > hi[k]) return false;
      continue;
    }
    let ta = (lo[k] - a[k]) / d[k], tb = (hi[k] - a[k]) / d[k];
    if (ta > tb) [ta, tb] = [tb, ta];
    u0 = Math.max(u0, ta);
    u1 = Math.min(u1, tb);
    if (u0 > u1) return false;
  }
  return true;
}

const inside = (p: Vec3, o: Obj) => {
  const h = halfExtents(o);
  return Math.abs(p[0] - o.p[0]) < h[0] && Math.abs(p[1] - o.p[1]) < h[1] && Math.abs(p[2] - o.p[2]) < h[2];
};

interface Occluder { o: Obj; label: string }

/** Everything that can stand between the eye and the target, with names for the report. */
function occluders(scene: SceneDesc, world: World, st: FrameState, skip: Set<string>): Occluder[] {
  const key = (o: Obj) => o.p.join(',');
  const named = new Map<string, string>();
  const ground = (x: number, z: number) => (world.terrain ? world.terrain.heightAt(x, z) : 0);
  for (const o of st.scene.objects) named.set(key(sceneObject(o, ground)), o.name);
  for (const v of st.scene.vehicles) {
    const p = vehiclePosition(v, st.scene.world.area, st.t);
    p[1] = ground(p[0], p[2]);
    for (const part of poseVehicle(v, p, 0)) named.set(key(part), v.name);
  }
  const out: Occluder[] = [];
  for (const o of [...world.statics, ...st.dynamic]) {
    // The ground and what lies flat on it (roads, markings) never hide anything above it.
    if (o.m === MAT.ground || skip.has(key(o))) continue;
    out.push({ o, label: named.get(key(o)) ?? (o.m === MAT.building ? 'building' : 'street furniture') });
  }
  return out;
}

/** Streamed vegetation around the segment eye -> p (only the chunks it crosses are generated). */
function vegetationAlong(world: World, eye: Vec3, p: Vec3): Occluder[] {
  if (!world.stream) return [];
  const S = world.stream.size;
  const cells = new Set<string>();
  const d = Math.hypot(p[0] - eye[0], p[2] - eye[2]);
  const steps = Math.max(1, Math.ceil(d / (S / 2)));
  for (let i = 0; i <= steps; i++) {
    const x = eye[0] + ((p[0] - eye[0]) * i) / steps, z = eye[2] + ((p[2] - eye[2]) * i) / steps;
    const cx = Math.floor(x / S), cz = Math.floor(z / S);
    for (let dz = -1; dz <= 1; dz++) for (let dx = -1; dx <= 1; dx++) cells.add(`${cx + dx},${cz + dz}`);
  }
  const out: Occluder[] = [];
  for (const c of cells) {
    const [cx, cz] = c.split(',').map(Number);
    for (const o of world.stream.chunk(cx, cz).objs) {
      // Small parts are not drawn far away (see Obj.far).
      if (o.far !== undefined && Math.hypot(o.p[0] - eye[0], o.p[2] - eye[2]) > o.far) continue;
      out.push({ o, label: o.mesh.startsWith('rock') ? 'rocks' : 'trees' });
    }
  }
  return out;
}

/** Is the line of sight eye -> p blocked by the terrain? */
function terrainBlocks(world: World, eye: Vec3, p: Vec3): boolean {
  const t = world.terrain;
  if (!t) return false;
  const d = Math.hypot(p[0] - eye[0], p[1] - eye[1], p[2] - eye[2]);
  const steps = Math.min(600, Math.max(8, Math.ceil(d / 1.5)));
  // Not right at the eye (the camera hugs the ground) nor right at the target (it stands on it).
  for (let i = 1; i < steps; i++) {
    const u = i / steps;
    if (u * d < 0.5 || (1 - u) * d < 1.5) continue;
    const x = eye[0] + (p[0] - eye[0]) * u, y = eye[1] + (p[1] - eye[1]) * u, z = eye[2] + (p[2] - eye[2]) * u;
    if (y < t.heightAt(x, z) - 0.05) return true;
  }
  return false;
}

/** Fog of the renderer: exp(-(d * density)^2) of the colour is left after d metres. */
const fogLeft = (d: number, density: number) => Math.exp(-((d * density) ** 2));

export function analyzeMoment(scene: SceneDesc, world: World, m: ReviewMoment, aspect = 16 / 9): MomentReport {
  const st = evaluate(scene, m.t);
  const cam = activeCamera(st.scene, m.t);
  const { eye, fov } = st.camera;
  const name = cam.target;
  const parts = targetParts(scene, world, m.t, name);
  const problems: string[] = [];
  const shot = m.shot < 0 ? 'the default camera' : `shot ${m.shot + 1}`;
  const who = name ? `the target "${name}"` : 'the world origin (the camera has no target)';

  // The target's box, or the point the camera looks at when there is none.
  const lo: Vec3 = [Infinity, Infinity, Infinity], hi: Vec3 = [-Infinity, -Infinity, -Infinity];
  for (const o of parts) {
    const h = halfExtents(o);
    for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], o.p[k] - h[k]); hi[k] = Math.max(hi[k], o.p[k] + h[k]); }
  }
  if (!parts.length) { const p = st.camera.target; for (let k = 0; k < 3; k++) { lo[k] = p[k] - 0.5; hi[k] = p[k] + 0.5; } }
  const centre: Vec3 = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
  const size: Vec3 = sub(hi, lo);
  const distance = Math.hypot(centre[0] - eye[0], centre[1] - eye[1], centre[2] - eye[2]);

  // On screen? The camera looks at its target, so only something odd (a target behind the
  // eye) puts it out of the frame. Its size: the larger side of its projected box.
  const vp = multiply(perspectiveRZ(fov, aspect, 0.1), lookAt(eye, st.camera.target));
  const [sx, sy, w] = project(vp, centre);
  const onScreen = w > 0 && Math.abs(sx) <= 1.05 && Math.abs(sy) <= 1.05;
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, behind = false;
  for (let c = 0; c < 8; c++) {
    const [px, py, pw] = project(vp, [c & 1 ? hi[0] : lo[0], c & 2 ? hi[1] : lo[1], c & 4 ? hi[2] : lo[2]]);
    if (pw <= 0.05) behind = true;
    x0 = Math.min(x0, px); x1 = Math.max(x1, px); y0 = Math.min(y0, py); y1 = Math.max(y1, py);
  }
  const screen = behind ? 9.99 : Math.min(Math.max((y1 - y0) / 2, ((x1 - x0) / 2) * aspect), 9.99);

  // Lines of sight: the centre and points around it, a little inside the box.
  const samples: Vec3[] = [centre];
  if (parts.length) {
    for (const [dx, dz] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) samples.push([centre[0] + dx * size[0] * 0.3, centre[1], centre[2] + dz * size[2] * 0.3]);
    samples.push([centre[0], centre[1] + size[1] * 0.3, centre[2]]);
  }
  const skip = new Set(parts.map((o) => o.p.join(',')));
  const objs = occluders(scene, world, st, skip);
  const tally = new Map<string, number>();
  let blocked = 0;
  for (const p of samples) {
    const d = sub(p, eye);
    const len = Math.hypot(d[0], d[1], d[2]);
    const u0 = Math.min(0.3 / len, 0.5);
    let by: string | null = terrainBlocks(world, eye, p) ? 'terrain' : null;
    if (!by) {
      for (const { o, label } of [...objs, ...vegetationAlong(world, eye, p)]) {
        const h = halfExtents(o);
        if (segmentHitsBox(eye, d, u0, 1 - Math.min(0.05 / len, 0.5), sub(o.p, h), [o.p[0] + h[0], o.p[1] + h[1], o.p[2] + h[2]])) { by = label; break; }
      }
    }
    if (by) { blocked++; tally.set(by, (tally.get(by) ?? 0) + 1); }
  }
  const blockers = [...tally.entries()].sort((a, b) => b[1] - a[1]).map(([k]) => k);

  const inObj = [...objs, ...(world.stream ? vegetationAlong(world, eye, eye) : [])].find(({ o }) => inside(eye, o));
  if (inObj) problems.push(`The camera is inside ${inObj.label === 'trees' || inObj.label === 'rocks' ? inObj.label : `"${inObj.label}"`}: the frame shows its inside or a wall.`);
  if (!onScreen) problems.push(`${cap(who)} is out of the frame.`);
  else if (blocked === samples.length) problems.push(`${cap(who)} is hidden behind ${blockers.join(' and ')} (${blocked}/${samples.length} lines of sight blocked).`);
  else if (blocked / samples.length >= 0.5) problems.push(`${cap(who)} is mostly hidden behind ${blockers.join(' and ')} (${blocked}/${samples.length} lines of sight blocked).`);
  const notes: string[] = [];
  if (name && parts.length) {
    if (screen < 0.03) notes.push(`${cap(who)} is tiny: ${pct(screen)} of the frame height at ${Math.round(distance)} m. Fine for an establishing shot; otherwise move closer or use a longer lens.`);
    else if (screen > 1.6) notes.push(`The camera is very close to ${who}: it overflows the frame (${pct(screen)} of the frame height).`);
    if (world.terrain?.water != null && hi[1] < world.terrain.water) problems.push(`${cap(who)} is under water.`);
    const wrapped = st.scene.vehicles.some((v) => v.name === name) ? wrapTime(scene, name, Math.max(0, cam.start), m.t) : null;
    if (wrapped !== null) notes.push(`"${name}" reached the end of the world (area ${scene.world.area} m) at about ${wrapped.toFixed(1)}s and reappeared at the other end; a larger area, a later start_offset or a lower speed keeps it on screen.`);
  }
  const density = st.env.fogDensity;
  if (density > 0 && fogLeft(distance, density) < 0.2) problems.push(`${cap(who)} is lost in the fog at ${Math.round(distance)} m (visibility is about ${Math.round(1 / density)} m).`);
  if (name && !parts.length) problems.push(`The camera's target "${name}" names no vehicle or object.`);

  const tag = (p: string) => `${shot}: ${p}`;
  return { t: m.t, shot: m.shot, target: name, distance, screen, blocked, rays: samples.length, blockers, problems: problems.map(tag), notes: notes.map(tag) };
}

export function reviewScene(scene: SceneDesc, world: World, opts: { aspect?: number; max?: number } = {}): Review {
  const moments = reviewMoments(scene, opts.max).map((m) => analyzeMoment(scene, world, m, opts.aspect));
  return { moments, problems: moments.reduce((n, m) => n + m.problems.length, 0) };
}

/** The review as text for the director: one line a moment, then the problems. */
export function reviewText(r: Review): string {
  const lines = r.moments.map((m) => {
    const shot = m.shot < 0 ? 'default camera' : `shot ${m.shot + 1}`;
    const what = m.target ? `"${m.target}" ${Math.round(m.distance)} m away, ${pct(m.screen)} of the frame height` : 'no target';
    const sight = m.blocked ? `, ${m.blocked}/${m.rays} lines of sight blocked by ${m.blockers.join(', ')}` : '';
    return `- t=${m.t.toFixed(2)}s (${shot}): ${what}${sight}${m.problems.length ? ' — PROBLEM' : ''}`;
  });
  const list = (k: 'problems' | 'notes') => r.moments.flatMap((m) => m[k].map((p) => `- t=${m.t.toFixed(2)}s ${p}`));
  const problems = list('problems'), notes = list('notes');
  return [
    lines.join('\n'),
    problems.length ? `Problems found by the engine:\n${problems.join('\n')}` : 'The engine found no problems with the cameras.',
    ...(notes.length ? [`Notes (may be intended):\n${notes.join('\n')}`] : []),
  ].join('\n\n');
}

const pct = (x: number) => `${x < 0.1 ? (x * 100).toFixed(1) : Math.round(x * 100)}%`;
const cap = (s: string) => s[0].toUpperCase() + s.slice(1);

/** Clip-space x/w, y/w and w of a point (column-major matrix). */
function project(m: Float32Array, p: Vec3): [number, number, number] {
  const x = m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12];
  const y = m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13];
  const w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
  return [x / w, y / w, w];
}
