// Light selection: which of the scene's lights are shaded this frame, packed for the GPU.
import { norm, type Vec3 } from '../core/math.ts';
import type { Obj } from '../world/object.ts';

export const FLOATS_PER_LIGHT = 12;

/**
 * Keep lights that are switched on (street lamps only after dusk; vehicle lights always, but
 * dimmer by day), whose range touches the view frustum, nearest first, at most `max`.
 * Layout per light: position, range | radiance rgb, cos(outer) (-2 = point light) | direction, cos(inner).
 */
export function packLights(lit: Iterable<Obj>, night: number, planes: Float32Array[], eye: Vec3, max: number): { data: Float32Array; count: number } {
  const cand: { o: Obj; k: number; d: number }[] = [];
  outer: for (const o of lit) {
    const l = o.light;
    if (!l) continue;
    const k = l.night ? night : 0.15 + 0.85 * night;
    if (k < 0.01) continue;
    for (const p of planes) if (p[0] * o.p[0] + p[1] * o.p[1] + p[2] * o.p[2] + p[3] < -l.r) continue outer;
    cand.push({ o, k, d: Math.hypot(o.p[0] - eye[0], o.p[1] - eye[1], o.p[2] - eye[2]) });
  }
  cand.sort((a, b) => a.d - b.d);
  const count = Math.min(max, cand.length);
  const data = new Float32Array(max * FLOATS_PER_LIGHT);
  const cos = (deg: number) => Math.cos((deg * Math.PI) / 180);
  for (let i = 0; i < count; i++) {
    const { o, k } = cand[i];
    const l = o.light!;
    const dir = l.dir ? norm(l.dir) : [0, -1, 0];
    data.set([
      o.p[0], o.p[1], o.p[2], l.r,
      l.c[0] * l.i * k, l.c[1] * l.i * k, l.c[2] * l.i * k, l.cone ? cos(l.cone[1]) : -2,
      dir[0], dir[1], dir[2], l.cone ? cos(l.cone[0]) : 1,
    ], i * FLOATS_PER_LIGHT);
  }
  return { data, count };
}
