// Vehicle generators: a vehicle is a small set of parametric parts, posed every frame.
import type { Vec3 } from '../core/math.ts';
import type { VehicleDesc } from '../psl/compile.ts';
import { MAT, obj, type LightDesc, type Obj } from './object.ts';
import { integrate } from '../timeline/animate.ts';

type Part = [Obj['mesh'], Vec3, Vec3, Vec3 | 'body' | 'glass', number?, number?, LightDesc?];

const GLASS: Vec3 = [0.02, 0.025, 0.03];
const TYRE: Vec3 = [0.02, 0.02, 0.02];

function layout(v: VehicleDesc): Part[] {
  const L = v.generator === 'truck' ? 7.5 : v.generator === 'suv' ? 4.9 : 4.6;
  const W = v.generator === 'sedan' ? 1.8 : 2.0;
  const H = v.generator === 'sedan' ? 0.6 : 0.85;
  const wheelR = v.generator === 'sedan' ? 0.68 : 0.82;
  const parts: Part[] = [];
  if (v.generator === 'truck') {
    parts.push(['box', [0, 1.1, 2.6], [W, 1.6, 2.0], 'body']);
    parts.push(['box', [0, 1.75, 2.9], [W * 0.92, 0.7, 1.2], 'glass']);
    parts.push(['box', [0, 1.6, -1.0], [W + 0.2, 2.6, 5.0], [0.55, 0.55, 0.57]]);
  } else {
    parts.push(['box', [0, 0.35 + H / 2, 0], [W, H, L], 'body']);
    const cabH = v.generator === 'suv' ? 0.75 : 0.55;
    parts.push(['box', [0, 0.35 + H + cabH / 2, -0.25], [W * 0.88, cabH, L * (v.generator === 'suv' ? 0.62 : 0.5)], 'glass']);
  }
  for (const sx of [-1, 1])
    for (const z of [L * 0.32, -L * 0.32]) parts.push(['wheel', [sx * (W / 2 - 0.08), wheelR / 2, z], [0.3, wheelR, wheelR], TYRE]);
  const head: LightDesc | undefined = v.headlights ? { c: [1, 0.93, 0.82], i: 400, r: 45, dir: [0, -0.12, 1], cone: [14, 32] } : undefined;
  const tail: LightDesc | undefined = v.headlights ? { c: [1, 0.08, 0.04], i: 3, r: 5 } : undefined;
  for (const sx of [-1, 1]) {
    parts.push(['sphere', [sx * W * 0.33, 0.35 + H * 0.6, L / 2 + 0.02], [0.32, 0.16, 0.08], [1, 0.95, 0.85], MAT.glossy, v.headlights ? 10 : 0, head]);
    parts.push(['box', [sx * W * 0.36, 0.35 + H * 0.65, -L / 2 - 0.02], [0.36, 0.12, 0.04], [0.9, 0.05, 0.03], MAT.glossy, v.headlights ? 5 : 0, tail]);
  }
  return parts;
}

/** World-space parts of a vehicle at its current position and heading. */
export function poseVehicle(v: VehicleDesc, at: Vec3, heading: number): Obj[] {
  const c = Math.cos(heading), s = Math.sin(heading);
  const bodyMat = MAT[v.material];
  return layout(v).map(([mesh, p, size, color, mat, emissive, light]) => {
    const wp: Vec3 = [at[0] + c * p[0] + s * p[2], at[1] + p[1], at[2] - s * p[0] + c * p[2]];
    const col = color === 'body' ? v.color : color === 'glass' ? GLASS : color;
    const m = mat ?? (color === 'body' ? bodyMat : color === 'glass' ? MAT.glossy : MAT.matte);
    const o = obj(mesh, wp, size, col, m, emissive ?? 0, heading);
    if (light) {
      const d = light.dir;
      o.light = d ? { ...light, dir: [c * d[0] + s * d[2], d[1], -s * d[0] + c * d[2]] } : light;
    }
    return o;
  });
}

/** Vehicles drive along the main road (+Z) and wrap around at the end of the world. */
export function vehiclePosition(v: VehicleDesc, area: number, t: number): Vec3 {
  const half = area / 2;
  // With a speed curve, the distance is its exact integral: the car never jumps.
  const metres = v.anim?.speed ? integrate(v.anim.speed, t) / 3.6 : (v.speed / 3.6) * t;
  const travelled = v.start_offset + metres;
  const z = ((((travelled + half * 0.9) % area) + area) % area) - half;
  return [v.lane, 0, z];
}
