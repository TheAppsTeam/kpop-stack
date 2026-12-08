import type { Vec3 } from '../core/math.ts';
import type { MeshKind } from '../geometry/meshes.ts';

/** Material ids understood by the shaders (style-independent surface properties). */
export const MAT = { matte: 0, metallic: 1, glossy: 2, building: 3, ground: 4 } as const;

/** One renderable instance. Geometry is referenced by generator kind, never stored. */
export interface Obj {
  mesh: MeshKind;
  p: Vec3;      // position (centre)
  r: number;    // rotation around Y, radians
  s: Vec3;      // size in metres
  c: Vec3;      // linear albedo
  e: number;    // emissive strength
  m: number;    // material id (MAT)
  rad: number;  // bounding radius for culling and LOD
}

export function obj(mesh: MeshKind, p: Vec3, s: Vec3, c: Vec3, m: number = MAT.matte, e = 0, r = 0): Obj {
  return { mesh, p, r, s, c, e, m, rad: 0.5 * Math.hypot(s[0], s[1], s[2]) };
}
