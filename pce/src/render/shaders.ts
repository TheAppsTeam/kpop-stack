// WGSL. The scene is rendered in linear HDR; a composite pass applies bloom, exposure and the
// style's tone curve. The style is a rendering layer: the same world, cameras and materials go
// through different shading paths (0 low_poly, 1 cel, 2 stylized, 3 realistic, 4 cinematic).
// Depth is reversed (1 near, 0 at infinity) in a float buffer: test 'greater'.

import { FAR_BLEND, PATCH_GRID, TERRAIN_WGSL } from '../world/terrain.ts';

export const MAX_LIGHTS = 64;
export const CASCADES = 2;

export const UNIFORMS = /* wgsl */ `
struct U {
  viewProj: mat4x4f,
  invViewProj: mat4x4f,
  camPos: vec4f,    // xyz, w = time
  sunDir: vec4f,    // xyz (towards the light), w = intensity
  sunColor: vec4f,  // rgb, w = night factor
  zenith: vec4f,    // rgb, w = style id
  fogColor: vec4f,  // rgb (horizon), w = density
  params: vec4f,    // exposure, wetness, viewport w, viewport h
  precip: vec4f,    // intensity, fall speed, streak length, wind x
  shadowVP: array<mat4x4f, ${CASCADES}>,
  shadow: vec4f,    // cascade split distance, texel size c0 (m), texel size c1 (m), enabled
  lighting: vec4f,  // light count, bloom amount, far fade distance, -
  shutterVP: mat4x4f, // view-projection at shutter open (camera motion blur)
  lens: vec4f,      // focus distance (m), CoC scale (px), max CoC (px), effect flags
  post: vec4f,      // reflection strength, wind 0..1, -, -
  terrain: vec4f,   // grid origin x, origin z, cell size (m), grid samples per side
  terrain2: vec4f,  // enabled, detail amplitude (m), road bed half width, road profile spacing
  terrain3: vec4f,  // water level (m), relief (m), road profile samples, noise seed
  terrain4: vec4f,  // lowest height, highest height, asphalt half width, snow cover 0..1
};
@group(0) @binding(0) var<uniform> u: U;

fn hash21(p: vec2f) -> f32 {
  var q = fract(vec3f(p.xyx) * 0.1031);
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}
fn hash13(p: vec3f) -> f32 {
  var q = fract(p * 0.1031);
  q += dot(q, q.zyx + 31.32);
  return fract((q.x + q.y) * q.z);
}
fn styleId() -> u32 { return u32(u.zenith.w + 0.5); }
fn applyFog(c: vec3f, d: f32) -> vec3f {
  let f = exp(-pow(d * u.fogColor.w, 2.0));
  return mix(u.fogColor.rgb, c, f);
}
// Sky radiance in a direction (no stars): used by the sky itself and by every reflection.
fn skyColor(dir: vec3f) -> vec3f {
  let h = max(dir.y, 0.0);
  var c = mix(u.fogColor.rgb, u.zenith.rgb, pow(h, 0.45));
  let sd = max(dot(dir, normalize(u.sunDir.xyz)), 0.0);
  c += u.sunColor.rgb * (pow(sd, 1500.0) * 40.0 + pow(sd, 10.0) * 0.2) * u.sunDir.w * skyClear();
  return c;
}
fn skyClear() -> f32 { return 1.0 - min(u.precip.x * 1.5 + u.fogColor.w * 150.0, 0.9); }
`;

// Bindings shared by every pass that draws into the HDR scene target.
const SCENE_BINDINGS = /* wgsl */ `
struct Light {
  posRange: vec4f,  // position, range
  color: vec4f,     // rgb radiance, cos(outer cone) (< -1.5 means omnidirectional)
  dirInner: vec4f,  // spot direction, cos(inner cone)
};
@group(0) @binding(1) var shadowMap: texture_depth_2d_array;
@group(0) @binding(2) var shadowSampler: sampler_comparison;
@group(0) @binding(3) var<storage, read> lights: array<Light>;
@group(0) @binding(4) var heightTex: texture_2d<f32>;
@group(0) @binding(5) var roadTex: texture_2d<f32>;
`;

export const SKY = UNIFORMS + SCENE_BINDINGS + /* wgsl */ `
struct VO { @builtin(position) pos: vec4f, @location(0) ndc: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VO {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
  var o: VO;
  o.pos = vec4f(p, 1.0, 1.0);
  o.ndc = p;
  return o;
}
// Second target of every scene pass: distance from the camera (m), reflectivity, normal.xz.
// It drives the post passes (reflections, depth of field, motion blur).
const SKY_DIST = 60000.0;
struct SceneOut { @location(0) color: vec4f, @location(1) gbuf: vec4f };
@fragment fn fs(inp: VO) -> SceneOut {
  let w = u.invViewProj * vec4f(inp.ndc, 1.0, 1.0);
  let dir = normalize(w.xyz / w.w - u.camPos.xyz);
  var c = skyColor(dir);
  let star = step(0.9975, hash13(floor(dir * 420.0)));
  c += vec3f(star) * u.sunColor.w * smoothstep(0.0, 0.25, max(dir.y, 0.0)) * skyClear() * 1.5;
  return SceneOut(vec4f(c, 1.0), vec4f(SKY_DIST, 0.0, 0.0, 1.0));
}
`;

const INSTANCE_IO = /* wgsl */ `
struct VIn {
  @location(0) pos: vec3f,
  @location(1) nrm: vec3f,
  @location(2) i0: vec4f, // position.xyz, rotation
  @location(3) i1: vec4f, // size.xyz, emissive
  @location(4) i2: vec4f, // color.rgb, material id
};
fn worldPos(v: VIn) -> vec3f {
  let c = cos(v.i0.w);
  let s = sin(v.i0.w);
  let p = v.pos * v.i1.xyz;
  return vec3f(c * p.x + s * p.z, p.y, -s * p.x + c * p.z) + v.i0.xyz;
}
`;

/** Depth-only pass into one shadow cascade. */
export const SHADOW = INSTANCE_IO + /* wgsl */ `
@group(0) @binding(0) var<uniform> lightVP: mat4x4f;
@vertex fn vs(v: VIn) -> @builtin(position) vec4f {
  return lightVP * vec4f(worldPos(v), 1.0);
}
`;

/**
 * Lighting shared by every lit surface (meshes, terrain, water): cascaded sun shadows,
 * mountain shadows from the heightfield, GGX, point and spot lights.
 */
const SHADING = TERRAIN_WGSL + /* wgsl */ `
// Cascaded shadow lookup with a 3x3 PCF kernel. Returns 1 for lit, 0 for shadowed.
fn sunShadow(wp: vec3f, n: vec3f, dist: f32) -> f32 {
  if (u.shadow.w < 0.5) { return 1.0; }
  var c = 0u;
  if (dist > u.shadow.x) { c = 1u; }
  let texelWorld = select(u.shadow.y, u.shadow.z, c == 1u);
  let p = u.shadowVP[c] * vec4f(wp + n * texelWorld * 1.5, 1.0);
  let uv = p.xy * vec2f(0.5, -0.5) + 0.5;
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) || p.z > 1.0) { return 1.0; }
  let texel = 1.0 / vec2f(textureDimensions(shadowMap));
  var lit = 0.0;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      lit += textureSampleCompareLevel(shadowMap, shadowSampler, uv + vec2f(f32(x), f32(y)) * texel, c, p.z);
    }
  }
  lit /= 9.0;
  // Fade out at the far end of the last cascade instead of a hard edge.
  return mix(lit, 1.0, smoothstep(u.lighting.z * 0.8, u.lighting.z, dist));
}

fn ggx(n: vec3f, V: vec3f, L: vec3f, rough: f32, f0: vec3f) -> vec3f {
  let H = normalize(L + V);
  let nl = max(dot(n, L), 0.0);
  let nh = max(dot(n, H), 0.0);
  let nv = max(dot(n, V), 1e-3);
  let a2 = pow(max(rough, 0.04), 4.0);
  let dd = nh * nh * (a2 - 1.0) + 1.0;
  let D = a2 / (3.14159 * dd * dd);
  let k = (rough + 1.0) * (rough + 1.0) / 8.0;
  let G = (nl / (nl * (1.0 - k) + k)) * (nv / (nv * (1.0 - k) + k));
  let F = f0 + (1.0 - f0) * pow(1.0 - max(dot(H, V), 0.0), 5.0);
  return D * G * F / max(4.0 * nl * nv, 1e-3) * nl;
}

// Shadows cast by the terrain: march the heightfield towards the sun (the terrain is not in the
// shadow cascades, which keeps them for objects and free of self-shadowing artefacts).
fn terrainShadow(wp: vec3f) -> f32 {
  if (!terrainOn()) { return 1.0; }
  let L = normalize(u.sunDir.xyz);
  var t = 12.0;
  var lit = 1.0;
  for (var i = 0; i < 32; i++) {
    let p = wp + L * t;
    if (p.y > u.terrain4.y) { break; }
    let h = gridH(p.xz);
    lit = min(lit, clamp((p.y - h) / (t * 0.04) + 0.5, 0.0, 1.0));
    if (lit <= 0.0) { break; }
    t = t * 1.22 + u.terrain.z * 0.5;
  }
  return lit;
}

struct PointLight { diffuse: vec3f, spec: vec3f };

// Point and spot lights selected for this frame (street lamps, headlights, tail lights).
fn pointLights(wp: vec3f, n: vec3f, V: vec3f, rough: f32, f0: vec3f, realistic: bool) -> PointLight {
  var r: PointLight;
  r.diffuse = vec3f(0.0);
  r.spec = vec3f(0.0);
  let count = u32(u.lighting.x);
  for (var i = 0u; i < count; i++) {
    let l = lights[i];
    let toL = l.posRange.xyz - wp;
    let d = length(toL);
    if (d > l.posRange.w) { continue; }
    let L = toL / max(d, 1e-4);
    let x = d / l.posRange.w;
    let win = pow(clamp(1.0 - x * x * x * x, 0.0, 1.0), 2.0);
    var atten = win / (d * d + 1.0);
    if (l.color.w > -1.5) { atten *= smoothstep(l.color.w, l.dirInner.w, dot(-L, l.dirInner.xyz)); }
    let radiance = l.color.rgb * atten;
    let nl = max(dot(n, L), 0.0);
    r.diffuse += radiance * nl;
    if (realistic) {
      r.spec += radiance * ggx(n, V, L, rough, f0);
    } else {
      r.spec += radiance * pow(max(dot(n, normalize(L + V)), 0.0), 40.0) * 0.4 * nl;
    }
  }
  return r;
}

struct SceneOut { @location(0) color: vec4f, @location(1) gbuf: vec4f };
`;

/** Ground cover of the terrain: grass, rock on steep slopes, snow up high, sand by the water, the road. */
const TERRAIN_SURFACE = /* wgsl */ `
struct TerrainSurf { albedo: vec3f, road: f32 };
fn terrainSurface(wp: vec3f, n: vec3f) -> TerrainSurf {
  let relief = max(u.terrain3.y, 1.0);
  let alt = (wp.y - u.terrain4.x) / relief;
  let slope = 1.0 - n.y;
  let p = wp.xz;
  let v1 = noise2(p / 37.0, 7u);
  let v2 = noise2(p / 230.0, 11u);
  let v3 = noise2(p / 7.0, 13u);
  // Grass from lush to dry, with patches at several scales.
  let dry = clamp(smoothstep(0.35, 0.85, v2) * 0.7 + alt * 0.5 + (v1 - 0.5) * 0.3, 0.0, 1.0);
  var c = mix(vec3f(0.035, 0.075, 0.022), vec3f(0.13, 0.115, 0.05), dry);
  c *= 0.7 + 0.35 * v1 + 0.25 * v3;
  // Rock where it is steep, more of it higher up.
  let rockMix = smoothstep(0.17, 0.3, slope + (v1 - 0.5) * 0.14 + smoothstep(0.5, 0.85, alt) * 0.12);
  let rock = mix(vec3f(0.1, 0.095, 0.085), vec3f(0.11, 0.085, 0.065), v2) * (0.6 + 0.4 * v3 + 0.3 * v1) * (1.0 - 0.3 * smoothstep(0.4, 0.8, slope));
  c = mix(c, rock, rockMix);
  // Sand and wet mud along the shore.
  let water = u.terrain3.x;
  if (water > -1e5) {
    let above = wp.y - water;
    let shore = 1.0 - smoothstep(0.2, 0.9 + v1 * 1.2, above);
    c = mix(c, vec3f(0.27, 0.24, 0.18) * (0.8 + 0.35 * v3), shore * (1.0 - rockMix * 0.6));
    c *= 1.0 - 0.4 * (1.0 - smoothstep(0.0, 0.35, above));
  }
  // Snow above the snow line on gentle slopes; down to the valleys while it snows.
  let line = mix(0.8, -0.2, u.terrain4.w);
  let snow = smoothstep(line, line + 0.04, alt + (v1 - 0.5) * 0.12) * smoothstep(0.36, 0.2, slope + (v3 - 0.5) * 0.1);
  c = mix(c, vec3f(0.7, 0.73, 0.78), snow);
  // The road: asphalt, gravel shoulders, lane markings.
  var road = 0.0;
  let ax = abs(wp.x);
  if (ax < u.terrain2.z) {
    let half = u.terrain4.z;
    let asphalt = 1.0 - smoothstep(half - 0.05, half + 0.05, ax);
    c = mix(vec3f(0.17, 0.16, 0.14) * (0.8 + 0.4 * v3), vec3f(0.035, 0.035, 0.04), asphalt);
    let centre = step(ax, 0.09) * step(fract(wp.z / 12.0), 0.25);
    let edge = step(abs(ax - (half - 0.35)), 0.08);
    c = mix(c, vec3f(0.72, 0.72, 0.68), max(centre, edge) * asphalt);
    c = mix(c, vec3f(0.8, 0.82, 0.86), snow * 0.5);
    road = asphalt;
  }
  return TerrainSurf(c, road);
}
`;

const MESH_FS = /* wgsl */ `
@fragment fn fs(inp: VOut) -> SceneOut {
  let style = styleId();
  let V = normalize(u.camPos.xyz - inp.wp);
  let dist = length(u.camPos.xyz - inp.wp);
  var nf = normalize(cross(dpdx(inp.wp), dpdy(inp.wp)));
  if (dot(nf, V) < 0.0) { nf = -nf; }
  var n = normalize(inp.n);
  if (style == 0u) { n = nf; }
  let L = normalize(u.sunDir.xyz);
  let night = u.sunColor.w;
  var mat = u32(inp.mat.x + 0.5);
  var base = inp.col;
  var emis = inp.col * inp.mat.y * mix(0.25, 1.0, night);
  // Terrain (5): ground cover from height and slope; its road shades like the city's asphalt (4).
  if (mat == 5u) {
    // Fine relief below the mesh resolution: a noise slope added to the normal up close.
    let q = inp.wp.xz / 3.0;
    let dn = vec2f(noise2(q, 31u) - noise2(q + vec2f(0.37, 0.0), 31u), noise2(q, 31u) - noise2(q + vec2f(0.0, 0.37), 31u));
    n = normalize(n + vec3f(dn.x, 0.0, dn.y) * 0.5 * (1.0 - smoothstep(30.0, 120.0, dist)));
    let ts = terrainSurface(inp.wp, n);
    base = ts.albedo;
    if (ts.road > 0.5) { mat = 4u; }
  }

  // Procedural facade windows: no textures, just a function of world position.
  if (mat == 3u && abs(n.y) < 0.5) {
    let hx = select(inp.wp.x, inp.wp.z, abs(n.x) > abs(n.z));
    let g = vec2f(hx / 3.2, inp.wp.y / 3.6);
    let f = fract(g);
    let inWin = step(0.18, f.x) * step(f.x, 0.82) * step(0.22, f.y) * step(f.y, 0.78) * step(2.5, inp.wp.y);
    let cell = floor(g) + vec2f(dot(floor(inp.wp.xz * 0.02), vec2f(13.1, 71.7)));
    let lit = step(hash21(cell), 0.08 + 0.3 * night);
    let warm = mix(vec3f(1.0, 0.72, 0.42), vec3f(0.75, 0.86, 1.0), hash21(cell + 5.3));
    emis += inWin * lit * warm * (0.05 + 1.4 * night);
    base = mix(base, base * 0.3 + vec3f(0.03, 0.04, 0.06), inWin);
  }

  // Surface parameters (used by every style for highlights, fully by the PBR ones).
  var rough = 0.75;
  var f0 = vec3f(0.04);
  var albedo = base;
  if (mat == 1u) { rough = 0.3; f0 = base; albedo = base * 0.05; }
  if (mat == 2u) { rough = 0.15; }
  if (mat == 3u) { rough = 0.45; }
  if (mat == 4u) { rough = mix(0.85, 0.08, u.params.y); albedo *= mix(1.0, 0.5, u.params.y); }
  if (mat == 5u) { rough = mix(0.9, 0.55, u.params.y); albedo *= mix(1.0, 0.75, u.params.y); }

  let sh = min(sunShadow(inp.wp, n, dist), terrainShadow(inp.wp));
  let ndl = max(dot(n, L), 0.0);
  let skyAmb = u.zenith.rgb * 0.6 + u.fogColor.rgb * 0.4;
  let amb = mix(skyAmb * 0.35, skyAmb, n.y * 0.5 + 0.5);
  let sun = u.sunColor.rgb * u.sunDir.w;
  let realistic = style >= 3u;
  let pl = pointLights(inp.wp, n, V, rough, f0, realistic);

  var c: vec3f;
  if (style == 0u) {
    c = base * (amb + sun * ndl * sh + pl.diffuse);
  } else if (style == 1u) {
    let band = floor(ndl * sh * 3.0 + 0.3) / 3.0;
    let pd = dot(pl.diffuse, vec3f(0.333));
    let pq = pl.diffuse * (floor(pd * 4.0 + 0.5) / 4.0) / max(pd, 1e-4);
    let rim = step(0.6, pow(1.0 - max(dot(n, V), 0.0), 2.0));
    c = base * (amb * 1.3 + sun * band + pq) + rim * 0.3 * (skyAmb + sun * 0.3);
  } else if (style == 2u) {
    let wrap = max((dot(n, L) + 0.35) / 1.35, 0.0);
    let H = normalize(L + V);
    c = base * (amb + sun * wrap * mix(0.35, 1.0, sh) + pl.diffuse)
      + sun * pow(max(dot(n, H), 0.0), 48.0) * 0.3 * sh + pl.spec;
  } else {
    let nv = max(dot(n, V), 1e-3);
    // Schlick with roughness: rough surfaces (grass, rock, concrete) don't turn into mirrors at grazing angles.
    let Fv = f0 + (max(vec3f(1.0 - rough), f0) - f0) * pow(1.0 - nv, 5.0);
    let R = reflect(-V, n);
    let env = mix(u.fogColor.rgb, u.zenith.rgb, clamp(R.y, 0.0, 1.0)) * mix(1.0, 0.3, f32(mat == 5u));
    c = albedo * (1.0 - Fv) * (amb + sun * ndl * sh + pl.diffuse)
      + ggx(n, V, L, rough, f0) * sun * sh + pl.spec
      + env * Fv * (1.0 - rough * 0.7);
  }
  // Screen-space reflections: wet ground, lacquered and metal bodies. Fog hides them with distance.
  var refl = 0.0;
  if (mat == 4u) { refl = u.params.y * 0.9; }
  if (mat == 1u) { refl = 0.35; }
  if (mat == 2u) { refl = 0.25; }
  if (mat == 5u) { refl = u.params.y * 0.12; }
  refl *= exp(-pow(dist * u.fogColor.w, 2.0));
  return SceneOut(vec4f(applyFog(c + emis, dist), 1.0), vec4f(dist, refl, n.x, n.z));
}
`;

const VOUT = /* wgsl */ `
struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) wp: vec3f,
  @location(1) n: vec3f,
  @location(2) col: vec3f,
  @location(3) @interpolate(flat) mat: vec2f,
};
`;

/** Instanced meshes (vs) and terrain patches (terrainVs), one fragment shader for both. */
export const MESH = UNIFORMS + SCENE_BINDINGS + SHADING + TERRAIN_SURFACE + INSTANCE_IO + VOUT + /* wgsl */ `
@vertex fn vs(v: VIn) -> VOut {
  let c = cos(v.i0.w);
  let s = sin(v.i0.w);
  let wp = worldPos(v);
  let nl = v.nrm / max(v.i1.xyz, vec3f(1e-4));
  var o: VOut;
  o.pos = u.viewProj * vec4f(wp, 1.0);
  o.wp = wp;
  o.n = normalize(vec3f(c * nl.x + s * nl.z, nl.y, -s * nl.x + c * nl.z));
  o.col = v.i2.rgb;
  o.mat = vec2f(v.i2.w, v.i1.w);
  return o;
}

// A terrain patch: a ${PATCH_GRID}x${PATCH_GRID} grid placed and scaled per instance, lifted to the
// terrain height (the same function as on the CPU). Skirt vertices hang below the edges.
@vertex fn terrainVs(@location(0) uvs: vec3f, @location(1) tile: vec4f) -> VOut {
  let xz = tile.xy + uvs.xy * tile.z;
  let eps = tile.z / ${PATCH_GRID}.0;
  let h = terrainH(xz) - uvs.z * (tile.z * 0.03 + 1.0);
  let wp = vec3f(xz.x, h, xz.y);
  var o: VOut;
  o.pos = u.viewProj * vec4f(wp, 1.0);
  o.wp = wp;
  o.n = terrainNormal(xz, max(eps, 1.0));
  o.col = vec3f(0.0);
  o.mat = vec2f(5.0, 0.0);
  return o;
}
` + MESH_FS;

/**
 * Water: one quad over the terrain at the water level. Wind-driven waves in the normal, sky
 * and sun reflected by Fresnel, light absorbed with depth (the bottom shows through in the
 * shallows), foam on the shore. Blended over what is below; the G-buffer marks it as water
 * so the reflection pass can swap the reflected sky for what the screen actually shows.
 */
export const WATER = UNIFORMS + SCENE_BINDINGS + SHADING + /* wgsl */ `
struct WO { @builtin(position) pos: vec4f, @location(0) wp: vec3f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> WO {
  var q = array<vec2f, 6>(vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0), vec2f(0.0, 1.0));
  // The grid plus the blend into the far hills, which always stand above the water.
  let size = -2.0 * u.terrain.x + ${2 * FAR_BLEND}.0;
  let xz = (q[i] - 0.5) * size;
  let wp = vec3f(xz.x, u.terrain3.x, xz.y);
  var o: WO;
  o.pos = u.viewProj * vec4f(wp, 1.0);
  o.wp = wp;
  return o;
}

// Sum of directional waves: returns the slope (dh/dx, dh/dz).
fn waveSlope(p: vec2f, t: f32, dist: f32) -> vec2f {
  let wind = 0.25 + u.post.y;
  var s = vec2f(0.0);
  var dir = normalize(vec2f(0.8, 0.6));
  var len = 9.0;
  var amp = 0.05 * wind;
  for (var i = 0; i < 6; i++) {
    let k = 6.2832 / len;
    let c = sqrt(9.81 / k);
    let phase = dot(dir, p) * k - c * t + f32(i) * 1.7;
    // Fade waves smaller than a few pixels: no shimmering in the distance.
    let fade = 1.0 - smoothstep(len * 40.0, len * 120.0, dist);
    s += dir * cos(phase) * amp * k * fade;
    dir = vec2f(dir.x * 0.73 - dir.y * 0.68, dir.x * 0.68 + dir.y * 0.73);
    len *= 0.62;
    amp *= 0.6;
  }
  // Rain rings: small fast ripples while it rains.
  let r = u.precip.x * (1.0 - smoothstep(20.0, 60.0, dist));
  s += vec2f(sin(p.x * 11.0 + t * 9.0) + sin(p.y * 13.0 - t * 7.0), cos(p.y * 12.0 + t * 8.0) + sin(p.x * 9.0 - t * 6.0)) * 0.03 * r;
  return s;
}

@fragment fn fs(inp: WO) -> SceneOut {
  let wp = inp.wp;
  let dist = length(u.camPos.xyz - wp);
  let V = normalize(u.camPos.xyz - wp);
  let ground = terrainH(wp.xz);
  let depth = wp.y - ground;
  if (depth <= 0.0) { discard; }
  let t = u.camPos.w;
  let sl = waveSlope(wp.xz, t, dist);
  let n = normalize(vec3f(-sl.x, 1.0, -sl.y));
  let nv = max(dot(n, V), 1e-3);
  let F = 0.02 + 0.98 * pow(1.0 - nv, 5.0);
  let R = reflect(-V, n);
  let L = normalize(u.sunDir.xyz);
  let sh = min(sunShadow(wp, n, dist), terrainShadow(wp));
  let sun = u.sunColor.rgb * u.sunDir.w;
  let skyAmb = u.zenith.rgb * 0.6 + u.fogColor.rgb * 0.4;
  // Body colour: light scattered in the water, greener in the shallows.
  let body = mix(vec3f(0.02, 0.09, 0.09), vec3f(0.004, 0.025, 0.035), smoothstep(0.5, 8.0, depth)) * (skyAmb + sun * 0.35 * sh);
  let glint = ggx(n, V, L, 0.06, vec3f(0.02)) * sun * sh;
  var c = body * (1.0 - F) + skyColor(R) * F + glint;
  var a = max(0.3 + 0.7 * (1.0 - exp(-depth * 0.8)), F);
  // Foam where the water is shallow, broken up by noise and moving with the waves.
  let foamN = noise2(wp.xz * 0.9 + vec2f(t * 0.3, -t * 0.2), 21u) * 0.6 + noise2(wp.xz * 3.1 - vec2f(t * 0.5, 0.0), 23u) * 0.4;
  let foam = (1.0 - smoothstep(0.0, 0.12 + 0.3 * foamN, depth)) * smoothstep(0.4, 0.7, foamN) * 0.8;
  c = mix(c, vec3f(0.8, 0.82, 0.8) * (skyAmb + sun * sh * 0.5 + 0.02), foam);
  a = max(a, foam);
  let refl = F * a * (1.0 - foam) * exp(-pow(dist * u.fogColor.w, 2.0));
  // Water is marked by reflectivity >= 2 (2 + the weight of the reflected sky).
  return SceneOut(vec4f(applyFog(c, dist), a), vec4f(dist, 2.0 + refl, n.x, n.z));
}
`;

export const PRECIP = UNIFORMS + SCENE_BINDINGS + /* wgsl */ `
struct PO { @builtin(position) pos: vec4f, @location(0) a: f32 };
@vertex fn vs(@builtin(vertex_index) vi: u32) -> PO {
  let id = f32(vi / 2u);
  let tail = f32(vi % 2u);
  let size = vec3f(80.0, 40.0, 80.0);
  let h = vec3f(hash21(vec2f(id, 1.7)), hash21(vec2f(id, 9.2)), hash21(vec2f(id, 4.1)));
  let t = u.camPos.w;
  let fall = vec3f(u.precip.w * u.precip.y, -u.precip.y, 0.0);
  let wobble = vec3f(sin(t * 1.3 + id), 0.0, cos(t * 1.1 + id * 1.7)) * select(0.0, 0.4, u.precip.z < 0.2);
  let world = h * size + fall * t + wobble;
  let local = fract((world - u.camPos.xyz) / size) * size - size * 0.5;
  let p = u.camPos.xyz + local - normalize(fall) * u.precip.z * tail;
  var o: PO;
  o.pos = u.viewProj * vec4f(p, 1.0);
  o.a = (1.0 - tail * 0.7) * (1.0 - smoothstep(10.0, 40.0, length(local)));
  return o;
}
@fragment fn fs(inp: PO) -> @location(0) vec4f {
  let light = max(u.zenith.rgb * 4.0 + u.sunColor.rgb * u.sunDir.w * 0.3, vec3f(0.25));
  return vec4f(min(light, vec3f(0.6)), inp.a * 0.22);
}
`;

const FULLSCREEN = /* wgsl */ `
struct FO { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> FO {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
  var o: FO;
  o.pos = vec4f(p, 0.0, 1.0);
  o.uv = p * vec2f(0.5, -0.5) + 0.5;
  return o;
}
`;

/** Bloom: 13-tap downsample chain, then a tent-filter upsample chain blended additively. */
export const BLOOM = FULLSCREEN + /* wgsl */ `
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
fn tap(uv: vec2f, o: vec2f) -> vec3f {
  return textureSampleLevel(src, samp, uv + o / vec2f(textureDimensions(src)), 0.0).rgb;
}
@fragment fn down(inp: FO) -> @location(0) vec4f {
  let uv = inp.uv;
  let a = tap(uv, vec2f(-2.0, -2.0)); let b = tap(uv, vec2f(0.0, -2.0)); let c = tap(uv, vec2f(2.0, -2.0));
  let d = tap(uv, vec2f(-2.0, 0.0));  let e = tap(uv, vec2f(0.0, 0.0));  let f = tap(uv, vec2f(2.0, 0.0));
  let g = tap(uv, vec2f(-2.0, 2.0));  let h = tap(uv, vec2f(0.0, 2.0));  let i = tap(uv, vec2f(2.0, 2.0));
  let j = tap(uv, vec2f(-1.0, -1.0)); let k = tap(uv, vec2f(1.0, -1.0));
  let l = tap(uv, vec2f(-1.0, 1.0));  let m = tap(uv, vec2f(1.0, 1.0));
  var o = e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
  // Clamp fireflies so a single bright pixel does not flash.
  o = min(o, vec3f(64.0));
  return vec4f(o, 1.0);
}
@fragment fn up(inp: FO) -> @location(0) vec4f {
  let uv = inp.uv;
  var s = tap(uv, vec2f(0.0, 0.0)) * 4.0;
  s += (tap(uv, vec2f(-1.0, 0.0)) + tap(uv, vec2f(1.0, 0.0)) + tap(uv, vec2f(0.0, -1.0)) + tap(uv, vec2f(0.0, 1.0))) * 2.0;
  s += tap(uv, vec2f(-1.0, -1.0)) + tap(uv, vec2f(1.0, -1.0)) + tap(uv, vec2f(-1.0, 1.0)) + tap(uv, vec2f(1.0, 1.0));
  return vec4f(s / 16.0, 1.0);
}
`;

/** HDR + bloom -> exposure -> the style's tone curve -> display. */
export const COMPOSITE = UNIFORMS + FULLSCREEN + /* wgsl */ `
@group(0) @binding(1) var hdr: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var bloom: texture_2d<f32>;
fn aces(x: vec3f) -> vec3f {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
}
@fragment fn fs(inp: FO) -> @location(0) vec4f {
  let style = styleId();
  let scene = textureSampleLevel(hdr, samp, inp.uv, 0.0).rgb;
  let glow = textureSampleLevel(bloom, samp, inp.uv, 0.0).rgb;
  var c = mix(scene, glow, u.lighting.y) * u.params.x;
  if (style >= 3u) { c = aces(c); } else { c = clamp(c / (1.0 + c * 0.2), vec3f(0.0), vec3f(1.0)); }
  if (style == 4u) {
    let q = inp.uv - 0.5;
    c *= 1.0 - dot(q, q) * 0.85;
    c += (hash21(inp.pos.xy + fract(u.camPos.w * 7.31) * 517.0) - 0.5) * 0.018;
    c = mix(vec3f(dot(c, vec3f(0.299, 0.587, 0.114))), c, 0.88) * vec3f(1.0, 0.97, 1.04);
  }
  return vec4f(pow(max(c, vec3f(0.0)), vec3f(1.0 / 2.2)), 1.0);
}
`;

/**
 * Post passes on the HDR image, each optional, each reading the scene's second target
 * (distance, reflectivity, normal):
 *   reflect: screen-space reflections, ray-marched against the distance buffer
 *   dof:     depth of field from a thin-lens circle of confusion, single-pass gather
 *   motion:  camera motion blur, from reprojecting each pixel to the shutter-open camera
 */
export const POST = UNIFORMS + FULLSCREEN + /* wgsl */ `
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var gbuf: texture_2d<f32>;

fn dims() -> vec2f { return vec2f(textureDimensions(src)); }
fn colorAt(uv: vec2f) -> vec3f { return textureSampleLevel(src, samp, uv, 0.0).rgb; }
fn gAt(uv: vec2f) -> vec4f {
  let p = clamp(vec2i(uv * dims()), vec2i(0), vec2i(dims()) - 1);
  return textureLoad(gbuf, p, 0);
}
fn rayDir(uv: vec2f) -> vec3f {
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let w = u.invViewProj * vec4f(ndc, 1.0, 1.0);
  return normalize(w.xyz / w.w - u.camPos.xyz);
}
fn toUv(p: vec3f, vp: mat4x4f) -> vec3f {
  let c = vp * vec4f(p, 1.0);
  return vec3f((c.xy / c.w) * vec2f(0.5, -0.5) + 0.5, c.w);
}

@fragment fn reflectFs(inp: FO) -> @location(0) vec4f {
  let uv = inp.uv;
  let base = colorAt(uv);
  let g = gAt(uv);
  if (g.y < 0.01) { return vec4f(base, 1.0); }
  let rd = rayDir(uv);
  let P = u.camPos.xyz + rd * g.x;
  var n = vec3f(g.z, sqrt(max(1.0 - g.z * g.z - g.w * g.w, 0.0)), g.w);
  // Rain ripples on wet ground: a small animated perturbation of the normal.
  let t = u.camPos.w;
  n += vec3f(sin(P.x * 9.0 + t * 7.0) + sin(P.z * 7.3 - t * 5.0), 0.0,
             cos(P.z * 8.1 + t * 6.0) + sin(P.x * 6.7 + t * 4.0)) * 0.012 * u.params.y;
  n = normalize(n);
  let R = reflect(rd, n);
  if (R.y < -0.2) { return vec4f(base, 1.0); }
  var stepLen = max(0.12, g.x * 0.015);
  var p = P + n * 0.05;
  var prev = p;
  var hit = vec3f(0.0);
  var found = 0.0;
  for (var i = 0; i < 40; i++) {
    prev = p;
    p += R * stepLen;
    stepLen *= 1.12;
    let s = toUv(p, u.viewProj);
    if (s.z <= 0.0 || any(s.xy < vec2f(0.0)) || any(s.xy > vec2f(1.0))) { break; }
    let sceneD = gAt(s.xy).x;
    let rayD = length(p - u.camPos.xyz);
    if (rayD > sceneD && rayD - sceneD < stepLen * 1.5 + 0.2) {
      // Refine between the last two points, then fade towards the screen edges.
      var a = prev;
      var b = p;
      for (var k = 0; k < 5; k++) {
        let m = (a + b) * 0.5;
        let sm = toUv(m, u.viewProj);
        if (length(m - u.camPos.xyz) > gAt(sm.xy).x) { b = m; } else { a = m; }
      }
      let sh = toUv(b, u.viewProj).xy;
      // Reject hits that land far from the refined point (a thin object we passed behind).
      if (abs(length(b - u.camPos.xyz) - gAt(sh).x) > stepLen) { break; }
      let edge = min(min(sh.x, 1.0 - sh.x), min(sh.y, 1.0 - sh.y));
      found = smoothstep(0.0, 0.08, edge) * (1.0 - f32(i) / 40.0);
      hit = colorAt(sh);
      break;
    }
  }
  if (g.y >= 2.0) {
    // Water already reflects the sky: where the ray hits something, swap that sky for it.
    let w = (g.y - 2.0) * found * u.post.x;
    return vec4f(max(base + (min(hit, vec3f(32.0)) - skyColor(R)) * w, vec3f(0.0)), 1.0);
  }
  let nv = max(dot(-rd, n), 0.0);
  let fresnel = 0.04 + 0.96 * pow(1.0 - nv, 5.0);
  let k = g.y * mix(0.08, 1.0, fresnel) * found * u.post.x;
  return vec4f(base + min(hit, vec3f(32.0)) * k, 1.0);
}

// Circle of confusion in pixels for a surface at distance d (thin lens, full-frame sensor).
fn coc(d: f32) -> f32 {
  return clamp(u.lens.y * abs(d - u.lens.x) / max(d, 0.05), 0.0, u.lens.z);
}

@fragment fn dofFs(inp: FO) -> @location(0) vec4f {
  // Single-pass scatter-as-gather on a golden-angle spiral. Samples behind the pixel are not
  // allowed to blur more than twice its own CoC, so a sharp subject keeps its edges.
  let uv = inp.uv;
  let px = 1.0 / dims();
  let d0 = gAt(uv).x;
  let s0 = coc(d0);
  var col = colorAt(uv);
  var tot = 1.0;
  let maxR = u.lens.z;
  let radStep = max(0.5, maxR * maxR / 128.0);
  var r = radStep;
  var ang = 0.0;
  for (var i = 0; i < 96; i++) {
    if (r >= maxR) { break; }
    let suv = uv + vec2f(cos(ang), sin(ang)) * r * px;
    let sc = colorAt(suv);
    let sd = gAt(suv).x;
    var ss = coc(sd);
    if (sd > d0) { ss = clamp(ss, 0.0, s0 * 2.0); }
    let m = smoothstep(r - 0.5, r + 0.5, ss);
    col += mix(col / tot, sc, m);
    tot += 1.0;
    r += radStep / r;
    ang += 2.39996323;
  }
  return vec4f(col / tot, 1.0);
}

@fragment fn motionFs(inp: FO) -> @location(0) vec4f {
  // Where was this surface at shutter open? Blur symmetrically along that screen motion.
  let uv = inp.uv;
  let d = min(gAt(uv).x, 20000.0);
  let P = u.camPos.xyz + rayDir(uv) * d;
  let prev = toUv(P, u.shutterVP);
  var vel = uv - prev.xy;
  if (prev.z <= 0.0) { vel = vec2f(0.0); }
  let len = length(vel);
  if (len > 0.05) { vel *= 0.05 / len; }
  if (length(vel * dims()) < 0.5) { return vec4f(colorAt(uv), 1.0); }
  var col = vec3f(0.0);
  let N = 12;
  for (var i = 0; i < N; i++) {
    let k = f32(i) / f32(N - 1) * 2.0 - 1.0;
    col += colorAt(uv + vel * k);
  }
  return vec4f(col / f32(N), 1.0);
}
`;
