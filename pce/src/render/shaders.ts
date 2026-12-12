// WGSL. The scene is rendered in linear HDR; a composite pass applies bloom, exposure and the
// style's tone curve. The style is a rendering layer: the same world, cameras and materials go
// through different shading paths (0 low_poly, 1 cel, 2 stylized, 3 realistic, 4 cinematic).

export const MAX_LIGHTS = 64;
export const CASCADES = 2;

const UNIFORMS = /* wgsl */ `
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
@fragment fn fs(inp: VO) -> @location(0) vec4f {
  let w = u.invViewProj * vec4f(inp.ndc, 1.0, 1.0);
  let dir = normalize(w.xyz / w.w - u.camPos.xyz);
  let h = max(dir.y, 0.0);
  var c = mix(u.fogColor.rgb, u.zenith.rgb, pow(h, 0.45));
  let sd = max(dot(dir, normalize(u.sunDir.xyz)), 0.0);
  let clear = 1.0 - min(u.precip.x * 1.5 + u.fogColor.w * 150.0, 0.9);
  c += u.sunColor.rgb * (pow(sd, 1500.0) * 40.0 + pow(sd, 10.0) * 0.2) * u.sunDir.w * clear;
  let star = step(0.9975, hash13(floor(dir * 420.0)));
  c += vec3f(star) * u.sunColor.w * smoothstep(0.0, 0.25, h) * clear * 1.5;
  return vec4f(c, 1.0);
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

export const MESH = UNIFORMS + SCENE_BINDINGS + INSTANCE_IO + /* wgsl */ `
struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) wp: vec3f,
  @location(1) n: vec3f,
  @location(2) col: vec3f,
  @location(3) @interpolate(flat) mat: vec2f,
};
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

@fragment fn fs(inp: VOut) -> @location(0) vec4f {
  let style = styleId();
  let V = normalize(u.camPos.xyz - inp.wp);
  let dist = length(u.camPos.xyz - inp.wp);
  var nf = normalize(cross(dpdx(inp.wp), dpdy(inp.wp)));
  if (dot(nf, V) < 0.0) { nf = -nf; }
  var n = normalize(inp.n);
  if (style == 0u) { n = nf; }
  let L = normalize(u.sunDir.xyz);
  let night = u.sunColor.w;
  let mat = u32(inp.mat.x + 0.5);
  var base = inp.col;
  var emis = inp.col * inp.mat.y * mix(0.25, 1.0, night);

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

  let sh = sunShadow(inp.wp, n, dist);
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
    let Fv = f0 + (1.0 - f0) * pow(1.0 - nv, 5.0);
    let R = reflect(-V, n);
    let env = mix(u.fogColor.rgb, u.zenith.rgb, clamp(R.y, 0.0, 1.0));
    c = albedo * (1.0 - Fv) * (amb + sun * ndl * sh + pl.diffuse)
      + ggx(n, V, L, rough, f0) * sun * sh + pl.spec
      + env * Fv * (1.0 - rough * 0.7);
  }
  return vec4f(applyFog(c + emis, dist), 1.0);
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
