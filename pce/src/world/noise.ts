// Deterministic noise, written twice: in TypeScript for the CPU (terrain generation, placing
// cars, trees and the camera on the ground) and in WGSL for the GPU (the terrain mesh and the
// water). Both use the same integer hash, so they agree to float precision. Only integer ops,
// + - * / and sqrt are used on the CPU side: the result is the same on every JS engine.

/** 32-bit integer hash of a lattice point, in [0, 1). */
export function hash2(ix: number, iz: number, seed: number): number {
  let h = (Math.imul(ix | 0, 0x8da6b343) ^ Math.imul(iz | 0, 0xd8163841) ^ Math.imul(seed | 0, 0xcb1ab31f)) >>> 0;
  h = Math.imul(h ^ (h >>> 16), 0x7feb352d) >>> 0;
  h = Math.imul(h ^ (h >>> 15), 0x846ca68b) >>> 0;
  h = (h ^ (h >>> 16)) >>> 0;
  // The top 24 bits: exactly representable in f32, so the GPU gets the very same value.
  return (h >>> 8) / 16777216;
}

export function hash3(ix: number, iy: number, iz: number, seed: number): number {
  return hash2(ix ^ Math.imul(iy | 0, 0x2c1b3c6d), iz, seed);
}

const fade = (t: number) => t * t * t * (t * (t * 6 - 15) + 10);

/** Value noise with a quintic fade, in [0, 1). */
export function noise2(x: number, z: number, seed: number): number {
  const ix = Math.floor(x), iz = Math.floor(z);
  const fx = x - ix, fz = z - iz;
  const u = fade(fx), v = fade(fz);
  const a = hash2(ix, iz, seed), b = hash2(ix + 1, iz, seed);
  const c = hash2(ix, iz + 1, seed), d = hash2(ix + 1, iz + 1, seed);
  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}

export function noise3(x: number, y: number, z: number, seed: number): number {
  const ix = Math.floor(x), iy = Math.floor(y), iz = Math.floor(z);
  const u = fade(x - ix), v = fade(y - iy), w = fade(z - iz);
  const l = (a: number, b: number, t: number) => a + (b - a) * t;
  const h = (dx: number, dy: number, dz: number) => hash3(ix + dx, iy + dy, iz + dz, seed);
  return l(
    l(l(h(0, 0, 0), h(1, 0, 0), u), l(h(0, 1, 0), h(1, 1, 0), u), v),
    l(l(h(0, 0, 1), h(1, 0, 1), u), l(h(0, 1, 1), h(1, 1, 1), u), v),
    w,
  );
}

/** Fractal sum of `octaves` layers, centred on 0, roughly in [-0.5, 0.5]. */
export function fbm2(x: number, z: number, seed: number, octaves: number, gain = 0.5): number {
  let s = 0, a = 0.5, f = 1, norm = 0;
  for (let o = 0; o < octaves; o++) {
    s += (noise2(x * f, z * f, seed + o) - 0.5) * a;
    norm += a;
    a *= gain;
    f *= 2.03;
  }
  return s / norm;
}

/** Ridged multifractal: sharp crests where the noise crosses its midpoint. In [0, 1]. */
export function ridged2(x: number, z: number, seed: number, octaves: number): number {
  let s = 0, a = 0.5, f = 1, norm = 0, prev = 1;
  for (let o = 0; o < octaves; o++) {
    let r = 1 - Math.abs(noise2(x * f, z * f, seed + 101 + o) * 2 - 1);
    r *= r;
    s += r * a * prev;
    norm += a;
    prev = r;
    a *= 0.5;
    f *= 2.07;
  }
  return s / norm;
}

/** The fine detail added on top of the terrain grid, in metres per unit amplitude. */
export const DETAIL_WAVELENGTH = 36;
export const DETAIL_OCTAVES = 3;
export function detail(x: number, z: number, seed: number): number {
  let s = 0, a = 1, f = 1 / DETAIL_WAVELENGTH;
  for (let o = 0; o < DETAIL_OCTAVES; o++) {
    s += (noise2(x * f, z * f, seed + 17 + o) - 0.5) * a;
    a *= 0.45;
    f *= 2;
  }
  return s;
}

/** The same functions in WGSL (seeds are passed as u32). */
export const NOISE_WGSL = /* wgsl */ `
fn nhash2(ix: i32, iz: i32, seed: u32) -> f32 {
  var h = (bitcast<u32>(ix) * 0x8da6b343u) ^ (bitcast<u32>(iz) * 0xd8163841u) ^ (seed * 0xcb1ab31fu);
  h = (h ^ (h >> 16u)) * 0x7feb352du;
  h = (h ^ (h >> 15u)) * 0x846ca68bu;
  h = h ^ (h >> 16u);
  return f32(h >> 8u) / 16777216.0;
}
fn nfade(t: vec2f) -> vec2f { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }
fn noise2(p: vec2f, seed: u32) -> f32 {
  let i = floor(p);
  let f = p - i;
  let w = nfade(f);
  let ix = i32(i.x);
  let iz = i32(i.y);
  let a = nhash2(ix, iz, seed);
  let b = nhash2(ix + 1, iz, seed);
  let c = nhash2(ix, iz + 1, seed);
  let d = nhash2(ix + 1, iz + 1, seed);
  return a + (b - a) * w.x + (c - a) * w.y + (a - b - c + d) * w.x * w.y;
}
fn detailNoise(p: vec2f, seed: u32) -> f32 {
  var s = 0.0;
  var a = 1.0;
  var f = 1.0 / ${DETAIL_WAVELENGTH}.0;
  for (var o = 0u; o < ${DETAIL_OCTAVES}u; o++) {
    s += (noise2(p * f, seed + 17u + o) - 0.5) * a;
    a *= 0.45;
    f *= 2.0;
  }
  return s;
}
`;
