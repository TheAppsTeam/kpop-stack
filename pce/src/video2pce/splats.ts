// Appearance as code: a smooth mesh gradient plus anisotropic 2D Gaussian splats.
//
//   colour(p) = Mesh(p) + Σ_i c_i · exp(-½ (p − μ_i)ᵀ Σ_i⁻¹ (p − μ_i))
//
// The mesh (uniform cubic B-spline over a grid of control colours) carries the low frequencies
// and is directly editable (it is the palette of the plate). Splats add the detail; their
// colours are residuals and may be negative. Everything is resolution-independent, so a layer
// fitted on a 320×180 work image renders smoothly at 1280×720.
//
// Fitting is deterministic: weighted least squares for the mesh, greedy splat placement where
// the residual is largest (shaped by the local structure tensor), conjugate gradients for the
// colours, then a short Adam refinement of every parameter.
import { blur, type Img, lumaOf, makeImg } from './image.ts';
import { type Region, regionCoverage, renderRegions } from './regions.ts';

/** Floats per splat: x, y, sx, sy, rot, r, g, b (positions and sizes in layer units). */
export const STRIDE = 8;

export interface SplatSet { n: number; data: Float32Array }
export interface Mesh { w: number; h: number; colors: Float32Array }
/** Layer units → pixels of an image: px = (x − ox)·k, py = (y − oy)·k. */
export interface View { ox: number; oy: number; k: number }
export type Rect = [number, number, number, number];

export const emptySplats = (): SplatSet => ({ n: 0, data: new Float32Array(0) });

// ------------------------------------------------------------------------------------- mesh

interface Taps { idx: Int32Array; wt: Float32Array } // 4 taps per sample

/** B-spline taps for n samples whose layer coordinate is coord(i), over [a, b] with m control points. */
function taps(n: number, coord: (i: number) => number, a: number, b: number, m: number): Taps {
  const idx = new Int32Array(n * 4), wt = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) {
    const t = ((coord(i) - a) / (b - a || 1)) * m - 0.5;
    const i0 = Math.floor(t), f = t - i0, f2 = f * f, f3 = f2 * f;
    const w = [(1 - f) ** 3 / 6, (3 * f3 - 6 * f2 + 4) / 6, (-3 * f3 + 3 * f2 + 3 * f + 1) / 6, f3 / 6];
    for (let k = 0; k < 4; k++) {
      idx[i * 4 + k] = Math.max(0, Math.min(m - 1, i0 - 1 + k));
      wt[i * 4 + k] = w[k];
    }
  }
  return { idx, wt };
}

function meshTaps(W: number, H: number, view: View, rect: Rect, mw: number, mh: number) {
  return {
    tx: taps(W, (i) => view.ox + (i + 0.5) / view.k, rect[0], rect[2], mw),
    ty: taps(H, (j) => view.oy + (j + 0.5) / view.k, rect[1], rect[3], mh),
  };
}

/** Render a mesh over a W×H pixel grid (3 channels), adding into out. */
function meshForward(colors: Float32Array, mw: number, mh: number, tx: Taps, ty: Taps, W: number, H: number, out: Float32Array, add: boolean): void {
  const tmp = new Float32Array(mh * W * 3);
  for (let j = 0; j < mh; j++)
    for (let x = 0; x < W; x++) {
      let r = 0, g = 0, b = 0;
      for (let k = 0; k < 4; k++) {
        const c = (j * mw + tx.idx[x * 4 + k]) * 3, w = tx.wt[x * 4 + k];
        r += colors[c] * w; g += colors[c + 1] * w; b += colors[c + 2] * w;
      }
      const o = (j * W + x) * 3;
      tmp[o] = r; tmp[o + 1] = g; tmp[o + 2] = b;
    }
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      let r = 0, g = 0, b = 0;
      for (let k = 0; k < 4; k++) {
        const o = (ty.idx[y * 4 + k] * W + x) * 3, w = ty.wt[y * 4 + k];
        r += tmp[o] * w; g += tmp[o + 1] * w; b += tmp[o + 2] * w;
      }
      const o = (y * W + x) * 3;
      if (add) { out[o] += r; out[o + 1] += g; out[o + 2] += b; } else { out[o] = r; out[o + 1] = g; out[o + 2] = b; }
    }
}

/** Adjoint of meshForward: scatter a 3-channel pixel field into control points. */
function meshAdjoint(field: Float32Array, mw: number, mh: number, tx: Taps, ty: Taps, W: number, H: number): Float32Array {
  const rows = new Float32Array(H * mw * 3);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const f = (y * W + x) * 3;
      for (let k = 0; k < 4; k++) {
        const o = (y * mw + tx.idx[x * 4 + k]) * 3, w = tx.wt[x * 4 + k];
        rows[o] += field[f] * w; rows[o + 1] += field[f + 1] * w; rows[o + 2] += field[f + 2] * w;
      }
    }
  const out = new Float32Array(mw * mh * 3);
  for (let y = 0; y < H; y++)
    for (let k = 0; k < 4; k++) {
      const j = ty.idx[y * 4 + k], w = ty.wt[y * 4 + k];
      for (let i = 0; i < mw; i++) {
        const o = (j * mw + i) * 3, r = (y * mw + i) * 3;
        out[o] += rows[r] * w; out[o + 1] += rows[r + 1] * w; out[o + 2] += rows[r + 2] * w;
      }
    }
  return out;
}

/** Render a mesh into an image region. */
export function renderMesh(mesh: Mesh, rect: Rect, out: Img, view: View, add = false): void {
  const { tx, ty } = meshTaps(out.w, out.h, view, rect, mesh.w, mesh.h);
  meshForward(mesh.colors, mesh.w, mesh.h, tx, ty, out.w, out.h, out.data, add);
}

/** Weighted least-squares mesh with a weak pull towards the mean colour (keeps unseen control points sane). */
export function fitMesh(target: Img, weight: Float32Array | null, view: View, rect: Rect, mw: number, mh: number, iters = 60): Mesh {
  const W = target.w, H = target.h, n = mw * mh * 3;
  const { tx, ty } = meshTaps(W, H, view, rect, mw, mh);
  const wt = (p: number) => (weight ? weight[p] : 1);
  let ws = 0;
  const mean = [0, 0, 0];
  for (let p = 0; p < W * H; p++) { const w = wt(p); ws += w; for (let c = 0; c < 3; c++) mean[c] += w * target.data[p * 3 + c]; }
  for (let c = 0; c < 3; c++) mean[c] /= ws || 1;
  const lambda = 1e-3 * (ws / n + 1);
  const field = new Float32Array(W * H * 3), img = new Float32Array(W * H * 3);
  const apply = (x: Float32Array): Float32Array => {
    meshForward(x, mw, mh, tx, ty, W, H, img, false);
    for (let p = 0; p < W * H; p++) { const w = wt(p); for (let c = 0; c < 3; c++) field[p * 3 + c] = img[p * 3 + c] * w; }
    const r = meshAdjoint(field, mw, mh, tx, ty, W, H);
    for (let i = 0; i < n; i++) r[i] += lambda * x[i];
    return r;
  };
  for (let p = 0; p < W * H; p++) { const w = wt(p); for (let c = 0; c < 3; c++) field[p * 3 + c] = target.data[p * 3 + c] * w; }
  const b = meshAdjoint(field, mw, mh, tx, ty, W, H);
  const x = new Float32Array(n);
  for (let i = 0; i < n; i++) { x[i] = mean[i % 3]; b[i] += lambda * mean[i % 3]; }
  conjugateGradient(apply, b, x, iters);
  for (let i = 0; i < n; i++) x[i] = Math.max(-0.5, Math.min(1.5, x[i]));
  return { w: mw, h: mh, colors: x };
}

/** CG for a symmetric positive definite operator, run separately for the 3 interleaved channels. */
function conjugateGradient(apply: (x: Float32Array) => Float32Array, b: Float32Array, x: Float32Array, iters: number): void {
  const n = x.length;
  const Ax = apply(x);
  const r = new Float32Array(n), p = new Float32Array(n);
  for (let i = 0; i < n; i++) { r[i] = b[i] - Ax[i]; p[i] = r[i]; }
  const rr = [0, 0, 0];
  for (let i = 0; i < n; i++) rr[i % 3] += r[i] * r[i];
  const rr0 = rr.map((v) => v || 1e-30);
  for (let it = 0; it < iters; it++) {
    if (rr[0] < 1e-10 * rr0[0] && rr[1] < 1e-10 * rr0[1] && rr[2] < 1e-10 * rr0[2]) break;
    const Ap = apply(p);
    const pAp = [0, 0, 0];
    for (let i = 0; i < n; i++) pAp[i % 3] += p[i] * Ap[i];
    const alpha = rr.map((v, c) => (pAp[c] > 1e-30 ? v / pAp[c] : 0));
    const rrNew = [0, 0, 0];
    for (let i = 0; i < n; i++) {
      const c = i % 3;
      x[i] += alpha[c] * p[i];
      r[i] -= alpha[c] * Ap[i];
      rrNew[c] += r[i] * r[i];
    }
    const beta = rrNew.map((v, c) => (rr[c] > 1e-30 ? v / rr[c] : 0));
    for (let i = 0; i < n; i++) p[i] = r[i] + beta[i % 3] * p[i];
    rr[0] = rrNew[0]; rr[1] = rrNew[1]; rr[2] = rrNew[2];
  }
}

// ----------------------------------------------------------------------------------- splats

/** Splat geometry in pixel units for a view. */
function pixelGeom(d: Float32Array, i: number, view: View) {
  const o = i * STRIDE;
  const cx = (d[o] - view.ox) * view.k, cy = (d[o + 1] - view.oy) * view.k;
  const sx = Math.max(0.35, d[o + 2] * view.k), sy = Math.max(0.35, d[o + 3] * view.k), rot = d[o + 4];
  const c = Math.cos(rot), s = Math.sin(rot);
  const ix = 1 / (sx * sx), iy = 1 / (sy * sy);
  // q = A dx² + 2B dx dy + C dy²
  const A = c * c * ix + s * s * iy, B = c * s * (ix - iy), C = s * s * ix + c * c * iy;
  const rad = 3 * Math.max(sx, sy);
  return { cx, cy, sx, sy, c, s, A, B, C, rad };
}

/** Add splats into a 3-channel image (pixels of the view). `gain` scales every colour. */
export function addSplats(set: SplatSet, out: Img, view: View, gain = 1): void {
  const d = set.data, W = out.w, H = out.h, o3 = out.data;
  for (let i = 0; i < set.n; i++) {
    const g = pixelGeom(d, i, view);
    const x0 = Math.max(0, Math.floor(g.cx - g.rad)), x1 = Math.min(W - 1, Math.ceil(g.cx + g.rad));
    const y0 = Math.max(0, Math.floor(g.cy - g.rad)), y1 = Math.min(H - 1, Math.ceil(g.cy + g.rad));
    if (x0 > x1 || y0 > y1) continue;
    const r = d[i * STRIDE + 5] * gain, gg = d[i * STRIDE + 6] * gain, b = d[i * STRIDE + 7] * gain;
    for (let y = y0; y <= y1; y++) {
      const dy = y + 0.5 - g.cy;
      for (let x = x0; x <= x1; x++) {
        const dx = x + 0.5 - g.cx;
        const q = g.A * dx * dx + 2 * g.B * dx * dy + g.C * dy * dy;
        if (q > 18) continue;
        const e = Math.exp(-0.5 * q), p = (y * W + x) * 3;
        o3[p] += r * e; o3[p + 1] += gg * e; o3[p + 2] += b * e;
      }
    }
  }
}

/** Precomputed footprints (pixel indices and Gaussian values) for a fixed geometry. */
interface Footprints { start: Int32Array; pix: Int32Array; val: Float32Array }

function footprints(set: SplatSet, view: View, W: number, H: number, weight: Float32Array | null): Footprints {
  const start = new Int32Array(set.n + 1);
  const pix: number[] = [], val: number[] = [];
  for (let i = 0; i < set.n; i++) {
    start[i] = pix.length;
    const g = pixelGeom(set.data, i, view);
    const x0 = Math.max(0, Math.floor(g.cx - g.rad)), x1 = Math.min(W - 1, Math.ceil(g.cx + g.rad));
    const y0 = Math.max(0, Math.floor(g.cy - g.rad)), y1 = Math.min(H - 1, Math.ceil(g.cy + g.rad));
    for (let y = y0; y <= y1; y++)
      for (let x = x0; x <= x1; x++) {
        const p = y * W + x;
        if (weight && !weight[p]) continue;
        const dx = x + 0.5 - g.cx, dy = y + 0.5 - g.cy;
        const q = g.A * dx * dx + 2 * g.B * dx * dy + g.C * dy * dy;
        if (q > 18) continue;
        pix.push(p); val.push(Math.exp(-0.5 * q));
      }
  }
  start[set.n] = pix.length;
  return { start, pix: Int32Array.from(pix), val: Float32Array.from(val) };
}

/** Least-squares splat colours for fixed geometry against a residual target (3 channels). */
function solveColors(set: SplatSet, fp: Footprints, residual: Float32Array, weight: Float32Array | null, npx: number, iters: number): void {
  const n = set.n * 3;
  const lambda = 1e-3;
  const field = new Float32Array(npx * 3);
  const apply = (x: Float32Array): Float32Array => {
    field.fill(0);
    for (let i = 0; i < set.n; i++)
      for (let k = fp.start[i]; k < fp.start[i + 1]; k++) {
        const p = fp.pix[k] * 3, v = fp.val[k];
        field[p] += x[i * 3] * v; field[p + 1] += x[i * 3 + 1] * v; field[p + 2] += x[i * 3 + 2] * v;
      }
    const out = new Float32Array(n);
    for (let i = 0; i < set.n; i++) {
      let r = 0, g = 0, b = 0;
      for (let k = fp.start[i]; k < fp.start[i + 1]; k++) {
        const px = fp.pix[k], p = px * 3, v = fp.val[k] * (weight ? weight[px] : 1);
        r += field[p] * v; g += field[p + 1] * v; b += field[p + 2] * v;
      }
      out[i * 3] = r + lambda * x[i * 3]; out[i * 3 + 1] = g + lambda * x[i * 3 + 1]; out[i * 3 + 2] = b + lambda * x[i * 3 + 2];
    }
    return out;
  };
  const b = new Float32Array(n);
  for (let i = 0; i < set.n; i++)
    for (let k = fp.start[i]; k < fp.start[i + 1]; k++) {
      const px = fp.pix[k], p = px * 3, v = fp.val[k] * (weight ? weight[px] : 1);
      b[i * 3] += residual[p] * v; b[i * 3 + 1] += residual[p + 1] * v; b[i * 3 + 2] += residual[p + 2] * v;
    }
  const x = new Float32Array(n);
  for (let i = 0; i < set.n; i++) for (let c = 0; c < 3; c++) x[i * 3 + c] = set.data[i * STRIDE + 5 + c];
  conjugateGradient(apply, b, x, iters);
  for (let i = 0; i < set.n; i++) for (let c = 0; c < 3; c++) set.data[i * STRIDE + 5 + c] = Math.max(-1.5, Math.min(1.5, x[i * 3 + c]));
}

export interface FitOptions {
  view: View;
  /** Layer rectangle of the mesh. */
  rect: Rect;
  meshW: number;
  meshH: number;
  /** Splat budget. */
  splats: number;
  /** Adam iterations after the greedy fit. */
  iters: number;
  /** Warm start: geometry and colours from the previous keyframe (same budget keeps identities). */
  warm?: SplatSet;
  /** Per-pixel weight 0..1 (mask); null = every pixel. */
  weight?: Float32Array | null;
  /** Flat regions drawn over the mesh: the mesh then fits only what they leave uncovered. */
  regions?: Region[];
}

export interface FitResult { mesh: Mesh; splats: SplatSet; psnr: number }

/** Fit mesh + splats to a target image. Deterministic for the same inputs. */
export function fitLayer(target: Img, opts: FitOptions): FitResult {
  const W = target.w, H = target.h, npx = W * H;
  const weight = opts.weight ?? null;
  const view = opts.view;
  // Regions occlude the mesh: it is fitted to the uncovered pixels (a trace elsewhere keeps it sane).
  let meshWeight = weight;
  if (opts.regions?.length) {
    const cov = regionCoverage(opts.regions, W, H, view);
    meshWeight = new Float32Array(npx);
    for (let p = 0; p < npx; p++) meshWeight[p] = (weight ? weight[p] : 1) * Math.max(0.02, 1 - cov[p]);
  }
  const mesh = fitMesh(target, meshWeight, view, opts.rect, opts.meshW, opts.meshH);
  const base = makeImg(W, H, 3);
  renderMesh(mesh, opts.rect, base, view);
  if (opts.regions?.length) renderRegions(opts.regions, base, view);
  const R0 = new Float32Array(npx * 3);
  for (let i = 0; i < npx * 3; i++) R0[i] = target.data[i] - base.data[i];

  let set: SplatSet;
  if (opts.warm && opts.warm.n > 0) {
    set = { n: opts.warm.n, data: opts.warm.data.slice() };
    solveColors(set, footprints(set, view, W, H, weight), R0, weight, npx, 25);
  } else {
    set = greedySplats(target, R0, weight, view, opts.splats);
  }
  if (opts.iters > 0 && set.n > 0) adamRefine(set, R0, weight, view, W, H, opts.iters);

  // Final quality on the weighted pixels.
  const out = makeImg(W, H, 3);
  out.data.set(base.data);
  addSplats(set, out, view);
  let se = 0, ws = 0;
  for (let p = 0; p < npx; p++) {
    const w = weight ? weight[p] : 1;
    if (!w) continue;
    for (let c = 0; c < 3; c++) {
      const e = Math.max(0, Math.min(1, out.data[p * 3 + c])) - target.data[p * 3 + c];
      se += w * e * e;
    }
    ws += w * 3;
  }
  const mse = se / (ws || 1);
  return { mesh, splats: set, psnr: mse > 0 ? 10 * Math.log10(1 / mse) : 99 };
}

/** Greedy placement: seeds where the residual is largest, shaped by the structure tensor. */
function greedySplats(target: Img, R0: Float32Array, weight: Float32Array | null, view: View, budget: number): SplatSet {
  const W = target.w, H = target.h, npx = W * H;
  const data = new Float32Array(budget * STRIDE);
  const set: SplatSet = { n: 0, data };
  if (budget <= 0) return set;
  let area = 0;
  for (let p = 0; p < npx; p++) area += weight ? weight[p] : 1;
  if (area < 4) return set;
  // Structure tensor of the target's luma (orientation of edges).
  const L = lumaOf(target);
  const J = makeImg(W, H, 3);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const gx = (L.data[y * W + Math.min(W - 1, x + 1)] - L.data[y * W + Math.max(0, x - 1)]) / 2;
      const gy = (L.data[Math.min(H - 1, y + 1) * W + x] - L.data[Math.max(0, y - 1) * W + x]) / 2;
      const o = (y * W + x) * 3;
      J.data[o] = gx * gx; J.data[o + 1] = gx * gy; J.data[o + 2] = gy * gy;
    }
  let rho = Math.max(1.2, 0.85 * Math.sqrt(area / budget));
  const Js = blur(J, Math.max(1, rho * 0.75));
  const residual = R0.slice();
  const batch = Math.max(24, Math.ceil(budget / 6));
  const order = new Int32Array(npx);
  const energy = makeImg(W, H, 1);
  let stall = 0;
  while (set.n < budget && stall < 4) {
    for (let p = 0; p < npx; p++) {
      const w = weight ? weight[p] : 1;
      energy.data[p] = w * (residual[p * 3] ** 2 + residual[p * 3 + 1] ** 2 + residual[p * 3 + 2] ** 2);
    }
    const E = blur(energy, 1).data;
    for (let p = 0; p < npx; p++) order[p] = p;
    order.sort((a, b) => E[b] - E[a]);
    // Occupancy grid of existing seeds for the spacing test.
    const cell = rho, gw = Math.ceil(W / cell) + 1, gh = Math.ceil(H / cell) + 1;
    const grid: number[][] = Array.from({ length: gw * gh }, () => []);
    const put = (x: number, y: number, i: number) => grid[Math.floor(y / cell) * gw + Math.floor(x / cell)].push(i);
    for (let i = 0; i < set.n; i++) put((data[i * STRIDE] - view.ox) * view.k, (data[i * STRIDE + 1] - view.oy) * view.k, i);
    const want = Math.min(batch, budget - set.n);
    let added = 0;
    for (let k = 0; k < npx && added < want; k++) {
      const p = order[k];
      if (E[p] < 1e-6) break;
      const x = (p % W) + 0.5, y = Math.floor(p / W) + 0.5;
      const gx = Math.floor(x / cell), gy = Math.floor(y / cell);
      let free = true;
      for (let dy = -1; dy <= 1 && free; dy++)
        for (let dx = -1; dx <= 1 && free; dx++) {
          const cx = gx + dx, cy = gy + dy;
          if (cx < 0 || cy < 0 || cx >= gw || cy >= gh) continue;
          for (const j of grid[cy * gw + cx]) {
            const sx = (data[j * STRIDE] - view.ox) * view.k - x, sy = (data[j * STRIDE + 1] - view.oy) * view.k - y;
            if (sx * sx + sy * sy < rho * rho) { free = false; break; }
          }
        }
      if (!free) continue;
      // Shape from the structure tensor: long along edges, thin across them.
      const jxx = Js.data[p * 3], jxy = Js.data[p * 3 + 1], jyy = Js.data[p * 3 + 2];
      const tr = jxx + jyy, det = jxx * jyy - jxy * jxy;
      const disc = Math.sqrt(Math.max(0, (tr * tr) / 4 - det));
      const l1 = tr / 2 + disc, l2 = Math.max(0, tr / 2 - disc);
      const ratio = Math.min(3, Math.max(1, Math.sqrt((l1 + 1e-5) / (l2 + 1e-5))));
      const theta = 0.5 * Math.atan2(2 * jxy, jxx - jyy) + Math.PI / 2; // along the edge
      const base = 0.6 * rho;
      const i = set.n++;
      const o = i * STRIDE;
      data[o] = view.ox + x / view.k;
      data[o + 1] = view.oy + y / view.k;
      data[o + 2] = (base * Math.sqrt(ratio)) / view.k;
      data[o + 3] = (base / Math.sqrt(ratio)) / view.k;
      data[o + 4] = theta;
      put(x, y, i);
      added++;
    }
    if (added === 0) { rho *= 0.7; stall++; continue; }
    stall = 0;
    solveColors(set, footprints(set, view, W, H, weight), R0, weight, npx, 18);
    // Residual after this batch.
    const acc = makeImg(W, H, 3);
    addSplats(set, acc, view);
    for (let i = 0; i < npx * 3; i++) residual[i] = R0[i] - acc.data[i];
    if (added < want) rho *= 0.8;
  }
  return { n: set.n, data: data.slice(0, set.n * STRIDE) };
}

/** Adam on every parameter (position, log-size, rotation, colour) against the weighted residual. */
function adamRefine(set: SplatSet, R0: Float32Array, weight: Float32Array | null, view: View, W: number, H: number, iters: number): void {
  const n = set.n, d = set.data, npx = W * H;
  // Parameters in pixel space: x, y, ln sx, ln sy, rot, r, g, b.
  const P = new Float32Array(n * STRIDE);
  for (let i = 0; i < n; i++) {
    const o = i * STRIDE;
    P[o] = (d[o] - view.ox) * view.k; P[o + 1] = (d[o + 1] - view.oy) * view.k;
    P[o + 2] = Math.log(Math.max(0.35, d[o + 2] * view.k)); P[o + 3] = Math.log(Math.max(0.35, d[o + 3] * view.k));
    P[o + 4] = d[o + 4]; P[o + 5] = d[o + 5]; P[o + 6] = d[o + 6]; P[o + 7] = d[o + 7];
  }
  const m = new Float32Array(P.length), v = new Float32Array(P.length), g = new Float32Array(P.length);
  const lr = [0.12, 0.12, 0.03, 0.03, 0.03, 0.012, 0.012, 0.012];
  const b1 = 0.9, b2 = 0.999, eps = 1e-8;
  let ws = 0;
  for (let p = 0; p < npx; p++) ws += weight ? weight[p] : 1;
  const norm = 2 / (ws || 1);
  const acc = new Float32Array(npx * 3);
  const maxLog = Math.log(Math.max(W, H) / 2);
  for (let it = 1; it <= iters; it++) {
    // Forward.
    acc.fill(0);
    for (let i = 0; i < n; i++) {
      const o = i * STRIDE;
      const cx = P[o], cy = P[o + 1], sx = Math.exp(P[o + 2]), sy = Math.exp(P[o + 3]), c = Math.cos(P[o + 4]), s = Math.sin(P[o + 4]);
      const ix = 1 / (sx * sx), iy = 1 / (sy * sy), rad = 3 * Math.max(sx, sy);
      const x0 = Math.max(0, Math.floor(cx - rad)), x1 = Math.min(W - 1, Math.ceil(cx + rad));
      const y0 = Math.max(0, Math.floor(cy - rad)), y1 = Math.min(H - 1, Math.ceil(cy + rad));
      for (let y = y0; y <= y1; y++)
        for (let x = x0; x <= x1; x++) {
          const dx = x + 0.5 - cx, dy = y + 0.5 - cy;
          const u = c * dx + s * dy, w = -s * dx + c * dy;
          const q = u * u * ix + w * w * iy;
          if (q > 18) continue;
          const e = Math.exp(-0.5 * q), p = (y * W + x) * 3;
          acc[p] += P[o + 5] * e; acc[p + 1] += P[o + 6] * e; acc[p + 2] += P[o + 7] * e;
        }
    }
    // Residual (weighted) in place: acc ← w·(R0 − acc).
    for (let p = 0; p < npx; p++) {
      const w = weight ? weight[p] : 1;
      for (let c = 0; c < 3; c++) acc[p * 3 + c] = w * (R0[p * 3 + c] - acc[p * 3 + c]);
    }
    // Backward.
    g.fill(0);
    for (let i = 0; i < n; i++) {
      const o = i * STRIDE;
      const cx = P[o], cy = P[o + 1], sx = Math.exp(P[o + 2]), sy = Math.exp(P[o + 3]), c = Math.cos(P[o + 4]), s = Math.sin(P[o + 4]);
      const ix = 1 / (sx * sx), iy = 1 / (sy * sy), rad = 3 * Math.max(sx, sy);
      const cr = P[o + 5], cg = P[o + 6], cb = P[o + 7];
      const x0 = Math.max(0, Math.floor(cx - rad)), x1 = Math.min(W - 1, Math.ceil(cx + rad));
      const y0 = Math.max(0, Math.floor(cy - rad)), y1 = Math.min(H - 1, Math.ceil(cy + rad));
      let gx = 0, gy = 0, glx = 0, gly = 0, gr = 0, gR = 0, gG = 0, gB = 0;
      for (let y = y0; y <= y1; y++)
        for (let x = x0; x <= x1; x++) {
          const dx = x + 0.5 - cx, dy = y + 0.5 - cy;
          const u = c * dx + s * dy, w = -s * dx + c * dy;
          const q = u * u * ix + w * w * iy;
          if (q > 18) continue;
          const e = Math.exp(-0.5 * q), p = (y * W + x) * 3;
          const rr = acc[p], rg = acc[p + 1], rb = acc[p + 2];
          gR -= rr * e; gG -= rg * e; gB -= rb * e;
          const dot = -(rr * cr + rg * cg + rb * cb) * e; // dL/dG (up to norm)
          gx += dot * (u * c * ix - w * s * iy);
          gy += dot * (u * s * ix + w * c * iy);
          glx += dot * u * u * ix;
          gly += dot * w * w * iy;
          gr += -dot * u * w * (ix - iy);
        }
      g[o] = gx * norm; g[o + 1] = gy * norm; g[o + 2] = glx * norm; g[o + 3] = gly * norm; g[o + 4] = gr * norm;
      g[o + 5] = gR * norm; g[o + 6] = gG * norm; g[o + 7] = gB * norm;
    }
    const bc1 = 1 - b1 ** it, bc2 = 1 - b2 ** it;
    for (let k = 0; k < P.length; k++) {
      m[k] = b1 * m[k] + (1 - b1) * g[k];
      v[k] = b2 * v[k] + (1 - b2) * g[k] * g[k];
      P[k] -= (lr[k % STRIDE] * (m[k] / bc1)) / (Math.sqrt(v[k] / bc2) + eps);
    }
    for (let i = 0; i < n; i++) {
      const o = i * STRIDE;
      P[o + 2] = Math.max(Math.log(0.45), Math.min(maxLog, P[o + 2]));
      P[o + 3] = Math.max(Math.log(0.45), Math.min(maxLog, P[o + 3]));
      for (let c = 5; c < 8; c++) P[o + c] = Math.max(-1.5, Math.min(1.5, P[o + c]));
    }
  }
  for (let i = 0; i < n; i++) {
    const o = i * STRIDE;
    d[o] = view.ox + P[o] / view.k; d[o + 1] = view.oy + P[o + 1] / view.k;
    d[o + 2] = Math.exp(P[o + 2]) / view.k; d[o + 3] = Math.exp(P[o + 3]) / view.k;
    d[o + 4] = P[o + 4]; d[o + 5] = P[o + 5]; d[o + 6] = P[o + 6]; d[o + 7] = P[o + 7];
  }
}

/** Linear blend of two splat sets with the same count (warm-started keyframes keep identities). */
export function lerpSplats(a: SplatSet, b: SplatSet, t: number, out?: SplatSet): SplatSet {
  const n = Math.min(a.n, b.n);
  const r = out && out.data.length >= n * STRIDE ? out : { n, data: new Float32Array(n * STRIDE) };
  r.n = n;
  for (let k = 0; k < n * STRIDE; k++) {
    if (k % STRIDE === 4) {
      // Shortest-way rotation (a Gaussian is symmetric under +π).
      let da = b.data[k] - a.data[k];
      da -= Math.PI * Math.round(da / Math.PI);
      r.data[k] = a.data[k] + da * t;
    } else r.data[k] = a.data[k] + (b.data[k] - a.data[k]) * t;
  }
  return r;
}

// ---------------------------------------------------------------------------- serialisation

export function encodeF32(a: Float32Array): string {
  const bytes = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
  let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

export function decodeF32(b64: string): Float32Array {
  const s = atob(b64);
  const bytes = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) bytes[i] = s.charCodeAt(i);
  return new Float32Array(bytes.buffer, 0, Math.floor(bytes.length / 4));
}
