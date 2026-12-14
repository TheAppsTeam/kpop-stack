// Video analysis for Video2PCE: the measurements the compiler turns into a program.
// Every function here is pure and works on small float images, so it is tested in Node
// against synthetic footage with known cuts, camera moves and object paths.
import { alignCyclic, applySim, fitSim, IDENTITY, invertSim, marchingSquares, resampleClosed, type Sim } from './geom.ts';
import { blur, colorHistogram, components, type Component, dilate, erode, histDistance, type Img, makeImg, otsu, resize, sampleBilinear } from './image.ts';

/** Any decodable video: the browser wraps an HTMLVideoElement, tests generate frames. */
export interface FrameSource {
  readonly duration: number;
  readonly width: number;
  readonly height: number;
  /** RGBA bytes of the frame shown at time t, scaled to w×h. */
  frame(t: number, w: number, h: number): Promise<Uint8ClampedArray>;
}

/** Sample times at `fps`, at most `max` of them, always including the start. */
export function sampleTimes(duration: number, fps: number, max: number): number[] {
  const n = Math.max(2, Math.min(max, Math.floor(duration * fps) + 1));
  const step = duration / n;
  return Array.from({ length: n }, (_, i) => Math.min(duration - 1e-3, i * step + step * 0.5));
}

// --------------------------------------------------------------------------------------- cuts

export interface CutOptions { high: number; low: number; ratio: number; minShot: number }
export const CUT_DEFAULTS: CutOptions = { high: 0.45, low: 0.16, ratio: 3, minShot: 0.4 };

/**
 * Hard cuts from colour-histogram jumps between consecutive samples. Returns the indices i
 * where a new shot starts (between sample i-1 and i). A jump counts if it is large, or
 * moderately large and well above the local level of change (fast motion raises that level);
 * a one-frame flash (i differs, i+1 looks like i-1 again) is not a cut. Nothing is invented:
 * a video without cuts is one shot.
 */
export function detectCuts(hists: Float32Array[], times: number[], o: CutOptions = CUT_DEFAULTS): number[] {
  const n = hists.length;
  const d = new Float32Array(n);
  for (let i = 1; i < n; i++) d[i] = histDistance(hists[i - 1], hists[i]);
  const cuts: number[] = [];
  let last = 0;
  for (let i = 1; i < n; i++) {
    const win: number[] = [];
    for (let k = Math.max(1, i - 8); k <= Math.min(n - 1, i + 8); k++) if (Math.abs(k - i) > 1) win.push(d[k]);
    win.sort((a, b) => a - b);
    const base = win.length ? win[win.length >> 1] : 0;
    const strong = d[i] >= o.high || (d[i] >= o.low && d[i] >= o.ratio * base + 0.04);
    if (!strong) continue;
    if ((i > 1 && d[i - 1] > d[i]) || (i + 1 < n && d[i + 1] > d[i])) continue; // not the local peak
    if (i + 1 < n && histDistance(hists[i - 1], hists[i + 1]) < 0.5 * d[i] && d[i + 1] >= 0.5 * d[i]) continue; // a flash starts
    if (i > 1 && histDistance(hists[i - 2], hists[i]) < 0.5 * d[i] && d[i - 1] >= 0.5 * d[i]) continue; // a flash ends
    if (times[i] - times[last] < o.minShot) continue;
    cuts.push(i);
    last = i;
  }
  return cuts;
}

// ------------------------------------------------------------------------------ camera motion

function sadBlock(a: Img, b: Img, bx: number, by: number, bs: number, dx: number, dy: number): number {
  // Σ |b(x, y) − a(x+dx, y+dy)| over the block; Infinity if the shifted block leaves a.
  if (bx + dx < 0 || by + dy < 0 || bx + dx + bs > a.w || by + dy + bs > a.h) return Infinity;
  let s = 0;
  const W = a.w;
  for (let j = 0; j < bs; j++) {
    const rb = (by + j) * W + bx, ra = (by + dy + j) * W + bx + dx;
    for (let i = 0; i < bs; i++) s += Math.abs(b.data[rb + i] - a.data[ra + i]);
  }
  return s;
}

/** Best integer + sub-pixel displacement of a block of `cur` inside `prev`, searched around (gx, gy). */
function matchBlock(prev: Img, cur: Img, bx: number, by: number, bs: number, gx: number, gy: number, r: number) {
  let best = Infinity, bdx = 0, bdy = 0;
  const cx = Math.round(gx), cy = Math.round(gy);
  for (let dy = cy - r; dy <= cy + r; dy++)
    for (let dx = cx - r; dx <= cx + r; dx++) {
      // Near-ties go to the predicted displacement (a repetitive texture must not pull the fit).
      const s = sadBlock(prev, cur, bx, by, bs, dx, dy) + 1e-3 * ((dx - gx) ** 2 + (dy - gy) ** 2);
      if (s < best) { best = s; bdx = dx; bdy = dy; }
    }
  if (!Number.isFinite(best)) return null;
  // Sub-pixel: Lucas–Kanade from the integer match, the residual re-sampled (bilinear) at the
  // current estimate. One step falls short of a fractional shift by 10–15 %, which a zoom (whose
  // displacements differ across the frame by a pixel or less) turns into a scale bias that adds
  // up along a shot. An exact match gives exactly zero (a parabola through SAD values is biased by
  // asymmetric content and drifts a static camera).
  const W = prev.w, Hh = prev.h, pd = prev.data, cd = cur.data;
  const n = bs * bs, gX = new Float64Array(n), gY = new Float64Array(n);
  let gxx = 0, gxy = 0, gyy = 0;
  for (let j = 0; j < bs; j++)
    for (let i = 0; i < bs; i++) {
      const x = bx + bdx + i, y = by + bdy + j;
      const xl = Math.max(0, x - 1), xr = Math.min(W - 1, x + 1), yu = Math.max(0, y - 1), yd = Math.min(Hh - 1, y + 1);
      const gx = (pd[y * W + xr] - pd[y * W + xl]) / (xr - xl || 1), gy = (pd[yd * W + x] - pd[yu * W + x]) / (yd - yu || 1);
      gX[j * bs + i] = gx; gY[j * bs + i] = gy;
      gxx += gx * gx; gxy += gx * gy; gyy += gy * gy;
    }
  const det = gxx * gyy - gxy * gxy;
  let ux = 0, uy = 0;
  if (det > 1e-10) {
    for (let it = 0; it < 4; it++) {
      // prev at (x + ux, y + uy): bilinear between the integer match and its neighbours.
      const ox = ux < 0 ? -1 : 1, oy = uy < 0 ? -1 : 1, fx = Math.abs(ux), fy = Math.abs(uy);
      let bx_ = 0, by_ = 0;
      for (let j = 0; j < bs; j++)
        for (let i = 0; i < bs; i++) {
          const x = bx + bdx + i, y = by + bdy + j;
          const x1 = Math.max(0, Math.min(W - 1, x + ox)), y1 = Math.max(0, Math.min(Hh - 1, y + oy));
          const top = pd[y * W + x] + (pd[y * W + x1] - pd[y * W + x]) * fx;
          const bot = pd[y1 * W + x] + (pd[y1 * W + x1] - pd[y1 * W + x]) * fx;
          const r = top + (bot - top) * fy - cd[(by + j) * W + bx + i];
          bx_ += gX[j * bs + i] * r; by_ += gY[j * bs + i] * r;
        }
      const dux = -(gyy * bx_ - gxy * by_) / det, duy = -(gxx * by_ - gxy * bx_) / det;
      ux = Math.max(-0.6, Math.min(0.6, ux + dux));
      uy = Math.max(-0.6, Math.min(0.6, uy + duy));
      if (Math.abs(dux) + Math.abs(duy) < 1e-3) break;
    }
  }
  return { dx: bdx + ux, dy: bdy + uy, sad: best / (bs * bs) };
}

/**
 * Shi–Tomasi strength of a block: the smaller eigenvalue of its structure tensor (per pixel) and its
 * ratio to the larger. Flat blocks and blocks with a single edge direction (stripes, bars) cannot
 * tell their motion along the edge (the aperture problem) and would bias the camera: they are skipped.
 */
function blockCorner(im: Img, bx: number, by: number, bs: number): { lmin: number; ratio: number; g: [number, number, number] } {
  const W = im.w, d = im.data;
  let sxx = 0, syy = 0, sxy = 0;
  for (let j = 0; j < bs; j++)
    for (let i = 0; i < bs; i++) {
      const p = (by + j) * W + bx + i;
      const gx = (d[p + 1] - d[p - 1]) / 2, gy = (d[p + W] - d[p - W]) / 2;
      sxx += gx * gx; syy += gy * gy; sxy += gx * gy;
    }
  const a = (sxx + syy) / 2, b = Math.sqrt(((sxx - syy) / 2) ** 2 + sxy * sxy);
  // The tensor scaled by its larger eigenvalue (a corner ≈ identity, an edge ≈ n nᵀ), plus a small
  // floor so that no block is blind in any direction.
  const k = 1 / Math.max(1e-12, a + b), floor = 0.02;
  return { lmin: (a - b) / (bs * bs), ratio: (a - b) / Math.max(1e-12, a + b), g: [sxx * k + floor, sxy * k, syy * k + floor] };
}

/**
 * Robust camera motion from block displacements. Moving objects can hold many blocks (their edges
 * are full of corners), so the fit starts from the displacement most blocks agree on, not from a
 * least-squares average; IRLS with Cauchy weights then refines a translation and a similarity, and
 * the similarity is kept only if it explains the blocks clearly better (a static or panning camera
 * must not pick up zoom from noise, which would accumulate along the shot).
 *
 * A block is trusted only along the directions its texture pins down: an edge or a stripe tells
 * the motion across it, not along it (the aperture problem), and along it the matcher just returns
 * the prediction from the coarser level. So every residual is measured with the block's normalised
 * structure tensor `g` (xx, xy, yy per block): without it, blocks on stripes pulled a slow zoom
 * 15 % short, shot after shot.
 */
function robustMotion(src: number[], dst: number[], g: number[], tau: number): { m: Sim; inliers: number } {
  const n = src.length / 2;
  const maha = (i: number, ex: number, ey: number) => g[3 * i] * ex * ex + 2 * g[3 * i + 1] * ex * ey + g[3 * i + 2] * ey * ey;
  // Corner-like blocks propose a start (an edge's displacement is arbitrary along the edge).
  const cornerish = (i: number) => {
    const a = (g[3 * i] + g[3 * i + 2]) / 2, b = Math.sqrt(((g[3 * i] - g[3 * i + 2]) / 2) ** 2 + g[3 * i + 1] ** 2);
    return a - b >= 0.2 * (a + b);
  };
  let proposers = Array.from({ length: n }, (_, i) => i).filter(cornerish);
  if (proposers.length < 3) proposers = Array.from({ length: n }, (_, i) => i);
  let best = -1, bx = 0, by = 0, bnorm = Infinity;
  const agree = (1.5 * tau) ** 2;
  for (const i of proposers) {
    const dx = dst[2 * i] - src[2 * i], dy = dst[2 * i + 1] - src[2 * i + 1];
    let c = 0;
    for (let j = 0; j < n; j++) if (maha(j, dst[2 * j] - src[2 * j] - dx, dst[2 * j + 1] - src[2 * j + 1] - dy) < agree) c++;
    const nn = Math.hypot(dx, dy);
    if (c > best || (c === best && nn < bnorm)) { best = c; bx = dx; by = dy; bnorm = nn; }
  }
  const w = new Float64Array(n);
  // Cauchy weights, then (hard) none at all beyond 3 τ: a Cauchy outlier still pulls with a force
  // of about 1/e, and a ball bouncing over a static shot would make its camera creep.
  const weigh = (m: Sim, hard = false) => {
    let cost = 0;
    for (let i = 0; i < n; i++) {
      const [x, y] = applySim(m, src[2 * i], src[2 * i + 1]);
      const e2 = maha(i, x - dst[2 * i], y - dst[2 * i + 1]) / (tau * tau);
      w[i] = hard && e2 > 9 ? 0 : 1 / (1 + e2);
      cost += Math.log(1 + e2);
    }
    return cost;
  };
  // Weighted least squares with a 2×2 weight per block: Σ wᵢ (M pᵢ − qᵢ)ᵀ gᵢ (M pᵢ − qᵢ).
  const fitTranslation = (m: Sim): Sim => {
    let a = 0, b = 0, c = 0, rx = 0, ry = 0;
    for (let i = 0; i < n; i++) {
      const gxx = w[i] * g[3 * i], gxy = w[i] * g[3 * i + 1], gyy = w[i] * g[3 * i + 2];
      const dx = dst[2 * i] - src[2 * i], dy = dst[2 * i + 1] - src[2 * i + 1];
      a += gxx; b += gxy; c += gyy; rx += gxx * dx + gxy * dy; ry += gxy * dx + gyy * dy;
    }
    const det = a * c - b * b;
    return det > 1e-12 ? { s: 1, r: 0, x: (c * rx - b * ry) / det, y: (a * ry - b * rx) / det } : m;
  };
  const fitSimilarity = (m: Sim): Sim => {
    // M p = [a −b; b a] p + t, unknowns (a, b, tx, ty); per block J = [[x, −y, 1, 0], [y, x, 0, 1]].
    const N = new Float64Array(16), R = new Float64Array(4);
    for (let i = 0; i < n; i++) {
      const x = src[2 * i], y = src[2 * i + 1], qx = dst[2 * i], qy = dst[2 * i + 1];
      const g00 = w[i] * g[3 * i], g01 = w[i] * g[3 * i + 1], g11 = w[i] * g[3 * i + 2];
      const J0 = [x, -y, 1, 0], J1 = [y, x, 0, 1];
      const gq0 = g00 * qx + g01 * qy, gq1 = g01 * qx + g11 * qy;
      for (let r = 0; r < 4; r++) {
        R[r] += J0[r] * gq0 + J1[r] * gq1;
        for (let c = 0; c < 4; c++) N[r * 4 + c] += J0[r] * (g00 * J0[c] + g01 * J1[c]) + J1[r] * (g01 * J0[c] + g11 * J1[c]);
      }
    }
    const th = solve4(N, R);
    return th ? { s: Math.hypot(th[0], th[1]), r: Math.atan2(th[1], th[0]), x: th[2], y: th[3] } : m;
  };
  const irls = (full: boolean): { m: Sim; cost: number } => {
    let m: Sim = { s: 1, r: 0, x: bx, y: by };
    for (let it = 0; it < 10; it++) {
      weigh(m, it >= 6);
      m = full ? fitSimilarity(m) : fitTranslation(m);
    }
    return { m, cost: weigh(m) };
  };
  const T = irls(false), S = irls(true);
  const pick = S.cost < T.cost - Math.max(2, 0.05 * T.cost) ? S : T;
  let inl = 0;
  for (let i = 0; i < n; i++) {
    const [x, y] = applySim(pick.m, src[2 * i], src[2 * i + 1]);
    if (maha(i, x - dst[2 * i], y - dst[2 * i + 1]) < (2 * tau) ** 2) inl++;
  }
  return { m: pick.m, inliers: n ? inl / n : 0 };
}

/** Solve the 4×4 system N θ = R (Gaussian elimination with partial pivoting); null if singular. */
function solve4(N: Float64Array, R: Float64Array): number[] | null {
  const A = Array.from({ length: 4 }, (_, r) => [N[r * 4], N[r * 4 + 1], N[r * 4 + 2], N[r * 4 + 3], R[r]]);
  for (let c = 0; c < 4; c++) {
    let p = c;
    for (let r = c + 1; r < 4; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    if (Math.abs(A[p][c]) < 1e-12) return null;
    [A[c], A[p]] = [A[p], A[c]];
    for (let r = c + 1; r < 4; r++) {
      const f = A[r][c] / A[c][c];
      for (let k = c; k < 5; k++) A[r][k] -= f * A[c][k];
    }
  }
  const x = [0, 0, 0, 0];
  for (let r = 3; r >= 0; r--) {
    let v = A[r][4];
    for (let k = r + 1; k < 4; k++) v -= A[r][k] * x[k];
    x[r] = v / A[r][r];
  }
  return x;
}

/**
 * Global motion between two luma frames: the similarity that maps coordinates of `cur` (frame
 * heights) to the matching coordinates in `prev`. Coarse-to-fine: an exhaustive global shift
 * at 1/4 resolution, block matching at 1/2 with a similarity fit, refinement at full resolution.
 * Moving objects are outliers of the robust fit.
 */
export function estimateMotion(prev: Img, cur: Img): { m: Sim; inliers: number; blocks: number } {
  const W = prev.w, H = prev.h;
  const p1 = resize(prev, Math.max(8, W >> 1), Math.max(8, H >> 1)), c1 = resize(cur, p1.w, p1.h);
  const p2 = resize(p1, Math.max(8, p1.w >> 1), Math.max(8, p1.h >> 1)), c2 = resize(c1, p2.w, p2.h);
  // 1. Global integer shift at the coarsest level.
  const R = Math.max(3, Math.round(p2.w * 0.2));
  let best = Infinity, gx = 0, gy = 0;
  for (let dy = -R; dy <= R; dy++)
    for (let dx = -R; dx <= R; dx++) {
      let s = 0, cnt = 0;
      for (let y = Math.max(0, -dy); y < Math.min(p2.h, p2.h - dy); y++)
        for (let x = Math.max(0, -dx); x < Math.min(p2.w, p2.w - dx); x++) { s += Math.abs(c2.data[y * p2.w + x] - p2.data[(y + dy) * p2.w + x + dx]); cnt++; }
      if (cnt < p2.w * p2.h * 0.4) continue;
      const v = s / cnt + 1e-4 * (dx * dx + dy * dy); // ties prefer small motion
      if (v < best) { best = v; gx = dx; gy = dy; }
    }
  // 2. Blocks at half resolution around the global shift.
  const level = (pa: Img, ca: Img, predict: (x: number, y: number) => [number, number], r: number) => {
    const bs = 8, found: { cx: number; cy: number; dx: number; dy: number; sad: number; g: [number, number, number] }[] = [];
    for (let by = 2; by + bs <= ca.h - 2; by += bs)
      for (let bx = 2; bx + bs <= ca.w - 2; bx += bs) {
        const cs = blockCorner(ca, bx, by, bs);
        if (cs.lmin < 2e-6 || cs.ratio < 0.05) continue;
        const cx = bx + bs / 2, cy = by + bs / 2;
        const [px, py] = predict(cx, cy);
        const mt = matchBlock(pa, ca, bx, by, bs, px - cx, py - cy, r);
        if (mt) found.push({ cx, cy, dx: mt.dx, dy: mt.dy, sad: mt.sad, g: cs.g });
      }
    // A block whose best match is poor did not find itself: it is on something that moved further
    // than the search window (a ball at the top of its arc). Its clipped displacement looks small and
    // would not stand out as an outlier, so it is dropped here.
    const sads = found.map((f) => f.sad).sort((a, b) => a - b);
    const limit = Math.max(0.02, 3 * (sads[sads.length >> 1] ?? 0));
    const src: number[] = [], dst: number[] = [], g: number[] = [];
    for (const f of found) {
      if (f.sad > limit) continue;
      src.push(f.cx / ca.h, f.cy / ca.h);
      dst.push((f.cx + f.dx) / ca.h, (f.cy + f.dy) / ca.h);
      g.push(...f.g);
    }
    return { src, dst, g };
  };
  const g1 = level(p1, c1, (x, y) => [x + gx * 2, y + gy * 2], 2);
  if (g1.src.length < 12) {
    // Too little texture to trust blocks: the global shift alone.
    return { m: { s: 1, r: 0, x: (gx * 4) / H, y: (gy * 4) / H }, inliers: 0, blocks: g1.src.length / 2 };
  }
  const f1 = robustMotion(g1.src, g1.dst, g1.g, 1.5 / p1.h);
  // 3. Refine at full resolution, predicting each block from the half-resolution fit.
  const g0 = level(prev, cur, (x, y) => { const [u, v] = applySim(f1.m, x / H, y / H); return [u * H, v * H]; }, 2);
  if (g0.src.length < 12) return { m: f1.m, inliers: f1.inliers, blocks: g0.src.length / 2 };
  const f0 = robustMotion(g0.src, g0.dst, g0.g, 1 / H);
  return { m: f0.m, inliers: f0.inliers, blocks: g0.src.length / 2 };
}

/**
 * Chain pairwise motions into transforms from each frame to a reference frame `ref`.
 * pair[i] maps frame i to frame i-1 (pair[0] unused).
 */
export function chainToReference(pair: Sim[], ref: number): Sim[] {
  const n = pair.length;
  const toRef: Sim[] = new Array(n);
  toRef[ref] = { ...IDENTITY };
  for (let i = ref + 1; i < n; i++) toRef[i] = compose(toRef[i - 1], pair[i]);
  for (let i = ref - 1; i >= 0; i--) toRef[i] = compose(toRef[i + 1], invertSim(pair[i + 1]));
  return toRef;
}

function compose(a: Sim, b: Sim): Sim {
  const [x, y] = applySim(a, b.x, b.y);
  return { s: a.s * b.s, r: a.r + b.r, x, y };
}

// ---------------------------------------------------------------------------------- the plate

export interface Plate { img: Img; rect: [number, number, number, number]; coverage: Uint8Array; k: number }

/**
 * Clean background of a shot: the per-pixel median of its frames warped into the reference
 * frame, so the camera can move and objects passing through vanish. `toRef[i]` maps frame i
 * coordinates (frame heights) to reference coordinates. `extent` is the union of every frame's
 * footprint in the reference frame.
 */
export function buildPlate(frames: Img[], toRef: Sim[], extent: [number, number, number, number], k: number): Plate {
  const [x0, y0, x1, y1] = extent;
  const PW = Math.max(4, Math.ceil((x1 - x0) * k)), PH = Math.max(4, Math.ceil((y1 - y0) * k));
  const img = makeImg(PW, PH, 3);
  const coverage = new Uint8Array(PW * PH);
  const fromRef = toRef.map(invertSim);
  const K = frames.length;
  const rs = new Float32Array(K), gs = new Float32Array(K), bs = new Float32Array(K);
  const px = [0, 0, 0];
  const sort = (a: Float32Array, n: number) => {
    for (let i = 1; i < n; i++) { const v = a[i]; let j = i - 1; while (j >= 0 && a[j] > v) { a[j + 1] = a[j]; j--; } a[j + 1] = v; }
  };
  for (let y = 0; y < PH; y++)
    for (let x = 0; x < PW; x++) {
      const qx = x0 + (x + 0.5) / k, qy = y0 + (y + 0.5) / k;
      let n = 0;
      for (let f = 0; f < K; f++) {
        const fr = frames[f];
        const [u, v] = applySim(fromRef[f], qx, qy);
        const X = u * fr.h, Y = v * fr.h;
        if (X < 0.5 || Y < 0.5 || X > fr.w - 0.5 || Y > fr.h - 0.5) continue;
        sampleBilinear(fr, X, Y, px);
        rs[n] = px[0]; gs[n] = px[1]; bs[n] = px[2]; n++;
      }
      const o = (y * PW + x) * 3;
      coverage[y * PW + x] = n;
      if (!n) continue;
      sort(rs, n); sort(gs, n); sort(bs, n);
      const m = n >> 1;
      if (n & 1) { img.data[o] = rs[m]; img.data[o + 1] = gs[m]; img.data[o + 2] = bs[m]; } else {
        img.data[o] = (rs[m - 1] + rs[m]) / 2; img.data[o + 1] = (gs[m - 1] + gs[m]) / 2; img.data[o + 2] = (bs[m - 1] + bs[m]) / 2;
      }
    }
  fillHoles(img, coverage);
  return { img, rect: [x0, y0, x0 + PW / k, y0 + PH / k], coverage, k };
}

/** Diffuse colours into pixels no frame covered. */
function fillHoles(img: Img, coverage: Uint8Array): void {
  const W = img.w, H = img.h;
  let known = Uint8Array.from(coverage, (c) => (c ? 1 : 0));
  if (!known.some((v) => v)) return;
  for (let pass = 0; pass < W + H; pass++) {
    let changed = 0;
    const next = known.slice();
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++) {
        const p = y * W + x;
        if (known[p]) continue;
        let r = 0, g = 0, b = 0, n = 0;
        for (let dy = -1; dy <= 1; dy++)
          for (let dx = -1; dx <= 1; dx++) {
            const xx = x + dx, yy = y + dy;
            if (xx < 0 || yy < 0 || xx >= W || yy >= H) continue;
            const q = yy * W + xx;
            if (!known[q]) continue;
            r += img.data[q * 3]; g += img.data[q * 3 + 1]; b += img.data[q * 3 + 2]; n++;
          }
        if (n) { img.data[p * 3] = r / n; img.data[p * 3 + 1] = g / n; img.data[p * 3 + 2] = b / n; next[p] = 1; changed++; }
      }
    known = next;
    if (!changed) break;
  }
}

/** The plate as seen by a frame: for every frame pixel, sample the plate through toRef. */
export function plateInFrame(plate: Plate, toRef: Sim, w: number, h: number): Img {
  const out = makeImg(w, h, 3);
  const px = [0, 0, 0];
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const [qx, qy] = applySim(toRef, (x + 0.5) / h, (y + 0.5) / h);
      sampleBilinear(plate.img, (qx - plate.rect[0]) * plate.k, (qy - plate.rect[1]) * plate.k, px);
      const o = (y * w + x) * 3;
      out.data[o] = px[0]; out.data[o + 1] = px[1]; out.data[o + 2] = px[2];
    }
  return out;
}

// -------------------------------------------------------------------------------- objects

export interface Blob {
  mask: Uint8Array; // full-frame mask of this object
  comp: Component;
  /** Centroid and size (frame heights), area (fraction of the frame), mean colour. */
  x: number; y: number; size: number; area: number; color: [number, number, number];
}

/** Moving objects: pixels that differ from the plate, cleaned up and split into components. */
export function detectBlobs(frame: Img, bg: Img, opts: { minArea?: number; floor?: number } = {}): { blobs: Blob[]; threshold: number; union: number } {
  const W = frame.w, H = frame.h, n = W * H;
  const diff = makeImg(W, H, 1);
  for (let p = 0; p < n; p++) {
    const dr = frame.data[p * 3] - bg.data[p * 3], dg = frame.data[p * 3 + 1] - bg.data[p * 3 + 1], db = frame.data[p * 3 + 2] - bg.data[p * 3 + 2];
    diff.data[p] = Math.sqrt((dr * dr + dg * dg + db * db) / 3);
  }
  const d = blur(diff, 0.7).data;
  // Hysteresis: Otsu's threshold finds the objects, the floor grows them. A dark wheel under a red
  // car differs from the road less than the body does, but it is part of the same object.
  const floor = opts.floor ?? 0.085;
  const threshold = Math.max(floor, otsu(d, 0, 0.6));
  let mask: Uint8Array<ArrayBufferLike> = new Uint8Array(n);
  for (let p = 0; p < n; p++) mask[p] = d[p] > floor ? 1 : 0;
  mask = erode(dilate(mask, W, H), W, H); // close small gaps
  mask = dilate(erode(mask, W, H), W, H); // remove specks
  const minArea = Math.max(10, Math.round((opts.minArea ?? 0.0015) * n));
  const { labels, comps } = components(mask, W, H, minArea);
  const strong = new Int32Array(comps.length ? Math.max(...comps.map((c) => c.label)) + 1 : 1);
  for (let p = 0; p < n; p++) if (labels[p] && d[p] > threshold) strong[labels[p]]++;
  let union = 0;
  const blobs: Blob[] = [];
  for (const c of comps) {
    if (c.area > 0.85 * n) continue; // the plate failed (light change, cut): not an object
    if (strong[c.label] < Math.max(4, 0.15 * c.area)) continue; // only weak differences: noise, a shadow
    const m = new Uint8Array(n);
    let r = 0, g = 0, b = 0;
    for (let y = c.y0; y <= c.y1; y++)
      for (let x = c.x0; x <= c.x1; x++) {
        const p = y * W + x;
        if (labels[p] !== c.label) continue;
        m[p] = 1;
        r += frame.data[p * 3]; g += frame.data[p * 3 + 1]; b += frame.data[p * 3 + 2];
      }
    union += c.area;
    blobs.push({ mask: m, comp: c, x: c.cx / H, y: c.cy / H, size: Math.sqrt(c.area) / H, area: c.area / n, color: [r / c.area, g / c.area, b / c.area] });
  }
  blobs.sort((a, b) => b.area - a.area);
  return { blobs, threshold, union: union / n };
}

export interface TrackPoint { key: number; blob: Blob; ref: [number, number] }
export interface RawTrack { points: TrackPoint[] }

/**
 * Associate blobs across keyframes into tracks that keep their identity. Positions are compared
 * in reference coordinates (camera motion removed), with a constant-velocity prediction.
 */
export function trackBlobs(perKey: Blob[][], toRef: Sim[], times: number[], maxGap = 2): RawTrack[] {
  interface Live { t: RawTrack; last: TrackPoint; vel: [number, number]; miss: number }
  const live: Live[] = [];
  const done: RawTrack[] = [];
  for (let k = 0; k < perKey.length; k++) {
    const blobs = perKey[k].map((b) => ({ b, ref: applySim(toRef[k], b.x, b.y) as [number, number] }));
    const usedL = new Set<number>(), usedB = new Set<number>();
    // Two rounds: nearby blobs first, then a looser gate for a blob of the same colour and size
    // (a bounce or a sharp turn between keyframes defeats the constant-velocity prediction).
    for (const [gateMul, colTol, areaTol] of [[1, Infinity, Infinity], [3, 0.12, 0.7]]) {
      const pairs: { li: number; bi: number; cost: number }[] = [];
      live.forEach((L, li) => {
        if (usedL.has(li)) return;
        const dt = times[k] - times[L.last.key];
        const px = L.last.ref[0] + L.vel[0] * dt, py = L.last.ref[1] + L.vel[1] * dt;
        blobs.forEach(({ b, ref }, bi) => {
          if (usedB.has(bi)) return;
          const step = Math.hypot(L.vel[0], L.vel[1]) * dt;
          const sigma = Math.max(0.02, 0.5 * Math.max(b.size, L.last.blob.size), 0.5 * step);
          const dist = Math.min(Math.hypot(ref[0] - px, ref[1] - py), Math.hypot(ref[0] - L.last.ref[0], ref[1] - L.last.ref[1])) / sigma;
          const col = Math.hypot(b.color[0] - L.last.blob.color[0], b.color[1] - L.last.blob.color[1], b.color[2] - L.last.blob.color[2]);
          const ar = Math.abs(Math.log(b.area / L.last.blob.area));
          const cost = dist + 2 * col + 0.5 * ar;
          const gate = (L.t.points.length > 1 ? 3.5 : 5) * gateMul;
          if (cost < gate && col < colTol && ar < areaTol) pairs.push({ li, bi, cost });
        });
      });
      pairs.sort((a, b) => a.cost - b.cost);
      for (const p of pairs) {
        if (usedL.has(p.li) || usedB.has(p.bi)) continue;
        usedL.add(p.li); usedB.add(p.bi);
        const L = live[p.li];
        const pt: TrackPoint = { key: k, blob: blobs[p.bi].b, ref: blobs[p.bi].ref };
        const dt = times[k] - times[L.last.key];
        if (dt > 0) L.vel = [(pt.ref[0] - L.last.ref[0]) / dt, (pt.ref[1] - L.last.ref[1]) / dt];
        L.t.points.push(pt);
        L.last = pt;
        L.miss = 0;
      }
    }
    for (let li = live.length - 1; li >= 0; li--) {
      if (usedL.has(li)) continue;
      if (++live[li].miss > maxGap) { done.push(live[li].t); live.splice(li, 1); }
    }
    blobs.forEach(({ b, ref }, bi) => {
      if (usedB.has(bi)) return;
      const pt: TrackPoint = { key: k, blob: b, ref };
      live.push({ t: { points: [pt] }, last: pt, vel: [0, 0], miss: 0 });
    });
  }
  for (const L of live) done.push(L.t);
  return done;
}

/** Contour of a blob: N points (frame heights) around its centroid, as offsets. */
export function blobContour(b: Blob, W: number, H: number, n: number): number[] {
  const loops = marchingSquares(b.mask, W, H);
  if (!loops.length) {
    const r = Math.sqrt(b.area * (W / H) / Math.PI);
    return Array.from({ length: n }, (_, i) => [Math.cos((i / n) * 2 * Math.PI) * r, -Math.sin((i / n) * 2 * Math.PI) * r]).flat();
  }
  const cx = b.comp.cx, cy = b.comp.cy;
  const pts = resampleClosed(loops[0], n, cx, cy);
  const out: number[] = [];
  for (let i = 0; i < n; i++) out.push((pts[2 * i] - cx) / H, (pts[2 * i + 1] - cy) / H);
  return out;
}

export { alignCyclic };

// -------------------------------------------------------------------------------- smoothing

/**
 * One step of a damped spring pulled towards `target` for `h` seconds, solved exactly
 * (stable for any step). zeta < 1 is underdamped: 0.86 overshoots a step by about 0.5 %.
 */
export function springStep(x: number, v: number, target: number, h: number, zeta: number, omega: number): [number, number] {
  const y0 = x - target;
  if (zeta >= 1) {
    // Critically damped (or over): use the critical solution with the same omega.
    const e = Math.exp(-omega * h);
    const y = (y0 + (v + omega * y0) * h) * e;
    const vv = (v - omega * (v + omega * y0) * h) * e;
    return [target + y, vv];
  }
  const wd = omega * Math.sqrt(1 - zeta * zeta);
  const e = Math.exp(-zeta * omega * h), c = Math.cos(wd * h), s = Math.sin(wd * h);
  const B = (v + zeta * omega * y0) / wd;
  const y = e * (y0 * c + B * s);
  const vv = e * (v * c - ((zeta * omega * v + omega * omega * y0) / wd) * s);
  return [target + y, vv];
}

/**
 * Zero-phase spring smoothing of samples at (possibly uneven) times. The least-squares line is
 * taken out first, so a steady motion passes unchanged (a spring alone lags a ramp by 2ζ/ω·v and
 * would pull both ends inwards); a forward and a backward pass over the deviations are averaged,
 * so the smoothing does not shift the timing either.
 */
export function springSmooth(times: number[], values: number[], zeta = 0.86, omega = 10.5): number[] {
  const n = values.length;
  if (n < 3) return values.slice();
  let mt = 0, mv = 0;
  for (let i = 0; i < n; i++) { mt += times[i] / n; mv += values[i] / n; }
  let stt = 0, stv = 0;
  for (let i = 0; i < n; i++) { stt += (times[i] - mt) ** 2; stv += (times[i] - mt) * (values[i] - mv); }
  const slope = stt > 1e-12 ? stv / stt : 0;
  const line = (i: number) => mv + slope * (times[i] - mt);
  const res = values.map((v, i) => v - line(i));
  const pass = (idx: number[]): number[] => {
    const out = new Array<number>(n);
    let x = res[idx[0]];
    // Start moving like the data does, so the first samples do not lag.
    let v = (res[idx[1]] - res[idx[0]]) / (Math.abs(times[idx[1]] - times[idx[0]]) || 1);
    out[idx[0]] = x;
    for (let k = 1; k < n; k++) {
      const h = Math.abs(times[idx[k]] - times[idx[k - 1]]);
      // The target moves linearly over the step: a few exact sub-steps towards the moving target.
      const sub = 4;
      for (let q = 1; q <= sub; q++) {
        const tgt = res[idx[k - 1]] + ((res[idx[k]] - res[idx[k - 1]]) * q) / sub;
        [x, v] = springStep(x, v, tgt, h / sub, zeta, omega);
      }
      out[idx[k]] = x;
    }
    return out;
  };
  const fwd = Array.from({ length: n }, (_, i) => i);
  const f = pass(fwd);
  const b = pass(fwd.slice().reverse());
  return f.map((v, i) => (v + b[i]) / 2 + line(i));
}

// ---------------------------------------------------------------------------------- palette

/** k-means palette of RGB samples (deterministic seeding: farthest point). Sorted by share. */
export function palette(samples: Float32Array, k = 5, iters = 12): { color: [number, number, number]; share: number }[] {
  const n = samples.length / 3;
  if (!n) return [];
  k = Math.min(k, n);
  const cent: number[][] = [];
  const mean = [0, 0, 0];
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) mean[c] += samples[i * 3 + c] / n;
  cent.push(mean);
  const dist = (i: number, c: number[]) => (samples[i * 3] - c[0]) ** 2 + (samples[i * 3 + 1] - c[1]) ** 2 + (samples[i * 3 + 2] - c[2]) ** 2;
  while (cent.length < k) {
    let bi = 0, bd = -1;
    for (let i = 0; i < n; i++) { const d = Math.min(...cent.map((c) => dist(i, c))); if (d > bd) { bd = d; bi = i; } }
    if (bd <= 1e-6) break;
    cent.push([samples[bi * 3], samples[bi * 3 + 1], samples[bi * 3 + 2]]);
  }
  const assign = new Int32Array(n);
  for (let it = 0; it < iters; it++) {
    const sum = cent.map(() => [0, 0, 0, 0]);
    for (let i = 0; i < n; i++) {
      let bj = 0, bd = Infinity;
      for (let j = 0; j < cent.length; j++) { const d = dist(i, cent[j]); if (d < bd) { bd = d; bj = j; } }
      assign[i] = bj;
      for (let c = 0; c < 3; c++) sum[bj][c] += samples[i * 3 + c];
      sum[bj][3]++;
    }
    for (let j = 0; j < cent.length; j++) if (sum[j][3]) cent[j] = [sum[j][0] / sum[j][3], sum[j][1] / sum[j][3], sum[j][2] / sum[j][3]];
  }
  const counts = new Float64Array(cent.length);
  for (let i = 0; i < n; i++) counts[assign[i]]++;
  return cent.map((c, j) => ({ color: c as [number, number, number], share: counts[j] / n })).filter((e) => e.share > 0).sort((a, b) => b.share - a.share);
}

// ------------------------------------------------------------------------------------- audio

/** RMS envelope with a 10 ms hop, normalised to the loudest window. */
export function rmsEnvelope(pcm: Float32Array, sampleRate: number, hop = 0.01): Float32Array {
  const win = Math.max(1, Math.round(sampleRate * hop));
  const n = Math.ceil(pcm.length / win);
  const env = new Float32Array(n);
  let peak = 1e-9;
  for (let b = 0; b < n; b++) {
    let s = 0;
    const a = b * win, e = Math.min(pcm.length, a + win);
    for (let i = a; i < e; i++) s += pcm[i] * pcm[i];
    env[b] = Math.sqrt(s / Math.max(1, e - a));
    if (env[b] > peak) peak = env[b];
  }
  for (let b = 0; b < n; b++) env[b] /= peak;
  return env;
}

/** Onsets: peaks of the positive envelope flux above an adaptive threshold, at least `gap` s apart. */
export function detectOnsets(env: Float32Array, hop = 0.01, gap = 0.1): number[] {
  const n = env.length;
  const flux = new Float32Array(n);
  for (let i = 1; i < n; i++) flux[i] = Math.max(0, env[i] - env[i - 1]);
  const out: number[] = [];
  const W = Math.round(0.25 / hop);
  let last = -Infinity;
  for (let i = 1; i < n - 1; i++) {
    if (flux[i] < flux[i - 1] || flux[i] < flux[i + 1]) continue;
    let s = 0, c = 0;
    for (let k = Math.max(0, i - W); k <= Math.min(n - 1, i + W); k++) { s += flux[k]; c++; }
    const thr = (s / c) * 2.5 + 0.03;
    if (flux[i] < thr) continue;
    const t = i * hop;
    if (t - last < gap) continue;
    out.push(t);
    last = t;
  }
  return out;
}

/** Edge-weighted centre of attention of a luma image (0..1 of width and height). */
export function focalPoint(lum: Img): [number, number] {
  const W = lum.w, H = lum.h;
  let ws = 0, wx = 0, wy = 0;
  for (let y = 1; y < H - 1; y++)
    for (let x = 1; x < W - 1; x++) {
      const gx = lum.data[y * W + x + 1] - lum.data[y * W + x - 1];
      const gy = lum.data[(y + 1) * W + x] - lum.data[(y - 1) * W + x];
      const m = Math.hypot(gx, gy);
      if (m < 0.06) continue;
      ws += m; wx += m * (x + 0.5) / W; wy += m * (y + 0.5) / H;
    }
  return ws > 0 ? [wx / ws, wy / ws] : [0.5, 0.5];
}

export { colorHistogram };
