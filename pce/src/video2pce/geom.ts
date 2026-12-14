// Geometry for Video2PCE: similarity transforms (the camera), polygons (object contours),
// marching squares and anti-aliased rasterisation of polygons and polylines.
// Points are flat arrays [x0, y0, x1, y1, ...].

/** Similarity transform f(p) = s·R(r)·p + (x, y). */
export interface Sim { s: number; r: number; x: number; y: number }

export const IDENTITY: Sim = { s: 1, r: 0, x: 0, y: 0 };

export function applySim(m: Sim, px: number, py: number): [number, number] {
  const c = Math.cos(m.r) * m.s, s = Math.sin(m.r) * m.s;
  return [c * px - s * py + m.x, s * px + c * py + m.y];
}

/** a ∘ b: first b, then a. */
export function composeSim(a: Sim, b: Sim): Sim {
  const [x, y] = applySim(a, b.x, b.y);
  return { s: a.s * b.s, r: a.r + b.r, x, y };
}

export function invertSim(m: Sim): Sim {
  const s = 1 / m.s, r = -m.r;
  const c = Math.cos(r) * s, sn = Math.sin(r) * s;
  return { s, r, x: -(c * m.x - sn * m.y), y: -(sn * m.x + c * m.y) };
}

/** Interpolation for nearby transforms: log-scale, angle and translation linearly. */
export function lerpSim(a: Sim, b: Sim, t: number): Sim {
  return {
    s: Math.exp(Math.log(a.s) + (Math.log(b.s) - Math.log(a.s)) * t),
    r: a.r + (b.r - a.r) * t,
    x: a.x + (b.x - a.x) * t,
    y: a.y + (b.y - a.y) * t,
  };
}

/** Weighted least-squares similarity mapping src points onto dst points. */
export function fitSim(src: ArrayLike<number>, dst: ArrayLike<number>, w?: ArrayLike<number>): Sim {
  const n = src.length / 2;
  let ws = 0, sx = 0, sy = 0, dx = 0, dy = 0;
  for (let i = 0; i < n; i++) {
    const wt = w ? w[i] : 1;
    ws += wt; sx += wt * src[2 * i]; sy += wt * src[2 * i + 1]; dx += wt * dst[2 * i]; dy += wt * dst[2 * i + 1];
  }
  if (ws <= 1e-12) return { ...IDENTITY };
  sx /= ws; sy /= ws; dx /= ws; dy /= ws;
  let num_a = 0, num_b = 0, den = 0;
  for (let i = 0; i < n; i++) {
    const wt = w ? w[i] : 1;
    const ax = src[2 * i] - sx, ay = src[2 * i + 1] - sy, bx = dst[2 * i] - dx, by = dst[2 * i + 1] - dy;
    num_a += wt * (ax * bx + ay * by);
    num_b += wt * (ax * by - ay * bx);
    den += wt * (ax * ax + ay * ay);
  }
  if (den <= 1e-12) return { s: 1, r: 0, x: dx - sx, y: dy - sy };
  const a = num_a / den, b = num_b / den;
  return { s: Math.hypot(a, b), r: Math.atan2(b, a), x: dx - (a * sx - b * sy), y: dy - (b * sx + a * sy) };
}

// ---------------------------------------------------------------------------------- polygons

export function polyArea(p: ArrayLike<number>): number {
  let a = 0;
  const n = p.length / 2;
  for (let i = 0, j = n - 1; i < n; j = i++) a += p[2 * j] * p[2 * i + 1] - p[2 * i] * p[2 * j + 1];
  return a / 2;
}

export function polyCentroid(p: ArrayLike<number>): [number, number] {
  const n = p.length / 2;
  let a = 0, cx = 0, cy = 0;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const f = p[2 * j] * p[2 * i + 1] - p[2 * i] * p[2 * j + 1];
    a += f; cx += (p[2 * j] + p[2 * i]) * f; cy += (p[2 * j + 1] + p[2 * i + 1]) * f;
  }
  if (Math.abs(a) < 1e-12) {
    let x = 0, y = 0;
    for (let i = 0; i < n; i++) { x += p[2 * i]; y += p[2 * i + 1]; }
    return [x / n, y / n];
  }
  return [cx / (3 * a), cy / (3 * a)];
}

/**
 * Resample a closed polygon to n points equally spaced along its length, counter-clockwise in
 * screen coordinates (y down), starting where the ray from (cx, cy) at angle 0 leaves the shape.
 * The same start rule on every keyframe lets contours be interpolated point by point.
 */
export function resampleClosed(p: ArrayLike<number>, n: number, cx: number, cy: number): number[] {
  let pts = Array.from(p);
  if (polyArea(pts) > 0) { // positive area = clockwise on screen (y down); make it counter-clockwise
    const r: number[] = [];
    for (let i = pts.length / 2 - 1; i >= 0; i--) r.push(pts[2 * i], pts[2 * i + 1]);
    pts = r;
  }
  const m = pts.length / 2;
  // Start: the farthest crossing of the +x ray from the centre; else the rightmost vertex.
  let startSeg = 0, startT = 0, best = -Infinity;
  for (let i = 0; i < m; i++) {
    const ax = pts[2 * i] - cx, ay = pts[2 * i + 1] - cy;
    const j = (i + 1) % m;
    const bx = pts[2 * j] - cx, by = pts[2 * j + 1] - cy;
    if ((ay <= 0 && by > 0) || (ay > 0 && by <= 0)) {
      const t = ay / (ay - by);
      const x = ax + (bx - ax) * t;
      if (x > 0 && x > best) { best = x; startSeg = i; startT = t; }
    }
  }
  if (best === -Infinity) {
    let mx = -Infinity;
    for (let i = 0; i < m; i++) if (pts[2 * i] > mx) { mx = pts[2 * i]; startSeg = i; startT = 0; }
  }
  // Rotate so the walk starts at the start point.
  const sx = pts[2 * startSeg] + (pts[2 * ((startSeg + 1) % m)] - pts[2 * startSeg]) * startT;
  const sy = pts[2 * startSeg + 1] + (pts[2 * ((startSeg + 1) % m) + 1] - pts[2 * startSeg + 1]) * startT;
  const walk: number[] = [sx, sy];
  for (let k = 1; k <= m; k++) { const i = (startSeg + k) % m; walk.push(pts[2 * i], pts[2 * i + 1]); }
  walk.push(sx, sy);
  const segs = walk.length / 2 - 1;
  const len: number[] = [0];
  for (let i = 0; i < segs; i++) len.push(len[i] + Math.hypot(walk[2 * i + 2] - walk[2 * i], walk[2 * i + 3] - walk[2 * i + 1]));
  const total = len[segs] || 1;
  const out: number[] = [];
  let seg = 0;
  for (let k = 0; k < n; k++) {
    const d = (k / n) * total;
    while (seg < segs - 1 && len[seg + 1] < d) seg++;
    const span = len[seg + 1] - len[seg] || 1;
    const t = (d - len[seg]) / span;
    out.push(walk[2 * seg] + (walk[2 * seg + 2] - walk[2 * seg]) * t, walk[2 * seg + 1] + (walk[2 * seg + 3] - walk[2 * seg + 1]) * t);
  }
  return out;
}

/** The cyclic shift of pts that best matches ref point by point (same point count). */
export function alignCyclic(ref: ArrayLike<number>, pts: ArrayLike<number>): number[] {
  const n = pts.length / 2;
  let bestK = 0, best = Infinity;
  for (let k = 0; k < n; k++) {
    let e = 0;
    for (let i = 0; i < n; i++) {
      const j = (i + k) % n;
      e += (pts[2 * j] - ref[2 * i]) ** 2 + (pts[2 * j + 1] - ref[2 * i + 1]) ** 2;
      if (e >= best) break;
    }
    if (e < best) { best = e; bestK = k; }
  }
  const out: number[] = [];
  for (let i = 0; i < n; i++) { const j = (i + bestK) % n; out.push(pts[2 * j], pts[2 * j + 1]); }
  return out;
}

/** Douglas–Peucker simplification of a closed polygon (keeps at least 3 points). */
export function simplifyClosed(p: ArrayLike<number>, eps: number): number[] {
  const n = p.length / 2;
  if (n <= 3) return Array.from(p);
  const keep = new Uint8Array(n);
  // Split at the two farthest points so both halves are open chains.
  let far = 0, fd = -1;
  for (let i = 1; i < n; i++) { const d = (p[2 * i] - p[0]) ** 2 + (p[2 * i + 1] - p[1]) ** 2; if (d > fd) { fd = d; far = i; } }
  keep[0] = keep[far] = 1;
  const rec = (a: number, b: number) => { // chain a..b (indices mod n, b after a)
    const len = (b - a + n) % n;
    if (len < 2) return;
    const ax = p[2 * a], ay = p[2 * a + 1], bx = p[2 * (b % n)], by = p[2 * (b % n) + 1];
    const dx = bx - ax, dy = by - ay, L = Math.hypot(dx, dy) || 1e-12;
    let mi = -1, md = -1;
    for (let k = 1; k < len; k++) {
      const i = (a + k) % n;
      const d = Math.abs((p[2 * i] - ax) * dy - (p[2 * i + 1] - ay) * dx) / L;
      if (d > md) { md = d; mi = i; }
    }
    if (md > eps) { keep[mi] = 1; rec(a, mi < a ? mi + n : mi); rec(mi, b); }
  };
  rec(0, far);
  rec(far, n);
  const out: number[] = [];
  for (let i = 0; i < n; i++) if (keep[i]) out.push(p[2 * i], p[2 * i + 1]);
  return out;
}

/**
 * Marching squares over a binary mask sampled at pixel centres. Returns closed loops in pixel
 * coordinates (centres at +0.5), longest first. The mask is treated as 0 outside the image.
 */
export function marchingSquares(mask: Uint8Array, w: number, h: number): number[][] {
  const at = (x: number, y: number) => (x >= 0 && y >= 0 && x < w && y < h ? mask[y * w + x] : 0);
  // Segment endpoints are edge midpoints, keyed by integer ids on a doubled grid.
  const next = new Map<number, number>();
  const W2 = 2 * (w + 2) + 1;
  const key = (x2: number, y2: number) => (y2 + 2) * W2 + (x2 + 2);
  const seg = (ax2: number, ay2: number, bx2: number, by2: number) => next.set(key(ax2, ay2), key(bx2, by2));
  for (let y = -1; y < h; y++)
    for (let x = -1; x < w; x++) {
      // Cell corners: tl (x, y), tr (x+1, y), br (x+1, y+1), bl (x, y+1); doubled coords of edge midpoints.
      const tl = at(x, y), tr = at(x + 1, y), br = at(x + 1, y + 1), bl = at(x, y + 1);
      const code = (tl << 3) | (tr << 2) | (br << 1) | bl;
      if (code === 0 || code === 15) continue;
      const T: [number, number] = [2 * x + 1, 2 * y], R: [number, number] = [2 * x + 2, 2 * y + 1];
      const B: [number, number] = [2 * x + 1, 2 * y + 2], L: [number, number] = [2 * x, 2 * y + 1];
      // Orientation: the inside is on the left of each segment (y down), so loops close consistently.
      const s = (a: [number, number], b: [number, number]) => seg(a[0], a[1], b[0], b[1]);
      switch (code) {
        case 1: s(B, L); break;            // bl
        case 2: s(R, B); break;            // br
        case 3: s(R, L); break;            // br bl
        case 4: s(T, R); break;            // tr
        case 5: s(T, L); s(B, R); break;   // tr bl (saddle: separate)
        case 6: s(T, B); break;            // tr br
        case 7: s(T, L); break;            // tr br bl
        case 8: s(L, T); break;            // tl
        case 9: s(B, T); break;            // tl bl
        case 10: s(L, B); s(R, T); break;  // tl br (saddle: separate)
        case 11: s(R, T); break;           // tl br bl
        case 12: s(L, R); break;           // tl tr
        case 13: s(B, R); break;           // tl tr bl
        case 14: s(L, B); break;           // tl tr br
      }
    }
  const loops: number[][] = [];
  const seen = new Set<number>();
  for (const start of next.keys()) {
    if (seen.has(start)) continue;
    const loop: number[] = [];
    let k: number | undefined = start;
    while (k !== undefined && !seen.has(k)) {
      seen.add(k);
      const x2 = (k % W2) - 2, y2 = Math.floor(k / W2) - 2;
      loop.push(x2 / 2 + 0.5, y2 / 2 + 0.5);
      k = next.get(k);
    }
    if (loop.length >= 6) loops.push(loop);
  }
  loops.sort((a, b) => b.length - a.length);
  return loops;
}

// ------------------------------------------------------------------------------ rasterising

/** Fractional coverage of a polygon (pixel coordinates) over the pixels of a w×h buffer, max-combined into cov. */
export function fillPolygon(p: ArrayLike<number>, w: number, h: number, cov: Float32Array, opacity = 1): void {
  const n = p.length / 2;
  if (n < 3) return;
  let y0 = Infinity, y1 = -Infinity, x0 = Infinity, x1 = -Infinity;
  for (let i = 0; i < n; i++) { y0 = Math.min(y0, p[2 * i + 1]); y1 = Math.max(y1, p[2 * i + 1]); x0 = Math.min(x0, p[2 * i]); x1 = Math.max(x1, p[2 * i]); }
  const ys = Math.max(0, Math.floor(y0)), ye = Math.min(h - 1, Math.ceil(y1));
  const xs = Math.max(0, Math.floor(x0)), xe = Math.min(w - 1, Math.ceil(x1));
  if (ys > ye || xs > xe) return;
  const rowW = xe - xs + 1;
  const row = new Float32Array(rowW);
  const xsx: number[] = [];
  const SUB = 4;
  for (let y = ys; y <= ye; y++) {
    row.fill(0);
    for (let sub = 0; sub < SUB; sub++) {
      const sy = y + (sub + 0.5) / SUB;
      xsx.length = 0;
      for (let i = 0, j = n - 1; i < n; j = i++) {
        const ay = p[2 * j + 1], by = p[2 * i + 1];
        if ((ay <= sy && by > sy) || (by <= sy && ay > sy)) xsx.push(p[2 * j] + ((sy - ay) / (by - ay)) * (p[2 * i] - p[2 * j]));
      }
      xsx.sort((a, b) => a - b);
      for (let k = 0; k + 1 < xsx.length; k += 2) {
        const a = Math.max(xs, xsx[k]), b = Math.min(xe + 1, xsx[k + 1]);
        if (b <= a) continue;
        const ia = Math.floor(a), ib = Math.floor(b);
        if (ia === ib) { row[ia - xs] += (b - a) / SUB; continue; }
        row[ia - xs] += (ia + 1 - a) / SUB;
        for (let x = ia + 1; x < ib && x <= xe; x++) row[x - xs] += 1 / SUB;
        if (ib <= xe) row[ib - xs] += (b - ib) / SUB;
      }
    }
    for (let x = 0; x < rowW; x++) {
      const v = Math.min(1, row[x]) * opacity;
      const i = y * w + xs + x;
      if (v > cov[i]) cov[i] = v;
    }
  }
}

/** Coverage of a polyline of the given width (pixels), max-combined into cov. */
export function strokePolyline(p: ArrayLike<number>, closed: boolean, width: number, w: number, h: number, cov: Float32Array, opacity = 1): void {
  const n = p.length / 2;
  const half = width / 2;
  const segs = closed ? n : n - 1;
  for (let s = 0; s < segs; s++) {
    const ax = p[2 * s], ay = p[2 * s + 1], bx = p[2 * ((s + 1) % n)], by = p[2 * ((s + 1) % n) + 1];
    const dx = bx - ax, dy = by - ay, L2 = dx * dx + dy * dy || 1e-12;
    const x0 = Math.max(0, Math.floor(Math.min(ax, bx) - half - 1)), x1 = Math.min(w - 1, Math.ceil(Math.max(ax, bx) + half + 1));
    const y0 = Math.max(0, Math.floor(Math.min(ay, by) - half - 1)), y1 = Math.min(h - 1, Math.ceil(Math.max(ay, by) + half + 1));
    for (let y = y0; y <= y1; y++)
      for (let x = x0; x <= x1; x++) {
        const px = x + 0.5 - ax, py = y + 0.5 - ay;
        const t = Math.max(0, Math.min(1, (px * dx + py * dy) / L2));
        const d = Math.hypot(px - t * dx, py - t * dy);
        const v = Math.max(0, Math.min(1, half + 0.5 - d)) * opacity;
        const i = y * w + x;
        if (v > cov[i]) cov[i] = v;
      }
  }
}

/** Coverage of a disc (pixels). */
export function fillDisc(cx: number, cy: number, r: number, w: number, h: number, cov: Float32Array, opacity = 1): void {
  const x0 = Math.max(0, Math.floor(cx - r - 1)), x1 = Math.min(w - 1, Math.ceil(cx + r + 1));
  const y0 = Math.max(0, Math.floor(cy - r - 1)), y1 = Math.min(h - 1, Math.ceil(cy + r + 1));
  for (let y = y0; y <= y1; y++)
    for (let x = x0; x <= x1; x++) {
      const v = Math.max(0, Math.min(1, r + 0.5 - Math.hypot(x + 0.5 - cx, y + 0.5 - cy))) * opacity;
      const i = y * w + x;
      if (v > cov[i]) cov[i] = v;
    }
}

/**
 * Move every edge of a closed polygon outward by d (marching-squares orientation: the inside is on
 * the left of each edge, y down). Mitre joins, limited so sharp corners do not spike.
 */
export function offsetPolygon(p: ArrayLike<number>, d: number): number[] {
  const n = p.length / 2;
  const out: number[] = [];
  for (let i = 0; i < n; i++) {
    const a = (i + n - 1) % n, b = (i + 1) % n;
    let e1x = p[2 * i] - p[2 * a], e1y = p[2 * i + 1] - p[2 * a + 1];
    let e2x = p[2 * b] - p[2 * i], e2y = p[2 * b + 1] - p[2 * i + 1];
    const l1 = Math.hypot(e1x, e1y) || 1, l2 = Math.hypot(e2x, e2y) || 1;
    e1x /= l1; e1y /= l1; e2x /= l2; e2y /= l2;
    // Outward normals: the right of each edge.
    const n1x = -e1y, n1y = e1x, n2x = -e2y, n2y = e2x;
    let mx = n1x + n2x, my = n1y + n2y;
    const ml = Math.hypot(mx, my);
    if (ml < 1e-6) { mx = n1x; my = n1y; } else { mx /= ml; my /= ml; }
    const k = d / Math.max(0.5, mx * n1x + my * n1y);
    out.push(p[2 * i] + mx * k, p[2 * i + 1] + my * k);
  }
  return out;
}
