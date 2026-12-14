// A small float image toolkit for Video2PCE. Pure TypeScript: the same code runs in the
// browser, in a worker and in Node tests, so analysis and rendering are testable without a GPU.
//
// Conventions: channels are interleaved floats in 0..1 (sRGB values, not linearised).
// Pixel (i, j) covers [i, i+1) × [j, j+1); its centre is (i + 0.5, j + 0.5).

export interface Img { w: number; h: number; c: number; data: Float32Array }

export function makeImg(w: number, h: number, c = 3, fill = 0): Img {
  const data = new Float32Array(w * h * c);
  if (fill) data.fill(fill);
  return { w, h, c, data };
}

export const cloneImg = (im: Img): Img => ({ w: im.w, h: im.h, c: im.c, data: im.data.slice() });

/** RGBA bytes → 3-channel float image. */
export function fromRGBA(rgba: ArrayLike<number>, w: number, h: number): Img {
  const out = makeImg(w, h, 3);
  const d = out.data;
  for (let i = 0, n = w * h; i < n; i++) {
    d[i * 3] = rgba[i * 4] / 255;
    d[i * 3 + 1] = rgba[i * 4 + 1] / 255;
    d[i * 3 + 2] = rgba[i * 4 + 2] / 255;
  }
  return out;
}

/** 3-channel (or 1-channel) float image → RGBA bytes. */
export function toRGBA(im: Img, out: Uint8ClampedArray<ArrayBuffer> = new Uint8ClampedArray(im.w * im.h * 4)): Uint8ClampedArray<ArrayBuffer> {
  const d = im.data;
  for (let i = 0, n = im.w * im.h; i < n; i++) {
    if (im.c === 1) {
      const v = d[i] * 255;
      out[i * 4] = out[i * 4 + 1] = out[i * 4 + 2] = v;
    } else {
      out[i * 4] = d[i * im.c] * 255;
      out[i * 4 + 1] = d[i * im.c + 1] * 255;
      out[i * 4 + 2] = d[i * im.c + 2] * 255;
    }
    out[i * 4 + 3] = 255;
  }
  return out;
}

/** Area-average when shrinking, bilinear when enlarging (per axis). */
export function resize(src: Img, w: number, h: number): Img {
  if (w === src.w && h === src.h) return cloneImg(src);
  const tmp = resizeAxis(src, w, src.h, true);
  return resizeAxis(tmp, w, h, false);
}

function resizeAxis(src: Img, w: number, h: number, horizontal: boolean): Img {
  const out = makeImg(w, h, src.c);
  const n = horizontal ? src.w : src.h, m = horizontal ? w : h;
  const c = src.c, s = src.data, d = out.data;
  const lines = horizontal ? src.h : src.w;
  const step = (horizontal ? 1 : src.w) * c, lineStep = (horizontal ? src.w : 1) * c;
  const outStep = (horizontal ? 1 : w) * c, outLine = (horizontal ? w : 1) * c;
  if (m === n) { d.set(s); return out; }
  const scale = n / m;
  for (let j = 0; j < m; j++) {
    // Source interval covered by output sample j: [a, b).
    let a: number, b: number;
    if (scale >= 1) { a = j * scale; b = a + scale; } else { const x = (j + 0.5) * scale - 0.5; a = x; b = x; }
    for (let l = 0; l < lines; l++) {
      const base = l * lineStep, ob = l * outLine + j * outStep;
      for (let ch = 0; ch < c; ch++) {
        let v = 0;
        if (scale >= 1) {
          let wsum = 0;
          for (let i = Math.floor(a); i < Math.ceil(b); i++) {
            const wgt = Math.min(b, i + 1) - Math.max(a, i);
            if (wgt <= 0) continue;
            v += s[base + Math.min(n - 1, i) * step + ch] * wgt;
            wsum += wgt;
          }
          v /= wsum || 1;
        } else {
          const i0 = Math.floor(a), f = a - i0;
          const p0 = Math.max(0, Math.min(n - 1, i0)), p1 = Math.max(0, Math.min(n - 1, i0 + 1));
          v = s[base + p0 * step + ch] * (1 - f) + s[base + p1 * step + ch] * f;
        }
        d[ob + ch] = v;
      }
    }
  }
  return out;
}

/** Rec. 601 luma as a 1-channel image. */
export function lumaOf(src: Img): Img {
  const out = makeImg(src.w, src.h, 1);
  const s = src.data, d = out.data;
  for (let i = 0, n = src.w * src.h; i < n; i++) d[i] = 0.299 * s[i * 3] + 0.587 * s[i * 3 + 1] + 0.114 * s[i * 3 + 2];
  return out;
}

/** Separable Gaussian blur with clamped edges. */
export function blur(src: Img, sigma: number): Img {
  if (sigma <= 0.01) return cloneImg(src);
  const r = Math.max(1, Math.ceil(sigma * 3));
  const k = new Float32Array(2 * r + 1);
  let ks = 0;
  for (let i = -r; i <= r; i++) { k[i + r] = Math.exp(-(i * i) / (2 * sigma * sigma)); ks += k[i + r]; }
  for (let i = 0; i < k.length; i++) k[i] /= ks;
  const { w, h, c } = src;
  const tmp = makeImg(w, h, c), out = makeImg(w, h, c);
  const s = src.data, t = tmp.data, d = out.data;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      for (let ch = 0; ch < c; ch++) {
        let v = 0;
        for (let i = -r; i <= r; i++) v += s[(y * w + Math.max(0, Math.min(w - 1, x + i))) * c + ch] * k[i + r];
        t[(y * w + x) * c + ch] = v;
      }
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      for (let ch = 0; ch < c; ch++) {
        let v = 0;
        for (let i = -r; i <= r; i++) v += t[(Math.max(0, Math.min(h - 1, y + i)) * w + x) * c + ch] * k[i + r];
        d[(y * w + x) * c + ch] = v;
      }
  return out;
}

/**
 * Bilinear sample at continuous pixel coordinates (pixel centres at +0.5), clamped to the edge.
 * Writes c channels into out[o..].
 */
export function sampleBilinear(src: Img, X: number, Y: number, out: Float32Array | number[], o = 0): void {
  const x = X - 0.5, y = Y - 0.5;
  let x0 = Math.floor(x), y0 = Math.floor(y);
  const fx = x - x0, fy = y - y0;
  let x1 = x0 + 1, y1 = y0 + 1;
  const w = src.w, h = src.h, c = src.c, d = src.data;
  x0 = x0 < 0 ? 0 : x0 >= w ? w - 1 : x0; x1 = x1 < 0 ? 0 : x1 >= w ? w - 1 : x1;
  y0 = y0 < 0 ? 0 : y0 >= h ? h - 1 : y0; y1 = y1 < 0 ? 0 : y1 >= h ? h - 1 : y1;
  const a = (y0 * w + x0) * c, b = (y0 * w + x1) * c, e = (y1 * w + x0) * c, f = (y1 * w + x1) * c;
  for (let ch = 0; ch < c; ch++) {
    const top = d[a + ch] + (d[b + ch] - d[a + ch]) * fx;
    const bot = d[e + ch] + (d[f + ch] - d[e + ch]) * fx;
    out[o + ch] = top + (bot - top) * fy;
  }
}

/** Otsu's threshold of values in [lo, hi]. */
export function otsu(values: ArrayLike<number>, lo = 0, hi = 1, bins = 64): number {
  const hist = new Float64Array(bins);
  let n = 0;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    const b = Math.max(0, Math.min(bins - 1, Math.floor(((v - lo) / (hi - lo)) * bins)));
    hist[b]++;
    n++;
  }
  if (!n) return (lo + hi) / 2;
  let sumAll = 0;
  for (let b = 0; b < bins; b++) sumAll += b * hist[b];
  let wB = 0, sumB = 0, best = 0, bestB = bins / 2;
  for (let b = 0; b < bins; b++) {
    wB += hist[b];
    if (!wB) continue;
    const wF = n - wB;
    if (!wF) break;
    sumB += b * hist[b];
    const mB = sumB / wB, mF = (sumAll - sumB) / wF;
    const between = wB * wF * (mB - mF) * (mB - mF);
    if (between > best) { best = between; bestB = b; }
  }
  return lo + ((bestB + 1) / bins) * (hi - lo);
}

/** Binary 3×3 dilation (8-neighbourhood). */
export function dilate(mask: Uint8Array, w: number, h: number): Uint8Array {
  const out = new Uint8Array(mask.length);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let v = 0;
      for (let dy = -1; dy <= 1 && !v; dy++) {
        const yy = y + dy;
        if (yy < 0 || yy >= h) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx;
          if (xx >= 0 && xx < w && mask[yy * w + xx]) { v = 1; break; }
        }
      }
      out[y * w + x] = v;
    }
  return out;
}

/** Binary 3×3 erosion (8-neighbourhood); outside the image counts as set. */
export function erode(mask: Uint8Array, w: number, h: number): Uint8Array {
  const out = new Uint8Array(mask.length);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let v = 1;
      for (let dy = -1; dy <= 1 && v; dy++) {
        const yy = y + dy;
        if (yy < 0 || yy >= h) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx;
          if (xx >= 0 && xx < w && !mask[yy * w + xx]) { v = 0; break; }
        }
      }
      out[y * w + x] = v;
    }
  return out;
}

export interface Component {
  label: number;
  area: number;
  x0: number; y0: number; x1: number; y1: number; // inclusive pixel bounds
  cx: number; cy: number; // centroid in pixel coordinates (centres at +0.5)
}

/** 8-connected components of a mask; components smaller than minArea are dropped (label 0). */
export function components(mask: Uint8Array, w: number, h: number, minArea = 1): { labels: Int32Array; comps: Component[] } {
  const labels = new Int32Array(w * h);
  const comps: Component[] = [];
  const queue = new Int32Array(w * h);
  let next = 1;
  for (let start = 0; start < w * h; start++) {
    if (!mask[start] || labels[start]) continue;
    const label = next++;
    let head = 0, tail = 0;
    queue[tail++] = start;
    labels[start] = label;
    let area = 0, sx = 0, sy = 0, x0 = w, y0 = h, x1 = -1, y1 = -1;
    while (head < tail) {
      const p = queue[head++];
      const x = p % w, y = (p / w) | 0;
      area++; sx += x + 0.5; sy += y + 0.5;
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
      for (let dy = -1; dy <= 1; dy++) {
        const yy = y + dy;
        if (yy < 0 || yy >= h) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx;
          if (xx < 0 || xx >= w) continue;
          const q = yy * w + xx;
          if (mask[q] && !labels[q]) { labels[q] = label; queue[tail++] = q; }
        }
      }
    }
    comps.push({ label, area, x0, y0, x1, y1, cx: sx / area, cy: sy / area });
  }
  const kept = comps.filter((c) => c.area >= minArea);
  if (kept.length !== comps.length) {
    const keep = new Uint8Array(next);
    for (const c of kept) keep[c.label] = 1;
    for (let i = 0; i < labels.length; i++) if (!keep[labels[i]]) labels[i] = 0;
  }
  return { labels, comps: kept };
}

/** Normalised RGB histogram with b³ bins (b per channel). */
export function colorHistogram(im: Img, b = 4): Float32Array {
  const hist = new Float32Array(b * b * b);
  const d = im.data, n = im.w * im.h;
  for (let i = 0; i < n; i++) {
    const r = Math.min(b - 1, (d[i * 3] * b) | 0), g = Math.min(b - 1, (d[i * 3 + 1] * b) | 0), bl = Math.min(b - 1, (d[i * 3 + 2] * b) | 0);
    hist[(r * b + g) * b + bl]++;
  }
  for (let i = 0; i < hist.length; i++) hist[i] /= n;
  return hist;
}

/** Half the L1 distance between two normalised histograms: 0 identical, 1 disjoint. */
export function histDistance(a: Float32Array, b: Float32Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]);
  return s / 2;
}

/** Mean of each channel, optionally weighted. */
export function meanColor(im: Img, weight?: ArrayLike<number>): [number, number, number] {
  let r = 0, g = 0, b = 0, ws = 0;
  const d = im.data;
  for (let i = 0, n = im.w * im.h; i < n; i++) {
    const wt = weight ? weight[i] : 1;
    if (!wt) continue;
    r += d[i * 3] * wt; g += d[i * 3 + 1] * wt; b += d[i * 3 + 2] * wt; ws += wt;
  }
  ws ||= 1;
  return [r / ws, g / ws, b / ws];
}

export const hex = (c: ArrayLike<number>): string =>
  '#' + [0, 1, 2].map((i) => Math.max(0, Math.min(255, Math.round(c[i] * 255))).toString(16).padStart(2, '0')).join('');

export function parseHex(s: string): [number, number, number] | null {
  const m = /^#?([0-9a-f]{6})$/i.exec(s.trim());
  if (!m) return null;
  const n = parseInt(m[1], 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}
