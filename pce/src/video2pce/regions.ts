// Flat regions: the structure level of a layer. Areas of an image with no strong edge inside become
// polygons filled with a linear gradient, so the hard edges of graphics, walls, skies and colour
// bars stay sharp (a smooth mesh and Gaussian splats can only blur them). The mesh and the splats
// are then fitted to what the regions leave. Regions are also the most editable part of a plate:
// recolour the sky, and styles such as flat vector draw them alone.
import { fillPolygon, marchingSquares, offsetPolygon, polyArea, simplifyClosed } from './geom.ts';
import { blur, type Img } from './image.ts';
import type { RGB } from './ir.ts';
import type { View } from './splats.ts';

export interface Region {
  /** Colour at o (layer units), and its change per layer unit along x and y. */
  c: RGB; gx: RGB; gy: RGB;
  o: [number, number];
  /** Closed outline in layer units. */
  poly: number[];
}

export interface RegionOptions {
  /** A pixel is on an edge when its colour changes faster than this per pixel. */
  edge: number;
  /** Smallest region (pixels of the fitted image), most regions kept, outline tolerance (pixels). */
  minArea: number;
  max: number;
  eps: number;
  /** Pixels a region grows into the edge band around it, and an outward offset of its outline. */
  grow: number;
  offset: number;
  /** Blur (pixels) standing for what the smooth layers can do; a region must beat it. */
  smooth: number;
  /** How far (RGB distance) a band pixel may be from a region's colour, or from a mix of two. */
  mixTol: number;
}

export const REGION_DEFAULTS: RegionOptions = { edge: 0.035, minArea: 40, max: 400, eps: 0.6, grow: 3, offset: 0.25, smooth: 4, mixTol: 0.09 };

/**
 * Regions of an image whose pixels map to layer units through view, largest first (draw in this
 * order). What no region covers is left to the mesh under them and the splats over them.
 */
export function extractRegions(img: Img, view: View, opts: Partial<RegionOptions> = {}): Region[] {
  const o = { ...REGION_DEFAULTS, ...opts };
  const W = img.w, H = img.h, d = img.data, n = W * H;
  const flat = new Uint8Array(n);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const p = y * W + x;
      const xl = x > 0 ? p - 1 : p, xr = x < W - 1 ? p + 1 : p, yu = y > 0 ? p - W : p, yd = y < H - 1 ? p + W : p;
      let g = 0;
      for (let c = 0; c < 3; c++) {
        const gx = (d[xr * 3 + c] - d[xl * 3 + c]) / (xr - xl || 1), gy = (d[yd * 3 + c] - d[yu * 3 + c]) / ((yd - yu) / W || 1);
        g = Math.max(g, Math.hypot(gx, gy));
      }
      flat[p] = g < o.edge ? 1 : 0;
    }
  // 4-connected components of flat pixels.
  const labels = new Int32Array(n);
  const queue = new Int32Array(n);
  interface Comp { label: number; area: number; x0: number; y0: number; x1: number; y1: number }
  const comps: Comp[] = [];
  let next = 1;
  for (let s = 0; s < n; s++) {
    if (!flat[s] || labels[s]) continue;
    const label = next++;
    let head = 0, tail = 0, x0 = W, y0 = H, x1 = -1, y1 = -1;
    queue[tail++] = s;
    labels[s] = label;
    while (head < tail) {
      const p = queue[head++], x = p % W, y = (p / W) | 0;
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
      if (x > 0 && flat[p - 1] && !labels[p - 1]) { labels[p - 1] = label; queue[tail++] = p - 1; }
      if (x < W - 1 && flat[p + 1] && !labels[p + 1]) { labels[p + 1] = label; queue[tail++] = p + 1; }
      if (y > 0 && flat[p - W] && !labels[p - W]) { labels[p - W] = label; queue[tail++] = p - W; }
      if (y < H - 1 && flat[p + W] && !labels[p + W]) { labels[p + W] = label; queue[tail++] = p + W; }
    }
    if (tail >= o.minArea) comps.push({ label, area: tail, x0, y0, x1, y1 });
  }
  comps.sort((a, b) => b.area - a.area);
  const kept = comps.slice(0, o.max);
  const k = view.k;
  const keep = new Int32Array(next).fill(-1);
  kept.forEach((c, i) => { keep[c.label] = i; });
  const own = new Int32Array(n).fill(-1);
  for (let p = 0; p < n; p++) if (labels[p]) own[p] = keep[labels[p]];

  // Linear colour fit of every region over its own pixels (centred, a little ridge for thin ones).
  interface Fit { c: RGB; gx: RGB; gy: RGB; mx: number; my: number }
  const fits: Fit[] = kept.map((c, ri) => {
    let sx = 0, sy = 0, cnt = 0;
    for (let y = c.y0; y <= c.y1; y++) for (let x = c.x0; x <= c.x1; x++) if (own[y * W + x] === ri) { sx += x + 0.5; sy += y + 0.5; cnt++; }
    const mx = sx / cnt, my = sy / cnt;
    let sxx = 0, sxy = 0, syy = 0;
    const sv = [0, 0, 0], sxv = [0, 0, 0], syv = [0, 0, 0];
    for (let y = c.y0; y <= c.y1; y++)
      for (let x = c.x0; x <= c.x1; x++) {
        const p = y * W + x;
        if (own[p] !== ri) continue;
        const dx = (x + 0.5 - mx) / k, dy = (y + 0.5 - my) / k;
        sxx += dx * dx; sxy += dx * dy; syy += dy * dy;
        for (let ch = 0; ch < 3; ch++) { const v = d[p * 3 + ch]; sv[ch] += v; sxv[ch] += dx * v; syv[ch] += dy * v; }
      }
    const ridge = 1e-4 * cnt;
    const a = sxx + ridge, b = sxy, e = syy + ridge, det = a * e - b * b || 1e-12;
    return {
      c: sv.map((v) => v / cnt) as RGB,
      gx: [0, 1, 2].map((ch) => (e * sxv[ch] - b * syv[ch]) / det) as RGB,
      gy: [0, 1, 2].map((ch) => (a * syv[ch] - b * sxv[ch]) / det) as RGB,
      mx, my,
    };
  });
  const fill = (ri: number, x: number, y: number, out: number[]) => {
    const f = fits[ri], dx = (x + 0.5 - f.mx) / k, dy = (y + 0.5 - f.my) / k;
    for (let ch = 0; ch < 3; ch++) out[ch] = f.c[ch] + f.gx[ch] * dx + f.gy[ch] * dy;
  };

  // Grow the regions into the edge bands between them. A band pixel joins a neighbouring region if
  // it has (nearly) its colour, or is a mix of its colour and that of another region close by: a
  // true edge. Texture next to a region (windows next to the sky) is not a mix and stays out.
  const grown = own.slice();
  // What a grown pixel costs the region: its distance to the fill, or for an edge pixel that mixes
  // two fills, its distance to that mix (anti-aliased polygon edges draw such mixes).
  const cost = new Float32Array(n);
  const fr = [0, 0, 0], fs = [0, 0, 0];
  const tol2 = o.mixTol * o.mixTol;
  for (let pass = 0; pass < o.grow; pass++) {
    const src = grown.slice();
    for (let p = 0; p < n; p++) {
      if (src[p] >= 0) continue;
      const x = p % W, y = (p / W) | 0;
      let bi = -1, bd = Infinity, bc = 0;
      for (const q of [x > 0 ? p - 1 : -1, x < W - 1 ? p + 1 : -1, y > 0 ? p - W : -1, y < H - 1 ? p + W : -1]) {
        if (q < 0 || src[q] < 0) continue;
        const r = src[q];
        fill(r, x, y, fr);
        const dr = (d[p * 3] - fr[0]) ** 2 + (d[p * 3 + 1] - fr[1]) ** 2 + (d[p * 3 + 2] - fr[2]) ** 2;
        if (dr >= bd) continue;
        let ok = dr < tol2, c = dr;
        for (let yy = Math.max(0, y - 3); !ok && yy <= Math.min(H - 1, y + 3); yy++)
          for (let xx = Math.max(0, x - 3); !ok && xx <= Math.min(W - 1, x + 3); xx++) {
            const sr = own[yy * W + xx];
            if (sr < 0 || sr === r) continue;
            fill(sr, x, y, fs);
            // Distance of the pixel to the segment between the two fills, and nearer to r.
            let ab = 0, ap = 0;
            for (let ch = 0; ch < 3; ch++) { ab += (fs[ch] - fr[ch]) ** 2; ap += (d[p * 3 + ch] - fr[ch]) * (fs[ch] - fr[ch]); }
            const t = ab > 1e-9 ? Math.max(0, Math.min(1, ap / ab)) : 0;
            let ds = 0;
            for (let ch = 0; ch < 3; ch++) ds += (d[p * 3 + ch] - (fr[ch] + t * (fs[ch] - fr[ch]))) ** 2;
            if (ds < tol2 && t <= 0.5) { ok = true; c = ds; }
          }
        if (ok) { bd = dr; bi = r; bc = c; }
      }
      if (bi >= 0) {
        grown[p] = bi;
        cost[p] = bc;
        const c = kept[bi];
        if (x < c.x0) c.x0 = x; if (x > c.x1) c.x1 = x; if (y < c.y0) c.y0 = y; if (y > c.y1) c.y1 = y;
      }
    }
  }

  // A region must beat a smooth approximation (a blur, about what the mesh can do) on the band it
  // grew into: on a true edge the fill's sharp step wins over the blur's ramp.
  const smooth = blur(img, o.smooth);
  const regions: Region[] = [];
  for (let ri = 0; ri < kept.length; ri++) {
    const c = kept[ri], f = fits[ri];
    let eFill = 0, eSmooth = 0, band = 0;
    for (let y = c.y0; y <= c.y1; y++)
      for (let x = c.x0; x <= c.x1; x++) {
        const p = y * W + x;
        if (grown[p] !== ri || own[p] === ri) continue;
        band++;
        eFill += cost[p];
        for (let ch = 0; ch < 3; ch++) eSmooth += (d[p * 3 + ch] - smooth.data[p * 3 + ch]) ** 2;
      }
    if (band && eFill > eSmooth + 3e-3 * band) continue;
    // Outline of the grown region (its contour runs on the pixel boundaries it shares with neighbours).
    const bw = c.x1 - c.x0 + 1, bh = c.y1 - c.y0 + 1;
    const sub = new Uint8Array(bw * bh);
    for (let y = 0; y < bh; y++) for (let x = 0; x < bw; x++) sub[y * bw + x] = grown[(c.y0 + y) * W + c.x0 + x] === ri ? 1 : 0;
    const loops = marchingSquares(sub, bw, bh);
    if (!loops.length) continue;
    let poly = simplifyClosed(o.offset ? offsetPolygon(loops[0], o.offset) : loops[0], o.eps);
    if (poly.length < 6 || Math.abs(polyArea(poly)) < 2) continue;
    poly = poly.map((v, i) => (i % 2 ? view.oy + (v + c.y0) / k : view.ox + (v + c.x0) / k));
    regions.push({ c: f.c, gx: f.gx, gy: f.gy, o: [view.ox + f.mx / k, view.oy + f.my / k], poly });
  }
  return regions;
}

/** Draw regions (in order: later on top) into a 3-channel image through view. */
export function renderRegions(regions: Region[], out: Img, view: View): void {
  const W = out.w, H = out.h, k = view.k, d = out.data;
  for (const r of regions) {
    const m = r.poly.length / 2;
    let bx0 = Infinity, by0 = Infinity, bx1 = -Infinity, by1 = -Infinity;
    const px: number[] = new Array(r.poly.length);
    for (let i = 0; i < m; i++) {
      const X = (r.poly[2 * i] - view.ox) * k, Y = (r.poly[2 * i + 1] - view.oy) * k;
      px[2 * i] = X; px[2 * i + 1] = Y;
      bx0 = Math.min(bx0, X); by0 = Math.min(by0, Y); bx1 = Math.max(bx1, X); by1 = Math.max(by1, Y);
    }
    const x0 = Math.max(0, Math.floor(bx0)), y0 = Math.max(0, Math.floor(by0));
    const x1 = Math.min(W - 1, Math.ceil(bx1)), y1 = Math.min(H - 1, Math.ceil(by1));
    if (x0 > x1 || y0 > y1) continue;
    const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
    const cov = new Float32Array(bw * bh);
    for (let i = 0; i < m; i++) { px[2 * i] -= x0; px[2 * i + 1] -= y0; }
    fillPolygon(px, bw, bh, cov);
    for (let y = 0; y < bh; y++) {
      const ly = view.oy + (y0 + y + 0.5) / k - r.o[1];
      for (let x = 0; x < bw; x++) {
        const a = cov[y * bw + x];
        if (a <= 0) continue;
        const lx = view.ox + (x0 + x + 0.5) / k - r.o[0];
        const o3 = ((y0 + y) * W + x0 + x) * 3;
        for (let ch = 0; ch < 3; ch++) {
          const v = r.c[ch] + r.gx[ch] * lx + r.gy[ch] * ly;
          d[o3 + ch] += (v - d[o3 + ch]) * a;
        }
      }
    }
  }
}

/** Union coverage (0..1) of regions over a w×h image through view. */
export function regionCoverage(regions: Region[], w: number, h: number, view: View): Float32Array {
  const cov = new Float32Array(w * h);
  for (const r of regions) fillPolygon(r.poly.map((v, i) => (i % 2 ? (v - view.oy) * view.k : (v - view.ox) * view.k)), w, h, cov);
  return cov;
}
