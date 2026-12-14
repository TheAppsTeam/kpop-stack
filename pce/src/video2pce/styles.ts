// The 33 styles of the PCE catalogue, split honestly in two:
//
//   restyle    a kernel over the decomposed video: it redraws the frame the program renders, and
//              several read the program itself (regions, splats, object contours, the soundtrack)
//   generator  a Brief2PCE content generator (isometric plinths, Lorenz attractors, …): it makes
//              new pictures from a brief and has nothing to reverse-engineer from a video, so it is
//              listed with its palette and not offered as a look for a clip
//
// Kernels are deterministic functions of (picture, program, time): the same frame in preview,
// export and tests. Styles drawn "on twos" (stop motion, 12 fps animation) hold their pictures.
import { applySim, fillPolygon, invertSim, strokePolyline } from './geom.ts';
import { type Img, makeImg, sampleBilinear } from './image.ts';
import { type Clip, type Program, type RGB, type Shot } from './ir.ts';
import { affApply, cameraAt, type FrameInfo, renderProgram, trackAt } from './render.ts';
import { STRIDE } from './splats.ts';
import { clipStart, locate } from './timeline.ts';

export interface StyleContext {
  program: Program;
  shot: Shot;
  clip: Clip;
  info: FrameInfo;
  /** Program time, time inside the clip, output size. */
  t: number; local: number; w: number; h: number;
}

export type StyleGroup = 'base' | 'illustration' | 'tech';
export interface StyleDef {
  id: string;
  name: string;
  group: StyleGroup;
  kind: 'base' | 'restyle' | 'generator';
  /** Hex colours, the first is the ground. */
  palette: string[];
  /** Pictures per second the style holds (0 = every frame). */
  fps: number;
  summary: string;
  kernel?: (img: Img, ctx: StyleContext) => Img;
}

// ------------------------------------------------------------------------------- helpers

const rgb = (hex: string): RGB => [parseInt(hex.slice(1, 3), 16) / 255, parseInt(hex.slice(3, 5), 16) / 255, parseInt(hex.slice(5, 7), 16) / 255];
const lum = (r: number, g: number, b: number) => 0.299 * r + 0.587 * g + 0.114 * b;
const clamp01 = (v: number) => (v < 0 ? 0 : v > 1 ? 1 : v);
const smooth = (a: number, b: number, x: number) => { const t = clamp01((x - a) / (b - a)); return t * t * (3 - 2 * t); };

/** Integer hash noise in [0, 1). */
function hash3(x: number, y: number, z: number): number {
  let h = Math.imul(x | 0, 0x27d4eb2d) ^ Math.imul(y | 0, 0x165667b1) ^ Math.imul(z | 0, 0x9e3779b9);
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

function fill(w: number, h: number, c: RGB): Img {
  const im = makeImg(w, h, 3);
  for (let i = 0; i < w * h; i++) { im.data[i * 3] = c[0]; im.data[i * 3 + 1] = c[1]; im.data[i * 3 + 2] = c[2]; }
  return im;
}

/** Luma of an image and its Sobel gradient magnitude. */
function edges(img: Img): { L: Float32Array; G: Float32Array } {
  const { w, h, data } = img;
  const L = new Float32Array(w * h), G = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) L[i] = lum(data[i * 3], data[i * 3 + 1], data[i * 3 + 2]);
  for (let y = 1; y < h - 1; y++)
    for (let x = 1; x < w - 1; x++) {
      const p = y * w + x;
      const gx = L[p - w + 1] + 2 * L[p + 1] + L[p + w + 1] - L[p - w - 1] - 2 * L[p - 1] - L[p + w - 1];
      const gy = L[p + w - 1] + 2 * L[p + w] + L[p + w + 1] - L[p - w - 1] - 2 * L[p - w] - L[p - w + 1];
      G[p] = Math.hypot(gx, gy) / 4;
    }
  return { L, G };
}

/** Paint colour c over img with per-pixel coverage cov (0..1), times opacity. */
function paint(img: Img, cov: Float32Array, c: RGB, opacity = 1, mode: 'over' | 'add' | 'multiply' = 'over'): void {
  const d = img.data;
  for (let i = 0; i < cov.length; i++) {
    const a = cov[i] * opacity;
    if (a <= 0) continue;
    for (let ch = 0; ch < 3; ch++) {
      const v = d[i * 3 + ch];
      d[i * 3 + ch] = mode === 'add' ? v + c[ch] * a : mode === 'multiply' ? v * (1 - a + a * c[ch]) : v + (c[ch] - v) * a;
    }
  }
}

function strokePoly(img: Img, poly: number[], closed: boolean, width: number, c: RGB, opacity = 1): void {
  const cov = new Float32Array(img.w * img.h);
  strokePolyline(poly, closed, width, img.w, img.h, cov);
  paint(img, cov, c, opacity);
}

function nearest(pal: RGB[], r: number, g: number, b: number): RGB {
  let best = pal[0], bd = Infinity;
  for (const p of pal) { const d = (p[0] - r) ** 2 + (p[1] - g) ** 2 + (p[2] - b) ** 2; if (d < bd) { bd = d; best = p; } }
  return best;
}

/** The picture's own colours (the shot palette) blended with the style's inks. */
const mixedPalette = (ctx: StyleContext, inks: string[], own = 4): RGB[] => [...inks.map(rgb), ...ctx.shot.palette.slice(0, own).map((e) => e.color)];

/** A frame index at the style's picture rate (for boil and grain that change on that clock). */
const tick = (ctx: StyleContext, fps: number) => Math.floor(ctx.local * fps + 1e-6);

function objectBox(poly: number[]): [number, number, number, number] {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < poly.length; i += 2) { x0 = Math.min(x0, poly[i]); y0 = Math.min(y0, poly[i + 1]); x1 = Math.max(x1, poly[i]); y1 = Math.max(y1, poly[i + 1]); }
  return [x0, y0, x1, y1];
}

// ------------------------------------------------------------------------------- kernels

const K: Record<string, (img: Img, ctx: StyleContext) => Img> = {
  // Flat vector: the program's own structure, flat. Regions keep their fill colour without the
  // gradient, the splats and mesh detail are dropped, objects become solid shapes with an offset shadow.
  flat_vector(img, ctx) {
    const { w, h, shot, info } = ctx;
    const pal = mixedPalette(ctx, ['#F4F6FC', '#4F46E5', '#EC4899', '#1E1B4B'], 5);
    const out = makeImg(w, h, 3);
    for (let i = 0; i < w * h; i++) { const c = nearest(pal, img.data[i * 3], img.data[i * 3 + 1], img.data[i * 3 + 2]); out.data.set(c, i * 3); }
    if (info.plateToOut && shot.plate.regions)
      for (const r of shot.plate.regions) {
        const poly: number[] = [];
        for (let i = 0; i < r.poly.length; i += 2) poly.push(...affApply(info.plateToOut, r.poly[i], r.poly[i + 1]));
        const cov = new Float32Array(w * h);
        fillPolygon(poly, w, h, cov);
        paint(out, cov, nearest(pal, ...r.c));
      }
    const ink = rgb('#1E1B4B'), off = Math.max(2, Math.round(h * 0.012));
    for (const o of info.objects) {
      const sh = new Float32Array(w * h), cov = new Float32Array(w * h);
      fillPolygon(o.poly.map((v, i) => v + off), w, h, sh);
      fillPolygon(o.poly, w, h, cov);
      paint(out, sh, ink, 0.85);
      paint(out, cov, nearest(pal, ...o.color));
    }
    return out;
  },

  // Particle animation: the plate's splats, as glowing particles in the colour the picture has there.
  particle_anim(img, ctx) {
    const { w, h, shot, info } = ctx;
    const out = fill(w, h, rgb('#050811'));
    const px = [0, 0, 0];
    if (info.plateToOut) {
      const A = info.plateToOut, sc = Math.sqrt(Math.abs(A.a * A.d - A.b * A.c));
      const d = shot.plate.splats.data, frame = tick(ctx, 12);
      for (let i = 0; i < shot.plate.splats.n; i++) {
        const [X, Y] = affApply(A, d[i * STRIDE], d[i * STRIDE + 1]);
        if (X < -4 || Y < -4 || X > w + 4 || Y > h + 4) continue;
        sampleBilinear(img, Math.max(0.5, Math.min(w - 0.5, X)), Math.max(0.5, Math.min(h - 0.5, Y)), px);
        const r = Math.max(0.7, Math.min(6, Math.sqrt(d[i * STRIDE + 2] * d[i * STRIDE + 3]) * sc * 0.6));
        const tw = 0.65 + 0.35 * hash3(i, frame, 7);
        glow(out, X, Y, r, [px[0] * tw, px[1] * tw, px[2] * tw]);
      }
    }
    for (const o of info.objects)
      for (let i = 0; i < o.poly.length; i += 4) glow(out, o.poly[i], o.poly[i + 1], 1.6, [o.color[0] * 1.2, o.color[1] * 1.2, o.color[2] * 1.2]);
    return out;
  },

  pixel_art(img, ctx) {
    const { w, h } = ctx;
    const pal = mixedPalette(ctx, ['#1A1C2C', '#38B764', '#EF7D57', '#FFCD75', '#73EFF7', '#F4F4F4'], 6);
    const cell = Math.max(2, Math.round(h / 72));
    const bayer = [0, 2, 3, 1];
    const out = makeImg(w, h, 3);
    for (let cy = 0; cy < h; cy += cell)
      for (let cx = 0; cx < w; cx += cell) {
        let r = 0, g = 0, b = 0, n = 0;
        for (let y = cy; y < Math.min(h, cy + cell); y++) for (let x = cx; x < Math.min(w, cx + cell); x++) { const p = (y * w + x) * 3; r += img.data[p]; g += img.data[p + 1]; b += img.data[p + 2]; n++; }
        const dth = (bayer[((cy / cell) & 1) * 2 + ((cx / cell) & 1)] / 4 - 0.375) * 0.12;
        const c = nearest(pal, r / n + dth, g / n + dth, b / n + dth);
        for (let y = cy; y < Math.min(h, cy + cell); y++) for (let x = cx; x < Math.min(w, cx + cell); x++) out.data.set(c, (y * w + x) * 3);
      }
    return out;
  },

  // Risograph: three spot inks from the picture's colour, halftone screens at their own angles,
  // printed with a small drum misregistration, multiplied onto uncoated paper.
  risograph(img, ctx) {
    const { w, h } = ctx;
    const out = fill(w, h, rgb('#F4EFE4'));
    const inks: { c: RGB; ang: number; dx: number; dy: number; amount: (r: number, g: number, b: number) => number }[] = [
      { c: rgb('#0078BF'), ang: 0.26, dx: -1, dy: 0, amount: (r, g, b) => clamp01(1 - r * 1.05 - 0.15 * g) },
      { c: rgb('#FF48B0'), ang: 1.31, dx: 1, dy: 1, amount: (r, g, b) => clamp01(1 - g * 1.1 + 0.1 * b - 0.05) },
      { c: rgb('#FFB511'), ang: 0.79, dx: 0, dy: -1, amount: (r, g, b) => clamp01(1 - b * 1.1 + 0.2 * r - 0.25) },
    ];
    const cell = Math.max(3, h / 90);
    for (const ink of inks) {
      const ca = Math.cos(ink.ang), sa = Math.sin(ink.ang);
      for (let y = 0; y < h; y++)
        for (let x = 0; x < w; x++) {
          const sx = Math.min(w - 1, Math.max(0, x - ink.dx * Math.round(h / 180) * 2)), sy = Math.min(h - 1, Math.max(0, y - ink.dy * Math.round(h / 180) * 2));
          const p = (sy * w + sx) * 3;
          const a = ink.amount(img.data[p], img.data[p + 1], img.data[p + 2]);
          const u = (x * ca + y * sa) / cell, v = (-x * sa + y * ca) / cell;
          const fu = u - Math.floor(u) - 0.5, fv = v - Math.floor(v) - 0.5;
          const dot = smooth(Math.sqrt(a) * 0.62 + 0.04, Math.sqrt(a) * 0.62 - 0.04, Math.hypot(fu, fv));
          if (dot <= 0) continue;
          const o = (y * w + x) * 3;
          for (let ch = 0; ch < 3; ch++) out.data[o + ch] *= 1 - dot * 0.88 + dot * 0.88 * ink.c[ch];
        }
    }
    grain(out, ctx, 0.04, 1);
    return out;
  },

  // Blueprint: Prussian ground, a millimetre grid, white linework from the picture's edges, the
  // program's regions and the object contours.
  blueprint(img, ctx) {
    const { w, h, shot, info } = ctx;
    const out = fill(w, h, rgb('#0A2558'));
    const grid = rgb('#93C5FD');
    const minor = h / 30, major = minor * 4;
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const fm = Math.min(x % minor, minor - (x % minor), y % minor, minor - (y % minor));
        const fM = Math.min(x % major, major - (x % major), y % major, major - (y % major));
        const a = Math.max(0.18 * clamp01(1 - fm), 0.4 * clamp01(1.2 - fM));
        const o = (y * w + x) * 3;
        for (let ch = 0; ch < 3; ch++) out.data[o + ch] += (grid[ch] - out.data[o + ch]) * a;
      }
    const { G } = edges(img);
    const white: RGB = [1, 1, 1];
    const cov = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++) cov[i] = smooth(0.06, 0.16, G[i]) * 0.9;
    paint(out, cov, white);
    if (info.plateToOut && shot.plate.regions)
      for (const r of shot.plate.regions.slice(0, 60)) {
        const poly: number[] = [];
        for (let i = 0; i < r.poly.length; i += 2) poly.push(...affApply(info.plateToOut, r.poly[i], r.poly[i + 1]));
        strokePoly(out, poly, true, 1, white, 0.5);
      }
    for (const o of info.objects) strokePoly(out, o.poly, true, Math.max(1.5, h / 240), white);
    return out;
  },

  line_art(img, ctx) {
    const { w, h, info } = ctx;
    const out = fill(w, h, rgb('#FAF7F2'));
    const { G } = edges(img);
    const ink = rgb('#18181B');
    const cov = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++) cov[i] = smooth(0.05, 0.14, G[i]);
    paint(out, cov, ink);
    for (const o of info.objects) strokePoly(out, o.poly, true, Math.max(1.5, h / 200), rgb('#E11D48'));
    return out;
  },

  whiteboard(img, ctx) {
    const { w, h, info } = ctx;
    const out = fill(w, h, [1, 1, 1]);
    const { L, G } = edges(img);
    const blue = rgb('#0284C7'), black = rgb('#111827');
    const cb = new Float32Array(w * h), ck = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++) {
      const e = smooth(0.05, 0.13, G[i]);
      if (L[i] < 0.35) ck[i] = e; else cb[i] = e;
    }
    paint(out, cb, blue);
    paint(out, ck, black);
    for (const o of info.objects) strokePoly(out, o.poly, true, Math.max(2, h / 150), rgb('#E11D48'));
    return out;
  },

  // Hand-drawn: jittered ink that "boils" at 10 fps, diagonal hatching in the shadows, a marker on objects.
  hand_drawn(img, ctx) {
    const { w, h, info } = ctx;
    const out = fill(w, h, rgb('#FFFDF5'));
    const rule = h / 18;
    for (let y = 0; y < h; y++) if (y % rule < 1) for (let x = 0; x < w; x++) { const o = (y * w + x) * 3; out.data[o] = 0.82; out.data[o + 1] = 0.88; out.data[o + 2] = 0.95; }
    const f = tick(ctx, 10);
    const { L, G } = edges(img);
    const ink = rgb('#1E293B');
    const cov = new Float32Array(w * h);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const jx = Math.min(w - 1, Math.max(0, x + Math.round((hash3(x >> 3, y >> 3, f) - 0.5) * 2))), jy = Math.min(h - 1, Math.max(0, y + Math.round((hash3(y >> 3, x >> 3, f + 99) - 0.5) * 2)));
        const p = jy * w + jx;
        const line = smooth(0.06, 0.15, G[p]);
        const hatch = L[p] < 0.42 && ((x + y) % Math.max(4, Math.round(h / 60))) < 1 ? 0.55 : 0;
        const hatch2 = L[p] < 0.22 && ((x - y + 4096) % Math.max(4, Math.round(h / 60))) < 1 ? 0.55 : 0;
        cov[y * w + x] = Math.max(line, hatch, hatch2);
      }
    paint(out, cov, ink);
    for (const o of info.objects) {
      const c = new Float32Array(w * h);
      fillPolygon(o.poly, w, h, c);
      paint(out, c, rgb('#EA580C'), 0.35, 'multiply');
      strokePoly(out, o.poly, true, Math.max(1.5, h / 220), rgb('#EA580C'));
    }
    return out;
  },

  // Collage: posterised paper, objects cut out with a torn white halo and an offset shadow, 8 fps.
  collage_cutout(img, ctx) {
    const { w, h, info } = ctx;
    const pal = mixedPalette(ctx, ['#EBE5D8', '#D9483B', '#2A6F97', '#1F2937'], 3);
    const out = makeImg(w, h, 3);
    for (let i = 0; i < w * h; i++) out.data.set(nearest(pal, img.data[i * 3], img.data[i * 3 + 1], img.data[i * 3 + 2]), i * 3);
    grain(out, ctx, 0.05, 8);
    const f = tick(ctx, 8), pad = Math.max(3, h / 70);
    for (const o of info.objects) {
      const n = o.poly.length / 2;
      const halo: number[] = [], shadow: number[] = [];
      for (let i = 0; i < n; i++) {
        const dx = o.poly[2 * i] - o.cx, dy = o.poly[2 * i + 1] - o.cy, l = Math.hypot(dx, dy) || 1;
        const k = pad * (0.7 + 0.6 * hash3(i, f, 3));
        halo.push(o.poly[2 * i] + (dx / l) * k, o.poly[2 * i + 1] + (dy / l) * k);
        shadow.push(o.poly[2 * i] + (dx / l) * k + pad, o.poly[2 * i + 1] + (dy / l) * k + pad);
      }
      const cs = new Float32Array(w * h), ch = new Float32Array(w * h), co = new Float32Array(w * h);
      fillPolygon(shadow, w, h, cs); fillPolygon(halo, w, h, ch); fillPolygon(o.poly, w, h, co);
      paint(out, cs, [0, 0, 0], 0.3);
      paint(out, ch, [0.98, 0.97, 0.94]);
      const cut = makeImg(w, h, 3);
      for (let i = 0; i < w * h; i++) cut.data.set(nearest(pal, img.data[i * 3], img.data[i * 3 + 1], img.data[i * 3 + 2]), i * 3);
      for (let i = 0; i < w * h; i++) if (co[i] > 0) for (let c = 0; c < 3; c++) out.data[i * 3 + c] += (cut.data[i * 3 + c] - out.data[i * 3 + c]) * co[i];
    }
    return out;
  },

  // Anime cel: three hard tones per colour, ink outlines, a lift in saturation, 12 fps.
  anime_cel(img, ctx) {
    const { w, h } = ctx;
    const out = makeImg(w, h, 3);
    const { L, G } = edges(img);
    for (let i = 0; i < w * h; i++) {
      // Keep the hue and saturation (lifted), replace the luminance by one of three tones.
      const l = Math.max(0.03, L[i]), tone = l < 0.3 ? 0.13 : l < 0.62 ? 0.45 : 0.88;
      const e = smooth(0.08, 0.18, G[i]);
      for (let c = 0; c < 3; c++) {
        const sat = l + (img.data[i * 3 + c] - l) * 1.35;
        out.data[i * 3 + c] = clamp01((sat / l) * tone) * (1 - 0.9 * e);
      }
    }
    return out;
  },

  // Woodcut: cream rag paper, relief ink cut in horizontal gouges whose width follows the shadow.
  woodcut(img, ctx) {
    const { w, h } = ctx;
    const out = fill(w, h, rgb('#F2E8D5'));
    const ink = rgb('#1C1917');
    const { L, G } = edges(img);
    const period = Math.max(3, h / 70);
    const cov = new Float32Array(w * h);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const p = y * w + x;
        const wave = Math.sin(((y + 1.5 * Math.sin(x / (period * 6))) / period) * Math.PI * 2) * 0.5 + 0.5;
        const dark = 1 - L[p];
        cov[p] = Math.max(smooth(0.85 - dark * 0.9, 0.95 - dark * 0.9, wave), smooth(0.07, 0.15, G[p]));
      }
    paint(out, cov, ink);
    return out;
  },

  // Retro analog: warm stock, gate weave at 24 fps, grain, vignette.
  retro_analog(img, ctx) {
    const { w, h } = ctx;
    const f = tick(ctx, 24);
    const wx = (hash3(f, 1, 5) - 0.5) * h / 180 * 1.5, wy = (hash3(f, 2, 5) - 0.5) * h / 180 * 1.5;
    const out = makeImg(w, h, 3);
    const px = [0, 0, 0];
    const warm = rgb('#EAE0CC'), orange = rgb('#D95338');
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        sampleBilinear(img, x + 0.5 + wx, y + 0.5 + wy, px);
        const l = lum(px[0], px[1], px[2]);
        const o = (y * w + x) * 3;
        const vig = 1 - 0.45 * Math.pow(Math.hypot((x - w / 2) / (w / 2), (y - h / 2) / (h / 2)) / 1.25, 2.2);
        for (let c = 0; c < 3; c++) {
          const toned = px[c] * 0.78 + l * 0.22;
          out.data[o + c] = clamp01((toned * warm[c] * 1.08 + orange[c] * 0.05 * (1 - l)) * vig);
        }
      }
    grain(out, ctx, 0.07, 24);
    return out;
  },

  // Glitch: RGB split and datamosh slices, stronger on the soundtrack's beats; CRT scanlines.
  glitch_digital(img, ctx) {
    const { w, h, program, t } = ctx;
    const beat = onsetPulse(program, t);
    const f = tick(ctx, 12);
    const out = makeImg(w, h, 3);
    const split = Math.round((2 + 8 * beat) * h / 360);
    for (let y = 0; y < h; y++) {
      const band = Math.floor(y / Math.max(4, h / 24));
      const shift = hash3(band, f, 11) < 0.12 + 0.4 * beat ? Math.round((hash3(band, f, 12) - 0.5) * w * 0.12) : 0;
      const scan = y % 3 === 0 ? 0.78 : 1;
      for (let x = 0; x < w; x++) {
        const sx = (xx: number) => Math.min(w - 1, Math.max(0, xx + shift));
        const o = (y * w + x) * 3;
        out.data[o] = img.data[(y * w + sx(x - split)) * 3] * scan;
        out.data[o + 1] = img.data[(y * w + sx(x)) * 3 + 1] * scan;
        out.data[o + 2] = img.data[(y * w + sx(x + split)) * 3 + 2] * scan;
      }
    }
    return out;
  },

  // Documentary: newsprint tone, a slow Ken Burns drift, grain, letterbox, a highlighter on the subject.
  documentary_motion(img, ctx) {
    const { w, h, info } = ctx;
    const z = 1 + 0.025 * ctx.local;
    const out = makeImg(w, h, 3);
    const px = [0, 0, 0];
    const paper = rgb('#F1EFEA');
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        sampleBilinear(img, w / 2 + (x + 0.5 - w / 2) / z, h / 2 + (y + 0.5 - h / 2) / z, px);
        const l = lum(px[0], px[1], px[2]);
        const o = (y * w + x) * 3;
        for (let c = 0; c < 3; c++) out.data[o + c] = clamp01((px[c] * 0.55 + l * 0.45) * paper[c] * 1.04);
      }
    grain(out, ctx, 0.05, 12);
    const main = info.objects[0];
    if (main) {
      const [x0, , x1, y1] = objectBox(main.poly);
      const cov = new Float32Array(w * h);
      fillPolygon([(x0 - w / 2) * z + w / 2 - 4, (y1 - h / 2) * z + h / 2 - h * 0.02, (x1 - w / 2) * z + w / 2 + 4, (y1 - h / 2) * z + h / 2 - h * 0.035, (x1 - w / 2) * z + w / 2 + 4, (y1 - h / 2) * z + h / 2 + h * 0.012, (x0 - w / 2) * z + w / 2 - 4, (y1 - h / 2) * z + h / 2 + h * 0.02], w, h, cov);
      paint(out, cov, rgb('#FACC15'), 0.55, 'multiply');
    }
    const bar = Math.round((h - w / 2.39) / 2);
    if (bar > 0) for (let y = 0; y < h; y++) if (y < bar || y >= h - bar) for (let x = 0; x < w; x++) out.data.set(rgb('#171717'), (y * w + x) * 3);
    return out;
  },

  // FUI / HUD: the picture dimmed into cyan, a grid, brackets around every object, a ranging scale.
  fui_hud(img, ctx) {
    const { w, h, info } = ctx;
    const cyan = rgb('#00F0FF'), amber = rgb('#F59E0B');
    const out = makeImg(w, h, 3);
    for (let i = 0; i < w * h; i++) {
      const l = lum(img.data[i * 3], img.data[i * 3 + 1], img.data[i * 3 + 2]);
      const y = Math.floor(i / w);
      const scan = y % 2 ? 0.86 : 1;
      out.data[i * 3] = (0.012 + l * 0.1) * scan; out.data[i * 3 + 1] = (0.03 + l * 0.42) * scan; out.data[i * 3 + 2] = (0.07 + l * 0.5) * scan;
    }
    const cov = new Float32Array(w * h);
    const step = h / 8;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (x % step < 1 || y % step < 1) cov[y * w + x] = 0.12;
    paint(out, cov, cyan);
    // azimuth scale along the top
    for (let x = 0; x < w; x += Math.max(4, w / 64)) strokePoly(out, [x, 4, x, (Math.round(x / Math.max(4, w / 64)) % 4 === 0 ? 14 : 9) * h / 360 + 4], false, 1, cyan, 0.8);
    strokePoly(out, [w / 2 - h * 0.04, h / 2, w / 2 + h * 0.04, h / 2], false, 1, cyan, 0.7);
    strokePoly(out, [w / 2, h / 2 - h * 0.04, w / 2, h / 2 + h * 0.04], false, 1, cyan, 0.7);
    info.objects.forEach((o, k) => {
      const [x0, y0, x1, y1] = objectBox(o.poly);
      const L = Math.max(6, Math.min(x1 - x0, y1 - y0) * 0.3), c = k === 0 ? amber : cyan, lw = Math.max(1.5, h / 240);
      for (const [cx, cy, sx, sy] of [[x0, y0, 1, 1], [x1, y0, -1, 1], [x0, y1, 1, -1], [x1, y1, -1, -1]] as const)
        strokePoly(out, [cx + sx * L, cy, cx, cy, cx, cy + sy * L], false, lw, c);
      strokePoly(out, o.poly, true, 1, c, 0.45);
    });
    return out;
  },

  // Data visualisation: the picture as a dim backdrop, each object's path over the last 1.5 s,
  // and the shot's palette as a bar chart.
  data_visualization(img, ctx) {
    const { w, h, shot, info, clip } = ctx;
    const out = makeImg(w, h, 3);
    for (let i = 0; i < w * h * 3; i++) out.data[i] = img.data[i] * 0.3 + [0.035, 0.055, 0.1][i % 3];
    const cyan = rgb('#38BDF8'), green = rgb('#34D399');
    for (const o of info.objects) {
      const tr = shot.tracks.find((x) => x.id === o.id);
      if (!tr || !info.plateToOut) continue;
      // The path in world terms: each past position goes to the plate through the camera of its
      // time, then to the screen through the current view (a moving camera does not bend the trail).
      const pts: number[] = [];
      for (let k = 0; k <= 30; k++) {
        const s = info.s - ((1.5 * (30 - k)) / 30) * clip.speed;
        const st = trackAt(tr, s);
        if (!st) continue;
        const [qx, qy] = applySim(invertSim(cameraAt(shot.cams, s)), st.x, st.y);
        pts.push(...affApply(info.plateToOut, qx, qy));
      }
      if (pts.length >= 4) strokePoly(out, pts, false, Math.max(1.5, h / 220), cyan);
      strokePoly(out, o.poly, true, 1, green, 0.8);
    }
    const bw = w * 0.025, base = h * 0.94;
    shot.palette.forEach((e, k) => {
      const bh = e.share * h * 0.3;
      const cov = new Float32Array(w * h);
      fillPolygon([w * 0.04 + k * bw * 1.4, base, w * 0.04 + k * bw * 1.4 + bw, base, w * 0.04 + k * bw * 1.4 + bw, base - bh, w * 0.04 + k * bw * 1.4, base - bh], w, h, cov);
      paint(out, cov, e.color);
    });
    return out;
  },

  // Network: the plate's largest splats become nodes linked to their neighbours; objects are hubs.
  network_viz(_img, ctx) {
    const { w, h, shot, info, local } = ctx;
    const out = fill(w, h, rgb('#070A16'));
    const indigo = rgb('#818CF8'), cyan = rgb('#38BDF8');
    const nodes: [number, number][] = [];
    if (info.plateToOut) {
      const d = shot.plate.splats.data;
      const idx = Array.from({ length: shot.plate.splats.n }, (_, i) => i).sort((a, b) => d[b * STRIDE + 2] * d[b * STRIDE + 3] - d[a * STRIDE + 2] * d[a * STRIDE + 3]).slice(0, 90);
      for (const i of idx) {
        const [X, Y] = affApply(info.plateToOut, d[i * STRIDE], d[i * STRIDE + 1]);
        if (X >= 0 && Y >= 0 && X < w && Y < h) nodes.push([X, Y]);
      }
    }
    const hubs = info.objects.map((o) => [o.cx, o.cy] as [number, number]);
    const all = [...nodes, ...hubs];
    all.forEach(([x, y], i) => {
      const near = all.map(([u, v], j) => ({ j, d: (u - x) ** 2 + (v - y) ** 2 })).filter((e) => e.j !== i).sort((a, b) => a.d - b.d).slice(0, i >= nodes.length ? 5 : 2);
      for (const { j } of near) {
        strokePoly(out, [x, y, all[j][0], all[j][1]], false, 1, indigo, 0.35);
        const ph = (local * 0.6 + hash3(i, j, 1)) % 1;
        glow(out, x + (all[j][0] - x) * ph, y + (all[j][1] - y) * ph, 1.2, cyan);
      }
    });
    for (const [x, y] of nodes) glow(out, x, y, 1.8, indigo);
    for (const [x, y] of hubs) glow(out, x, y, 4.5, cyan);
    return out;
  },

  // Scientific: a false-colour map of the luminance with iso-lines, object contours in emerald.
  scientific_tech(img, ctx) {
    const { w, h, info } = ctx;
    const out = makeImg(w, h, 3);
    const { L } = edges(img);
    const map = (v: number): RGB => [clamp01(1.6 * v - 0.6), clamp01(Math.sin(v * Math.PI) * 0.9 + v * 0.1), clamp01(0.45 + 0.5 * Math.cos(v * Math.PI * 1.1))];
    for (let i = 0; i < w * h; i++) {
      const c = map(L[i]);
      const iso = Math.abs(((L[i] * 10) % 1) - 0.5) > 0.46 ? 0.55 : 1;
      out.data[i * 3] = c[0] * iso * 0.85; out.data[i * 3 + 1] = c[1] * iso * 0.85; out.data[i * 3 + 2] = c[2] * iso * 0.85;
    }
    for (const o of info.objects) strokePoly(out, o.poly, true, Math.max(1.5, h / 220), rgb('#34D399'));
    return out;
  },

  // Audio-reactive: the picture breathes with the soundtrack's envelope; rings open on onsets.
  audio_reactive(img, ctx) {
    const { w, h, program, t } = ctx;
    const env = envelopeAt(program, t), beat = onsetPulse(program, t);
    const out = makeImg(w, h, 3);
    const cyan = rgb('#38BDF8'), violet = rgb('#A855F7');
    for (let i = 0; i < w * h; i++) {
      const g = 0.55 + 0.6 * env;
      for (let c = 0; c < 3; c++) out.data[i * 3 + c] = clamp01(img.data[i * 3 + c] * g * 0.8 + (c === 2 ? 0.05 : 0.02));
    }
    if (beat > 0.02) {
      const r = (1 - beat) * h * 0.55 + h * 0.05;
      const ring: number[] = [];
      for (let k = 0; k < 64; k++) ring.push(w / 2 + Math.cos((k / 64) * Math.PI * 2) * r, h / 2 + Math.sin((k / 64) * Math.PI * 2) * r);
      strokePoly(out, ring, true, Math.max(2, h / 120), beat > 0.5 ? cyan : violet, beat);
    }
    const bars = 28, bw = w / bars;
    for (let k = 0; k < bars; k++) {
      const v = envelopeAt(program, t - k * 0.02) * h * 0.12;
      const cov = new Float32Array(w * h);
      fillPolygon([k * bw + 1, h, (k + 1) * bw - 1, h, (k + 1) * bw - 1, h - v, k * bw + 1, h - v], w, h, cov);
      paint(out, cov, k % 2 ? cyan : violet, 0.8);
    }
    return out;
  },
};

function glow(img: Img, cx: number, cy: number, r: number, c: RGB): void {
  const { w, h, data } = img;
  const R = Math.ceil(r * 3);
  for (let y = Math.max(0, Math.floor(cy - R)); y <= Math.min(h - 1, Math.ceil(cy + R)); y++)
    for (let x = Math.max(0, Math.floor(cx - R)); x <= Math.min(w - 1, Math.ceil(cx + R)); x++) {
      const a = Math.exp(-((x + 0.5 - cx) ** 2 + (y + 0.5 - cy) ** 2) / (2 * r * r));
      if (a < 0.01) continue;
      const o = (y * w + x) * 3;
      data[o] += c[0] * a; data[o + 1] += c[1] * a; data[o + 2] += c[2] * a;
    }
}

function grain(img: Img, ctx: StyleContext, amount: number, fps: number): void {
  const f = tick(ctx, fps);
  for (let i = 0; i < img.w * img.h; i++) {
    const n = (hash3(i % img.w, (i / img.w) | 0, f) - 0.5) * amount;
    img.data[i * 3] += n; img.data[i * 3 + 1] += n; img.data[i * 3 + 2] += n;
  }
}

/** The soundtrack's envelope (0..1) at program time t (silence without audio). */
export function envelopeAt(program: Program, t: number): number {
  const a = program.audio;
  if (!a || !a.env.length) return 0;
  const s = sourceTime(program, t);
  const i = Math.max(0, Math.min(a.env.length - 1, Math.round(s / 0.01)));
  return a.env[i];
}

/** 1 right on an onset, decaying over a quarter second. */
export function onsetPulse(program: Program, t: number): number {
  const a = program.audio;
  if (!a) return 0;
  const s = sourceTime(program, t);
  let best = 0;
  for (const o of a.onsets) if (s >= o && s - o < 0.25) best = Math.max(best, 1 - (s - o) / 0.25);
  return best;
}

const sourceTime = (program: Program, t: number) => locate(program, t)?.s ?? t;

// ------------------------------------------------------------------------------ registry

const S = (id: string, name: string, group: StyleGroup, kind: StyleDef['kind'], palette: string[], fps: number, summary: string): StyleDef =>
  ({ id, name, group, kind, palette, fps, summary, kernel: K[id] });

export const STYLES: StyleDef[] = [
  S('program', 'Program', 'base', 'base', ['#000000'], 0, 'The program as compiled: what the video was reverse-engineered into.'),
  // Illustration and visual storytelling
  S('flat_vector', 'Flat vector', 'illustration', 'restyle', ['#F4F6FC', '#4F46E5', '#EC4899', '#1E1B4B'], 0, "The program's own regions and object shapes, flat, with an offset shadow."),
  S('isometric', 'Isometric', 'illustration', 'generator', ['#EEF2FF', '#2563EB', '#10B981'], 0, '30° axonometric plinths and data towers (a Brief2PCE generator).'),
  S('collage_cutout', 'Collage and paper cut-out', 'illustration', 'restyle', ['#EBE5D8', '#D9483B', '#2A6F97'], 8, 'Posterised paper, objects cut out with a torn halo and a shadow, 8 fps.'),
  S('hand_drawn', 'Hand-drawn', 'illustration', 'restyle', ['#FFFDF5', '#EA580C', '#1E293B'], 10, 'Jittered ink that boils at 10 fps, hatching in the shadows, a marker on objects.'),
  S('character_anim', 'Character animation', 'illustration', 'generator', ['#F3F0FF', '#7C3AED', '#F43F5E'], 0, 'A rigged character with 2-bone IK (a Brief2PCE generator; needs a pose model to drive it from video).'),
  S('retro_analog', 'Retro analog', 'illustration', 'restyle', ['#EAE0CC', '#D95338', '#E5A93B', '#2B5B6C'], 24, 'Warm stock, gate weave at 24 fps, grain, vignette.'),
  S('line_art', 'Line art', 'illustration', 'restyle', ['#FAF7F2', '#18181B', '#E11D48'], 0, 'Monoline drawing of the edges, objects traced in vermilion.'),
  S('whiteboard', 'Whiteboard', 'illustration', 'restyle', ['#FFFFFF', '#0284C7', '#E11D48'], 0, 'Marker lines on a white board, objects in the accent colour.'),
  S('pixel_art', 'Pixel art', 'illustration', 'restyle', ['#1A1C2C', '#38B764', '#EF7D57', '#FFCD75', '#73EFF7'], 12, 'A low-resolution grid in a 16-colour palette with Bayer dithering, 12 fps.'),
  S('risograph', 'Risograph', 'illustration', 'restyle', ['#F4EFE4', '#FF48B0', '#0078BF', '#FFB511'], 12, 'Three spot inks in halftone screens with drum misregistration on uncoated paper.'),
  S('anime_cel', 'Anime cel', 'illustration', 'restyle', ['#0B1021', '#F43F5E', '#38BDF8', '#FACC15'], 12, 'Three hard tones per colour, ink outlines, 12 fps.'),
  S('woodcut', 'Woodcut', 'illustration', 'restyle', ['#F2E8D5', '#1C1917', '#C2410C'], 0, 'Relief ink in horizontal gouges whose width follows the shadows.'),
  S('educational_explainer', 'Educational explainer', 'illustration', 'generator', ['#060A12', '#38BDF8', '#34D399', '#F43F5E', '#FACC15'], 0, 'A linear-transformation lattice and Riemann sums (a Brief2PCE generator).'),
  S('documentary_motion', 'Documentary motion', 'illustration', 'restyle', ['#F1EFEA', '#171717', '#FACC15', '#1D4ED8'], 0, 'Newsprint tone, a slow Ken Burns drift, letterbox, a highlighter under the subject.'),
  S('geographic_story', 'Geographic story', 'illustration', 'generator', ['#081627', '#122B49', '#22D3EE', '#F59E0B'], 0, 'Graticules, coastlines and great-circle arcs (a Brief2PCE generator).'),
  // Tech and procedural graphics
  S('fui_hud', 'FUI / HUD', 'tech', 'restyle', ['#030711', '#00F0FF', '#F59E0B'], 0, 'The picture in cyan under a grid, brackets on every tracked object, a ranging scale.'),
  S('scientific_tech', 'Scientific', 'tech', 'restyle', ['#070B14', '#60A5FA', '#34D399'], 0, 'False-colour luminance with iso-lines, object contours.'),
  S('generative_art', 'Generative art', 'tech', 'generator', ['#0D0F18', '#A855F7', '#EC4899'], 0, 'Phyllotaxis spirals and harmonic filaments (a Brief2PCE generator).'),
  S('organic_liquid', 'Organic and liquid', 'tech', 'generator', ['#090D1A', '#EC4899', '#6366F1'], 0, 'SDF metaballs with a meniscus rim (a Brief2PCE generator).'),
  S('glitch_digital', 'Glitch', 'tech', 'restyle', ['#06060A', '#00FF9D', '#FF0055'], 0, 'RGB split and datamosh slices gated by the soundtrack, CRT scanlines.'),
  S('audio_reactive', 'Audio-reactive', 'tech', 'restyle', ['#070913', '#38BDF8', '#A855F7'], 0, 'The picture breathes with the RMS envelope; rings open on onsets; a 28-band meter.'),
  S('particle_anim', 'Particles', 'tech', 'restyle', ['#050811', '#60A5FA', '#F472B6', '#34D399'], 0, "The plate's Gaussian splats drawn as glowing particles in the picture's colours."),
  S('flow_field', 'Flow field', 'tech', 'generator', ['#050A13', '#2DD4BF', '#3B82F6'], 0, 'Streamlines through curl noise (a Brief2PCE generator).'),
  S('data_visualization', 'Data visualisation', 'tech', 'restyle', ['#090E1A', '#38BDF8', '#34D399'], 0, 'Object paths over the last 1.5 s and the shot palette as bars, over a dim picture.'),
  S('blueprint', 'Blueprint', 'tech', 'restyle', ['#0A2558', '#93C5FD', '#FFFFFF'], 0, "A millimetre grid, white linework from the edges, the program's regions and objects."),
  S('shader_art', 'Shader art', 'tech', 'generator', ['#05070E', '#818CF8', '#22D3EE'], 0, 'Domain-warped FBM (a Brief2PCE generator).'),
  S('geometric_motion', 'Geometric motion', 'tech', 'generator', ['#0C101D', '#F59E0B', '#38BDF8', '#F43F5E'], 0, 'Truchet tiles with phase-wave turns (a Brief2PCE generator).'),
  S('svg_morphing', 'Shape morphing', 'tech', 'generator', ['#0F1424', '#F472B6', '#818CF8'], 0, 'Equal-node contour morphs between symbols (a Brief2PCE generator).'),
  S('geospatial_motion', 'Geospatial motion', 'tech', 'generator', ['#040B16', '#22D3EE', '#34D399'], 0, 'An orthographic globe with jet-stream ribbons (a Brief2PCE generator).'),
  S('network_viz', 'Network', 'tech', 'restyle', ['#070A16', '#818CF8', '#38BDF8'], 0, "The plate's largest splats as nodes linked to their neighbours, objects as hubs."),
  S('fluid_sim', 'Fluid simulation', 'tech', 'generator', ['#050A14', '#06B6D4', '#8B5CF6'], 0, 'Vortex fields advecting dye (a Brief2PCE generator).'),
  S('mathematical_art', 'Mathematical art', 'tech', 'generator', ['#080A14', '#FBBF24', '#60A5FA'], 0, 'Lorenz attractor and harmonograph roses (a Brief2PCE generator).'),
  S('procedural_fx', 'Procedural effects', 'tech', 'generator', ['#060812', '#38BDF8', '#F43F5E'], 0, 'Branching lightning and shockwave rings (a Brief2PCE generator).'),
];

export const styleById = (id: string): StyleDef | undefined => STYLES.find((s) => s.id === id);
/** Styles a clip can take: the program itself and the restyles. */
export const CLIP_STYLES = STYLES.filter((s) => s.kind !== 'generator');

/**
 * The frame the viewer sees: the program rendered at t through the clip's style. Unknown or
 * generator styles fall back to the program itself.
 */
export function renderStyled(program: Program, t: number, w: number, h: number, opts: { view?: 'final' | 'bg' | 'fg'; style?: string } = {}): { img: Img; info: FrameInfo; style: StyleDef } {
  const loc = locate(program, t);
  const id = opts.style ?? loc?.clip.edits.style ?? 'program';
  const def = styleById(id);
  const style = def && def.kind !== 'generator' ? def : STYLES[0];
  const { img, info } = renderProgram(program, t, w, h, { view: opts.view, quantize: style.fps });
  if (!style.kernel || !info.clip || !info.shot || (opts.view && opts.view !== 'final')) return { img, info, style };
  const local = (t - clipStart(program, info.clipIndex));
  const ctx: StyleContext = { program, shot: info.shot, clip: info.clip, info, t, local: style.fps ? Math.floor(local * style.fps) / style.fps : local, w, h };
  const out = style.kernel(img, ctx);
  for (let i = 0; i < out.data.length; i++) out.data[i] = clamp01(out.data[i]);
  return { img: out, info, style };
}

