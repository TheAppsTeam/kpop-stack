// Fidelity metrics: how close the program renders to the source. These numbers replace the
// "1:1" claims of the MVP: the studio shows them per shot.
import { type Img, lumaOf } from './image.ts';

/** PSNR in dB over every channel (values 0..1), capped at 100 for identical images. */
export function psnr(a: Img, b: Img, weight?: ArrayLike<number>): number {
  if (a.w !== b.w || a.h !== b.h || a.c !== b.c) throw new Error('psnr: images differ in size');
  const c = a.c, n = a.w * a.h;
  let se = 0, ws = 0;
  for (let p = 0; p < n; p++) {
    const w = weight ? weight[p] : 1;
    if (!w) continue;
    for (let ch = 0; ch < c; ch++) {
      const d = a.data[p * c + ch] - b.data[p * c + ch];
      se += w * d * d;
    }
    ws += w * c;
  }
  const mse = se / Math.max(1e-12, ws);
  return mse <= 1e-10 ? 100 : Math.min(100, 10 * Math.log10(1 / mse));
}

/**
 * Mean SSIM of the luma, over 8×8 windows with a stride of 4 (constants of Wang et al. for a
 * 0..1 range). 1 = identical structure.
 */
export function ssim(a: Img, b: Img): number {
  if (a.w !== b.w || a.h !== b.h) throw new Error('ssim: images differ in size');
  const A = a.c === 1 ? a : lumaOf(a), B = b.c === 1 ? b : lumaOf(b);
  const W = A.w, H = A.h, C1 = 0.01 ** 2, C2 = 0.03 ** 2;
  const win = Math.max(1, Math.min(8, W, H)), step = Math.max(1, win >> 1), n = win * win;
  let sum = 0, cnt = 0;
  for (let y = 0; y + win <= H; y += step)
    for (let x = 0; x + win <= W; x += step) {
      let sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
      for (let j = 0; j < win; j++) {
        const r = (y + j) * W + x;
        for (let i = 0; i < win; i++) {
          const va = A.data[r + i], vb = B.data[r + i];
          sa += va; sb += vb; saa += va * va; sbb += vb * vb; sab += va * vb;
        }
      }
      const ma = sa / n, mb = sb / n;
      const va = Math.max(0, saa / n - ma * ma), vb = Math.max(0, sbb / n - mb * mb), cov = sab / n - ma * mb;
      sum += ((2 * ma * mb + C1) * (2 * cov + C2)) / ((ma * ma + mb * mb + C1) * (va + vb + C2));
      cnt++;
    }
  return cnt ? sum / cnt : 1;
}
