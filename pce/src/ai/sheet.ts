// Visual self-check of a scene, the picture half: the review moments rendered headless into one
// contact sheet (a JPEG for the model to look at), and a check of each frame's brightness
// (black, blown-out or empty frames). The measurements are src/ai/review.ts.
import { renderFilmFrame } from '../export/frame.ts';
import type { SceneDesc } from '../psl/compile.ts';
import type { Renderer } from '../render/renderer.ts';
import { buildWorld, type World } from '../world/generate.ts';
import type { ImagePart, SceneReview } from './director.ts';
import { reviewScene, reviewText, type ReviewMoment } from './review.ts';

export interface SheetCell extends ReviewMoment {
  /** Mean and spread of the frame's brightness, 0..1 (display values). */
  luma: number;
  spread: number;
  /** What is wrong with the picture, or null. */
  issue: string | null;
}

export interface Sheet {
  image: ImagePart;
  /** The same JPEG as a Blob, to show it. */
  blob: Blob;
  cells: SheetCell[];
}

/** What a frame's brightness says about it (thresholds on display values 0..1). */
export function frameIssue(luma: number, spread: number): string | null {
  if (luma < 0.04) return `almost black (mean brightness ${Math.round(luma * 100)}%)`;
  if (luma > 0.92) return `almost white (mean brightness ${Math.round(luma * 100)}%)`;
  if (spread < 0.015) return 'almost uniform: nothing can be made out';
  return null;
}

/** Brightness of RGBA8 pixels: mean and standard deviation of Rec. 709 luma. */
export function lumaStats(px: Uint8Array): { luma: number; spread: number } {
  let s = 0, s2 = 0, n = 0;
  for (let i = 0; i < px.length; i += 16) { // every 4th pixel is plenty
    const y = (0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2]) / 255;
    s += y; s2 += y * y; n++;
  }
  const luma = s / Math.max(n, 1);
  return { luma, spread: Math.sqrt(Math.max(0, s2 / Math.max(n, 1) - luma * luma)) };
}

async function base64(blob: Blob): Promise<string> {
  const bytes = new Uint8Array(await blob.arrayBuffer());
  let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

/** Render the moments into one labelled grid. */
export async function contactSheet(renderer: Renderer, scene: SceneDesc, world: World, moments: ReviewMoment[], cellWidth = 384): Promise<Sheet> {
  const cw = cellWidth & ~1, ch = Math.round((cw * 9) / 16) & ~1, gap = 4;
  const cols = Math.min(3, Math.max(1, moments.length)), rows = Math.ceil(moments.length / cols);
  const canvas = new OffscreenCanvas(cols * cw + (cols - 1) * gap, rows * ch + (rows - 1) * gap);
  const ctx = canvas.getContext('2d', { alpha: false })!;
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  const cells: SheetCell[] = [];
  for (const [k, m] of moments.entries()) {
    renderFilmFrame(renderer, scene, world, m.t, { width: cw, height: ch, fps: 24, style: scene.style, lodMode: scene.quality, preview: true });
    const px = await renderer.readPixels();
    const x = (k % cols) * (cw + gap), y = Math.floor(k / cols) * (ch + gap);
    ctx.putImageData(new ImageData(new Uint8ClampedArray(px.data.buffer as ArrayBuffer, px.data.byteOffset, px.data.byteLength), px.width, px.height), x, y);
    const label = `t=${m.t.toFixed(2)}s · ${m.shot < 0 ? 'camera' : `shot ${m.shot + 1}`}`;
    ctx.font = '600 14px system-ui, sans-serif';
    ctx.fillStyle = 'rgba(0,0,0,0.6)';
    ctx.fillRect(x, y, ctx.measureText(label).width + 12, 22);
    ctx.fillStyle = '#fff';
    ctx.fillText(label, x + 6, y + 16);
    const { luma, spread } = lumaStats(px.data);
    cells.push({ ...m, luma, spread, issue: frameIssue(luma, spread) });
  }
  const blob = await canvas.convertToBlob({ type: 'image/jpeg', quality: 0.82 });
  return { image: { type: 'image', mediaType: 'image/jpeg', data: await base64(blob) }, blob, cells };
}

/**
 * The director's review (DirectorOptions.review): measure what the cameras see, render the
 * contact sheet, and put both together for the model.
 */
export async function reviewWithSheet(renderer: Renderer, scene: SceneDesc): Promise<SceneReview & { sheet: Sheet }> {
  const world = buildWorld(scene);
  const analysis = reviewScene(scene, world);
  const sheet = await contactSheet(renderer, scene, world, analysis.moments);
  const bad = sheet.cells.filter((c) => c.issue);
  const frames = bad.length
    ? `\n\nProblems in the rendered frames:\n${bad.map((c) => `- t=${c.t.toFixed(2)}s: ${c.issue}`).join('\n')}`
    : '';
  return { text: reviewText(analysis) + frames, images: [sheet.image], problems: analysis.problems + bad.length, sheet };
}
