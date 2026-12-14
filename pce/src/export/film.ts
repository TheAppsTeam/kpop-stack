// Cinematic Export: frame-exact rendering, slower than real time if it has to be.
// Every frame i is evaluate(scene, i / fps) rendered headless at the target resolution, so
// the film never drops or repeats frames whatever the GPU speed. Encoding and muxing: encode.ts.
import { renderSoundtrack } from '../audio/engine.ts';
import type { SceneDesc } from '../psl/compile.ts';
import type { Style } from '../psl/compile.ts';
import type { LodMode, Renderer } from '../render/renderer.ts';
import type { World } from '../world/generate.ts';
import { type Container, encodeFilm, type ExportProgress, type ExportResult, vp9Codec } from './encode.ts';
import { renderFilmFrame, subframeTimes } from './frame.ts';

export type { Container, ExportProgress, ExportResult };
export { vp9Codec };

export interface ExportOptions {
  /** File format; WebM by default. */
  format?: Container;
  width: number;
  height: number;
  fps: number;
  style: Style;
  lodMode: LodMode;
  audio: boolean;
  /** Sub-frames per frame for motion blur (cameras with motion_blur only). */
  motionSamples?: number;
  /** Bits per pixel per frame; 0.12 is visually clean for rendered content. */
  quality?: number;
  signal?: AbortSignal;
  onProgress?: (p: ExportProgress) => void;
}

/** Frame indices that must be keyframes: the first frame, every camera cut, and every 2 s. */
export function keyframes(scene: SceneDesc, fps: number, frames: number): Set<number> {
  const k = new Set<number>([0]);
  for (const c of scene.cameras) { const f = Math.round(c.start * fps); if (f > 0 && f < frames) k.add(f); }
  let last = 0;
  for (let i = 1; i < frames; i++) {
    if (k.has(i)) last = i;
    else if (i - last >= fps * 2) { k.add(i); last = i; }
  }
  return k;
}

export { subframeTimes };

const evenDown = (n: number) => Math.max(2, n & ~1);

export async function exportFilm(renderer: Renderer, scene: SceneDesc, world: World, opts: ExportOptions): Promise<ExportResult> {
  const width = evenDown(opts.width), height = evenDown(opts.height), fps = opts.fps;
  const frames = Math.max(1, Math.round(scene.duration * fps));
  return encodeFilm({
    format: opts.format ?? 'webm', width, height, fps, frames,
    keyframes: keyframes(scene, fps, frames),
    quality: opts.quality, signal: opts.signal, onProgress: opts.onProgress,
    frame: async (i) => {
      renderFilmFrame(renderer, scene, world, i / fps, { width, height, fps, style: opts.style, lodMode: opts.lodMode, motionSamples: opts.motionSamples });
      return (await renderer.readPixels()).data;
    },
    // The soundtrack is rendered offline (OfflineAudioContext).
    sound: opts.audio && typeof OfflineAudioContext !== 'undefined'
      ? async (sampleRate, channels) => {
        const buf = await renderSoundtrack(scene, sampleRate, channels);
        return Array.from({ length: channels }, (_, c) => buf.getChannelData(c));
      }
      : null,
  });
}
