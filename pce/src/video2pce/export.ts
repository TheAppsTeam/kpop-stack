// Export of a program: frames rendered from the program alone (style, edits, captions), and the
// source's sound cut by the same edit (each clip plays its source range at its speed). WebM or MP4
// through WebCodecs and PCE's muxers (export/encode.ts).
import { type Container, encodeFilm, evenDown, type ExportProgress, type ExportResult } from '../export/encode.ts';
import { toRGBA } from './image.ts';
import { clipDuration, type Program, programDuration } from './ir.ts';
import { renderStyled } from './styles.ts';
import { clipStart, locate } from './timeline.ts';

/** Sound of the source: planar channels at a sample rate. */
export interface SourceSound { sampleRate: number; channels: Float32Array[] }

/**
 * The soundtrack of the edit: every clip plays its source range at its speed (like tape: faster
 * is higher), with 5 ms fades where the sound jumps, so cuts do not click.
 */
export function edlSoundtrack(p: Program, src: SourceSound, sampleRate: number, channels: number): Float32Array[] {
  const total = Math.max(1, Math.round(programDuration(p) * sampleRate));
  const out = Array.from({ length: channels }, () => new Float32Array(total));
  const fade = Math.max(1, Math.round(0.005 * sampleRate));
  const pick = (c: number) => src.channels[Math.min(c, src.channels.length - 1)];
  const mono = channels === 1 && src.channels.length > 1;
  let start = 0;
  for (let i = 0; i < p.clips.length; i++) {
    const c = p.clips[i];
    const a = Math.round(start * sampleRate), n = Math.min(total - a, Math.round(clipDuration(c) * sampleRate));
    // Fade only where the sound jumps (a real cut), not between two parts of one continuous take.
    const prev = p.clips[i - 1], next = p.clips[i + 1];
    const fadeIn = !prev || prev.shot !== c.shot || Math.abs(prev.out - c.in) > 1e-3 || prev.speed !== c.speed;
    const fadeOut = !next || next.shot !== c.shot || Math.abs(c.out - next.in) > 1e-3 || next.speed !== c.speed;
    for (let ch = 0; ch < channels; ch++) {
      const dst = out[ch];
      for (let j = 0; j < n; j++) {
        const s = (c.in + (j / sampleRate) * c.speed) * src.sampleRate;
        const k = Math.floor(s), f = s - k;
        let v: number;
        if (mono) {
          v = 0;
          for (const sc of src.channels) v += (sc[k] ?? 0) * (1 - f) + (sc[k + 1] ?? 0) * f;
          v /= src.channels.length;
        } else {
          const sc = pick(ch);
          v = (sc[k] ?? 0) * (1 - f) + (sc[k + 1] ?? 0) * f;
        }
        let g = 1;
        if (fadeIn && j < fade) g = j / fade;
        if (fadeOut && n - 1 - j < fade) g = Math.min(g, (n - 1 - j) / fade);
        dst[a + j] = v * g;
      }
    }
    start += clipDuration(c);
  }
  return out;
}

/** Keyframes of the encoded film: the first frame of every clip, and at least every 2 s. */
export function clipKeyframes(p: Program, fps: number, frames: number): Set<number> {
  const k = new Set<number>([0]);
  for (let i = 1; i < p.clips.length; i++) { const f = Math.round(clipStart(p, i) * fps); if (f > 0 && f < frames) k.add(f); }
  let last = 0;
  for (let i = 1; i < frames; i++) {
    if (k.has(i)) last = i;
    else if (i - last >= fps * 2) { k.add(i); last = i; }
  }
  return k;
}

/** Minimal 2D context the caption needs (a canvas or an offscreen canvas). */
export interface CaptionContext {
  font: string; textAlign: CanvasTextAlign; textBaseline: CanvasTextBaseline; fillStyle: string | CanvasGradient | CanvasPattern;
  measureText(text: string): TextMetrics;
  fillText(text: string, x: number, y: number): void;
  fillRect(x: number, y: number, w: number, h: number): void;
}

/** Draw a clip's caption in the lower third: up to three wrapped lines on a dark band. */
export function drawCaption(ctx: CaptionContext, text: string, w: number, h: number, u = 0.5): void {
  if (!text.trim()) return;
  const size = Math.max(10, Math.round(h / 16));
  ctx.font = `600 ${size}px system-ui, sans-serif`;
  const words = text.trim().split(/\s+/), lines: string[] = [];
  let line = '';
  for (const word of words) {
    const next = line ? `${line} ${word}` : word;
    if (ctx.measureText(next).width > w * 0.84 && line) { lines.push(line); line = word; } else line = next;
  }
  if (line) lines.push(line);
  const shown = lines.slice(0, 3);
  const lh = size * 1.25, bh = lh * shown.length + size * 0.6;
  // A short fade in and out over the clip (u is the position in it).
  const a = Math.max(0, Math.min(1, Math.min(u, 1 - u) * 8));
  const y0 = h * 0.86 - bh;
  ctx.fillStyle = `rgba(8, 10, 14, ${0.62 * a})`;
  const bw = Math.min(w * 0.9, Math.max(...shown.map((l) => ctx.measureText(l).width)) + size * 1.4);
  ctx.fillRect((w - bw) / 2, y0, bw, bh);
  ctx.fillStyle = `rgba(245, 247, 250, ${a})`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  shown.forEach((l, i) => ctx.fillText(l, w / 2, y0 + size * 0.3 + lh * (i + 0.5)));
}

export interface ProgramExportOptions {
  format: Container;
  width: number;
  height: number;
  fps: number;
  /** The source's sound, if the film should have it. */
  sound: SourceSound | null;
  quality?: number;
  signal?: AbortSignal;
  onProgress?: (p: ExportProgress) => void;
}

/** Encode a program to a video file (browser: WebCodecs, OffscreenCanvas for captions). */
export async function exportProgram(p: Program, o: ProgramExportOptions): Promise<ExportResult> {
  const width = evenDown(o.width), height = evenDown(o.height), fps = o.fps;
  const frames = Math.max(1, Math.round(programDuration(p) * fps));
  const canvas = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(width, height) : null;
  const ctx = canvas?.getContext('2d') ?? null;
  const rgba = new Uint8ClampedArray(width * height * 4);
  return encodeFilm({
    format: o.format, width, height, fps, frames,
    keyframes: clipKeyframes(p, fps, frames),
    quality: o.quality, signal: o.signal, onProgress: o.onProgress,
    frame: (i) => {
      const t = i / fps;
      const { img } = renderStyled(p, t, width, height);
      toRGBA(img, rgba);
      const loc = locate(p, t);
      const caption = loc?.clip.edits.caption ?? '';
      if (!caption || !ctx) return rgba;
      ctx.putImageData(new ImageData(rgba, width, height), 0, 0);
      drawCaption(ctx, caption, width, height, loc!.u);
      return ctx.getImageData(0, 0, width, height).data;
    },
    sound: o.sound ? async (sampleRate, channels) => edlSoundtrack(p, o.sound!, sampleRate, channels) : null,
  });
}
