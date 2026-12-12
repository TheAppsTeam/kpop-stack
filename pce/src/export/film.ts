// Cinematic Export: frame-exact rendering, slower than real time if it has to be.
// Every frame i is evaluate(scene, i / fps) rendered headless at the target resolution, so
// the film never drops or repeats frames whatever the GPU speed. Frames go through WebCodecs;
// the soundtrack is rendered offline (OfflineAudioContext). Our own muxers write the file:
//   WebM: VP9 (else VP8) + Opus
//   MP4:  H.264 + AAC where the browser can encode AAC, else Opus (both standard in MP4)
import { renderSoundtrack } from '../audio/engine.ts';
import type { SceneDesc } from '../psl/compile.ts';
import type { Style } from '../psl/compile.ts';
import type { LodMode, Renderer } from '../render/renderer.ts';
import { activeCamera, activeCameraIndex, evaluate, sceneAt, shutterHalf } from '../timeline/evaluate.ts';
import { streamChunks, type World } from '../world/generate.ts';
import { avcCodec, muxMP4 } from './mp4.ts';
import { muxWebM, type Packet, type VideoCodec } from './webm.ts';

export type Container = 'webm' | 'mp4';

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

export interface ExportProgress { phase: 'sound' | 'frames' | 'mux'; frame: number; frames: number; }

export interface ExportResult {
  blob: Blob; format: Container; extension: string;
  codec: string; audioCodec: string | null;
  frames: number; seconds: number; audio: boolean; bytes: number;
}

/** VP9 profile 0, 8-bit, with a level that covers the resolution and frame rate. */
export function vp9Codec(width: number, height: number, fps: number): string {
  const px = width * height, rate = px * fps;
  const level = px <= 2_228_224 && rate <= 83_558_400 ? '40' : px <= 2_228_224 ? '41' : px <= 8_912_896 && rate <= 311_951_360 ? '50' : '51';
  return `vp09.00.${level}.08`;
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

/**
 * Sub-frame times for true motion blur: `count` instants spread evenly over the shutter
 * window around t. Instants that would fall into another camera shot (or outside the film)
 * are pulled back to t, so a cut never ghosts.
 */
export function subframeTimes(scene: SceneDesc, t: number, fps: number, count: number): number[] {
  const shot = activeCameraIndex(scene, t);
  const half = shutterHalf(activeCamera(sceneAt(scene, t), t), fps);
  return Array.from({ length: count }, (_, k) => {
    const tk = t - half + ((k + 0.5) / count) * 2 * half;
    return tk < 0 || tk > scene.duration || activeCameraIndex(scene, tk) !== shot ? t : tk;
  });
}

const evenDown = (n: number) => Math.max(2, n & ~1);

function abortError(): DOMException {
  return new DOMException('Export cancelled', 'AbortError');
}

export async function exportFilm(renderer: Renderer, scene: SceneDesc, world: World, opts: ExportOptions): Promise<ExportResult> {
  if (typeof VideoEncoder === 'undefined') throw new Error('This browser has no WebCodecs VideoEncoder.');
  const width = evenDown(opts.width), height = evenDown(opts.height), fps = opts.fps;
  const frames = Math.max(1, Math.round(scene.duration * fps));
  const bitrate = Math.round(width * height * fps * (opts.quality ?? 0.12));
  const progress = (phase: ExportProgress['phase'], frame: number) => opts.onProgress?.({ phase, frame, frames });
  const check = () => { if (opts.signal?.aborted) throw abortError(); };

  // ---- codec -----------------------------------------------------------------------------
  const format: Container = opts.format ?? 'webm';
  const candidates: [VideoCodec | 'avc', string][] = format === 'mp4'
    ? [['avc', avcCodec(width, height, fps)]]
    : [['vp9', vp9Codec(width, height, fps)], ['vp8', 'vp8']];
  let chosen: [VideoCodec | 'avc', VideoEncoderConfig] | null = null;
  for (const [kind, codec] of candidates) {
    const config: VideoEncoderConfig = { codec, width, height, bitrate, framerate: fps, latencyMode: 'quality', ...(kind === 'avc' ? { avc: { format: 'avc' } } : {}) };
    const s = await VideoEncoder.isConfigSupported(config).catch(() => null);
    if (s?.supported) { chosen = [kind, config]; break; }
  }
  if (!chosen) throw new Error(`No ${format === 'mp4' ? 'H.264' : 'VP9/VP8'} encoder for ${width}×${height} at ${fps} fps in this browser.`);
  const [kind, config] = chosen;

  // ---- soundtrack (offline, before the frames: it is fast) --------------------------------
  let audioPackets: Packet[] = [];
  let audioDesc: Uint8Array | undefined;
  let audioCodec: 'aac' | 'opus' | null = null;
  const SR = 48000, CH = 2;
  if (opts.audio && typeof AudioEncoder !== 'undefined' && typeof OfflineAudioContext !== 'undefined') {
    let aConf: AudioEncoderConfig | null = null;
    for (const [name, codec] of (format === 'mp4' ? [['aac', 'mp4a.40.2'], ['opus', 'opus']] : [['opus', 'opus']]) as ['aac' | 'opus', string][]) {
      const c: AudioEncoderConfig = { codec, sampleRate: SR, numberOfChannels: CH, bitrate: name === 'aac' ? 192_000 : 160_000 };
      if ((await AudioEncoder.isConfigSupported(c).catch(() => null))?.supported) { aConf = c; audioCodec = name; break; }
    }
    if (aConf) {
      progress('sound', 0);
      const buf = await renderSoundtrack(scene, SR, CH);
      check();
      const packets: Packet[] = [];
      let error: unknown = null;
      const enc = new AudioEncoder({
        output: (chunk, meta) => {
          const data = new Uint8Array(chunk.byteLength);
          chunk.copyTo(data);
          packets.push({ data, timestamp: chunk.timestamp, duration: chunk.duration ?? undefined, key: true });
          const d = meta?.decoderConfig?.description;
          if (d && !audioDesc) audioDesc = new Uint8Array(ArrayBuffer.isView(d) ? d.buffer.slice(d.byteOffset, d.byteOffset + d.byteLength) : d);
        },
        error: (e) => { error = e; },
      });
      enc.configure(aConf);
      const chans = Array.from({ length: CH }, (_, c) => buf.getChannelData(c));
      const BLOCK = 960 * 50; // 1 s per AudioData
      for (let o = 0; o < buf.length; o += BLOCK) {
        const n = Math.min(BLOCK, buf.length - o);
        const planar = new Float32Array(n * CH);
        for (let c = 0; c < CH; c++) planar.set(chans[c].subarray(o, o + n), c * n);
        const ad = new AudioData({ format: 'f32-planar', sampleRate: SR, numberOfFrames: n, numberOfChannels: CH, timestamp: Math.round((o / SR) * 1e6), data: planar });
        enc.encode(ad);
        ad.close();
      }
      await enc.flush();
      enc.close();
      if (error) throw error;
      audioPackets = packets;
    }
  }

  // ---- frames ----------------------------------------------------------------------------
  const videoPackets: Packet[] = [];
  let videoDesc: Uint8Array | undefined;
  let encError: unknown = null;
  const encoder = new VideoEncoder({
    output: (chunk, meta) => {
      const data = new Uint8Array(chunk.byteLength);
      chunk.copyTo(data);
      videoPackets.push({ data, timestamp: chunk.timestamp, duration: chunk.duration ?? undefined, key: chunk.type === 'key' });
      const d = meta?.decoderConfig?.description;
      if (d && !videoDesc) videoDesc = new Uint8Array(ArrayBuffer.isView(d) ? d.buffer.slice(d.byteOffset, d.byteOffset + d.byteLength) : d);
    },
    error: (e) => { encError = e; },
  });
  encoder.configure(config);
  const keys = keyframes(scene, fps, frames);
  const frameUs = 1e6 / fps;
  try {
    for (let i = 0; i < frames; i++) {
      check();
      if (encError) throw encError;
      const t = i / fps;
      const size = { width, height };
      if (activeCamera(sceneAt(scene, t), t).motion_blur) {
        // True motion blur: average sub-frames across the shutter (moving cars, rain and
        // camera alike); each sub-frame also gets screen-space blur over its own slice.
        const times = subframeTimes(scene, t, fps, opts.motionSamples ?? 8);
        times.forEach((tk, index) => {
          const st = evaluate(scene, tk);
          const slice = shutterHalf(st.camera, fps) / times.length;
          renderer.render(st, world, opts.style, opts.lodMode, {
            size, accumulate: { index, count: times.length }, shutterFrom: evaluate(scene, Math.max(0, tk - slice)).camera,
            chunks: streamChunks(world, st, opts.lodMode, Infinity).chunks,
          });
        });
      } else {
        // Every chunk the frame needs is generated before it is rendered: no pop-in in a film.
        const st = evaluate(scene, t);
        renderer.render(st, world, opts.style, opts.lodMode, { size, chunks: streamChunks(world, st, opts.lodMode, Infinity).chunks });
      }
      const px = await renderer.readPixels();
      const frame = new VideoFrame(px.data, {
        format: 'RGBA', codedWidth: width, codedHeight: height,
        timestamp: Math.round(i * frameUs), duration: Math.round(frameUs),
      });
      encoder.encode(frame, { keyFrame: keys.has(i) });
      frame.close();
      // Back-pressure: don't let the encoder queue grow without bound.
      while (encoder.encodeQueueSize > 4) await new Promise((r) => encoder.addEventListener('dequeue', r, { once: true }));
      progress('frames', i + 1);
    }
    await encoder.flush();
  } finally {
    if (encoder.state !== 'closed') encoder.close();
  }
  if (encError) throw encError;

  // ---- mux -------------------------------------------------------------------------------
  progress('mux', frames);
  const hasAudio = audioPackets.length > 0 && audioCodec !== null;
  let bytes: Uint8Array;
  if (kind === 'avc') {
    if (!videoDesc) throw new Error('The H.264 encoder did not provide its configuration (avcC).');
    bytes = muxMP4({
      video: { codec: 'avc', width, height, fps, description: videoDesc },
      videoPackets,
      audio: hasAudio ? { codec: audioCodec!, sampleRate: SR, channels: CH, description: audioDesc } : undefined,
      audioPackets,
    });
  } else {
    bytes = muxWebM({
      video: { codec: kind, width, height, fps, description: videoDesc },
      videoPackets,
      audio: hasAudio ? { codec: 'opus', sampleRate: SR, channels: CH, description: audioDesc } : undefined,
      audioPackets,
    });
  }
  return {
    blob: new Blob([bytes as Uint8Array<ArrayBuffer>], { type: format === 'mp4' ? 'video/mp4' : 'video/webm' }),
    format, extension: format,
    codec: config.codec, audioCodec: hasAudio ? audioCodec : null,
    frames, seconds: frames / fps, audio: hasAudio, bytes: bytes.length,
  };
}
