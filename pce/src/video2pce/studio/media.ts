// The page's side of reading a video: metadata, frames at given times (seek, then draw), and the
// soundtrack decoded to PCM. Everything stays in the browser: the file is never uploaded.

const once = (el: EventTarget, ok: string, fail = 'error', ms = 15000): Promise<void> =>
  new Promise((resolve, reject) => {
    const done = (f: () => void) => { el.removeEventListener(ok, onOk); el.removeEventListener(fail, onFail); clearTimeout(timer); f(); };
    const onOk = () => done(resolve);
    const onFail = () => done(() => reject(new Error(`video: ${fail}`)));
    const timer = setTimeout(() => done(() => reject(new Error(`video: no ${ok} in ${ms} ms`))), ms);
    el.addEventListener(ok, onOk);
    el.addEventListener(fail, onFail);
  });

export interface VideoInfo { duration: number; width: number; height: number }

/** Wait for a video's metadata; a file without a duration in its header (some recordings) is measured. */
export async function loadVideo(video: HTMLVideoElement, url: string): Promise<VideoInfo> {
  video.preload = 'auto';
  video.muted = true;
  video.playsInline = true;
  video.src = url;
  if (video.readyState < 1) await once(video, 'loadedmetadata');
  if (!Number.isFinite(video.duration)) {
    video.currentTime = 1e7;
    await once(video, 'seeked');
    video.currentTime = 0;
    await once(video, 'seeked');
  }
  if (video.readyState < 2) await once(video, 'loadeddata').catch(() => undefined);
  if (!video.videoWidth || !Number.isFinite(video.duration) || video.duration <= 0) throw new Error('the file has no readable video track');
  return { duration: video.duration, width: video.videoWidth, height: video.videoHeight };
}

/** Frames of a video at given times, one seek at a time, on its own (hidden) element. */
export class FrameGrabber {
  private chain: Promise<unknown> = Promise.resolve();
  private canvas = document.createElement('canvas');
  private ctx = this.canvas.getContext('2d', { willReadFrequently: true })!;
  private video: HTMLVideoElement;
  constructor(video: HTMLVideoElement) { this.video = video; }

  grab(t: number, w: number, h: number): Promise<Uint8ClampedArray> {
    const run = async () => {
      const v = this.video;
      const target = Math.max(0, Math.min(v.duration - 1e-3, t));
      if (Math.abs(v.currentTime - target) > 1e-4 || v.readyState < 2) {
        const seeked = once(v, 'seeked');
        v.currentTime = target;
        await seeked;
      }
      // The seeked frame is decoded once it is presented: wait for that where the browser says so.
      const rvfc = (v as HTMLVideoElement & { requestVideoFrameCallback?: (cb: () => void) => number }).requestVideoFrameCallback;
      if (rvfc && v.readyState < 2) await Promise.race([new Promise<void>((r) => rvfc.call(v, () => r())), new Promise((r) => setTimeout(r, 200))]);
      if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
      this.ctx.imageSmoothingQuality = 'high';
      this.ctx.drawImage(v, 0, 0, w, h);
      return this.ctx.getImageData(0, 0, w, h).data;
    };
    const p = this.chain.then(run, run);
    this.chain = p.catch(() => undefined);
    return p;
  }
}

/** The file's sound as planar channels at a sample rate (resampled by the browser), or null. */
export async function decodeSound(file: Blob, sampleRate: number, channels: number): Promise<Float32Array[] | null> {
  if (typeof OfflineAudioContext === 'undefined') return null;
  try {
    const ctx = new OfflineAudioContext(channels, 1, sampleRate);
    const buf = await ctx.decodeAudioData(await file.arrayBuffer());
    const src = Array.from({ length: buf.numberOfChannels }, (_, c) => buf.getChannelData(c));
    if (!src.length || !buf.length) return null;
    if (channels === 1 && src.length > 1) {
      const m = new Float32Array(buf.length);
      for (const s of src) for (let i = 0; i < m.length; i++) m[i] += s[i] / src.length;
      return [m];
    }
    return Array.from({ length: channels }, (_, c) => src[Math.min(c, src.length - 1)]);
  } catch {
    return null; // no audio track, or a codec the browser cannot decode
  }
}
