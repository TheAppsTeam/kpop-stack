// The studio's worker: compiles a video into a program off the page's thread, and makes the demo
// film. Frames come from the page through the protocol; the result is posted back whole.
import { encodeFilm } from '../../export/encode.ts';
import { compileVideo } from '../compile.ts';
import { SYNTH_DURATION, SYNTH_FPS, syntheticAudio, syntheticFrame } from '../synthetic.ts';
import type { FromWorker, ToWorker } from './protocol.ts';

const post = (m: FromWorker, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(m, transfer);

let job: AbortController | null = null;
let nextReq = 1;
const pending = new Map<number, { resolve: (d: Uint8ClampedArray) => void; reject: (e: Error) => void }>();

function requestFrame(t: number, w: number, h: number): Promise<Uint8ClampedArray> {
  const req = nextReq++;
  return new Promise((resolve, reject) => {
    pending.set(req, { resolve, reject });
    post({ type: 'frame', req, t, w, h });
  });
}

const fail = (e: unknown) => {
  const err = e instanceof Error || e instanceof DOMException ? e : new Error(String(e));
  post({ type: 'error', name: err.name, message: err.message });
};

self.onmessage = async (ev: MessageEvent<ToWorker>) => {
  const m = ev.data;
  if (m.type === 'frame') {
    const p = pending.get(m.req);
    pending.delete(m.req);
    if (!p) return;
    if (m.data) p.resolve(m.data); else p.reject(new Error(m.error ?? 'no frame'));
    return;
  }
  if (m.type === 'cancel') { job?.abort(); return; }
  if (job) { post({ type: 'error', name: 'Busy', message: 'the worker is busy' }); return; }
  job = new AbortController();
  const signal = job.signal;
  try {
    if (m.type === 'compile') {
      const t0 = performance.now();
      const program = await compileVideo(
        { duration: m.source.duration, width: m.source.width, height: m.source.height, frame: requestFrame },
        { ...m.options, name: m.source.name, audio: m.audio, signal, onProgress: (p) => post({ type: 'progress', p }) },
      );
      program.source.name = m.source.name;
      post({ type: 'done', program, seconds: (performance.now() - t0) / 1000 });
    } else if (m.type === 'demo') {
      // The synthetic test film (known cuts, camera and objects) as a real video file with sound.
      const frames = Math.round(SYNTH_DURATION * SYNTH_FPS);
      const pcm16 = syntheticAudio(16000);
      const r = await encodeFilm({
        format: 'webm', width: m.width, height: m.height, fps: SYNTH_FPS, frames, keyframes: new Set([0]), quality: 0.2, signal,
        frame: (i) => syntheticFrame((i + 0.5) / SYNTH_FPS, m.width, m.height),
        sound: async (sampleRate, channels) => {
          const out = new Float32Array(Math.round(SYNTH_DURATION * sampleRate));
          for (let i = 0; i < out.length; i++) {
            const s = (i * 16000) / sampleRate, k = Math.floor(s), f = s - k;
            out[i] = (pcm16[k] ?? 0) * (1 - f) + (pcm16[k + 1] ?? 0) * f;
          }
          return Array.from({ length: channels }, () => out);
        },
        onProgress: (p) => { if (p.phase === 'frames') post({ type: 'demo-progress', done: p.frame, total: p.frames }); },
      });
      post({ type: 'demo', blob: r.blob });
    }
  } catch (e) {
    fail(e);
  } finally {
    job = null;
    for (const p of pending.values()) p.reject(new Error('cancelled'));
    pending.clear();
  }
};
