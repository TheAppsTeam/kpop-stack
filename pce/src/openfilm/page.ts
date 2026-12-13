// A PCE scene as an OpenFilm page (OpenFilm Protocol 0.1, https://openfilm.dev): a shot any
// OpenFilm host can preview, scrub, check and render, and cut into a film with titles, music,
// voice-over and captions. The page exposes window.film; frame(t) draws the picture at t.
//
// The scene is rendered headless at the canvas's size and the pixels are copied into a 2D
// canvas. That costs one read-back a frame, and every host can capture it, headless browsers
// included (some cannot present WebGPU to a canvas at all). The picture depends only on t:
// chunks are generated before each frame and the level of detail is fixed.
import { renderFilmFrame } from '../export/frame.ts';
import { compile, type SceneDesc } from '../psl/compile.ts';
import { Renderer } from '../render/renderer.ts';
import { buildWorld, type World } from '../world/generate.ts';

/** Which picture of a frame the host asks for (SPEC §2): sample k of n, or a quick preview. */
export interface FilmHow { sample?: number; samples?: number; preview?: boolean }

export interface FilmPage {
  readonly duration: number;
  readonly ready: () => Promise<void>;
  frame(t: number, how?: FilmHow): Promise<void>;
}

/**
 * The page cannot know the rate it is rendered at; motion blur assumes this one for the
 * exposure (shutter / 360 / FILM_FPS). A host that blurs by itself (several samples a frame)
 * gets sharp sub-frames, and its own rate decides.
 */
export const FILM_FPS = 24;

const even = (n: number) => Math.max(2, Math.round(n) & ~1);
const progress = () => (globalThis as { filmHost?: { progress?: () => void } }).filmHost?.progress?.();

export function compileScene(psl: string): SceneDesc {
  const r = compile(psl);
  const errors = r.diagnostics.filter((d) => d.severity === 'error');
  if (!r.scene || errors.length) throw new Error(`PCE scene: ${errors.map((d) => `line ${d.line}: ${d.message}`).join('; ') || 'no scene block'}`);
  return r.scene;
}

export function createFilmPage(scene: SceneDesc, canvas: HTMLCanvasElement): FilmPage {
  let renderer: Renderer | null = null;
  let world: World | null = null;
  let loading: Promise<void> | null = null;
  const ready = () => (loading ??= (async () => {
    world = buildWorld(scene);
    progress();
    renderer = await Renderer.create(null);
    progress();
  })());
  const ctx = canvas.getContext('2d', { alpha: false });
  if (!ctx) throw new Error('No 2D canvas context.');
  // One frame at a time: a host awaits each frame anyway, and the renderer has one target.
  let queue: Promise<void> = Promise.resolve();

  const draw = async (t: number, how: FilmHow) => {
    await ready();
    const dpr = globalThis.devicePixelRatio || 1;
    const width = even(innerWidth * dpr), height = even(innerHeight * dpr);
    if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
    const samples = how.samples ?? 1;
    renderFilmFrame(renderer!, scene, world!, Math.min(Math.max(t, 0), scene.duration), {
      width, height, fps: FILM_FPS, style: scene.style, lodMode: scene.quality,
      preview: !!how.preview, motionSamples: samples > 1 ? 1 : 8,
    });
    const px = await renderer!.readPixels(); // also waits for the GPU to finish
    ctx.putImageData(new ImageData(new Uint8ClampedArray(px.data.buffer as ArrayBuffer, px.data.byteOffset, px.data.byteLength), px.width, px.height), 0, 0);
    progress();
  };

  return {
    duration: scene.duration,
    ready,
    frame(t, how = {}) {
      const job = queue.then(() => draw(t, how));
      queue = job.catch(() => {});
      return job;
    },
  };
}

/** Opened on its own (no host), a film page plays itself, as the protocol asks (SPEC §4). */
export async function selfPlay(page: FilmPage): Promise<void> {
  await page.ready();
  const t0 = performance.now();
  const loop = async () => {
    await page.frame(((performance.now() - t0) / 1000) % page.duration, { preview: true });
    requestAnimationFrame(() => void loop());
  };
  void loop();
}
