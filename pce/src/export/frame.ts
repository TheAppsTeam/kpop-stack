// One frame of the film, rendered headless: what Cinematic Export encodes and what an OpenFilm
// page draws. The picture depends only on (scene, t): every chunk the frame needs is generated
// first (no pop-in), and the LOD is fixed rather than adapted to the frame rate.
import type { SceneDesc, Style } from '../psl/compile.ts';
import type { LodMode, Renderer } from '../render/renderer.ts';
import { activeCamera, activeCameraIndex, evaluate, sceneAt, shutterHalf } from '../timeline/evaluate.ts';
import { streamChunks, type World } from '../world/generate.ts';

export interface FrameOptions {
  width: number;
  height: number;
  /** The rate the film is rendered at: it sets the exposure time for motion blur. */
  fps: number;
  style: Style;
  lodMode: LodMode;
  /** Sub-frames averaged for true motion blur (cameras with motion_blur only); 1 turns it off. */
  motionSamples?: number;
  /** A quick look: screen-space motion blur from the camera alone instead of sub-frames. */
  preview?: boolean;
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

/** Render the frame at t into the renderer's headless target (read it with readPixels). */
export function renderFilmFrame(renderer: Renderer, scene: SceneDesc, world: World, t: number, o: FrameOptions): void {
  const size = { width: o.width, height: o.height };
  const samples = o.motionSamples ?? 8;
  if (!o.preview && samples > 1 && activeCamera(sceneAt(scene, t), t).motion_blur) {
    // True motion blur: average sub-frames across the shutter (moving cars, rain and camera
    // alike); each sub-frame also gets screen-space blur over its own slice.
    const times = subframeTimes(scene, t, o.fps, samples);
    times.forEach((tk, index) => {
      const st = evaluate(scene, tk);
      const slice = shutterHalf(st.camera, o.fps) / times.length;
      renderer.render(st, world, o.style, o.lodMode, {
        size, accumulate: { index, count: times.length }, shutterFrom: evaluate(scene, Math.max(0, tk - slice)).camera,
        chunks: streamChunks(world, st, o.lodMode, Infinity).chunks,
      });
    });
    return;
  }
  const st = evaluate(scene, t);
  const shutterFrom = o.preview && st.camera.motionBlur ? evaluate(scene, Math.max(0, t - shutterHalf(st.camera, o.fps))).camera : undefined;
  renderer.render(st, world, o.style, o.lodMode, { size, shutterFrom, chunks: streamChunks(world, st, o.lodMode, Infinity).chunks });
}
