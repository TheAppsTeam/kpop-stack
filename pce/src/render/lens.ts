// Physical camera model shared by the renderer and the tests.
import type { CameraState } from '../timeline/evaluate.ts';

/** Full-frame sensor height in metres: the lens focal length in PSL is a full-frame focal length. */
export const SENSOR_HEIGHT = 0.024;

export interface LensParams {
  /** Whether depth of field is worth rendering this frame. */
  on: boolean;
  /** Focus distance (m). */
  focus: number;
  /** CoC in pixels of an object at infinity; CoC(d) = scale · |d − focus| / d. */
  scale: number;
  /** Largest CoC rendered (px): about 2 % of the image height. */
  max: number;
}

/**
 * Thin lens: CoC(d) = A·f·|d − s| / (d·(s − f)) on the sensor, with aperture diameter A = f / N,
 * converted to pixels of an image `height` pixels tall.
 */
export function lensParams(camera: Pick<CameraState, 'lens' | 'aperture' | 'focus' | 'dof'>, height: number): LensParams {
  const f = camera.lens / 1000, s = Math.max(camera.focus, f * 1.5), A = f / camera.aperture;
  const scale = ((A * f) / (s - f) / SENSOR_HEIGHT) * height;
  return { on: camera.dof && scale > 0.05, focus: s, scale, max: Math.max(1, height * 0.02) };
}

/** Circle of confusion in pixels for a surface at distance d (same formula as the shader). */
export function cocPixels(p: LensParams, d: number): number {
  return Math.min(p.max, (p.scale * Math.abs(d - p.focus)) / Math.max(d, 0.05));
}
