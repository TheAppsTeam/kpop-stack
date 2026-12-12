// The timeline stores states and events, not pixels. Everything visible at time t is a pure
// function of (scene, t): scrubbing, looping and re-rendering always give the same frame.
import { clamp, lerp3, norm, smoothstep, type Vec3 } from '../core/math.ts';
import type { CameraDesc, EnvironmentDesc, SceneDesc } from '../psl/compile.ts';
import { sceneObject } from '../world/generate.ts';
import type { Obj } from '../world/object.ts';
import { terrainFor, type Terrain } from '../world/terrain.ts';
import { poseVehicle, vehiclePosition } from '../world/vehicles.ts';
import { applyAnimations } from './animate.ts';

export interface CameraState {
  eye: Vec3; target: Vec3; fov: number;
  /** Physical lens: focal length (mm, full frame), f-number, focus distance (m). */
  lens: number; aperture: number; focus: number;
  dof: boolean; motionBlur: boolean;
  /** Shutter angle in degrees: exposure time is shutter / 360 / fps. */
  shutter: number;
}
export interface EnvState {
  sunDir: Vec3; sunIntensity: number; sunColor: Vec3; night: number;
  zenith: Vec3; horizon: Vec3; fogDensity: number;
  precip: number; precipSpeed: number; precipLength: number; windX: number;
  wetness: number; exposure: number;
  shadows: boolean; bloom: number; reflections: boolean;
  /** Wind 0..1 (waves on water) and snow cover 0..1 (landscapes turn white while it snows). */
  wind: number; snow: number;
}
export interface FrameState {
  t: number;
  /** The scene with every animated property sampled at t. */
  scene: SceneDesc;
  camera: CameraState;
  env: EnvState;
  dynamic: Obj[];
  sources: { name: string; pos: Vec3; speed: number }[];
}

/** The scene at time t: every keyframed property replaced by its value at t. */
export function sceneAt(scene: SceneDesc, t: number): SceneDesc {
  if (!scene.animated) return scene;
  return {
    ...scene,
    environment: applyAnimations(scene.environment, t),
    audio: applyAnimations(scene.audio, t),
    vehicles: scene.vehicles.map((v) => applyAnimations(v, t)),
    objects: scene.objects.map((o) => applyAnimations(o, t)),
    cameras: scene.cameras.map((c) => applyAnimations(c, t)),
  };
}

export function evaluate(base: SceneDesc, t: number): FrameState {
  const scene = sceneAt(base, t);
  const terrain = terrainFor(scene.seed, scene.world);
  // Heights are measured from the ground: 0 on flat worlds, the terrain on landscapes.
  const ground = (x: number, z: number) => (terrain ? terrain.heightAt(x, z) : 0);
  const dynamic: Obj[] = [];
  const sources: FrameState['sources'] = [];
  const positions = new Map<string, Vec3>();
  for (const v of scene.vehicles) {
    const p = vehiclePosition(v, scene.world.area, t);
    p[1] = ground(p[0], p[2]);
    positions.set(v.name, p);
    dynamic.push(...poseVehicle(v, p, 0));
    sources.push({ name: v.name, pos: p, speed: v.speed });
  }
  for (const o of scene.objects) {
    const instance = sceneObject(o, ground);
    positions.set(o.name, instance.p);
    // Animated objects move every frame; static ones are part of the generated world.
    if (o.anim) dynamic.push(instance);
  }
  return { t, scene, camera: evalCamera(scene, t, positions, terrain), env: evalEnvironment(scene.environment, terrain ? LANDSCAPE_AIR : 1), dynamic, sources };
}

const DEFAULT_CAMERA: CameraDesc = {
  lens: 35, movement: 'orbit', target: null, start: 0, end: 10, distance: 3, position: null,
  depth_of_field: false, aperture: 2.8, focus: -1, motion_blur: false, shutter: 180,
};

/** Index of the shot active at t (-1 when the scene has no camera block). */
export function activeCameraIndex(scene: SceneDesc, t: number): number {
  let i = scene.cameras.length ? 0 : -1;
  scene.cameras.forEach((c, k) => { if (c.start <= t) i = k; });
  return i;
}

export function activeCamera(scene: SceneDesc, t: number): CameraDesc {
  const i = activeCameraIndex(scene, t);
  return i < 0 ? { ...DEFAULT_CAMERA, end: scene.duration } : scene.cameras[i];
}

function evalCamera(scene: SceneDesc, t: number, positions: Map<string, Vec3>, terrain: Terrain | null): CameraState {
  const cam = activeCamera(scene, t);
  const u = clamp((t - cam.start) / Math.max(cam.end - cam.start, 1e-3), 0, 1);
  const e = u * u * (3 - 2 * u);
  const tgt: Vec3 = (cam.target && positions.get(cam.target)) || [0, 0, 0];
  const look: Vec3 = [tgt[0], tgt[1] + 1, tgt[2]];
  const k = cam.distance;
  const off = (a: Vec3, b: Vec3, x: number): Vec3 => {
    const o = lerp3(a, b, x);
    return [tgt[0] + o[0] * k, tgt[1] + o[1] * k, tgt[2] + o[2] * k];
  };
  let eye: Vec3;
  switch (cam.movement) {
    case 'static': {
      // A given position is measured from the ground below it, like objects.
      const p = cam.position;
      eye = p ? [p[0], p[1] + (terrain ? terrain.heightAt(p[0], p[2]) : 0), p[2]] : off([18, 9, -22], [18, 9, -22], 0);
      break;
    }
    case 'crane_down': eye = off([10, 140, -90], [2.5, 3.2, -11], e); break;
    case 'crane_up': eye = off([2.5, 3.2, -11], [10, 140, -90], e); break;
    case 'dolly_in': eye = off([0, 4, -70], [0, 1.6, -8], e); break;
    case 'dolly_out': eye = off([0, 1.6, -8], [0, 4, -70], e); break;
    case 'follow': eye = off([0, 3.5, -11], [0, 3.5, -11], 0); break;
    case 'flyover': eye = off([-40, 90, -160], [40, 90, 160], e); break;
    case 'orbit':
    default: {
      const a = 0.6 + e * Math.PI;
      eye = off([Math.sin(a) * 24, 8, Math.cos(a) * 24], [Math.sin(a) * 24, 8, Math.cos(a) * 24], 0);
    }
  }
  // Never under the ground or the water.
  if (terrain) {
    eye = [eye[0], Math.max(eye[1], terrain.heightAt(eye[0], eye[2]) + 1, (terrain.water ?? -Infinity) + 0.8), eye[2]];
  }
  // Vertical field of view of a full-frame (36x24 mm) sensor.
  const fov = 2 * Math.atan(12 / cam.lens);
  // Autofocus on the target unless a focus distance is given.
  const focus = cam.focus > 0 ? cam.focus : Math.hypot(look[0] - eye[0], look[1] - eye[1], look[2] - eye[2]);
  return {
    eye, target: look, fov, lens: cam.lens, aperture: cam.aperture, focus,
    dof: cam.depth_of_field, motionBlur: cam.motion_blur, shutter: cam.shutter,
  };
}

const mix3 = (a: Vec3, b: Vec3, x: number): Vec3 => lerp3(a, b, clamp(x, 0, 1));

/** Landscapes are seen over kilometres: the same fog setting is thinner air there than in a city. */
const LANDSCAPE_AIR = 0.3;

/** `air` scales the fog density (1 in cities, thinner over landscapes). */
export function evalEnvironment(env: EnvironmentDesc, air = 1): EnvState {
  const theta = ((env.time - 6) / 12) * Math.PI;
  const elev = Math.sin(theta);
  const night = smoothstep(0.12, -0.12, elev);
  const sunset = clamp(1 - Math.abs(elev) * 4, 0, 1) * (1 - night);
  const rain = env.weather === 'rain', snow = env.weather === 'snow';
  const precip = rain || snow ? env.rain_intensity : 0;
  const overcast = env.weather === 'cloudy' ? 0.6 : rain ? 0.5 + 0.4 * precip : snow ? 0.6 : env.weather === 'fog' ? 0.5 : 0;

  const sunDir = norm([Math.cos(theta), Math.max(elev, 0.02), 0.35]);
  const moonDir = norm([-Math.cos(theta), Math.max(-elev, 0.25), -0.35]);
  const dir = night > 0.5 ? moonDir : sunDir;
  const sunColor = mix3(mix3([1, 0.95, 0.86], [1, 0.5, 0.25], sunset), [0.55, 0.65, 1], night);
  const sunIntensity = (1 - night) * 3 * (1 - overcast * 0.75) + night * 0.22 * (1 - overcast * 0.6);

  const grey = (c: Vec3, k: number): Vec3 => {
    const l = (c[0] + c[1] + c[2]) / 3;
    return mix3(c, [l, l, l * 1.03], k);
  };
  let zenith = mix3(mix3([0.16, 0.34, 0.78], [0.22, 0.2, 0.42], sunset), [0.004, 0.007, 0.02], night);
  let horizon = mix3(mix3([0.6, 0.72, 0.88], [1.0, 0.5, 0.28], sunset), [0.03, 0.035, 0.06], night);
  zenith = grey(zenith, overcast);
  horizon = grey(horizon, overcast * 0.8);

  return {
    sunDir: dir, sunIntensity, sunColor, night, zenith, horizon,
    fogDensity: (0.0004 + env.fog * 0.008 + precip * 0.003 + (env.weather === 'fog' ? 0.012 : 0)) * air,
    precip,
    precipSpeed: snow ? 1.6 : 16,
    precipLength: snow ? 0.08 : 0.75,
    windX: env.wind * (snow ? 1.5 : 0.25),
    wetness: rain ? Math.min(1, 0.35 + precip) : 0,
    exposure: env.exposure * (1 + night * 0.5),
    shadows: env.shadows,
    bloom: env.bloom,
    reflections: env.reflections,
    wind: env.wind,
    snow: snow ? Math.min(1, 0.4 + env.rain_intensity) : 0,
  };
}

/**
 * Exposure window of one frame: [t - half, t + half], with half = shutter / 360 / fps / 2.
 * Motion blur integrates the scene over this window.
 */
export function shutterHalf(camera: { shutter: number }, fps: number): number {
  return camera.shutter / 360 / fps / 2;
}
