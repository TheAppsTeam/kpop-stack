// PSL -> validated SceneDesc. The schema is the contract between the AI and the engine:
// the AI can only express what is listed here, and every mistake becomes a diagnostic
// with a line number instead of a crash.

import type { Vec3 } from '../core/math.ts';
import type { Block, Diagnostic, Prop, Value } from './ast.ts';
import { parse } from './parser.ts';
import { CURVES, type Animations, type Curve, type Key, type Track } from '../timeline/animate.ts';

export const STYLES = ['low_poly', 'cel', 'stylized', 'realistic', 'cinematic'] as const;
export type Style = (typeof STYLES)[number];
export const MOVEMENTS = ['static', 'crane_down', 'crane_up', 'dolly_in', 'dolly_out', 'orbit', 'follow', 'flyover'] as const;

export interface WorldDesc {
  type: 'procedural_city' | 'open_field' | 'landscape';
  area: number;
  buildings: number;
  architecture: 'modern' | 'classic' | 'mixed';
  density: number;
  trees: number;
  road_width: number;
  /** Landscape: relief from the lowest valley to the highest peak (m). */
  height: number;
  /** Landscape: how much rain has carved the mountains, 0..1. */
  erosion: number;
  /** Landscape: lakes in the valleys. */
  water: boolean;
  /** Landscape: water surface height (m); -1 = auto (floods the lowest valleys). */
  water_level: number;
}
export interface EnvironmentDesc {
  /** Keyframe tracks of this block, by property (see animate("prop") in PSL). */
  anim?: Animations;
  time: number;
  weather: 'clear' | 'cloudy' | 'rain' | 'snow' | 'fog';
  rain_intensity: number;
  fog: number;
  wind: number;
  exposure: number;
  shadows: boolean;
  bloom: number;
  reflections: boolean;
}
export interface VehicleDesc {
  /** Keyframe tracks of this block, by property (see animate("prop") in PSL). */
  anim?: Animations;
  name: string;
  generator: 'sedan' | 'suv' | 'truck';
  color: Vec3;
  material: 'matte' | 'metallic' | 'glossy';
  speed: number;
  follow: 'main_road';
  lane: number;
  start_offset: number;
  headlights: boolean;
}
export interface ObjectDesc {
  /** Keyframe tracks of this block, by property (see animate("prop") in PSL). */
  anim?: Animations;
  name: string;
  shape: 'box' | 'sphere' | 'cylinder' | 'cone' | 'rock';
  position: Vec3;
  size: Vec3;
  rotation: number;
  color: Vec3;
  material: 'matte' | 'metallic' | 'glossy';
  emissive: number;
}
export interface CameraDesc {
  /** Keyframe tracks of this block, by property (see animate("prop") in PSL). */
  anim?: Animations;
  lens: number;
  movement: (typeof MOVEMENTS)[number];
  target: string | null;
  start: number;
  end: number;
  distance: number;
  position: Vec3 | null;
  depth_of_field: boolean;
  aperture: number;
  focus: number;
  motion_blur: boolean;
  shutter: number;
}
export interface AudioDesc {
  /** Keyframe tracks of this block, by property (see animate("prop") in PSL). */
  anim?: Animations;
  rain: 'procedural' | 'off';
  traffic: 'procedural' | 'off';
  engine: 'procedural' | 'off';
  wind: 'procedural' | 'off';
  spatial: boolean;
  reverb: 'environment' | 'none';
  volume: number;
}
export interface SceneDesc {
  name: string;
  seed: number;
  duration: number;
  style: Style;
  quality: 'low' | 'medium' | 'high' | 'adaptive';
  world: WorldDesc;
  environment: EnvironmentDesc;
  vehicles: VehicleDesc[];
  objects: ObjectDesc[];
  cameras: CameraDesc[];
  audio: AudioDesc;
  /** True if any block has keyframes (a fast path for static scenes). */
  animated: boolean;
}

// ---- schema -------------------------------------------------------------------------------

type Spec =
  | { t: 'num'; min: number; max: number; def: number; int?: boolean; units?: Record<string, number>; planned?: boolean; auto?: string }
  | { t: 'enum'; values: readonly string[]; def: string }
  | { t: 'bool'; def: boolean; planned?: boolean }
  | { t: 'time'; def: number }
  | { t: 'color'; def: Vec3 }
  | { t: 'vec3'; def: Vec3 | null }
  | { t: 'ref'; def: string | null };

interface BlockSpec {
  named: boolean;
  props: Record<string, Spec>;
  children?: Record<string, 'one' | 'many'>;
}

const SECONDS = { s: 1, min: 60 };
const METRES = { m: 1, km: 1000 };
const MATERIALS = ['matte', 'metallic', 'glossy'] as const;
const SOUND = { t: 'enum', values: ['procedural', 'off'], def: 'procedural' } as const;

export const SCHEMA: Record<string, BlockSpec> = {
  scene: {
    named: true,
    props: {
      seed: { t: 'num', min: 0, max: 2 ** 31 - 1, def: 1, int: true },
      duration: { t: 'num', min: 1, max: 3600, def: 10, units: SECONDS },
      style: { t: 'enum', values: STYLES, def: 'stylized' },
      quality: { t: 'enum', values: ['low', 'medium', 'high', 'adaptive'], def: 'adaptive' },
    },
    children: { world: 'one', environment: 'one', vehicle: 'many', object: 'many', camera: 'many', audio: 'one' },
  },
  world: {
    named: false,
    props: {
      type: { t: 'enum', values: ['procedural_city', 'open_field', 'landscape'], def: 'procedural_city' },
      area: { t: 'num', min: 100, max: 20000, def: 1000, units: METRES },
      buildings: { t: 'num', min: 0, max: 20000, def: 300, int: true },
      architecture: { t: 'enum', values: ['modern', 'classic', 'mixed'], def: 'modern' },
      density: { t: 'num', min: 0, max: 1, def: 0.7 },
      trees: { t: 'num', min: 0, max: 1, def: 0.3 },
      road_width: { t: 'num', min: 6, max: 40, def: 14, units: METRES },
      height: { t: 'num', min: 0, max: 4000, def: 400, units: METRES },
      erosion: { t: 'num', min: 0, max: 1, def: 0.5 },
      water: { t: 'bool', def: false },
      water_level: { t: 'num', min: -1, max: 4000, def: -1, units: METRES, auto: 'auto (floods the lowest valleys)' },
    },
  },
  environment: {
    named: false,
    props: {
      time: { t: 'time', def: 12 },
      weather: { t: 'enum', values: ['clear', 'cloudy', 'rain', 'snow', 'fog'], def: 'clear' },
      rain_intensity: { t: 'num', min: 0, max: 1, def: 0.5 },
      fog: { t: 'num', min: 0, max: 1, def: 0.05 },
      wind: { t: 'num', min: 0, max: 1, def: 0.2 },
      exposure: { t: 'num', min: 0.1, max: 8, def: 1 },
      shadows: { t: 'bool', def: true },
      bloom: { t: 'num', min: 0, max: 1, def: 0.5 },
      reflections: { t: 'bool', def: true },
    },
  },
  vehicle: {
    named: true,
    props: {
      generator: { t: 'enum', values: ['sedan', 'suv', 'truck'], def: 'sedan' },
      color: { t: 'color', def: [0.3, 0.3, 0.3] },
      material: { t: 'enum', values: MATERIALS, def: 'metallic' },
      speed: { t: 'num', min: 0, max: 400, def: 40, units: { kmh: 1, ms: 3.6 } },
      follow: { t: 'enum', values: ['main_road'], def: 'main_road' },
      lane: { t: 'num', min: -20, max: 20, def: -3.5, units: METRES },
      start_offset: { t: 'num', min: -20000, max: 20000, def: 0, units: METRES },
      headlights: { t: 'bool', def: true },
    },
  },
  object: {
    named: true,
    props: {
      shape: { t: 'enum', values: ['box', 'sphere', 'cylinder', 'cone', 'rock'], def: 'box' },
      position: { t: 'vec3', def: [0, 0, 0] },
      size: { t: 'vec3', def: [1, 1, 1] },
      rotation: { t: 'num', min: -360, max: 360, def: 0, units: { deg: 1 } },
      color: { t: 'color', def: [0.6, 0.6, 0.6] },
      material: { t: 'enum', values: MATERIALS, def: 'matte' },
      emissive: { t: 'num', min: 0, max: 50, def: 0 },
    },
  },
  camera: {
    named: false,
    props: {
      lens: { t: 'num', min: 8, max: 300, def: 35, units: { mm: 1 } },
      movement: { t: 'enum', values: MOVEMENTS, def: 'orbit' },
      target: { t: 'ref', def: null },
      start: { t: 'num', min: 0, max: 3600, def: 0, units: SECONDS },
      end: { t: 'num', min: 0, max: 3600, def: -1, units: SECONDS, auto: 'the end of the film' },
      distance: { t: 'num', min: 0.1, max: 10, def: 1 },
      position: { t: 'vec3', def: null },
      depth_of_field: { t: 'bool', def: false },
      aperture: { t: 'num', min: 0.7, max: 32, def: 2.8 },
      focus: { t: 'num', min: -1, max: 10000, def: -1, units: METRES, auto: 'auto (focus on the target)' },
      motion_blur: { t: 'bool', def: false },
      shutter: { t: 'num', min: 1, max: 360, def: 180, units: { deg: 1 } },
    },
  },
  audio: {
    named: false,
    props: {
      rain: SOUND, traffic: SOUND, engine: SOUND, wind: SOUND,
      spatial: { t: 'bool', def: true },
      reverb: { t: 'enum', values: ['environment', 'none'], def: 'environment' },
      volume: { t: 'num', min: 0, max: 1, def: 0.8 },
    },
  },
};

const COLORS: Record<string, string> = {
  black: '#0b0b0d', white: '#f2f2f2', gray: '#808080', grey: '#808080', silver: '#c0c4c8',
  red: '#c4161c', dark_red: '#5a0b0e', orange: '#e8701a', yellow: '#f2c418', green: '#2f8f3a',
  blue: '#1f4fd1', navy: '#14224d', cyan: '#19b5c9', purple: '#6b2fb3', pink: '#e85d9e',
  brown: '#6b4226', beige: '#d8c8a8', gold: '#d4a017',
};

// ---- compiler ----------------------------------------------------------------------------

export interface CompileResult {
  scene: SceneDesc | null;
  blocks: Block[];
  diagnostics: Diagnostic[];
}

export function compile(src: string): CompileResult {
  const { blocks, diagnostics } = parse(src);
  if (diagnostics.length) return { scene: null, blocks, diagnostics };
  return { scene: compileBlocks(blocks, diagnostics), blocks, diagnostics };
}

export function compileBlocks(blocks: Block[], diags: Diagnostic[] = []): SceneDesc | null {
  const err = (message: string, at: { line: number; col: number }) => diags.push({ severity: 'error', message, line: at.line, col: at.col });
  const scenes = blocks.filter((b) => b.kind === 'scene');
  for (const b of blocks) if (b.kind !== 'scene') err(`top-level block must be 'scene', found '${b.kind}'`, b);
  if (scenes.length !== 1) {
    err(scenes.length ? 'only one scene per file' : 'missing scene("...") { } block', scenes[1] ?? { line: 1, col: 1 });
    return null;
  }
  const root = scenes[0];
  const s = readBlock(root, diags) as Record<string, any>;
  const kids = (kind: string) => root.children.filter((c) => c.kind === kind);
  const one = (kind: string) => readBlock(kids(kind)[0] ?? { kind, props: [], children: [], line: root.line, col: root.col }, diags);
  for (const c of root.children) {
    const card = SCHEMA.scene.children![c.kind];
    if (!card) err(`unknown block '${c.kind}'${suggest(c.kind, Object.keys(SCHEMA.scene.children!))}`, c);
    else if (card === 'one' && kids(c.kind).indexOf(c) > 0) err(`'${c.kind}' may appear only once`, c);
  }

  const scene: SceneDesc = {
    name: root.name ?? 'Untitled',
    seed: s.seed,
    duration: s.duration,
    style: s.style,
    quality: s.quality,
    world: one('world') as WorldDesc,
    environment: one('environment') as EnvironmentDesc,
    vehicles: kids('vehicle').map((b) => ({ name: b.name!, ...readBlock(b, diags) }) as VehicleDesc),
    objects: kids('object').map((b) => ({ name: b.name!, ...readBlock(b, diags) }) as ObjectDesc),
    cameras: kids('camera').map((b) => readBlock(b, diags) as CameraDesc),
    audio: one('audio') as AudioDesc,
    animated: false,
  };

  // Keyframes: animate("prop") { ... } inside the blocks that may change over time.
  const attach = (desc: { anim?: Animations }, b: Block | undefined) => {
    const a = b && readAnimations(b, scene.duration, diags);
    if (a) { desc.anim = a; scene.animated = true; }
  };
  attach(scene.environment, kids('environment')[0]);
  attach(scene.audio, kids('audio')[0]);
  kids('vehicle').forEach((b, i) => attach(scene.vehicles[i], b));
  kids('object').forEach((b, i) => attach(scene.objects[i], b));
  kids('camera').forEach((b, i) => attach(scene.cameras[i], b));
  for (const w of kids('world')) for (const c of w.children) err(`unknown block '${c.kind}' in world (the world cannot be animated)`, c);

  // Properties that only shape one kind of world: say so instead of silently ignoring them.
  const wb = kids('world')[0];
  if (wb) {
    const only: Record<string, WorldDesc['type']> = { height: 'landscape', erosion: 'landscape', water: 'landscape', water_level: 'landscape', buildings: 'procedural_city', architecture: 'procedural_city', density: 'procedural_city' };
    for (const p of wb.props) {
      const need = only[p.key];
      if (need && scene.world.type !== need) diags.push({ severity: 'warning', message: `'${p.key}' only applies to type: ${need} (ignored for ${scene.world.type})`, line: p.line, col: p.col });
    }
  }

  const names = new Set<string>();
  for (const b of [...kids('vehicle'), ...kids('object')]) {
    if (b.name && names.has(b.name)) err(`duplicate name '${b.name}'`, b);
    if (b.name) names.add(b.name);
  }
  kids('camera').forEach((b, i) => {
    const cam = scene.cameras[i];
    if (cam.end < 0) cam.end = scene.duration;
    if (cam.end <= cam.start) err('camera end must be after start', b);
    for (const k of cam.anim?.target?.keys ?? []) {
      if (!names.has(k.v as string)) err(`camera target '${k.v}' does not exist${suggest(k.v as string, [...names])}`, b);
    }
    if (cam.target && !names.has(cam.target)) {
      err(`camera target '${cam.target}' does not exist${suggest(cam.target, [...names])}`, b.props.find((p) => p.key === 'target') ?? b);
      cam.target = null;
    }
  });
  scene.cameras.sort((a, b) => a.start - b.start);
  return diags.some((d) => d.severity === 'error') ? null : scene;
}

/** Properties that may not be animated, per block kind. Blocks not listed cannot hold keyframes. */
const NOT_ANIMATABLE: Record<string, string[]> = {
  environment: [], audio: [], object: [],
  camera: ['start', 'end'],
  vehicle: ['generator', 'follow', 'start_offset'],
};

/** Keyframe time: seconds by default; units s, ms, min, or % of the film's duration. */
function keyTime(v: { value: number; unit?: string }, duration: number): number | string {
  const f: Record<string, number> = { s: 1, ms: 0.001, min: 60, '%': duration / 100 };
  const k = v.unit === undefined ? 1 : f[v.unit];
  if (k === undefined) return `keyframe time unit '${v.unit}' is not allowed (use s, ms, min or %)`;
  if (v.value < 0) return 'keyframe time must not be negative';
  return v.value * k;
}

function readAnimations(b: Block, duration: number, diags: Diagnostic[]): Animations | undefined {
  const err = (message: string, at: { line: number; col: number }) => diags.push({ severity: 'error', message, line: at.line, col: at.col });
  const warn = (message: string, at: { line: number; col: number }) => diags.push({ severity: 'warning', message, line: at.line, col: at.col });
  const spec = SCHEMA[b.kind];
  const excluded = NOT_ANIMATABLE[b.kind];
  let anim: Animations | undefined;
  for (const c of b.children) {
    if (c.kind !== 'animate' || !excluded) {
      err(`unknown block '${c.kind}' in ${b.kind}${excluded ? suggest(c.kind, ['animate']) : ''}`, c);
      continue;
    }
    if (c.name === undefined) { err(`animate needs a property: animate("${Object.keys(spec.props)[0]}") { 0s: ... }`, c); continue; }
    const sp = spec.props[c.name];
    if (!sp) { err(`cannot animate '${c.name}': ${b.kind} has no such property${suggest(c.name, Object.keys(spec.props))}`, c); continue; }
    if (excluded.includes(c.name)) { err(`'${c.name}' cannot be animated`, c); continue; }
    const curveOf = (name: string, at: { line: number; col: number }): Curve | undefined => {
      if ((CURVES as readonly string[]).includes(name)) return name as Curve;
      err(`unknown curve '${name}' (use ${CURVES.join(', ')})${suggest(name, CURVES)}`, at);
      return undefined;
    };
    let curve: Curve = 'smooth';
    for (const p of c.props) {
      if (p.key === 'remove') continue;
      if (p.key !== 'curve') { err(`unknown property '${p.key}' in animate (only 'curve' and keyframes such as '10s: value')`, p); continue; }
      const name = p.value.kind === 'ident' || p.value.kind === 'string' ? p.value.value : '';
      curve = curveOf(name, p) ?? curve;
    }
    const byTime = new Map<number, Key>();
    for (const k of c.keys ?? []) {
      const t = keyTime(k.at, duration);
      if (typeof t === 'string') { err(t, k); continue; }
      if (t > duration + 1e-9) warn(`keyframe at ${+t.toFixed(3)} s is after the end of the film (${duration} s)`, k);
      const v = convert({ key: c.name, value: k.value, line: k.line, col: k.col }, sp, diags);
      if (v === undefined) continue;
      if (byTime.has(t)) warn(`two keyframes at ${+t.toFixed(3)} s; the last one wins`, k);
      byTime.set(t, { t, v, curve: k.curve ? curveOf(k.curve, k) : undefined });
    }
    if (!byTime.size) { err(`animate("${c.name}") needs at least one keyframe, e.g. 0s: value`, c); continue; }
    const keys = [...byTime.values()].sort((x, y) => x.t - y.t);
    const kind: Track['kind'] = sp.t === 'num' ? 'number' : sp.t === 'time' ? 'time' : sp.t === 'vec3' || sp.t === 'color' ? 'vector' : 'discrete';
    // Time of day always runs forward: 23:30 -> 05:40 goes through midnight.
    if (kind === 'time') for (let i = 1; i < keys.length; i++) while ((keys[i].v as number) < (keys[i - 1].v as number)) keys[i].v = (keys[i].v as number) + 24;
    anim ??= {};
    if (anim[c.name]) warn(`'${c.name}' is animated twice; the last animate wins`, c);
    anim[c.name] = { prop: c.name, kind, curve, keys, ...(sp.t === 'num' ? { min: sp.min, max: sp.max } : {}) };
  }
  return anim;
}

function readBlock(b: Block, diags: Diagnostic[]): Record<string, any> {
  const spec = SCHEMA[b.kind];
  if (!spec) return {};
  if (spec.named && b.name === undefined) diags.push({ severity: 'error', message: `'${b.kind}' needs a name: ${b.kind}("name") { ... }`, line: b.line, col: b.col });
  const out: Record<string, unknown> = {};
  for (const [k, sp] of Object.entries(spec.props)) out[k] = structuredClone(sp.def);
  const seen = new Set<string>();
  for (const p of b.props) {
    if (p.key === 'remove') continue;
    const sp = spec.props[p.key];
    if (!sp) {
      diags.push({ severity: 'error', message: `unknown property '${p.key}' in ${b.kind}${suggest(p.key, Object.keys(spec.props))}`, line: p.line, col: p.col });
      continue;
    }
    if (seen.has(p.key)) diags.push({ severity: 'warning', message: `'${p.key}' is set twice; the last value wins`, line: p.line, col: p.col });
    seen.add(p.key);
    const v = convert(p, sp, diags);
    if (v !== undefined) out[p.key] = v;
  }
  return out;
}

function convert(p: Prop, sp: Spec, diags: Diagnostic[]): unknown {
  const v = p.value;
  const fail = (msg: string): undefined => {
    diags.push({ severity: 'error', message: `${p.key}: ${msg}`, line: p.line, col: p.col });
    return undefined;
  };
  const warn = (msg: string) => diags.push({ severity: 'warning', message: `${p.key}: ${msg}`, line: p.line, col: p.col });
  switch (sp.t) {
    case 'num': {
      if (v.kind !== 'number') return fail(`expected a number, got ${describe(v)}`);
      let x = v.value;
      if (v.unit) {
        const f = sp.units?.[v.unit];
        if (f === undefined) return fail(`unit '${v.unit}' is not allowed here${sp.units ? ` (use ${Object.keys(sp.units).join(', ')})` : ''}`);
        x *= f;
      }
      if (sp.int) x = Math.round(x);
      if (x < sp.min || x > sp.max) {
        warn(`${x} is outside [${sp.min}, ${sp.max}], clamped`);
        x = Math.min(sp.max, Math.max(sp.min, x));
      }
      return x;
    }
    case 'enum': {
      const s = v.kind === 'ident' || v.kind === 'string' ? v.value : null;
      if (s === null || !sp.values.includes(s)) return fail(`expected one of ${sp.values.join(' | ')}${s ? suggest(s, sp.values) : ''}`);
      return s;
    }
    case 'bool': {
      if (v.kind !== 'ident' || (v.value !== 'true' && v.value !== 'false')) return fail('expected true or false');
      if (sp.planned && v.value === 'true') warn('accepted, but not rendered yet in this version (planned)');
      return v.value === 'true';
    }
    case 'time': {
      if (v.kind === 'time') {
        if (v.hours > 23 || v.minutes > 59) return fail('time must be between 00:00 and 23:59');
        return v.hours + v.minutes / 60;
      }
      if (v.kind === 'number' && !v.unit && v.value >= 0 && v.value < 24) return v.value;
      return fail('expected a time of day such as 23:30');
    }
    case 'color': {
      const s = v.kind === 'ident' || v.kind === 'string' ? v.value : '';
      const hex = COLORS[s] ?? s;
      if (!/^#[0-9a-fA-F]{6}$/.test(hex)) return fail(`unknown color '${s}' (use a name such as ${Object.keys(COLORS).slice(0, 6).join(', ')} or "#rrggbb")`);
      return [1, 3, 5].map((i) => Math.pow(parseInt(hex.slice(i, i + 2), 16) / 255, 2.2)) as Vec3;
    }
    case 'vec3': {
      if (v.kind !== 'list' || v.items.length !== 3 || v.items.some((i) => i.kind !== 'number'))
        return fail('expected [x, y, z]');
      return v.items.map((i) => (i as { value: number }).value) as Vec3;
    }
    case 'ref': {
      if (v.kind !== 'ident' && v.kind !== 'string') return fail('expected the name of a vehicle or object');
      return v.value;
    }
  }
}

function describe(v: Value): string {
  return v.kind === 'ident' || v.kind === 'string' ? `'${v.value}'` : `a ${v.kind}`;
}

function suggest(word: string, options: readonly string[]): string {
  let best = '', bestD = Infinity;
  for (const o of options) {
    const d = levenshtein(word, o);
    if (d < bestD) { bestD = d; best = o; }
  }
  if (best && bestD <= Math.max(2, word.length / 3)) return ` (did you mean '${best}'?)`;
  // A shortened name ('rain' for 'rain_intensity'): suggest the property it starts or is part of.
  const part = word.length >= 3 ? options.find((o) => o.startsWith(word)) ?? options.find((o) => o.includes(word)) : undefined;
  return part ? ` (did you mean '${part}'?)` : '';
}

function levenshtein(a: string, b: string): number {
  const d = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    let prev = d[0];
    d[0] = i;
    for (let j = 1; j <= b.length; j++) {
      const tmp = d[j];
      d[j] = Math.min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] === b[j - 1] ? 0 : 1));
      prev = tmp;
    }
  }
  return d[b.length];
}
