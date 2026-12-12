// Procedural audio: every sound is synthesised from noise and oscillators, driven by the
// same frame state as the picture (no audio files). The same engine drives the live preview
// (AudioContext) and the offline render for export (OfflineAudioContext): every parameter
// change is scheduled at an explicit time, and the noise comes from a seeded generator, so
// an export sounds the same every time.
import type { Vec3 } from '../core/math.ts';
import type { SceneDesc } from '../psl/compile.ts';
import type { FrameState } from '../timeline/evaluate.ts';
import { evaluate } from '../timeline/evaluate.ts';
import { mulberry32 } from '../core/rng.ts';

interface Voice { pan: PannerNode; gain: GainNode; oscs: OscillatorNode[]; filter: BiquadFilterNode; }

export class AudioEngine {
  readonly ctx: BaseAudioContext;
  readonly output: GainNode;
  private rand: () => number;
  private rain: GainNode;
  private wind: GainNode;
  private windFilter: BiquadFilterNode;
  private traffic: GainNode;
  private reverbSend: GainNode;
  private voices = new Map<string, Voice>();

  constructor(ctx: BaseAudioContext = new AudioContext(), seed = 1) {
    const c = (this.ctx = ctx);
    this.rand = mulberry32(seed);
    this.output = c.createGain();
    this.output.gain.value = 0;
    this.output.connect(c.destination);

    // Shared reverb: a convolver fed with a synthesised, exponentially decaying impulse.
    const reverb = c.createConvolver();
    reverb.buffer = this.impulse(2.4, 3);
    this.reverbSend = c.createGain();
    this.reverbSend.connect(reverb).connect(this.output);

    const noise = this.noiseSource();
    // Rain: band-limited white noise.
    this.rain = c.createGain();
    noise.connect(this.filter('highpass', 500)).connect(this.filter('lowpass', 9000)).connect(this.rain).connect(this.output);
    // Wind: band-pass noise with a slowly wandering centre frequency.
    this.windFilter = this.filter('bandpass', 400, 1.2);
    this.wind = c.createGain();
    noise.connect(this.windFilter).connect(this.wind).connect(this.output);
    // Distant traffic: low rumble.
    this.traffic = c.createGain();
    this.brownSource().connect(this.filter('lowpass', 180)).connect(this.traffic).connect(this.output);
    for (const g of [this.rain, this.wind, this.traffic]) g.gain.value = 0;
  }

  private filter(type: BiquadFilterType, freq: number, q = 0.7): BiquadFilterNode {
    const f = this.ctx.createBiquadFilter();
    f.type = type;
    f.frequency.value = freq;
    f.Q.value = q;
    return f;
  }

  private noiseSource(): AudioBufferSourceNode {
    const b = this.ctx.createBuffer(1, this.ctx.sampleRate * 2, this.ctx.sampleRate);
    const d = b.getChannelData(0);
    for (let i = 0; i < d.length; i++) d[i] = this.rand() * 2 - 1;
    const s = this.ctx.createBufferSource();
    s.buffer = b;
    s.loop = true;
    s.start();
    return s;
  }

  private brownSource(): AudioBufferSourceNode {
    const b = this.ctx.createBuffer(1, this.ctx.sampleRate * 4, this.ctx.sampleRate);
    const d = b.getChannelData(0);
    let last = 0;
    for (let i = 0; i < d.length; i++) {
      last = (last + 0.02 * (this.rand() * 2 - 1)) / 1.02;
      d[i] = last * 3.5;
    }
    const s = this.ctx.createBufferSource();
    s.buffer = b;
    s.loop = true;
    s.start();
    return s;
  }

  private impulse(seconds: number, decay: number): AudioBuffer {
    const len = Math.floor(this.ctx.sampleRate * seconds);
    const b = this.ctx.createBuffer(2, len, this.ctx.sampleRate);
    for (let ch = 0; ch < 2; ch++) {
      const d = b.getChannelData(ch);
      for (let i = 0; i < len; i++) d[i] = (this.rand() * 2 - 1) * Math.pow(1 - i / len, decay);
    }
    return b;
  }

  /** Engine voice: harmonic synthesis (saw + sub square), pitch follows speed. */
  private voice(name: string, spatial: boolean): Voice {
    let v = this.voices.get(name);
    if (v) return v;
    const c = this.ctx;
    const pan = c.createPanner();
    pan.panningModel = spatial ? 'HRTF' : 'equalpower';
    pan.distanceModel = 'inverse';
    pan.refDistance = 6;
    pan.rolloffFactor = 1.4;
    const filter = this.filter('lowpass', 700, 2);
    const gain = c.createGain();
    gain.gain.value = 0;
    const oscs = (['sawtooth', 'square'] as OscillatorType[]).map((type) => {
      const o = c.createOscillator();
      o.type = type;
      o.connect(filter);
      o.start();
      return o;
    });
    filter.connect(gain).connect(pan);
    pan.connect(this.output);
    pan.connect(this.reverbSend);
    v = { pan, gain, oscs, filter };
    this.voices.set(name, v);
    return v;
  }

  /** Schedule the sound for one frame state at context time `now` (default: right now). */
  update(base: SceneDesc, frame: FrameState, enabled: boolean, now = this.ctx.currentTime): void {
    const scene = frame.scene ?? base; // keyframed rain, wind or volume follow the timeline
    const c = this.ctx, a = scene.audio, env = scene.environment;
    const smooth = (p: AudioParam, v: number) => p.setTargetAtTime(v, now, 0.08);
    const set = (p: AudioParam, v: number) => p.setValueAtTime(v, now);
    smooth(this.output.gain, enabled ? a.volume : 0);
    smooth(this.rain.gain, a.rain === 'procedural' && env.weather === 'rain' ? 0.35 * env.rain_intensity : 0);
    smooth(this.wind.gain, a.wind === 'procedural' ? 0.25 * env.wind : 0);
    smooth(this.windFilter.frequency, 250 + 500 * env.wind * (0.6 + 0.4 * Math.sin(frame.t * 0.37)));
    smooth(this.traffic.gain, a.traffic === 'procedural' && scene.world.type === 'procedural_city' ? 0.25 * scene.world.density : 0);
    smooth(this.reverbSend.gain, a.reverb === 'environment' ? (scene.world.type === 'procedural_city' ? 0.25 : 0.08) : 0);

    // Listener follows the camera.
    const { eye, target } = frame.camera;
    const L = c.listener;
    const f: Vec3 = [target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]];
    const fl = Math.hypot(...f) || 1;
    if (L.positionX) {
      set(L.positionX, eye[0]); set(L.positionY, eye[1]); set(L.positionZ, eye[2]);
      set(L.forwardX, f[0] / fl); set(L.forwardY, f[1] / fl); set(L.forwardZ, f[2] / fl);
      set(L.upX, 0); set(L.upY, 1); set(L.upZ, 0);
    }
    for (const s of frame.sources) {
      const v = this.voice(s.name, a.spatial);
      set(v.pan.positionX, s.pos[0]); set(v.pan.positionY, s.pos[1] + 0.5); set(v.pan.positionZ, s.pos[2]);
      const f0 = 32 + s.speed * 0.9;
      smooth(v.oscs[0].frequency, f0);
      smooth(v.oscs[1].frequency, f0 * 0.5);
      smooth(v.filter.frequency, 300 + s.speed * 8);
      smooth(v.gain.gain, a.engine === 'procedural' ? 0.18 : 0);
    }
    for (const [name, v] of this.voices) if (!frame.sources.some((s) => s.name === name)) smooth(v.gain.gain, 0);
  }
}

/** Control rate of the offline render: parameter updates per second of film. */
const OFFLINE_RATE = 50;

/**
 * Render the whole soundtrack offline, faster than real time and sample-exact with the
 * picture: the scene is evaluated at fixed steps and each step is scheduled in advance.
 */
export async function renderSoundtrack(scene: SceneDesc, sampleRate = 48000, channels = 2): Promise<AudioBuffer> {
  const ctx = new OfflineAudioContext(channels, Math.ceil(scene.duration * sampleRate), sampleRate);
  const engine = new AudioEngine(ctx, scene.seed);
  const steps = Math.ceil(scene.duration * OFFLINE_RATE);
  for (let i = 0; i <= steps; i++) {
    const t = Math.min(i / OFFLINE_RATE, scene.duration);
    engine.update(scene, evaluate(scene, t), true, t);
  }
  return ctx.startRendering();
}
