// Procedural audio: every sound is synthesised from noise and oscillators, driven by the
// same frame state as the picture (no audio files).
import type { Vec3 } from '../core/math.ts';
import type { SceneDesc } from '../psl/compile.ts';
import type { FrameState } from '../timeline/evaluate.ts';

interface Voice { pan: PannerNode; gain: GainNode; oscs: OscillatorNode[]; filter: BiquadFilterNode; }

export class AudioEngine {
  readonly ctx = new AudioContext();
  readonly output: GainNode;
  readonly recordTap: MediaStreamAudioDestinationNode;
  private rain: GainNode;
  private wind: GainNode;
  private windFilter: BiquadFilterNode;
  private traffic: GainNode;
  private reverbSend: GainNode;
  private voices = new Map<string, Voice>();

  constructor() {
    const c = this.ctx;
    this.output = c.createGain();
    this.output.connect(c.destination);
    this.recordTap = c.createMediaStreamDestination();
    this.output.connect(this.recordTap);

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
    for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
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
      last = (last + 0.02 * (Math.random() * 2 - 1)) / 1.02;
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
      for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / len, decay);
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

  update(scene: SceneDesc, frame: FrameState, enabled: boolean): void {
    const c = this.ctx, now = c.currentTime, a = scene.audio, env = scene.environment;
    const smooth = (p: AudioParam, v: number) => p.setTargetAtTime(v, now, 0.08);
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
      L.positionX.value = eye[0]; L.positionY.value = eye[1]; L.positionZ.value = eye[2];
      L.forwardX.value = f[0] / fl; L.forwardY.value = f[1] / fl; L.forwardZ.value = f[2] / fl;
      L.upX.value = 0; L.upY.value = 1; L.upZ.value = 0;
    }
    for (const s of frame.sources) {
      const v = this.voice(s.name, a.spatial);
      v.pan.positionX.value = s.pos[0]; v.pan.positionY.value = s.pos[1] + 0.5; v.pan.positionZ.value = s.pos[2];
      const f0 = 32 + s.speed * 0.9;
      smooth(v.oscs[0].frequency, f0);
      smooth(v.oscs[1].frequency, f0 * 0.5);
      smooth(v.filter.frequency, 300 + s.speed * 8);
      smooth(v.gain.gain, a.engine === 'procedural' ? 0.18 : 0);
    }
    for (const [name, v] of this.voices) if (!frame.sources.some((s) => s.name === name)) smooth(v.gain.gain, 0);
  }
}
