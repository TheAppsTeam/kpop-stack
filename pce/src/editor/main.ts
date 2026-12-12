// PCE Studio: PSL editor + live WebGPU preview + timeline + procedural audio + export.
import { AudioEngine } from '../audio/engine.ts';
import { setupAIPanel } from './ai-panel.ts';
import type { Block, Diagnostic } from '../psl/ast.ts';
import { compile, compileBlocks, STYLES, type SceneDesc, type Style } from '../psl/compile.ts';
import { applyPatch } from '../psl/merge.ts';
import { parse } from '../psl/parser.ts';
import { printDocument } from '../psl/printer.ts';
import { Renderer, type LodMode } from '../render/renderer.ts';
import { evaluate } from '../timeline/evaluate.ts';
import { buildWorld } from '../world/generate.ts';
import type { Obj } from '../world/object.ts';

const DEFAULT_PSL = `scene("Night City") {
    seed: 84721
    duration: 30
    style: cinematic
    quality: adaptive
    world {
        type: procedural_city
        area: 4000
        buildings: 1200
        architecture: modern
        density: 0.85
    }
    environment {
        time: 23:30
        weather: rain
        rain_intensity: 0.75
        fog: 0.12
        wind: 0.3
    }
    vehicle("hero_car") {
        generator: sedan
        color: black
        material: metallic
        speed: 45
        follow: main_road
    }
    camera {
        lens: 35mm
        movement: crane_down
        target: hero_car
        start: 0
        end: 30
        depth_of_field: true
        motion_blur: true
    }
    audio {
        rain: procedural
        traffic: procedural
        engine: procedural
        spatial: true
        reverb: environment
    }
}
`;

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const code = $<HTMLTextAreaElement>('code');
const patch = $<HTMLTextAreaElement>('patch');
const diagList = $<HTMLUListElement>('diags');
const statusEl = $('status');
const hud = $('hud');
const stats = $('stats');
const scrub = $<HTMLInputElement>('scrub');
const styleSel = $<HTMLSelectElement>('style');
const lodSel = $<HTMLSelectElement>('lod');
const playBtn = $<HTMLButtonElement>('play');
const audioBtn = $<HTMLButtonElement>('audio');
const exportBtn = $<HTMLButtonElement>('export');

for (const s of STYLES) styleSel.add(new Option(s, s));

let scene: SceneDesc | null = null;
let blocks: Block[] = [];
let statics: Obj[] = [];
let worldKey = '';
let t = 0;
let playing = true;
let audio: AudioEngine | null = null;
let audioOn = false;
let recorder: MediaRecorder | null = null;

function showDiagnostics(diags: Diagnostic[]) {
  diagList.replaceChildren(
    ...diags.map((d) => {
      const li = document.createElement('li');
      li.className = d.severity;
      li.textContent = `${d.line}:${d.col} ${d.severity}: ${d.message}`;
      li.onclick = () => {
        const lines = code.value.split('\n');
        const start = lines.slice(0, d.line - 1).reduce((n, l) => n + l.length + 1, 0) + d.col - 1;
        code.focus();
        code.setSelectionRange(start, start + (lines[d.line - 1]?.length ?? 0) - d.col + 1);
      };
      return li;
    }),
  );
}

/** Incremental update: the world is regenerated only when world-shaping fields change. */
function load(next: SceneDesc) {
  const key = JSON.stringify([next.seed, next.world, next.objects]);
  if (key !== worldKey) {
    const t0 = performance.now();
    statics = buildWorld(next);
    worldKey = key;
    statusEl.textContent = `world regenerated: ${statics.length} objects in ${(performance.now() - t0).toFixed(1)} ms`;
  } else {
    statusEl.textContent = 'parameters updated (no regeneration)';
  }
  scene = next;
  t = Math.min(t, scene.duration);
  $('title').textContent = `${scene.name}.pce`;
  drawTracks();
}

function recompile() {
  const r = compile(code.value);
  showDiagnostics(r.diagnostics);
  if (r.scene) {
    blocks = r.blocks;
    load(r.scene);
  } else {
    statusEl.textContent = 'errors: showing last valid scene';
  }
}

let timer = 0;
code.addEventListener('input', () => {
  clearTimeout(timer);
  timer = window.setTimeout(recompile, 250);
});

$('applyPatch').onclick = () => {
  const p = parse(patch.value);
  if (p.diagnostics.length) return showDiagnostics(p.diagnostics);
  const merged = applyPatch(blocks, p.blocks);
  const diags: Diagnostic[] = [];
  if (!compileBlocks(merged, diags)) return showDiagnostics(diags);
  code.value = printDocument(merged);
  recompile();
};

function drawTracks() {
  if (!scene) return;
  const tracks = $('tracks');
  tracks.querySelectorAll('.track').forEach((e) => e.remove());
  const D = scene.duration;
  const track = (segs: { from: number; to: number; label: string; color: string }[]) => {
    const el = document.createElement('div');
    el.className = 'track';
    for (const s of segs) {
      const seg = document.createElement('div');
      seg.className = 'seg';
      seg.style.left = `${(s.from / D) * 100}%`;
      seg.style.width = `${(Math.max(0, Math.min(s.to, D) - s.from) / D) * 100}%`;
      seg.style.background = s.color;
      seg.textContent = s.label;
      el.append(seg);
    }
    tracks.insertBefore(el, scrub);
  };
  const cams = scene.cameras.length ? scene.cameras : [{ start: 0, end: D, movement: 'orbit', lens: 35, target: null }];
  track(cams.map((c, i) => ({ from: c.start, to: i + 1 < cams.length ? cams[i + 1].start : c.end, label: `camera · ${c.movement} · ${c.lens}mm${c.target ? ' → ' + c.target : ''}`, color: '#6aa8ff' })));
  const e = scene.environment;
  track([{ from: 0, to: D, label: `environment · ${e.weather} · ${String(Math.floor(e.time)).padStart(2, '0')}:${String(Math.round((e.time % 1) * 60)).padStart(2, '0')}`, color: '#9fd18b' }]);
  for (const v of scene.vehicles) track([{ from: 0, to: D, label: `${v.name} · ${v.generator} · ${v.speed} km/h`, color: '#f2c14e' }]);
  if (!tracks.querySelector('#playhead')) {
    const ph = document.createElement('div');
    ph.id = 'playhead';
    tracks.append(ph);
  }
}

const fmt = (s: number) => `${String(Math.floor(s / 60)).padStart(2, '0')}:${(s % 60).toFixed(1).padStart(4, '0')}`;

playBtn.onclick = () => {
  playing = !playing;
  playBtn.textContent = playing ? 'Pause' : 'Play';
};
scrub.oninput = () => {
  if (scene) t = (+scrub.value / 1000) * scene.duration;
};
audioBtn.onclick = async () => {
  audio ??= new AudioEngine();
  await audio.ctx.resume();
  audioOn = !audioOn;
  audioBtn.textContent = audioOn ? 'Mute sound' : 'Enable sound';
};

// Real-time export through MediaRecorder. Deterministic offline export (WebCodecs + muxer,
// frames rendered slower than real time) is planned: see docs/ROADMAP.md.
exportBtn.onclick = async () => {
  if (!scene || recorder) return;
  const canvas = $<HTMLCanvasElement>('view');
  const stream = canvas.captureStream(30);
  if (audio && audioOn) for (const tr of audio.recordTap.stream.getAudioTracks()) stream.addTrack(tr);
  const mime = ['video/webm;codecs=vp9,opus', 'video/webm;codecs=vp8,opus', 'video/webm'].find((m) => MediaRecorder.isTypeSupported(m));
  const chunks: Blob[] = [];
  recorder = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 12_000_000 });
  recorder.ondataavailable = (e) => chunks.push(e.data);
  recorder.onstop = () => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob(chunks, { type: 'video/webm' }));
    a.download = `${scene!.name.replace(/\W+/g, '_')}.webm`;
    a.click();
    recorder = null;
    exportBtn.textContent = 'Export WebM';
  };
  t = 0;
  playing = true;
  playBtn.textContent = 'Pause';
  exportBtn.textContent = 'Recording…';
  recorder.start();
};

async function main() {
  code.value = DEFAULT_PSL;
  recompile();
  setupAIPanel({
    getPSL: () => code.value,
    setPSL: (psl) => {
      code.value = psl;
      recompile();
    },
  });
  let renderer: Renderer;
  try {
    renderer = await Renderer.create($<HTMLCanvasElement>('view'));
  } catch (e) {
    const f = $('fatal');
    f.style.display = 'flex';
    f.textContent = `${(e as Error).message} Use a browser with WebGPU (Chrome/Edge 113+, Safari 26+, Firefox 141+ on Windows).`;
    return;
  }
  renderer.device.lost.then((info) => {
    statusEl.textContent = `GPU device lost: ${info.message}`;
  });
  let last = performance.now();
  let fps = 60;
  const frame = (now: number) => {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    fps = fps * 0.95 + (1 / Math.max(dt, 1e-4)) * 0.05;
    if (scene) {
      if (playing) t += dt;
      if (t >= scene.duration) {
        if (recorder) recorder.stop();
        t = recorder ? scene.duration : 0;
      }
      const st = evaluate(scene, t);
      const style = (styleSel.value || scene.style) as Style;
      const lodMode: LodMode = lodSel.value === 'scene' ? scene.quality : lodSel.value === 'adaptive' ? 'adaptive' : +lodSel.value;
      const r = renderer.render(st, statics, style, lodMode);
      renderer.feedFrameTime(dt * 1000);
      if (audio) audio.update(scene, st, audioOn);
      scrub.value = String(Math.round((t / scene.duration) * 1000));
      const ph = document.getElementById('playhead');
      if (ph) ph.style.left = `${(t / scene.duration) * 100}%`;
      $('time').textContent = `${fmt(t)} / ${fmt(scene.duration)}`;
      hud.textContent = `${style} · ${fps.toFixed(0)} fps`;
      stats.textContent =
        `objects    ${statics.length + st.dynamic.length}\n` +
        `drawn      ${r.instances}\n` +
        `culled     ${r.culled}\n` +
        `triangles  ${r.triangles.toLocaleString('en')}\n` +
        `draw calls ${r.drawCalls}\n` +
        `lights     ${r.lights}\n` +
        `shadow obj ${r.shadowCasters}\n` +
        `lod bias   ${r.lodBias.toFixed(2)}\n` +
        `seed       ${scene.seed}`;
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

main();
