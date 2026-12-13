// PCE Studio: PSL editor + live WebGPU preview + timeline + procedural audio + export.
import { AudioEngine, renderSoundtrack } from '../audio/engine.ts';
import { encodeWAV } from '../audio/wav.ts';
import { exportFilm, type Container } from '../export/film.ts';
import { fileStem, filmSnippet, pageHTML } from '../openfilm/html.ts';
import { setupAIPanel } from './ai-panel.ts';
import type { Block, Diagnostic } from '../psl/ast.ts';
import { compile, compileBlocks, STYLES, type SceneDesc, type Style } from '../psl/compile.ts';
import { applyPatch } from '../psl/merge.ts';
import { parse } from '../psl/parser.ts';
import { printDocument } from '../psl/printer.ts';
import { Renderer, type LodMode } from '../render/renderer.ts';
import type { Animations } from '../timeline/animate.ts';
import { evaluate, shutterHalf } from '../timeline/evaluate.ts';
import { buildWorld, streamChunks, type World } from '../world/generate.ts';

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
let world: World = { statics: [], terrain: null, stream: null };
let worldKey = '';
let t = 0;
let playing = true;
let audio: AudioEngine | null = null;
let audioOn = false;
let exporting: AbortController | null = null;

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
    world = buildWorld(next);
    worldKey = key;
    const terrain = world.terrain ? `, terrain ${world.terrain.n}² (${world.terrain.buildMs.toFixed(0)} ms)` : '';
    statusEl.textContent = `world regenerated: ${world.statics.length} objects${terrain} in ${(performance.now() - t0).toFixed(1)} ms`;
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
  const track = (segs: { from: number; to: number; label: string; color: string; text?: string }[]) => {
    const el = document.createElement('div');
    el.className = 'track';
    for (const s of segs) {
      const seg = document.createElement('div');
      seg.className = 'seg';
      seg.style.left = `${(s.from / D) * 100}%`;
      seg.style.width = `${(Math.max(0, Math.min(s.to, D) - s.from) / D) * 100}%`;
      seg.style.background = s.color;
      if (s.text) { seg.style.color = s.text; seg.style.paddingLeft = '10px'; }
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
  // Keyframed properties: one row each, a diamond per key (click to jump there).
  const anims: [string, Animations | undefined][] = [
    ['environment', scene.environment.anim], ['audio', scene.audio.anim],
    ...scene.vehicles.map((v) => [v.name, v.anim] as [string, Animations | undefined]),
    ...scene.objects.map((o) => [o.name, o.anim] as [string, Animations | undefined]),
    ...scene.cameras.map((c, i) => [`camera ${i + 1}`, c.anim] as [string, Animations | undefined]),
  ];
  for (const [owner, anim] of anims) {
    for (const tr of Object.values(anim ?? {})) {
      track([{ from: 0, to: D, label: `${owner}.${tr.prop} · ${tr.keys.length} keys · ${tr.curve}`, color: 'rgba(200,140,255,0.22)', text: '#d9c8ef' }]);
      const row = tracks.querySelectorAll('.track');
      const el = row[row.length - 1] as HTMLElement;
      for (const k of tr.keys) {
        const d = document.createElement('div');
        d.className = 'key';
        d.style.left = `${(Math.min(k.t, D) / D) * 100}%`;
        d.title = `${k.t.toFixed(2)} s${k.curve ? ' · ' + k.curve : ''}`;
        d.onclick = () => { t = k.t; };
        el.append(d);
      }
    }
  }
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
  audio ??= new AudioEngine(new AudioContext(), scene?.seed ?? 1);
  await (audio.ctx as AudioContext).resume();
  audioOn = !audioOn;
  audioBtn.textContent = audioOn ? 'Mute sound' : 'Enable sound';
};

// Cinematic Export: frame-exact, rendered offline by a headless renderer on its own GPU
// device, so a lost preview canvas cannot break a long render. The preview pauses meanwhile.
let liveRenderer: Renderer | null = null;

exportBtn.onclick = async () => {
  if (!scene || exporting || !liveRenderer) return;
  const [width, height] = $<HTMLSelectElement>('exRes').value.split('x').map(Number);
  const fps = +$<HTMLSelectElement>('exFps').value;
  const format = $<HTMLSelectElement>('exFormat').value as Container;
  const style = (styleSel.value || scene.style) as Style;
  const lodMode: LodMode = lodSel.value === 'scene' || lodSel.value === 'adaptive' ? scene.quality : +lodSel.value;
  const bar = $<HTMLProgressElement>('exProgress');
  const status = $('exStatus');
  const cancel = $<HTMLButtonElement>('exCancel');
  const film = scene, filmWorld = world;
  exporting = new AbortController();
  exportBtn.disabled = true;
  cancel.disabled = false;
  cancel.onclick = () => exporting?.abort();
  bar.hidden = false;
  bar.value = 0;
  const t0 = performance.now();
  let exportRenderer: Renderer | null = null;
  try {
    exportRenderer = await Renderer.create(null);
    const r = await exportFilm(exportRenderer, film, filmWorld, {
      format, width, height, fps, style, lodMode, audio: $<HTMLInputElement>('exAudio').checked, signal: exporting.signal,
      onProgress: (p) => {
        bar.value = p.phase === 'frames' ? p.frame / p.frames : p.phase === 'mux' ? 1 : 0;
        const el = (performance.now() - t0) / 1000;
        status.textContent = p.phase === 'sound' ? 'рендер звука…'
          : p.phase === 'mux' ? 'сборка файла…'
          : `кадр ${p.frame} / ${p.frames} · ${(p.frame / el).toFixed(1)} кадр/с`;
      },
    });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(r.blob);
    a.download = `${film.name.replace(/\W+/g, '_') || 'film'}_${height}p${fps}.${r.extension}`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 60_000);
    status.textContent = `готово: кадров ${r.frames}, ${r.seconds.toFixed(1)} с, ${(r.bytes / 1e6).toFixed(1)} МБ\n` +
      `${r.codec}${r.audioCodec ? ' + ' + r.audioCodec : ''} · ${((performance.now() - t0) / 1000).toFixed(1)} с на рендер`;
  } catch (e) {
    status.textContent = exporting?.signal.aborted ? 'экспорт отменён' : `ошибка: ${(e as Error).name}: ${(e as Error).message}`;
  } finally {
    exportRenderer?.destroy();
    exporting = null;
    exportBtn.disabled = false;
    cancel.disabled = true;
    bar.hidden = true;
  }
};

// OpenFilm clip: the scene as an OpenFilm page (one self-contained HTML file) plus its sound
// as WAV, to cut into a film in OpenFilm with titles, music and voice-over.
function download(name: string, blob: Blob) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 60_000);
}

$<HTMLButtonElement>('ofExport').onclick = async () => {
  const status = $('exStatus');
  const r = compile(code.value);
  if (!r.scene || r.diagnostics.some((d) => d.severity === 'error')) {
    status.textContent = 'OpenFilm: сначала исправьте ошибки в сцене';
    return;
  }
  const btn = $<HTMLButtonElement>('ofExport');
  btn.disabled = true;
  try {
    const res = await fetch(new URL('dist/openfilm.js', location.href));
    if (!res.ok) throw new Error('нет dist/openfilm.js: выполните npm run build');
    const stem = fileStem(r.scene.name);
    download(`${stem}.html`, new Blob([pageHTML({ psl: code.value, script: await res.text(), title: r.scene.name || stem })], { type: 'text/html' }));
    const withSound = $<HTMLInputElement>('exAudio').checked;
    if (withSound) {
      status.textContent = 'OpenFilm: рендер звука…';
      const buf = await renderSoundtrack(r.scene, 48000, 2);
      download(`${stem}.wav`, new Blob([encodeWAV(buf) as Uint8Array<ArrayBuffer>], { type: 'audio/wav' }));
    }
    status.textContent = `OpenFilm: ${stem}.html${withSound ? ` + ${stem}.wav` : ''}. Положите в папку проекта и добавьте в film.html:\n${filmSnippet(stem, 0, withSound)}`;
  } catch (e) {
    status.textContent = `OpenFilm: ошибка: ${(e as Error).message}`;
  } finally {
    btn.disabled = false;
  }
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
  liveRenderer = renderer;
  renderer.device.lost.then((info) => {
    statusEl.textContent = `GPU device lost: ${info.message}`;
  });
  let last = performance.now();
  let fps = 60;
  const frame = (now: number) => {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    fps = fps * 0.95 + (1 / Math.max(dt, 1e-4)) * 0.05;
    if (scene && !exporting) {
      if (playing) t += dt;
      if (t >= scene.duration) {
        t = 0;
      }
      const st = evaluate(scene, t);
      const style = (styleSel.value || scene.style) as Style;
      const lodMode: LodMode = lodSel.value === 'scene' ? scene.quality : lodSel.value === 'adaptive' ? 'adaptive' : +lodSel.value;
      // Preview motion blur: screen-space, from the camera at shutter open (30 fps, its shutter angle).
      const shutterFrom = st.camera.motionBlur ? evaluate(scene, Math.max(0, t - shutterHalf(st.camera, 30))).camera : undefined;
      // Streaming: a few new chunks per frame, nearest first (the rest come in the next frames).
      const streamed = streamChunks(world, st, lodMode, 4);
      const r = renderer.render(st, world, style, lodMode, { shutterFrom, chunks: streamed.chunks });
      renderer.feedFrameTime(dt * 1000);
      if (audio) audio.update(scene, st, audioOn);
      scrub.value = String(Math.round((t / scene.duration) * 1000));
      const ph = document.getElementById('playhead');
      if (ph) ph.style.left = `${(t / scene.duration) * 100}%`;
      $('time').textContent = `${fmt(t)} / ${fmt(scene.duration)}`;
      hud.textContent = `${style} · ${fps.toFixed(0)} fps`;
      stats.textContent =
        `objects    ${world.statics.length + st.dynamic.length + streamed.chunks.reduce((n, c) => n + c.objs.length, 0)}\n` +
        `drawn      ${r.instances}\n` +
        `culled     ${r.culled}\n` +
        `triangles  ${r.triangles.toLocaleString('en')}\n` +
        `draw calls ${r.drawCalls}\n` +
        `lights     ${r.lights}\n` +
        `shadow obj ${r.shadowCasters}\n` +
        `lod bias   ${r.lodBias.toFixed(2)}\n` +
        `post       ${r.post.join(', ') || '-'}\n` +
        (world.terrain ? `terrain    ${r.terrainPatches} patches\n` : '') +
        (world.stream ? `chunks     ${r.chunks} in view, ${world.stream.cached} cached${streamed.pending ? `, ${streamed.pending} loading` : ''}\n` : '') +
        `seed       ${scene.seed}`;
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

main();
