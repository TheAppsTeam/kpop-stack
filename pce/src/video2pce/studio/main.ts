// Video2PCE Studio: open a video, compile it into a program, edit the program (clips, styles,
// objects, montage rules, code), export a film. The right pane is drawn from the program alone.
import { applyDSLPatch, programFromDSL, programToDSL } from '../dsl.ts';
import { drawCaption, exportProgram } from '../export.ts';
import { toRGBA } from '../image.ts';
import { clipDuration, newId, type Program, programDuration, programToJSON, type TrackEdit } from '../ir.ts';
import { renderProgram, type FrameInfo } from '../render.ts';
import { applyFix, audit, type Finding, RULES } from '../sokolov.ts';
import { CLIP_STYLES, renderStyled, STYLES, styleById } from '../styles.ts';
import {
  clipStart, duplicate, joinNext, locate, move, remove, setEdits, setSpeed, setTrackEdit, splitAt, trim,
} from '../timeline.ts';
import { decodeSound, FrameGrabber, loadVideo, type VideoInfo } from './media.ts';
import type { CompileSettings, FromWorker, ToWorker } from './protocol.ts';
import { STYLE_RU, styleName } from './ru.ts';
import { readProgram, vaultDelete, vaultList, vaultSave } from './vault.ts';

const $ = <T extends HTMLElement = HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`#${id} is missing`);
  return el as T;
};
const h = <K extends keyof HTMLElementTagNameMap>(tag: K, props: Partial<HTMLElementTagNameMap[K]> & { className?: string } = {}, ...children: (Node | string)[]): HTMLElementTagNameMap[K] => {
  const el = document.createElement(tag);
  Object.assign(el, props);
  for (const c of children) el.append(c);
  return el;
};
const f2 = (v: number) => v.toFixed(2);
const sec = (v: number) => `${v.toFixed(2)} с`;

// ------------------------------------------------------------------------------------ state

interface Source { name: string; url: string; blob: Blob; info: VideoInfo; grabber: FrameGrabber }

let source: Source | null = null;
let program: Program | null = null;
const undoStack: Program[] = [], redoStack: Program[] = [];
let gestureBase: Program | null = null;
let sel = 0;
let t = 0;
let playing = false;
let lastWall = 0;
let vaultId: string | null = null;
let compiling = false;
let lastInfo: FrameInfo | null = null;
let lastPreview = { w: 1, h: 1 };
let wipe = 0.5;
let drawnKey = '';
let drawCount = 0;

const PRESETS: Record<string, Partial<CompileSettings>> = {
  draft: { fps: 4, workHeight: 144, keysPerSecond: 2, maxKeys: 8, plateSplats: 300, plateIters: 10, objectSplats: 24, objectIters: 6 },
  standard: {},
  quality: { fps: 8, workHeight: 270, keysPerSecond: 5, maxKeys: 20, plateSplats: 1400, plateIters: 40, objectSplats: 80, objectIters: 20 },
};

const srcVideo = $<HTMLVideoElement>('srcVideo');
const progCanvas = $<HTMLCanvasElement>('progCanvas');
const pctx = progCanvas.getContext('2d')!;
const off = document.createElement('canvas');
const octx = off.getContext('2d', { willReadFrequently: true })!;
const off2 = document.createElement('canvas');
const o2ctx = off2.getContext('2d', { willReadFrequently: true })!;
// A second, hidden element reads frames for the compiler, so watching does not disturb it.
const anaVideo = h('video', { muted: true, playsInline: true });
anaVideo.style.cssText = 'position:fixed;left:0;top:0;width:2px;height:2px;opacity:0;pointer-events:none';
document.body.append(anaVideo);

const status = (msg: string, kind: 'info' | 'error' = 'info') => {
  const el = $('status');
  el.textContent = msg;
  el.style.color = kind === 'error' ? 'var(--err)' : '';
  el.title = msg;
};
const fail = (e: unknown) => {
  console.error(e);
  status(`Ошибка: ${e instanceof Error ? e.message : String(e)}`, 'error');
};
const guard = <A extends unknown[]>(f: (...a: A) => unknown) => (...a: A) => { try { const r = f(...a); if (r instanceof Promise) r.catch(fail); } catch (e) { fail(e); } };

// ----------------------------------------------------------------------------------- worker

const worker = new Worker(new URL('./video2pce-worker.js', import.meta.url), { type: 'module' });
const toWorker = (m: ToWorker, transfer: Transferable[] = []) => worker.postMessage(m, transfer);
const progress = $<HTMLProgressElement>('progress');

worker.onmessage = (ev: MessageEvent<FromWorker>) => {
  const m = ev.data;
  switch (m.type) {
    case 'frame': {
      if (!source) { toWorker({ type: 'frame', req: m.req, data: null, error: 'no video' }); break; }
      source.grabber.grab(m.t, m.w, m.h).then(
        (data) => toWorker({ type: 'frame', req: m.req, data }, [data.buffer]),
        (e: Error) => toWorker({ type: 'frame', req: m.req, data: null, error: e.message }),
      );
      break;
    }
    case 'progress': {
      const p = m.p;
      const base = p.stage === 'scan' ? 0 : p.stage === 'cuts' ? 0.35 : p.stage === 'shot' ? 0.4 : 1;
      const span = p.stage === 'scan' ? 0.35 : p.stage === 'cuts' ? 0.05 : p.stage === 'shot' ? 0.6 : 0;
      progress.value = base + span * (p.total ? p.done / p.total : 0);
      status(STAGE[p.stage] + (p.stage === 'shot' ? ` ${Math.min(p.done + 1, p.total)}/${p.total}` : p.stage === 'scan' ? ` ${Math.round((100 * p.done) / Math.max(1, p.total))} %` : ''));
      break;
    }
    case 'done': {
      setCompiling(false);
      vaultId = null;
      setProgram(m.program, true);
      const objs = m.program.shots.reduce((s, x) => s + x.tracks.length, 0);
      const fid = m.program.shots.map((s) => s.fidelity?.psnr).filter((v): v is number => v !== undefined);
      status(`Готово за ${m.seconds.toFixed(1)} с: планов ${m.program.shots.length}, объектов ${objs}${fid.length ? `, PSNR ${f2(Math.min(...fid))}–${f2(Math.max(...fid))} дБ` : ''}`);
      break;
    }
    case 'demo-progress':
      progress.value = m.done / m.total;
      status(`Демо-ролик: кадр ${m.done}/${m.total}`);
      break;
    case 'demo':
      setCompiling(false);
      openBlob(m.blob, 'Демо (синтетический ролик).webm').then(() => compile()).catch(fail);
      break;
    case 'error':
      setCompiling(false);
      if (m.name === 'AbortError') status('Отменено.');
      else status(`Ошибка компиляции: ${m.message}`, 'error');
      break;
  }
};
worker.onerror = (e) => { setCompiling(false); status(`Ошибка воркера: ${e.message}`, 'error'); };

const STAGE: Record<string, string> = { scan: 'Сканирование', cuts: 'Склейки', shot: 'План', done: 'Готово' };

function setCompiling(on: boolean) {
  compiling = on;
  progress.hidden = !on;
  if (on) progress.value = 0;
  $<HTMLButtonElement>('cancelBtn').disabled = !on;
  $<HTMLButtonElement>('compileBtn').disabled = on || !source;
  $<HTMLButtonElement>('demoBtn').disabled = on;
  $<HTMLButtonElement>('openBtn').disabled = on;
}

async function compile() {
  if (!source || compiling) return;
  setCompiling(true);
  status('Звук…');
  const pcm = await decodeSound(source.blob, 16000, 1);
  status('Сканирование…');
  const s = source.info;
  toWorker({
    type: 'compile',
    source: { name: source.name, duration: s.duration, width: s.width, height: s.height },
    audio: pcm ? { pcm: pcm[0], sampleRate: 16000 } : null,
    options: PRESETS[$<HTMLSelectElement>('preset').value] ?? {},
  });
}

// ----------------------------------------------------------------------------------- source

async function openBlob(blob: Blob, name: string) {
  if (source) URL.revokeObjectURL(source.url);
  const url = URL.createObjectURL(blob);
  const info = await loadVideo(anaVideo, url);
  await loadVideo(srcVideo, url);
  source = { name, url, blob, info, grabber: new FrameGrabber(anaVideo) };
  $('fileName').textContent = name;
  $('fileName').title = `${name} · ${info.width}×${info.height} · ${sec(info.duration)}`;
  $('srcEmpty').hidden = true;
  $<HTMLButtonElement>('compileBtn').disabled = compiling;
  // A program of another video stays, but its source is not this one.
  if (program && !matches(program, info)) { status('Открыто новое видео: скомпилируйте его.'); }
  else status(`${info.width}×${info.height}, ${sec(info.duration)}. Нажмите «Компилировать».`);
  t = 0;
  updateTransport();
  drawnKey = '';
}

const matches = (p: Program, info: VideoInfo) => Math.abs(p.source.duration - info.duration) < 0.05 && p.source.width === info.width && p.source.height === info.height;
const sourceOfProgram = () => (source && program && matches(program, source.info) ? source : null);

// ---------------------------------------------------------------------------------- program

function setProgram(p: Program, reset: boolean) {
  if (reset) { undoStack.length = 0; redoStack.length = 0; sel = 0; t = 0; }
  program = p;
  gestureBase = null;
  sel = Math.max(0, Math.min(sel, p.clips.length - 1));
  onProgramChanged(true);
}

/** Replace the program by an edited one, as one undoable step. */
function commit(p: Program | null) {
  if (!p || !program || p === program) return;
  undoStack.push(gestureBase ?? program);
  if (undoStack.length > 200) undoStack.shift();
  redoStack.length = 0;
  gestureBase = null;
  program = p;
  onProgramChanged(true);
}

/** A live change during a gesture (a slider drag): one undo step when the gesture ends. */
function live(p: Program | null) {
  if (!p || !program) return;
  if (!gestureBase) gestureBase = program;
  program = p;
  onProgramChanged(false);
}
function endGesture() {
  if (!gestureBase || !program) return;
  if (gestureBase !== program) { undoStack.push(gestureBase); redoStack.length = 0; }
  gestureBase = null;
  onProgramChanged(true);
}

function undo() {
  const p = undoStack.pop();
  if (!p || !program) return;
  redoStack.push(program);
  program = p;
  onProgramChanged(true);
}
function redo() {
  const p = redoStack.pop();
  if (!p || !program) return;
  undoStack.push(program);
  program = p;
  onProgramChanged(true);
}

function onProgramChanged(full: boolean) {
  drawnKey = '';
  if (!program) return;
  sel = Math.max(0, Math.min(sel, program.clips.length - 1));
  t = Math.min(t, programDuration(program));
  $('progEmpty').hidden = true;
  updateTransport();
  updateClipEditor();
  if (full) {
    buildStrip();
    updateObjects();
    updateAudit();
    updateCode();
    updateShot();
  } else {
    updateStripMeta();
  }
  $<HTMLButtonElement>('undoBtn').disabled = !undoStack.length && !gestureBase;
  $<HTMLButtonElement>('redoBtn').disabled = !redoStack.length;
  for (const id of ['exportBtn', 'saveJson', 'savePsl', 'vaultSave']) $<HTMLButtonElement>(id).disabled = false;
  const d = programDuration(program);
  $('summary').textContent = `${program.clips.length} клип. · ${sec(d)} · планов ${program.shots.length}`;
}

// ------------------------------------------------------------------------------- rendering

function fitRect(cw: number, ch: number, aspect: number) {
  let w = cw, hh = cw / aspect;
  if (hh > ch) { hh = ch; w = ch * aspect; }
  return { x: (cw - w) / 2, y: (ch - hh) / 2, w, h: hh };
}

function draw() {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const cw = Math.max(1, Math.round(progCanvas.clientWidth * dpr)), ch = Math.max(1, Math.round(progCanvas.clientHeight * dpr));
  const compare = $<HTMLSelectElement>('compareSel').value;
  const view = $<HTMLSelectElement>('viewSel').value as 'final' | 'bg' | 'fg';
  const src = sourceOfProgram();
  const key = `${t.toFixed(4)}|${cw}x${ch}|${compare}|${view}|${wipe.toFixed(3)}|${playing}|${src ? srcVideo.currentTime.toFixed(3) : ''}`;
  if (key === drawnKey || !program) return;
  drawnKey = key;
  drawCount++;
  if (progCanvas.width !== cw || progCanvas.height !== ch) { progCanvas.width = cw; progCanvas.height = ch; }
  const aspect = program.aspect;
  const ph = playing ? 216 : 360, pw = Math.max(2, Math.round(ph * aspect));
  const r = renderStyled(program, Math.min(t, programDuration(program) - 1e-6), pw, ph, { view });
  lastInfo = r.info;
  lastPreview = { w: pw, h: ph };
  if (off.width !== pw || off.height !== ph) { off.width = pw; off.height = ph; }
  const rgba = toRGBA(r.img);
  if (compare === 'diff' && src && srcVideo.readyState >= 2) {
    if (off2.width !== pw || off2.height !== ph) { off2.width = pw; off2.height = ph; }
    o2ctx.drawImage(srcVideo, 0, 0, pw, ph);
    const s = o2ctx.getImageData(0, 0, pw, ph).data;
    for (let i = 0; i < rgba.length; i += 4) for (let c = 0; c < 3; c++) rgba[i + c] = Math.min(255, Math.abs(rgba[i + c] - s[i + c]) * 4);
  }
  octx.putImageData(new ImageData(rgba, pw, ph), 0, 0);
  const rect = fitRect(cw, ch, aspect);
  pctx.fillStyle = '#000';
  pctx.fillRect(0, 0, cw, ch);
  pctx.imageSmoothingEnabled = true;
  pctx.imageSmoothingQuality = 'high';
  pctx.drawImage(off, rect.x, rect.y, rect.w, rect.h);
  const wipeOn = compare === 'wipe' && !!src && srcVideo.readyState >= 2;
  if (wipeOn) {
    pctx.save();
    pctx.beginPath();
    pctx.rect(rect.x, rect.y, rect.w * wipe, rect.h);
    pctx.clip();
    pctx.drawImage(srcVideo, rect.x, rect.y, rect.w, rect.h);
    pctx.restore();
  }
  const bar = $('wipeBar');
  bar.style.display = wipeOn ? 'block' : 'none';
  if (wipeOn) bar.style.left = `${(rect.x + rect.w * wipe) / dpr}px`;
  const loc = locate(program, t);
  if (loc && view === 'final' && compare !== 'diff' && loc.clip.edits.caption) {
    pctx.save();
    pctx.translate(rect.x, rect.y);
    drawCaption(pctx, loc.clip.edits.caption, rect.w, rect.h, loc.u);
    pctx.restore();
  }
  $('progTag').textContent = `Программа${r.style.id !== 'program' ? ` · ${styleName(r.style.id)}` : ''}${compare === 'diff' ? ' · разница ×4' : ''}`;
}

function syncSource() {
  const src = sourceOfProgram();
  srcVideo.muted = !$<HTMLInputElement>('soundChk').checked;
  if (!program) {
    if (source && playing) { t = srcVideo.currentTime; if (srcVideo.ended) stop(); }
    return;
  }
  if (!src) { if (!srcVideo.paused) srcVideo.pause(); return; }
  const loc = locate(program, Math.min(t, programDuration(program) - 1e-6));
  if (!loc) return;
  const s = loc.s;
  if (playing) {
    const rate = Math.max(0.25, Math.min(4, loc.clip.speed));
    if (srcVideo.playbackRate !== rate) srcVideo.playbackRate = rate;
    if (lastSyncClip !== loc.index || Math.abs(srcVideo.currentTime - s) > 0.25) { if (!srcVideo.seeking) srcVideo.currentTime = s; lastSyncClip = loc.index; }
    if (srcVideo.paused) srcVideo.play().catch(() => undefined);
  } else {
    if (!srcVideo.paused) srcVideo.pause();
    if (Math.abs(srcVideo.currentTime - s) > 1 / 120 && !srcVideo.seeking) srcVideo.currentTime = s;
  }
}
let lastSyncClip = -1;

function frame(now: number) {
  if (playing) {
    const dur = program ? programDuration(program) : source?.info.duration ?? 0;
    if (program) t += (now - lastWall) / 1000;
    lastWall = now;
    if (t >= dur) { t = dur; stop(); }
    updateTransport();
  }
  try { syncSource(); draw(); } catch (e) { fail(e); stop(); }
  requestAnimationFrame(frame);
}

function play() {
  if (!program && !source) return;
  const dur = program ? programDuration(program) : source!.info.duration;
  if (t >= dur - 1e-3) t = 0;
  playing = true;
  lastWall = performance.now();
  lastSyncClip = -1;
  if (!program && source) { srcVideo.currentTime = t; srcVideo.playbackRate = 1; srcVideo.play().catch(() => undefined); }
  $('playBtn').textContent = '❚❚';
}
function stop() {
  playing = false;
  srcVideo.pause();
  $('playBtn').textContent = '▶';
  drawnKey = '';
}

function updateTransport() {
  const dur = program ? programDuration(program) : source?.info.duration ?? 0;
  $('time').textContent = `${t.toFixed(2)} / ${dur.toFixed(2)} с`;
  const scrub = $<HTMLInputElement>('scrub');
  scrub.disabled = !dur;
  scrub.max = String(dur || 1);
  if (document.activeElement !== scrub) scrub.value = String(t);
  $<HTMLButtonElement>('playBtn').disabled = !dur;
  positionPlayhead();
}

// ------------------------------------------------------------------------------------ strip

function buildStrip() {
  const strip = $('strip');
  for (const el of [...strip.querySelectorAll('.clip')]) el.remove();
  if (!program) return;
  const total = programDuration(program) || 1;
  const pps = Math.max(30, (strip.clientWidth - program.clips.length * 3) / total);
  program.clips.forEach((c, i) => {
    const card = h('div', { className: 'clip' + (i === sel ? ' sel' : ''), draggable: true });
    card.style.width = `${Math.max(56, clipDuration(c) * pps)}px`;
    const thumb = h('canvas', { width: 96, height: Math.max(2, Math.round(96 / program!.aspect)) });
    card.append(thumb, h('div', { className: 'meta' }), h('span', { className: 'badge' }));
    card.addEventListener('click', () => { sel = i; t = clipStart(program!, i) + 1e-4; stop(); onProgramChanged(false); markSelection(); updateObjects(); updateShot(); });
    card.addEventListener('dragstart', (e) => { e.dataTransfer!.setData('text/plain', String(i)); e.dataTransfer!.effectAllowed = 'move'; });
    card.addEventListener('dragover', (e) => { e.preventDefault(); card.classList.add('over'); });
    card.addEventListener('dragleave', () => card.classList.remove('over'));
    card.addEventListener('drop', (e) => {
      e.preventDefault();
      card.classList.remove('over');
      const from = Number(e.dataTransfer!.getData('text/plain'));
      if (Number.isInteger(from) && from !== i && program) { sel = i; commit(move(program, from, i)); }
    });
    strip.append(card);
    drawThumb(thumb, i);
  });
  updateStripMeta();
}

function drawThumb(canvas: HTMLCanvasElement, i: number) {
  if (!program) return;
  const c = program.clips[i];
  const tm = clipStart(program, i) + clipDuration(c) / 2;
  const { img } = renderStyled(program, tm, canvas.width, canvas.height);
  canvas.getContext('2d')!.putImageData(new ImageData(toRGBA(img), canvas.width, canvas.height), 0, 0);
}

function updateStripMeta() {
  if (!program) return;
  const cards = [...$('strip').querySelectorAll<HTMLElement>('.clip')];
  if (cards.length !== program.clips.length) { buildStrip(); return; }
  program.clips.forEach((c, i) => {
    const meta = cards[i].querySelector('.meta')!, badge = cards[i].querySelector('.badge')!;
    const st = styleById(c.edits.style);
    meta.replaceChildren(h('b', { textContent: c.id }), ` · ${clipDuration(c).toFixed(1)} с${st && st.id !== 'program' ? ` · ${styleName(st.id)}` : ''}`);
    badge.textContent = c.speed !== 1 ? `×${f2(c.speed)}` : '';
  });
  markSelection();
  positionPlayhead();
}

function markSelection() {
  [...$('strip').querySelectorAll('.clip')].forEach((el, i) => el.classList.toggle('sel', i === sel));
}

function positionPlayhead() {
  const ph = $('playhead');
  if (!program) { ph.hidden = true; return; }
  const loc = locate(program, Math.min(t, programDuration(program) - 1e-6));
  const cards = [...$('strip').querySelectorAll<HTMLElement>('.clip')];
  if (!loc || !cards[loc.index]) { ph.hidden = true; return; }
  const card = cards[loc.index];
  ph.hidden = false;
  ph.style.left = `${card.offsetLeft + loc.u * card.offsetWidth}px`;
}

// ------------------------------------------------------------------------------ clip editor

const STYLE_GROUP: Record<string, string> = { base: 'Без стиля', illustration: 'Иллюстрация', tech: 'Техно' };

function buildStyleSelect() {
  const s = $<HTMLSelectElement>('styleSel');
  for (const g of ['base', 'illustration', 'tech'] as const) {
    const og = h('optgroup', { label: STYLE_GROUP[g] });
    for (const st of STYLES.filter((x) => x.group === g)) {
      const gen = st.kind === 'generator';
      og.append(h('option', { value: st.id, textContent: gen ? `${styleName(st.id)} — генератор Brief2PCE` : styleName(st.id), disabled: gen, title: STYLE_RU[st.id]?.[1] ?? st.summary }));
    }
    s.append(og);
  }
}

const RANGE_IDS = ['zoom', 'zoomEnd', 'panX', 'panY', 'exposure', 'tintR', 'tintG', 'tintB', 'speed'] as const;

function updateClipEditor() {
  const c = program?.clips[sel];
  const shot = c && program!.shots.find((s) => s.id === c.shot);
  const disabled = !c;
  for (const id of [...RANGE_IDS, 'styleSel', 'cameraSel', 'flipX', 'caption', 'inT', 'outT', 'splitBtn', 'joinBtn', 'dupBtn', 'delBtn', 'leftBtn', 'rightBtn', 'resetBtn'])
    ($(id) as HTMLInputElement).disabled = disabled;
  if (!c || !shot) { $('clipTitle').textContent = 'Нет программы.'; return; }
  $('clipTitle').textContent = `Клип ${c.id} · план ${shot.id} (${f2(shot.s0)}–${f2(shot.s1)} с исходника) · ${clipDuration(c).toFixed(2)} с`;
  const e = c.edits;
  const set = (id: string, v: number, text: string) => {
    const el = $<HTMLInputElement>(id);
    if (document.activeElement !== el) el.value = String(v);
    const out = document.getElementById(`${id}Out`);
    if (out) out.textContent = text;
  };
  $<HTMLSelectElement>('styleSel').value = e.style;
  $('styleNote').textContent = STYLE_RU[e.style]?.[1] ?? styleById(e.style)?.summary ?? '';
  $<HTMLSelectElement>('cameraSel').value = e.camera;
  set('zoom', e.zoom, `×${f2(e.zoom)}`);
  set('zoomEnd', e.zoomEnd, `×${f2(e.zoomEnd)}`);
  set('panX', e.panX, f2(e.panX));
  set('panY', e.panY, f2(e.panY));
  $<HTMLInputElement>('flipX').checked = e.flipX;
  set('exposure', e.exposure, `${e.exposure > 0 ? '+' : ''}${f2(e.exposure)} EV`);
  const tint = e.tint ?? [1, 1, 1];
  set('tintR', tint[0], f2(tint[0]));
  set('tintG', tint[1], f2(tint[1]));
  set('tintB', tint[2], f2(tint[2]));
  if (document.activeElement !== $('caption')) $<HTMLInputElement>('caption').value = e.caption;
  set('speed', Math.log2(c.speed), `×${f2(c.speed)}`);
  for (const [id, v, out] of [['inT', c.in, 'inRange'], ['outT', c.out, 'outRange']] as const) {
    const el = $<HTMLInputElement>(id);
    el.min = String(shot.s0); el.max = String(shot.s1);
    if (document.activeElement !== el) el.value = v.toFixed(3);
    $(out).textContent = id === 'inT' ? `≥ ${f2(shot.s0)}` : `≤ ${f2(shot.s1)}`;
  }
  $<HTMLButtonElement>('joinBtn').disabled = !joinNext(program!, sel);
  $<HTMLButtonElement>('delBtn').disabled = program!.clips.length < 2;
}

function bindClipEditor() {
  const edit = (patch: Parameters<typeof setEdits>[2]) => program && live(setEdits(program, sel, patch));
  const num = (id: string) => Number($<HTMLInputElement>(id).value);
  const tint = (): [number, number, number] | null => {
    const v: [number, number, number] = [num('tintR'), num('tintG'), num('tintB')];
    return v.every((x) => Math.abs(x - 1) < 1e-3) ? null : v;
  };
  const handlers: Record<string, () => void> = {
    zoom: () => edit({ zoom: num('zoom') }),
    zoomEnd: () => edit({ zoomEnd: num('zoomEnd') }),
    panX: () => edit({ panX: num('panX') }),
    panY: () => edit({ panY: num('panY') }),
    exposure: () => edit({ exposure: num('exposure') }),
    tintR: () => edit({ tint: tint() }), tintG: () => edit({ tint: tint() }), tintB: () => edit({ tint: tint() }),
    speed: () => program && live(setSpeed(program, sel, Math.round(2 ** num('speed') * 100) / 100)),
  };
  for (const [id, f] of Object.entries(handlers)) {
    const el = $<HTMLInputElement>(id);
    el.addEventListener('input', guard(f));
    el.addEventListener('change', guard(endGesture));
  }
  $('styleSel').addEventListener('change', guard(() => program && commit(setEdits(program, sel, { style: $<HTMLSelectElement>('styleSel').value }))));
  $('cameraSel').addEventListener('change', guard(() => program && commit(setEdits(program, sel, { camera: $<HTMLSelectElement>('cameraSel').value as 'source' }))));
  $('flipX').addEventListener('change', guard(() => program && commit(setEdits(program, sel, { flipX: $<HTMLInputElement>('flipX').checked }))));
  $('caption').addEventListener('input', guard(() => edit({ caption: $<HTMLInputElement>('caption').value })));
  $('caption').addEventListener('change', guard(endGesture));
  $('inT').addEventListener('change', guard(() => program && commit(trim(program, sel, 'in', num('inT')))));
  $('outT').addEventListener('change', guard(() => program && commit(trim(program, sel, 'out', num('outT')))));
  $('splitBtn').addEventListener('click', guard(split));
  $('joinBtn').addEventListener('click', guard(() => program && commit(joinNext(program, sel))));
  $('dupBtn').addEventListener('click', guard(() => { if (program) { commit(duplicate(program, sel)); sel++; onProgramChanged(true); } }));
  $('delBtn').addEventListener('click', guard(del));
  $('leftBtn').addEventListener('click', guard(() => { if (program && sel > 0) { commit(move(program, sel, sel - 1)); sel--; onProgramChanged(true); } }));
  $('rightBtn').addEventListener('click', guard(() => { if (program && sel < program.clips.length - 1) { commit(move(program, sel, sel + 1)); sel++; onProgramChanged(true); } }));
  $('resetBtn').addEventListener('click', guard(() => {
    if (!program) return;
    const c = program.clips[sel];
    commit(setSpeed(setEdits(program, sel, { style: 'program', camera: 'source', zoom: 1, zoomEnd: 1, panX: 0, panY: 0, flipX: false, exposure: 0, tint: null, tracks: {}, caption: c.edits.caption }), sel, 1));
  }));
}

/** Split at the playhead; with the playhead at an edge of the selected clip, split that clip in half. */
function split() {
  if (!program) return;
  const start = clipStart(program, sel), dur = clipDuration(program.clips[sel]);
  const inside = t > start + 0.1 && t < start + dur - 0.1;
  const at = inside ? t : start + dur / 2;
  const p = splitAt(program, at);
  if (!p) { status('Клип слишком короткий, чтобы его разрезать.'); return; }
  commit(p);
  t = at;
  const loc = locate(program, at);
  if (loc) sel = loc.index;
  onProgramChanged(true);
}
function del() {
  if (!program) return;
  const p = remove(program, sel);
  if (p) commit(p);
}

// ---------------------------------------------------------------------------------- objects

function updateObjects() {
  const list = $('trackList');
  list.replaceChildren();
  const c = program?.clips[sel];
  const shot = c && program!.shots.find((s) => s.id === c.shot);
  if (!c || !shot) return;
  if (!shot.tracks.length) { list.append(h('div', { className: 'note', textContent: 'В этом плане нет движущихся объектов: только фон и камера.' })); return; }
  for (const tr of shot.tracks) {
    const te: TrackEdit = c.edits.tracks[tr.id] ?? {};
    const card = h('div', { className: 'card track' });
    const dot = h('span', { className: 'dot' });
    dot.style.background = `rgb(${tr.color.map((v) => Math.round(Math.min(1, v) * 255)).join(',')})`;
    card.append(h('div', { className: 'name' }, dot, h('b', { textContent: tr.id }),
      h('span', { className: 'note', textContent: `${(tr.area * 100).toFixed(1)} % кадра · ${f2(tr.t0)}–${f2(tr.t1)} с · ключей ${tr.keys.length}` })));
    const hide = h('input', { type: 'checkbox', checked: !!te.hidden });
    hide.addEventListener('change', guard(() => program && commit(setTrackEdit(program, sel, tr.id, { hidden: hide.checked || undefined }))));
    card.append(h('label', { className: 'field' }, h('span', { textContent: 'Скрыть' }), hide, h('output')));
    const slider = (label: string, min: number, max: number, step: number, value: number, fmt: (v: number) => string, patch: (v: number) => Partial<TrackEdit>) => {
      const input = h('input', { type: 'range', min: String(min), max: String(max), step: String(step), value: String(value) });
      const out = h('output', { textContent: fmt(value) });
      input.addEventListener('input', guard(() => { const v = Number(input.value); out.textContent = fmt(v); if (program) live(setTrackEdit(program, sel, tr.id, patch(v))); }));
      input.addEventListener('change', guard(endGesture));
      card.append(h('label', { className: 'field' }, h('span', { textContent: label }), input, out));
    };
    slider('Масштаб', -1.5, 1.5, 0.01, Math.log2(te.scale ?? 1), (v) => `×${f2(2 ** v)}`, (v) => ({ scale: Math.abs(v) < 0.005 ? undefined : Math.round(2 ** v * 100) / 100 }));
    slider('Сдвиг X', -0.8, 0.8, 0.005, te.dx ?? 0, f2, (v) => ({ dx: v || undefined }));
    slider('Сдвиг Y', -0.5, 0.5, 0.005, te.dy ?? 0, f2, (v) => ({ dy: v || undefined }));
    slider('Оттенок', -180, 180, 1, te.hue ?? 0, (v) => `${Math.round(v)}°`, (v) => ({ hue: v || undefined }));
    list.append(card);
  }
}

// Drag an object on the program canvas.
let drag: { id: string; x: number; y: number; dx: number; dy: number; k: number; flip: number } | null = null;
function canvasPoint(e: PointerEvent) {
  const r = progCanvas.getBoundingClientRect();
  const rect = fitRect(r.width, r.height, program!.aspect);
  return { x: ((e.clientX - r.left - rect.x) / rect.w) * lastPreview.w, y: ((e.clientY - r.top - rect.y) / rect.h) * lastPreview.h, fx: (e.clientX - r.left - rect.x) / rect.w };
}
function inside(poly: number[], x: number, y: number): boolean {
  let c = false;
  for (let i = 0, j = poly.length - 2; i < poly.length; j = i, i += 2) {
    const xi = poly[i], yi = poly[i + 1], xj = poly[j], yj = poly[j + 1];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) c = !c;
  }
  return c;
}
function bindCanvas() {
  progCanvas.addEventListener('pointerdown', (e) => {
    if (!program || !lastInfo?.clip) return;
    const p = canvasPoint(e);
    if ($<HTMLSelectElement>('compareSel').value === 'wipe') { wipe = Math.max(0, Math.min(1, p.fx)); drawnKey = ''; progCanvas.setPointerCapture(e.pointerId); drag = null; wiping = true; return; }
    const hit = [...lastInfo.objects].reverse().find((o) => inside(o.poly, p.x, p.y));
    if (!hit || lastInfo.clipIndex < 0) return;
    stop();
    sel = lastInfo.clipIndex;
    const c = program.clips[sel];
    const te = c.edits.tracks[hit.id] ?? {};
    const zoomNow = c.edits.zoom + (c.edits.zoomEnd - c.edits.zoom) * lastInfo.u;
    drag = { id: hit.id, x: p.x, y: p.y, dx: te.dx ?? 0, dy: te.dy ?? 0, k: lastPreview.h * zoomNow, flip: c.edits.flipX ? -1 : 1 };
    progCanvas.setPointerCapture(e.pointerId);
    onProgramChanged(false);
  });
  progCanvas.addEventListener('pointermove', (e) => {
    if (!program) return;
    const p = canvasPoint(e);
    if (wiping) { wipe = Math.max(0, Math.min(1, p.fx)); drawnKey = ''; return; }
    if (!drag) {
      const over = lastInfo?.objects.some((o) => inside(o.poly, p.x, p.y));
      progCanvas.style.cursor = over && $<HTMLSelectElement>('compareSel').value !== 'wipe' ? 'grab' : '';
      return;
    }
    const dx = Math.round((drag.dx + (drag.flip * (p.x - drag.x)) / drag.k) * 1000) / 1000;
    const dy = Math.round((drag.dy + (p.y - drag.y) / drag.k) * 1000) / 1000;
    live(setTrackEdit(program, sel, drag.id, { dx: dx || undefined, dy: dy || undefined }));
  });
  const up = () => { wiping = false; if (drag) { drag = null; endGesture(); } };
  progCanvas.addEventListener('pointerup', up);
  progCanvas.addEventListener('pointercancel', up);
}
let wiping = false;

// ------------------------------------------------------------------------------------ audit

const MARK: Record<string, string> = { ok: '✓', warn: '!', fail: '✗', na: '–' };

function findingRow(f: Finding): HTMLElement {
  const row = h('div', { className: 'finding' });
  const rule = RULES.find((r) => r.n === f.rule);
  row.append(h('span', { className: `st ${f.status}`, textContent: MARK[f.status], title: f.status }));
  const body = h('div');
  body.append(h('div', {}, h('b', { textContent: `${f.rule}. ${f.title}` }), h('span', { className: 'note', textContent: ` ${f.measure}` })));
  body.append(h('div', { className: 'msg', textContent: f.message, title: rule?.summary ?? '' }));
  if (f.fix && f.status !== 'ok') {
    const b = h('button', { textContent: `Исправить: ${f.fix.label}` });
    b.addEventListener('click', guard(() => { if (program) { commit(applyFix(program, f.fix!)); status(`Применено: ${f.fix!.label}`); } }));
    body.append(b);
  }
  row.append(body);
  return row;
}

function updateAudit() {
  const list = $('auditList');
  list.replaceChildren();
  if (!program) return;
  const a = audit(program);
  $('auditScore').textContent = `${a.score}`;
  $('auditCounts').textContent = `из 100 · ✓ ${a.counts.ok} · ! ${a.counts.warn} · ✗ ${a.counts.fail} · не измеряется ${a.counts.na}`;
  if (!a.cuts.length) list.append(h('div', { className: 'note', textContent: 'Один клип: склеек нет. Разрежьте или добавьте клипы, чтобы проверить монтаж.' }));
  for (const c of a.cuts) {
    const card = h('div', { className: 'card' });
    const A = program.clips[c.a], B = program.clips[c.b];
    const head = h('div', { className: 'head' }, h('b', { textContent: `${A.id} → ${B.id}` }), h('span', { className: 'note', textContent: `склейка на ${sec(c.cut)}` }));
    head.addEventListener('click', () => { stop(); sel = c.b; t = Math.max(0, c.cut - 1); onProgramChanged(false); markSelection(); });
    card.append(head);
    const shown = c.findings.filter((f) => f.status !== 'na');
    for (const f of shown) card.append(findingRow(f));
    const na = c.findings.filter((f) => f.status === 'na');
    if (na.length) card.append(h('div', { className: 'note', textContent: `Не измеряется: ${na.map((f) => `${f.rule}. ${f.title}`).join(', ')}` }));
    list.append(card);
  }
  a.clips.forEach((fs, i) => {
    const shown = fs.filter((f) => f.status === 'warn' || f.status === 'fail');
    if (!shown.length) return;
    const card = h('div', { className: 'card' }, h('div', { className: 'head' }, h('b', { textContent: `Клип ${program!.clips[i].id}` })));
    for (const f of shown) card.append(findingRow(f));
    list.append(card);
  });
}

// ------------------------------------------------------------------------------------- code

let codeDirty = false;
function updateCode() {
  if (!program || codeDirty) return;
  $<HTMLTextAreaElement>('code').value = programToDSL(program);
}

function showDiagnostics(diags: { severity: string; message: string; line: number; col: number }[], textarea: HTMLTextAreaElement) {
  const ul = $('diags');
  ul.replaceChildren();
  for (const d of diags) {
    const li = h('li', { className: d.severity, textContent: `${d.line}:${d.col} ${d.message}` });
    li.addEventListener('click', () => {
      const lines = textarea.value.split('\n');
      let pos = 0;
      for (let i = 0; i < d.line - 1 && i < lines.length; i++) pos += lines[i].length + 1;
      textarea.focus();
      textarea.setSelectionRange(pos, pos + (lines[d.line - 1]?.length ?? 0));
    });
    ul.append(li);
  }
}

function bindCode() {
  const code = $<HTMLTextAreaElement>('code'), patch = $<HTMLTextAreaElement>('patch');
  code.addEventListener('input', () => { codeDirty = true; });
  $('applyCode').addEventListener('click', guard(() => {
    if (!program) return;
    const r = programFromDSL(code.value, program);
    showDiagnostics(r.diagnostics, code);
    if (r.program) { codeDirty = false; commit(r.program); status('Код применён.'); }
    else status('В коде ошибки — программа не изменена.', 'error');
  }));
  $('revertCode').addEventListener('click', () => { codeDirty = false; $('diags').replaceChildren(); updateCode(); });
  $('applyPatch').addEventListener('click', guard(() => {
    if (!program) return;
    const r = applyDSLPatch(program, patch.value);
    showDiagnostics(r.diagnostics, patch);
    if (r.program) { commit(r.program); status('Патч применён.'); }
    else status('Патч не применён: ошибки.', 'error');
  }));
}

// ------------------------------------------------------------------------------------- shot

function updateShot() {
  const c = program?.clips[sel];
  const s = c && program!.shots.find((x) => x.id === c.shot);
  const pal = $('palette');
  pal.replaceChildren();
  if (!s) { $('shotInfo').textContent = 'Нет программы.'; return; }
  const st = s.stats;
  const splats = s.plate.splats.n + s.tracks.reduce((n, tr) => n + (tr.keys[0]?.layer.splats.n ?? 0), 0);
  $('shotInfo').textContent = [
    `План ${s.id}: ${f2(s.s0)}–${f2(s.s1)} с исходника`,
    s.fidelity ? `Точность: PSNR ${f2(s.fidelity.psnr)} дБ, SSIM ${s.fidelity.ssim.toFixed(3)} (${s.fidelity.frames} ключ. кадров)` : 'Точность не измерена',
    `Фон: сетка ${s.plate.mesh.w}×${s.plate.mesh.h}, регионов ${s.plate.regions?.length ?? 0}, сплэтов ${splats}`,
    `Камера: панорама ${f2(st.pan[0])}, ${f2(st.pan[1])} выс./с, наезд ${(st.zoom * 100).toFixed(1)} %/с, ключей ${s.cams.length}`,
    `Объектов: ${s.tracks.length}${st.scale ? `, крупность ${st.scale} (высота ${f2(st.subject)})` : ''}`,
    `Движение: ${f2(st.motion0[0])}, ${f2(st.motion0[1])} → ${f2(st.motion1[0])}, ${f2(st.motion1[1])} выс./с`,
    `Яркость: ${f2(st.luma0)} → ${f2(st.luma1)}; центр внимания ${f2(st.focal0[0])}, ${f2(st.focal0[1])} → ${f2(st.focal1[0])}, ${f2(st.focal1[1])}`,
  ].join('\n');
  for (const e of s.palette) {
    const sw = h('span', { title: `${Math.round(e.share * 100)} %` });
    sw.style.background = `rgb(${e.color.map((v) => Math.round(Math.min(1, v) * 255)).join(',')})`;
    sw.style.flex = String(Math.max(0.05, e.share));
    pal.append(sw);
  }
}

// ------------------------------------------------------------------------------- file & vault

const safeName = (s: string) => s.replace(/\.[a-z0-9]{2,5}$/i, '').replace(/[^\p{L}\p{N}._-]+/gu, '_').slice(0, 80) || 'video';
function download(blob: Blob, name: string) {
  const a = h('a', { href: URL.createObjectURL(blob), download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}

let exportCtl: AbortController | null = null;
async function exportVideo() {
  if (!program) return;
  if (typeof VideoEncoder === 'undefined') {
    $('exNote').textContent = 'Этот браузер не кодирует видео (нет WebCodecs). Программу можно сохранить как JSON или PSL и экспортировать в другом браузере.';
    return;
  }
  const size = $<HTMLSelectElement>('exSize').value;
  const hh = size === 'source' ? program.source.height : Number(size);
  const ww = size === 'source' ? program.source.width : Math.round(hh * program.aspect);
  const fps = Number($<HTMLSelectElement>('exFps').value);
  const format = $<HTMLSelectElement>('exFormat').value as 'webm' | 'mp4';
  const src = sourceOfProgram();
  const wantSound = $<HTMLInputElement>('exAudio').checked && !!src;
  exportCtl = new AbortController();
  const bar = $<HTMLProgressElement>('exProgress');
  bar.hidden = false; bar.value = 0;
  $<HTMLButtonElement>('exportBtn').disabled = true;
  $<HTMLButtonElement>('exCancel').disabled = false;
  stop();
  try {
    const chans = wantSound ? await decodeSound(src!.blob, 48000, 2) : null;
    const t0 = performance.now();
    const r = await exportProgram(program, {
      format, width: ww, height: hh, fps, sound: chans ? { sampleRate: 48000, channels: chans } : null, signal: exportCtl.signal,
      onProgress: (p) => { bar.value = p.frames ? p.frame / p.frames : 0; $('exNote').textContent = p.phase === 'frames' ? `Кадр ${p.frame}/${p.frames}` : p.phase === 'sound' ? 'Звук…' : 'Сборка файла…'; },
    });
    download(r.blob, `${safeName(program.name)}.${r.extension}`);
    $('exNote').textContent = `Готово: ${r.frames} кадров, ${(r.bytes / 1e6).toFixed(1)} МБ, ${r.codec}${r.audioCodec ? ` + ${r.audioCodec}` : ', без звука'}, ${((performance.now() - t0) / 1000).toFixed(1)} с.`;
  } catch (e) {
    if ((e as Error).name === 'AbortError') $('exNote').textContent = 'Экспорт отменён.';
    else { $('exNote').textContent = `Ошибка экспорта: ${(e as Error).message}`; fail(e); }
  } finally {
    exportCtl = null;
    bar.hidden = true;
    $<HTMLButtonElement>('exportBtn').disabled = !program;
    $<HTMLButtonElement>('exCancel').disabled = true;
  }
}

async function thumbBlob(p: Program): Promise<Blob | null> {
  const c = h('canvas', { width: 160, height: Math.round(160 / p.aspect) });
  const { img } = renderProgram(p, Math.min(programDuration(p) / 2, 1), c.width, c.height);
  c.getContext('2d')!.putImageData(new ImageData(toRGBA(img), c.width, c.height), 0, 0);
  return new Promise((r) => c.toBlob((b) => r(b), 'image/png'));
}

async function refreshVault() {
  const list = $('vaultList');
  list.replaceChildren();
  let entries;
  try { entries = await vaultList(); } catch (e) { list.append(h('div', { className: 'note', textContent: `Хранилище недоступно: ${(e as Error).message}` })); return; }
  if (!entries.length) { list.append(h('div', { className: 'note', textContent: 'Пусто. Сохранённые программы остаются только в этом браузере.' })); return; }
  for (const e of entries) {
    const img = h('img', { alt: '' });
    if (e.thumb) { img.src = URL.createObjectURL(e.thumb); img.onload = () => URL.revokeObjectURL(img.src); }
    const info = h('div', {}, h('div', { textContent: e.name }), h('div', { className: 'note', textContent: `${new Date(e.saved).toLocaleString('ru')} · ${sec(e.duration)} · клипов ${e.clips}` }));
    const open = h('button', { textContent: 'Открыть' });
    open.addEventListener('click', guard(() => {
      const r = readProgram(e.json);
      if (!r.program) { status(`Не удалось прочитать: ${r.error}`, 'error'); return; }
      stop();
      vaultId = e.id;
      setProgram(r.program, true);
      status(sourceOfProgram() ? `Открыто: ${e.name}` : `Открыто: ${e.name}. Исходник не загружен — программа играет сама, без него.`);
    }));
    const del = h('button', { textContent: '✕', title: 'Удалить из хранилища' });
    del.addEventListener('click', guard(async () => { await vaultDelete(e.id); if (vaultId === e.id) vaultId = null; await refreshVault(); }));
    const actions = h('div', { className: 'row' }, open, del);
    list.append(h('div', { className: 'item' }, img, info, actions));
  }
}

function bindFile() {
  $('openBtn').addEventListener('click', () => $<HTMLInputElement>('openFile').click());
  $('openFile').addEventListener('change', guard(async () => {
    const f = $<HTMLInputElement>('openFile').files?.[0];
    if (!f) return;
    stop();
    await openBlob(f, f.name);
    $<HTMLInputElement>('openFile').value = '';
  }));
  $('demoBtn').addEventListener('click', guard(() => {
    if (compiling) return;
    setCompiling(true);
    status('Демо-ролик…');
    toWorker({ type: 'demo', width: 640, height: 360 });
  }));
  $('compileBtn').addEventListener('click', guard(compile));
  $('cancelBtn').addEventListener('click', () => toWorker({ type: 'cancel' }));
  $('exportBtn').addEventListener('click', guard(exportVideo));
  $('exCancel').addEventListener('click', () => exportCtl?.abort());
  $('saveJson').addEventListener('click', () => program && download(new Blob([JSON.stringify(programToJSON(program))], { type: 'application/json' }), `${safeName(program.name)}.pce.json`));
  $('savePsl').addEventListener('click', () => program && download(new Blob([programToDSL(program)], { type: 'text/plain' }), `${safeName(program.name)}.psl`));
  $('importBtn').addEventListener('click', () => $<HTMLInputElement>('importFile').click());
  $('importFile').addEventListener('change', guard(async () => {
    const f = $<HTMLInputElement>('importFile').files?.[0];
    $<HTMLInputElement>('importFile').value = '';
    if (!f) return;
    if (f.size > 200e6) { status('Файл слишком большой для программы.', 'error'); return; }
    const r = readProgram(await f.text());
    if (!r.program) { status(`Не программа Video2PCE: ${r.error}`, 'error'); return; }
    stop();
    vaultId = null;
    setProgram(r.program, true);
    status(sourceOfProgram() ? 'Программа импортирована.' : 'Программа импортирована. Исходник не нужен: кадры рисуются из неё самой.');
  }));
  $('vaultSave').addEventListener('click', guard(async () => {
    if (!program) return;
    vaultId ??= newId('v');
    await vaultSave(program, vaultId, await thumbBlob(program));
    status('Сохранено в хранилище браузера.');
    await refreshVault();
  }));
}

// --------------------------------------------------------------------------------- controls

function seek(v: number) {
  const dur = program ? programDuration(program) : source?.info.duration ?? 0;
  t = Math.max(0, Math.min(dur, v));
  if (!program && source) srcVideo.currentTime = t;
  if (program) {
    const loc = locate(program, Math.min(t, programDuration(program) - 1e-6));
    if (loc && loc.index !== sel) { sel = loc.index; updateClipEditor(); updateObjects(); updateShot(); markSelection(); }
  }
  updateTransport();
}

function bindControls() {
  $('playBtn').addEventListener('click', () => (playing ? stop() : play()));
  $('scrub').addEventListener('input', () => { stop(); seek(Number($<HTMLInputElement>('scrub').value)); });
  for (const id of ['viewSel', 'compareSel']) $(id).addEventListener('change', () => { drawnKey = ''; });
  $('soundChk').addEventListener('change', () => { srcVideo.muted = !$<HTMLInputElement>('soundChk').checked; });
  srcVideo.addEventListener('seeked', () => { drawnKey = ''; });
  $('undoBtn').addEventListener('click', () => { endGesture(); undo(); });
  $('redoBtn').addEventListener('click', redo);
  for (const b of document.querySelectorAll<HTMLButtonElement>('#tabs button')) {
    b.addEventListener('click', () => {
      for (const x of document.querySelectorAll('#tabs button')) x.classList.toggle('on', x === b);
      for (const s of document.querySelectorAll('.tab')) s.classList.toggle('on', s.id === `tab-${b.dataset.tab}`);
      if (b.dataset.tab === 'file') refreshVault().catch(fail);
    });
  }
  window.addEventListener('keydown', (e) => {
    const tag = (e.target as HTMLElement).tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
    const step = e.shiftKey ? 1 : 1 / 30;
    if (e.key === ' ') { e.preventDefault(); if (playing) stop(); else play(); }
    else if (e.key === 'ArrowLeft') { stop(); seek(t - step); }
    else if (e.key === 'ArrowRight') { stop(); seek(t + step); }
    else if ((e.key === 'z' || e.key === 'Z' || e.key === 'я' || e.key === 'Я') && (e.ctrlKey || e.metaKey)) { e.preventDefault(); if (e.shiftKey) redo(); else undo(); }
    else if ((e.key === 's' || e.key === 'ы') && !e.ctrlKey && !e.metaKey) { stop(); split(); }
    else if (e.key === 'Delete') del();
  });
  new ResizeObserver(() => { drawnKey = ''; if (program) { buildStrip(); } }).observe($('strip'));
}

// ------------------------------------------------------------------------------------- boot

buildStyleSelect();
bindClipEditor();
bindCanvas();
bindCode();
bindFile();
bindControls();
updateClipEditor();
setCompiling(false);
$<HTMLButtonElement>('compileBtn').disabled = true;
status(`Стилей: ${CLIP_STYLES.length - 1} для видео и ${STYLES.filter((s) => s.kind === 'generator').length} генераторов. Откройте видео или нажмите «Демо».`);
requestAnimationFrame(frame);

// For automated checks: the current program and a way to wait for the studio's state.
(window as unknown as { video2pce: unknown }).video2pce = {
  get program() { return program; },
  get time() { return t; },
  get compiling() { return compiling; },
  get drawn() { return drawCount; },
  audit: () => (program ? audit(program) : null),
};
