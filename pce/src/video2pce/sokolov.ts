// Montage audit after A. G. Sokolov's ten rules of joining shots, measured on the program.
// Every rule is checked on each cut (clip A → clip B) from what the compiler measured in the shots,
// corrected for the clips' in/out points and edits. Where a 2D edit can repair a finding, the
// finding carries the fix as data (applyFix makes the change), so the studio shows a button and
// an AI director can apply it the same way.
//
// Honest limits: rules 2 (orientation in space) and 9 (camera azimuth ≥ 35°) need the scene in 3D;
// rule 9 is replaced by its 2D symptom, the jump cut. Rule 10 (moving mass < 1/3 next to an
// on-screen card) is a layout rule of the spec, not one of Sokolov's; it is kept as written.
import { type Clip, type ClipEdits, clipDuration, type Program, type RGB, SCALE_CLASSES, type ScaleClass, scaleClass, type Shot, type TrackEdit } from './ir.ts';
import { clipStart, setEdits, setSpeed, setTrackEdit, trim } from './timeline.ts';

export type RuleStatus = 'ok' | 'warn' | 'fail' | 'na';

/** A repair as data: edits for clip `clip`, a speed, a trim of the cut, or object scales. */
export interface Fix {
  label: string;
  clip: number;
  edits?: Partial<ClipEdits>;
  speed?: number;
  /** Move the cut by this many seconds of program time (A's out and B's in follow in source time). */
  shiftCut?: number;
  tracks?: Record<string, TrackEdit>;
}

export interface Finding {
  rule: number;
  key: string;
  title: string;
  status: RuleStatus;
  /** What was measured, short (e.g. "ΔL = 0.21"). */
  measure: string;
  message: string;
  fix?: Fix;
}

export interface CutAudit { a: number; b: number; cut: number; findings: Finding[] }
export interface Audit { cuts: CutAudit[]; clips: Finding[][]; score: number; counts: Record<RuleStatus, number> }

export const RULES: { n: number; key: string; title: string; summary: string }[] = [
  { n: 1, key: 'scale', title: 'Крупность', summary: 'Соседние планы различаются на одну-две ступени (ОДП, ДП, СП, КП, ДКП): без скачка через весь ряд и без одинаковой крупности.' },
  { n: 2, key: 'orientation', title: 'Ориентация в пространстве', summary: 'Зритель понимает, где находится объект относительно других. Нужна 3D-сцена: в 2D не измеряется.' },
  { n: 3, key: 'direction', title: 'Направление движения', summary: 'Движение через склейку сохраняет направление по экрану (вектор +X не разворачивается).' },
  { n: 4, key: 'phase', title: 'Фаза движения', summary: 'Склейка внутри движения: скорость по обе стороны близка, движение не обрывается и не возникает из ниоткуда.' },
  { n: 5, key: 'tempo', title: 'Темп', summary: 'Склейки попадают в ритм звука: не дальше 80 мс от ударной доли (огибающая RMS с шагом 10 мс).' },
  { n: 6, key: 'focus', title: 'Центр внимания', summary: 'Центр внимания перескакивает через склейку не больше чем на 1/3 кадра.' },
  { n: 7, key: 'light', title: 'Свет', summary: 'Яркость по обе стороны склейки близка (если перепад не задуман).' },
  { n: 8, key: 'color', title: 'Цвет', summary: 'Доминирующий цвет не скачет; в кадре пропорция близка к 60/30/10.' },
  { n: 9, key: 'azimuth', title: 'Азимут (≥ 35°)', summary: 'Ракурс между планами одного объекта меняется на 35° и больше. В 2D ловим симптом: «джамп-кат» внутри одного плана.' },
  { n: 10, key: 'mass', title: 'Движущаяся масса', summary: 'Рядом с титром движущиеся объекты занимают меньше 1/3 кадра. Правило из спецификации пакета, у Соколова его нет.' },
];

const RULE = Object.fromEntries(RULES.map((r) => [r.n, r]));
const f2 = (v: number) => v.toFixed(2);
const shotOf = (p: Program, c: Clip): Shot | undefined => p.shots.find((s) => s.id === c.shot);
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

/** What a clip shows at its start (end = false) or end (end = true), with its edits applied. */
export interface ClipLook {
  luma: number;
  focal: [number, number];
  /** On-screen velocity of the main object (frame heights per second of program time). */
  motion: [number, number];
  /** Height of the main object after zoom and object scale (frame heights), 0 without one. */
  subject: number;
  scale: ScaleClass | null;
  mass: number;
  dominant: RGB | null;
  zoom: number;
}

export function clipLook(p: Program, c: Clip, end: boolean): ClipLook {
  const s = shotOf(p, c)!;
  const st = s.stats, e = c.edits;
  const span = s.s1 - s.s0 || 1;
  const u = ((end ? c.out : c.in) - s.s0) / span;
  const zoom = end ? e.zoomEnd : e.zoom;
  const gain = Math.pow(2, e.exposure);
  const tint = e.tint ?? [1, 1, 1];
  const main = s.tracks[0];
  const objScale = main ? e.tracks[main.id]?.scale ?? 1 : 1;
  const hidden = main ? !!e.tracks[main.id]?.hidden : true;
  let fx = lerp(st.focal0[0], st.focal1[0], u), fy = lerp(st.focal0[1], st.focal1[1], u);
  // Zoom about the centre, pan (frame heights), mirror.
  const aspect = p.aspect;
  fx = (0.5 + (fx - 0.5) * zoom) + e.panX / aspect;
  fy = 0.5 + (fy - 0.5) * zoom + e.panY;
  if (e.flipX) fx = 1 - fx;
  let mx = lerp(st.motion0[0], st.motion1[0], u) * c.speed * zoom, my = lerp(st.motion0[1], st.motion1[1], u) * c.speed * zoom;
  if (e.flipX) mx = -mx;
  if (hidden) { mx = 0; my = 0; }
  const subject = hidden ? 0 : st.subject * zoom * objScale;
  const lumaY = lerp(st.luma0, st.luma1, u);
  const dom = s.palette[0]?.color ?? null;
  return {
    luma: Math.min(1, lumaY * gain * (0.299 * tint[0] + 0.587 * tint[1] + 0.114 * tint[2])),
    focal: [fx, fy],
    motion: [mx, my],
    subject,
    scale: scaleClass(subject),
    mass: hidden ? 0 : Math.min(1, st.mass * zoom * zoom * objScale * objScale),
    dominant: dom ? [dom[0] * gain * tint[0], dom[1] * gain * tint[1], dom[2] * gain * tint[2]] : null,
    zoom,
  };
}

const finding = (n: number, status: RuleStatus, measure: string, message: string, fix?: Fix): Finding =>
  ({ rule: n, key: RULE[n].key, title: RULE[n].title, status, measure, message, ...(fix ? { fix } : {}) });

/** Audit every cut of the program (and the clip-level rules). */
export function audit(p: Program): Audit {
  const cuts: CutAudit[] = [];
  for (let i = 0; i + 1 < p.clips.length; i++) cuts.push(auditCut(p, i));
  const clips = p.clips.map((c, i) => auditClip(p, c, i));
  const counts: Record<RuleStatus, number> = { ok: 0, warn: 0, fail: 0, na: 0 };
  for (const f of [...cuts.flatMap((c) => c.findings), ...clips.flat()]) counts[f.status]++;
  const judged = counts.ok + counts.warn + counts.fail;
  const score = judged ? Math.round((100 * (counts.ok + 0.5 * counts.warn)) / judged) : 100;
  return { cuts, clips, score, counts };
}

export function auditCut(p: Program, i: number): CutAudit {
  const A = p.clips[i], B = p.clips[i + 1];
  const a = clipLook(p, A, true), b = clipLook(p, B, false);
  const cut = clipStart(p, i + 1);
  const out: Finding[] = [];
  const sameShot = A.shot === B.shot;

  // 1. Scale
  if (!a.scale || !b.scale) out.push(finding(1, 'na', '—', 'В одном из планов нет главного объекта: крупность не определена.'));
  else {
    const d = SCALE_CLASSES.indexOf(b.scale) - SCALE_CLASSES.indexOf(a.scale);
    if (d === 0) {
      const want = Math.min(SCALE_CLASSES.length - 1, SCALE_CLASSES.indexOf(b.scale) + 1);
      const z = zoomForClass(b, want);
      out.push(finding(1, sameShot ? 'fail' : 'warn', `${a.scale} → ${b.scale}`, 'Одинаковая крупность по обе стороны склейки: склейка читается как скачок.',
        z ? { label: `Наезд ×${f2(z / b.zoom)} в клипе ${B.id}`, clip: i + 1, edits: { zoom: z, zoomEnd: Math.max(z, B.edits.zoomEnd * (z / B.edits.zoom)) } } : undefined));
    } else if (Math.abs(d) > 2) {
      const want = SCALE_CLASSES.indexOf(a.scale) + Math.sign(d) * 2;
      const z = zoomForClass(b, want);
      out.push(finding(1, 'warn', `${a.scale} → ${b.scale}`, `Скачок крупности через ${Math.abs(d)} ступени: зритель теряет объект.`,
        z ? { label: `Масштаб ×${f2(z / b.zoom)} в клипе ${B.id}`, clip: i + 1, edits: { zoom: z, zoomEnd: B.edits.zoomEnd * (z / B.edits.zoom) } } : undefined));
    } else out.push(finding(1, 'ok', `${a.scale} → ${b.scale}`, 'Крупность меняется на одну-две ступени.'));
  }

  // 2. Orientation
  out.push(finding(2, 'na', '3D', 'Нужна 3D-сцена (положение объектов относительно друг друга): по 2D-программе не проверяется.'));

  // 3. Direction
  const ax = a.motion[0], bx = b.motion[0];
  if (Math.abs(ax) < 0.05 || Math.abs(bx) < 0.05) out.push(finding(3, 'na', `vx ${f2(ax)} → ${f2(bx)}`, 'По одну из сторон склейки нет движения по горизонтали.'));
  else if (Math.sign(ax) !== Math.sign(bx))
    out.push(finding(3, 'fail', `vx ${f2(ax)} → ${f2(bx)}`, 'Движение разворачивается на склейке: объект «бежит назад».', { label: `Отразить клип ${B.id} по горизонтали`, clip: i + 1, edits: { flipX: !B.edits.flipX } }));
  else out.push(finding(3, 'ok', `vx ${f2(ax)} → ${f2(bx)}`, 'Направление движения сохраняется.'));

  // 4. Phase of motion
  const va = Math.hypot(...a.motion), vb = Math.hypot(...b.motion);
  if (va < 0.03 && vb < 0.03) out.push(finding(4, 'na', `|v| ${f2(va)} → ${f2(vb)}`, 'Движения нет по обе стороны склейки.'));
  else if (va < 0.03 || vb < 0.03) out.push(finding(4, 'warn', `|v| ${f2(va)} → ${f2(vb)}`, va < 0.03 ? 'Движение возникает сразу после склейки: лучше резать на начале движения.' : 'Движение обрывается на склейке: лучше резать в покое или продолжить движение.'));
  else {
    const r = vb / va;
    if (r > 2.2 || r < 1 / 2.2) {
      const sp = Math.max(0.5, Math.min(2, B.speed / r));
      out.push(finding(4, 'warn', `|v| ${f2(va)} → ${f2(vb)}`, `Скорость на склейке меняется в ${f2(Math.max(r, 1 / r))} раза.`, { label: `Скорость клипа ${B.id} ×${f2(sp)}`, clip: i + 1, speed: sp }));
    } else out.push(finding(4, 'ok', `|v| ${f2(va)} → ${f2(vb)}`, 'Скорость движения на склейке согласована.'));
  }

  // 5. Tempo
  const onsets = p.audio?.onsets ?? [];
  if (!onsets.length) out.push(finding(5, 'na', '—', 'Нет звука или ударных долей: темп не проверяется.'));
  else {
    // Onsets are in source time of the soundtrack, which plays in program time only if the edit keeps
    // it; the cut is compared with onsets mapped to program time through the clip that plays them.
    const prog = programOnsets(p);
    let best = Infinity, at = cut;
    for (const o of prog) if (Math.abs(o - cut) < Math.abs(best)) { best = o - cut; at = o; }
    const d = Math.abs(best);
    if (d <= 0.08) out.push(finding(5, 'ok', `${Math.round(d * 1000)} мс`, 'Склейка в ритме: рядом с ударной долей.'));
    else if (d <= 0.35 && canShift(p, i, best)) out.push(finding(5, 'warn', `${Math.round(d * 1000)} мс`, 'Склейка вне ритма.', { label: `Сдвинуть склейку на ${best > 0 ? '+' : ''}${Math.round(best * 1000)} мс к доле ${f2(at)} с`, clip: i, shiftCut: best }));
    else out.push(finding(5, 'warn', `${Math.round(d * 1000)} мс`, 'Склейка вне ритма, ближайшая доля далеко.'));
  }

  // 6. Focus
  const df = Math.hypot(b.focal[0] - a.focal[0], b.focal[1] - a.focal[1]);
  if (df <= 1 / 3) out.push(finding(6, 'ok', `Δ ${f2(df)}`, 'Центр внимания почти на месте.'));
  else {
    const panX = Math.max(-0.35, Math.min(0.35, B.edits.panX + (a.focal[0] - b.focal[0]) * p.aspect * 0.7));
    const panY = Math.max(-0.35, Math.min(0.35, B.edits.panY + (a.focal[1] - b.focal[1]) * 0.7));
    const zoom = Math.max(B.edits.zoom, 1 + Math.max(Math.abs(panX) / (p.aspect / 2), Math.abs(panY) / 0.5) + 0.02);
    const r3 = (v: number) => Math.round(v * 1000) / 1000;
    out.push(finding(6, 'warn', `Δ ${f2(df)}`, 'Центр внимания прыгает больше чем на 1/3 кадра.', { label: `Сдвинуть кадр клипа ${B.id} к центру внимания`, clip: i + 1, edits: { panX: r3(panX), panY: r3(panY), zoom: r3(zoom), zoomEnd: r3(Math.max(zoom, B.edits.zoomEnd)) } }));
  }

  // 7. Light
  const dl = b.luma - a.luma;
  if (Math.abs(dl) <= 0.12) out.push(finding(7, 'ok', `ΔL ${f2(dl)}`, 'Яркость на склейке согласована.'));
  else {
    const ev = Math.max(-1.5, Math.min(1.5, B.edits.exposure + Math.log2(Math.max(0.02, a.luma) / Math.max(0.02, b.luma))));
    out.push(finding(7, 'warn', `ΔL ${f2(dl)}`, `Скачок яркости на ${Math.round(Math.abs(dl) * 100)} %.`, { label: `Экспозиция клипа ${B.id}: ${ev > 0 ? '+' : ''}${f2(ev)} EV`, clip: i + 1, edits: { exposure: Math.round(ev * 100) / 100 } }));
  }

  // 8. Colour continuity
  if (!a.dominant || !b.dominant) out.push(finding(8, 'na', '—', 'Нет палитры.'));
  else {
    const dc = Math.hypot(b.dominant[0] - a.dominant[0], b.dominant[1] - a.dominant[1], b.dominant[2] - a.dominant[2]);
    if (dc <= 0.35) out.push(finding(8, 'ok', `Δ ${f2(dc)}`, 'Доминирующий цвет не скачет.'));
    else {
      const cur = B.edits.tint ?? [1, 1, 1];
      const gain = [0, 1, 2].map((k) => Math.max(0.6, Math.min(1.6, cur[k] * (1 + 0.5 * ((a.dominant![k] + 0.05) / (b.dominant![k] + 0.05) - 1))))) as RGB;
      out.push(finding(8, 'warn', `Δ ${f2(dc)}`, 'Доминирующий цвет резко меняется.', { label: `Тонировать клип ${B.id} к цвету соседа`, clip: i + 1, edits: { tint: gain.map((v) => Math.round(v * 100) / 100) as RGB } }));
    }
  }

  // 9. Azimuth (2D symptom: a jump cut inside one shot)
  if (!sameShot) out.push(finding(9, 'na', '3D', 'Разные планы: угол между ракурсами по 2D-программе не измеряется.'));
  else {
    const gap = Math.abs(B.in - A.out), zr = b.zoom / a.zoom;
    if (gap < 1.5 && zr < 1.25 && zr > 0.8 && A.edits.flipX === B.edits.flipX)
      out.push(finding(9, 'fail', `${f2(gap)} с, ×${f2(zr)}`, 'Джамп-кат: склейка внутри одного плана без смены ракурса или крупности.', { label: `Наезд ×1.5 в клипе ${B.id} (вместо смены ракурса)`, clip: i + 1, edits: { zoom: B.edits.zoom * 1.5, zoomEnd: B.edits.zoomEnd * 1.5 } }));
    else out.push(finding(9, 'ok', `${f2(gap)} с, ×${f2(zr)}`, 'Части одного плана заметно различаются.'));
  }

  return { a: i, b: i + 1, cut, findings: out };
}

/** Clip-level rules: the 60/30/10 colour proportion (8) and the moving mass next to a caption (10). */
export function auditClip(p: Program, c: Clip, i: number): Finding[] {
  const s = shotOf(p, c);
  if (!s) return [];
  const out: Finding[] = [];
  const shares = s.palette.map((e) => e.share).slice(0, 3);
  while (shares.length < 3) shares.push(0);
  const dist = Math.abs(shares[0] - 0.6) + Math.abs(shares[1] - 0.3) + Math.abs(shares[2] - 0.1);
  out.push(finding(8, dist <= 0.35 ? 'ok' : 'warn', shares.map((v) => Math.round(v * 100)).join('/'), dist <= 0.35 ? 'Пропорция цветов близка к 60/30/10.' : 'Пропорция цветов далека от 60/30/10 (доминанта, поддержка, акцент).'));
  const look = clipLook(p, c, false), lookEnd = clipLook(p, c, true);
  const mass = Math.max(look.mass, lookEnd.mass);
  if (!c.edits.caption) out.push(finding(10, 'na', `${Math.round(mass * 100)} %`, 'В клипе нет титра.'));
  else if (mass < 1 / 3) out.push(finding(10, 'ok', `${Math.round(mass * 100)} %`, 'Рядом с титром движется меньше трети кадра.'));
  else {
    const k = Math.sqrt(0.3 / mass);
    const tracks: Record<string, TrackEdit> = {};
    for (const t of s.tracks) tracks[t.id] = { ...c.edits.tracks[t.id], scale: Math.round((c.edits.tracks[t.id]?.scale ?? 1) * k * 100) / 100 };
    out.push(finding(10, 'warn', `${Math.round(mass * 100)} %`, 'Движущиеся объекты закрывают больше трети кадра рядом с титром.', { label: `Уменьшить объекты клипа ${c.id} до 30 % кадра`, clip: i, tracks }));
  }
  return out;
}

/** Zoom that brings the main object of a look to scale class index `want`. */
function zoomForClass(look: ClipLook, want: number): number | null {
  if (!look.subject || want < 0 || want >= SCALE_CLASSES.length) return null;
  const mid = [0.08, 0.23, 0.47, 0.72, 0.95][want];
  const z = look.zoom * (mid / look.subject);
  return z >= 0.5 && z <= 4 ? Math.round(z * 100) / 100 : null;
}

/** Onsets in program time: each clip plays the source onsets inside its range, at its speed. */
export function programOnsets(p: Program): number[] {
  const out: number[] = [];
  let start = 0;
  for (const c of p.clips) {
    // A small tolerance: a cut snapped onto an onset keeps it in the clip that starts there.
    for (const o of p.audio?.onsets ?? []) if (o >= c.in - 1e-6 && o < c.out - 1e-6) out.push(start + Math.max(0, o - c.in) / c.speed);
    start += clipDuration(c);
  }
  return out;
}

function canShift(p: Program, i: number, d: number): boolean {
  const A = p.clips[i], B = p.clips[i + 1];
  const sa = shotOf(p, A), sb = shotOf(p, B);
  if (!sa || !sb) return false;
  const aOut = A.out + d * A.speed, bIn = B.in + d * B.speed;
  return aOut <= sa.s1 + 1e-6 && aOut - A.in >= 0.2 && bIn >= sb.s0 - 1e-6 && B.out - bIn >= 0.2;
}

/** Apply a fix to the program (the same change the studio's button makes). */
export function applyFix(p: Program, fix: Fix): Program {
  let q = p;
  if (fix.edits) q = setEdits(q, fix.clip, fix.edits);
  if (fix.speed !== undefined) q = setSpeed(q, fix.clip, fix.speed);
  if (fix.tracks) for (const [id, te] of Object.entries(fix.tracks)) q = setTrackEdit(q, fix.clip, id, te);
  if (fix.shiftCut) {
    const A = q.clips[fix.clip], B = q.clips[fix.clip + 1];
    if (A && B) {
      q = trim(q, fix.clip, 'out', A.out + fix.shiftCut * A.speed);
      q = trim(q, fix.clip + 1, 'in', B.in + fix.shiftCut * B.speed);
    }
  }
  return q;
}
