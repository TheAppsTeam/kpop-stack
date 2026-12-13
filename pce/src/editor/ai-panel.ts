// AI director panel: text request -> PSL scene or patch, with live progress.
import { ClaudeModel, CLAUDE_MODELS, ModelError } from '../ai/claude.ts';
import { direct, type SceneReview } from '../ai/director.ts';
import { reviewWithSheet, type Sheet } from '../ai/sheet.ts';
import { Renderer } from '../render/renderer.ts';

const KEY = 'pce.anthropicKey';

export function setupAIPanel(hooks: { getPSL: () => string; setPSL: (psl: string) => void }) {
  const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
  const ask = $<HTMLTextAreaElement>('ask');
  const go = $<HTMLButtonElement>('askBtn');
  const cancel = $<HTMLButtonElement>('cancelBtn');
  const log = $('aiLog');
  const keyInput = $<HTMLInputElement>('apiKey');
  const remember = $<HTMLInputElement>('rememberKey');
  const modelSel = $<HTMLSelectElement>('aiModel');
  const effortSel = $<HTMLSelectElement>('aiEffort');
  const fresh = $<HTMLInputElement>('freshScene');
  const reviewBox = $<HTMLInputElement>('aiReview');
  // The frames for the review are rendered headless, apart from the preview.
  let reviewRenderer: Promise<Renderer> | null = null;

  for (const m of CLAUDE_MODELS) modelSel.add(new Option(m, m));
  keyInput.value = localStorage.getItem(KEY) ?? sessionStorage.getItem(KEY) ?? '';
  remember.checked = !!localStorage.getItem(KEY);
  const saveKey = () => {
    sessionStorage.setItem(KEY, keyInput.value);
    if (remember.checked) localStorage.setItem(KEY, keyInput.value);
    else localStorage.removeItem(KEY);
  };
  keyInput.onchange = saveKey;
  remember.onchange = saveKey;

  const line = (cls: string, text: string) => {
    const el = document.createElement('div');
    el.className = cls;
    el.textContent = text;
    log.append(el);
    log.scrollTop = log.scrollHeight;
    return el;
  };

  let controller: AbortController | null = null;
  const run = async () => {
    const request = ask.value.trim();
    if (!request || controller) return;
    if (!keyInput.value.trim()) {
      line('err', 'Нужен API-ключ Anthropic: откройте «Model settings».');
      ($('aiSettings') as HTMLDetailsElement).open = true;
      return;
    }
    saveKey();
    controller = new AbortController();
    go.disabled = true;
    cancel.disabled = false;
    line('you', request);
    let status = line('dim', '…');
    let streamed = 0;
    let reviewing = false;
    const review = async (scene: Parameters<typeof reviewWithSheet>[1]): Promise<SceneReview> => {
      status.textContent = 'рендерю кадры для проверки…';
      reviewRenderer ??= Renderer.create(null);
      reviewRenderer.catch(() => { reviewRenderer = null; });
      return reviewWithSheet(await reviewRenderer, scene);
    };
    try {
      const model = new ClaudeModel({ apiKey: keyInput.value.trim(), model: modelSel.value, effort: effortSel.value as 'medium' });
      const r = await direct(model, request, fresh.checked ? null : hooks.getPSL(), {
        signal: controller.signal,
        review: reviewBox.checked ? review : undefined,
        onEvent: (e) => {
          if (e.type === 'attempt') {
            streamed = 0;
            status.textContent = e.attempt === 1 ? `${model.label}: пишу сцену…` : reviewing ? 'смотрю на кадры…' : `исправляю (попытка ${e.attempt})…`;
            reviewing = false;
          }
          if (e.type === 'text') { streamed += e.delta.length; status.textContent = status.textContent!.replace(/ · \d+ симв\.$/, '') + ` · ${streamed} симв.`; }
          if (e.type === 'invalid') line('warn', `Движок отклонил попытку ${e.attempt}:\n${e.errors.join('\n')}`);
          if (e.type === 'review') {
            reviewing = true;
            status.remove();
            sheetLine(e.review as SceneReview & { sheet?: Sheet });
            status = line('dim', '…');
          }
          if (e.type === 'verdict') {
            const head = { good: 'Кадры в порядке', revised: 'После проверки кадров исправил', kept: 'Исправление после проверки не прошло движок, оставил сцену как была' }[e.verdict];
            line(e.verdict === 'kept' ? 'warn' : 'ai', `${head}${e.note && e.verdict !== 'kept' ? `: ${e.note}` : '.'}`);
          }
          if (e.type === 'reviewError') line('warn', `Проверка кадров не удалась (${e.message}); сцена принята без неё.`);
        },
      });
      status.remove();
      if (r.ok) {
        hooks.setPSL(r.psl!);
        line('ai', `${r.summary || 'Готово.'}\n(${r.mode === 'patch' ? 'патч' : 'новая сцена'}, запросов к модели: ${r.attempts}${r.reviews ? `, проверок кадров: ${r.reviews}${r.revised ? ', сцена исправлена' : ''}` : ''}${r.warnings.length ? `, предупреждений: ${r.warnings.length}` : ''})`);
        ask.value = '';
      } else {
        line('err', `Не удалось получить корректную сцену за ${r.attempts} попытки. Последние ошибки:\n${r.errors.join('\n')}`);
      }
    } catch (e) {
      status.remove();
      line('err', e instanceof ModelError ? e.message : `Ошибка: ${(e as Error).message}`);
    } finally {
      controller = null;
      go.disabled = false;
      cancel.disabled = true;
    }
  };

  /** The contact sheet in the log: the picture (click: full size) and the measurements. */
  function sheetLine(rv: SceneReview & { sheet?: Sheet }) {
    const el = document.createElement('div');
    el.className = 'sheet';
    if (rv.sheet) {
      const img = document.createElement('img');
      img.src = URL.createObjectURL(rv.sheet.blob);
      img.alt = 'Контактный лист кадров';
      img.onclick = () => window.open(img.src, '_blank');
      el.append(img);
    }
    const d = document.createElement('details');
    const sum = document.createElement('summary');
    sum.textContent = rv.problems ? `Проверка кадров: проблем ${rv.problems}` : 'Проверка кадров: движок проблем не нашёл';
    const pre = document.createElement('div');
    pre.textContent = rv.text;
    d.append(sum, pre);
    el.append(d);
    log.append(el);
    log.scrollTop = log.scrollHeight;
  }

  go.onclick = run;
  cancel.onclick = () => controller?.abort();
  ask.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) run();
  });
}
