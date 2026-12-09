// AI director panel: text request -> PSL scene or patch, with live progress.
import { ClaudeModel, CLAUDE_MODELS, ModelError } from '../ai/claude.ts';
import { direct } from '../ai/director.ts';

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
    const status = line('dim', '…');
    let streamed = 0;
    try {
      const model = new ClaudeModel({ apiKey: keyInput.value.trim(), model: modelSel.value, effort: effortSel.value as 'medium' });
      const r = await direct(model, request, fresh.checked ? null : hooks.getPSL(), {
        signal: controller.signal,
        onEvent: (e) => {
          if (e.type === 'attempt') { streamed = 0; status.textContent = e.attempt === 1 ? `${model.label}: пишу сцену…` : `исправляю (попытка ${e.attempt})…`; }
          if (e.type === 'text') { streamed += e.delta.length; status.textContent = status.textContent!.replace(/ · \d+ симв\.$/, '') + ` · ${streamed} симв.`; }
          if (e.type === 'invalid') line('warn', `Движок отклонил попытку ${e.attempt}:\n${e.errors.join('\n')}`);
        },
      });
      status.remove();
      if (r.ok) {
        hooks.setPSL(r.psl!);
        line('ai', `${r.summary || 'Готово.'}\n(${r.mode === 'patch' ? 'патч' : 'новая сцена'}, попыток: ${r.attempts}${r.warnings.length ? `, предупреждений: ${r.warnings.length}` : ''})`);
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

  go.onclick = run;
  cancel.onclick = () => controller?.abort();
  ask.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) run();
  });
}
