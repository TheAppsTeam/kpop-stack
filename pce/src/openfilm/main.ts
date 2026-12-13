// Entry of an OpenFilm page (dist/openfilm.js). The scene comes from the page itself,
// <script type="text/psl" id="pce-scene">, or from ?scene=<url> (relative to the page).
import { compileScene, createFilmPage, selfPlay } from './page.ts';

async function sceneSource(): Promise<string> {
  const inline = document.getElementById('pce-scene');
  if (inline?.textContent?.trim()) return inline.textContent;
  const url = new URLSearchParams(location.search).get('scene');
  if (!url) throw new Error('PCE scene: no <script type="text/psl" id="pce-scene"> and no ?scene= in the URL.');
  const res = await fetch(new URL(url, location.href));
  if (!res.ok) throw new Error(`PCE scene: ${url}: HTTP ${res.status}`);
  return res.text();
}

function canvas(): HTMLCanvasElement {
  let c = document.getElementById('pce') as HTMLCanvasElement | null;
  if (!c) {
    c = document.createElement('canvas');
    c.id = 'pce';
    document.body.append(c);
  }
  return c;
}

try {
  const page = createFilmPage(compileScene(await sceneSource()), canvas());
  (window as unknown as { film: unknown }).film = page;
  if (!(window as unknown as { filmHost?: unknown }).filmHost) void selfPlay(page);
} catch (e) {
  // A host reports uncaught errors; a person opening the page sees it too.
  document.body.insertAdjacentHTML('beforeend', `<pre style="color:#f66;font:14px monospace;padding:16px;white-space:pre-wrap"></pre>`);
  document.body.lastElementChild!.textContent = (e as Error).message;
  throw e;
}
