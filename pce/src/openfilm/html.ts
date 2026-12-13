// A self-contained OpenFilm page: the engine bundle and the scene in one HTML file, to drop into
// an OpenFilm project next to its film.html. No network, no other files.

export interface PageParts {
  /** The scene in PSL. */
  psl: string;
  /** dist/openfilm.js, the page's engine bundle. */
  script: string;
  /** For <title>. */
  title: string;
}

const escapeText = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

export function pageHTML({ psl, script, title }: PageParts): string {
  if (/<\/script/i.test(psl)) throw new Error('The scene contains "</script", which cannot be put inside the page.');
  // "</script" in the bundle would end its <script> element early; "<\/script" means the same in JS.
  const js = script.replace(/<\/script/gi, '<\\/script');
  return `<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="generator" content="PCE (Procedural Cinematic Engine)">
<title>${escapeText(title)}</title>
<style>html, body { margin: 0; height: 100%; background: #000; overflow: hidden; } #pce { display: block; width: 100vw; height: 100vh; }</style>
</head>
<body>
<canvas id="pce"></canvas>
<script type="text/psl" id="pce-scene">
${psl.trim()}
</script>
<script type="module">
${js}
</script>
</body>
</html>
`;
}

/** A file name from a scene name: "Mountain Lake" -> "mountain-lake". */
export function fileStem(name: string): string {
  return name.toLowerCase().normalize('NFC').replace(/[^\p{L}\p{N}]+/gu, '-').replace(/^-+|-+$/g, '') || 'scene';
}

/** The clips to put into film.html: the shot and its sound, at the same second. */
export function filmSnippet(stem: string, at = 0, withSound = true): string {
  const a = at ? ` at="${at}"` : '';
  return `<section>\n  <iframe src="${stem}.html"${a}></iframe>\n</section>` +
    (withSound ? `\n<section>\n  <audio src="${stem}.wav"${a}></audio>\n</section>` : '');
}
