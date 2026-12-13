// Make an OpenFilm page from a PSL scene: one self-contained HTML file (engine + scene) to put
// into an OpenFilm project beside its film.html.
//   npm run build && node scripts/openfilm-page.ts examples/mountain-lake.psl [out.html]
// The soundtrack (scene.wav) is rendered by the browser: PCE Studio, Export › OpenFilm clip.
import { readFileSync, writeFileSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { fileStem, filmSnippet, pageHTML } from '../src/openfilm/html.ts';
import { compile } from '../src/psl/compile.ts';

const [input, output] = process.argv.slice(2);
if (!input) {
  console.error('usage: node scripts/openfilm-page.ts scene.psl [out.html]');
  process.exit(2);
}
const psl = readFileSync(input, 'utf8');
const r = compile(psl);
for (const d of r.diagnostics) console.error(`${input}:${d.line}:${d.col}: ${d.severity}: ${d.message}`);
if (!r.scene || r.diagnostics.some((d) => d.severity === 'error')) process.exit(1);

const bundle = join(dirname(fileURLToPath(import.meta.url)), '..', 'dist', 'openfilm.js');
let script: string;
try {
  script = readFileSync(bundle, 'utf8');
} catch {
  console.error(`${bundle} is missing: run npm run build first.`);
  process.exit(1);
}
const stem = fileStem(r.scene.name || basename(input, '.psl'));
const out = output ?? `${stem}.html`;
writeFileSync(out, pageHTML({ psl, script, title: r.scene.name || stem }));
console.log(`${out}: ${r.scene.duration} s. In film.html:\n${filmSnippet(basename(out, '.html'), 0, false)}`);
