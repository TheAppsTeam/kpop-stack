import { test } from 'node:test';
import assert from 'node:assert/strict';
import { fileStem, filmSnippet, pageHTML } from '../src/openfilm/html.ts';
import { encodeWAV } from '../src/audio/wav.ts';

test('OpenFilm page: one self-contained file with the scene and the bundle', () => {
  const psl = 'scene "A" { duration 5s }\n';
  const html = pageHTML({ psl, script: 'const s = "</script>"; window.x = 1;', title: 'Rock & <Roll>' });
  assert.match(html, /^<!doctype html>/);
  assert.match(html, /<title>Rock &amp; &lt;Roll&gt;<\/title>/);
  assert.match(html, /<canvas id="pce"><\/canvas>/);
  assert.ok(html.includes('<script type="text/psl" id="pce-scene">\nscene "A" { duration 5s }\n</script>'));
  // the bundle's own "</script" must not close its element
  assert.ok(html.includes('const s = "<\\/script>"'));
  assert.equal(html.match(/<\/script>/g)!.length, 2);
  assert.doesNotMatch(html, /src=|href=/, 'no other files');
  assert.throws(() => pageHTML({ psl: 'x </SCRIPT>', script: '', title: '' }), /<\/script/);
});

test('OpenFilm page: file names and film.html clips', () => {
  assert.equal(fileStem('Mountain Lake'), 'mountain-lake');
  assert.equal(fileStem('  Dawn Run #2!  '), 'dawn-run-2');
  assert.equal(fileStem('Майский вечер'), 'майский-вечер');
  assert.equal(fileStem('Crème brûlée'), 'crème-brûlée');
  assert.equal(fileStem('***'), 'scene');
  assert.equal(filmSnippet('lake'),
    '<section>\n  <iframe src="lake.html"></iframe>\n</section>\n<section>\n  <audio src="lake.wav"></audio>\n</section>');
  assert.equal(filmSnippet('lake', 12.5, false), '<section>\n  <iframe src="lake.html" at="12.5"></iframe>\n</section>');
});

test('WAV: 16-bit PCM, interleaved, clipped', () => {
  const left = new Float32Array([0, 1, -1, 0.5, 2]);
  const right = new Float32Array([-0.5, 0, 0.25, -2, -1]);
  const wav = encodeWAV({ numberOfChannels: 2, sampleRate: 48000, length: 5, getChannelData: (c) => (c ? right : left) });
  const v = new DataView(wav.buffer);
  const str = (at: number, n: number) => String.fromCharCode(...wav.subarray(at, at + n));
  assert.equal(wav.length, 44 + 5 * 2 * 2);
  assert.equal(str(0, 4), 'RIFF');
  assert.equal(v.getUint32(4, true), wav.length - 8);
  assert.equal(str(8, 8), 'WAVEfmt ');
  assert.equal(v.getUint32(16, true), 16);
  assert.equal(v.getUint16(20, true), 1); // PCM
  assert.equal(v.getUint16(22, true), 2);
  assert.equal(v.getUint32(24, true), 48000);
  assert.equal(v.getUint32(28, true), 48000 * 4);
  assert.equal(v.getUint16(32, true), 4);
  assert.equal(v.getUint16(34, true), 16);
  assert.equal(str(36, 4), 'data');
  assert.equal(v.getUint32(40, true), 20);
  const samples = Array.from({ length: 10 }, (_, i) => v.getInt16(44 + i * 2, true));
  assert.deepEqual(samples, [0, -16384, 32767, 0, -32768, 8192, 16384, -32768, 32767, -32768]);
});
