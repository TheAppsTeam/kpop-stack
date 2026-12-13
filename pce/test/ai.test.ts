import { test } from 'node:test';
import assert from 'node:assert/strict';
import { direct, extractPSL, textOf, type ChatTurn, type SceneModel } from '../src/ai/director.ts';
import { systemPrompt } from '../src/ai/prompt.ts';
import { SCHEMA } from '../src/psl/compile.ts';

/** A fake model that replays scripted answers and records what it was sent. */
class Scripted implements SceneModel {
  readonly label = 'scripted';
  calls: ChatTurn[][] = [];
  private replies: string[];
  constructor(...replies: string[]) { this.replies = replies; }
  async complete(_system: string, turns: ChatTurn[]): Promise<string> {
    this.calls.push(structuredClone(turns));
    const r = this.replies.shift();
    if (r === undefined) throw new Error('no more scripted replies');
    return r;
  }
}

const SCENE = (body: string) => `Готово.\n\`\`\`psl-scene\nscene("Test") {\n${body}\n}\n\`\`\``;

test('the system prompt lists every block and property of the schema', () => {
  const p = systemPrompt();
  for (const [kind, spec] of Object.entries(SCHEMA)) {
    assert.ok(p.includes(kind), kind);
    for (const key of Object.keys(spec.props)) assert.ok(p.includes(`    ${key}:`), `${kind}.${key}`);
  }
});

test('extractPSL takes the last fenced block and the leading sentence', () => {
  const ex = extractPSL('Сделал снег.\n```psl-patch\nenvironment { weather: snow }\n```');
  assert.deepEqual(ex, { mode: 'patch', code: 'environment { weather: snow }\n', summary: 'Сделал снег.' });
  assert.equal(extractPSL('no code here'), null);
});

test('a valid scene is accepted on the first attempt', async () => {
  const m = new Scripted(SCENE('environment { weather: rain time: 22:00 }'));
  const r = await direct(m, 'ночной дождь', null);
  assert.ok(r.ok);
  assert.equal(r.mode, 'scene');
  assert.equal(r.attempts, 1);
  assert.equal(r.scene!.environment.weather, 'rain');
  assert.equal(r.summary, 'Готово.');
});

test('engine errors are fed back and the model repairs its PSL', async () => {
  const m = new Scripted(SCENE('environment { wether: rain }'), SCENE('environment { weather: rain }'));
  const events: string[] = [];
  const r = await direct(m, 'дождь', null, { onEvent: (e) => events.push(e.type) });
  assert.ok(r.ok);
  assert.equal(r.attempts, 2);
  const feedback = textOf(m.calls[1].at(-1)!.content);
  assert.match(feedback, /unknown property 'wether'/);
  assert.match(feedback, /did you mean 'weather'/);
  assert.match(feedback, /> wether: rain/);
  assert.deepEqual(events, ['attempt', 'invalid', 'attempt']);
});

test('a patch is merged into the current scene', async () => {
  const current = 'scene("City") {\n    environment { time: 23:30 weather: rain }\n    vehicle("car") { color: black }\n}\n';
  const m = new Scripted('Добавил снег и такси.\n```psl-patch\nenvironment { weather: snow }\nvehicle("taxi") { color: yellow }\n```');
  const r = await direct(m, 'снег и такси', current);
  assert.ok(r.ok);
  assert.equal(r.mode, 'patch');
  assert.equal(r.scene!.environment.weather, 'snow');
  assert.equal(r.scene!.environment.time, 23.5);
  assert.deepEqual(r.scene!.vehicles.map((v) => v.name), ['car', 'taxi']);
  assert.match(textOf(m.calls[0][0].content), /Current scene:/);
});

test('a patch without a current scene is rejected', async () => {
  const m = new Scripted('```psl-patch\nenvironment { weather: snow }\n```', SCENE('environment { weather: snow }'));
  const r = await direct(m, 'снег', null);
  assert.ok(r.ok);
  assert.equal(r.attempts, 2);
  assert.match(textOf(m.calls[1].at(-1)!.content), /no current scene/);
});

test('a broken camera reference in a patch is reported against the merged scene', async () => {
  const current = 'scene("City") {\n    vehicle("car") { }\n}\n';
  const m = new Scripted('```psl-patch\ncamera { target: truck }\n```', '```psl-patch\ncamera { target: car }\n```');
  const r = await direct(m, 'камера на грузовик', current);
  assert.ok(r.ok);
  assert.match(textOf(m.calls[1].at(-1)!.content), /target 'truck' does not exist[\s\S]*after your patch/);
});

test('the loop gives up after maxAttempts', async () => {
  const m = new Scripted('nothing', 'still nothing');
  const r = await direct(m, 'x', null, { maxAttempts: 2 });
  assert.equal(r.ok, false);
  assert.equal(r.attempts, 2);
  assert.match(r.errors[0], /No ```psl-scene/);
});

const SHEET = { type: 'image' as const, mediaType: 'image/jpeg' as const, data: '/9j/AAAA' };
const lookAt = (problems = 0) => async () => ({ text: '- t=0.05s (shot 1): "car" 12 m away, 40% of the frame height', images: [SHEET], problems });

test('review: the model looks at the contact sheet and accepts its scene', async () => {
  const m = new Scripted(SCENE('environment { weather: rain }'), 'LOOKS GOOD — красная машина под дождём, в фокусе.');
  const events: string[] = [];
  const r = await direct(m, 'машина под дождём', null, { review: lookAt(), onEvent: (e) => events.push(e.type) });
  assert.ok(r.ok);
  assert.equal(r.attempts, 2);
  assert.equal(r.reviews, 1);
  assert.equal(r.revised, false);
  assert.equal(r.reviewNote, 'красная машина под дождём, в фокусе.');
  assert.equal(r.summary, 'Готово.');
  assert.deepEqual(events, ['attempt', 'review', 'attempt', 'verdict']);
  // Picture first, then the measurements and the request.
  const ask = m.calls[1].at(-1)!;
  assert.equal(ask.role, 'user');
  assert.ok(Array.isArray(ask.content));
  assert.deepEqual(ask.content[0], SHEET);
  assert.match(textOf(ask.content), /contact sheet[\s\S]*40% of the frame height[\s\S]*"машина под дождём"[\s\S]*LOOKS GOOD/);
  assert.equal(m.calls[1].at(-2)!.role, 'assistant');
});

test('review: the model patches what it saw, against its own scene', async () => {
  const m = new Scripted(
    SCENE('environment { weather: rain }\n    vehicle("car") { }\n    camera { target: car movement: follow }'),
    'Машину не видно за домами: ставлю камеру ниже.\n```psl-patch\ncamera { movement: dolly_in }\n```',
  );
  const seen: string[] = [];
  const r = await direct(m, 'машина', null, { review: async (_s, psl) => { seen.push(psl); return lookAt(1)(); } });
  assert.ok(r.ok);
  assert.equal(r.revised, true);
  assert.equal(r.reviewNote, 'Машину не видно за домами: ставлю камеру ниже.');
  assert.equal(r.scene!.cameras[0].movement, 'dolly_in');
  assert.equal(r.scene!.environment.weather, 'rain');
  assert.match(r.psl!, /dolly_in/);
  assert.equal(seen.length, 1);
  assert.match(seen[0], /follow/);
});

test('review: a broken revision keeps the valid scene', async () => {
  const m = new Scripted(SCENE('environment { weather: rain }'), '```psl-patch\nenvironment { wether: snow }\n```', '```psl-patch\nnope {\n```');
  const verdicts: string[] = [];
  const r = await direct(m, 'дождь', null, { maxAttempts: 2, review: lookAt(), onEvent: (e) => { if (e.type === 'verdict') verdicts.push(e.verdict); } });
  assert.ok(r.ok);
  assert.equal(r.attempts, 3);
  assert.equal(r.revised, false);
  assert.equal(r.scene!.environment.weather, 'rain');
  assert.deepEqual(verdicts, ['kept']);
});

test('review: a failing or skipped review never costs the scene', async () => {
  const failing = new Scripted(SCENE('environment { weather: rain }'));
  const errors: string[] = [];
  const r1 = await direct(failing, 'дождь', null, {
    review: async () => { throw new Error('GPU lost'); },
    onEvent: (e) => { if (e.type === 'reviewError') errors.push(e.message); },
  });
  assert.ok(r1.ok);
  assert.equal(r1.reviews, 0);
  assert.deepEqual(errors, ['GPU lost']);
  const skipped = new Scripted(SCENE('environment { weather: rain }'));
  const r2 = await direct(skipped, 'дождь', null, { review: async () => null });
  assert.ok(r2.ok);
  assert.equal(r2.attempts, 1);
  assert.equal(r2.reviews, 0);
});

test('review: several rounds look at the revised scene again', async () => {
  const m = new Scripted(SCENE('environment { weather: rain }'), 'Снег.\n```psl-patch\nenvironment { weather: snow }\n```', 'LOOKS GOOD. Снег идёт.');
  const seen: string[] = [];
  const r = await direct(m, 'снег', null, { maxReviews: 2, review: async (s) => { seen.push(s.environment.weather); return lookAt()(); } });
  assert.ok(r.ok);
  assert.equal(r.reviews, 2);
  assert.equal(r.revised, true);
  assert.equal(r.reviewNote, 'Снег идёт.');
  assert.deepEqual(seen, ['rain', 'snow']);
  assert.equal(r.scene!.environment.weather, 'snow');
});
