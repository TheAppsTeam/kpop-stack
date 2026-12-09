import { test } from 'node:test';
import assert from 'node:assert/strict';
import { direct, extractPSL, type ChatTurn, type SceneModel } from '../src/ai/director.ts';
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
  const feedback = m.calls[1].at(-1)!.content;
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
  assert.match(m.calls[0][0].content, /Current scene:/);
});

test('a patch without a current scene is rejected', async () => {
  const m = new Scripted('```psl-patch\nenvironment { weather: snow }\n```', SCENE('environment { weather: snow }'));
  const r = await direct(m, 'снег', null);
  assert.ok(r.ok);
  assert.equal(r.attempts, 2);
  assert.match(m.calls[1].at(-1)!.content, /no current scene/);
});

test('a broken camera reference in a patch is reported against the merged scene', async () => {
  const current = 'scene("City") {\n    vehicle("car") { }\n}\n';
  const m = new Scripted('```psl-patch\ncamera { target: truck }\n```', '```psl-patch\ncamera { target: car }\n```');
  const r = await direct(m, 'камера на грузовик', current);
  assert.ok(r.ok);
  assert.match(m.calls[1].at(-1)!.content, /target 'truck' does not exist[\s\S]*after your patch/);
});

test('the loop gives up after maxAttempts', async () => {
  const m = new Scripted('nothing', 'still nothing');
  const r = await direct(m, 'x', null, { maxAttempts: 2 });
  assert.equal(r.ok, false);
  assert.equal(r.attempts, 2);
  assert.match(r.errors[0], /No ```psl-scene/);
});
