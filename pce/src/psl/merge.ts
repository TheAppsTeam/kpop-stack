import type { Block } from './ast.ts';

/**
 * Partial scene updates. An AI (or a user) sends only what changes:
 *
 *   environment { weather: snow }                    -> sets one property
 *   vehicle("taxi") { color: yellow }                -> adds or edits a named block
 *   vehicle("hero_car") { remove: true }             -> deletes a block
 *   environment { animate("time") { 30s: 03:00 } }  -> adds or replaces one keyframe
 *
 * Top-level patch blocks other than `scene` are applied inside the scene.
 */
export function applyPatch(base: Block[], patch: Block[]): Block[] {
  const doc = structuredClone(base);
  let scene = doc.find((b) => b.kind === 'scene');
  if (!scene) {
    scene = { kind: 'scene', name: 'Untitled', props: [], children: [], line: 0, col: 0 };
    doc.push(scene);
  }
  for (const p of patch) {
    if (p.kind === 'scene') mergeInto(scene, p);
    else mergeInto(scene, { kind: 'scene', props: [], children: [p], line: p.line, col: p.col });
  }
  return doc;
}

function mergeInto(target: Block, patch: Block): void {
  if (patch.kind === target.kind && patch.name !== undefined) target.name = patch.name;
  for (const p of patch.props) {
    const i = target.props.findIndex((t) => t.key === p.key);
    if (i >= 0) target.props[i] = structuredClone(p);
    else target.props.push(structuredClone(p));
  }
  // Keyframes merge by time: a key at an existing time replaces it, others are added.
  if (patch.keys?.length) {
    const keys = [...(target.keys ?? [])];
    const at = (k: { at: { value: number; unit?: string } }) => `${k.at.value}${k.at.unit ?? 's'}`;
    for (const k of patch.keys) {
      const i = keys.findIndex((x) => at(x) === at(k));
      if (i >= 0) keys[i] = structuredClone(k);
      else keys.push(structuredClone(k));
    }
    target.keys = keys;
  }
  for (const c of patch.children) {
    const i = target.children.findIndex((t) => t.kind === c.kind && (t.name ?? '') === (c.name ?? ''));
    const remove = c.props.some((p) => p.key === 'remove' && p.value.kind === 'ident' && p.value.value === 'true');
    if (remove) {
      if (i >= 0) target.children.splice(i, 1);
    } else if (i >= 0) {
      mergeInto(target.children[i], c);
    } else {
      target.children.push(structuredClone(c));
    }
  }
}
