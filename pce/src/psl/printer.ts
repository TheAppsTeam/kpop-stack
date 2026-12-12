import type { Block, Value } from './ast.ts';

export function printValue(v: Value): string {
  switch (v.kind) {
    case 'number': return `${+v.value.toFixed(6)}${v.unit ?? ''}`;
    case 'string': return JSON.stringify(v.value);
    case 'ident': return v.value;
    case 'time': return `${String(v.hours).padStart(2, '0')}:${String(v.minutes).padStart(2, '0')}`;
    case 'list': return `[${v.items.map(printValue).join(', ')}]`;
  }
}

export function printBlock(b: Block, indent = 0): string {
  const pad = '    '.repeat(indent);
  const head = `${pad}${b.kind}${b.name !== undefined ? `(${JSON.stringify(b.name)})` : ''} {`;
  const lines = [head];
  for (const p of b.props) lines.push(`${pad}    ${p.key}: ${printValue(p.value)}`);
  for (const k of b.keys ?? []) lines.push(`${pad}    ${printValue(k.at)}: ${printValue(k.value)}${k.curve ? ' ' + k.curve : ''}`);
  for (const c of b.children) lines.push(printBlock(c, indent + 1));
  lines.push(`${pad}}`);
  return lines.join('\n');
}

export const printDocument = (blocks: Block[]): string => blocks.map((b) => printBlock(b)).join('\n\n') + '\n';
