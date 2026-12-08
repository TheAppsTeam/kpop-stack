import { PSLError } from './ast.ts';

export type TokType = 'ident' | 'number' | 'string' | 'time' | 'punct' | 'eof';
export interface Token {
  type: TokType;
  text: string;
  num?: number;
  unit?: string;
  hours?: number;
  minutes?: number;
  line: number;
  col: number;
}

const PUNCT = '{}()[]:,;';

export function lex(src: string): Token[] {
  const out: Token[] = [];
  let i = 0, line = 1, col = 1;
  const adv = (n = 1) => {
    for (let k = 0; k < n; k++) {
      if (src[i] === '\n') { line++; col = 1; } else col++;
      i++;
    }
  };
  while (i < src.length) {
    const ch = src[i];
    if (ch === ' ' || ch === '\t' || ch === '\r' || ch === '\n') { adv(); continue; }
    if ((ch === '/' && src[i + 1] === '/') || ch === '#') {
      while (i < src.length && src[i] !== '\n') adv();
      continue;
    }
    const start = { line, col };
    if (PUNCT.includes(ch)) {
      out.push({ type: 'punct', text: ch, ...start });
      adv();
      continue;
    }
    if (ch === '"') {
      adv();
      let s = '';
      while (i < src.length && src[i] !== '"') {
        if (src[i] === '\n') throw new PSLError('unterminated string', start.line, start.col);
        if (src[i] === '\\' && i + 1 < src.length) { adv(); s += src[i] === 'n' ? '\n' : src[i]; adv(); continue; }
        s += src[i];
        adv();
      }
      if (i >= src.length) throw new PSLError('unterminated string', start.line, start.col);
      adv();
      out.push({ type: 'string', text: s, ...start });
      continue;
    }
    const time = /^(\d{1,2}):(\d{2})(?!\d)/.exec(src.slice(i, i + 6));
    if (time) {
      out.push({ type: 'time', text: time[0], hours: +time[1], minutes: +time[2], ...start });
      adv(time[0].length);
      continue;
    }
    const num = /^-?(\d+\.?\d*|\.\d+)([a-zA-Z%]+)?/.exec(src.slice(i, i + 64));
    if (num && (ch !== '-' || /[\d.]/.test(src[i + 1] ?? ''))) {
      out.push({ type: 'number', text: num[0], num: parseFloat(num[1]) * (ch === '-' ? -1 : 1), unit: num[2], ...start });
      adv(num[0].length);
      continue;
    }
    const id = /^[A-Za-z_][A-Za-z0-9_]*/.exec(src.slice(i, i + 128));
    if (id) {
      out.push({ type: 'ident', text: id[0], ...start });
      adv(id[0].length);
      continue;
    }
    throw new PSLError(`unexpected character '${ch}'`, line, col);
  }
  out.push({ type: 'eof', text: '<end of file>', line, col });
  return out;
}
