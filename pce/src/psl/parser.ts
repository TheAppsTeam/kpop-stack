import { type Block, type Diagnostic, type Prop, type Value, PSLError } from './ast.ts';
import { lex, type Token } from './lexer.ts';

/**
 * Grammar:
 *   document := block*
 *   block    := IDENT ( '(' (STRING|IDENT) ')' )? '{' item* '}'
 *   item     := IDENT ':' value | block | key      (',' and ';' are optional separators)
 *   key      := NUMBER[unit] ':' value IDENT?       (keyframes, inside animate("prop") { })
 *   value    := NUMBER[unit] | STRING | IDENT | TIME | '[' value (',' value)* ']'
 */
export function parse(src: string): { blocks: Block[]; diagnostics: Diagnostic[] } {
  try {
    const p = new Parser(lex(src));
    const blocks: Block[] = [];
    while (p.peek().type !== 'eof') blocks.push(p.block());
    return { blocks, diagnostics: [] };
  } catch (e) {
    if (e instanceof PSLError) return { blocks: [], diagnostics: [{ severity: 'error', message: e.message, line: e.line, col: e.col }] };
    throw e;
  }
}

class Parser {
  private pos = 0;
  private toks: Token[];
  constructor(toks: Token[]) {
    this.toks = toks;
  }

  peek(o = 0): Token { return this.toks[Math.min(this.pos + o, this.toks.length - 1)]; }
  next(): Token { return this.toks[this.pos++]; }
  isPunct(t: Token, c: string) { return t.type === 'punct' && t.text === c; }
  expect(c: string): Token {
    const t = this.next();
    if (!this.isPunct(t, c)) throw new PSLError(`expected '${c}' but found '${t.text}'`, t.line, t.col);
    return t;
  }

  block(): Block {
    const head = this.next();
    if (head.type !== 'ident') throw new PSLError(`expected a block name but found '${head.text}'`, head.line, head.col);
    const b: Block = { kind: head.text, props: [], children: [], line: head.line, col: head.col };
    if (this.isPunct(this.peek(), '(')) {
      this.next();
      const n = this.next();
      if (n.type !== 'string' && n.type !== 'ident') throw new PSLError('expected a name in ( )', n.line, n.col);
      b.name = n.text;
      this.expect(')');
    }
    this.expect('{');
    for (;;) {
      const t = this.peek();
      if (this.isPunct(t, '}')) { this.next(); return b; }
      if (this.isPunct(t, ',') || this.isPunct(t, ';')) { this.next(); continue; }
      if (t.type === 'eof') throw new PSLError(`block '${b.kind}' is not closed with '}'`, b.line, b.col);
      if (t.type === 'number' && this.isPunct(this.peek(1), ':')) {
        this.next();
        this.next();
        const value = this.value();
        const c = this.peek();
        let curve: string | undefined;
        // A trailing identifier is the segment's curve, unless it starts the next item.
        if (c.type === 'ident' && !['(', '{', ':'].some((p) => this.isPunct(this.peek(1), p))) curve = this.next().text;
        (b.keys ??= []).push({ at: { kind: 'number', value: t.num!, unit: t.unit }, value, curve, line: t.line, col: t.col });
        continue;
      }
      if (t.type === 'time') throw new PSLError(`a keyframe time needs a unit, e.g. '10s:' (found '${t.text}')`, t.line, t.col);
      if (t.type !== 'ident') throw new PSLError(`unexpected '${t.text}'`, t.line, t.col);
      if (this.isPunct(this.peek(1), ':')) {
        this.next();
        this.next();
        const prop: Prop = { key: t.text, value: this.value(), line: t.line, col: t.col };
        b.props.push(prop);
      } else {
        b.children.push(this.block());
      }
    }
  }

  value(): Value {
    const t = this.next();
    switch (t.type) {
      case 'number': return t.unit ? { kind: 'number', value: t.num!, unit: t.unit } : { kind: 'number', value: t.num! };
      case 'string': return { kind: 'string', value: t.text };
      case 'ident': return { kind: 'ident', value: t.text };
      case 'time': return { kind: 'time', hours: t.hours!, minutes: t.minutes! };
      case 'punct':
        if (t.text === '[') {
          const items: Value[] = [];
          while (!this.isPunct(this.peek(), ']')) {
            if (this.peek().type === 'eof') throw new PSLError("list is not closed with ']'", t.line, t.col);
            if (this.isPunct(this.peek(), ',')) { this.next(); continue; }
            items.push(this.value());
          }
          this.next();
          return { kind: 'list', items };
        }
    }
    throw new PSLError(`expected a value but found '${t.text}'`, t.line, t.col);
  }
}
