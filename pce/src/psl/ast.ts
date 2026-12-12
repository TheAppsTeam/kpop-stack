// Procedural Scene Language (PSL) syntax tree.

export type Value =
  | { kind: 'number'; value: number; unit?: string }
  | { kind: 'string'; value: string }
  | { kind: 'ident'; value: string }
  | { kind: 'time'; hours: number; minutes: number }
  | { kind: 'list'; items: Value[] };

export interface Prop {
  key: string;
  value: Value;
  line: number;
  col: number;
}

/** A keyframe inside animate("prop") { ... }: `10s: value curve?`. */
export interface KeyItem {
  at: Value & { kind: 'number' };
  value: Value;
  curve?: string;
  line: number;
  col: number;
}

export interface Block {
  kind: string;
  name?: string;
  props: Prop[];
  children: Block[];
  keys?: KeyItem[];
  line: number;
  col: number;
}

export interface Diagnostic {
  severity: 'error' | 'warning';
  message: string;
  line: number;
  col: number;
}

export class PSLError extends Error {
  line: number;
  col: number;
  constructor(message: string, line: number, col: number) {
    super(message);
    this.line = line;
    this.col = col;
  }
}
