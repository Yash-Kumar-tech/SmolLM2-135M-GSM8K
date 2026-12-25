// A tiny, safe interpreter for the Python subset the model writes. Port of pycode.py (the training-time reward), so the app
// computes exactly what the model was trained against. Nothing is ever passed to eval().
//
// Python tells ints from floats (range(), indexing, round()), so numbers carry an `int` flag.

const MAX_OPS = 5000;
const MAX_ABS = 1e15;
const MAX_LIST = 1000;
const MAX_CHARS = 4000;

export interface Num {
  v: number;
  int: boolean;
}
export type Value = Num | Value[];

/** Shown to the user, so messages are plain English. */
export class CodeError extends Error {}

const fail = (msg: string): never => {
  throw new CodeError(msg);
};
const num = (v: number, int: boolean): Num => ({ v, int });
const bool = (b: boolean): Num => num(b ? 1 : 0, true);
const isNum = (x: Value): x is Num => !Array.isArray(x);
const truthy = (x: Value) => (isNum(x) ? x.v !== 0 : x.length > 0);

// ---------------------------------------------------------------- tokens

type Tok = { k: 'num' | 'str' | 'name' | 'op' | 'nl' | 'indent' | 'dedent' | 'end'; s: string; line: number };

const KEYWORDS = new Set(
  ('False None True and as assert async await break class continue def del elif else except finally for from global if import ' +
    'in is lambda nonlocal not or pass raise return try while with yield').split(' ')
);
const NUMBER = /(?:0[xX][\da-fA-F]+|(?:\d(?:_?\d)*)?\.\d(?:_?\d)*(?:[eE][+-]?\d+)?|\d(?:_?\d)*\.?(?:[eE][+-]?\d+)?)/y;
const NAME = /[A-Za-z_\u0080-\uffff][\w\u0080-\uffff]*/y;
const TEXT = /'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*"/y;
const OP = /\*\*=|\/\/=|\*\*|\/\/|[+\-*/%]=|==|!=|<=|>=|->|[+\-*/%<>=()[\],:;.]/y;

function tokenize(src: string): Tok[] {
  const out: Tok[] = [];
  const indents = [0];
  let depth = 0; // open brackets: newlines and indentation inside them mean nothing
  let joined = false; // the previous line ended with a backslash
  src.split(/\r\n|\r|\n/).forEach((text, i) => {
    const line = i + 1;
    let p = 0;
    while (text[p] === ' ' || text[p] === '\t') p++;
    if (!depth && !joined) {
      if (p === text.length || text[p] === '#') return;
      const width = text.slice(0, p).replace(/\t/g, '        ').length;
      if (width > indents[indents.length - 1]) {
        indents.push(width);
        out.push({ k: 'indent', s: '', line });
      }
      while (width < indents[indents.length - 1]) {
        indents.pop();
        out.push({ k: 'dedent', s: '', line });
      }
      if (width !== indents[indents.length - 1]) fail('uneven indentation');
    }
    joined = false;
    while (p < text.length) {
      const ch = text[p];
      if (ch === ' ' || ch === '\t') {
        p++;
        continue;
      }
      if (ch === '#') break;
      if (ch === '\\' && p === text.length - 1) {
        joined = true;
        break;
      }
      let m: RegExpExecArray | null = null;
      for (const [re, k] of [[NUMBER, 'num'], [NAME, 'name'], [TEXT, 'str'], [OP, 'op']] as const) {
        re.lastIndex = p;
        m = re.exec(text);
        if (m) {
          if (k === 'num' && /[\w.]/.test(text[p + m[0].length] ?? '')) fail(`cannot read "${text.slice(p, p + m[0].length + 1)}"`);
          out.push({ k, s: m[0], line });
          break;
        }
      }
      if (!m) fail(`unexpected character "${ch}"`);
      const s = m![0];
      if (s === '(' || s === '[') depth++;
      if (s === ')' || s === ']') depth--;
      p += s.length;
    }
    if (!depth && !joined) out.push({ k: 'nl', s: '', line });
  });
  if (depth || joined) fail('unfinished line');
  const line = out.length ? out[out.length - 1].line : 1;
  while (indents.pop()) out.push({ k: 'dedent', s: '', line });
  out.push({ k: 'end', s: '', line });
  return out;
}

// ---------------------------------------------------------------- syntax tree

type Expr =
  | { t: 'num'; v: Num }
  | { t: 'text' } // only an error if it is ever evaluated
  | { t: 'name'; id: string }
  | { t: 'bin'; op: string; a: Expr; b: Expr }
  | { t: 'un'; op: string; a: Expr }
  | { t: 'bool'; and: boolean; xs: Expr[] }
  | { t: 'cmp'; a: Expr; ops: string[]; xs: Expr[] }
  | { t: 'if'; test: Expr; a: Expr; b: Expr }
  | { t: 'list'; xs: Expr[] }
  | { t: 'sub'; a: Expr; i: Expr }
  | { t: 'call'; fn: string; math: boolean; args: Expr[] };

type Target = { t: 'name'; id: string } | { t: 'list'; xs: Target[] };

type Stmt = { line: number; end: number } & (
  | { t: 'assign'; targets: Target[]; e: Expr }
  | { t: 'aug'; id: string; op: string; e: Expr }
  | { t: 'if'; test: Expr; body: Stmt[]; else: Stmt[] }
  | { t: 'for'; target: Target; e: Expr; body: Stmt[] }
  | { t: 'while'; test: Expr; body: Stmt[] }
  | { t: 'return'; e: Expr }
  | { t: 'break' | 'continue' | 'pass' }
);

class Parser {
  /** index of the current token */
  p = 0;
  private ts: Tok[];
  constructor(ts: Tok[]) {
    this.ts = ts;
  }

  private get cur() {
    return this.ts[this.p];
  }
  private kind(k: Tok['k']) {
    return this.cur.k === k;
  }
  private is(s: string) {
    return this.cur.s === s && (this.cur.k === 'op' || this.cur.k === 'name');
  }
  private eat(s: string) {
    if (!this.is(s)) return false;
    this.p++;
    return true;
  }
  private need(s: string) {
    if (!this.eat(s)) fail(`expected "${s}"`);
  }

  program(): Stmt[] {
    const out: Stmt[] = [];
    while (this.cur.k !== 'end') out.push(...this.stmt());
    return out;
  }

  private stmt(): Stmt[] {
    const line = this.cur.line;
    const at = <S>(s: S) => ({ ...s, line, end: this.ts[this.p - 1].line });
    if (this.eat('if')) return [this.ifRest(line)];
    if (this.eat('while')) {
      const test = this.expr();
      const body = this.block();
      if (this.is('else')) fail('loops with "else" are not supported');
      return [at({ t: 'while' as const, test, body })];
    }
    if (this.eat('for')) {
      const target = this.target(this.exprList(true));
      this.need('in');
      const e = this.exprList();
      const body = this.block();
      if (this.is('else')) fail('loops with "else" are not supported');
      return [at({ t: 'for' as const, target, e, body })];
    }
    return this.simpleLine();
  }

  private ifRest(line: number): Stmt {
    const test = this.expr();
    const body = this.block();
    let other: Stmt[] = [];
    const next = this.cur.line;
    if (this.eat('elif')) other = [this.ifRest(next)];
    else if (this.eat('else')) other = this.block();
    return { t: 'if', test, body, else: other, line, end: this.ts[this.p - 1].line };
  }

  private block(): Stmt[] {
    this.need(':');
    if (!this.kind('nl')) return this.simpleLine();
    this.p++;
    if (!this.kind('indent')) fail('expected an indented block');
    this.p++;
    const out: Stmt[] = [];
    while (!this.kind('dedent')) out.push(...this.stmt());
    this.p++;
    return out;
  }

  private simpleLine(): Stmt[] {
    const out = [this.simple()];
    while (this.eat(';')) if (this.cur.k !== 'nl') out.push(this.simple());
    if (this.cur.k !== 'nl') fail(`cannot read "${this.cur.s || 'this line'}"`);
    this.p++;
    return out;
  }

  private simple(): Stmt {
    const line = this.cur.line;
    const at = <S>(s: S) => ({ ...s, line, end: this.ts[this.p - 1].line });
    for (const t of ['break', 'continue', 'pass'] as const) if (this.eat(t)) return at({ t });
    if (this.eat('return')) return at({ t: 'return' as const, e: this.exprList() });
    let e = this.exprList();
    if (this.eat(':')) {
      this.expr(); // the annotation of `x: int = 3` is ignored
      this.need('=');
      return at({ t: 'assign' as const, targets: [this.target(e)], e: this.exprList() });
    }
    if (this.cur.k === 'op' && /^(\*\*|\/\/|[+\-*/%])=$/.test(this.cur.s)) {
      const op = this.cur.s.slice(0, -1);
      this.p++;
      if (e.t !== 'name') return fail('cannot assign to this');
      return at({ t: 'aug' as const, id: e.id, op, e: this.exprList() });
    }
    const targets: Target[] = [];
    while (this.eat('=')) {
      targets.push(this.target(e));
      e = this.exprList();
    }
    if (!targets.length) fail('this line does not set a variable');
    return at({ t: 'assign' as const, targets, e });
  }

  private target(e: Expr): Target {
    if (e.t === 'name') return e;
    if (e.t === 'list') return { t: 'list', xs: e.xs.map((x) => this.target(x)) };
    return fail('cannot assign to this');
  }

  /** `a, b` without brackets is a tuple. In a `for` target, `in` must end the list. */
  private exprList(noIn = false): Expr {
    const one = () => (noIn ? this.arith() : this.expr());
    const first = one();
    if (!this.is(',')) return first;
    const xs = [first];
    while (this.eat(',')) {
      if (this.cur.k === 'nl' || this.is('=') || this.is('in')) break;
      xs.push(one());
    }
    return { t: 'list', xs };
  }

  private expr(): Expr {
    const a = this.or();
    if (!this.eat('if')) return a;
    const test = this.or();
    this.need('else');
    return { t: 'if', test, a, b: this.expr() };
  }
  private or(): Expr {
    const xs = [this.and()];
    while (this.eat('or')) xs.push(this.and());
    return xs.length > 1 ? { t: 'bool', and: false, xs } : xs[0];
  }
  private and(): Expr {
    const xs = [this.not()];
    while (this.eat('and')) xs.push(this.not());
    return xs.length > 1 ? { t: 'bool', and: true, xs } : xs[0];
  }
  private not(): Expr {
    return this.eat('not') ? { t: 'un', op: 'not', a: this.not() } : this.compare();
  }
  private compare(): Expr {
    const a = this.arith();
    const ops: string[] = [];
    const xs: Expr[] = [];
    while (this.cur.k === 'op' && /^([<>]=?|[=!]=)$/.test(this.cur.s)) {
      ops.push(this.cur.s);
      this.p++;
      xs.push(this.arith());
    }
    return ops.length ? { t: 'cmp', a, ops, xs } : a;
  }
  private binary(next: () => Expr, ops: RegExp): Expr {
    let a = next();
    while (this.cur.k === 'op' && ops.test(this.cur.s)) {
      const op = this.cur.s;
      this.p++;
      a = { t: 'bin', op, a, b: next() };
    }
    return a;
  }
  private arith(): Expr {
    return this.binary(() => this.term(), /^[+-]$/);
  }
  private term(): Expr {
    return this.binary(() => this.factor(), /^(\*|\/|\/\/|%)$/);
  }
  private factor(): Expr {
    for (const op of ['-', '+']) if (this.eat(op)) return { t: 'un', op, a: this.factor() };
    const a = this.postfix();
    return this.eat('**') ? { t: 'bin', op: '**', a, b: this.factor() } : a; // binds tighter than a minus on its left
  }

  private postfix(): Expr {
    let e = this.atom();
    for (;;) {
      if (this.is('.')) {
        this.p++;
        const fn = this.cur.s;
        this.p++;
        if (e.t !== 'name' || e.id !== 'math' || !this.is('(')) fail(`".${fn}" is not supported`);
        this.p++;
        e = { t: 'call', fn, math: true, args: this.args(')') };
      } else if (this.eat('(')) {
        if (e.t !== 'name') return fail('only simple function calls are supported');
        e = { t: 'call', fn: e.id, math: false, args: this.args(')') };
      } else if (this.eat('[')) {
        const i = this.exprList();
        this.need(']');
        e = { t: 'sub', a: e, i };
      } else return e;
    }
  }

  private args(close: string): Expr[] {
    const xs: Expr[] = [];
    while (!this.eat(close)) {
      xs.push(this.expr());
      if (!this.is(close)) this.need(',');
    }
    return xs;
  }

  private atom(): Expr {
    const { k, s } = this.cur;
    this.p++;
    if (k === 'num') {
      const clean = s.replace(/_/g, '');
      const int = /^(0[xX][\da-fA-F]+|\d+)$/.test(clean);
      if (int && /^0\d*[1-9]/.test(clean)) fail('numbers cannot start with 0');
      return { t: 'num', v: num(Number(clean), int) };
    }
    if (k === 'str') return { t: 'text' };
    if (s === 'True' || s === 'False') return { t: 'num', v: bool(s === 'True') };
    if (k === 'name' && !KEYWORDS.has(s)) return { t: 'name', id: s };
    if (k === 'op' && s === '(') {
      if (this.eat(')')) return { t: 'list', xs: [] };
      const e = this.expr();
      if (this.eat(')')) return e;
      this.need(',');
      return { t: 'list', xs: [e, ...this.args(')')] };
    }
    if (k === 'op' && s === '[') return { t: 'list', xs: this.args(']') };
    return fail(s ? `cannot read "${s}"` : 'unfinished line');
  }
}

// ---------------------------------------------------------------- numbers, the way Python does them

function check(x: Num): Num {
  if (!(Math.abs(x.v) <= MAX_ABS)) fail('the number is too large');
  return x;
}

function mod(a: number, b: number): number {
  if (b === 0) fail('division by zero');
  const m = a % b;
  return m !== 0 && m < 0 !== b < 0 ? m + b : m;
}

function floorDiv(a: number, b: number): number {
  if (b === 0) fail('division by zero');
  let m = a % b;
  let d = (a - m) / b;
  if (m !== 0 && m < 0 !== b < 0) d -= 1;
  const f = Math.floor(d);
  return d - f > 0.5 ? f + 1 : f;
}

function power(a: Num, b: Num): Num {
  if (Math.abs(b.v) > 64 || (a.v !== 0 && Math.abs(b.v) * Math.log10(Math.max(Math.abs(a.v), 1e-300)) > 15)) fail('the power is too large');
  if (a.v === 0 && b.v < 0) fail('division by zero');
  if (a.v < 0 && !Number.isInteger(b.v)) fail('root of a negative number');
  if (a.int && b.int && b.v >= 0) {
    let r = 1;
    for (let i = 0; i < b.v; i++) r *= a.v;
    return num(r, true);
  }
  return num(Math.pow(a.v, b.v), false);
}

function binop(op: string, a: Value, b: Value): Num {
  if (!isNum(a) || !isNum(b)) return fail('only numbers can be calculated with');
  const int = a.int && b.int;
  switch (op) {
    case '+':
      return check(num(a.v + b.v, int));
    case '-':
      return check(num(a.v - b.v, int));
    case '*':
      return check(num(a.v * b.v, int));
    case '/':
      if (b.v === 0) fail('division by zero');
      return check(num(a.v / b.v, false));
    case '//':
      return check(num(floorDiv(a.v, b.v), int));
    case '%':
      return check(num(mod(a.v, b.v), int));
    default:
      return check(power(a, b));
  }
}

/** Python rounds exact halves to the even neighbour. */
function roundInt(v: number): number {
  const f = Math.floor(v);
  const d = v - f;
  return d < 0.5 || (d === 0.5 && f % 2 === 0) ? f : f + 1;
}

function round(x: Num, digits?: Num): Num {
  if (!digits) return num(roundInt(x.v), true);
  if (!digits.int) return fail('round() needs a whole number of digits');
  const n = digits.v;
  if (n < 0) {
    const p = 10 ** -n;
    const r = roundInt(x.v / p) * p;
    return num(r, x.int);
  }
  if (x.int || n > 30) return x;
  const exact = Math.abs(x.v).toFixed(Math.min(100, n + 60)); // enough digits to see an exact half
  const cut = exact.indexOf('.') + 1 + n;
  let s = Math.abs(x.v).toFixed(n);
  if (/^50*$/.test(exact.slice(cut))) {
    const down = exact.slice(0, cut).replace(/\.$/, '');
    if (Number(down[down.length - 1]) % 2 === 0) s = down;
  }
  return num(Math.sign(x.v) * Number(s), false);
}

const gcd = (a: number, b: number): number => (b ? gcd(b, a % b) : Math.abs(a));

function callFn(name: string, math: boolean, args: Value[]): Value {
  const nums = () => args.map((a) => (isNum(a) ? a : fail(`${name}() needs numbers`)));
  const one = () => (args.length === 1 ? nums()[0] : fail(`${name}() takes one number`));
  const rootOf = (x: Num) => (x.v < 0 ? fail('root of a negative number') : num(Math.sqrt(x.v), false));
  switch (name) {
    case 'ceil':
      return num(Math.ceil(one().v), true);
    case 'floor':
      return num(Math.floor(one().v), true);
    case 'sqrt':
      return rootOf(one());
  }
  if (math) {
    if (name === 'fabs') return num(Math.abs(one().v), false);
    if (name === 'gcd') {
      const xs = nums();
      if (xs.some((x) => !x.int)) fail('gcd() needs whole numbers');
      return num(xs.reduce((g, x) => gcd(g, x.v), 0), true);
    }
    return fail(`math.${name}() is not supported`);
  }
  switch (name) {
    case 'int':
      return args.length ? num(Math.trunc(one().v), true) : num(0, true);
    case 'float':
      return args.length ? num(one().v, false) : num(0, false);
    case 'abs':
      return num(Math.abs(one().v), one().int);
    case 'round': {
      const xs = nums();
      return xs.length === 1 || xs.length === 2 ? round(xs[0], xs[1]) : fail('round() takes one or two numbers');
    }
    case 'len':
      return args.length === 1 && !isNum(args[0]) ? num(args[0].length, true) : fail('len() needs a list');
    case 'sum': {
      const [xs, start] = args;
      if (args.length < 1 || args.length > 2 || isNum(xs)) return fail('sum() needs a list');
      return xs.reduce<Num>(
        (a, x) => (isNum(x) ? num(a.v + x.v, a.int && x.int) : fail('sum() needs numbers')),
        start === undefined ? num(0, true) : isNum(start) ? start : fail('sum() needs numbers')
      );
    }
    case 'min':
    case 'max': {
      const xs = args.length === 1 ? args[0] : args;
      if (isNum(xs) || !xs.length) return fail(`${name}() needs a list`);
      const ns = xs.map((x) => (isNum(x) ? x : fail(`${name}() needs numbers`)));
      return ns.reduce((a, x) => ((name === 'min' ? x.v < a.v : x.v > a.v) ? x : a));
    }
    case 'range': {
      const xs = nums();
      if (xs.length < 1 || xs.length > 3 || xs.some((x) => !x.int)) return fail('range() needs whole numbers');
      const [a, b] = xs.length === 1 ? [0, xs[0].v] : [xs[0].v, xs[1].v];
      const step = xs[2]?.v ?? 1;
      if (step === 0) fail('range() step cannot be 0');
      const n = Math.max(0, Math.ceil((b - a) / step));
      if (n > MAX_LIST) fail('range() is too long');
      return Array.from({ length: n }, (_, i) => num(a + i * step, true));
    }
  }
  return fail(`${name}() is not supported`);
}

const sameValue = (a: Value, b: Value): boolean =>
  isNum(a) ? isNum(b) && a.v === b.v : !isNum(b) && a.length === b.length && a.every((x, i) => sameValue(x, b[i]));

function compareOp(op: string, a: Value, b: Value): boolean {
  if (op === '==') return sameValue(a, b);
  if (op === '!=') return !sameValue(a, b);
  if (!isNum(a) || !isNum(b)) return fail('only numbers can be compared');
  return op === '<' ? a.v < b.v : op === '<=' ? a.v <= b.v : op === '>' ? a.v > b.v : a.v >= b.v;
}

// ---------------------------------------------------------------- running

class Signal {
  kind: 'return' | 'break' | 'continue';
  constructor(kind: Signal['kind']) {
    this.kind = kind;
  }
}

class Interp {
  env = new Map<string, Value>();
  /** last value set on each source line */
  trace = new Map<number, Value>();
  line = 0;
  private ops = 0;

  private tick() {
    if (++this.ops > MAX_OPS) fail('the program runs for too long');
  }

  ev(e: Expr): Value {
    this.tick();
    switch (e.t) {
      case 'num':
        return check(e.v);
      case 'text':
        return fail('text values are not supported');
      case 'name':
        return this.env.get(e.id) ?? fail(`"${e.id}" is used before it is set`);
      case 'bin':
        return binop(e.op, this.ev(e.a), this.ev(e.b));
      case 'un': {
        const v = this.ev(e.a);
        if (e.op === 'not') return bool(!truthy(v));
        if (!isNum(v)) return fail('only numbers can be calculated with');
        return num(e.op === '-' ? -v.v : v.v, v.int);
      }
      case 'bool': {
        let v: Value = bool(e.and);
        for (const x of e.xs) {
          v = this.ev(x);
          if (truthy(v) !== e.and) break;
        }
        return v;
      }
      case 'cmp': {
        let left = this.ev(e.a);
        for (let i = 0; i < e.ops.length; i++) {
          const right = this.ev(e.xs[i]);
          if (!compareOp(e.ops[i], left, right)) return bool(false);
          left = right;
        }
        return bool(true);
      }
      case 'if':
        return this.ev(truthy(this.ev(e.test)) ? e.a : e.b);
      case 'list':
        return e.xs.map((x) => this.ev(x));
      case 'sub': {
        const seq = this.ev(e.a);
        const i = this.ev(e.i);
        if (isNum(seq) || !isNum(i) || !i.int) return fail('only lists can be indexed');
        return seq[i.v < 0 ? i.v + seq.length : i.v] ?? fail('the list has no such item');
      }
      case 'call': {
        const v = callFn(e.fn, e.math, e.args.map((a) => this.ev(a)));
        return isNum(v) ? check(v) : v;
      }
    }
  }

  private assign(t: Target, v: Value) {
    if (t.t === 'name') {
      this.env.set(t.id, v);
      return;
    }
    if (isNum(v) || v.length !== t.xs.length) return fail('the number of names and values differs');
    t.xs.forEach((x, i) => this.assign(x, v[i]));
  }

  run(body: Stmt[]) {
    for (const s of body) {
      this.line = s.line;
      this.tick();
      switch (s.t) {
        case 'assign': {
          const v = this.ev(s.e);
          for (const t of s.targets) this.assign(t, v);
          this.trace.set(s.end, v);
          break;
        }
        case 'aug': {
          const v = binop(s.op, this.env.get(s.id) ?? fail(`"${s.id}" is used before it is set`), this.ev(s.e));
          this.env.set(s.id, v);
          this.trace.set(s.end, v);
          break;
        }
        case 'if':
          this.run(truthy(this.ev(s.test)) ? s.body : s.else);
          break;
        case 'for': {
          const xs = this.ev(s.e);
          if (isNum(xs)) return fail('for needs a list');
          let i = 0;
          this.loop(s.body, () => {
            if (i >= xs.length) return false;
            this.assign(s.target, xs[i++]);
            return true;
          });
          break;
        }
        case 'while':
          this.loop(s.body, () => truthy(this.ev(s.test)));
          break;
        case 'return': {
          const v = this.ev(s.e);
          this.env.set('result', v);
          this.trace.set(s.end, v);
          throw new Signal('return');
        }
        case 'break':
        case 'continue':
          throw new Signal(s.t);
      }
    }
  }

  private loop(body: Stmt[], next: () => boolean) {
    for (;;) {
      this.tick();
      if (!next()) return;
      try {
        this.run(body);
      } catch (e) {
        if (!(e instanceof Signal) || e.kind === 'return') throw e;
        if (e.kind === 'break') return;
      }
    }
  }
}

export interface RunResult {
  /** final value of `result`; null if the program is not valid or never sets a number */
  value: number | null;
  /** value set on each line (1-based), up to the point where the program stopped */
  trace: Map<number, Value>;
  error: { line: number; message: string } | null;
}

export function runProgram(src: string): RunResult {
  let line = 0;
  let it: Interp | null = null;
  try {
    if (src.length > MAX_CHARS) fail('the program is too long');
    const toks = tokenize(src);
    const parser = new Parser(toks);
    let body: Stmt[];
    try {
      body = parser.program();
    } catch (e) {
      line = toks[Math.min(parser.p, toks.length - 1)].line;
      throw e;
    }
    it = new Interp();
    try {
      it.run(body);
    } catch (e) {
      if (!(e instanceof Signal)) throw e;
      if (e.kind !== 'return') fail(`"${e.kind}" outside a loop`);
    }
    const r = it.env.get('result');
    const value = r !== undefined && isNum(r) && Number.isFinite(r.v) ? r.v : null;
    return { value, trace: it.trace, error: null };
  } catch (e) {
    const known = e instanceof CodeError || e instanceof RangeError; // RangeError: nested too deeply
    if (!known) throw e;
    const message = e instanceof CodeError ? e.message : 'the program is too complex';
    return { value: null, trace: it?.trace ?? new Map(), error: { line: it ? it.line : line, message } };
  }
}

/** For display: at most 4 decimals, thousands separators. */
export function format(v: Value): string {
  if (!isNum(v)) return `[${v.slice(0, 6).map(format).join(', ')}${v.length > 6 ? ', …' : ''}]`;
  return formatNumber(v.v);
}
export const formatNumber = (v: number) =>
  (Object.is(v, -0) ? 0 : v).toLocaleString('en-US', { maximumFractionDigits: v !== 0 && Math.abs(v) < 0.001 ? 8 : 4 });
