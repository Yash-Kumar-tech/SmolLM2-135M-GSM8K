"""Solutions as short Python programs, run by a tiny interpreter (never by exec).

A solution is flat code that ends by setting `result`:
    eggs = 16 - 3 - 4
    result = eggs * 2
`runCode` walks the syntax tree itself and only knows numbers, lists, if/for/while and a few functions. There is no
attribute access, import, string or file handling, and work and number size are bounded, so model output is safe to run.
"""
import ast
import math
import operator

MAX_OPS, MAX_ABS, MAX_LIST = 5000, 1e15, 1000


class CodeError(Exception):
    pass


class _Return(Exception):
    pass


class _Break(Exception):
    pass


class _Continue(Exception):
    pass


BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
       ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
CMP = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt,
       ast.GtE: operator.ge}
FUNCS = {"int": int, "float": float, "round": round, "abs": abs, "min": min, "max": max, "sum": sum, "len": len,
         "ceil": math.ceil, "floor": math.floor, "sqrt": math.sqrt}
MATH = {"ceil": math.ceil, "floor": math.floor, "sqrt": math.sqrt, "gcd": math.gcd, "fabs": math.fabs}


def _isNum(v):
    return isinstance(v, (int, float))          # bool is an int, which is what Python does too


class _Interp:
    def __init__(self):
        self.env, self.ops = {}, 0

    def check(self, v):
        if _isNum(v) and not (abs(v) <= MAX_ABS):          # also catches nan
            raise CodeError("number too large")
        return v

    def tick(self):
        self.ops += 1
        if self.ops > MAX_OPS:
            raise CodeError("too much work")

    def binop(self, op, a, b):
        if not (_isNum(a) and _isNum(b)):
            raise CodeError("numbers only")
        if op is ast.Pow:
            if abs(b) > 64 or (a != 0 and abs(b) * math.log10(max(abs(a), 1e-300)) > 15):
                raise CodeError("power too large")
            v = a ** b
            if isinstance(v, complex):
                raise CodeError("complex")
            return self.check(v)
        if op not in BIN:
            raise CodeError(op.__name__)
        return self.check(BIN[op](a, b))

    def ev(self, e):
        self.tick()
        t = type(e)
        if t is ast.Constant:
            if not _isNum(e.value):
                raise CodeError("constant")
            return self.check(e.value)
        if t is ast.Name:
            if e.id not in self.env:
                raise CodeError(f"undefined {e.id}")
            return self.env[e.id]
        if t is ast.BinOp:
            return self.binop(type(e.op), self.ev(e.left), self.ev(e.right))
        if t is ast.UnaryOp:
            v = self.ev(e.operand)
            if isinstance(e.op, ast.Not):
                return not v
            if not _isNum(v):
                raise CodeError("numbers only")
            return -v if isinstance(e.op, ast.USub) else +v
        if t is ast.BoolOp:
            v = None
            for x in e.values:
                v = self.ev(x)
                if bool(v) != isinstance(e.op, ast.And):
                    break
            return v
        if t is ast.Compare:
            left = self.ev(e.left)
            for op, r in zip(e.ops, e.comparators):
                right = self.ev(r)
                if type(op) not in CMP or not CMP[type(op)](left, right):
                    if type(op) not in CMP:
                        raise CodeError("comparison")
                    return False
                left = right
            return True
        if t is ast.IfExp:
            return self.ev(e.body if self.ev(e.test) else e.orelse)
        if t in (ast.List, ast.Tuple):
            return [self.ev(x) for x in e.elts]
        if t is ast.Subscript:
            seq, i = self.ev(e.value), self.ev(e.slice)
            if not isinstance(seq, list) or not isinstance(i, int):
                raise CodeError("subscript")
            return seq[i]
        if t is ast.Call:
            return self.call(e)
        raise CodeError(t.__name__)

    def call(self, e):
        f = e.func
        if isinstance(f, ast.Name):
            name, fn = f.id, FUNCS.get(f.id)
        elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "math":
            name, fn = f.attr, MATH.get(f.attr)
        else:
            raise CodeError("call")
        if e.keywords or any(isinstance(a, ast.Starred) for a in e.args):
            raise CodeError("arguments")
        args = [self.ev(a) for a in e.args]
        if name == "range" and isinstance(f, ast.Name):
            if not 1 <= len(args) <= 3 or not all(isinstance(a, int) for a in args):
                raise CodeError("range")
            r = range(*args)
            if len(r) > MAX_LIST:
                raise CodeError("range too long")
            return list(r)
        if fn is None:
            raise CodeError(f"function {name}")
        return self.check(fn(*args))

    def assign(self, target, v):
        if isinstance(target, ast.Name):
            self.env[target.id] = v
        elif isinstance(target, (ast.Tuple, ast.List)):
            if not isinstance(v, list) or len(v) != len(target.elts):
                raise CodeError("unpack")
            for t, x in zip(target.elts, v):
                self.assign(t, x)
        else:
            raise CodeError("assignment target")

    def run(self, body):
        for s in body:
            self.tick()
            t = type(s)
            if t is ast.Assign:
                v = self.ev(s.value)
                for target in s.targets:
                    self.assign(target, v)
            elif t is ast.AnnAssign and s.value is not None:
                self.assign(s.target, self.ev(s.value))
            elif t is ast.AugAssign and isinstance(s.target, ast.Name):
                self.env[s.target.id] = self.binop(type(s.op), self.ev(s.target), self.ev(s.value))
            elif t is ast.If:
                self.run(s.body if self.ev(s.test) else s.orelse)
            elif t in (ast.For, ast.While) and not s.orelse:
                self.loop(s)
            elif t is ast.Return and s.value is not None:
                self.env["result"] = self.ev(s.value)
                raise _Return
            elif t is ast.Break:
                raise _Break
            elif t is ast.Continue:
                raise _Continue
            elif t is ast.Pass:
                pass
            else:
                raise CodeError(t.__name__)

    def loop(self, s):
        items = iter(self.ev(s.iter)) if isinstance(s, ast.For) else None
        while True:
            self.tick()
            if items is not None:
                try:
                    self.assign(s.target, next(items))
                except StopIteration:
                    return
            elif not self.ev(s.test):
                return
            try:
                self.run(s.body)
            except _Continue:
                continue
            except _Break:
                return


def runCode(text):
    """Value of `result` after running the program, or None if it is not a valid program with a numeric result."""
    if len(text) > 4000:
        return None
    try:
        tree = ast.parse(text.strip())
        it = _Interp()
        try:
            it.run(tree.body)
        except _Return:
            pass
        v = it.env.get("result")
        return float(v) if _isNum(v) and math.isfinite(v) else None
    except (CodeError, _Break, _Continue, SyntaxError, ValueError, TypeError, ArithmeticError, IndexError,
            RecursionError, MemoryError):
        return None


def codeCorrect(text, gold):
    v = runCode(text)
    try:
        return v is not None and abs(v - float(gold)) < 1e-4
    except ValueError:
        return False


def flattenProgram(code):
    """TinyGSM function -> flat program: no header, docstring, prints, imports, blank or empty-comment lines."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if len(fns) != 1:
        return None
    lines, drop = code.split("\n"), set()
    body = fns[0].body
    for i, s in enumerate(body):
        isDoc = i == 0 and isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)
        isPrint = isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and getattr(s.value.func, "id", "") == "print"
        isReturn = isinstance(s, ast.Return) and isinstance(s.value, ast.Name) and s.value.id == "result"
        if isDoc or isPrint or isReturn or isinstance(s, (ast.Import, ast.ImportFrom)):
            drop.update(range(s.lineno, s.end_lineno + 1))
    indent = body[0].col_offset
    out = []
    for n in range(body[0].lineno, fns[0].end_lineno + 1):
        line = lines[n - 1].rstrip()
        if n in drop or line.strip() in ("", "#"):
            continue
        if line[:indent].strip():
            return None
        out.append(line[indent:])
    return "\n".join(out) or None
