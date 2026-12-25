"""Equation parsing / checking shared by the diagnostics, the process reward, the calculator tool and the curriculum."""
import re

NUM = r"\(?\$?(?:\d[\d,]*(?:\.\d+)?|(?<![\w.])\.\d+)%?\)?"
OP = r"[-+*/x\u00d7\u00f7]"
# `a op b [op c ...] = n` (at least one operator, so prose numbers are not mistaken for equations)
EQ = re.compile(r"((?:" + NUM + r"\s*" + OP + r"\s*)+" + NUM + r")\s*=\s*\$?(-?\d[\d,]*(?:\.\d+)?)")


def safeEval(expr):
    """Evaluate a plain arithmetic expression, None if it is not one (whitelisted characters only)."""
    e = expr.replace(",", "").replace("$", "").replace("%", "")
    e = re.sub(r"(?<=[\d\s)])[x\u00d7](?=[\d\s(])", "*", e).replace("\u00f7", "/")
    if not e.strip() or not re.fullmatch(r"[\d\s.+\-*/()]+", e) or "**" in e:
        return None
    try:
        v = eval(e, {"__builtins__": {}}, {})
        return float(v) if abs(v) < 1e15 else None
    except Exception:
        return None


def close(a, b):
    return abs(a - b) <= max(0.011, 0.01 * abs(b))


def equations(text):
    """[(expr, claimedValue, indexWhereClaimedValueStarts)] for every equation in the text."""
    return [(m.group(1), float(m.group(2).replace(",", "")), m.start(2)) for m in EQ.finditer(text)]


def fmtNum(v: float) -> str:
    """Calculator output format: integers without decimals, otherwise up to 4 decimals trimmed."""
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f"{v:.4f}".rstrip("0").rstrip(".")


def processScore(text):
    """(fraction of arithmetically valid equations, number of equations). 0.0 if there is no equation."""
    text = text.split("Question:")[0]
    ok = []
    for expr, val, _ in equations(text):
        c = safeEval(expr)
        if c is not None:
            ok.append(close(c, val))
    return (sum(ok) / len(ok) if ok else 0.0), len(ok)


def goldMilestones(solution):
    """Intermediate values of a GSM8K reference solution (results of its `<<expr=value>>` steps, last step = the
    final answer is dropped; it is covered by the correctness reward). Duplicates kept once, order preserved."""
    vals = []
    steps = re.findall(r"<<[^=<>]*=\s*(-?[\d.,]+)\s*>>", solution.split("####")[0])
    for s in steps[:-1]:
        try:
            v = float(s.replace(",", "").rstrip("."))
        except ValueError:
            continue
        if not any(close(v, u) and close(u, v) for u in vals):
            vals.append(v)
    return vals


def milestoneScore(text, milestones):
    """Fraction of the reference's intermediate values that appear as the result of an arithmetically VALID equation in
    the model's text. Unlike processScore it cannot be gamed by short trivial equations: only the specific quantities
    the solution needs earn credit, and each counts once. 0.0 if the reference has no intermediate step."""
    if not milestones:
        return 0.0
    text = text.split("Question:")[0]
    got = []
    for expr, val, _ in equations(text):
        c = safeEval(expr)
        if c is not None and close(c, val):
            got.append(val)
    return sum(any(close(g, m) and close(m, g) for g in got) for m in milestones) / len(milestones)


def derivationChain(text):
    """Values on the arithmetic path to the final `####` answer, or None if the answer does not follow from the steps.

    The answer must be the result of a valid equation (an identity like `29*1=29` does not count), and the chain then
    walks back through every earlier valid equation whose result is used as an operand. An easy quantity computed and
    then ignored is not on the chain, so it cannot be farmed for partial credit."""
    text = text.split("Question:")[0]
    answers = re.findall(r"####\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)", text)
    if not answers:
        return None
    answer = float(answers[-1].replace(",", ""))
    steps = []                                                  # (operands, result) of valid, non-identity equations
    for expr, val, _ in equations(text.split("####")[0]):
        c = safeEval(expr)
        operands = [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?|\.\d+", expr)]
        identity = len(operands) == 2 and any(operands[k] == val and operands[1 - k] in (0.0, 1.0) for k in (0, 1))
        if c is not None and close(c, val) and not identity:
            steps.append((operands, val))
    last = next((i for i in range(len(steps) - 1, -1, -1) if abs(steps[i][1] - answer) < 0.011), None)
    if last is None:
        return None
    chain, todo = [], [last]
    while todo:
        i = todo.pop()
        operands, val = steps[i]
        chain.append(val)
        for o in operands:
            j = next((j for j in range(i - 1, -1, -1) if abs(steps[j][1] - o) < 0.011), None)
            if j is not None and j not in todo and steps[j][1] not in chain:
                todo.append(j)
    return chain


def chainMilestoneScore(chain, milestones):
    """Position-weighted share of the reference's intermediate values that lie on the model's derivation chain
    (the i-th reference step has weight i, so the easy first quantity is worth the least)."""
    if not chain or not milestones:
        return 0.0
    hit = sum(i for i, m in enumerate(milestones, 1) if any(close(g, m) and close(m, g) for g in chain))
    return hit / (len(milestones) * (len(milestones) + 1) / 2)
