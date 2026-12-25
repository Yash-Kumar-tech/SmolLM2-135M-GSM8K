"""Arithmetic curriculum data (stage 0 of SFT): short drills in the same Question/Answer/#### format.

Two sources, mixed:
  * every equation that appears in the *training-pool* gold solutions (so the operand/result distribution matches
    GSM8K; dev and test solutions are never read), and
  * synthetic drills: 1-4 digit add/sub, 1x3 and 2x2 digit multiplication, exact division, two-operator expressions.
Usage: python -m mathlm.data.drills --out runs/arith.jsonl [--nSynthetic 20000]
"""
import argparse
import random

from mathlm.arith import equations, fmtNum, safeEval
from mathlm.dataset import GSM8KDataset
from mathlm.common import saveJsonl

EOS = "<|endoftext|>"


def drill(expr: str, result: str):
    return {"prompt": f"Question: Compute {expr}.\nAnswer:", "completion": f" {expr} = {result}\n#### {result}{EOS}",
            "gold": result}


def synthetic(rng: random.Random):
    k = rng.choice(["add", "sub", "mul1", "mul2", "div", "two"])
    d = lambda n: rng.randint(10 ** (n - 1) if n > 1 else 0, 10 ** n - 1)
    if k == "add":
        a, b, op = d(rng.randint(1, 4)), d(rng.randint(1, 4)), "+"
    elif k == "sub":
        a, b, op = d(rng.randint(1, 4)), d(rng.randint(1, 4)), "-"
        if a < b and rng.random() < 0.9:
            a, b = b, a
    elif k == "mul1":
        a, b, op = rng.randint(2, 12), d(rng.randint(1, 3)), "*"
    elif k == "mul2":
        a, b, op = d(2), d(2), "*"
    elif k == "div":
        b = rng.randint(2, 12)
        a, op = b * d(rng.randint(1, 3)), "/"
    else:  # two operators with small numbers
        a, b, c = d(rng.randint(1, 2)), d(rng.randint(1, 2)), d(rng.randint(1, 2))
        o1, o2 = rng.choice("+-*"), rng.choice("+-*")
        expr = f"{a} {o1} {b} {o2} {c}"
        return expr, fmtNum(safeEval(expr))
    expr = f"{a} {op} {b}"
    return expr, fmtNum(safeEval(expr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default = "runs/arith.jsonl")
    ap.add_argument("--nSynthetic", type = int, default = 20000)
    ap.add_argument("--seed", type = int, default = 0)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    rows, seen = [], set()
    pool = GSM8KDataset("train")           # training pool only
    for i in range(len(pool)):
        for expr, val, valStart in equations(pool[i]["completion"]):
            c = safeEval(expr)
            if c is None or abs(c - val) > 0.011 * max(1, abs(val)):
                continue                    # skip gold equations that are rounded / oddly parsed
            res = fmtNum(c)
            if (expr, res) not in seen:
                seen.add((expr, res))
                rows.append(drill(expr, res))
    nPool = len(rows)
    for _ in range(a.nSynthetic):
        expr, res = synthetic(rng)
        rows.append(drill(expr, res))
    rng.shuffle(rows)
    saveJsonl(a.out, rows)
    print(f"{len(rows)} drills ({nPool} from pool equations, {a.nSynthetic} synthetic) -> {a.out}")
    for r in rows[:4]:
        print(repr(r["prompt"]), repr(r["completion"]))


if __name__ == "__main__":
    main()
