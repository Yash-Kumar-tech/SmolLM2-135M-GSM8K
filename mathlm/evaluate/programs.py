"""Evaluate program-writing checkpoints: greedy, and optionally majority voting over n samples.

    python -m mathlm.evaluate.programs --split dev --out DIR name=CKPT [name=CKPT ...] [--n 32 --temperature 0.7]

Greedy results go to DIR/<split>_<name>.jsonl in the format of evaluate/worked.py, so mcnemar/wilson comparisons still work.
Use --split test only for finished models; settings are chosen on dev.
"""
import argparse
import json
import os
import time
from collections import Counter

import torch

from mathlm.common import getModel, getTokenizer
from mathlm.engine import Engine
from mathlm.evaluate.worked import mcnemar, wilson
from mathlm.fast import evalCode, loadQuestions
from mathlm.pycode import runCode


def voteOf(values):
    """Most common result (rounded to 4 decimals) among programs that ran; ties go to the earliest."""
    c = Counter(round(v, 4) for v in values if v is not None)
    return c.most_common(1)[0][0] if c else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs = "+", help = "name=path; the first one is the baseline of the paired tests")
    ap.add_argument("--split", default = "dev", choices = ["dev", "test"])
    ap.add_argument("--out", required = True)
    ap.add_argument("--n", type = int, default = 0)
    ap.add_argument("--temperature", type = float, default = 0.7)
    ap.add_argument("--slots", type = int, default = 256)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok = True)
    prompts, golds = loadQuestions(a.split)
    base = None
    for spec in a.models:
        name, path = spec.split("=", 1)
        torch.manual_seed(0)
        tok = getTokenizer(path)
        engine = Engine(getModel(path).eval(), tok, slots = a.slots)
        t = time.time()
        acc, runs, texts, ok = evalCode(engine, prompts, golds)
        with open(f"{a.out}/{a.split}_{name}.jsonl", "w", encoding = "utf-8") as fh:
            for i, (x, g, c) in enumerate(zip(texts, golds, ok)):
                fh.write(json.dumps({"i": i, "gold": g, "pred": runCode(x), "correct": c, "format": runCode(x) is not None,
                                     "text": x}) + "\n")
        lo, hi = wilson(sum(ok), len(ok))
        base = base or ok
        b, c = sum(x and not y for x, y in zip(ok, base)), sum(y and not x for x, y in zip(ok, base))
        print(f"{a.split} {name}: greedy {acc:.2%} [{lo:.1%}, {hi:.1%}], runs {runs:.1%}, vs first: {b}/{c} p={mcnemar(b, c):.3f}, "
              f"{time.time() - t:.0f}s", flush = True)
        if a.n:
            t = time.time()
            _, comps = engine.generate(prompts, n = a.n, temperature = a.temperature)
            vals = [[runCode(engine.decodeText(c)) for c in cs] for cs in comps]
            right = lambda v, g: v is not None and abs(v - float(g)) < 1e-4
            line = []
            for k in (1, 4, 8, 16, 32, 64):
                if k <= a.n:
                    line.append(f"{k}: {sum(right(voteOf(v[:k]), g) for v, g in zip(vals, golds)) / len(golds):.2%}")
            solved = sum(any(right(x, g) for x in v) for v, g in zip(vals, golds)) / len(golds)
            print(f"  vote at T={a.temperature}: {', '.join(line)} | right at least once in {a.n}: {solved:.1%}, "
                  f"{time.time() - t:.0f}s", flush = True)
            json.dump(vals, open(f"{a.out}/{a.split}_{name}_n{a.n}_t{a.temperature}.json", "w"))
        del engine
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
