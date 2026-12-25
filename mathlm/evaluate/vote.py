"""Voting numbers for finished models: greedy excluded, n samples per question at one temperature.

    python -m mathlm.evaluate.vote --split test --out DIR name:format:CKPT [...]      format = program | steps | calc | shots

steps = '####' solutions, calc = the same with the calculator, shots = untrained model with the explicit instruction + 4 examples.
Vote of k = most common answer among the first k samples (ties: sampled first); solved = right at least once in n. Answers go to
DIR/<split>_<name>_n<n>_t<T>.json as one list per question; finished files are only reported.
"""
import argparse
import json
import os
import time

import torch

from mathlm.common import extractAnswer, getModel, getTokenizer
from mathlm.engine import Engine
from mathlm.evaluate.programs import voteOf
from mathlm.fast import loadQuestions
from mathlm.pycode import runCode
from mathlm.calculator import Calculator


def number(text):
    a = extractAnswer(text.split("Question:")[0])
    try:
        return None if a is None else float(a)
    except ValueError:
        return None


def sample(path, fmt, prompts, n, temperature, slots):
    tok = getTokenizer(path)
    model = getModel(path).half().eval()
    if fmt == "shots":
        from mathlm.evaluate.prompted import basePrompts, shots
        ex = shots()
        prompts = [basePrompts(p[len("Question: "):-len("\nAnswer:")], ex)["explicit_4shot"] for p in prompts]
    lens = [len(x) for x in tok(prompts, add_special_tokens = False).input_ids]
    size = (max(lens) + 256 + 127) // 128 * 128
    engine = Engine(model, tok, slots = max(8, slots * 640 // max(640, size) // 8 * 8), maxLen = size)
    _, comps = engine.generate(prompts, n = n, temperature = temperature, calc = Calculator(tok) if fmt == "calc" else None)
    read = (lambda c: runCode(engine.decodeText(c))) if fmt == "program" else (lambda c: number(tok.decode(c, skip_special_tokens = True)))
    return [[read(c) for c in cs] for cs in comps]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs = "+")
    ap.add_argument("--split", default = "test", choices = ["dev", "test"])
    ap.add_argument("--out", required = True)
    ap.add_argument("--n", type = int, default = 32)
    ap.add_argument("--temperature", type = float, default = 0.7)
    ap.add_argument("--slots", type = int, default = 384)
    ap.add_argument("--limit", type = int, default = 0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok = True)
    prompts, golds = loadQuestions(a.split)
    prompts, golds = prompts[:a.limit or None], [float(g) for g in golds[:a.limit or None]]
    right = lambda v, g: v is not None and abs(v - g) < 1e-4
    for spec in a.models:
        name, fmt, path = spec.split(":", 2)
        f, t = f"{a.out}/{a.split}_{name}_n{a.n}_t{a.temperature}.json", time.time()
        if not os.path.exists(f):
            torch.manual_seed(0)
            vals = sample(path, fmt, prompts, a.n, a.temperature, a.slots)
            json.dump(vals, open(f + ".tmp", "w"))
            os.replace(f + ".tmp", f)
            torch.cuda.empty_cache()
        vals = json.load(open(f))
        N = len(golds)
        line = ", ".join(f"{k}: {sum(right(voteOf(v[:k]), g) for v, g in zip(vals, golds)) / N:.2%}" for k in (1, 4, 8, 16, 32) if k <= a.n)
        each = sum(right(x, g) for v, g in zip(vals, golds) for x in v) / N / a.n
        print(f"VOTE {name}: {line} | solved in {a.n}: {sum(any(right(x, g) for x in v) for v, g in zip(vals, golds)) / N:.2%} | "
              f"single sample, mean {each:.2%} | {time.time() - t:.0f}s, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush = True)


if __name__ == "__main__":
    main()
