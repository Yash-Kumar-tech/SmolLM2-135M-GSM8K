"""More GRPO questions from TinyGSM: draw questions, sample answers, keep those the model solves only some of the time.

    python -m mathlm.data.rl_pool draw  --data PACK --out questions.jsonl --n 120000
    python -m mathlm.data.rl_pool score --questions questions.jsonl --ckpt CKPT --out scored_0.jsonl --part 0 --parts 2

`score` adds `passes` (right answers out of n) and `topWrong` (how many samples agree on the same wrong result).
`usablePool` picks from the scored files; the reference answers come from GPT-3.5 programs, so some are wrong: a question where
the samples agree on another result more often than on the reference is dropped.
"""
import argparse
import glob
import json
import time
from collections import Counter


def usablePool(files, lo = 1, hi = 6, agree = 4):
    rows = [json.loads(l) for f in sorted(files) for l in open(f, encoding = "utf-8")]
    keep = [r for r in rows if lo <= r["passes"] <= hi and not (r["topWrong"] >= agree and r["topWrong"] > r["passes"])]
    return keep, len(rows)


def score(values, gold):
    """(number equal to gold, size of the largest group of samples sharing one wrong result)"""
    right = [v is not None and abs(v - gold) < 1e-4 for v in values]
    wrong = Counter(round(v, 4) for v, r in zip(values, right) if v is not None and not r)
    return sum(right), max(wrong.values(), default = 0)


def draw(a):
    from mathlm.common import getTokenizer
    from mathlm.sft.programs import loadData
    from mathlm.pycode import runCode
    tok = getTokenizer()
    seqs, plens, _ = loadData(a.data, a.n, seed = 7)
    with open(a.out, "w", encoding = "utf-8") as fh:
        kept = 0
        for s, p in zip(seqs, plens):
            gold = runCode(tok.decode(s[p:].tolist(), skip_special_tokens = True))
            if gold is None:
                continue
            fh.write(json.dumps({"prompt": tok.decode(s[:p].tolist()), "gold": float(gold)}) + "\n")
            kept += 1
    print(f"{kept} questions -> {a.out}")


def scoreAll(a):
    import torch
    from mathlm.common import getModel, getTokenizer
    from mathlm.engine import Engine
    from mathlm.pycode import runCode
    torch.manual_seed(a.part)
    rows = [json.loads(l) for l in open(a.questions, encoding = "utf-8")][a.part:: a.parts]
    rows = rows[: a.limit] if a.limit else rows
    engine, t, hist = Engine(getModel(a.ckpt).eval(), getTokenizer(a.ckpt), slots = a.slots), time.time(), Counter()
    with open(a.out, "w", encoding = "utf-8") as fh:
        for s in range(0, len(rows), 5000):
            part = rows[s: s + 5000]
            _, comps = engine.generate([r["prompt"] for r in part], n = a.samples, temperature = 1.0, maxNew = 256)
            for r, cs in zip(part, comps):
                r["passes"], r["topWrong"] = score([runCode(engine.decodeText(c)) for c in cs], r["gold"])
                hist[r["passes"]] += 1
                fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"{s + len(part)}/{len(rows)}, {time.time() - t:.0f}s, passes {sorted(hist.items())}", flush = True)
    print("DONE", len(usablePool([a.out])[0]), "usable")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices = ["draw", "score"])
    ap.add_argument("--data")
    ap.add_argument("--questions")
    ap.add_argument("--ckpt")
    ap.add_argument("--out", required = True)
    ap.add_argument("--n", type = int, default = 120000)
    ap.add_argument("--samples", type = int, default = 8)
    ap.add_argument("--slots", type = int, default = 384)
    ap.add_argument("--part", type = int, default = 0)
    ap.add_argument("--parts", type = int, default = 1)
    ap.add_argument("--limit", type = int, default = 0)
    a = ap.parse_args()
    draw(a) if a.what == "draw" else scoreAll(a)


if __name__ == "__main__":
    main()
