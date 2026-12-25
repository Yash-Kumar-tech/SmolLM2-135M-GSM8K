"""Final GSM8K test-set comparison (greedy, 256 new tokens, strict '####' answer, same rules as dev evaluation).

Usage: python -m mathlm.evaluate.worked name=path [name=path ...] [--out runs/test_eval] [--batch 96] [--base name]
Per-question results go to <out>/<name>.jsonl (skipped if present, so reruns resume); the summary compares every
model to the --base one with a paired exact McNemar test. The test split is only touched here.
"""
import argparse
import json
import math
import os
import time

import torch

from mathlm.common import extractAnswer, getModel, getTokenizer, isCorrect, makeEvalCollate
from mathlm.dataset import GSM8KDataset
from mathlm.calculator import generateWithTool


def wilson(k, n, z = 1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar(b, c):
    """Exact two-sided p for discordant pairs b (only A right) and c (only B right)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


@torch.no_grad()
def runModel(path, ds, batchSize, tool = False):
    tok, model = getTokenizer(path), getModel(path, device = "cuda")
    model.eval()
    lens = [len(tok(ds[i]["prompt"], add_special_tokens = False).input_ids) for i in range(len(ds))]
    order = sorted(range(len(ds)), key = lens.__getitem__)
    collate = makeEvalCollate(tok)
    rows = [None] * len(ds)
    for s in range(0, len(order), batchSize):
        idx = order[s: s + batchSize]
        batch = collate([ds[i] for i in idx])
        ids, attn = batch["ids"].cuda(), batch["attn"].cuda()
        if tool:
            texts = generateWithTool(model, tok, ids, attn, maxNewTokens = 256, greedy = True)["texts"]
        else:
            out = model.generate(input_ids = ids, attention_mask = attn, max_new_tokens = 256, do_sample = False,
                                 pad_token_id = tok.pad_token_id, eos_token_id = tok.eos_token_id)
            texts = tok.batch_decode(out[:, ids.shape[1]:], skip_special_tokens = True)
        for i, text in zip(idx, texts):
            text = text.split("Question:")[0]
            pred = extractAnswer(text)
            rows[i] = {"i": i, "gold": ds[i]["gold"], "pred": pred, "correct": bool(isCorrect(pred, ds[i]["gold"])),
                       "format": pred is not None, "text": text}
    del model
    torch.cuda.empty_cache()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs = "+", help = "name=path")
    ap.add_argument("--out", default = "runs/test_eval")
    ap.add_argument("--batch", type = int, default = 96)
    ap.add_argument("--base", default = "")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok = True)
    ds = GSM8KDataset(split = "test")
    print(f"test questions: {len(ds)}", flush = True)

    results = {}
    for spec in a.models:
        name, path = spec.split("=", 1)
        tool = path.startswith("tool:")  # name=tool:path decodes with the calculator
        path = path[5:] if tool else path
        f = os.path.join(a.out, name + ".jsonl")
        if os.path.exists(f):
            rows = [json.loads(l) for l in open(f, encoding = "utf-8")]
        else:
            t = time.time()
            rows = runModel(path, ds, a.batch, tool)
            with open(f, "w", encoding = "utf-8") as fh:
                fh.writelines(json.dumps(r) + "\n" for r in rows)
            print(f"{name}: done in {time.time() - t:.0f}s", flush = True)
        results[name] = rows

    base = a.base or next(iter(results))
    n = len(ds)
    summary = {}
    print(f"\n{'model':<14}{'acc':>8}{'95% CI':>16}{'format':>9}{'meanChars':>11}   vs {base}: only-this / only-base, p")
    for name, rows in results.items():
        k = sum(r["correct"] for r in rows)
        lo, hi = wilson(k, n)
        fmt = sum(r["format"] for r in rows) / n
        chars = sum(len(r["text"]) for r in rows) / n
        b = sum(r["correct"] and not br["correct"] for r, br in zip(rows, results[base]))
        c = sum(br["correct"] and not r["correct"] for r, br in zip(rows, results[base]))
        p = mcnemar(b, c)
        summary[name] = {"acc": k / n, "correct": k, "ci95": [lo, hi], "format": fmt, "meanChars": chars,
                         "onlyThis": b, "onlyBase": c, "pValueVsBase": p}
        print(f"{name:<14}{k / n:>8.3%}{f'[{lo:.1%}, {hi:.1%}]':>16}{fmt:>9.1%}{chars:>11.0f}   {b:>3} / {c:<3} p={p:.3f}")
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent = 2)


if __name__ == "__main__":
    main()
