"""ARC-Easy, ARC-Challenge (test) and HellaSwag (validation; its test labels are not public).

    python -m mathlm.evaluate.multiple_choice --out runs/mc --ckpts NAME=PATH [...] [--limit N] [--fp32]    finished results are kept
    python -m mathlm.evaluate.multiple_choice --out runs/mc --table                                         summary from the saved results

Zero-shot, scored like lm-evaluation-harness: the model never writes anything; the choice whose text it finds most likely after the question
counts as its answer. `norm` (main number): log-probability divided by the length of the choice in characters; `raw`: not divided.
The base model is always scored too, and the table marks what differs from it. Files: data_ext/mc/<set>.parquet.
"""
import argparse
import json
import os
import re
import time
from math import comb

import numpy as np
import torch

from mathlm.mathsets import DIR

SETS = ("arc_easy", "arc_challenge", "hellaswag")
BASE = "HuggingFaceTB/SmolLM2-135M"


def clean(t):
    t = t.strip().replace(" [title]", ". ")
    return re.sub(r"\[.*?\]", "", t).replace("  ", " ")


def load(name):
    """[(context, choices, index of the right one)]"""
    import pyarrow.parquet as pq
    rows = pq.read_table(f"{DIR}/mc/{name}.parquet").to_pylist()
    if name == "hellaswag":
        return [(clean(r["activity_label"] + ": " + r["ctx_a"] + " " + r["ctx_b"].capitalize()), [clean(e) for e in r["endings"]], int(r["label"])) for r in rows]
    return [(f"Question: {r['question']}\nAnswer:", r["choices"]["text"], r["choices"]["label"].index(r["answerKey"])) for r in rows]


def encode(tok, items):
    """One entry per choice: (token ids, number of context tokens), plus which question it belongs to and its length in characters."""
    ctx = tok([c for c, _, _ in items], add_special_tokens = False).input_ids
    full = tok([f"{c} {x}" for c, xs, _ in items for x in xs], add_special_tokens = False).input_ids
    own = [i for i, (_, xs, _) in enumerate(items) for _ in xs]
    return full, [len(ctx[i]) for i in own], own, [len(x) for _, xs, _ in items for x in xs]


@torch.inference_mode()
def scores(model, seqs, plens, budget):
    """Summed log-probability of every sequence after its context."""
    from mathlm.fast import padRight, tokenBudgetBatches
    dev, out = next(model.parameters()).device, torch.zeros(len(seqs), dtype = torch.float64)
    lens = [len(s) for s in seqs]
    for r in tokenBudgetBatches(lens, budget, multiple = 8):
        width = max(lens[i] for i in r)
        ids = padRight([seqs[i] for i in r], width, dev)
        col = torch.arange(1, width, device = dev)
        sel = (col >= torch.tensor([plens[i] for i in r], device = dev)[:, None]) & (col < torch.tensor([lens[i] for i in r], device = dev)[:, None])
        h = model.model(input_ids = ids, use_cache = False).last_hidden_state[:, :-1][sel]
        lp = torch.cat([-torch.nn.functional.cross_entropy(model.lm_head(x).float(), y, reduction = "none")      # in pieces: 49152 numbers per token
                        for x, y in zip(h.split(2048), ids[:, 1:][sel].split(2048))])
        row = torch.arange(len(r), device = dev)[:, None].expand(-1, width - 1)[sel]
        out[r] = torch.zeros(len(r), device = dev).index_add_(0, row, lp).double().cpu()
    return out.numpy()


def picks(s, own, chars, n):
    """Index of the best choice of every question, normalised and raw."""
    res = []
    for v in (s / np.array(chars), s):
        best = [(-np.inf, -1)] * n
        k = [0] * n
        for x, i in zip(v, own):
            if x > best[i][0]:
                best[i] = (x, k[i])
            k[i] += 1
        res.append([b for _, b in best])
    return res


def table(a, golds):
    def right(name, s, kind = "norm"):
        return np.array(json.load(open(f"{a.out}/{name}.json"))[s][kind]) == golds[s]

    def p(x, y):                                                 # exact paired test on the questions where only one is right
        b, c = int((x & ~y).sum()), int((~x & y).sum())
        return min(1.0, 2 * sum(comb(b + c, i) for i in range(min(b, c) + 1)) / 2 ** (b + c))
    base = {s: right("base", s) for s in SETS}
    print("| Model | ARC-Easy | ARC-Challenge | HellaSwag | raw (E / C / H) |\n|---|---|---|---|---|")
    for name in sorted((f[:-5] for f in os.listdir(a.out) if f.endswith(".json")), key = lambda n: (n != "base", n)):
        r = {s: right(name, s) for s in SETS}
        cells = [f"{r[s].mean():.2%}" + ("" if name == "base" or p(r[s], base[s]) >= .05 else " *") for s in SETS]
        print(f"| `{name}` | " + " | ".join(cells) + " | " + " / ".join(f"{right(name, s, 'raw').mean():.1%}" for s in SETS) + " |")
    print("* differs from base (paired, p < .05)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required = True)
    ap.add_argument("--only", nargs = "*", default = [])
    ap.add_argument("--ckpts", nargs = "*", default = [], help = "NAME=PATH ...")
    ap.add_argument("--limit", type = int, default = 0)
    ap.add_argument("--tokens", type = int, default = 16384)
    ap.add_argument("--fp32", action = "store_true")
    ap.add_argument("--table", action = "store_true")
    a = ap.parse_args()
    data = {s: load(s)[:a.limit or None] for s in SETS}
    if a.table:
        return table(a, {s: np.array([g for *_, g in data[s]]) for s in SETS})
    from mathlm.common import getModel, getTokenizer
    os.makedirs(a.out, exist_ok = True)
    if os.name == "nt":
        torch.cuda.set_per_process_memory_fraction(.7)           # Windows would otherwise spill into slow system memory when the cache grows
    tok = getTokenizer()                                         # the same for all checkpoints; none adds a start token
    enc = {s: encode(tok, data[s]) for s in SETS}
    for name, path in [("base", BASE)] + [c.split("=", 1) for c in a.ckpts]:
        f = f"{a.out}/{name}.json"
        if (a.only and name not in a.only) or os.path.exists(f):
            continue
        t, model = time.time(), getModel(path).eval()
        model = model if a.fp32 else model.half()
        res, line = {"checkpoint": path}, f"{name:20}"
        for s in SETS:
            full, plens, own, chars = enc[s]
            norm, raw = picks(scores(model, full, plens, a.tokens), own, chars, len(data[s]))
            res[s] = {"norm": norm, "raw": raw}
            acc = [np.mean([x == g for x, (*_, g) in zip(v, data[s])]) for v in (norm, raw)]
            line += f" | {s} {acc[0]:.2%} (raw {acc[1]:.2%})"
        json.dump(res, open(f + ".tmp", "w"))
        os.replace(f + ".tmp", f)
        print(f"{line} | {time.time() - t:.0f}s, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush = True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
