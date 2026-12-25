"""Sample n solutions per train-pool question from a (tool) checkpoint; record the pass count and the correct samples.

Used for (a) expert iteration / rejection-sampling fine-tuning (build_sft.py) and (b) the GRPO prompt curriculum
(questions the policy solves sometimes but not always). Train pool only. Shards: --shard i --numShards k.
Output jsonl rows: {qIdx, n, nCorrect, correct: [completion texts that are finished, correct and arithmetically valid]}.
"""
import argparse
import json
import os
import random
import time

import torch

from mathlm.arith import equations, processScore
from mathlm.common import extractAnswer, getModel, getTokenizer, isCorrect
from mathlm.dataset import GSM8KDataset
from mathlm.calculator import sampleCompletionsTool
from mathlm.common import sampleCompletions


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--tool", action = "store_true")
    ap.add_argument("--n", type = int, default = 8)
    ap.add_argument("--temperature", type = float, default = 1.0)
    ap.add_argument("--batchSize", type = int, default = 32, help = "questions per batch (x n sequences)")
    ap.add_argument("--shard", type = int, default = 0)
    ap.add_argument("--numShards", type = int, default = 1)
    ap.add_argument("--seed", type = int, default = 0)
    ap.add_argument("--hintFrom", nargs = "*", default = [],
                    help = "shards from earlier runs: sample only never-solved questions, starting from the first gold step")
    ap.add_argument("--limit", type = int, default = 0, help = "smoke tests: only the first N questions of the shard")
    a = ap.parse_args()

    ds = GSM8KDataset(split = "train", stripMarkers = not a.tool)
    qs = list(range(len(ds)))
    random.Random(0).shuffle(qs)
    if a.hintFrom:
        solved, seen = set(), set()
        for f in a.hintFrom:
            for l in open(f, encoding = "utf-8"):
                r = json.loads(l)
                seen.add(r["qIdx"])
                if r["correct"]:
                    solved.add(r["qIdx"])
        # the hint is the first reference line; skip one-line solutions (the hint would contain the answer)
        qs = [q for q in qs if q in seen and q not in solved and "####" not in ds[q]["completion"].split("\n")[0]]
    qs = qs[a.shard::a.numShards]
    if a.limit:
        qs = qs[:a.limit]
    done = set()
    if os.path.exists(a.out):                       # resume
        done = {json.loads(l)["qIdx"] for l in open(a.out, encoding = "utf-8")}
    qs = [q for q in qs if q not in done]

    tok, model = getTokenizer(a.ckpt), getModel(a.ckpt, device = "cuda")
    model.eval()
    torch.manual_seed(1000 * a.seed + a.shard)
    sampler = sampleCompletionsTool if a.tool else sampleCompletions
    t0, nQ, nHit = time.time(), 0, 0
    with open(a.out, "a", encoding = "utf-8") as fh:
        for s in range(0, len(qs), a.batchSize):
            chunk = qs[s: s + a.batchSize]
            items = [ds[q] for q in chunk]
            hints = [it["completion"].split("\n")[0] + "\n" if a.hintFrom else "" for it in items]
            out = sampler(model, tok, [it["prompt"] + h for it, h in zip(items, hints)], n = a.n, temperature = a.temperature,
                          maxNewTokens = 256)
            finished = out.get("finished", [True] * len(out["texts"]))
            for i, (q, it) in enumerate(zip(chunk, items)):
                good, sigs, nCorrect = [], set(), 0
                for j in range(a.n):
                    k = i * a.n + j
                    text = hints[i] + out["texts"][k].split("Question:")[0]
                    right = isCorrect(extractAnswer(text), it["gold"])
                    nCorrect += right
                    if finished[k] and right and processScore(text)[0] == 1.0:
                        sig = tuple(e.replace(" ", "") for e, _, _ in equations(text))
                        if sig not in sigs:                     # keep one text per distinct derivation
                            sigs.add(sig)
                            good.append(text)
                fh.write(json.dumps({"qIdx": q, "n": a.n, "nCorrect": nCorrect, "correct": good,
                                     "hint": bool(a.hintFrom)}) + "\n")
                nQ += 1
                nHit += nCorrect > 0
            fh.flush()
            el = time.time() - t0
            print(f"{nQ}/{len(qs)} q, hit {nHit / nQ:.1%}, {el:.0f}s, eta {el / nQ * (len(qs) - nQ):.0f}s", flush = True)


if __name__ == "__main__":
    main()
