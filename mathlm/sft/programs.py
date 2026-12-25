"""SFT on pre-tokenised data (data/tinygsm.py). One GPU: python -m mathlm.sft.programs ...; several: torchrun --nproc_per_node=N.

  * fp16 autocast with fp32 weights; optional torch.compile
  * micro-batches of similar-length sequences filled up to --tokens padded tokens, so there is almost no padding
  * tokens are read from memory: no tokenizer in the loop
Dev accuracy = greedy program, run by pycode, equal to the reference answer.
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch
import torch.distributed as dist

from mathlm.common import getOptimizer, getTokenizer, warmupCosine
from mathlm.engine import Engine
from mathlm.fast import buildModel, compileLayers, evalCode, loadQuestions, padRight, roundUp, seqLogPs


def loadData(folder, examples, seed = 0):
    """`examples` distinct questions drawn evenly from all parts -> list of token arrays and their prompt lengths."""
    names = [os.path.basename(f)[4:-4] for f in sorted(glob.glob(f"{folder}/idx_*.npy"))]
    idx = [np.load(f"{folder}/idx_{n}.npy") for n in names]
    part = np.concatenate([np.full(len(x), i) for i, x in enumerate(idx)])
    allIdx = np.concatenate(idx)
    _, first = np.unique(allIdx[:, 3], return_index = True)                  # drop repeated questions
    pick = np.random.default_rng(seed).permutation(first)
    pick = pick[: examples] if examples else pick
    seqs, plens = [None] * len(pick), allIdx[pick, 1].astype(np.int64)
    for i, n in enumerate(names):
        mm = np.memmap(f"{folder}/tok_{n}.bin", dtype = np.uint16, mode = "r") if len(idx[i]) else None
        for j in np.nonzero(part[pick] == i)[0]:
            s, _, total, _ = allIdx[pick[j]]
            seqs[j] = np.array(mm[s: s + total])
    return seqs, plens, len(first)


def microBatches(lens, budget, rng, window = 20000, multiple = 32):
    """Shuffled micro-batches. Lengths are sorted inside shuffled windows; each width has one fixed row count."""
    out, perm = [], rng.permutation(len(lens))
    for w in range(0, len(perm), window):
        c = perm[w: w + window]
        widths = roundUp(lens[c], multiple)
        for width in np.unique(widths):
            g = c[widths == width]
            rows = int(budget // width)
            out += [(int(width), g[s: s + rows]) for s in range(0, len(g), rows)]
    return [out[i] for i in rng.permutation(len(out))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--init", default = "HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--randomInit", action = "store_true")
    ap.add_argument("--examples", type = int, default = 1_000_000, help = "0 = everything")
    ap.add_argument("--epochs", type = int, default = 1)
    ap.add_argument("--lr", type = float, default = 1e-4)
    ap.add_argument("--weightDecay", type = float, default = 0.01)
    ap.add_argument("--tokens", type = int, default = 6144, help = "padded tokens per micro-batch and GPU")
    ap.add_argument("--accum", type = int, default = 4, help = "micro-batches per optimizer step (per GPU)")
    ap.add_argument("--warmup", type = int, default = 200)
    ap.add_argument("--evalEvery", type = int, default = 1000)
    ap.add_argument("--compile", action = "store_true")
    ap.add_argument("--maxSteps", type = int, default = 0, help = "stop early (benchmarks)")
    ap.add_argument("--noEval", action = "store_true")
    a = ap.parse_args()

    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(dev)
    if world > 1:
        dist.init_process_group("nccl")
    torch.manual_seed(0)
    log = (lambda *x: print(*x, flush = True)) if rank == 0 else (lambda *x: None)

    tok = getTokenizer(a.init)
    model = buildModel(a.init, dev, a.randomInit)
    if a.compile:
        compileLayers(model)
    params = list(model.parameters())
    opt = getOptimizer(params, lr = a.lr, weightDecay = a.weightDecay)
    scaler = torch.amp.GradScaler("cuda", init_scale = 1024.0)

    t = time.time()
    seqs, plens, nUnique = loadData(a.data, a.examples)
    lens = np.array([len(s) for s in seqs])
    log(f"{len(seqs)} of {nUnique} distinct examples, {lens.sum() / 1e6:.0f}M tokens (mean {lens.mean():.0f}), "
        f"loaded in {time.time() - t:.0f}s")
    rng, plan, group = np.random.default_rng(1), [], a.accum * world
    for _ in range(a.epochs):
        mbs = microBatches(lens, a.tokens, rng)
        plan += [mbs[s: s + group] for s in range(0, len(mbs) - group + 1, group)]
    total = a.maxSteps or len(plan)
    sched = warmupCosine(opt, len(plan), warmup = min(a.warmup, len(plan) // 10 + 1))
    log(f"{len(plan)} steps, about {len(seqs) * a.epochs / max(len(plan), 1):.0f} examples each, {world} GPU(s)")

    engine = Engine(model, tok, slots = 256) if rank == 0 and not a.noEval else None
    devQ = loadQuestions("dev") if engine else None
    best, trainTime, nTok, nEx, lossSum = 0.0, 0.0, 0, 0, torch.zeros((), device = dev)

    def save(name):
        model.save_pretrained(f"{a.out}/{name}")
        tok.save_pretrained(f"{a.out}/{name}")

    def evaluate(step):
        nonlocal best
        if world > 1:
            dist.barrier()
        if engine is None:
            if world > 1:
                dist.barrier()
            return
        t = time.time()
        opt.zero_grad(set_to_none = True)
        torch.cuda.empty_cache()
        engine.sync()
        acc, runs, texts, _ = evalCode(engine, *devQ)
        engine.free()
        torch.cuda.empty_cache()
        log(f" Eval:- step: {step}, dev acc: {acc:.3f}, runs: {runs:.3f}, {time.time() - t:.0f}s | {texts[0]!r}")
        if acc > best:
            best = acc
            save("best")
            json.dump({"step": step, "dev": acc, "args": vars(a)}, open(f"{a.out}/best/info.json", "w"))
        if world > 1:
            dist.barrier()

    model.train()
    torch.cuda.synchronize()
    t0, tLog = time.time(), time.time()
    for step in range(1, total + 1):
        mine = plan[step - 1][rank:: world]
        # every rank knows the whole step, so the loss is normalised by its global token count without communication
        denom = sum(int((lens[r] - plens[r]).sum()) for _, r in plan[step - 1])
        opt.zero_grad(set_to_none = True)
        for width, r in mine:
            ids = padRight([seqs[i] for i in r], width, dev)
            col = torch.arange(1, width, device = dev)
            p, l = (torch.as_tensor(x[r]).to(dev, non_blocking = True)[:, None] for x in (plens, lens))
            loss = -seqLogPs(model, ids, (col >= p) & (col < l)).sum() / denom
            scaler.scale(loss).backward()
            lossSum += loss.detach()
        if world > 1:
            flat = torch._utils._flatten_dense_tensors([q.grad for q in params])
            dist.all_reduce(flat)
            for q, g in zip(params, torch._utils._unflatten_dense_tensors(flat, params)):
                q.grad.copy_(g)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        nTok += int(sum(lens[r].sum() for _, r in plan[step - 1]))
        nEx += sum(len(r) for _, r in plan[step - 1])
        if step % 100 == 0 or step == total:
            lossAll = lossSum.clone()
            if world > 1:
                dist.all_reduce(lossAll)
            now = time.time()
            done = 100 if step % 100 == 0 else step % 100
            log(f"Step: {step}/{total}, loss: {lossAll.item() / done:.4f}, lr: {sched.get_last_lr()[0]:.2e}, "
                f"{nEx / (now - tLog):.0f} ex/s, {nTok / (now - tLog):.0f} tok/s, scale {scaler.get_scale():.0f}, "
                f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f}GB, {now - t0:.0f}s")
            lossSum.zero_()
            nTok = nEx = 0
            tLog = now
        if not a.noEval and (step % a.evalEvery == 0 or step in (100, total)):       # 100: fail early if eval breaks
            evaluate(step)
            model.train()
            tLog = time.time()
    if rank == 0 and not a.maxSteps:
        save("last")
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
