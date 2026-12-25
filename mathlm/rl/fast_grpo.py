"""GRPO for program solutions, with the fast sampler and fp16 updates. Same objective as rl/grpo.py with one PPO epoch.

Prompts are the GSM8K training pool; reward 1 if the program's result is the reference answer, else 0.
"""
import argparse
import glob
import json
import time

import numpy as np
import torch

from mathlm.common import getOptimizer, getTokenizer, warmupCosine
from mathlm.engine import Engine
from mathlm.fast import buildModel, compileLayers, evalCode, loadQuestions, padRight, roundUp, seqLogPs, tokenBudgetBatches
from mathlm.rl.grpo import groupAdvantages, grpoLoss
from mathlm.data.rl_pool import usablePool
from mathlm.pycode import codeCorrect


def update(model, opt, scaler, seqs, plens, adv, budget, clipEps = 0.2):
    """One optimizer step on the sampled sequences (prompt + completion token lists)."""
    dev = next(model.parameters()).device
    lens = [len(s) for s in seqs]
    totalTokens = sum(l - p for l, p in zip(lens, plens))
    opt.zero_grad(set_to_none = True)
    lossSum = torch.zeros((), device = dev)
    for r in tokenBudgetBatches(lens, budget):
        width = roundUp(max(lens[i] for i in r), 32)
        ids = padRight([seqs[i] for i in r], width, dev)
        col = torch.arange(1, width, device = dev)
        p = torch.tensor([plens[i] for i in r], device = dev)[:, None]
        l = torch.tensor([lens[i] for i in r], device = dev)[:, None]
        sel = (col >= p) & (col < l)
        lp = seqLogPs(model, ids, sel)
        a = adv[torch.as_tensor(r, device = dev)][:, None].expand(-1, width - 1)[sel]
        loss, _ = grpoLoss(lp[None], lp.detach()[None], torch.ones(1, device = dev), a[None], clipEps, totalTokens)
        scaler.scale(loss).backward()
        lossSum += loss.detach()
    scaler.unscale_(opt)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)
    scaler.update()
    return lossSum.item(), norm.item()


class Drawer:
    """Endless shuffled passes over range(n)."""
    def __init__(self, n, rng):
        self.n, self.rng, self.order = n, rng, []

    def take(self, k):
        if len(self.order) < k:
            self.order = self.rng.permutation(self.n).tolist()
        out, self.order = self.order[:k], self.order[k:]
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--steps", type = int, default = 500)
    ap.add_argument("--prompts", type = int, default = 32, help = "questions per step")
    ap.add_argument("--groupSize", type = int, default = 16)
    ap.add_argument("--lr", type = float, default = 3e-6)
    ap.add_argument("--temperature", type = float, default = 1.0)
    ap.add_argument("--maxNew", type = int, default = 256)
    ap.add_argument("--slots", type = int, default = 256)
    ap.add_argument("--tokens", type = int, default = 4096)
    ap.add_argument("--evalEvery", type = int, default = 50)
    ap.add_argument("--seed", type = int, default = 0)
    ap.add_argument("--compile", action = "store_true")
    ap.add_argument("--noEval", action = "store_true")
    ap.add_argument("--pool", default = "", help = "glob of files scored by data/rl_pool.py: extra questions")
    ap.add_argument("--gsmShare", type = float, default = 0.25, help = "with --pool: share of GSM8K questions in each step")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    tok, model = getTokenizer(a.ckpt), buildModel(a.ckpt, dev)
    if a.compile:
        compileLayers(model)
    opt = getOptimizer(model.parameters(), lr = a.lr)
    sched = warmupCosine(opt, a.steps, warmup = 20)
    scaler = torch.amp.GradScaler("cuda", init_scale = 1024.0)
    engine = Engine(model, tok, slots = a.slots)
    prompts, golds = loadQuestions("train")
    nGsm, perStep = len(prompts), a.prompts
    if a.pool:
        rows, total = usablePool(glob.glob(a.pool))
        prompts, golds = prompts + [r["prompt"] for r in rows], golds + [r["gold"] for r in rows]
        perStep = round(a.prompts * a.gsmShare)
        print(f"pool: {len(rows)} of {total} synthetic questions, {nGsm} GSM8K; {perStep} of {a.prompts} per step are GSM8K", flush = True)
    devQ = loadQuestions("dev")
    best, rng = -1.0, np.random.default_rng(a.seed)
    gsm, extra = Drawer(nGsm, rng), Drawer(len(prompts) - nGsm, rng)

    def evaluate(step):
        nonlocal best
        t = time.time()
        acc, runs, _, _ = evalCode(engine, *devQ)
        print(f" Eval:- step: {step}, dev acc: {acc:.3f}, runs: {runs:.3f}, {time.time() - t:.0f}s", flush = True)
        if acc > best:
            best = acc
            if step:
                model.save_pretrained(f"{a.out}/best")
                tok.save_pretrained(f"{a.out}/best")
                json.dump({"step": step, "dev": acc, "args": vars(a)}, open(f"{a.out}/best/info.json", "w"))

    if not a.noEval:
        evaluate(0)
    for step in range(1, a.steps + 1):
        q = gsm.take(perStep) + [nGsm + i for i in extra.take(a.prompts - perStep)]
        t0 = time.time()
        pids, comps = engine.generate([prompts[i] for i in q], n = a.groupSize, temperature = a.temperature,
                                      maxNew = a.maxNew)
        engine.free()
        rewards = torch.tensor([float(codeCorrect(engine.decodeText(c), golds[i])) for i, cs in zip(q, comps) for c in cs])
        adv = groupAdvantages(rewards, a.groupSize)
        keep = adv.nonzero()[:, 0].tolist()
        t1 = time.time()
        loss = norm = 0.0
        if keep:
            seqs = [pids[k // a.groupSize] + comps[k // a.groupSize][k % a.groupSize] for k in keep]
            plens = [len(pids[k // a.groupSize]) for k in keep]
            torch.cuda.empty_cache()
            model.train()
            loss, norm = update(model, opt, scaler, seqs, plens, adv[keep].to(dev), a.tokens)
            opt.zero_grad(set_to_none = True)
            engine.sync()
            torch.cuda.empty_cache()
        sched.step()
        nNew = sum(len(c) for cs in comps for c in cs)
        gsmAcc = rewards[: perStep * a.groupSize].mean() if perStep else float("nan")
        print(f"Step: {step}, acc: {rewards.mean():.3f}, gsm: {gsmAcc:.3f}, active: {len(keep) / len(rewards):.2f}, loss: {loss:.4f}, "
              f"gradNorm: {norm:.2f}, len: {nNew / len(rewards):.0f} | rollout {t1 - t0:.1f}s ({len(rewards)} seqs, "
              f"{nNew / (t1 - t0):.0f} tok/s), update {time.time() - t1:.1f}s, "
              f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f}GB", flush = True)
        if not a.noEval and (step % a.evalEvery == 0 or step == a.steps):
            evaluate(step)
    if not a.noEval:
        model.save_pretrained(f"{a.out}/last")
        tok.save_pretrained(f"{a.out}/last")
        json.dump({"step": a.steps, "args": vars(a)}, open(f"{a.out}/last/info.json", "w"))


if __name__ == "__main__":
    main()
