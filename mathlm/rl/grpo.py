import argparse
import time

import torch
from mathlm.common import (
    reward,
    warmupCosine,
    extractAnswer,
    isCorrect,
    sampleCompletions,
    tokenLogPs,
    getModel,
    getTokenizer,
    getOptimizer,
    makeSortedLoader,
    evaluate
)
from mathlm.dataset import GSM8KDataset
from mathlm.calculator import sampleCompletionsTool, evaluateTool


def groupAdvantages(
    rewards,
    groupSize,
    eps: float = 1e-4,
    normalizeStd: bool = True
) -> torch.Tensor:
    rewards = rewards.view(-1, groupSize)
    groupMean = rewards.mean(dim = 1, keepdim = True)
    if normalizeStd:
        groupStd = rewards.std(dim = 1, keepdim = True)
        rewards = (rewards - groupMean) / ((groupStd + eps) if normalizeStd else 1.0)
    else:
        rewards = rewards - groupMean
    rewards = rewards.flatten()
    return rewards

def grpoLoss(
    logps,
    oldLogps,
    advantages,
    mask,
    clipEps: float = 0.2,
    totalTokens = None
) -> tuple:
    adv = advantages.unsqueeze(1)
    ratio = torch.exp(logps - oldLogps)
    clipped = torch.clamp(ratio, 1 - clipEps, 1 + clipEps)
    surr1 = ratio * adv
    surr2 = clipped * adv
    perTok = -torch.min(surr1, surr2)

    denom = mask.sum() if totalTokens is None else totalTokens
    loss = (perTok * mask).sum() / denom

    clipFrac = ((surr2 < surr1).float() * mask).sum() / mask.sum()
    metrics = {"clipFrac": clipFrac.item()}

    return loss, metrics

def completionLogPs(
    model,
    ids,
    attn,
    promptLen,
    compMask
) -> torch.Tensor:
    # Full-width mask over positions 1..T-1 (zeros on the prompt) so the vocab projection is skipped there
    full = torch.zeros(ids.shape[0], ids.shape[1] - 1, dtype = torch.long, device = ids.device)
    full[:, promptLen - 1:] = compMask
    return tokenLogPs(model, ids, attn, full)[:, promptLen - 1:]

def rolloutBatch(
    model,
    tokenizer,
    prompts,
    golds,
    G,
    maxNewTokens = 256,
    temperature = 1.0,
    sampler = None,
    processWeight = 0.0,
    solutions = None,
    milestoneWeight = 0.0,
    gated = False
) -> dict:
    out = (sampler or sampleCompletions)(
        model,
        tokenizer,
        prompts,
        n = G,
        temperature = temperature,
        maxNewTokens = maxNewTokens
    )
    from mathlm.arith import goldMilestones
    miles = [goldMilestones(s) for s in solutions] if (solutions and milestoneWeight > 0) else [None] * len(golds)
    rewardsList = [
        reward(text, gold, processWeight, miles[i], milestoneWeight, gated)
        for i, gold in enumerate(golds)
        for text in out["texts"][i * G: (i + 1) * G]
    ]
    rewards = torch.tensor(rewardsList, dtype = torch.float32, device = out["ids"].device)
    out.update({
        "rewards": rewards,
        "rawAcc": sum(isCorrect(extractAnswer(t.split("Question:")[0]), golds[k // G])
                      for k, t in enumerate(out["texts"])) / len(out["texts"]),
        "advantages": groupAdvantages(rewards, G)
    })
    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type = str, required = True, help = "Path to SFT checkpoint")
    parser.add_argument("--out", type = str, default = "./grpoCkpts/")
    parser.add_argument("--steps", type = int, default = 200)
    parser.add_argument("--batchSize", type = int, default = 16, help = "Prompts per step")
    parser.add_argument("--groupSize", type=int, default=8, help="G completions per prompt")
    parser.add_argument("--microBatchSize", type=int, default=8)
    parser.add_argument("--ppoEpochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--clipEps", type=float, default=0.2)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--maxNewTokens", type=int, default=256)
    parser.add_argument("--evalEvery", type=int, default=50)
    parser.add_argument("--tool", action="store_true", help="calculator tool (needs a --tools SFT checkpoint)")
    parser.add_argument("--processWeight", type=float, default=0.0, help="weight of the per-step arithmetic reward")
    parser.add_argument("--evalBatch", type=int, default=96)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--milestoneWeight", type=float, default=0.0, help="weight of the reference-milestone reward")
    parser.add_argument("--cosine", action="store_true", help="warm-up + cosine lr decay; also saves <out>/last")
    parser.add_argument("--gatedReward", action="store_true", help="answer must follow from the steps; chain milestones")
    parser.add_argument("--promptPool", type=str, default="", help="pairs.jsonl: train only on these (mixed) questions")
    parser.add_argument("--bf16Rollout", action="store_true", help="sample rollouts from a bf16 copy of the policy")
    parser.add_argument("--noFinalEval", action="store_true", help="skip the forced eval at the last step (timing tests)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = getModel(checkpoint = args.ckpt, device = device)
    tokenizer = getTokenizer(checkpoint = args.ckpt)

    trainDataset = GSM8KDataset(split = "train")
    if args.promptPool:
        # Restrict to questions the SFT model solved at least once (from make_pairs): far more groups with signal.
        # Train split only; indices are positions in GSM8KDataset("train").
        from mathlm.common import loadJsonl
        qIdx = sorted({r["qIdx"] for r in loadJsonl(args.promptPool)})
        trainDataset = torch.utils.data.Subset(trainDataset, qIdx)
        print(f"Prompt pool: {len(qIdx)} questions from {args.promptPool}", flush = True)
    devDataset = GSM8KDataset(split = "dev")

    trainLoader = torch.utils.data.DataLoader(
        trainDataset,
        batch_size = args.batchSize,
        shuffle = True,
        drop_last = True
    )
    devLoader = makeSortedLoader(devDataset, tokenizer, args.evalBatch)

    optimizer = getOptimizer(model.parameters(), lr = args.lr)

    # Optional: sample rollouts from a bf16 copy of the policy (~3.5x faster decoding on this GPU, half the KV
    # memory). The copy is re-synced from the fp32 policy every step. Slightly off-policy (bf16 vs fp32 sampling
    # distribution); the fp32 logps used in the loss are still exact for the fp32 policy.
    rollModel = model
    if args.bf16Rollout:
        import copy
        rollModel = copy.deepcopy(model).to(torch.bfloat16)
        rollModel.requires_grad_(False)
    trainIter = iter(trainLoader)
    best = {"acc": 0.0}

    def maybeEval(step):
        # Called on every step, including skipped ones, so the scheduled evals and the final eval never get lost.
        if not (step % args.evalEvery == 0 or (step == args.steps and not args.noFinalEval)):
            return
        stats, samples = (evaluateTool if args.tool else evaluate)(model, tokenizer, devLoader)
        print(
            f" Eval:- step: {step}, dev acc: {stats['acc']:.3f}, "
            f"format: {stats['format']:.3f}",
            flush = True
        )
        for text, gold in samples[:2]:
            print(" ", repr(text), ", gold: ", gold)
        if stats['acc'] > best["acc"]:
            best["acc"] = stats['acc']
            ckptDir = f"{args.out}/step_{step}"
            print(f"\tSaving new best checkpoint to {ckptDir}")
            model.save_pretrained(ckptDir)
            tokenizer.save_pretrained(ckptDir)

    scheduler = warmupCosine(optimizer, args.steps, warmup = 20) if args.cosine else None
    for step in range(1, args.steps + 1):
        try:
            batch = next(trainIter)
        except StopIteration:
            trainIter = iter(trainLoader)
            batch = next(trainIter)

        prompts, golds = batch["prompt"], batch["gold"]

        if rollModel is not model:
            rollModel.load_state_dict(model.state_dict())   # copies with fp32 -> bf16 cast
        t0 = time.time()
        rollout = rolloutBatch(
            rollModel,
            tokenizer,
            prompts,
            golds,
            G = args.groupSize,
            maxNewTokens = args.maxNewTokens,
            temperature = args.temperature,
            sampler = sampleCompletionsTool if args.tool else None,
            processWeight = args.processWeight,
            solutions = batch["solution"],
            milestoneWeight = args.milestoneWeight,
            gated = args.gatedReward,
        )

        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()   # return the rollout's KV-cache blocks before the update needs memory
        tRoll = time.time() - t0
        t1 = time.time()
        ids = rollout["ids"]
        attn = rollout["attn"]
        compMask = rollout["compMask"]
        if "toolMask" in rollout:
            # calculator-injected tokens were not chosen by the policy: no gradient, no credit
            compMask = compMask * (1 - rollout["toolMask"])
        promptLen = rollout["promptLen"]
        rewards = rollout["rewards"]
        advantages = rollout["advantages"]

        meanReward = rewards.mean().item()
        nonZeroFrac = (advantages != 0).float().mean().item()
        meanLen = compMask.sum(dim = 1).float().mean().item()

        keep = (advantages != 0).nonzero().squeeze(1)
        if keep.numel() == 0:
            print(f"Step: {step:4d} (Skip, all const groups), Reward: {meanReward:.3f}, len: {meanLen:.1f}")
            maybeEval(step)
            continue
        ids, attn, compMask, advantages = ids[keep], attn[keep], compMask[keep], advantages[keep]
        N = keep.numel()
        totalTokens = compMask.sum()
        mb = args.microBatchSize

        oldLogPs = None
        if args.ppoEpochs > 1:
            with torch.no_grad():
                oldLogPs = torch.cat([
                    completionLogPs(model, ids[s: s + mb], attn[s: s + mb], promptLen, compMask[s: s + mb])
                    for s in range(0, N, mb)
                ], dim = 0)

        for _ in range(args.ppoEpochs):
            model.train()
            optimizer.zero_grad()
            stepLoss = 0.0
            clipFracs = []
            for s in range(0, N, mb):
                lp = completionLogPs(model, ids[s: s + mb], attn[s: s + mb], promptLen, compMask[s: s + mb])
                old = lp.detach() if oldLogPs is None else oldLogPs[s: s + mb]
                loss, m = grpoLoss(
                    lp,
                    old,
                    advantages[s: s + mb],
                    compMask[s: s + mb],
                    clipEps = args.clipEps,
                    totalTokens = totalTokens
                )
                loss.backward()
                stepLoss += loss.item()
                clipFracs.append(m["clipFrac"])
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if scheduler:
            scheduler.step()
        optimizer.zero_grad(set_to_none = True)   # free the 0.5 GB of grads during the next rollout
        avgClip = sum(clipFracs) / len(clipFracs)
        if device == "cuda":
            torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
        print(
            f"Step: {step:4d}, loss: {stepLoss:.4f}, reward: {meanReward:.3f}, "
            f"acc: {rollout['rawAcc']:.3f}, active: {nonZeroFrac:.2f}, len: {meanLen:.1f}, clip: {avgClip:.3f} | "
            f"rollout {tRoll:.1f}s, update {time.time() - t1:.1f}s ({N} seqs), peak {peak:.2f}GB",
            flush = True
        )

        maybeEval(step)

    if args.cosine:
        model.save_pretrained(f"{args.out}/last")
        tokenizer.save_pretrained(f"{args.out}/last")

if __name__ == "__main__":
    main()
